// Unified real-time game-engine hybrid GI prototype on Vulkan 1.3 (RTX 3090 & SpectraSim-RT/GF):
//   1) Amortized U8 Pluma GI Solver (k=2 rounds/frame + live GPU patch relighting)
//   2) Classic VkRenderPass room visibility + g=1 GPU Flight readout (zero-copy GPU-resident)
//   3) Dynamic non-cell articulated/deforming actor (BLAS refit + combined TLAS + depth raster
//      + bidirectional Pluma GI + moving shadows/contact AO)
//   4) Albedo-demodulated SVGF + 3-pass A-Trous wavelet denoiser + YCoCg TAA
//   5) Optional O(1) many-light ReSTIR DI benchmark pass (for 3,904-light reading_room & workshop)
//
// Usage:
//   vk_hybrid_realtime [--device N] [--n N] [--K K] [--frames N] [--k-rounds K] [--g 1|2]
//                      [--width W] [--height H] [--snapshot PATH] [--out DIR] [--validation]
//                      [--with-restir] [--async-min-nnz N] [--no-actor] [scene]
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "hybrid_frame_helpers.hpp"
#include "bolt/vulkan/hybrid_denoiser.hpp"
#include "bolt/vulkan/hybrid_dynamic_actor.hpp"
#include "bolt/vulkan/hybrid_restir_di.hpp"
#include "bolt/vulkan/snapshot_gpu.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    namespace fs = std::filesystem;

    struct Cli {
        int device = 0;
        int n = 8, k = 4;
        int width = 1920, height = 1080;
        int frames = 60;
        int k_rounds = 2;
        // At 40M nonzeros per frame, queue contention still outweighed overlap on RTX 3090.
        uint64_t async_min_nnz = 50'000'000;
        int g = 1;
        bool validation = false;
        bool with_restir = false;
        bool actor_enabled = true;
        std::string scene = "workshop";
        fs::path snapshot;
        fs::path out_dir;
    };

    Cli parse_cli(int argc, char** argv) {
        Cli c;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next_i = [&]() -> int {
                if (++i >= argc) throw std::invalid_argument("missing value for " + a);
                return std::stoi(argv[i]);
            };
            auto next_s = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[i];
            };
            if (a == "--device") c.device = next_i();
            else if (a == "--n") c.n = next_i();
            else if (a == "--K") c.k = next_i();
            else if (a == "--width") c.width = next_i();
            else if (a == "--height") c.height = next_i();
            else if (a == "--frames") c.frames = next_i();
            else if (a == "--k-rounds") c.k_rounds = next_i();
            else if (a == "--g") c.g = next_i();
            else if (a == "--snapshot") c.snapshot = next_s();
            else if (a == "--out") c.out_dir = next_s();
            else if (a == "--validation") c.validation = true;
            else if (a == "--with-restir") c.with_restir = true;
            else if (a == "--no-actor") c.actor_enabled = false;
            else if (a == "--async-min-nnz") {
                const auto value = next_s();
                const auto end = value.data() + value.size();
                const auto result = std::from_chars(value.data(), end, c.async_min_nnz);
                if (result.ec != std::errc{} || result.ptr != end) {
                    throw std::invalid_argument("expected an unsigned integer for " + a);
                }
            } else if (a == "--help") {
                std::puts("vk_hybrid_realtime [--device N] [--n N] [--K K] [--frames N] [--k-rounds K] "
                          "[--g 1|2] [--width W] [--height H] [--snapshot PATH] [--out DIR] [--validation] "
                          "[--with-restir] [--async-min-nnz N] [--no-actor] [scene]\n"
                          "  --async-min-nnz counts F, G and H nonzeros across all rounds per frame.\n"
                          "  Zero requests overlap for every solve with a separate compute family.");
                std::exit(0);
            } else if (!a.starts_with('-')) {
                c.scene = a;
            } else {
                throw std::invalid_argument("unknown argument: " + a);
            }
        }
        if (c.device < 0 || c.frames < 1 || c.k_rounds < 1 || c.width < 16 || c.height < 16)
            throw std::invalid_argument("invalid CLI numeric parameters");
        return c;
    }

    double median(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
    }

    double p95(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::ceil(0.95 * v.size())) - 1);
        return v[idx];
    }

    void write_ppm_rgba(const fs::path& path, const std::vector<float>& rgba, int w, int h) {
        std::vector<uint8_t> bytes(static_cast<size_t>(w) * h * 3);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            for (int c = 0; c < 3; ++c) {
                float x = std::max(0.0f, rgba[4 * i + c]);
                float tm = x / (1.0f + x);
                float s = std::pow(std::clamp(tm, 0.0f, 1.0f), 1.0f / 2.2f);
                bytes[3 * i + c] = static_cast<uint8_t>(std::lround(s * 255.0f));
            }
        }
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path.string());
        f << "P6\n" << w << ' ' << h << "\n255\n";
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    GpuCamera make_frame_camera(const std::string& scene, const GpuScene& gpu, const GpuCamera& default_cam,
                                int w, int h, float t) {
        if (scene == "workshop") {
            const float dx = -0.18f + 0.36f * t;
            const float dy = 0.04f * std::sin(t * std::numbers::pi_v<float>);
            Camera c = look_at({-0.32f + dx, 1.34f + dy, 1.91f}, {-0.22f + 0.12f * dx, 0.76f, -0.77f}, 80.0f, w, h);
            return make_gpu_camera(c, gpu.info.scene_radius);
        }
        if (scene == "enclosure") {
            const float dx = -0.16f + 0.32f * t;
            Camera c = look_at({dx, 1.15f, 2.13f}, {0.0f, 0.56f, 0.26f}, 94.0f, w, h);
            return make_gpu_camera(c, gpu.info.scene_radius);
        }
        GpuCamera cam = default_cam;
        const float shift = (-0.015f + 0.030f * t) * gpu.info.scene_radius;
        for (int k = 0; k < 3; ++k) cam.eye[k] += shift * cam.right[k];
        return cam;
    }

    ActorPose make_actor_pose(const std::string& scene, float t) {
        const bool shop = (scene == "workshop");
        const float x = shop ? -1.68f + 3.04f * t : -1.09f + 2.18f * t;
        const float phase = t * (shop ? 13.0f : 9.0f) * std::numbers::pi_v<float>;
        if (!shop) return {x, 0.0f, 0.39f, 0.71f, 0.055f, phase, 1.0f};
        const float u = std::clamp((x - 0.91f) / 0.45f, 0.0f, 1.0f);
        return {x, 0.0f, -1.035f + 0.46f * u * u * (3.0f - 2.0f * u), 0.64f,
                std::atan(6.13f * u * (1.0f - u)), phase, 0.68f};
    }

}  // namespace

int main(int argc, char** argv) try {
    const Cli cli = parse_cli(argc, argv);
    if (cli.validation) {
        setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        setenv("VK_LAYER_ENABLES", "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", 1);
    }

    ContextConfig cfg;
    cfg.device_index = cli.device;
    cfg.enable_validation = cli.validation;
    cfg.request_async_compute = true;
    VkContext ctx(cfg);
    std::printf("[vk_hybrid_realtime] GPU=%s (device %d) validation=%d source=%s %dx%d frames=%d k=%d g=%d\n",
                ctx.features().device_name.c_str(), cli.device, cli.validation ? 1 : 0,
                cli.snapshot.empty() ? cli.scene.c_str() : "snapshot",
                cli.width, cli.height, cli.frames, cli.k_rounds, cli.g);

    // RAII owners ensure zero Vulkan leaks even if an exception is thrown.
    struct LiveOwner {
        const VkContext& ctx;
        GpuScene scene{};
        GpuCellAssetTable assets{};
        GpuTransportLinks links{};
        GpuFlightField field{};
        bool active = false;
        explicit LiveOwner(const VkContext& c) : ctx(c) {}
        ~LiveOwner() {
            if (!active) return;
            destroy_flight_field(ctx, field);
            destroy_transport_links(ctx, links);
            destroy_cell_assets(ctx, assets);
            destroy_scene(ctx, scene);
        }
    };

    struct RasterOwner {
        const RasterizerGpu& raster;
        GpuVisibilityBuffer vis{};
        GpuCellLightMask mask{};
        explicit RasterOwner(const RasterizerGpu& r) : raster(r) {}
        ~RasterOwner() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_visibility_buffer(vis);
        }
    };

    // Load either an offline snapshot or build a live frame once.
    FrameSnapshot snap;
    std::unique_ptr<SnapshotGpu> snap_gpu;
    setup::ReadFrame live_rf;
    LiveOwner live(ctx);
    GpuCamera default_cam{};
    const AssembledScene* assembled = nullptr;
    const GpuScene* base_scene = nullptr;
    const GpuCellAssetTable* base_assets = nullptr;
    const GpuTransportLinks* base_links = nullptr;
    const GpuFlightField* base_field = nullptr;
    std::vector<DynamicSource> dyn_sources;
    std::string scene_name = cli.scene;

    if (!cli.snapshot.empty()) {
        snap = load_snapshot(cli.snapshot);
        scene_name = snap.name;
        snap_gpu = std::make_unique<SnapshotGpu>(ctx);
        upload_snapshot(*snap_gpu, snap, SnapshotStage::Solve, /*fp16=*/true);
        {
            SnapshotGpu view(ctx);
            upload_snapshot(view, snap, SnapshotStage::Read, /*fp16=*/true);
            std::swap(snap_gpu->scene, view.scene);
            std::swap(snap_gpu->field, view.field);
        }
        assembled = &snap.transport;
        base_scene = &snap_gpu->scene;
        base_assets = &snap_gpu->assets;
        base_links = &snap_gpu->links;
        base_field = &snap_gpu->field;
        default_cam = snap.camera;
        dyn_sources = collect_sources(snap.source, snap.laid_in);
        std::printf("[vk_hybrid_realtime] Loaded snapshot '%s' (%dx%d, tris=%u, cells=%u, lights=%u/%u/%u)\n",
                    scene_name.c_str(), cli.width, cli.height, base_scene->info.triangle_count,
                    base_scene->info.cell_count, base_scene->info.area_light_count,
                    base_scene->info.spot_lamp_count, base_scene->info.point_lamp_count);
    } else {
        const auto rk = setup::make_read_keys({{"reader", "flight"},
                                               {"read", "lookup"},
                                               {"n", std::to_string(cli.n)},
                                               {"K", std::to_string(cli.k)},
                                               {"g", std::to_string(cli.g)},
                                               {"reps", "1"}});
        setup::build_read_frame(live_rf, cli.scene, cli.width, cli.height, rk, false, true);
        const auto& frame = *live_rf.frame;
        const auto& a = frame.scene();
        const auto& prod = frame.products;
        const auto* relation =
            prod.has(product::KEPT_RELATION) ? &prod.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
        live.active = true;
        live.scene = upload_scene(ctx, *live_rf.scene, &a, &live_rf.carrier());
        live.assets = upload_cell_assets(ctx, frame.operators(), a, relation, /*pack_fp16=*/true);
        TransportBuilderGpu tbuilder(ctx, live.scene, a);
        tbuilder.run();
        live.links = tbuilder.build_solver_links(a, relation, /*fp16=*/true);
        live.field = upload_flight_field(ctx, *live_rf.scene, live_rf.carrier(), a, frame.solution(),
                                         live_rf.complement.get(), live.scene);
        assembled = &a;
        base_scene = &live.scene;
        base_assets = &live.assets;
        base_links = &live.links;
        base_field = &live.field;
        default_cam = make_gpu_camera(live_rf.scene->camera, live.scene.info.scene_radius);
        dyn_sources = collect_sources(prod.get<std::vector<Colour>>(product::S),
                                      prod.get<std::vector<Colour>>(product::LAID_IN));
    }

    const int W = cli.width, H = cli.height;
    const bool use_actor = cli.actor_enabled && (scene_name == "workshop" || scene_name == "enclosure");

    // 1. Runtime U8 Operator Packing + Amortized Multi-Frame GI Solver
    const auto rounds = static_cast<uint32_t>(cli.k_rounds);
    const uint64_t nnz = uint64_t(base_assets->total_nnz) + base_links->g_nnz + base_links->h_nnz;
    // Compare per round to avoid overflowing the workload estimate on large inputs.
    const uint64_t min_per_round = cli.async_min_nnz / rounds + (cli.async_min_nnz % rounds != 0);
    const bool overlap = nnz >= min_per_round && ctx.async_queue() && ctx.async_queue_family() != ctx.queue_family();
    std::printf("[vk_hybrid_realtime] async_solve=%d nnz_per_round=%llu async_min_nnz=%llu "
                "graphics_family=%u compute_family=%u timestamp_ns=%g\n",
                int(overlap), static_cast<unsigned long long>(nnz), static_cast<unsigned long long>(cli.async_min_nnz),
                ctx.queue_family(), overlap ? ctx.async_queue_family() : ctx.queue_family(),
                ctx.features().timestamp_period_ns);
    GpuU8OperatorAssets u8_assets(ctx, *base_assets, *base_links);
    AmortizedSolverGpu amortized(u8_assets, /*group_count=*/1, dyn_sources, /*response_rounds=*/0);
    amortized.step_frame(64, DynamicLightScale{{Colour{1, 1, 1}}, false}, /*restart=*/true);
    (void)amortized.last_timing();
    amortized.attach_flight(*assembled, *base_scene, *base_field);
    std::printf("[vk_hybrid_realtime] U8 operator table: %.2f MiB (vs FP16 %.2f MiB)\n",
                u8_assets.vram_bytes() / (1024.0 * 1024.0),
                (base_assets->vram_bytes + base_links->vram_bytes) / (1024.0 * 1024.0));

    // Borrowed full GpuScene view: geometry/BLAS/TLAS from base_scene + live relit lamps/materials/sky from amortized.
    GpuScene live_view = *base_scene;
    {
        const GpuScene& fs = amortized.flight_scene();
        live_view.info_buf = fs.info_buf;
        live_view.materials = fs.materials;
        live_view.point_lamps = fs.point_lamps;
        live_view.spot_lamps = fs.spot_lamps;
        live_view.directional_lamps = fs.directional_lamps;
        live_view.sky_rgb = fs.sky_rgb;
    }

    // 2. Classic VkRenderPass Rasterizer + Cell Mask + Persistent FlightReaderGpu
    RasterizerGpu raster(ctx);
    RasterOwner ro(raster);
    ro.vis = raster.create_visibility_buffer(static_cast<uint32_t>(W), static_cast<uint32_t>(H));
    ro.mask = raster.build_cell_light_masks(live_view);
    FlightReaderGpu flight_reader(ctx);

    // Prime FlightReaderGpu once so its persistent device-local out_rgb_buf_ is allocated for zero-copy binding.
    GpuCamera cam0 = make_frame_camera(scene_name, live_view, default_cam, W, H, 0.0f);
    raster.render_camera_visibility(live_view, cam0, ro.vis);
    GpuReadOptions fopt;
    fopt.g = cli.g;
    fopt.reps = 1;
    fopt.download_rgb = false;
    fopt.use_wavefront = true;
    fopt.cell_light_mask = &ro.mask;
    fopt.use_cell_light_mask = (live_view.info.area_light_count > 0 && live_view.info.area_light_count <= 64);
    fopt.use_spot_shadow_cull = false;
    flight_reader.read(live_view, cam0, ro.vis, amortized.flight_field(), fopt);

    // 3. Dynamic Articulated/Deforming Actor Hybrid Layer (zero-copy bound to FlightReaderGpu output!)
    std::unique_ptr<HybridDynamicActorGpu> actor;
    if (use_actor) {
        actor = std::make_unique<HybridDynamicActorGpu>(ctx, live_view, ro.vis);
        actor->bind_flight(amortized.flight_field(), flight_reader.output_rgb_buffer());
    }

    // 4. Optional O(1) Many-Light ReSTIR DI
    std::unique_ptr<HybridRestirDiGpu> restir;
    if (cli.with_restir) {
        restir = std::make_unique<HybridRestirDiGpu>(ctx, live_view, ro.vis);
    }

    // 5. Real-Time Albedo-Demodulated SVGF + A-Trous Wavelet + YCoCg TAA Denoiser
    HybridDenoiserGpu denoiser(ctx);

    if (!cli.out_dir.empty()) fs::create_directories(cli.out_dir);

    std::vector<double> t_gi, t_vis, t_flight, t_actor, t_denoise, t_restir, t_total;
    GpuCamera prev_cam = cam0;
    PixelJitter prev_j = {0.0f, 0.0f};
    uint64_t bad_pixels = 0;

    // Warmup 4 frames then run full animated sequence.
    const int warmup = cli.validation ? 0 : 4;
    for (int step = -warmup; step < cli.frames; ++step) {
        const int f = std::max(0, step);
        const float u = cli.frames > 1 ? static_cast<float>(f) / static_cast<float>(cli.frames - 1) : 0.0f;

        // Dynamic light schedule:
        //   [0..19]: neutral full illumination (1.0, 1.0, 1.0)
        //   [20..39]: dramatic twilight cool-dim lighting (0.28, 0.58, 0.92)
        //   [40..59]: warm golden boost (1.15, 0.92, 0.65)
        Colour gain{1.0f, 1.0f, 1.0f};
        if (f >= cli.frames / 3 && f < (2 * cli.frames) / 3) gain = {0.28f, 0.58f, 0.92f};
        else if (f >= (2 * cli.frames) / 3) gain = {1.15f, 0.92f, 0.65f};

        const PixelJitter j = halton_jitter(static_cast<uint64_t>(f + 1));
        const GpuCamera cam = make_frame_camera(scene_name, live_view, default_cam, W, H, u);
        const GpuCamera clip_cam = jitter_visibility_camera(cam, j);
        const GpuCamera ray_cam = jitter_flight_camera(cam, j);

        double vis_ms = 0.0, restir_ms = 0.0;
        auto draw_room = [&] {
            // Room visibility reads static geometry. Standalone DI uses the
            // fixed proposal table and material reflectance, independent of GI.
            vis_ms = raster.render_camera_visibility(live_view, clip_cam, ro.vis);
            if (restir) {
                HybridRestirOptions ropt;
                ropt.candidates = 16;
                ropt.adaptive_candidates = true;
                ropt.neighbors = 3;
                ropt.spatial_passes = 1;
                ropt.seed = 11u + static_cast<uint32_t>(f);
                ropt.reset_history = (step <= 0);
                ropt.download_rgb = false;
                restir_ms = restir->render(clip_cam, ropt).total_ms;
            }
        };
        const DynamicLightScale lights{{gain}, false};
        if (overlap) {
            amortized.step_with_graphics(rounds, lights, draw_room);
        } else {
            amortized.step_frame(rounds, lights);
            draw_room();
        }

        fopt.stream = 11ull + static_cast<uint64_t>(f) * 131ull;
        const auto fres = flight_reader.read(live_view, ray_cam, ro.vis, amortized.flight_field(), fopt);

        // Flight already waits on the graphics queue after patch publication.
        const FrameGpuTimes gi_ms = amortized.last_timing();
        double actor_ms = 0.0;
        if (use_actor) {
            const ActorPose pose = make_actor_pose(scene_name, u);
            auto scopes = actor->render(clip_cam, pose, /*reset_history=*/(step <= 0));
            for (const auto& s : scopes) {
                if (s.name == "total_dynamic_actor_overhead_ms" || s.name == "total" || s.name == "actor_total") {
                    actor_ms = s.milliseconds;
                    break;
                }
            }
            if (actor_ms == 0.0) {
                for (const auto& s : scopes) actor_ms += s.milliseconds;
            }
        }

        HybridDenoiserInput din{
            live_view,
            ro.vis,
            use_actor ? actor->output() : flight_reader.output_rgb_buffer(),
            cam,
            prev_cam,
            j,
            prev_j,
            use_actor ? &actor->motion() : nullptr,
            nullptr,
            use_actor,
        };
        HybridDenoiserOptions dopt;
        dopt.atrous_passes = 3;
        dopt.reset_history = (step <= 0);
        const HybridDenoiserTimings dm = denoiser.run(din, dopt);

        prev_cam = cam;
        prev_j = j;

        if (step >= 0) {
            const double gi_tot = gi_ms.solve_step_gpu_ms + gi_ms.patch_update_gpu_ms;
            const double frame_tot = gi_tot + vis_ms + fres.flight_gpu_ms + actor_ms + dm.total_ms();
            t_gi.push_back(gi_tot);
            t_vis.push_back(vis_ms);
            t_flight.push_back(fres.flight_gpu_ms);
            t_actor.push_back(actor_ms);
            t_denoise.push_back(dm.total_ms());
            if (restir) t_restir.push_back(restir_ms);
            t_total.push_back(frame_tot);

            // Save keyframes & check NaN/Inf on sampled frames.
            const bool keyframe = (f == 0 || f == 15 || f == 22 || f == 35 || f == 45 || f == cli.frames - 1);
            if (keyframe) {
                std::vector<float> rgba(static_cast<size_t>(W) * H * 4);
                ctx.download_buffer(denoiser.buffers().rgba, rgba.data(), rgba.size() * sizeof(float));
                for (float v : rgba) {
                    if (!std::isfinite(v) || v < -1e-4f) ++bad_pixels;
                }
                if (!cli.out_dir.empty()) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%s_frame_%02d.ppm", scene_name.c_str(), f);
                    write_ppm_rgba(cli.out_dir / buf, rgba, W, H);
                }
            }
        }
    }

    const double med_gi = median(t_gi);
    const double med_vis = median(t_vis);
    const double med_flight = median(t_flight);
    const double med_actor = median(t_actor);
    const double med_denoise = median(t_denoise);
    const double med_total = median(t_total);
    const double p95_total = p95(t_total);

    std::printf("[vk_hybrid_realtime] === Hybrid pass timings (%s, %d frames, GPU %d) ===\n", scene_name.c_str(),
                cli.frames, cli.device);
    std::printf("  Amortized U8 GI (k=%d + patch) : %7.3f ms\n", cli.k_rounds, med_gi);
    std::printf("  Classic VkRenderPass Room Vis  : %7.3f ms\n", med_vis);
    std::printf("  Flight Readout (g=%d)           : %7.3f ms\n", cli.g, med_flight);
    std::printf("  Dynamic Actor (deform+BLAS+GI) : %7.3f ms\n", med_actor);
    std::printf("  SVGF + 3-pass A-Trous + TAA    : %7.3f ms\n", med_denoise);
    if (restir) {
        std::printf("  [Standalone] ReSTIR DI (O(1))  : %7.3f ms\n", median(t_restir));
    }
    std::printf("  TOTAL unified pass sum (no DI) : %7.3f ms | p95=%.3f ms | NaN/neg=%llu\n", med_total, p95_total,
                static_cast<unsigned long long>(bad_pixels));

    if (bad_pixels != 0) throw std::runtime_error("non-finite or negative pixels detected");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[vk_hybrid_realtime] FAIL: %s\n", e.what());
    return 1;
}
