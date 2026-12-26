// Option 2 on Vulkan 1.3. Each camera drives the region TLAS and active-cell solver
// on the same gaze::World. hand_to_read supplies the complement for GPU Flight.
// --cpu-gaze selects the reference solve. --cpu-ref also runs the reference Flight reader.
// Give each run a different --tag with --dump-gaze to compare coverage and fields.
//
// Usage:
//   vk_render_gaze [--device N] [--quality fast|normal|fine] [--g G] [--reps R] [--out DIR] [--cpu-ref]
//                  [--then-cam EX,EY,EZ,TX,TY,TZ,FOV]... [--validation] [--bench-iters N] [--tag TAG]
//                  [--n N] [--K K] [--no-spot-shadow] [--no-cell-mask] [--cpu-gaze] [--bench-look]
//                  [--dump-gaze] SCENE WIDTH HEIGHT

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "bolt/backend/gaze/gaze.hpp"
#include "bolt/backend/gaze/look.hpp"
#include "bolt/backend/gaze/world.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/real.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/gaze_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

#include "../common/camera_key.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"
#include "../common/read_keys.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    constexpr const char* USAGE =
        "vk_render_gaze [--device N] [--quality fast|normal|fine] [--g G] [--reps R] [--out DIR] [--cpu-ref] "
        "[--then-cam EX,EY,EZ,TX,TY,TZ,FOV]... [--validation] [--bench-iters N] [--tag TAG] [--n N] [--K K] "
        "[--no-spot-shadow] [--no-cell-mask] [--cpu-gaze] [--bench-look] [--dump-gaze] SCENE WIDTH HEIGHT";

    double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    struct Cli {
        int device_index = -1;
        std::string quality = "normal";
        int g_samples = 2;
        int reps = 1;
        std::string out_dir = BOLT_OUT_DIR;
        std::string tag;
        bool cpu_ref = false;
        bool cpu_gaze = false, bench_look = false, dump_gaze = false;
        bool validation = false;
        bool spot_shadow = true;
        bool cell_mask = true;
        int bench_iters = 5;
        int n_bins = 0, k_bins = 0;
        std::vector<std::string> then_cams;
        std::vector<std::string> pos;
    };

    bool valid_cam_spec(const std::string& spec) {
        std::vector<std::string> toks;
        std::string cur;
        for (char c : spec) {
            if (c == ',') {
                toks.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        toks.push_back(cur);
        if (toks.size() < 7) {
            return false;
        }
        for (int k = 0; k < 7; ++k) {
            if (toks[static_cast<size_t>(k)].empty()) {
                return false;
            }
            char* end = nullptr;
            const Real v = parse_real(toks[static_cast<size_t>(k)].c_str(), &end);
            if (end == toks[static_cast<size_t>(k)].c_str() || *end != '\0' || !std::isfinite(v)) {
                return false;
            }
        }
        return true;
    }

    bool parse_cli(int argc, char** argv, Cli& cli) {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            std::string inline_val;
            bool has_inline = false;
            if (a.rfind("--", 0) == 0) {
                const size_t eq = a.find('=');
                if (eq != std::string::npos) {
                    inline_val = a.substr(eq + 1);
                    a = a.substr(0, eq);
                    has_inline = true;
                }
            }
            const auto val = [&](const char* /*name*/) -> std::string {
                if (has_inline) {
                    return inline_val;
                }
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for option " + a);
                }
                return argv[++i];
            };
            if (a == "--device") {
                cli.device_index = std::atoi(val("--device").c_str());
            } else if (a == "--quality") {
                cli.quality = val("--quality");
            } else if (a == "--g") {
                cli.g_samples = std::atoi(val("--g").c_str());
            } else if (a == "--reps") {
                cli.reps = std::atoi(val("--reps").c_str());
            } else if (a == "--out") {
                cli.out_dir = val("--out");
            } else if (a == "--tag") {
                cli.tag = val("--tag");
            } else if (a == "--bench-iters") {
                cli.bench_iters = std::max(1, std::atoi(val("--bench-iters").c_str()));
            } else if (a == "--n") {
                cli.n_bins = std::atoi(val("--n").c_str());
            } else if (a == "--K") {
                cli.k_bins = std::atoi(val("--K").c_str());
            } else if (a == "--then-cam") {
                const std::string spec = val("--then-cam");
                if (!valid_cam_spec(spec)) {
                    std::fprintf(stderr, "Invalid --then-cam '%s' (want EX,EY,EZ,TX,TY,TZ,FOV)\n", spec.c_str());
                    return false;
                }
                cli.then_cams.push_back(spec);
            } else if (a == "--cpu-gaze") {
                cli.cpu_gaze = true;
            } else if (a == "--bench-look") {
                cli.bench_look = true;
            } else if (a == "--dump-gaze") {
                cli.dump_gaze = true;
            } else if (a == "--cpu-ref") {
                cli.cpu_ref = true;
            } else if (a == "--validation") {
                cli.validation = true;
            } else if (a == "--no-spot-shadow") {
                cli.spot_shadow = false;
            } else if (a == "--no-cell-mask") {
                cli.cell_mask = false;
            } else if (a == "-h" || a == "--help") {
                std::printf("Usage: %s\n", USAGE);
                std::exit(0);
            } else if (a.rfind("-", 0) == 0) {
                std::fprintf(stderr, "Unknown option %s\nUsage: %s\n", a.c_str(), USAGE);
                return false;
            } else {
                cli.pos.push_back(a);
            }
        }
        if (cli.pos.size() != 3) {
            std::fprintf(stderr, "Usage: %s\n", USAGE);
            return false;
        }
        if (cli.quality != "fast" && cli.quality != "normal" && cli.quality != "fine") {
            std::fprintf(stderr, "Invalid --quality '%s' (want fast|normal|fine)\n", cli.quality.c_str());
            return false;
        }
        return true;
    }

    gaze::GazeCounts make_gaze_counts(const std::string& quality, std::uint64_t stream) {
        gaze::GazeCounts c{};
        c.price = Real(10);
        c.line_price = Real(0.1);
        if (quality == "fast") {
            c.held_most = Real(0.03);
        } else if (quality == "normal") {
            c.held_most = Real(0.01);
        } else {
            c.held_most = Real(0.003);
            c.line_price = Real(0.01);
        }
        c.max_tries = 256;
        c.beam_degrees = Real(1);
        c.beam_side = 4;
        c.look_side = 4;
        c.look_points = 2;
        c.source_price = Real(1e-2);
        c.lamp_share = Real(0.25);
        c.line_steps = 256;
        c.branch_target = Real(0.03);
        c.max_waves = 1000;
        c.still_waves = 2;
        c.history = true;
        c.unfound_directions = 256;
        c.stream = stream;
        return c;
    }

    struct ImageStats {
        double mean = 0.0;
        float min_v = 0.0f;
        float max_v = 0.0f;
        size_t nan_count = 0;
        size_t inf_count = 0;
        size_t neg_count = 0;
    };

    ImageStats compute_stats_f(const std::vector<float>& img) {
        ImageStats s{};
        if (img.empty()) {
            return s;
        }
        s.min_v = std::numeric_limits<float>::max();
        s.max_v = std::numeric_limits<float>::lowest();
        double sum = 0.0;
        for (float v : img) {
            if (std::isnan(v)) {
                ++s.nan_count;
                continue;
            }
            if (std::isinf(v)) {
                ++s.inf_count;
                continue;
            }
            if (v < 0.0f) {
                ++s.neg_count;
            }
            s.min_v = std::min(s.min_v, v);
            s.max_v = std::max(s.max_v, v);
            sum += static_cast<double>(v);
        }
        const double finite_n = static_cast<double>(img.size() - s.nan_count - s.inf_count);
        s.mean = finite_n > 0.0 ? sum / finite_n : 0.0;
        return s;
    }

    ImageStats compute_stats_real(const std::vector<Real>& img) {
        ImageStats s{};
        if (img.empty()) {
            return s;
        }
        s.min_v = std::numeric_limits<float>::max();
        s.max_v = std::numeric_limits<float>::lowest();
        double sum = 0.0;
        for (Real rv : img) {
            const float v = static_cast<float>(rv);
            if (std::isnan(v)) {
                ++s.nan_count;
                continue;
            }
            if (std::isinf(v)) {
                ++s.inf_count;
                continue;
            }
            if (v < 0.0f) {
                ++s.neg_count;
            }
            s.min_v = std::min(s.min_v, v);
            s.max_v = std::max(s.max_v, v);
            sum += static_cast<double>(v);
        }
        const double finite_n = static_cast<double>(img.size() - s.nan_count - s.inf_count);
        s.mean = finite_n > 0.0 ? sum / finite_n : 0.0;
        return s;
    }

    struct CompareMetrics {
        double cpu_mean = 0.0;
        double gpu_mean = 0.0;
        double rel_mean_err = 0.0;
        double pixel_mae = 0.0;
        double pixel_rmse = 0.0;
        double block8_rel = 0.0;
    };

    CompareMetrics compare_rgb(const std::vector<float>& gpu, const std::vector<Real>& cpu, int w, int h) {
        CompareMetrics m{};
        const size_t n = std::min(gpu.size(), cpu.size());
        if (n == 0) {
            return m;
        }
        double sum_g = 0.0, sum_c = 0.0, sq = 0.0, ab = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(gpu[i]);
            const double c = static_cast<double>(cpu[i]);
            sum_g += g;
            sum_c += c;
            const double d = g - c;
            sq += d * d;
            ab += std::fabs(d);
        }
        m.gpu_mean = sum_g / static_cast<double>(n);
        m.cpu_mean = sum_c / static_cast<double>(n);
        m.rel_mean_err = m.cpu_mean > 1e-12 ? std::fabs(m.gpu_mean - m.cpu_mean) / m.cpu_mean : 0.0;
        m.pixel_rmse = std::sqrt(sq / static_cast<double>(n));
        m.pixel_mae = ab / static_cast<double>(n);

        const int bx_n = std::max(1, w / 8);
        const int by_n = std::max(1, h / 8);
        double b_sq = 0.0, b_ref2 = 0.0;
        for (int by = 0; by < by_n; ++by) {
            for (int bx = 0; bx < bx_n; ++bx) {
                double bg[3] = {0.0, 0.0, 0.0};
                double bc[3] = {0.0, 0.0, 0.0};
                int pix = 0;
                for (int dy = 0; dy < 8 && by * 8 + dy < h; ++dy) {
                    for (int dx = 0; dx < 8 && bx * 8 + dx < w; ++dx) {
                        const size_t idx = (static_cast<size_t>(by * 8 + dy) * static_cast<size_t>(w) +
                                            static_cast<size_t>(bx * 8 + dx)) *
                                           3u;
                        for (int ch = 0; ch < 3; ++ch) {
                            bg[ch] += static_cast<double>(gpu[idx + static_cast<size_t>(ch)]);
                            bc[ch] += static_cast<double>(cpu[idx + static_cast<size_t>(ch)]);
                        }
                        ++pix;
                    }
                }
                if (pix > 0) {
                    for (int ch = 0; ch < 3; ++ch) {
                        bg[ch] /= static_cast<double>(pix);
                        bc[ch] /= static_cast<double>(pix);
                        const double d = bg[ch] - bc[ch];
                        b_sq += d * d;
                        b_ref2 += bc[ch] * bc[ch];
                    }
                }
            }
        }
        m.block8_rel = b_ref2 > 0.0 ? std::sqrt(b_sq / b_ref2) : 0.0;
        return m;
    }

    double median_of(std::vector<double> v) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    Camera camera_of_spec(const std::string& spec, int w, int h) {
        Scene tmp;
        apply_camera_key(tmp, spec, w, h);
        return tmp.camera;
    }

    // Stable order across independent runs, even if cells joined in different waves. Include the
    // open mask so that a missing complement and a zero irradiance cannot compare equal.
    void dump_gaze(const std::string& base, const gaze::Frame& frame, const gaze::Handed& handed) {
        std::vector<int32_t> cells, faces, ports, layout;
        std::vector<Real> light, apart, complement;
        for (const auto& f : frame.region.asked) {
            faces.insert(faces.end(), {f.cell, f.face});
        }
        for (const auto& [p, row] : frame.region.relations) {
            ports.insert(ports.end(), {p.cell, p.entry});
        }
        const auto append = [&](auto& dest, const auto& values) {
            layout.push_back(static_cast<int32_t>(values.size()));
            for (const auto& v : values) {
                dest.insert(dest.end(), {v.x, v.y, v.z});
            }
        };
        for (const auto& [id, wave] : frame.region.joined) {
            cells.push_back(id);
            const auto at = frame.light.cells.find(id);
            layout.push_back(at != frame.light.cells.end());
            if (at != frame.light.cells.end()) {
                const auto& l = at->second;
                append(light, l.in);
                append(light, l.out);
                append(light, l.through);
                for (const auto& set : l.sets) {
                    append(light, set);
                }
                for (const auto& h : l.apart) {
                    append(apart, h);
                }
            }
            const auto& c = handed.complement.cells.at(id);
            append(complement, c.arriving);
            append(complement, c.slopes);
            append(complement, c.leaving);
            layout.push_back(c.given);
            layout.insert(layout.end(), c.open.begin(), c.open.end());
        }
        write_npy(base + "_cells.npy", cells);
        write_npy(base + "_faces.npy", faces);
        write_npy(base + "_ports.npy", ports);
        write_npy(base + "_layout.npy", layout);
        write_npy(base + "_light.npy", light);
        write_npy(base + "_apart.npy", apart);
        write_npy(base + "_complement.npy", complement);
    }

    void print_look_report(int view, const vk::GazeLookParityReport& r) {
        std::printf("[vk_render_gaze] GazeLookGpu Region-TLAS (view %d): active_cells=%llu active_faces=%llu "
                    "(sampled=%llu, asked_faces=%llu) rays=%llu (gpu hit=%llu sky=%llu | cpu hit=%llu sky=%llu)\n",
                    view, static_cast<unsigned long long>(r.active_cells),
                    static_cast<unsigned long long>(r.active_faces_total),
                    static_cast<unsigned long long>(r.active_faces_sampled),
                    static_cast<unsigned long long>(r.asked_faces_total), static_cast<unsigned long long>(r.rays),
                    static_cast<unsigned long long>(r.hit_rays_gpu), static_cast<unsigned long long>(r.sky_rays_gpu),
                    static_cast<unsigned long long>(r.hit_rays_cpu), static_cast<unsigned long long>(r.sky_rays_cpu));
        std::printf("[vk_render_gaze]   Region-TLAS ray parity vs CPU first_region: face+sky=%.5f%% cell+sky=%.5f%% | "
                    "hit_t rel err mean=%.3e max=%.3e\n",
                    r.face_sky_parity_pct, r.cell_sky_parity_pct, r.mean_rel_t_err, r.max_rel_t_err);
        std::printf(
            "[vk_render_gaze]   Look speedup: GPU dispatch (TimestampProfiler med)=%.4f ms roundtrip=%.4f ms | "
            "CPU first_region serial=%.2f ms OpenMP=%.2f ms | speedup vs serial=%.1fx (dispatch) / %.1fx (roundtrip), "
            "vs OpenMP=%.1fx\n",
            r.gpu_dispatch_ms, r.gpu_roundtrip_ms, r.cpu_serial_ms, r.cpu_omp_ms, r.speedup_vs_serial_dispatch,
            r.speedup_vs_serial_roundtrip, r.speedup_vs_omp_dispatch);
        std::printf(
            "[vk_render_gaze]   vs gaze::look_seen (%llu/%llu asked faces, %llu in-entries, %llu shared skipped, %llu "
            "GPU rays, %ld CPU points): look_seen CPU=%.2f ms vs GPU=%.4f ms (%.1fx) | face-to-face mu L1 rel=%.4f%% "
            "sky rel err=%.4f%% | entry L1(mu)/nu mean=%.4f%% |sky|/nu mean=%.4f%% | GPU B1 closure rel=%.3e\n",
            static_cast<unsigned long long>(r.ls_faces), static_cast<unsigned long long>(r.ls_asked_faces),
            static_cast<unsigned long long>(r.ls_entries), static_cast<unsigned long long>(r.ls_shared_entries_skipped),
            static_cast<unsigned long long>(r.ls_rays), r.ls_cpu_points, r.ls_cpu_ms, r.ls_gpu_dispatch_ms,
            r.ls_speedup_dispatch, 100.0 * r.ls_mu_face_l1_rel, 100.0 * r.ls_sky_rel_err, 100.0 * r.ls_entry_mu_l1_mean,
            100.0 * r.ls_entry_sky_l1_mean, r.ls_b1_rel_err);
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Cli cli;
    if (!parse_cli(argc, argv, cli)) {
        std::fprintf(stderr, "Usage: %s\n", USAGE);
        return 2;
    }
    const std::string scene_name = cli.pos[0];
    const int width = std::atoi(cli.pos[1].c_str());
    const int height = std::atoi(cli.pos[2].c_str());
    if (width <= 0 || height <= 0 || cli.g_samples < 1 || cli.reps < 1) {
        std::fprintf(stderr, "Invalid dimensions or sample counts: %dx%d g=%d reps=%d\n", width, height, cli.g_samples,
                     cli.reps);
        return 2;
    }
    std::filesystem::create_directories(cli.out_dir);

    vk::ContextConfig cfg{};
    cfg.device_index = cli.device_index;
    cfg.enable_validation = cli.validation;
    vk::VkContext ctx(cfg);
    std::printf("[vk_render_gaze] GPU: %s | Vulkan %u.%u.%u | ray_query=%d | validation=%d\n",
                ctx.features().device_name.c_str(), VK_API_VERSION_MAJOR(ctx.features().api_version),
                VK_API_VERSION_MINOR(ctx.features().api_version), VK_API_VERSION_PATCH(ctx.features().api_version),
                ctx.features().ray_query ? 1 : 0, cli.validation ? 1 : 0);

    // (a) Cut scene into UnifiedCells and build Gaze World (history = true for Flight complement).
    std::map<std::string, std::string> keys;
    keys["reader"] = "flight";
    keys["read"] = "lookup";
    keys["order"] = "0";
    keys["arrival"] = "connect";
    keys["lampdraws"] = "0";
    keys["g"] = std::to_string(cli.g_samples);
    keys["reps"] = std::to_string(cli.reps);
    keys["out"] = cli.out_dir;
    if (cli.n_bins > 0) {
        keys["n"] = std::to_string(cli.n_bins);
    }
    if (cli.k_bins > 0) {
        keys["K"] = std::to_string(cli.k_bins);
    }
    const setup::ReadKeys rk = setup::make_read_keys(keys);
    if (!setup::check_read_keys(rk, stderr, argv[0], USAGE)) {
        return 2;
    }

    setup::ReadFrame rf;
    setup::cut_cells(rf, scene_name, width, height, rk);
    if (!rf.scene) {
        std::fprintf(stderr, "[vk_render_gaze] failed to cut scene '%s'\n", scene_name.c_str());
        return 3;
    }

    FieldBuildCounts builder{};
    builder.l_p = static_cast<int>(rk.key("lp"));
    builder.l_d = static_cast<int>(rk.key("ld"));
    builder.max_events = rf.events;
    builder.stream = rf.stream;
    builder.further_lines = 256;
    builder.private_places = true;

    std::vector<const UnifiedCell*> cell_ptrs;
    cell_ptrs.reserve(rf.cells.size());
    for (const UnifiedCell& c : rf.cells) {
        cell_ptrs.push_back(&c);
    }
    const Carrier carrier(cell_ptrs);

    gaze::GazeCounts gaze_counts = make_gaze_counts(cli.quality, rf.stream);
    gaze::AssetStore store;
    const auto t_world0 = Clock::now();
    gaze::World world(carrier, builder, store);
    const double world_ms = ms_since(t_world0);

    // Upload GpuScene with Dual-TLAS once and keep alive across all views.
    vk::GpuScene gpu_scene = vk::upload_scene(ctx, *rf.scene, nullptr, &carrier);
    std::printf("[vk_render_gaze] Gaze World index built in %.2f ms (cells=%d, scene regions=%zu) | Scene GPU: tris=%u "
                "mats=%u cells=%u lights(area=%u pt=%u spot=%u dir=%u) region_faces=%zu VRAM=%.2f MiB | upload=%.2f ms "
                "BLAS=%.2f ms TLAS=%.2f ms\n",
                world_ms, carrier.count(), rf.scene->regions.size(), gpu_scene.info.triangle_count,
                gpu_scene.info.material_count, gpu_scene.info.cell_count, gpu_scene.info.area_light_count,
                gpu_scene.info.point_lamp_count, gpu_scene.info.spot_lamp_count, gpu_scene.info.directional_lamp_count,
                gpu_scene.host_region_faces.size(), static_cast<double>(gpu_scene.total_vram_bytes) / (1024.0 * 1024.0),
                gpu_scene.upload_ms, gpu_scene.blas_build_ms, gpu_scene.tlas_build_ms);

    vk::RasterizerGpu raster(ctx);
    vk::FlightReaderGpu flight_reader(ctx);
    std::unique_ptr<vk::GazeGpu> live;
    if (!cli.cpu_gaze) {
        live = std::make_unique<vk::GazeGpu>(ctx, gpu_scene, world);
    }
    vk::GpuVisibilityBuffer vis_buf =
        raster.create_visibility_buffer(static_cast<uint32_t>(width), static_cast<uint32_t>(height));

    vk::GpuSpotShadowMaps spot_maps{};
    double spot_map_ms = 0.0;
    if (cli.spot_shadow && gpu_scene.info.spot_lamp_count > 0) {
        spot_maps = raster.build_spot_shadow_maps(*rf.scene, gpu_scene, 512, &spot_map_ms);
    }
    vk::GpuCellLightMask cell_mask{};
    if (cli.cell_mask && gpu_scene.info.area_light_count > 0) {
        cell_mask = raster.build_cell_light_masks(gpu_scene);
    }
    std::printf("[vk_render_gaze] Shadow Cull GPU: spot_maps=%u (%.3f ms) | cell_masks=%u x %u lights "
                "(culled_pairs=%llu, %.3f ms)\n",
                spot_maps.spot_count, spot_map_ms, cell_mask.cell_count, cell_mask.area_light_count,
                static_cast<unsigned long long>(cell_mask.culled_pair_count), cell_mask.build_ms);
    std::fflush(stdout);

    vk::GazeLookBenchOptions look_opts{};
    look_opts.bench_iters = 20;
    look_opts.bench_reps = 3;

    std::vector<double> view_solve_ms, view_total_build_ms, view_flight_read_ms;
    std::set<int> prev_solve_cells;
    bool worst_faults = false, any_low_look_parity = false;

    const size_t num_views = 1 + cli.then_cams.size();
    for (size_t view = 0; view < num_views; ++view) {
        const std::string view_label = view == 0 ? "view 0" : ("view " + std::to_string(view));
        Camera cam = view == 0 ? rf.scene->camera : camera_of_spec(cli.then_cams[view - 1], width, height);
        cam.width = width;
        cam.height = height;
        const CarryCamera carry_cam = view == 0 ? rf.camera : carry_camera(cam);
        const Vec3 target = cam.eye + cam.forward;
        std::printf("\n=== %s (%s): eye=(%.4f, %.4f, %.4f) dir_target=(%.4f, %.4f, %.4f) ===\n", view_label.c_str(),
                    view == 0 ? "initial" : cli.then_cams[view - 1].c_str(), static_cast<double>(cam.eye.x),
                    static_cast<double>(cam.eye.y), static_cast<double>(cam.eye.z), static_cast<double>(target.x),
                    static_cast<double>(target.y), static_cast<double>(target.z));

        std::vector<int> held_vec = world.held();
        std::set<int> held_before(held_vec.begin(), held_vec.end());
        const long assets_before = world.counts().assets;

        // (b) Gaze solve_from on the SAME gaze::World (reusing already-built cell assets).
        gaze_counts.hooks = live ? live->begin_view() : nullptr;
        const auto t_solve0 = Clock::now();
        gaze::Frame frame = gaze::solve_from(world, carry_cam, gaze_counts);
        const double solve_ms = ms_since(t_solve0);
        view_solve_ms.push_back(solve_ms);

        // (c) hand_to_read -> Gaze Handed (scene, solution, complement, bound).
        const auto t_hand0 = Clock::now();
        gaze::Handed handed = gaze::hand_to_read(world, frame);
        const double hand_ms = ms_since(t_hand0);
        view_total_build_ms.push_back(solve_ms + hand_ms);

        size_t assets_reused_active = 0, overlap_prev = 0;
        std::set<int> now_solve_cells;
        for (const int c : frame.region.cells) {
            if (held_before.count(c) > 0) {
                ++assets_reused_active;
            }
            if (view > 0 && prev_solve_cells.count(c) > 0) {
                ++overlap_prev;
            }
            now_solve_cells.insert(c);
        }
        const double solve_from_s = static_cast<double>(frame.seconds.measure + frame.seconds.region +
                                                        frame.seconds.sources + frame.seconds.light);
        std::printf(
            "[vk_render_gaze] %s solve: total wall=%.3f ms (sum=%.3f ms: measure=%.1f region=%.1f sources=%.1f "
            "light=%.1f ms) | "
            "active cells=%zu (reused assets=%zu [%.1f%%], overlap prev view=%zu, new assets made=%ld, held "
            "before=%zu) "
            "| waves=%d entries rel=%zu | hand_to_read=%.2f ms | build_total=%.2f ms\n",
            view_label.c_str(), solve_ms, 1000.0 * solve_from_s, static_cast<double>(1000.0 * frame.seconds.measure),
            static_cast<double>(1000.0 * frame.seconds.region), static_cast<double>(1000.0 * frame.seconds.sources),
            static_cast<double>(1000.0 * frame.seconds.light), frame.region.cells.size(), assets_reused_active,
            frame.region.cells.empty()
                ? 0.0
                : 100.0 * static_cast<double>(assets_reused_active) / static_cast<double>(frame.region.cells.size()),
            overlap_prev, static_cast<long>(world.counts().assets - assets_before), held_before.size(),
            frame.region.waves, frame.region.relations.size(), hand_ms, solve_ms + hand_ms);
        if (live) {
            const auto& s = live->stats();
            std::printf("[vk_render_gaze] %s live look: rays=%llu batches=%llu shared_rows=%llu reused_rows=%llu "
                        "CPU_edge_rows=%llu dispatch=%.3f ms wall=%.2f ms | drive=%s rounds=%d F_nnz=%llu "
                        "links_nnz=%llu reused_F=%d build=%.2f ms solve_gpu=%.3f ms\n",
                        view_label.c_str(), static_cast<unsigned long long>(s.rays),
                        static_cast<unsigned long long>(s.batches), static_cast<unsigned long long>(s.shared),
                        static_cast<unsigned long long>(s.reused), static_cast<unsigned long long>(s.retried),
                        s.trace_ms, s.look_wall_ms, s.rounds ? "GPU" : "CPU", s.rounds,
                        static_cast<unsigned long long>(s.cell_nnz), static_cast<unsigned long long>(s.link_nnz),
                        int(s.reused_operators), s.build_ms, s.solve_ms);
        }
        if (view == 0) {
            std::printf("%s", gaze::report(world, frame).c_str());
        }
        std::fflush(stdout);

        std::vector<const UnifiedCell*> given = cell_ptrs;
        for (size_t k = 0; k < frame.region.cells.size(); ++k) {
            given[static_cast<size_t>(frame.region.cells[k])] = &handed.bound[k];
        }
        for (const auto& [c, cell] : handed.passed) {
            given[static_cast<std::size_t>(c)] = &cell;
        }
        Carrier read_carrier(given);

        // Keep the synthetic microbenchmark out of both paths unless explicitly requested.
        if (cli.bench_look) {
            vk::GazeLookGpu gaze_look(ctx);
            const auto look_rep = vk::benchmark_gaze_look(gaze_look, gpu_scene, world, frame, gaze_counts, look_opts);
            print_look_report(static_cast<int>(view), look_rep);
            if (look_rep.rays > 0 && look_rep.face_sky_parity_pct < 99.9) {
                any_low_look_parity = true;
            }
        }

        // (e) Upload Gaze Handed::complement + active-cell field, Classic VkRenderPass Vis + GPU Flight Readout.
        const auto t_ff0 = Clock::now();
        vk::GpuFlightField flight_field = vk::upload_flight_field(ctx, *rf.scene, read_carrier, handed.scene,
                                                                  handed.solution, &handed.complement, gpu_scene);
        const double ff_upload_ms = ms_since(t_ff0);
        const vk::GpuCamera gpu_cam = vk::make_gpu_camera(cam, gpu_scene.info.scene_radius);

        vk::GpuReadOptions read_opts{};
        read_opts.g = cli.g_samples;
        read_opts.reps = cli.reps;
        read_opts.max_sharp_bounces = 16;
        read_opts.stream = rf.stream;
        read_opts.use_complement = true;
        read_opts.use_wavefront = true;
        read_opts.spot_shadow_maps = spot_maps.spot_count > 0 ? &spot_maps : nullptr;
        read_opts.cell_light_mask = cell_mask.cell_count > 0 ? &cell_mask : nullptr;
        read_opts.use_spot_shadow_cull = cli.spot_shadow && spot_maps.spot_count > 0;
        read_opts.use_cell_light_mask = cli.cell_mask && cell_mask.cell_count > 0;
        read_opts.download_rgb = false;

        (void)raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf);
        (void)flight_reader.read(gpu_scene, gpu_cam, vis_buf, flight_field, read_opts);
        const int iters = std::max(1, cli.bench_iters);
        std::vector<double> vis_times, flight_times, total_read_times;
        vk::GpuReadResult gpu_read{};
        for (int bi = 0; bi < iters; ++bi) {
            vk::GpuReadOptions bopts = read_opts;
            bopts.download_rgb = (bi == iters - 1);
            const double vms = raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf);
            vk::GpuReadResult r = flight_reader.read(gpu_scene, gpu_cam, vis_buf, flight_field, bopts);
            vis_times.push_back(vms);
            flight_times.push_back(r.flight_gpu_ms);
            total_read_times.push_back(r.total_read_gpu_ms);
            if (bopts.download_rgb) {
                gpu_read = std::move(r);
            }
        }
        const double vis_gpu_ms = median_of(vis_times);
        const double flight_gpu_ms = median_of(flight_times);
        const double total_read_gpu_ms = median_of(total_read_times);
        view_flight_read_ms.push_back(vis_gpu_ms + total_read_gpu_ms);
        std::printf("[vk_render_gaze] stages_ms mode=%s view=%zu measure=%.2f region=%.2f sources=%.2f "
                    "light=%.2f solve_from=%.2f hand_to_read=%.2f upload=%.2f vis=%.3f flight=%.3f vis+read=%.3f "
                    "cells=%zu faces=%zu rows=%zu\n",
                    cli.cpu_gaze ? "cpu" : "gpu", view, 1000 * frame.seconds.measure, 1000 * frame.seconds.region,
                    1000 * frame.seconds.sources, 1000 * frame.seconds.light, solve_ms, hand_ms, ff_upload_ms,
                    vis_gpu_ms, flight_gpu_ms, vis_gpu_ms + total_read_gpu_ms, frame.region.cells.size(),
                    frame.region.asked.size(), frame.region.relations.size());

        const ImageStats st = compute_stats_f(gpu_read.rgb);
        std::printf(
            "[vk_render_gaze] %s Flight Field GPU: patches=%u voxels=%u refs=%u VRAM=%.2f MiB (upload=%.2f ms) | "
            "Read GPU (%dx%d g=%d reps=%d spot_cull=%d cell_mask=%d): vis=%.3f ms flight=%.3f ms total_read=%.3f ms "
            "(%.1f FPS) | shadow_rays=%llu sharp_segs=%llu | mean=%.6f min=%.4f max=%.4f NaN=%zu Inf=%zu neg=%zu\n",
            view_label.c_str(), flight_field.total_patches, flight_field.total_grid_voxels,
            flight_field.total_grid_refs, static_cast<double>(flight_field.vram_bytes) / (1024.0 * 1024.0),
            ff_upload_ms, width, height, cli.g_samples, cli.reps, read_opts.use_spot_shadow_cull ? 1 : 0,
            read_opts.use_cell_light_mask ? 1 : 0, vis_gpu_ms, flight_gpu_ms, total_read_gpu_ms,
            1000.0 / std::max<double>(1.0e-3, vis_gpu_ms + total_read_gpu_ms),
            static_cast<unsigned long long>(gpu_read.shadow_rays_traced),
            static_cast<unsigned long long>(gpu_read.sharp_segments_traced), st.mean, st.min_v, st.max_v, st.nan_count,
            st.inf_count, st.neg_count);

        const std::string stem = std::filesystem::path(scene_name).stem().string();
        const std::string tag_part = cli.tag.empty() ? "" : ("_" + cli.tag);
        const std::string view_part = view == 0 ? "" : ("_v" + std::to_string(view));
        const std::string base = cli.out_dir + "/" + stem + "_vk_gaze" + tag_part + view_part;
        const std::vector<Real> gpu_real(gpu_read.rgb.begin(), gpu_read.rgb.end());
        write_picture(base, width, height, gpu_real);
        if (cli.dump_gaze) {
            dump_gaze(base, frame, handed);
        }
        std::printf("[vk_render_gaze] Wrote %s.npy and %s.ppm\n", base.c_str(), base.c_str());

        if (st.nan_count > 0 || st.inf_count > 0 || st.neg_count > 0) {
            worst_faults = true;
        }

        // (g) Optional CPU Flight reference on the same Gaze Handed frame.
        if (cli.cpu_ref) {
            ReadInputs inputs{};
            inputs.scene = &handed.scene;
            inputs.solution = &handed.solution;
            inputs.known = &handed.known;
            inputs.unanswered = &handed.unanswered;
            inputs.complement = &handed.complement;
            inputs.edge = rk.key("edge") != 0;
            inputs.patch_split = static_cast<int>(rk.key("patch"));

            ReadOptions ropts = setup::make_read_options(rf, rk);
            const auto t_cr0 = Clock::now();
            Reader reader(read_carrier, inputs, ropts);
            reader.build_gather(carry_cam);
            const double gather_ms = ms_since(t_cr0);
            LookupPicture pic = lookup_render(reader, read_carrier, carry_cam, static_cast<int>(rk.key("lat")),
                                              static_cast<int>(rk.key("reps")),
                                              rk.word("cammap") == "lines" ? PencilMode::LINES : PencilMode::RASTER);
            const double cpu_read_ms = ms_since(t_cr0);
            const CompareMetrics cm = compare_rgb(gpu_read.rgb, pic.mean, width, height);
            const ImageStats cst = compute_stats_real(pic.mean);
            const std::string cpu_base = cli.out_dir + "/" + stem + "_cpu_gaze" + tag_part + view_part;
            write_picture(cpu_base, width, height, pic.mean);
            std::printf(
                "[vk_render_gaze] %s CPU vs GPU Gaze Flight (%dx%d): cpu_mean=%.6f gpu_mean=%.6f rel_mean_err=%.2f%% | "
                "pixel_MAE=%.4f pixel_RMSE=%.4f | block8_rel=%.2f%% | cpu_read=%.1f ms (gather=%.1f ms) vs "
                "gpu_read=%.3f "
                "ms (%.1fx) | CPU NaN=%zu Inf=%zu neg=%zu | wrote %s.npy\n",
                view_label.c_str(), width, height, cm.cpu_mean, cm.gpu_mean, 100.0 * cm.rel_mean_err, cm.pixel_mae,
                cm.pixel_rmse, 100.0 * cm.block8_rel, cpu_read_ms, gather_ms, vis_gpu_ms + total_read_gpu_ms,
                cpu_read_ms / std::max<double>(1.0e-3, vis_gpu_ms + total_read_gpu_ms), cst.nan_count, cst.inf_count,
                cst.neg_count, cpu_base.c_str());
        }

        prev_solve_cells = std::move(now_solve_cells);
        vk::destroy_flight_field(ctx, flight_field);
        std::fflush(stdout);
    }

    if (num_views > 1) {
        std::printf("\n[vk_render_gaze] Incremental flythrough summary: View 0 build=%.2f ms (solve %.2f ms) -> ",
                    view_total_build_ms[0], view_solve_ms[0]);
        for (size_t v = 1; v < view_total_build_ms.size(); ++v) {
            std::printf("View %zu build=%.2f ms (solve %.2f ms, %.2fx vs View 0) GPU vis+read=%.3f ms  ", v,
                        view_total_build_ms[v], view_solve_ms[v],
                        view_total_build_ms[0] / std::max<double>(1.0e-3, view_total_build_ms[v]),
                        view_flight_read_ms[v]);
        }
        std::printf("\n");
    }

    live.reset();
    raster.destroy_cell_light_mask(cell_mask);
    raster.destroy_spot_shadow_maps(spot_maps);
    raster.destroy_visibility_buffer(vis_buf);
    vk::destroy_scene(ctx, gpu_scene);

    return (worst_faults || any_low_look_parity) ? 1 : 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
