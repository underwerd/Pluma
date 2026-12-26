// Freeze the live Flight frame once. Replay never enters the frontend or the CPU frame builder.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>

#include "bolt/io/npy.hpp"
#include "bolt/vulkan/snapshot_gpu.hpp"

#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    using Clock = std::chrono::steady_clock;
    namespace fs = std::filesystem;

    double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    struct Options {
        fs::path dump, replay, out;
        std::string scene, stage_name = "all";
        SnapshotStage stage = SnapshotStage::All;
        int width = 0, height = 0, device = 0, n = 8, K = 4, g = 2, reps = 1, interval = 0;
        int frames = 1, iters = 1, warmup_ms = 0;
        bool fp16 = false, caustics = false, sync = false, download = true;
    };

    int number(const std::string& s, int lo, int hi) {
        int x = 0;
        const auto* end = s.data() + s.size();
        auto parsed = std::from_chars(s.data(), end, x);
        if (parsed.ec != std::errc{} || parsed.ptr != end || x < lo || x > hi)
            throw std::invalid_argument("invalid integer: " + s);
        return x;
    }

    Options parse(int argc, char** argv) {
        Options o;
        std::vector<std::string> pos;
        bool dump_only = false, replay_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc || !argv[i][0])
                    throw std::invalid_argument("missing value for " + a);
                return argv[i];
            };
            if (a == "--dump" && o.dump.empty())
                o.dump = value();
            else if (a == "--replay" && o.replay.empty())
                o.replay = value();
            else if (a == "--device")
                o.device = number(value(), 0, 65535);
            else if (a == "--fp16")
                o.fp16 = true;
            else if (a == "--check-interval")
                o.interval = number(value(), 1, 1000000);
            else if (a == "--sync-validation")
                o.sync = true;
            else if (a == "--out")
                o.out = value();
            else if (a == "--n" || a == "--K" || a == "--g" || a == "--reps" || a == "--with-caustics") {
                dump_only = true;
                if (a == "--n")
                    o.n = number(value(), 1, 1000);
                else if (a == "--K")
                    o.K = number(value(), 1, 1000);
                else if (a == "--g")
                    o.g = number(value(), 1, 64);
                else if (a == "--reps")
                    o.reps = number(value(), 1, 1024);
                else
                    o.caustics = true;
            } else if (a == "--stage" || a == "--bench-iters" || a == "--frames" || a == "--warmup-ms" ||
                       a == "--no-readback") {
                replay_only = true;
                if (a == "--bench-iters")
                    o.iters = number(value(), 1, 1000000);
                else if (a == "--frames")
                    o.frames = number(value(), 1, 1000000);
                else if (a == "--warmup-ms")
                    o.warmup_ms = number(value(), 0, 60000);
                else if (a == "--no-readback")
                    o.download = false;
                else {
                    o.stage_name = value();
                    if (o.stage_name == "transport")
                        o.stage = SnapshotStage::Transport;
                    else if (o.stage_name == "solve")
                        o.stage = SnapshotStage::Solve;
                    else if (o.stage_name == "read")
                        o.stage = SnapshotStage::Read;
                    else if (o.stage_name == "all")
                        o.stage = SnapshotStage::All;
                    else
                        throw std::invalid_argument("unknown stage: " + o.stage_name);
                }
            } else if (a.starts_with("-"))
                throw std::invalid_argument("unknown or duplicate option: " + a);
            else
                pos.push_back(a);
        }
        if (o.dump.empty() == o.replay.empty())
            throw std::invalid_argument("specify exactly one of --dump and --replay");
        if (!o.dump.empty()) {
            if (replay_only || pos.size() != 3)
                throw std::invalid_argument("dump requires SCENE WIDTH HEIGHT and no replay options");
            o.scene = pos[0];
            o.width = number(pos[1], 1, 16384);
            o.height = number(pos[2], 1, 16384);
            if (uint64_t(o.width) * o.height > (1u << 25))
                throw std::invalid_argument("image too large");
            if (fs::exists(o.scene) && fs::exists(o.dump) && fs::equivalent(o.scene, o.dump))
                throw std::invalid_argument("dump would overwrite source");
        } else if (dump_only || !pos.empty() || (!o.download && !o.out.empty()) ||
                   uint64_t(o.iters) * o.frames > 1000000) {
            throw std::invalid_argument("invalid replay options or iteration count");
        }
        return o;
    }

    double relative(const std::vector<Colour>& u, const std::vector<Colour>& reference) {
        if (u.empty() || u.size() != reference.size())
            throw std::runtime_error("missing or inconsistent solved field");
        double diff = 0, norm = 0;
        for (size_t i = 0; i < u.size(); ++i) {
            for (int k = 0; k < 3; ++k) {
                const double r = reference[i][k], delta = double(u[i][k]) - r;
                diff += delta * delta;
                norm += r * r;
            }
        }
        return std::sqrt(norm > 0 ? diff / norm : diff);
    }

    struct Result {
        GpuSolveResult solve;
        GpuReadResult read;
        double spot = 0, vis = 0;
    };

    struct Raster {
        RasterizerGpu raster;
        FlightReaderGpu reader;
        GpuVisibilityBuffer vis;
        GpuSpotShadowMaps spots;
        GpuCellLightMask mask;
        explicit Raster(const VkContext& ctx) : raster(ctx), reader(ctx) {}
        ~Raster() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_spot_shadow_maps(spots);
            raster.destroy_visibility_buffer(vis);
        }
    };

    struct Samples {
        std::vector<double> build, pack, solve, vis, spot, flight, read;
        static double median(std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
        }
        void record(const Result& r, const TransportGpuStats& t) {
            build.push_back(t.gpu_total_ms);
            pack.push_back(t.pack_gpu_ms);
            solve.push_back(r.solve.total_gpu_ms);
            vis.push_back(r.vis);
            spot.push_back(r.spot);
            flight.push_back(r.read.flight_gpu_ms);
            read.push_back(r.vis + r.read.flight_gpu_ms);
        }
        void report(const Options& o, double mask) {
            std::printf("gpu_ms stage=%s frames=%d iters=%d transport_build=%.5f pack=%.5f solve_gpu=%.5f "
                        "spot_map=%.5f cell_mask_once=%.5f cam_vis=%.5f flight=%.5f read_total=%.5f\n",
                        o.stage_name.c_str(), o.frames, o.iters, median(build), median(pack), median(solve),
                        median(spot), mask, median(vis), median(flight), median(read));
        }
    };

    Result run(SnapshotGpu& gpu, FrameSnapshot& s, const Options& o, const AssembledScene& a,
               const EntryRelation* relation, const Scene& lamps) {
        const auto& ctx = gpu.ctx;
        const auto& scene = gpu.scene;
        const bool fp16 = s.fp16 || o.fp16;
        const bool dump = !o.dump.empty();
        const auto start = Clock::now();
        std::optional<TransportBuilderGpu> builder;
        std::optional<SolverGpu> solver;
        std::optional<Raster> view;
        if (o.stage == SnapshotStage::All || o.stage == SnapshotStage::Transport)
            builder.emplace(ctx, scene, a);
        const double builder_ms = elapsed(start);
        if (o.stage == SnapshotStage::All || o.stage == SnapshotStage::Solve)
            solver.emplace(ctx);
        if (o.stage == SnapshotStage::All || o.stage == SnapshotStage::Read) {
            auto& v = view.emplace(ctx);
            v.vis = v.raster.create_visibility_buffer(s.camera.width, s.camera.height);
            if (s.info.spot_lamp_count)
                v.spots = v.raster.create_spot_shadow_maps(s.info.spot_lamp_count);
            if (s.info.area_light_count)
                v.mask = v.raster.build_cell_light_masks(scene, s.bounds);
        }
        std::printf("pipeline_init_ms=%.3f builder_ms=%.3f\n", elapsed(start), builder_ms);
        GpuSolveOptions solve;
        solve.fp16_weights = fp16;
        solve.keep_gpu_buffers = false;
        solve.check_interval = o.interval ? o.interval : s.check_interval;
        solve.max_rounds = s.max_rounds;
        GpuReadOptions read;
        read.g = s.g;
        read.reps = s.reps;
        read.stream = s.stream;
        read.use_wavefront = true;
        if (view) {
            read.spot_shadow_maps = view->spots.spot_count ? &view->spots : nullptr;
            read.cell_light_mask = view->mask.cell_count ? &view->mask : nullptr;
            read.unfound_caustics = gpu.caustics.empty() ? nullptr : &gpu.caustics;
        }
        double static_links_ms = 0;
        auto frame = [&](bool download) {
            Result r;
            if (builder) {
                builder->run();
                if (!gpu.links.h_row_ptr) {
                    auto first = builder->build_solver_links(a, relation, fp16);
                    static_links_ms = first.upload_ms - builder->last_stats().pack_wall_ms;
                    if (gpu.links.is_in_entry) {
                        // The snapshot owns G and IN. Adopt just the fresh GPU H from the first pack.
                        auto& dst = gpu.links;
                        dst.h_buckets = first.h_buckets;
                        dst.h_nnz = first.h_nnz;
                        std::swap(dst.h_row_ptr, first.h_row_ptr);
                        std::swap(dst.h_col_idx, first.h_col_idx);
                        std::swap(dst.h_vals, first.h_vals);
                        std::swap(dst.h_bucket_info, first.h_bucket_info);
                        dst.vram_bytes +=
                            dst.h_row_ptr.size + dst.h_col_idx.size + dst.h_vals.size + dst.h_bucket_info.size;
                        destroy_transport_links(ctx, first);
                    } else {
                        gpu.links = first;
                    }
                } else
                    builder->repack_solver_links(gpu.links);
            }
            if (solver) {
                solve.download_vectors = download;
                r.solve = solver->solve(gpu.assets, gpu.links, s.source, s.laid_in, solve);
            }
            if (view) {
                if (view->spots.spot_count)
                    r.spot = view->raster.render_spot_shadow_maps(lamps, scene, view->spots,
                                                                  dump ? nullptr : &s.opaque_triangles);
                r.vis = view->raster.render_camera_visibility(scene, s.camera, view->vis);
                read.download_rgb = download;
                r.read = view->reader.read(scene, s.camera, view->vis, gpu.field, read);
            }
            return r;
        };
        const auto warm = Clock::now();
        while (elapsed(warm) < o.warmup_ms)
            frame(false);
        Samples stats;
        Result result;
        for (int i = 0; i < o.frames * o.iters; ++i) {
            result = frame(o.download && i + 1 == o.frames * o.iters);
            stats.record(result, builder ? builder->last_stats() : TransportGpuStats{});
        }
        stats.report(o, view ? view->mask.build_ms : 0);
        const auto t = builder ? builder->last_stats() : TransportGpuStats{};
        const uint64_t bytes = scene.total_vram_bytes + gpu.assets.vram_bytes + gpu.field.vram_bytes +
                               gpu.caustics.vram_bytes + gpu.links.vram_bytes + t.vram_bytes;
        std::printf("tables scene=%s tris=%u cells=%u solver_cells=%u materials=%u textures=%u spots=%u area=%u "
                    "patches=%u voxels=%u refs=%u caustic_samples=%u places=%u table_MiB=%.3f "
                    "H_nnz=%u G_nnz=%u rays=%llu summary_bytes=%d static_links_ms=%.3f rounds=%d\n",
                    s.name.c_str(), s.info.triangle_count, s.info.cell_count, gpu.assets.cell_count,
                    s.info.material_count, s.info.texture_count, s.info.spot_lamp_count, s.info.area_light_count,
                    gpu.field.total_patches, gpu.field.total_grid_voxels, gpu.field.total_grid_refs,
                    gpu.caustics.sample_count, gpu.caustics.place_count, double(bytes) / (1u << 20), gpu.links.h_nnz,
                    gpu.links.g_nnz, static_cast<unsigned long long>(t.rays_traced), builder ? 32 : 0, static_links_ms,
                    result.solve.rounds);
        if (dump)
            capture_links(s, ctx, gpu.links);
        else if (builder && gpu.links.h_nnz != s.h.columns.size())
            throw std::runtime_error("rebuilt H count differs from snapshot");
        return result;
    }

    void check(FrameSnapshot& s, const Options& o, const Result& r) {
        const bool dump = !o.dump.empty();
        const bool comparable = (!o.interval || o.interval == s.check_interval) && (!o.fp16 || s.fp16);
        if (!o.download || o.stage == SnapshotStage::Transport) {
            std::printf("self_check=skipped\n");
            return;
        }
        const auto& u = r.solve.u;
        const auto& rgb = r.read.rgb;
        size_t invalid = 0;
        if (o.stage != SnapshotStage::Read) {
            for (const auto* vec : {&u, &r.solve.xu, &r.solve.in_field})
                for (const auto& c : *vec)
                    invalid += !std::isfinite(c.x) + !std::isfinite(c.y) + !std::isfinite(c.z);
            const double rel = relative(u, s.reference_u);
            std::printf("u_rel_L2=%.10e cpu_baseline_rel_L2=%.10e compare_settings=%d\n", rel, s.cpu_u_rel_l2,
                        comparable);
            if (!std::isfinite(rel) || (comparable && rel >= 1e-6))
                throw std::runtime_error("solved field differs from snapshot");
        }
        if (o.stage != SnapshotStage::Solve) {
            if (rgb.size() != size_t(s.camera.width) * s.camera.height * 3)
                throw std::runtime_error("incomplete Flight image");
            double sum = 0;
            for (float value : rgb) {
                invalid += !std::isfinite(value);
                sum += value;
            }
            const auto crc = snapshot_crc(rgb);
            const double mean = sum / rgb.size();
            if (dump) {
                s.image_crc = crc;
                s.mean = mean;
            }
            std::printf("mean=%.12g reference_mean=%.12g rgb_crc32=%08x reference_crc32=%08x\n", mean, s.mean, crc,
                        s.image_crc);
            if (crc != s.image_crc || mean != s.mean)
                throw std::runtime_error("Flight image differs from snapshot");
        }
        std::printf("NaN/Inf=%zu\n", invalid);
        if (invalid)
            throw std::runtime_error("non-finite solve or readout");
        if (!o.out.empty()) {
            fs::create_directories(o.out);
            const std::string base = (o.out / s.name).string();
            if (!rgb.empty())
                write_picture(base + "_vk_flight", s.camera.width, s.camera.height, rgb);
            if (!u.empty()) {
                std::vector<float> values;
                values.reserve(3 * u.size());
                for (const auto& v : u)
                    values.insert(values.end(), {v.x, v.y, v.z});
                write_npy(base + "_u.npy", values, {u.size(), 3u});
            }
        }
    }

    void dump_frame(const VkContext& ctx, const Options& o) {
        const auto start = Clock::now();
        FrameSnapshot s;
        s.name = fs::path(o.scene).filename().string();
        s.n = o.n;
        s.K = o.K;
        s.g = o.g;
        s.reps = o.reps;
        s.check_interval = o.interval ? o.interval : 1;
        s.with_caustics = o.caustics;
        const auto rk = setup::make_read_keys({{"reader", "flight"},
                                               {"read", "lookup"},
                                               {"g", std::to_string(o.g)},
                                               {"reps", std::to_string(o.reps)},
                                               {"n", std::to_string(o.n)},
                                               {"K", std::to_string(o.K)}});
        setup::ReadFrame rf;
        setup::build_read_frame(rf, o.scene, o.width, o.height, rk, false, true);
        if (!rf.scene || !rf.frame)
            throw std::runtime_error("missing CPU frame");
        s.cpu_setup_ms = elapsed(start);
        s.max_rounds = static_cast<int>(rk.key("rounds"));
        s.stream = rf.stream;
        const auto& a = rf.frame->scene();
        const auto& products = rf.frame->products;
        const auto* relation =
            products.has(product::KEPT_RELATION) ? &products.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
        s.source = products.get<std::vector<Colour>>(product::S);
        s.laid_in = products.get<std::vector<Colour>>(product::LAID_IN);
        SnapshotGpu gpu(ctx);
        gpu.scene = upload_scene(ctx, *rf.scene, &a, &rf.carrier());
        gpu.assets = upload_cell_assets(ctx, rf.frame->operators(), a, relation, o.fp16);
        gpu.field =
            upload_flight_field(ctx, *rf.scene, rf.carrier(), a, rf.frame->solution(), rf.complement.get(), gpu.scene);
        if (o.caustics) {
            const auto inputs = setup::make_read_inputs(rf, rk, false);
            const auto options = setup::make_read_options(rf, rk);
            Reader reader(rf.carrier(), inputs, options);
            gpu.caustics = upload_unfound_caustics(ctx, *rf.scene, rf.carrier(), gpu.scene, reader);
        }
        capture_tables(s, ctx, *rf.scene, gpu.scene, a, gpu.assets, gpu.field, gpu.caustics);
        auto result = run(gpu, s, o, a, relation, *rf.scene);
        // Same CPU comparison as vk_read_scene, kept separate from replay-vs-live error.
        SolveOptions cpu;
        cpu.max_rounds = s.max_rounds;
        const auto baseline = solve(rf.frame->cells(), rf.frame->operators(), a, s.source, s.laid_in, cpu, relation);
        s.cpu_u_rel_l2 = relative(result.solve.u, baseline.u);
        s.reference_u = result.solve.u;
        check(s, o, result);
        const auto write = Clock::now();
        save_snapshot(o.dump, s);
        std::printf("dump scene=%s n=%d K=%d width=%u height=%u size_MB=%.4f cpu_setup_ms=%.3f "
                    "write_ms=%.3f dump_ms=%.3f\n",
                    s.name.c_str(), s.n, s.K, s.camera.width, s.camera.height, double(fs::file_size(o.dump)) / 1e6,
                    s.cpu_setup_ms, elapsed(write), elapsed(start));
    }

    int program(int argc, char** argv) {
        if (argc == 1 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
            std::printf(
                "vk_snapshot_replay --dump FILE [--n N --K K --g G --reps R --with-caustics] SCENE WIDTH HEIGHT\n"
                "vk_snapshot_replay --replay FILE [--stage all|transport|solve|read] [--frames N] "
                "[--bench-iters N] [--warmup-ms N] [--no-readback]\n"
                "Both accept --device N (default 0), --fp16, --check-interval N, --sync-validation and --out DIR.\n"
                "Replay inherits stored settings. Each frame runs bench-iters iterations. No implicit warmup.\n");
            return argc == 1 ? 2 : 0;
        }
        auto o = parse(argc, argv);
        FrameSnapshot s;
        double load_ms = 0;
        if (!o.replay.empty()) {
            const auto start = Clock::now();
            s = load_snapshot(o.replay);
            load_ms = elapsed(start);
        }
        if (o.sync) {
            const char* old = std::getenv("VK_LAYER_ENABLES");
            std::string enables = old ? old : "";
            const std::string feature = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT";
            if (enables.find(feature) == std::string::npos)
                enables += (enables.empty() ? "" : ",") + feature;
            if (setenv("VK_LAYER_ENABLES", enables.c_str(), 1) || setenv("VK_LAYER_VALIDATE_SYNC", "1", 1))
                throw std::runtime_error("failed to enable synchronization validation");
        }
        const auto init = Clock::now();
        ContextConfig cfg;
        cfg.device_index = o.device;
        cfg.enable_validation = o.sync;
        VkContext ctx(cfg);
        const double context_ms = elapsed(init);
        std::printf("device=%d gpu=%s context_ms=%.3f sync_requested=%d\n", o.device,
                    ctx.features().device_name.c_str(), context_ms, o.sync);
        if (!o.dump.empty()) {
            dump_frame(ctx, o);
        } else {
            const auto start = Clock::now();
            SnapshotGpu gpu(ctx);
            upload_snapshot(gpu, s, o.stage, o.fp16 || s.fp16);
            Scene lamps;
            lamps.spots = s.shadow_lamps;
            const double upload_ms = elapsed(start);
            std::printf("replay scene=%s width=%u height=%u n=%d K=%d g=%d reps=%d fp16=%d ci=%d caustics=%u "
                        "size_MB=%.4f cpu_setup_ms=%.3f load_ms=%.3f upload_as_ms=%.3f blas_ms=%.4f tlas_ms=%.4f "
                        "load_upload_as_ms=%.3f\n",
                        s.name.c_str(), s.camera.width, s.camera.height, s.n, s.K, s.g, s.reps, int(o.fp16 || s.fp16),
                        o.interval ? o.interval : s.check_interval, s.with_caustics,
                        double(fs::file_size(o.replay)) / 1e6, s.cpu_setup_ms, load_ms, upload_ms,
                        gpu.scene.blas_build_ms, gpu.scene.tlas_build_ms, load_ms + upload_ms);
            auto result = run(gpu, s, o, s.transport, nullptr, lamps);
            check(s, o, result);
        }
        return 0;
    }
}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program, argc, argv);
}
