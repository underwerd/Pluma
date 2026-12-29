// End-to-end Vulkan 1.3 driver (Bucketed FP16/FP32 Solver + Classic RenderPass Raster
// + Conservative Spot Shadow Maps & Per-Cell Area-Light Masks + 2-Pass Wavefront Flight Readout).
//
// Usage:
//   vk_read_scene [--device N] [--g G] [--reps R] [--n N] [--K K] [--out DIR] [--tag TAG]
//                 [--cpu-ref|--no-cpu-ref] [--1080p] [--no-complement] [--fp16]
//                 [--gpu-transport] [--transport-samples N] [--verify-transport]
//                 [--check-interval N] [--no-wavefront] [--no-shadow-cull] [--no-spot-shadow]
//                 [--no-cell-mask] [--bench-iters N] SCENE WIDTH HEIGHT
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"

#include "../common/entry.hpp"
#include "../common/read_frame.hpp"
#include "../common/read_keys.hpp"
#include "operator_full_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {

    struct ImageStats {
        double mean = 0.0;
        float min_v = 0.0f;
        float max_v = 0.0f;
        size_t nan_count = 0;
        size_t neg_count = 0;
    };

    ImageStats compute_stats(const std::vector<float>& img) {
        ImageStats s{};
        if (img.empty())
            return s;
        s.min_v = img[0];
        s.max_v = img[0];
        double sum = 0.0;
        for (float v : img) {
            if (!std::isfinite(v)) {
                ++s.nan_count;
                continue;
            }
            if (v < 0.0f)
                ++s.neg_count;
            s.min_v = std::min(s.min_v, v);
            s.max_v = std::max(s.max_v, v);
            sum += static_cast<double>(v);
        }
        s.mean = sum / static_cast<double>(img.size());
        return s;
    }

    double rel_l2_colours(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        if (a.size() != b.size()) {
            throw std::runtime_error("Solver result sizes differ");
        }
        const size_t n = a.size();
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dx = static_cast<double>(a[i].x) - static_cast<double>(b[i].x);
            const double dy = static_cast<double>(a[i].y) - static_cast<double>(b[i].y);
            const double dz = static_cast<double>(a[i].z) - static_cast<double>(b[i].z);
            diff2 += dx * dx + dy * dy + dz * dz;
            ref2 += static_cast<double>(b[i].x) * b[i].x + static_cast<double>(b[i].y) * b[i].y +
                    static_cast<double>(b[i].z) * b[i].z;
        }
        return ref2 > 0.0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    }

    bool same_buckets(const RowBuckets& a, const RowBuckets& b) {
        return a.total_rows == b.total_rows && a.non_empty_rows == b.non_empty_rows && a.empty_rows == b.empty_rows &&
               a.b1_offset == b.b1_offset && a.b8_offset == b.b8_offset && a.b32_offset == b.b32_offset &&
               a.b1_count == b.b1_count && a.b8_count == b.b8_count && a.b32_count == b.b32_count &&
               a.b1_nnz == b.b1_nnz && a.b8_nnz == b.b8_nnz && a.b32_nnz == b.b32_nnz && a.total_nnz == b.total_nnz;
    }

    size_t nonfinite_count(const GpuSolveResult& result) {
        size_t count = 0;
        for (const auto* vec : {&result.u, &result.xu, &result.in_field}) {
            for (const Colour& v : *vec) {
                count += !std::isfinite(v.x) + !std::isfinite(v.y) + !std::isfinite(v.z);
            }
        }
        return count;
    }

    struct CompareMetrics {
        double cpu_mean = 0.0;
        double gpu_mean = 0.0;
        double rel_mean_err = 0.0;
        double pixel_rmse = 0.0;
        double pixel_mae = 0.0;
        double block8_rmse = 0.0;
        double block8_rel = 0.0;
    };

    CompareMetrics compare_rgb(const std::vector<float>& gpu, const std::vector<Real>& cpu, int w, int h) {
        CompareMetrics m{};
        const size_t n = std::min(gpu.size(), cpu.size());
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

        // 8x8 low-pass block comparison (averages out per-pixel MC/jitter variance).
        const int bx_n = std::max(1, w / 8);
        const int by_n = std::max(1, h / 8);
        double b_sq = 0.0, b_ref2 = 0.0;
        int b_cnt = 0;
        for (int by = 0; by < by_n; ++by) {
            for (int bx = 0; bx < bx_n; ++bx) {
                double bg[3] = {0.0, 0.0, 0.0};
                double bc[3] = {0.0, 0.0, 0.0};
                int pix = 0;
                for (int dy = 0; dy < 8 && by * 8 + dy < h; ++dy) {
                    for (int dx = 0; dx < 8 && bx * 8 + dx < w; ++dx) {
                        const size_t idx = (static_cast<size_t>(by * 8 + dy) * w + (bx * 8 + dx)) * 3u;
                        for (int ch = 0; ch < 3; ++ch) {
                            bg[ch] += static_cast<double>(gpu[idx + ch]);
                            bc[ch] += static_cast<double>(cpu[idx + ch]);
                        }
                        ++pix;
                    }
                }
                if (pix > 0) {
                    for (int ch = 0; ch < 3; ++ch) {
                        bg[ch] /= pix;
                        bc[ch] /= pix;
                        const double d = bg[ch] - bc[ch];
                        b_sq += d * d;
                        b_ref2 += bc[ch] * bc[ch];
                    }
                    b_cnt += 3;
                }
            }
        }
        m.block8_rmse = b_cnt > 0 ? std::sqrt(b_sq / b_cnt) : 0.0;
        m.block8_rel = b_ref2 > 0.0 ? std::sqrt(b_sq / b_ref2) : 0.0;
        return m;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    int device_index = -1;
    int g_samples = 2;
    int reps = 1;
    int n_bins = 0;
    int k_bins = 0;
    int check_interval = 1;
    int bench_iters = 1;
    int glass_split_depth = 4;
    bool run_cpu_ref = true;
    bool explicit_cpu_ref = false;
    bool bench_1080p = false;
    bool use_complement = true;
    bool solve_fp16 = false;
    bool full_operator = false, validation = false;
    bool gpu_transport = false, gpu_cold = false, explicit_samples = false;
    bool verify_transport = false;
    TransportGpuOptions transport_opts{};
    bool use_wavefront = true;
    bool use_spot_shadow_cull = true;
    bool use_cell_light_mask = true;
    std::string out_dir = BOLT_OUT_DIR;
    std::string tag;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else if (a == "--g" && i + 1 < argc) {
            g_samples = std::atoi(argv[++i]);
        } else if (a == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "--n" && i + 1 < argc) {
            n_bins = std::atoi(argv[++i]);
        } else if (a == "--K" && i + 1 < argc) {
            k_bins = std::atoi(argv[++i]);
        } else if (a == "--check-interval" && i + 1 < argc) {
            check_interval = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--bench-iters" && i + 1 < argc) {
            bench_iters = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--glass-split" && i + 1 < argc) {
            glass_split_depth = std::clamp(std::atoi(argv[++i]), 0, 15);
        } else if (a == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--tag" && i + 1 < argc) {
            tag = argv[++i];
        } else if (a == "--cpu-ref") {
            run_cpu_ref = true;
            explicit_cpu_ref = true;
        } else if (a == "--no-cpu-ref") {
            run_cpu_ref = false;
            explicit_cpu_ref = true;
        } else if (a == "--1080p") {
            bench_1080p = true;
        } else if (a == "--no-complement") {
            use_complement = false;
        } else if (a == "--fp16") {
            solve_fp16 = true;
        } else if (a == "--no-fp16") {
            solve_fp16 = false;
        } else if (a == "--gpu-cold") {
            gpu_cold = full_operator = true;
        } else if (a == "--operator-full") {
            full_operator = true;
        } else if (a == "--validation") {
            validation = true;
        } else if (a == "--gpu-transport") {
            gpu_transport = true;
        } else if (a == "--verify-transport") {
            gpu_transport = true;
            verify_transport = true;
        } else if (a == "--transport-samples") {
            explicit_samples = true;
            const std::string arg = i + 1 < argc ? argv[++i] : "";
            const auto end = arg.data() + arg.size();
            const auto parsed = std::from_chars(arg.data(), end, transport_opts.samples_per_entry);
            if (parsed.ec != std::errc{} || parsed.ptr != end || transport_opts.samples_per_entry <= 0) {
                std::fprintf(stderr, "--transport-samples requires a positive integer\n");
                return 2;
            }
        } else if (a == "--no-wavefront") {
            use_wavefront = false;
        } else if (a == "--no-shadow-cull") {
            use_spot_shadow_cull = false;
            use_cell_light_mask = false;
        } else if (a == "--no-spot-shadow") {
            use_spot_shadow_cull = false;
        } else if (a == "--no-cell-mask") {
            use_cell_light_mask = false;
        } else if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s [--device N] [--g G] [--reps R] [--n N] [--K K] [--out DIR] [--tag TAG] "
                "[--cpu-ref|--no-cpu-ref] [--1080p] [--no-complement] [--fp16] [--check-interval N] "
                "[--no-wavefront] [--no-shadow-cull] [--no-spot-shadow] [--no-cell-mask] "
                "[--gpu-transport] [--transport-samples N] [--verify-transport] "
                "[--operator-full] [--gpu-cold] [--validation] [--glass-split N] [--bench-iters N] SCENE WIDTH HEIGHT\n"
                "  --gpu-cold uses batched operators plus device transport, sources and relations.\n"
                "  --operator-full uses batched FP32 formula operators and an unculled Flight read.\n"
                "  Defaults to n=8 K=4 with CPU operator fallback for media or K>4.\n"
                "  --gpu-transport builds H on device (default 256 samples per exposed entry).\n"
                "  --verify-transport times a separate download and re-upload for solver parity.\n"
                "  This check runs with the CPU reference. Use --no-cpu-ref for a resident-only solve.\n"
                "  --bench-iters N (N > 1) measures rebuilds with G and solver buffers retained.\n",
                argv[0]);
            return 0;
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() < 3) {
        std::fprintf(stderr, "Usage: %s [--device N] SCENE WIDTH HEIGHT\n", argv[0]);
        return 2;
    }
    const std::string scene_name = pos[0];
    const int width = std::atoi(pos[1].c_str());
    const int height = std::atoi(pos[2].c_str());
    if (width <= 0 || height <= 0) {
        std::fprintf(stderr, "Invalid dimensions %dx%d\n", width, height);
        return 2;
    }
    if (!explicit_cpu_ref && width * height > 480 * 270) {
        run_cpu_ref = false;
    }
    if (full_operator) {
        if ((run_cpu_ref && explicit_cpu_ref) || solve_fp16 || verify_transport || bench_1080p || bench_iters != 1) {
            throw std::invalid_argument(
                "--operator-full supports one FP32 frame. Use vk_operator_full_check for parity.");
        }
        run_cpu_ref = false;
    }
    verify_transport = gpu_transport && (verify_transport || run_cpu_ref);

    std::filesystem::create_directories(out_dir);

    // 1. Initialize Vulkan 1.3 Context.
    ContextConfig cfg{};
    cfg.device_index = device_index;
    cfg.enable_validation = validation;
    VkContext ctx(cfg);
    std::printf("[vk_read_scene] GPU: %s | Vulkan %u.%u.%u | VRAM %.2f GiB | ray_query=%d\n",
                ctx.features().device_name.c_str(), VK_API_VERSION_MAJOR(ctx.features().api_version),
                VK_API_VERSION_MINOR(ctx.features().api_version), VK_API_VERSION_PATCH(ctx.features().api_version),
                static_cast<double>(ctx.features().device_local_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                ctx.features().ray_query ? 1 : 0);

    if (full_operator) {
        bolt::vk::frame::Options options;
        options.width = width;
        options.height = height;
        if (n_bins > 0) {
            options.n = n_bins;
        }
        if (k_bins > 0) {
            options.k = k_bins;
        }
        options.check_interval = check_interval;
        options.gpu_cold = gpu_cold;
        if (gpu_cold ? explicit_samples : gpu_transport) {
            options.transport = transport_opts;
        }
        options.read.g = g_samples;
        options.read.reps = reps;
        options.read.glass_split_depth = glass_split_depth;
        options.read.use_complement = use_complement;
        options.read.use_wavefront = use_wavefront;
        options.read.use_cell_light_mask = options.read.use_spot_shadow_cull = false;
        bolt::vk::frame::Sources light;
        auto picture = bolt::vk::frame::run(ctx, scene_name, options, "full", light);
        const std::string suffix = tag.empty() ? "_vk_flight" : ("_" + tag + "_vk_flight");
        write_picture(out_dir + "/" + scene_name + suffix, width, height, picture.rgb);
        return 0;
    }

    // 2. Build Pluma CPU Frame (Option 1: Full Solve + Flight complement).
    std::map<std::string, std::string> keys;
    keys["reader"] = "flight";
    keys["read"] = "lookup";
    keys["g"] = std::to_string(g_samples);
    keys["reps"] = std::to_string(reps);
    keys["out"] = out_dir;
    if (n_bins > 0)
        keys["n"] = std::to_string(n_bins);
    if (k_bins > 0)
        keys["K"] = std::to_string(k_bins);
    const setup::ReadKeys rk = setup::make_read_keys(keys);
    setup::ReadFrame rf;
    setup::build_read_frame(rf, scene_name, width, height, rk, false, true);
    if (!rf.scene || !rf.frame) {
        std::fprintf(stderr, "[vk_read_scene] failed to build Pluma ReadFrame\n");
        return 3;
    }

    // 3. Upload GPU Scene + Dual-TLAS.
    GpuScene gpu_scene = upload_scene(ctx, *rf.scene, &rf.frame->scene(), &rf.carrier());
    std::printf("[vk_read_scene] Scene GPU: tris=%u mats=%u cells=%u lights(area=%u pt=%u spot=%u dir=%u) "
                "VRAM=%.2f MiB | upload=%.2f ms BLAS=%.2f ms TLAS=%.2f ms\n",
                gpu_scene.info.triangle_count, gpu_scene.info.material_count, gpu_scene.info.cell_count,
                gpu_scene.info.area_light_count, gpu_scene.info.point_lamp_count, gpu_scene.info.spot_lamp_count,
                gpu_scene.info.directional_lamp_count,
                static_cast<double>(gpu_scene.total_vram_bytes) / (1024.0 * 1024.0), gpu_scene.upload_ms,
                gpu_scene.blas_build_ms, gpu_scene.tlas_build_ms);

    // 4. Share the same cell operators, relation and RHS across the solver comparisons.
    const AssembledScene& scene = rf.frame->scene();
    const EntryRelation* relation = rf.frame->products.has(product::KEPT_RELATION)
                                        ? &rf.frame->products.get<EntryRelation>(product::KEPT_RELATION)
                                        : nullptr;
    const Operators& ops = rf.frame->operators();
    const auto& vec_S = rf.frame->products.get<std::vector<Colour>>(product::S);
    const auto& vec_laid_in = rf.frame->products.get<std::vector<Colour>>(product::LAID_IN);

    GpuCellAssetTable cell_assets = upload_cell_assets(ctx, ops, scene, relation, solve_fp16);

    GpuSolveOptions solve_opts{};
    solve_opts.max_rounds = static_cast<int>(rk.key("rounds"));
    solve_opts.check_interval = check_interval;
    solve_opts.download_vectors = true;
    solve_opts.fp16_weights = solve_fp16;

    // Run CPU single-pass solve on the exact same (S, laid_in) for apples-to-apples GPU vs CPU solver parity.
    SolveOptions cpu_solve_opts{};
    cpu_solve_opts.max_rounds = solve_opts.max_rounds;
    const auto t_cpu_solve = std::chrono::steady_clock::now();
    const FieldSolution cpu_plain_sol =
        solve(rf.frame->cells(), ops, scene, vec_S, vec_laid_in, cpu_solve_opts, relation);
    const double cpu_solve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu_solve).count();

    // 5. Upload Complementary Field for Flight Readout & Build Rasterizer + Shadow Culling Structures.
    const FieldSolution& cpu_sol = rf.frame->solution();
    GpuFlightField flight_field =
        upload_flight_field(ctx, *rf.scene, rf.carrier(), scene, cpu_sol, rf.complement.get(), gpu_scene);
    std::printf("[vk_read_scene] Flight Field GPU: patches=%u grid_voxels=%u grid_refs=%u "
                "VRAM=%.2f MiB (grid=%.2f MiB, complement=%d)\n",
                flight_field.total_patches, flight_field.total_grid_voxels, flight_field.total_grid_refs,
                static_cast<double>(flight_field.vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(flight_field.grid_vram_bytes) / (1024.0 * 1024.0), rf.complement ? 1 : 0);

    RasterizerGpu raster(ctx);
    FlightReaderGpu flight_reader(ctx);
    GpuVisibilityBuffer vis_buf =
        raster.create_visibility_buffer(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    const GpuCamera gpu_cam = make_gpu_camera(rf.scene->camera, gpu_scene.info.scene_radius);

    GpuSpotShadowMaps spot_maps{};
    double spot_map_ms = 0.0;
    if (use_spot_shadow_cull && gpu_scene.info.spot_lamp_count > 0) {
        spot_maps = raster.build_spot_shadow_maps(*rf.scene, gpu_scene, 512, &spot_map_ms);
    }
    GpuCellLightMask cell_mask{};
    if (use_cell_light_mask && gpu_scene.info.area_light_count > 0) {
        cell_mask = raster.build_cell_light_masks(gpu_scene);
    }
    std::printf("[vk_read_scene] Shadow Cull GPU: spot_maps=%u (%.3f ms) | cell_masks=%u x %u lights "
                "(culled_pairs=%llu, %.3f ms)\n",
                spot_maps.spot_count, spot_map_ms, cell_mask.cell_count, cell_mask.area_light_count,
                static_cast<unsigned long long>(cell_mask.culled_pair_count), cell_mask.build_ms);
    std::fflush(stdout);

    GpuReadOptions read_opts{};
    read_opts.g = g_samples;
    read_opts.reps = reps;
    read_opts.max_sharp_bounces = 16;
    read_opts.glass_split_depth = glass_split_depth;
    read_opts.stream = rf.stream;
    read_opts.use_complement = use_complement;
    read_opts.use_wavefront = use_wavefront;
    read_opts.spot_shadow_maps = spot_maps.spot_count > 0 ? &spot_maps : nullptr;
    read_opts.cell_light_mask = cell_mask.cell_count > 0 ? &cell_mask : nullptr;
    read_opts.use_spot_shadow_cull = use_spot_shadow_cull && spot_maps.spot_count > 0;
    read_opts.use_cell_light_mask = use_cell_light_mask && cell_mask.cell_count > 0;

    auto median_of = [](std::vector<double> v) -> double {
        if (v.empty())
            return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // When benchmarking (--bench-iters > 1 or --1080p), ramp the GPU out of idle P8 clocks via
    // continuous zero-readback GPU dispatches (~700 ms) so discrete GPUs reliably reach P0/P2 boost
    // clocks even on small scenes (enclosure / blog_spheres).
    auto boost_gpu_clocks = [&](const GpuVisibilityBuffer& wb, const GpuCamera& wcam) {
        GpuReadOptions wopts = read_opts;
        wopts.download_rgb = false;
        const auto wt0 = std::chrono::steady_clock::now();
        (void)raster.render_camera_visibility(gpu_scene, wcam, wb);
        for (int wi = 0; wi < 2000; ++wi) {
            (void)flight_reader.read(gpu_scene, wcam, wb, flight_field, wopts);
            const double elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (elapsed >= 800.0 && wi >= 8)
                break;
        }
    };

    // Persistent multi-frame solver (pipelines + working buffers created once before clock boost).
    SolverGpu solver(ctx);
    std::optional<TransportBuilderGpu> builder;
    GpuTransportLinks transport_links{};
    if (gpu_transport) {
        builder.emplace(ctx, gpu_scene, scene, transport_opts);
        builder->run();
        transport_links = builder->build_solver_links(scene, relation, solve_fp16);
    } else {
        transport_links = upload_transport_links(ctx, make_transport(scene), scene, relation, solve_fp16);
    }
    const double first_pack_wall_ms = builder ? builder->last_stats().pack_wall_ms : 0.0;

    if (bench_iters > 1 || bench_1080p) {
        if (builder && bench_iters > 1) {
            // As in vk_arch_profile, use batched builds to keep the GPU busy even for tiny images.
            const auto start = std::chrono::steady_clock::now();
            do {
                builder->run_batch(16);
            } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(600));
        } else {
            boost_gpu_clocks(vis_buf, gpu_cam);
        }
        if (spot_maps.spot_count > 0) {
            spot_map_ms = raster.render_spot_shadow_maps(*rf.scene, gpu_scene, spot_maps);
        }
    }

    double pack_wall_ms = 0.0;
    double pack_gpu_ms = 0.0;
    if (builder) {
        std::vector<double> builds, walls, packs, handoffs;
        // Benchmark a complete rebuild and handoff with static G and IN flags already on device.
        // With one iteration, report the first pack including its exact-size H allocations.
        for (int i = 0; i < bench_iters; ++i) {
            if (bench_iters > 1) {
                builder->run();
                builder->repack_solver_links(transport_links);
            }
            const auto stats = builder->last_stats();
            builds.push_back(stats.gpu_total_ms);
            walls.push_back(stats.wall_ms);
            packs.push_back(stats.pack_gpu_ms);
            handoffs.push_back(stats.pack_wall_ms);
        }
        pack_wall_ms = median_of(handoffs);
        pack_gpu_ms = median_of(packs);
        const auto stats = builder->last_stats();
        const RowBuckets& rb = transport_links.h_buckets;
        std::printf("[vk_read_scene] GPU transport: samples=%u rays=%llu H_nnz=%u G_nnz=%u "
                    "b1/b8/b32=%u/%u/%u empty=%u | first_links_ms=%.4f (including G and IN) "
                    "first_pack_wall_ms=%.4f | med/%d build_gpu_ms=%.4f build_wall_ms=%.4f "
                    "summary_bytes=32 pack_gpu_ms=%.4f pack_wall_ms=%.4f\n",
                    stats.rays_per_entry, static_cast<unsigned long long>(stats.rays_traced), transport_links.h_nnz,
                    transport_links.g_nnz, rb.b1_count, rb.b8_count, rb.b32_count, rb.empty_rows,
                    transport_links.upload_ms, first_pack_wall_ms, bench_iters, median_of(builds), median_of(walls),
                    pack_gpu_ms, pack_wall_ms);
        std::fflush(stdout);
    }

    // Solve GPU (with optional median over bench_iters using persistent SolverGpu while GPU is boosted).
    solve_opts.keep_gpu_buffers = false;
    GpuSolveResult gpu_sol = solver.solve(cell_assets, transport_links, vec_S, vec_laid_in, solve_opts);
    double solve_med_ms = gpu_sol.total_gpu_ms;
    if (bench_iters > 1) {
        std::vector<double> stimes;
        stimes.reserve(static_cast<size_t>(bench_iters));
        stimes.push_back(gpu_sol.total_gpu_ms);
        GpuSolveOptions bopts = solve_opts;
        bopts.download_vectors = false;
        bopts.keep_gpu_buffers = false;
        for (int bi = 1; bi < bench_iters; ++bi) {
            GpuSolveResult br = solver.solve(cell_assets, transport_links, vec_S, vec_laid_in, bopts);
            stimes.push_back(br.total_gpu_ms);
        }
        solve_med_ms = median_of(stimes);
    }
    const double u_rel = rel_l2_colours(gpu_sol.u, cpu_plain_sol.u);
    const double in_rel = rel_l2_colours(gpu_sol.in_field, cpu_plain_sol.in_field);
    const size_t nonfinite = nonfinite_count(gpu_sol);
    bool solve_ok = nonfinite == 0 && std::isfinite(u_rel) && std::isfinite(in_rel);
    std::printf("[vk_read_scene] Solve GPU (%s ci=%d): rounds=%d (cpu=%d) u_rel_L2=%.3e in_rel_L2=%.3e | "
                "cpu_solve=%.2f ms vs gpu_solve=%.3f ms (med=%.3f ms, %.1fx) "
                "[transport=%.3f cell=%.3f rel=%.3f reduce=%.3f] | assets_VRAM=%.2f MiB links_VRAM=%.2f MiB "
                "H=%s NaN/Inf=%zu\n",
                solve_fp16 ? "fp16" : "fp32", check_interval, gpu_sol.rounds, cpu_plain_sol.rounds, u_rel, in_rel,
                cpu_solve_ms, gpu_sol.total_gpu_ms, solve_med_ms, cpu_solve_ms / std::max<double>(1e-3, solve_med_ms),
                gpu_sol.transport_gpu_ms, gpu_sol.cell_apply_gpu_ms, gpu_sol.relation_gpu_ms, gpu_sol.reduce_gpu_ms,
                static_cast<double>(cell_assets.vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(transport_links.vram_bytes) / (1024.0 * 1024.0), gpu_transport ? "GPU" : "CPU",
                nonfinite);

    // Diagnostic only. Both reference solves run after the resident solve and outside its timings.
    if (verify_transport) {
        for (const bool same_h : {true, false}) {
            using Timer = std::chrono::steady_clock;
            const auto start = Timer::now();
            const Transport reference = same_h ? builder->download_transport() : make_transport(scene);
            const auto upload_start = Timer::now();
            GpuTransportLinks ref = upload_transport_links(ctx, reference, scene, relation, solve_fp16);
            const auto end = Timer::now();
            const bool buckets_match = same_buckets(transport_links.h_buckets, ref.h_buckets);
            const auto result = solver.solve(cell_assets, ref, vec_S, vec_laid_in, solve_opts);
            destroy_transport_links(ctx, ref);
            const double u = rel_l2_colours(gpu_sol.u, result.u);
            const double xu = rel_l2_colours(gpu_sol.xu, result.xu);
            const double in = rel_l2_colours(gpu_sol.in_field, result.in_field);
            const size_t bad = nonfinite_count(result);
            const double limit = solve_fp16 ? 1e-4 : 1e-6;
            const bool ok = bad == 0 && (same_h ? buckets_match && u < limit && xu < limit && in < limit : u <= 0.012);
            std::printf("[vk_read_scene] GPU H vs %s: rounds=%d/%d u_rel_L2=%.8e xu_rel_L2=%.8e in_rel_L2=%.8e "
                        "NaN/Inf=%zu gate=%s\n",
                        same_h ? "re-uploaded GPU H" : "CPU make_transport H", gpu_sol.rounds, result.rounds, u, xu, in,
                        bad, ok ? "PASS" : "FAIL");
            if (same_h) {
                const double download_ms = std::chrono::duration<double, std::milli>(upload_start - start).count();
                const double upload_ms = std::chrono::duration<double, std::milli>(end - upload_start).count();
                std::printf("[vk_read_scene] H handoff: buckets=%s download_ms=%.4f reupload_ms=%.4f "
                            "roundtrip_ms=%.4f vs pack_wall_ms=%.4f pack_gpu_ms=%.4f\n",
                            buckets_match ? "match" : "mismatch", download_ms, upload_ms, download_ms + upload_ms,
                            pack_wall_ms, pack_gpu_ms);
            }
            solve_ok = solve_ok && ok;
        }
    }
    builder.reset();

    // 6. Classic VkRenderPass Camera Visibility Rasterization + GPU Flight Readout.
    std::vector<double> vis_times, flight_times, diff_times, wf_times;
    GpuReadResult gpu_read{};
    if (bench_iters > 1) {
        boost_gpu_clocks(vis_buf, gpu_cam);
    }
    for (int bi = 0; bi < bench_iters; ++bi) {
        GpuReadOptions bopts = read_opts;
        bopts.download_rgb = (bi == bench_iters - 1);
        vis_times.push_back(raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf));
        gpu_read = flight_reader.read(gpu_scene, gpu_cam, vis_buf, flight_field, bopts);
        flight_times.push_back(gpu_read.flight_gpu_ms);
        diff_times.push_back(gpu_read.diffuse_gpu_ms);
        wf_times.push_back(gpu_read.wavefront_gpu_ms);
    }
    const double vis_gpu_ms = median_of(vis_times);
    const double flight_gpu_ms = median_of(flight_times);
    const double diff_gpu_ms = median_of(diff_times);
    const double wf_gpu_ms = median_of(wf_times);
    const ImageStats st = compute_stats(gpu_read.rgb);
    std::printf("[vk_read_scene] Read GPU (%dx%d g=%d reps=%d wf=%d spot_cull=%d cell_mask=%d): "
                "vis=%.3f ms flight=%.3f ms (diff=%.3f wf=%.3f) total_read=%.3f ms | "
                "shadow_rays=%llu sharp_segs=%llu wf_px=%llu | mean=%.6f min=%.4f max=%.4f nan=%zu neg=%zu\n",
                width, height, g_samples, reps, use_wavefront ? 1 : 0, read_opts.use_spot_shadow_cull ? 1 : 0,
                read_opts.use_cell_light_mask ? 1 : 0, vis_gpu_ms, flight_gpu_ms, diff_gpu_ms, wf_gpu_ms,
                vis_gpu_ms + flight_gpu_ms, static_cast<unsigned long long>(gpu_read.shadow_rays_traced),
                static_cast<unsigned long long>(gpu_read.sharp_segments_traced),
                static_cast<unsigned long long>(gpu_read.wavefront_pixels), st.mean, st.min_v, st.max_v, st.nan_count,
                st.neg_count);

    // Save GPU output (.npy + tone-mapped .ppm).
    std::vector<Real> gpu_rgb_real(gpu_read.rgb.begin(), gpu_read.rgb.end());
    const std::string suffix = tag.empty() ? "_vk_flight" : ("_" + tag + "_vk_flight");
    const std::string gpu_base = out_dir + "/" + scene_name + suffix;
    write_picture(gpu_base, width, height, gpu_rgb_real);
    std::printf("[vk_read_scene] Wrote %s.npy and %s.ppm\n", gpu_base.c_str(), gpu_base.c_str());

    // 7. Optional CPU Flight Reference Comparison.
    if (run_cpu_ref) {
        const ReadInputs inputs = setup::make_read_inputs(rf, rk, false);
        const ReadOptions cpu_opts = setup::make_read_options(rf, rk);
        Reader reader(rf.carrier(), inputs, cpu_opts);
        const auto t0 = std::chrono::steady_clock::now();
        reader.build_gather(rf.camera);
        LookupPicture pic = lookup_render(reader, rf.carrier(), rf.camera, 1, reps, PencilMode::RASTER);
        const double cpu_read_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const CompareMetrics cm = compare_rgb(gpu_read.rgb, pic.mean, width, height);
        const std::string cpu_base = out_dir + "/" + scene_name + "_cpu_flight";
        write_picture(cpu_base, width, height, pic.mean);
        std::printf("[vk_read_scene] CPU vs GPU Flight (%dx%d): cpu_mean=%.6f gpu_mean=%.6f rel_mean_err=%.2f%% | "
                    "pixel_RMSE=%.4f pixel_MAE=%.4f | block8_RMSE=%.4f block8_rel=%.2f%% | "
                    "cpu_read=%.1f ms vs gpu_read=%.3f ms (%.1fx speedup)\n",
                    width, height, cm.cpu_mean, cm.gpu_mean, 100.0 * cm.rel_mean_err, cm.pixel_rmse, cm.pixel_mae,
                    cm.block8_rmse, 100.0 * cm.block8_rel, cpu_read_ms, vis_gpu_ms + flight_gpu_ms,
                    cpu_read_ms / std::max<double>(1e-3, vis_gpu_ms + flight_gpu_ms));
    }

    // 8. Optional 1920x1080 RTX 3090 Roofline Profile.
    if (bench_1080p) {
        constexpr uint32_t W1080 = 1920;
        constexpr uint32_t H1080 = 1080;
        GpuVisibilityBuffer vb1080 = raster.create_visibility_buffer(W1080, H1080);
        GpuCamera cam1080 = gpu_cam;
        cam1080.width = W1080;
        cam1080.height = H1080;
        const int iters = std::max(bench_iters, 5);
        // Warmup 1080p path so GPU is at peak P0/P2 boost clocks.
        (void)raster.render_camera_visibility(gpu_scene, cam1080, vb1080);
        (void)flight_reader.read(gpu_scene, cam1080, vb1080, flight_field, read_opts);
        std::vector<double> v1080, f1080, d1080, w1080;
        GpuReadResult r1080{};
        for (int bi = 0; bi < iters; ++bi) {
            v1080.push_back(raster.render_camera_visibility(gpu_scene, cam1080, vb1080));
            r1080 = flight_reader.read(gpu_scene, cam1080, vb1080, flight_field, read_opts);
            f1080.push_back(r1080.flight_gpu_ms);
            d1080.push_back(r1080.diffuse_gpu_ms);
            w1080.push_back(r1080.wavefront_gpu_ms);
        }
        const double vis1080_ms = median_of(v1080);
        const double fl1080_ms = median_of(f1080);
        const double diff1080_ms = median_of(d1080);
        const double wf1080_ms = median_of(w1080);
        const double total_read_1080_ms = vis1080_ms + fl1080_ms;
        const double total_frame_gpu_ms = solve_med_ms + total_read_1080_ms + spot_map_ms;
        std::printf(
            "[vk_read_scene] 1080p PROFILE (%s, 1920x1080 g=%d reps=%d, %s ci=%d wf=%d spot=%d mask=%d, med/%d): "
            "solve_gpu=%.3f ms | spot_map=%.3f ms | cam_vis=%.3f ms | flight_read=%.3f ms (diff=%.3f wf=%.3f) | "
            "read_total=%.3f ms (%.1f FPS) | solve+read=%.3f ms (%.1f FPS) | "
            "shadow_rays=%llu sharp_segs=%llu wf_px=%llu\n",
            scene_name.c_str(), g_samples, reps, solve_fp16 ? "fp16" : "fp32", check_interval, use_wavefront ? 1 : 0,
            read_opts.use_spot_shadow_cull ? 1 : 0, read_opts.use_cell_light_mask ? 1 : 0, iters, solve_med_ms,
            spot_map_ms, vis1080_ms, fl1080_ms, diff1080_ms, wf1080_ms, total_read_1080_ms,
            1000.0 / std::max<double>(1e-3, total_read_1080_ms), total_frame_gpu_ms,
            1000.0 / std::max<double>(1e-3, total_frame_gpu_ms),
            static_cast<unsigned long long>(r1080.shadow_rays_traced),
            static_cast<unsigned long long>(r1080.sharp_segments_traced),
            static_cast<unsigned long long>(r1080.wavefront_pixels));
        raster.destroy_visibility_buffer(vb1080);
    }

    raster.destroy_cell_light_mask(cell_mask);
    raster.destroy_spot_shadow_maps(spot_maps);
    raster.destroy_visibility_buffer(vis_buf);
    destroy_flight_field(ctx, flight_field);
    destroy_solve_buffers(ctx, gpu_sol.buffers);
    destroy_transport_links(ctx, transport_links);
    destroy_cell_assets(ctx, cell_assets);
    destroy_scene(ctx, gpu_scene);

    return (solve_ok && st.nan_count == 0 && st.neg_count == 0) ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
