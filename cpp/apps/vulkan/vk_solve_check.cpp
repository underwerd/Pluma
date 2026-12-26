// GPU-resident field solver parity & performance certification against CPU bolt::solve (COARSE_NONE).
// Also certifies persistent SolverGpu multi-frame benchmarks (500 ms warm via keep_gpu_buffers=false, median of 10)
// and Option 2 active-cell subset parity (compact buckets and ActiveCellMask SSBO vs masked-cell CPU reference).
// Usage: vk_solve_check [--device N] [--fp16] [--check-interval N] [--warmup|--no-warmup] [scene] [rounds] [n=.. K=.. lp=.. ld=..]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_pencil.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/declaration.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/operators_gpu.hpp"

namespace {

    using Clock = std::chrono::steady_clock;

    double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    double median_of(std::vector<double> v) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        const std::size_t m = v.size() / 2;
        return (v.size() % 2 != 0) ? v[m] : 0.5 * (v[m - 1] + v[m]);
    }

    struct CompareStats {
        double rel_l2 = 0.0;
        double max_abs = 0.0;
        uint64_t nonfinite = 0;
    };

    CompareStats compare_colour(const std::vector<bolt::Colour>& gpu, const std::vector<bolt::Colour>& ref) {
        CompareStats st;
        if (gpu.size() != ref.size()) {
            st.nonfinite = static_cast<uint64_t>(gpu.size() > ref.size() ? gpu.size() - ref.size() : ref.size() - gpu.size());
            st.rel_l2 = 1.0;
            return st;
        }
        long double s_diff2 = 0.0L, s_ref2 = 0.0L;
        double max_abs = 0.0;
        uint64_t bad = 0;
        const std::size_t n = ref.size();
        for (std::size_t i = 0; i < n; ++i) {
            for (int ch = 0; ch < 3; ++ch) {
                const double g = static_cast<double>(gpu[i][ch]);
                const double r = static_cast<double>(ref[i][ch]);
                if (!std::isfinite(g) || !std::isfinite(r)) {
                    ++bad;
                    continue;
                }
                const double d = g - r;
                s_diff2 += static_cast<long double>(d) * static_cast<long double>(d);
                s_ref2 += static_cast<long double>(r) * static_cast<long double>(r);
                max_abs = std::max(max_abs, std::fabs(d));
            }
        }
        st.nonfinite = bad;
        st.max_abs = max_abs;
        st.rel_l2 = (s_ref2 > 0.0L) ? std::sqrt(static_cast<double>(s_diff2 / s_ref2))
                                    : std::sqrt(static_cast<double>(s_diff2));
        return st;
    }

    struct PerfTotals {
        double flops = 0.0;
        double bytes = 0.0;
    };

    struct PassWork {
        PerfTotals transport, cell, relation, reduce, total;
    };

    PassWork pass_work(const bolt::vk::GpuCellAssetTable& assets, const bolt::vk::GpuTransportLinks& links, int rounds) {
        const double n = static_cast<double>(assets.unknown_count);
        const double ec = static_cast<double>(assets.entry_count);
        const double r = static_cast<double>(std::max(0, rounds));
        const double wbytes = assets.fp16_weights ? 12.0 : 20.0;
        const double gwbytes = links.fp16_weights ? 12.0 : 20.0;
        PassWork w;
        w.transport.flops = 6.0 * links.h_nnz + 3.0 * n;
        const double hwbytes = links.fp16_weights ? 6.0 : 8.0;
        w.transport.bytes = hwbytes * links.h_nnz + 4.0 * (ec + 1.0) + 16.0 * links.h_buckets.non_empty_rows + 32.0 * n;
        w.cell.flops = 6.0 * assets.total_nnz + 3.0 * assets.buckets.non_empty_rows;
        w.cell.bytes = wbytes * assets.total_nnz + 16.0 * assets.buckets.non_empty_rows + 32.0 * n;
        w.relation.flops = links.has_relation ? (6.0 * links.g_nnz + 3.0 * links.g_buckets.non_empty_rows) : 0.0;
        w.relation.bytes = links.has_relation
                               ? (gwbytes * links.g_nnz + 8.0 * links.g_buckets.non_empty_rows + 36.0 * n)
                               : 0.0;
        w.reduce.flops = 15.0 * n;
        w.reduce.bytes = 80.0 * n;  // reads next_u, u_cur, b and writes x_buf, u_cur (5 x vec4)
        auto mul = [r](PerfTotals& p) {
            p.flops *= r;
            p.bytes *= r;
        };
        mul(w.transport);
        mul(w.cell);
        mul(w.relation);
        mul(w.reduce);
        w.total.flops = w.transport.flops + w.cell.flops + w.relation.flops + w.reduce.flops;
        w.total.bytes = w.transport.bytes + w.cell.bytes + w.relation.bytes + w.reduce.bytes;
        return w;
    }

    void print_pass_line(const char* label, double ms, int rounds, const PerfTotals& w) {
        const double sec = ms * 1e-3;
        const double gbs = (sec > 0.0) ? (w.bytes / sec) * 1e-9 : 0.0;
        const double gflops = (sec > 0.0) ? (w.flops / sec) * 1e-9 : 0.0;
        std::printf("  %-12s gpu_ms=%9.4f  per_round_us=%8.2f  eff_GB/s=%8.2f  GFLOP/s=%8.2f\n", label, ms,
                    rounds > 0 ? ms * 1000.0 / rounds : 0.0, gbs, gflops);
    }

    void print_bucket_dist(const char* label, const bolt::vk::RowBuckets& rb) {
        const double tr = static_cast<double>(std::max<uint32_t>(1u, rb.total_rows));
        const double tn = static_cast<double>(std::max<uint64_t>(1u, rb.total_nnz));
        std::printf("  %-4s rows=%u nnz=%llu (total)\n", label, rb.total_rows,
                    static_cast<unsigned long long>(rb.total_nnz));
        std::printf("    %-16s rows=%8u (%5.2f%%)  nnz=%11s (%5.2f%%)\n", "empty", rb.empty_rows,
                    100.0 * rb.empty_rows / tr, "-", 0.0);
        std::printf("    %-16s rows=%8u (%5.2f%%)  nnz=%11llu (%5.2f%%)\n", "1-lane (1..16)", rb.b1_count,
                    100.0 * rb.b1_count / tr, static_cast<unsigned long long>(rb.b1_nnz), 100.0 * rb.b1_nnz / tn);
        std::printf("    %-16s rows=%8u (%5.2f%%)  nnz=%11llu (%5.2f%%)\n", "8-lane (17..128)", rb.b8_count,
                    100.0 * rb.b8_count / tr, static_cast<unsigned long long>(rb.b8_nnz), 100.0 * rb.b8_nnz / tn);
        std::printf("    %-16s rows=%8u (%5.2f%%)  nnz=%11llu (%5.2f%%)\n", "32-lane (>128)", rb.b32_count,
                    100.0 * rb.b32_count / tr, static_cast<unsigned long long>(rb.b32_nnz), 100.0 * rb.b32_nnz / tn);
    }

    std::vector<bolt::Colour> download_vec4(const bolt::vk::VkContext& ctx, const bolt::vk::GpuBuffer& buf,
                                            uint32_t n) {
        struct alignas(16) V4 {
            float x, y, z, w;
        };
        std::vector<V4> tmp(n);
        ctx.download_buffer(buf, tmp.data(), static_cast<VkDeviceSize>(n) * sizeof(V4), 0);
        std::vector<bolt::Colour> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = bolt::Colour{static_cast<bolt::Real>(tmp[i].x), static_cast<bolt::Real>(tmp[i].y),
                                  static_cast<bolt::Real>(tmp[i].z)};
        }
        return out;
    }

    void print_timing_block(const bolt::vk::GpuSolveResult& gres, double cpu_solve_ms, const PassWork& pw) {
        std::printf("  timing: cpu_solve_ms=%.4f  total_gpu_ms=%.4f  gpu_loop_wall_ms=%.4f  "
                    "speedup(cpu/gpu_total)=%.2fx  speedup(cpu/gpu_wall)=%.2fx\n",
                    cpu_solve_ms, gres.total_gpu_ms, gres.wall_ms,
                    gres.total_gpu_ms > 0.0 ? cpu_solve_ms / gres.total_gpu_ms : 0.0,
                    gres.wall_ms > 0.0 ? cpu_solve_ms / gres.wall_ms : 0.0);
        std::printf("  per-pass GPU timestamps:\n");
        print_pass_line("transport", gres.transport_gpu_ms, gres.rounds, pw.transport);
        print_pass_line("cell_apply", gres.cell_apply_gpu_ms, gres.rounds, pw.cell);
        print_pass_line("relation", gres.relation_gpu_ms, gres.rounds, pw.relation);
        print_pass_line("reduce", gres.reduce_gpu_ms, gres.rounds, pw.reduce);
        print_pass_line("total", gres.total_gpu_ms, gres.rounds, pw.total);
    }

    int run_check(int device_index, const std::string& scene_name, int max_rounds, int n_bins, int k_bins, int lp,
                  int ld, bool fp16, int check_interval, bool warmup) {
        using namespace bolt;

        if (check_interval < 1) {
            check_interval = 1;
        }
        bolt::vk::ContextConfig cfg;
        cfg.device_index = device_index;
        bolt::vk::VkContext ctx(cfg);
        const auto& f = ctx.features();
        const double rel_tol = fp16 ? 1e-3 : 1e-6;
        std::printf("VK_SOLVE_CHECK device=\"%s\" driver=\"%s\" scene=%s max_rounds=%d n=%d K=%d lp=%d ld=%d "
                    "weights=%s check_interval=%d warmup=%d solve_stop=%.9g subgroup_size=%u\n",
                    f.device_name.c_str(), f.driver_info.c_str(), scene_name.c_str(), max_rounds, n_bins, k_bins, lp, ld,
                    fp16 ? "fp16-packed" : "fp32", check_interval, warmup ? 1 : 0,
                    static_cast<double>(numerics().solve_stop), f.subgroup_size);

        // 1. CPU pipeline: load_scene -> unified_scene -> assemble -> prepare_operators -> lamp_side -> relation.
        const auto t_pipe0 = Clock::now();
        constexpr int width = 640, height = 480;
        Scene loaded = load_scene(scene_name, width, height);
        auto scene_ptr = std::make_shared<const Scene>(std::move(loaded));
        const int events = walk_cut(largest_albedo(*scene_ptr));
        const int steps = 4 * events;

        KindChoice kind;
        kind.formula = true;
        kind.sky_d = 0;
        kind.sources_as_rays = false;
        kind.lattice.l_p = lp;
        kind.lattice.l_d = ld;
        kind.lattice.l_u = k_bins;
        kind.lattice.order = 0;
        kind.lattice.direction_tent = true;

        UnifiedScene unified = unified_scene(scene_ptr, n_bins, k_bins, {}, kind);
        std::vector<UnifiedCell> cells = std::move(unified.cells);

        AssembledScene asm_scene = assemble(cells, 8, 8, EMPTY_TABLE_C_DEFAULT);
        std::vector<const UnifiedCell*> ptrs;
        ptrs.reserve(cells.size());
        for (const UnifiedCell& c : cells) {
            ptrs.push_back(&c);
        }
        Carrier carrier(ptrs);
        Channels channels(carrier, asm_scene);

        FieldBuildCounts bcounts;
        bcounts.l_p = lp;
        bcounts.l_d = ld;
        bcounts.max_events = events;
        bcounts.stream = 11;
        bcounts.share = ShareSetting::NEEDED;
        bcounts.hand_on = HandOn::NONE;
        Operators ops = prepare_operators(cells, asm_scene, bcounts, StorageMode{}, &carrier, &channels);

        std::vector<char> chosen(cells.size(), 0);
        for (std::size_t c = 0; c < cells.size(); ++c) {
            UnifiedCell& cell = cells[c];
            if (cell.geometry.has_region() &&
                (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, asm_scene.cell_entries[c]);
            }
            chosen[c] = (cell.geometry.has_region() && cell.declaration.gives != Gives::FIELD_ONLY &&
                         cell.rays.present())
                            ? 1
                            : 0;
        }
        int chosen_count = 0;
        for (char ch : chosen) {
            chosen_count += ch ? 1 : 0;
        }

        LampCounts lamp;
        lamp.lines = 0;
        lamp.lines_a_entry = declared_lines_a_entry(carrier, asm_scene, ops.built);
        lamp.direction_side = 16;
        lamp.max_events = events;
        lamp.max_steps = steps;
        lamp.sequence_length = 4;
        lamp.field_sources = SOURCES_AS_DECLARED;
        lamp.pencil_first = PencilFirst::OFF;
        lamp.stream = 11;
        lamp.share = ShareSetting::NEEDED;
        lamp.event_share = 0.0;
        lamp.event_depth = 1;
        LampSide side = lamp_side(carrier, asm_scene, lamp, {}, &channels, &ops.spread, &ops.fine);

        KeptCounts kc;
        kc.l_p = lp;
        kc.l_d = ld;
        kc.max_events = events;
        kc.max_steps = 64 * std::max(1, events);
        kc.stream = 11 + 2000;
        kc.share = ShareSetting::NEEDED;
        EntryRelation relation =
            exit_relation(carrier, asm_scene, ops, chosen, kc, nullptr, &channels);
        const EntryRelation* rel_ptr = &relation;

        const Transport transport = make_transport(asm_scene, ops.mode);
        const double pipeline_ms = ms_since(t_pipe0);
        std::printf("CPU pipeline: cells=%zu chosen=%d entries=%d unknowns=%d pipeline_ms=%.1f\n", cells.size(),
                    chosen_count, asm_scene.numbering.entry_count, asm_scene.numbering.unknown_count, pipeline_ms);

        // 2. CPU reference plain solve (COARSE_NONE).
        SolveOptions sopts;
        sopts.max_rounds = max_rounds;
        sopts.coarse_block = COARSE_NONE;
        sopts.compressed = false;

        FieldSolution cpu_sol;
        double cpu_solve_ms = 0.0;
        {
            const auto t_solve0 = Clock::now();
            cpu_sol = bolt::solve(cells, ops, asm_scene, side.S, side.laid_in, sopts, rel_ptr);
            cpu_solve_ms = ms_since(t_solve0);
        }
        std::printf("CPU bolt::solve (COARSE_NONE): rounds=%d last_change=%.9g cpu_ms=%.4f\n", cpu_sol.rounds,
                    static_cast<double>(cpu_sol.last_change), cpu_solve_ms);

        std::vector<Colour> b_cpu = side.S;
        {
            const std::vector<Colour> dep = apply(ops, asm_scene, side.laid_in, FORMAT_ALL, rel_ptr);
            for (std::size_t k = 0; k < b_cpu.size(); ++k) {
                b_cpu[k] = b_cpu[k] + dep[k];
            }
        }

        // 3. Upload per-cell assets and transport links once (packed fp16 weights when --fp16).
        bolt::vk::GpuCellAssetTable assets =
            bolt::vk::upload_cell_assets(ctx, ops, asm_scene, rel_ptr, fp16);
        bolt::vk::GpuTransportLinks links =
            bolt::vk::upload_transport_links(ctx, transport, asm_scene, rel_ptr, fp16);

        const double vram_mib = static_cast<double>(assets.vram_bytes + links.vram_bytes) / (1024.0 * 1024.0);
        const double packed_bytes_saved =
            fp16 ? (8.0 * static_cast<double>(static_cast<uint64_t>(assets.total_nnz) + links.g_nnz) +
                   2.0 * static_cast<double>(links.h_nnz))
                 : 0.0;
        const double fp32_equiv_vram_mib =
            (static_cast<double>(assets.vram_bytes + links.vram_bytes) + packed_bytes_saved) / (1024.0 * 1024.0);
        std::printf("GPU upload: rows=%u cell_nnz=%u h_nnz=%u g_nnz=%u has_relation=%d weights=%s upload_ms=%.2f\n",
                    assets.total_rows, assets.total_nnz, links.h_nnz, links.g_nnz, links.has_relation ? 1 : 0,
                    fp16 ? "fp16" : "fp32", assets.upload_ms + links.upload_ms);
        std::printf("GPU VRAM (assets+links): vram_MiB=%.2f (assets=%.2f links=%.2f)", vram_mib,
                    static_cast<double>(assets.vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(links.vram_bytes) / (1024.0 * 1024.0));
        if (fp16) {
            std::printf("  fp32_equiv_vram_MiB=%.2f  vram_reduction=%.2f%%", fp32_equiv_vram_mib,
                        100.0 * packed_bytes_saved / (static_cast<double>(assets.vram_bytes + links.vram_bytes) +
                                                     packed_bytes_saved));
        }
        std::printf("\n");

        std::printf("Bucket distribution (row counts and nnz share):\n");
        print_bucket_dist("F", assets.buckets);
        print_bucket_dist("G", links.g_buckets);
        print_bucket_dist("H", links.h_buckets);
        std::printf("  non-empty compact lists: F=%u/%u  G=%u/%u  H=%u/%u\n", assets.buckets.non_empty_rows,
                    assets.total_rows, links.g_buckets.non_empty_rows, links.unknown_count,
                    links.h_buckets.non_empty_rows, assets.entry_count);

        bool overall_pass = true;
        const uint32_t n_unknowns = static_cast<uint32_t>(asm_scene.numbering.unknown_count);

        // All solver sections share one persistent SolverGpu (pipelines, pools/sets, command/fence, profiler once).
        // Scope ends before destroying assets/links so SolverGpu's descriptor sets outlive no referenced buffers.
        {
            bolt::vk::SolverGpu solver(ctx);

            // P0. keep_gpu_buffers=false ownership contract and working_buffers() view (zero buffer alloc/free).
            {
                bolt::vk::GpuSolveOptions p0;
                p0.max_rounds = std::max(1, cpu_sol.rounds);
                p0.stop_tol = -1.0f;
                p0.check_interval = 1;
                p0.download_vectors = true;
                p0.keep_gpu_buffers = false;
                p0.fp16_weights = fp16;
                const bolt::vk::GpuSolveResult r0 = solver.solve(assets, links, side.S, side.laid_in, p0);
                const std::vector<Colour> wb_u = download_vec4(ctx, solver.working_buffers().u, n_unknowns);
                const CompareStats st_u = compare_colour(r0.u, cpu_sol.u);
                const CompareStats st_w = compare_colour(r0.u, wb_u);
                const bool ok = r0.buffers.unknown_count == 0u && r0.buffers.u.handle == VK_NULL_HANDLE &&
                                r0.buffers.xu.handle == VK_NULL_HANDLE && r0.buffers.b.handle == VK_NULL_HANDLE &&
                                r0.buffers.laid_in.handle == VK_NULL_HANDLE && st_u.rel_l2 < rel_tol &&
                                st_w.rel_l2 == 0.0 && st_u.nonfinite == 0u;
                std::printf("\n[P0 persistent SolverGpu keep_gpu_buffers=false ownership & working_buffers]\n");
                std::printf("  rounds=%d u_rel_L2(vs CPU)=%.6e u_vs_working_buffers_rel_L2=%.6e "
                            "result.buffers.unknown_count=%u end_to_end_wall_ms=%.4f gate=%s\n",
                            r0.rounds, st_u.rel_l2, st_w.rel_l2, r0.buffers.unknown_count, r0.end_to_end_wall_ms,
                            ok ? "PASS" : "FAIL");
                overall_pass = overall_pass && ok;
            }

            // Legacy warm-up (explicit harness code only; SolverGpu::solve itself never warms up clocks).
            if (warmup) {
                bolt::vk::GpuSolveOptions wopts;
                wopts.max_rounds = 8;
                wopts.stop_tol = -1.0f;
                wopts.check_interval = 8;
                wopts.download_vectors = false;
                wopts.keep_gpu_buffers = false;
                wopts.fp16_weights = fp16;
                const auto warm_t0 = Clock::now();
                int warm_iters = 0;
                double warm_last_gpu_ms = 0.0;
                do {
                    const bolt::vk::GpuSolveResult wres = solver.solve(assets, links, side.S, side.laid_in, wopts);
                    warm_last_gpu_ms = wres.total_gpu_ms;
                    ++warm_iters;
                } while (ms_since(warm_t0) < 350.0);
                std::printf("GPU benchmark warm-up (untimed, persistent SolverGpu): iters=%d wall_ms=%.2f "
                            "last_total_gpu_ms=%.4f\n",
                            warm_iters, ms_since(warm_t0), warm_last_gpu_ms);
            }

            // A. Main solve at requested --check-interval (natural stop_tol=0), owned output buffers.
            {
                bolt::vk::GpuSolveOptions gopts;
                gopts.max_rounds = max_rounds;
                gopts.stop_tol = 0.0f;
                gopts.check_interval = check_interval;
                gopts.download_vectors = true;
                gopts.keep_gpu_buffers = true;
                gopts.fp16_weights = fp16;

                bolt::vk::GpuSolveResult gres = solver.solve(assets, links, side.S, side.laid_in, gopts);
                const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
                const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
                const CompareStats xu_st = compare_colour(gres.xu, cpu_sol.xu);
                const std::vector<Colour> b_gpu = download_vec4(ctx, gres.buffers.b, n_unknowns);
                const CompareStats b_st = compare_colour(b_gpu, b_cpu);
                const uint64_t nan_total = u_st.nonfinite + xu_st.nonfinite + in_st.nonfinite;

                std::printf("\n[natural stop_tol=0 GPU solve, weights=%s, check_interval=%d]\n",
                            fp16 ? "fp16" : "fp32", check_interval);
                std::printf("  rounds: CPU=%d GPU=%d   last_change: CPU=%.9g GPU=%.9g   stop=%.9g\n", cpu_sol.rounds,
                            gres.rounds, static_cast<double>(cpu_sol.last_change),
                            static_cast<double>(gres.last_change), static_cast<double>(numerics().solve_stop));
                std::printf("  u_rel_L2=%.6e  in_rel_L2=%.6e  rel_L2(xu)=%.6e  max_abs_diff(u)=%.6e  rel_L2(b)=%.6e  "
                            "NaN/Inf=%llu\n",
                            u_st.rel_l2, in_st.rel_l2, xu_st.rel_l2, u_st.max_abs, b_st.rel_l2,
                            static_cast<unsigned long long>(nan_total));
                print_timing_block(gres, cpu_solve_ms, pass_work(assets, links, gres.rounds));

                const bool buffers_ok = gres.buffers.unknown_count == n_unknowns &&
                                        gres.buffers.u.handle != VK_NULL_HANDLE &&
                                        gres.buffers.u.handle != solver.working_buffers().u.handle;
                const bool ok = (nan_total == 0u) && buffers_ok &&
                                (check_interval == 1
                                     ? (gres.rounds == cpu_sol.rounds && u_st.rel_l2 < rel_tol &&
                                        in_st.rel_l2 < rel_tol)
                                     : (u_st.rel_l2 < 5e-2 && in_st.rel_l2 < 5e-2));
                std::printf("  natural gate (%s): %s\n",
                            check_interval == 1 ? (fp16 ? "rounds==CPU, rel_L2<1e-3, 0 NaN/Inf"
                                                       : "rounds==CPU, rel_L2<1e-6, 0 NaN/Inf")
                                                : "rel_L2<5e-2 (batched overshoot reported), 0 NaN/Inf",
                            ok ? "PASS" : "FAIL");
                if (!ok) {
                    overall_pass = false;
                }
                bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
            }

            // B. Exact-round parity vs CPU at CPU round count with requested check_interval (strict gate).
            {
                bolt::vk::GpuSolveOptions gopts;
                gopts.max_rounds = std::max(1, cpu_sol.rounds);
                gopts.stop_tol = -1.0f;
                gopts.check_interval = check_interval;
                gopts.download_vectors = true;
                gopts.keep_gpu_buffers = true;
                gopts.fp16_weights = fp16;

                bolt::vk::GpuSolveResult gres = solver.solve(assets, links, side.S, side.laid_in, gopts);
                const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
                const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
                const uint64_t nan_total = u_st.nonfinite + in_st.nonfinite;

                std::printf("\n[exact-round parity vs CPU at R=%d, weights=%s, check_interval=%d]\n", gres.rounds,
                            fp16 ? "fp16" : "fp32", check_interval);
                std::printf("  u_rel_L2=%.6e  in_rel_L2=%.6e  rel_L2(xu)=%.6e  max_abs_diff(u)=%.6e  NaN/Inf=%llu\n",
                            u_st.rel_l2, in_st.rel_l2, compare_colour(gres.xu, cpu_sol.xu).rel_l2, u_st.max_abs,
                            static_cast<unsigned long long>(nan_total));
                print_timing_block(gres, cpu_solve_ms, pass_work(assets, links, gres.rounds));

                const bool ok = (gres.rounds == std::max(1, cpu_sol.rounds)) && (u_st.rel_l2 < rel_tol) &&
                                (in_st.rel_l2 < rel_tol) && (nan_total == 0u);
                std::printf("  parity gate (rounds==CPU, rel_L2(u)<%.0e, rel_L2(in_field)<%.0e, 0 NaN/Inf): %s\n",
                            rel_tol, rel_tol, ok ? "PASS" : "FAIL");
                if (!ok) {
                    overall_pass = false;
                }
                bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
            }

            // Free function solve_gpu backwards-compatibility (calls SolverGpu internally, default keep=true).
            {
                bolt::vk::GpuSolveOptions fopts;
                fopts.max_rounds = std::max(1, cpu_sol.rounds);
                fopts.stop_tol = -1.0f;
                fopts.check_interval = 1;
                fopts.download_vectors = true;
                fopts.fp16_weights = fp16;
                bolt::vk::GpuSolveResult fres =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, fopts);
                const CompareStats u_st = compare_colour(fres.u, cpu_sol.u);
                const bool ok = fres.buffers.unknown_count == n_unknowns &&
                                fres.buffers.u.handle != VK_NULL_HANDLE && fres.rounds == std::max(1, cpu_sol.rounds) &&
                                u_st.rel_l2 < rel_tol && u_st.nonfinite == 0u;
                std::printf("  free solve_gpu backwards-compat (default keep_gpu_buffers=true): buffers=%u "
                            "u_rel_L2=%.6e gate=%s\n",
                            fres.buffers.unknown_count, u_st.rel_l2, ok ? "PASS" : "FAIL");
                overall_pass = overall_pass && ok;
                bolt::vk::destroy_solve_buffers(ctx, fres.buffers);
            }

            // C. check_interval 1 vs 4 vs 8 invariance (fixed-round + natural stop_tol=0).
            {
                const int fixed_r = std::max(1, cpu_sol.rounds);
                const int intervals[3] = {1, 4, 8};
                std::printf("\n[check_interval 1 vs 4 vs 8: fixed-round R=%d invariance & wall speedup]\n", fixed_r);
                std::vector<Colour> u_ref, in_ref;
                double wall_ci1 = 0.0, gpu_ci1 = 0.0;
                for (int idx = 0; idx < 3; ++idx) {
                    const int ci = intervals[idx];
                    bolt::vk::GpuSolveOptions gopts;
                    gopts.max_rounds = fixed_r;
                    gopts.stop_tol = -1.0f;
                    gopts.check_interval = ci;
                    gopts.download_vectors = true;
                    gopts.keep_gpu_buffers = true;
                    gopts.fp16_weights = fp16;

                    bolt::vk::GpuSolveResult gres = solver.solve(assets, links, side.S, side.laid_in, gopts);
                    if (ci == 1) {
                        u_ref = gres.u;
                        in_ref = gres.in_field;
                        wall_ci1 = gres.wall_ms;
                        gpu_ci1 = gres.total_gpu_ms;
                    }
                    const CompareStats u_st = compare_colour(gres.u, u_ref);
                    const CompareStats in_st = compare_colour(gres.in_field, in_ref);
                    const CompareStats u_cpu = compare_colour(gres.u, cpu_sol.u);
                    const uint64_t nan_total = u_st.nonfinite + in_st.nonfinite + u_cpu.nonfinite;
                    const double wall_speedup = gres.wall_ms > 0.0 ? wall_ci1 / gres.wall_ms : 0.0;
                    const double gpu_speedup = gres.total_gpu_ms > 0.0 ? gpu_ci1 / gres.total_gpu_ms : 0.0;
                    const bool ok = (gres.rounds == fixed_r) && (u_st.rel_l2 < 1e-6) && (in_st.rel_l2 < 1e-6) &&
                                    (u_cpu.rel_l2 < rel_tol) && (nan_total == 0u);
                    std::printf("  check_interval=%d: rounds=%d  rel_L2(u vs ci=1)=%.6e  rel_L2(in_field vs ci=1)=%.6e  "
                                "u_rel_L2(vs CPU)=%.6e  in_rel_L2(vs CPU)=%.6e  NaN/Inf=%llu  wall_ms=%.4f  "
                                "total_gpu_ms=%.4f  wall_speedup=%.2fx  gpu_speedup=%.2fx  gate=%s\n",
                                ci, gres.rounds, u_st.rel_l2, in_st.rel_l2, u_cpu.rel_l2,
                                compare_colour(gres.in_field, cpu_sol.in_field).rel_l2,
                                static_cast<unsigned long long>(nan_total), gres.wall_ms, gres.total_gpu_ms,
                                wall_speedup, gpu_speedup, ok ? "PASS" : "FAIL");
                    if (!ok) {
                        overall_pass = false;
                    }
                    bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
                }

                std::printf("\n[check_interval 1 vs 4 vs 8: natural stop_tol=0 convergence]\n");
                std::vector<Colour> u_nat1, in_nat1;
                double nat_wall1 = 0.0, nat_gpu1 = 0.0;
                for (int idx = 0; idx < 3; ++idx) {
                    const int ci = intervals[idx];
                    bolt::vk::GpuSolveOptions gopts;
                    gopts.max_rounds = max_rounds;
                    gopts.stop_tol = 0.0f;
                    gopts.check_interval = ci;
                    gopts.download_vectors = true;
                    gopts.keep_gpu_buffers = true;
                    gopts.fp16_weights = fp16;

                    bolt::vk::GpuSolveResult gres = solver.solve(assets, links, side.S, side.laid_in, gopts);
                    if (ci == 1) {
                        u_nat1 = gres.u;
                        in_nat1 = gres.in_field;
                        nat_wall1 = gres.wall_ms;
                        nat_gpu1 = gres.total_gpu_ms;
                    }
                    const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
                    const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
                    const CompareStats u_vs1 = compare_colour(gres.u, u_nat1);
                    const uint64_t nan_total = u_st.nonfinite + in_st.nonfinite;
                    const bool ok = (gres.rounds < max_rounds) && (gres.last_change <= numerics().solve_stop) &&
                                    (nan_total == 0u) && (u_vs1.rel_l2 < 1e-2) &&
                                    (ci == 1 ? (u_st.rel_l2 < rel_tol) : true);
                    std::printf("  check_interval=%d: rounds=%d last_change=%.9g  u_rel_L2(vs CPU)=%.6e  "
                                "in_rel_L2(vs CPU)=%.6e  rel_L2(u vs ci=1)=%.6e  NaN/Inf=%llu  wall_ms=%.4f  "
                                "total_gpu_ms=%.4f  wall_speedup=%.2fx  gpu_speedup=%.2fx  gate=%s\n",
                                ci, gres.rounds, static_cast<double>(gres.last_change), u_st.rel_l2, in_st.rel_l2,
                                u_vs1.rel_l2, static_cast<unsigned long long>(nan_total), gres.wall_ms,
                                gres.total_gpu_ms, gres.wall_ms > 0.0 ? nat_wall1 / gres.wall_ms : 0.0,
                                gres.total_gpu_ms > 0.0 ? nat_gpu1 / gres.total_gpu_ms : 0.0,
                                ok ? "PASS" : "FAIL");
                    if (!ok) {
                        overall_pass = false;
                    }
                    bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
                }
            }

            // D. Persistent SolverGpu multi-frame benchmark: >=500 ms warm via keep_gpu_buffers=false, median of 10.
            {
                bolt::vk::GpuSolveOptions bopts;
                bopts.max_rounds = max_rounds;
                bopts.stop_tol = 0.0f;
                bopts.check_interval = 4;
                bopts.download_vectors = false;
                bopts.keep_gpu_buffers = false;
                bopts.fp16_weights = fp16;

                const auto warm_t0 = Clock::now();
                int warm_iters = 0;
                double warm_ms = 0.0;
                double warm_last_gpu_ms = 0.0;
                do {
                    const bolt::vk::GpuSolveResult wr = solver.solve(assets, links, side.S, side.laid_in, bopts);
                    warm_last_gpu_ms = wr.total_gpu_ms;
                    ++warm_iters;
                    warm_ms = ms_since(warm_t0);
                } while (warm_ms < 500.0);

                double gpu_s[10], wall_s[10], e2e_s[10], tr_s[10], cell_s[10], rel_s[10], red_s[10];
                bool ownership_ok = true, rounds_same = true;
                int ref_rounds = -1;
                for (int i = 0; i < 10; ++i) {
                    const bolt::vk::GpuSolveResult r = solver.solve(assets, links, side.S, side.laid_in, bopts);
                    gpu_s[i] = r.total_gpu_ms;
                    wall_s[i] = r.wall_ms;
                    e2e_s[i] = r.end_to_end_wall_ms;
                    tr_s[i] = r.transport_gpu_ms;
                    cell_s[i] = r.cell_apply_gpu_ms;
                    rel_s[i] = r.relation_gpu_ms;
                    red_s[i] = r.reduce_gpu_ms;
                    if (i == 0) {
                        ref_rounds = r.rounds;
                    } else if (r.rounds != ref_rounds) {
                        rounds_same = false;
                    }
                    if (r.buffers.unknown_count != 0u || r.buffers.u.handle != VK_NULL_HANDLE ||
                        r.buffers.b.handle != VK_NULL_HANDLE) {
                        ownership_ok = false;
                    }
                }

                auto med10 = [](const double* a) {
                    return median_of(std::vector<double>(a, a + 10));
                };
                const double med_gpu = med10(gpu_s);
                const double med_wall = med10(wall_s);
                const double med_e2e = med10(e2e_s);
                const double med_tr = med10(tr_s), med_cell = med10(cell_s), med_rel = med10(rel_s),
                             med_red = med10(red_s);
                std::vector<double> sorted_gpu(gpu_s, gpu_s + 10);
                std::sort(sorted_gpu.begin(), sorted_gpu.end());

                double target_hi = 0.0, gate_ceiling = 0.0;
                const char* target_label = "n/a";
                if (scene_name == "enclosure") {
                    target_hi = 2.0;
                    gate_ceiling = 3.0;
                    target_label = "~1.0-2.0 ms";
                } else if (scene_name == "blog_spheres") {
                    target_hi = fp16 ? 2.1 : 2.6;
                    gate_ceiling = 3.2;
                    target_label = fp16 ? "~1.5-2.0 ms" : "~1.5-2.6 ms (fp32)";
                } else if (scene_name == "workshop") {
                    target_hi = fp16 ? 15.0 : 19.0;
                    gate_ceiling = fp16 ? 17.5 : 21.0;
                    target_label = fp16 ? "~13 ms (fp16)" : "~13-18 ms (fp32)";
                }
                const bool within_or_faster = (gate_ceiling == 0.0) || (med_gpu <= target_hi);
                const bool perf_ok = (gate_ceiling == 0.0) || (med_gpu <= gate_ceiling);
                const bool ok = ownership_ok && rounds_same && (warm_ms >= 500.0) && perf_ok;

                std::printf("\n[D persistent SolverGpu multi-frame benchmark: keep_gpu_buffers=false ci=4 weights=%s]\n",
                            fp16 ? "fp16" : "fp32");
                std::printf("  warm (>=500 ms via SolverGpu::solve): warm_ms=%.2f iters=%d last_gpu_ms=%.4f\n", warm_ms,
                            warm_iters, warm_last_gpu_ms);
                std::printf("  median of 10 consecutive solves: rounds=%d total_gpu_ms=%.4f "
                            "(min=%.4f max=%.4f) loop_wall_ms=%.4f end_to_end_wall_ms=%.4f\n",
                            ref_rounds, med_gpu, sorted_gpu.front(), sorted_gpu.back(), med_wall, med_e2e);
                std::printf("  median pass GPU ms: transport=%.4f cell_apply=%.4f relation=%.4f reduce=%.4f\n",
                            med_tr, med_cell, med_rel, med_red);
                std::printf("  target %s: within_or_faster=%s  gate_ceiling=%.2f ms  ownership/rounds/gate=%s\n",
                            target_label, within_or_faster ? "YES" : "no", gate_ceiling, ok ? "PASS" : "FAIL");

                bolt::vk::GpuSolveOptions fopts = bopts;
                fopts.keep_gpu_buffers = true;
                fopts.download_vectors = true;
                bolt::vk::GpuSolveResult one_shot =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, fopts);
                std::printf("  one-shot free solve_gpu right after for reference: total_gpu_ms=%.4f "
                            "end_to_end_wall_ms=%.4f (buffers.unknown_count=%u)\n",
                            one_shot.total_gpu_ms, one_shot.end_to_end_wall_ms, one_shot.buffers.unknown_count);
                bolt::vk::destroy_solve_buffers(ctx, one_shot.buffers);
                if (!ok) {
                    overall_pass = false;
                }
            }

            // E. Option 2 active-cell subset: bucket_info.w cell_id, compact O(active_nnz) + direct SSBO mask parity.
            {
                const uint32_t cell_count = assets.cell_count;
                std::vector<uint64_t> cell_nnz_host(cell_count, 0u);
                for (uint32_t r = 0; r < assets.total_rows; ++r) {
                    const uint32_t c = assets.host_cell_of_row[r];
                    if (c < cell_count) {
                        cell_nnz_host[c] += static_cast<uint64_t>(assets.host_row_ptr[r + 1] - assets.host_row_ptr[r]);
                    }
                }
                std::vector<uint32_t> cell_order(cell_count);
                for (uint32_t c = 0; c < cell_count; ++c) {
                    cell_order[c] = c;
                }
                std::sort(cell_order.begin(), cell_order.end(), [&](uint32_t a, uint32_t b) {
                    return cell_nnz_host[a] != cell_nnz_host[b] ? cell_nnz_host[a] > cell_nnz_host[b] : a < b;
                });
                // ~50% cells AND ~50% F nnz: alternate active/inactive in descending cell-nnz order.
                std::vector<uint8_t> mask(cell_count, 0u);
                uint32_t active_mask_cells = 0u;
                for (uint32_t k = 0; k < cell_count; ++k) {
                    if (k % 2u == 0u) {
                        mask[cell_order[k]] = 1u;
                        ++active_mask_cells;
                    }
                }

                // Verify GPU assets.bucket_info.w carries owning cell_id on every record.
                bool gpu_cell_ids_ok = !assets.host_cell_of_row.empty() &&
                                       assets.host_bucket_info.size() == assets.buckets.non_empty_rows;
                std::vector<bolt::vk::GpuBucketRecord> gpu_recs(assets.buckets.non_empty_rows);
                if (!gpu_recs.empty()) {
                    ctx.download_buffer(assets.bucket_info, gpu_recs.data(),
                                        static_cast<VkDeviceSize>(gpu_recs.size()) * sizeof(bolt::vk::GpuBucketRecord),
                                        0u);
                    for (const bolt::vk::GpuBucketRecord& r : gpu_recs) {
                        auto it = std::lower_bound(assets.host_row_ptr.begin(), assets.host_row_ptr.end(), r.begin);
                        const std::size_t row = static_cast<std::size_t>(it - assets.host_row_ptr.begin());
                        if (row >= assets.total_rows || assets.host_row_ptr[row] != r.begin ||
                            assets.host_row_ptr[row + 1] != r.end || assets.host_row_target[row] != r.target ||
                            assets.host_cell_of_row[row] != r.cell || r.cell >= cell_count) {
                            gpu_cell_ids_ok = false;
                            break;
                        }
                    }
                }

                bolt::vk::GpuActiveBuckets ab = bolt::vk::build_active_cell_buckets(ctx, assets, mask);
                uint64_t csr_active_nnz = 0u;
                uint32_t csr_active_nonempty_rows = 0u;
                for (uint32_t r = 0; r < assets.total_rows; ++r) {
                    const uint32_t len = assets.host_row_ptr[r + 1] - assets.host_row_ptr[r];
                    const uint32_t c = assets.host_cell_of_row[r];
                    if (c < cell_count && mask[c] != 0u) {
                        csr_active_nnz += len;
                        csr_active_nonempty_rows += len > 0u ? 1u : 0u;
                    }
                }
                bool compact_host_ok = ab.active_cell_count == active_mask_cells &&
                                       ab.buckets.non_empty_rows == csr_active_nonempty_rows &&
                                       ab.active_nnz == csr_active_nnz &&
                                       ab.buckets.b1_offset == 0u && ab.buckets.b8_offset == ab.buckets.b1_count &&
                                       ab.buckets.b32_offset == ab.buckets.b1_count + ab.buckets.b8_count &&
                                       ab.buckets.non_empty_rows ==
                                           ab.buckets.b1_count + ab.buckets.b8_count + ab.buckets.b32_count;
                if (compact_host_ok && ab.buckets.non_empty_rows > 0u) {
                    std::vector<bolt::vk::GpuBucketRecord> compact_recs(ab.buckets.non_empty_rows);
                    ctx.download_buffer(ab.bucket_info, compact_recs.data(),
                                        static_cast<VkDeviceSize>(compact_recs.size()) *
                                            sizeof(bolt::vk::GpuBucketRecord),
                                        0u);
                    for (const bolt::vk::GpuBucketRecord& r : compact_recs) {
                        auto it = std::lower_bound(assets.host_row_ptr.begin(), assets.host_row_ptr.end(), r.begin);
                        const std::size_t row = static_cast<std::size_t>(it - assets.host_row_ptr.begin());
                        if (row >= assets.total_rows || assets.host_row_ptr[row] != r.begin ||
                            assets.host_row_ptr[row + 1] != r.end || assets.host_row_target[row] != r.target ||
                            assets.host_cell_of_row[row] != r.cell || r.cell >= cell_count || mask[r.cell] == 0u) {
                            compact_host_ok = false;
                            break;
                        }
                    }
                }

                std::vector<double> host_build_times;
                host_build_times.push_back(ab.host_build_ms);
                for (int rep = 0; rep < 4; ++rep) {
                    bolt::vk::GpuActiveBuckets tmp = bolt::vk::build_active_cell_buckets(ctx, assets, mask);
                    host_build_times.push_back(tmp.host_build_ms);
                    bolt::vk::destroy_active_buckets(ctx, tmp);
                }
                const double med_host_build_ms = median_of(host_build_times);
                const double max_host_build_ms = *std::max_element(host_build_times.begin(), host_build_times.end());

                bolt::vk::GpuActiveBuckets ab_all = bolt::vk::build_active_cell_buckets(ctx, assets, {});
                const bool empty_mask_ok =
                    ab_all.active_cell_count == cell_count &&
                    ab_all.buckets.non_empty_rows == assets.buckets.non_empty_rows &&
                    ab_all.active_nnz == assets.buckets.total_nnz;
                bolt::vk::destroy_active_buckets(ctx, ab_all);

                bool bad_mask_threw = false;
                try {
                    std::vector<uint8_t> bad_mask(cell_count + 1u, 1u);
                    bolt::vk::GpuActiveBuckets bad =
                        bolt::vk::build_active_cell_buckets(ctx, assets, bad_mask);
                    bolt::vk::destroy_active_buckets(ctx, bad);
                } catch (const std::invalid_argument&) {
                    bad_mask_threw = true;
                }

                // CPU reference with inactive cells' F operators masked out (H and G unchanged).
                Operators masked_ops = ops;
                for (uint32_t c = 0; c < cell_count; ++c) {
                    if (mask[c] == 0u) {
                        masked_ops.parts[c].reset();
                    }
                }
                auto cpu_fixed_rounds = [&](const Operators& ops_ref, int rounds, std::vector<Colour>& out_u,
                                            std::vector<Colour>& out_xu, std::vector<Colour>& out_in) {
                    const std::size_t N = side.S.size();
                    std::vector<Colour> b = side.S;
                    const std::vector<Colour> dep = apply(ops_ref, asm_scene, side.laid_in, FORMAT_ALL, rel_ptr);
                    for (std::size_t k = 0; k < N; ++k) {
                        b[k] = b[k] + dep[k];
                    }
                    std::vector<Colour> u = b, hu, x(N), next(N);
                    for (int it = 0; it < rounds; ++it) {
                        apply_transport(transport, u, hu);
                        for (std::size_t k = 0; k < N; ++k) {
                            x[k] = u[k] + hu[k];
                        }
                        next = apply(ops_ref, asm_scene, x, FORMAT_ALL, rel_ptr);
                        for (std::size_t k = 0; k < N; ++k) {
                            next[k] = next[k] + b[k];
                        }
                        u.swap(next);
                    }
                    out_u = u;
                    apply_transport(transport, u, out_xu);
                    out_in.resize(N);
                    for (std::size_t k = 0; k < N; ++k) {
                        out_in[k] = out_xu[k] + side.laid_in[k];
                    }
                    if (rel_ptr != nullptr) {
                        for (const std::vector<int>& entries : asm_scene.numbering.in_global) {
                            for (int e : entries) {
                                const std::size_t g = static_cast<std::size_t>(e);
                                out_in[g] = out_in[g] + out_u[g];
                                out_u[g] = Colour{};
                            }
                        }
                    }
                };

                const int R_sub = std::min(24, std::max(8, cpu_sol.rounds));
                std::vector<Colour> sub_u, sub_xu, sub_in, full_r_u, full_r_xu, full_r_in;
                cpu_fixed_rounds(masked_ops, R_sub, sub_u, sub_xu, sub_in);
                cpu_fixed_rounds(ops, R_sub, full_r_u, full_r_xu, full_r_in);

                bolt::vk::GpuSolveOptions sub_opts;
                sub_opts.max_rounds = R_sub;
                sub_opts.stop_tol = -1.0f;
                sub_opts.check_interval = check_interval;
                sub_opts.download_vectors = true;
                sub_opts.keep_gpu_buffers = false;
                sub_opts.fp16_weights = fp16;
                sub_opts.active_cell_mask = mask;

                sub_opts.compact_active_buckets = true;
                const bolt::vk::GpuSolveResult g_sub =
                    solver.solve(assets, links, side.S, side.laid_in, sub_opts);
                sub_opts.compact_active_buckets = false;
                const bolt::vk::GpuSolveResult g_direct =
                    solver.solve(assets, links, side.S, side.laid_in, sub_opts);

                const CompareStats c_u = compare_colour(g_sub.u, sub_u);
                const CompareStats c_in = compare_colour(g_sub.in_field, sub_in);
                const CompareStats c_xu = compare_colour(g_sub.xu, sub_xu);
                const CompareStats d_u = compare_colour(g_direct.u, sub_u);
                const CompareStats d_in = compare_colour(g_direct.in_field, sub_in);
                const CompareStats c_vs_d = compare_colour(g_sub.u, g_direct.u);

                bolt::vk::GpuSolveOptions full_restore = sub_opts;
                full_restore.active_cell_mask.clear();
                full_restore.compact_active_buckets = true;
                const bolt::vk::GpuSolveResult g_full_restored =
                    solver.solve(assets, links, side.S, side.laid_in, full_restore);
                const CompareStats fr_u = compare_colour(g_full_restored.u, full_r_u);

                double sub_ref_sq = 0.0, full_ref_sq = 0.0;
                uint64_t sub_nonzero = 0u;
                for (std::size_t k = 0; k < sub_u.size(); ++k) {
                    for (int ch = 0; ch < 3; ++ch) {
                        const double sv = static_cast<double>(sub_u[k][ch]);
                        const double fv = static_cast<double>(full_r_u[k][ch]);
                        sub_ref_sq += sv * sv;
                        full_ref_sq += fv * fv;
                        if (sv != 0.0) {
                            ++sub_nonzero;
                        }
                    }
                }
                const CompareStats sub_vs_full = compare_colour(sub_u, full_r_u);
                const bool non_trivial = (sub_nonzero > 0u) && (sub_vs_full.rel_l2 > 1e-2);
                const bool subset_parity_ok =
                    non_trivial && g_sub.rounds == R_sub && g_direct.rounds == R_sub &&
                    g_sub.buffers.unknown_count == 0u && g_direct.buffers.unknown_count == 0u &&
                    c_u.rel_l2 < rel_tol && c_in.rel_l2 < rel_tol && c_xu.rel_l2 < rel_tol &&
                    d_u.rel_l2 < rel_tol && d_in.rel_l2 < rel_tol &&
                    c_u.nonfinite == 0u && d_u.nonfinite == 0u &&
                    c_vs_d.rel_l2 < (fp16 ? 1e-3 : 1e-5) && fr_u.rel_l2 < rel_tol;
                const bool helper_ok = gpu_cell_ids_ok && compact_host_ok && empty_mask_ok && bad_mask_threw &&
                                       med_host_build_ms < 1.0 && g_sub.active_nnz == ab.active_nnz &&
                                       g_sub.active_cells == active_mask_cells;
                const bool ok_e_base = subset_parity_ok && helper_ok;

                std::printf("\n[E Option 2 active-cell subset: active cells=%u/%u active F nnz=%llu/%llu "
                            "(%.2f%% of full F nnz), R=%d ci=%d weights=%s]\n",
                            active_mask_cells, cell_count, static_cast<unsigned long long>(ab.active_nnz),
                            static_cast<unsigned long long>(assets.buckets.total_nnz),
                            100.0 * static_cast<double>(ab.active_nnz) /
                                static_cast<double>(std::max<uint64_t>(1u, assets.buckets.total_nnz)),
                            R_sub, check_interval, fp16 ? "fp16" : "fp32");
                std::printf("  bucket_info.w cell_id=%s  compact CSR/bounds/nnz=%s  host filter build_ms: "
                            "median=%.4f max=%.4f (helper upload+total ms=%.4f/%.4f)  empty/all mask=%s bad size throws=%s\n",
                            gpu_cell_ids_ok ? "PASS" : "FAIL", compact_host_ok ? "PASS" : "FAIL",
                            med_host_build_ms, max_host_build_ms, ab.upload_ms, ab.build_ms,
                            empty_mask_ok ? "PASS" : "FAIL", bad_mask_threw ? "PASS" : "FAIL");
                std::printf("  reference non-triviality: |u_sub|_L2=%.6e |u_full|_L2=%.6e rel_L2(u_sub vs u_full)=%.6e "
                            "nonzero_channels=%llu/%zu\n",
                            std::sqrt(sub_ref_sq), std::sqrt(full_ref_sq), sub_vs_full.rel_l2,
                            static_cast<unsigned long long>(sub_nonzero), sub_u.size() * 3u);
                std::printf("  compact active-only vs masked CPU: u_rel_L2=%.6e in_rel_L2=%.6e xu_rel_L2=%.6e "
                            "NaN/Inf=%llu\n",
                            c_u.rel_l2, c_in.rel_l2, c_xu.rel_l2, static_cast<unsigned long long>(c_u.nonfinite));
                std::printf("  direct ActiveCellMask SSBO vs masked CPU: u_rel_L2=%.6e in_rel_L2=%.6e  "
                            "compact-vs-direct u_rel_L2=%.6e  subset active_nnz match=%s\n",
                            d_u.rel_l2, d_in.rel_l2, c_vs_d.rel_l2,
                            g_sub.active_nnz == ab.active_nnz ? "yes" : "NO");
                std::printf("  restore all-active on same SolverGpu after subset: u_rel_L2(vs CPU fixed)=%.6e\n",
                            fr_u.rel_l2);

                // Speedup vs full solve at identical fixed rounds (interleaved median of 5 after >=500 ms warm).
                bolt::vk::GpuSolveOptions sf_full;
                sf_full.max_rounds = R_sub;
                sf_full.stop_tol = -1.0f;
                sf_full.check_interval = 4;
                sf_full.download_vectors = false;
                sf_full.keep_gpu_buffers = false;
                sf_full.fp16_weights = fp16;

                bolt::vk::GpuSolveOptions sf_compact = sf_full;
                sf_compact.active_cell_mask = mask;
                sf_compact.compact_active_buckets = true;
                bolt::vk::GpuSolveOptions sf_direct = sf_compact;
                sf_direct.compact_active_buckets = false;

                const auto sw_t0 = Clock::now();
                double sw_ms = 0.0;
                while (sw_ms < 500.0) {
                    (void)solver.solve(assets, links, side.S, side.laid_in, sf_full);
                    (void)solver.solve(assets, links, side.S, side.laid_in, sf_compact);
                    sw_ms = ms_since(sw_t0);
                }

                double f_tot[5], f_cell[5], f_e2e[5];
                double c_tot[5], c_cell[5], c_e2e[5];
                double d_tot[5], d_cell[5], d_e2e[5];
                for (int i = 0; i < 5; ++i) {
                    const bolt::vk::GpuSolveResult rf = solver.solve(assets, links, side.S, side.laid_in, sf_full);
                    const bolt::vk::GpuSolveResult rc = solver.solve(assets, links, side.S, side.laid_in, sf_compact);
                    const bolt::vk::GpuSolveResult rd = solver.solve(assets, links, side.S, side.laid_in, sf_direct);
                    f_tot[i] = rf.total_gpu_ms;
                    f_cell[i] = rf.cell_apply_gpu_ms;
                    f_e2e[i] = rf.end_to_end_wall_ms;
                    c_tot[i] = rc.total_gpu_ms;
                    c_cell[i] = rc.cell_apply_gpu_ms;
                    c_e2e[i] = rc.end_to_end_wall_ms;
                    d_tot[i] = rd.total_gpu_ms;
                    d_cell[i] = rd.cell_apply_gpu_ms;
                    d_e2e[i] = rd.end_to_end_wall_ms;
                }
                auto med5 = [](const double* a) { return median_of(std::vector<double>(a, a + 5)); };
                const double mf_tot = med5(f_tot), mf_cell = med5(f_cell), mf_e2e = med5(f_e2e);
                const double mc_tot = med5(c_tot), mc_cell = med5(c_cell), mc_e2e = med5(c_e2e);
                const double md_tot = med5(d_tot), md_cell = med5(d_cell), md_e2e = med5(d_e2e);
                const double cell_speedup = mc_cell > 0.0 ? mf_cell / mc_cell : 0.0;
                const double total_speedup = mc_tot > 0.0 ? mf_tot / mc_tot : 0.0;
                const double e2e_speedup = mc_e2e > 0.0 ? mf_e2e / mc_e2e : 0.0;
                const double direct_total_speedup = md_tot > 0.0 ? mf_tot / md_tot : 0.0;
                const double nnz_reduction = ab.active_nnz > 0u
                                                 ? static_cast<double>(assets.buckets.total_nnz) /
                                                       static_cast<double>(ab.active_nnz)
                                                 : 1.0;
                const bool speed_ok = (csr_active_nnz < assets.buckets.total_nnz)
                                          ? (mc_cell < mf_cell && mc_tot < mf_tot)
                                          : true;
                const bool ok_e = ok_e_base && speed_ok;
                std::printf("  speedup vs full solve at fixed R=%d ci=4 (median of 5 interleaved, warm_ms=%.1f):\n",
                            R_sub, sw_ms);
                std::printf("    full    : total_gpu=%.4f cell_gpu=%.4f e2e_wall=%.4f ms\n", mf_tot, mf_cell, mf_e2e);
                std::printf("    compact : total_gpu=%.4f cell_gpu=%.4f e2e_wall=%.4f ms | cell speedup=%.2fx "
                            "(ideal nnz ratio=%.2fx) total GPU speedup=%.2fx e2e wall speedup=%.2fx\n",
                            mc_tot, mc_cell, mc_e2e, cell_speedup, nnz_reduction, total_speedup, e2e_speedup);
                std::printf("    direct  : total_gpu=%.4f cell_gpu=%.4f e2e_wall=%.4f ms | total GPU speedup=%.2fx "
                            "(H/G/reduce stay global, F is compact-only work reduction)\n",
                            md_tot, md_cell, md_e2e, direct_total_speedup);
                std::printf("  active-subset gate (parity fp32<1e-6/fp16<1e-3, host<1ms, compact O(active_nnz) "
                            "faster, cell_id ok): %s\n",
                            ok_e ? "PASS" : "FAIL");
                bolt::vk::destroy_active_buckets(ctx, ab);
                if (!ok_e) {
                    overall_pass = false;
                }
            }
        }

        bolt::vk::destroy_cell_assets(ctx, assets);
        bolt::vk::destroy_transport_links(ctx, links);        std::printf("\nVK_SOLVE_CHECK scene=%s weights=%s check_interval=%d %s\n", scene_name.c_str(),
                    fp16 ? "fp16" : "fp32", check_interval, overall_pass ? "PASS" : "FAIL");
        return overall_pass ? 0 : 2;
    }

}  // namespace

int main(int argc, char** argv) {
    int device_index = -1;
    std::string scene_name = "enclosure";
    int rounds = 2000;
    int n_bins = 8, k_bins = 4, lp = 1, ld = 1;
    bool fp16 = false;
    int check_interval = 1;
    bool warmup = true;
    std::vector<std::string> bare;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&](const char* name) -> int {
            if (a == name && i + 1 < argc) {
                return std::atoi(argv[++i]);
            }
            const std::string prefix = std::string(name) + "=";
            if (a.rfind(prefix, 0) == 0) {
                return std::atoi(a.c_str() + prefix.size());
            }
            return -2147483647;
        };
        int v = next_val("--device");
        if (v != -2147483647) {
            device_index = v;
            continue;
        }
        v = next_val("--rounds");
        if (v != -2147483647) {
            rounds = v;
            continue;
        }
        v = next_val("--check-interval");
        if (v != -2147483647) {
            check_interval = v;
            continue;
        }
        if (a == "--fp16" || a == "--fp16=1" || a == "--fp16=true") {
            fp16 = true;
            continue;
        }
        if (a == "--no-fp16" || a == "--fp16=0" || a == "--fp16=false") {
            fp16 = false;
            continue;
        }
        if (a == "--warmup") {
            warmup = true;
            continue;
        }
        if (a == "--no-warmup") {
            warmup = false;
            continue;
        }
        if (a == "--n" || a.rfind("--n=", 0) == 0) {
            v = next_val("--n");
            if (v != -2147483647) n_bins = v;
            continue;
        }
        if (a == "--K" || a.rfind("--K=", 0) == 0) {
            v = next_val("--K");
            if (v != -2147483647) k_bins = v;
            continue;
        }
        if (a == "--lp" || a.rfind("--lp=", 0) == 0) {
            v = next_val("--lp");
            if (v != -2147483647) lp = v;
            continue;
        }
        if (a == "--ld" || a.rfind("--ld=", 0) == 0) {
            v = next_val("--ld");
            if (v != -2147483647) ld = v;
            continue;
        }
        if (a.rfind("n=", 0) == 0) {
            n_bins = std::atoi(a.c_str() + 2);
        } else if (a.rfind("K=", 0) == 0) {
            k_bins = std::atoi(a.c_str() + 2);
        } else if (a.rfind("lp=", 0) == 0) {
            lp = std::atoi(a.c_str() + 3);
        } else if (a.rfind("ld=", 0) == 0) {
            ld = std::atoi(a.c_str() + 3);
        } else if (a.rfind("--", 0) == 0) {
            std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
            return 4;
        } else {
            bare.push_back(a);
        }
    }
    if (!bare.empty()) {
        scene_name = bare[0];
    }
    if (bare.size() >= 2) {
        rounds = std::atoi(bare[1].c_str());
    }
    if (check_interval < 1) {
        check_interval = 1;
    }

    try {
        return run_check(device_index, scene_name, rounds, n_bins, k_bins, lp, ld, fp16, check_interval, warmup);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_SOLVE_CHECK FAILED: %s\n", e.what());
        return 4;
    }
}
