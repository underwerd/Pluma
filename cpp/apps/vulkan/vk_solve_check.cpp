// GPU-resident field solver parity & performance certification against CPU bolt::solve (COARSE_NONE).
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

        // Benchmark warm-up (untimed): ramp GPU out of idle P8 clocks on real initialized buffers before section A.
        if (warmup) {
            bolt::vk::GpuSolveOptions wopts;
            wopts.max_rounds = 8;
            wopts.stop_tol = -1.0f;
            wopts.check_interval = 8;
            wopts.download_vectors = false;
            wopts.fp16_weights = fp16;
            const auto warm_t0 = Clock::now();
            int warm_iters = 0;
            double warm_last_gpu_ms = 0.0;
            do {
                bolt::vk::GpuSolveResult wres =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, wopts);
                warm_last_gpu_ms = wres.total_gpu_ms;
                bolt::vk::destroy_solve_buffers(ctx, wres.buffers);
                ++warm_iters;
            } while (ms_since(warm_t0) < 350.0);
            std::printf("GPU benchmark warm-up (untimed): iters=%d wall_ms=%.2f last_total_gpu_ms=%.4f\n", warm_iters,
                        ms_since(warm_t0), warm_last_gpu_ms);
        }

        // A. Main solve at requested --check-interval (natural stop_tol=0).
        {
            bolt::vk::GpuSolveOptions gopts;
            gopts.max_rounds = max_rounds;
            gopts.stop_tol = 0.0f;
            gopts.check_interval = check_interval;
            gopts.download_vectors = true;
            gopts.fp16_weights = fp16;

            bolt::vk::GpuSolveResult gres =
                bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);
            const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
            const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
            const CompareStats xu_st = compare_colour(gres.xu, cpu_sol.xu);
            const std::vector<Colour> b_gpu = download_vec4(ctx, gres.buffers.b, n_unknowns);
            const CompareStats b_st = compare_colour(b_gpu, b_cpu);
            const uint64_t nan_total = u_st.nonfinite + xu_st.nonfinite + in_st.nonfinite;

            std::printf("\n[natural stop_tol=0 GPU solve, weights=%s, check_interval=%d]\n", fp16 ? "fp16" : "fp32",
                        check_interval);
            std::printf("  rounds: CPU=%d GPU=%d   last_change: CPU=%.9g GPU=%.9g   stop=%.9g\n", cpu_sol.rounds,
                        gres.rounds, static_cast<double>(cpu_sol.last_change), static_cast<double>(gres.last_change),
                        static_cast<double>(numerics().solve_stop));
            std::printf("  u_rel_L2=%.6e  in_rel_L2=%.6e  rel_L2(xu)=%.6e  max_abs_diff(u)=%.6e  rel_L2(b)=%.6e  "
                        "NaN/Inf=%llu\n",
                        u_st.rel_l2, in_st.rel_l2, xu_st.rel_l2, u_st.max_abs, b_st.rel_l2,
                        static_cast<unsigned long long>(nan_total));
            print_timing_block(gres, cpu_solve_ms, pass_work(assets, links, gres.rounds));

            // With check_interval == 1 natural convergence matches CPU round count (strict rel_tol);
            // with check_interval > 1 extra batched rounds may run after first crossing stop_tol.
            const bool ok = (nan_total == 0) &&
                            (check_interval == 1
                                 ? (gres.rounds == cpu_sol.rounds && u_st.rel_l2 < rel_tol && in_st.rel_l2 < rel_tol)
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

        // B. Exact-round parity vs CPU at CPU round count with requested check_interval (strict fp32/fp16 gate).
        {
            bolt::vk::GpuSolveOptions gopts;
            gopts.max_rounds = std::max(1, cpu_sol.rounds);
            gopts.stop_tol = -1.0f;
            gopts.check_interval = check_interval;
            gopts.download_vectors = true;
            gopts.fp16_weights = fp16;

            bolt::vk::GpuSolveResult gres =
                bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);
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
                            (in_st.rel_l2 < rel_tol) && (nan_total == 0);
            std::printf("  parity gate (rounds==CPU, rel_L2(u)<%.0e, rel_L2(in_field)<%.0e, 0 NaN/Inf): %s\n",
                        rel_tol, rel_tol, ok ? "PASS" : "FAIL");
            if (!ok) {
                overall_pass = false;
            }
            bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
        }

        // C. check_interval 1 vs 4 vs 8 invariance (fixed-round bit-exactness + wall speedup).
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
                gopts.fp16_weights = fp16;

                bolt::vk::GpuSolveResult gres =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);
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
                                (u_cpu.rel_l2 < rel_tol) && (nan_total == 0);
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
                gopts.fp16_weights = fp16;

                bolt::vk::GpuSolveResult gres =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);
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
                                (nan_total == 0) && (u_vs1.rel_l2 < 1e-2) &&
                                (ci == 1 ? (u_st.rel_l2 < rel_tol) : true);
                std::printf("  check_interval=%d: rounds=%d last_change=%.9g  u_rel_L2(vs CPU)=%.6e  "
                            "in_rel_L2(vs CPU)=%.6e  rel_L2(u vs ci=1)=%.6e  NaN/Inf=%llu  wall_ms=%.4f  "
                            "total_gpu_ms=%.4f  wall_speedup=%.2fx  gpu_speedup=%.2fx  gate=%s\n",
                            ci, gres.rounds, static_cast<double>(gres.last_change), u_st.rel_l2, in_st.rel_l2,
                            u_vs1.rel_l2, static_cast<unsigned long long>(nan_total), gres.wall_ms,
                            gres.total_gpu_ms, gres.wall_ms > 0.0 ? nat_wall1 / gres.wall_ms : 0.0,
                            gres.total_gpu_ms > 0.0 ? nat_gpu1 / gres.total_gpu_ms : 0.0, ok ? "PASS" : "FAIL");
                if (!ok) {
                    overall_pass = false;
                }
                bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
            }
        }

        bolt::vk::destroy_cell_assets(ctx, assets);
        bolt::vk::destroy_transport_links(ctx, links);
        std::printf("\nVK_SOLVE_CHECK scene=%s weights=%s check_interval=%d %s\n", scene_name.c_str(),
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
