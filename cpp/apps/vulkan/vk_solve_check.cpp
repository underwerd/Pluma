// GPU-resident field solver parity & performance certification against CPU bolt::solve (COARSE_NONE).
// Usage: vk_solve_check [--device N] [scene] [rounds] [n=.. K=.. lp=.. ld=..]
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
        PassWork w;
        w.transport.flops = 6.0 * links.h_nnz + 3.0 * n;
        w.transport.bytes = 8.0 * links.h_nnz + 4.0 * (ec + 1.0) + 32.0 * n;
        w.cell.flops = 6.0 * assets.total_nnz + 3.0 * assets.total_rows;
        w.cell.bytes = 20.0 * assets.total_nnz + 20.0 * assets.total_rows + 32.0 * n;
        w.relation.flops = links.has_relation ? (6.0 * links.g_nnz + 3.0 * n) : 0.0;
        w.relation.bytes = links.has_relation ? (20.0 * links.g_nnz + 4.0 * (n + 1.0) + 32.0 * n) : 0.0;
        w.reduce.flops = 15.0 * n;
        w.reduce.bytes = 32.0 * n;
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

    int run_check(int device_index, const std::string& scene_name, int max_rounds, int n_bins, int k_bins, int lp,
                  int ld) {
        using namespace bolt;

        bolt::vk::ContextConfig cfg;
        cfg.device_index = device_index;
        bolt::vk::VkContext ctx(cfg);
        const auto& f = ctx.features();
        std::printf("VK_SOLVE_CHECK device=\"%s\" driver=\"%s\" scene=%s max_rounds=%d n=%d K=%d lp=%d ld=%d "
                    "solve_stop=%.9g\n",
                    f.device_name.c_str(), f.driver_info.c_str(), scene_name.c_str(), max_rounds, n_bins, k_bins, lp, ld,
                    static_cast<double>(numerics().solve_stop));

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
        {
            const auto t_solve0 = Clock::now();
            cpu_sol = bolt::solve(cells, ops, asm_scene, side.S, side.laid_in, sopts, rel_ptr);
            const double cpu_solve_ms = ms_since(t_solve0);
            std::printf("CPU bolt::solve (COARSE_NONE): rounds=%d last_change=%.9g cpu_ms=%.4f\n", cpu_sol.rounds,
                        static_cast<double>(cpu_sol.last_change), cpu_solve_ms);

            std::vector<Colour> b_cpu = side.S;
            {
                const std::vector<Colour> dep = apply(ops, asm_scene, side.laid_in, FORMAT_ALL, rel_ptr);
                for (std::size_t k = 0; k < b_cpu.size(); ++k) {
                    b_cpu[k] = b_cpu[k] + dep[k];
                }
            }

            // 3. Upload per-cell assets and transport links once.
            bolt::vk::GpuCellAssetTable assets =
                bolt::vk::upload_cell_assets(ctx, ops, asm_scene, rel_ptr);
            bolt::vk::GpuTransportLinks links =
                bolt::vk::upload_transport_links(ctx, transport, asm_scene, rel_ptr);
            std::printf("GPU upload: rows=%u cell_nnz=%u h_nnz=%u g_nnz=%u has_relation=%d upload_ms=%.2f "
                        "vram_MiB=%.2f\n",
                        assets.total_rows, assets.total_nnz, links.h_nnz, links.g_nnz, links.has_relation ? 1 : 0,
                        assets.upload_ms + links.upload_ms,
                        static_cast<double>(assets.vram_bytes + links.vram_bytes) / (1024.0 * 1024.0));

            bool overall_pass = true;
            // Run two GPU solves: (A) natural stop_tol=0, (B) exact CPU round parity for iterate certification.
            for (int mode = 0; mode < 2; ++mode) {
                const bool fixed_rounds = (mode == 1);
                bolt::vk::GpuSolveOptions gopts;
                gopts.max_rounds = fixed_rounds ? std::max(1, cpu_sol.rounds) : max_rounds;
                gopts.stop_tol = fixed_rounds ? -1.0f : 0.0f;
                gopts.check_interval = 1;
                gopts.download_vectors = true;

                bolt::vk::GpuSolveResult gres =
                    bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);

                const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
                const CompareStats xu_st = compare_colour(gres.xu, cpu_sol.xu);
                const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
                const std::vector<Colour> b_gpu =
                    download_vec4(ctx, gres.buffers.b, static_cast<uint32_t>(asm_scene.numbering.unknown_count));
                const CompareStats b_st = compare_colour(b_gpu, b_cpu);
                const uint64_t nan_total = u_st.nonfinite + xu_st.nonfinite + in_st.nonfinite;

                const PassWork pw = pass_work(assets, links, gres.rounds);
                std::printf("\n[%s GPU solve]\n", fixed_rounds ? "exact-round parity" : "natural stop_tol=0");
                std::printf("  rounds: CPU=%d GPU=%d   last_change: CPU=%.9g GPU=%.9g   stop=%.9g\n", cpu_sol.rounds,
                            gres.rounds, static_cast<double>(cpu_sol.last_change),
                            static_cast<double>(gres.last_change), static_cast<double>(numerics().solve_stop));
                std::printf("  rel_L2(u)=%.6e  max_abs_diff(u)=%.6e  rel_L2(in_field)=%.6e  rel_L2(xu)=%.6e  "
                            "rel_L2(b)=%.6e  NaN/Inf=%llu (%llu)\n",
                            u_st.rel_l2, u_st.max_abs, in_st.rel_l2, xu_st.rel_l2, b_st.rel_l2,
                            static_cast<unsigned long long>(nan_total),
                            static_cast<unsigned long long>(u_st.nonfinite + in_st.nonfinite));
                std::printf("  timing: cpu_solve_ms=%.4f  gpu_total_gpu_ms=%.4f  gpu_loop_wall_ms=%.4f  "
                            "speedup(cpu/gpu_total)=%.2fx  speedup(cpu/gpu_wall)=%.2fx\n",
                            cpu_solve_ms, gres.total_gpu_ms, gres.wall_ms,
                            gres.total_gpu_ms > 0.0 ? cpu_solve_ms / gres.total_gpu_ms : 0.0,
                            gres.wall_ms > 0.0 ? cpu_solve_ms / gres.wall_ms : 0.0);
                std::printf("  per-pass GPU breakdown:\n");
                print_pass_line("transport", gres.transport_gpu_ms, gres.rounds, pw.transport);
                print_pass_line("cell_apply", gres.cell_apply_gpu_ms, gres.rounds, pw.cell);
                print_pass_line("relation", gres.relation_gpu_ms, gres.rounds, pw.relation);
                print_pass_line("reduce", gres.reduce_gpu_ms, gres.rounds, pw.reduce);
                print_pass_line("total", gres.total_gpu_ms, gres.rounds, pw.total);

                const bool ok = (u_st.rel_l2 < 1e-4) && (in_st.rel_l2 < 1e-4) && (nan_total == 0);
                std::printf("  parity gate (rel_L2(u)<1e-4, rel_L2(in_field)<1e-4, 0 NaN/Inf): %s\n",
                            ok ? "PASS" : "FAIL");
                if (!ok) {
                    overall_pass = false;
                }
                bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
            }

            // Batched convergence verification on the same CPU frame (reuses ops, transport, side.S, side.laid_in).
            {
                const int intervals[3] = {1, 4, 8};
                // Odd fixed round count exercises partial final batches (R % 4 != 0, R % 8 != 0) and odd final parity.
                const int fixed_r = std::max(5, cpu_sol.rounds) | 1;

                std::printf("\n[batched fixed-round parity vs check_interval=1: R=%d]\n", fixed_r);
                std::vector<Colour> u_ref, in_ref;
                double fixed_wall_ci1 = 0.0;
                for (int idx = 0; idx < 3; ++idx) {
                    const int ci = intervals[idx];
                    bolt::vk::GpuSolveOptions gopts;
                    gopts.max_rounds = fixed_r;
                    gopts.stop_tol = -1.0f;
                    gopts.check_interval = ci;
                    gopts.download_vectors = true;

                    bolt::vk::GpuSolveResult gres =
                        bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);

                    if (ci == 1) {
                        u_ref = gres.u;
                        in_ref = gres.in_field;
                        fixed_wall_ci1 = gres.wall_ms;
                    }
                    const CompareStats u_st = compare_colour(gres.u, u_ref);
                    const CompareStats in_st = compare_colour(gres.in_field, in_ref);
                    const uint64_t nan_total = u_st.nonfinite + in_st.nonfinite;
                    const double wall_speedup = gres.wall_ms > 0.0 ? fixed_wall_ci1 / gres.wall_ms : 0.0;
                    const bool ok = (gres.rounds == fixed_r) && (u_st.rel_l2 < 1e-4) &&
                                    (in_st.rel_l2 < 1e-4) && (nan_total == 0);
                    std::printf("  check_interval=%d: rounds=%d  rel_L2(u vs ci=1)=%.6e  rel_L2(in_field vs ci=1)=%.6e  "
                                "NaN/Inf=%llu  wall_ms=%.4f  total_gpu_ms=%.4f  wall_speedup=%.2fx  gate=%s\n",
                                ci, gres.rounds, u_st.rel_l2, in_st.rel_l2,
                                static_cast<unsigned long long>(nan_total), gres.wall_ms, gres.total_gpu_ms,
                                wall_speedup, ok ? "PASS" : "FAIL");
                    if (!ok) {
                        overall_pass = false;
                    }
                    bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
                }

                std::printf("\n[batched natural convergence: check_interval = 1, 4, 8]\n");
                double nat_wall_ci1 = 0.0;
                for (int idx = 0; idx < 3; ++idx) {
                    const int ci = intervals[idx];
                    bolt::vk::GpuSolveOptions gopts;
                    gopts.max_rounds = max_rounds;
                    gopts.stop_tol = 0.0f;
                    gopts.check_interval = ci;
                    gopts.download_vectors = true;

                    bolt::vk::GpuSolveResult gres =
                        bolt::vk::solve_gpu(ctx, assets, links, side.S, side.laid_in, gopts);

                    const CompareStats u_st = compare_colour(gres.u, cpu_sol.u);
                    const CompareStats in_st = compare_colour(gres.in_field, cpu_sol.in_field);
                    const uint64_t nan_total = u_st.nonfinite + in_st.nonfinite;
                    if (ci == 1) {
                        nat_wall_ci1 = gres.wall_ms;
                    }
                    const double wall_speedup = gres.wall_ms > 0.0 ? nat_wall_ci1 / gres.wall_ms : 0.0;
                    const bool ok = (gres.rounds < max_rounds) &&
                                    (gres.last_change <= numerics().solve_stop) && (u_st.rel_l2 < 1e-2) &&
                                    (in_st.rel_l2 < 1e-2) && (nan_total == 0);
                    std::printf("  check_interval=%d: rounds=%d last_change=%.9g (stop=%.9g)  "
                                "rel_L2(u vs CPU)=%.6e  rel_L2(in_field vs CPU)=%.6e  NaN/Inf=%llu  "
                                "wall_ms=%.4f  total_gpu_ms=%.4f  wall_speedup=%.2fx  gate=%s\n",
                                ci, gres.rounds, static_cast<double>(gres.last_change),
                                static_cast<double>(numerics().solve_stop), u_st.rel_l2, in_st.rel_l2,
                                static_cast<unsigned long long>(nan_total), gres.wall_ms, gres.total_gpu_ms,
                                wall_speedup, ok ? "PASS" : "FAIL");
                    if (!ok) {
                        overall_pass = false;
                    }
                    bolt::vk::destroy_solve_buffers(ctx, gres.buffers);
                }
            }

            bolt::vk::destroy_cell_assets(ctx, assets);
            bolt::vk::destroy_transport_links(ctx, links);
            std::printf("\nVK_SOLVE_CHECK scene=%s %s\n", scene_name.c_str(), overall_pass ? "PASS" : "FAIL");
            return overall_pass ? 0 : 2;
        }
    }

}  // namespace

int main(int argc, char** argv) {
    int device_index = -1;
    std::string scene_name = "enclosure";
    int rounds = 2000;
    int n_bins = 8, k_bins = 4, lp = 1, ld = 1;
    std::vector<std::string> bare;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else if (a == "--rounds" && i + 1 < argc) {
            rounds = std::atoi(argv[++i]);
        } else if (a.find('=') == std::string::npos) {
            bare.push_back(a);
        } else if (a.rfind("n=", 0) == 0) {
            n_bins = std::atoi(a.c_str() + 2);
        } else if (a.rfind("K=", 0) == 0) {
            k_bins = std::atoi(a.c_str() + 2);
        } else if (a.rfind("lp=", 0) == 0) {
            lp = std::atoi(a.c_str() + 3);
        } else if (a.rfind("ld=", 0) == 0) {
            ld = std::atoi(a.c_str() + 3);
        }
    }
    if (!bare.empty()) {
        scene_name = bare[0];
    }
    if (bare.size() >= 2) {
        rounds = std::atoi(bare[1].c_str());
    }

    try {
        return run_check(device_index, scene_name, rounds, n_bins, k_bins, lp, ld);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_SOLVE_CHECK FAILED: %s\n", e.what());
        return 4;
    }
}
