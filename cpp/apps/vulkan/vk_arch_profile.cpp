// Multi-Scene SpectraSim-RT / SpectraSim-GF Workload Profiler + GPU Empty-Space Transport Builder
// certification against CPU bolt::make_transport and CPU bolt::solve.
//
// Usage:
//   vk_arch_profile [--device N] [--scenes s1,s2,...] [--n N] [--K K] [--width W] [--height H] [--spp S]
//                   [--samples-per-entry R] [--g G] [--reps R] [--bench-iters B] [--max-rounds R]
//                   [--check-interval CI] [--batch-spp B] [--validate] [--sync-validation]

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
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
#include "bolt/vulkan/pathtrace_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"

namespace {

    using namespace bolt;
    using namespace bolt::vk;
    using Clock = std::chrono::steady_clock;

    constexpr double kMiB = 1024.0 * 1024.0;

    double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    double median_of(std::vector<double> v) {
        if (v.empty()) {
            return 0.0;
        }
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }

    double rel_l2_colours(const std::vector<Colour>& a, const std::vector<Colour>& b, uint64_t* nonfinite = nullptr) {
        const std::size_t n = std::min(a.size(), b.size());
        long double d2 = 0.0L, r2 = 0.0L;
        uint64_t bad = static_cast<uint64_t>(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
        for (std::size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 3; ++c) {
                const double va = static_cast<double>(a[i][c]);
                const double vb = static_cast<double>(b[i][c]);
                if (!std::isfinite(va) || !std::isfinite(vb)) {
                    ++bad;
                    continue;
                }
                const long double d = static_cast<long double>(va - vb);
                d2 += d * d;
                r2 += static_cast<long double>(vb) * static_cast<long double>(vb);
            }
        }
        if (nonfinite != nullptr) {
            *nonfinite = bad;
        }
        return r2 > 0.0L ? std::sqrt(static_cast<double>(d2 / r2)) : std::sqrt(static_cast<double>(d2));
    }

    std::string json_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 2);
        for (const char ch : s) {
            if (ch == '"' || ch == '\\') {
                out.push_back('\\');
                out.push_back(ch);
            } else if (static_cast<unsigned char>(ch) >= 32u) {
                out.push_back(ch);
            }
        }
        return out;
    }

    struct JsonLine {
        std::ostringstream os;
        bool first = true;

        JsonLine() { os << '{'; }
        void sep() {
            if (!first) {
                os << ',';
            }
            first = false;
        }
        void s(const std::string& k, const std::string& v) {
            sep();
            os << '"' << k << "\":\"" << json_escape(v) << '"';
        }
        void d(const std::string& k, double v) {
            sep();
            os << '"' << k << "\":";
            if (std::isfinite(v)) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.9g", v);
                os << buf;
            } else {
                os << "null";
            }
        }
        void u(const std::string& k, uint64_t v) {
            sep();
            os << '"' << k << "\":" << std::to_string(v);
        }
        void i(const std::string& k, int v) {
            sep();
            os << '"' << k << "\":" << std::to_string(v);
        }
        std::string str() {
            os << '}';
            return os.str();
        }
    };

    struct PassTotals {
        double flops = 0.0;
        double bytes = 0.0;
    };

    PassTotals solver_pass_bytes(const GpuCellAssetTable& assets, const GpuTransportLinks& links, int rounds) {
        const double n = static_cast<double>(assets.unknown_count);
        const double ec = static_cast<double>(assets.entry_count);
        const double r = static_cast<double>(std::max(0, rounds));
        const double wbytes = assets.fp16_weights ? 12.0 : 20.0;
        const double gwbytes = links.fp16_weights ? 12.0 : 20.0;
        const double hwbytes = links.fp16_weights ? 6.0 : 8.0;
        PassTotals t, c, g, red;
        t.flops = 6.0 * links.h_nnz + 3.0 * n;
        t.bytes = hwbytes * links.h_nnz + 4.0 * (ec + 1.0) + 16.0 * links.h_buckets.non_empty_rows + 32.0 * n;
        c.flops = 6.0 * assets.total_nnz + 3.0 * assets.buckets.non_empty_rows;
        c.bytes = wbytes * assets.total_nnz + 16.0 * assets.buckets.non_empty_rows + 32.0 * n;
        g.flops = links.has_relation ? (6.0 * links.g_nnz + 3.0 * links.g_buckets.non_empty_rows) : 0.0;
        g.bytes = links.has_relation ? (gwbytes * links.g_nnz + 16.0 * links.g_buckets.non_empty_rows + 36.0 * n) : 0.0;
        red.flops = 15.0 * n;
        red.bytes = 80.0 * n;
        PassTotals tot;
        tot.flops = r * (t.flops + c.flops + g.flops + red.flops);
        tot.bytes = r * (t.bytes + c.bytes + g.bytes + red.bytes);
        return tot;
    }

    struct SolveSummary {
        double total_gpu_ms = 0.0;
        int rounds = 0;
        float last_change = 0.0f;
        std::vector<Colour> u, xu, in_field;
    };

    SolveSummary run_solve_once(SolverGpu& solver, const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                                const std::vector<Colour>& S, const std::vector<Colour>& laid_in, GpuSolveOptions opts,
                                bool keep_vectors) {
        opts.download_vectors = keep_vectors;
        opts.keep_gpu_buffers = false;
        GpuSolveResult r = solver.solve(assets, links, S, laid_in, opts);
        SolveSummary out;
        out.total_gpu_ms = r.total_gpu_ms;
        out.rounds = r.rounds;
        out.last_change = r.last_change;
        if (keep_vectors) {
            out.u = std::move(r.u);
            out.xu = std::move(r.xu);
            out.in_field = std::move(r.in_field);
        }
        return out;
    }

    double energy_max_abs_err(const Transport& t, const Interface& itf, uint64_t* nonfinite_out) {
        const std::size_t n = static_cast<std::size_t>(itf.entry_count());
        std::vector<double> colsum(n, 0.0);
        uint64_t bad = 0;
        for (int r = 0; r < t.H.rows(); ++r) {
            for (int k = t.H.start[static_cast<std::size_t>(r)]; k < t.H.start[static_cast<std::size_t>(r + 1)]; ++k) {
                const double v = static_cast<double>(t.H.vals[static_cast<std::size_t>(k)]);
                const int c = t.H.cols[static_cast<std::size_t>(k)];
                if (!std::isfinite(v)) {
                    ++bad;
                    continue;
                }
                if (c >= 0 && static_cast<std::size_t>(c) < n) {
                    colsum[static_cast<std::size_t>(c)] += v;
                }
            }
        }
        double max_err = 0.0;
        for (std::size_t e = 0; e < n; ++e) {
            const double s = static_cast<double>(t.sink[e]);
            if (!std::isfinite(s)) {
                ++bad;
                continue;
            }
            if (itf.entry_side(static_cast<int>(e)) == SIDE_OUT) {
                max_err = std::max(max_err, std::fabs(colsum[e] + s - 1.0));
            }
        }
        if (nonfinite_out != nullptr) {
            *nonfinite_out = bad;
        }
        return max_err;
    }

    double sink_rel_l2(const std::vector<Real>& a, const std::vector<Real>& b) {
        long double d2 = 0.0L, r2 = 0.0L;
        const std::size_t n = std::min(a.size(), b.size());
        for (std::size_t i = 0; i < n; ++i) {
            const long double d = static_cast<long double>(a[i]) - static_cast<long double>(b[i]);
            d2 += d * d;
            r2 += static_cast<long double>(b[i]) * static_cast<long double>(b[i]);
        }
        return r2 > 0.0L ? std::sqrt(static_cast<double>(d2 / r2)) : 0.0;
    }

    double count_nonfinite_rgb(const std::vector<float>& rgb) {
        uint64_t bad = 0;
        for (const float v : rgb) {
            if (!std::isfinite(v)) {
                ++bad;
            }
        }
        return static_cast<double>(bad);
    }

    double mean_rgb(const std::vector<float>& rgb) {
        if (rgb.empty()) {
            return 0.0;
        }
        double s = 0.0;
        uint64_t cnt = 0;
        for (const float v : rgb) {
            if (std::isfinite(v)) {
                s += static_cast<double>(v);
                ++cnt;
            }
        }
        return cnt > 0 ? s / static_cast<double>(cnt) : 0.0;
    }

    std::vector<std::string> split_csv(const std::string& s) {
        std::vector<std::string> out;
        std::size_t pos = 0;
        while (pos <= s.size()) {
            const std::size_t comma = s.find(',', pos);
            std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            const std::size_t a = item.find_first_not_of(" \t");
            const std::size_t b = item.find_last_not_of(" \t");
            if (a != std::string::npos) {
                out.push_back(item.substr(a, b - a + 1));
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
        return out;
    }

    struct Options {
        int device_index = -1;
        std::string scenes = "enclosure,blog_spheres,workshop,three_rooms,two_lamps";
        int n_bins = 8;
        int k_bins = 4;
        int width = 1920;
        int height = 1080;
        uint32_t pt_spp = 32;
        int samples_per_entry = 256;
        int g = 2;
        int reps = 1;
        int bench_iters = 5;
        int max_rounds = 2000;
        int check_interval = 4;
        uint32_t batch_spp = 1;
        bool validate = false;
        bool sync_validation = false;
        bool run_pt = true;
    };

    void print_usage(const char* argv0) {
        std::printf("Usage: %s [--device N] [--scenes s1,s2,...] [--n N] [--K K] [--width W] [--height H] [--spp S]\n"
                    "          [--samples-per-entry R] [--g G] [--reps R] [--bench-iters B] [--max-rounds R]\n"
                    "          [--check-interval CI] [--batch-spp B] [--validate] [--sync-validation] [--no-pt]\n",
                    argv0);
    }

    struct SceneReport {
        std::string scene;
        JsonLine j;
        bool gates_ok = false;
        double energy_err = 0.0, hu_rel = 0.0, hu_xu_rel = 0.0, tb_ms = 0.0, cpu_asm_s = 0.0, speedup_asm = 0.0,
               speedup_et = 0.0;
        double mrays_s = 0.0, solve_h_u_rel = 0.0, solve_ms = 0.0, solve_gbs = 0.0, solve_vram = 0.0, solve_rel = 0.0;
        double vis_ms = 0.0, spot_ms = 0.0, mask_ms = 0.0;
        double flight_ms = 0.0, flight_spp_px = 0.0, pt_ms_spp = 0.0, pt_eq_spp_ms = 0.0, pt_msegs = 0.0, rt_pct = 0.0;
    };

    SceneReport run_one_scene(const VkContext& ctx, const Options& opt, FlightReaderGpu& flight_reader,
                              const std::string& name, bool validate_enabled) {
        SceneReport rep;
        rep.scene = name;
        JsonLine& J = rep.j;
        J.s("scene", name);
        J.s("device", ctx.features().device_name);
        J.i("width", opt.width);
        J.i("height", opt.height);
        J.i("n", opt.n_bins);
        J.i("K", opt.k_bins);
        J.i("samples_per_entry", opt.samples_per_entry);

        std::printf("\n============================================================\n");
        std::printf("SCENE: %s (n=%d K=%d, image %dx%d, samples_per_entry=%d)\n", name.c_str(), opt.n_bins, opt.k_bins,
                    opt.width, opt.height, opt.samples_per_entry);
        std::printf("============================================================\n");
        std::fflush(stdout);

        Scene loaded = load_scene(name, opt.width, opt.height);
        auto scene_ptr = std::make_shared<const Scene>(std::move(loaded));
        const int events = walk_cut(largest_albedo(*scene_ptr));
        const int steps = 4 * events;

        KindChoice kind;
        kind.formula = true;
        kind.sky_d = 0;
        kind.sources_as_rays = false;
        kind.lattice.l_p = 1;
        kind.lattice.l_d = 1;
        kind.lattice.l_u = opt.k_bins;
        kind.lattice.order = 0;
        kind.lattice.direction_tent = true;
        UnifiedScene unified = unified_scene(scene_ptr, opt.n_bins, opt.k_bins, {}, kind);
        std::vector<UnifiedCell> cells = std::move(unified.cells);

        // ---- (1) CPU assembly and geometric reference transport ----
        const auto ta0 = Clock::now();
        AssembledScene asm_scene = assemble(cells, 8, 8, EMPTY_TABLE_C_DEFAULT);
        const double cpu_assemble_ms = ms_since(ta0);
        J.d("cpu_assemble_ms", cpu_assemble_ms);

        const auto tet0 = Clock::now();
        {
            EmptyTable et = empty_table(asm_scene.faces, 8, EMPTY_TABLE_C_DEFAULT);
            (void)et;
        }
        const double cpu_empty_table_ms = ms_since(tet0);
        J.d("cpu_empty_table_ms", cpu_empty_table_ms);

        const auto tmt0 = Clock::now();
        Transport transport_cpu = make_transport(asm_scene);
        const double cpu_mt_ms = ms_since(tmt0);
        J.d("cpu_make_transport_ms", cpu_mt_ms);

        std::printf("[1] CPU assembly: assemble=%.3f ms, empty_table=%.3f ms, make_transport=%.3f ms | "
                    "entries=%d cpu_H_nnz=%zu\n",
                    cpu_assemble_ms, cpu_empty_table_ms, cpu_mt_ms, asm_scene.faces.entry_count(),
                    transport_cpu.H.vals.size());
        std::fflush(stdout);

        GpuScene gpu_scene = upload_scene(ctx, *scene_ptr, &asm_scene, nullptr);

        {
            // ---- GPU Transport Build (timed by GPU timestamps after clock warmup) ----
            TransportGpuOptions tb_opts;
            tb_opts.samples_per_entry = opt.samples_per_entry;
            TransportBuilderGpu builder(ctx, gpu_scene, asm_scene, tb_opts);

            {
                const auto wt0 = Clock::now();
                while (ms_since(wt0) < 600.0) {
                    (void)builder.run_batch(16);
                }
            }
            std::vector<double> tb_totals, tb_traces, tb_csrs;
            for (int it = 0; it < std::max(3, opt.bench_iters); ++it) {
                for (const TransportGpuStats& s : builder.run_batch(16)) {
                    tb_totals.push_back(s.gpu_total_ms);
                    tb_traces.push_back(s.gpu_trace_ms);
                    tb_csrs.push_back(s.gpu_csr_ms);
                }
            }
            const TransportGpuStats single_s = builder.run();
            Transport t_gpu = builder.download_transport();
            const TransportGpuStats tb_stats = builder.last_stats();

            const double gpu_tb_ms = median_of(tb_totals);
            const double gpu_trace_ms = median_of(tb_traces);
            const double gpu_csr_ms = median_of(tb_csrs);
            const double gpu_wall_ms = single_s.wall_ms;
            uint64_t tb_nonfinite = 0;
            const double energy_err = energy_max_abs_err(t_gpu, asm_scene.faces, &tb_nonfinite);

            std::printf("[1a] GPU Transport Build: GPU total=%.3f ms (trace=%.3f, CSR=%.3f, wall=%.3f) | "
                        "rays=%llu (%.1f/entry) energy max|sumH+sink-1|=%.3e | speedup vs assemble=%.1fx vs "
                        "empty_table=%.1fx\n",
                        gpu_tb_ms, gpu_trace_ms, gpu_csr_ms, gpu_wall_ms,
                        static_cast<unsigned long long>(tb_stats.rays_traced),
                        static_cast<double>(tb_stats.rays_per_entry), energy_err,
                        gpu_tb_ms > 0.0 ? cpu_assemble_ms / gpu_tb_ms : 0.0,
                        gpu_tb_ms > 0.0 ? cpu_empty_table_ms / gpu_tb_ms : 0.0);
            std::fflush(stdout);

            // Solved flux vector for H*u action parity is filled after CPU solve below; keep builder alive.
            // ---- CPU builder / lamp / relation / solve (same pipeline as vk_solve_check) ----
            std::vector<const UnifiedCell*> ptrs;
            ptrs.reserve(cells.size());
            for (const UnifiedCell& c : cells) {
                ptrs.push_back(&c);
            }
            Carrier carrier(ptrs);
            Channels channels(carrier, asm_scene);

            FieldBuildCounts bcounts;
            bcounts.l_p = 1;
            bcounts.l_d = 1;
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
                chosen[c] =
                    (cell.geometry.has_region() && cell.declaration.gives != Gives::FIELD_ONLY && cell.rays.present())
                        ? 1
                        : 0;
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
            kc.l_p = 1;
            kc.l_d = 1;
            kc.max_events = events;
            kc.max_steps = 64 * std::max(1, events);
            kc.stream = 11 + 2000;
            kc.share = ShareSetting::NEEDED;
            EntryRelation relation = exit_relation(carrier, asm_scene, ops, chosen, kc, nullptr, &channels);
            const EntryRelation* rel_ptr = &relation;

            Transport transport_cpu_ops = make_transport(asm_scene, ops.mode);

            SolveOptions sopts;
            sopts.max_rounds = opt.max_rounds;
            sopts.coarse_block = COARSE_NONE;
            sopts.compressed = false;
            const auto tcs0 = Clock::now();
            FieldSolution cpu_sol = solve(cells, ops, asm_scene, side.S, side.laid_in, sopts, rel_ptr);
            const double cpu_solve_ms = ms_since(tcs0);

            // H*u matrix-vector parity on the solved flux vector.
            std::vector<Colour> hu_cpu, hu_gpu, hu_ops_cpu;
            apply_transport(transport_cpu, cpu_sol.u, hu_cpu);
            apply_transport(t_gpu, cpu_sol.u, hu_gpu);
            apply_transport(transport_cpu_ops, cpu_sol.u, hu_ops_cpu);
            uint64_t hu_nan = 0, hu_nan2 = 0;
            const double hu_rel = rel_l2_colours(hu_gpu, hu_cpu, &hu_nan);
            const double hu_rel_ops = rel_l2_colours(hu_gpu, hu_ops_cpu, &hu_nan2);
            const double hu_cpu_geom_vs_ops = rel_l2_colours(hu_cpu, hu_ops_cpu);
            const double sink_rel = sink_rel_l2(t_gpu.sink, transport_cpu.sink);
            hu_nan += hu_nan2 + tb_nonfinite;

            // Refinement check at 4x samples_per_entry (e.g. 1024 rays/out-entry) on the same builder.
            double hu_rel_4x = 0.0, energy_err_4x = 0.0, gpu_tb_ms_4x = 0.0;
            uint64_t rays_per_entry_4x = 0, h_nnz_4x = 0, nan_4x = 0;
            {
                builder.set_samples_per_entry(opt.samples_per_entry * 4);
                const auto wt0 = Clock::now();
                while (ms_since(wt0) < 400.0) {
                    (void)builder.run_batch(8);
                }
                std::vector<double> t4;
                for (int it = 0; it < 5; ++it) {
                    for (const TransportGpuStats& st : builder.run_batch(8)) {
                        t4.push_back(st.gpu_total_ms);
                    }
                }
                gpu_tb_ms_4x = median_of(t4);
                Transport t4_gpu = builder.download_transport();
                uint64_t tb_nf4 = 0;
                energy_err_4x = energy_max_abs_err(t4_gpu, asm_scene.faces, &tb_nf4);
                std::vector<Colour> hu_gpu4;
                apply_transport(t4_gpu, cpu_sol.u, hu_gpu4);
                uint64_t hu_nf4 = 0;
                hu_rel_4x = rel_l2_colours(hu_gpu4, hu_cpu, &hu_nf4);
                nan_4x = tb_nf4 + hu_nf4;
                rays_per_entry_4x = builder.last_stats().rays_per_entry;
                h_nnz_4x = static_cast<uint64_t>(t4_gpu.H.vals.size());
                builder.set_samples_per_entry(opt.samples_per_entry);
            }

            const double speedup_asm = gpu_tb_ms > 0.0 ? cpu_assemble_ms / gpu_tb_ms : 0.0;
            const double speedup_et = gpu_tb_ms > 0.0 ? cpu_empty_table_ms / gpu_tb_ms : 0.0;
            const double mrays_total =
                gpu_tb_ms > 0.0 ? static_cast<double>(tb_stats.rays_traced) / (gpu_tb_ms * 1e-3) * 1e-6 : 0.0;
            const double mrays_trace =
                gpu_trace_ms > 0.0 ? static_cast<double>(tb_stats.rays_traced) / (gpu_trace_ms * 1e-3) * 1e-6 : 0.0;

            J.d("gpu_tb_ms", gpu_tb_ms);
            J.d("gpu_tb_min_ms", *std::min_element(tb_totals.begin(), tb_totals.end()));
            J.d("gpu_tb_trace_ms", gpu_trace_ms);
            J.d("gpu_tb_csr_ms", gpu_csr_ms);
            J.d("gpu_tb_wall_ms", gpu_wall_ms);
            J.d("tb_download_ms", tb_stats.download_ms);
            J.u("rays_traced", tb_stats.rays_traced);
            J.i("rays_per_entry", static_cast<int>(tb_stats.rays_per_entry));
            J.i("pos_side", static_cast<int>(tb_stats.pos_side));
            J.i("dir_side", static_cast<int>(tb_stats.dir_side));
            J.u("exposed_out_count", tb_stats.exposed_out_count);
            J.u("entry_count", tb_stats.entry_count);
            J.d("mrays_s_total", mrays_total);
            J.d("mrays_s_trace", mrays_trace);
            J.u("cpu_h_nnz", static_cast<uint64_t>(transport_cpu.H.vals.size()));
            J.u("gpu_h_nnz", static_cast<uint64_t>(t_gpu.H.vals.size()));
            J.d("energy_max_err", energy_err);
            J.d("sink_rel_l2", sink_rel);
            J.d("h_u_rel_l2", hu_rel);
            J.d("h_u_rel_l2_4x", hu_rel_4x);
            J.d("gpu_tb_ms_4x", gpu_tb_ms_4x);
            J.d("energy_max_err_4x", energy_err_4x);
            J.u("rays_per_entry_4x", rays_per_entry_4x);
            J.u("gpu_h_nnz_4x", h_nnz_4x);
            J.d("h_u_rel_l2_vs_ops_h", hu_rel_ops);
            J.d("cpu_geom_vs_ops_hu_rel_l2", hu_cpu_geom_vs_ops);
            J.d("tb_speedup_vs_assemble", speedup_asm);
            J.d("tb_speedup_vs_empty_table", speedup_et);
            J.d("tb_vram_mib", static_cast<double>(builder.vram_bytes()) / kMiB);

            std::printf("[1b] Transport Parity: H*u rel_L2=%.6e (vs post-ops H=%.6e, cpu geom-vs-ops=%.3e) "
                        "Mrays/s(total)=%.1f Mrays/s(trace)=%.1f sink_rel_L2=%.3e nnz cpu=%zu gpu=%zu | NaN/Inf=%llu\n",
                        hu_rel, hu_rel_ops, hu_cpu_geom_vs_ops, mrays_total, mrays_trace, sink_rel,
                        transport_cpu.H.vals.size(), t_gpu.H.vals.size(), static_cast<unsigned long long>(hu_nan));
            std::printf("    4x refine (%llu rays/entry): GPU total=%.3f ms, H*u rel_L2=%.6e, energy max err=%.3e, "
                        "NaN/Inf=%llu\n",
                        static_cast<unsigned long long>(rays_per_entry_4x), gpu_tb_ms_4x, hu_rel_4x, energy_err_4x,
                        static_cast<unsigned long long>(nan_4x));
            std::fflush(stdout);

            // Shared raster target + Flight field for Phase 2 style P0 clock boosting and stages 3-4.
            RasterizerGpu raster(ctx);
            GpuVisibilityBuffer vis_buf =
                raster.create_visibility_buffer(static_cast<uint32_t>(opt.width), static_cast<uint32_t>(opt.height));
            const GpuCamera gpu_cam = make_gpu_camera(scene_ptr->camera, gpu_scene.info.scene_radius);
            GpuFlightField flight_field =
                upload_flight_field(ctx, *scene_ptr, carrier, asm_scene, cpu_sol, nullptr, gpu_scene);
            const auto boost_clocks = [&](const GpuReadOptions& base_opts) {
                GpuReadOptions wopts = base_opts;
                wopts.download_rgb = false;
                const auto wt0 = Clock::now();
                (void)raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf);
                int wi = 0;
                while (true) {
                    (void)flight_reader.read(gpu_scene, gpu_cam, vis_buf, flight_field, wopts);
                    ++wi;
                    if (ms_since(wt0) >= 800.0 && wi >= 8) {
                        break;
                    }
                }
            };
            GpuReadOptions warm_opts;
            warm_opts.g = opt.g;
            warm_opts.reps = opt.reps;
            warm_opts.use_complement = true;
            warm_opts.use_wavefront = true;
            warm_opts.download_rgb = false;

            // ---- (2) Sparse Field Solver: solve_gpu fp16 ci=4 vs CPU solve + GPU-H solver parity ----
            GpuCellAssetTable assets16 = upload_cell_assets(ctx, ops, asm_scene, rel_ptr, true);
            GpuCellAssetTable assets32 = upload_cell_assets(ctx, ops, asm_scene, rel_ptr, false);
            GpuTransportLinks links_cpu16 = upload_transport_links(ctx, transport_cpu_ops, asm_scene, rel_ptr, true);
            GpuTransportLinks links_gpu16 = upload_transport_links(ctx, t_gpu, asm_scene, rel_ptr, true);
            GpuTransportLinks links_cpu32 = upload_transport_links(ctx, transport_cpu, asm_scene, rel_ptr, false);
            GpuTransportLinks links_gpu32 = upload_transport_links(ctx, t_gpu, asm_scene, rel_ptr, false);

            GpuSolveOptions g16;
            g16.max_rounds = opt.max_rounds;
            g16.stop_tol = 0.0f;
            g16.check_interval = opt.check_interval;
            g16.fp16_weights = true;
            SolverGpu solver(ctx);
            boost_clocks(warm_opts);
            (void)run_solve_once(solver, assets16, links_cpu16, side.S, side.laid_in, g16, false);
            std::vector<double> s_times;
            for (int bi = 0; bi < opt.bench_iters; ++bi) {
                SolveSummary sr = run_solve_once(solver, assets16, links_cpu16, side.S, side.laid_in, g16, false);
                s_times.push_back(sr.total_gpu_ms);
            }
            SolveSummary s16 = run_solve_once(solver, assets16, links_cpu16, side.S, side.laid_in, g16, true);
            const double solve_gpu_ms = median_of(s_times);
            const PassTotals sw = solver_pass_bytes(assets16, links_cpu16, s16.rounds);
            const double eff_gbs = solve_gpu_ms > 0.0 ? (sw.bytes / (solve_gpu_ms * 1e-3)) * 1e-9 : 0.0;
            const double links_vram_mib = static_cast<double>(links_cpu16.vram_bytes) / kMiB;
            const double assets_vram_mib = static_cast<double>(assets16.vram_bytes) / kMiB;
            const double vram_mib = assets_vram_mib + links_vram_mib;
            uint64_t s_nan = 0;
            const double s_rel_u = rel_l2_colours(s16.u, cpu_sol.u, &s_nan);
            uint64_t s_nan2 = 0;
            const double s_rel_in = rel_l2_colours(s16.in_field, cpu_sol.in_field, &s_nan2);
            s_nan += s_nan2;

            // GPU H plugged into solve_gpu: fixed-round parity vs CPU H (same assets, same S/laid_in, fp32 H).
            GpuSolveOptions fopts;
            fopts.max_rounds = std::max(1, cpu_sol.rounds);
            fopts.stop_tol = -1.0f;
            fopts.check_interval = opt.check_interval;
            fopts.fp16_weights = false;
            SolveSummary fixed_cpu_h = run_solve_once(solver, assets32, links_cpu32, side.S, side.laid_in, fopts, true);
            SolveSummary fixed_gpu_h = run_solve_once(solver, assets32, links_gpu32, side.S, side.laid_in, fopts, true);
            uint64_t sh_nan = 0;
            const double solve_h_u_rel = rel_l2_colours(fixed_gpu_h.u, fixed_cpu_h.u, &sh_nan);
            uint64_t sh_nan_cpu = 0;
            const double solve_h_u_rel_vs_cpu = rel_l2_colours(fixed_gpu_h.u, cpu_sol.u, &sh_nan_cpu);
            uint64_t xu_nan_a = 0, xu_nan_b = 0;
            const double xu_gpu_vs_cpu = rel_l2_colours(fixed_gpu_h.xu, fixed_cpu_h.xu, &xu_nan_a);
            const double xu_gpu_vs_cpu_sol = rel_l2_colours(fixed_gpu_h.xu, cpu_sol.xu, &xu_nan_b);
            sh_nan += sh_nan_cpu + xu_nan_a + xu_nan_b;

            // Also GPU H in fp16 H-links natural convergence.
            SolveSummary nat_gpu_h16 = run_solve_once(solver, assets16, links_gpu16, side.S, side.laid_in, g16, true);
            uint64_t sh16_nan_a = 0, sh16_nan_b = 0;
            const double nat_gpu_h16_rel_cpu = rel_l2_colours(nat_gpu_h16.u, s16.u, &sh16_nan_a);
            const double nat_gpu_h16_rel_ref = rel_l2_colours(nat_gpu_h16.u, cpu_sol.u, &sh16_nan_b);
            sh_nan += sh16_nan_a + sh16_nan_b;

            J.d("cpu_solve_ms", cpu_solve_ms);
            J.i("cpu_solve_rounds", cpu_sol.rounds);
            J.d("solve_fp16_ci4_ms", solve_gpu_ms);
            J.d("solve_fp16_min_ms", *std::min_element(s_times.begin(), s_times.end()));
            J.i("solve_fp16_rounds", s16.rounds);
            J.d("solve_fp16_last_change", static_cast<double>(s16.last_change));
            J.d("solve_eff_gbs", eff_gbs);
            J.d("solve_vram_mib", vram_mib);
            J.d("solve_assets_vram_mib", assets_vram_mib);
            J.d("solve_links_vram_mib", links_vram_mib);
            J.d("solve_rel_l2_u", s_rel_u);
            J.d("solve_rel_l2_in_field", s_rel_in);
            J.d("solve_gpu_h_u_rel_l2", solve_h_u_rel);
            J.d("solve_gpu_h_u_rel_l2_vs_cpu", solve_h_u_rel_vs_cpu);
            J.d("solve_gpu_hu_xu_rel_l2", xu_gpu_vs_cpu);
            J.d("solve_gpu_hu_xu_rel_l2_vs_cpu", xu_gpu_vs_cpu_sol);
            J.d("solve_gpu_h_fp16_nat_u_rel_l2_vs_cpuH", nat_gpu_h16_rel_cpu);
            J.d("solve_gpu_h_fp16_nat_u_rel_l2_vs_cpu", nat_gpu_h16_rel_ref);
            J.i("solve_gpu_h_fp16_nat_rounds", nat_gpu_h16.rounds);
            J.u("solve_nan", s_nan + sh_nan);

            std::printf(
                "[2] Solve GPU (fp16 ci=%d): %.3f ms (med/%d, min=%.3f) rounds=%d eff_GB/s=%.1f "
                "VRAM=%.2f MiB (assets=%.2f links=%.2f) u_rel_L2=%.3e in_rel_L2=%.3e | CPU solve=%.1f ms (%d rounds)\n",
                opt.check_interval, solve_gpu_ms, opt.bench_iters, *std::min_element(s_times.begin(), s_times.end()),
                s16.rounds, eff_gbs, vram_mib, assets_vram_mib, links_vram_mib, s_rel_u, s_rel_in, cpu_solve_ms,
                cpu_sol.rounds);
            std::printf("    GPU H in solve_gpu: fixed-round u_rel_L2=%.6e (vs CPU solve)=%.6e xu(H*u GPU) rel_L2=%.6e "
                        "(vs CPU xu=%.6e) | fp16 natural u_rel_L2=%.6e rounds=%d | NaN/Inf=%llu\n",
                        solve_h_u_rel, solve_h_u_rel_vs_cpu, xu_gpu_vs_cpu, xu_gpu_vs_cpu_sol, nat_gpu_h16_rel_ref,
                        nat_gpu_h16.rounds, static_cast<unsigned long long>(s_nan + sh_nan));
            std::fflush(stdout);

            destroy_transport_links(ctx, links_gpu32);
            destroy_transport_links(ctx, links_cpu32);
            destroy_transport_links(ctx, links_gpu16);
            destroy_transport_links(ctx, links_cpu16);
            destroy_cell_assets(ctx, assets32);
            destroy_cell_assets(ctx, assets16);

            // ---- (3) Hardware Raster + Shadow Culling (classic VkRenderPass) ----
            GpuSpotShadowMaps spot_maps{};
            if (gpu_scene.info.spot_lamp_count > 0) {
                spot_maps = raster.create_spot_shadow_maps(gpu_scene.info.spot_lamp_count, 512);
            }

            boost_clocks(warm_opts);
            std::vector<double> vis_times;
            for (int bi = 0; bi < opt.bench_iters; ++bi) {
                vis_times.push_back(raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf));
            }
            const double cam_vis_ms = median_of(vis_times);

            std::vector<double> spot_times;
            if (spot_maps.spot_count > 0) {
                (void)raster.render_spot_shadow_maps(*scene_ptr, gpu_scene, spot_maps);
                for (int bi = 0; bi < opt.bench_iters; ++bi) {
                    spot_times.push_back(raster.render_spot_shadow_maps(*scene_ptr, gpu_scene, spot_maps));
                }
            }
            const double spot_map_ms = median_of(spot_times);

            std::vector<double> mask_times;
            GpuCellLightMask cell_mask = raster.build_cell_light_masks(gpu_scene);
            mask_times.push_back(cell_mask.build_ms);
            for (int bi = 1; bi < std::max(3, opt.bench_iters); ++bi) {
                GpuCellLightMask tmp = raster.build_cell_light_masks(gpu_scene);
                mask_times.push_back(tmp.build_ms);
                raster.destroy_cell_light_mask(tmp);
            }
            const double cell_mask_ms = median_of(mask_times);
            const double mask_pairs =
                static_cast<double>(cell_mask.cell_count) * std::min<uint32_t>(cell_mask.area_light_count, 64u);
            const double culled_pct =
                mask_pairs > 0.0 ? 100.0 * static_cast<double>(cell_mask.culled_pair_count) / mask_pairs : 0.0;

            J.d("cam_vis_ms", cam_vis_ms);
            J.d("spot_map_ms", spot_map_ms);
            J.d("cell_mask_ms", cell_mask_ms);
            J.u("spot_count", spot_maps.spot_count);
            J.u("area_light_count", cell_mask.area_light_count);
            J.u("culled_pair_count", cell_mask.culled_pair_count);
            J.d("cell_mask_culled_pct", culled_pct);

            std::printf("[3] Raster + Shadow Culling: cam_vis=%.4f ms spot_map=%.4f ms (spots=%u) "
                        "cell_mask=%.4f ms (culled=%llu, %.2f%%)\n",
                        cam_vis_ms, spot_map_ms, spot_maps.spot_count, cell_mask_ms,
                        static_cast<unsigned long long>(cell_mask.culled_pair_count), culled_pct);
            std::fflush(stdout);

            // ---- (4) Flight Readout vs Equal-Time Vulkan-PT ----
            GpuReadOptions ropts;
            ropts.g = opt.g;
            ropts.reps = opt.reps;
            ropts.max_sharp_bounces = 16;
            ropts.stream = 11;
            ropts.use_complement = true;
            ropts.use_wavefront = true;
            ropts.spot_shadow_maps = spot_maps.spot_count > 0 ? &spot_maps : nullptr;
            ropts.cell_light_mask = cell_mask.cell_count > 0 ? &cell_mask : nullptr;
            ropts.use_spot_shadow_cull = spot_maps.spot_count > 0;
            ropts.use_cell_light_mask = cell_mask.cell_count > 0;
            ropts.download_rgb = false;

            boost_clocks(ropts);

            std::vector<double> f_times, d_times, w_times, v_times2;
            GpuReadResult last_read{};
            for (int bi = 0; bi < opt.bench_iters; ++bi) {
                GpuReadOptions bopts = ropts;
                bopts.download_rgb = (bi == opt.bench_iters - 1);
                v_times2.push_back(raster.render_camera_visibility(gpu_scene, gpu_cam, vis_buf));
                last_read = flight_reader.read(gpu_scene, gpu_cam, vis_buf, flight_field, bopts);
                f_times.push_back(last_read.flight_gpu_ms);
                d_times.push_back(last_read.diffuse_gpu_ms);
                w_times.push_back(last_read.wavefront_gpu_ms);
            }
            const double flight_ms = median_of(f_times);
            const double diff_ms = median_of(d_times);
            const double wf_ms = median_of(w_times);
            const double read_vis_ms = median_of(v_times2);
            const uint64_t shadow_rays = last_read.shadow_rays_traced;
            const uint64_t sharp_segs = last_read.sharp_segments_traced;
            const double npix = static_cast<double>(opt.width) * static_cast<double>(opt.height);
            const double flight_segs_px = npix > 0.0 ? static_cast<double>(shadow_rays + sharp_segs) / npix : 0.0;
            const double rgb_nan = count_nonfinite_rgb(last_read.rgb);
            const double rgb_mean = mean_rgb(last_read.rgb);
            const double read_rt_ms = diff_ms + wf_ms;
            const double read_simt_ms = std::max<double>(0.0, flight_ms - read_rt_ms);
            const double read_rt_pct = flight_ms > 0.0 ? 100.0 * read_rt_ms / flight_ms : 0.0;

            // Pipeline-level RT vs SIMT/GF split over measured GPU stages:
            // RT = GPU transport ray tracing (trace pass) + Flight ray passes (diffuse NEE + sharp wavefront);
            // SIMT/GF = SpMV solver + camera raster + spot shadow map raster + analytical mask compute.
            const double pipe_rt_ms = gpu_trace_ms + read_rt_ms;
            const double pipe_simt_ms = solve_gpu_ms + cam_vis_ms + spot_map_ms + cell_mask_ms;
            const double pipe_total_split_ms = pipe_rt_ms + pipe_simt_ms;
            const double rt_split_pct = pipe_total_split_ms > 0.0 ? 100.0 * pipe_rt_ms / pipe_total_split_ms : 0.0;
            const double simt_split_pct = 100.0 - rt_split_pct;

            double pt_ms_spp = 0.0, pt_spp_per_ms = 0.0, pt_msegs = 0.0, pt_segs_px = 0.0, pt_segs_px_spp = 0.0;
            double pt_fix_ms = 0.0, pt_eq_spp = 0.0, pt_eq_ms = 0.0, pt_eq_spp_ms = 0.0, pt_eq_ms_spp = 0.0,
                   pt_eq_msegs = 0.0, pt_shader_nan = 0.0;
            if (opt.run_pt) {
                PathtraceGpu pt(ctx, gpu_scene);
                PathTraceOptions pt_opts;
                pt_opts.jitter = true;
                pt_opts.enable_nee = true;
                (void)pt.render_spp(gpu_cam, 2, 1, pt_opts);
                PathTraceResult pt_fix =
                    pt.render_spp(gpu_cam, opt.pt_spp, std::max<uint32_t>(1u, opt.batch_spp), pt_opts);
                pt_fix_ms = pt_fix.stats.total_gpu_ms;
                pt_ms_spp = pt_fix.stats.ms_per_spp;
                pt_spp_per_ms = pt_fix_ms > 0.0 ? static_cast<double>(pt_fix.stats.spp_completed) / pt_fix_ms : 0.0;
                pt_msegs = pt_fix.stats.msegs_per_s;
                pt_segs_px = pt_fix.stats.segments_per_pixel;
                pt_segs_px_spp = pt_fix.stats.segments_per_pixel_per_spp;
                pt_shader_nan = static_cast<double>(pt_fix.stats.shader_nan_samples) + count_nonfinite_rgb(pt_fix.rgb);

                PathTraceResult pt_eq =
                    pt.render_time_budget(gpu_cam, flight_ms, std::max<uint32_t>(1u, opt.batch_spp), 0u, pt_opts);
                pt_eq_spp = static_cast<double>(pt_eq.stats.spp_completed);
                pt_eq_ms = pt_eq.stats.total_gpu_ms;
                pt_eq_spp_ms = pt_eq_ms > 0.0 ? pt_eq_spp / pt_eq_ms : 0.0;
                pt_eq_ms_spp = pt_eq_spp > 0.0 ? pt_eq_ms / pt_eq_spp : 0.0;
                pt_eq_msegs = pt_eq.stats.msegs_per_s;
                pt_shader_nan += static_cast<double>(pt_eq.stats.shader_nan_samples) + count_nonfinite_rgb(pt_eq.rgb);
            }

            J.d("flight_ms", flight_ms);
            J.d("flight_diffuse_ms", diff_ms);
            J.d("flight_wavefront_ms", wf_ms);
            J.d("read_vis_ms", read_vis_ms);
            J.d("total_read_with_vis_ms", read_vis_ms + flight_ms);
            J.u("shadow_rays", shadow_rays);
            J.u("sharp_segments", sharp_segs);
            J.d("flight_segs_per_px", flight_segs_px);
            J.u("wavefront_pixels", last_read.wavefront_pixels);
            J.d("flight_rgb_mean", rgb_mean);
            J.d("flight_nan", rgb_nan);
            J.i("pt_spp_target", static_cast<int>(opt.pt_spp));
            J.d("pt_fix_gpu_ms", pt_fix_ms);
            J.d("pt_ms_per_spp", pt_ms_spp);
            J.d("pt_spp_per_ms", pt_spp_per_ms);
            J.d("pt_Msegs_s", pt_msegs);
            J.d("pt_segs_per_px_total", pt_segs_px);
            J.d("pt_segs_per_px_per_spp", pt_segs_px_spp);
            J.d("pt_eq_budget_ms", flight_ms);
            J.d("pt_eq_spp", pt_eq_spp);
            J.d("pt_eq_actual_ms", pt_eq_ms);
            J.d("pt_eq_spp_per_ms", pt_eq_spp_ms);
            J.d("pt_eq_ms_per_spp", pt_eq_ms_spp);
            J.d("pt_eq_Msegs_s", pt_eq_msegs);
            J.d("pt_nan", pt_shader_nan);
            J.d("read_ray_pass_ms", read_rt_ms);
            J.d("read_nonray_pass_ms", read_simt_ms);
            J.d("read_ray_pass_pct", read_rt_pct);
            J.d("pipe_rt_ms", pipe_rt_ms);
            J.d("pipe_simt_ms", pipe_simt_ms);
            J.d("rt_time_split_pct", rt_split_pct);
            J.d("simt_time_split_pct", simt_split_pct);
            J.i("validation", validate_enabled ? 1 : 0);

            std::printf(
                "[4] Flight Readout vs Vulkan-PT: flight=%.3f ms (diff=%.3f wf=%.3f) +vis=%.3f | "
                "shadow=%llu sharp=%llu segs/px=%.3f | PT %.4f ms/spp (%.5f spp/ms, %.1f Msegs/s, %.1f segs/px tot) | "
                "eq-time(%.3f ms budget): %.1f spp -> %.5f spp/ms, %.1f Msegs/s | RT/SIMT split=%.2f%%/%.2f%%\n",
                flight_ms, diff_ms, wf_ms, read_vis_ms, static_cast<unsigned long long>(shadow_rays),
                static_cast<unsigned long long>(sharp_segs), flight_segs_px, pt_ms_spp, pt_spp_per_ms, pt_msegs,
                pt_segs_px, flight_ms, pt_eq_spp, pt_eq_spp_ms, pt_eq_msegs, rt_split_pct, simt_split_pct);
            std::printf("    Flight image mean=%.6f nan=%.0f | PT nan=%.0f | NaN/Inf total=%llu\n", rgb_mean, rgb_nan,
                        pt_shader_nan, static_cast<unsigned long long>(s_nan + sh_nan + hu_nan));
            std::fflush(stdout);

            const bool gates_ok = (energy_err < 1e-5) && (energy_err_4x < 1e-5) && (hu_nan == 0) && (nan_4x == 0) &&
                                  ((s_nan + sh_nan) == 0) && (rgb_nan == 0.0) && (pt_shader_nan == 0.0);
            J.i("gates_pass", gates_ok ? 1 : 0);

            raster.destroy_cell_light_mask(cell_mask);
            raster.destroy_spot_shadow_maps(spot_maps);
            raster.destroy_visibility_buffer(vis_buf);
            destroy_flight_field(ctx, flight_field);

            rep.gates_ok = gates_ok;
            rep.energy_err = energy_err;
            rep.hu_rel = hu_rel;
            rep.hu_xu_rel = xu_gpu_vs_cpu;
            rep.tb_ms = gpu_tb_ms;
            rep.cpu_asm_s = cpu_assemble_ms * 1e-3;
            rep.speedup_asm = speedup_asm;
            rep.speedup_et = speedup_et;
            rep.mrays_s = mrays_total;
            rep.solve_h_u_rel = solve_h_u_rel;
            rep.solve_ms = solve_gpu_ms;
            rep.solve_gbs = eff_gbs;
            rep.solve_vram = vram_mib;
            rep.solve_rel = s_rel_u;
            rep.vis_ms = cam_vis_ms;
            rep.spot_ms = spot_map_ms;
            rep.mask_ms = cell_mask_ms;
            rep.flight_ms = flight_ms;
            rep.flight_spp_px = flight_segs_px;
            rep.pt_ms_spp = pt_ms_spp;
            rep.pt_eq_spp_ms = pt_eq_spp_ms;
            rep.pt_msegs = pt_msegs;
            rep.rt_pct = rt_split_pct;
        }  // RAII GPU objects destroyed before gpu_scene and asm_scene

        destroy_scene(ctx, gpu_scene);
        return rep;
    }

}  // namespace

static int program_main(int argc, char** argv) {
#ifdef BOLT_P3_SHADER_DIR
    setenv("BOLT_VK_SHADER_DIR", BOLT_P3_SHADER_DIR, 1);
#endif
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string inline_val;
        bool has_inline = false;
        if (a.rfind("--", 0) == 0) {
            const std::size_t eq = a.find('=');
            if (eq != std::string::npos) {
                inline_val = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_inline = true;
            }
        }
        const auto next_str = [&](const char* name) -> std::string {
            if (has_inline) {
                return inline_val;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for option ") + name);
            }
            return std::string(argv[++i]);
        };
        if (a == "--device") {
            opt.device_index = std::stoi(next_str("--device"));
        } else if (a == "--scenes") {
            opt.scenes = next_str("--scenes");
        } else if (a == "--n") {
            opt.n_bins = std::stoi(next_str("--n"));
        } else if (a == "--K") {
            opt.k_bins = std::stoi(next_str("--K"));
        } else if (a == "--width") {
            opt.width = std::stoi(next_str("--width"));
        } else if (a == "--height") {
            opt.height = std::stoi(next_str("--height"));
        } else if (a == "--spp") {
            opt.pt_spp = static_cast<uint32_t>(std::max(1, std::stoi(next_str("--spp"))));
        } else if (a == "--samples-per-entry" || a == "--transport-spp") {
            opt.samples_per_entry = std::stoi(next_str("--samples-per-entry"));
        } else if (a == "--g") {
            opt.g = std::stoi(next_str("--g"));
        } else if (a == "--reps") {
            opt.reps = std::stoi(next_str("--reps"));
        } else if (a == "--bench-iters") {
            opt.bench_iters = std::max(1, std::stoi(next_str("--bench-iters")));
        } else if (a == "--max-rounds") {
            opt.max_rounds = std::max(1, std::stoi(next_str("--max-rounds")));
        } else if (a == "--check-interval") {
            opt.check_interval = std::max(1, std::stoi(next_str("--check-interval")));
        } else if (a == "--batch-spp") {
            opt.batch_spp = static_cast<uint32_t>(std::max(1, std::stoi(next_str("--batch-spp"))));
        } else if (a == "--validate" || a == "--validation") {
            opt.validate = true;
        } else if (a == "--sync-validation" || a == "--sync") {
            opt.validate = true;
            opt.sync_validation = true;
        } else if (a == "--no-pt") {
            opt.run_pt = false;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opt.width <= 0 || opt.height <= 0 || opt.n_bins <= 0 || opt.k_bins <= 0 || opt.samples_per_entry <= 0) {
        std::fprintf(stderr, "Invalid dimensions or bin counts\n");
        return 2;
    }

    const char* env_layers = std::getenv("VK_INSTANCE_LAYERS");
    if (env_layers != nullptr && std::string(env_layers).find("VK_LAYER_KHRONOS_validation") != std::string::npos) {
        opt.validate = true;
    }
    if (opt.sync_validation) {
        setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        const char* prev_en = std::getenv("VK_LAYER_ENABLES");
        std::string enables = prev_en != nullptr ? std::string(prev_en) : std::string();
        const std::string sync_en = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT";
        if (enables.find(sync_en) == std::string::npos) {
            if (!enables.empty()) {
                enables += ",";
            }
            enables += sync_en;
        }
        setenv("VK_LAYER_ENABLES", enables.c_str(), 1);
    }

    ContextConfig cfg;
    cfg.device_index = opt.device_index;
    cfg.enable_validation = opt.validate;
    bolt::vk::VkContext ctx(cfg);
    const auto& f = ctx.features();

    std::printf("VK_ARCH_PROFILE device_index=%d device=\"%s\" driver=\"%s\" api=%u.%u.%u subgroup=%u "
                "validation=%d sync_validation=%d\n",
                opt.device_index, f.device_name.c_str(), f.driver_info.c_str(), VK_API_VERSION_MAJOR(f.api_version),
                VK_API_VERSION_MINOR(f.api_version), VK_API_VERSION_PATCH(f.api_version), f.subgroup_size,
                cfg.enable_validation ? 1 : 0, opt.sync_validation ? 1 : 0);
    std::fflush(stdout);

    std::printf("[vk_arch_profile] Initializing shared FlightReaderGpu pipelines once (optimized SPIR-V)...\n");
    std::fflush(stdout);
    FlightReaderGpu flight_reader(ctx);

    const std::vector<std::string> scenes = split_csv(opt.scenes);
    std::vector<SceneReport> reports;
    int failures = 0;

    for (const std::string& s : scenes) {
        try {
            reports.push_back(run_one_scene(ctx, opt, flight_reader, s, cfg.enable_validation));
            std::printf("VK_PROFILE_JSON %s\n", reports.back().j.str().c_str());
            std::fflush(stdout);
        } catch (const std::exception& e) {
            ++failures;
            std::fprintf(stderr, "SCENE %s FAILED: %s\n", s.c_str(), e.what());
            std::fflush(stderr);
        }
    }

    for (const SceneReport& r : reports) {
        if (!r.gates_ok) {
            ++failures;
        }
    }

    if (!reports.empty()) {
        const auto row = [&](const char* label, auto getter, const char* fmt) {
            std::printf("| %-34s |", label);
            char buf[96];
            for (const SceneReport& r : reports) {
                std::snprintf(buf, sizeof(buf), fmt, r.*getter);
                std::printf(" %-18s |", buf);
            }
            std::printf("\n");
        };

        std::printf("\n## Phase 3 Multi-Scene SpectraSim-RT / SpectraSim-GF Workload Profile (%s)\n",
                    f.device_name.c_str());
        std::printf("Counts: n=%d, K=%d; image %dx%d; transport samples_per_entry=%d; Flight g=%d reps=%d; PT spp=%u; "
                    "solver fp16 ci=%d (medians of %d timed runs after GPU clock warmup; GPU timestamp ms)\n",
                    opt.n_bins, opt.k_bins, opt.width, opt.height, opt.samples_per_entry, opt.g, opt.reps, opt.pt_spp,
                    opt.check_interval, opt.bench_iters);

        std::printf("\n### (1) Transport Build: CPU assemble/empty_table vs GPU transport_build.comp\n");
        std::printf("| Metric                             |");
        for (const SceneReport& r : reports) {
            std::printf(" %-18s |", r.scene.c_str());
        }
        std::printf("\n|------------------------------------|");
        for (size_t i = 0; i < reports.size(); ++i) {
            std::printf("--------------------|");
        }
        std::printf("\n");
        row("CPU assemble (s)", &SceneReport::cpu_asm_s, "%.3f");
        row("GPU H build total (ms)", &SceneReport::tb_ms, "%.3f");
        row("Speedup vs CPU assemble (x)", &SceneReport::speedup_asm, "%.1f");
        row("Speedup vs CPU empty_table (x)", &SceneReport::speedup_et, "%.1f");
        row("Rays throughput (Mrays/s, total)", &SceneReport::mrays_s, "%.1f");
        row("H*u rel_L2 vs make_transport", &SceneReport::hu_rel, "%.4e");
        row("GPU H*u (xu) rel_L2 in solve_gpu", &SceneReport::hu_xu_rel, "%.4e");
        row("max|sum_in H + sink - 1|", &SceneReport::energy_err, "%.3e");
        row("GPU H in solve_gpu u rel_L2", &SceneReport::solve_h_u_rel, "%.4e");

        std::printf("\n### (2) Sparse Field Solver (solve_gpu fp16 ci=%d)\n", opt.check_interval);
        std::printf("| Metric                             |");
        for (const SceneReport& r : reports) {
            std::printf(" %-18s |", r.scene.c_str());
        }
        std::printf("\n|------------------------------------|");
        for (size_t i = 0; i < reports.size(); ++i) {
            std::printf("--------------------|");
        }
        std::printf("\n");
        row("solve_gpu ms", &SceneReport::solve_ms, "%.3f");
        row("Effective bandwidth (GB/s)", &SceneReport::solve_gbs, "%.1f");
        row("Assets+links VRAM (MiB)", &SceneReport::solve_vram, "%.2f");
        row("u rel_L2 vs CPU solve()", &SceneReport::solve_rel, "%.4e");

        std::printf("\n### (3) Hardware Raster (VkRenderPass) + Shadow Culling\n");
        std::printf("| Metric                             |");
        for (const SceneReport& r : reports) {
            std::printf(" %-18s |", r.scene.c_str());
        }
        std::printf("\n|------------------------------------|");
        for (size_t i = 0; i < reports.size(); ++i) {
            std::printf("--------------------|");
        }
        std::printf("\n");
        row("cam_vis ms", &SceneReport::vis_ms, "%.4f");
        row("spot_map ms", &SceneReport::spot_ms, "%.4f");
        row("cell_mask ms", &SceneReport::mask_ms, "%.4f");

        std::printf("\n### (4) Flight Readout vs Vulkan-PT\n");
        std::printf("| Metric                             |");
        for (const SceneReport& r : reports) {
            std::printf(" %-18s |", r.scene.c_str());
        }
        std::printf("\n|------------------------------------|");
        for (size_t i = 0; i < reports.size(); ++i) {
            std::printf("--------------------|");
        }
        std::printf("\n");
        row("Flight read GPU ms", &SceneReport::flight_ms, "%.3f");
        row("Flight segs/px (shadow+sharp)", &SceneReport::flight_spp_px, "%.3f");
        row("PT ms/spp (fixed spp)", &SceneReport::pt_ms_spp, "%.4f");
        row("Equal-time PT spp/ms", &SceneReport::pt_eq_spp_ms, "%.5f");
        row("PT Msegs/s (fixed spp)", &SceneReport::pt_msegs, "%.1f");
        row("RT / SIMT stage time split (%)", &SceneReport::rt_pct, "%.2f");
    }

    const bool all_ok = (failures == 0) && static_cast<int>(reports.size()) == static_cast<int>(scenes.size());
    std::printf("\nVK_ARCH_PROFILE SUMMARY scenes=%zu/%zu gates=%s\n", reports.size(), scenes.size(),
                all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        return program_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_ARCH_PROFILE FAILED: %s\n", e.what());
        return 4;
    }
}
