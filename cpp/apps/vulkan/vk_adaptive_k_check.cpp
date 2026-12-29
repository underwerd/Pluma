#include "adaptive_k_probe.hpp"
#include "bolt/vulkan/adaptive_k_transport.hpp"
#include "operator_full_frame.hpp"
#include "bolt/vulkan/adaptive_k_counts.hpp"
#include "bolt/vulkan/solve_gpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <omp.h>
#include <optional>

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using namespace bolt::vk::frame;

    struct Metrics {
        Real l2, psnr, mean;
        bool pass() const { return l2 <= Real(.001) && psnr >= 75; }
    };

    Metrics compare(const Result& ref, const Result& test) {
        require(ref.u.size() == test.u.size() && ref.rgb.size() == test.rgb.size(), "Different spatial partitions");
        CompensatedSum error, norm, mse, base, sum;
        for (size_t i = 0; i < ref.u.size(); ++i) {
            auto d = ref.u[i] - test.u[i];
            error += dot(d, d);
            norm += dot(ref.u[i], ref.u[i]);
        }
        for (size_t i = 0; i < ref.rgb.size(); ++i) {
            Real d = srgb(ref.rgb[i]) - srgb(test.rgb[i]);
            mse += d * d;
            base += ref.rgb[i];
            sum += test.rgb[i];
        }
        require(norm.value() > 0 && base.value() > 0, "Empty reference");
        return {std::sqrt(error.value() / norm.value()),
                mse.value() > 0 ? 10 * std::log10(Real(ref.rgb.size()) / mse.value()) : INFINITY,
                (sum.value() - base.value()) / base.value()};
    }

    Real audit_h(const SparseRows& h) {
        std::vector<CompensatedSum> sum(h.rows());
        for (size_t j = 0; j < h.vals.size(); ++j) {
            require(std::isfinite(h.vals[j]) && h.vals[j] >= 0, "Invalid H weight");
            sum.at(h.cols[j]) += h.vals[j];
        }
        Real peak = 0;
        for (auto& x : sum) {
            peak = std::max(peak, x.value());
        }
        require(peak <= Real(1.0001), "H passivity");
        return peak;
    }

    struct Reference : Result {
        Sources light;
        SparseRows h;
        EntryNumbering numbering;
    };

    // One immutable pre-operator assembly and one set of lamp samples per
    // policy. Trial builds get fresh cells, uploads, operators and solvers.
    struct TrialCache {
        AssembledScene geometry;
        Sources light;
    };

    struct Matrix {
        const VkContext& ctx;
        GpuCellAssetTable assets{};
        MatrixAudit audit{};
        Real pack_ms = 0;
        explicit Matrix(const VkContext& ctx) : ctx(ctx) {}
        Matrix(const Matrix&) = delete;
        Matrix& operator=(const Matrix&) = delete;
        ~Matrix() { destroy_cell_assets(ctx, assets); }
    };

    // GPU histogram placement is unordered within a length class. Compare the
    // entire encoded row at each unique target, including padding and escapes.
    void check_stream(const VkContext& ctx, const Matrix& device, const Matrix& reference) {
        const auto& a = device.assets;
        const auto& b = reference.assets;
        require(device.audit.escapes == reference.audit.escapes &&
                    device.audit.payload_bytes == reference.audit.payload_bytes &&
                    a.buckets.non_empty_rows == b.buckets.non_empty_rows,
                "U8 stream size mismatch");
        std::vector<GpuBucketRecord> rows(a.buckets.non_empty_rows);
        std::vector<uint32_t> actual(device.audit.payload_bytes / 4), expected(actual.size());
        if (rows.empty()) {
            return;
        }
        ctx.download_buffer(a.bucket_info, rows.data(), rows.size() * sizeof(GpuBucketRecord));
        ctx.download_buffer(a.col_idx, actual.data(), device.audit.payload_bytes);
        ctx.download_buffer(b.col_idx, expected.data(), reference.audit.payload_bytes);
        std::vector<GpuBucketRecord> by_target(a.unknown_count);
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& row = rows[i];
            auto& slot = by_target.at(row.target);
            require(!slot.end && row.begin < row.end && (row.end - row.begin <= 4) == (i < a.buckets.b8_offset) &&
                        (row.end - row.begin <= 16) == (i < a.buckets.b32_offset),
                    "Invalid device bucket");
            slot = row;
        }
        auto cpu = b.host_bucket_info;
        std::sort(cpu.begin(), cpu.end(), [](auto& x, auto& y) { return x.begin < y.begin; });
        for (size_t i = 0; i < cpu.size(); ++i) {
            const auto& row = cpu[i];
            const auto& gpu = by_target.at(row.target);
            size_t end = i + 1 < cpu.size() ? cpu[i + 1].begin : expected.size();
            require(gpu.cell == row.cell && gpu.end - gpu.begin == row.end - row.begin &&
                        gpu.begin + (end - row.begin) <= actual.size(),
                    "Device row metadata mismatch");
            for (size_t j = row.begin; j < end; ++j) {
                auto word = actual[gpu.begin + (j - row.begin)];
                if (word != expected[j]) {
                    std::fprintf(stderr, "U8 mismatch target=%u terms=%u word=%zu gpu=%08x cpu=%08x\n", row.target,
                                 row.end - row.begin, j - row.begin, word, expected[j]);
                    throw std::runtime_error("Device packed stream mismatch");
                }
            }
        }
        require(std::abs(device.audit.max_column - reference.audit.max_column) <=
                        std::numeric_limits<Real>::epsilon() &&
                    std::abs(device.audit.max_with_relation - reference.audit.max_with_relation) <=
                        std::numeric_limits<Real>::epsilon(),
                "Device column maxima mismatch");
    }

    // Wall timestamps align the measurement window with external nvidia-smi sampling.
    // The intervals themselves use steady_clock and the solver's Vulkan timestamps.
    long long epoch_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    void benchmark(SolverGpu& solver, const GpuTransportLinks& links, const Sources& light,
                   const std::array<Matrix*, 2>& matrices, const char* name, const std::string& policy, int trial) {
        GpuSolveOptions config;
        config.keep_gpu_buffers = config.download_vectors = false;
        auto pair = [&](int index, bool record) {
            for (int j = 0; j < 2; ++j) {
                int k = j ^ (index & 1);
                auto begin = epoch_ms();
                auto result = solver.solve(matrices[k]->assets, links, light.lamp.S, light.lamp.laid_in, config);
                require(result.rounds < config.max_rounds && result.last_change <= numerics().solve_stop,
                        "Benchmark solve did not converge");
                if (record) {
                    std::printf("pair scene=%s policy=%s trial=%d index=%d first=%d fmt=%s begin=%lld end=%lld "
                                "rounds=%d spmv=%.6f gpu=%.6f wall=%.6f\n",
                                name, policy.c_str(), trial + 1, index, j == 0, k ? "u8" : "fp16", begin, epoch_ms(),
                                result.rounds, result.cell_apply_gpu_ms, result.total_gpu_ms, result.wall_ms);
                }
            }
        };
        auto start = Clock::now();
        int warm = 0;
        while (warm < 12 || ms(start) < 2000) {
            pair(warm++, false);
        }
        std::printf("steady scene=%s policy=%s warm_pairs=%d warm_ms=%.3f begin=%lld\n", name, policy.c_str(), warm,
                    ms(start), epoch_ms());
        for (int i = 0; i < 32; ++i) {
            pair(i, true);
        }
    }

    bool run(const VkContext& ctx, const std::shared_ptr<const Scene>& scene, const Options& o,
             const std::string& policy, const std::vector<CellCounts>& counts, Reference& ref, TrialCache& cache,
             int trial, bool timing) {
        Resources v(ctx);
        KindChoice choice;
        choice.lattice.l_p = choice.lattice.l_d = 1;
        choice.lattice.l_u = o.k;
        OperatorFullGpu full(ctx, *scene, v.gpu);
        require(full.attach(choice, o.k), "Cannot attach full operator");
        auto cells = unified_scene(scene, o.n, o.k, counts, choice).cells;
        const auto* name = scene->name.c_str();
        int hist[5]{};
        for (auto count : counts) {
            ++hist[count.K];
        }
        std::printf("start scene=%s policy=%s cells=%d/%d/%d\n", name, policy.c_str(), hist[1], hist[2], hist[4]);
        if (trial == 0) {
            cache.geometry = assemble(cells, 8, 8);
        }
        auto assembled = cache.geometry;
        std::vector<const UnifiedCell*> pointers;
        for (auto& cell : cells) {
            pointers.push_back(&cell);
        }
        Carrier carrier(pointers);
        Channels channels(carrier, assembled);
        v.gpu = upload_scene(ctx, *scene, &assembled, &carrier);
        FieldBuildCounts builder;
        builder.l_p = builder.l_d = 1;
        builder.max_events = walk_cut(largest_albedo(*scene));
        builder.stream = 11;
        builder.share = ShareSetting::NEEDED;
        builder.hand_on = HandOn::NONE;
        auto start = Clock::now();
        auto ops = full.build(cells, assembled, builder, carrier, channels, true, false);
        const Real build = ms(start);
        const auto s = full.stats();
        const auto builder_bytes = full.bytes();
        require(!s.fault && s.max_column <= Real(1.0001), "Operator passivity");
        std::printf("built scene=%s policy=%s nnz=%u build=%.4f bytes=%llu sent=%.9g\n", name, policy.c_str(), s.terms,
                    build, static_cast<unsigned long long>(full.bytes()), s.max_column);
        auto& light = policy == "uniform" ? ref.light : cache.light;
        std::optional<AdaptiveKProjection> mapping;
        if (policy == "projected" || policy == "matched") {
            mapping.emplace(ref.numbering, assembled.numbering, counts);
        }
        if (trial == 0 && policy == "matched") {
            light.lamp.S = mapping->restrict_flux(ref.light.lamp.S);
            light.lamp.laid_in = mapping->restrict_flux(ref.light.lamp.laid_in);
            light.lamp.incident = mapping->restrict_flux(ref.light.lamp.incident);
            light.relation = mapping->project(ref.light.relation);
        } else if (trial == 0) {
            // Private departures already have their conservative quadrature in F.
            // Do not trace an independent one-sample private exit in G. Its
            // contribution need not equal the mass removed from the F column.
            for (auto& cell : cells) {
                cell.rays.leaving = {};
            }
            sources(light, cells, assembled, carrier, channels, ops, builder);
        }
        require(light.relation.unknowns == assembled.numbering.unknown_count, "Repeated numbering mismatch");
        const auto& raw = full.assets(light.relation);
        Real peak_h;
        {
            Transport transport;
            if (mapping) {
                transport.H = mapping->project(ref.h);
                mapping.reset();
            } else {
                transport = make_transport(assembled, ops.mode);
            }
            peak_h = audit_h(transport.H);
            v.links = upload_transport_links(ctx, transport, assembled, &light.relation);
            if (policy == "uniform") {
                ref.h = std::move(transport.H);
                ref.numbering = assembled.numbering;
            }
        }
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i].callbacks.items.contains("support")) {
                std::vector<char> dark(ops.parts.at(i)->sets.at(0).count, 0);
                CellVectors input;
                input.dark_private.emplace_back(dark);
                cells[i].callbacks.items.at("support").run(input);
            }
        }
        auto camera = make_gpu_camera(scene->camera, v.gpu.info.scene_radius);
        v.vis = v.raster.create_visibility_buffer(o.width, o.height);
        v.raster.render_camera_visibility(v.gpu, camera, v.vis);
        FlightReaderGpu flight(ctx);
        SolverGpu solver(ctx);
        bool passed = true;
        Matrix half(ctx), compact(ctx);
        const std::array<Matrix*, 2> matrices{&half, &compact};
        auto device_pack = [&](Matrix& matrix) {
            auto begin = Clock::now();
            matrix.assets = pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, matrix.audit, nullptr, &v.links);
            matrix.pack_ms = ms(begin);
        };
        // Measure the resident path immediately after GPU setup, before the
        // CPU control downloads F and idles the device for several seconds.
        device_pack(compact);
        start = Clock::now();
        half.assets = pack_solver_matrix(ctx, raw, MatrixCompression::FP16, half.audit, &light.relation);
        half.pack_ms = ms(start);
        if (o.audit) {
            Matrix reference(ctx);
            start = Clock::now();
            reference.assets =
                pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16Reference, reference.audit, &light.relation);
            reference.pack_ms = ms(start);
            check_stream(ctx, compact, reference);
            std::printf("audit scene=%s policy=%s cpu_pack=%.4f device_pack=%.4f words=%llu mismatches=0 "
                        "cpu_peak=%.9g cpu_fg=%.9g\n",
                        name, policy.c_str(), reference.pack_ms, compact.pack_ms,
                        static_cast<unsigned long long>(reference.audit.payload_bytes / 4), reference.audit.max_column,
                        reference.audit.max_with_relation);
        }
        const auto& b = half.assets.buckets;
        const auto& rows = half.assets.host_bucket_info;
        std::printf("distribution scene=%s policy=%s nonempty=%u rows=%u/%u/%u terms=%llu/%llu/%llu longest=%u\n", name,
                    policy.c_str(), b.non_empty_rows, b.b1_count, b.b8_count, b.b32_count,
                    static_cast<unsigned long long>(b.b1_nnz), static_cast<unsigned long long>(b.b8_nnz),
                    static_cast<unsigned long long>(b.b32_nnz), rows.empty() ? 0 : rows.back().end - rows.back().begin);
        if (timing) {
            benchmark(solver, v.links, light, matrices, name, policy, trial);
            for (int i = 0; i < 3; ++i) {
                Matrix repeat(ctx);
                auto begin = epoch_ms();
                device_pack(repeat);
                require(repeat.audit.payload_bytes == compact.audit.payload_bytes &&
                            repeat.audit.escapes == compact.audit.escapes &&
                            repeat.audit.max_column == compact.audit.max_column &&
                            repeat.audit.max_with_relation == compact.audit.max_with_relation,
                        "Device pack changed between repetitions");
                std::printf("repack scene=%s policy=%s index=%d begin=%lld end=%lld ms=%.4f\n", name, policy.c_str(), i,
                            begin, epoch_ms(), repeat.pack_ms);
            }
        } else {
            full.release_build_storage();
            require(full.bytes() < builder_bytes, "Build storage was not released");
            std::printf("retained scene=%s policy=%s bytes=%llu\n", name, policy.c_str(),
                        static_cast<unsigned long long>(full.bytes()));
        }
        for (auto* matrix : matrices) {
            const auto& assets = matrix->assets;
            const auto& audit = matrix->audit;
            const char* label = matrix == &half ? "fp16" : "u8";
            GpuSolveOptions config;
            config.keep_gpu_buffers = false;
            auto solved = solver.solve(assets, v.links, light.lamp.S, light.lamp.laid_in, config);
            require(solved.rounds < config.max_rounds && solved.last_change <= numerics().solve_stop,
                    "Did not converge");
            auto products = full.flight(solved, solver.working_buffers(), light.relation, light.lamp.incident);
            size_t bad = invalid(solved.u) + invalid(solved.xu) + invalid(solved.in_field);
            for (auto& p : products.products) {
                if (p.contains("arrival_field")) {
                    bad += invalid(p.at("arrival_field"));
                }
            }
            v.field = upload_flight_field(ctx, *scene, carrier, assembled, products, nullptr, v.gpu);
            require(v.field.total_patches > 0, "No Flight patches");
            Result out;
            out.u = full.lift_flux(solved.u, o.k);
            out.rgb = flight.read(v.gpu, camera, v.vis, v.field, o.read).rgb;
            for (Real value : out.rgb) {
                bad += !(value >= 0 && std::isfinite(value));
            }
            require(!bad && out.rgb.size() == size_t(o.width) * o.height * 3, "Invalid solve or image");
            save(scene->name + "_" + policy + "_" + label + ".ppm", o, out);
            if (policy == "uniform" && matrix == &half) {
                static_cast<Result&>(ref) = out;
            }
            auto m = compare(ref, out);
            const bool ok = m.pass() && audit.max_with_relation <= Real(1.0001);
            std::printf(
                "result scene=%s policy=%s fmt=%s k=%d/%d/%d n=%u nnz=%u h=%u g=%u build=%.4f pack=%.4f "
                "builder=%llu matrix=%llu links=%llu payload=%llu escapes=%u sent=%.9g peak=%.9g peak_h=%.9g "
                "peak_fg=%.9g "
                "rounds=%d change=%.8g gpu=%.6f spmv=%.6f wall=%.6f bad=%zu l2=%.9g psnr=%.7g mean=%.8g ok=%d\n",
                name, policy.c_str(), label, hist[1], hist[2], hist[4], assets.unknown_count, assets.total_nnz,
                v.links.h_nnz, v.links.g_nnz, build, matrix->pack_ms, static_cast<unsigned long long>(builder_bytes),
                static_cast<unsigned long long>(assets.vram_bytes), static_cast<unsigned long long>(v.links.vram_bytes),
                static_cast<unsigned long long>(audit.payload_bytes), audit.escapes, s.max_column, audit.max_column,
                peak_h, audit.max_with_relation, solved.rounds, solved.last_change, solved.total_gpu_ms,
                solved.cell_apply_gpu_ms, solved.wall_ms, bad, m.l2, m.psnr, m.mean, ok);
            passed &= ok;
            destroy_flight_field(ctx, v.field);
        }
        return passed;
    }
}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    numerics_from_args(argc, argv);
    ContextConfig cfg;
    cfg.device_index = 0;
    Options o;
    o.read.use_spot_shadow_cull = o.read.use_cell_light_mask = false;
    bool sweep = false, probe_only = false, timing = false;
    int trials = 3;
    std::vector<std::string> scenes;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() {
            require(++i < argc, "Missing value");
            return std::string(argv[i]);
        };
        if (a == "--device") {
            cfg.device_index = std::stoi(value());
        } else if (a == "--validation") {
            cfg.enable_validation = true;
        } else if (a == "--audit") {
            o.audit = true;
        } else if (a == "--benchmark") {
            timing = true;
        } else if (a == "--trials") {
            trials = std::stoi(value());
            require(trials > 0, "Expected a positive trial count");
        } else if (a == "--probe-only") {
            probe_only = true;
        } else if (a == "--sweep") {
            sweep = true;
        } else if (a == "--out") {
            o.out = value();
        } else {
            require(!a.starts_with("-"), "Unknown argument " + a);
            scenes.push_back(a);
        }
    }
    if (scenes.empty()) {
        scenes = {"enclosure", "blog_spheres", "workshop", "reading_room"};
    }
    VkContext ctx(cfg);
    std::printf("device=%d %s threads=%d n=%d K=%d size=%dx%d validation=%d\n", cfg.device_index,
                ctx.features().device_name.c_str(), omp_get_max_threads(), o.n, o.k, o.width, o.height,
                cfg.enable_validation);
    adaptive_k_probe(ctx);
    std::puts("Delta16 GPU probe PASS escapes=4");
    if (probe_only) {
        return 0;
    }
    bool pass = true;
    for (const auto& name : scenes) {
        auto scene = std::make_shared<const Scene>(load_scene(name, o.width, o.height));
        auto owned = own_scene(*scene);
        Reference ref;
        auto snapshot = [&] {
            if (timing) {
                auto cmd = "nvidia-smi -i " + std::to_string(cfg.device_index) +
                           " --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm "
                           "--format=csv,noheader,nounits";
                require(std::system(cmd.c_str()) == 0, "GPU load snapshot failed");
            }
        };
        auto measure = [&](const std::string& policy, const std::vector<CellCounts>& counts) {
            TrialCache cache;
            bool valid = true;
            for (int t = 0; t < (timing ? trials : 1); ++t) {
                std::printf("trial scene=%s policy=%s index=%d\n", name.c_str(), policy.c_str(), t + 1);
                snapshot();
                valid &= run(ctx, scene, o, policy, counts, ref, cache, t, timing);
                snapshot();
            }
            return valid;
        };
        pass &= measure("uniform", std::vector<CellCounts>(scene->regions.size(), {o.n, o.k}));
        auto guarded = adaptive_k_counts(*scene, owned, o.n, 1, Real(1));
        pass &= measure("matched", guarded);
        if (sweep) {
            measure("projected", guarded);
            measure("balanced", adaptive_k_counts(*scene, owned, o.n, 2, Real(.6)));
            measure("aggressive", adaptive_k_counts(*scene, owned, o.n, 1, Real(.5)));
        }
    }
    std::printf("vk_adaptive_k_check %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vk_adaptive_k_check FAIL %s\n", e.what());
    return 1;
}
