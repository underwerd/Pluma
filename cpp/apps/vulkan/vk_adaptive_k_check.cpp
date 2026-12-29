#include "adaptive_k_probe.hpp"
#include "bolt/vulkan/adaptive_k_transport.hpp"
#include "operator_full_frame.hpp"
#include "bolt/vulkan/adaptive_k_counts.hpp"
#include "bolt/vulkan/solve_gpu.hpp"

#include <algorithm>
#include <cstdlib>
#include <omp.h>
#include <optional>

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using namespace bolt::vk::frame;

    struct Metrics {
        Real l2, psnr, mean;
        bool pass() const { return l2 < Real(.01) && psnr >= 45; }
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
        for (auto fmt : {MatrixCompression::FP16, MatrixCompression::U8Delta16}) {
            const char* label = fmt == MatrixCompression::FP16 ? "fp16" : "u8";
            MatrixAudit audit;
            start = Clock::now();
            v.cpu = pack_solver_matrix(ctx, raw, fmt, audit, &light.relation);
            Real pack = ms(start);
            // Keep allocation pressure equal for paired timings. In the correctness
            // run exercise Flight after the raw operator and scratch have gone.
            if (!timing && fmt == MatrixCompression::U8Delta16) {
                full.release_build_storage();
                require(full.bytes() < builder_bytes, "Build storage was not released");
                std::printf("retained scene=%s policy=%s bytes=%llu\n", name, policy.c_str(),
                            static_cast<unsigned long long>(full.bytes()));
            }
            GpuSolveOptions config;
            config.keep_gpu_buffers = false;
            if (timing) {
                config.download_vectors = false;
                solver.solve(v.cpu, v.links, light.lamp.S, light.lamp.laid_in, config);
                config.download_vectors = true;
            }
            auto solved = solver.solve(v.cpu, v.links, light.lamp.S, light.lamp.laid_in, config);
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
            if (policy == "uniform" && fmt == MatrixCompression::FP16) {
                static_cast<Result&>(ref) = out;
            }
            auto m = compare(ref, out);
            const bool ok = m.pass() && audit.max_with_relation <= Real(1.0001);
            std::printf(
                "result scene=%s policy=%s fmt=%s k=%d/%d/%d n=%u nnz=%u h=%u g=%u build=%.4f pack=%.4f "
                "builder=%llu matrix=%llu links=%llu payload=%llu escapes=%u sent=%.9g peak=%.9g peak_h=%.9g "
                "peak_fg=%.9g "
                "rounds=%d change=%.8g gpu=%.6f spmv=%.6f wall=%.6f bad=%zu l2=%.9g psnr=%.7g mean=%.8g ok=%d\n",
                name, policy.c_str(), label, hist[1], hist[2], hist[4], v.cpu.unknown_count, v.cpu.total_nnz,
                v.links.h_nnz, v.links.g_nnz, build, pack, static_cast<unsigned long long>(builder_bytes),
                static_cast<unsigned long long>(v.cpu.vram_bytes), static_cast<unsigned long long>(v.links.vram_bytes),
                static_cast<unsigned long long>(audit.payload_bytes), audit.escapes, s.max_column, audit.max_column,
                peak_h, audit.max_with_relation, solved.rounds, solved.last_change, solved.total_gpu_ms,
                solved.cell_apply_gpu_ms, solved.wall_ms, bad, m.l2, m.psnr, m.mean, ok);
            passed &= ok;
            destroy_flight_field(ctx, v.field);
            destroy_cell_assets(ctx, v.cpu);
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
        } else if (a == "--benchmark") {
            timing = true;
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
            for (int t = 0; t < (timing ? 3 : 1); ++t) {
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
