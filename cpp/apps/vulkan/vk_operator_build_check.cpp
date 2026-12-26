// vk_operator_build_check [--device N] [--validation] [--audit] [--n N] [--K K] [scene ...]
// No scene arguments runs all three certification scenes. --audit also replays each ray on the CPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/gaze/instrument.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_pencil.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/vulkan/operator_build_gpu.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using Clock = std::chrono::steady_clock;

    void require(bool pass, const char* what) {
        if (!pass) {
            throw std::runtime_error(what);
        }
    }

    struct Options {
        int n = 8, k = 4;
        bool audit = false;
    };

    struct Uploaded {
        const VkContext& ctx;
        GpuScene gpu;
        Uploaded(const VkContext& ctx, const Scene& s) : ctx(ctx), gpu(upload_scene(ctx, s)) {}
        ~Uploaded() { destroy_scene(ctx, gpu); }
    };

    // Reversed primitive order, adjacent triangles with coincident t, an occluding instance,
    // a stack deeper than the candidate buffer, and exact endpoints.
    void check_segments(const VkContext& ctx) {
        Scene s;
        s.materials.emplace_back();
        const auto axes = Placement{}.axis;
        s.regions.push_back({"near", {0, 0, 6}, axes, {2, 2, 6}});
        s.regions.push_back({"far", {0, 0, 14}, axes, {2, 2, 2}});
        for (int i = 11; i > 0; --i) {
            const Real z = i == 11 ? 14 : i;
            Triangle t;
            t.p = {Vec3{-1, -1, z}, Vec3{1, -1, z}, Vec3{-1, 1, z}};
            s.triangles.push_back(t);
            if (i == 1) {
                t.p = {Vec3{1, 1, z}, Vec3{-1, 1, z}, Vec3{1, -1, z}};
                s.triangles.push_back(t);
            }
        }
        Uploaded uploaded(ctx, s);
        ScopedFormulaTauGpu scope(ctx, s, uploaded.gpu, true);
        const Vec3 start{-0.5, -0.5, 0}, up{0, 0, 1};
        const CellTauRay batch[] = {
            {start, 0, up, 16}, {start, 1, up, 4}, {{}, 0, up, 2}, {{-0.5, -0.5, 3}, 0, -up, 2}, {{1, 1, 0}, 0, up, 1}};
        const auto a = scope.trace(0, batch);
        require(a[0].size() == 10 && scope.stats().overflow_rays > 0, "deep segment");
        for (int i = 0; i < 10; ++i) {
            require(a[0][i].t == i + 1 && a[0][i].triangle == 10 - i && !a[0][i].front, "crossing order");
        }
        require(a[1].size() == 2 && a[1][0].t == 2 && a[1][1].t == 3 && a[4].empty(), "open interval");
        require(a[2].size() == 2 && a[2][0].triangle == 10 && a[2][1].triangle == 11, "closed shared edge");
        require(a[3].size() == 1 && a[3][0].front && a[3][0].barycentric.x == 0.5 && a[3][0].barycentric.y == 0.25 &&
                    a[3][0].barycentric.z == 0.25,
                "backward ray");
        const auto b = scope.trace(1, batch);
        require(b[0].size() == 1 && b[0][0].triangle == 0 && b[0][0].t == 14, "instance filtering");
        std::puts("Segment tests PASS (open endpoints, closed edge tie, barycentrics, facing, instances, overflow)");
    }

    struct Difference {
        double sum = 0, norm = 0;
        std::size_t bad = 0;
        void add(Real a, Real b) {
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++bad;
                return;
            }
            const double diff = static_cast<double>(b) - a;
            sum += diff * diff;
            norm += static_cast<double>(a) * a;
        }
        void add(Vec3 a, Vec3 b) {
            for (int c = 0; c < 3; ++c) {
                add(a[c], b[c]);
            }
        }
        template <class T> void compare(const std::vector<T>& a, const std::vector<T>& b) {
            require(a.size() == b.size(), "vector lengths");
            for (std::size_t i = 0; i < a.size(); ++i) {
                add(a[i], b[i]);
            }
        }
        double relative() const { return std::sqrt(norm > 0 ? sum / norm : sum); }
        bool exact() const { return !bad && sum == 0; }
    };

    struct Timing {
        double ms = 0;
        OperatorBuildStats stats;
    };

    template <class Run>
    auto timed(const VkContext& ctx, const Scene& scene, const GpuScene* gpu, bool audit, Timing& time, Run run) {
        std::unique_ptr<ScopedFormulaTauGpu> hook;
        if (gpu) {
            hook = std::make_unique<ScopedFormulaTauGpu>(ctx, scene, *gpu, audit);
        }
        const auto start = Clock::now();
        auto result = run();
        time.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (hook) {
            time.stats = hook->stats();
            require(time.stats.rays && time.stats.kernel_ms > 0, "no GPU Tau work");
            require(!audit || time.stats.audited_rays == time.stats.rays, "incomplete audit");
        }
        return result;
    }

    void report(const char* stage, const Timing& cpu, const Timing& gpu) {
        const auto& s = gpu.stats;
        std::printf("%s CPU_ms=%.3f accelerated_ms=%.3f speedup=%.4fx kernel_ms=%.4f dispatch_ms=%.3f "
                    "rays=%lu Grays/s=%.6f hits=%lu max_hits=%lu batches=%lu submits=%lu "
                    "overflow_rays=%lu recovered_hits=%lu audited_rays=%lu\n",
                    stage, cpu.ms, gpu.ms, cpu.ms / gpu.ms, s.kernel_ms, s.dispatch_ms, s.rays,
                    s.rays / (1e6 * s.kernel_ms), s.hits, s.max_hits, s.batches, s.submits, s.overflow_rays,
                    s.recovered_hits, s.audited_rays);
    }

    std::vector<const UnifiedCell*> pointers(const std::vector<UnifiedCell>& cells) {
        std::vector<const UnifiedCell*> ptrs;
        for (const auto& c : cells) {
            ptrs.push_back(&c);
        }
        return ptrs;
    }

    void compare_parts(const Operators& cpu, const Operators& gpu, const AssembledScene& assembled) {
        require(cpu.parts.size() == gpu.parts.size(), "part count");
        Difference blocks, action;
        std::size_t nnz = 0;
        for (std::size_t c = 0; c < cpu.parts.size(); ++c) {
            const auto& a = cpu.parts[c];
            const auto& b = gpu.parts[c];
            require(bool(a) == bool(b), "missing part");
            if (!a) {
                continue;
            }
            require(a->sets.size() == b->sets.size() && a->blocks.size() == b->blocks.size(), "part shape");
            for (std::size_t i = 0; i < a->sets.size(); ++i) {
                require(a->sets[i].count == b->sets[i].count && a->sets[i].name == b->sets[i].name, "private set");
            }
            for (std::size_t i = 0; i < a->blocks.size(); ++i) {
                const auto& x = a->blocks[i];
                const auto& y = b->blocks[i];
                require(x.from == y.from && x.to == y.to && x.arrival == y.arrival && x.format() == y.format(),
                        "block endpoints");
                const auto& p = std::get<SparseBlock>(x.payload);
                const auto& q = std::get<SparseBlock>(y.payload);
                require(p.rows == q.rows && p.cols == q.cols && p.group_begin == q.group_begin, "block sparsity");
                nnz += p.vals.size();
                blocks.compare(p.vals, q.vals);
            }
            require(bool(a->first_rays) == bool(b->first_rays), "first rays");
            if (a->first_rays) {
                blocks.compare(*a->first_rays, *b->first_rays);
            }
        }
        std::vector<Colour> x(assembled.numbering.unknown_count);
        uint32_t seed = 11;
        const auto sample = [&]() {
            seed = 1664525u * seed + 1013904223u;
            return Real(seed >> 8) / (1u << 24);
        };
        for (auto& v : x) {
            v = {sample(), sample(), sample()};
        }
        action.compare(bolt::apply(cpu, assembled, x), bolt::apply(gpu, assembled, x));
        std::printf("FieldPart nnz=%zu block_rel_L2=%.9g F*x_rel_L2=%.9g nonfinite=%zu\n", nnz, blocks.relative(),
                    action.relative(), blocks.bad + action.bad);
        require(nnz && action.norm > 0 && blocks.exact() && action.exact(), "operator parity");
    }

    // Use the same physical sources and exit relation on both builds to isolate the effect of F.
    void check_solve(const VkContext& ctx, std::vector<UnifiedCell>& cells, const AssembledScene& assembled,
                     const Carrier& carrier, const Channels& channels, const Operators& cpu, const Operators& gpu,
                     const FieldBuildCounts& builder) {
        std::vector<char> chosen(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            auto& c = cells[i];
            if (c.geometry.has_region() && (!c.rays.present() || c.declaration.gives == Gives::FIELD_ONLY)) {
                c.rays = rays_from_field(c, assembled.cell_entries[i]);
            }
            chosen[i] = c.geometry.has_region() && c.declaration.gives != Gives::FIELD_ONLY && c.rays.present();
        }
        LampCounts lamp;
        lamp.lines = 0;
        lamp.lines_a_entry = declared_lines_a_entry(carrier, assembled, cpu.built);
        lamp.direction_side = 16;
        lamp.max_events = builder.max_events;
        lamp.max_steps = 4 * lamp.max_events;
        lamp.sequence_length = 4;
        lamp.field_sources = SOURCES_AS_DECLARED;
        lamp.pencil_first = PencilFirst::OFF;
        lamp.stream = builder.stream;
        lamp.share = ShareSetting::NEEDED;
        lamp.event_share = 0;
        lamp.event_depth = 1;
        const auto side = lamp_side(carrier, assembled, lamp, {}, &channels, &cpu.spread, &cpu.fine);
        KeptCounts kept;
        kept.l_p = builder.l_p;
        kept.l_d = builder.l_d;
        kept.max_events = builder.max_events;
        kept.max_steps = 64 * std::max(1, kept.max_events);
        kept.stream = builder.stream + 2000;
        kept.share = ShareSetting::NEEDED;
        const auto relation = exit_relation(carrier, assembled, cpu, chosen, kept, nullptr, &channels);
        SolveOptions settings;
        settings.max_rounds = 2000;
        settings.coarse_block = COARSE_NONE;
        settings.compressed = false;
        const auto reference = bolt::solve(cells, cpu, assembled, side.S, side.laid_in, settings, &relation);

        struct Resources {
            const VkContext& ctx;
            GpuTransportLinks links{};
            GpuCellAssetTable assets{};
            ~Resources() {
                destroy_cell_assets(ctx, assets);
                destroy_transport_links(ctx, links);
            }
        } resources{ctx};
        resources.links = upload_transport_links(ctx, make_transport(assembled, cpu.mode), assembled, &relation);
        const auto run = [&](const Operators& ops) {
            resources.assets = upload_cell_assets(ctx, ops, assembled, &relation);
            GpuSolveOptions opts;
            opts.keep_gpu_buffers = false;
            opts.max_rounds = settings.max_rounds;
            auto result = solve_gpu(ctx, resources.assets, resources.links, side.S, side.laid_in, opts);
            destroy_cell_assets(ctx, resources.assets);
            return result;
        };
        const auto baseline = run(cpu);
        const auto accelerated = run(gpu);
        Difference u, independent, fields;
        u.compare(baseline.u, accelerated.u);
        independent.compare(reference.u, accelerated.u);
        fields.compare(baseline.xu, accelerated.xu);
        fields.compare(baseline.in_field, accelerated.in_field);
        const auto bad = u.bad + independent.bad + fields.bad;
        std::printf("solve_gpu rounds=%d/%d u_rel_L2=%.9g vs_bolt_solve=%.9g fields_rel_L2=%.9g nonfinite=%zu\n",
                    baseline.rounds, accelerated.rounds, u.relative(), independent.relative(), fields.relative(), bad);
        require(!bad && u.norm > 0 && independent.norm > 0 && u.relative() < 1e-3 && independent.relative() < 1e-3 &&
                    fields.relative() < 1e-3,
                "solved field parity");
    }

    void option_one(const VkContext& ctx, std::shared_ptr<const Scene> scene, const GpuScene& gpu, const Options& opts,
                    const KindChoice& kind, FieldBuildCounts builder) {
        // prepare_operators mutates the assembly and binds the cells. Keep two independent sets of both.
        auto cells = unified_scene(scene, opts.n, opts.k, {}, kind).cells;
        auto accelerated_cells = unified_scene(scene, opts.n, opts.k, {}, kind).cells;
        auto assembly = assemble(cells, 8, 8);
        auto accelerated_assembly = assembly;
        const Carrier carrier(pointers(cells)), other(pointers(accelerated_cells));
        const Channels channels(carrier, assembly), other_channels(other, accelerated_assembly);
        builder.share = ShareSetting::NEEDED;
        builder.hand_on = HandOn::NONE;
        Timing a, b;
        const auto cpu = timed(ctx, *scene, nullptr, false, a,
                               [&] { return prepare_operators(cells, assembly, builder, {}, &carrier, &channels); });
        std::printf("CPU prepare complete (%.1f ms), unknowns=%d\n", a.ms, assembly.numbering.unknown_count);
        const auto accelerated = timed(ctx, *scene, &gpu, opts.audit, b, [&] {
            return prepare_operators(accelerated_cells, accelerated_assembly, builder, {}, &other, &other_channels);
        });
        report("prepare_operators", a, b);
        require(assembly.numbering.unknown_count == accelerated_assembly.numbering.unknown_count &&
                    assembly.numbering.private_first == accelerated_assembly.numbering.private_first,
                "private numbering");
        compare_parts(cpu, accelerated, assembly);
        for (const auto& [name, count] : cpu.made.operations) {
            std::printf("  %s = %ld\n", name.c_str(), count);
        }
        check_solve(ctx, cells, assembly, carrier, channels, cpu, accelerated, builder);
    }

    void option_two(const VkContext& ctx, std::shared_ptr<const Scene> scene, const GpuScene& gpu, const Options& opts,
                    const KindChoice& kind, FieldBuildCounts builder) {
        builder.further_lines = 256;
        builder.private_places = true;
        gaze::GazeCounts counts;
        counts.beam_degrees = 1;
        counts.beam_side = 4;
        counts.line_steps = 256;
        counts.branch_target = Real(0.03);
        counts.history = true;
        counts.stream = builder.stream;
        const auto run = [&](const GpuScene* active, Timing& time) {
            auto unified = unified_scene(scene, opts.n, opts.k, {}, kind);
            const Carrier carrier(pointers(unified.cells));
            gaze::AssetStore store;
            gaze::World world(carrier, builder, store);
            return timed(ctx, *scene, active, opts.audit, time,
                         [&] { return gaze::measure(world, unified.camera, counts); });
        };
        Timing a, b;
        const auto cpu = run(nullptr, a);
        const auto accelerated = run(&gpu, b);
        report("gaze::measure", a, b);
        require(cpu.events.size() == accelerated.events.size() && cpu.line_segments == accelerated.line_segments &&
                    cpu.beams == accelerated.beams,
                "measurement shape");
        Difference rows;
        for (std::size_t i = 0; i < cpu.events.size(); ++i) {
            const auto& x = cpu.events[i];
            const auto& y = accelerated.events[i];
            require(x.beam == y.beam && x.cell == y.cell && x.row.size() == y.row.size(), "event");
            rows.add(x.place, y.place);
            rows.add(x.weight, y.weight);
            for (std::size_t j = 0; j < x.row.size(); ++j) {
                const auto& [p, u] = x.row[j];
                const auto& [q, v] = y.row[j];
                require(p.set == q.set && p.index == q.index, "event unknown");
                rows.add(u, v);
            }
        }
        std::printf("gaze lines=%ld events=%zu event_rel_L2=%.9g nonfinite=%zu\n", cpu.lines, cpu.events.size(),
                    rows.relative(), rows.bad);
        require(!cpu.events.empty() && rows.exact(), "gaze parity");
    }

    void check_scene(const VkContext& ctx, const std::string& name, const Options& opts) {
        auto scene = std::make_shared<const Scene>(load_scene(name, 1920, 1080));
        std::printf("\n%s n=%d K=%d regions=%zu triangles=%zu\n", name.c_str(), opts.n, opts.k, scene->regions.size(),
                    scene->triangles.size());
        Uploaded uploaded(ctx, *scene);
        KindChoice kind;
        kind.lattice.l_p = kind.lattice.l_d = 1;
        kind.lattice.l_u = opts.k;
        kind.lattice.order = 0;
        kind.lattice.direction_tent = true;
        FieldBuildCounts builder;
        builder.l_p = builder.l_d = 1;
        builder.max_events = walk_cut(largest_albedo(*scene));
        builder.stream = 11;
        option_one(ctx, scene, uploaded.gpu, opts, kind, builder);
        if (name == "enclosure" || name == "workshop") {
            option_two(ctx, scene, uploaded.gpu, opts, kind, builder);
        }
        std::printf("vk_operator_build_check %s PASS\n", name.c_str());
    }
}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    numerics_from_args(argc, argv);
    Options opts;
    ContextConfig config;
    config.device_index = 0;
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        const auto value = [&]() {
            require(++i < argc, "missing option value");
            return std::stoi(argv[i]);
        };
        if (arg == "--validation" || arg == "--validate") {
            config.enable_validation = true;
        } else if (arg == "--audit") {
            opts.audit = true;
        } else if (arg == "--device") {
            config.device_index = value();
        } else if (arg == "--n" || arg.starts_with("n=")) {
            opts.n = arg == "--n" ? value() : std::stoi(arg.substr(2));
        } else if (arg == "--K" || arg.starts_with("K=")) {
            opts.k = arg == "--K" ? value() : std::stoi(arg.substr(2));
        } else if (arg == "--help") {
            std::puts("vk_operator_build_check [--device N] [--validation] [--audit] [--n N] [--K K] [scene ...]");
            return 0;
        } else {
            require(!arg.starts_with("-"), "unknown option");
            names.push_back(arg);
        }
    }
    require(opts.n > 0 && opts.k > 0, "invalid lattice");
    if (names.empty()) {
        names = {"enclosure", "blog_spheres", "workshop"};
    }
    const VkContext ctx(config);
    std::printf("vk_operator_build_check device=%d %s threads=%d validation=%d audit=%d\n", config.device_index,
                ctx.features().device_name.c_str(), omp_get_max_threads(), config.enable_validation, opts.audit);
    check_segments(ctx);
    for (const auto& name : names) {
        check_scene(ctx, name, opts);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vk_operator_build_check FAIL: %s\n", e.what());
    return 1;
}
