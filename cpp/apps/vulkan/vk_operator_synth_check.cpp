// Compare three independent formula builds and two live, two-view gaze worlds.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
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
#include "bolt/vulkan/gaze_gpu.hpp"
#include "bolt/vulkan/gaze_sources_gpu.hpp"
#include "bolt/vulkan/operator_synth_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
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
        bool audit = false, operators = true, gaze = true;
        std::string out;
    };

    struct Uploaded {
        const VkContext& ctx;
        GpuScene gpu;
        Uploaded(const VkContext& ctx, const Scene& s) : ctx(ctx), gpu(upload_scene(ctx, s)) {}
        ~Uploaded() { destroy_scene(ctx, gpu); }
    };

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
        double max_block = 0;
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
                Difference delta;
                delta.compare(p.vals, q.vals);
                max_block = std::max(max_block, delta.relative());
                blocks.sum += delta.sum;
                blocks.norm += delta.norm;
                blocks.bad += delta.bad;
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
        std::printf("FieldPart nnz=%zu max_block=%.9g block_rel_L2=%.9g F*x_rel_L2=%.9g nonfinite=%zu\n", nnz,
                    max_block, blocks.relative(), action.relative(), blocks.bad + action.bad);
        require(nnz && action.norm > 0 && !blocks.bad && !action.bad && blocks.relative() < 1e-4 &&
                    action.relative() < 1e-4,
                "operator parity");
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
        require(!bad && u.norm > 0 && independent.norm > 0 && u.relative() < 1e-4 && independent.relative() < 1e-4 &&
                    fields.relative() < 1e-4,
                "solved field parity");
    }

    double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    OperatorSynthStats option_one(const VkContext& ctx, std::shared_ptr<const Scene> scene, const GpuScene& gpu,
                                  const Options& opts, const KindChoice& kind, FieldBuildCounts builder) {
        auto cells = unified_scene(scene, opts.n, opts.k, {}, kind).cells;
        const auto empty = assemble(cells, 8, 8);
        auto assembled = empty;
        builder.share = ShareSetting::NEEDED;
        builder.hand_on = HandOn::NONE;
        const Carrier carrier(pointers(cells));
        const Channels channels(carrier, assembled);
        auto start = Clock::now();
        const auto cpu = prepare_operators(cells, assembled, builder, {}, &carrier, &channels);
        const double a = elapsed(start);
        std::printf("CPU prepare_ms=%.3f unknowns=%d\n", a, assembled.numbering.unknown_count);
        double b = 0;
        {
            auto prior = unified_scene(scene, opts.n, opts.k, {}, kind).cells;
            auto pa = empty;
            const Carrier pc(pointers(prior));
            const Channels ch(pc, pa);
            ScopedFormulaTauGpu trace(ctx, *scene, gpu, opts.audit);
            start = Clock::now();
            const auto p4 = prepare_operators(prior, pa, builder, {}, &pc, &ch);
            b = elapsed(start);
            const auto stats = trace.stats();
            std::printf("P4 prepare_ms=%.3f rays=%lu audited=%lu\n", b, stats.rays, stats.audited_rays);
            require(!opts.audit || stats.audited_rays == stats.rays, "P4 audit");
            compare_parts(cpu, p4, assembled);
        }
        auto next = unified_scene(scene, opts.n, opts.k, {}, kind).cells;
        auto na = empty;
        const Carrier nc(pointers(next));
        const Channels ch(nc, na);
        OperatorSynthStats s;
        double t = 0;
        const auto built = [&] {
            ScopedFormulaTauSynthGpu scope(ctx, *scene, gpu);
            start = Clock::now();
            auto result = prepare_operators(next, na, builder, {}, &nc, &ch);
            t = elapsed(start);
            s = scope.stats();
            return result;
        }();
        std::printf("prepare_operators CPU_ms=%.3f P4_ms=%.3f synth_ms=%.3f speedup=%.3fx vs_P4=%.3fx "
                    "rays=%lu projected=%lu glossy=%lu fallback=%lu segments=%lu sweeps=%lu "
                    "trace_ms=%.3f material_ms=%.3f segment_ms=%.3f balance_ms=%.3f\n",
                    a, b, t, a / t, b / t, s.trace.rays, s.projected, s.glossy, s.fallback, s.segments, s.sweeps,
                    s.trace.kernel_ms, s.material_ms, s.segment_ms, s.balance_ms);
        require(na.numbering.private_first == assembled.numbering.private_first &&
                    na.numbering.unknown_count == assembled.numbering.unknown_count,
                "numbering");
        compare_parts(cpu, built, assembled);
        check_solve(ctx, cells, assembled, carrier, channels, cpu, built, builder);
        return s;
    }

    struct View {
        gaze::Frame frame;
        double solve_ms = 0;
        SourceVisibilityStats stats;
        std::vector<float> image;
    };

    std::vector<float> read_view(const VkContext& ctx, const Scene& scene, const GpuScene& gpu, const Camera& camera,
                                 const std::vector<UnifiedCell>& cells, gaze::World& world, const gaze::Frame& frame,
                                 RasterizerGpu& raster, FlightReaderGpu& reader, uint64_t stream) {
        auto handed = gaze::hand_to_read(world, frame);
        auto given = pointers(cells);
        for (size_t i = 0; i < frame.region.cells.size(); ++i)
            given[frame.region.cells[i]] = &handed.bound[i];
        for (const auto& [c, cell] : handed.passed)
            given[c] = &cell;
        Carrier bound(given);
        struct Resources {
            const VkContext& ctx;
            RasterizerGpu& raster;
            GpuVisibilityBuffer vis{};
            GpuFlightField field{};
            ~Resources() {
                destroy_flight_field(ctx, field);
                raster.destroy_visibility_buffer(vis);
            }
        } data{ctx, raster};
        data.vis = raster.create_visibility_buffer(camera.width, camera.height);
        data.field = upload_flight_field(ctx, scene, bound, handed.scene, handed.solution, &handed.complement, gpu);
        const auto cam = make_gpu_camera(camera, gpu.info.scene_radius);
        raster.render_camera_visibility(gpu, cam, data.vis);
        GpuReadOptions read;
        read.stream = stream;
        read.use_spot_shadow_cull = read.use_cell_light_mask = false;
        return reader.read(gpu, cam, data.vis, data.field, read).rgb;
    }

    double srgb(float x) {
        require(std::isfinite(x), "nonfinite image");
        const double v = std::clamp<double>(x, 0, 1);
        return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    }

    void write_image(const std::string& path, const Camera& cam, const std::vector<float>& rgb) {
        std::ofstream file(path, std::ios::binary);
        file << "P6\n" << cam.width << " " << cam.height << "\n255\n";
        for (float x : rgb)
            file.put(static_cast<char>(std::lround(255 * srgb(x))));
        require(file.good(), "writing Flight image");
    }

    void compare_view(int view, const View& before, const View& after) {
        const auto& a = before.frame;
        const auto& b = after.frame;
        require(a.region.cells == b.region.cells && a.region.asked == b.region.asked &&
                    a.region.relations.size() == b.region.relations.size(),
                "active region");
        for (const auto& [port, relation] : a.region.relations)
            require(b.region.relations.contains(port), "active row");
        require(a.sources.connections == b.sources.connections && a.sources.taken == b.sources.taken &&
                    a.sources.by_lines == b.sources.by_lines && a.sources.lines == b.sources.lines &&
                    a.sources.segments == b.sources.segments,
                "source connections");
        Difference source, light;
        const auto sets = [](const auto& x, const auto& y, Difference& d) {
            require(x.size() == y.size(), "sets");
            for (size_t i = 0; i < x.size(); ++i)
                d.compare(x[i], y[i]);
        };
        const auto compare_sources = [&](const auto& x, const auto& y) {
            require(x.size() == y.size(), "laid cells");
            for (const auto& [id, s] : x) {
                const auto& t = y.at(id);
                source.compare(s.in, t.in);
                source.compare(s.out, t.out);
                source.compare(s.met, t.met);
                source.compare(s.onward, t.onward);
                sets(s.sets, t.sets, source);
                sets(s.incident, t.incident, source);
            }
        };
        compare_sources(a.sources.laid, b.sources.laid);
        for (size_t h = 0; h < a.sources.apart.size(); ++h)
            compare_sources(a.sources.apart[h], b.sources.apart[h]);
        require(a.light.cells.size() == b.light.cells.size(), "light cells");
        for (const auto& [id, s] : a.light.cells) {
            const auto& t = b.light.cells.at(id);
            light.compare(s.in, t.in);
            light.compare(s.out, t.out);
            light.compare(s.through, t.through);
            sets(s.sets, t.sets, light);
            sets(s.apart, t.apart, light);
        }
        require(!before.image.empty() && before.image.size() == after.image.size(), "image size");
        double error = 0, energy = 0;
        for (size_t i = 0; i < before.image.size(); ++i) {
            const double value = srgb(before.image[i]), diff = value - srgb(after.image[i]);
            error += diff * diff;
            energy += value * value;
        }
        const double psnr =
            error > 0 ? 10 * std::log10(before.image.size() / error) : std::numeric_limits<double>::infinity();
        const auto& s = after.stats;
        std::printf("view=%d sources_cpu_ms=%.3f sources_gpu_ms=%.3f sources_speedup=%.3fx "
                    "solve_cpu_ms=%.3f solve_gpu_ms=%.3f solve_speedup=%.3fx cells=%zu rows=%zu connections=%ld "
                    "rays=%lu retries=%lu audited=%lu kernel_ms=%.4f source_rel_L2=%.9g CellLight_rel_L2=%.9g "
                    "sRGB_PSNR=%.6g nonfinite=%zu\n",
                    view, 1000 * a.seconds.sources, 1000 * b.seconds.sources, a.seconds.sources / b.seconds.sources,
                    before.solve_ms, after.solve_ms, before.solve_ms / after.solve_ms, a.region.cells.size(),
                    a.region.relations.size(), a.sources.connections, s.rays, s.retries, s.audited, s.kernel_ms,
                    source.relative(), light.relative(), psnr, source.bad + light.bad);
        require(s.rays > s.retries && s.kernel_ms > 0, "no source dispatch");
        require(source.exact() && !light.bad && light.norm > 0 && light.relative() < 1e-4 && energy > 0 && psnr > 80,
                "gaze parity");
    }

    void option_two(const VkContext& ctx, std::shared_ptr<const Scene> scene, const GpuScene& gpu, const Options& opts,
                    const KindChoice& kind, FieldBuildCounts builder, const std::string& name) {
        builder.further_lines = 256;
        builder.private_places = true;
        gaze::GazeCounts counts;
        counts.price = 10;
        counts.line_price = 0.1;
        counts.held_most = 0.03;
        counts.max_tries = 256;
        counts.beam_degrees = 1;
        counts.beam_side = 4;
        counts.look_side = 4;
        counts.look_points = 2;
        counts.source_price = 0.01;
        counts.lamp_share = 0.25;
        counts.line_steps = 256;
        counts.branch_target = 0.03;
        counts.max_waves = 1000;
        counts.still_waves = 2;
        counts.history = true;
        counts.unfound_directions = 256;
        counts.stream = builder.stream;
        RasterizerGpu raster(ctx);
        FlightReaderGpu reader(ctx);
        std::array<View, 2> reference;
        for (int accelerated = 0; accelerated <= 1; ++accelerated) {
            auto unified = unified_scene(scene, opts.n, opts.k, {}, kind);
            const Carrier carrier(pointers(unified.cells));
            gaze::AssetStore store;
            gaze::World world(carrier, builder, store);
            GazeGpu live(ctx, gpu, world);
            GazeSourcesGpu sources(ctx, gpu, carrier, opts.audit);
            for (int view = 0; view < 2; ++view) {
                auto camera = scene->camera;
                if (view)
                    camera.eye = camera.eye + Real(0.05) * camera.right;
                const auto cam = carry_camera(camera);
                counts.hooks = live.begin_view();
                if (accelerated)
                    counts.hooks = sources.begin_view(counts.hooks);
                View result;
                auto start = Clock::now();
                result.frame = gaze::solve_from(world, cam, counts);
                result.solve_ms = elapsed(start);
                result.stats = sources.stats();
                if (accelerated && opts.audit)
                    require(result.stats.audited + result.stats.retries == result.stats.rays, "audit");
                const auto& seconds = result.frame.seconds;
                std::printf("view=%d sources=%s measure_ms=%.3f region_ms=%.3f sources_ms=%.3f light_ms=%.3f "
                            "solve_ms=%.3f assets=%ld\n",
                            view, accelerated ? "gpu" : "cpu", 1000 * seconds.measure, 1000 * seconds.region,
                            1000 * seconds.sources, 1000 * seconds.light, result.solve_ms, world.counts().assets);
                result.image = read_view(ctx, *scene, gpu, camera, unified.cells, world, result.frame, raster, reader,
                                         counts.stream);
                if (!opts.out.empty())
                    write_image(opts.out + "/" + name + "_v" + std::to_string(view) +
                                    (accelerated ? "_gpu.ppm" : "_cpu.ppm"),
                                camera, result.image);
                if (!accelerated)
                    reference[view] = std::move(result);
                else
                    compare_view(view, reference[view], result);
            }
        }
    }

    void check_scene(const VkContext& ctx, const std::string& name, const Options& opts) {
        auto scene = std::make_shared<const Scene>(load_scene(name, 320, 180));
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
        if (opts.operators) {
            const auto stats = option_one(ctx, scene, uploaded.gpu, opts, kind, builder);
            if (opts.n >= 4 && (opts.k == 2 || opts.k == 4) &&
                (name == "enclosure" || name == "blog_spheres" || name == "workshop")) {
                require(stats.projected && stats.segments && stats.material_ms > 0 && stats.segment_ms > 0,
                        "no synthesis dispatch");
                require(name == "enclosure" || stats.glossy > 0, "no glossy projection");
            }
        }
        if (opts.gaze) {
            option_two(ctx, scene, uploaded.gpu, opts, kind, builder, name);
        }
        std::printf("vk_operator_synth_check %s PASS\n", name.c_str());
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
        } else if (arg == "--operator-only") {
            opts.gaze = false;
        } else if (arg == "--gaze-only") {
            opts.operators = false;
        } else if (arg == "--out") {
            require(++i < argc, "missing output directory");
            opts.out = argv[i];
            std::filesystem::create_directories(opts.out);
        } else if (arg == "--audit") {
            opts.audit = true;
        } else if (arg == "--device") {
            config.device_index = value();
        } else if (arg == "--n" || arg.starts_with("n=")) {
            opts.n = arg == "--n" ? value() : std::stoi(arg.substr(2));
        } else if (arg == "--K" || arg.starts_with("K=")) {
            opts.k = arg == "--K" ? value() : std::stoi(arg.substr(2));
        } else if (arg == "--help") {
            std::puts("vk_operator_synth_check [--device N] [--validation] [--audit] [--operator-only|--gaze-only] "
                      "[--out DIR] [--n N] [--K K] [scene ...]");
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
    require(config.device_index >= 0 && (opts.operators || opts.gaze), "expected valid --device and a selected check");
    const VkContext ctx(config);
    std::printf("vk_operator_synth_check device=%d %s threads=%d validation=%d audit=%d\n", config.device_index,
                ctx.features().device_name.c_str(), omp_get_max_threads(), config.enable_validation, opts.audit);

    for (const auto& name : names) {
        check_scene(ctx, name, opts);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vk_operator_synth_check FAIL: %s\n", e.what());
    return 1;
}
