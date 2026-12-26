#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <fstream>
#include "bolt/backend/frame/correction.hpp"

#include "bolt/vulkan/hybrid_amortized_solve.hpp"
#include "bolt/vulkan/snapshot_gpu.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    namespace fs = std::filesystem;
    using Colours = std::vector<Colour>;
    using Pixels = std::vector<float>;
    constexpr Colour white{1, 1, 1};

    struct Options {
        int device = -1, n = 8, K = 4, g = 2, width = 1920, height = 1080;
        bool validate = false, solve_only = false, both_g = false, cache = true;
        std::string scene;
        fs::path snapshot, out;
    };

    Options parse(int argc, char** argv) {
        Options o;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc || !*argv[i])
                    throw std::invalid_argument("missing value for " + key);
                return argv[i];
            };
            auto number = [&](int lo, int hi) {
                std::string s = value();
                int v;
                auto end = s.data() + s.size();
                auto r = std::from_chars(s.data(), end, v);
                if (r.ec != std::errc{} || r.ptr != end || v < lo || v > hi)
                    throw std::invalid_argument("invalid value for " + key);
                return v;
            };
            if (key == "--device")
                o.device = number(0, std::numeric_limits<int>::max());
            else if (key == "--n")
                o.n = number(1, 256);
            else if (key == "--K")
                o.K = number(1, 64);
            else if (key == "--g")
                o.g = number(1, 64);
            else if (key == "--width")
                o.width = number(1, 16384);
            else if (key == "--height")
                o.height = number(1, 16384);
            else if (key == "--out")
                o.out = value();
            else if (key == "--snapshot")
                o.snapshot = value();
            else if (key == "--validation")
                o.validate = true;
            else if (key == "--uncached")
                o.cache = false;
            else if (key == "--both-g")
                o.both_g = true;
            else if (key == "--solve-only")
                o.solve_only = true;
            else if (key.starts_with("-") || !o.scene.empty())
                throw std::invalid_argument("unexpected option " + key);
            else
                o.scene = key;
        }
        if (o.scene.empty() == o.snapshot.empty())
            throw std::invalid_argument("specify a scene or --snapshot FILE");
        return o;
    }

    struct Input {
        int order = 0;
        setup::ReadFrame live;
        FrameSnapshot data;
        SnapshotGpu gpu, half;
        explicit Input(const VkContext& ctx) : gpu(ctx), half(ctx) {}

        void load(const Options& o) {
            const auto& ctx = gpu.ctx;
            if (!o.snapshot.empty()) {
                data = load_snapshot(o.snapshot);
                upload_snapshot(gpu, data, SnapshotStage::Solve, data.fp16);
                if (!data.fp16)
                    upload_snapshot(half, data, SnapshotStage::Solve, true);
                if (!o.solve_only) {
                    SnapshotGpu view(ctx);
                    upload_snapshot(view, data, SnapshotStage::Read, data.fp16);
                    std::swap(gpu.scene, view.scene);
                    std::swap(gpu.field, view.field);
                }
                return;
            }
            const auto rk = setup::make_read_keys({{"reader", "flight"},
                                                   {"read", "lookup"},
                                                   {"n", std::to_string(o.n)},
                                                   {"K", std::to_string(o.K)},
                                                   {"g", std::to_string(o.g)},
                                                   {"reps", "1"}});
            setup::build_read_frame(live, o.scene, o.width, o.height, rk, false, true);
            const auto& frame = *live.frame;
            const auto& a = frame.scene();
            const auto& p = frame.products;
            const auto* relation =
                p.has(product::KEPT_RELATION) ? &p.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
            data.name = fs::path(o.scene).filename().string();
            order = rk.key("order");
            data.max_rounds = rk.key("rounds");
            data.n = o.n;
            data.K = o.K;
            data.stream = live.stream;
            data.source = p.get<Colours>(product::S);
            data.laid_in = p.get<Colours>(product::LAID_IN);
            gpu.scene = upload_scene(ctx, *live.scene, &a, &live.carrier());
            data.camera = make_gpu_camera(live.scene->camera, gpu.scene.info.scene_radius);
            TransportBuilderGpu builder(ctx, gpu.scene, a);
            builder.run();
            for (auto* dst : {&gpu, &half}) {
                bool fp16 = dst == &half;
                dst->assets = upload_cell_assets(ctx, frame.operators(), a, relation, fp16);
                dst->links = builder.build_solver_links(a, relation, fp16);
            }
            if (!o.solve_only)
                gpu.field = upload_flight_field(ctx, *live.scene, live.carrier(), a, frame.solution(),
                                                live.complement.get(), gpu.scene);
        }
    };

    bool nonzero(Colour v) {
        return v.x || v.y || v.z;
    }

    std::vector<DynamicSource> deposits(const FrameSnapshot& data) {
        std::vector<DynamicSource> terms;
        for (const auto* a : {&data.source, &data.laid_in})
            for (uint32_t i = 0; i < a->size(); ++i)
                if (nonzero((*a)[i]))
                    terms.push_back({i, 0, (*a)[i]});
        return terms;
    }

    Colours download(const VkContext& ctx, const GpuBuffer& buf) {
        std::vector<std::array<float, 4>> v(buf.size / 16);
        ctx.download_buffer(buf, v.data(), buf.size);
        Colours c;
        c.reserve(v.size());
        for (auto a : v)
            c.push_back({a[0], a[1], a[2]});
        return c;
    }

    double relative(const Colours& v, const Colours& ref) {
        if (v.size() != ref.size() || ref.empty())
            throw std::runtime_error("bad reference vector");
        double diff = 0, norm = 0;
        for (size_t i = 0; i < v.size(); ++i)
            for (int j = 0; j < 3; ++j) {
                double r = ref[i][j], d = double(v[i][j]) - r;
                diff += d * d;
                norm += r * r;
            }
        if (!std::isfinite(diff) || !std::isfinite(norm))
            throw std::runtime_error("non-finite field");
        return std::sqrt(norm > 0 ? diff / norm : diff);
    }

    double median(std::vector<double> x) {
        std::sort(x.begin(), x.end());
        return (x[x.size() / 2] + x[(x.size() - 1) / 2]) * 0.5;
    }

    uint64_t weight_bytes(const SnapshotGpu& g) {
        return g.assets.val_rgb.size + g.assets.val_rgb_f16.size + g.links.h_vals.size + g.links.g_val_rgb.size +
               g.links.g_val_rgb_f16.size;
    }

    GpuSolveResult reference(SolverGpu& solver, const SnapshotGpu& g, const Colours& source, const Colours& laid) {
        GpuSolveOptions opt;
        opt.keep_gpu_buffers = false;
        opt.fp16_weights = g.assets.fp16_weights;
        opt.check_interval = 4;
        opt.stop_tol = 1e-7f;
        auto r = solver.solve(g.assets, g.links, source, laid, opt);
        if (!(r.last_change <= opt.stop_tol))
            throw std::runtime_error("reference did not converge");
        return r;
    }

    uint32_t audit(const Input& input, const GpuU8OperatorAssets& assets) {
        const auto& d = input.data;
        const auto& g = input.gpu;
        const auto& ctx = g.ctx;
        const auto& half = d.fp16 ? g : input.half;
        SolverGpu solver(ctx);
        const auto ref = reference(solver, g, d.source, d.laid_in);
        const uint32_t full = std::max(64, ref.rounds + 12);
        AmortizedSolverGpu u8(assets, 1, deposits(d));
        const DynamicLightScale lit{{white}};
        u8.step_frame(full, lit);
        u8.last_timing();
        auto u = download(ctx, u8.u());
        double err = relative(u, ref.u), incident = relative(download(ctx, u8.in_field()), ref.in_field);
        u8.step_frame(1, lit);
        u8.last_timing();
        double change = relative(download(ctx, u8.u()), u);
        if (err >= 0.005 || change > 1e-6)
            throw std::runtime_error("U8 field failed convergence or parity");
        std::vector<double> t16, t8;
        int rounds = 0;
        for (int i = 0; i <= 7; ++i) {
            auto h = reference(solver, half, d.source, d.laid_in);
            rounds = h.rounds;
            u8.step_frame(rounds, lit);
            auto t = u8.last_timing();
            if (i) {
                t16.push_back(h.total_gpu_ms / rounds);
                t8.push_back(t.solve_step_gpu_ms / rounds);
            }
        }
        auto total = [](const SnapshotGpu& a) { return a.assets.vram_bytes + a.links.vram_bytes; };
        std::printf("audit scene=%s ref=%s ref_rounds=%d u8_rounds=%u u_rel_L2=%.9g in_rel_L2=%.9g last_delta=%.4g "
                    "base_bytes=%llu fp16_bytes=%llu u8_bytes=%llu base_weights=%llu fp16_weights=%llu u8_weights=%llu "
                    "bench_rounds=%d fp16_ms_round=%.6f u8_ms_round=%.6f\n",
                    d.name.c_str(), d.fp16 ? "fp16" : "fp32", ref.rounds, full, err, incident, change,
                    (unsigned long long)total(g), (unsigned long long)total(half),
                    (unsigned long long)assets.vram_bytes(), (unsigned long long)weight_bytes(g),
                    (unsigned long long)weight_bytes(half), (unsigned long long)assets.weight_bytes(), rounds,
                    median(t16), median(t8));
        return full;
    }

    // A field-carried emitter contributes directly to source/laid_in. The
    // residual is the pencil/ray contribution, including the workshop spot.
    struct Model {
        struct Term {
            DynamicSource value;
            SetKind kind;
        };
        const Input& input;
        std::vector<Term> field;
        std::vector<DynamicSource> terms;
        FlightLightGroups lamps;
        std::vector<std::string> names{"residual"};

        explicit Model(const Input& in) : input(in) {
            const auto& scene = in.gpu.scene;
            lamps.materials.resize(scene.info.material_count);
            auto source = input.data.source, laid = input.data.laid_in;
            if (in.live.frame) {
                const auto& frame = *in.live.frame;
                const auto& tags = frame.products.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS);
                const auto& num = frame.scene().numbering;
                for (size_t c = 0; c < tags.size(); ++c) {
                    const auto& light = frame.cells()[c].source;
                    if (!carries_field(tags[c]) || light.field.empty())
                        continue;
                    const uint32_t id = names.size();
                    names.push_back(in.live.cell_name(c));
                    for (const auto& t : scene.host_tri_meta)
                        if (t.cell == int(c) && t.light_idx >= 0) {
                            auto& assignment = lamps.materials.at(t.material);
                            if (assignment && assignment != id)
                                throw std::runtime_error("emissive material shared by separate source cells");
                            assignment = id;
                        }
                    for (const auto& v : light.field) {
                        for (size_t j = 0; j < v.values.size(); ++j) {
                            Colour w = v.values[j];
                            if (!nonzero(w))
                                continue;
                            const bool incident = v.set.kind == SetKind::IN;
                            uint32_t i = incident                     ? num.in(c, j)
                                         : v.set.kind == SetKind::OUT ? num.out(c, j)
                                                                      : num.private_first.at(c).at(v.set.index) + j;
                            auto& residual = (incident ? laid : source).at(i);
                            residual = residual - w;
                            field.push_back({{i, id, w}, v.set.kind});
                            terms.push_back({i, id, w});
                        }
                    }
                }
            }
            for (const auto* v : {&source, &laid})
                for (uint32_t i = 0; i < v->size(); ++i)
                    if (nonzero((*v)[i]))
                        terms.push_back({i, 0, (*v)[i]});
            for (size_t i = 0; i < names.size(); ++i) {
                Colour total{};
                for (const auto& v : terms)
                    if (v.group == i)
                        total = total + v.value;
                std::printf("group=%zu name=%s deposited_rgb=%.7g,%.7g,%.7g\n", i, names[i].c_str(), total.x, total.y,
                            total.z);
            }
        }

        DynamicLightScale uniform(Colour gain) const { return {Colours(names.size(), gain)}; }

        struct Sources {
            Colours s, laid, incident, boundary, exit, after, emit;
        };

        Sources relight(const DynamicLightScale& gains) const {
            auto scaled = [&](Colours v) {
                for (auto& c : v)
                    c = c * gains.groups[0];
                return v;
            };
            Sources a;
            a.s = scaled(input.data.source);
            a.laid = scaled(input.data.laid_in);
            if (!input.live.frame)
                return a;
            const auto& f = *input.live.frame;
            const auto& p = f.products;
            a.incident = scaled(p.get<Colours>(product::LAMP_INCIDENT));
            a.boundary = scaled(p.get<Colours>(product::FIRST_BOUNDARY));
            a.exit = scaled(p.get<Colours>(product::FIRST_EXIT));
            a.after = scaled(p.get<Colours>(product::AFTER_FIRST));
            a.emit = scaled(f.solution().first_z);
            for (const auto& t : field) {
                auto [i, group, weight] = t.value;
                Colour diff = (gains.groups[group] - gains.groups[0]) * weight;
                auto& dst = t.kind == SetKind::IN ? a.laid : a.s;
                auto& tag = t.kind == SetKind::IN ? a.boundary : t.kind == SetKind::OUT ? a.exit : a.emit;
                dst.at(i) = dst.at(i) + diff;
                tag.at(i) = tag.at(i) + diff;
            }
            return a;
        }

        // Independent CPU solution, deferred corrections, observation histories,
        // complement, cubature and triangle fallback construction for this lighting.
        GpuFlightField fresh_field(const Sources& a) const {
            const auto& f = *input.live.frame;
            const auto& relation = f.products.get<EntryRelation>(product::KEPT_RELATION);
            SolveOptions opt;
            opt.max_rounds = input.data.max_rounds;
            opt.incident = &a.incident;
            opt.flight_local = &f.solution().flight_local;
            opt.first_boundary = &a.boundary;
            opt.after_first = &a.after;
            opt.emit = &a.emit;
            opt.lamp_exit = &a.exit;
            auto sol = solve(f.cells(), f.operators(), f.scene(), a.s, a.laid, opt, &relation);
            StageCost cost;
            if (input.order)
                sol = corrected_solution(f.cells(), f.operators(), f.scene(), a.s, a.laid, opt, &relation,
                                         std::move(sol), input.order, &cost);
            auto complement = front::complement_of(f.carrier(), f.scene(), sol, relation);
            return upload_flight_field(input.gpu.ctx, *input.live.scene, f.carrier(), f.scene(), sol, &complement,
                                       input.gpu.scene);
        }
    };

    // Independent direct light reference. This diagnostic path only runs while
    // preparing GT. Neither the engine nor the frame loop reads back lamp data.
    struct ReferenceLights {
        const VkContext& ctx;
        std::vector<GpuBuffer> buffers;
        GpuScene scene;

        explicit ReferenceLights(const VkContext& c) : ctx(c) {}
        ~ReferenceLights() {
            for (auto& b : buffers)
                ctx.destroy_buffer(b);
        }

        template <class T, class F> void replace(GpuBuffer& b, uint32_t n, F transform) {
            if (!n)
                return;
            std::vector<T> values(n);
            ctx.download_buffer(b, values.data(), values.size() * sizeof(T));
            for (uint32_t i = 0; i < n; ++i)
                transform(values[i], i);
            auto& copy = buffers.emplace_back();
            copy = ctx.create_device_buffer(values, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            b = copy;
        }

        void build(const Model& model, const DynamicLightScale& gains) {
            const auto& g = model.input.gpu.scene;
            const auto& info = g.info;
            scene.info = info;
            scene.scene_tlas = g.scene_tlas;
            scene.tri_meta = g.tri_meta;
            scene.textures = g.textures;
            scene.texels = g.texels;
            scene.srgb_lut = g.srgb_lut;
            scene.rough_tables = g.rough_tables;
            scene.area_lights = g.area_lights;
            scene.cell_tri_offset = g.cell_tri_offset;
            scene.materials = g.materials;
            scene.info_buf = g.info_buf;
            scene.sky_rgb = g.sky_rgb;
            scene.point_lamps = g.point_lamps;
            scene.spot_lamps = g.spot_lamps;
            scene.directional_lamps = g.directional_lamps;
            auto scale = [&](float* x, uint32_t group = 0) {
                for (int k = 0; k < 3; ++k)
                    x[k] *= gains.groups.at(group)[k];
            };
            replace<GpuSceneInfo>(scene.info_buf, 1, [&](auto& s, uint32_t) { scale(s.environment); });
            replace<GpuMaterial>(scene.materials, info.material_count,
                                 [&](auto& m, uint32_t i) { scale(m.emitted, model.lamps.materials.at(i)); });
            replace<GpuPointLamp>(scene.point_lamps, info.point_lamp_count,
                                  [&](auto& l, uint32_t) { scale(l.intensity); });
            replace<GpuSpotLamp>(scene.spot_lamps, info.spot_lamp_count,
                                 [&](auto& l, uint32_t) { scale(l.intensity); });
            replace<GpuDirectionalLamp>(scene.directional_lamps, info.directional_lamp_count,
                                        [&](auto& l, uint32_t) { scale(l.irradiance); });
            replace<std::array<float, 3>>(scene.sky_rgb, info.sky_width * info.sky_height,
                                          [&](auto& px, uint32_t) { scale(px.data()); });
        }
    };

    struct Image {
        Pixels srgb;
        double mean = 0;
        explicit Image(Pixels rgb) : srgb(std::move(rgb)) {
            double sum = 0;
            int invalid = 0;
#pragma omp parallel for reduction(+ : sum, invalid) schedule(static)
            for (size_t i = 0; i < srgb.size(); ++i) {
                float v = srgb[i];
                invalid += !std::isfinite(v);
                sum += v;
                v = std::clamp(v, 0.0f, 1.0f);
                srgb[i] = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
            }
            if (invalid || srgb.empty())
                throw std::runtime_error("missing or non-finite pixels");
            mean = sum / srgb.size();
        }
        double psnr(const Image& other) const {
            if (srgb.size() != other.srgb.size())
                throw std::runtime_error("image size mismatch");
            double sse = 0;
#pragma omp parallel for reduction(+ : sse) schedule(static)
            for (size_t i = 0; i < srgb.size(); ++i) {
                double d = double(srgb[i]) - other.srgb[i];
                sse += d * d;
            }
            return sse == 0 ? std::numeric_limits<double>::infinity() : 10 * std::log10(srgb.size() / sse);
        }
    };

    struct View {
        const Input& in;
        RasterizerGpu raster;
        FlightReaderGpu reader;
        GpuVisibilityBuffer vis;
        GpuSpotShadowMaps spots;
        GpuCellLightMask mask;
        fs::path dir;
        explicit View(const Input& input, const Options& o)
            : in(input), raster(in.gpu.ctx), reader(in.gpu.ctx), dir(o.out) {}
        ~View() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_spot_shadow_maps(spots);
            raster.destroy_visibility_buffer(vis);
        }
        void init() {
            const auto& g = in.gpu.scene;
            const auto& d = in.data;
            vis = raster.create_visibility_buffer(d.camera.width, d.camera.height);
            if (g.info.area_light_count)
                mask = raster.build_cell_light_masks(g, d.bounds);
            if (g.info.spot_lamp_count) {
                spots = raster.create_spot_shadow_maps(g.info.spot_lamp_count);
                Scene saved;
                saved.spots = d.shadow_lamps;
                raster.render_spot_shadow_maps(in.live.scene ? *in.live.scene : saved, g, spots,
                                               in.live.scene ? nullptr : &d.opaque_triangles);
            }
            raster.render_camera_visibility(g, d.camera, vis);
            if (!dir.empty())
                fs::create_directories(dir);
        }
        Pixels render(const GpuScene& scene, const GpuFlightField& field, int g, bool download_rgb = true) {
            GpuReadOptions read;
            read.g = g;
            read.download_rgb = download_rgb;
            read.stream = in.data.stream;
            read.spot_shadow_maps = spots.spot_count ? &spots : nullptr;
            read.cell_light_mask = mask.cell_count ? &mask : nullptr;
            return reader.read(scene, in.data.camera, vis, field, read).rgb;
        }
        void save(const Image& image, const std::string& name) const {
            if (dir.empty())
                return;
            std::vector<unsigned char> bytes;
            bytes.reserve(image.srgb.size());
            for (float c : image.srgb)
                bytes.push_back(static_cast<unsigned char>(std::lround(255 * c)));
            std::ofstream out(dir / (in.data.name + "_" + name + ".ppm"), std::ios::binary);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "P6\n" << in.data.camera.width << ' ' << in.data.camera.height << "\n255\n";
            out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            out.close();
        }
    };

    void step_response(AmortizedSolverGpu& solver, View& view, int g, const Model& model, DynamicLightScale target,
                       const GpuSolveResult& ref, const Image& gt, const std::string& scenario, uint32_t full) {
        const auto lit = model.uniform(white);
        const auto& ctx = model.input.gpu.ctx;
        const std::string base = "g" + std::to_string(g) + "_" + scenario;
        // Measure the unassisted warm start even on single-source scenes.
        target.predict = false;
        for (uint32_t k : {2u, 4u}) {
            const std::string prefix = base + "_k" + std::to_string(k);
            solver.step_frame(full, lit, true);
            for (int i = 0; i < 5; ++i)
                solver.step_frame(k, lit);
            Image steady(view.render(solver.flight_scene(), solver.flight_field(), g));
            view.save(steady, prefix + "_steady");
            int first35 = -1, first40 = -1, under = 0;
            std::vector<double> solve, patch, total;
            for (int i = 0; i < 30; ++i) {
                solver.step_frame(k, target);
                auto rgb = view.render(solver.flight_scene(), solver.flight_field(), g);
                auto t = solver.last_timing();
                double err = relative(download(ctx, solver.u()), ref.u);
                Image image(std::move(rgb));
                double psnr = image.psnr(gt);
                if (first35 < 0 && psnr > 35)
                    first35 = i;
                if (first40 < 0 && psnr > 40)
                    first40 = i;
                solve.push_back(t.solve_step_gpu_ms);
                patch.push_back(t.patch_update_gpu_ms);
                total.push_back(solve.back() + patch.back());
                under += total.back() <= 2;
                std::printf("frame scene=%s scenario=%s g=%d k=%u offset=%d solve_step_gpu_ms=%.6f "
                            "patch_update_gpu_ms=%.6f u_rel_L2=%.8g srgb_psnr=%.5f mean=%.9g gt_mean=%.9g\n",
                            model.input.data.name.c_str(), scenario.c_str(), g, k, i, solve.back(), patch.back(), err,
                            psnr, image.mean, gt.mean);
                if (i == 0 || i == 1 || i == 3 || i == 10)
                    view.save(image, prefix + "_plus" + std::to_string(i));
            }
            std::printf("response scene=%s scenario=%s g=%d k=%u first35=%d first40=%d solve_ms=%.6f "
                        "patch_ms=%.6f total_ms=%.6f max_ms=%.6f within_budget=%d/30\n",
                        model.input.data.name.c_str(), scenario.c_str(), g, k, first35, first40, median(solve),
                        median(patch), median(total), *std::max_element(total.begin(), total.end()), under);
        }
    }

    // Every frame changes the sources. Render between steps but only download
    // the last off/on pair. Timing never includes Flight or diagnostics.
    void alternating(AmortizedSolverGpu& solver, View& view, int g, const Model& model, const DynamicLightScale& target,
                     const GpuSolveResult& ref, const Image& gt, const std::string& scenario) {
        const auto lit = model.uniform(white);
        Image original(view.render(model.input.gpu.scene, model.input.gpu.field, g));
        for (uint32_t k : {2u, 4u}) {
            solver.step_frame(k, lit);
            view.render(solver.flight_scene(), solver.flight_field(), g, false);
            std::vector<double> solve, patch, total;
            double changed = 0, restored = 0, error = 0;
            for (int i = 0; i < 30; ++i) {
                solver.step_frame(k, (i % 2) ? lit : target);
                auto rgb = view.render(solver.flight_scene(), solver.flight_field(), g, i >= 28);
                auto t = solver.last_timing();
                solve.push_back(t.solve_step_gpu_ms);
                patch.push_back(t.patch_update_gpu_ms);
                total.push_back(solve.back() + patch.back());
                if (i == 28) {
                    changed = Image(std::move(rgb)).psnr(gt);
                    error = relative(download(model.input.gpu.ctx, solver.u()), ref.u);
                }
                if (i == 29)
                    restored = Image(std::move(rgb)).psnr(original);
            }
            const int hits = std::count_if(total.begin(), total.end(), [](double t) { return t <= 2; });
            std::printf("alternating scene=%s scenario=%s g=%d k=%u solve_ms=%.6f patch_ms=%.6f total_ms=%.6f "
                        "max_ms=%.6f within_budget=%d/30 change_psnr=%.5f restored_psnr=%.5f u_rel_L2=%.8g\n",
                        model.input.data.name.c_str(), scenario.c_str(), g, k, median(solve), median(patch),
                        median(total), *std::max_element(total.begin(), total.end()), hits, changed, restored, error);
            if (!(restored > 80) || error >= 0.005)
                throw std::runtime_error("alternating light parity failure");
        }
    }

    void experiment(const Options& o, const Input& input, const GpuU8OperatorAssets& assets, uint32_t full) {
        Model model(input);
        const auto& ctx = input.gpu.ctx;
        const bool cache = o.cache && model.names.size() <= 4;
        AmortizedSolverGpu solver(assets, model.names.size(), model.terms, cache ? full : 0);
        std::printf("response_bytes=%llu\n", (unsigned long long)solver.response_bytes());
        SolverGpu exact(ctx);
        const auto lit = model.uniform(white);
        solver.step_frame(full, lit);
        {
            std::vector<std::unique_ptr<SnapshotGpu>> isolated;
            std::vector<const GpuFlightField*> fields;
            if (cache && model.names.size() > 1 && input.live.frame) {
                // Isolated lamps are calibration inputs. The test renders against new
                // mixed-light solves, including independent spot and strip removal.
                for (size_t i = 0; i + 1 < model.names.size(); ++i) {
                    if (std::none_of(model.terms.begin(), model.terms.end(),
                                     [&](const auto& term) { return term.group == i; }))
                        break;
                    auto unit = model.uniform({});
                    unit.groups[i] = white;
                    auto& holder = isolated.emplace_back(std::make_unique<SnapshotGpu>(ctx));
                    holder->field = model.fresh_field(model.relight(unit));
                    fields.push_back(&holder->field);
                    std::printf("calibration group=%zu patches=%u base=%u\n", i, holder->field.total_patches,
                                input.gpu.field.total_patches);
                }
                if (fields.size() + 1 != model.names.size())
                    fields.clear();
            }
            solver.attach_flight(input.live.frame ? input.live.frame->scene() : input.data.transport, input.gpu.scene,
                                 input.gpu.field, model.lamps, fields);
        }
        std::printf("flight_extra_bytes=%llu gt=%s\n", (unsigned long long)solver.flight_extra_bytes(),
                    input.live.frame ? "fresh_cpu_complement" : "uniform_snapshot_linearity");
        View view(input, o);
        view.init();
        std::vector<int> sample_counts = o.both_g ? std::vector<int>{2, 1} : std::vector<int>{o.g};
        for (int g : sample_counts) {
            auto base = view.render(input.gpu.scene, input.gpu.field, g);
            auto live = view.render(solver.flight_scene(), solver.flight_field(), g);
            if (live != base)
                throw std::runtime_error("unit-gain Flight does not reproduce original RGB");
        }
        struct Case {
            std::string name;
            DynamicLightScale target;
            bool response;
        };
        std::vector<Case> cases{{"tint", model.uniform({0.15f, 0.85f, 1.25f}), true},
                                {"half", model.uniform({0.5f, 0.5f, 0.5f}), false},
                                {"off", model.uniform({}), false}};
        if (input.gpu.scene.info.spot_lamp_count && model.names.size() > 1) {
            auto spot = lit;
            spot.groups[0] = {};
            cases.push_back({"spot_off", spot, true});
        }
        auto strip = std::find(model.names.begin(), model.names.end(), "light_strip");
        if (strip != model.names.end()) {
            auto shelf = lit;
            shelf.groups[strip - model.names.begin()] = {};
            cases.push_back({"strip_off", shelf, false});
        }
        for (const auto& test : cases) {
            const auto& target = test.target;
            const auto& name = test.name;
            auto a = model.relight(target);
            auto ref = reference(exact, input.gpu, a.s, a.laid);
            ReferenceLights direct(ctx);
            direct.build(model, target);
            SnapshotGpu fresh(ctx);
            if (input.live.frame)
                fresh.field = model.fresh_field(a);
            for (int g : sample_counts) {
                const auto prefix = "g" + std::to_string(g) + "_" + name;
                Pixels reference_rgb;
                if (input.live.frame)
                    reference_rgb = view.render(direct.scene, fresh.field, g);
                else {
                    // Snapshot v2 lacks CPU callback products. A common RGB
                    // multiplier is linear for fixed geometry and random stream.
                    reference_rgb = view.render(input.gpu.scene, input.gpu.field, g);
                    for (size_t i = 0; i < reference_rgb.size(); ++i)
                        reference_rgb[i] *= target.groups[0][i % 3];
                }
                Image gt(std::move(reference_rgb));
                view.save(gt, prefix + "_gt");
                solver.step_frame(full, lit, true);
                solver.step_frame(2, target);
                Image first(view.render(solver.flight_scene(), solver.flight_field(), g));
                auto t = solver.last_timing();
                double first_err = relative(download(ctx, solver.u()), ref.u);
                solver.step_frame(full, target);
                Image last(view.render(solver.flight_scene(), solver.flight_field(), g));
                double err = relative(download(ctx, solver.u()), ref.u);
                std::printf("relit scene=%s scenario=%s g=%d k=2 first_psnr=%.5f first_u=%.8g first_ms=%.6f "
                            "psnr=%.5f u_rel_L2=%.8g mean=%.9g gt_mean=%.9g\n",
                            input.data.name.c_str(), name.c_str(), g, first.psnr(gt), first_err,
                            t.solve_step_gpu_ms + t.patch_update_gpu_ms, last.psnr(gt), err, last.mean, gt.mean);
                view.save(first, prefix + "_switch");
                view.save(last, prefix + "_converged");
                if (name == "off" && cache) {
                    solver.step_frame(1, lit);
                    Image on(view.render(solver.flight_scene(), solver.flight_field(), g));
                    Image original(view.render(input.gpu.scene, input.gpu.field, g));
                    const auto restored = on.psnr(original);
                    std::printf("restored g=%d k=1 psnr=%.5f mean=%.9g\n", g, restored, on.mean);
                    if (!(restored > 80) || first.mean != 0 || first_err != 0)
                        throw std::runtime_error("cached off/on retained stale light");
                }
                if (test.response)
                    step_response(solver, view, g, model, target, ref, gt, name, full);
                if (cache && (test.response || name == "off"))
                    alternating(solver, view, g, model, target, ref, gt, name);
            }
        }
    }

    int program(int argc, char** argv) {
        if (argc == 1 || std::string(argv[1]) == "--help") {
            std::puts("vk_hybrid_amortized_check [--device N] [--validation] [--n N --K K --g G --width W --height H] "
                      "[--solve-only] [--both-g] [--uncached] [--out DIR] SCENE | --snapshot FILE");
            return 0;
        }
        auto o = parse(argc, argv);
        if (o.validate) {
            const auto* old = std::getenv("VK_LAYER_ENABLES");
            std::string flags = old ? old : "";
            const std::string sync = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT";
            if (flags.find(sync) == std::string::npos)
                flags += (flags.empty() ? "" : ",") + sync;
            if (setenv("VK_LAYER_ENABLES", flags.c_str(), 1) || setenv("VK_LAYER_VALIDATE_SYNC", "1", 1))
                throw std::runtime_error("cannot enable SyncVal");
        }
        VkContext ctx({o.device, o.validate});
        Input input(ctx);
        input.load(o);
        const auto& d = input.data;
        std::printf("gpu=%s scene=%s n=%d K=%d g=%d dimensions=%ux%u\n", ctx.features().device_name.c_str(),
                    d.name.c_str(), d.n, d.K, o.g, d.camera.width, d.camera.height);
        GpuU8OperatorAssets assets(ctx, input.gpu.assets, input.gpu.links);
        auto full = audit(input, assets);
        if (!o.solve_only)
            experiment(o, input, assets, full);
        std::puts("NaN/Inf=0");
        return 0;
    }
}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program, argc, argv);
}
