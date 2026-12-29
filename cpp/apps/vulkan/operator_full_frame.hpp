#pragma once
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_pencil.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/sum.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/vulkan/cold_sources_gpu.hpp"
#include "cold_assembly.hpp"
#include "cold_cells.hpp"
#include "bolt/vulkan/operator_synth_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdio>

namespace bolt::vk::frame {
    using Clock = std::chrono::steady_clock;
    inline Real ms(Clock::time_point t) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t).count();
    }
    inline void require(bool yes, const std::string& message) {
        if (!yes) {
            throw std::runtime_error(message);
        }
    }
    struct Options {
        int n = 8, k = 4, width = 1920, height = 1080, order = 0;
        bool audit = false, report = false, profile = false, operator_only = false;
        bool gpu_cold = false;
        int check_interval = 1;
        std::optional<TransportGpuOptions> transport;
        GpuReadOptions read{};
        std::string out;
    };
    struct StageTimes {
        Real load{}, init{}, cut{}, assembly{}, channels{}, upload{}, lamp{}, relation{}, assets{}, links{}, support{};
    };
    struct Sources {
        LampSide lamp;
        EntryRelation relation;
        std::vector<std::vector<int>> private_first;
    };
    struct Result {
        std::vector<Colour> u;
        std::vector<Real> rgb;
        int rounds = 0;
        Real build = 0, wall = 0;
        bool accelerated = false;
    };

    inline Real srgb(Real x) {
        return x >= 1 ? 1
                      : (x <= Real(.0031308) ? Real(12.92) * x
                                             : Real(1.055) * std::pow(x, Real(1) / Real(2.4)) - Real(.055));
    }

    inline void save(const std::string& path, const Options& o, const Result& result) {
        if (o.out.empty()) {
            return;
        }
        std::filesystem::create_directories(o.out);
        std::ofstream f(std::filesystem::path(o.out) / path, std::ios::binary);
        f << "P6\n" << o.width << " " << o.height << "\n255\n";
        for (Real v : result.rgb) {
            f.put(static_cast<char>(std::lround(255 * srgb(v))));
        }
        require(bool(f), "Cannot write image");
    }

    inline void sources(Sources& result, std::vector<UnifiedCell>& cells, const AssembledScene& assembled,
                        const Carrier& carrier, const Channels& channels, const Operators& ops,
                        const FieldBuildCounts& builder, StageTimes* profile = nullptr) {
        StageTimes ignored;
        auto& times = profile ? *profile : ignored;
        auto begin = Clock::now();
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
        lamp.lines_a_entry = declared_lines_a_entry(carrier, assembled, ops.built);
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
        result.lamp = lamp_side(carrier, assembled, lamp, {}, &channels, &ops.spread, &ops.fine);
        times.lamp = ms(begin);
        begin = Clock::now();
        KeptCounts kept;
        kept.l_p = builder.l_p;
        kept.l_d = builder.l_d;
        kept.max_events = builder.max_events;
        kept.max_steps = 64 * std::max(1, kept.max_events);
        kept.stream = builder.stream + 2000;
        kept.share = ShareSetting::NEEDED;
        result.relation = exit_relation(carrier, assembled, ops, chosen, kept, nullptr, &channels);
        result.private_first = assembled.numbering.private_first;
        times.relation = ms(begin);
    }

    // Evaluate the formula callback on the GPU solver vectors for the CPU-built control.
    inline FieldSolution host_field(const std::vector<UnifiedCell>& cells, const AssembledScene& scene,
                                    const Operators& ops, const Sources& light, const GpuSolveResult& solve) {
        FieldSolution out;
        out.products.resize(cells.size());
        std::vector<Colour> landed(solve.u.size()), x = solve.u, zero(solve.u.size());
        const auto& num = scene.numbering;
        for (const auto& group : num.in_global) {
            for (int i : group) {
                x[i] = solve.in_field[i];
            }
        }
        apply_relation_incident(light.relation, x, landed);
        for (size_t i = 0; i < cells.size(); i++) {
            if (!ops.parts[i] || !cells[i].callbacks.items.contains("arrival")) {
                continue;
            }
            std::vector<Colour> in;
            for (int index : num.in_global[i]) {
                in.push_back(solve.in_field[index]);
            }
            CellVectors v;
            v.products = &out.products[i];
            v.in_field = in;
            auto priv = [&](const std::vector<Colour>& data) {
                return std::span<const Colour>(data.empty() ? zero : data)
                    .subspan(num.private_first[i][0], ops.parts[i]->sets[0].count);
            };
            v.private_solutions.push_back(priv(solve.u));
            v.right_hand_sides.push_back(priv(light.lamp.S));
            v.relation_landed.push_back(priv(zero));
            v.incident.push_back(priv(light.lamp.incident));
            v.relation_incident.push_back(priv(landed));
            cells[i].callbacks.items.at("arrival").run(v);
        }
        return out;
    }
    struct Resources {
        const VkContext& ctx;
        RasterizerGpu raster;
        GpuScene gpu{};
        GpuCellAssetTable cpu{};
        GpuTransportLinks links{};
        GpuFlightField field{};
        GpuVisibilityBuffer vis{};
        explicit Resources(const VkContext& ctx) : ctx(ctx), raster(ctx) {}
        ~Resources() {
            raster.destroy_visibility_buffer(vis);
            destroy_flight_field(ctx, field);
            destroy_transport_links(ctx, links);
            destroy_cell_assets(ctx, cpu);
            destroy_scene(ctx, gpu);
        }
    };

    inline size_t invalid(const std::vector<Colour>& v) {
        size_t count = 0;
        for (auto x : v) {
            for (int i = 0; i < 3; i++) {
                count += !(std::isfinite(x[i]) && x[i] >= 0);
            }
        }
        return count;
    }

    // Sum the solver's actual FP32 columns after the timed read. Incident
    // values are pre-response flux, so they do not enter the energy budget.
    inline void audit(const VkContext& ctx, const GpuCellAssetTable& a, const GpuTransportLinks& links) {
        using Channels3 = std::array<CompensatedSum, 3>;
        std::vector<Channels3> sum(a.unknown_count);
        size_t bad = 0;
        auto read = [&]<typename T>(const GpuBuffer& b, std::vector<T>& v) {
            if (!v.empty()) {
                ctx.download_buffer(b, v.data(), v.size() * sizeof(T));
            }
        };
        auto add = [&](uint32_t count, const GpuBuffer& columns, const GpuBuffer& values) {
            std::vector<std::array<Real, 4>> w(count);
            std::vector<uint32_t> col(count);
            read(columns, col);
            read(values, w);
            for (size_t j = 0; j < count; ++j) {
                for (int k = 0; k < 3; ++k) {
                    const Real value = w[j][k];
                    bad += !std::isfinite(value) || value < 0;
                    sum.at(col[j])[k] += value;
                }
            }
            Real peak = 0;
            for (const auto& c : sum) {
                for (const auto& channel : c) {
                    peak = std::max(peak, channel.value());
                }
            }
            return peak;
        };
        const Real f = add(a.total_nnz, a.col_idx, a.val_rgb);
        const Real fg = add(links.g_nnz, links.g_col_idx, links.g_val_rgb);
        std::vector<CompensatedSum> h(a.entry_count);
        std::vector<Real> w(links.h_nnz);
        std::vector<uint32_t> col(links.h_nnz);
        read(links.h_col_idx, col);
        read(links.h_vals, w);
        for (size_t i = 0; i < w.size(); ++i) {
            bad += !std::isfinite(w[i]) || w[i] < 0;
            h.at(col[i]) += w[i];
        }
        Real peak = 0;
        for (const auto& x : h) {
            peak = std::max(peak, x.value());
        }
        std::printf("solver_terms=%u max_column=%.9g max_FG=%.9g max_H=%.9g bad_weights=%zu\n", a.total_nnz, f, fg,
                    peak, bad);
        require(!bad && std::max({f, fg, peak}) <= Real(1.0001), "Packed operator passivity");
    }

    inline Result run(const VkContext& ctx, const std::string& name, const Options& o, const std::string& mode,
                      Sources& light, bool reuse = false, const AssembledScene* geometry = nullptr,
                      AssembledScene* cache = nullptr) {
        auto start = Clock::now();
        Result out;
        StageTimes times;
        auto scene = std::make_shared<const Scene>(load_scene(name, o.width, o.height));
        times.load = ms(start);
        Resources v(ctx);
        KindChoice kind;
        kind.lattice.l_p = kind.lattice.l_d = 1;
        kind.lattice.l_u = o.k;
        kind.lattice.order = o.order;
        kind.lattice.report = o.report;
        OperatorFullGpu full(ctx, *scene, v.gpu);
        out.accelerated = mode == "full" && full.attach(kind, o.k);
        if (mode == "full") {
            bool supported = scene->media.empty() && o.k <= 4 && !o.order && !o.report;
            for (const auto& r : scene->regions) {
                supported = supported && r.K <= 4;
            }
            require(out.accelerated == supported, "Unexpected operator route");
        }
        auto step = Clock::now();
        times.init = ms(start) - times.load;
        const bool cold = o.gpu_cold && mode == "full";
        require(!cold || (out.accelerated && !reuse && !geometry && !o.operator_only),
                "Cold mode requires an independent static FP32 formula frame");
        auto cells = cold ? cold_cells(scene, o.n, o.k, kind) : unified_scene(scene, o.n, o.k, {}, kind).cells;
        times.cut = ms(step);
        step = Clock::now();
        auto assembled = cold ? cold_assembly(cells, 8) : geometry ? *geometry : assemble(cells, 8, 8);
        times.assembly = ms(step);
        step = Clock::now();
        if (cache) {
            *cache = assembled;
        }
        std::vector<const UnifiedCell*> pointers;
        for (auto& cell : cells) {
            pointers.push_back(&cell);
        }
        Carrier carrier(pointers);
        Channels channels(carrier, assembled);
        times.channels = ms(step);
        step = Clock::now();
        v.gpu = upload_scene(ctx, *scene, &assembled, &carrier);
        times.upload = ms(step);
        const auto& counts = assembled.table.counts;
        std::printf("load_ms=%.3f init_ms=%.3f unified_cut_ms=%.3f assembly_ms=%.3f empty_setup_ms=%.3f "
                    "empty_loop_ms=%.3f empty_merge_ms=%.3f channels_ms=%.3f upload_scene_ms=%.3f entries=%d "
                    "empty_nodes=%ld empty_terms=%zu shared_terms=%zu cached=%d\n",
                    times.load, times.init, times.cut, times.assembly, 1000 * counts.set_up_seconds,
                    1000 * counts.loop_seconds, 1000 * counts.merge_seconds, times.channels, times.upload,
                    assembled.numbering.entry_count, counts.directions, assembled.table.G.vals.size(),
                    assembled.handover.vals.size(), geometry != nullptr);
        std::optional<TransportBuilderGpu> transport;
        if (cold) {
            step = Clock::now();
            auto options = o.transport.value_or(TransportGpuOptions{3136});
            options.receiver_spread = true;
            // Match the projected footprints of the high-flux primary columns.
            for (const auto& cell : cells) {
                options.emitting_cells.push_back(cell.callbacks.express_source || !cell.source.field.empty());
            }
            transport.emplace(ctx, v.gpu, assembled, options);
            auto stats = transport->run();
            std::printf("cold_h_ms=%.3f columns=%u samples=%u rays=%llu\n", ms(step), stats.exposed_out_count,
                        stats.rays_per_entry, static_cast<unsigned long long>(stats.rays_traced));
        }
        FieldBuildCounts builder;
        builder.l_p = builder.l_d = 1;
        builder.max_events = walk_cut(largest_albedo(*scene));
        builder.stream = 11;
        builder.share = ShareSetting::NEEDED;
        builder.hand_on = HandOn::NONE;
        auto begin = Clock::now();
        Operators ops;
        if (out.accelerated) {
            ops = full.build(cells, assembled, builder, carrier, channels, !reuse && !o.operator_only, o.profile);
        } else if (mode == "synth") {
            ScopedFormulaTauSynthGpu synth(ctx, *scene, v.gpu);
            ops = prepare_operators(cells, assembled, builder, {}, &carrier, &channels);
        } else {
            ops = prepare_operators(cells, assembled, builder, {}, &carrier, &channels);
        }
        out.build = ms(begin);
        std::printf("scene=%s path=%s fallback=%d setup_ms=%.3f operator_ms=%.3f unknowns=%d\n", name.c_str(),
                    cold ? "cold" : mode.c_str(), mode == "full" && !out.accelerated, ms(start) - out.build, out.build,
                    assembled.numbering.unknown_count);
        if (out.accelerated) {
            auto s = full.stats();
            std::printf("rays=%u pairs=%u arrivals=%u terms=%u refined=%u glass=%u coat=%u alpha=%u mapped=%u exits=%u "
                        "max_sent=%.9g faults=%u bytes=%llu\n",
                        s.rays, s.pairs, s.arrivals, s.terms, s.refined, s.glass, s.coat, s.alpha, s.mapped, s.exits,
                        s.max_column, s.fault, static_cast<unsigned long long>(full.bytes()));
            for (auto& t : full.timings()) {
                std::printf("pass=%s gpu_ms=%.4f\n", t.name.c_str(), t.milliseconds);
            }
            require(!s.fault && s.max_column <= Real(1.0001), "Cell passivity");
        }
        // Time the resident construction contract separately when no CPU export was requested.
        if (o.operator_only) {
            return out;
        }
        begin = Clock::now();
        std::optional<ColdSourcesGpu> device;
        if (cold) {
            light = {};
            light.private_first = assembled.numbering.private_first;
            light.relation.by_lines.assign(cells.size(), 1);
            light.relation.entries = assembled.numbering.entry_count;
            light.relation.unknowns = assembled.numbering.unknown_count;
        } else if (!reuse) {
            sources(light, cells, assembled, carrier, channels, ops, builder, &times);
        }
        require(light.private_first == assembled.numbering.private_first, "Private numbering mismatch");
        step = Clock::now();
        const auto& r = light.relation;
        if (!out.accelerated) {
            v.cpu = upload_cell_assets(ctx, ops, assembled, &r);
        }
        const auto& assets = out.accelerated ? full.assets(r) : v.cpu;
        times.assets = ms(step);
        step = Clock::now();
        if (cold) {
            v.links = transport->build_solver_links(assembled);
            std::printf("pack_h_ms=%.3f h_terms=%u\n", ms(step), v.links.h_nnz);
            device.emplace(ctx, v.gpu, kind, assembled);
            device->build(carrier, ops, builder, *transport, v.links);
        } else if (o.transport) {
            TransportBuilderGpu transport(ctx, v.gpu, assembled, *o.transport);
            transport.run();
            v.links = transport.build_solver_links(assembled, &r);
        } else {
            v.links = upload_transport_links(ctx, make_transport(assembled, ops.mode), assembled, &r);
        }
        times.links = ms(step);
        Real source_ms = ms(begin);
        begin = Clock::now();
        // SolverGpu visits all rows. Run the same unpruned support callback on both worlds.
        for (size_t i = 0; i < cells.size(); i++) {
            if (!cells[i].callbacks.items.contains("support")) {
                continue;
            }
            std::vector<char> dark(ops.parts.at(i)->sets.at(0).count, 0);
            CellVectors input;
            input.dark_private.emplace_back(dark);
            cells[i].callbacks.items.at("support").run(input);
        }
        times.support = ms(begin);
        std::optional<SolverGpu> solver;
        if (!cold) {
            solver.emplace(ctx);
        }
        GpuSolveOptions solve_options;
        solve_options.check_interval = o.check_interval;
        solve_options.keep_gpu_buffers = false;
        auto solved = cold ? device->solve(assets, v.links, solve_options)
                           : solver->solve(assets, v.links, light.lamp.S, light.lamp.laid_in, solve_options);
        Real solve_ms = ms(begin);
        out.rounds = solved.rounds;
        begin = Clock::now();
        if (cold) {
            light.lamp.incident = device->incident();
        }
        auto products = out.accelerated ? full.flight(solved, cold ? device->buffers() : solver->working_buffers(), r,
                                                      light.lamp.incident)
                                        : host_field(cells, assembled, ops, light, solved);
        v.field = upload_flight_field(ctx, *scene, carrier, assembled, products, nullptr, v.gpu);
        v.vis = v.raster.create_visibility_buffer(o.width, o.height);
        auto camera = make_gpu_camera(scene->camera, v.gpu.info.scene_radius);
        v.raster.render_camera_visibility(v.gpu, camera, v.vis);
        FlightReaderGpu flight(ctx);
        out.rgb = flight.read(v.gpu, camera, v.vis, v.field, o.read).rgb;
        const auto read_ms = ms(begin);
        out.wall = ms(start);
        if (cold) {
            std::printf("assets_ms=%.3f links_ms=%.3f support_ms=%.3f solver_ms=%.3f g_terms=%u\n", times.assets,
                        times.links, times.support, solve_ms - times.support, v.links.g_nnz);
        } else {
            std::printf("lamp_ms=%.3f relation_ms=%.3f assets_ms=%.3f links_ms=%.3f support_ms=%.3f solver_ms=%.3f "
                        "lamp_lines=%ld lamp_pilot=%ld lamp_asked=%ld relation_lines=%ld answers=%ld "
                        "g_terms=%u incident_terms=%zu private_g_terms=%d scaled_exits=%zu\n",
                        times.lamp, times.relation, times.assets, times.links, times.support, solve_ms - times.support,
                        light.lamp.ledger.lines, light.lamp.ledger.pilot_lines, light.lamp.ledger.asked_lines,
                        r.made.lines, r.made.answers, v.links.g_nnz, r.inc_in.size(),
                        r.row_start.empty() ? 0 : r.row_start.back() - r.row_start.at(r.entries),
                        size_t(std::count_if(r.exit_scale.begin(), r.exit_scale.end(), [](Real x) { return x != 1; })));
        }
        size_t bad = invalid(light.lamp.incident) + invalid(solved.u) + invalid(solved.xu) + invalid(solved.in_field);
        if (cold && o.audit) {
            const auto& work = device->buffers();
            std::vector<std::array<Real, 4>> field(work.unknown_count);
            for (auto buffer : {device->source(), work.laid_in, work.b}) {
                ctx.download_buffer(buffer, field.data(), field.size() * sizeof(field[0]));
                for (auto& colour : field) {
                    for (int k = 0; k < 3; k++)
                        bad += !std::isfinite(colour[k]) || colour[k] < 0;
                }
            }
        } else if (!cold) {
            bad += invalid(light.lamp.S) + invalid(light.lamp.laid_in);
        }
        for (auto& p : products.products) {
            if (p.contains("arrival_field")) {
                bad += invalid(p.at("arrival_field"));
            }
        }
        for (Real v : out.rgb) {
            bad += !std::isfinite(v) || v < 0;
        }
        std::printf("scene=%s path=%s matched=%d sources_links_ms=%.3f solve_ms=%.3f read_ms=%.3f wall_ms=%.3f "
                    "rounds=%d patches=%u bad=%zu\n",
                    name.c_str(), cold ? "cold" : mode.c_str(), reuse, source_ms, solve_ms, read_ms, out.wall,
                    out.rounds, v.field.total_patches, bad);
        require(!bad && out.rounds < solve_options.max_rounds && out.rgb.size() == size_t(o.width) * o.height * 3,
                "Field, image or convergence");
        if (o.audit && out.accelerated) {
            audit(ctx, assets, v.links);
            require(v.field.total_patches > 0, "Flight produced an empty patch table");
        }
        out.u = std::move(solved.u);
        save(name + "_" + (cold ? "cold" : mode) + ".ppm", o, out);
        return out;
    }
}  // namespace bolt::vk::frame
