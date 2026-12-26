#include "bolt/vulkan/caustics_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "bolt/backend/carry/turned_light.hpp"
#include "bolt/backend/lamp/turning_sheets.hpp"
#include "bolt/backend/read/front/ask.hpp"
#include "bolt/backend/read/front/light.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/vulkan/read_gpu.hpp"

namespace bolt::vk {

    namespace {

        struct alignas(16) Sample {
            Colour broad{};
            uint32_t first = 0;
        };
        struct alignas(16) Place {
            Vec3 from;
            Real kind;
            Colour strength;
            uint32_t end;
            Vec3 at;
            Real cdf;
            std::array<std::array<Real, 4>, 3> turn{};
        };
        static_assert(sizeof(Sample) == 16 && sizeof(Place) == 96);

        Vec3 vector_of(const float* p) {
            return {p[0], p[1], p[2]};
        }

        bool lit(Colour c) {
            return c.x > 0 || c.y > 0 || c.z > 0;
        }

        // Keep CPU order and the CDF local to each patch, including coincident places already merged by carry.
        std::vector<Place> pack_places(const Unfound& u) {
            const auto& a = u.arrivals;
            if (a.places.size() != u.strength.size() || a.up_to.size() != a.places.size() ||
                a.places.size() > std::numeric_limits<uint32_t>::max() / sizeof(Place)) {
                throw std::invalid_argument("Flight: invalid Unfound place table");
            }
            std::vector<Place> out;
            out.reserve(a.places.size());
            for (size_t k = 0; k < a.places.size(); ++k) {
                const auto& p = a.places[k];
                Place q{p.from, p.bent ? Real(2) : Real(p.far), u.strength[k], 0, p.at, a.up_to[k]};
                for (int j = 0; j < 3; ++j) {
                    q.turn[j] = {p.turn[j].x, p.turn[j].y, p.turn[j].z, 0};
                }
                out.push_back(q);
            }
            for (const auto& range : a.first) {
                for (size_t j = 1; j < range.size(); ++j) {
                    int begin = range[j - 1], end = range[j];
                    if (begin < 0 || begin > end || size_t(end) > out.size()) {
                        throw std::invalid_argument("Flight: invalid Unfound patch range");
                    }
                    if (begin != end) {
                        out[begin].end = static_cast<uint32_t>(end);
                    }
                }
            }
            return out;
        }

        // A sheet owns just the paths whose first event is in turned_by. See read_halves 3c.
        TurnedLight lamp_turns(const Scene& scene, const Carrier& carrier, const GpuScene& gpu, const Reader& reader,
                               const CausticCounts& counts, uint64_t& sheet_count) {
            std::vector<bool> sharp(carrier.count()), lobe(carrier.count());
            for (const auto& t : gpu.host_tri_meta) {
                if (t.cell < 0 || t.cell >= carrier.count()) {
                    throw std::invalid_argument("Flight: invalid cell for caustic projection");
                }
                const Material& m = scene.materials.at(t.material);
                if (m.mirror || is_smooth_dielectric(m)) {
                    sharp[t.cell] = true;
                } else if (m.gltf && m.roughness <= Real(0.30) && m.metallic > Real(0.25)) {
                    lobe[t.cell] = true;
                }
            }
            std::vector<UnfoundSheet> sheets;
            const auto& options = reader.options();
            const auto turning = turning_cells(carrier);
            for (int lamp = 0; lamp < carrier.count(); ++lamp) {
                // Only SHARP-first paths from a point, spot or sun belong to Unfound.
                // ONE_LOBE from the same lamp is disjoint. TurnedLight::connected_part
                // keeps just what the receiver would have connected through the lobe.
                const auto bare = pencils_without_extent(carrier.cell(lamp));
                for (int c : turning) {
                    if (counts.bare_side == 0 || bare.empty() || !lobe[c]) {
                        continue;
                    }
                    const auto first = sheets.size();
                    const int copies = counts.bare_side * counts.bare_side;
                    for (size_t pencil : bare) {
                        add_bare_sheets(carrier, lamp, pencil, c, copies, counts.tile_side, options.stream, &sheets);
                    }
                    if (sheets.size() > first) {
                        take_lobes(&sheets, first, mix64(options.stream ^ (uint64_t(lamp) << 32) ^ uint64_t(c)));
                    }
                }

                const auto& groups = carrier.cell(lamp).source.emitter_groups;
                if (groups.empty()) {
                    continue;
                }
                // A lamp made of many pieces already samples many distinct origins.
                int points = std::max(1, int(std::ceil(counts.lamp_side * std::sqrt(2.0 / groups.size()))));
                for (int c : turning) {
                    for (int way = 0; way < 2; ++way) {
                        if (!(way == 0 ? sharp[c] : lobe[c])) {
                            continue;
                        }
                        size_t first = sheets.size();
                        for (size_t piece = 0; piece < groups.size(); ++piece) {
                            add_lamp_sheets(carrier, lamp, piece, c, points, counts.tile_side, options.stream, &sheets);
                        }
                        if (way == 1 && sheets.size() > first) {
                            take_lobes(&sheets, first, mix64(options.stream ^ (uint64_t(lamp) << 32) ^ uint64_t(c)));
                        }
                    }
                }
            }
            sheet_count = sheets.size();
            return turned_light(carrier, *reader.inputs().scene, sheets,
                                {counts.branch_target, options.max_events, options.max_steps, false, false});
        }

        struct Probe : Receiver {
            front::Record record;
            void add(const Unknown& u, Colour w) override { record.weights.push_back(front::Weight::of(u, w)); }

            // Ask the same cell that wrote the field for the receiving patch and its reconstruction row.
            // A surface on a cell face must be addressed as an entry on that face.
            Answer sample(const UnifiedCell& cell, Vec3 x, Vec3 n, Real scale) {
                record.weights.clear();
                const auto& pose = cell.placement;
                const Vec3 local = pose.to_local(x), normal = pose.to_local_direction(n);
                const Real tolerance = numerics().unfound_same_place * scale;
                Line line;
                line.carries = Line::Carries::RADIANCE;
                line.direction = -normal;
                line.start = Line::Start::INSIDE;
                line.origin = local + tolerance * normal;
                for (size_t f = 0; f < cell.geometry.faces.size(); ++f) {
                    const auto& face = cell.geometry.faces[f];
                    if (dot(normal, face.normal()) > Real(0.999) &&
                        std::abs(dot(local - face.origin, face.normal())) <= tolerance) {
                        line.start = Line::Start::ENTER;
                        line.face = static_cast<int>(f);
                        line.st = face.coords(local);
                        break;
                    }
                }
                Answer a = cell.rays.answer(line, *this);
                if (a.kind != Answer::Kind::EVENT || length(a.point - local) > 2 * tolerance) {
                    return {};
                }
                return a;
            }
        };

        // A patch uses its places OR the field row. The lamp-side beams are disjoint from both.
        Sample receiver(const UnifiedCell& cell, int c, Vec3 x, Vec3 normal, Real scale, const TurnedBeams& beams,
                        const Unfound* unfound, const front::Light* field, const front::Light* rest, Probe& probe,
                        ReadStats& stats, std::vector<TurnedBeams::Light>& incoming) {
            incoming.clear();
            beams.at(c, x, normal, false, &incoming);
            Sample out;
            if (incoming.empty() && !unfound && !rest) {
                return out;
            }
            const Answer a = probe.sample(cell, x, normal, scale);
            if (a.kind != Answer::Kind::EVENT) {
                return out;
            }
            if (cell.rays.kernel) {
                // Only the broad kernel. A narrow metal's own VNDF continuation already traces its specular part.
                for (const auto& b : incoming) {
                    const Toward wi{false, cell.placement.to_local_direction(b.toward)};
                    out.broad = out.broad + b.irradiance * cell.rays.kernel(a.handle, wi).value;
                }
            }
            const front::Row row{c, 0, static_cast<int32_t>(probe.record.weights.size()), front::Row::Kind::UNFOUND,
                                 a.point};
            if (rest && row.count) {
                out.broad = out.broad + rest->of_row(probe.record, row, stats);
            }
            if (!unfound) {
                return out;
            }
            if (a.patch >= 0 && size_t(c) < unfound->arrivals.first.size()) {
                const auto& first = unfound->arrivals.first[c];
                const auto k = static_cast<size_t>(a.patch);
                if (k + 1 < first.size() && first[k] < first[k + 1]) {
                    out.first = uint32_t(first[k]) + 1;
                    return out;
                }
            }
            if (field && row.count) {
                out.broad = out.broad + field->of_row(probe.record, row, stats);
            }
            return out;
        }

        struct Side {
            uint32_t first = 0, n = 0;
        };
        using Sides = std::array<Side, 2>;
        static_assert(sizeof(Sides) == 16);

        // Only sites with a directional range need a GPU integration. The staging
        // table is discarded after dispatch. No screen-sized scratch or per-frame pass.
        struct ReceiverPoint {
            uint32_t sample, tri_side;
            Real u, v;
        };
        static_assert(sizeof(ReceiverPoint) == 16);

        void project_places(const VkContext& ctx, const GpuScene& scene, const GpuUnfoundCaustics& light,
                            const std::vector<ReceiverPoint>& points) {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            constexpr std::array<uint32_t, 10> slots{2, 3, 4, 5, 6, 7, 8, 29, 30, 31};
            for (uint32_t slot : slots) {
                bindings.push_back({slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            struct Projection {
                const VkContext& ctx;
                ComputePipeline pipe{};
                GpuBuffer sites{};
                ~Projection() {
                    ctx.destroy_compute_pipeline(pipe);
                    ctx.destroy_buffer(sites);
                }
            } projection{ctx};
            auto& pipe = projection.pipe;
            pipe = ctx.create_compute_pipeline(VkContext::shader_path("caustics_project.comp.spv"), bindings);
            projection.sites = ctx.create_device_buffer(points, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            const std::array<const GpuBuffer*, slots.size()> buffers{
                &scene.info_buf, &scene.tri_meta,     &scene.materials,  &scene.textures, &scene.texels,
                &scene.srgb_lut, &scene.rough_tables, &projection.sites, &light.samples,  &light.places};
            std::array<VkDescriptorBufferInfo, slots.size()> info{};
            std::array<VkWriteDescriptorSet, slots.size()> writes{};
            for (size_t i = 0; i < slots.size(); ++i) {
                info[i] = {buffers[i]->handle, 0, VK_WHOLE_SIZE};
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pipe.desc_set, slots[i], 0, 1,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &info[i],      nullptr};
            }
            vkUpdateDescriptorSets(ctx.device(), writes.size(), writes.data(), 0, nullptr);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                        nullptr);
                const uint32_t groups = (static_cast<uint32_t>(points.size()) + 63) / 64;
                const uint32_t x = std::min(groups, 65535u);
                vkCmdDispatch(cmd, x, (groups + x - 1) / x, 1);
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &barrier, 0, nullptr, 0, nullptr);
            });
        }

        // Thread-local scratch, deterministic concatenation by triangle. Propagate a failed cell query
        // outside the parallel region rather than unwinding through OpenMP.
        template <class F> void parallel_for(size_t count, const F& visit) {
            std::exception_ptr failure;
#pragma omp parallel
            {
                Probe probe;
                ReadStats stats;
                std::vector<TurnedBeams::Light> lights;
#pragma omp for schedule(dynamic, 32)
                for (size_t i = 0; i < count; ++i) {
                    try {
                        visit(i, probe, stats, lights);
                    } catch (...) {
#pragma omp critical(bolt_caustics_failed)
                        {
                            if (!failure) {
                                failure = std::current_exception();
                            }
                        }
                    }
                }
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
        }
    }  // namespace

    GpuUnfoundCaustics upload_unfound_caustics(const VkContext& ctx, const Scene& scene, const Carrier& carrier,
                                               const GpuScene& gpu, const Reader& reader, const CausticCounts& counts) {
        const auto& in = reader.inputs();
        if (!in.scene || !in.solution || !(gpu.info.scene_radius > 0) || counts.receiver_side < 1 ||
            counts.tile_side < 1 || counts.lamp_side < 1 || counts.receiver_side > 4096 || counts.lamp_side > 64 ||
            counts.bare_side < 0 || counts.bare_side > 64 || counts.tile_side > 1024 ||
            gpu.info.cell_count > uint32_t(carrier.count()) || gpu.host_tri_meta.size() != gpu.info.triangle_count) {
            throw std::invalid_argument("Flight: invalid frame or caustic counts");
        }
        GpuUnfoundCaustics out;
        auto turns = lamp_turns(scene, carrier, gpu, reader, counts, out.sheets);
        out.beams = turns.beams.size();
        std::vector<bool> has_beam(carrier.count()), has_row(carrier.count());
        for (const auto& beam : turns.beams) {
            has_beam.at(beam.cell) = true;
        }
        const TurnedBeams beams(carrier.count(), std::move(turns.beams));
        // Only lines without a resolvable footprint land in rest. Crossings
        // are already accounted for by the beams that go on from them.
        Unfound remainder;
        std::unique_ptr<front::Light> field, rest;
        turns.rest.entered.clear();
        if (!turns.rest.empty()) {
            give_unfound_field(carrier, *in.scene, *in.solution, turns.rest, &remainder);
            rest = std::make_unique<front::Light>(carrier, front::LightInputs{in.scene, &remainder.field},
                                                  reader.options());
            for (size_t c = 0; c < has_beam.size(); ++c) {
                has_beam[c] = has_beam[c] || !remainder.field.products.at(c).empty();
            }
        }
        std::vector<Place> places;
        if (in.unfound) {
            places = pack_places(*in.unfound);
            const auto& u = in.unfound->field;
            if (u.products.size() == size_t(carrier.count())) {
                field = std::make_unique<front::Light>(carrier, front::LightInputs{in.scene, &u}, reader.options());
            }
            for (size_t c = 0; c < has_row.size(); ++c) {
                has_row[c] = (c < in.unfound->arrivals.first.size() && !in.unfound->arrivals.first[c].empty()) ||
                             (field && !u.products[c].empty());
            }
        }
        if (!out.beams && !rest && std::none_of(has_row.begin(), has_row.end(), [](bool b) { return b; })) {
            return out;
        }

        const Real scale = gpu.info.scene_radius;
        std::vector<Sides> sides(gpu.host_tri_meta.size());
        std::vector<std::vector<Sample>> data(sides.size());
        parallel_for(sides.size(), [&](size_t t, Probe& probe, ReadStats& stats, auto& lights) {
            const auto& tri = gpu.host_tri_meta[t];
            const int c = tri.cell;
            const auto& cell = carrier.cell(c);
            const auto& m = scene.materials[tri.material];
            if ((!has_beam[c] && !has_row[c]) || !cell.rays.answer || !cell.rays.line || !(tri.area > 0) || m.mirror ||
                is_smooth_dielectric(m)) {
                return;
            }
            const Vec3 a = vector_of(tri.p0), b = vector_of(tri.p1), d = vector_of(tri.p2);
            const uint32_t n = std::clamp(int(std::ceil(std::sqrt(2 * tri.area) * counts.receiver_side / (2 * scale))),
                                          1, counts.receiver_side);
            for (int side = 0; side < ((tri.flags & 1) ? 2 : 1); ++side) {
                const Vec3 normal = (side ? -1 : 1) * vector_of(tri.geo_n);
                auto& samples = data[t];
                const auto first = samples.size();
                bool used = false;
                for (uint32_t j = 0; j < n; ++j) {
                    for (uint32_t i = 0; i + j < n; ++i) {
                        const Vec3 x = a + ((i + Real(1) / 3) / n) * (b - a) + ((j + Real(1) / 3) / n) * (d - a);
                        Sample s = receiver(cell, c, x, normal, scale, beams, has_row[c] ? in.unfound : nullptr,
                                            field.get(), rest.get(), probe, stats, lights);
                        used = used || s.first || lit(s.broad);
                        samples.push_back(s);
                    }
                }
                if (used) {
                    sides[t][side] = {static_cast<uint32_t>(first), n};
                } else {
                    samples.resize(first);
                }
            }
        });
        std::vector<Sample> samples;
        std::vector<ReceiverPoint> points;
        for (size_t t = 0; t < sides.size(); ++t) {
            if (samples.size() + data[t].size() > std::numeric_limits<uint32_t>::max() / sizeof(Sample)) {
                throw std::length_error("Flight: caustic receiver table is too large");
            }
            const uint32_t base = static_cast<uint32_t>(samples.size());
            samples.insert(samples.end(), data[t].begin(), data[t].end());
            for (uint32_t k = 0; k < 2; ++k) {
                auto& side = sides[t][k];
                side.first += base;
                if (places.empty() || counts.per_hit) {
                    continue;
                }
                uint32_t index = side.first;
                for (uint32_t j = 0; j < side.n; ++j) {
                    for (uint32_t i = 0; i + j < side.n; ++i, ++index) {
                        if (samples[index].first) {
                            points.push_back(
                                {index, uint32_t(t) * 2 + k, (i + Real(1) / 3) / side.n, (j + Real(1) / 3) / side.n});
                        }
                    }
                }
            }
        }
        if (samples.empty()) {
            return out;
        }
        out.triangle_count = gpu.info.triangle_count;
        out.sample_count = static_cast<uint32_t>(samples.size());
        out.place_count = static_cast<uint32_t>(places.size());
        out.per_hit = counts.per_hit && !places.empty();
        out.projected = static_cast<uint32_t>(points.size());
        out.place_draws = std::clamp(reader.options().place_draws, 0, 65535);
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(ctx.physical_device(), &properties);
        if (std::max({sides.size() * sizeof(Sides), samples.size() * sizeof(Sample), places.size() * sizeof(Place)}) >
            properties.limits.maxStorageBufferRange) {
            throw std::length_error("Flight: caustic table exceeds the storage buffer range");
        }
        try {
            out.triangles = ctx.create_device_buffer(sides, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.samples = ctx.create_device_buffer(samples, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            if (!places.empty()) {
                out.places = ctx.create_device_buffer(places, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                if (!points.empty()) {
                    project_places(ctx, gpu, out, points);
                }
            }
        } catch (...) {
            destroy_unfound_caustics(ctx, out);
            throw;
        }
        out.vram_bytes = out.triangles.size + out.samples.size + out.places.size;
        return out;
    }

    void destroy_unfound_caustics(const VkContext& ctx, GpuUnfoundCaustics& light) {
        ctx.destroy_buffer(light.triangles);
        ctx.destroy_buffer(light.samples);
        ctx.destroy_buffer(light.places);
        light = {};
    }

    uint32_t calibrate_flight_patches(const Carrier& carrier, const Reader& reader,
                                      const std::vector<GpuCellFieldRange>& ranges,
                                      std::vector<GpuPatchField>& patches) {
        // Flight's calibrating lines read the whole solution at the NEXT broad event. Use the
        // source-independent place look for these lines: no direct lighting or T is in this estimate.
        const auto& in = reader.inputs();
        if (!in.scene || !in.solution || ranges.size() < size_t(carrier.count())) {
            throw std::invalid_argument("Flight: invalid calibration frame");
        }
        ReadOptions options = reader.options();
        options.turned_by_places = options.sky_by_places = false;
        front::WorldInputs inputs;
        inputs.scene = in.scene;
        inputs.maps = &reader.light_maps();
        inputs.channels = in.channels;
        inputs.known = in.known;
        const front::World world(carrier, inputs, options);
        const front::Light light(carrier, {in.scene, in.solution, in.known, in.unanswered}, options);
        std::vector<int> cells(patches.size());
        for (int c = 0; c < carrier.count(); ++c) {
            const auto& r = ranges[c];
            if (size_t(r.patch_begin) + r.patch_count > cells.size()) {
                throw std::invalid_argument("Flight: invalid calibration patch range");
            }
            std::fill_n(cells.begin() + r.patch_begin, r.patch_count, c);
        }
        std::vector<int> used(patches.size());
        parallel_for(patches.size(), [&](size_t index, Probe& probe, ReadStats& stats, auto&) {
            auto& patch = patches[index];
            const int c = cells[index];
            const auto& cell = carrier.cell(c);
            if (!cell.rays.answer || !cell.rays.line) {
                return;
            }
            const Vec3 x = vector_of(patch.centroid), normal = vector_of(patch.normal);
            const Answer a = probe.sample(cell, x, normal, std::max(length(x), patch.radius));
            if (!a.flight_diffuse_row || !a.repeatable_event || a.flight_chart < 0) {
                return;
            }
            front::OpenPlaces::At from;
            from.cell = c;
            from.answer = a;
            from.point = x;
            from.normal = normal;
            const auto [u, v] = across(normal);
            const Frame frame{u, v, normal};
            constexpr int side = 16;
            std::vector<Vec3> directions;
            directions.reserve(side * side);
            for (int k = 0; k < side * side; ++k) {
                const Vec2 st{(k % side + keyed_uniform(options.stream, index, k, PURPOSE_DIRECTION_U)) / side,
                              (k / side + keyed_uniform(options.stream, index, k, PURPOSE_DIRECTION_V)) / side};
                directions.push_back(square_direction(frame, st));
            }
            const auto lines = world.look_lines(from, directions, {});
            std::vector<front::LookEnd> ends;
            std::vector<Real> near;
            auto& record = probe.record;
            record.clear();
            world.look_out(*lines, 0, directions.size(), record, &ends, &near, nullptr, stats);
            // Equal-area samples of one node. As in BroadNode::response, remove the
            // residual second moment before trusting a correction to a patch mean.
            const Vec3 mean = vector_of(patch.irradiance);
            Vec3 sum{};
            Real noise = 0;
            for (size_t j = 0; j < directions.size(); ++j) {
                const auto result = light.read(record, j, nullptr, stats);
                if (lit(result.tally.unknown)) {
                    return;
                }
                const Vec3 d = PI * result.value - mean;
                sum = sum + d;
                noise += dot(d, d);
            }
            const Real power = dot(sum, sum);
            if (power > noise) {
                const Real trust = (power - noise) / power;
                const Vec3 adjusted = mean + (trust / Real(directions.size())) * sum;
                for (int j = 0; j < 3; ++j) {
                    if (mean[j] > 0 && adjusted[j] >= 0) {
                        const Real ratio = adjusted[j] / mean[j];
                        patch.irradiance[j] = adjusted[j];
                        patch.slope_u[j] *= ratio;
                        patch.slope_v[j] *= ratio;
                    }
                }
                used[index] = 1;
            }
        });
        return static_cast<uint32_t>(std::count(used.begin(), used.end(), 1));
    }

}  // namespace bolt::vk
