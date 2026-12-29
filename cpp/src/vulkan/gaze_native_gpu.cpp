#include "bolt/vulkan/gaze_native_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "bolt/core/numerics.hpp"
#include "gaze_native_cache.hpp"
#include "gaze_native_raster.hpp"

namespace bolt::vk {
    using namespace native;

    namespace {
        using Clock = std::chrono::steady_clock;
        Real elapsed(Clock::time_point start) {
            return std::chrono::duration<Real, std::milli>(Clock::now() - start).count();
        }

        struct Push {
            GpuCamera camera;
            uint32_t phase, epoch, capacity, rays, samples, iteration, limit;
            Real tolerance;
            uint64_t stream;
        };
        static_assert(sizeof(Push) == 128 && offsetof(Push, stream) == 112 && offsetof(State, draw) == 8288);

        // Includes physical storage buffer accesses and indirect argument copies.
        void barrier(VkCommandBuffer cmd) {
            VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m,
                                 0, nullptr, 0, nullptr);
        }
        enum Pass { VISIBILITY, PREPARE, BFS, CACHE, ALIAS, TRANSPORT, SOURCES, SOLVE, PASS_COUNT };
        constexpr const char* NAMES[] = {"visibility", "prepare",   "bfs",     "cache",
                                         "alias",      "transport", "sources", "solve"};
        constexpr uint32_t BINDINGS = 32;
    }  // namespace

    struct GazeNativeGpu::Impl {
        const VkContext& ctx;
        const GpuScene& scene;
        CellOperatorProvider& provider;
        NativeCounts counts;
        CameraPass camera;
        AssetCache cache;
        GpuFlightField projected{};
        FlightReaderGpu reader;
        TimestampProfiler timer;
        GpuBuffer state{}, host{}, directory{}, normals{}, indirect{}, edges{}, alias{}, queue{};
        ComputePipeline pipes[PASS_COUNT]{};
        Push pc{};
        enum class GraphUpdate { Keep, Compact, Trace };
        std::vector<uint32_t> previous, sampled;
        std::vector<uint32_t> active_slots;
        uint32_t graph_edges{};
        Impl(const VkContext& context, const GpuScene& gpu, CellOperatorProvider& source, NativeCounts config)
            : ctx(context), scene(gpu), provider(source), counts(config), camera(ctx), cache(ctx), reader(ctx),
              timer(ctx.create_profiler()) {}
        ~Impl() {
            destroy_flight_field(ctx, projected);
            for (auto& p : pipes) {
                ctx.destroy_compute_pipeline(p);
            }
            for (auto* b : {&state, &host, &directory, &normals, &indirect, &edges, &alias, &queue}) {
                ctx.destroy_buffer(*b);
            }
        }

        VkDescriptorSet set() const { return pipes[0].desc_set; }
        void descriptors() {
            const auto& f = cache.flight;
            const GpuBuffer* buffers[BINDINGS] = {&state,
                                                  &scene.tri_meta,
                                                  &scene.cell_tri_offset,
                                                  &scene.info_buf,
                                                  &directory,
                                                  &cache.lru,
                                                  &scene.region_faces,
                                                  &normals,
                                                  &scene.cell_region_tri_offset,
                                                  &scene.region_face_of_tri,
                                                  nullptr,
                                                  nullptr,
                                                  nullptr,
                                                  &cache.records,
                                                  &edges,
                                                  &f.patches,
                                                  &f.cell_ranges,
                                                  &scene.area_lights,
                                                  &scene.point_lamps,
                                                  &scene.spot_lamps,
                                                  &scene.directional_lamps,
                                                  &scene.materials,
                                                  &scene.sky_rgb,
                                                  &alias,
                                                  &queue,
                                                  &f.grid_descs,
                                                  &f.grid_voxel_ptr,
                                                  &f.grid_patch_idx,
                                                  &scene.textures,
                                                  &scene.texels,
                                                  &scene.srgb_lut,
                                                  &scene.rough_tables};
            for (uint32_t i = 0; i < BINDINGS; ++i) {
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = set();
                w.dstBinding = i;
                w.descriptorCount = 1;
                VkDescriptorBufferInfo buf{};
                VkDescriptorImageInfo image{};
                VkWriteDescriptorSetAccelerationStructureKHR as{
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
                if (buffers[i]) {
                    buf = {buffers[i]->handle, 0, VK_WHOLE_SIZE};
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w.pBufferInfo = &buf;
                } else if (i == 12) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    image.imageView = camera.vis.vis_image.view;
                    image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    w.pImageInfo = &image;
                } else {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                    as.accelerationStructureCount = 1;
                    as.pAccelerationStructures = i == 10 ? &scene.region_tlas.handle : &scene.scene_tlas.handle;
                    w.pNext = &as;
                }
                vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            }
        }

        void init(const Carrier& carrier, uint32_t width, uint32_t height) {
            if (!counts.capacity || counts.capacity > CAP || counts.waves < 3 || counts.waves > 4 ||
                counts.warm_rounds < 2 || counts.warm_rounds > 8 || !counts.cold_rounds ||
                (counts.cold_rounds | counts.warm_rounds) % 2 || !counts.crossings || !counts.photons ||
                !counts.source_batches || counts.source_batches > 32 || counts.photons > 4194304 ||
                !counts.transport_samples || counts.transport_samples > 512 || !counts.gather ||
                !ctx.features().shader_atomic_float || !scene.region_tlas || !scene.scene_tlas) {
                throw std::invalid_argument("invalid gaze counts, odd relaxation count or missing Vulkan capability");
            }
            pc.stream = counts.stream;
            pc.capacity = counts.capacity;
            pc.rays = counts.transport_samples;
            pc.samples = counts.photons;
            pc.limit = counts.crossings;
            pc.tolerance = numerics().plane_group_distance;
            std::vector<Quad> dir(scene.info.cell_count);
            std::vector<std::array<Real, 4>> axes;
            for (uint32_t i = 0; i < dir.size(); ++i) {
                const auto& cell = carrier.cell(i);
                dir[i][0] = axes.size();
                for (auto& face : cell.geometry.faces) {
                    auto n = cell.placement.to_world_direction(face.normal());
                    axes.push_back({n.x, n.y, n.z, 0});
                }
                dir[i][1] = axes.size();
            }
            if (axes.size() != scene.host_region_faces.size()) {
                throw std::invalid_argument("region and carrier face indices differ");
            }
            directory = ctx.create_device_buffer(dir, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            normals = ctx.create_device_buffer(axes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            cache.init(scene, counts.capacity);
            state = storage(ctx, sizeof(State));
            host = ctx.create_buffer(sizeof(State), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            indirect = ctx.create_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            edges = storage(ctx, 16);
            queue = storage(ctx, 96ull * counts.photons);
            const auto& info = scene.info;
            alias = storage(ctx, 16ull * (1 + info.area_light_count + info.point_lamp_count + info.spot_lamp_count +
                                          info.directional_lamp_count));
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (uint32_t i = 0; i < BINDINGS; ++i) {
                VkDescriptorType type = i == 10 || i == 11 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                                        : i == 12          ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT;
                if (i < 3) {
                    stages |= VK_SHADER_STAGE_VERTEX_BIT;
                }
                bindings.push_back({i, type, 1, stages, nullptr});
            }
            for (uint32_t i = 0; i < PASS_COUNT; ++i) {
                auto path = VkContext::shader_path(std::string("gaze_native_") + NAMES[i] + ".comp.spv");
                pipes[i] = ctx.create_compute_pipeline(path, bindings, sizeof(pc));
            }
            camera.init(width, height, pipes[0].set_layout);
            descriptors();
            ctx.immediate_submit([&](auto cmd) {
                barrier(cmd);
                dispatch(cmd, ALIAS, 0);
            });
        }

        void arguments(VkCommandBuffer cmd, size_t offset) {
            VkBufferCopy copy{offset, 0, 16};
            vkCmdCopyBuffer(cmd, state.handle, indirect.handle, 1, &copy);
            barrier(cmd);
        }
        void dispatch(VkCommandBuffer cmd, Pass p, uint32_t phase, uint32_t x = 1, uint32_t y = 1) {
            auto& pipe = pipes[p];
            pc.phase = phase;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipes[0].desc_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            if (!x) {
                arguments(cmd, offsetof(State, groups));
                vkCmdDispatchIndirect(cmd, indirect.handle, 0);
            } else {
                vkCmdDispatch(cmd, x, y, 1);
            }
            barrier(cmd);
        }
        void read_state(VkCommandBuffer cmd, bool full) {
            if (full) {
                VkBufferCopy copy{0, 0, offsetof(State, keys)};
                vkCmdCopyBuffer(cmd, state.handle, host.handle, 1, &copy);
            } else {
                constexpr size_t at = offsetof(State, direct);
                VkBufferCopy copies[] = {{0, 0, 16}, {at, at, sizeof(State) - at}};
                vkCmdCopyBuffer(cmd, state.handle, host.handle, 2, copies);
            }
            barrier(cmd);
        }

        void demand(VkCommandBuffer cmd) {
            timer.reset(cmd);
            auto scope = timer.begin(cmd, "camera");
            barrier(cmd);
            uint32_t x = (pc.camera.width + 7) / 8, y = (pc.camera.height + 7) / 8;
            vkCmdFillBuffer(cmd, state.handle, 0, VK_WHOLE_SIZE, 0);
            barrier(cmd);
            dispatch(cmd, VISIBILITY, 0, x, y);
            dispatch(cmd, PREPARE, 0);
            arguments(cmd, offsetof(State, draw));
            camera.draw(cmd, set(), indirect.handle, pc.camera);
            barrier(cmd);
            // Keep the overflow flag if even the candidate list did not fit.
            vkCmdFillBuffer(cmd, state.handle, 0, 12, 0);
            vkCmdFillBuffer(cmd, state.handle, 16, VK_WHOLE_SIZE, 0);
            barrier(cmd);
            dispatch(cmd, VISIBILITY, 1, x, y);
            timer.end(cmd, scope);
            scope = timer.begin(cmd, "region");
            for (uint32_t w = 1; w <= counts.waves; ++w) {
                dispatch(cmd, PREPARE, w);
                dispatch(cmd, BFS, w, 0);
            }
            dispatch(cmd, CACHE, 0);
            read_state(cmd, true);
            timer.end(cmd, scope);
        }

        // Only the compact frontier crosses the provider boundary. The
        // geometric H rows are reusable until membership or slot IDs change.
        GraphUpdate populate(const State& s, NativeFrame& f) {
            if (s.faults) {
                throw std::runtime_error("native visibility or working set exceeds capacity");
            }
            cache.populate(s, provider, pc.rays);
            std::vector<uint32_t> ids(s.ids, s.ids + s.count);
            std::sort(ids.begin(), ids.end());
            GraphUpdate update = GraphUpdate::Keep;
            if (s.misses || previous != ids) {
                // A hit-only subset can filter the previous ray destinations.
                // Any eviction invalidates slot references, even on re-entry.
                if (!s.misses && std::includes(sampled.begin(), sampled.end(), ids.begin(), ids.end())) {
                    update = GraphUpdate::Compact;
                } else {
                    update = GraphUpdate::Trace;
                    sampled = ids;
                }
            }
            previous = std::move(ids);
            active_slots.clear();
            uint64_t entries = 0;
            for (uint32_t k = 0; k < cache.assets.size(); ++k) {
                const auto& a = cache.assets[k];
                if (a.op.storage && std::binary_search(previous.begin(), previous.end(), a.id)) {
                    active_slots.push_back(k);
                    entries += a.op.entries;
                    f.excess_rows += a.op.excess_rows;
                    f.largest_column = std::max(f.largest_column, a.op.largest_column);
                    f.largest_row = std::max(f.largest_row, a.op.largest_row);
                }
            }
            if (active_slots.size() != s.count) {
                throw std::runtime_error("cache residency mismatch");
            }
            VkDeviceSize needed = 8 * entries * pc.rays;
            if (needed > edges.size) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
                if (needed > props.limits.maxStorageBufferRange) {
                    throw std::runtime_error("transport exceeds storage buffer range");
                }
                ctx.destroy_buffer(edges);
                edges = storage(ctx, needed);
                descriptors();
            }
            return update;
        }

        void lighting(VkCommandBuffer cmd, const NativeFrame& f, GraphUpdate update) {
            timer.reset(cmd);
            barrier(cmd);
            auto scope = timer.begin(cmd, "transport");
            if (update != GraphUpdate::Keep) {
                pc.iteration = update == GraphUpdate::Compact;
                for (uint32_t step = 0; step < 4; ++step) {
                    dispatch(cmd, TRANSPORT, step, (step & 1) ? 256 : 32, f.active);
                }
            }
            timer.end(cmd, scope);
            scope = timer.begin(cmd, "sources");
            // The emitter and region data are immutable. Both source vectors
            // stay resident alongside the operator until the graph changes.
            if (update != GraphUpdate::Keep) {
                pc.rays = counts.source_batches;
                dispatch(cmd, SOURCES, 0, 32, f.active);
                for (uint32_t batch = 0; batch < counts.source_batches; ++batch) {
                    for (pc.iteration = 0; pc.iteration < pc.limit; ++pc.iteration) {
                        if (pc.iteration || batch)
                            dispatch(cmd, SOURCES, 1);
                        dispatch(cmd, SOURCES, 2 + batch, pc.iteration ? 0 : (pc.samples + 127) / 128);
                    }
                }
                pc.rays = counts.transport_samples;
            }
            timer.end(cmd, scope);
            scope = timer.begin(cmd, "solve");
            for (pc.iteration = 0; pc.iteration < f.rounds; ++pc.iteration) {
                dispatch(cmd, SOLVE, 0, 32, f.active);
                dispatch(cmd, SOLVE, 1, 64, f.active);
            }
            dispatch(cmd, SOLVE, 2, 8, f.active);
            dispatch(cmd, SOLVE, update == GraphUpdate::Keep ? 3 : 4, 8, f.active);
            timer.end(cmd, scope);
            read_state(cmd, false);
        }

        NativeFrame render(const Camera& cam, bool download) {
            auto start = Clock::now();
            provider.profile = {};
            if (uint32_t(cam.width) != camera.vis.width || uint32_t(cam.height) != camera.vis.height || !++pc.epoch) {
                throw std::invalid_argument("camera dimensions changed or cache epoch exhausted");
            }
            pc.camera = make_gpu_camera(cam, scene.info.scene_radius);
            ctx.immediate_submit([&](auto cmd) { demand(cmd); });
            auto stages = timer.resolve();
            auto begin = Clock::now();
            const auto& s = *static_cast<const State*>(host.mapped);
            NativeFrame f{};
            f.visible = s.visible;
            f.active = s.count;
            f.misses = s.misses;
            f.raster_vis = stages[0].milliseconds;
            f.bfs_region = stages[1].milliseconds;
            auto update = populate(s, f);
            f.cache_miss_measure = elapsed(begin);
            f.rounds = pc.epoch == 1 || f.misses ? counts.cold_rounds : counts.warm_rounds;
            ctx.immediate_submit([&](auto cmd) { lighting(cmd, f, update); });
            stages = timer.resolve();
            if (s.faults) {
                throw std::runtime_error("invalid GPU flux");
            }
            if (update != GraphUpdate::Keep) {
                graph_edges = s.edges;
            }
            f.edges = graph_edges;
            f.direct = s.direct;
            f.continued = s.continued;
            f.truncated = s.truncated;
            f.landed = s.landed;
            f.transport = stages[0].milliseconds;
            f.gpu_sources = stages[1].milliseconds;
            f.warm_solve = stages[2].milliseconds;
            const auto tolerance = numerics().solve_stop;
            if (!std::isfinite(s.change + s.energy)) {
                throw std::runtime_error("nonfinite projection residual");
            }
            if (update != GraphUpdate::Keep || s.change > tolerance * tolerance * s.energy) {
                begin = Clock::now();
                if (update == GraphUpdate::Keep) {
                    ctx.immediate_submit([&](auto cmd) {
                        barrier(cmd);
                        dispatch(cmd, SOLVE, 4, 8, f.active);
                    });
                }
                destroy_flight_field(ctx, projected);
                std::vector<NativeField> fields;
                for (auto slot : active_slots) {
                    const auto& a = cache.assets[slot];
                    fields.push_back({int(a.id), a.op.entries, a.op.unknowns, a.field, &a.op});
                }
                if (!fields.empty()) {
                    projected = provider.project(ctx, scene, fields);
                }
                f.projection = elapsed(begin);
            }
            GpuReadOptions opts;
            opts.g = counts.gather;
            opts.stream = counts.stream;
            opts.download_rgb = download;
            auto image =
                reader.read(scene, pc.camera, camera.vis, projected.cell_ranges ? projected : cache.flight, opts);
            f.total_frame_ms = elapsed(start);
            f.readout = image.total_read_gpu_ms;
            f.rgb = std::move(image.rgb);
            for (Real value : f.rgb) {
                if (!std::isfinite(value) || value < 0) {
                    throw std::runtime_error("invalid Flight pixel");
                }
            }
            return f;
        }
    };

    GazeNativeGpu::GazeNativeGpu(const VkContext& ctx, const GpuScene& scene, const Carrier& carrier,
                                 CellOperatorProvider& provider, const NativeCounts& counts, uint32_t width,
                                 uint32_t height)
        : impl_(std::make_unique<Impl>(ctx, scene, provider, counts)) {
        impl_->init(carrier, width, height);
    }
    GazeNativeGpu::~GazeNativeGpu() = default;
    NativeFrame GazeNativeGpu::render(const Camera& camera, bool download) {
        return impl_->render(camera, download);
    }
    std::vector<int32_t> GazeNativeGpu::visibility() const {
        std::vector<uint32_t> pixels;
        std::vector<Real> depth;
        impl_->camera.raster.download_visibility(impl_->camera.vis, pixels, depth);
        std::vector<int32_t> ids;
        ids.reserve(depth.size());
        for (size_t i = 0; i < depth.size(); ++i) {
            ids.push_back(static_cast<int32_t>(pixels[4 * i]));
        }
        return ids;
    }
    std::vector<NativeLight> GazeNativeGpu::light() const {
        std::vector<NativeLight> cells;
        for (auto slot : impl_->active_slots) {
            const auto& a = impl_->cache.assets[slot];
            NativeLight l{a.id, a.op.entries, a.op.unknowns, a.op.entry_faces, {}, {}, {}};
            std::vector<std::array<Real, 4>> data(3 * l.entries + l.unknowns);
            if (!data.empty()) {
                impl_->ctx.download_buffer(a.field, data.data(), data.size() * 16);
            }
            for (auto row : data) {
                l.values.insert(l.values.end(), row.begin(), row.begin() + 3);
            }
            l.open.resize(l.unknowns);
            if (!a.op.rows) {
                for (size_t i = 0; i < l.unknowns; ++i)
                    l.open[i] = data[3 * l.entries + i][3] != 0;
            }
            data.resize(l.entries);
            impl_->ctx.download_buffer(a.field, data.data(), data.size() * 16,
                                       16ull * (4 * l.entries + 2 * l.unknowns));
            for (auto row : data) {
                l.scattered.insert(l.scattered.end(), row.begin(), row.begin() + 3);
            }
            if (a.op.rows && l.unknowns) {
                data.resize(l.unknowns);
                impl_->ctx.download_buffer(a.field, data.data(), data.size() * 16,
                                           16ull * (6 * l.entries + 4 * l.unknowns));
                for (size_t i = 0; i < data.size(); ++i)
                    l.open[i] = data[i][3] != 0;
            }
            cells.push_back(std::move(l));
        }
        std::sort(cells.begin(), cells.end(), [](auto& a, auto& b) { return a.id < b.id; });
        return cells;
    }
}  // namespace bolt::vk
