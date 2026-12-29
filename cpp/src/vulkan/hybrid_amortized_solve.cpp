#include "bolt/vulkan/hybrid_amortized_solve.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <numeric>

namespace bolt::vk {
    namespace {
        using Float4 = std::array<float, 4>;
        constexpr uint32_t width = 128;
        constexpr VkBufferUsageFlags storage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        uint32_t groups(uint32_t n, uint32_t size = width) {
            return n / size + (n % size != 0);
        }

        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src = compute, VkPipelineStageFlags dst = compute) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            if (src & compute) {
                b.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
            }
            if (src & transfer) {
                b.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
            }
            if (dst & compute) {
                b.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            }
            if (dst & transfer) {
                b.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            }
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        // Own handles centrally, including during a partially completed construction.
        struct Resources {
            const VkContext& ctx;
            std::vector<GpuBuffer> buffers;
            std::vector<ComputePipeline> pipes;

            explicit Resources(const VkContext& c) : ctx(c) {}
            Resources(const Resources&) = delete;
            Resources& operator=(const Resources&) = delete;
            ~Resources() {
                for (auto& p : pipes)
                    ctx.destroy_compute_pipeline(p);
                for (auto& b : buffers)
                    ctx.destroy_buffer(b);
            }

            uint64_t bytes() const {
                uint64_t total = 0;
                for (const auto& b : buffers)
                    total += b.size;
                return total;
            }

            GpuBuffer alloc(uint64_t bytes) {
                auto& b = buffers.emplace_back();
                b = ctx.create_buffer(bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                return b;
            }

            template <class T> GpuBuffer upload(const std::vector<T>& v) {
                auto& b = buffers.emplace_back();
                b = ctx.create_device_buffer(v, storage);
                return b;
            }

            ComputePipeline pipeline(const char* file, uint32_t push_bytes, std::initializer_list<GpuBuffer> args,
                                     const VkSpecializationInfo* spec = nullptr) {
                std::vector<VkDescriptorSetLayoutBinding> bindings;
                std::vector<VkDescriptorBufferInfo> info;
                for (auto b : args) {
                    if (!b)
                        throw std::invalid_argument("missing hybrid solver buffer");
                    bindings.push_back({uint32_t(bindings.size()), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                        VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
                    info.push_back({b.handle, 0, b.size});
                }
                auto& p = pipes.emplace_back();
                p = ctx.create_compute_pipeline(VkContext::shader_path(file), bindings, push_bytes, spec);
                std::vector<VkWriteDescriptorSet> writes;
                for (uint32_t i = 0; i < info.size(); ++i)
                    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.desc_set, i, 0, 1,
                                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i], nullptr});
                vkUpdateDescriptorSets(ctx.device(), uint32_t(writes.size()), writes.data(), 0, nullptr);
                return p;
            }
        };

        template <class T>
        void dispatch(VkCommandBuffer cmd, const ComputePipeline& p, const T& push, uint32_t count, bool sync = true) {
            if (!count)
                return;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(T), &push);
            vkCmdDispatch(cmd, count, 1, 1);
            if (sync) {
                barrier(cmd);
            }
        }

        struct Matrix {
            GpuBuffer rows, cols, weights, scales;
            RowBuckets buckets;
            bool scalar;
        };

        struct Apply {
            ComputePipeline pipe{};
            uint32_t count = 0;
            std::array<uint32_t, 11> push{};

            struct Transport {
                uint32_t n;
                GpuBuffer mask, rhs, next, laid, published, incident;
            };

            void bind(Resources& resources, const Matrix& m, GpuBuffer x, GpuBuffer y,
                      const Transport* tail = nullptr) {
                const auto& b = m.buckets;
                if (!b.non_empty_rows && !tail) {
                    return;
                }
                const uint32_t g1 = groups(b.b1_count), g8 = groups(b.b8_count, width / 8);
                count = g1 + g8 + groups(b.b32_count, width / resources.ctx.features().subgroup_size);
                push = {g1,          g1 + g8, b.b1_offset,         b.b8_offset, b.b32_offset, b.b1_count, b.b8_count,
                        b.b32_count, count,   tail ? tail->n : 0u, 0u};
                const VkBool32 scalar = m.scalar;
                const VkSpecializationMapEntry entry{0, 0, sizeof(scalar)};
                const VkSpecializationInfo spec{1, &entry, sizeof(scalar), &scalar};
                // F/G specialize out the dense tail. Supply valid descriptors
                // for its statically declared bindings even in those pipelines.
                const Transport unused{0, x, x, y, x, y, y};
                const auto& t = tail ? *tail : unused;
                count += groups(t.n);
                pipe = resources.pipeline(
                    "hybrid_solve_u8.comp.spv", sizeof(push),
                    {m.rows, m.cols, m.weights, m.scales, x, y, t.mask, t.rhs, t.next, t.laid, t.published, t.incident},
                    &spec);
            }

            void run(VkCommandBuffer cmd, bool publish = false, bool sync = true) const {
                auto params = push;
                params.back() = publish;
                dispatch(cmd, pipe, params, count, sync);
            }
        };
    }  // namespace

    struct GpuU8OperatorAssets::Impl {
        Resources owned;
        uint32_t n;
        Matrix f, g, h;
        GpuBuffer mask;

        Impl(const VkContext& ctx, const GpuCellAssetTable& a, const GpuTransportLinks& l)
            : owned(ctx), n(a.unknown_count) {
            if (!n || n != l.unknown_count || a.entry_count != l.entry_count)
                throw std::invalid_argument("incompatible hybrid operator tables");
            const auto sg = ctx.features().subgroup_size;
            if (sg < 8 || width % sg != 0)
                throw std::invalid_argument("unsupported hybrid subgroup width");
            mask = owned.alloc(4ull * n);
            auto pack = [&](const RowBuckets& b, uint64_t nnz, GpuBuffer rows, GpuBuffer cols, GpuBuffer vals,
                            bool fp16, bool scalar, uint32_t mask_count) {
                if (nnz != b.total_nnz || b.non_empty_rows != b.b1_count + b.b8_count + b.b32_count)
                    throw std::invalid_argument("inconsistent hybrid bucket counts");
                const uint32_t nr = b.non_empty_rows;
                Matrix m{owned.alloc(16ull * nr),
                         owned.alloc(4 * nnz),
                         owned.alloc(4 * (scalar ? (nnz + 3) / 4 : nnz)),
                         owned.alloc(4ull * nr),
                         b,
                         scalar};
                const std::array<uint32_t, 4> pc{nr, mask_count, scalar, fp16};
                Resources bake(ctx);
                const auto p =
                    bake.pipeline("hybrid_pack.comp.spv", sizeof(pc),
                                  {rows, cols, vals, l.is_in_entry, m.rows, m.cols, m.weights, m.scales, mask});
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    if (scalar)
                        vkCmdFillBuffer(cmd, m.weights.handle, 0, VK_WHOLE_SIZE, 0);
                    barrier(cmd, compute | transfer, compute | transfer);
                    dispatch(cmd, p, pc, groups(std::max(nr, mask_count)));
                });
                return m;
            };
            f = pack(a.buckets, a.total_nnz, a.bucket_info, a.col_idx, a.fp16_weights ? a.val_rgb_f16 : a.val_rgb,
                     a.fp16_weights, false, n);
            g = pack(l.g_buckets, l.g_nnz, l.g_bucket_info, l.g_col_idx, l.fp16_weights ? l.g_val_rgb_f16 : l.g_val_rgb,
                     l.fp16_weights, false, 0);
            h = pack(l.h_buckets, l.h_nnz, l.h_bucket_info, l.h_col_idx, l.h_vals, l.fp16_weights, true, 0);
        }
    };

    GpuU8OperatorAssets::GpuU8OperatorAssets(const VkContext& ctx, const GpuCellAssetTable& a,
                                             const GpuTransportLinks& l)
        : impl_(std::make_unique<Impl>(ctx, a, l)) {
    }
    GpuU8OperatorAssets::~GpuU8OperatorAssets() = default;
    uint64_t GpuU8OperatorAssets::vram_bytes() const {
        return impl_->owned.bytes();
    }
    uint32_t GpuU8OperatorAssets::unknown_count() const {
        return impl_->n;
    }
    uint64_t GpuU8OperatorAssets::weight_bytes() const {
        uint64_t bytes = 0;
        for (const auto* m : {&impl_->f, &impl_->g, &impl_->h})
            bytes += m->weights.size + m->scales.size;
        return bytes;
    }

    namespace {
        // Reuse a bounded ring. Only a producer lapping the GPU has to wait.
        struct Submission {
            const VkContext& ctx;
            TimestampProfiler timer;
            VkCommandBuffer cmd{};
            VkFence fence{};
            bool pending = false;

            explicit Submission(const VkContext& c) : ctx(c), timer(c.create_profiler(2)) {}
            ~Submission() {
                if (pending)
                    vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX);
                if (fence)
                    vkDestroyFence(ctx.device(), fence, nullptr);
                if (cmd)
                    vkFreeCommandBuffers(ctx.device(), ctx.command_pool(), 1, &cmd);
            }
            void wait() const {
                if (pending)
                    BOLT_VK_CHECK(vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX));
            }
            void begin() {
                wait();
                pending = false;
                if (!fence) {
                    const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    BOLT_VK_CHECK(vkCreateFence(ctx.device(), &info, nullptr, &fence));
                }
                if (!cmd) {
                    const VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                                            ctx.command_pool(), VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                    BOLT_VK_CHECK(vkAllocateCommandBuffers(ctx.device(), &alloc, &cmd));
                }
                VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                BOLT_VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
            }
            void submit(VkSemaphore wait_for = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE) {
                BOLT_VK_CHECK(vkEndCommandBuffer(cmd));
                BOLT_VK_CHECK(vkResetFences(ctx.device(), 1, &fence));
                VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                // Legacy queue-family transfers require the semaphore wait
                // to include the acquisition operation itself.
                const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                if (wait_for) {
                    info.waitSemaphoreCount = 1;
                    info.pWaitSemaphores = &wait_for;
                    info.pWaitDstStageMask = &stages;
                }
                if (signal) {
                    info.signalSemaphoreCount = 1;
                    info.pSignalSemaphores = &signal;
                }
                info.commandBufferCount = 1;
                info.pCommandBuffers = &cmd;
                BOLT_VK_CHECK(vkQueueSubmit(ctx.queue(), 1, &info, fence));
                pending = true;
            }
        };

        struct Semaphore {
            VkDevice device;
            VkSemaphore handle{};
            explicit Semaphore(VkDevice d) : device(d) {
                VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                BOLT_VK_CHECK(vkCreateSemaphore(device, &info, nullptr, &handle));
            }
            ~Semaphore() { vkDestroySemaphore(device, handle, nullptr); }
            Semaphore(const Semaphore&) = delete;
            Semaphore& operator=(const Semaphore&) = delete;
        };

        struct AsyncSolve {
            VkContext secondary;
            Semaphore ready, solved;
            Submission release, work;
            const Submission* join = nullptr;
            std::vector<VkBufferMemoryBarrier> buffers;

            AsyncSolve(const Resources& matrices, const Resources& state)
                : secondary(state.ctx.async_context()), ready(state.ctx.device()), solved(state.ctx.device()),
                  release(state.ctx), work(secondary) {
                // All solver allocations are exclusive. The two borrowed Flight
                // views and the underlying scene always stay on graphics.
                for (const auto* r : {&matrices, &state}) {
                    for (const auto& b : r->buffers) {
                        VkBufferMemoryBarrier edge{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                        edge.buffer = b.handle;
                        edge.size = VK_WHOLE_SIZE;
                        buffers.push_back(edge);
                    }
                }
            }

            void handoff(const Submission& from, const Submission& to) {
                for (auto& edge : buffers) {
                    edge.srcQueueFamilyIndex = from.ctx.queue_family();
                    edge.dstQueueFamilyIndex = to.ctx.queue_family();
                    edge.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    edge.dstAccessMask = 0;
                }
                vkCmdPipelineBarrier(from.cmd, compute | transfer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr,
                                     uint32_t(buffers.size()), buffers.data(), 0, nullptr);
                for (auto& edge : buffers) {
                    edge.srcAccessMask = 0;
                    edge.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                }
                vkCmdPipelineBarrier(to.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, compute | transfer, 0, 0, nullptr,
                                     uint32_t(buffers.size()), buffers.data(), 0, nullptr);
            }

            void begin() {
                // The previous graphics submission must have consumed solved
                // before another frame can reuse the same binary semaphore.
                if (join) {
                    join->wait();
                }
                release.begin();
                work.begin();
                handoff(release, work);
            }

            void launch(Submission& graphics) {
                handoff(work, graphics);
                release.submit(VK_NULL_HANDLE, ready.handle);
                work.submit(ready.handle, solved.handle);
                join = &graphics;
            }
        };

        struct LiveFlight {
            Resources owned;
            GpuScene scene;
            GpuFlightField field;
            ComputePipeline pipe;
            uint32_t cells, lights, tiles, tri_tiles, lamp_tiles;
            uint32_t calibrated = 0, stride;

            LiveFlight(const VkContext& ctx, const AssembledScene& a, const GpuScene& g, const GpuFlightField& f,
                       const FlightLightGroups& mapping, GpuBuffer incident, GpuBuffer scales, uint32_t count,
                       uint32_t units)
                : owned(ctx), field(f), cells(g.info.cell_count), lights(count) {
                if (!cells || g.host_cell_tri_offset.size() != cells + 1 ||
                    f.cell_ranges.size < cells * sizeof(GpuCellFieldRange) ||
                    a.numbering.unknown_count != int(incident.size / 16))
                    throw std::invalid_argument("incompatible Flight input tables");

                // The interface numbering survives a snapshot, even when in_global is absent.
                std::vector<uint32_t> reverse(a.faces.cell_K.size(), UINT32_MAX);
                for (uint32_t c = 0; c < a.face_cell_of.size(); ++c)
                    if (a.face_cell_of[c] >= 0)
                        reverse.at(a.face_cell_of[c]) = c;
                std::vector<std::vector<uint32_t>> entries(cells);
                for (size_t p = 0; p < a.faces.pieces.size(); ++p) {
                    const auto face = a.faces.pieces[p].cell;
                    const auto c = reverse.at(face);
                    const int first = a.faces.piece_entry_start.at(p);
                    const int end = first + a.faces.squares_of(face);
                    if (first < 0 || end > a.numbering.entry_count)
                        throw std::invalid_argument("invalid incident entry range");
                    for (int i = first; i < end; ++i)
                        entries.at(c).push_back(i);
                }
                std::vector<uint32_t> ids, ptr{0};
                std::vector<std::array<uint32_t, 2>> spans;
                std::vector<std::array<uint32_t, 4>> triangles;
                for (uint32_t c = 0; c < cells; ++c) {
                    uint32_t start = ids.size();
                    ids.insert(ids.end(), entries[c].begin(), entries[c].end());
                    for (uint32_t j = start; j < ids.size(); j += 1024)
                        spans.push_back({j, std::min(j + 1024, uint32_t(ids.size()))});
                    ptr.push_back(spans.size());
                    const uint32_t end = g.host_cell_tri_offset[c + 1];
                    if (end > g.info.triangle_count)
                        throw std::invalid_argument("invalid triangle range");
                    for (uint32_t j = g.host_cell_tri_offset[c]; j < end; j += width)
                        triangles.push_back({c, std::min(width, end - j), j, 0});
                }
                tiles = spans.size();
                tri_tiles = triangles.size();
                const auto& info = g.info;
                std::vector<uint32_t> assignments{mapping.environment};
                auto append = [&](const std::vector<uint32_t>& v, uint32_t size) {
                    if (v.empty())
                        assignments.insert(assignments.end(), size, 0);
                    else if (v.size() == size)
                        assignments.insert(assignments.end(), v.begin(), v.end());
                    else
                        throw std::invalid_argument("invalid direct lamp mapping");
                };
                append(mapping.materials, info.material_count);
                append(mapping.points, info.point_lamp_count);
                append(mapping.spots, info.spot_lamp_count);
                append(mapping.suns, info.directional_lamp_count);
                if (*std::max_element(assignments.begin(), assignments.end()) >= count)
                    throw std::invalid_argument("lamp group outside scale table");
                lamp_tiles = std::min(65535u, groups(std::max({1u, info.sky_width * info.sky_height,
                                                               info.material_count, info.point_lamp_count,
                                                               info.spot_lamp_count, info.directional_lamp_count})));

                // Borrow the read-only Flight bindings. Allocate only mutable lighting tables.
                scene.info = info;
                scene.scene_tlas = g.scene_tlas;
                scene.tri_meta = g.tri_meta;
                scene.textures = g.textures;
                scene.texels = g.texels;
                scene.srgb_lut = g.srgb_lut;
                scene.rough_tables = g.rough_tables;
                scene.area_lights = g.area_lights;
                scene.cell_tri_offset = g.cell_tri_offset;
                scene.info_buf = owned.alloc(g.info_buf.size);
                scene.materials = owned.alloc(g.materials.size);
                scene.point_lamps = owned.alloc(g.point_lamps.size);
                scene.spot_lamps = owned.alloc(g.spot_lamps.size);
                scene.directional_lamps = owned.alloc(g.directional_lamps.size);
                scene.sky_rgb = owned.alloc(g.sky_rgb.size);
                field.patches = owned.alloc(f.patches.size);
                field.tri_field_irradiance = owned.alloc(f.tri_field_irradiance.size);
                field.calibrated_patches = {};
                field.calibrated_count = 0;
                const uint64_t words = 3ull * field.total_patches + info.triangle_count;
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
                if (words * units * 16 > props.limits.maxStorageBufferRange)
                    throw std::invalid_argument("Flight correction table exceeds device buffer range");
                stride = uint32_t(words);
                pipe = owned.pipeline("hybrid_patch_update.comp.spv", 32,
                                      {incident,
                                       owned.upload(ids),
                                       owned.upload(spans),
                                       owned.upload(ptr),
                                       owned.alloc(16ull * tiles),
                                       owned.alloc(16ull * cells),
                                       owned.alloc(16ull * cells),
                                       f.cell_ranges,
                                       f.patches,
                                       f.tri_field_irradiance,
                                       owned.upload(triangles),
                                       field.patches,
                                       field.tri_field_irradiance,
                                       scales,
                                       owned.upload(assignments),
                                       g.info_buf,
                                       g.materials,
                                       g.point_lamps,
                                       g.spot_lamps,
                                       g.directional_lamps,
                                       g.sky_rgb,
                                       scene.info_buf,
                                       scene.materials,
                                       scene.point_lamps,
                                       scene.spot_lamps,
                                       scene.directional_lamps,
                                       scene.sky_rgb,
                                       owned.alloc(words * units * 16),
                                       f.patches,
                                       f.tri_field_irradiance});
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd, compute | transfer, compute | transfer);
                    update(cmd, true, true);
                    barrier(cmd, compute | transfer, compute | transfer);
                });
            }

            void bind_unit(const GpuFlightField& unit) const {
                if (unit.total_patches != field.total_patches ||
                    unit.tri_field_irradiance.size != field.tri_field_irradiance.size)
                    throw std::invalid_argument("different patch layout in Flight calibration");
                uint32_t binding = 28;
                for (auto b : {unit.patches, unit.tri_field_irradiance}) {
                    const VkDescriptorBufferInfo info{b.handle, 0, b.size};
                    const VkWriteDescriptorSet write{
                        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pipe.desc_set, binding++, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &info,         nullptr};
                    vkUpdateDescriptorSets(owned.ctx.device(), 1, &write, 0, nullptr);
                }
            }

            void calibrate(const GpuFlightField& unit) {
                bind_unit(unit);
                owned.ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd, compute | transfer, compute | transfer);
                    update(cmd, false, false, true);
                    barrier(cmd, compute | transfer, compute | transfer);
                });
                ++calibrated;
            }

            void update(VkCommandBuffer cmd, bool changed, bool capture = false, bool calibrating = false) const {
                auto run = [&](uint32_t mode, uint32_t size) {
                    const std::array<uint32_t, 8> pc{
                        mode, cells, lights, capture, calibrated, stride, field.total_patches, calibrated};
                    // The caller publishes the last write to compute and readback.
                    dispatch(cmd, pipe, pc, size, mode < 2 || (mode == 2 && changed));
                };
                run(0, tiles);
                run(1, cells);
                run(calibrating ? 4 : 2, cells + tri_tiles);
                if (changed)
                    run(3, lamp_tiles);
            }
        };

        struct VectorPush {
            Float4 gain;
            uint32_t n;
            enum Mode : uint32_t { Source, Restart, Warm, Predict, RhsOnly } mode;
            uint32_t groups;
        };

        std::vector<Float4> gains(const DynamicLightScale& s, uint32_t count) {
            if (s.groups.size() != count)
                throw std::invalid_argument("wrong light group count");
            std::vector<Float4> out;
            for (const auto& v : s.groups) {
                for (int i = 0; i < 3; ++i)
                    if (!std::isfinite(v[i]) || v[i] < 0)
                        throw std::invalid_argument("invalid light scale");
                out.push_back({v.x, v.y, v.z, 0});
            }
            return out;
        }

        // Each colour channel is independent. When the relative gains differ,
        // leave that channel unchanged as the warm start for the new RHS.
        Float4 common_gain(const std::vector<Float4>& from, const std::vector<Float4>& to) {
            Float4 result{1, 1, 1, 1};
            for (int c = 0; c < 3; ++c) {
                float gain = 1;
                for (size_t i = 0; i < from.size(); ++i) {
                    if (from[i][c] > 0) {
                        gain = to[i][c] / from[i][c];
                        break;
                    }
                }
                bool common = std::isfinite(gain);
                for (size_t i = 0; i < from.size(); ++i)
                    common &= from[i][c] * gain == to[i][c];
                if (common)
                    result[c] = gain;
            }
            return result;
        }
    }  // namespace

    struct AmortizedSolverGpu::Impl {
        Resources owned;
        uint32_t n, group_count;
        GpuBuffer u[2], x, b, laid, scales, published, incident;
        GpuBuffer response_x, response_b;
        bool cached = false;
        ComputePipeline vector[2];
        Apply f[2], g[2], h[2], rhs_f, rhs_g;
        std::vector<Float4> previous;
        uint32_t parity = 0, slot = 0;
        const Resources& matrices;
        std::unique_ptr<LiveFlight> flight;
        std::unique_ptr<AsyncSolve> async;
        std::array<Submission, 3> frames;

        const LiveFlight& view() const {
            if (!flight)
                throw std::logic_error("Flight is not attached");
            return *flight;
        }

        Impl(const GpuU8OperatorAssets::Impl& a, uint32_t count, const std::vector<DynamicSource>& sources,
             uint32_t bake)
            : owned(a.owned.ctx), n(a.n), group_count(count),
              matrices(a.owned), frames{Submission(owned.ctx), Submission(owned.ctx), Submission(owned.ctx)} {
            if (!count || count > 4096 || sources.size() > UINT32_MAX)
                throw std::invalid_argument("invalid dynamic source dimensions");
            std::vector<uint32_t> ptr(n + 1);
            for (const auto& s : sources) {
                if (s.unknown >= n || s.group >= count)
                    throw std::invalid_argument("invalid source index");
                ++ptr[s.unknown + 1];
            }
            std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
            auto cursor = ptr;
            std::vector<Float4> terms(sources.size());
            for (const auto& s : sources)
                terms[cursor[s.unknown]++] = {s.value.x, s.value.y, s.value.z, float(s.group)};
            const auto offsets = owned.upload(ptr), deposits = owned.upload(terms);
            for (auto* v : {&u[0], &u[1], &x, &b, &laid, &published, &incident})
                *v = owned.alloc(16ull * n);
            scales = owned.alloc(16ull * count);
            if (bake) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(owned.ctx.physical_device(), &props);
                if (x.size * count > props.limits.maxStorageBufferRange)
                    throw std::invalid_argument("light responses exceed device buffer range");
                response_x = owned.alloc(x.size * count);
                response_b = owned.alloc(b.size * count);
            }
            for (uint32_t i : {0u, 1u}) {
                vector[i] = owned.pipeline("hybrid_vector.comp.spv", sizeof(VectorPush),
                                           {u[i], u[1 - i], x, b, laid, a.mask, offsets, deposits, scales,
                                            bake ? response_x : offsets, bake ? response_b : offsets});
                f[i].bind(owned, a.f, x, u[1 - i]);
                g[i].bind(owned, a.g, x, u[1 - i]);
                const Apply::Transport tail{n, a.mask, b, u[1 - i], laid, published, incident};
                h[i].bind(owned, a.h, u[i], x, &tail);
            }
            rhs_f.bind(owned, a.f, laid, b);
            rhs_g.bind(owned, a.g, laid, b);
            if (bake) {
                DynamicLightScale unit{std::vector<Colour>(group_count)};
                for (uint32_t g = 0; g < group_count; ++g) {
                    unit.groups[g] = {1, 1, 1};
                    step(bake, unit, true);
                    unit.groups[g] = {};
                    owned.ctx.immediate_submit([&](VkCommandBuffer cmd) {
                        barrier(cmd, compute | transfer, compute | transfer);
                        const VkBufferCopy copy{0, x.size * g, x.size};
                        vkCmdCopyBuffer(cmd, x.handle, response_x.handle, 1, &copy);
                        vkCmdCopyBuffer(cmd, b.handle, response_b.handle, 1, &copy);
                        barrier(cmd, compute | transfer, compute | transfer);
                    });
                }
                cached = true;
                previous.clear();
            }
        }

        void step(uint32_t rounds, const DynamicLightScale& lights, bool restart,
                  const std::function<void()>& graphics = {}) {
            if (!rounds)
                throw std::invalid_argument("at least one hybrid round required");
            auto values = gains(lights, group_count);
            const bool changed = values != previous;
            restart |= previous.empty();
            auto& frame = frames[slot];
            frame.begin();
            const auto& ctx = owned.ctx;
            const bool overlap = graphics && ctx.async_queue() && ctx.async_queue_family() != ctx.queue_family();
            if (overlap) {
                if (!async) {
                    async = std::make_unique<AsyncSolve>(matrices, owned);
                }
                async->begin();
            } else {
                barrier(frame.cmd, compute | transfer, changed ? compute | transfer : compute);
            }
            const auto cmd = overlap ? async->work.cmd : frame.cmd;
            frame.timer.reset(cmd);
            const auto solve = frame.timer.begin(cmd, "solve_step", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            uint32_t p = parity;
            Float4 gain{1, 1, 1, 1};
            auto run = [&](VectorPush::Mode mode) {
                dispatch(cmd, vector[p], VectorPush{gain, n, mode, group_count}, groups(n));
            };
            if (changed) {
                vkCmdUpdateBuffer(cmd, scales.handle, 0, scales.size, values.data());
                barrier(cmd, transfer, compute);
                if (cached)
                    run(lights.predict && !restart ? VectorPush::Predict : VectorPush::RhsOnly);
                else {
                    run(VectorPush::Source);
                    rhs_f.run(cmd);
                    rhs_g.run(cmd);
                }
            }
            if (restart) {
                run(VectorPush::Restart);
                h[p].run(cmd);
            } else if (changed && !cached) {
                if (lights.predict)
                    gain = common_gain(previous, values);
                run(VectorPush::Warm);
            }
            // Entry invariant: x = u + H u and the other iterate is prefilled with b.
            // Finish the last H here too so publication and the next frame use the same x.
            for (uint32_t i = 0; i < rounds; ++i) {
                f[p].run(cmd);
                g[p].run(cmd);
                p = 1 - p;
                const bool last = i == rounds - 1;
                // The outgoing release publishes the final solve on the async path.
                h[p].run(cmd, last, !last || !overlap);
            }
            frame.timer.end(cmd, solve);
            std::exception_ptr failure;
            if (overlap) {
                async->launch(frame);
                try {
                    graphics();
                } catch (...) {
                    // Reacquire all exclusive buffers even on a failed room draw.
                    failure = std::current_exception();
                }
            }
            if (flight) {
                const auto update = frame.timer.begin(frame.cmd, "patch_update", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                flight->update(frame.cmd, changed);
                frame.timer.end(frame.cmd, update);
            }
            barrier(frame.cmd, compute, compute | transfer);
            frame.submit(overlap ? async->solved.handle : VK_NULL_HANDLE);
            parity = p;
            previous = std::move(values);
            slot = (slot + 1) % frames.size();
            if (failure) {
                std::rethrow_exception(failure);
            }
            if (graphics && !overlap) {
                graphics();
            }
        }
    };

    AmortizedSolverGpu::AmortizedSolverGpu(const GpuU8OperatorAssets& a, uint32_t count,
                                           const std::vector<DynamicSource>& sources, uint32_t response_rounds)
        : impl_(std::make_unique<Impl>(*a.impl_, count, sources, response_rounds)) {
    }
    AmortizedSolverGpu::~AmortizedSolverGpu() = default;
    uint64_t AmortizedSolverGpu::response_bytes() const {
        return impl_->response_x.size + impl_->response_b.size;
    }
    const GpuBuffer& AmortizedSolverGpu::u() const {
        return impl_->published;
    }
    const GpuBuffer& AmortizedSolverGpu::in_field() const {
        return impl_->incident;
    }
    void AmortizedSolverGpu::step_frame(uint32_t rounds, const DynamicLightScale& s, bool restart) {
        impl_->step(rounds, s, restart);
    }
    void AmortizedSolverGpu::step_with_graphics(uint32_t rounds, const DynamicLightScale& lights,
                                                const std::function<void()>& graphics) {
        impl_->step(rounds, lights, false, graphics);
    }
    void AmortizedSolverGpu::attach_flight(const AssembledScene& a, const GpuScene& scene, const GpuFlightField& field,
                                           const FlightLightGroups& mapping,
                                           const std::vector<const GpuFlightField*>& units) {
        if (impl_->flight || impl_->previous.empty() ||
            !std::all_of(impl_->previous.begin(), impl_->previous.end(), [](Float4 v) {
                return v == Float4{1, 1, 1, 0};
            }))
            throw std::logic_error("attach Flight once after a unit-gain solve");
        if (!units.empty() && (!impl_->cached || units.size() + 1 != impl_->group_count ||
                               std::find(units.begin(), units.end(), nullptr) != units.end()))
            throw std::invalid_argument("calibration needs cached responses and all but the last group");
        auto flight = std::make_unique<LiveFlight>(impl_->owned.ctx, a, scene, field, mapping, impl_->incident,
                                                   impl_->scales, impl_->group_count, units.size());
        if (!units.empty()) {
            const Colour white{1, 1, 1};
            DynamicLightScale unit{std::vector<Colour>(impl_->group_count)};
            for (uint32_t i = 0; i < units.size(); ++i) {
                unit.groups[i] = white;
                impl_->step(1, unit, false);
                flight->calibrate(*units[i]);
                unit.groups[i] = {};
            }
            flight->bind_unit(field);
            impl_->step(1, DynamicLightScale{std::vector<Colour>(impl_->group_count, white)}, false);
        }
        impl_->flight = std::move(flight);
    }
    const GpuScene& AmortizedSolverGpu::flight_scene() const {
        return impl_->view().scene;
    }
    const GpuFlightField& AmortizedSolverGpu::flight_field() const {
        return impl_->view().field;
    }
    uint64_t AmortizedSolverGpu::flight_extra_bytes() const {
        return impl_->view().owned.bytes();
    }

    FrameGpuTimes AmortizedSolverGpu::last_timing() const {
        if (impl_->previous.empty())
            throw std::logic_error("no hybrid submission");
        const auto& frames = impl_->frames;
        const auto& frame = frames[(impl_->slot + frames.size() - 1) % frames.size()];
        frame.wait();
        auto times = frame.timer.resolve();
        return {times.at(0).milliseconds, times.size() > 1 ? times[1].milliseconds : 0};
    }
}  // namespace bolt::vk
