#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/vulkan/operators_gpu.hpp"

namespace bolt::vk {

    namespace {

        using Clock = std::chrono::steady_clock;

        double ms_since(Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        struct alignas(16) Vec4f {
            float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
        };
        static_assert(sizeof(Vec4f) == 16, "Vec4f must match GLSL vec4");

        struct ReduceSlot {
            float change[4];
            float total[4];
        };
        static_assert(sizeof(ReduceSlot) == 32, "ReduceSlot must be two vec4s (32 bytes)");

        struct CsrPush {
            uint32_t g1_end;
            uint32_t g8_end;
            uint32_t b1_offset;
            uint32_t b8_offset;
            uint32_t b32_offset;
            uint32_t b1_count;
            uint32_t b8_count;
            uint32_t b32_count;
            uint32_t flags;
            uint32_t pad0;
        };
        static_assert(sizeof(CsrPush) == 40, "CsrPush must be 40 bytes");

        struct TransportPush {
            uint32_t mode;
            uint32_t n;
            uint32_t entry_count;
            uint32_t has_relation;
            uint32_t g1_end;
            uint32_t g8_end;
            uint32_t b1_offset;
            uint32_t b8_offset;
            uint32_t b32_offset;
            uint32_t b1_count;
            uint32_t b8_count;
            uint32_t b32_count;
            uint32_t h_fp16;
            uint32_t pad0;
            uint32_t pad1;
            uint32_t pad2;
        };
        static_assert(sizeof(TransportPush) == 64, "TransportPush must be 64 bytes");

        constexpr uint32_t kCellLocalSize = 128u;
        constexpr uint32_t kSpmvLocalSize = 256u;
        constexpr uint32_t kMaxBatchRounds = 128u;
        constexpr std::size_t kTrackedBufferCount = 26u;
        constexpr std::size_t kMaxDescriptorWrites = 128u;

        uint32_t bucket1_groups(uint32_t count, uint32_t local_size) {
            return (count + local_size - 1u) / local_size;
        }

        uint32_t bucket8_groups(uint32_t count, uint32_t local_size) {
            return (count + (local_size / 8u) - 1u) / (local_size / 8u);
        }

        uint32_t bucket32_rows_per_wg(uint32_t sg_size, uint32_t local_size) {
            return std::max(1u, local_size / std::max(1u, std::min(sg_size, local_size)));
        }

        uint32_t bucket32_groups(uint32_t count, uint32_t sg_size, uint32_t local_size) {
            const uint32_t rpw = bucket32_rows_per_wg(sg_size, local_size);
            return (count + rpw - 1u) / rpw;
        }

        CsrPush make_csr_push(const RowBuckets& rb, uint32_t flags, uint32_t local_size) {
            const uint32_t g1 = bucket1_groups(rb.b1_count, local_size);
            const uint32_t g8 = bucket8_groups(rb.b8_count, local_size);
            return CsrPush{g1, g1 + g8, rb.b1_offset, rb.b8_offset, rb.b32_offset,
                           rb.b1_count, rb.b8_count, rb.b32_count, flags, 0u};
        }

        TransportPush make_transport_push(uint32_t mode, uint32_t n, uint32_t entry_count, uint32_t has_rel,
                                          const RowBuckets& hb, uint32_t h_fp16) {
            const uint32_t g1 = bucket1_groups(hb.b1_count, kSpmvLocalSize);
            const uint32_t g8 = bucket8_groups(hb.b8_count, kSpmvLocalSize);
            return TransportPush{mode, n, entry_count, has_rel, g1, g1 + g8, hb.b1_offset, hb.b8_offset,
                                 hb.b32_offset, hb.b1_count, hb.b8_count, hb.b32_count, h_fp16, 0u, 0u, 0u};
        }

        std::vector<Colour> unpack_colours(const GpuBuffer& buf, uint32_t n, const VkContext& ctx) {
            std::vector<Vec4f> tmp(n);
            ctx.download_buffer(buf, tmp.data(), static_cast<VkDeviceSize>(n) * sizeof(Vec4f), 0);
            std::vector<Colour> out(n);
            for (uint32_t i = 0; i < n; ++i) {
                out[i] = Colour{static_cast<Real>(tmp[i].x), static_cast<Real>(tmp[i].y), static_cast<Real>(tmp[i].z)};
            }
            return out;
        }

        std::vector<VkDescriptorSetLayoutBinding> ssbo_bindings(uint32_t count) {
            std::vector<VkDescriptorSetLayoutBinding> b(count);
            for (uint32_t i = 0; i < count; ++i) {
                b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            }
            return b;
        }

        const GpuBuffer& valid_or(const GpuBuffer& a, const GpuBuffer& b) {
            return a.handle != VK_NULL_HANDLE ? a : b;
        }

        VkDescriptorPool create_pool_and_sets(const VkContext& ctx, const ComputePipeline& pipe,
                                              uint32_t binding_count, uint32_t set_count,
                                              std::vector<VkDescriptorSet>& out_sets) {
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, binding_count * set_count};
            VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pci.maxSets = set_count;
            pci.poolSizeCount = 1;
            pci.pPoolSizes = &ps;
            VkDescriptorPool pool = VK_NULL_HANDLE;
            BOLT_VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pci, nullptr, &pool));

            std::vector<VkDescriptorSetLayout> layouts(set_count, pipe.set_layout);
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pool;
            ai.descriptorSetCount = set_count;
            ai.pSetLayouts = layouts.data();
            out_sets.assign(set_count, VK_NULL_HANDLE);
            const VkResult res = vkAllocateDescriptorSets(ctx.device(), &ai, out_sets.data());
            if (res != VK_SUCCESS) {
                vkDestroyDescriptorPool(ctx.device(), pool, nullptr);
                check_vk(res, "vkAllocateDescriptorSets", __FILE__, __LINE__);
            }
            return pool;
        }

        void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                            VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        void barrier_compute(VkCommandBuffer cmd) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }

        void barrier_compute_to_transfer(VkCommandBuffer cmd) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        }

        void barrier_all(VkCommandBuffer cmd) {
            const VkAccessFlags acc = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, acc, acc);
        }

        void barrier_host_write_to_transfer(VkCommandBuffer cmd) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_WRITE_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT);
        }

        void barrier_host_read(VkCommandBuffer cmd) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        }

        void barrier_host_read_to_transfer_write(VkCommandBuffer cmd) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_READ_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT);
        }

        struct CmdRunner {
            VkDevice device = VK_NULL_HANDLE;
            VkQueue queue = VK_NULL_HANDLE;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;

            explicit CmdRunner(const VkContext& ctx)
                : device(ctx.device()), queue(ctx.queue()), pool(ctx.command_pool()) {
                VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                ai.commandPool = pool;
                ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                BOLT_VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
                VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                try {
                    BOLT_VK_CHECK(vkCreateFence(device, &fi, nullptr, &fence));
                } catch (...) {
                    vkFreeCommandBuffers(device, pool, 1, &cmd);
                    cmd = VK_NULL_HANDLE;
                    throw;
                }
            }
            ~CmdRunner() {
                if (fence != VK_NULL_HANDLE) {
                    vkDestroyFence(device, fence, nullptr);
                }
                if (cmd != VK_NULL_HANDLE) {
                    vkFreeCommandBuffers(device, pool, 1, &cmd);
                }
            }
            CmdRunner(const CmdRunner&) = delete;
            CmdRunner& operator=(const CmdRunner&) = delete;

            template <typename RecordFn>
            void run(RecordFn&& record) {
                BOLT_VK_CHECK(vkResetCommandBuffer(cmd, 0));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                BOLT_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                record(cmd);
                BOLT_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                BOLT_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
                BOLT_VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
                BOLT_VK_CHECK(vkResetFences(device, 1, &fence));
            }
        };

        void bind_and_dispatch(VkCommandBuffer cmd, const ComputePipeline& pipe, VkDescriptorSet set,
                               const void* push_data, uint32_t push_size, uint32_t groups_x, uint32_t groups_y = 1) {
            if (groups_x == 0u) {
                return;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
            if (push_size > 0u) {
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
            }
            vkCmdDispatch(cmd, groups_x, groups_y, 1);
        }

        void dispatch_csr_pass(VkCommandBuffer cmd, const ComputePipeline& pipe, VkDescriptorSet set,
                               const RowBuckets& rb, uint32_t flags, uint32_t sg_size, uint32_t local_size) {
            const uint32_t g1 = bucket1_groups(rb.b1_count, local_size);
            const uint32_t g8 = bucket8_groups(rb.b8_count, local_size);
            const uint32_t g32 = bucket32_groups(rb.b32_count, sg_size, local_size);
            const CsrPush cp = make_csr_push(rb, flags, local_size);
            // Only the compact decoder flattens a two-dimensional dispatch.
            const uint32_t groups = g1 + g8 + g32;
            const uint32_t height = (flags & 4u) ? std::max(1u, (groups + 65534u) / 65535u) : 1u;
            bind_and_dispatch(cmd, pipe, set, &cp, sizeof(CsrPush), (groups + height - 1) / height, height);
        }

    }  // namespace

    struct SolverGpu::Impl {
        const VkContext* ctx_ptr = nullptr;
        ComputePipeline pipe_t{}, pipe_c{}, pipe_u8{}, pipe_g{}, pipe_r{};
        CmdRunner runner;
        TimestampProfiler profiler;

        VkDescriptorPool pool_t = VK_NULL_HANDLE, pool_c = VK_NULL_HANDLE, pool_g = VK_NULL_HANDLE,
                         pool_r = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_t, sets_c, sets_g, sets_r;

        // Solver-owned persistent working buffers (never returned in result.buffers).
        GpuSolveBuffers work{};
        GpuBuffer next_u{}, x_buf{}, partials_dev{}, partials_host{};
        uint32_t alloc_n = 0;
        uint32_t alloc_wg_count = 0;

        // Persistent mask / compact bucket device buffers and host-coherent staging (grow-only capacity).
        GpuBuffer active_mask_dev{}, active_bucket_info_dev{};
        GpuBuffer stage_b{}, stage_laid_in{}, stage_mask{}, stage_active_buckets{};
        VkDeviceSize alloc_mask_bytes = 0;
        VkDeviceSize alloc_active_bucket_bytes = 0;

        VkBuffer bound_handles[kTrackedBufferCount] = {};
        bool descriptors_valid = false;

        explicit Impl(const VkContext& ctx) : ctx_ptr(&ctx), runner(ctx), profiler(ctx.create_profiler(1024)) {
            try {
                const auto b_transport = ssbo_bindings(11);
                const auto b_cell = ssbo_bindings(9);
                const auto b_rel = ssbo_bindings(7);
                const auto b_red = ssbo_bindings(5);

                pipe_t = ctx.create_compute_pipeline(VkContext::shader_path("solve_transport.comp.spv"), b_transport,
                                                     sizeof(TransportPush));
                pipe_c = ctx.create_compute_pipeline(VkContext::shader_path("solve_cell_apply.comp.spv"), b_cell,
                                                     sizeof(CsrPush));
                pipe_g = ctx.create_compute_pipeline(VkContext::shader_path("solve_relation.comp.spv"), b_rel,
                                                     sizeof(CsrPush));
                pipe_r = ctx.create_compute_pipeline(VkContext::shader_path("solve_reduce.comp.spv"), b_red,
                                                     2u * sizeof(uint32_t));

                pool_t = create_pool_and_sets(ctx, pipe_t, 11u, 2u, sets_t);
                pool_c = create_pool_and_sets(ctx, pipe_c, 9u, 6u, sets_c);
                pool_g = create_pool_and_sets(ctx, pipe_g, 7u, 3u, sets_g);
                pool_r = create_pool_and_sets(ctx, pipe_r, 5u, 2u, sets_r);

                const uint64_t zero[2] = {0u, 0u};
                active_mask_dev = ctx.create_device_buffer_from_data(zero, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                active_bucket_info_dev =
                    ctx.create_device_buffer_from_data(zero, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                alloc_mask_bytes = 16u;
                alloc_active_bucket_bytes = 16u;
                const VkMemoryPropertyFlags host_props =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                stage_mask = ctx.create_buffer(16u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
                stage_active_buckets = ctx.create_buffer(16u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
            } catch (...) {
                cleanup();
                throw;
            }
        }

        ~Impl() { cleanup(); }

        void cleanup() {
            const VkContext& ctx = *ctx_ptr;
            if (ctx.device() != VK_NULL_HANDLE) {
                vkDeviceWaitIdle(ctx.device());
            }
            auto destroy_pool = [&](VkDescriptorPool& p) {
                if (p != VK_NULL_HANDLE) {
                    vkDestroyDescriptorPool(ctx.device(), p, nullptr);
                    p = VK_NULL_HANDLE;
                }
            };
            destroy_pool(pool_t);
            destroy_pool(pool_c);
            destroy_pool(pool_g);
            destroy_pool(pool_r);
            sets_t.clear();
            sets_c.clear();
            sets_g.clear();
            sets_r.clear();

            destroy_solve_buffers(ctx, work);
            ctx.destroy_buffer(next_u);
            ctx.destroy_buffer(x_buf);
            ctx.destroy_buffer(partials_dev);
            ctx.destroy_buffer(partials_host);
            ctx.destroy_buffer(active_mask_dev);
            ctx.destroy_buffer(active_bucket_info_dev);
            ctx.destroy_buffer(stage_b);
            ctx.destroy_buffer(stage_laid_in);
            ctx.destroy_buffer(stage_mask);
            ctx.destroy_buffer(stage_active_buckets);
            alloc_n = 0;
            alloc_wg_count = 0;
            alloc_mask_bytes = 0;
            alloc_active_bucket_bytes = 0;
            descriptors_valid = false;

            ctx.destroy_compute_pipeline(pipe_t);
            ctx.destroy_compute_pipeline(pipe_c);
            ctx.destroy_compute_pipeline(pipe_u8);
            ctx.destroy_compute_pipeline(pipe_g);
            ctx.destroy_compute_pipeline(pipe_r);
            profiler = TimestampProfiler();
        }

        void ensure_capacity(uint32_t n, uint32_t wg_count) {
            if (n == alloc_n && wg_count == alloc_wg_count && work.b.handle != VK_NULL_HANDLE) {
                return;
            }
            const VkContext& ctx = *ctx_ptr;
            // Previous solve waited on its fence before returning, so old working buffers are idle.
            destroy_solve_buffers(ctx, work);
            ctx.destroy_buffer(next_u);
            ctx.destroy_buffer(x_buf);
            ctx.destroy_buffer(partials_dev);
            ctx.destroy_buffer(partials_host);
            ctx.destroy_buffer(stage_b);
            ctx.destroy_buffer(stage_laid_in);
            alloc_n = 0;
            alloc_wg_count = 0;
            descriptors_valid = false;

            const VkDeviceSize vec_bytes = static_cast<VkDeviceSize>(n) * sizeof(Vec4f);
            const VkBufferUsageFlags vec_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            const VkDeviceSize partial_bytes = static_cast<VkDeviceSize>(kMaxBatchRounds) * wg_count * sizeof(ReduceSlot);
            try {
                work.unknown_count = n;
                work.u = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                work.xu = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                work.in_field = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                work.b = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                work.laid_in = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                next_u = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                x_buf = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                partials_dev = ctx.create_buffer(partial_bytes,
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                partials_host = ctx.create_buffer(partial_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                const VkMemoryPropertyFlags host_props =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                stage_b = ctx.create_buffer(vec_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
                stage_laid_in = ctx.create_buffer(vec_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
            } catch (...) {
                destroy_solve_buffers(ctx, work);
                ctx.destroy_buffer(next_u);
                ctx.destroy_buffer(x_buf);
                ctx.destroy_buffer(partials_dev);
                ctx.destroy_buffer(partials_host);
                ctx.destroy_buffer(stage_b);
                ctx.destroy_buffer(stage_laid_in);
                throw;
            }
            alloc_n = n;
            alloc_wg_count = wg_count;
        }

        void ensure_mask_capacity(VkDeviceSize bytes) {
            if (bytes <= alloc_mask_bytes && active_mask_dev.handle != VK_NULL_HANDLE) {
                return;
            }
            const VkContext& ctx = *ctx_ptr;
            ctx.destroy_buffer(active_mask_dev);
            ctx.destroy_buffer(stage_mask);
            alloc_mask_bytes = 0u;
            descriptors_valid = false;
            const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(16u, bytes);
            try {
                active_mask_dev = ctx.create_buffer(
                    alloc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                stage_mask = ctx.create_buffer(alloc_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            } catch (...) {
                ctx.destroy_buffer(active_mask_dev);
                ctx.destroy_buffer(stage_mask);
                throw;
            }
            alloc_mask_bytes = alloc_bytes;
            descriptors_valid = false;
        }

        void ensure_active_bucket_capacity(VkDeviceSize bytes) {
            if (bytes <= alloc_active_bucket_bytes && active_bucket_info_dev.handle != VK_NULL_HANDLE) {
                return;
            }
            const VkContext& ctx = *ctx_ptr;
            ctx.destroy_buffer(active_bucket_info_dev);
            ctx.destroy_buffer(stage_active_buckets);
            alloc_active_bucket_bytes = 0u;
            descriptors_valid = false;
            const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(16u, bytes);
            try {
                active_bucket_info_dev = ctx.create_buffer(
                    alloc_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                stage_active_buckets = ctx.create_buffer(
                    alloc_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            } catch (...) {
                ctx.destroy_buffer(active_bucket_info_dev);
                ctx.destroy_buffer(stage_active_buckets);
                throw;
            }
            alloc_active_bucket_bytes = alloc_bytes;
            descriptors_valid = false;
        }

        void collect_handles(const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             VkBuffer out[kTrackedBufferCount]) const {
            std::size_t i = 0;
            auto add = [&](const GpuBuffer& b) { out[i++] = b.handle; };
            add(work.u);
            add(work.xu);
            add(work.in_field);
            add(work.b);
            add(work.laid_in);
            add(next_u);
            add(x_buf);
            add(partials_dev);
            add(active_mask_dev);
            add(active_bucket_info_dev);
            add(assets.row_target);
            add(assets.row_ptr);
            add(assets.col_idx);
            add(valid_or(assets.val_rgb, assets.val_rgb_f16));
            add(valid_or(assets.val_rgb_f16, assets.val_rgb));
            add(assets.bucket_info);
            add(links.h_row_ptr);
            add(links.h_col_idx);
            add(links.h_vals);
            add(links.is_in_entry);
            add(links.h_bucket_info);
            add(links.g_row_ptr);
            add(links.g_col_idx);
            add(valid_or(links.g_val_rgb, links.g_val_rgb_f16));
            add(valid_or(links.g_val_rgb_f16, links.g_val_rgb));
            add(links.g_bucket_info);
            if (i != kTrackedBufferCount) {
                throw std::logic_error("SolverGpu: tracked descriptor handle count mismatch");
            }
        }

        void update_descriptors(const GpuCellAssetTable& assets, const GpuTransportLinks& links) {
            VkBuffer now[kTrackedBufferCount] = {};
            collect_handles(assets, links, now);
            if (descriptors_valid &&
                std::memcmp(now, bound_handles, sizeof(VkBuffer) * kTrackedBufferCount) == 0) {
                return;
            }
            const VkContext& ctx = *ctx_ptr;
            const VkBuffer fallback = work.u.handle;
            auto handle_of = [&](const GpuBuffer& b) { return b.handle != VK_NULL_HANDLE ? b.handle : fallback; };

            VkDescriptorBufferInfo infos[kMaxDescriptorWrites]{};
            VkWriteDescriptorSet writes[kMaxDescriptorWrites]{};
            std::size_t w = 0;
            auto put = [&](VkDescriptorSet set, uint32_t binding, const GpuBuffer& b) {
                if (w >= kMaxDescriptorWrites) {
                    throw std::logic_error("SolverGpu: descriptor write overflow");
                }
                infos[w] = VkDescriptorBufferInfo{handle_of(b), 0u, VK_WHOLE_SIZE};
                writes[w].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[w].dstSet = set;
                writes[w].dstBinding = binding;
                writes[w].descriptorCount = 1u;
                writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[w].pBufferInfo = &infos[w];
                ++w;
            };

            for (uint32_t s = 0; s < 2u; ++s) {
                put(sets_t[s], 0u, s == 0u ? work.u : next_u);
                put(sets_t[s], 1u, x_buf);
                put(sets_t[s], 2u, work.xu);
                put(sets_t[s], 3u, work.in_field);
                put(sets_t[s], 4u, work.laid_in);
                put(sets_t[s], 5u, links.h_row_ptr);
                put(sets_t[s], 6u, links.h_col_idx);
                put(sets_t[s], 7u, links.h_vals);
                put(sets_t[s], 8u, links.is_in_entry);
                put(sets_t[s], 9u, links.h_bucket_info);
                put(sets_t[s], 10u, links.h_vals);
            }

            for (uint32_t s = 0; s < 6u; ++s) {
                const bool is_init = (s == 2u || s == 5u);
                const bool is_compact = (s >= 3u);
                const bool parity1 = (s == 1u || s == 4u);
                put(sets_c[s], 0u, parity1 ? work.u : next_u);
                put(sets_c[s], 1u, is_init ? work.laid_in : x_buf);
                put(sets_c[s], 2u, assets.row_target);
                put(sets_c[s], 3u, assets.row_ptr);
                put(sets_c[s], 4u, assets.col_idx);
                put(sets_c[s], 5u, valid_or(assets.val_rgb, assets.val_rgb_f16));
                put(sets_c[s], 6u, valid_or(assets.val_rgb_f16, assets.val_rgb));
                put(sets_c[s], 7u, is_compact ? active_bucket_info_dev : assets.bucket_info);
                put(sets_c[s], 8u, active_mask_dev);
            }

            for (uint32_t s = 0; s < 3u; ++s) {
                put(sets_g[s], 0u, s == 1u ? work.u : next_u);
                put(sets_g[s], 1u, s == 2u ? work.laid_in : x_buf);
                put(sets_g[s], 2u, links.g_row_ptr);
                put(sets_g[s], 3u, links.g_col_idx);
                put(sets_g[s], 4u, valid_or(links.g_val_rgb, links.g_val_rgb_f16));
                put(sets_g[s], 5u, valid_or(links.g_val_rgb_f16, links.g_val_rgb));
                put(sets_g[s], 6u, links.g_bucket_info);
            }

            for (uint32_t s = 0; s < 2u; ++s) {
                put(sets_r[s], 0u, s == 0u ? next_u : work.u);
                put(sets_r[s], 1u, s == 0u ? work.u : next_u);
                put(sets_r[s], 2u, partials_dev);
                put(sets_r[s], 3u, x_buf);
                put(sets_r[s], 4u, work.b);
            }

            vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(w), writes, 0u, nullptr);
            std::memcpy(bound_handles, now, sizeof(VkBuffer) * kTrackedBufferCount);
            descriptors_valid = true;
        }

        GpuSolveResult solve(const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in_given,
                             const GpuSolveOptions& options) {
            const VkContext& ctx = *ctx_ptr;
            const auto call_t0 = Clock::now();
            const uint32_t n = assets.unknown_count;
            if (n == 0u || links.unknown_count != n || links.entry_count != assets.entry_count) {
                throw std::invalid_argument("SolverGpu::solve: assets and links unknown/entry counts disagree or are zero");
            }
            if (S.size() != static_cast<std::size_t>(n)) {
                throw std::invalid_argument("SolverGpu::solve: S must have unknown_count places");
            }
            if (!laid_in_given.empty() && laid_in_given.size() != static_cast<std::size_t>(n)) {
                throw std::invalid_argument("SolverGpu::solve: laid_in must be empty or have unknown_count places");
            }
            if (!options.active_cell_mask.empty() &&
                options.active_cell_mask.size() != static_cast<std::size_t>(assets.cell_count)) {
                throw std::invalid_argument("SolverGpu::solve: active_cell_mask size must equal cell_count or be empty");
            }
            if (options.max_rounds < 1) {
                throw std::invalid_argument("SolverGpu::solve: max_rounds must be at least 1");
            }

            const VkDeviceSize vec_bytes = static_cast<VkDeviceSize>(n) * sizeof(Vec4f);
            const uint32_t n_groups = (n + kSpmvLocalSize - 1u) / kSpmvLocalSize;
            const uint32_t wg_count = std::max(1u, std::min((n + 255u) / 256u, 128u));
            const uint32_t sg_size = ctx.features().subgroup_size > 0u ? ctx.features().subgroup_size : 32u;
            // Compact rows store both columns and weights in one stream. The two
            // ordinary weight buffers are absent only for this layout.
            const bool compact = assets.col_idx && !assets.val_rgb && !assets.val_rgb_f16;
            if (compact && !pipe_u8.pipeline) {
                pipe_u8 = ctx.create_compute_pipeline(VkContext::shader_path("solve_u8_delta.comp.spv"),
                                                      ssbo_bindings(9), sizeof(CsrPush));
            }
            const auto& cell_pipeline = compact ? pipe_u8 : pipe_c;
            const uint32_t cell_flags = compact ? 4u : (assets.fp16_weights ? 1u : 0u);
            const uint32_t rel_flags = links.fp16_weights ? 1u : 0u;
            const VkDeviceSize slot_bytes = static_cast<VkDeviceSize>(wg_count) * sizeof(ReduceSlot);
            const int check_interval = std::max(1, options.check_interval);
            const float stop =
                (options.stop_tol == 0.0f) ? static_cast<float>(numerics().solve_stop) : options.stop_tol;

            const bool has_mask = !options.active_cell_mask.empty();
            const bool use_compact = has_mask && options.compact_active_buckets;
            const bool use_direct_mask = has_mask && !options.compact_active_buckets;

            ensure_capacity(n, wg_count);

            Vec4f* sb = static_cast<Vec4f*>(stage_b.mapped);
            for (uint32_t i = 0; i < n; ++i) {
                sb[i] = Vec4f{static_cast<float>(S[i].x), static_cast<float>(S[i].y), static_cast<float>(S[i].z), 0.0f};
            }
            Vec4f* sl = static_cast<Vec4f*>(stage_laid_in.mapped);
            if (laid_in_given.empty()) {
                for (uint32_t i = 0; i < n; ++i) {
                    sl[i] = Vec4f{};
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    sl[i] = Vec4f{static_cast<float>(laid_in_given[i].x), static_cast<float>(laid_in_given[i].y),
                                  static_cast<float>(laid_in_given[i].z), 0.0f};
                }
            }

            RowBuckets compact_rb{};
            uint32_t subset_active_cells = assets.cell_count;
            double subset_host_ms = 0.0;
            uint64_t direct_active_nnz = 0u;
            VkDeviceSize compact_copy_bytes = 0u;
            VkDeviceSize mask_copy_bytes = 0u;

            // Device-packed tables omit host mirrors. Only masked solves need
            // bucket records on the host for filtering or active NNZ accounting.
            const auto sub_t0 = has_mask ? Clock::now() : Clock::time_point{};
            GpuCellAssetTable mirror;
            const bool fetch_records =
                compact && has_mask && assets.host_bucket_info.empty() && assets.buckets.non_empty_rows != 0;
            if (fetch_records) {
                mirror.cell_count = assets.cell_count;
                mirror.total_rows = assets.total_rows;
                mirror.buckets = assets.buckets;
                mirror.host_bucket_info.resize(assets.buckets.non_empty_rows);
                ctx.download_buffer(assets.bucket_info, mirror.host_bucket_info.data(),
                                    sizeof(GpuBucketRecord) * mirror.host_bucket_info.size());
            }
            const auto& subset = fetch_records ? mirror : assets;
            if (use_compact) {
                const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(std::max<uint32_t>(1u, assets.buckets.non_empty_rows)) *
                                                sizeof(GpuBucketRecord);
                ensure_active_bucket_capacity(need_bytes);
                detail::filter_active_bucket_records(subset, options.active_cell_mask,
                                                     static_cast<GpuBucketRecord*>(stage_active_buckets.mapped),
                                                     compact_rb, subset_active_cells);
                subset_host_ms = ms_since(sub_t0);
                if (compact_rb.non_empty_rows == 0u) {
                    static_cast<GpuBucketRecord*>(stage_active_buckets.mapped)[0] = GpuBucketRecord{};
                    compact_copy_bytes = 16u;
                } else {
                    compact_copy_bytes = static_cast<VkDeviceSize>(compact_rb.non_empty_rows) * sizeof(GpuBucketRecord);
                }
            } else if (use_direct_mask) {
                const VkDeviceSize need_bytes = static_cast<VkDeviceSize>(std::max<uint32_t>(4u, assets.cell_count)) *
                                                sizeof(uint32_t);
                ensure_mask_capacity(need_bytes);
                uint32_t* mp = static_cast<uint32_t*>(stage_mask.mapped);
                const uint32_t copy_uints = std::max(4u, assets.cell_count);
                for (uint32_t i = 0; i < copy_uints; ++i) {
                    mp[i] = (i < assets.cell_count && options.active_cell_mask[i] != 0u) ? 1u : 0u;
                }
                uint64_t nnz_sum = 0u;
                uint32_t active_cells = 0u;
                for (uint8_t v : options.active_cell_mask) {
                    active_cells += v != 0u ? 1u : 0u;
                }
                for (const GpuBucketRecord& r : subset.host_bucket_info) {
                    if (r.cell < assets.cell_count && options.active_cell_mask[r.cell] != 0u) {
                        nnz_sum += static_cast<uint64_t>(r.end - r.begin);
                    }
                }
                subset_active_cells = active_cells;
                direct_active_nnz = nnz_sum;
                subset_host_ms = ms_since(sub_t0);
                mask_copy_bytes = static_cast<VkDeviceSize>(copy_uints) * sizeof(uint32_t);
            }

            update_descriptors(assets, links);

            GpuSolveResult result;
            result.subset_host_ms = subset_host_ms;
            result.active_cells = has_mask ? subset_active_cells : assets.cell_count;
            result.active_nnz = use_compact ? compact_rb.total_nnz : (has_mask ? direct_active_nnz : assets.buckets.total_nnz);

            const RowBuckets& round_rb = use_compact ? compact_rb : assets.buckets;
            const uint32_t round_c_flags = cell_flags | (use_direct_mask ? 2u : 0u);
            const uint32_t cell_set_base = use_compact ? 3u : 0u;
            const uint32_t init_set_idx = use_compact ? 5u : 2u;
            const uint32_t has_rel = links.has_relation ? 1u : 0u;

            const auto loop_wall_t0 = Clock::now();
            int rounds_done = 0;
            bool converged = false;
            bool first_submission = true;

            while (rounds_done < options.max_rounds && !converged) {
                const int remaining = options.max_rounds - rounds_done;
                const uint32_t batch_rounds = static_cast<uint32_t>(
                    std::min({check_interval, remaining, static_cast<int>(kMaxBatchRounds)}));
                const bool do_init = first_submission;
                const uint32_t parity_base = static_cast<uint32_t>(rounds_done & 1);

                runner.run([&](VkCommandBuffer cmd) {
                    profiler.reset(cmd);
                    barrier_all(cmd);
                    if (do_init) {
                        barrier_host_write_to_transfer(cmd);
                        const VkBufferCopy stage_cp[2] = {{0u, 0u, vec_bytes}, {0u, 0u, vec_bytes}};
                        vkCmdCopyBuffer(cmd, stage_b.handle, work.b.handle, 1, &stage_cp[0]);
                        vkCmdCopyBuffer(cmd, stage_laid_in.handle, work.laid_in.handle, 1, &stage_cp[1]);
                        if (use_direct_mask) {
                            const VkBufferCopy mcp{0u, 0u, mask_copy_bytes};
                            vkCmdCopyBuffer(cmd, stage_mask.handle, active_mask_dev.handle, 1, &mcp);
                        }
                        if (use_compact) {
                            const VkBufferCopy bcp{0u, 0u, compact_copy_bytes};
                            vkCmdCopyBuffer(cmd, stage_active_buckets.handle, active_bucket_info_dev.handle, 1, &bcp);
                        }
                        barrier_all(cmd);
                        const VkBufferCopy b2n{0u, 0u, vec_bytes};
                        vkCmdCopyBuffer(cmd, work.b.handle, next_u.handle, 1, &b2n);
                        barrier_all(cmd);

                        dispatch_csr_pass(cmd, cell_pipeline, sets_c[init_set_idx], round_rb, round_c_flags, sg_size,
                                          kCellLocalSize);
                        barrier_compute(cmd);
                        if (links.has_relation && links.g_buckets.non_empty_rows > 0u) {
                            dispatch_csr_pass(cmd, pipe_g, sets_g[2], links.g_buckets, rel_flags, sg_size,
                                              kSpmvLocalSize);
                            barrier_compute(cmd);
                        }
                        barrier_all(cmd);
                        const VkBufferCopy cps[3] = {{0u, 0u, vec_bytes}, {0u, 0u, vec_bytes}, {0u, 0u, vec_bytes}};
                        vkCmdCopyBuffer(cmd, next_u.handle, work.b.handle, 1, &cps[0]);
                        vkCmdCopyBuffer(cmd, next_u.handle, work.u.handle, 1, &cps[1]);
                        vkCmdCopyBuffer(cmd, next_u.handle, x_buf.handle, 1, &cps[2]);
                        barrier_all(cmd);
                    } else {
                        barrier_host_read_to_transfer_write(cmd);
                    }

                    const uint32_t batch_scope =
                        profiler.begin(cmd, "batch_total", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                    for (uint32_t j = 0; j < batch_rounds; ++j) {
                        const uint32_t parity = (parity_base + j) & 1u;

                        barrier_compute(cmd);
                        uint32_t s = profiler.begin(cmd, "transport", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        if (links.h_buckets.non_empty_rows > 0u) {
                            const TransportPush hp = make_transport_push(0u, n, assets.entry_count, has_rel,
                                                                         links.h_buckets,
                                                                         links.fp16_weights ? 1u : 0u);
                            const RowBuckets& hb = links.h_buckets;
                            const uint32_t hgroups = bucket1_groups(hb.b1_count, kSpmvLocalSize) +
                                                     bucket8_groups(hb.b8_count, kSpmvLocalSize) +
                                                     bucket32_groups(hb.b32_count, sg_size, kSpmvLocalSize);
                            bind_and_dispatch(cmd, pipe_t, sets_t[parity], &hp, sizeof(TransportPush), hgroups);
                        }
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "cell_apply", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        dispatch_csr_pass(cmd, cell_pipeline, sets_c[cell_set_base + parity], round_rb, round_c_flags,
                                          sg_size, kCellLocalSize);
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "relation", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        if (links.has_relation && links.g_buckets.non_empty_rows > 0u) {
                            dispatch_csr_pass(cmd, pipe_g, sets_g[parity], links.g_buckets, rel_flags, sg_size,
                                              kSpmvLocalSize);
                        }
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "reduce", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        const uint32_t r_push[2] = {n, j};
                        bind_and_dispatch(cmd, pipe_r, sets_r[parity], r_push, sizeof(r_push), wg_count);
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                    }
                    barrier_compute_to_transfer(cmd);
                    const VkBufferCopy rcp{0u, 0u, static_cast<VkDeviceSize>(batch_rounds) * slot_bytes};
                    vkCmdCopyBuffer(cmd, partials_dev.handle, partials_host.handle, 1, &rcp);
                    profiler.end(cmd, batch_scope, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                    barrier_host_read(cmd);
                });
                first_submission = false;

                const std::vector<TimestampScope> scopes = profiler.resolve();
                if (scopes.size() != 1u + 4u * batch_rounds) {
                    throw std::runtime_error("SolverGpu::solve: unexpected timestamp scope count");
                }
                result.total_gpu_ms += scopes[0].milliseconds;
                for (uint32_t j = 0; j < batch_rounds; ++j) {
                    result.transport_gpu_ms += scopes[1 + 4 * j + 0].milliseconds;
                    result.cell_apply_gpu_ms += scopes[1 + 4 * j + 1].milliseconds;
                    result.relation_gpu_ms += scopes[1 + 4 * j + 2].milliseconds;
                    result.reduce_gpu_ms += scopes[1 + 4 * j + 3].milliseconds;
                }

                const ReduceSlot* slots = static_cast<const ReduceSlot*>(partials_host.mapped);
                double last_worst = 0.0;
                for (uint32_t j = 0; j < batch_rounds; ++j) {
                    double chg[3] = {0.0, 0.0, 0.0}, tot[3] = {0.0, 0.0, 0.0};
                    for (uint32_t w = 0; w < wg_count; ++w) {
                        const ReduceSlot& slr = slots[static_cast<std::size_t>(j) * wg_count + w];
                        for (int ch = 0; ch < 3; ++ch) {
                            chg[ch] += static_cast<double>(slr.change[ch]);
                            tot[ch] += static_cast<double>(slr.total[ch]);
                        }
                    }
                    double worst = 0.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (!std::isfinite(chg[ch]) || !std::isfinite(tot[ch])) {
                            throw std::runtime_error("SolverGpu::solve: nonfinite convergence norm at round " +
                                                     std::to_string(rounds_done + static_cast<int>(j) + 1));
                        }
                        if (tot[ch] > 0.0) {
                            worst = std::max(worst, chg[ch] / tot[ch]);
                        }
                    }
                    last_worst = worst;
                }
                rounds_done += static_cast<int>(batch_rounds);
                result.rounds = rounds_done;
                result.last_change = static_cast<float>(last_worst);
                if (stop >= 0.0f && last_worst <= static_cast<double>(stop)) {
                    converged = true;
                }
            }
            result.wall_ms = ms_since(loop_wall_t0);

            const uint32_t final_set = static_cast<uint32_t>(rounds_done & 1);
            const bool need_u_copy = (final_set != 0u);
            runner.run([&](VkCommandBuffer cmd) {
                barrier_all(cmd);
                profiler.reset(cmd);
                const uint32_t s_pub =
                    profiler.begin(cmd, "publish", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                const TransportPush p_push = make_transport_push(1u, n, assets.entry_count, has_rel,
                                                                 links.h_buckets, links.fp16_weights ? 1u : 0u);
                bind_and_dispatch(cmd, pipe_t, sets_t[final_set], &p_push, sizeof(p_push), n_groups);
                profiler.end(cmd, s_pub, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                barrier_all(cmd);
                if (need_u_copy) {
                    const VkBufferCopy cp{0u, 0u, vec_bytes};
                    vkCmdCopyBuffer(cmd, next_u.handle, work.u.handle, 1, &cp);
                    barrier_all(cmd);
                }
            });
            const std::vector<TimestampScope> pub_scopes = profiler.resolve();
            double publish_ms = 0.0;
            if (!pub_scopes.empty()) {
                publish_ms = pub_scopes[0].milliseconds;
            }
            result.total_gpu_ms += publish_ms;
            result.transport_gpu_ms += publish_ms;

            if (options.keep_gpu_buffers) {
                GpuSolveBuffers out{};
                out.unknown_count = n;
                const VkBufferUsageFlags vec_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                try {
                    out.u = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    out.xu = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    out.in_field = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    out.b = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    out.laid_in = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    runner.run([&](VkCommandBuffer cmd) {
                        barrier_all(cmd);
                        const GpuBuffer srcs[5] = {work.u, work.xu, work.in_field, work.b, work.laid_in};
                        const GpuBuffer dsts[5] = {out.u, out.xu, out.in_field, out.b, out.laid_in};
                        VkBufferCopy cps[5];
                        for (uint32_t i = 0; i < 5u; ++i) {
                            cps[i] = VkBufferCopy{0u, 0u, vec_bytes};
                        }
                        for (uint32_t i = 0; i < 5u; ++i) {
                            vkCmdCopyBuffer(cmd, srcs[i].handle, dsts[i].handle, 1, &cps[i]);
                        }
                        barrier_all(cmd);
                    });
                } catch (...) {
                    destroy_solve_buffers(ctx, out);
                    throw;
                }
                result.buffers = out;
            }

            result.end_to_end_wall_ms = ms_since(call_t0);
            if (options.download_vectors) {
                try {
                    result.u = unpack_colours(work.u, n, ctx);
                    result.xu = unpack_colours(work.xu, n, ctx);
                    result.in_field = unpack_colours(work.in_field, n, ctx);
                } catch (...) {
                    destroy_solve_buffers(ctx, result.buffers);
                    throw;
                }
            }
            return result;
        }
    };

    SolverGpu::SolverGpu(const VkContext& ctx) : impl_(std::make_unique<Impl>(ctx)) {}
    SolverGpu::~SolverGpu() = default;

    const GpuSolveBuffers& SolverGpu::working_buffers() const {
        return impl_->work;
    }

    GpuSolveResult SolverGpu::solve(const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                                    const std::vector<Colour>& S, const std::vector<Colour>& laid_in,
                                    const GpuSolveOptions& options) {
        return impl_->solve(assets, links, S, laid_in, options);
    }

    GpuSolveResult solve_gpu(const VkContext& ctx, const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in,
                             const GpuSolveOptions& options) {
        SolverGpu solver(ctx);
        return solver.solve(assets, links, S, laid_in, options);
    }

}  // namespace bolt::vk
