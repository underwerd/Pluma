#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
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

        constexpr uint32_t kCellLocalSize = 128u;   // matches solve_cell_apply.comp local_size_x
        constexpr uint32_t kSpmvLocalSize = 256u;   // matches solve_relation.comp and solve_transport.comp local_size_x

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

        std::vector<Vec4f> pack_colours(const std::vector<Colour>& src) {
            std::vector<Vec4f> out(src.size());
            for (std::size_t i = 0; i < src.size(); ++i) {
                out[i] = Vec4f{static_cast<float>(src[i].x), static_cast<float>(src[i].y),
                               static_cast<float>(src[i].z), 0.0f};
            }
            return out;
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

        // Allocates `count` descriptor sets on a private pool of `pipe` and writes buffer bindings per set.
        VkDescriptorPool allocate_sets(const VkContext& ctx, const ComputePipeline& pipe,
                                       const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t count,
                                       const std::function<const GpuBuffer&(uint32_t, uint32_t)>& buffer_for,
                                       std::vector<VkDescriptorSet>& out_sets) {
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    static_cast<uint32_t>(bindings.size()) * count};
            VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pci.maxSets = count;
            pci.poolSizeCount = 1;
            pci.pPoolSizes = &ps;
            VkDescriptorPool pool = VK_NULL_HANDLE;
            BOLT_VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pci, nullptr, &pool));

            std::vector<VkDescriptorSetLayout> layouts(count, pipe.set_layout);
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pool;
            ai.descriptorSetCount = count;
            ai.pSetLayouts = layouts.data();
            out_sets.resize(count, VK_NULL_HANDLE);
            VkResult alloc_res = vkAllocateDescriptorSets(ctx.device(), &ai, out_sets.data());
            if (alloc_res != VK_SUCCESS) {
                vkDestroyDescriptorPool(ctx.device(), pool, nullptr);
                check_vk(alloc_res, "vkAllocateDescriptorSets", __FILE__, __LINE__);
            }

            std::vector<VkDescriptorBufferInfo> infos(count * bindings.size());
            std::vector<VkWriteDescriptorSet> writes(count * bindings.size());
            for (uint32_t s = 0; s < count; ++s) {
                for (std::size_t b = 0; b < bindings.size(); ++b) {
                    const GpuBuffer& gb = buffer_for(s, bindings[b].binding);
                    const std::size_t at = s * bindings.size() + b;
                    infos[at] = VkDescriptorBufferInfo{gb.handle, 0, VK_WHOLE_SIZE};
                    writes[at].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[at].dstSet = out_sets[s];
                    writes[at].dstBinding = bindings[b].binding;
                    writes[at].descriptorCount = 1;
                    writes[at].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[at].pBufferInfo = &infos[at];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
            return pool;
        }

        // Compute-only barrier covering all shader read/write hazards between dependent passes.
        void barrier_compute(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &mb, 0, nullptr, 0, nullptr);
        }

        void barrier_compute_to_transfer(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }

        void barrier_all(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = mb.srcAccessMask;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
        }

        void barrier_host_read(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                                 nullptr);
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

            void run(const std::function<void(VkCommandBuffer)>& record) {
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
                               const void* push_data, uint32_t push_size, uint32_t groups_x) {
            if (groups_x == 0u) {
                return;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
            if (push_size > 0) {
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
            }
            vkCmdDispatch(cmd, groups_x, 1, 1);
        }

        void dispatch_csr_pass(VkCommandBuffer cmd, const ComputePipeline& pipe, VkDescriptorSet set,
                               const RowBuckets& rb, uint32_t flags, uint32_t sg_size, uint32_t local_size) {
            const uint32_t g1 = bucket1_groups(rb.b1_count, local_size);
            const uint32_t g8 = bucket8_groups(rb.b8_count, local_size);
            const uint32_t g32 = bucket32_groups(rb.b32_count, sg_size, local_size);
            const CsrPush cp = make_csr_push(rb, flags, local_size);
            bind_and_dispatch(cmd, pipe, set, &cp, sizeof(CsrPush), g1 + g8 + g32);
        }

    }  // namespace

    GpuSolveResult solve_gpu(const VkContext& ctx, const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in_given,
                             const GpuSolveOptions& options) {
        const uint32_t n = assets.unknown_count;
        if (n == 0 || links.unknown_count != n || links.entry_count != assets.entry_count) {
            throw std::invalid_argument("solve_gpu: assets and links unknown/entry counts disagree or are zero");
        }
        if (S.size() != static_cast<std::size_t>(n)) {
            throw std::invalid_argument("solve_gpu: S must have unknown_count places");
        }
        if (options.max_rounds < 1) {
            throw std::invalid_argument("solve_gpu: max_rounds must be at least 1");
        }
        std::vector<Colour> laid_in = laid_in_given;
        if (laid_in.empty()) {
            laid_in.assign(n, Colour{});
        } else if (laid_in.size() != static_cast<std::size_t>(n)) {
            throw std::invalid_argument("solve_gpu: laid_in must be empty or have unknown_count places");
        }

        const VkDeviceSize vec_bytes = static_cast<VkDeviceSize>(n) * sizeof(Vec4f);
        const VkBufferUsageFlags vec_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const uint32_t n_groups = (n + kSpmvLocalSize - 1u) / kSpmvLocalSize;
        const uint32_t wg_count = std::max(1u, std::min((n + 255u) / 256u, 128u));
        const uint32_t sg_size = ctx.features().subgroup_size > 0u ? ctx.features().subgroup_size : 32u;
        const uint32_t cell_flags = assets.fp16_weights ? 1u : 0u;
        const uint32_t rel_flags = links.fp16_weights ? 1u : 0u;
        const VkDeviceSize slot_bytes = static_cast<VkDeviceSize>(wg_count) * sizeof(ReduceSlot);
        constexpr uint32_t MAX_BATCH_ROUNDS = 128;
        const int check_interval = std::max(1, options.check_interval);
        const float stop = (options.stop_tol == 0.0f) ? static_cast<float>(numerics().solve_stop) : options.stop_tol;

        GpuSolveBuffers bufs;
        bufs.unknown_count = n;
        GpuBuffer next_u{}, x_buf{}, partials_dev{}, partials_host{};
        ComputePipeline pipe_t{}, pipe_c{}, pipe_g{}, pipe_r{};
        VkDescriptorPool pool_t = VK_NULL_HANDLE, pool_c = VK_NULL_HANDLE, pool_g = VK_NULL_HANDLE,
                         pool_r = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_t, sets_c, sets_g, sets_r;
        TimestampProfiler profiler;
        bool have_profiler = false;

        auto cleanup_temporaries = [&]() {
            if (have_profiler) {
                profiler = TimestampProfiler();
                have_profiler = false;
            }
            if (pool_t != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx.device(), pool_t, nullptr);
                pool_t = VK_NULL_HANDLE;
            }
            if (pool_c != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx.device(), pool_c, nullptr);
                pool_c = VK_NULL_HANDLE;
            }
            if (pool_g != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx.device(), pool_g, nullptr);
                pool_g = VK_NULL_HANDLE;
            }
            if (pool_r != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx.device(), pool_r, nullptr);
                pool_r = VK_NULL_HANDLE;
            }
            ctx.destroy_compute_pipeline(pipe_t);
            ctx.destroy_compute_pipeline(pipe_c);
            ctx.destroy_compute_pipeline(pipe_g);
            ctx.destroy_compute_pipeline(pipe_r);
            ctx.destroy_buffer(next_u);
            ctx.destroy_buffer(x_buf);
            ctx.destroy_buffer(partials_dev);
            ctx.destroy_buffer(partials_host);
        };

        try {
            const std::vector<Vec4f> s_packed = pack_colours(S);
            const std::vector<Vec4f> l_packed = pack_colours(laid_in);

            bufs.b = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            bufs.laid_in = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            ctx.upload_buffer(bufs.b, s_packed.data(), vec_bytes, 0);
            ctx.upload_buffer(bufs.laid_in, l_packed.data(), vec_bytes, 0);

            bufs.u = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            bufs.xu = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            bufs.in_field = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            next_u = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            x_buf = ctx.create_buffer(vec_bytes, vec_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            partials_dev = ctx.create_buffer(static_cast<VkDeviceSize>(MAX_BATCH_ROUNDS) * slot_bytes,
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            partials_host = ctx.create_buffer(
                static_cast<VkDeviceSize>(MAX_BATCH_ROUNDS) * slot_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT);

            // Pipelines (created once per solve_gpu call, outside the round loop).
            const auto b_transport = ssbo_bindings(11);
            const auto b_cell = ssbo_bindings(8);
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

            pool_t = allocate_sets(
                ctx, pipe_t, b_transport, 2,
                [&](uint32_t s, uint32_t binding) -> const GpuBuffer& {
                    switch (binding) {
                        case 0: return s == 0 ? bufs.u : next_u;
                        case 1: return x_buf;
                        case 2: return bufs.xu;
                        case 3: return bufs.in_field;
                        case 4: return bufs.laid_in;
                        case 5: return links.h_row_ptr;
                        case 6: return links.h_col_idx;
                        case 7: return links.h_vals;
                        case 8: return links.is_in_entry;
                        case 9: return links.h_bucket_info;
                        default: return links.h_vals;
                    }
                },
                sets_t);

            pool_c = allocate_sets(
                ctx, pipe_c, b_cell, 3,
                [&](uint32_t s, uint32_t binding) -> const GpuBuffer& {
                    if (binding == 0) {
                        return s == 1 ? bufs.u : next_u;  // parity 0 dst=next_u, parity 1 dst=u, set 2 = next_u
                    }
                    if (binding == 1) {
                        return s == 2 ? bufs.laid_in : x_buf;
                    }
                    switch (binding) {
                        case 2: return assets.row_target;
                        case 3: return assets.row_ptr;
                        case 4: return assets.col_idx;
                        case 5: return valid_or(assets.val_rgb, assets.val_rgb_f16);
                        case 6: return valid_or(assets.val_rgb_f16, assets.val_rgb);
                        default: return assets.bucket_info;
                    }
                },
                sets_c);

            pool_g = allocate_sets(
                ctx, pipe_g, b_rel, 3,
                [&](uint32_t s, uint32_t binding) -> const GpuBuffer& {
                    if (binding == 0) {
                        return s == 1 ? bufs.u : next_u;
                    }
                    if (binding == 1) {
                        return s == 2 ? bufs.laid_in : x_buf;
                    }
                    switch (binding) {
                        case 2: return links.g_row_ptr;
                        case 3: return links.g_col_idx;
                        case 4: return valid_or(links.g_val_rgb, links.g_val_rgb_f16);
                        case 5: return valid_or(links.g_val_rgb_f16, links.g_val_rgb);
                        default: return links.g_bucket_info;
                    }
                },
                sets_g);

            pool_r = allocate_sets(
                ctx, pipe_r, b_red, 2,
                [&](uint32_t s, uint32_t binding) -> const GpuBuffer& {
                    if (binding == 0) {
                        return s == 0 ? next_u : bufs.u;  // u_dst (new u)
                    }
                    if (binding == 1) {
                        return s == 0 ? bufs.u : next_u;  // u_cur (old u -> reset to b for next round's u_dst)
                    }
                    if (binding == 3) {
                        return x_buf;  // next round's x_buf base = new u
                    }
                    if (binding == 4) {
                        return bufs.b;
                    }
                    return partials_dev;
                },
                sets_r);

            CmdRunner runner(ctx);
            profiler = ctx.create_profiler(1024);
            have_profiler = true;

            // GPU-resident b = S + (F + G) laid_in and u = b (next_u holds S + F laid_in + G laid_in).
            runner.run([&](VkCommandBuffer cmd) {
                barrier_all(cmd);
                VkBufferCopy cp{0, 0, vec_bytes};
                vkCmdCopyBuffer(cmd, bufs.b.handle, next_u.handle, 1, &cp);
                barrier_all(cmd);
                dispatch_csr_pass(cmd, pipe_c, sets_c[2], assets.buckets, cell_flags, sg_size, kCellLocalSize);
                barrier_compute(cmd);
                if (links.has_relation && links.g_buckets.non_empty_rows > 0u) {
                    dispatch_csr_pass(cmd, pipe_g, sets_g[2], links.g_buckets, rel_flags, sg_size, kSpmvLocalSize);
                    barrier_compute(cmd);
                }
                barrier_all(cmd);
                VkBufferCopy cps[3] = {{0, 0, vec_bytes}, {0, 0, vec_bytes}, {0, 0, vec_bytes}};
                vkCmdCopyBuffer(cmd, next_u.handle, bufs.b.handle, 1, &cps[0]);
                vkCmdCopyBuffer(cmd, next_u.handle, bufs.u.handle, 1, &cps[1]);
                vkCmdCopyBuffer(cmd, next_u.handle, x_buf.handle, 1, &cps[2]);
                barrier_all(cmd);
            });

            GpuSolveResult result;
            const auto loop_wall_t0 = Clock::now();
            int rounds_done = 0;
            bool converged = false;
            const uint32_t has_rel = links.has_relation ? 1u : 0u;

            while (rounds_done < options.max_rounds && !converged) {
                const int remaining = options.max_rounds - rounds_done;
                const uint32_t batch_rounds = static_cast<uint32_t>(
                    std::min({check_interval, remaining, static_cast<int>(MAX_BATCH_ROUNDS)}));

                runner.run([&](VkCommandBuffer cmd) {
                    profiler.reset(cmd);
                    const uint32_t batch_scope =
                        profiler.begin(cmd, "batch_total", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                    for (uint32_t j = 0; j < batch_rounds; ++j) {
                        const uint32_t parity = static_cast<uint32_t>((rounds_done + static_cast<int>(j)) & 1);

                        barrier_compute(cmd);
                        uint32_t s = profiler.begin(cmd, "transport", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        if (links.h_buckets.non_empty_rows > 0u) {
                            const TransportPush hp = make_transport_push(0u, n, assets.entry_count, has_rel,
                                                                         links.h_buckets, links.fp16_weights ? 1u : 0u);
                            const RowBuckets& hb = links.h_buckets;
                            const uint32_t hgroups = bucket1_groups(hb.b1_count, kSpmvLocalSize) +
                                                     bucket8_groups(hb.b8_count, kSpmvLocalSize) +
                                                     bucket32_groups(hb.b32_count, sg_size, kSpmvLocalSize);
                            bind_and_dispatch(cmd, pipe_t, sets_t[parity], &hp, sizeof(TransportPush), hgroups);
                        }
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "cell_apply", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        dispatch_csr_pass(cmd, pipe_c, sets_c[parity], assets.buckets, cell_flags, sg_size, kCellLocalSize);
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "relation", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        if (links.has_relation && links.g_buckets.non_empty_rows > 0u) {
                            dispatch_csr_pass(cmd, pipe_g, sets_g[parity], links.g_buckets, rel_flags, sg_size, kSpmvLocalSize);
                        }
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

                        barrier_compute(cmd);
                        s = profiler.begin(cmd, "reduce", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                        const uint32_t r_push[2] = {n, j};
                        bind_and_dispatch(cmd, pipe_r, sets_r[parity], r_push, sizeof(r_push), wg_count);
                        profiler.end(cmd, s, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                    }
                    barrier_compute_to_transfer(cmd);
                    VkBufferCopy rcp{0, 0, static_cast<VkDeviceSize>(batch_rounds) * slot_bytes};
                    vkCmdCopyBuffer(cmd, partials_dev.handle, partials_host.handle, 1, &rcp);
                    profiler.end(cmd, batch_scope, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                    barrier_host_read(cmd);
                });

                const std::vector<TimestampScope> scopes = profiler.resolve();
                if (scopes.size() != 1 + 4 * batch_rounds) {
                    throw std::runtime_error("solve_gpu: unexpected timestamp scope count");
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
                        const ReduceSlot& sl = slots[static_cast<std::size_t>(j) * wg_count + w];
                        for (int ch = 0; ch < 3; ++ch) {
                            chg[ch] += static_cast<double>(sl.change[ch]);
                            tot[ch] += static_cast<double>(sl.total[ch]);
                        }
                    }
                    double worst = 0.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (!std::isfinite(chg[ch]) || !std::isfinite(tot[ch])) {
                            throw std::runtime_error("solve_gpu: nonfinite convergence norm at round " +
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

            // Publish pass (mode 1): xu = H u, in_field = xu + laid_in (+ u on IN), zero u[in] if relation.
            const uint32_t final_set = static_cast<uint32_t>(rounds_done & 1);
            const bool need_u_copy = (final_set != 0u);
            runner.run([&](VkCommandBuffer cmd) {
                profiler.reset(cmd);
                const uint32_t s_pub = profiler.begin(cmd, "publish", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                const TransportPush p_push = make_transport_push(1u, n, assets.entry_count, has_rel, links.h_buckets, links.fp16_weights ? 1u : 0u);
                barrier_all(cmd);
                bind_and_dispatch(cmd, pipe_t, sets_t[final_set], &p_push, sizeof(p_push), n_groups);
                profiler.end(cmd, s_pub, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                barrier_all(cmd);
                if (need_u_copy) {
                    VkBufferCopy cp{0, 0, vec_bytes};
                    vkCmdCopyBuffer(cmd, next_u.handle, bufs.u.handle, 1, &cp);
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

            if (options.download_vectors) {
                result.u = unpack_colours(bufs.u, n, ctx);
                result.xu = unpack_colours(bufs.xu, n, ctx);
                result.in_field = unpack_colours(bufs.in_field, n, ctx);
            }

            cleanup_temporaries();
            result.buffers = bufs;
            return result;
        } catch (...) {
            cleanup_temporaries();
            destroy_solve_buffers(ctx, bufs);
            throw;
        }
    }

}  // namespace bolt::vk
