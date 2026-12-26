#pragma once

#include <array>
#include <vector>

#include "bolt/vulkan/hybrid_amortized_solve.hpp"

namespace bolt::vk {

    struct BridgePass {
        const VkContext& ctx;
        ComputePipeline pipe{};
        GpuBuffer rgb_buf{};
        GpuBuffer motion_buf{};
        TimestampProfiler prof{};
        uint32_t pixels = 0;

        BridgePass(const VkContext& c, uint32_t w, uint32_t h) : ctx(c), pixels(w * h) {
            std::vector<VkDescriptorSetLayoutBinding> b(4);
            for (uint32_t i = 0; i < 4; ++i)
                b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            pipe = ctx.create_compute_pipeline(VkContext::shader_path("hybrid_realtime_bridge.comp.spv"), b,
                                               sizeof(uint32_t));
            rgb_buf = ctx.create_buffer(static_cast<VkDeviceSize>(pixels) * 3 * sizeof(float),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            motion_buf = ctx.create_buffer(static_cast<VkDeviceSize>(pixels) * 2 * sizeof(float),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            prof = TimestampProfiler(ctx.device(), ctx.features().timestamp_period_ns, 4);
        }
        ~BridgePass() {
            ctx.destroy_compute_pipeline(pipe);
            ctx.destroy_buffer(rgb_buf);
            ctx.destroy_buffer(motion_buf);
        }

        double run(const GpuBuffer& actor_rgba, const GpuBuffer& actor_motion_rg16f) {
            std::array<VkDescriptorBufferInfo, 4> info{{
                {actor_rgba.handle, 0, VK_WHOLE_SIZE},
                {actor_motion_rg16f.handle, 0, VK_WHOLE_SIZE},
                {rgb_buf.handle, 0, VK_WHOLE_SIZE},
                {motion_buf.handle, 0, VK_WHOLE_SIZE},
            }};
            std::array<VkWriteDescriptorSet, 4> w{};
            for (uint32_t i = 0; i < 4; ++i)
                w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pipe.desc_set, i, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i], nullptr};
            vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                prof.reset(cmd);
                const uint32_t sid = prof.begin(cmd, "bridge");
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &pixels);
                vkCmdDispatch(cmd, (pixels + 255u) / 256u, 1, 1);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                                     0, nullptr, 0, nullptr);
                prof.end(cmd, sid);
            });
            auto scopes = prof.resolve();
            return scopes.empty() ? 0.0 : scopes[0].milliseconds;
        }
    };

    inline std::vector<DynamicSource> collect_sources(const std::vector<Colour>& S, const std::vector<Colour>& laid) {
        std::vector<DynamicSource> out;
        for (const auto* arr : {&S, &laid}) {
            for (uint32_t i = 0; i < arr->size(); ++i) {
                const Colour& c = (*arr)[i];
                if (c.x != 0 || c.y != 0 || c.z != 0) out.push_back({i, 0, c});
            }
        }
        return out;
    }

}  // namespace bolt::vk
