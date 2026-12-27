#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "bolt/vulkan/context.hpp"

namespace bolt::vk::roam {

    // Order matches the GLSL switch and the bridge's wire protocol.
    enum Mode : uint32_t { Hybrid, Raw, Restir, Pathtrace, Normal, Albedo };

    struct Display {
        uint32_t width, height, left, right, split;
        float exposure, inv_spp;
        uint32_t inspect_actor;
        VkTransformMatrixKHR model;
        std::array<float, 4> eye;
    };
    static_assert(sizeof(Display) == 96);
    static_assert(offsetof(Display, model) == 32 && offsetof(Display, eye) == 80);

    // Reuse a single packed staging allocation. All inputs stay in their original
    // GPU layout, including progressive float sums and packed half-normals.
    class Presenter {
    public:
        explicit Presenter(const VkContext& ctx) : ctx_(ctx), timer_(ctx.create_profiler(1)) {
            std::vector<VkDescriptorSetLayoutBinding> bindings(9);
            for (uint32_t i = 0; i < bindings.size(); ++i)
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            bindings.back().descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            pipe_ = ctx.create_compute_pipeline(ctx.shader_path("roam_present.comp.spv"), bindings, sizeof(Display));
        }
        Presenter(const Presenter&) = delete;
        Presenter& operator=(const Presenter&) = delete;
        ~Presenter() {
            ctx_.destroy_compute_pipeline(pipe_);
            ctx_.destroy_buffer(device_);
            ctx_.destroy_buffer(staging_);
            ctx_.destroy_buffer(dummy_);
        }

        const char* pixels() const { return static_cast<const char*>(staging_.mapped) + sizeof(uint32_t); }
        uint32_t invalid() const {
            uint32_t bad;
            std::memcpy(&bad, staging_.mapped, sizeof(bad));
            return bad;
        }

        double capture(const Display& d, std::array<GpuBuffer, 6> sources, const GpuBuffer& vertices,
                       VkImageView visibility) {
            const uint32_t count = d.width * d.height;
            if (!count || count % 4)
                throw std::invalid_argument("RGB packing needs a multiple of four pixels");
            const VkDeviceSize bytes = sizeof(uint32_t) + 3ull * count;
            reserve(bytes);
            std::array<VkDescriptorBufferInfo, 8> infos{};
            std::array<VkWriteDescriptorSet, 9> writes{};
            auto bind = [&](uint32_t i, const GpuBuffer& b) {
                infos[i] = {b.handle, 0, b.size};
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pipe_.desc_set, i,      0, 1,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &infos[i],      nullptr};
            };
            for (uint32_t i = 0; i < sources.size(); ++i)
                bind(i, sources[i] ? sources[i] : dummy_);
            bind(6, device_);
            bind(7, vertices);
            const VkDescriptorImageInfo image{VK_NULL_HANDLE, visibility, VK_IMAGE_LAYOUT_GENERAL};
            writes.back() = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pipe_.desc_set, 8, 0, 1,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &image, nullptr, nullptr};
            vkUpdateDescriptorSets(ctx_.device(), writes.size(), writes.data(), 0, nullptr);
            ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                timer_.reset(cmd);
                const auto scope = timer_.begin(cmd, "present");
                vkCmdFillBuffer(cmd, device_.handle, 0, sizeof(uint32_t), 0);
                barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &pipe_.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(d), &d);
                vkCmdDispatch(cmd, (count + 511) / 512, 1, 1);
                barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                const VkBufferCopy copy{0, 0, bytes};
                vkCmdCopyBuffer(cmd, device_.handle, staging_.handle, 1, &copy);
                barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_HOST_READ_BIT);
                timer_.end(cmd, scope);
            });
            return timer_.resolve().at(0).milliseconds;
        }

    private:
        void reserve(VkDeviceSize bytes) {
            constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            if (!dummy_)
                dummy_ = ctx_.create_buffer(16, storage, local);
            if (bytes <= device_.size && bytes <= staging_.size)
                return;
            ctx_.destroy_buffer(device_);
            ctx_.destroy_buffer(staging_);
            device_ = ctx_.create_buffer(
                bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
            // Readback needs CPU reads, unlike the usual write-combined upload
            // heap. Prefer cached coherent memory when the device advertises it.
            constexpr VkMemoryPropertyFlags host =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            constexpr auto cached = host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            VkPhysicalDeviceMemoryProperties props{};
            vkGetPhysicalDeviceMemoryProperties(ctx_.physical_device(), &props);
            auto flags = host;
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                if ((props.memoryTypes[i].propertyFlags & cached) == cached)
                    flags = cached;
            staging_ = ctx_.create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, flags);
        }

        static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to,
                            VkAccessFlags writes, VkAccessFlags reads) {
            const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, reads};
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
        }

        const VkContext& ctx_;
        TimestampProfiler timer_;
        ComputePipeline pipe_{};
        GpuBuffer device_, staging_, dummy_;
    };

}  // namespace bolt::vk::roam
