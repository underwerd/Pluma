#pragma once

#include "bolt/vulkan/context.hpp"
#include "bolt/core/colour.hpp"
#include <array>
#include <deque>
#include <span>
#include <stdexcept>

namespace bolt::vk::cold {
    using U = uint32_t;
    using Quad = std::array<Real, 4>;
    constexpr auto STORAGE =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    inline void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0,
                             nullptr, 0, nullptr);
    }

    // Own all scratch and pipelines, leaving borrowed scene and solver descriptors alone.
    struct Storage {
        const VkContext& ctx;
        std::deque<GpuBuffer> allocations;
        std::deque<ComputePipeline> pipelines;
        VkDeviceSize max_range;
        explicit Storage(const VkContext& c) : ctx(c) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
            max_range = props.limits.maxStorageBufferRange;
        }
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;
        ~Storage() {
            for (auto& p : pipelines) {
                ctx.destroy_compute_pipeline(p);
            }
            for (auto& b : allocations) {
                ctx.destroy_buffer(b);
            }
        }
        GpuBuffer make(VkDeviceSize size) const {
            if (size > max_range) {
                throw std::length_error("Cold buffer exceeds device storage range");
            }
            return ctx.create_buffer(std::max<VkDeviceSize>(size, 16), STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        GpuBuffer allocate(VkDeviceSize size) {
            auto& b = allocations.emplace_back();
            b = make(size);
            return b;
        }
        template <typename T> GpuBuffer upload(const std::vector<T>& data) {
            auto b = allocate(data.size() * sizeof(T));
            if (!data.empty()) {
                ctx.upload_buffer(b, data.data(), data.size() * sizeof(T));
            }
            return b;
        }
        std::vector<Colour> colours(GpuBuffer b, U n) const {
            std::vector<Quad> raw(n);
            ctx.download_buffer(b, raw.data(), n * sizeof(Quad));
            std::vector<Colour> out;
            out.reserve(n);
            for (auto v : raw) {
                out.push_back({v[0], v[1], v[2]});
            }
            return out;
        }
        ComputePipeline pipeline(const std::string& name, U size, std::span<const GpuBuffer> buffers,
                                 VkAccelerationStructureKHR scene = VK_NULL_HANDLE) {
            std::vector<VkDescriptorSetLayoutBinding> layout;
            for (U i = 0; i < buffers.size(); i++) {
                layout.push_back({i,
                                  i == 0 && scene ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                                                  : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            auto& p = pipelines.emplace_back();
            p = ctx.create_compute_pipeline(VkContext::shader_path(name + ".comp.spv"), layout, size);
            bind(p, buffers, scene);
            return p;
        }
        void bind(const ComputePipeline& p, std::span<const GpuBuffer> buffers,
                  VkAccelerationStructureKHR scene) const {
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &scene;
            std::vector<VkDescriptorBufferInfo> info(buffers.size());
            std::vector<VkWriteDescriptorSet> writes(buffers.size());
            for (U i = 0; i < buffers.size(); i++) {
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = p.desc_set;
                w.dstBinding = i;
                w.descriptorCount = 1;
                if (i == 0 && scene) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                    w.pNext = &as;
                } else {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    const auto& b = buffers[i];
                    info[i] = {b.handle, 0, b.size};
                    w.pBufferInfo = &info[i];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), writes.size(), writes.data(), 0, nullptr);
        }
    };

    template <typename T> void dispatch(VkCommandBuffer cmd, const ComputePipeline& p, const T& push, U groups) {
        if (!groups) {
            return;
        }
        barrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.desc_set, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        U y = (groups + 65534) / 65535;
        vkCmdDispatch(cmd, (groups + y - 1) / y, y, 1);
    }
}  // namespace bolt::vk::cold
