#include "bolt/vulkan/gaze_sources_gpu.hpp"

#include <cstring>
#include <mutex>
#include <stdexcept>

namespace bolt::vk {

    struct GazeSourcesGpu::Impl {
        struct Plane {
            Vec3 point;
            int count;
            Vec3 normal;
            int cell;
        };
        struct Push {
            uint32_t count;
            int faces;
        };
        static_assert(sizeof(Plane) == 32 && sizeof(gaze::SourceRay) == 32);

        const VkContext& ctx;
        const Carrier& carrier;
        const bool audit;
        gaze::Hooks hooks;
        SourceVisibilityStats stats;
        std::mutex queue;
        TimestampProfiler timer;
        ComputePipeline pipe{};
        GpuBuffer planes{}, rays{}, cells{};
        int faces = 0;
        static constexpr uint32_t capacity = 128 * 1024;

        Impl(const VkContext& ctx, const Carrier& carrier, bool audit)
            : ctx(ctx), carrier(carrier), audit(audit), timer(ctx.create_profiler(1)) {}

        ~Impl() {
            ctx.destroy_compute_pipeline(pipe);
            for (auto* buffer : {&cells, &rays, &planes}) {
                ctx.destroy_buffer(*buffer);
            }
        }

        void init(const GpuScene& gpu) {
            VkPhysicalDeviceFeatures features{};
            vkGetPhysicalDeviceFeatures(ctx.physical_device(), &features);
            if (!features.shaderFloat64 || !gpu.region_tlas) {
                return;
            }
            std::vector<Plane> world;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                const auto& place = cell.placement;
                const auto& list = cell.geometry.faces;
                for (const auto& face : list) {
                    world.push_back({place.to_world(face.origin), static_cast<int>(list.size()),
                                     place.to_world_direction(face.normal()), c});
                }
            }
            if (world.empty() || world.size() != gpu.host_region_faces.size()) {
                return;
            }
            faces = static_cast<int>(world.size());
            constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            planes = ctx.create_device_buffer(world, storage);
            rays = ctx.create_buffer(capacity * sizeof(gaze::SourceRay), storage, host);
            cells = ctx.create_buffer(capacity * sizeof(int), storage, host);

            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (uint32_t i = 0; i < 4; ++i) {
                bindings.push_back(
                    {i, i ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            pipe = ctx.create_compute_pipeline(VkContext::shader_path("gaze_sources_vis.comp.spv"), bindings,
                                               sizeof(Push));
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &gpu.region_tlas.handle;
            VkDescriptorBufferInfo infos[] = {
                {planes.handle, 0, planes.size}, {rays.handle, 0, rays.size}, {cells.handle, 0, cells.size}};
            VkWriteDescriptorSet writes[4]{};
            for (uint32_t i = 0; i < 4; ++i) {
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe.desc_set;
                w.dstBinding = i;
                w.descriptorCount = 1;
                w.descriptorType = bindings[i].descriptorType;
                w.pNext = i ? nullptr : &as;
                w.pBufferInfo = i ? &infos[i - 1] : nullptr;
            }
            vkUpdateDescriptorSets(ctx.device(), 4, writes, 0, nullptr);
        }

        void trace(const Carrier& scene, std::span<gaze::SourceRay> batch) {
            if (&scene != &carrier || batch.empty() || batch.size() > capacity) {
                return;
            }
            std::lock_guard guard(queue);
            const Push pc{static_cast<uint32_t>(batch.size()), faces};
            std::memcpy(rays.mapped, batch.data(), batch.size_bytes());
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                timer.reset(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                const auto scope = timer.begin(cmd, "gaze_sources_vis");
                vkCmdDispatch(cmd, (pc.count + 63) / 64, 1, 1);
                timer.end(cmd, scope);
                VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
            });
            stats.kernel_ms += timer.resolve().front().milliseconds;
            ++stats.batches;
            stats.rays += pc.count;
            for (uint32_t i = 0; i < pc.count; ++i) {
                auto& ray = batch[i];
                ray.first = static_cast<const int*>(cells.mapped)[i];
                if (ray.first == gaze::SourceRay::RETRY) {
                    ++stats.retries;
                } else if (audit) {
                    CarrierHit check;
                    // Only unique hits survive clipping. The key can only break ties.
                    if (!carrier.first_region(ray.origin, ray.direction, ray.skip, 0, &check) ||
                        check.cell != ray.first) {
                        throw std::runtime_error("source first region differs from the carrier");
                    }
                    ++stats.audited;
                }
            }
        }

        // With still_waves enabled, entry_sources can submit on its own thread.
        // Serialize use of the context's command pool and queue with live looks.
        const gaze::Hooks* begin(const gaze::Hooks* base) {
            stats = {};
            hooks = base ? *base : gaze::Hooks{};
            if (pipe.pipeline) {
                if (hooks.look_out) {
                    hooks.look_out = [this, look = hooks.look_out](auto&... args) {
                        std::lock_guard guard(queue);
                        return look(args...);
                    };
                }
                hooks.source_regions = [this](const Carrier& c, auto batch) { trace(c, batch); };
            }
            return &hooks;
        }
    };

    GazeSourcesGpu::GazeSourcesGpu(const VkContext& ctx, const GpuScene& gpu, const Carrier& carrier, bool audit)
        : impl_(std::make_unique<Impl>(ctx, carrier, audit)) {
        impl_->init(gpu);
    }
    GazeSourcesGpu::~GazeSourcesGpu() = default;
    const gaze::Hooks* GazeSourcesGpu::begin_view(const gaze::Hooks* base) {
        return impl_->begin(base);
    }
    SourceVisibilityStats GazeSourcesGpu::stats() const {
        return impl_->stats;
    }

}  // namespace bolt::vk
