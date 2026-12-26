#pragma once

#include <array>
#include <memory>

#include "bolt/vulkan/raster_gpu.hpp"

namespace bolt::vk {

    struct GpuFlightField;

    // Local +X is the walking direction, +Y is up. Translation places the stance sole.
    struct ActorPose {
        float x = 0, y = 0, z = 0, scale = 1;
        float yaw = 0, phase = 0;  // radians
        float breadth = 1;         // local Z proportion in (0, 1] before the uniform instance scale
        VkTransformMatrixKHR transform() const;
    };

    struct alignas(16) ActorVertex {
        std::array<float, 4> position_part;
        std::array<float, 4> normal_material;
    };
    static_assert(sizeof(ActorVertex) == 32);

    // One persistent actor. Scene, visibility target and context must outlive this object.
    // A fresh room visibility/depth pass in GENERAL is required before each render.
    class HybridDynamicActorGpu {
    public:
        static constexpr uint32_t instance_id = 0x00FFFFFFu;
        static constexpr uint32_t visibility_bit = 0x80000000u;
        static constexpr uint32_t room_mask = 1, actor_mask = 2;

        HybridDynamicActorGpu(const VkContext&, const GpuScene&, const GpuVisibilityBuffer&);
        ~HybridDynamicActorGpu();
        HybridDynamicActorGpu(const HybridDynamicActorGpu&) = delete;
        HybridDynamicActorGpu& operator=(const HybridDynamicActorGpu&) = delete;

        // Optional lighting. The field and tightly packed linear float RGB storage buffer
        // remain borrowed until destruction. Update RGB contents after a camera change.
        // Bake once per static field. Without this call render only updates geometry and visibility.
        // An optional area_budget limits actor quadrature on many-light scenes.
        // The default (zero) preserves exhaustive evaluation.
        void bind_flight(const GpuFlightField&, const GpuBuffer& static_rgb, uint32_t area_budget = 0);
        const GpuBuffer& output() const;    // vec4 linear RGB, actor field luminance or room contact AO in w
        const GpuBuffer& indirect() const;  // actor pixels only, vec4 incident GI and world normal.x
        const GpuBuffer& motion() const;    // RG16F, previous minus current pixel centres
        VkBufferView motion_view() const;

        // Synchronous single-queue submission. Reset history on a camera cut.
        // probe_gain is relative to the static field at bind_flight time.
        std::vector<TimestampScope> render(const GpuCamera&, const ActorPose&, bool reset_history = false,
                                           float probe_gain = 1.0f);
        const AccelerationStructure& combined_tlas() const;
        uint32_t triangle_count() const;
        const GpuBuffer& curr_verts() const;  // ActorVertex[3 * triangle_count], local
        const GpuBuffer& prev_verts() const;  // vec4[3 * triangle_count], local

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::vk
