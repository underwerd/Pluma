#pragma once

#include <array>
#include <memory>

#include "bolt/vulkan/raster_gpu.hpp"

namespace bolt::vk {

    using PixelJitter = std::array<float, 2>;

    // Centered pixel offsets. Use the same jitter with both camera adapters.
    // Pass the original, unmodified pinhole cameras to HybridDenoiserGpu.
    PixelJitter halton_jitter(uint64_t frame_idx);
    GpuCamera jitter_visibility_camera(GpuCamera camera, PixelJitter jitter);
    GpuCamera jitter_flight_camera(GpuCamera camera, PixelJitter jitter);

    struct HybridDenoiserInput {
        const GpuScene& scene;
        const GpuVisibilityBuffer& visibility;
        const GpuBuffer& radiance;  // Flight layout, three linear floats per pixel
        GpuCamera camera, previous_camera;
        PixelJitter jitter{}, previous_jitter{};
        // Optional dense vec2, previous minus current in pixels including jitter.
        const GpuBuffer* motion = nullptr;
        // Optional linear RGB triples to add after filtering indirect light.
        const GpuBuffer* direct = nullptr;
        // Read actor RGBA and packed RG16F motion directly instead of RGB and float2.
        bool packed_actor = false;
    };

    struct HybridDenoiserOptions {
        uint32_t atrous_passes = 3;  // 3 or 4
        float alpha_min = 0.10f;
        float sigma_n = 64.0f, sigma_l = 4.0f;
        float taa_alpha = 0.15f, taa_gamma = 1.25f;
        bool reset_history = false;  // known cut, lighting edit or topology change
    };

    struct HybridDenoiserTimings {
        double gbuffer_ms, temporal_ms, atrous_ms, taa_ms;
        double total_ms() const { return gbuffer_ms + temporal_ms + atrous_ms + taa_ms; }
    };

    // Borrowed device-local SSBOs for the last recorded frame. Valid until
    // the next record/run or destruction. All also support TRANSFER_SRC.
    struct HybridDenoiserBuffers {
        GpuBuffer rgba;          // resolved linear fp32 vec4, alpha = 1
        GpuBuffer albedo_rough;  // vec4, w < 0 marks bypass
        GpuBuffer normal_depth;  // uvec4: half2 xy, half2 z/slope, depth bits, surface key
        GpuBuffer motion;        // vec2, previous pixel minus current pixel
        GpuBuffer irradiance;    // vec4, demodulated RGB and previous view depth
        GpuBuffer color_var;     // vec4, temporal RGB and variance before wavelets
        GpuBuffer moments;       // vec4, mean, second moment, length, accepted weight
    };

    // One serial frame stream per instance. VkContext outlives this object.
    // Visibility images must be in GENERAL and inputs visible on the same queue.
    class HybridDenoiserGpu {
    public:
        explicit HybridDenoiserGpu(const VkContext& ctx);
        ~HybridDenoiserGpu();
        HybridDenoiserGpu(const HybridDenoiserGpu&) = delete;
        HybridDenoiserGpu& operator=(const HybridDenoiserGpu&) = delete;

        // Record without submitting. Submit exactly once and finish GPU use before
        // the next call or destruction (persistent descriptors and history).
        void record(VkCommandBuffer cmd, const HybridDenoiserInput& input, const HybridDenoiserOptions& options = {});
        // Synchronous timestamped convenience path. No image readback.
        HybridDenoiserTimings run(const HybridDenoiserInput& input, const HybridDenoiserOptions& options = {});
        HybridDenoiserBuffers buffers() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}  // namespace bolt::vk
