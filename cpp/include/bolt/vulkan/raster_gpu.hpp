// Classic VkRenderPass + VkFramebuffer hardware rasterizers for Camera Visibility Buffer
// and Lamp Shadow Maps (100% SpectraSim-GF compatible; no VK_KHR_dynamic_rendering required).
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    // Compact per-pixel camera visibility buffer (~20 bytes/pixel: RGBA32UI + D32_SFLOAT).
    // RGBA32UI payload:
    //   x = cell_id (0xFFFFFFFFu on miss)
    //   y = global tri_meta index (0xFFFFFFFFu on miss)
    //   z = floatBitsToUint(bary_u)   (weight of vertex 1)
    //   w = floatBitsToUint(bary_v)   (weight of vertex 2; bary_w = 1 - u - v)
    struct GpuVisibilityBuffer {
        uint32_t width = 0;
        uint32_t height = 0;
        GpuImage vis_image{};     // VK_FORMAT_R32G32B32A32_UINT
        GpuImage depth_image{};   // VK_FORMAT_D32_SFLOAT
        VkRenderPass render_pass = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
    };

    struct LampViewSpec {
        GpuCamera view{};   // pinhole/orthographic view from lamp face or point
        uint32_t resolution = 64;
    };

    struct GpuLampMaps {
        uint32_t count = 0;
        uint32_t resolution = 0;
        std::vector<GpuImage> depth_images;
        std::vector<VkFramebuffer> framebuffers;
        VkRenderPass render_pass = VK_NULL_HANDLE;
    };

    struct RasterTimings {
        double camera_vis_gpu_ms = 0.0;
        double lamp_maps_gpu_ms = 0.0;
    };

    class RasterizerGpu {
    public:
        explicit RasterizerGpu(const VkContext& ctx);
        ~RasterizerGpu();
        RasterizerGpu(const RasterizerGpu&) = delete;
        RasterizerGpu& operator=(const RasterizerGpu&) = delete;

        GpuVisibilityBuffer create_visibility_buffer(uint32_t width, uint32_t height) const;
        void destroy_visibility_buffer(GpuVisibilityBuffer& vb) const;

        // Render all scene triangles into the camera visibility buffer using classic VkRenderPass.
        // Returns GPU pass time in milliseconds (via TimestampProfiler).
        double render_camera_visibility(const GpuScene& scene, const GpuCamera& camera,
                                        const GpuVisibilityBuffer& target) const;

        // Create and render depth-only lamp shadow maps via classic VkRenderPass.
        GpuLampMaps create_lamp_maps(uint32_t count, uint32_t resolution) const;
        void destroy_lamp_maps(GpuLampMaps& maps) const;
        double render_lamp_maps(const GpuScene& scene, const std::vector<LampViewSpec>& views,
                                const GpuLampMaps& target) const;

        // Read back RGBA32UI visibility buffer (4 x uint32_t per pixel) and float depth for verification.
        void download_visibility(const GpuVisibilityBuffer& vb, std::vector<uint32_t>& out_rgba32ui,
                                 std::vector<float>& out_depth) const;

    private:
        const VkContext& ctx_;
        VkDescriptorSetLayout vis_set_layout_ = VK_NULL_HANDLE;
        VkPipelineLayout vis_pipe_layout_ = VK_NULL_HANDLE;
        VkPipeline vis_pipeline_ = VK_NULL_HANDLE;
        VkRenderPass vis_compat_rp_ = VK_NULL_HANDLE;

        VkPipelineLayout lamp_pipe_layout_ = VK_NULL_HANDLE;
        VkPipeline lamp_pipeline_ = VK_NULL_HANDLE;
        VkRenderPass lamp_compat_rp_ = VK_NULL_HANDLE;

        VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    };

}  // namespace bolt::vk
