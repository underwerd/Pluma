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

    // Spot shadow-map descriptor (std430, 128 bytes = mat4 + 4 x vec4/uvec4).
    // Matches GpuSpotShadowDesc in cpp/shaders/vulkan/lamp_shadow_cull.glsl byte-for-byte.
    struct alignas(16) GpuSpotShadowDesc {
        float view_proj[16];         // column-major: world -> clip, NDC = clip.xyz/clip.w in [-1,1]x[-1,1]x[0,1]
        float pos_znear[4];          // xyz = spot world position, w = z_near
        float axis_zfar[4];          // xyz = unit spot axis, w = z_far
        uint32_t dim_layer_flags[4]; // x = width, y = height, z = layer index, w = flags (bit 0: valid map)
        float params[4];             // x = tan_half_x, y = tan_half_y, z = cos_outer, w = cos_inner
    };
    static_assert(sizeof(GpuSpotShadowDesc) == 128, "GpuSpotShadowDesc must be 128 bytes std430");

    // Conservative hardware spot shadow maps: two D32_SFLOAT 2D arrays rendered with classic VkRenderPass.
    // depth_all renders ALL triangles (for conservative LIT); depth_opaque renders ONLY BOLT_ALPHA_OPAQUE
    // triangles (for conservative OCCLUDED, immune to alpha-masked occluders like pegboards).
    // Both depth images are left in VK_IMAGE_LAYOUT_GENERAL: bind .view (VK_IMAGE_VIEW_TYPE_2D_ARRAY) with
    // imageLayout = VK_IMAGE_LAYOUT_GENERAL and `sampler` to sampler2DArray descriptors
    // (VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), and desc_buffer (or host_descs[i] via push constants)
    // to GpuSpotShadowDesc. Usage in shaders (#include "lamp_shadow_cull.glsl"):
    //   int cls = bolt_spot_shadow_classify(desc, shadow_all, shadow_opaque, pos, facing, depth_bias);
    //   // cls == BOLT_SHADOW_LIT -> T = 1.0; cls == BOLT_SHADOW_OCCLUDED -> T = 0.0;
    //   // cls == BOLT_SHADOW_UNCERTAIN -> trace exact rayQuery shadow ray.
    // Per-cell masks: bind mask_buffer to `readonly buffer CellMaskBuf { uvec2 masks[]; }` and test
    // `bolt_cell_sees_area_light(masks[cell_id], light_idx)` before tracing area-light NEE rays.
    struct GpuSpotShadowMaps {
        uint32_t spot_count = 0;
        uint32_t resolution = 0;
        GpuImage depth_all{};      // D32_SFLOAT 2D array, spot_count layers
        GpuImage depth_opaque{};   // D32_SFLOAT 2D array, spot_count layers
        VkSampler sampler = VK_NULL_HANDLE; // NEAREST, CLAMP_TO_EDGE
        VkRenderPass render_pass = VK_NULL_HANDLE; // non-owning classic VkRenderPass owned by RasterizerGpu
        std::vector<VkImageView> fb_views_all;      // per-layer VK_IMAGE_VIEW_TYPE_2D views for framebuffers
        std::vector<VkImageView> fb_views_opaque;
        std::vector<VkFramebuffer> framebuffers_all;
        std::vector<VkFramebuffer> framebuffers_opaque;
        GpuBuffer opaque_indices{};           // cached uint32 index buffer for opaque-only pass (built once)
        uint32_t opaque_index_count = 0;
        GpuBuffer desc_buffer{};              // GpuSpotShadowDesc[spot_count] SSBO (host-visible coherent)
        std::vector<GpuSpotShadowDesc> host_descs;
        bool has_non_opaque = false;
    };

    // Per-cell AABB for exact light-plane half-space culling (32 bytes = two std430 vec4s).
    struct alignas(16) GpuCellBounds {
        float aabb_min[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz = min, w = has_bounds (1.0 valid, 0.0 unknown)
        float aabb_max[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz = max, w = unused
    };
    static_assert(sizeof(GpuCellBounds) == 32, "GpuCellBounds must be 32 bytes (two vec4)");

    // Per-cell area-light visibility bitmask: std430 uvec2[cell_count] on GPU (.x = bits 0..31, .y = bits 32..63),
    // equivalent to uint64_t[cell_count] with low word first. Bit i == 0 ONLY if area light i is provably
    // invisible from cell c (exact analytical culling, zero Monte Carlo false negatives).
    struct GpuCellLightMask {
        uint32_t cell_count = 0;
        uint32_t area_light_count = 0;
        GpuBuffer mask_buffer{};          // 8 * cell_count bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT (uvec2[])
        std::vector<uint64_t> host_masks; // host copy (bit i == 1 iff cell sees area light i)
        uint64_t culled_pair_count = 0;   // number of (cell, light) pairs with bit == 0 (for light < min(n_area, 64))
        double build_ms = 0.0;            // GPU compute pass time (or CPU fallback time)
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

        // Conservative spot shadow maps (classic VkRenderPass D32_SFLOAT, 512x512 per spot by default).
        // render_spot_shadow_maps rebuilds GpuSpotShadowDesc[] (fov = 2*outer_angle*1.02 clamped < 170 deg,
        // z_near = max(1e-3, 1e-3*radius), z_far = 3*radius) and renders Pass A (all triangles) + Pass B
        // (opaque-only triangles). Opaque index buffer is cached in target on first render.
        GpuSpotShadowMaps create_spot_shadow_maps(uint32_t spot_count, uint32_t resolution = 512) const;
        void destroy_spot_shadow_maps(GpuSpotShadowMaps& maps) const;
        double render_spot_shadow_maps(const Scene& scene, const GpuScene& gpu_scene,
                                       GpuSpotShadowMaps& target,
                                       const std::vector<uint32_t>* opaque_tri_indices = nullptr) const;
        GpuSpotShadowMaps build_spot_shadow_maps(const Scene& scene, const GpuScene& gpu_scene,
                                                uint32_t resolution = 512,
                                                double* out_gpu_ms = nullptr) const;

        // Per-cell area-light visibility bitmask via cell_light_mask.comp (Mode 0, exact analytical culling).
        // cell_bounds (optional, size >= cell_count) supplies convex-region AABBs (GpuCellBounds.w = 1 to enable
        // half-space plane cull); if omitted, per-cell triangle AABBs are derived from tri_meta cell indices.
        GpuCellLightMask build_cell_light_masks(const GpuScene& gpu_scene,
                                               const std::vector<GpuCellBounds>& cell_bounds = {},
                                               uint32_t max_area_lights = 64,
                                               float plane_eps = 0.0f) const;
        void destroy_cell_light_mask(GpuCellLightMask& mask) const;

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

        // Persistent cell_light_mask compute pipeline and tiny fallback descriptors (owned here).
        ComputePipeline cell_light_pipe_{};
        AccelerationStructure fallback_blas_{};
        AccelerationStructure fallback_tlas_{};
        GpuBuffer fallback_as_verts_{};
        GpuBuffer fallback_as_insts_{};
        GpuBuffer dummy_ssbo_{};
        GpuImage dummy_vis_image_{};
        GpuImage dummy_depth_array_{};
        VkSampler dummy_sampler_ = VK_NULL_HANDLE;
    };

}  // namespace bolt::vk
