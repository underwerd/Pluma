// GPU Flight readout (Direct NEE via rayQuery + Sharp Reflection/Refraction Walk + Complementary
// Field Patch Lookup + Optional Spatial Calibration) writing HDR linear RGB image.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/front/complement.hpp"
#include "bolt/backend/solve/solution.hpp"
#include "bolt/vulkan/caustics_gpu.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    // Per-cell patch field table uploaded to GPU for Flight complementary field lookup.
    // For each triangle or patch, stores the pre-solved complementary irradiance/radiance
    // and spatial centroid/normal for smooth lookup.
    struct alignas(16) GpuPatchField {
        float centroid[3], radius;
        float normal[3], area;
        float u_axis[3], pad0;
        float v_axis[3], pad1;
        float irradiance[3], pad2;   // C arriving irradiance (before material)
        float slope_u[3], pad3;
        float slope_v[3], pad4;
    };
    static_assert(sizeof(GpuPatchField) == 112, "GpuPatchField must match common.glsl");

    struct alignas(16) GpuCellFieldRange {
        uint32_t patch_begin;
        uint32_t patch_count;
        uint32_t has_complement;
        uint32_t pad0;
    };
    static_assert(sizeof(GpuCellFieldRange) == 16, "GpuCellFieldRange must match common.glsl");

    // 48-byte per-cell 3D uniform grid descriptor over complementary patches.
    // origin_inv_dx = (origin.xyz, inv_dx), inv_dy_inv_dz_pad = (inv_dy, inv_dz, 0, 0),
    // dims_cell_offset = (nx, ny, nz, first_voxel_index_in_global_CSR).
    struct alignas(16) GpuCellGridDesc {
        float origin_inv_dx[4];
        float inv_dy_inv_dz_pad[4];
        uint32_t dims_cell_offset[4];
    };
    static_assert(sizeof(GpuCellGridDesc) == 48, "GpuCellGridDesc must match flight_common.glsl");

    struct GpuReadOptions {
        int g = 2;             // g x g direction / direct samples
        int reps = 1;          // repetitions
        int max_sharp_bounces = 16;
        // Throughput-gated Fresnel reflection/refraction split depth for smooth glass (default 4,
        // gated on bolt_max3(throughput) > 0.25 in flight_common.glsl: splits all 4 interfaces of
        // hollow glass along the primary transmitted beam with zero speckle noise while preventing
        // weak ~4% reflection branches from spawning exponential R^2/R^3 sub-trees; non-split
        // interactions fall back to unbiased stochastic bolt_glass_branch).
        int glass_split_depth = 4;
        uint64_t stream = 11;
        bool use_complement = true;
        bool enable_spatial_calibration = false;
        bool use_wavefront = true;  // false: single-kernel flight_read.comp A/B baseline
        const GpuSpotShadowMaps* spot_shadow_maps = nullptr;
        const GpuCellLightMask* cell_light_mask = nullptr;
        bool use_spot_shadow_cull = true;
        bool use_cell_light_mask = true;
        bool download_rgb = true;  // false: keep HDR output on GPU (zero PCIe stall for warmup/interop)
        const GpuUnfoundCaustics* unfound_caustics = nullptr;
        bool use_unfound_caustics = true;
        // Optional, wavefront only. Direct RGB for point, spot and triangle
        // emitters on primary broad hits, e.g. HybridRestirDiGpu::direct_rgb().
        // Sun, sky, indirect and secondary paths remain in Flight.
        const GpuBuffer* primary_direct = nullptr;
    };

    struct GpuReadResult {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<float> rgb;  // height * width * 3 linear fp32 RGB
        double flight_gpu_ms = 0.0;
        double diffuse_gpu_ms = 0.0;
        double wavefront_gpu_ms = 0.0;
        double alpha_gpu_ms = 0.0;
        double metal_gpu_ms = 0.0;
        double sharp_gpu_ms = 0.0;
        double spatial_gpu_ms = 0.0;
        double total_read_gpu_ms = 0.0;
        uint64_t shadow_rays_traced = 0;
        uint64_t sharp_segments_traced = 0;
        uint64_t wavefront_pixels = 0;
        uint64_t alpha_pixels = 0;
        uint64_t metal_pixels = 0;
        uint64_t sharp_pixels = 0;
        uint64_t sharp_fallback_pixels = 0;
    };

    struct GpuFlightField {
        GpuBuffer cell_ranges{};  // GpuCellFieldRange[cell_count]
        GpuBuffer patches{};      // GpuPatchField[total_patches]
        // Per-triangle average/mapped patch index for O(1) lookup, plus per-triangle
        // fallback field radiance (vec4[triangle_count]) when a cell uses triangle-level mapping.
        GpuBuffer tri_field_irradiance{};  // vec4[triangle_count]
        GpuBuffer grid_descs{};            // GpuCellGridDesc[cell_count]
        GpuBuffer grid_voxel_ptr{};        // uint32_t[total_grid_voxels + 1] (CSR offsets)
        GpuBuffer grid_patch_idx{};        // uint32_t[total_grid_refs] (indices into patches[])
        uint32_t total_patches = 0;
        uint32_t total_grid_voxels = 0;
        uint32_t total_grid_refs = 0;
        uint64_t grid_vram_bytes = 0;
        uint64_t vram_bytes = 0;
        GpuBuffer calibrated_patches{};  // optional replacement for binding 16, same grid
        uint32_t calibrated_count = 0;
    };

    // Upload Flight complementary field (from Complement or FieldSolution products) to GPU.
    GpuFlightField upload_flight_field(const VkContext& ctx, const Scene& scene, const Carrier& carrier,
                                       const AssembledScene& assembled, const FieldSolution& solution,
                                       const front::Complement* complement, const GpuScene& gpu_scene,
                                       const Reader* calibration_reader = nullptr);
    void destroy_flight_field(const VkContext& ctx, GpuFlightField& field);

    // Persistent Flight readout executor: pipelines and small fixed buffers are created once,
    // image-sized buffers are reallocated only on resolution change. Safe for multi-frame reuse.
    class FlightReaderGpu {
    public:
        explicit FlightReaderGpu(const VkContext& ctx);
        ~FlightReaderGpu();
        FlightReaderGpu(const FlightReaderGpu&) = delete;
        FlightReaderGpu& operator=(const FlightReaderGpu&) = delete;
        FlightReaderGpu(FlightReaderGpu&&) = delete;
        FlightReaderGpu& operator=(FlightReaderGpu&&) = delete;

        GpuReadResult read(const GpuScene& scene, const GpuCamera& camera,
                           const GpuVisibilityBuffer& vis_buf, const GpuFlightField& field,
                           const GpuReadOptions& options = {});

        // Persistent device-local linear fp32 RGB buffer (3 floats/pixel) from the last read().
        const GpuBuffer& output_rgb_buffer() const { return out_rgb_buf_; }

    private:
        void ensure_buffers(uint32_t width, uint32_t height);
        void destroy() noexcept;

        const VkContext* ctx_ = nullptr;
        // Lazy specializations for disabled, projected and directional caustics.
        struct Pipelines {
            ComputePipeline diffuse{}, alpha{}, metal{}, sharp{}, unified{};
        };
        std::array<Pipelines, 3> pipelines_{};
        ComputePipeline pipe_prepare_{};
        GpuBuffer out_rgb_buf_{};
        GpuBuffer queue_buf_{};
        GpuBuffer stats_buf_{};
        GpuBuffer indirect_buf_{};
        GpuBuffer dummy_ssbo_{};
        GpuImage dummy_depth_array_{};
        VkSampler dummy_sampler_ = VK_NULL_HANDLE;
        TimestampProfiler profiler_{};
        uint32_t width_ = 0;
        uint32_t height_ = 0;
    };

    // Execute GPU Flight readout from the rasterized visibility buffer + dual-TLAS + solved field.
    GpuReadResult read_flight_gpu(const VkContext& ctx, const GpuScene& scene, const GpuCamera& camera,
                                  const GpuVisibilityBuffer& vis_buf, const GpuFlightField& field,
                                  const GpuReadOptions& options = {});

}  // namespace bolt::vk
