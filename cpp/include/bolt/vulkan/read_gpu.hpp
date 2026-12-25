// GPU Flight readout (Direct NEE via rayQuery + Sharp Reflection/Refraction Walk + Complementary
// Field Patch Lookup + Optional Spatial Calibration) writing HDR linear RGB image.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/front/complement.hpp"
#include "bolt/backend/solve/solution.hpp"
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

    struct GpuReadOptions {
        int g = 2;             // g x g direction / direct samples
        int reps = 1;          // repetitions
        int max_sharp_bounces = 16;
        uint64_t stream = 11;
        bool use_complement = true;
        bool enable_spatial_calibration = false;
    };

    struct GpuReadResult {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<float> rgb;  // height * width * 3 linear fp32 RGB
        double flight_gpu_ms = 0.0;
        double spatial_gpu_ms = 0.0;
        double total_read_gpu_ms = 0.0;
        uint64_t shadow_rays_traced = 0;
        uint64_t sharp_segments_traced = 0;
    };

    struct GpuFlightField {
        GpuBuffer cell_ranges{};  // GpuCellFieldRange[cell_count]
        GpuBuffer patches{};      // GpuPatchField[total_patches]
        // Per-triangle average/mapped patch index for O(1) lookup, plus per-triangle
        // fallback field radiance (vec4[triangle_count]) when a cell uses triangle-level mapping.
        GpuBuffer tri_field_irradiance{};  // vec4[triangle_count]
        uint32_t total_patches = 0;
        uint64_t vram_bytes = 0;
    };

    // Upload Flight complementary field (from Complement or FieldSolution products) to GPU.
    GpuFlightField upload_flight_field(const VkContext& ctx, const Scene& scene, const Carrier& carrier,
                                       const AssembledScene& assembled, const FieldSolution& solution,
                                       const front::Complement* complement, const GpuScene& gpu_scene);
    void destroy_flight_field(const VkContext& ctx, GpuFlightField& field);

    // Execute GPU Flight readout from the rasterized visibility buffer + dual-TLAS + solved field.
    GpuReadResult read_flight_gpu(const VkContext& ctx, const GpuScene& scene, const GpuCamera& camera,
                                  const GpuVisibilityBuffer& vis_buf, const GpuFlightField& field,
                                  const GpuReadOptions& options = {});

}  // namespace bolt::vk
