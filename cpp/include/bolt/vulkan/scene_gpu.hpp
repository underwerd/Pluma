// GPU representation of a Pluma scene: flat triangle/material/texture/lamp/region-face buffers
// plus dual acceleration structures (Scene-TLAS for triangles, Region-TLAS for convex cell faces).
// Shared byte-for-byte with cpp/shaders/vulkan/common.glsl (std430).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/vulkan/context.hpp"

namespace bolt::vk {

    struct alignas(16) GpuCamera {
        float eye[3];
        float tan_half_x;
        float forward[3];
        float tan_half_y;
        float right[3];
        float z_near;
        float up[3];
        float z_far;
        uint32_t width;
        uint32_t height;
        uint32_t flags;
        uint32_t pad0;
    };
    static_assert(sizeof(GpuCamera) == 80, "GpuCamera must match common.glsl");

    // Per-triangle metadata (192 bytes = 12 x vec4/ivec4).
    // Corners are also stored in `vertices` (3 x vec4 per triangle) for zero-copy BLAS + Raster.
    struct alignas(16) GpuTriangleMeta {
        float p0[3], u0;
        float p1[3], v0;
        float p2[3], u1;
        float geo_n[3], v1;
        float n0[3], u2;
        float n1[3], v2;
        float n2[3], area;
        float t0[3], tw0;
        float t1[3], tw1;
        float t2[3], tw2;
        int32_t material;
        int32_t cell;
        int32_t flags;      // bit 0: two_sided, bit 1: smooth, bit 2: has_tangent
        int32_t light_idx;  // index into area_lights, or -1
        int32_t mesh;
        int32_t plane;
        int32_t orig_tri_idx;
        int32_t patch_idx;  // cell-local patch index if known, else -1
    };
    static_assert(sizeof(GpuTriangleMeta) == 192, "GpuTriangleMeta must match common.glsl");

    // Per-material descriptor (128 bytes = 8 x vec4/ivec4).
    struct alignas(16) GpuMaterial {
        float rho[3], metallic;
        float emitted[3], roughness;
        float attenuation[3], ior;
        float opacity_cutoff, opacity_factor, coat_factor, coat_roughness;
        float normal_scale, transmission, pad0, pad1;
        int32_t base_texture;
        int32_t normal_texture;
        int32_t opacity_texture;
        int32_t coat_factor_texture;
        int32_t coat_roughness_texture;
        int32_t opacity_mode;  // 0 opaque, 1 mask, 2 blend
        int32_t flags;         // bit 0: mirror, bit 1: smooth_glass, bit 2: rough_law, bit 3: gltf, bit 4: emissive
        int32_t pad2;
        int32_t pad3[4];
    };
    static_assert(sizeof(GpuMaterial) == 128, "GpuMaterial must match common.glsl");

    struct alignas(16) GpuTextureDesc {
        int32_t width;
        int32_t height;
        int32_t channels;
        uint32_t texel_offset_lo;
        int32_t wrap_u;  // 0 repeat, 1 clamp, 2 mirror
        int32_t wrap_v;
        int32_t nearest;
        uint32_t texel_offset_hi;
    };
    static_assert(sizeof(GpuTextureDesc) == 32, "GpuTextureDesc must match common.glsl");

    struct alignas(16) GpuPointLamp {
        float position[3], pad0;
        float intensity[3], pad1;
    };
    static_assert(sizeof(GpuPointLamp) == 32, "GpuPointLamp must match common.glsl");

    struct alignas(16) GpuSpotLamp {
        float position[3], cos_inner;
        float axis[3], cos_outer;
        float intensity[3], pad0;
    };
    static_assert(sizeof(GpuSpotLamp) == 48, "GpuSpotLamp must match common.glsl");

    struct alignas(16) GpuDirectionalLamp {
        float direction[3], half_angle;
        float irradiance[3], pad0;
    };
    static_assert(sizeof(GpuDirectionalLamp) == 32, "GpuDirectionalLamp must match common.glsl");

    struct alignas(16) GpuAreaLight {
        int32_t tri_idx;
        int32_t cell;
        int32_t material;
        int32_t pad0;
        float area;
        float cdf;
        float power;
        float pad1;
    };
    static_assert(sizeof(GpuAreaLight) == 32, "GpuAreaLight must match common.glsl");

    // One convex cell face (64 bytes = 4 x vec4/ivec4) for Region-TLAS hit decoding.
    struct alignas(16) GpuRegionFace {
        float origin[3], uu;
        float eu[3], vv;
        float ev[3], area;
        int32_t cell;
        int32_t face;
        int32_t nu;
        int32_t nv;
    };
    static_assert(sizeof(GpuRegionFace) == 64, "GpuRegionFace must match common.glsl");

    // Global scene constants passed in UBO/SSBO.
    struct alignas(16) GpuSceneInfo {
        float environment[3], total_light_area;
        uint32_t triangle_count;
        uint32_t material_count;
        uint32_t texture_count;
        uint32_t area_light_count;
        uint32_t point_lamp_count;
        uint32_t spot_lamp_count;
        uint32_t directional_lamp_count;
        uint32_t region_face_count;
        uint32_t sky_width;
        uint32_t sky_height;
        uint32_t cell_count;
        uint32_t pad0;
        float scene_aabb_min[3], scene_radius;
        float scene_aabb_max[3], pad1;
    };
    static_assert(sizeof(GpuSceneInfo) == 96, "GpuSceneInfo must match common.glsl");

    // Owns all GPU buffers and dual acceleration structures for a Pluma scene.
    struct GpuScene {
        GpuSceneInfo info{};

        // Triangle vertex positions (3 x vec4 per triangle, shared by Raster + Scene-BLAS).
        GpuBuffer tri_vertices{};
        // Per-triangle metadata (GpuTriangleMeta[triangle_count]).
        GpuBuffer tri_meta{};
        // Materials, textures, RGBA8 texels, 256-entry sRGB LUT.
        GpuBuffer materials{};
        GpuBuffer textures{};
        GpuBuffer texels{};
        GpuBuffer srgb_lut{};
        // 48-node rough GGX tables (A1, A5, mean1, mean5, cumulative, total) packed as float arrays.
        GpuBuffer rough_tables{};
        // Lights and sky.
        GpuBuffer area_lights{};
        GpuBuffer point_lamps{};
        GpuBuffer spot_lamps{};
        GpuBuffer directional_lamps{};
        GpuBuffer sky_rgb{};
        // Convex region face triangles (for Region-BLAS/TLAS) and face descriptors.
        GpuBuffer region_vertices{};
        GpuBuffer region_face_of_tri{};  // int32_t mapping region-BLAS primitiveID -> index in region_faces
        GpuBuffer region_faces{};
        // Info uniform/storage buffer.
        GpuBuffer info_buf{};

        // Dual acceleration structures:
        //   scene_tlas: all scene triangles grouped per cell (instanceCustomIndex = cell_id)
        //   region_tlas: all convex cell bounding faces (instanceCustomIndex = cell_id)
        std::vector<AccelerationStructure> scene_blases;
        AccelerationStructure scene_tlas{};
        GpuBuffer scene_instances{};
        // Mapping (cell_id, blas_primitive_id) -> global tri_meta index:
        // global_tri = cell_tri_offset[cell_id] + blas_primitive_id.
        GpuBuffer cell_tri_offset{};

        std::vector<AccelerationStructure> region_blases;
        AccelerationStructure region_tlas{};
        GpuBuffer region_instances{};
        GpuBuffer cell_region_tri_offset{};

        // Host copies of useful stats and upload timings.
        uint64_t total_vram_bytes = 0;
        double upload_ms = 0.0;
        double blas_build_ms = 0.0;
        double tlas_build_ms = 0.0;
        std::vector<int32_t> host_cell_tri_offset;
        std::vector<GpuTriangleMeta> host_tri_meta;
        std::vector<GpuRegionFace> host_region_faces;
    };

    // Build GpuCamera matching bolt::Camera exact pinhole convention.
    inline GpuCamera make_gpu_camera(const Camera& cam, float scene_radius) {
        GpuCamera g{};
        g.eye[0] = static_cast<float>(cam.eye.x);
        g.eye[1] = static_cast<float>(cam.eye.y);
        g.eye[2] = static_cast<float>(cam.eye.z);
        g.tan_half_x = static_cast<float>(cam.tan_half_x);
        g.forward[0] = static_cast<float>(cam.forward.x);
        g.forward[1] = static_cast<float>(cam.forward.y);
        g.forward[2] = static_cast<float>(cam.forward.z);
        g.tan_half_y = static_cast<float>(cam.tan_half_y);
        g.right[0] = static_cast<float>(cam.right.x);
        g.right[1] = static_cast<float>(cam.right.y);
        g.right[2] = static_cast<float>(cam.right.z);
        const float r = scene_radius > 0.0f ? scene_radius : 10.0f;
        g.z_near = std::max(1.0e-4f * r, 1.0e-5f);
        g.up[0] = static_cast<float>(cam.up.x);
        g.up[1] = static_cast<float>(cam.up.y);
        g.up[2] = static_cast<float>(cam.up.z);
        g.z_far = std::max(100.0f * r, 1000.0f);
        g.width = static_cast<uint32_t>(cam.width);
        g.height = static_cast<uint32_t>(cam.height);
        return g;
    }

    // Upload scene geometry, materials, textures, rough tables, lamps, and build Scene-TLAS + Region-TLAS.
    GpuScene upload_scene(const VkContext& ctx, const Scene& scene, const AssembledScene* assembled = nullptr,
                          const Carrier* carrier = nullptr);
    void destroy_scene(const VkContext& ctx, GpuScene& gpu_scene);

}  // namespace bolt::vk
