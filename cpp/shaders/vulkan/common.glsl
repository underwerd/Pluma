// Shared GLSL 460 std430 data structures matching cpp/include/bolt/vulkan/*.hpp byte-for-byte.
#ifndef BOLT_VK_COMMON_GLSL
#define BOLT_VK_COMMON_GLSL

const float BOLT_PI = 3.14159265358979323846;
const float BOLT_INV_PI = 0.31830988618379067154;
const uint BOLT_INVALID_ID = 0xFFFFFFFFu;

// Material flags (GpuMaterial.flags)
const int MAT_FLAG_MIRROR       = 1 << 0;
const int MAT_FLAG_SMOOTH_GLASS = 1 << 1;
const int MAT_FLAG_ROUGH_LAW    = 1 << 2;
const int MAT_FLAG_GLTF         = 1 << 3;
const int MAT_FLAG_EMISSIVE     = 1 << 4;

// Triangle flags (GpuTriangleMeta.flags)
const int TRI_FLAG_TWO_SIDED    = 1 << 0;
const int TRI_FLAG_SMOOTH       = 1 << 1;
const int TRI_FLAG_HAS_TANGENT  = 1 << 2;

// 80 bytes = 5 x vec4/uvec4
struct GpuCamera {
    vec4 eye_tanx;      // xyz = eye, w = tan_half_x
    vec4 forward_tany;  // xyz = forward, w = tan_half_y
    vec4 right_znear;   // xyz = right, w = z_near
    vec4 up_zfar;       // xyz = up, w = z_far
    uvec4 dims;         // x = width, y = height, z = flags, w = pad
};

// 192 bytes = 12 x vec4/ivec4
struct GpuTriangleMeta {
    vec4 p0_u0;
    vec4 p1_v0;
    vec4 p2_u1;
    vec4 geo_n_v1;
    vec4 n0_u2;
    vec4 n1_v2;
    vec4 n2_area;
    vec4 t0_tw0;
    vec4 t1_tw1;
    vec4 t2_tw2;
    ivec4 ids0;  // x = material, y = cell, z = flags, w = light_idx
    ivec4 ids1;  // x = mesh, y = plane, z = orig_tri_idx, w = patch_idx
};

// 128 bytes = 8 x vec4/ivec4
struct GpuMaterial {
    vec4 rho_metallic;
    vec4 emitted_roughness;
    vec4 attenuation_ior;
    vec4 opacity_coat;   // x = cutoff, y = opacity_factor, z = coat_factor, w = coat_roughness
    vec4 normal_trans;   // x = normal_scale, y = transmission, zw = pad
    ivec4 tex0;          // x = base_tex, y = normal_tex, z = opacity_tex, w = coat_factor_tex
    ivec4 tex1;          // x = coat_rough_tex, y = opacity_mode, z = flags, w = pad
    ivec4 pad;
};

// 32 bytes
struct GpuTextureDesc {
    ivec4 dim;   // x = width, y = height, z = channels, w = texel_offset_lo (uint bits)
    ivec4 mode;  // x = wrap_u, y = wrap_v, z = nearest, w = texel_offset_hi (uint bits)
};

// 32 bytes
struct GpuPointLamp {
    vec4 pos_pad;
    vec4 intensity_pad;
};

// 48 bytes
struct GpuSpotLamp {
    vec4 pos_cos_inner;
    vec4 axis_cos_outer;
    vec4 intensity_pad;
};

// 32 bytes
struct GpuDirectionalLamp {
    vec4 dir_half_angle;
    vec4 irradiance_pad;
};

// 32 bytes
struct GpuAreaLight {
    ivec4 ids;    // x = tri_idx, y = cell, z = material, w = pad
    vec4 metrics; // x = area, y = cdf, z = power, w = pad
};

// 64 bytes
struct GpuRegionFace {
    vec4 origin_uu;
    vec4 eu_vv;
    vec4 ev_area;
    ivec4 ids;    // x = cell, y = face, z = nu, w = nv
};

// 96 bytes
struct GpuSceneInfo {
    vec4 env_light_area;       // xyz = environment, w = total_light_area
    uvec4 counts0;             // x = tri, y = mat, z = tex, w = area_light
    uvec4 counts1;             // x = point, y = spot, z = dir, w = region_face
    uvec4 counts2;             // x = sky_w, y = sky_h, z = cells, w = pad
    vec4 aabb_min_radius;      // xyz = min, w = radius
    vec4 aabb_max_pad;         // xyz = max, w = pad
};

// 64 bytes
struct GpuCellDesc {
    uvec4 rows_nnz;     // x = row_begin, y = row_count, z = nnz_begin, w = nnz_count
    uvec4 counts_flags; // x = in_count, y = out_count, z = private_count, w = flags
    uvec4 pad0;
    uvec4 pad1;
};

// 112 bytes
struct GpuPatchField {
    vec4 centroid_radius;
    vec4 normal_area;
    vec4 u_axis_pad;
    vec4 v_axis_pad;
    vec4 irradiance_pad;
    vec4 slope_u_pad;
    vec4 slope_v_pad;
};

// 16 bytes
struct GpuCellFieldRange {
    uint patch_begin;
    uint patch_count;
    uint has_complement;
    uint pad0;
};

// Exact Pluma pinhole projection to Vulkan clip space (top-left origin, depth [0, 1]).
vec4 bolt_project_pinhole(const GpuCamera cam, vec3 world_pos) {
    vec3 rel = world_pos - cam.eye_tanx.xyz;
    float x_cam = dot(rel, cam.right_znear.xyz);
    float y_cam = dot(rel, cam.up_zfar.xyz);
    float z_cam = dot(rel, cam.forward_tany.xyz);
    float z_near = cam.right_znear.w;
    float z_far = cam.up_zfar.w;
    float clip_x = x_cam / cam.eye_tanx.w;
    float clip_y = -y_cam / cam.forward_tany.w;
    float clip_z = (z_far * (z_cam - z_near)) / (z_far - z_near);
    return vec4(clip_x, clip_y, clip_z, z_cam);
}

// Exact Pluma pinhole ray direction for pixel (i, j) with subpixel offset (ox, oy) in [0, 1].
vec3 bolt_camera_ray_dir(const GpuCamera cam, uint i, uint j, float ox, float oy) {
    float u = (2.0 * (float(i) + ox) / float(cam.dims.x) - 1.0) * cam.eye_tanx.w;
    float v = -(2.0 * (float(j) + oy) / float(cam.dims.y) - 1.0) * cam.forward_tany.w;
    return normalize(cam.forward_tany.xyz + u * cam.right_znear.xyz + v * cam.up_zfar.xyz);
}

#endif  // BOLT_VK_COMMON_GLSL
