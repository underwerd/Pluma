// Conservative hardware spot-shadow-map and per-cell area-light visibility helpers.
// Binding-free GLSL 460 header: safe to #include from flight_diffuse.comp, flight_wavefront.comp,
// flight_read.comp, or standalone verification shaders. Matches bolt::vk structs in raster_gpu.hpp
// byte-for-byte (std430) and requires no VK_KHR_dynamic_rendering or optional shader extensions.
#ifndef BOLT_VK_LAMP_SHADOW_CULL_GLSL
#define BOLT_VK_LAMP_SHADOW_CULL_GLSL

// Result codes of bolt_spot_shadow_classify.
const int BOLT_SHADOW_OCCLUDED  = 0;   // definitely occluded by opaque geometry: use T = 0.0, skip rayQuery
const int BOLT_SHADOW_LIT       = 1;   // definitely lit (no blocker in neighborhood): use T = 1.0, skip rayQuery
const int BOLT_SHADOW_UNCERTAIN = -1;  // shadow edge / map border / outside frustum: run exact rayQuery

// 128 bytes std430 (64B mat4 + 3 x 16B + 16B extra params).
// view_proj maps world position to Vulkan clip space (clip.w = axial depth along spot axis):
//   ndc = clip.xyz / clip.w is in [-1, 1] x [-1, 1] x [0, 1], uv = ndc.xy * 0.5 + 0.5.
// pos_znear: xyz = spot world position, w = z_near. axis_zfar: xyz = unit spot axis, w = z_far.
// dim_layer_flags: x = width, y = height, z = layer in shadow sampler2DArray, w = flags (bit 0 = map valid).
// params: x = tan_half_x, y = tan_half_y, z = cos_outer, w = cos_inner.
struct GpuSpotShadowDesc {
    mat4 view_proj;
    vec4 pos_znear;
    vec4 axis_zfar;
    uvec4 dim_layer_flags;
    vec4 params;
};

// Returns false ONLY when bit light_idx of the per-cell mask is 0 (light provably invisible from cell).
// Lights beyond the 64-bit mask capacity (light_idx >= 64) are conservatively reported visible.
bool bolt_cell_sees_area_light(uvec2 mask, uint light_idx) {
    if (light_idx >= 64u) {
        return true;
    }
    if (light_idx < 32u) {
        return ((mask.x >> light_idx) & 1u) != 0u;
    }
    return ((mask.y >> (light_idx - 32u)) & 1u) != 0u;
}

float bolt_spot_shadow_linear_z(float d, float z_near, float z_far) {
    return (z_near * z_far) / max(z_far - d * (z_far - z_near), 1e-6);
}

// Conservative 3x3 hardware shadow-map classification for a surface point world_pos with normal facing.
//   LIT:        closest surface among all triangles in the 3x3 neighborhood of shadow_all is no closer
//               to the lamp than world_pos (within bias_lit) -> nothing (not even alpha-tested surfaces)
//               is in front of world_pos along the 3x3 rays, so T = 1.0 is safe to return directly.
//   OCCLUDED:   farthest surface among opaque-only triangles in the 3x3 neighborhood of shadow_opaque
//               is strictly closer to the lamp than world_pos (by more than bias_occ) -> all 9 texels
//               are blocked by opaque geometry in front of world_pos, so T = 0.0 is safe to return.
//   UNCERTAIN:  near a shadow edge, depth discontinuity, near/far plane, or map border -> exact rayQuery.
int bolt_spot_shadow_classify(GpuSpotShadowDesc desc, sampler2DArray shadow_all,
                              sampler2DArray shadow_opaque, vec3 world_pos, vec3 facing, float depth_bias) {
    if ((desc.dim_layer_flags.w & 1u) == 0u || desc.dim_layer_flags.x == 0u || desc.dim_layer_flags.y == 0u) {
        return BOLT_SHADOW_UNCERTAIN;
    }
    float z_near = desc.pos_znear.w;
    float z_far = desc.axis_zfar.w;
    if (!(z_near > 0.0) || !(z_far > z_near)) {
        return BOLT_SHADOW_UNCERTAIN;
    }

    vec4 clip = desc.view_proj * vec4(world_pos, 1.0);
    float z_surf = clip.w;
    if (!(z_surf > z_near) || !(z_surf < z_far)) {
        return BOLT_SHADOW_UNCERTAIN;
    }

    vec2 dim_f = vec2(desc.dim_layer_flags.xy);
    vec2 ndc_xy = clip.xy / clip.w;
    vec2 uv = ndc_xy * 0.5 + 0.5;
    vec2 texel_uv = 1.0 / dim_f;
    if (uv.x < texel_uv.x || uv.x > 1.0 - texel_uv.x ||
        uv.y < texel_uv.y || uv.y > 1.0 - texel_uv.y) {
        return BOLT_SHADOW_UNCERTAIN;
    }

    int layer = int(desc.dim_layer_flags.z);
    ivec2 dim_i = ivec2(desc.dim_layer_flags.xy) - 1;
    ivec2 base = clamp(ivec2(floor(uv * dim_f)), ivec2(0), dim_i);

    float z_min_all = z_far;
    float z_max_opaque = z_near;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 tc = clamp(base + ivec2(dx, dy), ivec2(0), dim_i);
            float da = texelFetch(shadow_all, ivec3(tc, layer), 0).r;
            float d_op = texelFetch(shadow_opaque, ivec3(tc, layer), 0).r;
            z_min_all = min(z_min_all, bolt_spot_shadow_linear_z(da, z_near, z_far));
            z_max_opaque = max(z_max_opaque, bolt_spot_shadow_linear_z(d_op, z_near, z_far));
        }
    }

    vec3 to_l = desc.pos_znear.xyz - world_pos;
    vec3 dir_l = to_l / max(length(to_l), 1e-8);
    float nl2 = dot(facing, facing);
    vec3 n = nl2 > 1e-12 ? facing * inversesqrt(nl2) : dir_l;
    float cos_inc = clamp(abs(dot(n, dir_l)), 0.0, 1.0);
    float slope = sqrt(max(0.0, 1.0 - cos_inc * cos_inc)) / max(cos_inc, 0.2);

    float tan_x = desc.params.x > 1e-6 ? desc.params.x : 0.8;
    float tan_y = desc.params.y > 1e-6 ? desc.params.y : tan_x;
    float texel_perp = z_surf * 2.0 * max(tan_x / dim_f.x, tan_y / dim_f.y);
    float base_bias = max(depth_bias, 0.0);

    // Keep LIT bias tight (slope capped at 1.0): on grazing faces, falling back to UNCERTAIN is far
    // safer than tolerating nearby blockers. OCCLUDED uses max_3x3 of opaque depths so a larger
    // slope allowance only guards against self-plane depth spread.
    float slope_bias_lit = 1.25 * texel_perp * min(slope, 1.0);
    float slope_bias_occ = 1.5 * texel_perp * slope;
    float bias_lit = base_bias + slope_bias_lit;
    float bias_occ = base_bias + slope_bias_occ + max(2e-4 * z_surf, 1e-5);

    if (z_max_opaque <= z_surf - bias_occ) {
        return BOLT_SHADOW_OCCLUDED;
    }
    if (z_min_all >= z_surf - bias_lit) {
        return BOLT_SHADOW_LIT;
    }
    return BOLT_SHADOW_UNCERTAIN;
}

#endif  // BOLT_VK_LAMP_SHADOW_CULL_GLSL
