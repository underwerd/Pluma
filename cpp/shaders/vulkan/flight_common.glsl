// Shared Flight readout device helpers (included by flight_diffuse.comp, flight_wavefront.comp,
// and flight_read.comp). Define BOLT_FLIGHT_WAVEFRONT before including to pull in trace_closest
// and the unified RayTask stack; omit it for the zero-stack ultra-lean diffuse Pass 1 kernel.
#ifndef BOLT_FLIGHT_COMMON_GLSL
#define BOLT_FLIGHT_COMMON_GLSL

#include "common.glsl"
#include "keyed_rng.glsl"
#include "lamp_shadow_cull.glsl"

struct GpuCellGridDesc {
    vec4 origin_inv_dx;      // xyz = origin, w = inv_dx
    vec4 inv_dy_inv_dz_pad;  // x = inv_dy, y = inv_dz
    uvec4 dims_cell_offset;  // x = nx, y = ny, z = nz, w = first voxel index
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT scene_tlas;
layout(set = 0, binding = 1, rgba32ui) uniform readonly uimage2D vis_img;

layout(std430, set = 0, binding = 2) readonly buffer SceneInfoBuf { GpuSceneInfo info; };
layout(std430, set = 0, binding = 3) readonly buffer TriMetaBuf { GpuTriangleMeta tris[]; };
layout(std430, set = 0, binding = 4) readonly buffer MatBuf { GpuMaterial mats[]; };
layout(std430, set = 0, binding = 5) readonly buffer TexDescBuf { GpuTextureDesc texs[]; };
layout(std430, set = 0, binding = 6) readonly buffer TexelBuf { uint texels[]; };
layout(std430, set = 0, binding = 7) readonly buffer SrgbBuf { float srgb_lut[]; };
layout(std430, set = 0, binding = 8) readonly buffer RoughBuf { float rough_tables[]; };
layout(std430, set = 0, binding = 9) readonly buffer AreaLightBuf { GpuAreaLight area_lights[]; };
layout(std430, set = 0, binding = 10) readonly buffer PointLampBuf { GpuPointLamp point_lamps[]; };
layout(std430, set = 0, binding = 11) readonly buffer SpotLampBuf { GpuSpotLamp spot_lamps[]; };
layout(std430, set = 0, binding = 12) readonly buffer DirLampBuf { GpuDirectionalLamp dir_lamps[]; };
layout(std430, set = 0, binding = 13) readonly buffer SkyBuf { float sky_rgb[]; };
layout(std430, set = 0, binding = 14) readonly buffer CellTriOffsetBuf { int cell_tri_offset[]; };
layout(std430, set = 0, binding = 15) readonly buffer CellFieldRangeBuf { GpuCellFieldRange cell_ranges[]; };
layout(std430, set = 0, binding = 16) readonly buffer PatchFieldBuf { GpuPatchField patches[]; };
layout(std430, set = 0, binding = 17) readonly buffer TriFieldBuf { vec4 tri_field_irradiance[]; };
layout(std430, set = 0, binding = 18) writeonly buffer OutRgbBuf { float out_rgb[]; };
// counters[0] = shadow rays, counters[1] = sharp segments, counters[2] = Q0 alpha count,
// counters[3] = Q1 narrow-metal count, counters[4] = Q2 sharp count (initial + forwarded),
// counters[5] = initial Q2 sharp count (set by prepare stage 0).
layout(std430, set = 0, binding = 19) buffer StatsBuf { uint counters[]; };
layout(std430, set = 0, binding = 20) readonly buffer GridDescBuf { GpuCellGridDesc grid_descs[]; };
layout(std430, set = 0, binding = 21) readonly buffer GridVoxelPtrBuf { uint grid_voxel_ptr[]; };
layout(std430, set = 0, binding = 22) readonly buffer GridPatchIdxBuf { uint grid_patch_idx[]; };
layout(std430, set = 0, binding = 23) buffer QueuePixelsBuf { uint queue_pixels[]; };
layout(std430, set = 0, binding = 25) readonly buffer SpotShadowDescBuf { GpuSpotShadowDesc spot_shadow_descs[]; };
layout(set = 0, binding = 26) uniform sampler2DArray spot_shadow_all;
layout(set = 0, binding = 27) uniform sampler2DArray spot_shadow_opaque;
layout(std430, set = 0, binding = 28) readonly buffer CellLightMaskBuf { uvec2 cell_light_masks[]; };

#define BOLT_ROUGH_TABLE_AT(i) rough_tables[(i)]
#define BOLT_SRGB_LUT_AT(c) srgb_lut[(c)]
#include "material_eval.glsl"

layout(push_constant) uniform FlightPushConstants {
    GpuCamera cam;
    uint g;
    uint reps;
    uint max_sharp_bounces;
    uint flags;  // bits 0..3: C, calibration, spot, mask. 4: primary external DI. 8..11: glass depth. 16..31: place draws.
    uint stream_lo;
    uint stream_hi;
    uint spot_shadow_count;
    uint cell_mask_count;
} pc;

void write_out_rgb(uint pixel_idx, vec3 L) {
    uint o = pixel_idx * 3u;
    out_rgb[o] = L.r;
    out_rgb[o + 1u] = L.g;
    out_rgb[o + 2u] = L.b;
}

// ---------------------------------------------------------------------------------------------
// Texture, triangle attribute, and sky evaluation helpers
// ---------------------------------------------------------------------------------------------

vec4 sample_texture(int tex_idx, vec2 uv, bool linear) {
    if (tex_idx < 0 || uint(tex_idx) >= info.counts0.z) {
        return vec4(1.0);
    }
    GpuTextureDesc desc = texs[tex_idx];
    if (desc.dim.x <= 0 || desc.dim.y <= 0) {
        return vec4(1.0);
    }
    BoltTextureTaps taps = bolt_texture_taps(desc, uv);
    uint w00 = BOLT_TEXEL_WORD_AT(desc, texels, taps.i00);
    uint w10 = BOLT_TEXEL_WORD_AT(desc, texels, taps.i10);
    uint w01 = BOLT_TEXEL_WORD_AT(desc, texels, taps.i01);
    uint w11 = BOLT_TEXEL_WORD_AT(desc, texels, taps.i11);
    return bolt_combine_taps(desc, linear, taps, w00, w10, w01, w11);
}

vec2 tri_uv_at(GpuTriangleMeta tm, vec3 b) {
    vec2 uv0 = vec2(tm.p0_u0.w, tm.p1_v0.w);
    vec2 uv1 = vec2(tm.p2_u1.w, tm.geo_n_v1.w);
    vec2 uv2 = vec2(tm.n0_u2.w, tm.n1_v2.w);
    return b.x * uv0 + b.y * uv1 + b.z * uv2;
}

vec3 tri_base_colour(GpuTriangleMeta tm, GpuMaterial mat, vec2 uv) {
    vec3 rho = mat.rho_metallic.xyz;
    if (mat.tex0.x >= 0) {
        vec4 c = sample_texture(mat.tex0.x, uv, true);
        rho *= c.rgb;
    }
    return rho;
}

float tri_coverage(GpuMaterial mat, vec2 uv) {
    if (mat.tex1.y == BOLT_ALPHA_OPAQUE) {
        return 1.0;
    }
    float ta = mat.tex0.z >= 0 ? sample_texture(mat.tex0.z, uv, false).a : 1.0;
    return bolt_coverage(mat, ta);
}

BoltShadingNormals tri_shading_normals(GpuTriangleMeta tm, GpuMaterial mat, vec3 facing, vec3 b, vec2 uv, vec3 wo) {
    vec3 n = tm.geo_n_v1.xyz;
    if ((tm.ids0.z & TRI_FLAG_SMOOTH) != 0) {
        vec3 ns = b.x * tm.n0_u2.xyz + b.y * tm.n1_v2.xyz + b.z * tm.n2_area.xyz;
        float l2 = dot(ns, ns);
        if (l2 > 1e-12) {
            n = ns * inversesqrt(l2);
        }
    }
    if (mat.tex0.y >= 0) {
        vec3 tan_v = vec3(0.0);
        float tan_w = 1.0;
        if ((tm.ids0.z & TRI_FLAG_HAS_TANGENT) != 0) {
            tan_v = b.x * tm.t0_tw0.xyz + b.y * tm.t1_tw1.xyz + b.z * tm.t2_tw2.xyz;
            tan_w = b.x * tm.t0_tw0.w + b.y * tm.t1_tw1.w + b.z * tm.t2_tw2.w;
        }
        vec2 uv0 = vec2(tm.p0_u0.w, tm.p1_v0.w);
        vec2 uv1 = vec2(tm.p2_u1.w, tm.geo_n_v1.w);
        vec2 uv2 = vec2(tm.n0_u2.w, tm.n1_v2.w);
        BoltTangentFrame tf = bolt_tangent_frame(n, tan_v, tan_w, tm.p0_u0.xyz, tm.p1_v0.xyz, tm.p2_u1.xyz, uv0, uv1, uv2);
        vec3 tval = sample_texture(mat.tex0.y, uv, false).rgb;
        n = bolt_mapped_normal(tf, tval, mat.normal_trans.x);
    }
    return bolt_shading_normals(facing, n, wo);
}

vec3 eval_env_sky(vec3 dir) {
    vec3 L = info.env_light_area.xyz;
    uint sw = info.counts2.x;
    uint sh = info.counts2.y;
    if (sw > 0u && sh > 0u) {
        float theta = acos(clamp(dir.y, -1.0, 1.0));
        float phi = atan(dir.z, dir.x);
        if (phi < 0.0) phi += 2.0 * BOLT_PI;
        uint j = min(uint(theta / BOLT_PI * float(sh)), sh - 1u);
        uint i = min(uint(phi / (2.0 * BOLT_PI) * float(sw)), sw - 1u);
        uint idx = (j * sw + i) * 3u;
        L += vec3(sky_rgb[idx], sky_rgb[idx + 1u], sky_rgb[idx + 2u]);
    }
    return L;
}

// ---------------------------------------------------------------------------------------------
// Arvo solid-angle triangle sampling (array-free selection for register-only Pass 1)
// ---------------------------------------------------------------------------------------------

bool triangle_point_seen(vec3 p0, vec3 p1, vec3 p2, vec3 x, vec2 u,
                         out vec3 point, out float omega, out vec3 dir) {
    point = vec3(0.0);
    omega = 0.0;
    dir = vec3(0.0);
    vec3 n = cross(p1 - p0, p2 - p0);
    float h = dot(n, x - p0);
    if (!(h > 0.0)) return false;

    vec3 e0 = p0 - x, e1 = p1 - x, e2 = p2 - x;
    float l0 = length(e0), l1 = length(e1), l2 = length(e2);
    if (!(l0 > 0.0 && l1 > 0.0 && l2 > 0.0)) return false;
    vec3 v0 = e0 / l0;
    vec3 v1 = e1 / l1;
    vec3 v2 = e2 / l2;

    int k = 0;
    float least = dot(v1, v2);
    float d1 = dot(v2, v0);
    if (d1 < least) { least = d1; k = 1; }
    float d2 = dot(v0, v1);
    if (d2 < least) { k = 2; }

    vec3 A = k == 0 ? v0 : (k == 1 ? v1 : v2);
    int kb = k == 0 ? 1 : (k == 1 ? 2 : 0);
    int kc = k == 0 ? 2 : (k == 1 ? 0 : 1);
    vec3 B = kb == 0 ? v0 : (kb == 1 ? v1 : v2);
    vec3 C = kc == 0 ? v0 : (kc == 1 ? v1 : v2);
    if (dot(A, cross(B, C)) < 0.0) {
        vec3 tmp = B; B = C; C = tmp;
    }

    float triple = h / (l0 * l1 * l2);
    float op_ab = 0.5 * dot(A + B, A + B);
    float op_bc = 0.5 * dot(B + C, B + C);
    float op_ca = 0.5 * dot(C + A, C + A);
    float area = 2.0 * atan(triple, op_ab + op_bc + op_ca - 2.0);
    if (!(area > 0.0)) return false;

    vec3 BA = B - A;
    vec3 CA = C - A;
    vec3 along_c = CA - dot(CA, A) * A;
    float ac_l2 = dot(along_c, along_c);
    if (!(ac_l2 > 1e-18)) return false;
    vec3 T = along_c * inversesqrt(ac_l2);

    float half_a = 0.5 * u.x * area;
    float sh = sin(half_a), ch = cos(half_a);
    float theta = 2.0 * atan(sh * op_ab, ch * dot(A, cross(BA, T)) - sh * dot(BA, T));
    float sth = sin(0.5 * theta);
    vec3 dc = (-2.0 * sth * sth) * A + sin(theta) * T - BA;
    float one_minus_z = u.y * 0.5 * dot(dc, dc);
    float z = 1.0 - one_minus_z;
    vec3 bp = dc - dot(dc, B) * B;
    float bp_l2 = dot(bp, bp);
    if (!(bp_l2 > 1e-18)) return false;
    vec3 bperp = bp * inversesqrt(bp_l2);
    dir = z * B + sqrt(max(0.0, one_minus_z * (1.0 + z))) * bperp;
    float along = -dot(n, dir);
    if (!(along > 0.0)) return false;
    point = x + (h / along) * dir;
    omega = area;
    return true;
}

// ---------------------------------------------------------------------------------------------
// rayQueryEXT shadow transmittance
// ---------------------------------------------------------------------------------------------

struct RayHit {
    bool hit;
    uint cell_id;
    uint tri_id;
    float t;
    vec2 bary;
    bool back;
};

float shadow_transmittance(vec3 origin, vec3 dir, float max_t, int origin_tri, int origin_plane, int target_tri) {
    atomicAdd(counters[0], 1u);
    float eps = max(1e-5, 1e-5 * info.aabb_min_radius.w);
    if (max_t <= 2.0 * eps) return 1.0;

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, scene_tlas, gl_RayFlagsNoneEXT, 0xFF, origin, eps, dir, max_t - eps);
    float T = 1.0;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint cell = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            int gtri = cell_tri_offset[cell] + int(prim);
            if (gtri == origin_tri || gtri == target_tri) {
                continue;
            }
            GpuTriangleMeta tm = tris[gtri];
            if (origin_plane >= 0 && tm.ids1.y == origin_plane) {
                continue;
            }
            GpuMaterial mat = mats[tm.ids0.x];
            if (mat.tex1.y == BOLT_ALPHA_OPAQUE) {
                return 0.0;
            }
            vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
            float cov = tri_coverage(mat, tri_uv_at(tm, b));
            T *= (1.0 - cov);
            if (T <= 1e-4) {
                return 0.0;
            }
        }
    }
    return T;
}

// ---------------------------------------------------------------------------------------------
// Surface BRDF evaluation & broad directional-hemispherical albedo for complement C lookup
// ---------------------------------------------------------------------------------------------

vec3 eval_surface_brdf(GpuMaterial mat, vec3 base_rgb, vec2 uv, vec3 facing, BoltShadingNormals sn,
                       vec3 wo, vec3 wi) {
    if (!(dot(wi, facing) > 0.0)) return vec3(0.0);

    float coat_f = mat.opacity_coat.z;
    float coat_r = mat.opacity_coat.w;
    if (mat.tex0.w >= 0) coat_f *= sample_texture(mat.tex0.w, uv, false).r;
    if (mat.tex1.x >= 0) coat_r *= sample_texture(mat.tex1.x, uv, false).g;
    bool has_coat = coat_f > 0.0;
    bool is_rough = (mat.tex1.z & (MAT_FLAG_ROUGH_LAW | MAT_FLAG_GLTF)) != 0;

    Frame3 f_diff = bolt_frame_about_normal(sn.diffuse);
    Frame3 f_gloss = bolt_frame_about_normal(sn.glossy);

    if (has_coat) {
        BoltLawResponse r = bolt_coat_eval(coat_f, coat_r, is_rough, mat.rho_metallic.w,
                                           mat.emitted_roughness.w, base_rgb, f_gloss, wo, wi);
        return r.f;
    }
    if (is_rough) {
        BoltLawResponse r = bolt_rough_eval(mat.rho_metallic.w, mat.emitted_roughness.w,
                                            base_rgb, f_gloss, wo, wi);
        return r.f;
    }
    return bolt_lambert_eval(base_rgb, f_diff.m, wi);
}

vec3 surface_dh_albedo(GpuMaterial mat, vec3 base_rgb, vec2 uv, BoltShadingNormals sn, vec3 wo) {
    float coat_f = mat.opacity_coat.z;
    float coat_r = mat.opacity_coat.w;
    if (mat.tex0.w >= 0) coat_f *= sample_texture(mat.tex0.w, uv, false).r;
    if (mat.tex1.x >= 0) coat_r *= sample_texture(mat.tex1.x, uv, false).g;
    bool has_coat = coat_f > 0.0;
    bool is_rough = (mat.tex1.z & (MAT_FLAG_ROUGH_LAW | MAT_FLAG_GLTF)) != 0;

    vec3 base_alb = base_rgb;
    float co = max(1e-4, dot(sn.glossy, wo));
    if (is_rough) {
        BoltRoughPrepared p = bolt_rough_prepare(mat.rho_metallic.w, base_rgb, mat.emitted_roughness.w, co);
        vec3 sp, sc, di;
        bolt_term_albedos(p.l, p.ao, sp, sc, di);
        base_alb = sp + sc + di;
    }
    if (has_coat) {
        float ec = bolt_coat_lobe_albedo(coat_r, co);
        return (1.0 - coat_f * ec) * base_alb + vec3(coat_f * ec);
    }
    return base_alb;
}

// ---------------------------------------------------------------------------------------------
// Complementary indirect irradiance lookup via O(1) per-cell 3D spatial patch grid.
// Voxel CSR lists preserve ascending patch index order and are built from each patch's expanded
// 3r AABB, so the set and summation order of contributing patches are identical to the linear scan.
// ---------------------------------------------------------------------------------------------

vec3 lookup_complement_irradiance(uint cell_id, uint tri_id, vec3 pos, vec3 n_surface) {
    if ((pc.flags & 1u) == 0u) return vec3(0.0);

    vec3 fallback = vec3(0.0);
    bool has_fallback = false;
    if (tri_id < info.counts0.x) {
        vec4 tf = tri_field_irradiance[tri_id];
        if (tf.w > 0.5) {
            fallback = max(vec3(0.0), tf.rgb);
            has_fallback = true;
        }
    }

    if (cell_id >= info.counts2.z) {
        return fallback;
    }
    GpuCellFieldRange range = cell_ranges[cell_id];
    if (range.has_complement == 0u || range.patch_count == 0u) {
        return fallback;
    }
    GpuCellGridDesc gd = grid_descs[cell_id];
    uvec3 dims = gd.dims_cell_offset.xyz;
    if (dims.x == 0u || dims.y == 0u || dims.z == 0u) {
        return fallback;
    }

    vec3 origin = gd.origin_inv_dx.xyz;
    vec3 inv_step = vec3(gd.origin_inv_dx.w, gd.inv_dy_inv_dz_pad.x, gd.inv_dy_inv_dz_pad.y);
    ivec3 vc = clamp(ivec3(floor((pos - origin) * inv_step)), ivec3(0), ivec3(dims) - ivec3(1));
    uint v = gd.dims_cell_offset.w + (uint(vc.z) * dims.y + uint(vc.y)) * dims.x + uint(vc.x);

    uint k_begin = grid_voxel_ptr[v];
    uint k_end = grid_voxel_ptr[v + 1u];

    vec3 num = vec3(0.0);
    float den = 0.0;
    for (uint k = k_begin; k < k_end; ++k) {
        uint p = grid_patch_idx[k];
        GpuPatchField pf = patches[p];
        float nd = dot(pf.normal_area.xyz, n_surface);
        if (nd < 0.35) continue;

        vec3 d = pos - pf.centroid_radius.xyz;
        float r = max(pf.centroid_radius.w, 1e-4);
        float plane_dist = abs(dot(d, pf.normal_area.xyz));
        if (plane_dist > 0.75 * r) continue;

        float dist2 = dot(d, d);
        if (dist2 > 9.0 * r * r) continue;

        float w = pf.normal_area.w * nd * exp(-0.5 * dist2 / (r * r));
        float du = clamp(dot(d, pf.u_axis_pad.xyz), -r, r);
        float dv = clamp(dot(d, pf.v_axis_pad.xyz), -r, r);
        vec3 irr = max(vec3(0.0), pf.irradiance_pad.xyz + du * pf.slope_u_pad.xyz + dv * pf.slope_v_pad.xyz);
        num += w * irr;
        den += w;
    }
    if (den > 1e-12) {
        return num / den;
    }
    return has_fallback ? fallback : vec3(0.0);
}

// ---------------------------------------------------------------------------------------------
// Direct illumination (NEE): Point, Spot, Directional, Area lights, Sky/Environment
// ---------------------------------------------------------------------------------------------

#ifndef BOLT_PROJECT_PLACES
#include "caustics_eval.glsl"
#endif

uint choose_area_light(float u) {
    uint n = info.counts0.w;
    if (n <= 1u) return 0u;
    float total_cdf = area_lights[n - 1u].metrics.y;
    float target = u * total_cdf;
    uint lo = 0u, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (target < area_lights[mid].metrics.y) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return min(lo, n - 1u);
}

vec3 eval_direct_lighting(uint cell_id, uint tri_id, GpuTriangleMeta tm, GpuMaterial mat, vec3 base_rgb, vec2 uv,
                          vec3 pos, vec3 facing, BoltShadingNormals sn, vec3 wo,
                          uint64_t ev_hash, uint n_nee_samples) {
    vec3 direct = vec3(0.0);
    int orig_tri = int(tri_id);
    int orig_plane = tm.ids1.y;
    float n_eps = max(1e-5, 1e-4 * info.aabb_min_radius.w);
    vec3 ray_orig = pos + n_eps * facing;
    vec3 n_eval = sn.diffuse;

    // Only the primary diffuse queue can substitute a matching screen-space
    // estimate. Secondary, alpha and sharp hits must use their own positions.
#ifdef BOLT_FLIGHT_PRIMARY_DIRECT
    bool local_lamps = (pc.flags & 16u) == 0u;
#else
    const bool local_lamps = true;
#endif
    // 1. Analytical Point Lamps (deterministic, 1 shadow ray per lamp).
    for (uint i = 0u; local_lamps && i < info.counts1.x; ++i) {
        BoltLampDraw ld = bolt_eval_point_lamp(point_lamps[i], pos);
        float cos_i = dot(n_eval, ld.direction);
        if (cos_i > 0.0 && bolt_max3(ld.value) > 0.0 && dot(facing, ld.direction) > 0.0) {
            vec3 f = eval_surface_brdf(mat, base_rgb, uv, facing, sn, wo, ld.direction);
            if (bolt_max3(f) > 0.0) {
                float tr = shadow_transmittance(ray_orig, ld.direction, ld.distance, orig_tri, orig_plane, -1);
                direct += tr * f * ld.value * cos_i;
            }
        }
    }

    // 2. Analytical Spot Lamps (conservative dual-pass hardware shadow map + exact rayQuery fallback).
    for (uint i = 0u; local_lamps && i < info.counts1.y; ++i) {
        BoltLampDraw ld = bolt_eval_spot_lamp(spot_lamps[i], pos);
        float cos_i = dot(n_eval, ld.direction);
        if (cos_i > 0.0 && bolt_max3(ld.value) > 0.0 && dot(facing, ld.direction) > 0.0) {
            vec3 f = eval_surface_brdf(mat, base_rgb, uv, facing, sn, wo, ld.direction);
            if (bolt_max3(f) > 0.0) {
                float tr = -1.0;
                if ((pc.flags & 4u) != 0u && i < pc.spot_shadow_count) {
                    int cls = bolt_spot_shadow_classify(spot_shadow_descs[i], spot_shadow_all, spot_shadow_opaque,
                                                        pos, facing, 0.001);
                    if (cls == BOLT_SHADOW_OCCLUDED) {
                        tr = 0.0;
                    } else if (cls == BOLT_SHADOW_LIT) {
                        tr = 1.0;
                    }
                }
                if (tr < 0.0) {
                    tr = shadow_transmittance(ray_orig, ld.direction, ld.distance, orig_tri, orig_plane, -1);
                }
                direct += tr * f * ld.value * cos_i;
            }
        }
    }

    // 3. Analytical Directional Lamps (delta or soft disk with stratified NEE).
    for (uint i = 0u; i < info.counts1.z; ++i) {
        GpuDirectionalLamp dl = dir_lamps[i];
        uint samples = dl.dir_half_angle.w > 0.0 ? n_nee_samples : 1u;
        vec3 acc = vec3(0.0);
        for (uint s = 0u; s < samples; ++s) {
            uint64_t sh = bolt_key_event(ev_hash, uint64_t(200u + i * 64u + s));
            vec2 u2 = vec2(bolt_key_number(sh, PURPOSE_DIRECTION_U), bolt_key_number(sh, PURPOSE_DIRECTION_V));
            BoltLampDraw ld = bolt_eval_directional_lamp(dl, u2);
            float cos_i = dot(n_eval, ld.direction);
            if (cos_i > 0.0 && bolt_max3(ld.value) > 0.0 && dot(facing, ld.direction) > 0.0) {
                vec3 f = eval_surface_brdf(mat, base_rgb, uv, facing, sn, wo, ld.direction);
                if (bolt_max3(f) > 0.0) {
                    float tr = shadow_transmittance(ray_orig, ld.direction, BOLT_LAMP_DISTANCE_INF, orig_tri, orig_plane, -1);
                    acc += tr * f * ld.value * cos_i;
                }
            }
        }
        direct += acc / float(samples);
    }

    // 4. Area Lights (Arvo solid-angle sampling).
    uint n_area = info.counts0.w;
    if (local_lamps && n_area > 0u) {
        bool explicit_all = (n_area <= 32u);
        uint per_light = explicit_all
                             ? ((n_area <= 4u) ? max(1u, n_nee_samples / n_area) : max(1u, n_nee_samples / 4u))
                             : 1u;
        uint outer_n = explicit_all ? n_area : n_nee_samples;
        uint g_side = explicit_all
                          ? max(1u, uint(round(sqrt(float(per_light)))))
                          : max(1u, uint(round(sqrt(float(n_nee_samples)))));
        float total_cdf = area_lights[n_area - 1u].metrics.y;
        vec3 area_acc = vec3(0.0);

        for (uint idx = 0u; idx < outer_n; ++idx) {
            uint ci = idx;
            float inv_prob = 1.0 / float(per_light);
            if (!explicit_all) {
                uint64_t sh0 = bolt_key_event(ev_hash, uint64_t(500u + idx));
                float u_em = (float(idx) + bolt_key_number(sh0, PURPOSE_EMITTER)) / float(n_nee_samples);
                ci = choose_area_light(u_em);
                float below = ci > 0u ? area_lights[ci - 1u].metrics.y : 0.0;
                float prob = (area_lights[ci].metrics.y - below) / max(total_cdf, 1e-12);
                if (!(prob > 0.0)) continue;
                inv_prob = 1.0 / (prob * float(n_nee_samples));
            }

            if ((pc.flags & 8u) != 0u && cell_id < pc.cell_mask_count) {
                if (!bolt_cell_sees_area_light(cell_light_masks[cell_id], ci)) {
                    continue;
                }
            }

            GpuAreaLight al = area_lights[ci];
            int lt_idx = al.ids.x;
            if (lt_idx < 0 || uint(lt_idx) >= info.counts0.x) continue;

            GpuTriangleMeta ltm = tris[lt_idx];
            vec3 p0 = ltm.p0_u0.xyz;
            vec3 p1 = ltm.p1_v0.xyz;
            vec3 p2 = ltm.p2_u1.xyz;
            if (dot(p0 - pos, facing) <= 0.0 && dot(p1 - pos, facing) <= 0.0 && dot(p2 - pos, facing) <= 0.0) {
                continue;
            }
            bool two_sided_l = (ltm.ids0.z & TRI_FLAG_TWO_SIDED) != 0;
            float side_h = dot(cross(p1 - p0, p2 - p0), pos - p0);
            if (!(side_h > 0.0) && !two_sided_l) {
                continue;
            }
            GpuMaterial lmat = mats[ltm.ids0.x];

            for (uint s = 0u; s < per_light; ++s) {
                uint sample_id = explicit_all ? (idx * 16u + s) : idx;
                uint64_t sh = bolt_key_event(ev_hash, uint64_t(500u + sample_id));
                uint sub = explicit_all ? s : idx;
                uint sx = sub % g_side;
                uint sy = (sub / g_side) % g_side;
                vec2 u_uv = vec2((float(sx) + bolt_key_number(sh, PURPOSE_EMITTER_U)) / float(g_side),
                                 (float(sy) + bolt_key_number(sh, PURPOSE_EMITTER_V)) / float(g_side));

                vec3 lp_pt, lp_dir;
                float omega = 0.0;
                bool seen = side_h > 0.0
                                ? triangle_point_seen(p0, p1, p2, pos, u_uv, lp_pt, omega, lp_dir)
                                : triangle_point_seen(p0, p2, p1, pos, u_uv, lp_pt, omega, lp_dir);
                if (!seen || !(omega > 0.0)) continue;

                float cos_i = dot(n_eval, lp_dir);
                if (!(cos_i > 0.0) || !(dot(facing, lp_dir) > 0.0)) continue;

                vec3 f = eval_surface_brdf(mat, base_rgb, uv, facing, sn, wo, lp_dir);
                if (bolt_max3(f) > 0.0) {
                    float dist = length(lp_pt - ray_orig);
                    float tr = shadow_transmittance(ray_orig, lp_dir, dist, orig_tri, orig_plane, lt_idx);
                    area_acc += tr * f * lmat.emitted_roughness.xyz * (cos_i * omega * inv_prob);
                }
            }
        }
        direct += area_acc;
    }

    // 5. Sky / Environment direct visibility.
    bool has_sky = (bolt_max3(info.env_light_area.xyz) > 0.0) || (info.counts2.x > 0u && info.counts2.y > 0u);
    if (has_sky) {
        Frame3 f_diff = bolt_frame_about_normal(n_eval);
        uint g_side = max(1u, uint(round(sqrt(float(n_nee_samples)))));
        vec3 sky_acc = vec3(0.0);
        for (uint s = 0u; s < n_nee_samples; ++s) {
            uint64_t sh = bolt_key_event(ev_hash, uint64_t(800u + s));
            uint sx = s % g_side;
            uint sy = (s / g_side) % g_side;
            vec2 u_dir = vec2((float(sx) + bolt_key_number(sh, PURPOSE_DIRECTION_U)) / float(g_side),
                              (float(sy) + bolt_key_number(sh, PURPOSE_DIRECTION_V)) / float(g_side));
            vec3 wi = bolt_cosine_sample(f_diff, u_dir);
            float cos_i = dot(n_eval, wi);
            if (!(cos_i > 0.0) || !(dot(facing, wi) > 0.0)) continue;
            vec3 Lsky = eval_env_sky(wi);
            if (bolt_max3(Lsky) <= 0.0) continue;
            vec3 f = eval_surface_brdf(mat, base_rgb, uv, facing, sn, wo, wi);
            if (bolt_max3(f) > 0.0) {
                float tr = shadow_transmittance(ray_orig, wi, BOLT_LAMP_DISTANCE_INF, orig_tri, orig_plane, -1);
                sky_acc += tr * f * Lsky * BOLT_PI;
            }
        }
        direct += sky_acc / float(n_nee_samples);
    }

#ifndef BOLT_PROJECT_PLACES
    // All queues, including secondary broad hits behind a sharp chain, meet here.
    if (CAUSTIC_MODE != 0u) {
        direct += eval_caustics(tri_id, tm, mat, base_rgb, uv, pos, facing, sn, wo, ev_hash);
    }
#endif
    return direct;
}

#if defined(BOLT_FLIGHT_WAVEFRONT) || defined(BOLT_FLIGHT_NEED_TRACE)

// ---------------------------------------------------------------------------------------------
// Closest-hit trace with alpha coverage stochastic pass-through (shared by sharp & split queues).
// ---------------------------------------------------------------------------------------------

RayHit trace_closest(vec3 origin, vec3 dir, float t_min, float t_max, int skip_tri, int skip_plane,
                     uint64_t ev_hash, inout uint pass_draw) {
    atomicAdd(counters[1], 1u);
    RayHit rh;
    rh.hit = false;
    rh.cell_id = BOLT_INVALID_ID;
    rh.tri_id = BOLT_INVALID_ID;
    rh.t = t_max;
    rh.bary = vec2(0.0);
    rh.back = false;

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, scene_tlas, gl_RayFlagsNoneEXT, 0xFF, origin, t_min, dir, t_max);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint cell = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            int gtri = cell_tri_offset[cell] + int(prim);
            if (gtri == skip_tri) {
                continue;
            }
            GpuTriangleMeta tm = tris[gtri];
            if (skip_plane >= 0 && tm.ids1.y == skip_plane) {
                continue;
            }
            GpuMaterial mat = mats[tm.ids0.x];
            if (mat.tex1.y != BOLT_ALPHA_OPAQUE) {
                vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
                float cov = tri_coverage(mat, tri_uv_at(tm, b));
                if (cov <= 0.0) continue;
                if (cov < 1.0) {
                    float u_cov = bolt_key_number(bolt_key_event(ev_hash, uint64_t(1000u + pass_draw++)), PURPOSE_BRANCH);
                    if (u_cov >= cov) continue;
                }
            }
            rayQueryConfirmIntersectionEXT(rq);
        }
    }

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        uint cell = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        uint gtri = uint(cell_tri_offset[cell]) + prim;
        rh.hit = true;
        rh.cell_id = cell;
        rh.tri_id = gtri;
        rh.t = rayQueryGetIntersectionTEXT(rq, true);
        rh.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        rh.back = dot(dir, tris[gtri].geo_n_v1.xyz) > 0.0;
    }
    return rh;
}

#endif  // BOLT_FLIGHT_WAVEFRONT || BOLT_FLIGHT_NEED_TRACE

#ifdef BOLT_FLIGHT_WAVEFRONT

// ---------------------------------------------------------------------------------------------
// Unified RayTask stack (mirrors, smooth glass Fresnel split, narrow glossy VNDF, alpha pass-through)
// Only compiled into flight_wavefront.comp, flight_wf_sharp.comp and flight_read.comp.
// ---------------------------------------------------------------------------------------------

const uint TASK_FLAG_USE_VIS0         = 1u;
const uint TASK_FLAG_SKIP_FIRST_EMIT  = 2u;
const uint TASK_FLAG_NO_GLOSSY        = 4u;
const uint TASK_FLAG_ONE_NEE          = 8u;

struct RayTask {
    vec3 orig;
    vec3 dir;
    vec3 thr;
    int skip_tri;
    int skip_plane;
    int inside_mat;
    uint depth;
    uint flags;
};

#ifndef BOLT_FLIGHT_STACK_CAP
#define BOLT_FLIGHT_STACK_CAP 8
#endif

void shade_full_pixel(uint pixel_idx, uint px, uint py) {
    uint64_t stream = (uint64_t(pc.stream_hi) << 32) | uint64_t(pc.stream_lo);
    uint64_t path_hash = bolt_key_path(stream, uint64_t(pixel_idx));

    vec3 ray_dir = bolt_camera_ray_dir(pc.cam, px, py, 0.5, 0.5);
    uvec4 vis = imageLoad(vis_img, ivec2(px, py));

    vec3 L_pixel = vec3(0.0);
    if (vis.y == BOLT_INVALID_ID || vis.y >= info.counts0.x) {
        write_out_rgb(pixel_idx, eval_env_sky(ray_dir));
        return;
    }

    uint g_samples = max(1u, pc.g * pc.g);
    uint total_samples = g_samples * max(1u, pc.reps);
    float ray_eps = max(1e-5, 1e-4 * info.aabb_min_radius.w);

    GpuTriangleMeta tm0 = tris[vis.y];
    GpuMaterial mat0 = mats[tm0.ids0.x];
    bool is_alpha_pass = false;
    bool is_fractional_alpha = false;
    if (mat0.tex1.y != BOLT_ALPHA_OPAQUE) {
        vec2 buv0 = vec2(uintBitsToFloat(vis.z), uintBitsToFloat(vis.w));
        vec3 b0_vis = vec3(1.0 - buv0.x - buv0.y, buv0.x, buv0.y);
        float cov0 = tri_coverage(mat0, tri_uv_at(tm0, b0_vis));
        is_alpha_pass = (cov0 < 1.0);
        is_fractional_alpha = (cov0 > 0.0 && cov0 < 1.0);
    }

    uint outer_iters = is_fractional_alpha ? total_samples : 1u;
    uint base_nee = is_fractional_alpha ? 1u : total_samples;

    vec3 accum = vec3(0.0);
    for (uint s = 0u; s < outer_iters; ++s) {
        uint64_t spath = (outer_iters == 1u)
                             ? path_hash
                             : bolt_key_path(stream, uint64_t(pixel_idx) * 257UL + uint64_t(s));
        uint pass_draw = 0u;

        RayTask stack[BOLT_FLIGHT_STACK_CAP];
        int stack_top = 0;
        stack[stack_top++] = RayTask(pc.cam.eye_tanx.xyz, ray_dir, vec3(1.0), -1, -1, -1, 0u,
                                     is_alpha_pass ? 0u : TASK_FLAG_USE_VIS0);

        for (uint task_id = 0u; task_id < 20u && stack_top > 0; ++task_id) {
            int top_idx = --stack_top;
            vec3 throughput = stack[top_idx].thr;
            vec3 cur_orig = stack[top_idx].orig;
            vec3 cur_dir = stack[top_idx].dir;
            int skip_tri = stack[top_idx].skip_tri;
            int skip_plane = stack[top_idx].skip_plane;
            int inside_mat = stack[top_idx].inside_mat;
            uint tflags = stack[top_idx].flags;
            uint cur_depth = stack[top_idx].depth;

            for (uint bounce = cur_depth; bounce <= pc.max_sharp_bounces; ++bounce) {
                uint64_t ev = bolt_key_event(spath, uint64_t(task_id * 32u + bounce + 1u));
                RayHit rh;
                if ((tflags & TASK_FLAG_USE_VIS0) != 0u && bounce == 0u) {
                    tflags &= ~TASK_FLAG_USE_VIS0;
                    rh.hit = true;
                    rh.cell_id = vis.x;
                    rh.tri_id = vis.y;
                    rh.bary = vec2(uintBitsToFloat(vis.z), uintBitsToFloat(vis.w));
                    vec3 b0 = vec3(1.0 - rh.bary.x - rh.bary.y, rh.bary.x, rh.bary.y);
                    vec3 p_hit = b0.x * tm0.p0_u0.xyz + b0.y * tm0.p1_v0.xyz + b0.z * tm0.p2_u1.xyz;
                    rh.t = length(p_hit - cur_orig);
                    rh.back = dot(cur_dir, tm0.geo_n_v1.xyz) > 0.0;
                } else {
                    float t_min = bounce == 0u ? pc.cam.right_znear.w : max(1e-5, 1e-5 * info.aabb_min_radius.w);
                    rh = trace_closest(cur_orig, cur_dir, t_min, BOLT_LAMP_DISTANCE_INF, skip_tri, skip_plane, ev, pass_draw);
                }

                if (!rh.hit) {
                    accum += throughput * eval_env_sky(cur_dir);
                    break;
                }

                if (inside_mat >= 0) {
                    throughput *= bolt_volume_factor(mats[inside_mat], rh.t);
                }

                GpuTriangleMeta tm = tris[rh.tri_id];
                GpuMaterial mat = mats[tm.ids0.x];
                vec3 b = vec3(1.0 - rh.bary.x - rh.bary.y, rh.bary.x, rh.bary.y);
                vec3 pos = b.x * tm.p0_u0.xyz + b.y * tm.p1_v0.xyz + b.z * tm.p2_u1.xyz;
                vec2 uv = tri_uv_at(tm, b);
                vec3 facing = rh.back ? -tm.geo_n_v1.xyz : tm.geo_n_v1.xyz;
                vec3 wo = -cur_dir;

                bool is_mirror = (mat.tex1.z & MAT_FLAG_MIRROR) != 0;
                bool is_glass = (mat.tex1.z & MAT_FLAG_SMOOTH_GLASS) != 0;

                if (is_mirror) {
                    if (rh.back && (tm.ids0.z & TRI_FLAG_TWO_SIDED) == 0) break;
                    vec3 n_m = (tm.ids0.z & TRI_FLAG_SMOOTH) != 0
                                   ? tri_shading_normals(tm, mat, facing, b, uv, wo).glossy
                                   : facing;
                    vec3 refl = bolt_mirror_reflect(wo, n_m);
                    if ((tm.ids0.z & TRI_FLAG_SMOOTH) != 0 && !bolt_same_side(facing, n_m, refl)) break;
                    throughput *= tri_base_colour(tm, mat, uv);
                    cur_orig = pos + ray_eps * facing;
                    cur_dir = bolt_normalize(refl);
                    skip_tri = int(rh.tri_id);
                    skip_plane = tm.ids1.y;
                    tflags &= ~TASK_FLAG_SKIP_FIRST_EMIT;
                    continue;
                }

                if (is_glass) {
                    vec3 n_g = (tm.ids0.z & TRI_FLAG_SMOOTH) != 0
                                   ? tri_shading_normals(tm, mat, facing, b, uv, wo).glossy
                                   : facing;
                    float n_i = rh.back ? mat.attenuation_ior.w : 1.0;
                    float n_t = rh.back ? 1.0 : mat.attenuation_ior.w;
                    BoltDielectricInterface di = bolt_dielectric_interface(cur_dir, n_g, n_i, n_t);

                    bool smooth_tri = (tm.ids0.z & TRI_FLAG_SMOOTH) != 0;
                    bool refl_ok = !smooth_tri || bolt_same_side(facing, n_g, di.reflected);
                    bool refr_ok = !di.total && (!smooth_tri || bolt_same_side(facing, n_g, di.refracted));
                    tflags &= ~TASK_FLAG_SKIP_FIRST_EMIT;

                    if (di.total || !refr_ok) {
                        if (!refl_ok) break;
                        cur_orig = pos + ray_eps * facing;
                        cur_dir = bolt_normalize(di.reflected);
                        inside_mat = rh.back ? tm.ids0.x : -1;
                        skip_tri = int(rh.tri_id);
                        skip_plane = tm.ids1.y;
                        continue;
                    }

                    uint glass_split_depth = (pc.flags >> 8u) & 0xFu;
                    if (stack_top < BOLT_FLIGHT_STACK_CAP && bounce < glass_split_depth && refl_ok &&
                        bolt_max3(throughput) > 0.25) {
                        vec3 w_refl = throughput * di.fresnel;
                        vec3 w_refr = throughput * ((1.0 - di.fresnel) * bolt_refraction_weight(mat.rho_metallic.xyz, n_i, n_t, true));
                        if (bolt_max3(w_refl) > 1e-4) {
                            stack[stack_top++] = RayTask(
                                pos + ray_eps * facing, bolt_normalize(di.reflected), w_refl,
                                int(rh.tri_id), tm.ids1.y, rh.back ? tm.ids0.x : -1, bounce + 1u,
                                (tflags & TASK_FLAG_NO_GLOSSY) | TASK_FLAG_ONE_NEE);
                        }
                        if (bolt_max3(w_refr) <= 1e-4) break;
                        throughput = w_refr;
                        float side_sign = dot(di.refracted, facing) >= 0.0 ? 1.0 : -1.0;
                        cur_orig = pos + side_sign * ray_eps * facing;
                        cur_dir = bolt_normalize(di.refracted);
                        inside_mat = (!rh.back) ? tm.ids0.x : -1;
                        skip_tri = int(rh.tri_id);
                        skip_plane = tm.ids1.y;
                        continue;
                    }

                    float u_br = bolt_key_number(ev, PURPOSE_BRANCH);
                    BoltGlassBranch gb = bolt_glass_branch(mat.rho_metallic.xyz, mat.attenuation_ior.w,
                                                           rh.back, cur_dir, n_g, u_br);
                    if (smooth_tri && !bolt_same_side(facing, n_g, gb.direction)) break;
                    throughput *= gb.weight;
                    float side_sign = dot(gb.direction, facing) >= 0.0 ? 1.0 : -1.0;
                    cur_orig = pos + side_sign * ray_eps * facing;
                    cur_dir = bolt_normalize(gb.direction);
                    inside_mat = gb.inside ? tm.ids0.x : -1;
                    skip_tri = int(rh.tri_id);
                    skip_plane = tm.ids1.y;
                    continue;
                }

                if (rh.back && (tm.ids0.z & TRI_FLAG_TWO_SIDED) == 0) break;
                vec3 base_rgb = tri_base_colour(tm, mat, uv);
                BoltShadingNormals sn = tri_shading_normals(tm, mat, facing, b, uv, wo);
                uint nee_cnt = (tflags & TASK_FLAG_ONE_NEE) != 0u ? 1u : base_nee;

                vec3 L_hit = (tflags & TASK_FLAG_SKIP_FIRST_EMIT) != 0u ? vec3(0.0) : mat.emitted_roughness.xyz;
                L_hit += eval_direct_lighting(rh.cell_id, rh.tri_id, tm, mat, base_rgb, uv, pos, facing, sn, wo, ev, nee_cnt);
                vec3 E_comp = lookup_complement_irradiance(rh.cell_id, rh.tri_id, pos, facing);

                float coat_f = mat.opacity_coat.z;
                float coat_r = mat.opacity_coat.w;
                if (mat.tex0.w >= 0) coat_f *= sample_texture(mat.tex0.w, uv, false).r;
                if (mat.tex1.x >= 0) coat_r *= sample_texture(mat.tex1.x, uv, false).g;
                bool has_coat = coat_f > 0.0;
                bool is_rough = (mat.tex1.z & (MAT_FLAG_ROUGH_LAW | MAT_FLAG_GLTF)) != 0;

                bool narrow_metal = ((tflags & TASK_FLAG_NO_GLOSSY) == 0u) && is_rough &&
                                    (mat.emitted_roughness.w <= 0.30) && (mat.rho_metallic.w > 0.25) &&
                                    (bounce <= 1u) && (stack_top <= 4);
                if (narrow_metal) {
                    Frame3 f_gloss = bolt_frame_about_normal(sn.glossy);
                    float co = max(1e-4, dot(f_gloss.m, wo));
                    BoltRoughPrepared rp = bolt_rough_prepare(mat.rho_metallic.w, base_rgb, mat.emitted_roughness.w, f_gloss, wo);
                    vec3 sp_alb, sc_alb, di_alb;
                    bolt_term_albedos(rp.l, rp.ao, sp_alb, sc_alb, di_alb);
                    float coat_keep = has_coat ? (1.0 - coat_f * bolt_coat_lobe_albedo(coat_r, co)) : 1.0;

                    L_hit += (coat_keep * (sc_alb + di_alb) * BOLT_INV_PI) * E_comp;

                    uint n_gloss = min(4u, uint(BOLT_FLIGHT_STACK_CAP - stack_top));
                    float g1_co = max(1e-6, bolt_smith_g1(co, rp.l.a2));
                    float inv_ng = 1.0 / float(max(1u, n_gloss));
                    for (uint gs = 0u; gs < n_gloss; ++gs) {
                        uint64_t gh = bolt_key_event(ev, uint64_t(1200u + gs));
                        uint gx = gs & 1u;
                        uint gy = (gs >> 1u) & 1u;
                        vec2 ug = vec2(0.5 * (float(gx) + bolt_key_number(gh, PURPOSE_DIRECTION_U)),
                                       0.5 * (float(gy) + bolt_key_number(gh, PURPOSE_DIRECTION_V)));
                        vec3 h = bolt_to_world(f_gloss, bolt_visible_normal(rp.alpha, rp.wo_local, ug));
                        vec3 wi = (2.0 * dot(wo, h)) * h - wo;
                        float ci = dot(f_gloss.m, wi);
                        if (!(ci > 0.0) || !(dot(wi, facing) > 0.0)) continue;
                        float oh = max(0.0, dot(wo, h));
                        vec3 fres = rp.l.metallic * bolt_schlick(rp.l.base, oh) +
                                    (1.0 - rp.l.metallic) * bolt_schlick(rp.l.f0_dielectric, oh);
                        float g2_over_g1 = (4.0 * co * ci * bolt_smith_v(co, ci, rp.l.a2)) / g1_co;
                        vec3 w_spec = throughput * (coat_keep * g2_over_g1 * inv_ng) * fres;
                        if (bolt_max3(w_spec) > 1e-4 && stack_top < BOLT_FLIGHT_STACK_CAP) {
                            stack[stack_top++] = RayTask(
                                pos + ray_eps * facing, bolt_normalize(wi), w_spec,
                                int(rh.tri_id), tm.ids1.y, -1, bounce + 1u,
                                TASK_FLAG_SKIP_FIRST_EMIT | TASK_FLAG_NO_GLOSSY | TASK_FLAG_ONE_NEE);
                        }
                    }
                } else {
                    vec3 dh_alb = surface_dh_albedo(mat, base_rgb, uv, sn, wo);
                    L_hit += (dh_alb * BOLT_INV_PI) * E_comp;
                }

                accum += throughput * L_hit;
                break;
            }
        }
    }
    L_pixel = accum / float(outer_iters);

    if (any(isnan(L_pixel)) || any(isinf(L_pixel))) {
        L_pixel = vec3(0.0);
    }
    L_pixel = max(vec3(0.0), L_pixel);
    write_out_rgb(pixel_idx, L_pixel);
}

#endif  // BOLT_FLIGHT_WAVEFRONT
#endif  // BOLT_FLIGHT_COMMON_GLSL
