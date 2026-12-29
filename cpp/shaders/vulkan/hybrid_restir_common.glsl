#ifndef BOLT_HYBRID_RESTIR_COMMON
#define BOLT_HYBRID_RESTIR_COMMON
#include "common.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
layout(constant_id = 0) const bool opaque_scene = false;
layout(constant_id = 1) const bool plain_diffuse = false;
layout(binding = 0) uniform accelerationStructureEXT scene_tlas;
layout(binding = 1, rgba32ui) uniform readonly uimage2D vis_img;
layout(std430, binding = 2) readonly buffer Info { GpuSceneInfo info; };
layout(std430, binding = 3) readonly buffer Triangles { GpuTriangleMeta tris[]; };
layout(std430, binding = 4) readonly buffer Materials { GpuMaterial mats[]; };
layout(std430, binding = 5) readonly buffer Textures { GpuTextureDesc texs[]; };
layout(std430, binding = 6) readonly buffer Texels { uint texels[]; };
layout(std430, binding = 7) readonly buffer Srgb { float lut[]; };
layout(std430, binding = 8) readonly buffer Rough { float rough[]; };
layout(std430, binding = 9) readonly buffer Offsets { int offsets[]; };

#define BOLT_ROUGH_TABLE_AT(i) rough[i]
#define BOLT_SRGB_LUT_AT(i) lut[i]
#include "material_eval.glsl"

struct Light {
    vec3 origin; float inner;
    vec3 edge_u; float outer;
    vec3 edge_v; float pmf;
    vec3 normal; int triangle;
    vec3 energy; uint two_sided;
};
struct Alias { float threshold; uint other; };

// Retain exact raster coordinates in 16 bytes. Deferred passes reconstruct
// position and camera-space depth instead of loading a second vector.
struct PackedHit {
    vec2 bary; uint tri; uint shading_normal;
};
struct Hit {
    vec3 pos; uint tri;
    vec2 bary; float z; uint shading_normal;
};
struct Reservoir {
    vec2 uv; uint light; uint M;
    float W;              // unshadowed inverse density, retained for transfer to another receiver
    float visible_W;      // zero when occluded, negative if visibility is pending
    float target;
    float balance;        // geometric proxy at this receiver
};
layout(std430, binding = 10) readonly buffer Lights { Light lights[]; };
layout(std430, binding = 11) readonly buffer Aliases { Alias aliases[]; };
layout(std430, binding = 12) readonly buffer OldHits { PackedHit old_hits[]; };
layout(std430, binding = 13) buffer Hits { PackedHit hits[]; };
layout(std430, binding = 14) buffer Initial { Reservoir initial[]; };
layout(std430, binding = 15) buffer Previous { Reservoir previous[]; };
layout(std430, binding = 16) buffer Temporal { Reservoir temporal[]; };
layout(std430, binding = 17) buffer Spatial { Reservoir spatial[]; };
layout(std430, binding = 18) writeonly buffer Direct { float direct_rgb[]; };
layout(std430, binding = 19) readonly buffer PreviousCamera { GpuCamera prev_camera; };

layout(push_constant) uniform Restir {
    GpuCamera cam;
    uint frame, seed, light_count, candidates;
    uint max_history, neighbors, spatial_passes, iteration;
    float radius, scale;
    uint use_temporal, test_neighbors;
} pc;

uint index_of(uvec2 p) { return p.y * pc.cam.dims.x + p.x; }
float luminance(vec3 v) { return dot(v, vec3(0.2126, 1.0 - 0.2126 - 0.0722, 0.0722)); }

// PCG RXS-M-XS, with disjoint seeds for initial, temporal, spatial and replacement draws.
uint mix_bits(uint x) {
    uint w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (w >> 22u) ^ w;
}
uint stream(uint pixel, uint pass) {
    return mix_bits(pixel * 747796405u + mix_bits(pc.seed + pc.frame * 2891336453u + pass * 1013904223u));
}
float random01(inout uint state) {
    state = state * 747796405u + 2891336453u;
    return float(mix_bits(state) >> 8u) * (1.0 / 16777216.0);
}
vec2 random2(inout uint state) {
    float x = random01(state);
    return vec2(x, random01(state));
}

vec4 texel(int id, vec2 uv, bool linear) {
    GpuTextureDesc desc = texs[id];
    BoltTextureTaps t = bolt_texture_taps(desc, uv);
    return bolt_combine_taps(desc, linear, t,
        BOLT_TEXEL_WORD_AT(desc, texels, t.i00), BOLT_TEXEL_WORD_AT(desc, texels, t.i10),
        BOLT_TEXEL_WORD_AT(desc, texels, t.i01), BOLT_TEXEL_WORD_AT(desc, texels, t.i11));
}
vec3 bary3(vec2 b) { return vec3(1.0 - b.x - b.y, b); }
vec2 uv0(GpuTriangleMeta t) { return vec2(t.p0_u0.w, t.p1_v0.w); }
vec2 uv1(GpuTriangleMeta t) { return vec2(t.p2_u1.w, t.geo_n_v1.w); }
vec2 uv2(GpuTriangleMeta t) { return vec2(t.n0_u2.w, t.n1_v2.w); }
vec2 interpolate_uv(GpuTriangleMeta t, vec3 b) { return b.x * uv0(t) + b.y * uv1(t) + b.z * uv2(t); }

float coverage(uint tri, vec2 bary) {
    GpuTriangleMeta t = tris[tri];
    GpuMaterial m = mats[t.ids0.x];
    if (m.tex1.y == BOLT_ALPHA_OPAQUE) return 1.0;
    float a = m.tex0.z < 0 ? 1.0 : texel(m.tex0.z, interpolate_uv(t, bary3(bary)), false).a;
    return bolt_coverage(m, a);
}

Hit unpack_hit(PackedHit p, GpuCamera cam) {
    Hit h = Hit(vec3(0), p.tri, p.bary, 0.0, p.shading_normal);
    if (p.tri == BOLT_INVALID_ID) return h;
    GpuTriangleMeta t = tris[p.tri];
    vec3 b = bary3(p.bary);
    h.pos = b.x * t.p0_u0.xyz + b.y * t.p1_v0.xyz + b.z * t.p2_u1.xyz;
    h.z = dot(h.pos - cam.eye_tanx.xyz, cam.forward_tany.xyz);
    return h;
}

PackedHit camera_hit(uvec2 pixel) {
    PackedHit h = PackedHit(vec2(0), BOLT_INVALID_ID, 0u);
    if (pc.light_count == 0u) return h;
    uvec4 v = imageLoad(vis_img, ivec2(pixel));
    if (v.y >= info.counts0.x) return h;
    uint tri = v.y;
    vec2 bary = uintBitsToFloat(v.zw);
    vec3 dir = bolt_camera_ray_dir(pc.cam, pixel.x, pixel.y, 0.5, 0.5);
    // The classic camera pass writes the nearest triangle without an alpha test.
    // Resolve cutouts only for these pixels, separately from the shadow-ray budget.
    if (!opaque_scene && coverage(tri, bary) == 0.0) {
        rayQueryEXT q;
        float z = dot(dir, pc.cam.forward_tany.xyz);
        rayQueryInitializeEXT(q, scene_tlas, gl_RayFlagsNoOpaqueEXT, 0xff, pc.cam.eye_tanx.xyz,
                              pc.cam.right_znear.w / z, dir, pc.cam.up_zfar.w / z);
        while (rayQueryProceedEXT(q)) {
            uint id = uint(offsets[rayQueryGetIntersectionInstanceCustomIndexEXT(q, false)]) +
                      rayQueryGetIntersectionPrimitiveIndexEXT(q, false);
            if (id != tri && coverage(id, rayQueryGetIntersectionBarycentricsEXT(q, false)) > 0.0)
                rayQueryConfirmIntersectionEXT(q);
        }
        if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) return h;
        tri = uint(offsets[rayQueryGetIntersectionInstanceCustomIndexEXT(q, true)]) +
              rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
        bary = rayQueryGetIntersectionBarycentricsEXT(q, true);
    }
    GpuTriangleMeta t = tris[tri];
    if (dot(dir, t.geo_n_v1.xyz) > 0.0 && (t.ids0.z & TRI_FLAG_TWO_SIDED) == 0) return h;
    if ((mats[t.ids0.x].tex1.z & (MAT_FLAG_MIRROR | MAT_FLAG_SMOOTH_GLASS)) != 0) return h;
    h.tri = tri;
    h.bary = bary;
    return h;
}

struct Surface {
    vec3 p, ng, wo, albedo;
    BoltShadingNormals n;
    float metallic, roughness, coat, coat_rough;
    bool glossy;
    int plane;
    uint tri;
};

vec3 facing(Hit h, vec3 eye) {
    vec3 n = tris[h.tri].geo_n_v1.xyz;
    return dot(n, eye - h.pos) < 0.0 ? -n : n;
}

Surface surface_at(Hit h, uvec2 pixel) {
    GpuTriangleMeta t = tris[h.tri];
    GpuMaterial m = mats[t.ids0.x];
    vec3 b = bary3(h.bary);
    vec2 uv = interpolate_uv(t, b);
    vec3 n = t.geo_n_v1.xyz;
    if ((t.ids0.z & TRI_FLAG_SMOOTH) != 0) {
        vec3 s = b.x * t.n0_u2.xyz + b.y * t.n1_v2.xyz + b.z * t.n2_area.xyz;
        if (dot(s, s) > 1e-12) n = normalize(s);
    }
    if (!plain_diffuse && m.tex0.y >= 0) {
        vec4 tangent = b.x * t.t0_tw0 + b.y * t.t1_tw1 + b.z * t.t2_tw2;
        BoltTangentFrame tf = bolt_tangent_frame(n, tangent.xyz, tangent.w, t.p0_u0.xyz,
            t.p1_v0.xyz, t.p2_u1.xyz, uv0(t), uv1(t), uv2(t));
        n = bolt_mapped_normal(tf, texel(m.tex0.y, uv, false).rgb, m.normal_trans.x);
    }
    Surface s;
    s.p = h.pos;
    s.tri = h.tri;
    s.plane = t.ids1.y;
    s.wo = -bolt_camera_ray_dir(pc.cam, pixel.x, pixel.y, 0.5, 0.5);
    s.ng = facing(h, pc.cam.eye_tanx.xyz);
    s.n = bolt_shading_normals(s.ng, n, s.wo);
    s.albedo = m.rho_metallic.rgb;
    if (!plain_diffuse && m.tex0.x >= 0) s.albedo *= texel(m.tex0.x, uv, true).rgb;
    s.metallic = m.rho_metallic.w;
    s.roughness = m.emitted_roughness.w;
    s.glossy = (m.tex1.z & (MAT_FLAG_ROUGH_LAW | MAT_FLAG_GLTF)) != 0;
    s.coat = m.opacity_coat.z;
    s.coat_rough = m.opacity_coat.w;
    if (!plain_diffuse && m.tex0.w >= 0) s.coat *= texel(m.tex0.w, uv, false).r;
    if (!plain_diffuse && m.tex1.x >= 0) s.coat_rough *= texel(m.tex1.x, uv, false).g;
    return s;
}

vec3 brdf(Surface s, vec3 wi) {
    if (plain_diffuse) return bolt_lambert_eval(s.albedo, s.n.diffuse, wi);
    if (s.coat > 0.0)
        return bolt_coat_eval(s.coat, s.coat_rough, s.glossy, s.metallic, s.roughness, s.albedo,
                              bolt_frame_about_normal(s.n.glossy), s.wo, wi).f;
    if (s.glossy)
        return bolt_rough_eval(s.metallic, s.roughness, s.albedo,
                               bolt_frame_about_normal(s.n.glossy), s.wo, wi).f;
    return bolt_lambert_eval(s.albedo, s.n.diffuse, wi);
}

vec3 light_position(Light l, vec2 uv) {
    return l.origin + uv.x * l.edge_u + uv.y * l.edge_v;
}

// Only the endpoints and exclusion IDs are needed during traversal.
float visibility(vec3 origin, uint receiver, int plane, vec3 endpoint, int emitter) {
    vec3 d = endpoint - origin;
    float r = length(d);
    float eps = max(1e-6, 1e-6 * info.aabb_min_radius.w);
    if (r <= 2.0 * eps) return 1.0;
    // The open segment ends one scene epsilon before the sampled light.
    vec3 dir = d / r;
    float max_t = r - eps;
    rayQueryEXT q;
    if (opaque_scene) {
        rayQueryInitializeEXT(q, scene_tlas, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                              0xff, origin, eps, dir, max_t);
        while (rayQueryProceedEXT(q)) {}
        if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) return 1.0;
        uint id = uint(offsets[rayQueryGetIntersectionInstanceCustomIndexEXT(q, true)]) +
                  rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
        if (id != receiver && int(id) != emitter && (plane < 0 || tris[id].ids1.y != plane)) return 0.0;
        // A grazing self-intersection may have hidden a real blocker.
    }
    rayQueryInitializeEXT(q, scene_tlas, gl_RayFlagsNoOpaqueEXT, 0xff, origin, eps, dir, max_t);
    float tr = 1.0;
    while (rayQueryProceedEXT(q)) {
        uint i = uint(offsets[rayQueryGetIntersectionInstanceCustomIndexEXT(q, false)]) +
                 rayQueryGetIntersectionPrimitiveIndexEXT(q, false);
        if (i == receiver || int(i) == emitter || (plane >= 0 && tris[i].ids1.y == plane)) continue;
        if (opaque_scene) return 0.0;
        tr *= 1.0 - coverage(i, rayQueryGetIntersectionBarycentricsEXT(q, false));
        if (tr == 0.0) return 0.0;
    }
    return tr;
}

float geometry(Light l, vec3 d, out vec3 wi) {
    float r2 = dot(d, d);
    wi = d * inversesqrt(max(r2, 1e-30));
    if (r2 == 0.0) return 0.0;
    float a = 1.0;
    if (l.triangle >= 0) {
        a = -dot(l.normal, wi);
        a = l.two_sided != 0u ? abs(a) : max(a, 0.0);
    } else if (l.triangle == -2) {
        a = bolt_spot_cone_law(l.inner, l.outer, -dot(l.edge_u, wi));
    }
    return a / r2;
}

// Proxy for balance MIS. It has the same support as the defensive target below,
// including across the edge of a spot cone and the back of a one-sided emitter.
float balance_at(Light l, vec3 y, Hit h, vec3 eye) {
    vec3 wi;
    float g = geometry(l, y - h.pos, wi);
    return g * max(0.0, dot(facing(h, eye), wi));
}

vec3 contribution(Surface s, Light l, vec2 uv, out float balance) {
    vec3 wi;
    float g = geometry(l, light_position(l, uv) - s.p, wi);
    balance = g * max(0.0, dot(s.ng, wi));
    float c = dot(s.n.diffuse, wi);
    if (balance <= 0.0 || c <= 0.0) return vec3(0);
    return (g * c) * l.energy * brdf(s, wi);
}

float target_at(Surface s, Light l, vec2 uv, out float balance) {
    vec3 value = contribution(s, l, uv, balance);
    // Positive even for black texels and out-of-lobe directions on the lit geometric hemisphere.
    // The extra proposal density cancels in W and never adds light to the image.
    return luminance(value) + 0.001 * luminance(l.energy) * balance;
}

Reservoir empty_res(uint count) {
    return Reservoir(vec2(0), BOLT_INVALID_ID, count, 0.0, 0.0, 0.0, 0.0);
}

bool similar(Hit center, Hit other, float z) {
    if (other.tri == BOLT_INVALID_ID || abs(other.z - z) > 0.05 * z) return false;
    vec3 n = normalize(unpackSnorm4x8(center.shading_normal).xyz);
    vec3 m = normalize(unpackSnorm4x8(other.shading_normal).xyz);
    return dot(n, m) >= 0.90 && tris[center.tri].ids0.x == tris[other.tri].ids0.x;
}

// At a fixed light sample y the MIS partition is M_j b_j(y) / sum_k M_k b_k(y).
// RIS draws a source with weight M_j W_j target_x(y_j) f_j. Undo f_j on the
// winner. Its only purpose is to reduce the probability of large transfer ratios.
// Never gate the source set (including zero-weight draws) on sampled visibility.
struct Merge {
    Reservoir selected;
    float sum, correction, transmission;
};
Merge start_merge(Reservoir r) {
    float tr = r.visible_W < 0.0 ? -1.0 : (r.W > 0.0 ? r.visible_W / r.W : 0.0);
    return Merge(r, float(r.M) * r.W * r.target, r.balance, tr);
}
void merge_source(inout Merge m, Surface s, Reservoir src, float coin, bool test_visibility) {
    m.selected.M += src.M;
    if (src.W <= 0.0) return;
    Light l = lights[src.light];
    float b;
    float p = target_at(s, l, src.uv, b);
    if (p <= 0.0) return;
    float tr = test_visibility ? visibility(s.p, s.tri, s.plane, light_position(l, src.uv), l.triangle) : -1.0;
    float f = min(1.0, src.balance / b);
    if (test_visibility) f *= 0.05 + 0.95 * tr;
    float weight = float(src.M) * src.W * p * f;
    m.sum += weight;
    if (coin * m.sum < weight) {
        m.selected.light = src.light;
        m.selected.uv = src.uv;
        m.selected.target = p;
        m.selected.balance = b;
        m.correction = src.balance / f;
        m.transmission = tr;
    }
}
Reservoir finish_merge(Merge m, float denominator) {
    Reservoir r = m.selected;
    if (m.sum <= 0.0) return empty_res(r.M);
    r.W = (m.sum / r.target) * (m.correction / denominator);
    r.visible_W = m.transmission < 0.0 ? -1.0 : r.W * m.transmission;
    return r;
}
#endif
