// Flight T at the first broad receiver. Visibility and attenuation were applied while
// walking FROM the source. A straight connection from here would cross the turning object.
#ifndef BOLT_CAUSTICS_EVAL_GLSL
#define BOLT_CAUSTICS_EVAL_GLSL

#ifdef BOLT_PROJECT_PLACES
// Compile this file as a compute shader as well as including it in Flight. Both
// paths use the same BRDF, normal maps, geometry and ArrivalPlace evaluation.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "flight_common.glsl"
#else
// 0: no T (dead code, no SSBO loads), 1: projected, 2: per-hit directional places.
layout(constant_id = 0) const uint CAUSTIC_MODE = 0u;
#endif

struct CausticSample {
    vec3 broad;
    uint first;  // 1-based place range, or zero for the field row
};

struct CausticPlace {
    vec4 from_kind;     // 0 = point, 1 = far, 2 = bent
    vec3 strength;
    uint end;  // exclusive end in the first entry of each range
    vec4 at_cdf;
    vec4 turn0;
    vec4 turn1;
    vec4 turn2;
};

layout(std430, set = 0, binding = 31) readonly buffer CausticPlaces { CausticPlace caustic_places[]; };

#ifdef BOLT_PROJECT_PLACES
struct ReceiverPoint {
    uint sample_id;
    uint tri_side;
    vec2 bary;
};
layout(std430, set = 0, binding = 29) readonly buffer Projection { ReceiverPoint points[]; };
layout(std430, set = 0, binding = 30) buffer CausticSamples { CausticSample caustic_samples[]; };
#else
layout(std430, set = 0, binding = 29) readonly buffer CausticTriangles { uvec4 caustic_sides[]; };
layout(std430, set = 0, binding = 30) readonly buffer CausticSamples { CausticSample caustic_samples[]; };

// Filter only the broad term. A directional receiver uses exactly one patch's range,
// never a sum of the ranges of neighbouring patches.
CausticSample sample_caustics(uvec2 side, GpuTriangleMeta tm, vec3 x) {
    uint n = side.y;
    if (n == 1u) return caustic_samples[side.x];
    vec3 d = x - tm.p0_u0.xyz;
    vec3 a = tm.p1_v0.xyz - tm.p0_u0.xyz, b = tm.p2_u1.xyz - tm.p0_u0.xyz;
    vec3 normal = tm.geo_n_v1.xyz;
    vec2 uv = vec2(dot(cross(d, b), normal), dot(cross(a, d), normal)) / (2.0 * tm.n2_area.w);
    vec2 st = clamp(uv * float(n) - vec2(1.0 / 3.0), vec2(0.0), vec2(float(n - 1u)));
    uvec2 ij = uvec2(st);
    ij.y = min(ij.y, n - 1u - ij.x);
    uint i = side.x + ij.x + (ij.y * (2u * n + 1u - ij.y)) / 2u;
    if (ij.x + ij.y == n - 1u) return caustic_samples[i];
    vec2 f = fract(st);
    uint stride = n - ij.y;
    float w = 1.0 - f.x - f.y;
    uint opposite = i;
    if (w < 0.0 && ij.x + ij.y + 2u < n) {
        opposite += stride + 1u;
        f = vec2(1.0) - f.yx;
        w = -w;
    }
    CausticSample p = caustic_samples[opposite], q = caustic_samples[i + 1u], r = caustic_samples[i + stride];
    uint first = w >= max(f.x, f.y) ? p.first : (f.x >= f.y ? q.first : r.first);
    // Do not interpolate a field fallback onto a patch using its directional range.
    if (CAUSTIC_MODE == 2u && (p.first != q.first || p.first != r.first)) {
        return w >= max(f.x, f.y) ? p : (f.x >= f.y ? q : r);
    }
    return CausticSample((max(w, 0.0) * p.broad + f.x * q.broad + f.y * r.broad) / max(1.0, f.x + f.y), first);
}

#endif

// ArrivalPlace::seen_from, direction and spread. The columns of I+hT transport
// curvature. Solve for T * across once, by linearity, instead of all three columns.
float caustic_spread(CausticPlace p, vec3 x, out vec3 wi) {
    wi = p.from_kind.xyz;
    if (p.from_kind.w == 0.0) {
        vec3 way = wi - x;
        float square = dot(way, way);
        if (!(square > 0.0)) return 0.0;
        wi = way * inversesqrt(square);
        return 1.0 / square;
    }
    if (p.from_kind.w == 1.0) return 1.0;
    vec3 d = x - p.at_cdf.xyz;
    float h = dot(d, wi);
    mat3 turn = mat3(p.turn0.xyz, p.turn1.xyz, p.turn2.xyz);
    mat3 step_at = mat3(1.0) + h * turn;
    vec3 bc = cross(step_at[1], step_at[2]);
    float det = dot(step_at[0], bc);
    if (!(det > 0.0)) return 0.0;
    vec3 v = turn * (d - h * wi);
    wi = normalize(wi + vec3(dot(bc, v), dot(cross(step_at[2], step_at[0]), v),
                             dot(cross(step_at[0], step_at[1]), v)) / det);
    return 1.0 / det;
}

vec3 eval_places(CausticSample at, GpuMaterial mat, vec3 base, vec2 uv, vec3 pos, vec3 facing,
                 BoltShadingNormals sn, vec3 wo, uint most, float u) {
    uint begin = at.first - 1u;
    uint end = caustic_places[begin].end;
    bool draw = most > 0u && end - begin > most;
    uint count = draw ? most : end - begin;
    vec3 sum = at.broad;
    for (uint j = 0u; j < count; ++j) {
        // ArrivalPlaces::take, using an upper_bound into the patch's own CDF.
        uint k = begin + j;
        float weight = 1.0;
        if (draw) {
            float target = (float(j) + u) / float(most);
            uint lo = begin, hi = end - 1u;
            while (lo < hi) {
                uint mid = (lo + hi) >> 1u;
                if (target >= caustic_places[mid].at_cdf.w) lo = mid + 1u;
                else hi = mid;
            }
            k = lo;
            float share = caustic_places[k].at_cdf.w - (k == begin ? 0.0 : caustic_places[k - 1u].at_cdf.w);
            if (!(share > 0.0)) continue;
            weight = 1.0 / (float(most) * share);
        }
        CausticPlace p = caustic_places[k];
        vec3 wi;
        float spread = caustic_spread(p, pos, wi);
        float cosine = dot(sn.diffuse, wi);
        if (spread > 0.0 && cosine > 0.0 && dot(facing, wi) > 0.0) {
            vec3 f = eval_surface_brdf(mat, base, uv, facing, sn, wo, wi);
            sum += (weight * spread * cosine) * f * p.strength;
        }
    }
    return sum;
}

#ifdef BOLT_PROJECT_PLACES
layout(local_size_x = 64) in;
void main() {
    uint k = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 64u;
    if (k >= uint(points.length())) return;
    ReceiverPoint p = points[k];
    GpuTriangleMeta tm = tris[p.tri_side >> 1u];
    GpuMaterial mat = mats[tm.ids0.x];
    vec3 b = vec3(1.0 - p.bary.x - p.bary.y, p.bary);
    vec3 pos = b.x * tm.p0_u0.xyz + b.y * tm.p1_v0.xyz + b.z * tm.p2_u1.xyz;
    vec3 n = (p.tri_side & 1u) == 0u ? tm.geo_n_v1.xyz : -tm.geo_n_v1.xyz;
    vec2 uv = tri_uv_at(tm, b);
    vec3 base = tri_base_colour(tm, mat, uv);
    BoltShadingNormals sn = tri_shading_normals(tm, mat, n, b, uv, n);
    // Sum every place once. Exact for Lambertian receivers at each site. The
    // projected approximation to a glossy receiver is its normal-view response.
    CausticSample at = caustic_samples[p.sample_id];
    caustic_samples[p.sample_id].broad = eval_places(at, mat, base, uv, pos, n, sn, n, 0u, 0.0);
}
#else
vec3 eval_caustics(uint tri, GpuTriangleMeta tm, GpuMaterial mat, vec3 base, vec2 uv,
                   vec3 pos, vec3 facing, BoltShadingNormals sn, vec3 wo, uint64_t ev) {
    uvec4 sides = caustic_sides[tri];
    uvec2 side = dot(facing, tm.geo_n_v1.xyz) > 0.0 ? sides.xy : sides.zw;
    if (side.y == 0u) return vec3(0.0);
    CausticSample at = sample_caustics(side, tm, pos);
    if (CAUSTIC_MODE == 1u || at.first == 0u) return at.broad;

    return eval_places(at, mat, base, uv, pos, facing, sn, wo, pc.flags >> 16u,
                       bolt_key_number(ev, 3203UL));  // PURPOSE_PLACE
}
#endif
#endif
