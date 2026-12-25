// Pluma's material and analytical-lamp laws in clean GLSL 460, ported line for line from the
// single-precision CPU laws (cpp/src/material/{gltf,dielectric,clearcoat,opacity,shading,
// normal_map}.cpp, cpp/include/bolt/material/ggx.hpp, cpp/include/bolt/core/{squares,frame}.hpp,
// cpp/src/pathtracer/lamp_light.cpp) and cross-checked with device_programs.cu.
//
// Designed to be #include'd directly by flight_read.comp and other compute shaders:
//   #version 460
//   #extension GL_GOOGLE_include_directive : require
//   #define BOLT_ROUGH_TABLE_AT(i) rough_tables[i]   // optional: read from your own SSBO
//   #include "material_eval.glsl"                    // brings in common.glsl itself
//
// All directions `wo` (toward the viewer) and `wi` (toward the light) are unit vectors; `side`
// is a Frame3 whose `m` is the normal of the side met facing the line. `wi` is an outgoing
// direction away from the surface (same convention as bolt/material/gltf.hpp). Microfacet and
// table-interpolation helpers use GLSL `precise` so div/sqrt are IEEE fp32 and FMA contraction is
// suppressed on contributing expressions, matching CPU `-ffp-contract=off` single precision.
//
// GpuMaterial field mapping (common.glsl / bolt/vulkan/scene_gpu.hpp):
//   rho_metallic       = (rho.r, rho.g, rho.b, metallic)
//   emitted_roughness  = (emitted.r, emitted.g, emitted.b, roughness)
//   attenuation_ior    = (sigma.r, sigma.g, sigma.b, ior)
//   opacity_coat       = (opacity_cutoff, opacity_factor, coat_factor, coat_roughness)
//   normal_trans       = (normal_scale, transmission, pad, pad)
//   tex0               = (base_tex, normal_tex, opacity_tex, coat_factor_tex)
//   tex1               = (coat_roughness_tex, opacity_mode, flags, pad)
//
// 48-node rough GGX tables layout (exact match to bolt::rough_table_data(), gltf.hpp / gltf.cpp):
//   Nodes: NODES = 48. Node (i, j) is at cosine mu = (i / 47)^2 and roughness r = (j / 47)^2
//   (column i = cosine node, row j = roughness node). Packed float array of 7056 floats:
//     offset    0 .. 2303 : A1[48*48]         index j*48 + i, albedo for F = 1
//     offset 2304 .. 4607 : A5[48*48]         index j*48 + i, part weighted (1 - o.h)^5
//     offset 4608 .. 4655 : mean1[48]         2 integral A1 mu dmu by roughness node
//     offset 4656 .. 4703 : mean5[48]         2 integral A5 mu dmu by roughness node
//     offset 4704 .. 7007 : cumulative[48*48] scatter CDF at s = i / 47 (integral of 4(1-A1)s^3 ds)
//     offset 7008 .. 7055 : total[48]         scatter CDF normaliser at roughness nodes
//   Total: 7056 floats (28224 bytes). Constants BOLT_ROUGH_OFF_* and BOLT_ROUGH_TABLE_FLOATS below.
//   (Packing for GpuScene.rough_tables: concatenate a1, a5, mean1, mean5, cumulative, total in
//    this exact order.)
//
// Rough-table lookup is decoupled from buffer bindings through macro BOLT_ROUGH_TABLE_AT(i):
//   - Define BOLT_ROUGH_TABLE_AT(i) before including this file to read entry i from any SSBO
//     array or local/global array, e.g. `#define BOLT_ROUGH_TABLE_AT(i) rough.data[i]`.
//   - Otherwise this header declares `bolt_rough_tables.values[]` (readonly std430 buffer) at
//     set = BOLT_ROUGH_SET (default 0), binding = BOLT_ROUGH_BINDING (default 7), and uses it.
//
// Texture helpers are binding-free: bolt_texture_taps computes wrapped integer texel positions
// and filter weights; fetch the words from your own uint SSBO via bolt_texel_word_index (or
// macro BOLT_TEXEL_WORD_AT(desc, texel_words, ij)) and combine with bolt_combine_taps.
// Optional macro hook:
//   BOLT_SRGB_LUT_AT(code): if defined before include, bolt_decode_texel reads sRGB entry `code`
//   through it (e.g. `#define BOLT_SRGB_LUT_AT(c) srgb_lut[c]`); default uses the sRGB formula.

#ifndef BOLT_VK_MATERIAL_EVAL_GLSL
#define BOLT_VK_MATERIAL_EVAL_GLSL

#include "common.glsl"

#ifndef BOLT_ROUGH_ALPHA_MIN
#define BOLT_ROUGH_ALPHA_MIN 1e-4
#endif

const int BOLT_ROUGH_NODES = 48;
const float BOLT_ROUGH_F0_DIELECTRIC = 0.04;

// Offsets (in floats) of the six arrays inside the packed 7056-float rough_tables block.
const int BOLT_ROUGH_OFF_A1 = 0;
const int BOLT_ROUGH_OFF_A5 = 2304;          // 48*48
const int BOLT_ROUGH_OFF_MEAN1 = 4608;       // 2*48*48
const int BOLT_ROUGH_OFF_MEAN5 = 4656;       // 2*48*48 + 48
const int BOLT_ROUGH_OFF_CUMULATIVE = 4704;  // 2*48*48 + 2*48
const int BOLT_ROUGH_OFF_TOTAL = 7008;       // 3*48*48 + 2*48
const int BOLT_ROUGH_TABLE_FLOATS = 7056;    // 3*48*48 + 3*48

// Shading-normals defaults of bolt::numerics() under single precision (numerics.cpp).
const float BOLT_SHADING_BEND_COSINE = 1e-2;
const float BOLT_SHADING_RAISE_HEIGHT = 1e-2;
const float BOLT_SHADING_RAISE_FRACTION = 0.9;

// Finite stand-in for an infinite lamp distance (matches device_programs.cu's INFINITE).
const float BOLT_LAMP_DISTANCE_INF = 3.0e38;

// AlphaMode values (cpp/include/bolt/material/opacity.hpp).
const int BOLT_ALPHA_OPAQUE = 0;
const int BOLT_ALPHA_MASK = 1;
const int BOLT_ALPHA_BLEND = 2;

#ifndef BOLT_ROUGH_TABLE_AT
#ifndef BOLT_ROUGH_SET
#define BOLT_ROUGH_SET 0
#endif
#ifndef BOLT_ROUGH_BINDING
#define BOLT_ROUGH_BINDING 7
#endif
layout(std430, set = BOLT_ROUGH_SET, binding = BOLT_ROUGH_BINDING) readonly buffer BoltRoughTables {
    float values[];
} bolt_rough_tables;
#define BOLT_ROUGH_TABLE_AT(i) bolt_rough_tables.values[i]
#endif

struct Frame3 {
    vec3 t1;
    vec3 t2;
    vec3 m;
};

struct BoltTangentFrame {
    vec3 t;
    vec3 b;
    vec3 n;
    bool valid;
};

struct BoltShadingNormals {
    vec3 diffuse;
    vec3 glossy;
};

// Matches bolt::LawResponse (f = sum of reflected and diffuse for the rough law; for the
// coat laws `f` and `pdf` carry the coated response, as in bolt::coated_response).
struct BoltLawResponse {
    vec3 f;
    vec3 reflected;
    vec3 diffuse;
    float pdf;
};

// Matches bolt::LawSample (`dir` = bolt::LawSample::direction).
struct BoltLawSample {
    vec3 dir;
    vec3 weight;
    float pdf;
};

struct BoltDielectricInterface {
    float fresnel;
    bool total;
    vec3 reflected;
    vec3 refracted;
};

struct BoltGlassBranch {
    vec3 direction;
    vec3 weight;
    bool inside;
};

// Matches bolt::LampDraw (lamp_light.hpp); `distance` uses BOLT_LAMP_DISTANCE_INF for infinity.
struct BoltLampDraw {
    vec3 direction;
    float distance;
    vec3 value;
    float pdf;
};

struct BoltTextureTaps {
    ivec2 i00;
    ivec2 i10;
    ivec2 i01;
    ivec2 i11;
    vec4 w;  // (w00, w10, w01, w11); (1, 0, 0, 0) for nearest
};

// ---------------------------------------------------------------------------------------------
// Basic arithmetic, frames and side normals
// ---------------------------------------------------------------------------------------------

float bolt_max3(vec3 v) {
    return max(v.x, max(v.y, v.z));
}

// Matches bolt::normalize ((1 / sqrt(dot)) * v) with CPU fp32 op order and no FMA contraction.
precise vec3 bolt_normalize(vec3 v) {
    precise float l2 = (v.x * v.x + v.y * v.y) + v.z * v.z;
    return (1.0 / sqrt(l2)) * v;
}

Frame3 bolt_frame(vec3 t1, vec3 t2, vec3 m) {
    return Frame3(t1, t2, m);
}

// Frame of the side met: `front` itself, or the right-handed frame with reversed normal m, t2.
Frame3 bolt_side_frame(Frame3 front, bool back) {
    return back ? Frame3(front.t1, -front.t2, -front.m) : front;
}

Frame3 side_frame(Frame3 front, bool back) {
    return bolt_side_frame(front, back);
}

// A frame whose normal is n (bolt::frame_about_normal, shading.cpp).
Frame3 bolt_frame_about_normal(vec3 n) {
    vec3 helper = abs(n.x) < 0.5 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    precise vec3 c = cross(helper, n);
    vec3 t1 = bolt_normalize(c);
    return Frame3(t1, cross(n, t1), n);
}

Frame3 bolt_frame_about(vec3 n) {
    return bolt_frame_about_normal(n);
}

vec3 bolt_to_world(Frame3 f, vec3 v) {
    return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
}

vec3 bolt_to_local(Frame3 f, vec3 v) {
    return vec3(dot(v, f.t1), dot(v, f.t2), dot(v, f.m));
}

bool bolt_same_side(vec3 n_g, vec3 n_lobe, vec3 w) {
    return (dot(w, n_g) > 0.0) == (dot(w, n_lobe) > 0.0);
}

// ---------------------------------------------------------------------------------------------
// Tangent-space normal maps and shading normals (material/normal_map.cpp, shading.cpp)
// ---------------------------------------------------------------------------------------------

BoltTangentFrame bolt_tangent_frame(vec3 n, vec3 tangent, float sign_t,
                                    vec3 p0, vec3 p1, vec3 p2,
                                    vec2 uv0, vec2 uv1, vec2 uv2) {
    BoltTangentFrame f = BoltTangentFrame(vec3(0.0), vec3(0.0), n, false);
    vec3 t;
    float handed = 1.0;
    if (dot(tangent, tangent) > 0.0) {
        t = tangent;
        handed = sign_t < 0.0 ? -1.0 : 1.0;
    } else {
        vec3 e1 = p1 - p0;
        vec3 e2 = p2 - p0;
        vec2 d1 = uv1 - uv0;
        vec2 d2 = uv2 - uv0;
        float det = d1.x * d2.y - d2.x * d1.y;
        if (det == 0.0) {
            return f;
        }
        t = (1.0 / det) * (d2.y * e1 - d1.y * e2);
        vec3 up = (-1.0 / det) * (-d2.x * e1 + d1.x * e2);
        vec3 across = cross(n, t - dot(n, t) * n);
        handed = dot(across, up) < 0.0 ? -1.0 : 1.0;
    }
    vec3 along = t - dot(n, t) * n;
    float l2 = dot(along, along);
    if (!(l2 > 0.0)) {
        return f;
    }
    f.t = (1.0 / sqrt(l2)) * along;
    f.b = handed * cross(n, f.t);
    f.valid = true;
    return f;
}

// `texel` is the linear rgb of the normal texture in [0, 1] (c / 255, NOT sRGB-decoded).
vec3 bolt_mapped_normal(BoltTangentFrame frame, vec3 texel, float scale) {
    if (!frame.valid) {
        return frame.n;
    }
    float x = (2.0 * texel.x - 1.0) * scale;
    float y = (2.0 * texel.y - 1.0) * scale;
    float z = 2.0 * texel.z - 1.0;
    if (x == 0.0 && y == 0.0) {
        return z > 0.0 ? frame.n : (z < 0.0 ? -frame.n : frame.n);
    }
    vec3 v = x * frame.t + y * frame.b + z * frame.n;
    float l2 = dot(v, v);
    return l2 > 0.0 ? (1.0 / sqrt(l2)) * v : frame.n;
}

vec3 bolt_apply_normal_map(BoltTangentFrame frame, vec3 texel_rgb, float scale) {
    return bolt_mapped_normal(frame, texel_rgb, scale);
}

vec3 bolt_apply_normal_map(vec3 n, vec3 tangent, float sign_t,
                           vec3 p0, vec3 p1, vec3 p2,
                           vec2 uv0, vec2 uv1, vec2 uv2, vec3 texel_rgb, float scale) {
    return bolt_mapped_normal(bolt_tangent_frame(n, tangent, sign_t, p0, p1, p2, uv0, uv1, uv2),
                              texel_rgb, scale);
}

vec3 apply_normal_map(BoltTangentFrame frame, vec3 texel_rgb, float scale) {
    return bolt_mapped_normal(frame, texel_rgb, scale);
}

vec3 apply_normal_map(vec3 n, vec3 tangent, float sign_t,
                      vec3 p0, vec3 p1, vec3 p2,
                      vec2 uv0, vec2 uv1, vec2 uv2, vec3 texel_rgb, float scale) {
    return bolt_apply_normal_map(n, tangent, sign_t, p0, p1, p2, uv0, uv1, uv2, texel_rgb, scale);
}

vec3 bolt_raise_normal(vec3 n_g, vec3 n, vec3 wo, float raise_fraction, float raise_height) {
    float iz = dot(wo, n_g);
    float t = min(raise_fraction * iz, raise_height);
    vec3 r = (2.0 * dot(n, wo)) * n - wo;
    if (dot(r, n_g) >= t) {
        return n;
    }
    vec3 across = n - dot(n, n_g) * n_g;
    float len = length(across);
    if (!(len > 0.0)) {
        return n;
    }
    vec3 x = (1.0 / len) * across;
    float ix = dot(wo, x);
    float a = ix * ix + iz * iz;
    float b = 2.0 * (a + iz * t);
    float root = 2.0 * abs(ix) * sqrt(max(0.0, a - t * t));
    float nz2 = ix >= 0.0 ? (b - root) / (4.0 * a) : (b + root) / (4.0 * a);
    float nz = sqrt(max(0.0, nz2));
    float nx = sqrt(max(0.0, 1.0 - nz2));
    return bolt_normalize(nx * x + nz * n_g);
}

BoltShadingNormals bolt_shading_normals(vec3 n_g, vec3 n_s, vec3 wo,
                                        float bend, float raise_fraction, float raise_height) {
    vec3 n = dot(n_s, n_g) < 0.0 ? -n_s : n_s;
    float cos_o = dot(wo, n);
    if (cos_o < 0.0) {
        vec3 q = bolt_normalize(n - cos_o * wo);
        n = bolt_normalize(bend * wo + sqrt(1.0 - bend * bend) * q);
    }
    return BoltShadingNormals(n, bolt_raise_normal(n_g, n, wo, raise_fraction, raise_height));
}

BoltShadingNormals bolt_shading_normals(vec3 n_g, vec3 n_s, vec3 wo) {
    return bolt_shading_normals(n_g, n_s, wo, BOLT_SHADING_BEND_COSINE,
                                BOLT_SHADING_RAISE_FRACTION, BOLT_SHADING_RAISE_HEIGHT);
}

// ---------------------------------------------------------------------------------------------
// Textures: sRGB, wrap modes, RGBA8 texels and nearest/bilinear filtering (scene/texture.cpp,
// pathtracer/point_data.cpp)
// -----------------------------------------------------------------------------

float bolt_srgb_to_linear(float c) {
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

float bolt_srgb_to_linear_code(int code) {
    return bolt_srgb_to_linear(float(clamp(code, 0, 255)) / 255.0);
}

#ifndef BOLT_SRGB_LUT_AT
#define BOLT_SRGB_LUT_AT(code) bolt_srgb_to_linear_code(code)
#endif

// Wrap mode: 0 repeat, 1 clamp, 2 mirror (GpuTextureDesc.mode.x / mode.y).
// Uses C++-style remainder i - (i/n)*n (OpSDiv rounds toward zero) because GLSL integer `%`
// on negative operands is undefined and lowers to unsigned modulo on Vulkan.
int bolt_wrap_coord(int i, int n, int mode) {
    if (mode == 1) {
        return i < 0 ? 0 : (i >= n ? n - 1 : i);
    }
    if (mode == 2) {
        int period = 2 * n;
        int m = i - (i / period) * period;
        m = m < 0 ? m + period : m;
        return m < n ? m : period - 1 - m;
    }
    int m = i - (i / n) * n;
    return m < 0 ? m + n : m;
}

// Decodes one packed RGBA8 word (b0 in bits 0..7 .. b3 in bits 24..31). Alpha is never
// sRGB-decoded; grey (channels < 3) is replicated into rgb; alpha is 1 unless channels is 4
// (then b3) or 2 (then b1).
vec4 bolt_decode_texel(uint word, int channels, bool linear) {
    int b0 = int(word & 255u);
    int b1 = int((word >> 8) & 255u);
    int b2 = int((word >> 16) & 255u);
    int b3 = int((word >> 24) & 255u);
    float a = channels == 4 ? float(b3) / 255.0 : (channels == 2 ? float(b1) / 255.0 : 1.0);
    if (channels < 3) {
        float g = linear ? BOLT_SRGB_LUT_AT(b0) : float(b0) / 255.0;
        return vec4(g, g, g, a);
    }
    if (linear) {
        return vec4(BOLT_SRGB_LUT_AT(b0), BOLT_SRGB_LUT_AT(b1), BOLT_SRGB_LUT_AT(b2), a);
    }
    return vec4(float(b0) / 255.0, float(b1) / 255.0, float(b2) / 255.0, a);
}

// Linear uint-word index into the packed texels array for already-wrapped coordinates ij
// (texel_offset_lo in desc.dim.w + y * width + x).
uint bolt_texel_word_index(GpuTextureDesc desc, ivec2 wrapped_xy) {
    return uint(desc.dim.w) + uint(wrapped_xy.y * desc.dim.x + wrapped_xy.x);
}

BoltTextureTaps bolt_texture_taps(GpuTextureDesc desc, vec2 uv) {
    BoltTextureTaps t;
    int w = desc.dim.x, h = desc.dim.y;
    int wu = desc.mode.x, wv = desc.mode.y;
    float x = uv.x * float(w), y = uv.y * float(h);
    if (desc.mode.z != 0) {
        int ix = bolt_wrap_coord(int(floor(x)), w, wu);
        int iy = bolt_wrap_coord(int(floor(y)), h, wv);
        t.i00 = ivec2(ix, iy);
        t.i10 = ivec2(ix, iy);
        t.i01 = ivec2(ix, iy);
        t.i11 = ivec2(ix, iy);
        t.w = vec4(1.0, 0.0, 0.0, 0.0);
        return t;
    }
    float fx = x - 0.5, fy = y - 0.5;
    int i = int(floor(fx)), j = int(floor(fy));
    float ax = fx - float(i), ay = fy - float(j);
    t.i00 = ivec2(bolt_wrap_coord(i, w, wu), bolt_wrap_coord(j, h, wv));
    t.i10 = ivec2(bolt_wrap_coord(i + 1, w, wu), bolt_wrap_coord(j, h, wv));
    t.i01 = ivec2(bolt_wrap_coord(i, w, wu), bolt_wrap_coord(j + 1, h, wv));
    t.i11 = ivec2(bolt_wrap_coord(i + 1, w, wu), bolt_wrap_coord(j + 1, h, wv));
    t.w = vec4((1.0 - ay) * (1.0 - ax), (1.0 - ay) * ax, ay * (1.0 - ax), ay * ax);
    return t;
}

vec4 bolt_combine_taps(GpuTextureDesc desc, bool linear, BoltTextureTaps taps,
                       uint w00, uint w10, uint w01, uint w11) {
    vec4 a = bolt_decode_texel(w00, desc.dim.z, linear);
    vec4 b = bolt_decode_texel(w10, desc.dim.z, linear);
    vec4 c = bolt_decode_texel(w01, desc.dim.z, linear);
    vec4 d = bolt_decode_texel(w11, desc.dim.z, linear);
    return taps.w.x * a + taps.w.y * b + taps.w.z * c + taps.w.w * d;
}

// Fetch a texel word from a uint-indexable array `texel_words` (e.g. an SSBO `uint texels[]`).
#define BOLT_TEXEL_WORD_AT(desc, texel_words, ij) (texel_words)[bolt_texel_word_index((desc), (ij))]

// ---------------------------------------------------------------------------------------------
// Lambert and mirror
// ---------------------------------------------------------------------------------------------

vec3 bolt_lambert_eval(vec3 rho, vec3 n, vec3 wi) {
    return dot(n, wi) > 0.0 ? (1.0 / BOLT_PI) * rho : vec3(0.0);
}

float bolt_lambert_pdf(Frame3 side, vec3 wi) {
    float ci = dot(side.m, wi);
    return ci > 0.0 ? ci / BOLT_PI : 0.0;
}

BoltLawResponse bolt_lambert_response(vec3 rho, Frame3 side, vec3 wo, vec3 wi) {
    float co = dot(side.m, wo), ci = dot(side.m, wi);
    if (!(co > 0.0) || !(ci > 0.0)) {
        return BoltLawResponse(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    }
    vec3 f = (1.0 / BOLT_PI) * rho;
    return BoltLawResponse(f, f, f, ci / BOLT_PI);
}

// Concentric map of the unit square onto the hemisphere about frame.m (bolt::square_direction).
vec3 bolt_cosine_sample(Frame3 frame, vec2 u) {
    float a = 2.0 * u.x - 1.0, b = 2.0 * u.y - 1.0;
    float dx = 0.0, dy = 0.0;
    if (!(a == 0.0 && b == 0.0)) {
        float r, phi;
        if (abs(a) > abs(b)) {
            r = a;
            phi = (BOLT_PI / 4.0) * (b / a);
        } else {
            r = b;
            phi = BOLT_PI / 2.0 - (BOLT_PI / 4.0) * (a / b);
        }
        dx = r * cos(phi);
        dy = r * sin(phi);
    }
    float z = sqrt(max(0.0, 1.0 - dx * dx - dy * dy));
    return dx * frame.t1 + dy * frame.t2 + z * frame.m;
}

// Outgoing reflected direction for viewer direction wo (wo = -d_in: 2(n.wo)n - wo equals
// d_in - 2(n.d_in)n for incident direction d_in = -wo).
vec3 bolt_mirror_reflect(vec3 wo, vec3 n) {
    return (2.0 * dot(wo, n)) * n - wo;
}

// ---------------------------------------------------------------------------------------------
// Smooth dielectric (material/dielectric.cpp, 13.2): exact Fresnel, Snell, Beer-Lambert
// ---------------------------------------------------------------------------------------------

float bolt_fresnel_dielectric(float cos_i, float n_i, float n_t) {
    float sin_t2 = (1.0 - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
    if (sin_t2 > 1.0) {
        return 1.0;
    }
    float cos_t = sqrt(1.0 - sin_t2);
    float rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
    float rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
    return 0.5 * (rs * rs + rp * rp);
}

// Overload with relative index eta = n_t / n_i.
float bolt_fresnel_dielectric(float cos_i, float eta) {
    float sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
    if (sin_t2 > 1.0) {
        return 1.0;
    }
    float cos_t = sqrt(1.0 - sin_t2);
    float rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    float rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    return 0.5 * (rs * rs + rp * rp);
}

// `d` is the incident unit direction arriving at the surface, `n` the unit normal facing it
// (dot(d, n) < 0), from index n_i into n_t (bolt::dielectric_interface).
BoltDielectricInterface bolt_dielectric_interface(vec3 d, vec3 n, float n_i, float n_t) {
    BoltDielectricInterface res;
    float cos_i = -dot(d, n);
    res.reflected = d + (2.0 * cos_i) * n;
    float eta = n_t / n_i;
    float sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
    res.refracted = vec3(0.0);
    if (sin_t2 > 1.0) {
        res.total = true;
        res.fresnel = 1.0;
        return res;
    }
    float cos_t = sqrt(1.0 - sin_t2);
    res.fresnel = bolt_fresnel_dielectric(cos_i, n_i, n_t);
    res.refracted = bolt_normalize((1.0 / eta) * d + (cos_i / eta - cos_t) * n);
    res.total = false;
    return res;
}

// Snell refraction direction given relative index eta = n_t / n_i; vec3(0) on total internal
// reflection (`d` incident unit vector, `n` unit normal facing `d`).
vec3 bolt_refract_dielectric(vec3 d, vec3 n, float eta) {
    float cos_i = -dot(d, n);
    float sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
    if (sin_t2 > 1.0) {
        return vec3(0.0);
    }
    float cos_t = sqrt(1.0 - sin_t2);
    return bolt_normalize((1.0 / eta) * d + (cos_i / eta - cos_t) * n);
}

// Returns true and writes `refracted` on refraction, false and writes vec3(0) on TIR.
bool bolt_refract_dielectric(vec3 d, vec3 n, float n_i, float n_t, out vec3 refracted) {
    float eta = n_t / n_i;
    float cos_i = -dot(d, n);
    float sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
    if (sin_t2 > 1.0) {
        refracted = vec3(0.0);
        return false;
    }
    float cos_t = sqrt(1.0 - sin_t2);
    refracted = bolt_normalize((1.0 / eta) * d + (cos_i / eta - cos_t) * n);
    return true;
}

vec3 bolt_beer_lambert(vec3 attenuation, float dist) {
    return exp(-attenuation * dist);
}

vec3 bolt_volume_factor(GpuMaterial mat, float length) {
    return bolt_beer_lambert(mat.attenuation_ior.xyz, length);
}

vec3 bolt_refraction_weight(vec3 rho, float n_i, float n_t, bool radiance) {
    float k = radiance ? (n_i / n_t) * (n_i / n_t) : 1.0;
    return k * sqrt(rho);
}

// Smooth glass branch of a line arriving along unit `d` at normal `n` (facing the line), from
// index n_i (1 or mat.ior when `back`) into n_t (device_programs.cu glass_branch; radiance form).
BoltGlassBranch bolt_glass_branch(vec3 rho, float ior, bool back, vec3 d, vec3 n, float u) {
    float n_i = back ? ior : 1.0, n_t = back ? 1.0 : ior;
    float cos_i = -dot(d, n);
    vec3 reflected = d + (2.0 * cos_i) * n;
    float eta = n_t / n_i;
    float sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
    float fresnel = 1.0;
    vec3 refracted = vec3(0.0);
    if (!(sin_t2 > 1.0)) {
        fresnel = bolt_fresnel_dielectric(cos_i, n_i, n_t);
        refracted = bolt_refract_dielectric(d, n, eta);
    }
    if (u < fresnel) {
        return BoltGlassBranch(reflected, vec3(1.0), back);
    }
    return BoltGlassBranch(refracted, bolt_refraction_weight(rho, n_i, n_t, true), !back);
}

// ---------------------------------------------------------------------------------------------
// GGX microfacet parts (material/ggx.hpp)
// ---------------------------------------------------------------------------------------------

precise float bolt_alpha_of(float roughness) {
    return max(roughness * roughness, BOLT_ROUGH_ALPHA_MIN);
}

precise float bolt_ggx_d(vec3 n, vec3 h, float a2) {
    float c = max(0.0, dot(n, h));
    vec3 p = h - c * n;
    float q = a2 * c * c + dot(p, p);
    return a2 / (BOLT_PI * q * q);
}

precise float bolt_smith_g1(float c, float a2) {
    return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c));
}

float bolt_smith_lambda(float c, float a2) {
    return (sqrt(a2 + (1.0 - a2) * c * c) - c) / (2.0 * c);
}

precise float bolt_smith_v(float co, float ci, float a2) {
    float a = ci * sqrt(co * co * (1.0 - a2) + a2);
    float b = co * sqrt(ci * ci * (1.0 - a2) + a2);
    return 0.5 / (a + b);
}

vec3 bolt_schlick(vec3 f0, float c) {
    float x = max(0.0, 1.0 - c);
    float x5 = x * x * x * x * x;
    return f0 + x5 * (vec3(1.0) - f0);
}

// Visible-normal distribution of GGX (Heitz 2018; bolt::ggx::visible_normal). `v` is unit in
// the local frame with v.z >= 0.
precise vec3 bolt_visible_normal(float alpha, vec3 v, vec2 u) {
    precise vec3 vh = bolt_normalize(vec3(alpha * v.x, alpha * v.y, v.z));
    float len2 = vh.x * vh.x + vh.y * vh.y;
    vec3 a = len2 > 0.0 ? (1.0 / sqrt(len2)) * vec3(-vh.y, vh.x, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 b = cross(vh, a);
    float r = sqrt(u.x), phi = 2.0 * BOLT_PI * u.y;
    float t1 = r * cos(phi);
    float s = 0.5 * (1.0 + vh.z);
    float t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * r * sin(phi);
    precise vec3 nh = t1 * a + t2 * b + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
    return bolt_normalize(vec3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

// ---------------------------------------------------------------------------------------------
// GGX metallic-roughness law with Kulla-Conty multiple scattering (material/gltf.cpp, 13.1)
// -----------------------------------------------------------------------------

precise float bolt_rough_axis(float value) {
    return (float(BOLT_ROUGH_NODES - 1)) * sqrt(min(1.0, max(0.0, value)));
}

precise float bolt_rough_bilinear_at(int base_offset, float x, float y) {
    int i = min(BOLT_ROUGH_NODES - 2, int(x));
    int j = min(BOLT_ROUGH_NODES - 2, int(y));
    float fx = x - float(i), fy = y - float(j);
    int n = BOLT_ROUGH_NODES;
    float t00 = BOLT_ROUGH_TABLE_AT(base_offset + j * n + i);
    float t10 = BOLT_ROUGH_TABLE_AT(base_offset + j * n + (i + 1));
    float t01 = BOLT_ROUGH_TABLE_AT(base_offset + (j + 1) * n + i);
    float t11 = BOLT_ROUGH_TABLE_AT(base_offset + (j + 1) * n + (i + 1));
    return (1.0 - fy) * ((1.0 - fx) * t00 + fx * t10) +
           fy * ((1.0 - fx) * t01 + fx * t11);
}

precise float bolt_rough_linear_at(int base_offset, float y) {
    int j = min(BOLT_ROUGH_NODES - 2, int(y));
    float fy = y - float(j);
    return (1.0 - fy) * BOLT_ROUGH_TABLE_AT(base_offset + j) +
           fy * BOLT_ROUGH_TABLE_AT(base_offset + j + 1);
}

// Layer albedos (a1, a5) at cosine cos_o and roughness (bolt::layer_albedo).
vec2 bolt_layer_albedo(float cos_o, float roughness) {
    float x = bolt_rough_axis(cos_o), y = bolt_rough_axis(roughness);
    return vec2(bolt_rough_bilinear_at(BOLT_ROUGH_OFF_A1, x, y),
                bolt_rough_bilinear_at(BOLT_ROUGH_OFF_A5, x, y));
}

// Cosine-weighted means (mean1, mean5) at roughness (bolt::layer_mean).
vec2 bolt_layer_mean(float roughness) {
    float y = bolt_rough_axis(roughness);
    return vec2(bolt_rough_linear_at(BOLT_ROUGH_OFF_MEAN1, y),
                bolt_rough_linear_at(BOLT_ROUGH_OFF_MEAN5, y));
}

float bolt_scatter_total(float roughness) {
    return bolt_rough_linear_at(BOLT_ROUGH_OFF_TOTAL, bolt_rough_axis(roughness));
}

precise float bolt_rough_blend_row(int base_offset, int j, float fy, int i) {
    int n = BOLT_ROUGH_NODES;
    return (1.0 - fy) * BOLT_ROUGH_TABLE_AT(base_offset + j * n + i) +
           fy * BOLT_ROUGH_TABLE_AT(base_offset + (j + 1) * n + i);
}

// Cosine of the multiple-scattering draw by quintic CDF inversion (gltf.cpp scatter_cosine).
precise float bolt_scatter_cosine(float roughness, float u) {
    float y = bolt_rough_axis(roughness);
    int j = min(BOLT_ROUGH_NODES - 2, int(y));
    float fy = y - float(j);
    float target = u * bolt_rough_blend_row(BOLT_ROUGH_OFF_CUMULATIVE, j, fy, BOLT_ROUGH_NODES - 1);
    int lo = 0, hi = BOLT_ROUGH_NODES - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (bolt_rough_blend_row(BOLT_ROUGH_OFF_CUMULATIVE, j, fy, mid) <= target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float s0 = float(lo) / float(BOLT_ROUGH_NODES - 1);
    float s1 = float(lo + 1) / float(BOLT_ROUGH_NODES - 1);
    float g0 = 1.0 - bolt_rough_blend_row(BOLT_ROUGH_OFF_A1, j, fy, lo);
    float g1 = 1.0 - bolt_rough_blend_row(BOLT_ROUGH_OFF_A1, j, fy, lo + 1);
    float q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
    float rest = target - bolt_rough_blend_row(BOLT_ROUGH_OFF_CUMULATIVE, j, fy, lo);
    float s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
    float a = s0, b = s1, s = 0.5 * (s0 + s1);
    for (int it = 0; it < 64; ++it) {
        float s2 = s * s, s4 = s2 * s2;
        float f = p * (s4 - s04) + 0.8 * q * (s4 * s - s05) - rest;
        if (f > 0.0) {
            b = s;
        } else {
            a = s;
        }
        float df = 4.0 * max(0.0, p + q * s) * s * s * s;
        float next = df > 0.0 ? s - f / df : 0.5 * (a + b);
        if (!(next > a && next < b)) {
            next = 0.5 * (a + b);
        }
        if (next == s || next == a || next == b) {
            s = next;
            break;
        }
        s = next;
    }
    return s * s;
}

float bolt_ms_weight_one(float v, float e1_avg) {
    return v * v * e1_avg / (1.0 - v * (1.0 - e1_avg));
}

struct BoltRoughLayers {
    float metallic;
    vec3 base;
    vec3 f0_dielectric;
    float roughness;
    float a2;
    vec2 mean;  // (mean1, mean5)
    vec3 fms_metal;
    vec3 fms_dielectric;
};

BoltRoughLayers bolt_rough_layers(float metallic, vec3 base_rgb, float roughness) {
    BoltRoughLayers l;
    l.metallic = metallic;
    l.base = base_rgb;
    l.f0_dielectric = vec3(BOLT_ROUGH_F0_DIELECTRIC);
    l.roughness = roughness;
    float alpha = bolt_alpha_of(roughness);
    l.a2 = alpha * alpha;
    l.mean = bolt_layer_mean(roughness);
    vec3 one = vec3(1.0);
    vec3 fm = base_rgb + (1.0 / 21.0) * (one - base_rgb);
    l.fms_metal = vec3(bolt_ms_weight_one(fm.x, l.mean.x),
                       bolt_ms_weight_one(fm.y, l.mean.x),
                       bolt_ms_weight_one(fm.z, l.mean.x));
    vec3 fd = l.f0_dielectric + (1.0 / 21.0) * (one - l.f0_dielectric);
    l.fms_dielectric = vec3(bolt_ms_weight_one(fd.x, l.mean.x),
                            bolt_ms_weight_one(fd.y, l.mean.x),
                            bolt_ms_weight_one(fd.z, l.mean.x));
    return l;
}

vec3 bolt_layer_e(BoltRoughLayers l, vec2 a) {
    return (a.x - a.y) * l.f0_dielectric + vec3(a.y) + (1.0 - a.x) * l.fms_dielectric;
}

void bolt_term_albedos(BoltRoughLayers l, vec2 a, out vec3 specular, out vec3 scatter, out vec3 diffuse) {
    vec3 e = bolt_layer_e(l, a);
    vec3 metal_ss = (a.x - a.y) * l.base + vec3(a.y);
    vec3 dielectric_ss = (a.x - a.y) * l.f0_dielectric + vec3(a.y);
    specular = l.metallic * metal_ss + (1.0 - l.metallic) * dielectric_ss;
    scatter = (1.0 - a.x) * (l.metallic * l.fms_metal + (1.0 - l.metallic) * l.fms_dielectric);
    diffuse = (1.0 - l.metallic) * (l.base * (vec3(1.0) - e));
}

float bolt_mean3(vec3 c) {
    return (c.x + c.y + c.z) / 3.0;
}

// Sampler shares (specular, scatter, diffuse); (1, 0, 0) if nothing is carried.
vec3 bolt_rough_shares(BoltRoughLayers l, vec2 a, float total) {
    vec3 sp, sc, di;
    bolt_term_albedos(l, a, sp, sc, di);
    bool scatters = l.mean.x < 1.0 && total > 0.0;
    float s = bolt_mean3(sp), m = scatters ? bolt_mean3(sc) : 0.0, d = bolt_mean3(di);
    if (s + m + d > 0.0) {
        float sum = s + m + d;
        return vec3(s / sum, m / sum, d / sum);
    }
    return vec3(1.0, 0.0, 0.0);
}

float bolt_scatter_density(float total, float a1, float ci) {
    if (!(total > 0.0)) {
        return 0.0;
    }
    return max(0.0, 1.0 - a1) * ci / (BOLT_PI * total);
}

struct BoltRoughPrepared {
    bool above;
    float co;
    vec3 wo_local;
    BoltRoughLayers l;
    float alpha;
    float total;
    vec2 ao;
    vec3 eo;
    float one_minus_ao;
    float pi_denominator;
    bool has_k;
    vec3 ms_colour;
    vec3 diffuse_prefix;
    vec3 diffuse_denominator;
    float share_specular;
    float share_scatter;
    float share_diffuse;
    float specular_g1;
    float four_co;
};

// Prepared law for cosine co > 0 (bolt::rough_prepare(m, cos_o)).
BoltRoughPrepared bolt_rough_prepare(float metallic, vec3 base_rgb, float roughness, float co) {
    BoltRoughPrepared p;
    p.above = false;
    p.co = co;
    p.wo_local = vec3(0.0, 0.0, 1.0);
    p.l = bolt_rough_layers(metallic, base_rgb, roughness);
    p.alpha = bolt_alpha_of(roughness);
    p.total = 0.0;
    p.ao = vec2(0.0);
    p.eo = vec3(0.0);
    p.one_minus_ao = 0.0;
    p.pi_denominator = 0.0;
    p.has_k = false;
    p.ms_colour = vec3(0.0);
    p.diffuse_prefix = vec3(0.0);
    p.diffuse_denominator = vec3(0.0);
    p.share_specular = 1.0;
    p.share_scatter = 0.0;
    p.share_diffuse = 0.0;
    p.specular_g1 = 0.0;
    p.four_co = 0.0;
    if (!(co > 0.0)) {
        return p;
    }
    p.above = true;
    p.total = bolt_scatter_total(p.l.roughness);
    p.ao = bolt_layer_albedo(co, p.l.roughness);
    p.eo = bolt_layer_e(p.l, p.ao);
    vec3 e_mean = bolt_layer_e(p.l, p.l.mean);
    p.one_minus_ao = 1.0 - p.ao.x;
    float denominator = 1.0 - p.l.mean.x;
    p.has_k = denominator > 0.0;
    p.pi_denominator = BOLT_PI * denominator;
    p.ms_colour = p.l.metallic * p.l.fms_metal + (1.0 - p.l.metallic) * p.l.fms_dielectric;
    p.diffuse_prefix = (1.0 - p.l.metallic) * p.l.base * (vec3(1.0) - p.eo);
    p.diffuse_denominator = BOLT_PI * (vec3(1.0) - e_mean);
    vec3 share = bolt_rough_shares(p.l, p.ao, p.total);
    p.share_specular = share.x;
    p.share_scatter = share.y;
    p.share_diffuse = share.z;
    p.specular_g1 = p.share_specular * bolt_smith_g1(co, p.l.a2);
    p.four_co = 4.0 * co;
    return p;
}

BoltRoughPrepared bolt_rough_prepare(float metallic, vec3 base_rgb, float roughness,
                                     Frame3 side, vec3 wo) {
    BoltRoughPrepared p = bolt_rough_prepare(metallic, base_rgb, roughness, dot(side.m, wo));
    if (p.above) {
        p.wo_local = bolt_to_local(side, wo);
    }
    return p;
}

BoltRoughPrepared bolt_rough_prepare(GpuMaterial mat, vec3 base_rgb, Frame3 side, vec3 wo) {
    return bolt_rough_prepare(mat.rho_metallic.w, base_rgb, mat.emitted_roughness.w, side, wo);
}

float bolt_rough_diffuse_one(float prefix, float ei_c, float den) {
    return den > 0.0 ? prefix * (1.0 - ei_c) / den : 0.0;
}

// Rough response from a prepared law (bolt::rough_response(p, side, wo, wi)).
BoltLawResponse bolt_rough_response_prepared(BoltRoughPrepared p, Frame3 side, vec3 wo, vec3 wi) {
    BoltLawResponse r = BoltLawResponse(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    float ci = dot(side.m, wi);
    if (!p.above || !(ci > 0.0)) {
        return r;
    }
    float co = p.co;
    vec3 h = bolt_normalize(wo + wi);
    float oh = dot(wo, h);
    float D = bolt_ggx_d(side.m, h, p.l.a2);
    float V = bolt_smith_v(co, ci, p.l.a2);
    vec3 fresnel = p.l.metallic * bolt_schlick(p.l.base, oh) +
                   (1.0 - p.l.metallic) * bolt_schlick(p.l.f0_dielectric, oh);
    vec2 ai = bolt_layer_albedo(ci, p.l.roughness);
    float k = p.has_k ? p.one_minus_ao * (1.0 - ai.x) / p.pi_denominator : 0.0;
    vec3 ms = k * p.ms_colour;
    vec3 ei = bolt_layer_e(p.l, ai);
    vec3 diffuse = vec3(
        bolt_rough_diffuse_one(p.diffuse_prefix.x, ei.x, p.diffuse_denominator.x),
        bolt_rough_diffuse_one(p.diffuse_prefix.y, ei.y, p.diffuse_denominator.y),
        bolt_rough_diffuse_one(p.diffuse_prefix.z, ei.z, p.diffuse_denominator.z));
    r.reflected = (D * V) * fresnel + ms;
    r.diffuse = diffuse;
    r.f = r.reflected + r.diffuse;
    r.pdf = p.specular_g1 * D / p.four_co +
            p.share_scatter * bolt_scatter_density(p.total, ai.x, ci) +
            p.share_diffuse * ci / BOLT_PI;
    return r;
}

BoltLawResponse bolt_rough_eval(float metallic, float roughness, vec3 base_rgb,
                                Frame3 side, vec3 wo, vec3 wi) {
    float co = dot(side.m, wo), ci = dot(side.m, wi);
    if (!(co > 0.0) || !(ci > 0.0)) {
        return BoltLawResponse(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    }
    BoltRoughPrepared p = bolt_rough_prepare(metallic, base_rgb, roughness, co);
    return bolt_rough_response_prepared(p, side, wo, wi);
}

BoltLawResponse bolt_rough_eval(GpuMaterial mat, vec3 base_rgb, Frame3 side, vec3 wo, vec3 wi) {
    return bolt_rough_eval(mat.rho_metallic.w, mat.emitted_roughness.w, base_rgb, side, wo, wi);
}

vec3 bolt_rough_sample_dir_prepared(BoltRoughPrepared p, Frame3 side, vec3 wo, float u_lobe, vec2 u) {
    precise vec3 wi;
    if (u_lobe < p.share_specular) {
        vec3 h = bolt_to_world(side, bolt_visible_normal(p.alpha, p.wo_local, u));
        wi = (2.0 * dot(wo, h)) * h - wo;
    } else {
        bool scat = u_lobe < p.share_specular + p.share_scatter;
        float z = scat ? bolt_scatter_cosine(p.l.roughness, u.x) : sqrt(max(0.0, 1.0 - u.x));
        float r = sqrt(max(0.0, 1.0 - z * z)), phi = 2.0 * BOLT_PI * u.y;
        wi = bolt_to_world(side, vec3(r * cos(phi), r * sin(phi), z));
    }
    return wi;
}

BoltLawSample bolt_rough_sample(float metallic, float roughness, vec3 base_rgb,
                                Frame3 side, vec3 wo, float u_lobe, vec2 u) {
    if (!(dot(side.m, wo) > 0.0)) {
        return BoltLawSample(vec3(0.0), vec3(0.0), 0.0);
    }
    BoltRoughPrepared p = bolt_rough_prepare(metallic, base_rgb, roughness, side, wo);
    vec3 wi = bolt_rough_sample_dir_prepared(p, side, wo, u_lobe, u);
    BoltLawResponse resp = bolt_rough_response_prepared(p, side, wo, wi);
    float pdf = resp.pdf;
    vec3 weight = pdf > 0.0 ? (dot(side.m, wi) / pdf) * resp.f : vec3(0.0);
    return BoltLawSample(wi, weight, pdf);
}

BoltLawSample bolt_rough_sample(GpuMaterial mat, vec3 base_rgb,
                                Frame3 side, vec3 wo, float u_lobe, vec2 u) {
    return bolt_rough_sample(mat.rho_metallic.w, mat.emitted_roughness.w, base_rgb, side, wo, u_lobe, u);
}

// ---------------------------------------------------------------------------------------------
// Clear coat (material/clearcoat.cpp, 13.6)
// ---------------------------------------------------------------------------------------------

float bolt_coat_fresnel(float x) {
    float m = 1.0 - clamp(x, 0.0, 1.0);
    float m2 = m * m;
    return 0.04 + 0.96 * m2 * m2 * m;
}

float bolt_coat_lobe_albedo(float roughness, float mu) {
    vec2 a = bolt_layer_albedo(mu, roughness);
    return 0.04 * a.x + 0.96 * a.y;
}

float bolt_coat_attenuation(float factor, float roughness, float cos_o, float cos_i) {
    return 1.0 - factor * max(bolt_coat_lobe_albedo(roughness, cos_o),
                              bolt_coat_lobe_albedo(roughness, cos_i));
}

// The coat's lobe alone: k F_c D V and G1 D / (4 co) (`f` and `reflected` set, `diffuse` 0).
BoltLawResponse bolt_coat_lobe(float factor, float roughness, Frame3 side, vec3 wo, vec3 wi) {
    BoltLawResponse r = BoltLawResponse(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    float co = dot(side.m, wo), ci = dot(side.m, wi);
    if (!(co > 0.0) || !(ci > 0.0) || !(factor > 0.0)) {
        return r;
    }
    float alpha = bolt_alpha_of(roughness);
    float a2 = alpha * alpha;
    vec3 h = bolt_normalize(wo + wi);
    float oh = dot(wo, h);
    float D = bolt_ggx_d(side.m, h, a2);
    float f = factor * bolt_coat_fresnel(oh) * D * bolt_smith_v(co, ci, a2);
    r.f = vec3(f);
    r.reflected = vec3(f);
    r.pdf = bolt_smith_g1(co, a2) * D / (4.0 * co);
    return r;
}

BoltLawSample bolt_coat_lobe_sample(float factor, float roughness, Frame3 side, vec3 wo, vec2 u) {
    float co = dot(side.m, wo);
    if (!(co > 0.0) || !(factor > 0.0)) {
        return BoltLawSample(vec3(0.0), vec3(0.0), 0.0);
    }
    float alpha = bolt_alpha_of(roughness);
    vec3 h = bolt_to_world(side, bolt_visible_normal(alpha, bolt_to_local(side, wo), u));
    vec3 wi = (2.0 * dot(wo, h)) * h - wo;
    BoltLawResponse r = bolt_coat_lobe(factor, roughness, side, wo, wi);
    vec3 weight = r.pdf > 0.0 ? (dot(side.m, wi) / r.pdf) * r.f : vec3(0.0);
    return BoltLawSample(wi, weight, r.pdf);
}

// Full coated law over a base (`base_is_rough` selects the metallic-roughness law of 13.1,
// else Lambert rho/pi): f = f_b (1 - k max(E_c(mu_o), E_c(mu_i))) + f_c, pdf = p_c_mix.
// As in bolt::coated_response, `f` and `pdf` are filled (`reflected`, `diffuse` are 0).
BoltLawResponse bolt_coat_eval(float coat_factor, float coat_roughness, bool base_is_rough,
                               float metallic, float base_roughness, vec3 base_rgb,
                               Frame3 side, vec3 wo, vec3 wi) {
    BoltLawResponse r = BoltLawResponse(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);
    float co = dot(side.m, wo), ci = dot(side.m, wi);
    if (!(co > 0.0) || !(ci > 0.0)) {
        return r;
    }
    BoltLawResponse c = bolt_coat_lobe(coat_factor, coat_roughness, side, wo, wi);
    vec3 base_f;
    float base_pdf;
    if (base_is_rough) {
        BoltLawResponse b = bolt_rough_eval(metallic, base_roughness, base_rgb, side, wo, wi);
        base_f = b.f;
        base_pdf = b.pdf;
    } else {
        base_f = (1.0 / BOLT_PI) * base_rgb;
        base_pdf = ci / BOLT_PI;
    }
    r.f = bolt_coat_attenuation(coat_factor, coat_roughness, co, ci) * base_f + c.f;
    float share = 0.5 * coat_factor;
    r.pdf = share * c.pdf + (1.0 - share) * base_pdf;
    return r;
}

BoltLawResponse bolt_coat_eval(GpuMaterial mat, vec3 base_rgb, Frame3 side, vec3 wo, vec3 wi) {
    bool base_is_rough = (mat.tex1.z & MAT_FLAG_GLTF) != 0;
    return bolt_coat_eval(mat.opacity_coat.z, mat.opacity_coat.w, base_is_rough,
                          mat.rho_metallic.w, mat.emitted_roughness.w, base_rgb, side, wo, wi);
}

BoltLawSample bolt_coat_sample(float coat_factor, float coat_roughness, bool base_is_rough,
                               float metallic, float base_roughness, vec3 base_rgb,
                               Frame3 side, vec3 wo, float u_technique, float u_lobe, vec2 u) {
    if (!(dot(side.m, wo) > 0.0)) {
        return BoltLawSample(vec3(0.0), vec3(0.0), 0.0);
    }
    float share = 0.5 * coat_factor;
    vec3 wi;
    if (u_technique < share) {
        wi = bolt_coat_lobe_sample(coat_factor, coat_roughness, side, wo, u).dir;
    } else if (base_is_rough) {
        wi = bolt_rough_sample(metallic, base_roughness, base_rgb, side, wo, u_lobe, u).dir;
    } else {
        wi = bolt_cosine_sample(side, u);
    }
    BoltLawResponse r = bolt_coat_eval(coat_factor, coat_roughness, base_is_rough,
                                       metallic, base_roughness, base_rgb, side, wo, wi);
    vec3 weight = r.pdf > 0.0 ? (dot(side.m, wi) / r.pdf) * r.f : vec3(0.0);
    return BoltLawSample(wi, weight, r.pdf);
}

// ---------------------------------------------------------------------------------------------
// Opacity (material/opacity.cpp, 13.5; modes 0 opaque, 1 mask, 2 blend)
// ---------------------------------------------------------------------------------------------

float bolt_surface_alpha(float factor, float tex_alpha) {
    return factor * tex_alpha;
}

float bolt_coverage_alpha(int mode, float cutoff, float alpha) {
    if (mode == BOLT_ALPHA_MASK) {
        return alpha >= cutoff ? 1.0 : 0.0;
    }
    if (mode == BOLT_ALPHA_BLEND) {
        return clamp(alpha, 0.0, 1.0);
    }
    return 1.0;
}

// Coverage from mode, cutoff, material opacity factor and texture alpha (1 when no texture).
float bolt_coverage(int mode, float cutoff, float factor, float tex_alpha) {
    return bolt_coverage_alpha(mode, cutoff, factor * tex_alpha);
}

float bolt_coverage(GpuMaterial mat, float tex_alpha) {
    if (mat.tex1.y == BOLT_ALPHA_OPAQUE) {
        return 1.0;
    }
    return bolt_coverage(mat.tex1.y, mat.opacity_coat.x, mat.opacity_coat.y, tex_alpha);
}

// ---------------------------------------------------------------------------------------------
// Analytical lamps (scene/lamps.hpp, pathtracer/lamp_light.cpp)
// GpuSpotLamp stores cos(inner_angle), cos(outer_angle) in pos_cos_inner.w, axis_cos_outer.w.
// GpuDirectionalLamp.direction is the travel direction of the light; its disc is about -direction.
// ---------------------------------------------------------------------------------------------

float bolt_spot_cone_law(float ci, float co, float cc) {
    if (cc >= ci) {
        return 1.0;
    }
    if (!(ci > co)) {
        return 0.0;
    }
    float s = clamp((cc - co) / (ci - co), 0.0, 1.0);
    return s * s;
}

float bolt_spot_law(GpuSpotLamp l, float cc) {
    return bolt_spot_cone_law(l.pos_cos_inner.w, l.axis_cos_outer.w, cc);
}

// Direction at cosine cc from unit axis n, turned by phi about it (lamp_light.cpp about).
vec3 bolt_about(vec3 n, float cc, float phi) {
    vec3 h = abs(n.x) < 0.5 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 a = bolt_normalize(h - dot(h, n) * n);
    vec3 b = cross(n, a);
    float s = sqrt(max(0.0, 1.0 - cc * cc));
    return bolt_normalize((s * cos(phi)) * a + (s * sin(phi)) * b + cc * n);
}

float bolt_directional_cap(float half_angle) {
    return 2.0 * BOLT_PI * (1.0 - cos(half_angle));
}

BoltLampDraw bolt_eval_point_lamp(GpuPointLamp l, vec3 x) {
    BoltLampDraw res;
    res.direction = vec3(0.0);
    res.distance = BOLT_LAMP_DISTANCE_INF;
    res.value = vec3(0.0);
    res.pdf = 0.0;
    vec3 to_l = l.pos_pad.xyz - x;
    float r = length(to_l);
    if (!(r > 0.0)) {
        return res;
    }
    res.direction = (1.0 / r) * to_l;
    res.distance = r;
    res.value = (1.0 / (r * r)) * l.intensity_pad.xyz;
    return res;
}

BoltLampDraw bolt_eval_point_lamp(GpuPointLamp l, vec3 x, vec2 u) {
    return bolt_eval_point_lamp(l, x);
}

BoltLampDraw bolt_eval_spot_lamp(GpuSpotLamp l, vec3 x) {
    BoltLampDraw res;
    res.direction = vec3(0.0);
    res.distance = BOLT_LAMP_DISTANCE_INF;
    res.value = vec3(0.0);
    res.pdf = 0.0;
    vec3 to_l = l.pos_cos_inner.xyz - x;
    float r = length(to_l);
    if (!(r > 0.0)) {
        return res;
    }
    res.direction = (1.0 / r) * to_l;
    res.distance = r;
    float cc = -dot(l.axis_cos_outer.xyz, res.direction);
    res.value = (bolt_spot_law(l, cc) / (r * r)) * l.intensity_pad.xyz;
    return res;
}

BoltLampDraw bolt_eval_spot_lamp(GpuSpotLamp l, vec3 x, vec2 u) {
    return bolt_eval_spot_lamp(l, x);
}

BoltLampDraw bolt_eval_directional_lamp(GpuDirectionalLamp l, vec2 u) {
    BoltLampDraw res;
    res.direction = vec3(0.0);
    res.distance = BOLT_LAMP_DISTANCE_INF;
    res.value = vec3(0.0);
    res.pdf = 0.0;
    float half_angle = l.dir_half_angle.w;
    if (!(half_angle > 0.0)) {
        res.direction = -l.dir_half_angle.xyz;
        res.value = l.irradiance_pad.xyz;
        return res;
    }
    float ha_cos = cos(half_angle);
    res.direction = bolt_about(-l.dir_half_angle.xyz, 1.0 - u.x * (1.0 - ha_cos), 2.0 * BOLT_PI * u.y);
    res.value = l.irradiance_pad.xyz;
    res.pdf = 1.0 / (2.0 * BOLT_PI * (1.0 - ha_cos));
    return res;
}

BoltLampDraw bolt_eval_directional_lamp(GpuDirectionalLamp l, vec3 x, vec2 u) {
    return bolt_eval_directional_lamp(l, u);
}

BoltLampDraw bolt_eval_directional_lamp(GpuDirectionalLamp l) {
    return bolt_eval_directional_lamp(l, vec2(0.0));
}

float bolt_directional_lamp_pdf(GpuDirectionalLamp l, vec3 d) {
    float half_angle = l.dir_half_angle.w;
    return half_angle > 0.0 && -dot(d, l.dir_half_angle.xyz) >= cos(half_angle)
               ? 1.0 / bolt_directional_cap(half_angle)
               : 0.0;
}

vec3 bolt_directional_lamp_radiance(GpuDirectionalLamp l, vec3 d) {
    float half_angle = l.dir_half_angle.w;
    return half_angle > 0.0 && -dot(d, l.dir_half_angle.xyz) >= cos(half_angle)
               ? (1.0 / bolt_directional_cap(half_angle)) * l.irradiance_pad.xyz
               : vec3(0.0);
}

#endif  // BOLT_VK_MATERIAL_EVAL_GLSL
