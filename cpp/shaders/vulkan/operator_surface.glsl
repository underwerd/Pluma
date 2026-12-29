#include "keyed_rng.glsl"
layout(std430,binding=2) readonly buffer Triangles { GpuTriangleMeta tri[]; };
layout(std430,binding=3) readonly buffer Materials { GpuMaterial materials[]; };
layout(std430,binding=4) readonly buffer Textures { GpuTextureDesc textures[]; };
layout(std430,binding=5) readonly buffer Texels { uint texels[]; };
layout(std430,binding=6) readonly buffer Lut { float srgb[]; };
#define BOLT_SRGB_LUT_AT(c) srgb[c]
#include "material_eval.glsl"
vec4 lookup(int tex, vec2 uv, bool linear) {
    if(tex<0) return vec4(1);
    GpuTextureDesc desc=textures[tex];
    BoltTextureTaps t=bolt_texture_taps(desc,uv);
    return bolt_combine_taps(desc,linear,t,texels[bolt_texel_word_index(desc,t.i00)],
        texels[bolt_texel_word_index(desc,t.i10)],texels[bolt_texel_word_index(desc,t.i01)],
        texels[bolt_texel_word_index(desc,t.i11)]);
}
vec3 barycentric(GpuTriangleMeta t, vec3 x) {
    vec3 a=t.p1_v0.xyz-t.p0_u0.xyz,b=t.p2_u1.xyz-t.p0_u0.xyz,d=x-t.p0_u0.xyz;
    vec3 n=cross(a,b);
    float u=dot(n,cross(d,b))/dot(n,n),v=dot(n,cross(a,d))/dot(n,n);
    return vec3(1-u-v,u,v);
}
vec2 texcoord(GpuTriangleMeta t, vec3 b) {
    return b.x*vec2(t.p0_u0.w,t.p1_v0.w)+b.y*vec2(t.p2_u1.w,t.geo_n_v1.w)+b.z*vec2(t.n0_u2.w,t.n1_v2.w);
}
