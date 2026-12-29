#extension GL_EXT_control_flow_attributes : require
// The Flight support grid is also a local index for analytic lamp landings.
// Direct lines cross interfaces without entering x. Deposit B at the hit
// and let E and M, never K, carry the result onwards.
struct SupportGrid { vec4 origin, scale; uvec4 dims; };
layout(std430,binding=25) readonly buffer Grids { SupportGrid grids[]; };
layout(std430,binding=26) readonly buffer Pointers { uint ptr[]; };
layout(std430,binding=27) readonly buffer Indices { uint refs[]; };
layout(std430,binding=28) readonly buffer Textures { GpuTextureDesc textures[]; };
layout(std430,binding=29) readonly buffer Texels { uint texels[]; };
layout(std430,binding=30) readonly buffer Lut { float srgb[]; };
layout(std430,binding=31) readonly buffer Rough { float rough[]; };
#define BOLT_ROUGH_TABLE_AT(i) rough[i]
#define BOLT_SRGB_LUT_AT(c) srgb[c]
#include "material_eval.glsl"

vec4 texelAt(int tex, vec2 uv, bool linear) {
    if(tex<0) return vec4(1);
    GpuTextureDesc desc=textures[tex];
    BoltTextureTaps t=bolt_texture_taps(desc,uv);
    return bolt_combine_taps(desc,linear,t,texels[bolt_texel_word_index(desc,t.i00)],
        texels[bolt_texel_word_index(desc,t.i10)],texels[bolt_texel_word_index(desc,t.i01)],
        texels[bolt_texel_word_index(desc,t.i11)]);
}

uint supportAt(uint id,vec3 x,vec3 n) {
    if (!demanded(id) || assets[slotOf(id)].atlas.y==0) return BOLT_INVALID_ID;
    SupportGrid g=grids[id];
    vec3 v=(x-g.origin.xyz)*vec3(g.origin.w,g.scale.xy);
    uvec3 q=uvec3(clamp(v,vec3(0),vec3(g.dims.xyz-1)));
    uint at=g.dims.w+q.x+g.dims.x*(q.y+g.dims.y*q.z);
    uint best=BOLT_INVALID_ID;
    float least=pc.camera.up_zfar.w;
    for(uint i=ptr[at];i<ptr[at+1];++i) {
        uint index=refs[i];
        GpuPatchField p=patches[index];
        if (dot(p.normal_area.xyz,n)<=0) continue;
        vec3 d=p.centroid_radius.xyz-x;
        // Prefer the supporting plane over a nearby parallel sheet.
        float dist=length(d)+abs(dot(d,p.normal_area.xyz))/pc.planeTolerance;
        if (dist<least) { best=index; least=dist; }
    }
    return best;
}

uint fragmentAt(Cell c, uint tri, vec3 position, bool back) {
    Data a=c.data;
    uint at=c.atlas.w;
    uint lo=a.words[at];
    if(tri<lo || tri>=a.words[at+1]) return BOLT_INVALID_ID;
    vec3 p=position-uintBitsToFloat(uvec3(a.words[at+2],a.words[at+3],a.words[at+4]));
    uint best=BOLT_INVALID_ID;
    float margin=-3.402823e38;
    for(uint j=a.words[at+5+tri-lo];j!=0;j=a.words[j]) {
        float m=3.402823e38;
        for(uint k=0;k<a.words[j+3];++k) {
            uint t=j+4+4*k;
            vec4 plane=uintBitsToFloat(uvec4(a.words[t],a.words[t+1],a.words[t+2],a.words[t+3]));
            m=min(m,dot(plane,vec4(p,1)));
        }
        if(m>margin) {
            margin=m;
            best=a.words[j+1+uint(back)];
        }
    }
    return best==BOLT_INVALID_ID?best:c.atlas.x+best;
}

bool land(uint tri,vec3 x,vec3 d,vec2 bary,vec3 flux) {
    GpuTriangleMeta hit=tris[tri];
    uint id=hit.ids0.y;
    vec3 normal=faceforward(hit.geo_n_v1.xyz,d,hit.geo_n_v1.xyz);
    if(!demanded(id)) return false;
    Cell c=assets[slotOf(id)];
    uint support=c.atlas.w!=0 ? fragmentAt(c,tri,x,dot(hit.geo_n_v1.xyz,d)>0) : supportAt(id,x,normal);
    if (support==BOLT_INVALID_ID) return false;
    GpuPatchField p=patches[support];
    GpuMaterial m=materials[hit.ids0.x];
    vec2 uv=(1-bary.x-bary.y)*vec2(hit.p0_u0.w,hit.p1_v0.w)+
            bary.x*vec2(hit.p2_u1.w,hit.geo_n_v1.w)+bary.y*vec2(hit.n0_u2.w,hit.n1_v2.w);
    vec3 rho=m.rho_metallic.rgb*texelAt(m.tex0.x,uv,true).rgb;
    uint begin=uint(p.u_axis_pad.w), count=uint(p.v_axis_pad.w);
    uint base=5*c.shape.x+2*c.shape.y+begin;
    // Preserve the measured provider's analytic split on larger grids.
    if(count==1 || count>16 || count!=c.shape.z*c.shape.z) {
        vec3 spec=vec3(0), diffuse=rho;
        if ((m.tex1.z & MAT_FLAG_ROUGH_LAW)!=0) {
            BoltRoughPrepared law=bolt_rough_prepare(m,rho,bolt_frame_about_normal(normal),-d);
            vec3 scatter;
            bolt_term_albedos(law.l,law.ao,spec,scatter,diffuse);
            diffuse+=scatter;
        }
        vec3 refl=reflect(d,normal);
        uint peak=count==1?0:binOf(vec2(dot(refl,p.u_axis_pad.xyz),dot(refl,p.v_axis_pad.xyz)),c.shape.z);
        for (uint j=0;j<count;++j) {
            vec3 share=flux*(diffuse/count+(j==peak?spec:vec3(0)));
            for(uint k=0;k<3;++k) atomicAdd(c.field.x[base+j][k],share[k]);
        }
        atomicAdd(frame.landed,1);
        return true;
    }
    bool glossy=(m.tex1.z & MAT_FLAG_ROUGH_LAW)!=0;
    Frame3 f=bolt_frame_about_normal(normal);
    vec3 wo=-d;
    BoltRoughPrepared law;
    vec3 spec=vec3(0),scatter=vec3(0),diffuse=rho;
    if (glossy) {
        law=bolt_rough_prepare(m,rho,f,wo);
        bolt_term_albedos(law.l,law.ao,spec,scatter,diffuse);
    }
    // Each lobe is normalized separately on the 4 x 4 material lattice.
    // Deposit each direction with the four tent weights of the patch frame.
    vec3 sums[16];
    for(uint k=0;k<16;k++) sums[k]=vec3(0);
    for(uint l=glossy?0:1;l<2;l++) {
        vec3 budget=l==0?spec+scatter:diffuse;
        if(bolt_max3(budget)<=0) continue;
        vec3 raw[16],total=vec3(0);
        vec2 coords[16];
        [[dont_unroll]] for(uint j=0;j<16;j++) {
            vec2 u=(vec2(j%4,j/4)+vec2(.61803398875,.41421356237))/4;
            vec3 wi,w;
            if(l==0) {
                float pick=(float(j)+0.5)/16;
                wi=bolt_rough_sample_dir_prepared(law,f,wo,pick,u);
                BoltLawResponse r=bolt_rough_response_prepared(law,f,wo,wi);
                w=r.pdf>0?(dot(wi,f.m)/r.pdf)*r.reflected:vec3(0);
            } else {
                wi=bolt_cosine_sample(f,u);
                w=glossy?BOLT_PI*bolt_rough_response_prepared(law,f,wo,wi).diffuse:rho;
            }
            total+=w;
            raw[j]=dot(normal,wi)>0?w:vec3(0);
            vec2 q=vec2(dot(wi,p.u_axis_pad.xyz),dot(wi,p.v_axis_pad.xyz));
            float r=length(q);
            float a=r>0?atan(q.y,q.x)*4/BOLT_PI:0;
            if(a< -1) a+=8;
            vec2 uv=a<1?vec2(1,a):a<3?vec2(2-a,1):a<5?vec2(-1,4-a):vec2(a-6,-1);
            coords[j]=clamp((1+r*uv)*0.5*c.shape.z-0.5,vec2(0),vec2(c.shape.z-1));
        }
        vec3 scale=vec3(0);
        for(uint k=0;k<3;k++) if(total[k]>0) scale[k]=budget[k]/total[k];
        [[dont_unroll]] for(uint j=0;j<16;j++) {
            vec2 q=coords[j],v=fract(q);
            for(uint k=0;k<4;k++) {
                uvec2 off=uvec2(k%2,k/2);
                uvec2 ij=uvec2(q)+off;
                vec2 t=mix(1-v,v,vec2(off));
                if(t.x*t.y>0) sums[ij.x+c.shape.z*ij.y]+=raw[j]*scale*t.x*t.y;
            }
        }
    }
    for(uint j=0;j<count;j++) {
        vec3 share=sums[j]*flux;
        for(uint k=0;k<3;k++) atomicAdd(c.field.x[base+j][k],share[k]);
    }
    atomicAdd(frame.landed,1);
    return true;
}
