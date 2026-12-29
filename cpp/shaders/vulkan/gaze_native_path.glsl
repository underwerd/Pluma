// Find the next physical event. Reject only the originating primitive
// and cutouts. In particular the back of a dielectric stays visible.
vec2 hitUV(GpuTriangleMeta t,vec2 b) {
    return (1-b.x-b.y)*vec2(t.p0_u0.w,t.p1_v0.w)+
        b.x*vec2(t.p2_u1.w,t.geo_n_v1.w)+b.y*vec2(t.n0_u2.w,t.n1_v2.w);
}
uint endpoint(vec3 o,vec3 d,uint skip,out float hi,out vec2 b,inout uint seed) {
    rayQueryEXT rq;
    hi=pc.camera.up_zfar.w;
    rayQueryInitializeEXT(rq,scene,gl_RayFlagsNoOpaqueEXT,255,o,0,d,hi);
    while(rayQueryProceedEXT(rq)) {
        uint cell=rayQueryGetIntersectionInstanceCustomIndexEXT(rq,false);
        uint tri=first[cell]+rayQueryGetIntersectionPrimitiveIndexEXT(rq,false);
        if(tri==skip) continue;
        GpuTriangleMeta t=tris[tri];
        GpuMaterial m=materials[t.ids0.x];
        if(m.tex1.y!=0) {
            vec2 uv=hitUV(t,rayQueryGetIntersectionBarycentricsEXT(rq,false));
            float alpha=m.tex0.z>=0 ? texelAt(m.tex0.z,uv,false).x : texelAt(m.tex0.x,uv,false).a;
            if(rand01(seed)>=bolt_coverage(m,alpha)) continue;
        }
        rayQueryConfirmIntersectionEXT(rq);
    }
    if (rayQueryGetIntersectionTypeEXT(rq,true)==gl_RayQueryCommittedIntersectionNoneEXT)
        return BOLT_INVALID_ID;
    hi=rayQueryGetIntersectionTEXT(rq,true);
    b=rayQueryGetIntersectionBarycentricsEXT(rq,true);
    return first[rayQueryGetIntersectionInstanceCustomIndexEXT(rq,true)]+
           rayQueryGetIntersectionPrimitiveIndexEXT(rq,true);
}

// A closed metal region can be followed as a line, since its entire
// response is sampled here. Mixed regions retain their broad operator.
bool conductor(GpuMaterial m) {
    return (m.tex1.z & MAT_FLAG_ROUGH_LAW)!=0 && m.rho_metallic.w==1 && m.opacity_coat.z==0;
}
bool byLine(GpuMaterial m,uint K) {
    return (m.tex1.z & (MAT_FLAG_SMOOTH_GLASS|MAT_FLAG_MIRROR))!=0 || (conductor(m) && m.emitted_roughness.w*K<=1);
}

// Forward flux, with the Fresnel coefficients carried by branch probability.
// The eta squared factor belongs to the radiance walk only.
bool turn(uint tri,vec2 b,float distance,inout vec3 d,inout vec3 flux,inout uint seed) {
    GpuTriangleMeta t=tris[tri];
    GpuMaterial m=materials[t.ids0.x];
    if((m.tex1.z & (MAT_FLAG_SMOOTH_GLASS|MAT_FLAG_MIRROR))==0 && !conductor(m)) return false;
    if(conductor(m) && (!demanded(t.ids0.y) || ranges[t.ids0.y].pad0==0)) return false;
    vec3 n=t.geo_n_v1.xyz;
    bool back=dot(n,d)>0;
    if((t.ids0.z & TRI_FLAG_SMOOTH)!=0) {
        vec3 s=normalize((1-b.x-b.y)*t.n0_u2.xyz+b.x*t.n1_v2.xyz+b.y*t.n2_area.xyz);
        if((dot(s,d)>0)==back) n=s;
    }
    if(back) n=-n;
    vec3 rho=m.rho_metallic.rgb*texelAt(m.tex0.x,hitUV(t,b),true).rgb;
    if(conductor(m)) {
        float lobe=rand01(seed), u=rand01(seed), v=rand01(seed);
        BoltLawSample bs=bolt_rough_sample(m,rho,bolt_frame_about_normal(n),-d,lobe,vec2(u,v));
        flux*=clamp(bs.weight,vec3(0),vec3(1));
        d=bs.pdf>0 ? bs.dir : reflect(d,n);
    } else if((m.tex1.z & MAT_FLAG_SMOOTH_GLASS)==0) {
        d=normalize(reflect(d,n));
        flux*=rho;
    } else {
        float ni=back ? m.attenuation_ior.w : 1, nt=back ? 1 : m.attenuation_ior.w;
        BoltDielectricInterface law=bolt_dielectric_interface(d,n,ni,nt);
        if(back) flux*=bolt_volume_factor(m,distance);
        if(law.total || rand01(seed)<law.fresnel) d=normalize(law.reflected);
        else {
            d=law.refracted;
            flux*=bolt_refraction_weight(rho,ni,nt,false);
        }
    }
    return true;
}
