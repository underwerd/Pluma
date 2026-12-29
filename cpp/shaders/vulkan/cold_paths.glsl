// The static batch's node/fragment ABI and surface laws are shared with F.
#include "operator_full.glsl"
#include "operator_surface.glsl"
layout(binding=0) uniform accelerationStructureEXT scene;
layout(std430,binding=1) readonly buffer TriOffsets { uint triOffset[]; };

// For a home probe aux is the index of the originating node. For a
// continuation it is the triangle to exclude at the previous hit.
struct Line {
    vec3 origin; uint source;
    vec3 dir; uint aux;
    vec3 weight; uint flags;
    uint64_t key; float start; uint depth;
};
struct Entry {
    vec3 first; uint begin;
    float direct; uint end;
};
struct Term {
    vec3 weight; uint target;
    vec3 incident; uint source;
};
layout(std430,binding=42) readonly buffer Entries { Entry entry[]; };
layout(std430,binding=43) readonly buffer Fallback { uvec2 straight[]; };
layout(std430,binding=44) buffer Initial { vec4 initial[]; };
layout(std430,binding=45) buffer QueueA { Line queueA[]; };
layout(std430,binding=46) buffer QueueB { Line queueB[]; };
layout(std430,binding=47) buffer Terms { Term terms[]; };
layout(std430,binding=48) buffer Source { vec4 sourceFlux[]; };
layout(std430,binding=49) buffer Incident { vec4 incidentFlux[]; };
layout(std430,binding=50) buffer Counts { uint nextCount, termCount, fault, delayed; } status;
layout(std430,binding=51) readonly buffer TriRanges { uvec2 ranges[]; };
layout(std430,binding=52) readonly buffer TriPieces { uvec2 piecesByTri[]; };
const uint LAMP=0xffffffffu;
const uint HOME=1, PASS=2, FIRST=4, SECONDARY=8;
const uint INVALID=0xffffffffu;

void record(uint src, uint target, vec3 weight, vec3 incident) {
    if(any(isnan(weight)) || any(isinf(weight)) || any(lessThan(weight,vec3(0))) ||
       any(isnan(incident)) || any(isinf(incident)) || any(lessThan(incident,vec3(0)))) {
        atomicOr(status.fault,1);
        return;
    }
    if(src==LAMP) {
        for(int c=0;c<3;c++) {
            atomicAdd(sourceFlux[target][c],weight[c]);
            atomicAdd(incidentFlux[target][c],incident[c]);
        }
    } else {
        uint j=atomicAdd(status.termCount,1);
        if(j>=pc.maxTerms) { atomicOr(status.fault,2); return; }
        terms[j]=Term(weight,target,incident,src);
    }
}

void enqueue(Line ray) {
    uint j=atomicAdd(status.nextCount,1);
    if(j>=pc.maxEvents) { atomicOr(status.fault,4); return; }
    if(pc.phase==0) queueB[j]=ray;
    else queueA[j]=ray;
}

// Select a clipped piece at a world-space intersection. The same scene
// triangle can straddle several cells and each piece can span several patches.
int locateSurface(uint t, vec3 point, out uint cellId) {
    uvec2 range=ranges[t];
    float best=-3.402823e38;
    int result=-1;
    for(uint i=range.x;i<range.y;i++) {
        uvec2 owner=piecesByTri[i];
        Cell cell=cells[owner.x];
        Piece p=pieces[owner.y];
        vec3 local=point-cell.origin;
        float edge=3.402823e38;
        if(range.y-range.x>1) {
            vec3 r=local-p.base;
            vec3 n=cross(p.e1,p.e2);
            float a=dot(cross(r,p.e2),n)/dot(n,n);
            float b=dot(cross(p.e1,r),n)/dot(n,n);
            edge=min(min(a,b),1-a-b);
        }
        for(uint j=p.first;j<p.end;j++) {
            Fragment f=fragments[j];
            float m=edge;
            for(uint k=f.first;k<f.end;k++) m=min(m,dot(planes[k],vec4(local,1)));
            if(m>best) { best=m; result=int(j); cellId=owner.x; }
        }
    }
    return result;
}

// No origin offsets. Cutout holes are rejected before confirming the
// candidate, and the previous surface is excluded by primitive identity.
int closest(Line ray, float limit, out float distance, out uint cellId) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q,scene,gl_RayFlagsNoOpaqueEXT,255,ray.origin,0,ray.dir,limit);
    while(rayQueryProceedEXT(q)) {
        uint t=triOffset[rayQueryGetIntersectionInstanceCustomIndexEXT(q,false)]+
               rayQueryGetIntersectionPrimitiveIndexEXT(q,false);
        if((ray.flags&HOME)==0 && t==ray.aux) continue;
        GpuTriangleMeta tr=tri[t];
        GpuMaterial m=materials[tr.ids0.x];
        if(m.tex1.y!=0) {
            vec2 uv=rayQueryGetIntersectionBarycentricsEXT(q,false);
            if(bolt_coverage(m,lookup(m.tex0.z,texcoord(tr,vec3(1-uv.x-uv.y,uv)),false).a)<=0) continue;
        }
        rayQueryConfirmIntersectionEXT(q);
    }
    if(rayQueryGetIntersectionTypeEXT(q,true)==gl_RayQueryCommittedIntersectionNoneEXT) return -1;
    uint t=triOffset[rayQueryGetIntersectionInstanceCustomIndexEXT(q,true)]+rayQueryGetIntersectionPrimitiveIndexEXT(q,true);
    distance=rayQueryGetIntersectionTEXT(q,true);
    return locateSurface(t,ray.origin+distance*ray.dir,cellId);
}

// A diffuse event contributes once to the pilot for its (origin, piece)
// bundle. Delay the deposit until the maximum share per piece is known.
struct Receiver {
    vec2 median; uint face; uint count;
    vec4 area;
};
struct Landing {
    Line child;
    vec3 flux; uint target;
    uint piece, quarter, next, head;
};
layout(std430,binding=58) readonly buffer Receivers { Receiver receivers[]; };
layout(std430,binding=59) buffer Landings { Landing landings[]; };
layout(std430,binding=60) buffer Lists { uint headsByBundle[]; };
layout(std430,binding=61) buffer Shares { uint shares[]; };
const uint SHARED=16;
// The first three words are a VkDispatchIndirectCommand.
layout(std430,binding=62) buffer Dispatch { uvec4 groups; } schedule;
