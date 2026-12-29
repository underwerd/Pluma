// The directory is indexed by cell ID, initialized once. Only frontier and cache
// slots are reset or visited in a frame. Zero denotes an unoccupied hash slot.
#include "common.glsl"
const uint CAP = 256u;
const uint HASH = 2u * CAP;
layout(std430,binding=0)
#ifdef VERTEX
readonly
#endif
buffer Frame {
    uint count, visible, misses, faults;
    uint ids[CAP];
    uvec2 requests[CAP]; // cell, cache slot
    uint keys[HASH];
    uint bits[HASH / 32u];
    uint tail[2];
    uint queue[2][CAP];
    uint prefix[CAP];
    uvec4 draw;
    uvec4 groups;
    uint paths[2];
    uint openHits, continued, edges, truncated, landed;
    float change, energy;
} frame;
layout(std430,binding=1) readonly buffer Metadata { GpuTriangleMeta tris[]; };
layout(std430,binding=2) readonly buffer Offsets { uint first[]; };
layout(push_constant) uniform Options {
    GpuCamera camera;
#ifndef VERTEX
    uint phase, epoch, capacity, rays;
    uint samples, iteration, limit;
    float planeTolerance;
    uvec2 stream;
#endif
} pc;

#ifndef VERTEX
layout(std430,binding=3) readonly buffer Scene { GpuSceneInfo info; };
layout(std430,binding=4) buffer Directory { uvec4 directory[]; }; // first face, end face, slot+1, last demand
layout(std430,binding=5) buffer Lru { uvec2 slots[]; }; // cell+1, last frame
layout(std430,binding=6) readonly buffer Faces { GpuRegionFace faces[]; };
layout(std430,binding=7) readonly buffer Normals { vec4 normal[]; };
layout(std430,binding=8) readonly buffer RegionIndex { uint regionFirst[]; };
layout(std430,binding=9) readonly buffer RegionFaces { uint faceId[]; };
layout(binding=10) uniform accelerationStructureEXT regions;
layout(binding=11) uniform accelerationStructureEXT scene;
layout(rgba32ui,binding=12) readonly uniform uimage2D vis;

void insertCell(uint id, uint q) {
    if (id == BOLT_INVALID_ID) return;
    uint h = (id * 2654435769u) & (HASH - 1);
    for (uint n=0; n<HASH; ++n, h=(h+1)%HASH) {
        uint prev = atomicCompSwap(frame.keys[h], 0, id+1);
        if (prev == id+1) return;
        if (prev != 0) continue;
        atomicOr(frame.bits[h/32], 1u<<(h%32));
        uint i = atomicAdd(frame.count,1);
        if (i < CAP) {
            frame.ids[i] = id;
            frame.queue[q][atomicAdd(frame.tail[q],1)] = id;
        } else atomicOr(frame.faults,1);
        return;
    }
    atomicOr(frame.faults,1);
}

bool demanded(uint id) {
    uint h = (id * 2654435769u) & (HASH - 1);
    for (uint n=0; n<HASH; ++n, h=(h+1)%HASH) {
        if ((frame.bits[h/32] & (1u<<(h%32))) == 0) return false;
        if (frame.keys[h] == id+1) return true;
    }
    return false;
}

// Accept entering faces only. Coincident boundaries never require an origin offset.
uint enterRegion(vec3 o, vec3 d, float lo, inout float hi, uint skip) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq,regions,gl_RayFlagsNoOpaqueEXT,255,o,lo,d,hi);
    while (rayQueryProceedEXT(rq)) {
        uint cell = rayQueryGetIntersectionInstanceCustomIndexEXT(rq,false);
        if (cell == skip) continue;
        uint f = faceId[regionFirst[cell]+rayQueryGetIntersectionPrimitiveIndexEXT(rq,false)];
        if (dot(normal[f].xyz,d) < 0) rayQueryConfirmIntersectionEXT(rq);
    }
    if (rayQueryGetIntersectionTypeEXT(rq,true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return BOLT_INVALID_ID;
    hi = rayQueryGetIntersectionTEXT(rq,true);
    uint id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq,true);
    return faceId[regionFirst[id]+rayQueryGetIntersectionPrimitiveIndexEXT(rq,true)];
}

uint mixBits(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float rand01(inout uint seed) {
    return (float(mixBits(++seed)>>9) + 0.5) / 8388608.0;
}
vec3 cosineRay(vec3 n, float u, float v) {
    vec3 t = normalize(cross(n,abs(n.x)<0.8 ? vec3(1,0,0) : vec3(0,1,0)));
    float a = v*2*BOLT_PI;
    return sqrt(1-u)*n + sqrt(u)*(cos(a)*t + sin(a)*cross(n,t));
}
#endif
