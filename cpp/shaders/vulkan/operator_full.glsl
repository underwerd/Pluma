// Shared std430 ABI. A node represents both a source and the reverse of a destination.
// Entry nodes map to opposite OUT squares. Private nodes map to their own arriving states.
#extension GL_EXT_shader_atomic_float : require
#include "common.glsl"
layout(local_size_x=128) in;
layout(push_constant) uniform Args {
    uint nodes, jobs, maxPairs, maxEvents;
    uint maxTerms, phase, step, cells;
    float lossShare, gain;
    uint lattice, maxSweeps;
} pc;
uint index1D() {
    return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 128u;
}
struct Cell {
    vec3 origin; float selfHit;
    uint first, entryEnd, end, K;
    uint faces, faceEnd, heads, pieces;
    float measure; uint headCount, firstTri, unused;
};
struct Node {
    uint cell, col, target; int patchId;
    uint first, count, fineFirst, fineCount;
    float measure; uint bin, bins, materialRow;
};
struct Face {
    vec3 origin; uint grid;
    vec3 u; uint nu;
    vec3 v; uint nv;
    vec3 normal; float margin;
    vec2 lo, scale;
};
struct Polygon {
    uint first, end; int node, fragment;
};
struct Piece {
    vec3 base; uint tri;
    vec3 e1; int next;
    vec3 e2; int mesh;
    vec3 t1; int plane;
    vec3 t2; uint first;
    vec3 normal; uint end;
};
struct Fragment {
    uint piece, first, end, flags;
    int front, back; uint pad0, pad1;
};
struct Patch {
    vec3 u; int first;
    vec3 v; int isUniform;
    vec3 normal; int side;
};
struct SamplePoint {
    vec3 pos; float measure;
    int fragment; uint face;
    int unused0, unused1;
};
struct Row {
    uint first, count, cursor, refine;
    float sink, density, scale0, scale1;
    float logSum, bestSum, bestScale, loss;
    uint root, bestStep; float componentLoss, bestLoss;
};
struct Edge { uint dest; float weight; };
struct Event {
    vec3 point; uint fragment;
    vec3 viewer; uint node;
    float weight; uint fromEntry; float distance;
};
struct Bin { uint row; float r,g,b; };
struct Response { float x,z,r,g,b; };
struct Account { float loss, previous; uint stop, pad; };
layout(std430,binding=8) readonly buffer Cells { Cell cells[]; };
layout(std430,binding=9) readonly buffer Nodes { Node nodes[]; };
layout(std430,binding=10) readonly buffer Faces { Face faces[]; };
layout(std430,binding=11) readonly buffer Polygons { Polygon polys[]; };
layout(std430,binding=12) readonly buffer Planes { vec4 planes[]; };
layout(std430,binding=13) readonly buffer Heads { int heads[]; };
layout(std430,binding=14) readonly buffer Pieces { Piece pieces[]; };
layout(std430,binding=15) readonly buffer Fragments { Fragment fragments[]; };
layout(std430,binding=16) readonly buffer Patches { Patch patches[]; };
layout(std430,binding=17) readonly buffer Points { SamplePoint points[]; };
layout(std430,binding=18) readonly buffer Work { uvec2 jobs[]; };
layout(std430,binding=19) buffer Rows { Row rows[]; };
layout(std430,binding=20) buffer Stats {
    uint pairs, arrivals, fault, terms;
    uint maxColumn, rays, refined, exits;
    uint glass, coat, alpha, mapped;
    uint bucketRows[3], bucketTerms[3];
} stat;
layout(std430,binding=21) buffer Pairs { uvec3 pairs[]; };
layout(std430,binding=22) buffer Graph { Edge edges[]; };
layout(std430,binding=23) buffer Scratch { Edge scratchEdges[]; };
layout(std430,binding=24) buffer Events { Event events[]; };
layout(std430,binding=25) buffer MaterialBins { Bin bins[]; };
layout(std430,binding=26) buffer Responses { Response response[]; };
layout(std430,binding=27) buffer Scan { uint offsets[]; };
layout(std430,binding=28) buffer Pointers { uint ptr[]; };
layout(std430,binding=29) buffer Buckets { uvec4 buckets[]; };
layout(std430,binding=30) buffer Columns { uint column[]; };
layout(std430,binding=31) buffer Values { vec4 value[]; };
layout(std430,binding=32) buffer Accounts { Account account[]; };
layout(std430,binding=33) buffer Departures { vec4 departure[]; };
layout(std430,binding=34) readonly buffer Solved { vec4 flux[]; };
layout(std430,binding=35) readonly buffer Incoming { vec4 incoming[]; };
layout(std430,binding=36) buffer ArrivalFlux { vec4 field[]; };
layout(std430,binding=37) buffer Descriptors { uvec4 descs[]; };
layout(std430,binding=38) buffer Targets { uint targets[]; };
layout(std430,binding=39) readonly buffer Directions { vec4 directions[]; };
layout(std430,binding=40) readonly buffer ExitScale { float exitScale[]; };
layout(std430,binding=41) buffer Passage { uvec4 passage[]; };

int squareOf(vec3 w, vec3 u, vec3 v, int K) {
    vec2 p=vec2(dot(w,u),dot(w,v));
    float r=length(p), q=BOLT_PI*0.25;
    float phi=r>0 ? atan(p.y,p.x) : 0;
    if (phi < -q) phi+=8*q;
    vec2 s;
    if (phi<q) s=vec2(r,phi*r/q);
    else if(phi<3*q) s=vec2(-(phi-2*q)*r/q,r);
    else if(phi<5*q) s=vec2(-r,-(phi-4*q)*r/q);
    else s=vec2((phi-6*q)*r/q,-r);
    ivec2 xy=clamp(ivec2(floor((s+1)*(.5*K))),ivec2(0),ivec2(K-1));
    return xy.x + K*xy.y;
}
int stateOf(int p, vec3 w, int K) {
    if(p<0) return -1;
    Patch a=patches[p];
    if(a.isUniform==1) return a.first;
    float z=dot(w,a.normal);
    if(z<=0) {
        w-=z*a.normal;
        if(dot(w,w)==0) return -1;
        w=normalize(w);
    }
    return a.first+squareOf(w,a.u,a.v,K);
}
