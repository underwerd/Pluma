#extension GL_EXT_buffer_reference : require
#include "gaze_native_state.glsl"

layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer Data { uint words[]; };
layout(buffer_reference,std430) buffer Light { vec4 x[]; };
layout(buffer_reference,std430,buffer_reference_align=8) buffer Links { uvec2 items[]; };
struct Cell {
    Data data;
    Light field;
    Links rows;
    Links scratch;
    uvec4 shape; // entries, private states, K, first CSR row
    uvec4 base;  // terms, face index, piece index, polygon data
    uvec4 atlas; // patch offset, count, reserved
};
layout(std430,binding=13) readonly buffer Assets { Cell assets[]; };
layout(std430,binding=14) buffer Edges { uvec2 edges[]; };
layout(std430,binding=15) buffer Surface { GpuPatchField patches[]; };
layout(std430,binding=16) buffer Ranges { GpuCellFieldRange ranges[]; };

uint slotOf(uint id) { return directory[id].z-1; }
uint sizeOf(Cell c) { return 3*c.shape.x+c.shape.y; }

vec2 pointAt(Data a,uint i) {
    return uintBitsToFloat(uvec2(a.words[i],a.words[i+1]));
}
float wedge(vec2 a, vec2 b) { return a.x*b.y-a.y*b.x; }

// Inverse concentric square map (core/squares.hpp), either side of a face.
uint binOf(vec2 d, uint K) {
    float r = length(d);
    float a = r>0 ? atan(d.y,d.x)*4/BOLT_PI : 0;
    if (a < -1) a+=8;
    vec2 q = a<1 ? vec2(1,a) : a<3 ? vec2(2-a,1) : a<5 ? vec2(-1,4-a) : vec2(a-6,-1);
    uvec2 st = uvec2(clamp(0.5*(1+r*q)*K,vec2(0),vec2(K-1)));
    return st.x+K*st.y;
}

// Exact contact-part lookup, with half-open position cells. A blocked face
// or an inactive destination has no receiving unknown.
uint entryAt(uint f,vec3 p,vec3 d) {
    GpuRegionFace face = faces[f];
    uint id = face.ids.x;
    if (!demanded(id)) return BOLT_INVALID_ID;
    Cell c = assets[slotOf(id)];
    Data a = c.data;
    uint off = c.base.y+3*face.ids.y;
    uvec2 dim = uvec2(a.words[off],a.words[off+1]);
    vec3 u = face.eu_vv.xyz/face.origin_uu.w, v = face.ev_area.xyz/face.eu_vv.w;
    vec3 r = p-face.origin_uu.xyz;
    vec2 st = vec2(dot(r,u)/face.origin_uu.w,dot(r,v)/face.eu_vv.w);
    uvec2 tile = uvec2(clamp(st*dim,vec2(0),vec2(dim-1)));
    uint bucket = a.words[off+2]+tile.x+dim.x*tile.y;
    for(uint j=a.words[bucket]; j<a.words[bucket+1]; ++j) {
        uint h = c.base.w+a.words[j];
        uint end = h+3;
        for(uint l=0;l<a.words[h+2];++l) {
            uint count = a.words[end];
            end+=2;
            vec2 prev = pointAt(a,end+2*(count-1));
            bool inside = true;
            for(uint i=0;i<count;++i) {
                vec2 next = pointAt(a,end+2*i);
                if (wedge(next-prev,st-prev)<-pc.planeTolerance*length(next-prev)) inside=false;
                prev = next;
            }
            if (inside) return a.words[h+1]+binOf(vec2(dot(d,u),dot(d,v)),c.shape.z);
            end+=2*count;
        }
    }
    return BOLT_INVALID_ID;
}
