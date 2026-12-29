#version 460
#define VERTEX
#include "gaze_native_state.glsl"
layout(location=0) flat out uint cell;
layout(location=1) flat out uint tri;
layout(location=2) out vec2 bary;
void main() {
    uint index = uint(gl_VertexIndex)/3;
    uint lo = 0, hi = min(CAP,frame.count);
    while (lo+1 < hi) {
        uint mid = (lo+hi)/2;
        if (frame.prefix[mid] <= index) lo = mid;
        else hi = mid;
    }
    cell = frame.ids[lo];
    tri = first[cell]+index-frame.prefix[lo];
    uint corner = uint(gl_VertexIndex)%3;
    vec3 x = corner==0 ? tris[tri].p0_u0.xyz : (corner==1 ? tris[tri].p1_v0.xyz : tris[tri].p2_u1.xyz);
    bary = vec2(corner==1,corner==2);
    gl_Position = bolt_project_pinhole(pc.camera,x);
}
