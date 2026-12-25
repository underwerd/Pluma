#version 460
#include "common.glsl"

layout(location = 0) in vec4 in_pos;

layout(set = 0, binding = 0) readonly buffer TriMetaBuf { GpuTriangleMeta tris[]; };

layout(push_constant) uniform CameraPush { GpuCamera cam; };

layout(location = 0) flat out uint v_cell_id;
layout(location = 1) flat out uint v_tri_id;
layout(location = 2) out vec2 v_bary;

void main() {
    uint tri_id = uint(gl_VertexIndex) / 3u;
    uint corner = uint(gl_VertexIndex) % 3u;
    gl_Position = bolt_project_pinhole(cam, in_pos.xyz);
    v_cell_id = uint(tris[tri_id].ids0.y);
    v_tri_id = tri_id;
    v_bary = (corner == 0u) ? vec2(0.0, 0.0) : (corner == 1u ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
}
