#version 460
#include "common.glsl"

layout(location = 0) in vec4 position_part;
layout(location = 0) flat out uvec2 ids;
layout(location = 1) out vec2 bary;
layout(push_constant) uniform Draw {
    GpuCamera camera;
    vec4 row[3];
};

void main() {
    vec4 p = vec4(position_part.xyz, 1.0);
    gl_Position = bolt_project_pinhole(camera, vec3(dot(row[0], p), dot(row[1], p), dot(row[2], p)));
    ids = uvec2(0x80000000u | uint(position_part.w), uint(gl_VertexIndex) / 3u);
    uint corner = uint(gl_VertexIndex) % 3u;
    bary = vec2(corner == 1u, corner == 2u);
}
