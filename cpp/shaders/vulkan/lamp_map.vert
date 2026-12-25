#version 460
#include "common.glsl"

layout(location = 0) in vec4 in_pos;

layout(push_constant) uniform LampViewPush { GpuCamera view; };

void main() {
    gl_Position = bolt_project_pinhole(view, in_pos.xyz);
}
