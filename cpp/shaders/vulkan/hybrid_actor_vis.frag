#version 460
layout(location = 0) flat in uvec2 ids;
layout(location = 1) in vec2 bary;
layout(location = 0) out uvec4 visibility;

void main() {
    visibility = uvec4(ids, floatBitsToUint(bary));
}
