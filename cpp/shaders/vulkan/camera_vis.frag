#version 460

layout(location = 0) flat in uint v_cell_id;
layout(location = 1) flat in uint v_tri_id;
layout(location = 2) in vec2 v_bary;

layout(location = 0) out uvec4 out_vis;

void main() {
    out_vis = uvec4(v_cell_id, v_tri_id, floatBitsToUint(v_bary.x), floatBitsToUint(v_bary.y));
}
