#pragma once
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"

namespace bolt::vk {
    // K=4 for angularly sensitive cells, K=2 for rough dielectrics and
    // directionally lit diffuse faces, diffuse_k for the remaining planar cells.
    std::vector<CellCounts> adaptive_k_counts(const Scene&, const Ownership&, int n, int diffuse_k, Real min_roughness);
}  // namespace bolt::vk
