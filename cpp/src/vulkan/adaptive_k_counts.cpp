#include "bolt/vulkan/adaptive_k_counts.hpp"
#include <cmath>
#include <stdexcept>

namespace bolt::vk {
    std::vector<CellCounts> adaptive_k_counts(const Scene& scene, const Ownership& owned, int n, int diffuse_k,
                                              Real min_roughness) {
        if (owned.cells.size() != scene.regions.size() || n <= 0 || (diffuse_k != 1 && diffuse_k != 2) ||
            !(min_roughness >= 0 && min_roughness <= 1)) {
            throw std::invalid_argument("Invalid adaptive direction policy");
        }
        std::vector<CellCounts> result;
        for (const auto& pieces : owned.cells) {
            int k = diffuse_k;
            for (const auto& p : pieces) {
                const auto& m = scene.materials.at(p.material);
                // Interior surfaces change the visible exit distribution and their
                // patch partition can change with the angular crease criterion.
                if (p.face < 0 || m.mirror || m.transmission > 0 || m.coat.present() || m.normal.present() ||
                    m.opacity.partial() || (m.gltf && (m.metallic > 0 || m.roughness < min_roughness)) ||
                    dot(m.emitted, m.emitted) > 0) {
                    k = 4;
                    break;
                }
                if (m.gltf) {
                    k = 2;
                }
                for (const auto& sun : scene.directionals) {
                    if (dot(p.frame.m, sun.direction) < 0 && dot(sun.irradiance, sun.irradiance) > 0) {
                        k = 2;
                    }
                }
                for (const auto& spot : scene.spots) {
                    for (auto v : p.p) {
                        Vec3 d = v - spot.position;
                        if (dot(d, p.frame.m) < 0 && dot(d, spot.axis) >= length(d) * std::cos(spot.outer_angle)) {
                            k = 4;
                        }
                    }
                }
                if (k == 4) {
                    break;
                }
            }
            result.push_back({n, k});
        }
        return result;
    }
}  // namespace bolt::vk
