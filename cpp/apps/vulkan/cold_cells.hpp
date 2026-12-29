#pragma once

#include "bolt/core/for_all.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/empty/scene_sources.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/geometry/slice.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace bolt::vk::frame {
    // Static formula subset of unified_scene. Preserve the frontend's exact
    // ownership, plane tolerance and cell indices. Only construction of the
    // independent regions is parallel. Formula binding happens later.
    inline std::vector<UnifiedCell> cold_cells(const std::shared_ptr<const Scene>& scene, int n, int k,
                                               const KindChoice& kind) {
        using Timer = std::chrono::steady_clock;
        const auto start = Timer::now();
        const auto own = own_scene(*scene);
        const auto cut = Timer::now();
        const auto meshes = mesh_index(scene->triangles);
        Real extent = 0;
        for (const auto& t : scene->triangles) {
            for (auto p : t.p) {
                extent = std::max({extent, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
        }
        const Real tolerance = numerics().plane_group_distance * extent;
        std::vector<uint64_t> textures;
        for (const auto& texture : scene->textures) {
            textures.push_back(texture_number(texture));
        }
        std::vector<UnifiedCell> cells(scene->regions.size() + 1);
        const auto indexed = Timer::now();
        for_all(scene->regions.size(), 1, [&](size_t i) {
            const auto& r = scene->regions[i];
            const auto& pieces = own.cells[i];
            auto refusal = formula_refusal(*scene, pieces, nullptr);
            if (!refusal.empty()) {
                throw std::invalid_argument("Cold formula region: " + refusal);
            }
            const TriangleRegion region(scene, int(i), pieces, r.n > 0 ? r.n : n, r.K > 0 ? r.K : k,
                                        blocked_sets(meshes, r), tolerance, textures, nullptr,
                                        body_sections(*scene, meshes, r));
            cells[i] = formula_cell(region.unified_cell(), scene, pieces, kind.lattice, nullptr, r.name,
                                    region.lobe_of(), region.event_place(), region.event_start(),
                                    region.lobe_kernel_of(), region.lobe_kernels_of());
        });
        // The empty-space source samples the bounding sphere of region corners.
        Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
        for (const auto& r : scene->regions) {
            for (int f = 0; f < r.face_count(); f++) {
                for (Vec3 p : r.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
        }
        if (scene->regions.empty()) {
            hi = lo = {};
        }
        cells.back() = scene_empty_space(*scene, Real(.5) * (lo + hi), Real(.5) * length(hi - lo), kind.sky_d,
                                         kind.sources_as_rays);
        using Millis = std::chrono::duration<double, std::milli>;
        std::printf("ownership_ms=%.3f index_ms=%.3f regions_ms=%.3f\n", Millis(cut - start).count(),
                    Millis(indexed - cut).count(), Millis(Timer::now() - indexed).count());
        return cells;
    }
}  // namespace bolt::vk::frame
