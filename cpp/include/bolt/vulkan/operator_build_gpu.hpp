// All crossings of a straight cell segment, and a scoped accelerator for formula operators.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {
    struct Scene;
}

namespace bolt::vk {
    class VkContext;
    struct GpuScene;

    struct CellTauRay {
        Vec3 origin;
        Real t_min = 0;
        Vec3 direction;
        Real t_max = 0;
    };

    struct CellTauHit {
        Real t;
        int triangle;  // original Scene index
        Vec3 barycentric;
        bool front;  // entering a consistently wound solid
    };

    struct OperatorBuildStats {
        uint64_t batches = 0, submits = 0, rays = 0, hits = 0, max_hits = 0;
        uint64_t overflow_rays = 0, recovered_hits = 0, audited_rays = 0;
        double kernel_ms = 0, dispatch_ms = 0;
    };

    // Registers one tracer for this Scene on all formula workers, including nested OpenMP tasks.
    // Keep the context and both scenes alive and the queue otherwise idle until the scope ends.
    // With audit enabled, compare every ordered layer with the independent CPU tree.
    class ScopedFormulaTauGpu {
    public:
        ScopedFormulaTauGpu(const VkContext&, const Scene&, const GpuScene&, bool audit = false);
        ~ScopedFormulaTauGpu();
        ScopedFormulaTauGpu(const ScopedFormulaTauGpu&) = delete;
        ScopedFormulaTauGpu& operator=(const ScopedFormulaTauGpu&) = delete;

        // World-space rays against the complete triangles of one Scene-TLAS instance. Endpoints are
        // open. Formula builds use the same engine with their own clipped pieces in cell coordinates.
        std::vector<std::vector<CellTauHit>> trace(uint32_t cell_id, std::span<const CellTauRay> rays);
        OperatorBuildStats stats() const;

    private:
        struct Impl;
        std::shared_ptr<Impl> impl_;
    };
}  // namespace bolt::vk
