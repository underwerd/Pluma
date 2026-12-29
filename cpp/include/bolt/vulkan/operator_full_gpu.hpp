#pragma once
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {
    struct OperatorFullStats {
        uint32_t pairs, arrivals, fault, terms;
        Real max_column;
        uint32_t rays, refined, exits;
        uint32_t glass, coat, alpha, mapped;
        std::array<uint32_t, 3> bucket_rows, bucket_terms;
    };

    // Single static scene. Attach before unified_scene, then build once on the resulting cells.
    // Owns the returned solver table until destruction. The context and scene uploads must outlive it.
    class OperatorFullGpu {
    public:
        OperatorFullGpu(const VkContext&, const Scene&, const GpuScene&);
        ~OperatorFullGpu();
        bool attach(KindChoice&, int k);
        // The host declarations contain no F. Export E_x and first-ray weights only for a CPU exit relation.
        Operators build(std::vector<UnifiedCell>&, AssembledScene&, const FieldBuildCounts&, const Carrier&,
                        const Channels&, bool export_exits, bool timestamps);
        // Apply the independent relation's private exit shares once before solving.
        const GpuCellAssetTable& assets(const EntryRelation&);
        // After packing independent solver assets and completing any raw uses,
        // invalidate assets() and release build buffers. Flight and lift_flux remain valid.
        void release_build_storage();
        FieldSolution flight(const GpuSolveResult&, const GpuSolveBuffers&, const EntryRelation&,
                             const std::vector<Colour>& incident);
        // In cell order, lift OUT and private flux to the same square grid, retaining
        // a single state for each Lambertian patch. IN is zero in published u.
        std::vector<Colour> lift_flux(const std::vector<Colour>& u, int grid) const;
        OperatorFullStats stats() const;
        uint64_t bytes() const;
        const std::vector<TimestampScope>& timings() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}  // namespace bolt::vk
