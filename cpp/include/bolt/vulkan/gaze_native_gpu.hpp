// Option 2 streaming for a static scene. The provider is called only at the
// miss boundary, after the GPU has pinned this frame's working set.
#pragma once

#include <memory>
#include <span>

#include "bolt/backend/gaze/world.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"

namespace bolt::vk {
    struct NativeCounts {
        uint32_t capacity, waves, transport_samples, photons, crossings;
        uint32_t cold_rounds, warm_rounds, gather;
        uint64_t stream;
        uint32_t source_batches = 1;
    };

    // Offsets into the immutable device buffer are in 32-bit words. Rows are
    // reflected, through, private, then arrival. See gaze_native_asset.glsl.
    struct NativeOperator {
        GpuBuffer storage;
        uint32_t entries, unknowns, squares, rows, terms, faces, pieces, planes, emission, landing, arrivals;
        std::vector<Real> inverse_area;
        bool directional;
        std::vector<GpuPatchField> patches;
        std::vector<int32_t> entry_faces;
        Real largest_column, largest_row;
        uint32_t excess_rows;
    };

    struct NativeField {
        int id;
        uint32_t entries, unknowns;
        GpuBuffer field;
        const NativeOperator* op;
    };

    struct NativeProfile {
        Real build{}, prepare{}, layout{}, geometry{}, pack{}, arrivals{}, flight{};
    };

    class CellOperatorProvider {
    public:
        NativeProfile profile;
        virtual ~CellOperatorProvider() = default;
        // Optional refresh of chart and triangle support after a change in light.
        virtual GpuFlightField project(const VkContext&, const GpuScene&, std::span<const NativeField>) { return {}; }
        virtual void evict(int) {}
        virtual void prepare(std::span<const int> cells) = 0;
        // Transfer ownership of a device-addressable immutable cell to the cache.
        virtual NativeOperator supply(const VkContext& ctx, int cell) = 0;
    };

    // Measure missing cells with the existing per-cell builder.
    std::unique_ptr<CellOperatorProvider> native_provider(gaze::World& world, const Scene* scene = nullptr);

    // Install before unified_scene. A null binding requests the measured CPU path.
    std::shared_ptr<bolt::detail::FormulaBatch> native_batch(const VkContext&, const Scene&, const GpuScene&,
                                                             KindChoice&, int k);
    std::unique_ptr<CellOperatorProvider> operator_full_provider(const VkContext&, const Scene&, const GpuScene&,
                                                                 const Carrier&, KindChoice, int k, FieldBuildCounts);

    struct NativeFrame {
        uint32_t visible, active, misses, edges, direct, continued, truncated, landed, rounds, excess_rows;
        Real largest_column, largest_row, raster_vis, bfs_region, cache_miss_measure, transport, gpu_sources,
            warm_solve, projection, readout, total_frame_ms;
        std::vector<Real> rgb;
    };

    struct NativeLight {
        uint32_t id, entries, unknowns;
        std::vector<int32_t> faces, open;
        std::vector<Real> scattered;
        std::vector<Real> values;  // x, y, z, p in cell-local order
    };

    class GazeNativeGpu {
    public:
        // Context, scene and provider outlive the engine. Camera dimensions stay fixed.
        GazeNativeGpu(const VkContext& ctx, const GpuScene& scene, const Carrier& carrier,
                      CellOperatorProvider& provider, const NativeCounts& counts, uint32_t width, uint32_t height);
        ~GazeNativeGpu();
        NativeFrame render(const Camera& camera, bool download);
        // Explicit diagnostic readback, outside the frame.
        std::vector<NativeLight> light() const;
        std::vector<int32_t> visibility() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}  // namespace bolt::vk
