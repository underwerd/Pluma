#pragma once

#include <functional>

#include "bolt/vulkan/read_gpu.hpp"

namespace bolt::vk {

    // Independent device-local copies. The source tables can be released after construction.
    class GpuU8OperatorAssets {
    public:
        GpuU8OperatorAssets(const VkContext&, const GpuCellAssetTable&, const GpuTransportLinks&);
        ~GpuU8OperatorAssets();
        GpuU8OperatorAssets(const GpuU8OperatorAssets&) = delete;
        GpuU8OperatorAssets& operator=(const GpuU8OperatorAssets&) = delete;

        // Allocated buffer lengths, excluding alignment, solver vectors and temporary inputs.
        uint64_t vram_bytes() const;
        uint64_t weight_bytes() const;  // includes the FP32 scales
        uint32_t unknown_count() const;

    private:
        friend class AmortizedSolverGpu;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // One deposit. Multiple groups may contribute to the same unknown. The IN mask
    // routes each entry to laid_in, all others to S. Groups can be lamps or cells.
    struct DynamicSource {
        uint32_t unknown, group;
        Colour value;
    };

    struct DynamicLightScale {
        std::vector<Colour> groups;
        // Predict from cached responses, or rescale common RGB gain changes if uncached.
        // Disable to measure the unassisted warm start.
        bool predict = true;
    };

    // Empty arrays assign all direct emitters of that type to group zero.
    // Assign area lights by their emissive material, keeping the original sampling CDF.
    struct FlightLightGroups {
        uint32_t environment = 0;
        std::vector<uint32_t> materials, points, spots, suns;
    };

    struct FrameGpuTimes {
        double solve_step_gpu_ms = 0;
        double patch_update_gpu_ms = 0;
    };

    class AmortizedSolverGpu {
    public:
        // The context and compressed operators must outlive this solver.
        // Optional setup work for a small fixed set of lights. With response_rounds > 0,
        // solve each group in isolation and cache its RHS and x. This costs two vec4
        // vectors per group and allows predicting switches from black without history.
        AmortizedSolverGpu(const GpuU8OperatorAssets&, uint32_t group_count, const std::vector<DynamicSource>&,
                           uint32_t response_rounds = 0);
        uint64_t response_bytes() const;
        ~AmortizedSolverGpu();
        AmortizedSolverGpu(const AmortizedSolverGpu&) = delete;
        AmortizedSolverGpu& operator=(const AmortizedSolverGpu&) = delete;

        // One async submission on the context queue. No convergence test or vector download.
        // The first call and restart begin at the current b. Later calls retain the full
        // iterate including G's IN deposits. Round counts are independent of frame parity.
        void step_frame(uint32_t rounds_per_frame, const DynamicLightScale&, bool restart = false);

        // Run independent room work on the main queue while the secondary
        // compute family solves. The callback must not access solver storage.
        // The patch update and all returned views remain on the main queue.
        void step_with_graphics(uint32_t rounds, const DynamicLightScale&, const std::function<void()>& graphics);

        // Stable vec4 buffers for same-queue consumers. IN slots in u are zero.
        const GpuBuffer& u() const;
        const GpuBuffer& in_field() const;

        // Once, after a converged unit-gain step, capture the per-cell incident reference
        // on device. Later steps update direct emitters, patches, slopes and triangle
        // fallbacks before returning control of the queue to Flight. Both input GPU
        // objects must outlive this solver. The two returned views are borrowed.
        // Optionally supply isolated Flight fields for groups [0, group_count-1)
        // in the same patch layout. Used only during setup, with cached responses.
        // The remaining group's residual follows from the all-on reference.
        void attach_flight(const AssembledScene&, const GpuScene&, const GpuFlightField&, const FlightLightGroups& = {},
                           const std::vector<const GpuFlightField*>& unit_fields = {});
        const GpuScene& flight_scene() const;
        const GpuFlightField& flight_field() const;
        uint64_t flight_extra_bytes() const;

        // Optional blocking diagnostic for the last submitted frame.
        FrameGpuTimes last_timing() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::vk
