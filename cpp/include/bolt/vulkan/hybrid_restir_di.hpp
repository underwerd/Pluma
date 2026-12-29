#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "bolt/vulkan/raster_gpu.hpp"

namespace bolt::vk {

    struct HybridRestirOptions {
        uint32_t candidates = 16;     // 16 or 32 initial light samples
        uint32_t max_history = 20;    // maximum previous candidate count
        uint32_t neighbors = 3;       // 3..5
        uint32_t spatial_passes = 1;  // 0..2
        float radius = 16.0f;         // pixels
        float light_scale = 1.0f;     // uniform scale, including zero, preserves history
        uint32_t seed = 11;
        bool temporal = true;
        bool reset_history = false;
        bool test_neighbors = false;  // optional extra visibility rays during spatial resampling
        bool download_rgb = false;    // render() only
        bool adaptive_candidates = false;  // halve the budget in dim, stable subgroups
    };

    struct HybridRestirResult {
        std::vector<float> direct_rgb;  // linear RGB triples, no sky, self-emission or indirect light
        double initial_ms = 0, temporal_ms = 0, spatial_ms = 0, shade_ms = 0, total_ms = 0;
    };

    // One instance per fixed scene and visibility target. Both and the context must outlive it.
    // Recreate on scene/light edits or resize. Re-render visibility for the supplied camera first.
    class HybridRestirDiGpu {
    public:
        // If an area proposal exists, up to exact_lamp_budget point/spot
        // emitters can be summed exactly instead of competing in reservoirs.
        HybridRestirDiGpu(const VkContext& ctx, const GpuScene& scene, const GpuVisibilityBuffer& visibility,
                          uint32_t exact_lamp_budget = 0);
        ~HybridRestirDiGpu();
        HybridRestirDiGpu(const HybridRestirDiGpu&) = delete;
        HybridRestirDiGpu& operator=(const HybridRestirDiGpu&) = delete;

        // Update an exact point emitter or one with nonzero proposal support.
        // Keeps the PMF fixed and resets reuse. Wait for any prior use externally.
        void update_point_lamp(uint32_t index, const GpuPointLamp& lamp);

        // Record once per frame and submit in order on one queue. No CPU waits or readbacks.
        // Callers must complete all uses before destruction. History advances when recorded.
        void record(VkCommandBuffer cmd, const GpuCamera& camera, const HybridRestirOptions& options = {});
        const GpuBuffer& direct_rgb() const { return output_; }  // persistent fp32 RGB storage + transfer source

        // Synchronous profiling convenience for standalone use.
        HybridRestirResult render(const GpuCamera& camera, const HybridRestirOptions& options = {});

    private:
        void dispatch(VkCommandBuffer, const GpuCamera&, const HybridRestirOptions&, TimestampProfiler*);
        void destroy() noexcept;

        const VkContext& ctx_;
        uint32_t width_, height_, light_count_ = 0, sampled_count_ = 0, frame_ = 0;
        std::vector<float> point_pmf_;
        bool history_ = false;
        std::array<ComputePipeline, 4> pipes_{};
        std::array<GpuBuffer, 2> hits_{}, history_res_{};
        GpuBuffer lights_{}, aliases_{}, initial_{}, spatial_{}, output_{}, prev_camera_{};
        TimestampProfiler profiler_;
    };
}  // namespace bolt::vk
