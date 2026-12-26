// Unbiased Vulkan 1.3 GPU path tracer reference (VK_KHR_ray_query compute, Pluma material laws,
// NEE + balance-heuristic MIS + Russian roulette) with GPU-resident multi-batch accumulation,
// hardware GPU timestamp profiling per batch, and Equal-Time budget execution.
#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    // Maximum batches recorded into one command buffer / one TimestampProfiler scope pool.
    static constexpr uint32_t PT_MAX_GROUP_BATCHES = 64u;

    struct PathTraceOptions {
        uint32_t max_bounces = 16;        // max non-delta (smoothing) events per path (k = 0 is first surface hit)
        uint32_t roulette_from = 3;       // Russian roulette begins at non-delta bounce index >= roulette_from
        uint32_t max_sharp_bounces = 64;  // max consecutive delta mirror/glass bounces in one sharp chain
        uint64_t stream = 0;              // optional seed offset added to pixel stream key (0 = Pluma pixel keys)
        bool jitter = true;               // subpixel jitter in [0, 1)^2 (false = fixed pixel centre 0.5, 0.5)
        bool enable_nee = true;           // next-event estimation + MIS (false = pure BSDF walk)
    };

    struct PathTraceStats {
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t spp_completed = 0;
        double total_gpu_ms = 0.0;  // sum of GPU compute-stage timestamp durations of all counted batches
        double ms_per_spp = 0.0;
        uint64_t primary_rays = 0;
        uint64_t bounce_rays = 0;
        uint64_t shadow_rays = 0;
        uint64_t total_rays = 0;        // primary + bounce closest-hit rays
        uint64_t total_segments = 0;    // primary + bounce + shadow segments
        double segments_per_pixel = 0.0;
        double segments_per_pixel_per_spp = 0.0;
        double msegs_per_s = 0.0;
        uint64_t shader_nan_samples = 0;  // paths whose raw estimator produced NaN/Inf (guarded to 0)
        double pipeline_compile_ms = 0.0;
    };

    struct PathTraceResult {
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t spp_completed = 0;
        std::vector<float> rgb;  // mean linear HDR RGB over spp_completed samples, size H * W * 3
        PathTraceStats stats{};
    };

    struct ProgressiveTraceStep {
        uint64_t spp_completed = 0;
        double batch_gpu_ms = 0.0;
        uint64_t primary_rays = 0;
        uint64_t bounce_rays = 0;
        uint64_t shadow_rays = 0;
        uint64_t shader_nan_samples = 0;
    };

    // Reusable GPU path tracer bound to an uploaded GpuScene (Scene-TLAS, materials, bindless
    // textures, rough tables, lamps, sky). The caller retains ownership of VkContext and GpuScene,
    // which must outlive this object.
    class PathtraceGpu {
    public:
        PathtraceGpu(const VkContext& ctx, const GpuScene& scene);
        ~PathtraceGpu();
        PathtraceGpu(const PathtraceGpu&) = delete;
        PathtraceGpu& operator=(const PathtraceGpu&) = delete;

        // Fixed-sample rendering in batches of batch_spp until spp_completed == spp.
        PathTraceResult render_spp(const GpuCamera& camera, uint32_t spp, uint32_t batch_spp,
                                   const PathTraceOptions& options = {});

        // Equal-time rendering: accumulates whole batches of batch_spp until the sum of GPU
        // timestamp durations reaches time_budget_ms (optionally capped at max_spp > 0).
        // Every completed batch contributes whole samples, so the mean image is unbiased at spp_completed.
        PathTraceResult render_time_budget(const GpuCamera& camera, double time_budget_ms, uint32_t batch_spp,
                                           uint32_t max_spp = 0, const PathTraceOptions& options = {});

        // Interactive GPU-resident progressive accumulation: ensures accumulation buffer capacity,
        // optionally clears accumulation on camera/light/scene cuts, and appends batch_spp samples
        // without image readback. Divide accum_buffer() by progressive_spp() on GPU to display.
        void ensure_resolution(uint32_t width, uint32_t height);
        // Call after changes to emissive material or environment distributions.
        // Uses the same-sized scene tables and starts a fresh accumulation.
        void refresh_light_cdfs();
        ProgressiveTraceStep step_progressive(const GpuCamera& camera, uint32_t batch_spp, bool reset_accum,
                                              const PathTraceOptions& options = {});
        const GpuBuffer& accum_buffer() const { return accum_buf_; }
        uint64_t progressive_spp() const { return progressive_spp_; }

        double pipeline_compile_ms() const;

    private:
        void ensure_accum_capacity(uint32_t pixel_count);
        void update_accum_descriptor();
        void clear_accum();

        struct BatchGroupResult {
            std::vector<double> batch_ms;
            std::vector<std::array<uint32_t, 4>> batch_counters;
        };
        BatchGroupResult submit_group(const GpuCamera& camera, const PathTraceOptions& options,
                                      const std::vector<std::pair<uint32_t, uint32_t>>& group);
        PathTraceResult finish_result(uint32_t width, uint32_t height, uint64_t spp_completed, double total_gpu_ms,
                                      const PathTraceStats& accum_stats) const;

        const VkContext* ctx_ = nullptr;
        const GpuScene* scene_ = nullptr;

        ComputePipeline pipe_{};
        GpuBuffer accum_buf_{};
        GpuBuffer stats_buf_{};
        GpuBuffer stats_staging_{};
        GpuBuffer area_power_cdf_buf_{};
        GpuBuffer sky_cdf_buf_{};
        TimestampProfiler profiler_{};

        uint32_t accum_pixels_ = 0;
        uint32_t prog_width_ = 0;
        uint32_t prog_height_ = 0;
        uint64_t progressive_spp_ = 0;
        double pipeline_compile_ms_ = 0.0;
    };

}  // namespace bolt::vk
