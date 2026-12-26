// GPU Region-TLAS Gaze look-transfer kernel (GazeLookGpu) and CPU look visibility / look_seen
// parity and speedup benchmark for Option 2 (render_gaze). Uses GpuScene::region_tlas directly.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/gaze/gaze.hpp"
#include "bolt/backend/gaze/look.hpp"
#include "bolt/backend/gaze/world.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    // One Gaze look ray (64 bytes = 4 x vec4/ivec4, std430 identical to GazeLookQuery in gaze_look.comp).
    struct alignas(16) GpuGazeLookQuery {
        float origin[4];      // xyz = world origin on origin cell's face, w = 0
        float dir_weight[4];  // xyz = unit world direction in entry's square, w = ray weight (measure)
        int32_t ids[4];       // x = origin_cell_id (skipped), y = origin_face, z = tag (entry slot), w = 0
        float bounds[4];      // x = t_min, y = t_max, z = 0, w = 0
    };
    static_assert(sizeof(GpuGazeLookQuery) == 64, "GpuGazeLookQuery must match gaze_look.comp (64 B)");

    // One Gaze look hit (32 bytes = 2 x vec4/ivec4, std430 identical to GazeLookHit in gaze_look.comp).
    struct alignas(16) GpuGazeLookHit {
        float pos_t[4];  // xyz = world hit position (0 on sky), w = hit_t (-1 on sky)
        int32_t ids[4];  // x = hit_cell (-1 on sky), y = hit_face (-1 on sky), z = face_idx, w = hit_sky (1/0)
    };
    static_assert(sizeof(GpuGazeLookHit) == 32, "GpuGazeLookHit must match gaze_look.comp (32 B)");

    // Persistent Region-TLAS Gaze look-trace executor: pipeline, descriptor set and device/staging
    // buffers are created once and reused across batches and views. Safe for repeated trace calls.
    class GazeLookGpu {
    public:
        explicit GazeLookGpu(const VkContext& ctx);
        ~GazeLookGpu();
        GazeLookGpu(const GazeLookGpu&) = delete;
        GazeLookGpu& operator=(const GazeLookGpu&) = delete;

        // Uploads `queries` to GPU, records `iters` back-to-back dispatches on scene.region_tlas in a
        // single submission bracketed by TimestampProfiler timestamps, and downloads the last
        // dispatch's hits into `hits` when non-null. Returns per-dispatch GPU milliseconds (one entry
        // per dispatch). `wall_ms` (optional) receives host wall milliseconds of the whole submission
        // roundtrip including staging upload and download.
        std::vector<double> trace(const GpuScene& scene, const std::vector<GpuGazeLookQuery>& queries,
                                  std::vector<GpuGazeLookHit>* hits, int iters = 1, double* wall_ms = nullptr);

        uint32_t capacity() const { return capacity_; }
        uint64_t vram_bytes() const;

    private:
        void ensure_capacity(uint32_t count);
        void bind_scene(const GpuScene& scene);
        void update_io_descriptors();
        void destroy() noexcept;

        const VkContext* ctx_ = nullptr;
        ComputePipeline pipe_{};
        GpuBuffer query_buf_{};
        GpuBuffer hit_buf_{};
        GpuBuffer query_staging_{};
        GpuBuffer hit_staging_{};
        uint32_t capacity_ = 0;
        TimestampProfiler profiler_{};
        const GpuScene* bound_scene_ = nullptr;
    };

    struct GazeLookBenchOptions {
        int bench_iters = 20;                   // dispatches per timed submission
        int bench_reps = 3;                     // timed submissions per benchmark (median over all dispatches)
        uint64_t target_entries_a = 10000;      // target sampled in-entries for ray-level batch (Part A)
        uint64_t max_entries_look_seen = 8192;  // max in-entries for gaze::look_seen reference (Part B)
        float t_min = 1.0e-4f;                  // ray query t_min
    };

    struct GazeLookParityReport {
        // Part A: ray-level Region-TLAS parity and speedup across all active Gaze faces vs Carrier::first_region.
        uint64_t active_cells = 0;
        uint64_t active_faces_total = 0;
        uint64_t active_faces_sampled = 0;
        uint64_t asked_faces_total = 0;
        uint64_t rays = 0;
        uint64_t sky_rays_cpu = 0, sky_rays_gpu = 0;
        uint64_t hit_rays_cpu = 0, hit_rays_gpu = 0;
        uint64_t exact_face_sky_match = 0;
        uint64_t cell_sky_match = 0;
        double face_sky_parity_pct = 0.0;
        double cell_sky_parity_pct = 0.0;
        double max_rel_t_err = 0.0, mean_rel_t_err = 0.0;
        double cpu_serial_ms = 0.0;
        double cpu_omp_ms = 0.0;
        double gpu_dispatch_ms = 0.0;
        double gpu_roundtrip_ms = 0.0;
        double speedup_vs_serial_dispatch = 0.0;
        double speedup_vs_omp_dispatch = 0.0;
        double speedup_vs_serial_roundtrip = 0.0;

        // Part B: gaze::look_seen comparison on asked active faces (empty-space in-entries).
        uint64_t ls_asked_faces = 0;
        uint64_t ls_faces = 0;
        uint64_t ls_entries = 0;
        uint64_t ls_shared_entries_skipped = 0;
        uint64_t ls_rays = 0;
        long ls_cpu_points = 0;
        double ls_cpu_ms = 0.0;
        double ls_gpu_dispatch_ms = 0.0;
        double ls_mu_face_l1_rel = 0.0;     // face-to-face mu_ij L1 / sum CPU mu_ij
        double ls_sky_rel_err = 0.0;        // |sky_gpu - sky_cpu| / sky_cpu
        double ls_entry_mu_l1_mean = 0.0;   // mean per-entry L1(mu) / nu
        double ls_entry_sky_l1_mean = 0.0;  // mean per-entry |sky_gpu - sky_cpu| / nu
        double ls_b1_rel_err = 0.0;         // GPU |mu + sky + lost - nu| closure relative error
        double ls_speedup_dispatch = 0.0;   // ls_cpu_ms / ls_gpu_dispatch_ms
    };

    // Benchmarks GazeLookGpu on scene.region_tlas against Pluma's CPU face visibility
    // (Carrier::first_region) across all active Gaze faces, and against gaze::look_seen on
    // active asked faces (face-to-face mu_ij and sky measure). Timed via TimestampProfiler.
    GazeLookParityReport benchmark_gaze_look(GazeLookGpu& runner, const GpuScene& gpu_scene, gaze::World& world,
                                             const gaze::Frame& frame, const gaze::GazeCounts& counts,
                                             const GazeLookBenchOptions& opts = {});

}  // namespace bolt::vk
