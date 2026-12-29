// GPU Empty-Space Transport Matrix H builder (Vulkan 1.3 compute + VK_KHR_ray_query on
// GpuScene::region_tlas): stratified position x direction rays from every exposed out-entry,
// hit mapped to the receiving face's global in_entry (or sink on miss/no entry), merged with
// the interface hand-over into H[in_entry <- out_entry] CSR + sink[out_entry].
// H layout, descriptor layouts and shader entry modes match transport_build.comp.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    // One region face descriptor (128 bytes = 6 vec4 + 2 ivec4 in std430), indexed by the
    // GpuScene region-face index (region_face_of_tri value), so rayQuery hits decode directly.
    struct alignas(16) GpuTransportFace {
        float origin[3], inv_uu;                 // face plane origin (world), 1/dot(eu,eu)
        float eu[3], inv_vv;                     // u axis * extent (s axis), 1/dot(ev,ev)
        float ev[3], area;                       // v axis * extent (t axis), face area
        float normal[3], cell_area;              // outward unit normal, position grid cell area
        float u_axis[3], pad0;                   // hemisphere frame t1 (unit tangent 1)
        float v_axis[3], pad1;                   // hemisphere frame t2 (unit tangent 2)
        int32_t nu, nv, K, bucket_offset;        // position grid nu x nv, direction bin K, grid CSR start
        int32_t iface_cell, face_id, fi, valid;  // Interface cell, local face, global face index, valid flag
    };
    static_assert(sizeof(GpuTransportFace) == 128, "GpuTransportFace must match transport_build.comp");

    // One position piece descriptor (48 bytes = vec4 + 2 ivec4 in std430), indexed by itf piece id.
    struct alignas(16) GpuTransportPiece {
        float bbox[4];  // padded (s_lo, t_lo, s_hi, t_hi) bounding box in face (s, t) coordinates
        int32_t tri_start, tri_count, poly_start, poly_count;
        int32_t in_base, adaptive;  // in_base = itf.entry(piece, SIDE_IN, 0)
        float median_s, median_t;
    };
    static_assert(sizeof(GpuTransportPiece) == 48, "GpuTransportPiece must match transport_build.comp");

    // One exposed out-entry descriptor (16 bytes = ivec4).
    struct alignas(16) GpuTransportOutEntry {
        int32_t out_global;  // global OUT entry index (column of H, index of sink)
        int32_t piece_id;    // PositionPiece index in Interface::pieces
        int32_t square;      // direction square k in 0 .. K*K-1
        int32_t rf_idx;      // emitting face index in GpuTransportFace array / region_faces
    };
    static_assert(sizeof(GpuTransportOutEntry) == 16, "GpuTransportOutEntry must match transport_build.comp");

    struct TransportGpuOptions {
        int samples_per_entry = 256;   // target rays per exposed out-entry (256 -> 4x4 pos x 4x4 dir)
        float tmin = 0.0f;             // <= 0 -> max(1e-5, 1e-5 * scene_radius)
        float tmax = 0.0f;             // <= 0 -> 4 * scene_radius
        bool include_handover = true;  // fuse scene.handover into H (matches make_transport)
        uint32_t seed = 0;             // stratified jitter hash seed
        bool receiver_spread = false;  // append face vs position statistics to the sink buffer
        std::vector<uint8_t> emitting_cells;  // select carrier cells for adaptive direction quadrature
    };

    struct TransportGpuStats {
        double gpu_total_ms = 0.0;    // GPU timestamps: whole build (fills + trace + CSR)
        double gpu_trace_ms = 0.0;    // GPU timestamps: rayQuery trace + per-out-entry reduction
        double gpu_csr_ms = 0.0;      // GPU timestamps: CSR row histogram, scan, scatter
        double wall_ms = 0.0;         // host wall ms including queue fence wait (no download)
        double download_ms = 0.0;     // host wall ms downloading H CSR + sink to CPU
        double pack_gpu_ms = 0.0;     // GPU timestamps of both H passes, including the summary copy
        double pack_wall_ms = 0.0;    // H handoff including allocation, submissions, fences and summary readback
        uint64_t rays_traced = 0;     // exposed_out_count * rays_per_entry
        uint32_t rays_per_entry = 0;  // exact stratified tensor-product rays per exposed out-entry
        uint32_t pos_side = 0;        // position stratum grid pos_side x pos_side
        uint32_t dir_side = 0;        // direction stratum grid dir_side x dir_side
        uint32_t exposed_out_count = 0;
        uint32_t entry_count = 0;
        uint32_t h_nnz = 0;  // populated by build_solver_links or download_transport
        uint64_t vram_bytes = 0;
    };

    class TransportBuilderGpu {
    public:
        TransportBuilderGpu(const VkContext& ctx, const GpuScene& gpu_scene, const AssembledScene& scene,
                            const TransportGpuOptions& options = {});
        ~TransportBuilderGpu();
        TransportBuilderGpu(const TransportBuilderGpu&) = delete;
        TransportBuilderGpu& operator=(const TransportBuilderGpu&) = delete;

        // Runs one full GPU transport build on GPU-resident buffers (no PCIe download).
        TransportGpuStats run();
        // Runs `repeats` complete builds back-to-back in one command buffer (no host gaps -> P0 boost)
        // and returns per-build GPU timestamp stats (gpu_total_ms, gpu_trace_ms, gpu_csr_ms) for each.
        std::vector<TransportGpuStats> run_batch(uint32_t repeats);

        // Pack the latest build on device. Only a 32-byte H summary crosses to the host.
        // The caller owns all buffers independently of the builder. Free with destroy_transport_links().
        GpuTransportLinks build_solver_links(const AssembledScene& scene, const EntryRelation* relation = nullptr,
                                             bool fp16_weights = false);
        // Refresh H after another run with the same numbering, G and precision.
        // Reuse the caller's allocations while the new CSR fits.
        void repack_solver_links(GpuTransportLinks& links);

        // Downloads the most recently built H CSR and sink as a SPARSE Transport.
        Transport download_transport();
        TransportGpuStats last_stats() const { return stats_; }
        uint32_t h_nnz() const;
        // Borrow escape fractions and optional receiver spreads at offset entry_count().
        const GpuBuffer& escape_fractions() const { return sink_buf_; }

        uint32_t exposed_out_count() const { return exposed_out_count_; }
        uint32_t entry_count() const { return entry_count_; }
        uint64_t vram_bytes() const;
        const TransportGpuOptions& options() const { return options_; }
        void set_samples_per_entry(int s) { options_.samples_per_entry = s > 0 ? s : 1; }

        // Computes stratified grid sides for a target samples_per_entry budget.
        static void sample_grid(int samples_per_entry, uint32_t& pos_side, uint32_t& dir_side, uint32_t& total_rays);

    private:
        void ensure_coo_capacity(uint64_t entries);
        void submit(const std::function<void(VkCommandBuffer)>& record);
        void write_descriptors();
        void record_build(VkCommandBuffer cmd, uint32_t total_rays, uint32_t pos_side, uint32_t dir_side,
                          bool with_timestamps);

        const VkContext* ctx_ = nullptr;
        const GpuScene* gpu_scene_ = nullptr;
        const AssembledScene* scene_ = nullptr;
        TransportGpuOptions options_{};

        uint32_t entry_count_ = 0;
        uint32_t exposed_out_count_ = 0;
        uint32_t num_chunks_ = 0;
        uint32_t handover_nnz_ = 0;
        float entry_settle_ = 0.0f;
        float default_tmin_ = 0.0f;
        float default_tmax_ = 0.0f;

        ComputePipeline pipe_{};
        ComputePipeline pack_pipe_{};
        VkCommandBuffer cmd_ = VK_NULL_HANDLE;
        VkFence fence_ = VK_NULL_HANDLE;
        TimestampProfiler profiler_{};
        uint64_t coo_capacity_ = 0;

        // Read-only uploaded descriptors (fixed for the scene).
        GpuBuffer out_desc_buf_{};
        GpuBuffer face_buf_{};
        GpuBuffer piece_buf_{};
        GpuBuffer tri_buf_{};
        GpuBuffer poly_buf_{};
        GpuBuffer poly_vert_buf_{};
        GpuBuffer bucket_ptr_buf_{};
        GpuBuffer bucket_piece_buf_{};

        // Reusable GPU work / output buffers.
        GpuBuffer ctrl_buf_{};      // uint[4]: [0] COO append cursor
        GpuBuffer sink_buf_{};      // float[entry_count]
        GpuBuffer row_ptr_buf_{};   // uint[entry_count + 1]
        GpuBuffer scan_tmp_buf_{};  // block sums + row cursors, reused for pack summary + row ranks
        GpuBuffer summary_buf_{};   // mapped readback of the 32-byte solver summary
        GpuBuffer indirect_buf_{};  // VkDispatchIndirectCommand (3 uints)
        GpuBuffer coo_buf_{};       // uvec4[max_coo]: (row, col, floatBits(val), 0)
        GpuBuffer csr_kv_buf_{};    // uvec2[max_coo]: (col, floatBits(val))

        std::vector<uint32_t> handover_coo_raw_;  // 4 uints per handover entry for re-upload on realloc
        TransportGpuStats stats_{};
    };

}  // namespace bolt::vk
