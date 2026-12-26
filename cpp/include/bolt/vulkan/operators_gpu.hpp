// Per-cell sliced GPU operator assets (CellAssetTable), inter-cell TransportLinks (H & G),
// and GPU-resident iterative field solver (u = F(u + H u) + G(u + H u) + b).
// Designed so Option 1 (static global H, all cells active) and Option 2 (Gaze dynamic links +
// active cell subset) share the exact same GPU asset layout and solver kernels.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/solution.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/vulkan/context.hpp"

namespace bolt::vk {

    // Per-cell metadata inside GpuCellAssetTable (64 bytes = 4 x uvec4).
    struct alignas(16) GpuCellDesc {
        uint32_t row_begin;      // first row in global cell-operator row arrays
        uint32_t row_count;      // number of output rows owned by this cell (OUT + PRIVATE)
        uint32_t nnz_begin;      // first nonzero in global cell-operator CSR arrays
        uint32_t nnz_count;
        uint32_t in_count;
        uint32_t out_count;
        uint32_t private_count;
        uint32_t flags;          // bit 0: chosen by EntryRelation (KEPT skipped, exit_scale folded)
        uint32_t pad[8];
    };
    static_assert(sizeof(GpuCellDesc) == 64, "GpuCellDesc must match common.glsl");

    // Row-length partition of non-empty rows into three disjoint buckets:
    //   b1: 1 <= nnz <= 16 (1 lane/row), b8: 17 <= nnz <= 128 (8 lanes/row), b32: nnz > 128 (subgroup/row).
    // Bucket records in [b1 | b8 | b32] order are stored in the companion bucket_info buffer, sorted by
    // (nnz, row_index) within each bucket to minimize intra-warp divergence and CSR segment stride.
    struct RowBuckets {
        uint32_t total_rows = 0;       // rows examined for bucketing
        uint32_t non_empty_rows = 0;   // rows with nnz >= 1 (total records in bucket_info)
        uint32_t empty_rows = 0;       // rows with nnz == 0 (skipped on GPU)
        uint32_t b1_offset = 0, b1_count = 0;
        uint32_t b8_offset = 0, b8_count = 0;
        uint32_t b32_offset = 0, b32_count = 0;
        uint64_t b1_nnz = 0, b8_nnz = 0, b32_nnz = 0;
        uint64_t total_nnz = 0;        // nnz summed over all total_rows
    };

    // Host/GPU layout of one compact row-bucket record (16 bytes, GLSL uvec4).
    // For F buckets `cell` is the owning cell_id; for H/G buckets it holds the CSR row index.
    struct alignas(16) GpuBucketRecord {
        uint32_t begin = 0;
        uint32_t end = 0;
        uint32_t target = 0;
        uint32_t cell = 0;
    };
    static_assert(sizeof(GpuBucketRecord) == 16, "GpuBucketRecord must match GLSL uvec4");

    // Per-cell sliced operator table:
    // For each row r in [cell.row_begin, cell.row_begin + cell.row_count):
    //   target_unknown = row_target[r]
    //   y[target_unknown] = sum_{k = row_ptr[r] .. row_ptr[r+1]-1} w[k] * x[col_idx[k]]
    // where w[k] = val_rgb[k].xyz (fp32) or unpacked val_rgb_f16[k] (packed half2), and rows within each
    // cell are ordered by (nnz, target). All rows across all cells write disjoint target_unknown indices
    // (zero atomic contention). Per-cell GpuCellDesc row/nnz slice ranges are exact.
    struct GpuCellAssetTable {
        uint32_t cell_count = 0;
        uint32_t entry_count = 0;
        uint32_t unknown_count = 0;
        uint32_t total_rows = 0;
        uint32_t total_nnz = 0;

        GpuBuffer cell_descs{};    // GpuCellDesc[cell_count]
        GpuBuffer row_target{};    // uint32_t[total_rows]: global unknown index written by row r
        GpuBuffer row_ptr{};       // uint32_t[total_rows + 1]: CSR offsets into col_idx / val_rgb
        GpuBuffer col_idx{};       // uint32_t[total_nnz]: global unknown index read from x
        GpuBuffer val_rgb{};       // vec4[total_nnz]: fp32 RGB weights (when fp16_weights == false)
        GpuBuffer val_rgb_f16{};   // uvec2[total_nnz]: packed half2(r,g), half2(b,0) (when fp16_weights == true)
        bool fp16_weights = false;

        // Compact non-empty row records in bucket order [b1 | b8 | b32] (sorted by (nnz, r) within bucket):
        // uvec4(row_ptr_begin, row_ptr_end, target_unknown, owning_cell_id). Preserves GpuCellDesc slices.
        GpuBuffer bucket_info{};   // GpuBucketRecord[non_empty_rows]
        RowBuckets buckets{};

        // Host mirrors for sub-millisecond active-cell filtering without downloading VRAM.
        std::vector<uint32_t> host_row_ptr;         // [total_rows + 1]
        std::vector<uint32_t> host_row_target;      // [total_rows]
        std::vector<uint32_t> host_cell_of_row;     // [total_rows]
        std::vector<GpuBucketRecord> host_bucket_info;  // [buckets.non_empty_rows] in GPU bucket order

        uint64_t vram_bytes = 0;
        double upload_ms = 0.0;
    };

    // Owning GPU compact active-cell bucket list. Destroy with destroy_active_buckets().
    struct GpuActiveBuckets {
        uint32_t active_cell_count = 0;
        uint32_t cell_count = 0;
        RowBuckets buckets{};
        GpuBuffer bucket_info{};   // GpuBucketRecord[buckets.non_empty_rows]; indexes original F CSR/weights
        uint64_t active_nnz = 0;
        double host_build_ms = 0.0;
        double upload_ms = 0.0;
        double build_ms = 0.0;
    };

    // Inter-cell transport H (scalar CSR on entries) + optional EntryRelation G (RGB CSR on unknowns).
    struct GpuTransportLinks {
        uint32_t entry_count = 0;
        uint32_t unknown_count = 0;

        // H: scalar CSR with entry_count rows (only IN entries have nonzeros).
        uint32_t h_nnz = 0;
        GpuBuffer h_row_ptr{};     // uint32_t[entry_count + 1]
        GpuBuffer h_col_idx{};     // uint32_t[h_nnz]
        GpuBuffer h_vals{};        // float[h_nnz] when !fp16_weights; packed half2 uint32_t[(h_nnz+1)/2] when fp16_weights
        GpuBuffer h_bucket_info{}; // uvec4[h_buckets.non_empty_rows]: (begin, end, k, k) for non-empty H rows k
        RowBuckets h_buckets{};    // buckets over H's entry_count rows

        // G (EntryRelation): RGB CSR by global target unknown (unknown_count rows).
        bool has_relation = false;
        uint32_t g_nnz = 0;
        GpuBuffer g_row_ptr{};     // uint32_t[unknown_count + 1]
        GpuBuffer g_col_idx{};     // uint32_t[g_nnz]
        GpuBuffer g_val_rgb{};     // vec4[g_nnz] (when fp16_weights == false)
        GpuBuffer g_val_rgb_f16{}; // uvec2[g_nnz] (when fp16_weights == true)
        bool fp16_weights = false;
        GpuBuffer g_bucket_info{}; // uvec4[g_buckets.non_empty_rows]: (begin, end, k, k) for non-empty G rows k
        RowBuckets g_buckets{};    // buckets over G's unknown_count rows

        // Bit/byte flag per global unknown: 1 if global IN entry (used to publish u vs in_field).
        GpuBuffer is_in_entry{};   // uint32_t[unknown_count]

        uint64_t vram_bytes = 0;
        double upload_ms = 0.0;
    };

    struct GpuSolveOptions {
        int max_rounds = 2000;
        float stop_tol = 0.0f;       // 0 -> use numerics().solve_stop
        int check_interval = 1;      // check convergence every N rounds (1 = exact CPU parity)
        bool download_vectors = true;
        bool fp16_weights = false;   // hint matching packed upload (solver binds populated weight buffers)
        // true (default): result.buffers is an independently owned copy the caller frees with
        // destroy_solve_buffers(). false: result.buffers is empty (no ownership, no alloc/free) and the
        // solution stays in SolverGpu::working_buffers() (contents overwritten by the next solve).
        bool keep_gpu_buffers = true;
        // With active_cell_mask non-empty: true dispatches only active-cell compact buckets O(active_nnz);
        // false binds the full bucket list with an ActiveCellMask SSBO skipping inactive rows.
        bool compact_active_buckets = true;
        // Empty = all cells active; otherwise size must equal assets.cell_count (nonzero active, 0 skipped).
        // Masks cell operator F (both F(laid_in) in b and F(x) in the loop); H and G links stay global.
        std::vector<uint8_t> active_cell_mask;
    };

    struct GpuSolveBuffers {
        uint32_t unknown_count = 0;
        GpuBuffer u{};          // vec4[N]: solved OUT + PRIVATE flux (IN zeroed on publish)
        GpuBuffer xu{};         // vec4[N]: H * u on IN entries
        GpuBuffer in_field{};   // vec4[N]: xu + laid_in + relation_in
        GpuBuffer b{};          // vec4[N]: RHS = S + (F + G) laid_in
        GpuBuffer laid_in{};    // vec4[N]
    };

    struct GpuSolveResult {
        int rounds = 0;
        float last_change = 0.0f;
        double total_gpu_ms = 0.0;
        double transport_gpu_ms = 0.0;
        double cell_apply_gpu_ms = 0.0;
        double relation_gpu_ms = 0.0;
        double reduce_gpu_ms = 0.0;
        double wall_ms = 0.0;             // iteration loop wall time (first batch includes init pass)
        double end_to_end_wall_ms = 0.0;  // whole solve call wall time (excludes optional host vector unpack)
        double subset_host_ms = 0.0;      // host time building compact active buckets (0 when all active)
        uint32_t active_cells = 0;        // active cell count (assets.cell_count when all active)
        uint64_t active_nnz = 0;          // active F nnz (nnz compacted in compact mode; assets total when unmasked)

        // Populated when options.download_vectors is true (exact Colour layout).
        std::vector<Colour> u;
        std::vector<Colour> xu;
        std::vector<Colour> in_field;
        // Independent GPU-resident solution buffers owned by the caller iff
        // result.buffers.unknown_count != 0 (i.e. options.keep_gpu_buffers was true). Free with
        // destroy_solve_buffers(); leave empty buffers from keep_gpu_buffers=false untouched.
        GpuSolveBuffers buffers{};
    };

    // Upload per-cell operators and inter-cell transport/relation to GPU.
    // When pack_fp16 is true, RGB weights are stored only as packed half2 uvec2 (8 B/nnz, omitting fp32 vec4)
    // and transport H scalar weights as packed half2 pairs (2 weights per uint32_t); default false keeps fp32.
    GpuCellAssetTable upload_cell_assets(const VkContext& ctx, const Operators& ops, const AssembledScene& scene,
                                         const EntryRelation* relation = nullptr, bool pack_fp16 = false);
    GpuTransportLinks upload_transport_links(const VkContext& ctx, const Transport& transport,
                                             const AssembledScene& scene, const EntryRelation* relation = nullptr,
                                             bool pack_fp16 = false);

    void destroy_cell_assets(const VkContext& ctx, GpuCellAssetTable& table);
    void destroy_transport_links(const VkContext& ctx, GpuTransportLinks& links);
    void destroy_solve_buffers(const VkContext& ctx, GpuSolveBuffers& bufs);
    void destroy_active_buckets(const VkContext& ctx, GpuActiveBuckets& active);

    // Build a compact GPU active-only F bucket list reusing assets' existing col_idx/val_rgb CSR.
    // Host filtering is O(buckets.non_empty_rows) and never touches col_idx or weight arrays.
    GpuActiveBuckets build_active_cell_buckets(const VkContext& ctx, const GpuCellAssetTable& assets,
                                               const std::vector<uint8_t>& active_mask);

    namespace detail {
        void filter_active_bucket_records(const GpuCellAssetTable& assets, const std::vector<uint8_t>& active_mask,
                                          GpuBucketRecord* out_records, RowBuckets& out_buckets,
                                          uint32_t& active_cell_count);
    }

    // Persistent multi-frame solver: pipelines, descriptor pools/sets, command runner, timestamp pool,
    // and VRAM working buffers are created once / reused across calls. Never runs hidden warmup work.
    // Must be destroyed before the VkContext it references.
    class SolverGpu {
    public:
        explicit SolverGpu(const VkContext& ctx);
        ~SolverGpu();
        SolverGpu(const SolverGpu&) = delete;
        SolverGpu& operator=(const SolverGpu&) = delete;

        GpuSolveResult solve(const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in,
                             const GpuSolveOptions& options = {});

        // SolverGpu-owned internal buffers backing keep_gpu_buffers=false results. Never pass these to
        // destroy_solve_buffers(); valid until the next solve that changes unknown_count or destruction.
        const GpuSolveBuffers& working_buffers() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Run GPU-resident field solve u = (F + G)(u + H u) + b with b = S + (F + G) laid_in.
    // Backwards-compatible one-shot wrapper: constructs a temporary SolverGpu and returns owned
    // result.buffers by default (keep_gpu_buffers=true). No hidden warmup loops.
    GpuSolveResult solve_gpu(const VkContext& ctx, const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in,
                             const GpuSolveOptions& options = {});

}  // namespace bolt::vk
