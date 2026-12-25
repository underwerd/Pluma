// Per-cell sliced GPU operator assets (CellAssetTable), inter-cell TransportLinks (H & G),
// and GPU-resident iterative field solver (u = F(u + H u) + G(u + H u) + b).
// Designed so Option 1 (static global H, all cells active) and Option 2 (Gaze dynamic links +
// active cell subset) share the exact same GPU asset layout and solver kernels.
#pragma once

#include <cstdint>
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

    // Per-cell sliced operator table:
    // For each row r in [cell.row_begin, cell.row_begin + cell.row_count):
    //   target_unknown = row_target[r]
    //   y[target_unknown] = sum_{k = row_ptr[r] .. row_ptr[r+1]-1} val_rgb[k] * x[col_idx[k]]
    // All rows across all cells write disjoint target_unknown indices (zero atomic contention).
    struct GpuCellAssetTable {
        uint32_t cell_count = 0;
        uint32_t entry_count = 0;
        uint32_t unknown_count = 0;
        uint32_t total_rows = 0;
        uint32_t total_nnz = 0;

        GpuBuffer cell_descs{};   // GpuCellDesc[cell_count]
        GpuBuffer row_target{};   // uint32_t[total_rows]: global unknown index written by row r
        GpuBuffer row_ptr{};      // uint32_t[total_rows + 1]: CSR offsets into col_idx / val_rgb
        GpuBuffer col_idx{};      // uint32_t[total_nnz]: global unknown index read from x
        GpuBuffer val_rgb{};      // vec4[total_nnz]: RGB weights (w unused)

        uint64_t vram_bytes = 0;
        double upload_ms = 0.0;
    };

    // Inter-cell transport H (scalar CSR on entries) + optional EntryRelation G (RGB CSR on unknowns).
    struct GpuTransportLinks {
        uint32_t entry_count = 0;
        uint32_t unknown_count = 0;

        // H: scalar CSR with entry_count rows (only IN entries have nonzeros).
        uint32_t h_nnz = 0;
        GpuBuffer h_row_ptr{};    // uint32_t[entry_count + 1]
        GpuBuffer h_col_idx{};    // uint32_t[h_nnz]
        GpuBuffer h_vals{};       // float[h_nnz]

        // G (EntryRelation): RGB CSR by global target unknown (unknown_count rows).
        bool has_relation = false;
        uint32_t g_nnz = 0;
        GpuBuffer g_row_ptr{};    // uint32_t[unknown_count + 1]
        GpuBuffer g_col_idx{};    // uint32_t[g_nnz]
        GpuBuffer g_val_rgb{};    // vec4[g_nnz]

        // Bit/byte flag per global unknown: 1 if global IN entry (used to publish u vs in_field).
        GpuBuffer is_in_entry{};  // uint32_t[unknown_count]

        uint64_t vram_bytes = 0;
        double upload_ms = 0.0;
    };

    struct GpuSolveOptions {
        int max_rounds = 2000;
        float stop_tol = 0.0f;       // 0 -> use numerics().solve_stop
        int check_interval = 1;      // check convergence every N rounds (1 = exact CPU parity)
        bool download_vectors = true;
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
        double wall_ms = 0.0;

        // Populated when options.download_vectors is true (exact Colour layout).
        std::vector<Colour> u;
        std::vector<Colour> xu;
        std::vector<Colour> in_field;
        // GPU-resident solution buffers (kept alive for downstream GPU readout).
        GpuSolveBuffers buffers{};
    };

    // Upload per-cell operators and inter-cell transport/relation to GPU.
    GpuCellAssetTable upload_cell_assets(const VkContext& ctx, const Operators& ops, const AssembledScene& scene,
                                         const EntryRelation* relation = nullptr);
    GpuTransportLinks upload_transport_links(const VkContext& ctx, const Transport& transport,
                                             const AssembledScene& scene, const EntryRelation* relation = nullptr);

    void destroy_cell_assets(const VkContext& ctx, GpuCellAssetTable& table);
    void destroy_transport_links(const VkContext& ctx, GpuTransportLinks& links);
    void destroy_solve_buffers(const VkContext& ctx, GpuSolveBuffers& bufs);

    // Run GPU-resident field solve u = (F + G)(u + H u) + b with b = S + (F + G) laid_in.
    GpuSolveResult solve_gpu(const VkContext& ctx, const GpuCellAssetTable& assets, const GpuTransportLinks& links,
                             const std::vector<Colour>& S, const std::vector<Colour>& laid_in,
                             const GpuSolveOptions& options = {});

}  // namespace bolt::vk
