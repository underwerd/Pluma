#pragma once

#include "bolt/vulkan/operators_gpu.hpp"

namespace bolt::vk {
    enum class MatrixCompression { FP16, U8Delta16 };

    struct MatrixAudit {
        uint64_t payload_bytes = 0;
        uint32_t escapes = 0;
        Real max_column = 0, max_with_relation = 0;
    };

    // Repack a transfer-readable FP32 F (after exit shares) into independent SolverGpu assets.
    // Both encodings round nonnegative coefficients down. Destroy with destroy_cell_assets.
    GpuCellAssetTable pack_solver_matrix(const VkContext&, const GpuCellAssetTable&, MatrixCompression, MatrixAudit&,
                                         const EntryRelation* relation = nullptr);
}  // namespace bolt::vk
