#pragma once

#include "bolt/vulkan/operators_gpu.hpp"

namespace bolt::vk {
    enum class MatrixCompression { FP16, U8Delta16, U8Delta16Reference };

    struct MatrixAudit {
        uint64_t payload_bytes = 0;
        uint32_t escapes = 0;
        Real max_column = 0, max_with_relation = 0;
    };

    // Repack a transfer-readable FP32 F (after exit shares) into independent SolverGpu assets.
    // U8Delta16 uses the device. Pass FP32 links for the resident F+G check, or supply a host
    // relation alone. FP16 and U8Delta16Reference are CPU controls. Destroy with destroy_cell_assets.
    GpuCellAssetTable pack_solver_matrix(const VkContext&, const GpuCellAssetTable&, MatrixCompression, MatrixAudit&,
                                         const EntryRelation* relation = nullptr,
                                         const GpuTransportLinks* links = nullptr);
}  // namespace bolt::vk
