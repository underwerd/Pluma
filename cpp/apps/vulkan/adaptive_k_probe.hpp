#pragma once
#include "bolt/vulkan/solve_gpu.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace bolt::vk {
    // An acyclic matrix with unsorted columns, duplicate sources, 65534/65535/65536
    // gaps, several escapes in one block and a partial last block. The binary
    // fractions are exactly representable in every path.
    inline void adaptive_k_probe(const VkContext& ctx) {
        constexpr uint32_t N = 200000;
        GpuCellAssetTable raw, packed;
        GpuTransportLinks links;
        auto release = [&] {
            destroy_cell_assets(ctx, packed);
            destroy_cell_assets(ctx, raw);
            destroy_transport_links(ctx, links);
        };
        try {
            raw.cell_count = 1;
            raw.total_rows = 2;
            raw.unknown_count = N;
            std::vector<uint32_t> columns{196605, 65534, 0, 131069, 65534};
            auto long_row = columns;
            for (uint32_t j = 1; j <= 16; ++j) {
                long_row.push_back(196605 + j);
            }
            std::reverse(long_row.begin(), long_row.end());
            columns.insert(columns.end(), long_row.begin(), long_row.end());
            raw.total_nnz = columns.size();
            GpuCellDesc cell{};
            cell.row_count = 2;
            cell.nnz_count = raw.total_nnz;
            constexpr auto USAGE = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            raw.cell_descs = ctx.create_device_buffer(std::vector<GpuCellDesc>{cell}, USAGE);
            raw.row_ptr = ctx.create_device_buffer(std::vector<uint32_t>{0, 5, raw.total_nnz}, USAGE);
            raw.row_target = ctx.create_device_buffer(std::vector<uint32_t>{N - 2, N - 1}, USAGE);
            raw.col_idx = ctx.create_device_buffer(columns, USAGE);
            raw.val_rgb = ctx.create_device_buffer(
                std::vector<std::array<Real, 4>>(raw.total_nnz, {Real(.125), Real(.0625), Real(.03125), 0}), USAGE);
            AssembledScene scene;
            scene.numbering.unknown_count = N;
            Transport t;
            t.H.start = {0};
            links = upload_transport_links(ctx, t, scene);
            std::vector<Colour> source(N), laid(N);
            for (uint32_t c : columns) {
                source[c] = {Real(c % 17 + 1), Real(c % 7 + 1), Real(c % 31 + 1)};
                laid[c] = {1, 2, 3};
            }
            SolverGpu solver(ctx);
            for (auto fmt : {MatrixCompression::FP16, MatrixCompression::U8Delta16}) {
                MatrixAudit audit;
                packed = pack_solver_matrix(ctx, raw, fmt, audit);
                if (fmt == MatrixCompression::U8Delta16 && audit.escapes != 4) {
                    throw std::runtime_error("Wrong escape count");
                }
                GpuSolveOptions options;
                options.keep_gpu_buffers = false;
                auto solution = solver.solve(packed, links, source, laid, options);
                for (int r = 0; r < 2; ++r) {
                    Colour expected{};
                    for (size_t j = r ? 5 : 0; j < (r ? columns.size() : 5); ++j) {
                        auto c = columns[j];
                        expected = expected + Colour{.125, .0625, .03125} * (source[c] + laid[c]);
                    }
                    auto delta = solution.u[N - 2 + r] - expected;
                    if (dot(delta, delta) != 0) {
                        std::fprintf(stderr, "probe fmt=%d row=%d error=%.9g %.9g %.9g\n", int(fmt), r, delta.x,
                                     delta.y, delta.z);
                        throw std::runtime_error("Packed SpMV escape probe failed");
                    }
                }
                destroy_cell_assets(ctx, packed);
            }
        } catch (...) {
            release();
            throw;
        }
        release();
    }
}  // namespace bolt::vk
