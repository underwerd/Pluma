#pragma once
#include "bolt/vulkan/solve_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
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
            raw.total_rows = 4;
            raw.unknown_count = N;
            std::vector<uint32_t> columns{196605, 65534, 0, 131069, 65534};
            auto long_row = columns;
            for (uint32_t j = 1; j <= 16; ++j) {
                long_row.push_back(196605 + j);
            }
            std::reverse(long_row.begin(), long_row.end());
            columns.insert(columns.end(), long_row.begin(), long_row.end());
            // Cross several merge levels and finish with a one-term block.
            const uint32_t third = columns.size();
            for (uint32_t j = 0; j < 145; ++j) {
                columns.push_back(1000 + (j * 79) % 145);
            }
            const uint32_t fourth = columns.size();
            columns.insert(columns.end(), {901, 902, 900});
            raw.total_nnz = columns.size();
            GpuCellDesc cell{};
            cell.row_count = raw.total_rows;
            cell.nnz_count = raw.total_nnz;
            constexpr auto USAGE = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            raw.cell_descs = ctx.create_device_buffer(std::vector<GpuCellDesc>{cell}, USAGE);
            raw.row_ptr = ctx.create_device_buffer(std::vector<uint32_t>{0, 5, third, fourth, raw.total_nnz}, USAGE);
            raw.row_target = ctx.create_device_buffer(std::vector<uint32_t>{N - 4, N - 3, N - 2, N - 1}, USAGE);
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
                const std::array<uint32_t, 5> ptr{0, 5, third, fourth, raw.total_nnz};
                for (uint32_t r = 0; r < raw.total_rows; ++r) {
                    Colour expected{};
                    for (size_t j = ptr[r]; j < ptr[r + 1]; ++j) {
                        auto c = columns[j];
                        expected = expected + Colour{.125, .0625, .03125} * (source[c] + laid[c]);
                    }
                    auto delta = solution.u[N - raw.total_rows + r] - expected;
                    if (dot(delta, delta) != 0) {
                        std::fprintf(stderr, "probe fmt=%d row=%u error=%.9g %.9g %.9g\n", int(fmt), r, delta.x,
                                     delta.y, delta.z);
                        throw std::runtime_error("Packed SpMV escape probe failed");
                    }
                }
                if (fmt == MatrixCompression::U8Delta16) {
                    for (bool compact : {false, true}) {
                        options.compact_active_buckets = compact;
                        for (uint8_t active : {0, 1}) {
                            options.active_cell_mask = {active};
                            auto masked = solver.solve(packed, links, source, laid, options);
                            if (masked.active_nnz != active * raw.total_nnz) {
                                throw std::runtime_error("Device bucket subset count mismatch");
                            }
                            for (uint32_t r = N - raw.total_rows; r < N; ++r) {
                                auto delta = masked.u[r] - (active ? solution.u[r] : Colour{});
                                if (dot(delta, delta) != 0) {
                                    throw std::runtime_error("Device bucket mask mismatch");
                                }
                            }
                        }
                    }
                }
                destroy_cell_assets(ctx, packed);
            }

            // F contributes 1/2 at the duplicate source. A valid G by
            // itself must fail when the combined mass exceeds one.
            EntryRelation relation;
            relation.row_start.resize(N + 1);
            std::fill(relation.row_start.begin() + 65535, relation.row_start.end(), 1);
            relation.row_weight = {{Real(.75), 0, 0}};
            MatrixAudit audit;
            bool rejected = false;
            try {
                packed = pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, audit, &relation);
            } catch (const std::runtime_error&) {
                rejected = audit.max_column == Real(.5) && audit.max_with_relation == Real(1.25);
            }
            if (!rejected) {
                throw std::runtime_error("Combined F and G passivity check failed");
            }

            // A rounded-up subnormal scale must step down even on devices
            // that flush denormal operands. Compare all three packed scales.
            constexpr uint32_t Q = 0x2ebd3;
            Real tiny = std::ldexp(Real(Q * 255 - 63), -149);
            std::vector<std::array<Real, 4>> weights(raw.total_nnz, {tiny, 0, 0, 0});
            ctx.upload_buffer(raw.val_rgb, weights.data(), weights.size() * sizeof(weights[0]));
            packed = pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, audit);
            std::array<uint32_t, 4> header;
            ctx.download_buffer(packed.col_idx, header.data(), sizeof(header));
            if (header[1] != Q - 1 || header[2] != 0 || header[3] != 0) {
                throw std::runtime_error("Tiny scale rounding mismatch");
            }
            destroy_cell_assets(ctx, packed);
            for (Real invalid : {Real(.75), Real(-1), -std::numeric_limits<Real>::denorm_min(),
                                 std::numeric_limits<Real>::quiet_NaN(), std::numeric_limits<Real>::infinity()}) {
                weights[1][0] = weights[4][0] = invalid;
                ctx.upload_buffer(raw.val_rgb, weights.data(), weights.size() * sizeof(weights[0]));
                try {
                    packed = pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, audit);
                } catch (const std::runtime_error&) {
                    continue;
                }
                throw std::runtime_error("Device accepted invalid coefficients or an overfull duplicate column");
            }
        } catch (...) {
            release();
            throw;
        }
        release();
    }
}  // namespace bolt::vk
