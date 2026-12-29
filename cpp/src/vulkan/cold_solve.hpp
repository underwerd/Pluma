#pragma once

#include "cold_dispatch.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/sum.hpp"
#include "bolt/vulkan/operators_gpu.hpp"

namespace bolt::vk::cold {
    // SolverGpu's public call takes host vectors. Reuse its four FP32
    // kernels and stopping rule with a device-to-device RHS initialization.
    inline GpuSolveResult solve_device(Storage& pool, const GpuCellAssetTable& a, const GpuTransportLinks& l,
                                       const GpuSolveOptions& options, GpuBuffer source, GpuBuffer laid,
                                       GpuSolveBuffers& work) {
        const auto& ctx = pool.ctx;
        const U n = a.unknown_count;
        const VkDeviceSize bytes = n * sizeof(Quad);
        const U wg = std::min(128u, (n + 255) / 256);
        auto vec = [&] { return pool.allocate(bytes); };
        auto x = vec(), rhs = vec(), xu = vec(), published = vec();
        GpuBuffer u[2] = {vec(), vec()};
        auto partial = pool.allocate(wg * 2 * sizeof(Quad));
        struct Csr {
            std::array<U, 10> pc;
            U groups;
        };
        auto csr = [&](const RowBuckets& b, U size) {
            const U lanes = std::min(ctx.features().subgroup_size, size);
            auto blocks = [&](U rows, U width) { return (rows + size / width - 1) / (size / width); };
            U one = blocks(b.b1_count, 1), eight = one + blocks(b.b8_count, 8);
            U groups = eight + blocks(b.b32_count, lanes);
            if (groups > 65535) {
                throw std::length_error("Solver group limit");
            }
            return Csr{{one, eight, b.b1_offset, b.b8_offset, b.b32_offset, b.b1_count, b.b8_count, b.b32_count, 0, 0},
                       groups};
        };
        auto h = csr(l.h_buckets, 256), f = csr(a.buckets, 128), g = csr(l.g_buckets, 256);
        std::array<U, 16> hp{0, n, a.entry_count, 1};
        std::copy(h.pc.begin(), h.pc.end(), hp.begin() + 4);
        ComputePipeline transport[2], cell[3], relation[3], reduce[2];
        for (U i = 0; i < 3; i++) {
            auto dest = i == 2 ? rhs : u[1 - i];
            auto input = i == 2 ? laid : x;
            cell[i] = pool.pipeline("solve_cell_apply", sizeof(f.pc),
                                    std::array{dest, input, a.row_target, a.row_ptr, a.col_idx, a.val_rgb, a.val_rgb,
                                               a.bucket_info, l.is_in_entry});
            relation[i] = pool.pipeline(
                "solve_relation", sizeof(g.pc),
                std::array{dest, input, l.g_row_ptr, l.g_col_idx, l.g_val_rgb, l.g_val_rgb, l.g_bucket_info});
            if (i < 2) {
                transport[i] = pool.pipeline("solve_transport", sizeof(hp),
                                             std::array{u[i], x, xu, published, laid, l.h_row_ptr, l.h_col_idx,
                                                        l.h_vals, l.is_in_entry, l.h_bucket_info, l.h_vals});
                reduce[i] = pool.pipeline("solve_reduce", 8, std::array{dest, u[i], partial, x, rhs});
            }
        }
        auto apply = [&](VkCommandBuffer cmd, U i) {
            dispatch(cmd, cell[i], f.pc, f.groups);
            dispatch(cmd, relation[i], g.pc, g.groups);
        };
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            barrier(cmd);
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(cmd, source.handle, rhs.handle, 1, &copy);
            apply(cmd, 2);
            barrier(cmd);
            for (auto dst : {u[0], u[1], x}) {
                vkCmdCopyBuffer(cmd, rhs.handle, dst.handle, 1, &copy);
            }
            barrier(cmd);
        });
        GpuSolveResult out;
        std::vector<Quad> totals(2 * wg);
        if (options.check_interval <= 0) {
            throw std::invalid_argument("Expected positive check interval");
        }
        while (out.rounds < options.max_rounds) {
            int count = std::min(options.check_interval, options.max_rounds - out.rounds);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                for (int j = 0; j < count; j++) {
                    U i = (out.rounds + j) & 1;
                    dispatch(cmd, transport[i], hp, h.groups);
                    apply(cmd, i);
                    dispatch(cmd, reduce[i], std::array{n, 0u}, wg);
                }
                barrier(cmd);
            });
            out.rounds += count;
            ctx.download_buffer(partial, totals.data(), partial.size);
            out.last_change = 0;
            for (int k = 0; k < 3; k++) {
                CompensatedSum change, total;
                for (U j = 0; j < wg; j++) {
                    change += totals[2 * j][k];
                    total += totals[2 * j + 1][k];
                }
                if (!std::isfinite(change.value()) || !std::isfinite(total.value())) {
                    throw std::runtime_error("Nonfinite solve norm");
                }
                if (total.value() > 0) {
                    out.last_change = std::max(out.last_change, change.value() / total.value());
                }
            }
            if (out.last_change <= (options.stop_tol ? options.stop_tol : numerics().solve_stop)) {
                break;
            }
        }
        U last = out.rounds & 1;
        hp[0] = 1;
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            dispatch(cmd, transport[last], hp, (n + 255) / 256);
            barrier(cmd);
        });
        work = {n, u[last], xu, published, rhs, laid};
        out.u = pool.colours(work.u, n);
        out.xu = pool.colours(xu, n);
        out.in_field = pool.colours(published, n);
        return out;
    }
}  // namespace bolt::vk::cold
