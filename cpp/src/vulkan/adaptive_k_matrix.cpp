#include "bolt/vulkan/solve_gpu.hpp"
#include "bolt/core/sum.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace bolt::vk {
    namespace {
        using Word = uint32_t;
        using Weight = std::array<Real, 4>;
        constexpr Word BLOCK = 16;
        constexpr Word ESCAPE = 65535;

        // Positive binary32 -> binary16 toward zero, including gradual underflow.
        Word half_down(Real x) {
            Word bits = std::bit_cast<Word>(x);
            if (x == 0 || bits < (103u << 23)) {
                return 0;
            }
            if (bits < (113u << 23)) {
                return ((bits & 0x7fffff) | 0x800000) >> (126 - (bits >> 23));
            }
            return (bits >> 13) - (112u << 10);
        }

        Real unpack_half(Word bits) {
            return bits < 1024 ? Real(bits) * Real(0x1p-24) : std::bit_cast<Real>((bits + (112u << 10)) << 13);
        }

        struct Term {
            Word column;
            Weight w;
        };

        // The largest representable multiple is at most the block maximum,
        // even when division by 255 rounded up. Compare the actual decoded product.
        Word quantize(Real value, Real scale) {
            if (scale == 0) {
                return 0;
            }
            Word q = std::min(255u, Word(value / scale));
            if (q * scale > value) {
                --q;
            }
            // The quotient can round below an integer whose product is exact.
            if (q < 255 && (q + 1) * scale <= value) {
                ++q;
            }
            return q;
        }

        void pack_block(std::vector<Word>& words, const Term* row, Word n, MatrixAudit& audit) {
            const size_t begin = words.size();
            words.push_back(row->column);
            Real scale[3]{};
            for (int c = 0; c < 3; ++c) {
                Real peak = 0;
                for (Word i = 0; i < n; ++i) {
                    peak = std::max(peak, row[i].w[c]);
                }
                scale[c] = peak / 255;
                if (scale[c] * 255 > peak) {
                    scale[c] = std::nextafter(scale[c], Real(0));
                }
                words.push_back(std::bit_cast<Word>(scale[c]));
            }
            const size_t gaps = begin + 4;
            const size_t rgb = gaps + (n + 1) / 2;
            words.resize(rgb + (3 * n + 3) / 4);
            for (Word i = 0; i < n; ++i) {
                Word gap = i ? row[i].column - row[i - 1].column : 0;
                if (gap >= ESCAPE) {
                    words.push_back(gap);
                    ++audit.escapes;
                    gap = ESCAPE;
                }
                words[gaps + i / 2] |= gap << (16 * (i % 2));
                for (Word c = 0; c < 3; ++c) {
                    const Word byte = 3 * i + c;
                    words[rgb + byte / 4] |= quantize(row[i].w[c], scale[c]) << (8 * (byte % 4));
                }
            }
        }

        // Independent decoding checks every column (including duplicates and escapes)
        // and accumulates the decoded coefficients by input column, not by CSR row.
        using Ledger = std::vector<std::array<CompensatedSum, 3>>;
        void audit_block(const std::vector<Word>& words, size_t start, const Term* row, Word n, Ledger& sum) {
            Word col = words.at(start);
            size_t rgb = start + 4 + (n + 1) / 2;
            size_t escape = rgb + (3 * n + 3) / 4;
            for (Word i = 0; i < n; ++i) {
                Word gap = (words.at(start + 4 + i / 2) >> (16 * (i % 2))) & ESCAPE;
                col += gap == ESCAPE ? words.at(escape++) : gap;
                if (col != row[i].column) {
                    throw std::logic_error("Delta16 column mismatch");
                }
                for (Word c = 0; c < 3; ++c) {
                    Word byte = 3 * i + c;
                    Word q = (words.at(rgb + byte / 4) >> (8 * (byte % 4))) & 255;
                    Real value = Real(q) * std::bit_cast<Real>(words.at(start + 1 + c));
                    if (!(value >= 0 && value <= row[i].w[c])) {
                        throw std::logic_error("Nonconservative U8 coefficient");
                    }
                    sum[col][c] += value;
                }
            }
            if (escape != words.size()) {
                throw std::logic_error("Delta16 block extent mismatch");
            }
        }

        template <class T> std::vector<T> read(const VkContext& ctx, const GpuBuffer& b, size_t n) {
            if (n > b.size / sizeof(T)) {
                throw std::invalid_argument("Truncated FP32 operator");
            }
            std::vector<T> v(n);
            ctx.download_buffer(b, v.data(), n * sizeof(T));
            return v;
        }

        constexpr auto STORAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        constexpr Word BINDINGS = 14;

        struct PackPush {
            Word rows, terms, cells, unknowns, step, g_terms;
        };

        struct PackStats {
            Word fault, words, escapes, peak, combined, short_terms, medium_terms, long_terms;
            Word short_rows, medium_rows, long_rows, covered_rows;
        };
        static_assert(sizeof(PackStats) == 48);

        void barrier(VkCommandBuffer cmd) {
            VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                 &memory, 0, nullptr, 0, nullptr);
        }

        // Only the two fixed-size summaries cross back to the host. The first
        // sizes the exact allocation. The second returns the two column maxima.
        struct DevicePack {
            const VkContext& ctx;
            ComputePipeline order{}, encode{};
            std::array<GpuBuffer, BINDINGS> buffers{};
            GpuBuffer receipt{};
            Word max_range = 0;

            explicit DevicePack(const VkContext& ctx) : ctx(ctx) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
                max_range = props.limits.maxStorageBufferRange;
                if (ctx.features().subgroup_size < 16 || 128 % ctx.features().subgroup_size != 0) {
                    throw std::runtime_error("U8 packing needs full subgroups of at least 16 lanes");
                }
            }

            ~DevicePack() {
                ctx.destroy_compute_pipeline(order);
                ctx.destroy_compute_pipeline(encode);
                ctx.destroy_buffer(receipt);
                for (Word j : {4, 5, 6, 7, 11}) {
                    ctx.destroy_buffer(buffers[j]);
                }
            }

            GpuBuffer allocate(uint64_t bytes) const {
                if (bytes > max_range) {
                    throw std::length_error("U8 buffer exceeds storage range");
                }
                return ctx.create_buffer(std::max<uint64_t>(bytes, 16), STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            }

            void input(Word j, const GpuBuffer& b, uint64_t count, Word stride) {
                if (count && (!b || count * stride > b.size || b.size > max_range)) {
                    throw std::invalid_argument("Invalid U8 source buffer");
                }
                buffers[j] = b;
            }

            void descriptors(ComputePipeline& pipe) {
                std::array<VkWriteDescriptorSet, BINDINGS> writes{};
                std::array<VkDescriptorBufferInfo, BINDINGS> infos{};
                for (Word j = 0; j < BINDINGS; ++j) {
                    const auto& b = buffers[j] ? buffers[j] : buffers[7];
                    infos[j] = {b.handle, 0, b.size};
                    auto& w = writes[j];
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = pipe.desc_set;
                    w.dstBinding = j;
                    w.descriptorCount = 1;
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w.pBufferInfo = &infos[j];
                }
                vkUpdateDescriptorSets(ctx.device(), BINDINGS, writes.data(), 0, nullptr);
            }

            void dispatch(VkCommandBuffer cmd, const ComputePipeline& pipe, PackPush pc, Word step, Word groups) {
                if (!groups) {
                    return;
                }
                pc.step = step;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                Word y = (groups + 65534) / 65535;
                vkCmdDispatch(cmd, (groups + y - 1) / y, y, 1);
                barrier(cmd);
            }

            void read_stats(VkCommandBuffer cmd) const {
                const VkBufferCopy copy{0, 0, sizeof(PackStats)};
                vkCmdCopyBuffer(cmd, buffers[7].handle, receipt.handle, 1, &copy);
            }

            PackStats stats() const {
                PackStats summary;
                std::memcpy(&summary, receipt.mapped, sizeof(summary));
                if (summary.fault) {
                    throw std::runtime_error("Device U8 packing fault " + std::to_string(summary.fault));
                }
                return summary;
            }

            void pack(const GpuCellAssetTable& src, GpuCellAssetTable& dst, MatrixAudit& audit,
                      const GpuTransportLinks* links) {
                PackPush pc{src.total_rows, src.total_nnz, src.cell_count, src.unknown_count, 0, 0};
                if ((!pc.rows && pc.terms) || (!pc.cells && pc.rows)) {
                    throw std::invalid_argument("Missing matrix rows or cells");
                }
                input(0, src.row_ptr, uint64_t(pc.rows) + 1, 4);
                input(1, src.row_target, pc.rows, 4);
                input(2, src.cell_descs, pc.cells, sizeof(GpuCellDesc));
                input(3, src.col_idx, pc.terms, 4);
                input(8, src.val_rgb, pc.terms, sizeof(Weight));
                if (links) {
                    if (links->unknown_count != pc.unknowns || links->fp16_weights) {
                        throw std::invalid_argument("U8 column audit expects matching FP32 links");
                    }
                    pc.g_terms = links->g_nnz;
                    input(12, links->g_col_idx, pc.g_terms, 4);
                    input(13, links->g_val_rgb, pc.g_terms, sizeof(Weight));
                }
                std::vector<VkDescriptorSetLayoutBinding> bindings(BINDINGS);
                for (Word j = 0; j < BINDINGS; ++j) {
                    bindings[j] = {j, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                }
                order = ctx.create_compute_pipeline(VkContext::shader_path("solve_u8_pack_sort.comp.spv"), bindings,
                                                    sizeof(pc));
                encode =
                    ctx.create_compute_pipeline(VkContext::shader_path("solve_u8_pack.comp.spv"), bindings, sizeof(pc));
                buffers[4] = allocate(8ull * pc.terms);
                buffers[5] = allocate(8ull * pc.terms);
                buffers[6] = allocate(16ull * pc.rows);
                buffers[7] = allocate(sizeof(PackStats) + 160 * 8);
                buffers[11] = allocate(24ull * pc.unknowns);
                receipt = ctx.create_buffer(sizeof(PackStats), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                dst.cell_count = pc.cells;
                dst.total_rows = pc.rows;
                dst.unknown_count = pc.unknowns;
                dst.entry_count = src.entry_count;
                dst.total_nnz = pc.terms;
                dst.row_ptr = allocate(4ull * (pc.rows + 1));
                dst.row_target = allocate(4ull * pc.rows);
                dst.cell_descs = allocate(sizeof(GpuCellDesc) * pc.cells);
                descriptors(order);
                descriptors(encode);
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd);
                    auto copy = [&](Word index, const GpuBuffer& out, VkDeviceSize bytes) {
                        if (bytes) {
                            const VkBufferCopy region{0, 0, bytes};
                            vkCmdCopyBuffer(cmd, buffers[index].handle, out.handle, 1, &region);
                        }
                    };
                    copy(0, dst.row_ptr, 4ull * (pc.rows + 1));
                    copy(1, dst.row_target, 4ull * pc.rows);
                    copy(2, dst.cell_descs, sizeof(GpuCellDesc) * pc.cells);
                    for (Word j : {7, 11}) {
                        vkCmdFillBuffer(cmd, buffers[j].handle, 0, VK_WHOLE_SIZE, 0);
                    }
                    barrier(cmd);
                    dispatch(cmd, order, pc, 1, pc.cells);
                    dispatch(cmd, order, pc, 0, pc.rows);
                    dispatch(cmd, encode, pc, 0, 1);
                    read_stats(cmd);
                });
                const auto sizing = stats();
                auto& b = dst.buckets;
                b.total_rows = pc.rows;
                b.total_nnz = pc.terms;
                b.b1_count = sizing.short_rows;
                b.b1_nnz = sizing.short_terms;
                b.b8_offset = b.b1_count;
                b.b8_count = sizing.medium_rows;
                b.b8_nnz = sizing.medium_terms;
                b.b32_offset = b.b8_offset + b.b8_count;
                b.b32_count = sizing.long_rows;
                b.b32_nnz = sizing.long_terms;
                b.non_empty_rows = b.b32_offset + b.b32_count;
                b.empty_rows = pc.rows - b.non_empty_rows;
                if (sizing.covered_rows != pc.rows || b.b1_nnz + b.b8_nnz + b.b32_nnz != pc.terms ||
                    b.non_empty_rows > pc.rows) {
                    throw std::runtime_error("U8 bucket count mismatch");
                }
                buffers[9] = dst.col_idx = allocate(4ull * sizing.words);
                buffers[10] = dst.bucket_info = allocate(sizeof(GpuBucketRecord) * b.non_empty_rows);
                descriptors(encode);
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd);
                    Word rows_per_group = 128 / ctx.features().subgroup_size;
                    dispatch(cmd, encode, pc, 1, (pc.rows + rows_per_group - 1) / rows_per_group);
                    dispatch(cmd, encode, pc, 3, (3 * pc.unknowns + 127) / 128);
                    if (pc.g_terms) {
                        dispatch(cmd, encode, pc, 2, (pc.g_terms + 127) / 128);
                        dispatch(cmd, encode, pc, 4, (3 * pc.unknowns + 127) / 128);
                    }
                    read_stats(cmd);
                });
                const auto result = stats();
                audit.payload_bytes = 4ull * sizing.words;
                audit.escapes = sizing.escapes;
                audit.max_column = std::bit_cast<Real>(result.peak);
                audit.max_with_relation = pc.g_terms ? std::bit_cast<Real>(result.combined) : audit.max_column;
                if (!(audit.max_column <= Real(1.0001) && audit.max_with_relation <= Real(1.0001))) {
                    throw std::runtime_error("Device packed column exceeds passivity bound");
                }
                dst.vram_bytes = dst.row_ptr.size + dst.row_target.size + dst.cell_descs.size + dst.col_idx.size +
                                 dst.bucket_info.size;
            }
        };
    }  // namespace

    GpuCellAssetTable pack_solver_matrix(const VkContext& ctx, const GpuCellAssetTable& src, MatrixCompression format,
                                         MatrixAudit& audit, const EntryRelation* relation,
                                         const GpuTransportLinks* links) {
        if (src.fp16_weights || !src.val_rgb || !src.unknown_count) {
            throw std::invalid_argument("Expected an FP32 operator");
        }
        audit = {};
        if (links && (relation || format != MatrixCompression::U8Delta16)) {
            throw std::invalid_argument("Supply device links only for device packing without a host relation");
        }
        if (format == MatrixCompression::U8Delta16) {
            DevicePack packer(ctx);
            GpuCellAssetTable result;
            GpuTransportLinks staging;
            try {
                // Compatibility for callers with only a host G. The resident path supplies links directly.
                if (relation) {
                    const auto& offsets = relation->row_start;
                    if (offsets.size() != size_t(src.unknown_count) + 1 || offsets.front() != 0 ||
                        size_t(offsets.back()) != relation->row_weight.size() ||
                        !std::is_sorted(offsets.begin(), offsets.end())) {
                        throw std::invalid_argument("Invalid relation offsets");
                    }
                    std::vector<Word> sources;
                    std::vector<Weight> weights;
                    for (Word i = 0; i < src.unknown_count; ++i) {
                        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
                            const auto w = relation->row_weight[j];
                            sources.push_back(i);
                            weights.push_back({w.x, w.y, w.z, 0});
                        }
                    }
                    staging.unknown_count = src.unknown_count;
                    staging.g_nnz = sources.size();
                    staging.g_col_idx = ctx.create_device_buffer(sources, STORAGE);
                    staging.g_val_rgb = ctx.create_device_buffer(weights, STORAGE);
                    links = &staging;
                }
                packer.pack(src, result, audit, links);
            } catch (...) {
                destroy_cell_assets(ctx, result);
                destroy_transport_links(ctx, staging);
                throw;
            }
            destroy_transport_links(ctx, staging);
            return result;
        }
        auto ptr = read<Word>(ctx, src.row_ptr, size_t(src.total_rows) + 1);
        auto target = read<Word>(ctx, src.row_target, src.total_rows);
        auto cells = read<GpuCellDesc>(ctx, src.cell_descs, src.cell_count);
        auto col = read<Word>(ctx, src.col_idx, src.total_nnz);
        auto w = read<Weight>(ctx, src.val_rgb, src.total_nnz);
        if (ptr.front() || ptr.back() != src.total_nnz || !std::is_sorted(ptr.begin(), ptr.end())) {
            throw std::invalid_argument("Invalid FP32 row offsets");
        }
        const bool u8 = format == MatrixCompression::U8Delta16Reference;
        GpuCellAssetTable dst;
        dst.cell_count = src.cell_count;
        dst.entry_count = src.entry_count;
        dst.unknown_count = src.unknown_count;
        dst.total_rows = src.total_rows;
        dst.total_nnz = src.total_nnz;
        dst.fp16_weights = !u8;
        auto& buckets = dst.buckets;
        auto& records = dst.host_bucket_info;
        std::vector<Word> stream, half;
        std::vector<Term> row;
        Ledger sum(src.unknown_count);
        stream.reserve(size_t(src.total_nnz) * (u8 ? 2 : 1));
        if (!u8) {
            half.reserve(size_t(src.total_nnz) * 2);
        }
        for (Word cell = 0; cell < cells.size(); ++cell) {
            const auto& desc = cells[cell];
            for (Word i = 0; i < desc.row_count; ++i) {
                Word r = desc.row_begin + i;
                if (r != dst.host_cell_of_row.size() || r >= src.total_rows || target[r] >= src.unknown_count) {
                    throw std::invalid_argument("Invalid cell row slice");
                }
                dst.host_cell_of_row.push_back(cell);
                row.clear();
                for (Word j = ptr[r]; j < ptr[r + 1]; ++j) {
                    if (col[j] >= src.unknown_count) {
                        throw std::invalid_argument("Invalid FP32 column");
                    }
                    for (int c = 0; c < 3; ++c) {
                        if (!(w[j][c] >= 0 && w[j][c] <= Real(1.0001))) {
                            throw std::invalid_argument("Invalid FP32 weight");
                        }
                    }
                    row.push_back({col[j], w[j]});
                }
                if (row.empty()) {
                    continue;
                }
                const Word n = row.size();
                if (stream.size() > UINT32_MAX - n) {
                    throw std::length_error("Packed stream index overflow");
                }
                Word start = stream.size();
                records.push_back({start, start + n, target[r], cell});
                if (n <= 16) {
                    ++buckets.b1_count;
                    buckets.b1_nnz += n;
                } else if (!u8 && n <= 128) {
                    ++buckets.b8_count;
                    buckets.b8_nnz += n;
                } else {
                    ++buckets.b32_count;
                    buckets.b32_nnz += n;
                }
                auto by_column = [](auto& a, auto& b) { return a.column < b.column; };
                if (u8) {
                    std::stable_sort(row.begin(), row.end(), by_column);
                } else {
                    std::sort(row.begin(), row.end(), by_column);
                }
                if (u8) {
                    for (size_t j = 0; j < n; j += BLOCK) {
                        size_t first = stream.size();
                        Word count = std::min<size_t>(BLOCK, n - j);
                        pack_block(stream, row.data() + j, count, audit);
                        audit_block(stream, first, row.data() + j, count, sum);
                    }
                } else {
                    for (auto& t : row) {
                        stream.push_back(t.column);
                        Word h[3];
                        for (int c = 0; c < 3; ++c) {
                            h[c] = half_down(t.w[c]);
                            sum[t.column][c] += unpack_half(h[c]);
                        }
                        half.push_back(h[0] | (h[1] << 16));
                        half.push_back(h[2]);
                    }
                }
            }
        }
        if (dst.host_cell_of_row.size() != src.total_rows) {
            throw std::invalid_argument("Missing cell rows");
        }
        for (auto& channels : sum) {
            for (auto& c : channels) {
                if (!(c.value() <= Real(1.0001))) {
                    throw std::runtime_error("Packed F column exceeds passivity bound");
                }
                audit.max_column = std::max(audit.max_column, c.value());
            }
        }
        if (relation) {
            if (relation->row_start.size() != sum.size() + 1) {
                throw std::invalid_argument("Mismatched relation columns");
            }
            for (size_t i = 0; i < sum.size(); ++i) {
                for (int j = relation->row_start[i]; j < relation->row_start[i + 1]; ++j) {
                    for (int c = 0; c < 3; ++c) {
                        Real value = relation->row_weight.at(j)[c];
                        if (!(value >= 0 && std::isfinite(value))) {
                            throw std::invalid_argument("Invalid relation weight");
                        }
                        sum[i][c] += value;
                    }
                }
                for (auto& c : sum[i]) {
                    audit.max_with_relation = std::max(audit.max_with_relation, c.value());
                }
            }
        }
        buckets.total_rows = src.total_rows;
        buckets.non_empty_rows = records.size();
        buckets.empty_rows = buckets.total_rows - buckets.non_empty_rows;
        buckets.b8_offset = buckets.b1_count;
        buckets.b32_offset = buckets.b8_offset + buckets.b8_count;
        buckets.total_nnz = src.total_nnz;
        std::stable_sort(records.begin(), records.end(),
                         [](auto& a, auto& b) { return a.end - a.begin < b.end - b.begin; });
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
        auto upload = [&](const auto& data) {
            if (data.size() > props.limits.maxStorageBufferRange / sizeof(data.front())) {
                throw std::length_error("Solver matrix exceeds storage range");
            }
            auto b =
                ctx.create_device_buffer(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            dst.vram_bytes += b.size;
            return b;
        };
        try {
            dst.col_idx = upload(stream);
            if (!u8) {
                dst.val_rgb_f16 = upload(half);
            }
            audit.payload_bytes = dst.vram_bytes;
            dst.cell_descs = upload(cells);
            dst.row_ptr = upload(ptr);
            dst.row_target = upload(target);
            dst.bucket_info = upload(records);
        } catch (...) {
            destroy_cell_assets(ctx, dst);
            throw;
        }
        dst.host_row_ptr = std::move(ptr);
        dst.host_row_target = std::move(target);
        return dst;
    }
}  // namespace bolt::vk
