#include "bolt/vulkan/solve_gpu.hpp"
#include "bolt/core/sum.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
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
    }  // namespace

    GpuCellAssetTable pack_solver_matrix(const VkContext& ctx, const GpuCellAssetTable& src, MatrixCompression format,
                                         MatrixAudit& audit, const EntryRelation* relation) {
        if (src.fp16_weights || !src.val_rgb || !src.unknown_count) {
            throw std::invalid_argument("Expected an FP32 operator");
        }
        audit = {};
        auto ptr = read<Word>(ctx, src.row_ptr, size_t(src.total_rows) + 1);
        auto target = read<Word>(ctx, src.row_target, src.total_rows);
        auto cells = read<GpuCellDesc>(ctx, src.cell_descs, src.cell_count);
        auto col = read<Word>(ctx, src.col_idx, src.total_nnz);
        auto w = read<Weight>(ctx, src.val_rgb, src.total_nnz);
        if (ptr.front() || ptr.back() != src.total_nnz || !std::is_sorted(ptr.begin(), ptr.end())) {
            throw std::invalid_argument("Invalid FP32 row offsets");
        }
        const bool u8 = format == MatrixCompression::U8Delta16;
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
                std::sort(row.begin(), row.end(), [](auto& a, auto& b) { return a.column < b.column; });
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
