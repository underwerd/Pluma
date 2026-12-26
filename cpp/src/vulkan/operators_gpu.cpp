#include "bolt/vulkan/operators_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bolt::vk {

    namespace {

        using Clock = std::chrono::steady_clock;

        double ms_since(Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        struct alignas(16) Vec4f {
            float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
        };
        static_assert(sizeof(Vec4f) == 16, "Vec4f must match GLSL vec4");

        struct alignas(8) Uvec2 {
            uint32_t x = 0, y = 0;
        };
        static_assert(sizeof(Uvec2) == 8, "Uvec2 must match GLSL uvec2");

        // IEEE-754 binary16 round-to-nearest-even encoding matching GLSL packHalf2x16.
        uint16_t float_to_half_bits(float f) {
            if (std::isnan(f)) {
                return 0u;
            }
            f = std::max(-65504.0f, std::min(65504.0f, f));
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            const uint32_t sign = (bits >> 16) & 0x8000u;
            const uint32_t exp = (bits >> 23) & 0xFFu;
            const uint32_t mant = bits & 0x7FFFFFu;
            if (exp == 0xFFu) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            const int new_exp = static_cast<int>(exp) - 127 + 15;
            if (new_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            if (new_exp <= 0) {
                if (new_exp < -10) {
                    return static_cast<uint16_t>(sign);
                }
                const uint32_t m = mant | 0x800000u;
                const int shift = 14 - new_exp;
                uint32_t half_m = m >> shift;
                const uint32_t rem = m & ((1u << shift) - 1u);
                const uint32_t halfway = 1u << (shift - 1);
                if (rem > halfway || (rem == halfway && (half_m & 1u) != 0u)) {
                    ++half_m;
                }
                return static_cast<uint16_t>(sign | half_m);
            }
            uint32_t out = sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
            const uint32_t rem = mant & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) != 0u)) {
                ++out;
            }
            return static_cast<uint16_t>(out);
        }

        Uvec2 pack_rgb_f16(const Vec4f& c) {
            const uint32_t rg = static_cast<uint32_t>(float_to_half_bits(c.x)) |
                                (static_cast<uint32_t>(float_to_half_bits(c.y)) << 16);
            const uint32_t b0 = static_cast<uint32_t>(float_to_half_bits(c.z));
            return Uvec2{rg, b0};
        }

        void build_row_buckets(const std::vector<uint32_t>& row_ptr, uint32_t row_count, uint32_t subgroup_size,
                               const std::vector<uint32_t>* row_target, const std::vector<uint32_t>* row_cell,
                               std::vector<GpuBucketRecord>& out_info, RowBuckets& rb) {
            const bool can_b8 = subgroup_size >= 8u && (subgroup_size & (subgroup_size - 1u)) == 0u;
            std::vector<uint32_t> b1, b8, b32;
            b1.reserve(row_count);
            b8.reserve(row_count / 4);
            b32.reserve(row_count / 32);
            uint32_t empty = 0;
            uint64_t total_nnz = 0;
            for (uint32_t r = 0; r < row_count; ++r) {
                const uint32_t begin = row_ptr[r];
                const uint32_t end = row_ptr[r + 1];
                const uint32_t len = end >= begin ? end - begin : 0u;
                total_nnz += len;
                if (len == 0u) {
                    ++empty;
                } else if (len <= 16u) {
                    b1.push_back(r);
                } else if (can_b8 && len <= 128u) {
                    b8.push_back(r);
                } else {
                    b32.push_back(r);
                }
            }
            const auto by_len_then_row = [&row_ptr](uint32_t a, uint32_t c) {
                const uint32_t la = row_ptr[a + 1] - row_ptr[a];
                const uint32_t lc = row_ptr[c + 1] - row_ptr[c];
                return la != lc ? la < lc : a < c;
            };
            std::sort(b1.begin(), b1.end(), by_len_then_row);
            std::sort(b8.begin(), b8.end(), by_len_then_row);
            std::sort(b32.begin(), b32.end(), by_len_then_row);

            rb = RowBuckets{};
            rb.total_rows = row_count;
            rb.empty_rows = empty;
            rb.b1_offset = 0;
            rb.b1_count = static_cast<uint32_t>(b1.size());
            rb.b8_offset = rb.b1_offset + rb.b1_count;
            rb.b8_count = static_cast<uint32_t>(b8.size());
            rb.b32_offset = rb.b8_offset + rb.b8_count;
            rb.b32_count = static_cast<uint32_t>(b32.size());
            rb.non_empty_rows = rb.b32_offset + rb.b32_count;
            rb.total_nnz = total_nnz;

            out_info.clear();
            out_info.reserve(rb.non_empty_rows);
            auto append = [&](const std::vector<uint32_t>& v, uint64_t& nnz_sum) {
                for (uint32_t r : v) {
                    const uint32_t begin = row_ptr[r];
                    const uint32_t end = row_ptr[r + 1];
                    const uint32_t target = row_target != nullptr ? (*row_target)[r] : r;
                    const uint32_t tag = row_cell != nullptr ? (*row_cell)[r] : r;
                    out_info.push_back(GpuBucketRecord{begin, end, target, tag});
                    nnz_sum += static_cast<uint64_t>(end - begin);
                }
            };
            append(b1, rb.b1_nnz);
            append(b8, rb.b8_nnz);
            append(b32, rb.b32_nnz);
        }

        struct RawEntry {
            uint32_t target = 0;
            uint32_t col = 0;
            float r = 0.0f, g = 0.0f, b = 0.0f;
        };

        Vec4f pack_rgb(const Colour& c) {
            return Vec4f{static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z), 0.0f};
        }

        std::vector<uint32_t> to_u32(const std::vector<int>& v) {
            std::vector<uint32_t> out(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (v[i] < 0) {
                    throw std::runtime_error("upload_transport_links: negative CSR index");
                }
                out[i] = static_cast<uint32_t>(v[i]);
            }
            return out;
        }

        uint32_t local_target_global(const EntryNumbering& num, std::size_t c, const SetId& to, int local_row,
                                     uint32_t unknown_count) {
            if (local_row < 0) {
                throw std::runtime_error("upload_cell_assets: negative local row index");
            }
            const auto r = static_cast<std::size_t>(local_row);
            long long g = -1;
            if (to.kind == SetKind::OUT) {
                if (r >= num.out_global[c].size()) {
                    throw std::runtime_error("upload_cell_assets: OUT local row out of range");
                }
                g = num.out_global[c][r];
            } else if (to.kind == SetKind::PRIVATE) {
                if (to.index < 0 || static_cast<std::size_t>(to.index) >= num.private_first[c].size()) {
                    throw std::runtime_error("upload_cell_assets: PRIVATE to-set index out of range");
                }
                g = static_cast<long long>(num.private_first[c][static_cast<std::size_t>(to.index)]) + local_row;
            } else {
                throw std::runtime_error("upload_cell_assets: block writes a non-OUT/PRIVATE set");
            }
            if (g < 0 || g >= static_cast<long long>(unknown_count)) {
                throw std::runtime_error("upload_cell_assets: global target unknown out of range");
            }
            return static_cast<uint32_t>(g);
        }

        uint32_t local_source_global(const EntryNumbering& num, std::size_t c, const SetId& from, int local_col,
                                     uint32_t unknown_count) {
            if (local_col < 0) {
                throw std::runtime_error("upload_cell_assets: negative local column index");
            }
            const auto k = static_cast<std::size_t>(local_col);
            long long g = -1;
            if (from.kind == SetKind::IN) {
                if (k >= num.in_global[c].size()) {
                    throw std::runtime_error("upload_cell_assets: IN local column out of range");
                }
                g = num.in_global[c][k];
            } else if (from.kind == SetKind::PRIVATE) {
                if (from.index < 0 || static_cast<std::size_t>(from.index) >= num.private_first[c].size()) {
                    throw std::runtime_error("upload_cell_assets: PRIVATE from-set index out of range");
                }
                g = static_cast<long long>(num.private_first[c][static_cast<std::size_t>(from.index)]) + local_col;
            } else {
                throw std::runtime_error("upload_cell_assets: block reads an unsupported from-set");
            }
            if (g < 0 || g >= static_cast<long long>(unknown_count)) {
                throw std::runtime_error("upload_cell_assets: global source unknown out of range");
            }
            return static_cast<uint32_t>(g);
        }

    }  // namespace

    GpuCellAssetTable upload_cell_assets(const VkContext& ctx, const Operators& ops, const AssembledScene& scene,
                                         const EntryRelation* relation, bool pack_fp16) {
        const auto t0 = Clock::now();
        const EntryNumbering& num = scene.numbering;
        const uint32_t unknown_count = static_cast<uint32_t>(num.unknown_count);
        const uint32_t cell_count = static_cast<uint32_t>(ops.parts.size());
        if (num.in_global.size() != ops.parts.size() || num.out_global.size() != ops.parts.size() ||
            num.private_first.size() != ops.parts.size()) {
            throw std::invalid_argument("upload_cell_assets: scene numbering and operators cell counts differ");
        }

        std::vector<GpuCellDesc> descs(cell_count);
        std::vector<uint32_t> row_target_all, row_ptr_all, row_cell_all;
        std::vector<uint32_t> col_idx_all;
        std::vector<Vec4f> val_rgb_all;
        std::vector<Uvec2> val_rgb_f16_all;
        row_ptr_all.push_back(0u);

        for (std::size_t c = 0; c < ops.parts.size(); ++c) {
            GpuCellDesc& desc = descs[c];
            const bool chosen = relation != nullptr && relation->chosen(c);
            desc.row_begin = static_cast<uint32_t>(row_target_all.size());
            desc.nnz_begin = static_cast<uint32_t>(col_idx_all.size());
            desc.in_count = static_cast<uint32_t>(num.in_global[c].size());
            desc.out_count = static_cast<uint32_t>(num.out_global[c].size());
            desc.flags = chosen ? 1u : 0u;

            std::vector<RawEntry> raw;
            const std::shared_ptr<const FieldPart>& part_ptr = ops.parts[c];
            if (part_ptr) {
                const FieldPart& part = *part_ptr;
                uint32_t priv_count = 0;
                for (const PrivateSet& s : part.sets) {
                    if (s.count < 0) {
                        throw std::runtime_error("upload_cell_assets: negative private set count");
                    }
                    priv_count += static_cast<uint32_t>(s.count);
                }
                desc.private_count = priv_count;

                for (std::size_t bi = 0; bi < part.blocks.size(); ++bi) {
                    const Block& blk = part.blocks[bi];
                    if (blk.from.kind == SetKind::PRODUCT || blk.to.kind == SetKind::PRODUCT) {
                        continue;
                    }
                    if (chosen && blk.arrival == Arrival::KEPT && blk.from.kind == SetKind::IN &&
                        blk.to.kind == SetKind::OUT) {
                        continue;
                    }
                    if (blk.format() == BlockFormat::APPLY) {
                        throw std::runtime_error("upload_cell_assets: cell " + std::to_string(c) + " block " +
                                                 std::to_string(bi) +
                                                 " is APPLY format (no stored matrix); convert or express as "
                                                 "SPARSE/DENSE/LOW_RANK before GPU upload");
                    }
                    const SparseBlock t = triplets_of(blk);
                    if (t.rows.size() != t.vals.size() || t.cols.size() != t.vals.size()) {
                        throw std::runtime_error("upload_cell_assets: triplet array sizes disagree");
                    }
                    const bool scale_exit = chosen && relation != nullptr && !relation->exit_scale.empty() &&
                                            blk.from.kind == SetKind::PRIVATE && blk.to.kind == SetKind::OUT;
                    raw.reserve(raw.size() + t.vals.size());
                    for (std::size_t k = 0; k < t.vals.size(); ++k) {
                        const uint32_t target = local_target_global(num, c, blk.to, t.rows[k], unknown_count);
                        const uint32_t col = local_source_global(num, c, blk.from, t.cols[k], unknown_count);
                        float r = static_cast<float>(t.vals[k].x);
                        float g = static_cast<float>(t.vals[k].y);
                        float b = static_cast<float>(t.vals[k].z);
                        if (scale_exit) {
                            const float s = static_cast<float>(relation->scale_of(static_cast<int>(target)));
                            r *= s;
                            g *= s;
                            b *= s;
                        }
                        raw.push_back(RawEntry{target, col, r, g, b});
                    }
                }
            }

            std::sort(raw.begin(), raw.end(), [](const RawEntry& a, const RawEntry& b) {
                return a.target != b.target ? a.target < b.target : a.col < b.col;
            });

            std::vector<uint32_t> cell_target, cell_off, cell_col;
            std::vector<Vec4f> cell_val;
            cell_off.push_back(0u);
            std::size_t i = 0;
            while (i < raw.size()) {
                const uint32_t target = raw[i].target;
                std::size_t row_end = i;
                while (row_end < raw.size() && raw[row_end].target == target) {
                    ++row_end;
                }
                cell_target.push_back(target);
                std::size_t j = i;
                while (j < row_end) {
                    const uint32_t col = raw[j].col;
                    float r = raw[j].r, g = raw[j].g, b = raw[j].b;
                    std::size_t m = j + 1;
                    while (m < row_end && raw[m].col == col) {
                        r += raw[m].r;
                        g += raw[m].g;
                        b += raw[m].b;
                        ++m;
                    }
                    cell_col.push_back(col);
                    cell_val.push_back(Vec4f{r, g, b, 0.0f});
                    j = m;
                }
                cell_off.push_back(static_cast<uint32_t>(cell_col.size()));
                i = row_end;
            }
            // Order rows within this cell by (nnz, target): preserves GpuCellDesc slice bounds and CSR
            // monotonicity while making equal-length rows contiguous in col_idx/val for coalesced tiling.
            std::vector<uint32_t> row_order(cell_target.size());
            for (std::size_t r = 0; r < row_order.size(); ++r) {
                row_order[r] = static_cast<uint32_t>(r);
            }
            std::sort(row_order.begin(), row_order.end(), [&](uint32_t a, uint32_t b) {
                const uint32_t la = cell_off[a + 1] - cell_off[a];
                const uint32_t lb = cell_off[b + 1] - cell_off[b];
                return la != lb ? la < lb : cell_target[a] < cell_target[b];
            });
            for (uint32_t r : row_order) {
                row_target_all.push_back(cell_target[r]);
                row_cell_all.push_back(static_cast<uint32_t>(c));
                for (uint32_t k = cell_off[r]; k < cell_off[r + 1]; ++k) {
                    col_idx_all.push_back(cell_col[k]);
                    if (pack_fp16) {
                        val_rgb_f16_all.push_back(pack_rgb_f16(cell_val[k]));
                    } else {
                        val_rgb_all.push_back(cell_val[k]);
                    }
                }
                row_ptr_all.push_back(static_cast<uint32_t>(col_idx_all.size()));
            }

            desc.row_count = static_cast<uint32_t>(row_target_all.size()) - desc.row_begin;
            desc.nnz_count = static_cast<uint32_t>(col_idx_all.size()) - desc.nnz_begin;
        }

        // Verify every output row across all cells writes a disjoint target unknown index.
        {
            std::vector<uint32_t> check = row_target_all;
            std::sort(check.begin(), check.end());
            for (std::size_t i = 0; i < check.size(); ++i) {
                if (check[i] >= unknown_count) {
                    throw std::runtime_error("upload_cell_assets: row target outside unknown_count");
                }
                if (i > 0 && check[i] == check[i - 1]) {
                    throw std::runtime_error("upload_cell_assets: two cell rows write the same target unknown " +
                                             std::to_string(check[i]));
                }
            }
        }

        GpuCellAssetTable table;
        table.cell_count = cell_count;
        table.entry_count = static_cast<uint32_t>(num.entry_count);
        table.unknown_count = unknown_count;
        table.total_rows = static_cast<uint32_t>(row_target_all.size());
        table.total_nnz = static_cast<uint32_t>(col_idx_all.size());

        const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        table.fp16_weights = pack_fp16;
        std::vector<GpuBucketRecord> bucket_info_vec;
        build_row_buckets(row_ptr_all, table.total_rows, ctx.features().subgroup_size, &row_target_all, &row_cell_all,
                          bucket_info_vec, table.buckets);

        table.cell_descs = ctx.create_device_buffer(descs, ssbo);
        table.row_target = ctx.create_device_buffer(row_target_all, ssbo);
        table.row_ptr = ctx.create_device_buffer(row_ptr_all, ssbo);
        table.col_idx = ctx.create_device_buffer(col_idx_all, ssbo);
        if (pack_fp16) {
            table.val_rgb_f16 = ctx.create_device_buffer(val_rgb_f16_all, ssbo);
        } else {
            table.val_rgb = ctx.create_device_buffer(val_rgb_all, ssbo);
        }
        table.bucket_info = ctx.create_device_buffer(bucket_info_vec, ssbo | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        table.host_row_ptr = std::move(row_ptr_all);
        table.host_row_target = std::move(row_target_all);
        table.host_cell_of_row = std::move(row_cell_all);
        table.host_bucket_info = std::move(bucket_info_vec);

        table.vram_bytes = static_cast<uint64_t>(
            table.cell_descs.size + table.row_target.size + table.row_ptr.size + table.col_idx.size +
            table.val_rgb.size + table.val_rgb_f16.size + table.bucket_info.size);
        table.upload_ms = ms_since(t0);
        return table;
    }

    GpuTransportLinks upload_transport_links(const VkContext& ctx, const Transport& transport,
                                             const AssembledScene& scene, const EntryRelation* relation,
                                             bool pack_fp16) {
        const auto t0 = Clock::now();
        const EntryNumbering& num = scene.numbering;
        const uint32_t entry_count = static_cast<uint32_t>(num.entry_count);
        const uint32_t unknown_count = static_cast<uint32_t>(num.unknown_count);
        if (transport.H.rows() != num.entry_count ||
            transport.H.start.size() != static_cast<std::size_t>(entry_count) + 1 ||
            transport.H.cols.size() != transport.H.vals.size()) {
            throw std::invalid_argument("upload_transport_links: transport.H CSR does not match scene entry_count");
        }

        GpuTransportLinks links;
        links.entry_count = entry_count;
        links.unknown_count = unknown_count;
        links.h_nnz = static_cast<uint32_t>(transport.H.vals.size());
        links.fp16_weights = pack_fp16;

        const std::vector<uint32_t> h_row_ptr = to_u32(transport.H.start);
        const std::vector<uint32_t> h_col_idx = to_u32(transport.H.cols);
        std::vector<uint32_t> h_vals_upload;
        if (pack_fp16) {
            const std::size_t h_count = transport.H.vals.size();
            h_vals_upload.assign((h_count + 1) / 2, 0u);
            for (std::size_t i = 0; i < h_count; ++i) {
                const uint32_t hb = static_cast<uint32_t>(float_to_half_bits(static_cast<float>(transport.H.vals[i])));
                if ((i & 1u) == 0u) {
                    h_vals_upload[i / 2] |= hb;
                } else {
                    h_vals_upload[i / 2] |= (hb << 16);
                }
            }
        } else {
            h_vals_upload.resize(transport.H.vals.size());
            for (std::size_t i = 0; i < h_vals_upload.size(); ++i) {
                std::memcpy(&h_vals_upload[i], &transport.H.vals[i], sizeof(float));
            }
        }

        std::vector<uint32_t> g_row_ptr(unknown_count + 1, 0u), g_col_idx;
        std::vector<Vec4f> g_val_rgb;
        std::vector<Uvec2> g_val_rgb_f16;
        if (relation != nullptr) {
            if (relation->entries != num.entry_count || relation->unknowns != num.unknown_count ||
                relation->col_start.size() != static_cast<std::size_t>(unknown_count) + 1 ||
                relation->col_in.size() != relation->col_weight.size()) {
                throw std::invalid_argument("upload_transport_links: relation CSR does not match scene numbering");
            }
            links.has_relation = true;
            links.g_nnz = static_cast<uint32_t>(relation->col_in.size());
            g_row_ptr = to_u32(relation->col_start);
            g_col_idx = to_u32(relation->col_in);
            if (pack_fp16) {
                g_val_rgb_f16.reserve(relation->col_weight.size());
                for (const Colour& w : relation->col_weight) {
                    g_val_rgb_f16.push_back(pack_rgb_f16(pack_rgb(w)));
                }
            } else {
                g_val_rgb.resize(relation->col_weight.size());
                for (std::size_t i = 0; i < g_val_rgb.size(); ++i) {
                    g_val_rgb[i] = pack_rgb(relation->col_weight[i]);
                }
            }
        }

        std::vector<uint32_t> is_in(unknown_count, 0u);
        for (const std::vector<int>& entries : num.in_global) {
            for (const int e : entries) {
                if (e < 0 || e >= num.entry_count) {
                    throw std::runtime_error("upload_transport_links: in_global entry outside entry_count");
                }
                is_in[static_cast<std::size_t>(e)] = 1u;
            }
        }

        std::vector<GpuBucketRecord> h_bucket_info_vec, g_bucket_info_vec;
        build_row_buckets(h_row_ptr, entry_count, ctx.features().subgroup_size, nullptr, nullptr, h_bucket_info_vec,
                          links.h_buckets);
        build_row_buckets(g_row_ptr, unknown_count, ctx.features().subgroup_size, nullptr, nullptr, g_bucket_info_vec,
                          links.g_buckets);

        const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        links.h_row_ptr = ctx.create_device_buffer(h_row_ptr, ssbo);
        links.h_col_idx = ctx.create_device_buffer(h_col_idx, ssbo);
        links.h_vals = ctx.create_device_buffer(h_vals_upload, ssbo);
        links.h_bucket_info = ctx.create_device_buffer(h_bucket_info_vec, ssbo);
        links.g_row_ptr = ctx.create_device_buffer(g_row_ptr, ssbo);
        links.g_col_idx = ctx.create_device_buffer(g_col_idx, ssbo);
        if (pack_fp16) {
            links.g_val_rgb_f16 = ctx.create_device_buffer(g_val_rgb_f16, ssbo);
        } else {
            links.g_val_rgb = ctx.create_device_buffer(g_val_rgb, ssbo);
        }
        links.g_bucket_info = ctx.create_device_buffer(g_bucket_info_vec, ssbo);
        links.is_in_entry = ctx.create_device_buffer(is_in, ssbo);

        links.vram_bytes = static_cast<uint64_t>(
            links.h_row_ptr.size + links.h_col_idx.size + links.h_vals.size + links.h_bucket_info.size +
            links.g_row_ptr.size + links.g_col_idx.size + links.g_val_rgb.size + links.g_val_rgb_f16.size +
            links.g_bucket_info.size + links.is_in_entry.size);
        links.upload_ms = ms_since(t0);
        return links;
    }

    namespace detail {

        void filter_active_bucket_records(const GpuCellAssetTable& assets, const std::vector<uint8_t>& active_mask,
                                          GpuBucketRecord* out_records, RowBuckets& out_buckets,
                                          uint32_t& active_cell_count) {
            if (!active_mask.empty() && active_mask.size() != static_cast<std::size_t>(assets.cell_count)) {
                throw std::invalid_argument("filter_active_bucket_records: active_mask size must equal cell_count");
            }
            if (assets.host_bucket_info.size() != static_cast<std::size_t>(assets.buckets.non_empty_rows)) {
                throw std::invalid_argument("filter_active_bucket_records: assets host_bucket_info missing or stale");
            }
            const auto& src = assets.host_bucket_info;
            const std::size_t n = src.size();
            const std::size_t b8_begin = assets.buckets.b8_offset;
            const std::size_t b32_begin = assets.buckets.b32_offset;
            if (b8_begin > b32_begin || b32_begin > n) {
                throw std::runtime_error("filter_active_bucket_records: inconsistent RowBuckets offsets");
            }

            out_buckets = RowBuckets{};
            out_buckets.total_rows = assets.total_rows;
            if (active_mask.empty()) {
                active_cell_count = assets.cell_count;
                if (n > 0) {
                    std::memcpy(out_records, src.data(), n * sizeof(GpuBucketRecord));
                }
                out_buckets = assets.buckets;
                return;
            }

            uint32_t active_cells = 0;
            for (uint8_t v : active_mask) {
                active_cells += v != 0u ? 1u : 0u;
            }
            active_cell_count = active_cells;

            // Branchless compaction: out_records has capacity >= src.size(), so unconditional slot writes are
            // always in-bounds and avoid 50% branch mispredicts on interleaved cell masks.
            const std::size_t cell_count = static_cast<std::size_t>(assets.cell_count);
            auto keep_row = [&](const GpuBucketRecord& r) -> std::size_t {
                const std::size_t cid = r.cell < cell_count ? static_cast<std::size_t>(r.cell) : 0u;
                const std::size_t in_bounds = r.cell < cell_count ? 1u : 0u;
                return (active_mask[cid] != 0u ? in_bounds : 0u);
            };
            std::size_t out_count = 0;
            uint64_t b1_nnz = 0, b8_nnz = 0, b32_nnz = 0;
            for (std::size_t i = 0; i < b8_begin; ++i) {
                const GpuBucketRecord& r = src[i];
                const std::size_t k = keep_row(r);
                out_records[out_count] = r;
                out_count += k;
                b1_nnz += k != 0u ? static_cast<uint64_t>(r.end - r.begin) : 0u;
            }
            out_buckets.b1_offset = 0u;
            out_buckets.b1_count = static_cast<uint32_t>(out_count);
            out_buckets.b8_offset = static_cast<uint32_t>(out_count);

            for (std::size_t i = b8_begin; i < b32_begin; ++i) {
                const GpuBucketRecord& r = src[i];
                const std::size_t k = keep_row(r);
                out_records[out_count] = r;
                out_count += k;
                b8_nnz += k != 0u ? static_cast<uint64_t>(r.end - r.begin) : 0u;
            }
            out_buckets.b8_count = static_cast<uint32_t>(out_count) - out_buckets.b8_offset;
            out_buckets.b32_offset = static_cast<uint32_t>(out_count);

            for (std::size_t i = b32_begin; i < n; ++i) {
                const GpuBucketRecord& r = src[i];
                const std::size_t k = keep_row(r);
                out_records[out_count] = r;
                out_count += k;
                b32_nnz += k != 0u ? static_cast<uint64_t>(r.end - r.begin) : 0u;
            }
            out_buckets.b32_count = static_cast<uint32_t>(out_count) - out_buckets.b32_offset;
            out_buckets.non_empty_rows = static_cast<uint32_t>(out_count);
            out_buckets.empty_rows = assets.total_rows >= out_buckets.non_empty_rows
                                         ? assets.total_rows - out_buckets.non_empty_rows
                                         : 0u;
            out_buckets.b1_nnz = b1_nnz;
            out_buckets.b8_nnz = b8_nnz;
            out_buckets.b32_nnz = b32_nnz;
            out_buckets.total_nnz = b1_nnz + b8_nnz + b32_nnz;
        }

    }  // namespace detail

    GpuActiveBuckets build_active_cell_buckets(const VkContext& ctx, const GpuCellAssetTable& assets,
                                               const std::vector<uint8_t>& active_mask) {
        const auto t0 = Clock::now();
        if (!active_mask.empty() && active_mask.size() != static_cast<std::size_t>(assets.cell_count)) {
            throw std::invalid_argument("build_active_cell_buckets: active_mask size must equal cell_count");
        }
        const std::size_t cap = std::max<std::size_t>(1u, assets.buckets.non_empty_rows);
        thread_local std::vector<GpuBucketRecord> scratch;
        if (scratch.size() < cap) {
            scratch.resize(cap);
        }
        RowBuckets rb{};
        uint32_t active_cells = 0;
        const auto h0 = Clock::now();
        detail::filter_active_bucket_records(assets, active_mask, scratch.data(), rb, active_cells);
        const auto t1 = Clock::now();

        GpuActiveBuckets out;
        out.active_cell_count = active_cells;
        out.cell_count = assets.cell_count;
        out.buckets = rb;
        out.active_nnz = rb.total_nnz;
        if (rb.non_empty_rows == 0) {
            scratch[0] = GpuBucketRecord{};
        }
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(std::max<std::size_t>(1u, rb.non_empty_rows)) * sizeof(GpuBucketRecord);
        out.bucket_info = ctx.create_device_buffer_from_data(
            scratch.data(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const auto t2 = Clock::now();

        out.host_build_ms = std::chrono::duration<double, std::milli>(t1 - h0).count();
        out.upload_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        out.build_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        return out;
    }

    void destroy_active_buckets(const VkContext& ctx, GpuActiveBuckets& active) {
        ctx.destroy_buffer(active.bucket_info);
        active.active_cell_count = 0;
        active.cell_count = 0;
        active.buckets = RowBuckets{};
        active.active_nnz = 0;
        active.host_build_ms = 0.0;
        active.upload_ms = 0.0;
        active.build_ms = 0.0;
    }

    void destroy_cell_assets(const VkContext& ctx, GpuCellAssetTable& table) {
        ctx.destroy_buffer(table.cell_descs);
        ctx.destroy_buffer(table.row_target);
        ctx.destroy_buffer(table.row_ptr);
        ctx.destroy_buffer(table.col_idx);
        ctx.destroy_buffer(table.val_rgb);
        ctx.destroy_buffer(table.val_rgb_f16);
        ctx.destroy_buffer(table.bucket_info);
        table.cell_count = 0;
        table.entry_count = 0;
        table.unknown_count = 0;
        table.total_rows = 0;
        table.total_nnz = 0;
        table.fp16_weights = false;
        table.buckets = RowBuckets{};
        table.host_row_ptr.clear();
        table.host_row_target.clear();
        table.host_cell_of_row.clear();
        table.host_bucket_info.clear();
        table.vram_bytes = 0;
        table.upload_ms = 0.0;
    }

    void destroy_transport_links(const VkContext& ctx, GpuTransportLinks& links) {
        ctx.destroy_buffer(links.h_row_ptr);
        ctx.destroy_buffer(links.h_col_idx);
        ctx.destroy_buffer(links.h_vals);
        ctx.destroy_buffer(links.h_bucket_info);
        ctx.destroy_buffer(links.g_row_ptr);
        ctx.destroy_buffer(links.g_col_idx);
        ctx.destroy_buffer(links.g_val_rgb);
        ctx.destroy_buffer(links.g_val_rgb_f16);
        ctx.destroy_buffer(links.g_bucket_info);
        ctx.destroy_buffer(links.is_in_entry);
        links.entry_count = 0;
        links.unknown_count = 0;
        links.h_nnz = 0;
        links.has_relation = false;
        links.g_nnz = 0;
        links.fp16_weights = false;
        links.h_buckets = RowBuckets{};
        links.g_buckets = RowBuckets{};
        links.vram_bytes = 0;
        links.upload_ms = 0.0;
    }

    void destroy_solve_buffers(const VkContext& ctx, GpuSolveBuffers& bufs) {
        ctx.destroy_buffer(bufs.u);
        ctx.destroy_buffer(bufs.xu);
        ctx.destroy_buffer(bufs.in_field);
        ctx.destroy_buffer(bufs.b);
        ctx.destroy_buffer(bufs.laid_in);
        bufs.unknown_count = 0;
    }

}  // namespace bolt::vk
