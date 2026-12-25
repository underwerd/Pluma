#include "bolt/vulkan/operators_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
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
                                         const EntryRelation* relation) {
        const auto t0 = Clock::now();
        const EntryNumbering& num = scene.numbering;
        const uint32_t unknown_count = static_cast<uint32_t>(num.unknown_count);
        const uint32_t cell_count = static_cast<uint32_t>(ops.parts.size());
        if (num.in_global.size() != ops.parts.size() || num.out_global.size() != ops.parts.size() ||
            num.private_first.size() != ops.parts.size()) {
            throw std::invalid_argument("upload_cell_assets: scene numbering and operators cell counts differ");
        }

        std::vector<GpuCellDesc> descs(cell_count);
        std::vector<uint32_t> row_target_all, row_ptr_all;
        std::vector<uint32_t> col_idx_all;
        std::vector<Vec4f> val_rgb_all;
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

            std::size_t i = 0;
            while (i < raw.size()) {
                const uint32_t target = raw[i].target;
                row_target_all.push_back(target);
                std::size_t row_end = i;
                while (row_end < raw.size() && raw[row_end].target == target) {
                    ++row_end;
                }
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
                    col_idx_all.push_back(col);
                    val_rgb_all.push_back(Vec4f{r, g, b, 0.0f});
                    j = m;
                }
                row_ptr_all.push_back(static_cast<uint32_t>(col_idx_all.size()));
                i = row_end;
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
        table.cell_descs = ctx.create_device_buffer(descs, ssbo);
        table.row_target = ctx.create_device_buffer(row_target_all, ssbo);
        table.row_ptr = ctx.create_device_buffer(row_ptr_all, ssbo);
        table.col_idx = ctx.create_device_buffer(col_idx_all, ssbo);
        table.val_rgb = ctx.create_device_buffer(val_rgb_all, ssbo);

        table.vram_bytes = static_cast<uint64_t>(table.cell_descs.size + table.row_target.size + table.row_ptr.size +
                                                 table.col_idx.size + table.val_rgb.size);
        table.upload_ms = ms_since(t0);
        return table;
    }

    GpuTransportLinks upload_transport_links(const VkContext& ctx, const Transport& transport,
                                             const AssembledScene& scene, const EntryRelation* relation) {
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

        const std::vector<uint32_t> h_row_ptr = to_u32(transport.H.start);
        const std::vector<uint32_t> h_col_idx = to_u32(transport.H.cols);
        std::vector<float> h_vals(transport.H.vals.size());
        for (std::size_t i = 0; i < h_vals.size(); ++i) {
            h_vals[i] = static_cast<float>(transport.H.vals[i]);
        }

        std::vector<uint32_t> g_row_ptr(unknown_count + 1, 0u), g_col_idx;
        std::vector<Vec4f> g_val_rgb;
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
            g_val_rgb.resize(relation->col_weight.size());
            for (std::size_t i = 0; i < g_val_rgb.size(); ++i) {
                g_val_rgb[i] = pack_rgb(relation->col_weight[i]);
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

        const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        links.h_row_ptr = ctx.create_device_buffer(h_row_ptr, ssbo);
        links.h_col_idx = ctx.create_device_buffer(h_col_idx, ssbo);
        links.h_vals = ctx.create_device_buffer(h_vals, ssbo);
        links.g_row_ptr = ctx.create_device_buffer(g_row_ptr, ssbo);
        links.g_col_idx = ctx.create_device_buffer(g_col_idx, ssbo);
        links.g_val_rgb = ctx.create_device_buffer(g_val_rgb, ssbo);
        links.is_in_entry = ctx.create_device_buffer(is_in, ssbo);

        links.vram_bytes = static_cast<uint64_t>(
            links.h_row_ptr.size + links.h_col_idx.size + links.h_vals.size + links.g_row_ptr.size +
            links.g_col_idx.size + links.g_val_rgb.size + links.is_in_entry.size);
        links.upload_ms = ms_since(t0);
        return links;
    }

    void destroy_cell_assets(const VkContext& ctx, GpuCellAssetTable& table) {
        ctx.destroy_buffer(table.cell_descs);
        ctx.destroy_buffer(table.row_target);
        ctx.destroy_buffer(table.row_ptr);
        ctx.destroy_buffer(table.col_idx);
        ctx.destroy_buffer(table.val_rgb);
        table.cell_count = 0;
        table.entry_count = 0;
        table.unknown_count = 0;
        table.total_rows = 0;
        table.total_nnz = 0;
        table.vram_bytes = 0;
        table.upload_ms = 0.0;
    }

    void destroy_transport_links(const VkContext& ctx, GpuTransportLinks& links) {
        ctx.destroy_buffer(links.h_row_ptr);
        ctx.destroy_buffer(links.h_col_idx);
        ctx.destroy_buffer(links.h_vals);
        ctx.destroy_buffer(links.g_row_ptr);
        ctx.destroy_buffer(links.g_col_idx);
        ctx.destroy_buffer(links.g_val_rgb);
        ctx.destroy_buffer(links.is_in_entry);
        links.entry_count = 0;
        links.unknown_count = 0;
        links.h_nnz = 0;
        links.has_relation = false;
        links.g_nnz = 0;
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
