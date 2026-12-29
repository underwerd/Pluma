// One P9 build for a sorted cache-miss batch. E_x is exported separately
// because native transport, unlike the static solver, applies passage itself.
#pragma once

#include <chrono>
#include "gaze_native_batch.hpp"
#include "bolt/core/numerics.hpp"
#include "../backend/gaze/world/world_turned.hpp"

namespace bolt::vk::native {
    struct Stopwatch {
        using Clock = std::chrono::steady_clock;
        Clock::time_point start = Clock::now();
        Real ms() const { return std::chrono::duration<Real, std::milli>(Clock::now() - start).count(); }
    };

    struct FullBatch {
        const VkContext& ctx;
        Scene subset;
        OperatorFullGpu builder;
        std::vector<int> ids;
        std::vector<std::vector<gaze::OtherSide>> across;
        AssembledScene assembly;
        std::vector<UnifiedCell> cells;
        std::shared_ptr<full::Layout> layout;
        // Flight traverses all members of a retained batch, even if only
        // some slots are still active. A later bind of an evicted cell
        // replaces the formula callback's set. Keep the old shape alive.
        std::vector<bolt::detail::PatchSet> supports;
        Operators ops;
        std::vector<uint32_t> ptr, col;
        std::vector<full::Quad> value;
        FieldBuildCounts counts;

        FullBatch(const VkContext& context, const Scene& scene, const GpuScene& gpu, const Carrier& carrier,
                  const gaze::SpaceIndex& space, std::span<const int> misses, KindChoice kind, int k,
                  FieldBuildCounts build, NativeProfile& profile)
            : ctx(context), subset(scene), builder(ctx, subset, gpu), ids(misses.begin(), misses.end()),
              assembly(local_entries(carrier, space, misses, across)), counts(build) {
            subset.regions.clear();
            for (int id : ids) {
                subset.regions.push_back(scene.regions.at(id));
                cells.push_back(carrier.cell(id));
            }
            auto binding = std::dynamic_pointer_cast<BatchBinding>(kind.lattice.batch.lock());
            if (!binding || !builder.attach(kind, k)) {
                throw std::invalid_argument("unsupported native formula batch");
            }
            layout = std::dynamic_pointer_cast<full::Layout>(kind.lattice.batch.lock());
            if (!layout) {
                throw std::logic_error("missing P9 formula layout");
            }
            binding->layout = layout;
            // ALL_FIELD disables host landing. The native shader builds all
            // inter-cell links, so no host channel graph participates here.
            const Carrier empty({});
            const AssembledScene links;
            const Channels channels(empty, links);
            counts.share = ShareSetting::ALL_FIELD;
            counts.hand_on = HandOn::NONE;
            Stopwatch timer;
            ops = builder.build(cells, assembly, counts, empty, channels, true, false);
            profile.build = timer.ms();
            binding->layout.reset();
            supports.reserve(layout->bindings.size());
            for (auto& b : layout->bindings) {
                supports.push_back(*b.patches);
                b.patches = &supports.back();
            }
            EntryRelation relation;
            relation.by_lines.resize(ids.size(), 1);
            const auto& table = builder.assets(relation);
            auto download = [&](auto& a, const auto& b, size_t n) {
                a.resize(n);
                if (n) {
                    ctx.download_buffer(b, a.data(), n * sizeof(a.front()));
                }
            };
            timer = {};
            download(ptr, table.row_ptr, table.total_rows + 1);
            download(col, table.col_idx, table.total_nnz);
            download(value, table.val_rgb, table.total_nnz);
            profile.download = timer.ms();
            if (ptr.back() != table.total_nnz || builder.stats().fault ||
                builder.stats().max_column > 1 + numerics().check_table_sum) {
                throw std::runtime_error("invalid P9 sparse operator");
            }
        }

        // P9 indexes output faces by the reverse of the corresponding
        // inward square. Input columns retain their assembly numbering.
        template <class Add> void rows(size_t i, Add add) const {
            const auto& desc = layout->cells.at(i);
            const auto& num = assembly.numbering;
            uint32_t n = desc.entry_end - desc.first, m = desc.end - desc.entry_end;
            uint32_t first = num.in_global[i].at(0), priv = num.private_first[i].at(0);
            for (uint32_t j = desc.first; j < desc.end; ++j) {
                uint32_t row =
                    j < desc.entry_end ? layout->nodes[j].target - num.out_global[i].at(0) : 2 * n + j - desc.entry_end;
                for (uint32_t t = ptr.at(j); t < ptr.at(j + 1); ++t) {
                    uint32_t index = col.at(t);
                    if (index - first >= n && index - priv >= m) {
                        throw std::logic_error("cross-cell operator term");
                    }
                    auto w = value.at(t);
                    add(row, index - first < n ? index - first : 3 * n + index - priv, Colour{w[0], w[1], w[2]});
                }
            }
            const auto& part = *ops.parts.at(i);
            for (const auto& block : part.blocks) {
                if (block.arrival == Arrival::KEPT) {
                    const auto& b = std::get<SparseBlock>(block.payload);
                    for (size_t j = 0; j < b.rows.size(); ++j) {
                        add(n + b.rows[j], b.cols[j], b.vals[j]);
                    }
                }
            }
        }
    };
}  // namespace bolt::vk::native
