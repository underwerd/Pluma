// Build local operators on exactly the requested cells. Global triangle indices
// stay in the original TLAS even when a batch skips some regions.
#pragma once
#include <numeric>

#include "bolt/backend/channels/channels.hpp"
#include "bolt/vulkan/operator_full_gpu.hpp"
#include "../backend/gaze/world/world_entries.hpp"
#include "operator_full_layout.hpp"

namespace bolt::vk::native {
    // Formula cells keep a weak reference from scene cutting through expression.
    // Forward each independent expression to the current one-shot P9 batch.
    struct BatchBinding final : bolt::detail::FormulaBatch {
        std::shared_ptr<full::Layout> layout;
        std::shared_ptr<bolt::detail::Operator> bind(const CellEntries& entries, const CellGeometry& geometry,
                                                     Vec3 origin, const std::vector<Piece>& pieces,
                                                     const bolt::detail::PatchSet& patches) override {
            return layout->bind(entries, geometry, origin, pieces, patches);
        }
    };

    template <class F> void for_cells(size_t n, F f) {
        std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < n; ++i) {
            try {
                f(i);
            } catch (...) {
#pragma omp critical(gaze_native_build)
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }

    // Use the same contact cuts as World without measuring any CPU operators
    // or building a second transport table. Only F and K use this numbering.
    inline gaze::CutCell cut(const Carrier& carrier, const gaze::SpaceIndex& space, int id) {
        std::map<std::pair<int, int>, gaze::FaceContacts> contacts;
        auto faces = [&](CellFace f) -> const gaze::FaceContacts& {
            auto [it, fresh] = contacts.try_emplace(std::pair{f.cell, f.face});
            if (fresh) {
                it->second = gaze::contacts_of(carrier, space, f);
            }
            return it->second;
        };
        auto near = gaze::cells_that_cut(carrier, id, faces);
        return gaze::cut_by(carrier, id, near);
    }
    inline AssembledScene local_entries(const Carrier& carrier, const gaze::SpaceIndex& space, std::span<const int> ids,
                                        std::vector<std::vector<gaze::OtherSide>>& across) {
        AssembledScene out;
        auto& num = out.numbering;
        out.cell_entries.resize(ids.size());
        out.face_cell_of.resize(ids.size(), -1);
        num.in_global.resize(ids.size());
        num.out_global.resize(ids.size());
        across.resize(ids.size());
        for_cells(ids.size(), [&](size_t j) {
            auto c = cut(carrier, space, ids[j]);
            across[j] = std::move(c.across);
            out.cell_entries[j] = std::move(c.entries);
        });
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto& e = out.cell_entries[i];
            for (auto* side : {&num.in_global[i], &num.out_global[i]}) {
                side->resize(e.in_count());
                std::iota(side->begin(), side->end(), num.entry_count);
                num.entry_count += e.in_count();
            }
        }
        num.unknown_count = num.entry_count;
        return out;
    }
}  // namespace bolt::vk::native
