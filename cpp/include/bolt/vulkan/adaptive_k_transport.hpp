#pragma once

#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include <stdexcept>

namespace bolt::vk {
    // One restriction and prolongation for transport, lamps and exit rays. Only planar
    // Lambertian cells may change grid here, so private states are unchanged.
    class AdaptiveKProjection {
    public:
        AdaptiveKProjection(const EntryNumbering& src, const EntryNumbering& dst, const std::vector<CellCounts>& counts)
            : fine_entries_(src.entry_count), entries_(dst.entry_count), unknowns_(dst.unknown_count),
              parent_(src.unknown_count, -1), share_(src.unknown_count, 1), head_(entries_, -1), next_(fine_entries_) {
            if (src.private_first.size() < counts.size() || src.private_first.size() != dst.private_first.size() ||
                src.unknown_count - src.entry_count != unknowns_ - entries_) {
                throw std::invalid_argument("Mixed source projection changed private states");
            }
            for (size_t c = 0; c < counts.size(); ++c) {
                const int k = counts[c].K;
                if (k != 1 && k != 2 && k != 4) {
                    throw std::invalid_argument("Expected a nested source grid");
                }
                const int side = 4 / k;
                auto map = [&](const auto& in, const auto& out) {
                    if (in.size() % 16 || in.size() / 16 * k * k != out.size()) {
                        throw std::invalid_argument("Mixed source projection changed spatial pieces");
                    }
                    for (size_t i = 0; i < in.size(); ++i) {
                        int sub = (i % 4) / side + k * ((i % 16) / 4 / side);
                        const int id = in[i], target = out[(i / 16) * k * k + sub];
                        if (id < 0 || id >= fine_entries_ || parent_[id] != -1) {
                            throw std::invalid_argument("Invalid or duplicate fine entry");
                        }
                        parent_[id] = target;
                        share_[id] = Real(1) / (side * side);
                        next_[id] = head_.at(target);
                        head_[target] = id;
                    }
                };
                map(src.in_global.at(c), dst.in_global.at(c));
                map(src.out_global.at(c), dst.out_global.at(c));
                if (src.private_first[c].size() != dst.private_first[c].size()) {
                    throw std::invalid_argument("Changed private sets");
                }
                for (size_t j = 0; j < src.private_first[c].size(); ++j) {
                    if (src.private_first[c][j] - src.entry_count != dst.private_first[c][j] - entries_) {
                        throw std::invalid_argument("Changed private numbering");
                    }
                }
            }
            for (int first : head_) {
                Real mass = 0;
                for (int i = first; i >= 0; i = next_[i]) {
                    mass += share_[i];
                }
                if (mass != 1) {
                    throw std::invalid_argument("Nonconservative interface projection");
                }
            }
            for (int i = src.entry_count; i < src.unknown_count; ++i) {
                parent_[i] = entries_ + (i - src.entry_count);
            }
            for (auto i : parent_) {
                if (i < 0 || i >= unknowns_) {
                    throw std::invalid_argument("Incomplete source projection");
                }
            }
        }

        std::vector<Colour> restrict_flux(const std::vector<Colour>& src) const {
            if (src.empty()) {
                return {};
            }
            if (src.size() != parent_.size()) {
                throw std::invalid_argument("Invalid source length");
            }
            std::vector<Colour> out(unknowns_);
            for (size_t j = 0; j < src.size(); ++j) {
                auto& x = out[parent_[j]];
                x = x + src[j];
            }
            return out;
        }

        // R G P and its pre-response incident twin use the same source shares.
        EntryRelation project(const EntryRelation& r) const {
            if (r.entries != fine_entries_ || size_t(r.unknowns) != parent_.size()) {
                throw std::invalid_argument("Invalid source relation");
            }
            std::vector<Colour> kept(unknowns_), lost(unknowns_);
            std::vector<RelationValue> values, incident;
            values.reserve(r.row_out.size());
            incident.reserve(r.inc_in.size());
            for (int i = 0; i < r.unknowns; ++i) {
                int u = parent_[i];
                kept[u] = kept[u] + share_[i] * r.kept[i];
                lost[u] = lost[u] + share_[i] * r.lost[i];
                for (int j = r.row_start[i]; j < r.row_start[i + 1]; ++j) {
                    values.push_back({u, parent_[r.row_out[j]], share_[i] * r.row_weight[j]});
                }
                if (!r.inc_start.empty()) {
                    for (int j = r.inc_start[i]; j < r.inc_start[i + 1]; ++j) {
                        int from = r.inc_in[j];
                        incident.push_back({parent_[from], u, share_[from] * r.inc_weight[j]});
                    }
                }
            }
            auto out = make_relation(entries_, unknowns_, values, std::move(kept), std::move(lost), r.by_lines, r.made,
                                     incident);
            if (!r.exit_scale.empty()) {
                out.exit_scale.resize(entries_);
                for (int j = 0; j < r.entries; ++j) {
                    out.exit_scale[parent_[j]] += share_[j] * r.scale_of(j);
                }
            }
            return out;
        }

        // R H P on nested projected-solid-angle grids. Sum destination
        // flux and split each coarse source evenly over its fine children.
        SparseRows project(const SparseRows& fine) const {
            if (fine.rows() != fine_entries_) {
                throw std::invalid_argument("Mismatched transport basis");
            }
            SparseRows out;
            out.start.resize(entries_ + 1);
            std::vector<int> slot(entries_, -1);
            for (int r = 0; r < entries_; ++r) {
                for (int i = head_[r]; i >= 0; i = next_[i]) {
                    for (int j = fine.start[i]; j < fine.start[i + 1]; ++j) {
                        const int c = fine.cols[j];
                        if (c < 0 || c >= fine_entries_) {
                            throw std::invalid_argument("Invalid fine transport column");
                        }
                        const int col = parent_[c];
                        if (slot[col] < out.start[r]) {
                            slot[col] = out.cols.size();
                            out.cols.push_back(col);
                            out.vals.push_back(0);
                        }
                        out.vals[slot[col]] += share_[c] * fine.vals[j];
                    }
                }
                out.start[r + 1] = out.cols.size();
            }
            return out;
        }

    private:
        int fine_entries_, entries_, unknowns_;
        std::vector<int> parent_;
        std::vector<Real> share_;
        std::vector<int> head_, next_;
    };
}  // namespace bolt::vk
