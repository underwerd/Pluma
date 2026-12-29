#pragma once

#include "bolt/backend/solve/transport.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include <algorithm>
#include <stdexcept>

namespace bolt::vk {
    // R H P on nested projected-solid-angle grids. R sums destination flux.
    // P splits each coarse source evenly among its fine descendants.
    inline SparseRows adaptive_k_transport(const SparseRows& fine, const EntryNumbering& src, const EntryNumbering& dst,
                                           const std::vector<CellCounts>& counts) {
        if (fine.rows() != src.entry_count || src.in_global.size() != dst.in_global.size() ||
            src.in_global.size() < counts.size()) {
            throw std::invalid_argument("Mismatched transport basis");
        }
        std::vector<int> parent(src.entry_count, -1);
        std::vector<Real> share(src.entry_count);
        std::vector<int> head(dst.entry_count, -1), next(src.entry_count);
        for (size_t cell = 0; cell < counts.size(); ++cell) {
            const int k = counts[cell].K;
            if (k != 1 && k != 2 && k != 4) {
                throw std::invalid_argument("Expected nested direction grids");
            }
            const int side = 4 / k;
            auto assign = [&](const auto& input, const auto& output) {
                if (input.size() % 16 || input.size() / 16 * k * k != output.size()) {
                    throw std::invalid_argument("Changed face partition");
                }
                for (size_t j = 0; j < input.size(); ++j) {
                    const int sub = (j % 4) / side + k * ((j % 16) / 4 / side);
                    const int id = input[j], target = output[(j / 16) * k * k + sub];
                    share.at(id) = Real(1) / (side * side);
                    parent[id] = target;
                    next[id] = head.at(target);
                    head[target] = id;
                }
            };
            assign(src.in_global[cell], dst.in_global[cell]);
            assign(src.out_global[cell], dst.out_global[cell]);
        }
        if (std::find(parent.begin(), parent.end(), -1) != parent.end() ||
            std::find(head.begin(), head.end(), -1) != head.end()) {
            throw std::invalid_argument("Incomplete interface projection");
        }
        SparseRows out;
        out.start.resize(dst.entry_count + 1);
        std::vector<int> slot(dst.entry_count, -1);
        for (int r = 0; r < dst.entry_count; ++r) {
            for (int i = head[r]; i >= 0; i = next[i]) {
                for (int j = fine.start[i]; j < fine.start[i + 1]; ++j) {
                    int c = fine.cols[j], col = parent.at(c);
                    if (slot[col] < out.start[r]) {
                        slot[col] = out.cols.size();
                        out.cols.push_back(col);
                        out.vals.push_back(0);
                    }
                    out.vals[slot[col]] += share[c] * fine.vals[j];
                }
            }
            out.start[r + 1] = out.cols.size();
        }
        return out;
    }
}  // namespace bolt::vk
