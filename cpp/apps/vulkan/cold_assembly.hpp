#pragma once

#include "bolt/backend/assembly/assemble.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>

namespace bolt::vk::frame {
    // The static formula path needs the interface, shared hand-over and ordered
    // cell entries before the build. Exposed transport belongs to the device.
    inline AssembledScene cold_assembly(const std::vector<UnifiedCell>& cells, int handover_m) {
        using Timer = std::chrono::steady_clock;
        auto then = Timer::now();
        auto elapsed = [&] {
            auto now = Timer::now();
            Real t = std::chrono::duration<Real, std::milli>(now - then).count();
            then = now;
            return t;
        };
        AssembledScene a;
        std::vector<AssemblyCell> regions;
        a.face_cell_of.assign(cells.size(), -1);
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i].geometry.has_region()) {
                a.face_cell_of[i] = regions.size();
                a.cell_of_face_cell.push_back(i);
                regions.push_back(assembly_cell(cells[i]));
            }
        }
        a.faces = build_interface(regions);
        const auto& f = a.faces;
        Real interface_ms = elapsed();
        a.handover_m = handover_m;
        a.handover = hand_over(f, handover_m);
        Real shared_ms = elapsed();
        auto& n = a.numbering;
        n.unknown_count = n.entry_count = f.entry_count();
        n.cell_of.resize(n.entry_count);
        n.side_of.resize(n.entry_count);
        n.local_of.resize(n.entry_count);
        n.in_global.resize(cells.size());
        n.out_global.resize(cells.size());
        a.cell_entries.resize(cells.size());
        std::vector<std::vector<int>> ids(regions.size());
        std::vector<int> local(f.pieces.size());
        for (size_t p = 0; p < f.pieces.size(); ++p) {
            ids[f.pieces[p].cell].push_back(p);
        }
        const auto neighbours = piece_neighbours(f);
        const auto across = piece_neighbours_across(f);
        for (size_t c = 0; c < ids.size(); ++c) {
            const int u = a.cell_of_face_cell[c];
            auto& e = a.cell_entries[u];
            auto key = [&](int p) {
                const auto& q = f.pieces[p];
                return std::array{q.face, q.iu + q.iv * f.face_nu[f.face_index(c, q.face)], p};
            };
            std::sort(ids[c].begin(), ids[c].end(), [&](int x, int y) { return key(x) < key(y); });
            for (size_t i = 0; i < ids[c].size(); ++i) {
                local[ids[c][i]] = i;
            }
            auto adjacent = [&](const auto& list) {
                std::vector<EntryNeighbour> v;
                for (auto edge : list) {
                    v.push_back({local[edge.piece], edge.length});
                }
                std::sort(v.begin(), v.end(), [](auto x, auto y) { return x.piece < y.piece; });
                return v;
            };
            const int count = f.squares_of(c);
            for (int p : ids[c]) {
                const auto& q = f.pieces[p];
                e.pieces.push_back({q.face, q.iu, q.iv, q.polygons, q.area});
                e.neighbours.push_back(adjacent(neighbours[p]));
                e.across.push_back(adjacent(across[p]));
                e.in_group.push_back({e.in_count(), count});
                e.out_group.push_back({e.out_count(), count});
                for (int k = 0; k < count; ++k) {
                    for (int side : {SIDE_IN, SIDE_OUT}) {
                        const int g = f.entry(p, side, k);
                        const bool in = side == SIDE_IN;
                        auto& global = in ? n.in_global[u] : n.out_global[u];
                        n.local_of[g] = global.size();
                        n.cell_of[g] = u;
                        n.side_of[g] = side;
                        global.push_back(g);
                        (in ? e.in_ref : e.out_ref).push_back({local[p], k});
                        (in ? e.in_measure : e.out_measure).push_back(f.measure(g));
                    }
                }
            }
        }
        std::printf("interface_ms=%.3f shared_ms=%.3f entries_ms=%.3f\n", interface_ms, shared_ms, elapsed());
        return a;
    }
}  // namespace bolt::vk::frame
