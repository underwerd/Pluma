#pragma once

#include "cold_dispatch.hpp"
#include "operator_full_layout.hpp"
#include "../backend/lamp/follow.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/for_all.hpp"
#include <bit>
#include <map>

namespace bolt::vk::cold {
    struct Ray {
        Vec3 origin;
        U source;
        Vec3 direction;
        U aux;
        Colour weight;
        U flags;
        uint64_t key;
        Real start;
        U events;
    };
    struct alignas(16) Exit {
        Colour first;
        U begin;
        Real direct;
        U end;
    };
    static_assert(sizeof(Ray) == 64 && sizeof(Exit) == 32);

    // At l_p=l_d=1 the builder uses two strata. A rectangular
    // piece has one per triangle. Otherwise bisect the fan by area.
    struct Fan {
        struct Triangle {
            Vec2 a, b, c;
            Real before, area;
        };
        std::vector<Triangle> triangles;
        Real total = 0;
        bool equal = false;
        Fan(const EntryPiece& p, const FaceGeometry& face) {
            for (const auto& polygon : p.polygons) {
                for (size_t i = 1; i + 1 < polygon.size(); i++) {
                    Vec2 a = polygon[0], b = polygon[i], c = polygon[i + 1];
                    Real area = Real(.5) * std::abs(cross(b - a, c - a)) * face.scale();
                    if (area > 0) {
                        triangles.push_back({a, b, c, total, area});
                        total += area;
                    }
                }
            }
            if (triangles.empty()) {
                throw std::invalid_argument("Empty entry fan");
            }
            equal = triangles.size() == 2 &&
                    std::abs(triangles[0].area - triangles[1].area) <= numerics().piece_polygon_sliver * total;
        }
        Vec2 sample(int i, Real u, Real v) const {
            if (equal) {
                const auto& t = triangles[i];
                Real r = std::sqrt(u);
                return (1 - r) * t.a + (r * (1 - v)) * t.b + (r * v) * t.c;
            }
            Real at = (i + u) * (total / 2);
            size_t j = 0;
            while (j + 1 < triangles.size() && at >= triangles[j + 1].before) {
                ++j;
            }
            const auto& t = triangles[j];
            Real f = std::clamp((at - t.before) / t.area, Real(0), Real(1));
            return t.a + std::sqrt(v) * (t.b + f * (t.c - t.b) - t.a);
        }
    };

    struct Departures {
        std::vector<Exit> exits;
        std::vector<std::array<U, 2>> fallback;
        std::vector<Ray> rays;
        Departures(const AssembledScene& scene, const full::Layout& h, const Operators& ops, uint64_t stream) {
            const auto& n = scene.numbering;
            exits.resize(n.entry_count);
            std::vector<std::vector<std::pair<U, Real>>> columns(n.entry_count);
            for (U c = 0; c < h.cells.size(); ++c) {
                const auto& part = *ops.parts.at(c);
                if (!part.first_rays) {
                    throw std::logic_error("Missing first-ray export");
                }
                for (size_t j = 0; j < n.in_global[c].size(); j++) {
                    exits[n.in_global[c][j]].first = part.first_rays->at(j);
                }
                for (const auto& b : part.blocks) {
                    if (b.arrival != Arrival::KEPT) {
                        continue;
                    }
                    auto t = triplets_of(b);
                    for (size_t j = 0; j < t.vals.size(); j++) {
                        columns[n.in_global[c][t.cols[j]]].push_back({n.out_global[c][t.rows[j]], t.vals[j].x});
                    }
                }
            }
            std::vector<U> start(n.entry_count);
            U count = 0;
            for (int g = 0; g < n.entry_count; g++) {
                auto& x = exits[g];
                x.begin = fallback.size();
                for (auto [target, value] : columns[g]) {
                    x.direct += value;
                    fallback.push_back({target, std::bit_cast<U>(value)});
                }
                x.end = fallback.size();
                start[g] = count;
                if (x.direct > 0 || std::max({x.first.x, x.first.y, x.first.z}) > 0) {
                    count += 2;
                }
            }
            rays.resize(count);
            for_all(h.cells.size(), 1, [&](size_t c) {
                const auto& cell = h.bindings[c];
                const auto& e = scene.cell_entries[c];
                int k = cell.geometry->K;
                for (size_t j = 0; j < e.pieces.size(); ++j) {
                    const auto& p = e.pieces[j];
                    const auto& face = cell.geometry->faces[p.face];
                    Fan fan(p, face);
                    for (int b = 0; b < k * k; b++) {
                        U g = n.in_global[c][e.in_group[j].first + b];
                        if (start[g] == (g + 1 < start.size() ? start[g + 1] : count)) {
                            continue;
                        }
                        auto key = mix64(mix64((5ULL << 60) ^ stream) ^ g);
                        for (int i = 0; i < 2; i++) {
                            auto uniform = [&](U purpose) { return keyed_uniform(key, i, 0, purpose); };
                            Vec2 st = fan.sample(i, uniform(11), uniform(12));
                            Vec2 sq{(b % k + uniform(13)) / k, (b / k + uniform(14)) / k};
                            auto d = face_square_direction(face.frame(), sq, false);
                            Real w = fan.equal ? fan.triangles[i].area / fan.total : Real(.5);
                            rays[start[g] + i] = {
                                cell.origin + face.point(st), g, d, U(c), {w, w, w}, 1, mix64(key ^ i), w, 0};
                        }
                    }
                }
            });
        }
    };

    // Use the existing keyed emitter declarations, including the ray-only
    // part of a mixed source. No CPU ray intersection participates in the walk.
    struct Lamps {
        std::vector<Quad> source, laid, sky;
        std::vector<SourceCarrier> carriers;
        Lamps(const Carrier& carrier, const AssembledScene& scene) {
            const auto& n = scene.numbering;
            source.resize(n.unknown_count);
            laid.resize(n.unknown_count);
            carriers = source_carriers(carrier, SOURCES_AS_DECLARED);
            for (int c = 0; c < carrier.count(); c++) {
                const auto& cell = carrier.cell(c);
                if (!carries_field(carriers[c])) {
                    continue;
                }
                for (const auto& v : cell.source.field) {
                    for (size_t i = 0; i < v.values.size(); i++) {
                        bool in = v.set.kind == SetKind::IN;
                        int g = in                           ? n.in_global[c].at(i)
                                : v.set.kind == SetKind::OUT ? n.out_global[c].at(i)
                                                             : n.private_first[c].at(v.set.index) + i;
                        auto& a = (in ? laid : source).at(g);
                        for (int j = 0; j < 3; j++) {
                            a[j] += v.values[i][j];
                            source[g][3] += v.values[i][j] / 3;
                        }
                    }
                }
                if (!cell.source.sky) {
                    continue;
                }
                sky.resize(n.entry_count);
                const auto& f = scene.faces;
                std::map<std::array<int, 3>, Colour> cache;
                for (size_t j = 0; j < f.pieces.size(); j++) {
                    const auto& p = f.pieces[j];
                    if (f.parts[p.part].shared) {
                        continue;
                    }
                    int k = f.K_of(p.cell);
                    for (int b = 0; b < k * k; b++) {
                        int in = f.entry(j, SIDE_IN, reversed_square(b, k));
                        U out = f.entry(j, SIDE_OUT, b);
                        auto [it, fresh] = cache.try_emplace({p.cell, p.face, b}, Colour{});
                        if (fresh) {
                            auto frame = f.regions[p.cell].frame(p.face);
                            constexpr int SIDE = 32;
                            for (int y = 0; y < SIDE; y++) {
                                for (int x = 0; x < SIDE; x++) {
                                    Vec2 uv{(b % k + (x + Real(.5)) / SIDE) / k, (b / k + (y + Real(.5)) / SIDE) / k};
                                    it->second = it->second + cell.source.sky(face_square_direction(frame, uv, true));
                                }
                            }
                            it->second = (Real(1) / Real(SIDE * SIDE)) * it->second;
                        }
                        for (int a = 0; a < 3; a++) {
                            sky[in][a] += f.measure(in) * it->second[a];
                        }
                        sky[in][3] = std::bit_cast<Real>(out);
                    }
                }
            }
        }
        std::vector<Ray> lines(const Carrier& carrier, long count, uint64_t stream) const {
            std::vector<Ray> rays;
            for (auto& plan : lamp_detail::plan_sources(carrier, count, 16, &carriers, nullptr, nullptr)) {
                const auto& cell = carrier.cell(plan.cell);
                const auto& pose = cell.placement;
                for (long k = 0; k < plan.of; k++) {
                    auto r = lamp_detail::source_line(cell, plan, k, 16, stream);
                    auto x = r.start == Line::Start::ENTER ? cell.geometry.faces[r.face].point(r.st) : r.origin;
                    rays.push_back({pose.to_world(x), UINT32_MAX, pose.to_world_direction(r.direction), UINT32_MAX,
                                    r.weight, 0, mix64(mix64(stream ^ plan.cell) ^ k),
                                    std::max({r.weight.x, r.weight.y, r.weight.z}), 0});
                }
            }
            return rays;
        }
    };
}  // namespace bolt::vk::cold
