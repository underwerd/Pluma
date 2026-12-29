#include "operator_full_layout.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/for_all.hpp"
#include <algorithm>
#include <numeric>
#include <span>
#include <unordered_set>

namespace bolt::vk::full {
    std::shared_ptr<bolt::detail::Operator> Layout::bind(const CellEntries& e, const CellGeometry& g, Vec3 origin,
                                                         const std::vector<Piece>& pieces,
                                                         const bolt::detail::PatchSet& set) {
        if (!entries || g.K > 4 || set.sigma() != 0) {
            throw std::invalid_argument("Unsupported formula batch");
        }
        size_t cell = 0;
        while (cell < bindings.size() && &entries[cell] != &e) {
            ++cell;
        }
        if (cell == bindings.size()) {
            throw std::logic_error("Formula batch is bound to a different assembly");
        }
        bindings[cell] = {&g, origin, &pieces, &set};
        auto op = std::make_shared<bolt::detail::Operator>();
        op->part.sets.push_back({"patches", set.leaving_count(), 1});
        SourceVector source;
        source.set = {SetKind::PRIVATE, 0};
        source.arrival_class = 0;
        source.values.resize(set.leaving_count());
        bool whole = true, lit = false;
        for (int p = 0; p < set.count(); p++) {
            const auto& a = set.patch(p);
            bool light = a.emitted.x > 0 || a.emitted.y > 0 || a.emitted.z > 0;
            whole = whole && (a.uniform || !light) && !a.branch;
            if (a.uniform && light) {
                lit = true;
                source.values[set.leaving_first(p)] = (PI * a.measure) * a.emitted;
            }
        }
        if (whole && lit) {
            op->source.push_back(std::move(source));
        }
        return op;
    }

    namespace {
        template <class T> U size32(const std::vector<T>& v) {
            if (v.size() > INT32_MAX) {
                throw std::overflow_error("Operator input exceeds signed indexing");
            }
            return static_cast<U>(v.size());
        }
        // Oriented edge tests for convex fragments, including faces of either hand.
        void clip_planes(std::vector<Quad>& planes, const std::vector<Vec3>& poly, Vec3 normal, Vec3 centre) {
            for (size_t j = 0; j < poly.size(); j++) {
                Vec3 a = poly[j], v = cross(normal, poly[(j + 1) % poly.size()] - a);
                if (!(dot(v, v) > 0)) {
                    continue;
                }
                v = normalize(v);
                if (dot(v, centre - a) < 0) {
                    v = -1 * v;
                }
                planes.push_back({v.x, v.y, v.z, -dot(a, v)});
            }
        }
    }  // namespace

    void Layout::pack(const Scene& scene, const GpuScene& gpu, const AssembledScene& assembly) {
        std::vector<U> tri(scene.triangles.size(), UINT32_MAX);
        for (U j = 0; j < gpu.host_tri_meta.size(); j++) {
            tri.at(gpu.host_tri_meta[j].orig_tri_idx) = j;
        }
        directions.resize(80);
        for (int k = 1; k <= 4; k++) {
            for (int i = 0; i < k * k; i++) {
                Vec2 s = square_to_disc({(i % k + Real(.4142135623730951)) / k, (i / k + Real(.6180339887498949)) / k});
                directions[k * 16 + i] = {s.x, s.y, std::sqrt(std::max(Real(0), 1 - s.x * s.x - s.y * s.y)), 0};
            }
        }
        const auto& num = assembly.numbering;
        size_t surfaces = 0, sides = 0, parts = 0, states = 0, windows = 0;
        if (bindings.size() < scene.regions.size()) {
            throw std::logic_error("Expected one binding per region");
        }
        for (U c = 0; c < scene.regions.size(); ++c) {
            const auto& binding = bindings[c];
            if (!binding.patches) {
                throw std::logic_error("Missing formula cell in batch");
            }
            surfaces += binding.pieces->size();
            sides += binding.patches->count();
            parts += binding.patches->fragments().size();
            states += entries[c].in_count() + binding.patches->leaving_count();
            windows += entries[c].pieces.size();
        }
        pieces.reserve(surfaces);
        patches.reserve(sides);
        fragments.reserve(parts);
        nodes.reserve(states);
        points.reserve(5 * sides + 10 * windows);
        jobs.reserve(8 * states);
        for (U c = 0; c < scene.regions.size(); ++c) {
            const auto& binding = bindings[c];
            const auto& g = *binding.geometry;
            const auto& set = *binding.patches;
            const auto& owned = *binding.pieces;
            const auto& e = entries[c];
            U k = g.K, first = size32(nodes), base = first + e.in_count(), patch_base = size32(patches);
            U face_base = size32(faces), piece_base = size32(pieces), head_base = size32(heads);
            U lo = UINT32_MAX, hi = 0;
            std::unordered_set<int> transparent;
            for (const auto& p : owned) {
                if (tri.at(p.triangle) == UINT32_MAX) {
                    throw std::logic_error("Missing scene triangle");
                }
                if (p.face < 0) {
                    lo = std::min(lo, tri[p.triangle]);
                    hi = std::max(hi, tri[p.triangle] + 1);
                }
                if (scene.materials[p.material].transmission > 0) {
                    transparent.insert(p.mesh);
                }
            }
            if (!hi) {
                lo = 0;
            }
            heads.resize(head_base + (hi - lo), -1);
            const auto& fr = set.fragments();
            std::vector<U> offset(owned.size() + 1);
            for (const auto& a : fr) {
                ++offset[a.piece];
            }
            std::partial_sum(offset.begin(), offset.end(), offset.begin());
            std::vector<int> index(fr.size()), ids(fr.size());
            for (size_t i = fr.size(); i > 0; --i) {
                ids[--offset[fr[i - 1].piece]] = i - 1;
            }
            auto by_piece = [&](U j) {
                return std::span<const int>(ids).subspan(offset[j], offset[j + 1] - offset[j]);
            };
            for (U j = 0; j < owned.size(); j++) {
                const auto& p = owned[j];
                U t = tri[p.triangle];
                int next = -1;
                if (p.face < 0) {
                    int& head = heads[head_base + t - lo];
                    next = head;
                    head = size32(pieces);
                }
                U start = size32(fragments);
                for (int f : by_piece(j)) {
                    const auto& a = fr[f];
                    index[f] = size32(fragments);
                    U clip = size32(planes);
                    if (by_piece(j).size() > 1) {
                        clip_planes(planes, a.poly, p.frame.m, a.centroid);
                    }
                    auto patch = [&](int id) { return id < 0 ? -1 : int(patch_base) + id; };
                    fragments.push_back({piece_base + j,
                                         clip,
                                         size32(planes),
                                         U(p.two_sided),
                                         patch(a.patch[0]),
                                         patch(a.patch[1]),
                                         {}});
                }
                pieces.push_back({p.p[0], t, p.p[1] - p.p[0], next, p.p[2] - p.p[0],
                                  transparent.contains(p.mesh) ? -1 : p.mesh, p.frame.t1, p.plane, p.frame.t2, start,
                                  p.frame.m, size32(fragments)});
            }
            std::vector<std::vector<PolygonRange>> groups;
            for (const auto& f : g.faces) {
                Vec2 a, b;
                bounds(f.polygon, a, b);
                U nu = f.grid.nu, nv = f.grid.nv;
                faces.push_back({f.origin,
                                 size32(polygons),
                                 f.eu,
                                 nu,
                                 f.ev,
                                 nv,
                                 f.normal(),
                                 numerics().entry_settle / std::max(nu, nv),
                                 a,
                                 {1 / (b.x - a.x), 1 / (b.y - a.y)}});
                polygons.resize(polygons.size() + nu * nv);
            }
            U grid_base = faces.at(face_base).grid;
            groups.resize(size32(polygons) - grid_base);
            Real measure = 0;
            auto add = [&](Node n) {
                U id = size32(nodes);
                nodes.push_back(n);
                measure += n.measure;
                for (U j = 0; j < n.bins * std::max(n.count, n.fine_count); j++) {
                    jobs.push_back({id, j});
                }
            };
            // A face fragment already carries its clipped polygon and entry-piece id. Split
            // the uncovered area in parallel and preserve those ids through triangulation.
            struct Partition {
                ConvexSet open;
                std::vector<int> covered;
            };
            std::vector<Partition> cuts(e.pieces.size());
            std::vector<U> split;
            for (U f = 0; f < fr.size(); ++f) {
                int j = fr[f].entry_piece;
                if (j >= 0) {
                    if (cuts[j].covered.empty()) {
                        split.push_back(j);
                    }
                    cuts[j].covered.push_back(f);
                }
            }
            if (!split.empty()) {
                for_all(split.size(), 1, [&](size_t i) {
                    U j = split[i];
                    auto& cut = cuts[j];
                    ConvexSet holes;
                    for (int f : cut.covered) {
                        holes.push_back(fr[f].st);
                    }
                    for (const auto& p : e.pieces[j].polygons) {
                        for (auto& q : minus_polygons(p, holes)) {
                            cut.open.push_back(std::move(q));
                        }
                    }
                });
            }
            for (U j = 0; j < e.pieces.size(); j++) {
                const auto& piece = e.pieces[j];
                const auto& face = g.faces[piece.face];
                const auto& grid = faces[face_base + piece.face];
                const auto& cut = cuts[j];
                const auto& open = cut.covered.empty() ? piece.polygons : cut.open;
                size_t count = open.size() + cut.covered.size();
                auto polygon = [&](size_t part) -> const Polygon& {
                    return part < open.size() ? open[part] : fr[cut.covered[part - open.size()]].st;
                };
                auto fragment = [&](size_t part) {
                    return part < open.size() ? -1 : index[cut.covered[part - open.size()]];
                };
                Real total = 0;
                for (size_t part = 0; part < count; ++part) {
                    const auto& p = polygon(part);
                    total += area(p);
                    Vec2 centre{};
                    std::vector<Vec3> poly;
                    for (Vec2 v : p) {
                        centre = centre + v;
                        poly.push_back({v.x, v.y, 0});
                    }
                    centre = (Real(1) / p.size()) * centre;
                    int id = fragment(part);
                    U clip = size32(planes);
                    clip_planes(planes, poly, {0, 0, 1}, {centre.x, centre.y, 0});
                    groups[grid.grid - grid_base + piece.iu + piece.iv * grid.nu].push_back(
                        {clip, size32(planes), int(first) + e.in_group[j].first, id});
                }
                U pos[3] = {};
                for (int level = 0; level <= 1; level++) {
                    pos[level] = size32(points);
                    for (size_t part = 0; part < count; part++) {
                        const auto& p = polygon(part);
                        for (size_t h = 1; h + 1 < p.size(); h++) {
                            Real area2 = Real(.5) * std::abs(cross(p[h] - p[0], p[h + 1] - p[0]));
                            if (area2 <= 0) {
                                continue;
                            }
                            int side = level && std::round(4 * area2 / total) > 1 ? 2 : 1;
                            for (int y = 0; y < side; y++) {
                                for (int x = 0; x < side; x++) {
                                    Vec2 st = bolt::detail::triangle_map(p[0], p[h], p[h + 1],
                                                                         (x + Real(.6180339887498949)) / side,
                                                                         (y + Real(.4142135623730951)) / side);
                                    points.push_back({face.point(st),
                                                      area2 * face.scale() / (side * side),
                                                      fragment(part),
                                                      face_base + piece.face,
                                                      {}});
                                }
                            }
                        }
                    }
                }
                pos[2] = size32(points);
                for (U b = 0; b < k * k; b++) {
                    U in = e.in_group[j].first + b, out = e.out_group[j].first + reversed_square(b, k);
                    if (first + in != nodes.size()) {
                        throw std::logic_error("Non-contiguous entry groups");
                    }
                    add({c, U(num.in_global[c][in]), U(num.out_global[c][out]), -1, pos[0], pos[1] - pos[0], pos[1],
                         pos[2] - pos[1], e.in_measure[in], b, 1, 0});
                }
            }
            for (U j = 0; j < groups.size(); j++) {
                auto& group = groups[j];
                U start = size32(polygons);
                polygons.insert(polygons.end(), group.begin(), group.end());
                polygons[grid_base + j] = {start, size32(polygons), -1, -1};
            }
            for (int p = 0; p < set.count(); p++) {
                const auto& a = set.patch(p);
                int bins = a.uniform ? 1 : k * k;
                patches.push_back({a.frame.t1, int(size32(nodes)), a.frame.t2, int(a.uniform), a.frame.m, a.side});
                U pos[3] = {};
                auto valid = [&](int f) { return (a.face >= 0) == (fr[f].entry_piece >= 0) && fr[f].area > 0; };
                Real area_sum = 0;
                for (int f : a.fragments) {
                    if (valid(f)) {
                        area_sum += fr[f].area;
                    }
                }
                for (int level = 0; level <= 1; level++) {
                    pos[level] = size32(points);
                    if ((a.face >= 0 && a.side > 0) || area_sum <= 0) {
                        continue;
                    }
                    int count = level ? 4 : 1;
                    for (int h = 0; h < count; h++) {
                        Real target = (h + Real(.5)) / count * area_sum, before = 0;
                        for (int f : a.fragments) {
                            if (!valid(f)) {
                                continue;
                            }
                            before += fr[f].area;
                            if (before >= target) {
                                points.push_back({fr[f].centroid, 0, index[f], 0, {}});
                                break;
                            }
                        }
                    }
                }
                pos[2] = size32(points);
                for (int b = 0; b < bins; b++) {
                    int l = set.leaving_first(p) + b;
                    U col = num.private_first[c][0] + l;
                    add({c, col, col, int(patch_base) + p, pos[0], pos[1] - pos[0], pos[1], pos[2] - pos[1],
                         set.state_measure(l), U(b), a.uniform ? k * k : 1, bin_count});
                    bin_count += a.uniform ? 1 : 64;
                }
            }
            cells.push_back({binding.origin, formula_constants::SELF_HIT * g.reach(), first, base, size32(nodes), k,
                             face_base, size32(faces), head_base, piece_base, measure, hi - lo, lo, 0});
        }
    }
}  // namespace bolt::vk::full
