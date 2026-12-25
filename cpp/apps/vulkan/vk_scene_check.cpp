// Certification binary for GpuScene + Scene-TLAS + Region-TLAS rayQuery parity against a CPU BVH reference.
// Usage: vk_scene_check [--device N] [scene] [W] [H]
//   Without [scene], runs enclosure, blog_spheres and workshop in sequence. Exits 0 only if all pass.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/unified/lent_triangles.hpp"
#include "bolt/unified/unified_cell.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace {

    using bolt::Ability;
    using bolt::AssembledScene;
    using bolt::Carrier;
    using bolt::FaceGeometry;
    using bolt::LentTriangle;
    using bolt::LentTriangles;
    using bolt::Ownership;
    using bolt::Piece;
    using bolt::Real;
    using bolt::Region;
    using bolt::RegionFace;
    using bolt::RegionPlane;
    using bolt::Scene;
    using bolt::Triangle;
    using bolt::UnifiedCell;
    using bolt::Vec3;
    using namespace bolt::vk;

    struct alignas(16) RayCheckHit {
        int32_t scene_ids[4];
        float scene_geo[4];
        int32_t region_ids[4];
        float region_geo[4];
        int32_t scene_cand_ids[4];
        float scene_cand_geo[4];
        int32_t cand_stats[4];
        int32_t cand_pad[4];
    };
    static_assert(sizeof(RayCheckHit) == 128, "RayCheckHit must be 128 bytes");

    bool finite4(const float* v) {
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(v[k])) {
                return false;
            }
        }
        return true;
    }

    struct CpuTri {
        double a[3], e1[3], e2[3];
        double lo[3], hi[3];
        int orig = -1;       // scene: original triangle index; region: local BLAS prim index
        int cell = -1;
        int face = -1;
        int face_idx = -1;   // region: index into host_region_faces
    };

    void make_tri_bounds(CpuTri& t) {
        const double p0[3] = {t.a[0], t.a[1], t.a[2]};
        const double p1[3] = {t.a[0] + t.e1[0], t.a[1] + t.e1[1], t.a[2] + t.e1[2]};
        const double p2[3] = {t.a[0] + t.e2[0], t.a[1] + t.e2[1], t.a[2] + t.e2[2]};
        for (int k = 0; k < 3; ++k) {
            t.lo[k] = std::min(p0[k], std::min(p1[k], p2[k]));
            t.hi[k] = std::max(p0[k], std::max(p1[k], p2[k]));
        }
    }

    struct BvhNode {
        double lo[3], hi[3];
        int left = -1, right = -1;
        int begin = 0, count = 0;
    };

    class CpuBvh {
    public:
        explicit CpuBvh(std::vector<CpuTri> tris) : tris_(std::move(tris)) {
            nodes_.reserve(tris_.empty() ? 1 : 2 * tris_.size());
            if (!tris_.empty()) {
                build(0, static_cast<int>(tris_.size()));
            }
        }

        struct Hit {
            bool hit = false;
            double t = 0.0;
            int tri = -1;  // index into ordered tris_
        };

        Hit intersect(const double o[3], const double d[3], double tmin, double tmax) const {
            Hit out;
            if (nodes_.empty()) {
                out.t = tmax;
                return out;
            }
            double best_t = tmax;
            int stack[128];
            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                const int ni = stack[--sp];
                const BvhNode& n = nodes_[static_cast<size_t>(ni)];
                double t0 = tmin, t1 = best_t;
                bool ok = true;
                for (int a = 0; a < 3; ++a) {
                    if (std::fabs(d[a]) < 1.0e-30) {
                        if (o[a] < n.lo[a] || o[a] > n.hi[a]) {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    double ta = (n.lo[a] - o[a]) / d[a];
                    double tb = (n.hi[a] - o[a]) / d[a];
                    if (ta > tb) {
                        std::swap(ta, tb);
                    }
                    t0 = std::max(t0, ta);
                    t1 = std::min(t1, tb);
                    if (t0 > t1) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    continue;
                }
                if (n.left < 0) {
                    for (int i = n.begin; i < n.begin + n.count; ++i) {
                        const CpuTri& t = tris_[static_cast<size_t>(i)];
                        double h0 = d[1] * t.e2[2] - d[2] * t.e2[1];
                        double h1 = d[2] * t.e2[0] - d[0] * t.e2[2];
                        double h2 = d[0] * t.e2[1] - d[1] * t.e2[0];
                        const double det = t.e1[0] * h0 + t.e1[1] * h1 + t.e1[2] * h2;
                        if (std::fabs(det) < 1.0e-14) {
                            continue;
                        }
                        const double inv = 1.0 / det;
                        const double s0 = o[0] - t.a[0], s1 = o[1] - t.a[1], s2 = o[2] - t.a[2];
                        const double u = (s0 * h0 + s1 * h1 + s2 * h2) * inv;
                        if (u < 0.0 || u > 1.0) {
                            continue;
                        }
                        const double q0 = s1 * t.e1[2] - s2 * t.e1[1];
                        const double q1 = s2 * t.e1[0] - s0 * t.e1[2];
                        const double q2 = s0 * t.e1[1] - s1 * t.e1[0];
                        const double v = (d[0] * q0 + d[1] * q1 + d[2] * q2) * inv;
                        if (v < 0.0 || u + v > 1.0) {
                            continue;
                        }
                        const double th = (t.e2[0] * q0 + t.e2[1] * q1 + t.e2[2] * q2) * inv;
                        if (th >= tmin && th <= best_t && th <= tmax) {
                            best_t = th;
                            out.hit = true;
                            out.t = th;
                            out.tri = i;
                        }
                    }
                } else {
                    stack[sp++] = n.right;
                    stack[sp++] = n.left;
                    if (sp >= 126) {
                        throw std::runtime_error("CpuBvh stack overflow");
                    }
                }
            }
            return out;
        }

        const CpuTri& tri_at(int i) const { return tris_[static_cast<size_t>(i)]; }

    private:
        int build(int begin, int end) {
            const int node_idx = static_cast<int>(nodes_.size());
            nodes_.push_back(BvhNode{});
            double lo[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::infinity()};
            double hi[3] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity()};
            double clo[3] = {lo[0], lo[1], lo[2]}, chi[3] = {hi[0], hi[1], hi[2]};
            for (int i = begin; i < end; ++i) {
                const CpuTri& t = tris_[static_cast<size_t>(i)];
                for (int a = 0; a < 3; ++a) {
                    lo[a] = std::min(lo[a], t.lo[a]);
                    hi[a] = std::max(hi[a], t.hi[a]);
                    const double c = 0.5 * (t.lo[a] + t.hi[a]);
                    clo[a] = std::min(clo[a], c);
                    chi[a] = std::max(chi[a], c);
                }
            }
            for (int a = 0; a < 3; ++a) {
                nodes_[static_cast<size_t>(node_idx)].lo[a] = lo[a];
                nodes_[static_cast<size_t>(node_idx)].hi[a] = hi[a];
            }
            const int count = end - begin;
            if (count <= 4) {
                nodes_[static_cast<size_t>(node_idx)].begin = begin;
                nodes_[static_cast<size_t>(node_idx)].count = count;
                return node_idx;
            }
            int axis = 0;
            if (chi[1] - clo[1] > chi[axis] - clo[axis]) {
                axis = 1;
            }
            if (chi[2] - clo[2] > chi[axis] - clo[axis]) {
                axis = 2;
            }
            const int mid = begin + count / 2;
            std::nth_element(tris_.begin() + begin, tris_.begin() + mid, tris_.begin() + end,
                             [axis](const CpuTri& x, const CpuTri& y) {
                                 return (x.lo[axis] + x.hi[axis]) < (y.lo[axis] + y.hi[axis]);
                             });
            const int l = build(begin, mid);
            const int r = build(mid, end);
            nodes_[static_cast<size_t>(node_idx)].left = l;
            nodes_[static_cast<size_t>(node_idx)].right = r;
            return node_idx;
        }

        std::vector<CpuTri> tris_;
        std::vector<BvhNode> nodes_;
    };

    void ray_for_pixel(const GpuCamera& cam, uint32_t i, uint32_t j, double o[3], double d[3]) {
        for (int k = 0; k < 3; ++k) {
            o[k] = static_cast<double>(cam.eye[k]);
        }
        const float u = (2.0f * (static_cast<float>(i) + 0.5f) / static_cast<float>(cam.width) - 1.0f) *
                        cam.tan_half_x;
        const float v = -(2.0f * (static_cast<float>(j) + 0.5f) / static_cast<float>(cam.height) - 1.0f) *
                        cam.tan_half_y;
        float dir[3];
        for (int k = 0; k < 3; ++k) {
            dir[k] = cam.forward[k] + u * cam.right[k] + v * cam.up[k];
        }
        const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        for (int k = 0; k < 3; ++k) {
            d[k] = static_cast<double>(dir[k] / len);
        }
    }

    struct Stats {
        uint64_t rays = 0;
        uint64_t scene_hits = 0, cpu_scene_hits = 0;
        uint64_t scene_geom_match = 0, scene_tri_match = 0;
        uint64_t region_hits = 0, cpu_region_hits = 0;
        uint64_t region_geom_match = 0, region_cf_match = 0, region_face_idx_match = 0;
        double scene_max_abs_t_err = 0.0, scene_max_rel_t_err = 0.0, scene_sum_t_err = 0.0;
        double region_max_abs_t_err = 0.0, region_max_rel_t_err = 0.0, region_sum_t_err = 0.0;
        uint64_t scene_both_hit = 0, region_both_hit = 0;
        uint64_t nan_count = 0;
        uint64_t struct_err = 0;
        uint64_t repeat_mismatch = 0;
        uint64_t cand_total = 0, cand_confirmed = 0, cand_rays = 0;
        uint64_t none_unconfirmed_commit = 0, cand_hit_without_confirm = 0;
        uint64_t cand_vs_opaque_geom_match = 0, cand_vs_opaque_tri_match = 0, cand_cpu_geom_match = 0;
    };

    Stats compare_all(const GpuScene& gpu, const CpuBvh& scene_bvh,
                      const CpuBvh& region_bvh, const std::vector<RayCheckHit>& first,
                      const std::vector<RayCheckHit>& second, const GpuCamera& gcam, double tmin, double tmax) {
        Stats s;
        const uint32_t W = gcam.width, H = gcam.height;
        s.rays = static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
        const uint32_t cell_count = gpu.info.cell_count;

        auto scene_ids_ok = [&](const int32_t* ids, float ht) -> bool {
            if (ids[0] < 0) {
                return ids[1] == -1 && ids[2] == -1 && ht == -1.0f;
            }
            const int cell = ids[0];
            const int gt = ids[1];
            if (!(cell >= 0 && static_cast<uint32_t>(cell) < cell_count && gt >= 0)) {
                return false;
            }
            if (gt < gpu.host_cell_tri_offset[static_cast<size_t>(cell)] ||
                gt >= gpu.host_cell_tri_offset[static_cast<size_t>(cell) + 1] ||
                static_cast<size_t>(gt) >= gpu.host_tri_meta.size()) {
                return false;
            }
            const GpuTriangleMeta& m = gpu.host_tri_meta[static_cast<size_t>(gt)];
            return m.orig_tri_idx == ids[2] && m.cell == cell;
        };

        for (uint32_t j = 0; j < H; ++j) {
            for (uint32_t i = 0; i < W; ++i) {
                const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
                const RayCheckHit& h = first[idx];
                const RayCheckHit& h2 = second[idx];

                double o[3], d[3];
                ray_for_pixel(gcam, i, j, o, d);
                const auto cs = scene_bvh.intersect(o, d, tmin, tmax);
                const auto cr = region_bvh.intersect(o, d, tmin, tmax);

                const bool g_scene_hit = h.scene_ids[0] >= 0;
                const bool g_region_hit = h.region_ids[0] >= 0;
                if (g_scene_hit) {
                    s.scene_hits++;
                }
                if (cs.hit) {
                    s.cpu_scene_hits++;
                }
                if (g_region_hit) {
                    s.region_hits++;
                }
                if (cr.hit) {
                    s.cpu_region_hits++;
                }

                for (int k = 0; k < 4; ++k) {
                    if (h.scene_geo[k] != h2.scene_geo[k] || h.scene_ids[k] != h2.scene_ids[k] ||
                        h.region_geo[k] != h2.region_geo[k] || h.region_ids[k] != h2.region_ids[k] ||
                        h.scene_cand_geo[k] != h2.scene_cand_geo[k] ||
                        h.scene_cand_ids[k] != h2.scene_cand_ids[k] ||
                        h.cand_stats[k] != h2.cand_stats[k] || h.cand_pad[k] != h2.cand_pad[k]) {
                        s.repeat_mismatch++;
                        break;
                    }
                }

                if (!finite4(h.scene_geo) || !finite4(h.region_geo) || !finite4(h.scene_cand_geo)) {
                    s.nan_count++;
                    continue;
                }

                if (!scene_ids_ok(h.scene_ids, h.scene_geo[3])) {
                    s.struct_err++;
                }
                if (!scene_ids_ok(h.scene_cand_ids, h.scene_cand_geo[3])) {
                    s.struct_err++;
                }
                if (h.cand_stats[0] < 0 || h.cand_stats[1] < 0 ||
                    (h.cand_stats[2] != 0 && h.cand_stats[2] != 1) || h.cand_stats[3] != 0 ||
                    h.cand_pad[0] != 0 || h.cand_pad[1] != 0 || h.cand_pad[2] != 0 || h.cand_pad[3] != 0) {
                    s.struct_err++;
                }

                if (h.cand_stats[0] > 0) {
                    s.cand_total += static_cast<uint64_t>(h.cand_stats[0]);
                    s.cand_rays++;
                }
                if (h.cand_stats[1] > 0) {
                    s.cand_confirmed += static_cast<uint64_t>(h.cand_stats[1]);
                }
                if (h.cand_stats[2] != 0) {
                    s.none_unconfirmed_commit++;
                }
                const bool g_scene_cand_hit = h.scene_cand_ids[0] >= 0;
                if (g_scene_cand_hit && h.cand_stats[1] <= 0) {
                    s.cand_hit_without_confirm++;
                }

                if (g_scene_cand_hit == g_scene_hit) {
                    if (!g_scene_hit) {
                        s.cand_vs_opaque_geom_match++;
                        s.cand_vs_opaque_tri_match++;
                    } else {
                        const double t_o = static_cast<double>(h.scene_geo[3]);
                        const double t_c = static_cast<double>(h.scene_cand_geo[3]);
                        const double dt = std::fabs(t_c - t_o);
                        if (dt <= 1.0e-3 * std::max<double>(1.0, std::fabs(t_o))) {
                            s.cand_vs_opaque_geom_match++;
                        }
                        if (h.scene_cand_ids[2] == h.scene_ids[2]) {
                            s.cand_vs_opaque_tri_match++;
                        }
                    }
                }

                if (g_scene_cand_hit == cs.hit) {
                    if (!g_scene_cand_hit) {
                        s.cand_cpu_geom_match++;
                    } else {
                        const double tg = static_cast<double>(h.scene_cand_geo[3]);
                        const double dt = std::fabs(tg - cs.t);
                        if (dt <= 1.0e-3 * std::max<double>(1.0, std::fabs(cs.t))) {
                            s.cand_cpu_geom_match++;
                        }
                    }
                }

                if (g_scene_hit == cs.hit) {
                    if (!g_scene_hit) {
                        s.scene_geom_match++;
                        s.scene_tri_match++;
                    } else {
                        const double tg = static_cast<double>(h.scene_geo[3]);
                        const double tc = cs.t;
                        const double dt = std::fabs(tg - tc);
                        s.scene_both_hit++;
                        s.scene_sum_t_err += dt;
                        s.scene_max_abs_t_err = std::max(s.scene_max_abs_t_err, dt);
                        s.scene_max_rel_t_err = std::max(s.scene_max_rel_t_err, dt / std::max<double>(1.0, std::fabs(tc)));
                        const double tol = 1.0e-3 * std::max<double>(1.0, std::fabs(tc));
                        if (dt <= tol) {
                            s.scene_geom_match++;
                        }
                        if (cs.tri >= 0 && scene_bvh.tri_at(cs.tri).orig == h.scene_ids[2]) {
                            s.scene_tri_match++;
                        }
                    }
                }

                if (!g_region_hit) {
                    if (h.region_ids[1] != -1 || h.region_ids[2] != -1 || h.region_geo[3] != -1.0f) {
                        s.struct_err++;
                    }
                } else {
                    const int face_idx = h.region_ids[2];
                    bool ok = (face_idx >= 0 && static_cast<size_t>(face_idx) < gpu.host_region_faces.size());
                    if (ok) {
                        const GpuRegionFace& rf = gpu.host_region_faces[static_cast<size_t>(face_idx)];
                        ok = (rf.cell == h.region_ids[0] && rf.face == h.region_ids[1] &&
                              h.region_ids[0] >= 0 && static_cast<uint32_t>(h.region_ids[0]) < cell_count);
                    }
                    if (!ok) {
                        s.struct_err++;
                    }
                }

                if (g_region_hit == cr.hit) {
                    if (!g_region_hit) {
                        s.region_geom_match++;
                        s.region_cf_match++;
                        s.region_face_idx_match++;
                    } else {
                        const double tg = static_cast<double>(h.region_geo[3]);
                        const double tc = cr.t;
                        const double dt = std::fabs(tg - tc);
                        s.region_both_hit++;
                        s.region_sum_t_err += dt;
                        s.region_max_abs_t_err = std::max(s.region_max_abs_t_err, dt);
                        s.region_max_rel_t_err = std::max(s.region_max_rel_t_err, dt / std::max<double>(1.0, std::fabs(tc)));
                        const double tol = 1.0e-3 * std::max<double>(1.0, std::fabs(tc));
                        if (dt <= tol) {
                            s.region_geom_match++;
                        }
                        const CpuTri& ct = region_bvh.tri_at(cr.tri);
                        if (ct.cell == h.region_ids[0] && ct.face == h.region_ids[1]) {
                            s.region_cf_match++;
                        }
                        if (ct.face_idx == h.region_ids[2]) {
                            s.region_face_idx_match++;
                        }
                    }
                }
            }
        }
        return s;
    }

    // Edge case: cell 0 has 0 triangles while cell 1 is non-empty and all regions have
    // <3 polygon vertices so region_instances would otherwise be empty. fallback_blas_addr
    // must scan past the null scene_blases[0] to a live BLAS device address.
    bool check_fallback_blas(const VkContext& ctx, const Scene& base_scene) {
        Scene tiny;
        tiny.name = "fallback_blas_edge_case";
        tiny.materials = base_scene.materials;
        if (tiny.materials.empty()) {
            tiny.materials.resize(1);
        }
        Triangle t{};
        t.p = {Vec3{-1.0, -1.0, 0.0}, Vec3{1.0, -1.0, 0.0}, Vec3{0.0, 2.0, 0.0}};
        t.material = 0;
        tiny.triangles.push_back(t);

        Region r0;
        r0.centre = {0.0, -5.0, 0.0};
        RegionPlane p0;
        p0.normal = {0.0, 0.0, 1.0};
        p0.point = {0.0, -5.0, 0.0};
        p0.u = {1.0, 0.0, 0.0};
        p0.own_v = true;
        p0.v = {0.0, 1.0, 0.0};
        r0.planes.push_back(p0);
        RegionFace rf0;
        rf0.origin = {-5.0, -5.0, 0.0};
        rf0.eu = {10.0, 0.0, 0.0};
        rf0.ev = {0.0, 2.0, 0.0};
        rf0.normal = {0.0, 0.0, 1.0};
        r0.rectangles.push_back(rf0);
        r0.polygons.push_back({Vec3{-5.0, -5.0, 0.0}, Vec3{5.0, -5.0, 0.0}});

        Region r1;
        r1.centre = {0.0, 0.0, 0.0};
        RegionPlane p1 = p0;
        p1.point = {0.0, 0.0, 0.0};
        r1.planes.push_back(p1);
        RegionFace rf1 = rf0;
        rf1.origin = {-5.0, 0.0, 0.0};
        r1.rectangles.push_back(rf1);
        r1.polygons.push_back({Vec3{-5.0, 0.0, 0.0}, Vec3{5.0, 0.0, 0.0}});
        tiny.regions = {r0, r1};

        GpuScene g = upload_scene(ctx, tiny);
        try {
            const bool layout_ok = g.scene_blases.size() == 2 &&
                                   g.scene_blases[0].handle == VK_NULL_HANDLE &&
                                   g.scene_blases[1].handle != VK_NULL_HANDLE &&
                                   g.host_tri_meta.size() == 1 && g.host_tri_meta[0].cell == 1 &&
                                   g.region_blases.size() == 2 &&
                                   g.region_blases[0].handle == VK_NULL_HANDLE &&
                                   g.region_blases[1].handle == VK_NULL_HANDLE &&
                                   g.scene_tlas.handle != VK_NULL_HANDLE &&
                                   g.region_tlas.handle != VK_NULL_HANDLE;
            VkAccelerationStructureInstanceKHR rinst{};
            VkAccelerationStructureInstanceKHR sinst{};
            ctx.download_buffer(g.region_instances, &rinst, sizeof(rinst), 0);
            ctx.download_buffer(g.scene_instances, &sinst, sizeof(sinst), 0);
            const bool ref_ok = g.scene_blases[1].address != 0 &&
                                rinst.mask == 0u &&
                                rinst.accelerationStructureReference == g.scene_blases[1].address &&
                                sinst.mask == 0xFFu &&
                                sinst.accelerationStructureReference == g.scene_blases[1].address;
            const bool ok = layout_ok && ref_ok;
            std::printf("  Fallback-BLAS edge check: cell0_null=%d cell1_valid=%d region_mask=%u region_ref_nonzero=%d "
                        "region_ref_is_blas1=%d pass=%d\n",
                        g.scene_blases[0].handle == VK_NULL_HANDLE ? 1 : 0,
                        g.scene_blases[1].handle != VK_NULL_HANDLE ? 1 : 0,
                        static_cast<unsigned>(rinst.mask),
                        rinst.accelerationStructureReference != 0 ? 1 : 0,
                        rinst.accelerationStructureReference == g.scene_blases[1].address ? 1 : 0, ok ? 1 : 0);
            destroy_scene(ctx, g);
            return ok;
        } catch (...) {
            destroy_scene(ctx, g);
            throw;
        }
    }

    bool check_grid_and_carrier(const VkContext& ctx, const Scene& scene, const GpuScene& base_gpu) {
        const size_t nreg = scene.regions.size();

        // Non-trivial (nu, nv) per (cell, face), with interface regions in reverse order so
        // lookup must go through face_cell_of + face_index rather than assuming slot == cell.
        AssembledScene assembled;
        assembled.face_cell_of.assign(nreg, -1);
        assembled.faces.regions.reserve(nreg);
        assembled.faces.face_start.reserve(nreg + 1);
        for (size_t slot = 0; slot < nreg; ++slot) {
            const size_t c = nreg - 1 - slot;
            assembled.face_cell_of[c] = static_cast<int>(slot);
            assembled.faces.regions.push_back(scene.regions[c]);
            assembled.faces.face_start.push_back(static_cast<int>(assembled.faces.face_nu.size()));
            for (int f = 0; f < scene.regions[c].face_count(); ++f) {
                const size_t uf = static_cast<size_t>(f);
                assembled.faces.face_nu.push_back(2 + static_cast<int>((c + uf) % 3));
                assembled.faces.face_nv.push_back(3 + static_cast<int>((2 * c + uf) % 4));
            }
        }
        assembled.faces.face_start.push_back(static_cast<int>(assembled.faces.face_nu.size()));

        // Carrier cells in scene.regions order lending own_scene pieces in each cell's local frame.
        const Ownership own = own_scene(scene);
        std::vector<UnifiedCell> ucells(nreg);
        std::vector<const UnifiedCell*> cptrs(nreg, nullptr);
        for (size_t c = 0; c < nreg; ++c) {
            const Region& r = scene.regions[c];
            UnifiedCell& u = ucells[c];
            u.placement.origin = r.centre;
            for (int f = 0; f < r.face_count(); ++f) {
                const RegionFace rf = r.face(f);
                FaceGeometry fg;
                fg.origin = rf.origin - r.centre;
                fg.eu = rf.eu;
                fg.ev = rf.ev;
                fg.hand = dot(cross(rf.eu, rf.ev), rf.normal) >= 0.0 ? 1 : -1;
                const Real eeu = dot(rf.eu, rf.eu);
                const Real eev = dot(rf.ev, rf.ev);
                for (const Vec3& w : r.polygon(f)) {
                    const Vec3 d = w - rf.origin;
                    fg.polygon.push_back({dot(d, rf.eu) / eeu, dot(d, rf.ev) / eev});
                }
                u.geometry.faces.push_back(std::move(fg));
            }
            u.geometry.K = 4;
            u.abilities.set(Ability::LENDS_TRIANGLES);
            u.abilities.triangles = LentTriangles(r.centre);
            std::uint64_t key = 0;
            for (const Piece& pc : own.cells[c]) {
                LentTriangle lt{};
                for (int k = 0; k < 3; ++k) {
                    lt.p[k] = pc.p[k] - r.centre;
                }
                lt.two_sided = pc.two_sided;
                lt.key = key++;
                u.abilities.triangles.push_back(lt);
            }
            cptrs[c] = &u;
        }
        const Carrier carrier(cptrs);

        GpuScene g = upload_scene(ctx, scene, &assembled, &carrier);
        try {
            bool default_grid_ok = true;
            for (const GpuRegionFace& rf : base_gpu.host_region_faces) {
                if (rf.nu != 1 || rf.nv != 1) {
                    default_grid_ok = false;
                    break;
                }
            }
            bool grid_ok = g.host_region_faces.size() == base_gpu.host_region_faces.size() &&
                           g.host_region_faces.size() == assembled.faces.face_nu.size();
            if (grid_ok) {
                for (const GpuRegionFace& rf : g.host_region_faces) {
                    if (rf.cell < 0 || static_cast<size_t>(rf.cell) >= nreg || rf.face < 0) {
                        grid_ok = false;
                        break;
                    }
                    const size_t uc = static_cast<size_t>(rf.cell);
                    const size_t uf = static_cast<size_t>(rf.face);
                    const int exp_nu = 2 + static_cast<int>((uc + uf) % 3);
                    const int exp_nv = 3 + static_cast<int>((2 * uc + uf) % 4);
                    if (rf.nu != exp_nu || rf.nv != exp_nv) {
                        grid_ok = false;
                        break;
                    }
                }
            }
            bool tri_same = g.host_tri_meta.size() == base_gpu.host_tri_meta.size() &&
                            g.host_cell_tri_offset == base_gpu.host_cell_tri_offset;
            if (tri_same) {
                for (size_t j = 0; j < g.host_tri_meta.size(); ++j) {
                    if (g.host_tri_meta[j].orig_tri_idx != base_gpu.host_tri_meta[j].orig_tri_idx ||
                        g.host_tri_meta[j].cell != base_gpu.host_tri_meta[j].cell) {
                        tri_same = false;
                        break;
                    }
                }
            }
            const bool as_ok = g.scene_tlas.handle != VK_NULL_HANDLE && g.region_tlas.handle != VK_NULL_HANDLE;
            const bool ok = default_grid_ok && grid_ok && tri_same && as_ok;
            std::printf("  Grid/carrier check: default_nu_nv_1=%d assembled_nu_nv_ok=%d tri_map_unchanged=%d "
                        "faces=%llu pass=%d\n",
                        default_grid_ok ? 1 : 0, grid_ok ? 1 : 0, tri_same ? 1 : 0,
                        static_cast<unsigned long long>(g.host_region_faces.size()), ok ? 1 : 0);
            destroy_scene(ctx, g);
            return ok;
        } catch (...) {
            destroy_scene(ctx, g);
            throw;
        }
    }

    bool run_one(const VkContext& ctx, const std::string& name, int W, int H) {
        Scene scene = bolt::load_scene(name, W, H);
        scene.camera.width = W;
        scene.camera.height = H;

        GpuScene gpu = upload_scene(ctx, scene);
        try {
            const uint32_t expected_cells = static_cast<uint32_t>(scene.regions.empty() ? 1 : scene.regions.size());
            if (gpu.host_cell_tri_offset.size() != static_cast<size_t>(expected_cells) + 1 ||
                gpu.host_cell_tri_offset.back() != static_cast<int32_t>(scene.triangles.size()) ||
                gpu.info.triangle_count != static_cast<uint32_t>(scene.triangles.size())) {
                throw std::runtime_error("GpuScene host_cell_tri_offset / triangle_count contract violated");
            }

            const bool fallback_ok = check_fallback_blas(ctx, scene);
            const bool meta_ok = check_grid_and_carrier(ctx, scene, gpu);

            // CPU reference triangles (double precision).
            std::vector<CpuTri> cpu_scene_tris;
            cpu_scene_tris.reserve(scene.triangles.size());
            for (size_t i = 0; i < scene.triangles.size(); ++i) {
                const Triangle& t = scene.triangles[i];
                CpuTri ct{};
                for (int k = 0; k < 3; ++k) {
                    ct.a[k] = static_cast<double>(t.p[0][k]);
                }
                for (int k = 0; k < 3; ++k) {
                    ct.e1[k] = static_cast<double>(t.p[1][k]) - ct.a[k];
                    ct.e2[k] = static_cast<double>(t.p[2][k]) - ct.a[k];
                }
                ct.orig = static_cast<int>(i);
                ct.cell = 0;
                ct.face = -1;
                ct.face_idx = -1;
                make_tri_bounds(ct);
                cpu_scene_tris.push_back(ct);
            }

            // Region fan triangles matching region_vertices ordering exactly.
            std::vector<CpuTri> cpu_region_tris;
            for (size_t c = 0; c < scene.regions.size(); ++c) {
                const Region& r = scene.regions[c];
                int local_prim = 0;
                for (int f = 0; f < r.face_count(); ++f) {
                    const std::vector<Vec3> poly = r.polygon(f);
                    int32_t face_idx = -1;
                    for (size_t k = 0; k < gpu.host_region_faces.size(); ++k) {
                        const GpuRegionFace& rf = gpu.host_region_faces[k];
                        if (rf.cell == static_cast<int32_t>(c) && rf.face == static_cast<int32_t>(f)) {
                            face_idx = static_cast<int32_t>(k);
                            break;
                        }
                    }
                    if (poly.size() < 3 || face_idx < 0) {
                        continue;
                    }
                    for (size_t k = 1; k + 1 < poly.size(); ++k) {
                        CpuTri ct{};
                        for (int a = 0; a < 3; ++a) {
                            ct.a[a] = static_cast<double>(poly[0][a]);
                            ct.e1[a] = static_cast<double>(poly[k][a]) - ct.a[a];
                            ct.e2[a] = static_cast<double>(poly[k + 1][a]) - ct.a[a];
                        }
                        ct.orig = local_prim++;
                        ct.cell = static_cast<int>(c);
                        ct.face = f;
                        ct.face_idx = face_idx;
                        make_tri_bounds(ct);
                        cpu_region_tris.push_back(ct);
                    }
                }
            }
            CpuBvh scene_bvh(std::move(cpu_scene_tris));
            CpuBvh region_bvh(std::move(cpu_region_tris));

            const GpuCamera gcam = make_gpu_camera(scene.camera, gpu.info.scene_radius);
            const double tmin = static_cast<double>(gcam.z_near);
            const double tmax = static_cast<double>(gcam.z_far);
            const uint64_t ray_count = static_cast<uint64_t>(gcam.width) * static_cast<uint64_t>(gcam.height);

            const VkDeviceSize out_size = static_cast<VkDeviceSize>(ray_count * sizeof(RayCheckHit));
            GpuBuffer out_buf = ctx.create_buffer(
                std::max<VkDeviceSize>(out_size, 64),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);

            std::vector<VkDescriptorSetLayoutBinding> bindings(8);
            for (uint32_t b = 0; b < 8; ++b) {
                bindings[b] = {b, b < 2 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                                        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                               1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            }
            ComputePipeline pipe = ctx.create_compute_pipeline(
                VkContext::shader_path("scene_ray_check.comp.spv"), bindings, sizeof(GpuCamera));

            VkAccelerationStructureKHR as_handles[2] = {gpu.scene_tlas.handle, gpu.region_tlas.handle};
            VkWriteDescriptorSetAccelerationStructureKHR as_w[2]{};
            for (int k = 0; k < 2; ++k) {
                as_w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                as_w[k].accelerationStructureCount = 1;
                as_w[k].pAccelerationStructures = &as_handles[k];
            }
            const GpuBuffer ssbo_bufs[6] = {gpu.cell_tri_offset, gpu.region_face_of_tri,
                                            gpu.cell_region_tri_offset, gpu.region_faces,
                                            gpu.tri_meta, out_buf};
            VkDescriptorBufferInfo binfo[6]{};
            VkWriteDescriptorSet writes[8]{};
            for (int k = 0; k < 2; ++k) {
                writes[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[k].dstSet = pipe.desc_set;
                writes[k].dstBinding = static_cast<uint32_t>(k);
                writes[k].descriptorCount = 1;
                writes[k].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                writes[k].pNext = &as_w[k];
            }
            for (int k = 0; k < 6; ++k) {
                binfo[k] = {ssbo_bufs[k].handle, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet& w = writes[k + 2];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe.desc_set;
                w.dstBinding = static_cast<uint32_t>(k + 2);
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &binfo[k];
            }
            vkUpdateDescriptorSets(ctx.device(), 8, writes, 0, nullptr);

            auto record_one = [&](VkCommandBuffer cmd, const GpuCamera& cam) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set,
                                        0, nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuCamera), &cam);
                vkCmdDispatch(cmd, (cam.width + 15u) / 16u, (cam.height + 15u) / 16u, 1u);
            };
            auto barrier = [](VkCommandBuffer cmd, VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = dst_access;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage, 0, 1, &mb, 0, nullptr,
                                     0, nullptr);
            };

            GpuCamera verify_cam = gcam;
            verify_cam.flags = 1u;  // run NoneEXT candidate verification passes in scene_ray_check.comp

            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                record_one(cmd, verify_cam);
                barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            });

            std::vector<RayCheckHit> first(ray_count);
            ctx.download_buffer(out_buf, first.data(), out_size, 0);

            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                record_one(cmd, verify_cam);
                barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            });
            std::vector<RayCheckHit> second(ray_count);
            ctx.download_buffer(out_buf, second.data(), out_size, 0);

            // Timed loop runs the 2-TLAS gl_RayFlagsOpaqueEXT auto-commit path (flags = 0).
            GpuCamera timed_cam = gcam;
            timed_cam.flags = 0u;
            constexpr int ITERS = 32;
            TimestampProfiler profiler = ctx.create_profiler(ITERS + 4);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                profiler.reset(cmd);
                for (int w = 0; w < 4; ++w) {
                    record_one(cmd, timed_cam);
                    barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                }
                for (int it = 0; it < ITERS; ++it) {
                    const uint32_t s = profiler.begin(cmd, "ray_check_dual_tlas");
                    record_one(cmd, timed_cam);
                    profiler.end(cmd, s);
                    if (it + 1 < ITERS) {
                        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                    }
                }
                barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            });
            const auto scopes = profiler.resolve();

            ctx.destroy_compute_pipeline(pipe);
            ctx.destroy_buffer(out_buf);

            double mean_ms = 0.0, min_ms = std::numeric_limits<double>::infinity();
            for (const auto& sc : scopes) {
                mean_ms += sc.milliseconds;
                min_ms = std::min(min_ms, sc.milliseconds);
            }
            mean_ms = scopes.empty() ? 0.0 : mean_ms / static_cast<double>(scopes.size());
            if (min_ms == std::numeric_limits<double>::infinity()) {
                min_ms = 0.0;
            }

            const Stats st = compare_all(gpu, scene_bvh, region_bvh, first, second, gcam, tmin, tmax);
            const double pct = 100.0 / static_cast<double>(st.rays);
            const double scene_hit_pct = pct * static_cast<double>(st.scene_hits);
            const double cpu_scene_hit_pct = pct * static_cast<double>(st.cpu_scene_hits);
            const double scene_match_pct = pct * static_cast<double>(st.scene_geom_match);
            const double scene_tri_pct = pct * static_cast<double>(st.scene_tri_match);
            const double region_hit_pct = pct * static_cast<double>(st.region_hits);
            const double cpu_region_hit_pct = pct * static_cast<double>(st.cpu_region_hits);
            const double region_match_pct = pct * static_cast<double>(st.region_geom_match);
            const double region_cf_pct = pct * static_cast<double>(st.region_cf_match);
            const double region_fi_pct = pct * static_cast<double>(st.region_face_idx_match);

            size_t scene_blas_n = 0, region_blas_n = 0;
            for (const auto& b : gpu.scene_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    ++scene_blas_n;
                }
            }
            for (const auto& b : gpu.region_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    ++region_blas_n;
                }
            }

            const double rays_per_s_mean = mean_ms > 0.0 ? static_cast<double>(2 * st.rays) / (mean_ms * 1.0e-3) / 1.0e6 : 0.0;
            const double rays_per_s_min = min_ms > 0.0 ? static_cast<double>(2 * st.rays) / (min_ms * 1.0e-3) / 1.0e6 : 0.0;

            const double cand_vs_opaque_geom_pct = pct * static_cast<double>(st.cand_vs_opaque_geom_match);
            const double cand_vs_opaque_tri_pct = pct * static_cast<double>(st.cand_vs_opaque_tri_match);
            const double cand_vs_cpu_geom_pct = pct * static_cast<double>(st.cand_cpu_geom_match);
            const bool cand_pass = st.cand_total > 0 && st.cand_rays > 0 && st.cand_confirmed > 0 &&
                                   st.none_unconfirmed_commit == 0 && st.cand_hit_without_confirm == 0 &&
                                   st.cand_vs_opaque_geom_match == st.rays;

            const bool pass = scene_match_pct >= 99.5 && region_match_pct >= 99.5 && st.nan_count == 0 &&
                              st.struct_err == 0 && st.repeat_mismatch == 0 && st.rays == static_cast<uint64_t>(W * H) &&
                              cand_pass && meta_ok && fallback_ok;

            std::printf("=== VK_SCENE_CHECK scene=\"%s\" %dx%d (%llu rays) device=\"%s\" ===\n", scene.name.c_str(), W,
                        H, static_cast<unsigned long long>(st.rays), ctx.features().device_name.c_str());
            std::printf("  counts: tris=%u cells=%u scene_blas=%zu region_blas=%zu region_faces=%u mats=%u texs=%u area_lights=%u pts=%u spots=%u dirs=%u\n",
                        gpu.info.triangle_count, gpu.info.cell_count, scene_blas_n, region_blas_n,
                        gpu.info.region_face_count, gpu.info.material_count, gpu.info.texture_count,
                        gpu.info.area_light_count, gpu.info.point_lamp_count, gpu.info.spot_lamp_count,
                        gpu.info.directional_lamp_count);
            std::printf("  VRAM footprint: %.3f MiB (%llu bytes)\n", static_cast<double>(gpu.total_vram_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(gpu.total_vram_bytes));
            std::printf("  timings: upload_ms=%.4f blas_build_ms=%.4f tlas_build_ms=%.4f\n", gpu.upload_ms,
                        gpu.blas_build_ms, gpu.tlas_build_ms);
            const double scene_mean_t_err = st.scene_both_hit > 0 ? st.scene_sum_t_err / static_cast<double>(st.scene_both_hit) : 0.0;
            const double region_mean_t_err = st.region_both_hit > 0 ? st.region_sum_t_err / static_cast<double>(st.region_both_hit) : 0.0;
            std::printf("  Scene-TLAS : hit_rate=%.3f%% (cpu=%.3f%%) match=%.5f%% tri_idx_match=%.5f%% max_t_err=%.3e mean_t_err=%.3e (rel %.3e) struct_err=%llu nan=%llu\n",
                        scene_hit_pct, cpu_scene_hit_pct, scene_match_pct, scene_tri_pct,
                        st.scene_max_abs_t_err, scene_mean_t_err, st.scene_max_rel_t_err,
                        static_cast<unsigned long long>(st.struct_err),
                        static_cast<unsigned long long>(st.nan_count));
            std::printf("  Region-TLAS: hit_rate=%.3f%% (cpu=%.3f%%) match=%.5f%% cell_face_match=%.5f%% face_idx_match=%.5f%% max_t_err=%.3e mean_t_err=%.3e (rel %.3e)\n",
                        region_hit_pct, cpu_region_hit_pct, region_match_pct, region_cf_pct, region_fi_pct,
                        st.region_max_abs_t_err, region_mean_t_err, st.region_max_rel_t_err);
            std::printf("  GPU rayQuery (2 TLAS/rays per pass): mean_ms=%.5f min_ms=%.5f Mrays/s(mean)=%.2f Mrays/s(min)=%.2f repeat_mismatch=%llu\n",
                        mean_ms, min_ms, rays_per_s_mean, rays_per_s_min,
                        static_cast<unsigned long long>(st.repeat_mismatch));
            std::printf("  Scene-Cand (NoneEXT): candidates=%llu (per_ray=%.3f, rays_with_cand=%llu) confirmed=%llu "
                        "cand_vs_opaque_geom=%.5f%% cand_vs_opaque_tri=%.5f%% cand_vs_cpu_geom=%.5f%% "
                        "unconfirmed_auto_commit=%llu hit_no_confirm=%llu\n",
                        static_cast<unsigned long long>(st.cand_total),
                        st.rays > 0 ? static_cast<double>(st.cand_total) / static_cast<double>(st.rays) : 0.0,
                        static_cast<unsigned long long>(st.cand_rays),
                        static_cast<unsigned long long>(st.cand_confirmed), cand_vs_opaque_geom_pct,
                        cand_vs_opaque_tri_pct, cand_vs_cpu_geom_pct,
                        static_cast<unsigned long long>(st.none_unconfirmed_commit),
                        static_cast<unsigned long long>(st.cand_hit_without_confirm));
            std::printf("VK_SCENE_CHECK_SUMMARY scene=%s W=%d H=%d vram_bytes=%llu upload_ms=%.4f blas_ms=%.4f tlas_ms=%.4f scene_hit_pct=%.4f scene_match_pct=%.5f region_hit_pct=%.4f region_match_pct=%.5f max_t_err=%.3e mean_t_err=%.3e rq_mean_ms=%.5f rq_min_ms=%.5f mrays_s_mean=%.2f mrays_s_min=%.2f pass=%d cand_total=%llu cand_vs_opaque_geom_pct=%.5f\n",
                        scene.name.c_str(), W, H, static_cast<unsigned long long>(gpu.total_vram_bytes),
                        gpu.upload_ms, gpu.blas_build_ms, gpu.tlas_build_ms, scene_hit_pct, scene_match_pct,
                        region_hit_pct, region_match_pct,
                        std::max(st.scene_max_abs_t_err, st.region_max_abs_t_err),
                        std::max(scene_mean_t_err, region_mean_t_err), mean_ms, min_ms,
                        rays_per_s_mean, rays_per_s_min, pass ? 1 : 0,
                        static_cast<unsigned long long>(st.cand_total), cand_vs_opaque_geom_pct);
            std::fflush(stdout);

            destroy_scene(ctx, gpu);
            return pass;
        } catch (...) {
            destroy_scene(ctx, gpu);
            throw;
        }
    }

}  // namespace

int main(int argc, char** argv) {
    bolt::vk::ContextConfig cfg;
    std::string scene_arg;
    int W = 320, H = 180;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.device_index = std::atoi(argv[++i]);
        } else if (std::strncmp(argv[i], "--device=", 9) == 0) {
            cfg.device_index = std::atoi(argv[i] + 9);
        } else {
            positional.emplace_back(argv[i]);
        }
    }
    size_t pos_idx = 0;
    if (!positional.empty() && !(positional[0][0] >= '0' && positional[0][0] <= '9')) {
        scene_arg = positional[pos_idx++];
    }
    if (positional.size() > pos_idx) {
        W = std::atoi(positional[pos_idx++].c_str());
    }
    if (positional.size() > pos_idx) {
        H = std::atoi(positional[pos_idx].c_str());
    }
    if (W <= 0 || H <= 0) {
        std::fprintf(stderr, "VK_SCENE_CHECK FAILED: invalid resolution %dx%d\n", W, H);
        return 2;
    }

    try {
        bolt::vk::VkContext ctx(cfg);
        const std::vector<std::string> scenes =
            scene_arg.empty() ? std::vector<std::string>{"enclosure", "blog_spheres", "workshop"}
                              : std::vector<std::string>{scene_arg};
        bool all_ok = true;
        for (const std::string& s : scenes) {
            if (!run_one(ctx, s, W, H)) {
                all_ok = false;
            }
        }
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_SCENE_CHECK FAILED: %s\n", e.what());
        return 4;
    }
}
