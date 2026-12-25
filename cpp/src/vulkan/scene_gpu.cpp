// GPU scene uploader + dual acceleration structures (Scene-TLAS over per-cell triangle BLASes,
// Region-TLAS over per-region convex bounding face BLASes). See scene_gpu.hpp and docs/vulkan_baseline.md.

#include "bolt/vulkan/scene_gpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/geometry/box_tree.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/texture.hpp"
#include "bolt/unified/lent_triangles.hpp"

namespace bolt::vk {

    namespace {

        constexpr VkBufferUsageFlags AS_INPUT_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        constexpr VkBufferUsageFlags SSBO_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        void set3(float* dst, Vec3 v) {
            dst[0] = static_cast<float>(v.x);
            dst[1] = static_cast<float>(v.y);
            dst[2] = static_cast<float>(v.z);
        }

        Vec3 safe_normalize(Vec3 v) {
            const Real l2 = dot(v, v);
            if (!(l2 > 0.0)) {
                return {0.0, 1.0, 0.0};
            }
            return (1.0 / std::sqrt(l2)) * v;
        }

        struct RegionHostGeom {
            Vec3 lo{}, hi{};
            std::vector<Region::Plane> planes;
            std::vector<std::vector<Vec3>> polys;
            Real tol = 0.0;
        };

        RegionHostGeom build_region_geom(const Region& r) {
            RegionHostGeom g;
            const int nf = r.face_count();
            g.planes.reserve(static_cast<size_t>(nf));
            g.polys.reserve(static_cast<size_t>(nf));
            Vec3 lo{std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::infinity(),
                    std::numeric_limits<Real>::infinity()};
            Vec3 hi{-std::numeric_limits<Real>::infinity(), -std::numeric_limits<Real>::infinity(),
                    -std::numeric_limits<Real>::infinity()};
            for (int f = 0; f < nf; ++f) {
                g.planes.push_back(r.plane(f));
                std::vector<Vec3> poly = r.polygon(f);
                for (const Vec3& p : poly) {
                    lo.x = std::min(lo.x, p.x);
                    lo.y = std::min(lo.y, p.y);
                    lo.z = std::min(lo.z, p.z);
                    hi.x = std::max(hi.x, p.x);
                    hi.y = std::max(hi.y, p.y);
                    hi.z = std::max(hi.z, p.z);
                }
                g.polys.push_back(std::move(poly));
            }
            if (nf == 0) {
                lo = r.centre;
                hi = r.centre;
            }
            g.lo = lo;
            g.hi = hi;
            const Real extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, Real(1.0)});
            g.tol = Real(1e-4) * extent;
            return g;
        }

        bool centroid_in_region(const RegionHostGeom& g, Vec3 c, Real tol, bool strict) {
            for (int a = 0; a < 3; ++a) {
                if (c[a] < g.lo[a] - tol || c[a] > g.hi[a] + tol) {
                    return false;
                }
            }
            for (const Region::Plane& pl : g.planes) {
                const Real d = dot(pl.normal, c - pl.point);
                if (strict ? (d >= -tol) : (d > tol)) {
                    return false;
                }
            }
            return true;
        }

        int assign_cell(const Scene& scene, const std::vector<RegionHostGeom>& rg, const Triangle& t) {
            const int nr = static_cast<int>(scene.regions.size());
            if (nr == 0) {
                return 0;
            }
            const Vec3 c = (1.0 / 3.0) * (t.p[0] + t.p[1] + t.p[2]);
            for (int r = 0; r < nr; ++r) {
                if (centroid_in_region(rg[r], c, rg[r].tol, true)) {
                    return r;
                }
            }
            int first_candidate = -1;
            int normal_candidate = -1;
            for (int r = 0; r < nr; ++r) {
                if (!centroid_in_region(rg[r], c, rg[r].tol, false)) {
                    continue;
                }
                if (first_candidate < 0) {
                    first_candidate = r;
                }
                if (normal_candidate < 0 && face_lying_in(scene.regions[r], t.p) >= 0) {
                    normal_candidate = r;
                }
            }
            if (normal_candidate >= 0) {
                return normal_candidate;
            }
            if (first_candidate >= 0) {
                return first_candidate;
            }
            return 0;
        }

        VkAccelerationStructureInstanceKHR make_instance(uint32_t custom_index, VkDeviceAddress blas_address,
                                                         uint8_t mask) {
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform.matrix[0][0] = 1.0f;
            inst.transform.matrix[1][1] = 1.0f;
            inst.transform.matrix[2][2] = 1.0f;
            inst.instanceCustomIndex = custom_index & 0x00FFFFFFu;
            inst.mask = mask;
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = blas_address;
            return inst;
        }

        AccelerationStructure create_as_object(const VkContext& ctx, VkDeviceSize size,
                                               VkAccelerationStructureTypeKHR type) {
            AccelerationStructure as;
            as.buffer = ctx.create_buffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            VkAccelerationStructureCreateInfoKHR aci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            aci.buffer = as.buffer.handle;
            aci.offset = 0;
            aci.size = size;
            aci.type = type;
            aci.deviceAddress = 0;
            BOLT_VK_CHECK(ctx.pfn_create_as(ctx.device(), &aci, nullptr, &as.handle));

            VkAccelerationStructureDeviceAddressInfoKHR ai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            ai.accelerationStructure = as.handle;
            as.address = ctx.pfn_get_as_device_address(ctx.device(), &ai);
            return as;
        }

        struct PendingBlas {
            AccelerationStructure* as = nullptr;
            VkDeviceAddress vertex_addr = 0;
            uint32_t max_vertex = 0;
            uint32_t prim_count = 0;
            VkDeviceSize scratch_offset = 0;
            bool opaque = false;
        };

        struct PendingTlas {
            AccelerationStructure* as = nullptr;
            VkDeviceAddress inst_addr = 0;
            uint32_t inst_count = 0;
            VkDeviceSize scratch_offset = 0;
        };

        VkAccelerationStructureBuildGeometryInfoKHR make_tri_build_info(VkAccelerationStructureKHR dst,
                                                                        const VkAccelerationStructureGeometryKHR& geom,
                                                                        VkDeviceAddress scratch_addr) {
            VkAccelerationStructureBuildGeometryInfoKHR bgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bgi.srcAccelerationStructure = VK_NULL_HANDLE;
            bgi.dstAccelerationStructure = dst;
            bgi.geometryCount = 1;
            bgi.pGeometries = &geom;
            bgi.ppGeometries = nullptr;
            bgi.scratchData.deviceAddress = scratch_addr;
            return bgi;
        }

        void cmd_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                         VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        class BatchUploader {
        public:
            explicit BatchUploader(const VkContext& ctx) : ctx_(ctx) {}

            void add(GpuBuffer& dst, const void* src, VkDeviceSize bytes, VkBufferUsageFlags usage,
                     bool need_address) {
                const VkDeviceSize alloc = std::max<VkDeviceSize>(bytes, 16);
                dst = ctx_.create_buffer(alloc, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, need_address);
                if (bytes > 0 && src != nullptr) {
                    items_.push_back(Item{dst.handle, src, bytes, cursor_});
                    cursor_ += ((bytes + 15) / 16) * 16;
                }
            }

            template <typename T>
            void add_vec(GpuBuffer& dst, const std::vector<T>& v, VkBufferUsageFlags usage,
                         bool need_address = false) {
                add(dst, v.empty() ? nullptr : static_cast<const void*>(v.data()),
                    static_cast<VkDeviceSize>(v.size() * sizeof(T)), usage, need_address);
            }

            void flush() {
                if (items_.empty()) {
                    return;
                }
                GpuBuffer staging = ctx_.create_buffer(
                    std::max<VkDeviceSize>(cursor_, 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
                try {
                    for (const Item& it : items_) {
                        std::memcpy(static_cast<uint8_t*>(staging.mapped) + it.offset, it.src,
                                    static_cast<size_t>(it.bytes));
                    }
                    ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                        for (const Item& it : items_) {
                            VkBufferCopy c{it.offset, 0, it.bytes};
                            vkCmdCopyBuffer(cmd, staging.handle, it.dst, 1, &c);
                        }
                    });
                } catch (...) {
                    ctx_.destroy_buffer(staging);
                    throw;
                }
                ctx_.destroy_buffer(staging);
                items_.clear();
            }

        private:
            struct Item {
                VkBuffer dst;
                const void* src;
                VkDeviceSize bytes;
                VkDeviceSize offset;
            };
            const VkContext& ctx_;
            VkDeviceSize cursor_ = 0;
            std::vector<Item> items_;
        };

        bool boxes_overlap(const Box3& a, const Box3& b) {
            for (int k = 0; k < 3; ++k) {
                if (a.hi[k] < b.lo[k] || b.hi[k] < a.lo[k]) {
                    return false;
                }
            }
            return true;
        }

        // Diagnostic only: compares centroid-based assign_cell with the cells whose LentTriangles
        // actually own a positive-area piece of each original triangle. Keeps tri_cell untouched.
        void check_carrier_lent_ownership(const Scene& scene, const std::vector<RegionHostGeom>& rg,
                                          const std::vector<int32_t>& tri_cell, const Carrier& carrier) {
            const size_t nr = scene.regions.size();
            const size_t ntri = scene.triangles.size();
            struct LentCellView {
                const LentTriangles* lent = nullptr;
                const BoxTree* boxes = nullptr;
                const Placement* placement = nullptr;
                Vec3 wlo{}, whi{};
                int scene_region = -1;
            };
            std::vector<LentCellView> views;
            const auto ccount = static_cast<size_t>(carrier.count());
            views.reserve(ccount);
            for (size_t c = 0; c < ccount; ++c) {
                const UnifiedCell& cell = carrier.cell(static_cast<int>(c));
                const LentTriangles& lent = cell.abilities.triangles;
                if (!cell.abilities.has(Ability::LENDS_TRIANGLES) || lent.empty() || !cell.geometry.has_region()) {
                    continue;
                }
                Vec3 lo{std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::infinity(),
                        std::numeric_limits<Real>::infinity()};
                Vec3 hi{-std::numeric_limits<Real>::infinity(), -std::numeric_limits<Real>::infinity(),
                        -std::numeric_limits<Real>::infinity()};
                bool any_point = false;
                for (const FaceGeometry& fg : cell.geometry.faces) {
                    auto add_pt = [&](Vec3 local_pt) {
                        const Vec3 w = cell.placement.to_world(local_pt);
                        lo.x = std::min(lo.x, w.x);
                        lo.y = std::min(lo.y, w.y);
                        lo.z = std::min(lo.z, w.z);
                        hi.x = std::max(hi.x, w.x);
                        hi.y = std::max(hi.y, w.y);
                        hi.z = std::max(hi.z, w.z);
                        any_point = true;
                    };
                    if (fg.polygon.empty()) {
                        add_pt(fg.point({0.0, 0.0}));
                        add_pt(fg.point({1.0, 0.0}));
                        add_pt(fg.point({1.0, 1.0}));
                        add_pt(fg.point({0.0, 1.0}));
                    } else {
                        for (const Vec2 st : fg.polygon) {
                            add_pt(fg.point(st));
                        }
                    }
                }
                if (!any_point) {
                    continue;
                }
                int matched_region = -1;
                for (size_t r = 0; r < nr; ++r) {
                    if (cell.geometry.faces.size() != static_cast<size_t>(scene.regions[r].face_count())) {
                        continue;
                    }
                    const Real ext = std::max({rg[r].hi.x - rg[r].lo.x, rg[r].hi.y - rg[r].lo.y,
                                              rg[r].hi.z - rg[r].lo.z, Real(1.0)});
                    const Real rtol = Real(1e-3) * ext;
                    bool same_box = true;
                    for (int k = 0; k < 3; ++k) {
                        if (std::abs(lo[k] - rg[r].lo[k]) > rtol || std::abs(hi[k] - rg[r].hi[k]) > rtol) {
                            same_box = false;
                            break;
                        }
                    }
                    if (same_box) {
                        matched_region = static_cast<int>(r);
                        break;
                    }
                }
                if (matched_region < 0) {
                    continue;
                }
                LentCellView v;
                v.lent = &lent;
                v.boxes = &lent.boxes();
                v.placement = &cell.placement;
                v.wlo = rg[static_cast<size_t>(matched_region)].lo;
                v.whi = rg[static_cast<size_t>(matched_region)].hi;
                v.scene_region = matched_region;
                views.push_back(v);
            }

            Real scene_size = Real(1.0);
            for (const Triangle& t : scene.triangles) {
                for (const Vec3& p : t.p) {
                    scene_size = std::max({scene_size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                }
            }
            const Real tol = numerics().plane_group_distance * scene_size;

            size_t agree = 0, disagree = 0, no_owner = 0;
#pragma omp parallel for schedule(static) reduction(+ : agree, disagree, no_owner)
            for (size_t i = 0; i < ntri; ++i) {
                const Triangle& t = scene.triangles[i];
                Vec3 tlo = t.p[0], thi = t.p[0];
                for (int k = 1; k < 3; ++k) {
                    tlo.x = std::min(tlo.x, t.p[k].x);
                    tlo.y = std::min(tlo.y, t.p[k].y);
                    tlo.z = std::min(tlo.z, t.p[k].z);
                    thi.x = std::max(thi.x, t.p[k].x);
                    thi.y = std::max(thi.y, t.p[k].y);
                    thi.z = std::max(thi.z, t.p[k].z);
                }
                const Box3 twbox{{tlo.x - tol, tlo.y - tol, tlo.z - tol},
                                 {thi.x + tol, thi.y + tol, thi.z + tol}};

                int owner_cells = 0;
                bool assigned_owns = false;
                for (const LentCellView& v : views) {
                    if (!boxes_overlap({v.wlo, v.whi}, twbox)) {
                        continue;
                    }
                    const Placement& pl = *v.placement;
                    const std::array<Vec3, 3> tp{pl.to_local(t.p[0]), pl.to_local(t.p[1]), pl.to_local(t.p[2])};
                    const Vec3 e0 = tp[1] - tp[0], e1 = tp[2] - tp[1], e2 = tp[0] - tp[2];
                    const Vec3 cr = cross(e0, tp[2] - tp[0]);
                    const Real cr_len = length(cr);
                    if (!(cr_len > 0.0)) {
                        break;
                    }
                    const Vec3 n = (Real(1.0) / cr_len) * cr;
                    const Real l0 = std::max(length(e0), Real(1e-30));
                    const Real l1 = std::max(length(e1), Real(1e-30));
                    const Real l2 = std::max(length(e2), Real(1e-30));
                    const Vec3 u0 = (Real(1.0) / l0) * e0;
                    const Vec3 u1 = (Real(1.0) / l1) * e1;
                    const Vec3 u2 = (Real(1.0) / l2) * e2;
                    const Vec3 lo{std::min({tp[0].x, tp[1].x, tp[2].x}) - tol,
                                  std::min({tp[0].y, tp[1].y, tp[2].y}) - tol,
                                  std::min({tp[0].z, tp[1].z, tp[2].z}) - tol};
                    const Vec3 hi{std::max({tp[0].x, tp[1].x, tp[2].x}) + tol,
                                  std::max({tp[0].y, tp[1].y, tp[2].y}) + tol,
                                  std::max({tp[0].z, tp[1].z, tp[2].z}) + tol};
                    const Box3 qbox{lo, hi};
                    const bool found = v.boxes->any(
                        [&](const Box3& b) { return boxes_overlap(b, qbox); },
                        [&](int idx) {
                            const LentTriangle& lt = (*v.lent)[static_cast<size_t>(idx)];
                            for (int k = 0; k < 3; ++k) {
                                if (std::abs(dot(lt.p[k] - tp[0], n)) > tol) {
                                    return false;
                                }
                            }
                            const Vec3 lc = (Real(1.0) / Real(3.0)) * (lt.p[0] + lt.p[1] + lt.p[2]);
                            return dot(cross(u0, lc - tp[0]), n) >= -tol &&
                                   dot(cross(u1, lc - tp[1]), n) >= -tol &&
                                   dot(cross(u2, lc - tp[2]), n) >= -tol;
                        });
                    if (found) {
                        ++owner_cells;
                        if (v.scene_region == tri_cell[i]) {
                            assigned_owns = true;
                        }
                    }
                }
                if (assigned_owns) {
                    ++agree;
                } else if (owner_cells > 0) {
                    ++disagree;
                } else {
                    ++no_owner;
                }
            }

            const size_t owned_total = agree + disagree;
            const double pct = owned_total > 0
                                   ? 100.0 * static_cast<double>(agree) / static_cast<double>(owned_total)
                                   : 100.0;
            std::fprintf(stderr,
                         "upload_scene carrier ownership: assign_cell agrees with LentTriangles on %zu/%zu "
                         "region-owned triangles (%.3f%%; disagree=%zu, no_lent_owner=%zu of %zu)\n",
                         agree, owned_total, pct, disagree, no_owner, ntri);
        }

    }  // namespace

    GpuScene upload_scene(const VkContext& ctx, const Scene& scene, const AssembledScene* assembled,
                          const Carrier* carrier) {
        if (!ctx.features().ray_query || !ctx.features().acceleration_structure ||
            ctx.pfn_create_as == nullptr || ctx.pfn_cmd_build_as == nullptr ||
            ctx.pfn_get_as_build_sizes == nullptr || ctx.pfn_get_as_device_address == nullptr) {
            throw std::runtime_error("upload_scene: device lacks ray_query / acceleration_structure support");
        }

        const size_t nr = scene.regions.size();
        const uint32_t cell_count = static_cast<uint32_t>(nr == 0 ? 1 : nr);
        const size_t ntri = scene.triangles.size();

        std::vector<RegionHostGeom> rg(nr);
        for (size_t r = 0; r < nr; ++r) {
            rg[r] = build_region_geom(scene.regions[r]);
        }

        std::vector<int32_t> tri_cell(ntri, 0);
        std::vector<int32_t> cell_counts(cell_count, 0);
        for (size_t i = 0; i < ntri; ++i) {
            const int c = assign_cell(scene, rg, scene.triangles[i]);
            tri_cell[i] = c;
            cell_counts[static_cast<size_t>(c)] += 1;
        }
        if (carrier != nullptr) {
            check_carrier_lent_ownership(scene, rg, tri_cell, *carrier);
        }
        GpuScene gs;
        gs.host_cell_tri_offset.assign(static_cast<size_t>(cell_count) + 1, 0);
        for (size_t c = 0; c < cell_count; ++c) {
            gs.host_cell_tri_offset[c + 1] =
                gs.host_cell_tri_offset[c] + static_cast<int32_t>(cell_counts[c]);
        }

        std::vector<int32_t> global_of_orig(ntri, 0);
        std::vector<int32_t> orig_of_global(ntri, 0);
        {
            std::vector<int32_t> cursor = gs.host_cell_tri_offset;
            for (size_t i = 0; i < ntri; ++i) {
                const size_t dst = static_cast<size_t>(cursor[static_cast<size_t>(tri_cell[i])]++);
                orig_of_global[dst] = static_cast<int32_t>(i);
                global_of_orig[i] = static_cast<int32_t>(dst);
            }
        }

        std::vector<int> tri_planes;
        if (ntri > 0) {
            tri_planes = plane_groups(scene);
        }

        std::vector<float> tri_vertices;
        tri_vertices.reserve(ntri * 12);
        gs.host_tri_meta.resize(ntri);
        for (size_t g = 0; g < ntri; ++g) {
            const int32_t orig = orig_of_global[g];
            const Triangle& t = scene.triangles[static_cast<size_t>(orig)];
            GpuTriangleMeta& m = gs.host_tri_meta[g];
            m = GpuTriangleMeta{};
            set3(m.p0, t.p[0]);
            set3(m.p1, t.p[1]);
            set3(m.p2, t.p[2]);
            m.u0 = static_cast<float>(t.uv[0].x);
            m.v0 = static_cast<float>(t.uv[0].y);
            m.u1 = static_cast<float>(t.uv[1].x);
            m.v1 = static_cast<float>(t.uv[1].y);
            m.u2 = static_cast<float>(t.uv[2].x);
            m.v2 = static_cast<float>(t.uv[2].y);
            const Vec3 cr = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            const Vec3 gn = safe_normalize(cr);
            set3(m.geo_n, gn);
            m.area = static_cast<float>(0.5 * length(cr));

            const bool smooth = t.smooth();
            const bool has_tan = t.has_tangent();
            for (int k = 0; k < 3; ++k) {
                float* nk = (k == 0 ? m.n0 : k == 1 ? m.n1 : m.n2);
                if (smooth) {
                    set3(nk, t.normal[static_cast<size_t>(k)]);
                } else {
                    nk[0] = nk[1] = nk[2] = 0.0f;
                }
            }
            m.tw0 = has_tan ? static_cast<float>(t.tangent_w[0]) : 0.0f;
            m.tw1 = has_tan ? static_cast<float>(t.tangent_w[1]) : 0.0f;
            m.tw2 = has_tan ? static_cast<float>(t.tangent_w[2]) : 0.0f;
            if (has_tan) {
                set3(m.t0, t.tangent[0]);
                set3(m.t1, t.tangent[1]);
                set3(m.t2, t.tangent[2]);
            } else {
                m.t0[0] = m.t0[1] = m.t0[2] = 0.0f;
                m.t1[0] = m.t1[1] = m.t1[2] = 0.0f;
                m.t2[0] = m.t2[1] = m.t2[2] = 0.0f;
            }

            m.material = t.material;
            m.cell = tri_cell[static_cast<size_t>(orig)];
            m.flags = (t.two_sided ? 1 : 0) | (smooth ? 2 : 0) | (has_tan ? 4 : 0);
            m.light_idx = -1;
            m.mesh = t.mesh;
            m.plane = tri_planes.empty() ? -1 : tri_planes[static_cast<size_t>(orig)];
            m.orig_tri_idx = orig;
            m.patch_idx = -1;

            tri_vertices.push_back(m.p0[0]);
            tri_vertices.push_back(m.p0[1]);
            tri_vertices.push_back(m.p0[2]);
            tri_vertices.push_back(0.0f);
            tri_vertices.push_back(m.p1[0]);
            tri_vertices.push_back(m.p1[1]);
            tri_vertices.push_back(m.p1[2]);
            tri_vertices.push_back(0.0f);
            tri_vertices.push_back(m.p2[0]);
            tri_vertices.push_back(m.p2[1]);
            tri_vertices.push_back(m.p2[2]);
            tri_vertices.push_back(0.0f);
        }

        std::vector<GpuMaterial> materials(scene.materials.size());
        for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
            const Material& x = scene.materials[mi];
            GpuMaterial d{};
            set3(d.rho, x.rho);
            d.metallic = static_cast<float>(x.metallic);
            set3(d.emitted, x.emitted);
            d.roughness = static_cast<float>(x.roughness);
            set3(d.attenuation, x.attenuation);
            d.ior = static_cast<float>(x.ior);
            d.opacity_cutoff = static_cast<float>(x.opacity.cutoff);
            d.opacity_factor = static_cast<float>(x.opacity.factor);
            d.coat_factor = static_cast<float>(x.coat.factor);
            d.coat_roughness = static_cast<float>(x.coat.roughness);
            d.normal_scale = static_cast<float>(x.normal.scale);
            d.transmission = static_cast<float>(x.transmission);
            d.pad0 = 0.0f;
            d.pad1 = 0.0f;
            d.base_texture = x.base_texture;
            d.normal_texture = x.normal.texture;
            d.opacity_texture = x.opacity.texture;
            d.coat_factor_texture = x.coat.factor_texture;
            d.coat_roughness_texture = x.coat.roughness_texture;
            d.opacity_mode = x.opacity.mode == AlphaMode::MASK ? 1 : (x.opacity.mode == AlphaMode::BLEND ? 2 : 0);
            int flags = 0;
            if (is_sharp(x)) {
                flags |= (1 << 0);
            }
            if (is_smooth_dielectric(x)) {
                flags |= (1 << 1);
            }
            if (x.gltf && !is_smooth_dielectric(x)) {
                flags |= (1 << 2);
            }
            if (x.gltf) {
                flags |= (1 << 3);
            }
            if (x.emitted.x > 0.0 || x.emitted.y > 0.0 || x.emitted.z > 0.0) {
                flags |= (1 << 4);
            }
            d.flags = flags;
            d.pad2 = 0;
            for (int k = 0; k < 4; ++k) {
                d.pad3[k] = 0;
            }
            materials[mi] = d;
        }

        std::vector<GpuTextureDesc> textures(scene.textures.size());
        std::vector<uint32_t> texel_words;
        for (size_t ti = 0; ti < scene.textures.size(); ++ti) {
            const Texture& x = scene.textures[ti];
            GpuTextureDesc& d = textures[ti];
            d.width = x.image.width;
            d.height = x.image.height;
            d.channels = x.image.channels;
            const uint64_t offset = static_cast<uint64_t>(texel_words.size());
            d.texel_offset_lo = static_cast<uint32_t>(offset & 0xFFFFFFFFull);
            d.texel_offset_hi = static_cast<uint32_t>(offset >> 32u);
            d.wrap_u = x.wrap_u == Wrap::CLAMP ? 1 : (x.wrap_u == Wrap::MIRROR ? 2 : 0);
            d.wrap_v = x.wrap_v == Wrap::CLAMP ? 1 : (x.wrap_v == Wrap::MIRROR ? 2 : 0);
            d.nearest = x.nearest ? 1 : 0;
            const size_t count = static_cast<size_t>(std::max(0, d.width)) *
                                 static_cast<size_t>(std::max(0, d.height));
            const size_t ch = static_cast<size_t>(std::max(1, d.channels));
            for (size_t p = 0; p < count; ++p) {
                const uint8_t* b = &x.image.bytes[p * ch];
                const unsigned r = b[0];
                const unsigned g = ch >= 3 ? b[1] : b[0];
                const unsigned bl = ch >= 3 ? b[2] : b[0];
                unsigned a = 255u;
                if (ch == 2) {
                    a = b[1];
                } else if (ch >= 4) {
                    a = b[3];
                }
                texel_words.push_back(static_cast<uint32_t>(r | (g << 8u) | (bl << 16u) | (a << 24u)));
            }
        }

        std::vector<float> srgb_lut(256);
        for (int k = 0; k < 256; ++k) {
            srgb_lut[static_cast<size_t>(k)] = static_cast<float>(srgb_to_linear(k));
        }

        std::vector<float> rough_tables;
        {
            const RoughTableData rt = rough_table_data();
            const size_t nodes = static_cast<size_t>(std::max(0, rt.nodes));
            const size_t nn = nodes * nodes;
            rough_tables.reserve(3 * nn + 3 * nodes);
            auto append = [&](const Real* src, size_t count) {
                for (size_t k = 0; k < count; ++k) {
                    rough_tables.push_back(static_cast<float>(src[k]));
                }
            };
            if (nodes > 0) {
                append(rt.a1, nn);
                append(rt.a5, nn);
                append(rt.mean1, nodes);
                append(rt.mean5, nodes);
                append(rt.cumulative, nn);
                append(rt.total, nodes);
            }
        }

        std::vector<GpuAreaLight> area_lights;
        std::vector<int32_t> light_index_of_orig(ntri, -1);
        Real light_area_sum = 0.0;
        for (size_t orig = 0; orig < ntri; ++orig) {
            const Triangle& t = scene.triangles[orig];
            const Material& mat = scene.materials[static_cast<size_t>(t.material)];
            const Colour e = mat.emitted;
            if (e.x > 0.0 || e.y > 0.0 || e.z > 0.0) {
                if (!is_sharp(mat)) {
                    const Real a = triangle_area(t.p);
                    light_area_sum += a;
                    GpuAreaLight al{};
                    al.tri_idx = global_of_orig[orig];
                    al.cell = tri_cell[orig];
                    al.material = t.material;
                    al.pad0 = 0;
                    al.area = static_cast<float>(a);
                    al.cdf = static_cast<float>(light_area_sum);
                    al.power = static_cast<float>(a * (e.x + e.y + e.z));
                    al.pad1 = 0.0f;
                    light_index_of_orig[orig] = static_cast<int32_t>(area_lights.size());
                    area_lights.push_back(al);
                }
            }
        }
        for (size_t g = 0; g < ntri; ++g) {
            gs.host_tri_meta[g].light_idx =
                light_index_of_orig[static_cast<size_t>(orig_of_global[g])];
        }

        std::vector<GpuPointLamp> point_lamps(scene.points.size());
        for (size_t i = 0; i < scene.points.size(); ++i) {
            set3(point_lamps[i].position, scene.points[i].position);
            point_lamps[i].pad0 = 0.0f;
            set3(point_lamps[i].intensity, scene.points[i].intensity);
            point_lamps[i].pad1 = 0.0f;
        }
        std::vector<GpuSpotLamp> spot_lamps(scene.spots.size());
        for (size_t i = 0; i < scene.spots.size(); ++i) {
            const SpotLamp& s = scene.spots[i];
            set3(spot_lamps[i].position, s.position);
            spot_lamps[i].cos_inner = static_cast<float>(std::cos(s.inner_angle));
            set3(spot_lamps[i].axis, s.axis);
            spot_lamps[i].cos_outer = static_cast<float>(std::cos(s.outer_angle));
            set3(spot_lamps[i].intensity, s.intensity);
            spot_lamps[i].pad0 = 0.0f;
        }
        std::vector<GpuDirectionalLamp> directional_lamps(scene.directionals.size());
        for (size_t i = 0; i < scene.directionals.size(); ++i) {
            const DirectionalLamp& s = scene.directionals[i];
            set3(directional_lamps[i].direction, s.direction);
            directional_lamps[i].half_angle = static_cast<float>(s.half_angle);
            set3(directional_lamps[i].irradiance, s.irradiance);
            directional_lamps[i].pad0 = 0.0f;
        }
        std::vector<float> sky_rgb;
        sky_rgb.reserve(scene.sky.rgb.size());
        for (Real v : scene.sky.rgb) {
            sky_rgb.push_back(static_cast<float>(v));
        }

        std::vector<float> region_vertices;
        std::vector<int32_t> region_face_of_tri;
        std::vector<int32_t> cell_region_tri_offset(cell_count + 1, 0);
        gs.host_region_faces.clear();
        for (size_t c = 0; c < cell_count; ++c) {
            cell_region_tri_offset[c] = static_cast<int32_t>(region_face_of_tri.size());
            if (c >= nr) {
                continue;
            }
            const Region& r = scene.regions[c];
            const int nf = r.face_count();
            for (int f = 0; f < nf; ++f) {
                const RegionFace rf = r.face(f);
                GpuRegionFace gf{};
                set3(gf.origin, rf.origin);
                gf.uu = static_cast<float>(length(rf.eu));
                set3(gf.eu, rf.eu);
                gf.vv = static_cast<float>(length(rf.ev));
                set3(gf.ev, rf.ev);
                gf.area = static_cast<float>(rf.area());
                gf.cell = static_cast<int32_t>(c);
                gf.face = static_cast<int32_t>(f);
                gf.nu = 1;
                gf.nv = 1;
                if (assembled != nullptr && c < assembled->face_cell_of.size()) {
                    // face_cell_of maps a scene/cell index to the Interface cell index that
                    // indexes face_start / face_nu / face_nv via face_index.
                    const int face_cell = assembled->face_cell_of[c];
                    const Interface& itf = assembled->faces;
                    if (face_cell >= 0 && static_cast<size_t>(face_cell) + 1 < itf.face_start.size() &&
                        f < itf.face_count(face_cell)) {
                        const int fi = itf.face_index(face_cell, f);
                        if (fi >= 0 && static_cast<size_t>(fi) < itf.face_nu.size() &&
                            static_cast<size_t>(fi) < itf.face_nv.size()) {
                            const int nu = itf.face_nu[static_cast<size_t>(fi)];
                            const int nv = itf.face_nv[static_cast<size_t>(fi)];
                            if (nu > 0 && nv > 0) {
                                gf.nu = nu;
                                gf.nv = nv;
                            }
                        }
                    }
                }
                const int32_t face_idx = static_cast<int32_t>(gs.host_region_faces.size());
                gs.host_region_faces.push_back(gf);

                const std::vector<Vec3>& poly = rg[c].polys[static_cast<size_t>(f)];
                if (poly.size() < 3) {
                    continue;
                }
                for (size_t k = 1; k + 1 < poly.size(); ++k) {
                    const Vec3 tri[3] = {poly[0], poly[k], poly[k + 1]};
                    for (int v = 0; v < 3; ++v) {
                        region_vertices.push_back(static_cast<float>(tri[v].x));
                        region_vertices.push_back(static_cast<float>(tri[v].y));
                        region_vertices.push_back(static_cast<float>(tri[v].z));
                        region_vertices.push_back(0.0f);
                    }
                    region_face_of_tri.push_back(face_idx);
                }
            }
        }
        cell_region_tri_offset[cell_count] = static_cast<int32_t>(region_face_of_tri.size());

        Vec3 scene_lo{0.0, 0.0, 0.0}, scene_hi{0.0, 0.0, 0.0};
        if (ntri > 0) {
            scene_lo = scene_hi = scene.triangles[0].p[0];
            for (const Triangle& t : scene.triangles) {
                for (const Vec3& p : t.p) {
                    scene_lo.x = std::min(scene_lo.x, p.x);
                    scene_lo.y = std::min(scene_lo.y, p.y);
                    scene_lo.z = std::min(scene_lo.z, p.z);
                    scene_hi.x = std::max(scene_hi.x, p.x);
                    scene_hi.y = std::max(scene_hi.y, p.y);
                    scene_hi.z = std::max(scene_hi.z, p.z);
                }
            }
        } else if (nr > 0) {
            scene_lo = rg[0].lo;
            scene_hi = rg[0].hi;
            for (size_t r = 1; r < nr; ++r) {
                scene_lo.x = std::min(scene_lo.x, rg[r].lo.x);
                scene_lo.y = std::min(scene_lo.y, rg[r].lo.y);
                scene_lo.z = std::min(scene_lo.z, rg[r].lo.z);
                scene_hi.x = std::max(scene_hi.x, rg[r].hi.x);
                scene_hi.y = std::max(scene_hi.y, rg[r].hi.y);
                scene_hi.z = std::max(scene_hi.z, rg[r].hi.z);
            }
        }

        gs.info = GpuSceneInfo{};
        set3(gs.info.environment, scene.environment);
        gs.info.total_light_area = static_cast<float>(light_area_sum);
        gs.info.triangle_count = static_cast<uint32_t>(gs.host_tri_meta.size());
        gs.info.material_count = static_cast<uint32_t>(materials.size());
        gs.info.texture_count = static_cast<uint32_t>(textures.size());
        gs.info.area_light_count = static_cast<uint32_t>(area_lights.size());
        gs.info.point_lamp_count = static_cast<uint32_t>(point_lamps.size());
        gs.info.spot_lamp_count = static_cast<uint32_t>(spot_lamps.size());
        gs.info.directional_lamp_count = static_cast<uint32_t>(directional_lamps.size());
        gs.info.region_face_count = static_cast<uint32_t>(gs.host_region_faces.size());
        gs.info.sky_width = scene.sky.empty() ? 0u : static_cast<uint32_t>(scene.sky.width);
        gs.info.sky_height = scene.sky.empty() ? 0u : static_cast<uint32_t>(scene.sky.height);
        gs.info.cell_count = cell_count;
        gs.info.pad0 = 0;
        set3(gs.info.scene_aabb_min, scene_lo);
        set3(gs.info.scene_aabb_max, scene_hi);
        gs.info.scene_radius = std::max(static_cast<float>(0.5 * length(scene_hi - scene_lo)), 1.0e-3f);
        gs.info.pad1 = 0.0f;

        GpuBuffer scratch{};
        GpuBuffer dummy_verts{};
        const auto t0 = std::chrono::steady_clock::now();
        try {
            BatchUploader uploader(ctx);
            uploader.add_vec(gs.tri_vertices, tri_vertices,
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | SSBO_USAGE | AS_INPUT_USAGE, true);
            uploader.add_vec(gs.tri_meta, gs.host_tri_meta, SSBO_USAGE);
            uploader.add_vec(gs.materials, materials, SSBO_USAGE);
            uploader.add_vec(gs.textures, textures, SSBO_USAGE);
            uploader.add_vec(gs.texels, texel_words, SSBO_USAGE);
            uploader.add_vec(gs.srgb_lut, srgb_lut, SSBO_USAGE);
            uploader.add_vec(gs.rough_tables, rough_tables, SSBO_USAGE);
            uploader.add_vec(gs.area_lights, area_lights, SSBO_USAGE);
            uploader.add_vec(gs.point_lamps, point_lamps, SSBO_USAGE);
            uploader.add_vec(gs.spot_lamps, spot_lamps, SSBO_USAGE);
            uploader.add_vec(gs.directional_lamps, directional_lamps, SSBO_USAGE);
            uploader.add_vec(gs.sky_rgb, sky_rgb, SSBO_USAGE);
            uploader.add_vec(gs.region_vertices, region_vertices,
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | SSBO_USAGE | AS_INPUT_USAGE, true);
            uploader.add_vec(gs.region_face_of_tri, region_face_of_tri, SSBO_USAGE);
            uploader.add_vec(gs.region_faces, gs.host_region_faces, SSBO_USAGE);
            uploader.add(gs.info_buf, &gs.info, static_cast<VkDeviceSize>(sizeof(GpuSceneInfo)),
                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | SSBO_USAGE,
                         false);
            uploader.add_vec(gs.cell_tri_offset, gs.host_cell_tri_offset, SSBO_USAGE);
            uploader.add_vec(gs.cell_region_tri_offset, cell_region_tri_offset, SSBO_USAGE);
            uploader.flush();
            const auto t_upload_done = std::chrono::steady_clock::now();
            gs.upload_ms = std::chrono::duration<double, std::milli>(t_upload_done - t0).count();

            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &as_props;
            vkGetPhysicalDeviceProperties2(ctx.physical_device(), &props2);
            const VkDeviceSize scratch_align =
                std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1u);
            auto align_up = [scratch_align](VkDeviceSize v) {
                return ((v + scratch_align - 1) / scratch_align) * scratch_align;
            };

            std::vector<PendingBlas> pending_blas;
            std::vector<VkDeviceSize> blas_sizes;
            gs.scene_blases.resize(cell_count);
            gs.region_blases.resize(nr);

            auto prepare_blas = [&](AccelerationStructure* as, VkDeviceAddress vaddr, uint32_t tris, bool opaque) {
                VkAccelerationStructureGeometryTrianglesDataKHR td{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
                td.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                td.vertexData.deviceAddress = vaddr;
                td.vertexStride = 16;
                td.maxVertex = tris * 3u - 1u;
                td.indexType = VK_INDEX_TYPE_NONE_KHR;
                td.indexData.deviceAddress = 0;
                td.transformData.deviceAddress = 0;
                VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geom.flags = opaque ? static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR)
                                    : static_cast<VkGeometryFlagsKHR>(0);
                geom.geometry.triangles = td;
                VkAccelerationStructureBuildGeometryInfoKHR bgi =
                    make_tri_build_info(VK_NULL_HANDLE, geom, 0);
                VkAccelerationStructureBuildSizesInfoKHR sizes{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                uint32_t prim = tris;
                ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi,
                                           &prim, &sizes);
                *as = create_as_object(ctx, sizes.accelerationStructureSize,
                                       VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);

                PendingBlas pb;
                pb.as = as;
                pb.vertex_addr = vaddr;
                pb.max_vertex = tris * 3u - 1u;
                pb.prim_count = tris;
                pb.opaque = opaque;
                pending_blas.push_back(pb);
                blas_sizes.push_back(sizes.buildScratchSize);
            };

            for (size_t c = 0; c < cell_count; ++c) {
                const uint32_t begin = static_cast<uint32_t>(gs.host_cell_tri_offset[c]);
                const uint32_t end = static_cast<uint32_t>(gs.host_cell_tri_offset[c + 1]);
                if (end > begin) {
                    prepare_blas(&gs.scene_blases[c], gs.tri_vertices.address + VkDeviceSize(begin) * 48u, end - begin,
                                 false);
                }
            }
            for (size_t c = 0; c < nr; ++c) {
                const uint32_t begin = static_cast<uint32_t>(cell_region_tri_offset[c]);
                const uint32_t end = static_cast<uint32_t>(cell_region_tri_offset[c + 1]);
                if (end > begin) {
                    prepare_blas(&gs.region_blases[c], gs.region_vertices.address + VkDeviceSize(begin) * 48u,
                                 end - begin, true);
                }
            }

            // If the scene has no triangles at all, create a tiny persistent fallback BLAS in scene_blases[0]
            // referenced only by masked-out (mask=0) instances so TLAS handles are always valid and non-null.
            bool has_scene_blas = false;
            for (const auto& b : gs.scene_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    has_scene_blas = true;
                    break;
                }
            }
            bool dummy_in_slot0 = false;
            if (!has_scene_blas && cell_count > 0) {
                const float dummy_v[12] = {1.0e7f, 1.0e7f, 1.0e7f, 0.0f,
                                           1.0e7f + 1.0f, 1.0e7f, 1.0e7f, 0.0f,
                                           1.0e7f, 1.0e7f + 1.0f, 1.0e7f, 0.0f};
                dummy_verts = ctx.create_device_buffer_from_data(dummy_v, sizeof(dummy_v), AS_INPUT_USAGE, true);
                prepare_blas(&gs.scene_blases[0], dummy_verts.address, 1u, false);
                dummy_in_slot0 = true;
            }

            std::vector<VkAccelerationStructureInstanceKHR> scene_instances;
            std::vector<VkAccelerationStructureInstanceKHR> region_instances;
            for (size_t c = 0; c < cell_count; ++c) {
                if (c == 0 && dummy_in_slot0) {
                    continue;
                }
                if (gs.scene_blases[c].handle != VK_NULL_HANDLE) {
                    scene_instances.push_back(make_instance(static_cast<uint32_t>(c),
                                                            gs.scene_blases[c].address, 0xFFu));
                }
            }
            for (size_t c = 0; c < nr; ++c) {
                if (gs.region_blases[c].handle != VK_NULL_HANDLE) {
                    region_instances.push_back(make_instance(static_cast<uint32_t>(c),
                                                             gs.region_blases[c].address, 0xFFu));
                }
            }
            VkDeviceAddress fallback_blas_addr = 0;
            for (const auto& b : gs.scene_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    fallback_blas_addr = b.address;
                    break;
                }
            }
            if (fallback_blas_addr == 0) {
                for (const auto& b : gs.region_blases) {
                    if (b.handle != VK_NULL_HANDLE) {
                        fallback_blas_addr = b.address;
                        break;
                    }
                }
            }
            if (scene_instances.empty()) {
                scene_instances.push_back(make_instance(0u, fallback_blas_addr, 0x00u));
            }
            if (region_instances.empty()) {
                region_instances.push_back(make_instance(0u, fallback_blas_addr, 0x00u));
            }

            gs.scene_instances = ctx.create_device_buffer(scene_instances, AS_INPUT_USAGE | SSBO_USAGE, true);
            gs.region_instances = ctx.create_device_buffer(region_instances, AS_INPUT_USAGE | SSBO_USAGE, true);

            auto prepare_tlas = [&](AccelerationStructure* as, VkDeviceAddress iaddr, uint32_t count,
                                    PendingTlas* out, VkDeviceSize* scratch_size) {
                VkAccelerationStructureGeometryInstancesDataKHR id{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
                id.arrayOfPointers = VK_FALSE;
                id.data.deviceAddress = iaddr;
                VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
                geom.geometry.instances = id;
                VkAccelerationStructureBuildGeometryInfoKHR bgi{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
                bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                bgi.srcAccelerationStructure = VK_NULL_HANDLE;
                bgi.dstAccelerationStructure = VK_NULL_HANDLE;
                bgi.geometryCount = 1;
                bgi.pGeometries = &geom;
                bgi.ppGeometries = nullptr;
                bgi.scratchData.deviceAddress = 0;
                VkAccelerationStructureBuildSizesInfoKHR sizes{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                uint32_t prim = count;
                ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi,
                                           &prim, &sizes);
                *as = create_as_object(ctx, sizes.accelerationStructureSize,
                                       VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
                out->as = as;
                out->inst_addr = iaddr;
                out->inst_count = count;
                *scratch_size = sizes.buildScratchSize;
            };

            PendingTlas scene_tlas_req{}, region_tlas_req{};
            VkDeviceSize scene_tlas_scratch = 0, region_tlas_scratch = 0;
            prepare_tlas(&gs.scene_tlas, gs.scene_instances.address,
                         static_cast<uint32_t>(scene_instances.size()), &scene_tlas_req, &scene_tlas_scratch);
            prepare_tlas(&gs.region_tlas, gs.region_instances.address,
                         static_cast<uint32_t>(region_instances.size()), &region_tlas_req, &region_tlas_scratch);

            VkDeviceSize scratch_cursor = 0;
            for (size_t i = 0; i < pending_blas.size(); ++i) {
                scratch_cursor = align_up(scratch_cursor);
                pending_blas[i].scratch_offset = scratch_cursor;
                scratch_cursor += align_up(blas_sizes[i]);
            }
            scratch_cursor = align_up(scratch_cursor);
            scene_tlas_req.scratch_offset = scratch_cursor;
            scratch_cursor += align_up(scene_tlas_scratch);
            scratch_cursor = align_up(scratch_cursor);
            region_tlas_req.scratch_offset = scratch_cursor;
            scratch_cursor += align_up(region_tlas_scratch);

            scratch = ctx.create_buffer(std::max<VkDeviceSize>(scratch_cursor, scratch_align),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

            TimestampProfiler profiler = ctx.create_profiler(8);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                profiler.reset(cmd);
                cmd_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

                uint32_t s_blas = profiler.begin(cmd, "blas_build");
                for (const PendingBlas& pb : pending_blas) {
                    VkAccelerationStructureGeometryTrianglesDataKHR td{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
                    td.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                    td.vertexData.deviceAddress = pb.vertex_addr;
                    td.vertexStride = 16;
                    td.maxVertex = pb.max_vertex;
                    td.indexType = VK_INDEX_TYPE_NONE_KHR;
                    td.indexData.deviceAddress = 0;
                    td.transformData.deviceAddress = 0;
                    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    geom.flags = pb.opaque ? static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR)
                                          : static_cast<VkGeometryFlagsKHR>(0);
                    geom.geometry.triangles = td;
                    VkAccelerationStructureBuildGeometryInfoKHR bgi = make_tri_build_info(
                        pb.as->handle, geom, scratch.address + pb.scratch_offset);
                    VkAccelerationStructureBuildRangeInfoKHR range{};
                    range.primitiveCount = pb.prim_count;
                    range.primitiveOffset = 0;
                    range.firstVertex = 0;
                    range.transformOffset = 0;
                    const VkAccelerationStructureBuildRangeInfoKHR* ranges[1] = {&range};
                    ctx.pfn_cmd_build_as(cmd, 1, &bgi, ranges);
                }
                profiler.end(cmd, s_blas);

                cmd_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

                uint32_t s_tlas = profiler.begin(cmd, "tlas_build");
                const PendingTlas tlas_list[2] = {scene_tlas_req, region_tlas_req};
                for (const PendingTlas& pt : tlas_list) {
                    VkAccelerationStructureGeometryInstancesDataKHR id{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
                    id.arrayOfPointers = VK_FALSE;
                    id.data.deviceAddress = pt.inst_addr;
                    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
                    geom.geometry.instances = id;
                    VkAccelerationStructureBuildGeometryInfoKHR bgi{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
                    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                    bgi.srcAccelerationStructure = VK_NULL_HANDLE;
                    bgi.dstAccelerationStructure = pt.as->handle;
                    bgi.geometryCount = 1;
                    bgi.pGeometries = &geom;
                    bgi.ppGeometries = nullptr;
                    bgi.scratchData.deviceAddress = scratch.address + pt.scratch_offset;
                    VkAccelerationStructureBuildRangeInfoKHR range{};
                    range.primitiveCount = pt.inst_count;
                    range.primitiveOffset = 0;
                    range.firstVertex = 0;
                    range.transformOffset = 0;
                    const VkAccelerationStructureBuildRangeInfoKHR* ranges[1] = {&range};
                    ctx.pfn_cmd_build_as(cmd, 1, &bgi, ranges);
                }
                profiler.end(cmd, s_tlas);

                cmd_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);
            });

            const auto scopes = profiler.resolve();
            gs.blas_build_ms = scopes.size() > 0 ? scopes[0].milliseconds : 0.0;
            gs.tlas_build_ms = scopes.size() > 1 ? scopes[1].milliseconds : 0.0;

            ctx.destroy_buffer(scratch);
            if (dummy_verts.handle != VK_NULL_HANDLE) {
                ctx.destroy_buffer(dummy_verts);
            }

            uint64_t vram = 0;
            auto add_buf = [&vram](const GpuBuffer& b) {
                if (b.handle != VK_NULL_HANDLE) {
                    vram += static_cast<uint64_t>(b.size);
                }
            };
            add_buf(gs.tri_vertices);
            add_buf(gs.tri_meta);
            add_buf(gs.materials);
            add_buf(gs.textures);
            add_buf(gs.texels);
            add_buf(gs.srgb_lut);
            add_buf(gs.rough_tables);
            add_buf(gs.area_lights);
            add_buf(gs.point_lamps);
            add_buf(gs.spot_lamps);
            add_buf(gs.directional_lamps);
            add_buf(gs.sky_rgb);
            add_buf(gs.region_vertices);
            add_buf(gs.region_face_of_tri);
            add_buf(gs.region_faces);
            add_buf(gs.info_buf);
            add_buf(gs.scene_instances);
            add_buf(gs.cell_tri_offset);
            add_buf(gs.region_instances);
            add_buf(gs.cell_region_tri_offset);
            for (const auto& b : gs.scene_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    add_buf(b.buffer);
                }
            }
            for (const auto& b : gs.region_blases) {
                if (b.handle != VK_NULL_HANDLE) {
                    add_buf(b.buffer);
                }
            }
            if (gs.scene_tlas.handle != VK_NULL_HANDLE) {
                add_buf(gs.scene_tlas.buffer);
            }
            if (gs.region_tlas.handle != VK_NULL_HANDLE) {
                add_buf(gs.region_tlas.buffer);
            }
            gs.total_vram_bytes = vram;
        } catch (...) {
            if (scratch.handle != VK_NULL_HANDLE) {
                ctx.destroy_buffer(scratch);
            }
            if (dummy_verts.handle != VK_NULL_HANDLE) {
                ctx.destroy_buffer(dummy_verts);
            }
            destroy_scene(ctx, gs);
            throw;
        }

        return gs;
    }

    void destroy_scene(const VkContext& ctx, GpuScene& gs) {
        for (auto& as : gs.scene_blases) {
            ctx.destroy_as(as);
        }
        gs.scene_blases.clear();
        ctx.destroy_as(gs.scene_tlas);
        for (auto& as : gs.region_blases) {
            ctx.destroy_as(as);
        }
        gs.region_blases.clear();
        ctx.destroy_as(gs.region_tlas);

        ctx.destroy_buffer(gs.tri_vertices);
        ctx.destroy_buffer(gs.tri_meta);
        ctx.destroy_buffer(gs.materials);
        ctx.destroy_buffer(gs.textures);
        ctx.destroy_buffer(gs.texels);
        ctx.destroy_buffer(gs.srgb_lut);
        ctx.destroy_buffer(gs.rough_tables);
        ctx.destroy_buffer(gs.area_lights);
        ctx.destroy_buffer(gs.point_lamps);
        ctx.destroy_buffer(gs.spot_lamps);
        ctx.destroy_buffer(gs.directional_lamps);
        ctx.destroy_buffer(gs.sky_rgb);
        ctx.destroy_buffer(gs.region_vertices);
        ctx.destroy_buffer(gs.region_face_of_tri);
        ctx.destroy_buffer(gs.region_faces);
        ctx.destroy_buffer(gs.info_buf);
        ctx.destroy_buffer(gs.scene_instances);
        ctx.destroy_buffer(gs.cell_tri_offset);
        ctx.destroy_buffer(gs.region_instances);
        ctx.destroy_buffer(gs.cell_region_tri_offset);

        gs.host_cell_tri_offset.clear();
        gs.host_tri_meta.clear();
        gs.host_region_faces.clear();
        gs.info = GpuSceneInfo{};
        gs.total_vram_bytes = 0;
        gs.upload_ms = 0.0;
        gs.blas_build_ms = 0.0;
        gs.tlas_build_ms = 0.0;
    }

}  // namespace bolt::vk
