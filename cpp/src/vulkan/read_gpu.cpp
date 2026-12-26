// GPU Flight readout: uploads per-cell complementary field patches (from Pluma's
// front::Complement + UnifiedCell::abilities.surface_cubature) and dispatches the
// flight_read.comp compute shader (Direct NEE via rayQuery + Sharp Reflection/Refraction
// Walk + Complementary Indirect Field Lookup).
#include "bolt/vulkan/read_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "bolt/backend/read/front/scattered.hpp"
#include "bolt/core/real.hpp"
#include "bolt/geometry/box_tree.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/unified/abilities.hpp"

namespace bolt::vk {

    namespace {

        struct Vec3f {
            float x = 0.0f, y = 0.0f, z = 0.0f;
        };

        inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
        inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
        inline Vec3f operator*(float s, Vec3f v) { return {s * v.x, s * v.y, s * v.z}; }
        inline float dot3(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        inline Vec3f cross3(Vec3f a, Vec3f b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        inline float len2(Vec3f v) { return dot3(v, v); }
        inline Vec3f normalize3(Vec3f v) {
            const float l2 = len2(v);
            if (!(l2 > 0.0f)) {
                return {0.0f, 1.0f, 0.0f};
            }
            const float inv = 1.0f / std::sqrt(l2);
            return {v.x * inv, v.y * inv, v.z * inv};
        }

        // Squared distance from point p to triangle (a, b, c) (Ericson, Real-Time Collision Detection).
        float point_triangle_dist2(Vec3f p, Vec3f a, Vec3f b, Vec3f c) {
            const Vec3f ab = b - a;
            const Vec3f ac = c - a;
            const Vec3f ap = p - a;
            const float d1 = dot3(ab, ap);
            const float d2 = dot3(ac, ap);
            if (d1 <= 0.0f && d2 <= 0.0f) return len2(p - a);

            const Vec3f bp = p - b;
            const float d3 = dot3(ab, bp);
            const float d4 = dot3(ac, bp);
            if (d3 >= 0.0f && d4 <= d3) return len2(p - b);

            const float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
                const float v = d1 / (d1 - d3);
                return len2(p - (a + v * ab));
            }

            const Vec3f cp = p - c;
            const float d5 = dot3(ab, cp);
            const float d6 = dot3(ac, cp);
            if (d6 >= 0.0f && d5 <= d6) return len2(p - c);

            const float vb = d5 * d2 - d1 * d6;
            if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                const float w = d2 / (d2 - d6);
                return len2(p - (a + w * ac));
            }

            const float va = d3 * d6 - d5 * d4;
            if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                return len2(p - (b + w * (c - b)));
            }

            const float denom = 1.0f / (va + vb + vc);
            const float v = vb * denom;
            const float w = vc * denom;
            const Vec3f q = a + v * ab + w * ac;
            return len2(p - q);
        }

        void make_ortho_basis(Vec3f n, Vec3f& u, Vec3f& v) {
            const Vec3f a = std::fabs(n.x) < 0.9f ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 1.0f, 0.0f};
            u = normalize3(cross3(a, n));
            v = cross3(n, u);
        }

        // Host mirror of flight_read.comp's surface_dh_albedo at cos_o = 1.0 (normal probe incidence),
        // used to convert Scattered reflected complementary radiance L_C into effective incident
        // complementary irradiance E_C = (PI / dh_alb) * L_C so per-pixel texture detail is preserved.
        Vec3f host_dh_albedo_normal(const Scene& scene, int orig_tri, Vec3 bary, const Material& mat) {
            const Colour base_c = base_colour(scene, orig_tri, bary);
            Vec3f base_alb{static_cast<float>(base_c.x), static_cast<float>(base_c.y), static_cast<float>(base_c.z)};
            const bool is_rough = mat.gltf && !is_smooth_dielectric(mat);
            if (is_rough) {
                Material m_local = mat;
                m_local.rho = base_c;
                const Colour ra = rough_albedo(m_local, Real(1.0));
                base_alb = {static_cast<float>(ra.x), static_cast<float>(ra.y), static_cast<float>(ra.z)};
            }
            if (mat.coat.present()) {
                const float cf = static_cast<float>(mat.coat.factor);
                const float ec = static_cast<float>(coat_lobe_albedo(mat.coat.roughness, Real(1.0)));
                const float k = cf * ec;
                base_alb = {(1.0f - k) * base_alb.x + k, (1.0f - k) * base_alb.y + k, (1.0f - k) * base_alb.z + k};
            }
            return base_alb;
        }

        // Probe Pluma's exact front::Scattered complementary radiance at world point (pos, gn) in cell ci.
        bool probe_cell_scattered(const UnifiedCell& cell, int ci, const front::Scattered& scattered, Vec3f pos,
                                  Vec3f gn, float scene_radius, uint64_t key, Colour& out_radiance) {
            if (!cell.rays.present()) return false;
            const Vec3 lp = cell.placement.to_local(Vec3{pos.x, pos.y, pos.z});
            const Vec3 ln = normalize(cell.placement.to_local_direction(Vec3{gn.x, gn.y, gn.z}));
            const Real probe_eps = std::max<Real>(1e-4, 2e-4 * static_cast<Real>(scene_radius));

            struct ProbeQuestion {
                int chart = -1;
                Vec3 point{}, away{};
                Colour carried{};
                std::vector<WideTerm> law;
            };
            class ProbeReceiver final : public bolt::Receiver {
            public:
                ProbeReceiver(std::vector<front::Weight>& w, ProbeQuestion& q) : w_(w), q_(q) {}
                void add(const Unknown& unknown, Colour weight) override {
                    w_.push_back(front::Weight::of(unknown, weight));
                }
                bool project(int chart, Vec3 x, Vec3 away, Colour carried, std::span<const WideTerm> law) override {
                    q_.chart = chart;
                    q_.point = x;
                    q_.away = away;
                    q_.carried = carried;
                    q_.law.assign(law.begin(), law.end());
                    return false;
                }
            private:
                std::vector<front::Weight>& w_;
                ProbeQuestion& q_;
            };

            // Check if lp lies on a convex boundary face of the cell whose outward normal aligns with gn.
            int boundary_face = -1;
            Vec2 boundary_st{};
            Real best_plane = std::max<Real>(2e-3, 1e-3 * static_cast<Real>(scene_radius));
            for (int f = 0; f < static_cast<int>(cell.geometry.faces.size()); ++f) {
                const FaceGeometry& fg = cell.geometry.faces[static_cast<size_t>(f)];
                const Vec3 fn = fg.normal();
                if (dot(ln, fn) < Real(0.85)) continue;
                const Real d = std::fabs(dot(lp - fg.origin, fn));
                if (d < best_plane) {
                    best_plane = d;
                    boundary_face = f;
                    boundary_st = fg.coords(lp);
                }
            }

            auto try_probe = [&](bool use_enter, int face_idx, Vec2 st, Colour& rad) -> bool {
                Line line{};
                line.carries = Line::Carries::RADIANCE;
                line.weight = {1, 1, 1};
                line.rows = true;
                line.direction = -1.0 * ln;
                line.key = key;
                if (use_enter && face_idx >= 0) {
                    line.start = Line::Start::ENTER;
                    line.face = face_idx;
                    line.st = st;
                } else {
                    line.start = Line::Start::INSIDE;
                    line.origin = lp + probe_eps * ln;
                }
                std::vector<front::Weight> weights;
                ProbeQuestion q;
                ProbeReceiver notes(weights, q);
                const Answer a = cell.rays.answer(line, notes);
                if (a.kind != Answer::Kind::EVENT) return false;
                ReadStats st_dummy;
                if (q.chart >= 0 && scattered.takes_questions(ci)) {
                    const front::Scattered::Question sq{ci, q.chart, q.point, q.away, q.carried, q.law};
                    if (scattered.answer(sq, &rad, st_dummy)) {
                        return true;
                    }
                }
                if (!weights.empty()) {
                    if (scattered.read(ci, weights, a.point, a.flight_directional_row, &rad, st_dummy)) {
                        return true;
                    }
                }
                return false;
            };

            if (boundary_face >= 0) {
                if (try_probe(true, boundary_face, boundary_st, out_radiance)) return true;
            }
            if (try_probe(false, -1, {}, out_radiance)) return true;
            if (boundary_face < 0) {
                // Fallback: try any face facing along gn in case lp is slightly on/outside boundary.
                for (int f = 0; f < static_cast<int>(cell.geometry.faces.size()); ++f) {
                    const FaceGeometry& fg = cell.geometry.faces[static_cast<size_t>(f)];
                    if (dot(ln, fg.normal()) > Real(0.5)) {
                        if (try_probe(true, f, fg.coords(lp), out_radiance)) return true;
                    }
                }
            }
            return false;
        }

        struct alignas(16) FlightPushConstants {
            GpuCamera cam;
            uint32_t g;
            uint32_t reps;
            uint32_t max_sharp_bounces;
            uint32_t flags;  // bit 0: complement, bit 1: spatial_cal, bit 2: spot_shadow_cull, bit 3: cell_light_mask
            uint32_t stream_lo;
            uint32_t stream_hi;
            uint32_t spot_shadow_count;
            uint32_t cell_mask_count;
        };
        static_assert(sizeof(FlightPushConstants) == 112, "FlightPushConstants must fit within 128B and match GLSL");

        struct RawSample {
            Vec3f pos;
            Vec3f irr;
            float area;
        };

        std::vector<VkDescriptorSetLayoutBinding> make_flight_bindings() {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            bindings.reserve(33);
            auto add = [&](uint32_t idx, VkDescriptorType type) {
                VkDescriptorSetLayoutBinding b{};
                b.binding = idx;
                b.descriptorType = type;
                b.descriptorCount = 1;
                b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                bindings.push_back(b);
            };
            add(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
            add(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            for (uint32_t b = 2; b <= 24; ++b) {
                add(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            }
            add(25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            add(26, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            add(27, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            for (uint32_t b = 28; b <= 32; ++b) {
                add(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            }
            return bindings;
        }

        void cmd_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                         VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        // Builds a per-cell adaptive 3D uniform grid (<=512 voxels/cell, dim 1 along thin wall axes)
        // accelerating lookup_complement_irradiance. Each patch is inserted into every voxel whose
        // closed AABB overlaps [centroid - 3r, centroid + 3r], with ascending patch index order so
        // contributing patches and their summation order match the full linear scan bit-for-bit.
        void build_patch_grid(const std::vector<GpuCellFieldRange>& cell_ranges,
                              const std::vector<GpuPatchField>& patches,
                              std::vector<GpuCellGridDesc>& grid_descs,
                              std::vector<uint32_t>& grid_voxel_ptr,
                              std::vector<uint32_t>& grid_patch_idx) {
            const uint32_t num_cells = static_cast<uint32_t>(cell_ranges.size());
            grid_descs.assign(num_cells, GpuCellGridDesc{{0.0f, 0.0f, 0.0f, 1.0f},
                                                        {1.0f, 1.0f, 0.0f, 0.0f},
                                                        {0u, 0u, 0u, 0u}});
            grid_voxel_ptr.clear();
            grid_patch_idx.clear();
            grid_voxel_ptr.push_back(0u);

            for (uint32_t c = 0; c < num_cells; ++c) {
                const uint32_t pb = cell_ranges[c].patch_begin;
                const uint32_t pc = cell_ranges[c].patch_count;
                const uint32_t cell_voxel_base = static_cast<uint32_t>(grid_voxel_ptr.size() - 1u);
                if (pc == 0u || cell_ranges[c].has_complement == 0u) {
                    grid_descs[c].dims_cell_offset[3] = cell_voxel_base;
                    continue;
                }

                double lo[3] = {std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::infinity()};
                double hi[3] = {-std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity()};
                double cm_lo[3] = {lo[0], lo[1], lo[2]};
                double cm_hi[3] = {hi[0], hi[1], hi[2]};
                for (uint32_t p = pb; p < pb + pc; ++p) {
                    const GpuPatchField& pf = patches[p];
                    const double r3 = 3.0 * static_cast<double>(pf.radius);
                    for (int a = 0; a < 3; ++a) {
                        const double x = static_cast<double>(pf.centroid[a]);
                        cm_lo[a] = std::min(cm_lo[a], x);
                        cm_hi[a] = std::max(cm_hi[a], x);
                        lo[a] = std::min(lo[a], x - r3);
                        hi[a] = std::max(hi[a], x + r3);
                    }
                }

                double max_cs = 1e-6;
                double cs[3];
                for (int a = 0; a < 3; ++a) {
                    cs[a] = std::max<double>(0.0, cm_hi[a] - cm_lo[a]);
                    max_cs = std::max(max_cs, cs[a]);
                    const double pad = std::max<double>(1e-4, 1e-4 * (hi[a] - lo[a]));
                    lo[a] -= pad;
                    hi[a] += pad;
                    if (hi[a] - lo[a] < 1e-3) {
                        const double mid = 0.5 * (lo[a] + hi[a]);
                        lo[a] = mid - 5e-4;
                        hi[a] = mid + 5e-4;
                    }
                }

                uint32_t dims[3];
                for (int a = 0; a < 3; ++a) {
                    if (cs[a] <= 0.02 * max_cs || cs[a] < 1e-5) {
                        dims[a] = 1u;
                    } else {
                        const int d = static_cast<int>(std::ceil(16.0 * cs[a] / max_cs));
                        dims[a] = static_cast<uint32_t>(std::clamp(d, 4, 16));
                    }
                }
                auto voxel_count = [&]() -> uint64_t {
                    return static_cast<uint64_t>(dims[0]) * dims[1] * dims[2];
                };
                while (voxel_count() > 512u) {
                    int best = -1;
                    for (int a = 0; a < 3; ++a) {
                        if (dims[a] > 4u && (best < 0 || dims[a] > dims[best])) best = a;
                    }
                    if (best >= 0) {
                        dims[best] = std::max<uint32_t>(4u, dims[best] / 2u);
                        continue;
                    }
                    for (int a = 0; a < 3; ++a) {
                        if (dims[a] > 1u && (best < 0 || dims[a] > dims[best])) best = a;
                    }
                    if (best < 0) break;
                    dims[best] = 1u;
                }

                float origin_f[3], inv_step_f[3], margin_f[3];
                for (int a = 0; a < 3; ++a) {
                    origin_f[a] = static_cast<float>(lo[a]);
                    const double step_d = (hi[a] - lo[a]) / static_cast<double>(dims[a]);
                    const float step_f = static_cast<float>(step_d);
                    inv_step_f[a] = 1.0f / step_f;
                    margin_f[a] = 0.02f * step_f;
                }

                GpuCellGridDesc gd{};
                gd.origin_inv_dx[0] = origin_f[0];
                gd.origin_inv_dx[1] = origin_f[1];
                gd.origin_inv_dx[2] = origin_f[2];
                gd.origin_inv_dx[3] = inv_step_f[0];
                gd.inv_dy_inv_dz_pad[0] = inv_step_f[1];
                gd.inv_dy_inv_dz_pad[1] = inv_step_f[2];
                gd.inv_dy_inv_dz_pad[2] = 0.0f;
                gd.inv_dy_inv_dz_pad[3] = 0.0f;
                gd.dims_cell_offset[0] = dims[0];
                gd.dims_cell_offset[1] = dims[1];
                gd.dims_cell_offset[2] = dims[2];
                gd.dims_cell_offset[3] = cell_voxel_base;
                grid_descs[c] = gd;

                const uint32_t nv = dims[0] * dims[1] * dims[2];
                std::vector<std::vector<uint32_t>> cell_lists(nv);
                for (uint32_t p = pb; p < pb + pc; ++p) {
                    const GpuPatchField& pf = patches[p];
                    int cmin[3], cmax[3];
                    for (int a = 0; a < 3; ++a) {
                        const double r3 = 3.0 * static_cast<double>(pf.radius);
                        const float blo = static_cast<float>(static_cast<double>(pf.centroid[a]) - r3) - margin_f[a];
                        const float bhi = static_cast<float>(static_cast<double>(pf.centroid[a]) + r3) + margin_f[a];
                        const int i0 = static_cast<int>(std::floor((blo - origin_f[a]) * inv_step_f[a]));
                        const int i1 = static_cast<int>(std::floor((bhi - origin_f[a]) * inv_step_f[a]));
                        const int lim = static_cast<int>(dims[a]) - 1;
                        cmin[a] = std::clamp(i0, 0, lim);
                        cmax[a] = std::clamp(i1, 0, lim);
                        if (cmin[a] > cmax[a]) cmin[a] = cmax[a];
                    }
                    for (int iz = cmin[2]; iz <= cmax[2]; ++iz) {
                        for (int iy = cmin[1]; iy <= cmax[1]; ++iy) {
                            for (int ix = cmin[0]; ix <= cmax[0]; ++ix) {
                                const uint32_t v = (static_cast<uint32_t>(iz) * dims[1] +
                                                    static_cast<uint32_t>(iy)) * dims[0] + static_cast<uint32_t>(ix);
                                cell_lists[v].push_back(p);
                            }
                        }
                    }
                }

                for (uint32_t v = 0; v < nv; ++v) {
                    for (uint32_t p : cell_lists[v]) {
                        grid_patch_idx.push_back(p);
                    }
                    grid_voxel_ptr.push_back(static_cast<uint32_t>(grid_patch_idx.size()));
                }
            }

            // Guarantee at least one dummy voxel so grid_voxel_ptr[v + 1] is always in-bounds.
            if (grid_voxel_ptr.size() < 2u) {
                grid_voxel_ptr.push_back(0u);
            }
        }

    }  // namespace

    GpuFlightField upload_flight_field(const VkContext& ctx, const Scene& scene, const Carrier& carrier,
                                       const AssembledScene& /*assembled*/, const FieldSolution& solution,
                                       const front::Complement* complement, const GpuScene& gpu_scene,
                                       const Reader* calibration_reader) {
        GpuFlightField out{};

        const uint32_t num_cells =
            std::max<uint32_t>(static_cast<uint32_t>(carrier.count()), gpu_scene.info.cell_count);
        const uint32_t num_tris = gpu_scene.info.triangle_count;
        const float scene_radius = gpu_scene.info.scene_radius > 0.0f ? gpu_scene.info.scene_radius : 1.0f;
        // SurfaceDatum points lie directly on their owning triangles; keep tolerance tight so thin slabs
        // (e.g. 4 cm walls) never cross-match opposite faces.
        const float match_tol2 = (5.0e-4f * scene_radius) * (5.0e-4f * scene_radius);

        std::vector<GpuCellFieldRange> cell_ranges(std::max<uint32_t>(num_cells, 1u), GpuCellFieldRange{0, 0, 0, 0});
        std::vector<GpuPatchField> patches;
        std::vector<std::array<float, 4>> tri_field(std::max<uint32_t>(num_tris, 1u), {0.0f, 0.0f, 0.0f, 0.0f});

        std::vector<Vec3f> tri_irr_sum(num_tris);
        std::vector<float> tri_area_sum(num_tris, 0.0f);

        // Pre-index host triangles per cell for fast datum -> triangle association.
        std::vector<std::vector<uint32_t>> tris_by_cell(std::max<uint32_t>(num_cells, 1u));
        for (uint32_t t = 0; t < num_tris && t < gpu_scene.host_tri_meta.size(); ++t) {
            const int32_t c = gpu_scene.host_tri_meta[t].cell;
            if (c >= 0 && static_cast<uint32_t>(c) < tris_by_cell.size()) {
                tris_by_cell[static_cast<uint32_t>(c)].push_back(t);
            }
        }

        const std::vector<Colour> empty_mean;
        const std::vector<char> empty_open;
        std::unique_ptr<front::Scattered> scattered_eval;
        if (complement != nullptr) {
            scattered_eval = std::make_unique<front::Scattered>(carrier, *complement);
        }

        for (int ci = 0; ci < carrier.count(); ++ci) {
            const auto c = static_cast<uint32_t>(ci);
            const UnifiedCell& cell = carrier.cell(ci);
            const Abilities& ab = cell.abilities;

            const std::vector<Colour>* arriving = nullptr;
            const std::vector<Colour>* slopes = nullptr;
            const std::vector<char>* open = &empty_open;
            bool has_complement = false;

            if (complement != nullptr && c < complement->cells.size() && complement->cells[c].given &&
                !complement->cells[c].arriving.empty()) {
                arriving = &complement->cells[c].arriving;
                slopes = &complement->cells[c].slopes;
                open = &complement->cells[c].open;
                has_complement = true;
            } else if (c < solution.products.size()) {
                const auto& prods = solution.products[c];
                auto it_a = prods.find("scattered_arrival");
                auto it_s = prods.find("scattered_slopes");
                if (it_a != prods.end() && !it_a->second.empty() && it_s != prods.end() &&
                    it_s->second.size() == 2 * it_a->second.size()) {
                    arriving = &it_a->second;
                    slopes = &it_s->second;
                    has_complement = true;
                } else {
                    it_a = prods.find("arrival_field");
                    it_s = prods.find("slopes");
                    if (it_a != prods.end() && !it_a->second.empty() && it_s != prods.end() &&
                        it_s->second.size() == 2 * it_a->second.size()) {
                        arriving = &it_a->second;
                        slopes = &it_s->second;
                        has_complement = true;
                    }
                }
            }

            const uint32_t patch_begin = static_cast<uint32_t>(patches.size());
            if (!has_complement || !ab.has(Ability::SURFACE_CUBATURE) || !ab.surface_cubature ||
                arriving == nullptr || slopes == nullptr) {
                cell_ranges[c] = {patch_begin, 0u, 0u, 0u};
                continue;
            }

            std::vector<SurfaceChart> charts = ab.surface_cubature(*arriving, *slopes, empty_mean, *open);
            const auto& cell_tris = c < tris_by_cell.size() ? tris_by_cell[c] : std::vector<uint32_t>{};
            const float match_tol = std::sqrt(match_tol2);

            // Build a cell-local BoxTree over triangle AABBs for O(log M) datum -> triangle lookup.
            std::vector<Box3> tri_boxes;
            tri_boxes.reserve(cell_tris.size());
            for (uint32_t t : cell_tris) {
                const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[t];
                Box3 b;
                b.lo = {std::min({tm.p0[0], tm.p1[0], tm.p2[0]}), std::min({tm.p0[1], tm.p1[1], tm.p2[1]}),
                        std::min({tm.p0[2], tm.p1[2], tm.p2[2]})};
                b.hi = {std::max({tm.p0[0], tm.p1[0], tm.p2[0]}), std::max({tm.p0[1], tm.p1[1], tm.p2[1]}),
                        std::max({tm.p0[2], tm.p1[2], tm.p2[2]})};
                tri_boxes.push_back(b);
            }
            const BoxTree tri_tree(std::move(tri_boxes));

            // Group cubature samples by (chart.id, support_key) into compact GPU patches.
            struct PatchAccum {
                Vec3f pos_sum{};
                Vec3f irr_sum{};
                Vec3f nrm_sum{};
                float area_sum = 0.0f;
                std::vector<RawSample> samples;
            };
            std::map<std::pair<int, int>, PatchAccum> grouped;

            for (const SurfaceChart& ch : charts) {
                for (const SurfaceDatum& pt : ch.points) {
                    const float a = static_cast<float>(pt.area);
                    if (!(a > 0.0f)) continue;
                    // SurfaceDatum positions are in the cell's local frame; transform to world space.
                    const Vec3 wp = cell.placement.to_world(pt.position);
                    const Vec3f pos{static_cast<float>(wp.x), static_cast<float>(wp.y),
                                    static_cast<float>(wp.z)};
                    const Vec3f irr{std::max(0.0f, static_cast<float>(pt.irradiance.x)),
                                    std::max(0.0f, static_cast<float>(pt.irradiance.y)),
                                    std::max(0.0f, static_cast<float>(pt.irradiance.z))};
                    if (!std::isfinite(irr.x + irr.y + irr.z)) continue;

                    // Find owning triangle in this cell via BoxTree within match_tol.
                    uint32_t best_tri = UINT32_MAX;
                    float best_d2 = match_tol2;
                    auto box_hits = [&](const Box3& b) {
                        return pos.x >= b.lo.x - match_tol && pos.x <= b.hi.x + match_tol &&
                               pos.y >= b.lo.y - match_tol && pos.y <= b.hi.y + match_tol &&
                               pos.z >= b.lo.z - match_tol && pos.z <= b.hi.z + match_tol;
                    };
                    tri_tree.any(box_hits, [&](int local_idx) {
                        const uint32_t t = cell_tris[static_cast<size_t>(local_idx)];
                        const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[t];
                        const Vec3f p0{tm.p0[0], tm.p0[1], tm.p0[2]};
                        const Vec3f p1{tm.p1[0], tm.p1[1], tm.p1[2]};
                        const Vec3f p2{tm.p2[0], tm.p2[1], tm.p2[2]};
                        const float d2 = point_triangle_dist2(pos, p0, p1, p2);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_tri = t;
                        }
                        return best_d2 <= 1.0e-12f;
                    });

                    auto& acc = grouped[{ch.id, pt.support_key}];
                    acc.pos_sum = acc.pos_sum + a * pos;
                    acc.irr_sum = acc.irr_sum + a * irr;
                    acc.area_sum += a;
                    acc.samples.push_back({pos, irr, a});

                    if (best_tri != UINT32_MAX && best_d2 <= match_tol2) {
                        const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[best_tri];
                        const Vec3f gn{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                        acc.nrm_sum = acc.nrm_sum + a * gn;
                        tri_irr_sum[best_tri] = tri_irr_sum[best_tri] + a * irr;
                        tri_area_sum[best_tri] += a;
                    }
                }
            }

            constexpr float kPi = 3.14159265358979323846f;
            for (const auto& [key, acc] : grouped) {
                if (!(acc.area_sum > 0.0f)) continue;
                const float inv_a = 1.0f / acc.area_sum;
                const Vec3f centroid = inv_a * acc.pos_sum;
                const Vec3f mean_irr = inv_a * acc.irr_sum;
                const float radius = std::max(std::sqrt(acc.area_sum / kPi), 1.0e-4f * scene_radius);

                Vec3f nrm = len2(acc.nrm_sum) > 1.0e-12f ? normalize3(acc.nrm_sum) : Vec3f{0.0f, 1.0f, 0.0f};
                Vec3f u_axis{}, v_axis{};
                make_ortho_basis(nrm, u_axis, v_axis);

                // Fit bounded linear slopes over the patch's cubature points.
                Vec3f slope_u{}, slope_v{};
                if (acc.samples.size() >= 3) {
                    float suu = 0.0f, svv = 0.0f;
                    Vec3f r_u{}, r_v{};
                    for (const RawSample& s : acc.samples) {
                        const Vec3f d = s.pos - centroid;
                        const float du = dot3(d, u_axis);
                        const float dv = dot3(d, v_axis);
                        const Vec3f di = s.irr - mean_irr;
                        suu += s.area * du * du;
                        svv += s.area * dv * dv;
                        r_u = r_u + (s.area * du) * di;
                        r_v = r_v + (s.area * dv) * di;
                    }
                    const float min_var = 1.0e-6f * acc.area_sum * radius * radius;
                    if (suu > min_var) slope_u = (1.0f / suu) * r_u;
                    if (svv > min_var) slope_v = (1.0f / svv) * r_v;

                    // Clamp slope contribution at patch radius to <= 50% of mean_irr to prevent overshoot.
                    auto clamp_slope = [&](float& sl, float mean_val) {
                        const float lim = 0.5f * mean_val / radius;
                        sl = std::clamp(sl, -lim, lim);
                    };
                    clamp_slope(slope_u.x, mean_irr.x);
                    clamp_slope(slope_u.y, mean_irr.y);
                    clamp_slope(slope_u.z, mean_irr.z);
                    clamp_slope(slope_v.x, mean_irr.x);
                    clamp_slope(slope_v.y, mean_irr.y);
                    clamp_slope(slope_v.z, mean_irr.z);
                }

                GpuPatchField pf{};
                pf.centroid[0] = centroid.x;
                pf.centroid[1] = centroid.y;
                pf.centroid[2] = centroid.z;
                pf.radius = radius;
                pf.normal[0] = nrm.x;
                pf.normal[1] = nrm.y;
                pf.normal[2] = nrm.z;
                pf.area = acc.area_sum;
                pf.u_axis[0] = u_axis.x;
                pf.u_axis[1] = u_axis.y;
                pf.u_axis[2] = u_axis.z;
                pf.v_axis[0] = v_axis.x;
                pf.v_axis[1] = v_axis.y;
                pf.v_axis[2] = v_axis.z;
                pf.irradiance[0] = mean_irr.x;
                pf.irradiance[1] = mean_irr.y;
                pf.irradiance[2] = mean_irr.z;
                pf.slope_u[0] = slope_u.x;
                pf.slope_u[1] = slope_u.y;
                pf.slope_u[2] = slope_u.z;
                pf.slope_v[0] = slope_v.x;
                pf.slope_v[1] = slope_v.y;
                pf.slope_v[2] = slope_v.z;
                patches.push_back(pf);
            }

            // Pass 2: Directional, smooth-normal, textured, normal-mapped, and rough surfaces (!p.uniform)
            // are skipped by uniform surface_cubature(). Sample Pluma's exact front::Scattered
            // (DirectionalProjection + complement arriving/leaving) across uncovered cell triangles
            // so walls, floors, furniture, and curved spheres receive exact complementary indirect light.
            if (scattered_eval != nullptr && complement != nullptr && c < complement->cells.size() &&
                complement->cells[c].given && cell.rays.present()) {
                std::vector<uint32_t> uncovered;
                uncovered.reserve(cell_tris.size());
                Vec3f u_lo{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::infinity()};
                Vec3f u_hi{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()};
                for (uint32_t t : cell_tris) {
                    if (tri_area_sum[t] > 0.0f) continue;
                    const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[t];
                    const Material& mat = scene.materials[static_cast<size_t>(tm.material)];
                    if (mat.mirror || is_smooth_dielectric(mat)) continue;
                    uncovered.push_back(t);
                    const Vec3f tc{(tm.p0[0] + tm.p1[0] + tm.p2[0]) / 3.0f,
                                   (tm.p0[1] + tm.p1[1] + tm.p2[1]) / 3.0f,
                                   (tm.p0[2] + tm.p1[2] + tm.p2[2]) / 3.0f};
                    u_lo.x = std::min(u_lo.x, tc.x);
                    u_lo.y = std::min(u_lo.y, tc.y);
                    u_lo.z = std::min(u_lo.z, tc.z);
                    u_hi.x = std::max(u_hi.x, tc.x);
                    u_hi.y = std::max(u_hi.y, tc.y);
                    u_hi.z = std::max(u_hi.z, tc.z);
                }

                if (!uncovered.empty()) {
                    const float cell_ext =
                        std::max({u_hi.x - u_lo.x, u_hi.y - u_lo.y, u_hi.z - u_lo.z, 0.05f});
                    const float voxel_step = std::clamp(0.18f * cell_ext, 0.06f, 0.35f);
                    const float inv_voxel = 1.0f / voxel_step;

                    auto emit_dir_patch = [&](Vec3f pos, Vec3f gn, float area, uint32_t rep_tri, Vec3 bary,
                                              const std::vector<uint32_t>* cluster_tris) {
                        const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[rep_tri];
                        const Material& mat = scene.materials[static_cast<size_t>(tm.material)];
                        Colour rad{};
                        const uint64_t key =
                            0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(c) << 32) ^ static_cast<uint64_t>(patches.size());
                        if (!probe_cell_scattered(cell, ci, *scattered_eval, pos, gn, scene_radius, key, rad)) {
                            return;
                        }
                        if (!std::isfinite(rad.x + rad.y + rad.z)) return;
                        const Vec3f dh = host_dh_albedo_normal(scene, tm.orig_tri_idx, bary, mat);
                        Vec3f eff_irr{};
                        eff_irr.x = dh.x > 1e-3f ? kPi * std::max(0.0f, static_cast<float>(rad.x)) / dh.x : 0.0f;
                        eff_irr.y = dh.y > 1e-3f ? kPi * std::max(0.0f, static_cast<float>(rad.y)) / dh.y : 0.0f;
                        eff_irr.z = dh.z > 1e-3f ? kPi * std::max(0.0f, static_cast<float>(rad.z)) / dh.z : 0.0f;
                        if (!std::isfinite(eff_irr.x + eff_irr.y + eff_irr.z)) return;

                        Vec3f u_axis{}, v_axis{};
                        make_ortho_basis(gn, u_axis, v_axis);
                        const float radius = std::max(std::sqrt(std::max(area, 1e-6f) / kPi), 0.02f * cell_ext);

                        GpuPatchField pf{};
                        pf.centroid[0] = pos.x;
                        pf.centroid[1] = pos.y;
                        pf.centroid[2] = pos.z;
                        pf.radius = radius;
                        pf.normal[0] = gn.x;
                        pf.normal[1] = gn.y;
                        pf.normal[2] = gn.z;
                        pf.area = area;
                        pf.u_axis[0] = u_axis.x;
                        pf.u_axis[1] = u_axis.y;
                        pf.u_axis[2] = u_axis.z;
                        pf.v_axis[0] = v_axis.x;
                        pf.v_axis[1] = v_axis.y;
                        pf.v_axis[2] = v_axis.z;
                        pf.irradiance[0] = eff_irr.x;
                        pf.irradiance[1] = eff_irr.y;
                        pf.irradiance[2] = eff_irr.z;
                        patches.push_back(pf);

                        if (cluster_tris != nullptr) {
                            for (uint32_t ct : *cluster_tris) {
                                const float ta = std::max(gpu_scene.host_tri_meta[ct].area, 1e-7f);
                                tri_irr_sum[ct] = tri_irr_sum[ct] + ta * eff_irr;
                                tri_area_sum[ct] += ta;
                            }
                        } else {
                            tri_irr_sum[rep_tri] = tri_irr_sum[rep_tri] + area * eff_irr;
                            tri_area_sum[rep_tri] += area;
                        }
                    };

                    struct SmallCluster {
                        Vec3f pos_sum{};
                        Vec3f nrm_sum{};
                        float area_sum = 0.0f;
                        uint32_t best_tri = UINT32_MAX;
                        float best_area = -1.0f;
                        std::vector<uint32_t> tris;
                    };
                    using ClusterKey = std::tuple<int, int, int, int, int, int>;
                    std::map<ClusterKey, SmallCluster> small_clusters;

                    for (uint32_t t : uncovered) {
                        const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[t];
                        const Vec3f p0{tm.p0[0], tm.p0[1], tm.p0[2]};
                        const Vec3f p1{tm.p1[0], tm.p1[1], tm.p1[2]};
                        const Vec3f p2{tm.p2[0], tm.p2[1], tm.p2[2]};
                        const Vec3f gn{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                        const float area = tm.area;

                        if (area > 0.04f) {
                            // Subdivide large planar surfaces (walls, floor, bench, crates) into a
                            // compact S x S barycentric grid of spatial patches (~32-50 patches per wall).
                            const int S = std::clamp(static_cast<int>(std::ceil(std::sqrt(area / 0.45f))), 2, 5);
                            const float inv_s = 1.0f / static_cast<float>(S);
                            const float sub_area = area / static_cast<float>(S * S);
                            for (int i = 0; i < S; ++i) {
                                for (int j = 0; i + j < S; ++j) {
                                    // Lower sub-triangle centroid.
                                    {
                                        const float b1 = (static_cast<float>(i) + 1.0f / 3.0f) * inv_s;
                                        const float b2 = (static_cast<float>(j) + 1.0f / 3.0f) * inv_s;
                                        const float b0 = 1.0f - b1 - b2;
                                        const Vec3f sp = b0 * p0 + b1 * p1 + b2 * p2;
                                        emit_dir_patch(sp, gn, sub_area, t, Vec3{b0, b1, b2}, nullptr);
                                    }
                                    // Upper sub-triangle centroid.
                                    if (i + j + 1 < S) {
                                        const float b1 = (static_cast<float>(i) + 2.0f / 3.0f) * inv_s;
                                        const float b2 = (static_cast<float>(j) + 2.0f / 3.0f) * inv_s;
                                        const float b0 = 1.0f - b1 - b2;
                                        const Vec3f sp = b0 * p0 + b1 * p1 + b2 * p2;
                                        emit_dir_patch(sp, gn, sub_area, t, Vec3{b0, b1, b2}, nullptr);
                                    }
                                }
                            }
                        } else {
                            // Cluster small mesh triangles (spheres, stools, pots, tools) by spatial voxel + normal.
                            const Vec3f tc = (1.0f / 3.0f) * (p0 + p1 + p2);
                            const ClusterKey ck{
                                static_cast<int>(std::floor((tc.x - u_lo.x) * inv_voxel)),
                                static_cast<int>(std::floor((tc.y - u_lo.y) * inv_voxel)),
                                static_cast<int>(std::floor((tc.z - u_lo.z) * inv_voxel)),
                                static_cast<int>(std::lround(gn.x * 2.0f)),
                                static_cast<int>(std::lround(gn.y * 2.0f)),
                                static_cast<int>(std::lround(gn.z * 2.0f)),
                            };
                            auto& cl = small_clusters[ck];
                            const float w = std::max(area, 1e-7f);
                            cl.pos_sum = cl.pos_sum + w * tc;
                            cl.nrm_sum = cl.nrm_sum + w * gn;
                            cl.area_sum += w;
                            cl.tris.push_back(t);
                            if (area > cl.best_area) {
                                cl.best_area = area;
                                cl.best_tri = t;
                            }
                        }
                    }

                    for (const auto& [ck, cl] : small_clusters) {
                        if (cl.best_tri == UINT32_MAX || !(cl.area_sum > 0.0f)) continue;
                        const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[cl.best_tri];
                        const Vec3f rep_pos{(tm.p0[0] + tm.p1[0] + tm.p2[0]) / 3.0f,
                                            (tm.p0[1] + tm.p1[1] + tm.p2[1]) / 3.0f,
                                            (tm.p0[2] + tm.p1[2] + tm.p2[2]) / 3.0f};
                        const Vec3f rep_gn{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                        emit_dir_patch(rep_pos, rep_gn, cl.area_sum, cl.best_tri,
                                       Vec3{Real(1.0 / 3.0), Real(1.0 / 3.0), Real(1.0 / 3.0)}, &cl.tris);
                    }
                }
            }

            const uint32_t patch_count = static_cast<uint32_t>(patches.size()) - patch_begin;
            cell_ranges[c] = {patch_begin, patch_count, patch_count > 0 ? 1u : 0u, 0u};

            // Populate per-triangle fallback field irradiance for all triangles in cell c.
            for (uint32_t t : cell_tris) {
                if (tri_area_sum[t] > 0.0f) {
                    const float inv_a = 1.0f / tri_area_sum[t];
                    tri_field[t] = {tri_irr_sum[t].x * inv_a, tri_irr_sum[t].y * inv_a, tri_irr_sum[t].z * inv_a, 1.0f};
                } else if (patch_count > 0) {
                    const GpuTriangleMeta& tm = gpu_scene.host_tri_meta[t];
                    const Vec3f tc{(tm.p0[0] + tm.p1[0] + tm.p2[0]) / 3.0f, (tm.p0[1] + tm.p1[1] + tm.p2[1]) / 3.0f,
                                   (tm.p0[2] + tm.p1[2] + tm.p2[2]) / 3.0f};
                    const Vec3f tn{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                    uint32_t best_same = UINT32_MAX;
                    float best_same_d2 = std::numeric_limits<float>::infinity();
                    uint32_t best_any = UINT32_MAX;
                    float best_any_d2 = std::numeric_limits<float>::infinity();
                    for (uint32_t p = patch_begin; p < patch_begin + patch_count; ++p) {
                        const GpuPatchField& pf = patches[p];
                        const Vec3f pc{pf.centroid[0], pf.centroid[1], pf.centroid[2]};
                        const Vec3f pn{pf.normal[0], pf.normal[1], pf.normal[2]};
                        const float d2 = len2(tc - pc);
                        if (d2 < best_any_d2) {
                            best_any_d2 = d2;
                            best_any = p;
                        }
                        if (dot3(tn, pn) > 0.4f && d2 < best_same_d2) {
                            best_same_d2 = d2;
                            best_same = p;
                        }
                    }
                    const uint32_t chosen = best_same != UINT32_MAX ? best_same : best_any;
                    if (chosen != UINT32_MAX) {
                        const GpuPatchField& pf = patches[chosen];
                        tri_field[t] = {pf.irradiance[0], pf.irradiance[1], pf.irradiance[2], 1.0f};
                    }
                }
            }
        }

        (void)scene;
        std::vector<GpuCellGridDesc> grid_descs;
        std::vector<uint32_t> grid_voxel_ptr;
        std::vector<uint32_t> grid_patch_idx;
        build_patch_grid(cell_ranges, patches, grid_descs, grid_voxel_ptr, grid_patch_idx);

        std::vector<GpuPatchField> calibrated;
        if (calibration_reader && complement && !complement->nothing_turns) {
            calibrated = patches;
            out.calibrated_count = calibrate_flight_patches(carrier, *calibration_reader, cell_ranges, calibrated);
        }
        out.total_patches = static_cast<uint32_t>(patches.size());
        out.total_grid_voxels = static_cast<uint32_t>(grid_voxel_ptr.size() - 1u);
        out.total_grid_refs = static_cast<uint32_t>(grid_patch_idx.size());
        try {
            out.cell_ranges = ctx.create_device_buffer(cell_ranges, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.patches = ctx.create_device_buffer(patches, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.tri_field_irradiance = ctx.create_device_buffer(tri_field, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.grid_descs = ctx.create_device_buffer(grid_descs, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.grid_voxel_ptr = ctx.create_device_buffer(grid_voxel_ptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.grid_patch_idx = ctx.create_device_buffer(grid_patch_idx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            out.grid_vram_bytes = out.grid_descs.size + out.grid_voxel_ptr.size + out.grid_patch_idx.size;
            out.vram_bytes = out.cell_ranges.size + out.patches.size + out.tri_field_irradiance.size + out.grid_vram_bytes;
            if (out.calibrated_count) {
                out.calibrated_patches = ctx.create_device_buffer(calibrated, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                out.vram_bytes += out.calibrated_patches.size;
            }
        } catch (...) {
            destroy_flight_field(ctx, out);
            throw;
        }
        return out;
    }

    void destroy_flight_field(const VkContext& ctx, GpuFlightField& field) {
        ctx.destroy_buffer(field.cell_ranges);
        ctx.destroy_buffer(field.patches);
        ctx.destroy_buffer(field.calibrated_patches);
        field.calibrated_count = 0;
        ctx.destroy_buffer(field.tri_field_irradiance);
        ctx.destroy_buffer(field.grid_descs);
        ctx.destroy_buffer(field.grid_voxel_ptr);
        ctx.destroy_buffer(field.grid_patch_idx);
        field.total_patches = 0;
        field.total_grid_voxels = 0;
        field.total_grid_refs = 0;
        field.grid_vram_bytes = 0;
        field.vram_bytes = 0;
    }

    FlightReaderGpu::FlightReaderGpu(const VkContext& ctx) : ctx_(&ctx) {
        stats_buf_ = ctx_->create_buffer(8 * sizeof(uint32_t),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        indirect_buf_ = ctx_->create_buffer(12 * sizeof(uint32_t),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const std::array<uint32_t, 4> dummy_zero = {0u, 0u, 0u, 0u};
        dummy_ssbo_ = ctx_->create_device_buffer_from_data(dummy_zero.data(), sizeof(dummy_zero),
                                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        dummy_depth_array_ = ctx_->create_image_2d(1, 1, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT,
                                                   VK_IMAGE_ASPECT_DEPTH_BIT, 1);
        vkDestroyImageView(ctx_->device(), dummy_depth_array_.view, nullptr);
        dummy_depth_array_.view = VK_NULL_HANDLE;
        {
            VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            iv.image = dummy_depth_array_.handle;
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            iv.format = VK_FORMAT_D32_SFLOAT;
            iv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            BOLT_VK_CHECK(vkCreateImageView(ctx_->device(), &iv, nullptr, &dummy_depth_array_.view));

            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST;
            sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxLod = 0.0f;
            BOLT_VK_CHECK(vkCreateSampler(ctx_->device(), &sci, nullptr, &dummy_sampler_));

            ctx_->immediate_submit([&](VkCommandBuffer cmd) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = 0;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = dummy_depth_array_.handle;
                b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b);
            });
        }
        profiler_ = ctx_->create_profiler(8);

        const std::vector<VkDescriptorSetLayoutBinding> main_bindings = make_flight_bindings();
        std::vector<VkDescriptorSetLayoutBinding> prep_bindings(2);
        prep_bindings[0].binding = 19;
        prep_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        prep_bindings[0].descriptorCount = 1;
        prep_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        prep_bindings[1].binding = 24;
        prep_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        prep_bindings[1].descriptorCount = 1;
        prep_bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        try {
            pipe_prepare_ = ctx_->create_compute_pipeline(
                VkContext::shader_path("flight_prepare_indirect.comp.spv"), prep_bindings, sizeof(uint32_t));
        } catch (...) {
            destroy();
            throw;
        }

        VkDescriptorBufferInfo stats_bi{stats_buf_.handle, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo ind_bi{indirect_buf_.handle, 0, VK_WHOLE_SIZE};
        std::array<VkWriteDescriptorSet, 2> writes{};
        for (int i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = pipe_prepare_.desc_set;
            writes[i].dstBinding = i == 0 ? 19u : 24u;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = i == 0 ? &stats_bi : &ind_bi;
        }
        vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    FlightReaderGpu::~FlightReaderGpu() {
        destroy();
    }

    void FlightReaderGpu::destroy() noexcept {
        if (ctx_ == nullptr) return;
        if (ctx_->device() != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(ctx_->device());
        }
        for (auto& p : pipelines_) {
            ctx_->destroy_compute_pipeline(p.diffuse);
            ctx_->destroy_compute_pipeline(p.alpha);
            ctx_->destroy_compute_pipeline(p.metal);
            ctx_->destroy_compute_pipeline(p.sharp);
            ctx_->destroy_compute_pipeline(p.unified);
        }
        ctx_->destroy_compute_pipeline(pipe_prepare_);
        ctx_->destroy_buffer(out_rgb_buf_);
        ctx_->destroy_buffer(queue_buf_);
        ctx_->destroy_buffer(stats_buf_);
        ctx_->destroy_buffer(indirect_buf_);
        ctx_->destroy_buffer(dummy_ssbo_);
        if (dummy_sampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(ctx_->device(), dummy_sampler_, nullptr);
            dummy_sampler_ = VK_NULL_HANDLE;
        }
        ctx_->destroy_image(dummy_depth_array_);
        width_ = 0;
        height_ = 0;
        ctx_ = nullptr;
    }

    void FlightReaderGpu::ensure_buffers(uint32_t width, uint32_t height) {
        if (width_ == width && height_ == height && out_rgb_buf_.handle != VK_NULL_HANDLE &&
            queue_buf_.handle != VK_NULL_HANDLE) {
            return;
        }
        vkDeviceWaitIdle(ctx_->device());
        ctx_->destroy_buffer(out_rgb_buf_);
        ctx_->destroy_buffer(queue_buf_);
        const VkDeviceSize rgb_bytes = static_cast<VkDeviceSize>(width) * height * 3u * sizeof(float);
        const VkDeviceSize queue_bytes =
            3u * static_cast<VkDeviceSize>(std::max<uint32_t>(width * height, 1u)) * sizeof(uint32_t);
        out_rgb_buf_ = ctx_->create_buffer(rgb_bytes,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        queue_buf_ = ctx_->create_buffer(queue_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        width_ = width;
        height_ = height;
    }

    GpuReadResult FlightReaderGpu::read(const GpuScene& scene, const GpuCamera& camera,
                                       const GpuVisibilityBuffer& vis_buf, const GpuFlightField& field,
                                       const GpuReadOptions& options) {
        if (vis_buf.width == 0 || vis_buf.height == 0 || !vis_buf.vis_image) {
            throw std::runtime_error("FlightReaderGpu::read: invalid visibility buffer");
        }
        if (!scene.scene_tlas) {
            throw std::runtime_error("FlightReaderGpu::read: scene_tlas is not built");
        }

        const uint32_t W = vis_buf.width;
        const uint32_t H = vis_buf.height;
        const VkDeviceSize rgb_bytes = static_cast<VkDeviceSize>(W) * H * 3u * sizeof(float);
        if (options.primary_direct && (!options.use_wavefront || !*options.primary_direct ||
                                       options.primary_direct->size < rgb_bytes))
            throw std::invalid_argument("Flight: primary lighting needs wavefront mode and full RGB triples");
        ensure_buffers(W, H);

        const auto* caustics = options.use_unfound_caustics ? options.unfound_caustics : nullptr;
        const bool turned = caustics && !caustics->empty();
        if (turned && (caustics->triangle_count != scene.info.triangle_count || !caustics->triangles ||
                       !caustics->samples || (caustics->place_count && !caustics->places))) {
            throw std::invalid_argument("Flight: invalid caustic buffers for this scene");
        }
        const bool calibrated = options.enable_spatial_calibration && field.calibrated_patches;
        auto update_main_descriptors = [&](VkDescriptorSet dst_set) {
            VkWriteDescriptorSetAccelerationStructureKHR as_info{};
            as_info.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            as_info.accelerationStructureCount = 1;
            as_info.pAccelerationStructures = &scene.scene_tlas.handle;

            VkDescriptorImageInfo vis_img_info{};
            vis_img_info.imageView = vis_buf.vis_image.view;
            vis_img_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            const std::array<const GpuBuffer*, 23> bufs = {
                &scene.info_buf,              // 2
                &scene.tri_meta,              // 3
                &scene.materials,             // 4
                &scene.textures,              // 5
                &scene.texels,                // 6
                &scene.srgb_lut,              // 7
                &scene.rough_tables,          // 8
                &scene.area_lights,           // 9
                &scene.point_lamps,           // 10
                &scene.spot_lamps,            // 11
                &scene.directional_lamps,     // 12
                &scene.sky_rgb,               // 13
                &scene.cell_tri_offset,       // 14
                &field.cell_ranges,           // 15
                calibrated ? &field.calibrated_patches : &field.patches,  // 16
                &field.tri_field_irradiance,  // 17
                &out_rgb_buf_,                // 18
                &stats_buf_,                  // 19
                &field.grid_descs,            // 20
                &field.grid_voxel_ptr,        // 21
                &field.grid_patch_idx,        // 22
                &queue_buf_,                  // 23
                &indirect_buf_,               // 24
            };

            std::array<VkDescriptorBufferInfo, 23> buf_infos{};
            std::array<VkWriteDescriptorSet, 33> writes{};

            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].pNext = &as_info;
            writes[0].dstSet = dst_set;
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = dst_set;
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[1].pImageInfo = &vis_img_info;

            for (size_t i = 0; i < bufs.size(); ++i) {
                buf_infos[i].buffer = bufs[i]->handle;
                buf_infos[i].offset = 0;
                buf_infos[i].range = VK_WHOLE_SIZE;

                writes[2 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[2 + i].dstSet = dst_set;
                writes[2 + i].dstBinding = static_cast<uint32_t>(2 + i);
                writes[2 + i].descriptorCount = 1;
                writes[2 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[2 + i].pBufferInfo = &buf_infos[i];
            }

            const bool has_spot_maps = options.spot_shadow_maps != nullptr && options.spot_shadow_maps->spot_count > 0 &&
                                       options.spot_shadow_maps->desc_buffer.handle != VK_NULL_HANDLE &&
                                       options.spot_shadow_maps->depth_all.view != VK_NULL_HANDLE &&
                                       options.spot_shadow_maps->depth_opaque.view != VK_NULL_HANDLE &&
                                       options.spot_shadow_maps->sampler != VK_NULL_HANDLE;
            const bool has_cell_masks = options.cell_light_mask != nullptr && options.cell_light_mask->cell_count > 0 &&
                                        options.cell_light_mask->mask_buffer.handle != VK_NULL_HANDLE;

            VkDescriptorBufferInfo spot_desc_bi{
                has_spot_maps ? options.spot_shadow_maps->desc_buffer.handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo spot_all_ii{
                has_spot_maps ? options.spot_shadow_maps->sampler : dummy_sampler_,
                has_spot_maps ? options.spot_shadow_maps->depth_all.view : dummy_depth_array_.view,
                VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo spot_opq_ii{
                has_spot_maps ? options.spot_shadow_maps->sampler : dummy_sampler_,
                has_spot_maps ? options.spot_shadow_maps->depth_opaque.view : dummy_depth_array_.view,
                VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo cell_mask_bi{
                has_cell_masks ? options.cell_light_mask->mask_buffer.handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE};

            writes[25].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[25].dstSet = dst_set;
            writes[25].dstBinding = 25;
            writes[25].descriptorCount = 1;
            writes[25].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[25].pBufferInfo = &spot_desc_bi;

            writes[26].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[26].dstSet = dst_set;
            writes[26].dstBinding = 26;
            writes[26].descriptorCount = 1;
            writes[26].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[26].pImageInfo = &spot_all_ii;

            writes[27].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[27].dstSet = dst_set;
            writes[27].dstBinding = 27;
            writes[27].descriptorCount = 1;
            writes[27].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[27].pImageInfo = &spot_opq_ii;

            writes[28].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[28].dstSet = dst_set;
            writes[28].dstBinding = 28;
            writes[28].descriptorCount = 1;
            writes[28].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[28].pBufferInfo = &cell_mask_bi;

            const std::array<VkDescriptorBufferInfo, 3> turned_buffers{{
                {turned ? caustics->triangles.handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE},
                {turned ? caustics->samples.handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE},
                {turned && caustics->place_count ? caustics->places.handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE},
            }};
            for (uint32_t i = 0; i < turned_buffers.size(); ++i) {
                auto& write = writes[29 + i];
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = dst_set;
                write.dstBinding = 29 + i;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write.pBufferInfo = &turned_buffers[i];
            }
            const VkDescriptorBufferInfo primary{
                options.primary_direct ? options.primary_direct->handle : dummy_ssbo_.handle, 0, VK_WHOLE_SIZE};
            writes[32] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst_set, 32, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &primary, nullptr};
            vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        };

        const bool enable_spot_cull = options.use_spot_shadow_cull && options.spot_shadow_maps != nullptr &&
                                      options.spot_shadow_maps->spot_count > 0 &&
                                      options.spot_shadow_maps->desc_buffer.handle != VK_NULL_HANDLE;
        const bool enable_cell_mask = options.use_cell_light_mask && options.cell_light_mask != nullptr &&
                                      options.cell_light_mask->cell_count > 0 &&
                                      options.cell_light_mask->mask_buffer.handle != VK_NULL_HANDLE;

        FlightPushConstants pc{};
        pc.cam = camera;
        pc.cam.width = W;
        pc.cam.height = H;
        pc.g = static_cast<uint32_t>(std::max(1, options.g));
        pc.reps = static_cast<uint32_t>(std::max(1, options.reps));
        pc.max_sharp_bounces = static_cast<uint32_t>(std::max(0, options.max_sharp_bounces));
        const uint32_t split_depth = static_cast<uint32_t>(std::clamp(options.glass_split_depth, 0, 15));
        pc.flags = (options.use_complement ? 1u : 0u) | (calibrated ? 2u : 0u) |
                   (enable_spot_cull ? 4u : 0u) | (enable_cell_mask ? 8u : 0u) | (split_depth << 8u) |
                   (options.primary_direct ? 16u : 0u) | (turned ? caustics->place_draws << 16u : 0u);
        pc.stream_lo = static_cast<uint32_t>(options.stream & 0xFFFFFFFFull);
        pc.stream_hi = static_cast<uint32_t>((options.stream >> 32) & 0xFFFFFFFFull);
        pc.spot_shadow_count = enable_spot_cull ? options.spot_shadow_maps->spot_count : 0u;
        pc.cell_mask_count = enable_cell_mask ? options.cell_light_mask->cell_count : 0u;

        const bool use_wf = options.use_wavefront;
        // Specialize once per path. In particular the null path has no caustic branch or buffer loads.
        const uint32_t mode = !turned ? 0u : (caustics->per_hit ? 2u : 1u);
        auto& pipes = pipelines_[mode];
        if (use_wf ? !pipes.sharp.pipeline : !pipes.unified.pipeline) {
            const auto bindings = make_flight_bindings();
            const VkSpecializationMapEntry entry{0, 0, sizeof(mode)};
            const VkSpecializationInfo spec{1, &entry, sizeof(mode), &mode};
            const auto create = [&](ComputePipeline& pipe, const char* name) {
                if (!pipe.pipeline) {
                    pipe = ctx_->create_compute_pipeline(VkContext::shader_path(name), bindings,
                                                         sizeof(FlightPushConstants), &spec);
                }
            };
            if (use_wf) {
                create(pipes.diffuse, "flight_diffuse.comp.spv");
                create(pipes.alpha, "flight_wf_alpha.comp.spv");
                create(pipes.metal, "flight_wf_metal.comp.spv");
                create(pipes.sharp, "flight_wf_sharp.comp.spv");
            } else {
                create(pipes.unified, "flight_read.comp.spv");
            }
        }
        const ComputePipeline& pipe_pass1 = use_wf ? pipes.diffuse : pipes.unified;
        update_main_descriptors(pipe_pass1.desc_set);
        if (use_wf) {
            update_main_descriptors(pipes.alpha.desc_set);
            update_main_descriptors(pipes.metal.desc_set);
            update_main_descriptors(pipes.sharp.desc_set);
        }

        TimestampProfiler& prof = profiler_;
        ctx_->immediate_submit([&](VkCommandBuffer cmd) {
            prof.reset(cmd);
            const uint32_t s_total = prof.begin(cmd, "flight_total", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);

            vkCmdFillBuffer(cmd, stats_buf_.handle, 0, 8 * sizeof(uint32_t), 0u);
            if (use_wf) {
                vkCmdFillBuffer(cmd, indirect_buf_.handle, 0, 12 * sizeof(uint32_t), 0u);
            }
            cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);

            const uint32_t s_pass1 = prof.begin(cmd, "diffuse", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pass1.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pass1.layout, 0, 1,
                                    &pipe_pass1.desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipe_pass1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (W + 7u) / 8u, (H + 7u) / 8u, 1u);
            prof.end(cmd, s_pass1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            uint32_t s_wf = 0, s_alpha = 0, s_metal = 0, s_sharp = 0;
            if (use_wf) {
                s_wf = prof.begin(cmd, "wavefront", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

                // Pass 1 -> Prepare(Q0, Q1)
                cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prepare_.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prepare_.layout, 0, 1,
                                        &pipe_prepare_.desc_set, 0, nullptr);
                uint32_t prep_mode = 0u;
                vkCmdPushConstants(cmd, pipe_prepare_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep_mode), &prep_mode);
                vkCmdDispatch(cmd, 1u, 1u, 1u);

                // Prepare(Q0, Q1) -> DispatchIndirect Q0 (+ Q0 compute reads)
                cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);

                // Q0: alpha pass-through (may append fallbacks to Q2)
                s_alpha = prof.begin(cmd, "alpha", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.alpha.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.alpha.layout, 0, 1,
                                        &pipes.alpha.desc_set, 0, nullptr);
                vkCmdPushConstants(cmd, pipes.alpha.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatchIndirect(cmd, indirect_buf_.handle, 0);
                prof.end(cmd, s_alpha, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

                // Q0 -> Q1 (shared SSBO ranges: queue_pixels, counters, out_rgb)
                cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                // Q1: narrow metallic VNDF (may append fallbacks to Q2)
                s_metal = prof.begin(cmd, "metal", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.metal.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.metal.layout, 0, 1,
                                        &pipes.metal.desc_set, 0, nullptr);
                vkCmdPushConstants(cmd, pipes.metal.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatchIndirect(cmd, indirect_buf_.handle, 3u * sizeof(uint32_t));
                prof.end(cmd, s_metal, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

                // Q1 -> Prepare(Q2)
                cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prepare_.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prepare_.layout, 0, 1,
                                        &pipe_prepare_.desc_set, 0, nullptr);
                prep_mode = 1u;
                vkCmdPushConstants(cmd, pipe_prepare_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep_mode), &prep_mode);
                vkCmdDispatch(cmd, 1u, 1u, 1u);

                // Prepare(Q2) -> DispatchIndirect Q2
                cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);

                // Q2: mirror / smooth glass / sharp fallbacks
                s_sharp = prof.begin(cmd, "sharp", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.sharp.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.sharp.layout, 0, 1,
                                        &pipes.sharp.desc_set, 0, nullptr);
                vkCmdPushConstants(cmd, pipes.sharp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatchIndirect(cmd, indirect_buf_.handle, 6u * sizeof(uint32_t));
                prof.end(cmd, s_sharp, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                prof.end(cmd, s_wf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }

            cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
            prof.end(cmd, s_total, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        });

        const auto scopes = prof.resolve();
        GpuReadResult res{};
        res.width = W;
        res.height = H;
        res.flight_gpu_ms = scopes.size() > 0 ? scopes[0].milliseconds : 0.0;
        res.diffuse_gpu_ms = scopes.size() > 1 ? scopes[1].milliseconds : res.flight_gpu_ms;
        res.wavefront_gpu_ms = (use_wf && scopes.size() > 2) ? scopes[2].milliseconds : 0.0;
        res.alpha_gpu_ms = (use_wf && scopes.size() > 3) ? scopes[3].milliseconds : 0.0;
        res.metal_gpu_ms = (use_wf && scopes.size() > 4) ? scopes[4].milliseconds : 0.0;
        res.sharp_gpu_ms = (use_wf && scopes.size() > 5) ? scopes[5].milliseconds : 0.0;
        res.total_read_gpu_ms = res.flight_gpu_ms;
        if (options.download_rgb) {
            res.rgb.resize(static_cast<size_t>(W) * H * 3u);
            ctx_->download_buffer(out_rgb_buf_, res.rgb.data(), rgb_bytes);

            std::array<uint32_t, 8> stats_out{};
            ctx_->download_buffer(stats_buf_, stats_out.data(), sizeof(stats_out));
            res.shadow_rays_traced = stats_out[0];
            res.sharp_segments_traced = stats_out[1];
            if (use_wf) {
                const uint32_t init_sharp = stats_out[5];
                res.alpha_pixels = stats_out[2];
                res.metal_pixels = stats_out[3];
                res.sharp_pixels = stats_out[4];
                res.sharp_fallback_pixels = stats_out[4] >= init_sharp ? (stats_out[4] - init_sharp) : 0u;
                res.wavefront_pixels = res.alpha_pixels + res.metal_pixels + init_sharp;

                const double prep_sync_ms =
                    std::max<double>(0.0, res.wavefront_gpu_ms - (res.alpha_gpu_ms + res.metal_gpu_ms + res.sharp_gpu_ms));
                std::printf("[flight_read] queues: Q0(alpha)=%llu px %.3f ms | Q1(metal)=%llu px %.3f ms | "
                            "Q2(sharp)=%llu px %.3f ms (init=%u fwd=%llu) | prep+sync=%.3f ms | "
                            "diff=%.3f wf=%.3f flight=%.3f ms\n",
                            static_cast<unsigned long long>(res.alpha_pixels), res.alpha_gpu_ms,
                            static_cast<unsigned long long>(res.metal_pixels), res.metal_gpu_ms,
                            static_cast<unsigned long long>(res.sharp_pixels), res.sharp_gpu_ms,
                            init_sharp, static_cast<unsigned long long>(res.sharp_fallback_pixels),
                            prep_sync_ms, res.diffuse_gpu_ms, res.wavefront_gpu_ms, res.flight_gpu_ms);
                std::fflush(stdout);
            } else {
                res.wavefront_pixels = 0u;
            }
        }
        return res;
    }

    GpuReadResult read_flight_gpu(const VkContext& ctx, const GpuScene& scene, const GpuCamera& camera,
                                  const GpuVisibilityBuffer& vis_buf, const GpuFlightField& field,
                                  const GpuReadOptions& options) {
        FlightReaderGpu reader(ctx);
        return reader.read(scene, camera, vis_buf, field, options);
    }

}  // namespace bolt::vk
