// Live Gaze transport on the region TLAS and the active cells' sparse operators.

#include "bolt/vulkan/gaze_gpu.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/vulkan/operators_gpu.hpp"
#include "../backend/gaze/in_parallel.hpp"
#include "../backend/gaze/look/look_gather.hpp"
#include "../backend/gaze/look/look_lines.hpp"
#include "../backend/gaze/sources/piece_points.hpp"
#include "../backend/gaze/world/world_pieces.hpp"
#include "../backend/gaze/world/world_rings.hpp"

namespace bolt::vk {

    namespace {

        using Clock = std::chrono::steady_clock;

        VkMemoryPropertyFlags staging_flags(const VkContext& ctx) {
            constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            constexpr auto cached = host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &mp);
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((mp.memoryTypes[i].propertyFlags & cached) == cached) {
                    return cached;
                }
            }
            return host;
        }

        constexpr VkBufferUsageFlags BUF_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        struct GazeLookPush {
            uint32_t count = 0, pad0 = 0, pad1 = 0, pad2 = 0;
        };

        void cmd_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                         VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        double median_of(std::vector<double> v) {
            if (v.empty()) {
                return 0.0;
            }
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        }

        bool point_in_polygons(const ConvexSet& polys, Vec2 st) {
            for (const Polygon& poly : polys) {
                if (holds_half_open(poly, st)) {
                    return true;
                }
            }
            return false;
        }

        Vec2 fallback_piece_st(const EntryPiece& ep) {
            const Polygon* best = nullptr;
            Real best_area = Real(0);
            for (const Polygon& poly : ep.polygons) {
                const Real a = area(poly);
                if (a > best_area && poly.size() >= 3) {
                    best_area = a;
                    best = &poly;
                }
            }
            if (best == nullptr || best->empty()) {
                return {Real(0.5), Real(0.5)};
            }
            Vec2 sum{};
            for (const Vec2& v : *best) {
                sum = sum + v;
            }
            return (Real(1) / static_cast<Real>(best->size())) * sum;
        }

        // Per-cell entry/piece geometry cache for deterministic ray generation.
        struct CellPieces {
            const UnifiedCell* cell = nullptr;
            const CellEntries* entries = nullptr;
            std::vector<char> piece_shared;
            std::vector<std::vector<Vec2>> piece_samples;
        };

        std::unique_ptr<CellPieces> make_cell_pieces(gaze::World& world, int c) {
            auto info = std::make_unique<CellPieces>();
            info->cell = &world.cell(c);
            const gaze::Asset& asset = world.asset(c);
            info->entries = &asset.entries;
            const size_t np = info->entries->pieces.size();
            info->piece_shared.resize(np, 0);
            info->piece_samples.resize(np);
            for (size_t p = 0; p < np; ++p) {
                info->piece_shared[p] = world.piece_across(c, static_cast<int>(p)).cell >= 0 ? 1 : 0;
            }
            const int nf = static_cast<int>(info->cell->geometry.faces.size());
            for (int f = 0; f < nf; ++f) {
                const FaceGeometry& fg = info->cell->geometry.faces[static_cast<size_t>(f)];
                const Real nu = static_cast<Real>(std::max(1, fg.grid.nu));
                const Real nv = static_cast<Real>(std::max(1, fg.grid.nv));
                for (size_t p = 0; p < np; ++p) {
                    const EntryPiece& ep = info->entries->pieces[p];
                    if (ep.face != f) {
                        continue;
                    }
                    const Real iu = static_cast<Real>(ep.iu), iv = static_cast<Real>(ep.iv);
                    std::vector<Vec2>& out = info->piece_samples[p];
                    constexpr int G = 4;
                    std::array<std::vector<Vec2>, 4> quad;
                    for (int gy = 0; gy < G; ++gy) {
                        for (int gx = 0; gx < G; ++gx) {
                            const Real stx = (iu + (static_cast<Real>(gx) + Real(0.5)) / static_cast<Real>(G)) / nu;
                            const Real sty = (iv + (static_cast<Real>(gy) + Real(0.5)) / static_cast<Real>(G)) / nv;
                            const Vec2 st{stx, sty};
                            if (point_in_polygons(ep.polygons, st)) {
                                const size_t q = static_cast<size_t>((gx >= G / 2 ? 1 : 0) + 2 * (gy >= G / 2 ? 1 : 0));
                                quad[q].push_back(st);
                            }
                        }
                    }
                    const int q_order[4] = {0, 3, 1, 2};
                    for (int pass = 0; pass < G * G; ++pass) {
                        bool any = false;
                        for (int oi = 0; oi < 4; ++oi) {
                            const std::vector<Vec2>& v = quad[static_cast<size_t>(q_order[oi])];
                            if (static_cast<size_t>(pass) < v.size()) {
                                out.push_back(v[static_cast<size_t>(pass)]);
                                any = true;
                            }
                        }
                        if (!any) {
                            break;
                        }
                    }
                    if (out.empty() && !ep.polygons.empty()) {
                        out.push_back(fallback_piece_st(ep));
                    }
                }
            }
            return info;
        }

        // The same lookup serves live and diagnostic rays. Whole squares are already O(1).
        // For cut squares reject polygons by their bounds before evaluating edge distances.
        // PieceGrid retains ownership of all edge, gap and nearest-piece decisions.
        struct HitLookup {
            struct Patch {
                Vec2 lo, hi;
                const Polygon* polygon;
                int piece;
            };
            const UnifiedCell* cell = nullptr;
            const CellEntries* entries = nullptr;
            const gaze::PieceGrid* grid = nullptr;
            std::vector<char> piece_shared;
            std::vector<int> out_face, base;
            std::vector<std::vector<Patch>> patches;

            void build(gaze::World& world, int c) {
                cell = &world.cell(c);
                entries = &world.asset(c).entries;
                grid = &world.pieces_by_place(c);
                for (const auto& f : cell->geometry.faces) {
                    base.push_back(static_cast<int>(patches.size()));
                    patches.resize(patches.size() + f.grid.nu * f.grid.nv);
                }
                for (int p = 0; p < int(entries->pieces.size()); ++p) {
                    const auto& ep = entries->pieces[p];
                    piece_shared.push_back(grid->shared(p) && world.piece_across(c, p).cell >= 0);
                    if (grid->whole(ep.face, ep.iu, ep.iv) >= 0) {
                        continue;
                    }
                    const int nu = cell->geometry.faces[ep.face].grid.nu;
                    auto& square = patches[base[ep.face] + ep.iu + nu * ep.iv];
                    for (const auto& polygon : ep.polygons) {
                        Patch patch{{1, 1}, {0, 0}, &polygon, p};
                        for (auto st : polygon) {
                            patch.lo = {std::min(st.x, patch.lo.x), std::min(st.y, patch.lo.y)};
                            patch.hi = {std::max(st.x, patch.hi.x), std::max(st.y, patch.hi.y)};
                        }
                        square.push_back(patch);
                    }
                }
                for (const auto& ref : entries->out_ref) {
                    out_face.push_back(entries->pieces[ref.piece].face);
                }
            }

            int at(int face, Vec2 st) const {
                const auto& fg = cell->geometry.faces[face].grid;
                const int iu = std::clamp(int(st.x * fg.nu), 0, fg.nu - 1);
                const int iv = std::clamp(int(st.y * fg.nv), 0, fg.nv - 1);
                const int whole = grid->whole(face, iu, iv);
                if (whole >= 0) {
                    return whole;
                }
                const auto& square = patches[base[face] + iu + fg.nu * iv];
                Real best = 0;
                int found = -1;
                for (const Patch& p : square) {
                    if (st.x < p.lo.x || st.x > p.hi.x || st.y < p.lo.y || st.y > p.hi.y) {
                        continue;
                    }
                    const Real margin = inside_margin(*p.polygon, st);
                    if (margin > best) {
                        best = margin;
                        found = p.piece;
                    }
                }
                return found >= 0 ? found : grid->at(face, st);
            }
        };

        struct FacePair {
            int in_cell = -1, in_face = -1, out_cell = -1, out_face = -1;
            bool operator==(const FacePair&) const = default;
        };

        struct FacePairHash {
            size_t operator()(const FacePair& k) const {
                uint64_t h = mix64(static_cast<uint64_t>(static_cast<uint32_t>(k.in_cell)));
                h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.in_face)));
                h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.out_cell)));
                h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.out_face)));
                return static_cast<size_t>(h);
            }
        };

        uint64_t port_key(int cell, int entry) {
            return (static_cast<uint64_t>(static_cast<uint32_t>(cell)) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(entry));
        }

        Vec3 query_origin(const GpuGazeLookQuery& q) {
            return {static_cast<Real>(q.origin[0]), static_cast<Real>(q.origin[1]), static_cast<Real>(q.origin[2])};
        }

        Vec3 query_dir(const GpuGazeLookQuery& q) {
            return {static_cast<Real>(q.dir_weight[0]), static_cast<Real>(q.dir_weight[1]),
                    static_cast<Real>(q.dir_weight[2])};
        }

        GpuGazeLookQuery make_query(Vec3 origin, Vec3 dir, Real weight, int origin_cell, int origin_face, int tag,
                                    float t_min, float t_max) {
            GpuGazeLookQuery q{};
            q.origin[0] = static_cast<float>(origin.x);
            q.origin[1] = static_cast<float>(origin.y);
            q.origin[2] = static_cast<float>(origin.z);
            q.origin[3] = 0.0f;
            q.dir_weight[0] = static_cast<float>(dir.x);
            q.dir_weight[1] = static_cast<float>(dir.y);
            q.dir_weight[2] = static_cast<float>(dir.z);
            q.dir_weight[3] = static_cast<float>(weight);
            q.ids[0] = origin_cell;
            q.ids[1] = origin_face;
            q.ids[2] = tag;
            q.ids[3] = 0;
            q.bounds[0] = t_min;
            q.bounds[1] = t_max;
            return q;
        }

        // Direction (a, b) of square's look_side x look_side sub-squares, outward from the face into empty space
        // (same outward convention as gaze's FaceLook in backend/gaze/look/look.cpp).
        Vec3 entry_look_dir(const Frame& fframe, int K, int square, int a, int b, int look_side) {
            const Real turn = Real(1) / static_cast<Real>(K * look_side);
            const Vec2 toward{static_cast<Real>(square % K * look_side + a) * turn + turn * Real(0.5),
                              static_cast<Real>(square / K * look_side + b) * turn + turn * Real(0.5)};
            return Real(-1) * face_square_direction(fframe, toward, false);
        }

    }  // namespace

    GazeLookGpu::GazeLookGpu(const VkContext& ctx) : ctx_(&ctx) {
        if (!ctx.features().ray_query || !ctx.features().acceleration_structure) {
            throw std::runtime_error("GazeLookGpu: device lacks ray_query / acceleration_structure support");
        }
        std::vector<VkDescriptorSetLayoutBinding> bindings(6);
        const auto set_b = [&](uint32_t b, VkDescriptorType t) {
            bindings[b] = VkDescriptorSetLayoutBinding{};
            bindings[b].binding = b;
            bindings[b].descriptorType = t;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        };
        set_b(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
        set_b(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        set_b(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        set_b(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        set_b(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        set_b(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        pipe_ =
            ctx.create_compute_pipeline(VkContext::shader_path("gaze_look.comp.spv"), bindings, sizeof(GazeLookPush));
        profiler_ = ctx.create_profiler(256);
    }

    GazeLookGpu::~GazeLookGpu() {
        destroy();
    }

    void GazeLookGpu::destroy() noexcept {
        if (ctx_ == nullptr) {
            return;
        }
        ctx_->destroy_buffer(query_buf_);
        ctx_->destroy_buffer(hit_buf_);
        ctx_->destroy_buffer(query_staging_);
        ctx_->destroy_buffer(hit_staging_);
        ctx_->destroy_compute_pipeline(pipe_);
        bound_scene_ = nullptr;
        capacity_ = 0;
    }

    uint64_t GazeLookGpu::vram_bytes() const {
        uint64_t total = 0;
        if (query_buf_.handle != VK_NULL_HANDLE) {
            total += static_cast<uint64_t>(query_buf_.size);
        }
        if (hit_buf_.handle != VK_NULL_HANDLE) {
            total += static_cast<uint64_t>(hit_buf_.size);
        }
        return total;
    }

    void GazeLookGpu::ensure_capacity(uint32_t count) {
        if (count <= capacity_) {
            return;
        }
        vkDeviceWaitIdle(ctx_->device());
        ctx_->destroy_buffer(query_buf_);
        ctx_->destroy_buffer(hit_buf_);
        ctx_->destroy_buffer(query_staging_);
        ctx_->destroy_buffer(hit_staging_);
        const uint32_t new_cap = std::max<uint32_t>(count, std::max<uint32_t>(4096u, capacity_ * 2u));
        capacity_ = new_cap;
        query_buf_ = ctx_->create_buffer(static_cast<VkDeviceSize>(capacity_) * sizeof(GpuGazeLookQuery), BUF_USAGE,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        hit_buf_ = ctx_->create_buffer(static_cast<VkDeviceSize>(capacity_) * sizeof(GpuGazeLookHit), BUF_USAGE,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        const auto host_props = staging_flags(*ctx_);
        query_staging_ = ctx_->create_buffer(static_cast<VkDeviceSize>(capacity_) * sizeof(GpuGazeLookQuery),
                                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
        hit_staging_ = ctx_->create_buffer(static_cast<VkDeviceSize>(capacity_) * sizeof(GpuGazeLookHit),
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props);
        update_io_descriptors();
    }

    void GazeLookGpu::bind_scene(const GpuScene& scene) {
        if (bound_scene_ == &scene) {
            return;
        }
        if (scene.region_tlas.handle == VK_NULL_HANDLE || scene.cell_region_tri_offset.handle == VK_NULL_HANDLE ||
            scene.region_face_of_tri.handle == VK_NULL_HANDLE || scene.region_faces.handle == VK_NULL_HANDLE) {
            throw std::runtime_error("GazeLookGpu: GpuScene region_tlas or region lookup buffers missing");
        }
        VkWriteDescriptorSetAccelerationStructureKHR as_info{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        as_info.accelerationStructureCount = 1;
        as_info.pAccelerationStructures = &scene.region_tlas.handle;

        std::array<VkDescriptorBufferInfo, 3> bi{};
        const GpuBuffer* srcs[3] = {&scene.cell_region_tri_offset, &scene.region_face_of_tri, &scene.region_faces};
        for (int k = 0; k < 3; ++k) {
            bi[static_cast<size_t>(k)].buffer = srcs[k]->handle;
            bi[static_cast<size_t>(k)].offset = 0;
            bi[static_cast<size_t>(k)].range = srcs[k]->size;
        }

        std::array<VkWriteDescriptorSet, 4> writes{};
        for (uint32_t k = 0; k < 4; ++k) {
            writes[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[k].dstSet = pipe_.desc_set;
            writes[k].dstBinding = k;
            writes[k].descriptorCount = 1;
        }
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes[0].pNext = &as_info;
        for (uint32_t k = 1; k < 4; ++k) {
            writes[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[k].pBufferInfo = &bi[k - 1];
        }
        vkUpdateDescriptorSets(ctx_->device(), 4, writes.data(), 0, nullptr);
        bound_scene_ = &scene;
    }

    void GazeLookGpu::update_io_descriptors() {
        std::array<VkDescriptorBufferInfo, 2> bi{};
        bi[0] = {query_buf_.handle, 0, query_buf_.size};
        bi[1] = {hit_buf_.handle, 0, hit_buf_.size};
        std::array<VkWriteDescriptorSet, 2> writes{};
        for (uint32_t k = 0; k < 2; ++k) {
            writes[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[k].dstSet = pipe_.desc_set;
            writes[k].dstBinding = 4u + k;
            writes[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[k].descriptorCount = 1;
            writes[k].pBufferInfo = &bi[k];
        }
        vkUpdateDescriptorSets(ctx_->device(), 2, writes.data(), 0, nullptr);
    }

    std::vector<double> GazeLookGpu::trace(const GpuScene& scene, const std::vector<GpuGazeLookQuery>& queries,
                                           std::vector<GpuGazeLookHit>* hits, int iters, double* wall_ms) {
        if (queries.empty()) {
            if (hits != nullptr) {
                hits->clear();
            }
            if (wall_ms != nullptr) {
                *wall_ms = 0.0;
            }
            return {};
        }
        const auto t0 = Clock::now();
        auto input = begin_batch(static_cast<uint32_t>(queries.size()));
        std::copy(queries.begin(), queries.end(), input.begin());
        auto ms = dispatch(scene, std::clamp(iters, 1, 200));
        if (hits) {
            const auto* first = static_cast<const GpuGazeLookHit*>(hit_staging_.mapped);
            hits->assign(first, first + queries.size());
        }
        if (wall_ms) {
            *wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        return ms;
    }

    std::span<GpuGazeLookQuery> GazeLookGpu::begin_batch(uint32_t count) {
        ensure_capacity(count);
        batch_size_ = count;
        return {static_cast<GpuGazeLookQuery*>(query_staging_.mapped), count};
    }

    std::span<const GpuGazeLookHit> GazeLookGpu::trace_batch(const GpuScene& scene, double& dispatch_ms) {
        dispatch_ms = batch_size_ ? dispatch(scene, 1).front() : 0;
        return {static_cast<const GpuGazeLookHit*>(hit_staging_.mapped), batch_size_};
    }

    std::vector<double> GazeLookGpu::dispatch(const GpuScene& scene, int n_iter) {
        bind_scene(scene);
        const uint32_t count = batch_size_;
        const VkDeviceSize q_bytes = static_cast<VkDeviceSize>(count) * sizeof(GpuGazeLookQuery);
        const VkDeviceSize h_bytes = static_cast<VkDeviceSize>(count) * sizeof(GpuGazeLookHit);

        GazeLookPush pc{};
        pc.count = count;
        TimestampProfiler& prof = profiler_;
        const VkBuffer q_dst = query_buf_.handle, h_src = hit_buf_.handle;
        const VkBuffer q_src = query_staging_.handle, h_dst = hit_staging_.handle;
        ctx_->immediate_submit([&](VkCommandBuffer cmd) {
            prof.reset(cmd);
            cmd_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy q_copy{0, 0, q_bytes};
            vkCmdCopyBuffer(cmd, q_src, q_dst, 1, &q_copy);
            cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
                        VK_ACCESS_SHADER_READ_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &pipe_.desc_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GazeLookPush), &pc);
            const uint32_t groups = (count + 63u) / 64u;
            for (int it = 0; it < n_iter; ++it) {
                const uint32_t sid = prof.begin(cmd, "gaze_look", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdDispatch(cmd, groups, 1, 1);
                prof.end(cmd, sid, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                if (it + 1 < n_iter) {
                    cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                }
            }

            cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy h_copy{0, 0, h_bytes};
            vkCmdCopyBuffer(cmd, h_src, h_dst, 1, &h_copy);
            cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_HOST_READ_BIT);
        });

        const auto scopes = prof.resolve();
        std::vector<double> ms;
        ms.reserve(scopes.size());
        for (const TimestampScope& s : scopes) {
            ms.push_back(s.milliseconds);
        }
        return ms;
    }

    namespace {

        double elapsed_ms(Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        // The driver's 4 x 4 stratification, including FaceLook's permutation of the point shifts.
        // These keys only depend on the face, square and stream, never on the view or batch order.
        constexpr int SIDE = 4;
        constexpr int POINTS = 2;
        constexpr int RAYS = SIDE * SIDE * POINTS * POINTS;

        struct Direction {
            Vec3 d;
            Vec2 shift;
        };

        struct Square {
            Vec3 origin, eu, ev;
            std::array<Direction, SIDE * SIDE> directions;

            Square(const UnifiedCell& cell, gaze::Face face, int square, uint64_t stream) {
                const FaceGeometry& f = cell.geometry.faces[face.face];
                origin = cell.placement.to_world(f.origin);
                eu = cell.placement.to_world_direction(f.eu);
                ev = cell.placement.to_world_direction(f.ev);
                const int K = cell.geometry.K;
                const Real step = Real(1) / (K * SIDE);
                const uint64_t key = mix64(mix64(mix64(0x666163655f6c6f6bULL ^ stream) ^ mix64(face.cell + 1)) ^
                                           mix64((uint64_t(face.face) << 32) + square + 1));
                for (int i = 0; i < SIDE * SIDE; ++i) {
                    const int a = i % SIDE, b = i / SIDE;
                    const uint64_t own = mix64(key ^ mix64(i + 1));
                    const auto u = [&](int purpose) { return keyed_uniform(own, 0, 0, purpose); };
                    const auto shift = [&](int at, int purpose) {
                        const int turn = int(keyed_uniform(key, 0, 0, purpose) * SIDE);
                        return ((at + turn) % SIDE + u(purpose)) / SIDE;
                    };
                    const int twice = (b << 1) ^ (b >= 2 ? 7 : 0);
                    const Vec2 base{(square % K * SIDE + a) * step, (square / K * SIDE + b) * step};
                    const Vec3 out = -face_square_direction(f.frame(), base + step * Vec2{u(3), u(4)}, false);
                    directions[i] = {cell.placement.to_world_direction(out), {shift(a ^ b, 1), shift(a ^ twice, 2)}};
                }
            }
        };

        struct SavedLook {
            int budget = -1;
            bool field_available = false;
            gaze::Relation row;
            gaze::LookCounts counts;

            bool matches(int lines) const {
                // Free passage replaces line trials only below the price. Otherwise the budget
                // affects a row only if some trial succeeded and the line resampling ran.
                if (budget < 0 || (field_available && (lines == 0) != (budget == 0))) {
                    return false;
                }
                return !row.went_on || row.went_on == std::max(1, lines);
            }
        };

        struct Request {
            gaze::Port port;
            int face;
            int budget;
            Real demand;
            const Square* square;
            gaze::World::PieceAcross across;
            gaze::Relation* result;
            SavedLook* saved;
            int first = -1;
            bool retry = false;
        };

        // A row may be used again exactly when settle() makes the same field decision and draw_lines()
        // draws the same number of lines. At the price itself one line is mandatory.
        int line_budget(Real demand, Real price) {
            constexpr Real MOST = static_cast<Real>(std::numeric_limits<int>::max() / 2);
            return demand < price ? 0 : int(std::clamp(std::ceil(demand / price), Real(1), MOST));
        }

        void emit_queries(gaze::World& world, const Request& r, std::span<GpuGazeLookQuery> queries) {
            const auto& entries = world.asset(r.port.cell).entries;
            const int piece = entries.in_ref[r.port.entry].piece;
            const auto& p = entries.pieces[piece];
            const auto& grid = world.cell(r.port.cell).geometry.faces[r.face].grid;
            const bool whole = world.pieces_by_place(r.port.cell).whole(r.face, p.iu, p.iv) == piece;
            std::optional<gaze::PiecePoints> partial;
            if (!whole) {
                partial.emplace(p.polygons);
                if (!(partial->area() > 0)) {
                    throw std::runtime_error("gaze: asked piece has no area");
                }
            }
            const Square& s = *r.square;
            int next = r.first;
            for (const auto& [d, shift] : s.directions) {
                for (int j = 0; j < POINTS; ++j) {
                    for (int i = 0; i < POINTS; ++i) {
                        Vec2 st;
                        if (whole) {
                            st = {(p.iu * POINTS + i + shift.x) / (grid.nu * POINTS),
                                  (p.iv * POINTS + j + shift.y) / (grid.nv * POINTS)};
                        } else {
                            st = partial->at((i + shift.x) / POINTS, (j + shift.y) / POINTS);
                        }
                        const Vec3 origin = s.origin + st.x * s.eu + st.y * s.ev;
                        auto& q = queries[next++];
                        q = make_query(origin, d, 0, r.port.cell, r.face, r.port.entry,
                                       std::numeric_limits<float>::min(), std::numeric_limits<float>::max());
                        // Unused by the shader. Keep the exact lattice point for the affine landing depth.
                        q.bounds[2] = st.x;
                        q.bounds[3] = st.y;
                    }
                }
            }
        }

        // Same B1 accounting and line policy as look_out. Keep the cell's own ray callbacks for all
        // material-dependent passage, sharp turns, row reduction and source history.
        void finish_row(gaze::World& world, const Request& req, const gaze::GazeCounts& counts, Real nu,
                        std::span<const gaze::Opening> openings, SavedLook& saved) {
            using namespace gaze;
            Relation& row = saved.row;
            LookCounts& done = saved.counts;
            Real all = row.lost, passes = 0;
            bool free = true, open = true;
            for (const auto& s : row.sky) {
                all += s.measure;
            }
            int cell = -1;
            const Asset* asset = nullptr;
            for (const auto& s : row.seen) {
                if (cell != s.out.cell) {
                    cell = s.out.cell;
                    asset = &world.asset(cell);
                }
                const int e = s.out.entry;
                all += s.measure;
                row.through += s.measure * asset->through_share[e];
                passes += s.measure * asset->passing_share[e];
                free = free && asset->passing_share[e] <= 1 + numerics().gaze_row_excess;
                open = open && !(asset->turns[e] && asset->through_share[e] > 0);
            }
            done.measure = nu;
            done.lost = row.lost;
            done.largest_row = std::abs(all - nu) / nu;
            if (!(done.largest_row <= numerics().gaze_row_excess)) {
                throw std::runtime_error("GPU gaze: B1 failed on cell " + std::to_string(req.port.cell) + " entry " +
                                         std::to_string(req.port.entry));
            }
            if (!free) {
                passes = 0;
            }
            saved.field_available = passes > 0 && open;
            if (saved.field_available && req.budget == 0) {
                row.by = Through::FIELD;
                row.through = passes;
            } else if (row.through > numerics().gaze_row_excess * nu) {
                draw_lines(world, row.in, openings, std::max(1, req.budget), counts, &row, &done);
                row.by = Through::LINES;
                if (!row.went_on) {
                    row.by = passes > 0 ? Through::FIELD : Through::NONE;
                    done.unknown = std::max(Real(0), row.through - passes);
                    row.through = passes;
                }
            } else {
                done.unknown = row.through;
                row.through = 0;
            }
            done.through = row.through + done.unknown;
        }

        // Resolve the GPU's winning plane in the same arithmetic as FaceRaster::locate. This matters
        // at clipped pieces and for the initial point of a glass path. Ambiguous edges go back to the
        // CPU raster as complete rows, preserving its cell-order tie break and line numbering.
        bool resolve_row(gaze::World& world, const std::vector<HitLookup>& lookup, const Request& req,
                         const gaze::GazeCounts& counts, std::span<const GpuGazeLookQuery> queries,
                         std::span<const GpuGazeLookHit> hits) {
            const auto& entries = world.asset(req.port.cell).entries;
            const Real nu = entries.in_measure[req.port.entry];
            const Real weight = nu / RAYS;
            const Square& s = *req.square;
            std::vector<gaze::Relation> rows(1);
            gaze::Relation& row = rows.front();
            row.in = req.port;
            std::vector<gaze::Found> found;
            found.reserve(RAYS);
            std::vector<gaze::Opening> openings;
            int last_cell = -1, last_face = -1, held_count = 0;
            std::pair<int, Real> held[4];
            const bool shared = req.across.cell >= 0;
            for (int k = 0; k < RAYS; ++k) {
                const int j = req.first + k;
                const auto& q = queries[j];
                const Vec3 d = query_dir(q);
                const int c = shared ? req.across.cell : hits[j].ids[0];
                if (k % (POINTS * POINTS) == 0) {
                    last_cell = -1;
                }
                if (c < 0) {
                    if (row.sky.empty() || row.sky.back().direction.x != d.x || row.sky.back().direction.y != d.y ||
                        row.sky.back().direction.z != d.z) {
                        row.sky.push_back({d, 0});
                    }
                    row.sky.back().measure += weight;
                    continue;
                }
                const auto& cell = world.cell(c);
                const auto& asset = world.asset(c);
                int piece = req.across.piece;
                const int face = shared ? asset.entries.pieces[piece].face : hits[j].ids[1];
                if (c == req.port.cell) {
                    return false;
                }
                const auto& fg = cell.geometry.faces.at(face);
                Vec2 st{};
                if (!shared) {
                    const auto& shape = world.shape(c);
                    const Vec3 n = shape.normals[face];
                    const Real along = dot(n, d);
                    if (!(along < 0)) {
                        return false;
                    }
                    const Real depth = dot(n, shape.points[face] - s.origin) / along +
                                       (-dot(n, s.eu) / along) * q.bounds[2] + (-dot(n, s.ev) / along) * q.bounds[3];
                    if (depth < 0) {
                        return false;
                    }
                    const Vec3 pos = query_origin(q) + depth * d;
                    st = fg.coords(cell.placement.to_local(pos));
                    if (std::min({st.x, st.y, 1 - st.x, 1 - st.y}) <= numerics().owner_face_plane) {
                        return false;
                    }
                    const auto& hit = lookup[c];
                    if (hit.grid) {
                        piece = hit.at(face, st);
                        if (piece >= 0 && hit.piece_shared[piece]) {
                            piece = -1;
                        }
                    } else {
                        // The first hit can itself cause an asset to be made in World::in_parallel.
                        const auto& grid = world.pieces_by_place(c);
                        piece = grid.at(face, st);
                        if (piece >= 0 && grid.shared(piece) && world.piece_across(c, piece).cell >= 0) {
                            piece = -1;
                        }
                    }
                    if (piece < 0) {
                        row.lost += weight;
                        continue;
                    }
                }
                if (last_cell != c || last_face != face) {
                    held_count =
                        squares_holding_into(fg.frame(), -cell.placement.to_local_direction(d), cell.geometry.K, held);
                    last_cell = c;
                    last_face = face;
                }
                const int first = asset.entries.out_group[piece].first;
                bool opens = false;
                for (int i = 0; i < held_count; ++i) {
                    const int out = first + held[i].first;
                    found.push_back({0, {c, out}, weight * held[i].second, shared ? POINTS * POINTS : 1});
                    opens = opens || asset.through_share[out] > 0;
                }
                // A shared piece has the same out-entry at all four points, but distinct openings.
                const int points = shared ? POINTS * POINTS : 1;
                for (int i = 0; opens && i < points; ++i) {
                    if (shared) {
                        st = fg.coords(cell.placement.to_local(query_origin(queries[j + i])));
                    }
                    auto& o = openings.emplace_back();
                    o.line.at = gaze::LineStart::At::ENTER;
                    o.line.cell = c;
                    o.line.face = face;
                    o.line.st = st;
                    o.line.direction = d;
                    o.line.point = cell.placement.to_world(fg.point(st));
                    o.measure = weight;
                }
                k += points - 1;
            }
            gaze::gather(found, &rows);
            SavedLook made;
            made.budget = req.budget;
            made.row = std::move(row);
            made.counts.looks = 1;
            made.counts.points = RAYS;
            finish_row(world, req, counts, nu, openings, made);
            *req.saved = std::move(made);
            return true;
        }

        class LiveLook {
        public:
            LiveLook(const VkContext& ctx, const GpuScene& scene, gaze::World& world)
                : runner_(ctx), scene_(scene), world_(world), cache_(world.carrier().count()), lookup_(cache_.size()) {}

            bool run(gaze::World& world, const std::vector<gaze::Looking>& asked, const gaze::GazeCounts& counts,
                     gaze::LookCounts& done, std::vector<std::vector<gaze::Relation>>& result, GazeGpuStats& stats) {
                if (&world != &world_ || world.tree() || counts.look_side != SIDE || counts.look_points != POINTS ||
                    !(counts.line_price > 0) || counts.line_steps < 1 || counts.max_tries < 1 || !scene_.region_tlas ||
                    !scene_.cell_region_tri_offset || !scene_.region_face_of_tri || !scene_.region_faces) {
                    return false;
                }
                if (asked.empty()) {
                    return true;
                }
                const auto start = Clock::now();
                const auto key = std::tuple(counts.stream, counts.max_tries, counts.line_steps, counts.branch_target,
                                            counts.line_price, numerics_text());
                if (key != key_) {
                    key_ = key;
                    for (auto& cell : cache_) {
                        cell.clear();
                    }
                }
                // Use only assets already made by the demand. A look never populates inactive cells
                // merely to build an index.
                for (int c : world.held()) {
                    if (!lookup_[c].grid && world.cell(c).geometry.has_region()) {
                        lookup_[c].build(world, c);
                    }
                }
                result.resize(asked.size());
                std::vector<Square> squares;
                squares.reserve(asked.size());
                std::vector<Request> requests;
                for (size_t n = 0; n < asked.size(); ++n) {
                    const auto& look = asked[n];
                    if (look.level || look.in.empty() || look.in.size() != look.demand.size()) {
                        return false;
                    }
                    const auto& entries = world.asset(look.face.cell).entries;
                    auto& kept = cache_.at(look.face.cell);
                    if (kept.empty()) {
                        kept.resize(entries.in_count());
                    }
                    result[n].resize(look.in.size());
                    const int square = entries.in_ref.at(look.in.front().entry).square;
                    const Square* sample = nullptr;
                    for (size_t i = 0; i < look.in.size(); ++i) {
                        const auto port = look.in[i];
                        const auto ref = entries.in_ref.at(port.entry);
                        if (ref.square != square || port.cell != look.face.cell ||
                            entries.pieces[ref.piece].face != look.face.face) {
                            return false;
                        }
                        const int budget = line_budget(look.demand[i], counts.line_price);
                        auto& saved = kept[port.entry];
                        if (saved && saved->matches(budget)) {
                            ++stats.reused;
                            result[n][i] = saved->row;
                            done.add(saved->counts);
                            continue;
                        }
                        if (!sample) {
                            sample = &squares.emplace_back(world.cell(port.cell), look.face, square, counts.stream);
                        }
                        if (!saved) {
                            saved = std::make_unique<SavedLook>();
                        }
                        requests.push_back({port, look.face.face, budget, look.demand[i], sample,
                                            world.piece_across(port.cell, ref.piece), &result[n][i], saved.get()});
                    }
                }
                done.directions += static_cast<long>(asked.size()) * SIDE * SIDE;
                // Bounded staging, including on devices with the minimum 65535 workgroups per dispatch.
                constexpr size_t BATCH = (1u << 19) / RAYS;
                for (size_t begin = 0; begin < requests.size(); begin += BATCH) {
                    auto batch = std::span(requests).subspan(begin, std::min(BATCH, requests.size() - begin));
                    uint32_t rays = 0;
                    for (auto& r : batch) {
                        if (r.across.cell < 0) {
                            r.first = int(rays);
                            rays += RAYS;
                        } else {
                            ++stats.shared;
                            r.first = 0;
                        }
                    }
                    const auto queries = runner_.begin_batch(rays);
                    if (rays) {
                        gaze::in_parallel(batch.size(), [&](size_t i) {
                            if (batch[i].across.cell < 0) {
                                emit_queries(world, batch[i], queries);
                            }
                        });
                    }
                    double ms = 0;
                    auto hits = runner_.trace_batch(scene_, ms);
                    stats.batches += rays > 0;
                    stats.rays += rays;
                    stats.trace_ms += ms;
                    // Opaque region triangles can be committed without invoking the shader's candidate
                    // filter. Exclude just the reported self-intersection, retaining the original origin
                    // and every other ray's lower bound. Shared pieces bypass tracing entirely.
                    int self = 0;
#pragma omp parallel for reduction(+ : self) schedule(static) if (rays >= 8192)
                    for (uint32_t k = 0; k < rays; ++k) {
                        if (hits[k].ids[0] == queries[k].ids[0]) {
                            queries[k].bounds[0] =
                                std::max(std::numeric_limits<float>::min(),
                                         std::nextafter(hits[k].pos_t[3], std::numeric_limits<float>::infinity()));
                            ++self;
                        }
                    }
                    if (self) {
                        hits = runner_.trace_batch(scene_, ms);
                        ++stats.batches;
                        stats.rays += rays;
                        stats.trace_ms += ms;
                    }
                    world.in_parallel(batch.size(), [&](size_t i) {
                        auto& r = batch[i];
                        if (r.across.cell >= 0) {
                            // A shared piece names its neighbour at zero distance, including at seams.
                            std::array<GpuGazeLookQuery, RAYS> local;
                            emit_queries(world, r, local);
                            r.retry = !resolve_row(world, lookup_, r, counts, local, {});
                        } else {
                            r.retry = !resolve_row(world, lookup_, r, counts, queries, hits);
                        }
                    });
                }
                std::vector<gaze::Looking> retry;
                std::vector<Request*> places;
                for (auto& r : requests) {
                    if (r.retry) {
                        retry.push_back({{r.port.cell, r.face}, {r.port}, {r.demand}});
                        places.push_back(&r);
                    } else {
                        done.add(r.saved->counts);
                        *r.result = r.saved->row;
                    }
                }
                if (!retry.empty()) {
                    stats.retried += retry.size();
                    gaze::LookCounts extra;
                    auto rows = gaze::look_out(world, retry, counts, &extra);
                    extra.directions = 0;
                    done.add(extra);
                    for (size_t k = 0; k < rows.size(); ++k) {
                        *places[k]->result = std::move(rows[k].front());
                    }
                }
                stats.look_wall_ms += elapsed_ms(start);
                return true;
            }

        private:
            GazeLookGpu runner_;
            const GpuScene& scene_;
            gaze::World& world_;
            std::tuple<uint64_t, int, int, Real, Real, std::string> key_;
            std::vector<std::vector<std::unique_ptr<SavedLook>>> cache_;
            std::vector<HitLookup> lookup_;
        };

        // Unknowns of one asset. x (total) is followed by three copies for the history of the light
        // passed on. K has separate outputs for those copies, since only source.onward can pass.
        struct Slice {
            const gaze::Asset* asset = nullptr;
            uint32_t x = 0, y = 0, through = 0, end = 0;
            std::vector<uint32_t> sets;

            uint32_t in(int h) const { return x + (1 + h) * asset->entries.in_count(); }
            uint32_t pass(int h) const { return through + (1 + h) * asset->entries.out_count(); }
        };

        using Rgb = std::array<float, 4>;

        // Count then scatter, keeping the order of the entries in every row. Different cells always
        // write disjoint rows. The records use exactly the three lane widths of SolverGpu.
        template <class Weight> struct Rows {
            std::vector<uint32_t> ptr, next, col;
            std::vector<Weight> val;
            std::vector<GpuBucketRecord> records;
            RowBuckets buckets{};

            explicit Rows(uint32_t n) : ptr(size_t(n) + 1) {}
            void count(uint32_t row) { ++ptr[row + 1]; }

            void allocate() {
                for (size_t i = 1; i < ptr.size(); ++i) {
                    ptr[i] += ptr[i - 1];
                }
                next = ptr;
                col.resize(ptr.back());
                val.resize(ptr.back());
            }

            void put(uint32_t row, uint32_t column, Weight weight) {
                const auto i = next[row]++;
                col[i] = column;
                val[i] = weight;
            }

            bool pack(const VkContext& ctx, const std::vector<uint32_t>* owner = nullptr) {
                const uint32_t sg = ctx.features().subgroup_size;
                buckets.total_rows = static_cast<uint32_t>(ptr.size() - 1);
                std::array<std::vector<GpuBucketRecord>, 3> by_width;
                for (uint32_t r = 0; r < buckets.total_rows; ++r) {
                    const auto n = ptr[r + 1] - ptr[r];
                    if (n == 0) {
                        continue;
                    }
                    const int b = n <= 16 ? 0 : n <= 128 && sg >= 8 ? 1 : 2;
                    by_width[b].push_back({ptr[r], ptr[r + 1], r, owner ? (*owner)[r] : r});
                }
                const auto append = [&](int b, uint32_t& offset, uint32_t& count, uint64_t& nnz) {
                    offset = static_cast<uint32_t>(records.size());
                    count = static_cast<uint32_t>(by_width[b].size());
                    for (const auto& record : by_width[b]) {
                        records.push_back(record);
                        nnz += record.end - record.begin;
                    }
                };
                records.reserve(by_width[0].size() + by_width[1].size() + by_width[2].size());
                append(0, buckets.b1_offset, buckets.b1_count, buckets.b1_nnz);
                append(1, buckets.b8_offset, buckets.b8_count, buckets.b8_nnz);
                append(2, buckets.b32_offset, buckets.b32_count, buckets.b32_nnz);
                buckets.non_empty_rows = static_cast<uint32_t>(records.size());
                buckets.empty_rows = buckets.total_rows - buckets.non_empty_rows;
                buckets.total_nnz = col.size();
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
                const uint32_t local = owner ? 128 : 256;
                const auto groups = [](uint32_t rows, uint32_t per) { return (rows + per - 1) / per; };
                return groups(buckets.b1_count, local) + groups(buckets.b8_count, local / 8) +
                               groups(buckets.b32_count, std::max(1u, local / std::max(1u, sg))) <=
                           props.limits.maxComputeWorkGroupCount[0] &&
                       std::max({val.size() * sizeof(Weight), records.size() * sizeof(GpuBucketRecord),
                                 ptr.size() * sizeof(uint32_t)}) <= props.limits.maxStorageBufferRange;
            }
        };

        Rgb rgb(Colour v) {
            return {v.x, v.y, v.z, 0};
        }

        // Forward fixed point of the gaze waves (docs/gaze.md 2, 5, 7, 11). H gathers the scalar
        // look links. G gathers the RGB rows of line ends into u[x]. The argument of F is u + H u.
        // At x this is every arrival except the sources, which SolverGpu applies once at initialisation.
        // At x[h] it is the analogous history, including G only in SCATTERED. Each source thus feeds
        // the broad operator in full, but feeds the three forwarding copies of K only with onward[h].
        class LiveDrive {
        public:
            LiveDrive(const VkContext& ctx, gaze::World& world)
                : ctx_(ctx), world_(world), solver_(ctx), cells_(world.carrier().count()) {}
            ~LiveDrive() {
                destroy_transport_links(ctx_, links_);
                destroy_cell_assets(ctx_, assets_);
                ctx_.destroy_buffer(staging_);
            }

            bool run(gaze::World& world, const gaze::Region& region, const gaze::Sources& sources,
                     const gaze::GazeCounts& counts, gaze::Light& light, GazeGpuStats& stats) {
                if (&world != &world_ || world.tree() || !region.cuts.empty() || !region.first_of_group.empty() ||
                    region.cells.empty() || !counts.history || counts.max_waves < 1) {
                    return false;
                }
                const auto start = Clock::now();
                GpuSolveOptions options;
                options.active_cell_mask.resize(cells_.size());
                bool rebuild = !assets_.unknown_count;
                for (int c : region.cells) {
                    options.active_cell_mask[c] = 1;
                    if (!cells_[c].asset) {
                        const auto& a = world.asset(c);
                        for (const auto& block : a.broad.blocks) {
                            if (block.format() != BlockFormat::SPARSE ||
                                (block.from.kind != SetKind::IN && block.from.kind != SetKind::PRIVATE) ||
                                (block.to.kind != SetKind::OUT && block.to.kind != SetKind::PRIVATE)) {
                                return false;
                            }
                        }
                        rebuild = true;
                    }
                }
                if (rebuild && !build_assets(region.cells)) {
                    return false;
                }
                stats.reused_operators = !rebuild;
                std::vector<Colour> rhs(assets_.unknown_count), laid(assets_.unknown_count);
                if (!build_links(region, sources, options.active_cell_mask, rhs, laid)) {
                    return false;
                }
                // A table containing precisely this view needs no bucket compaction.
                if (std::count_if(cells_.begin(), cells_.end(), [](const Slice& s) { return s.asset != nullptr; }) ==
                    std::ssize(region.cells)) {
                    options.active_cell_mask.clear();
                }
                stats.build_ms = elapsed_ms(start);
                stats.link_nnz = uint64_t(links_.h_nnz) + links_.g_nnz;
                options.max_rounds = counts.max_waves;
                // A global relative change cannot certify the CPU's per-unknown window bound. Iterate
                // to a stationary fp32 vector, falling back to the bounded waves if the budget runs out.
                options.stop_tol = std::numeric_limits<float>::min();
                options.check_interval = 16;
                options.keep_gpu_buffers = false;
                options.download_vectors = false;
                const auto solved = solver_.solve(assets_, links_, rhs, laid, options);
                stats.solve_ms = solved.total_gpu_ms;
                stats.cell_nnz = solved.active_nnz;
                if (solved.last_change != 0) {
                    return false;
                }
                stats.rounds = solved.rounds;
                light.waves = solved.rounds;
                light.multiply_adds = static_cast<long>((stats.cell_nnz + stats.link_nnz) * solved.rounds +
                                                        stats.cell_nnz + links_.g_nnz);
                publish(region, sources, laid, light);
                return true;
            }

        private:
            const VkContext& ctx_;
            gaze::World& world_;
            SolverGpu solver_;
            std::vector<Slice> cells_;
            GpuCellAssetTable assets_;
            GpuTransportLinks links_;
            GpuBuffer staging_;
            static constexpr auto SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

            // All copies complete before the next batch. The same cached mapping can hold the
            // next view's link upload and both result vectors without extra host copies.
            void reserve_staging(VkDeviceSize bytes) {
                if (staging_.size < bytes) {
                    ctx_.destroy_buffer(staging_);
                    staging_ =
                        ctx_.create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           staging_flags(ctx_));
                }
            }

            // Build only when a view introduces a new cell. Slices persist when cells drop out or
            // join in another order. SolverGpu compacts the active buckets for this view.
            bool build_assets(const std::vector<int>& active) {
                destroy_cell_assets(ctx_, assets_);
                for (int c : active) {
                    cells_[c].asset = &world_.asset(c);
                }
                uint64_t n = 0, nnz = 0;
                std::vector<int> held;
                for (size_t c = 0; c < cells_.size(); ++c) {
                    auto& s = cells_[c];
                    if (!s.asset) {
                        continue;
                    }
                    held.push_back(int(c));
                    s.x = static_cast<uint32_t>(n);
                    n += (1 + gaze::SOLVED) * uint64_t(s.asset->entries.in_count());
                }
                const auto entries = static_cast<uint32_t>(n);
                for (int c : held) {
                    auto& s = cells_[c];
                    const auto& a = *s.asset;
                    s.y = static_cast<uint32_t>(n);
                    n += a.entries.out_count();
                    s.through = static_cast<uint32_t>(n);
                    if (!a.through.vals.empty()) {
                        n += (1 + gaze::SOLVED) * uint64_t(a.entries.out_count());
                        nnz += (1 + gaze::SOLVED) * a.through.vals.size();
                    }
                    s.sets.clear();
                    for (const auto& set : a.broad.sets) {
                        s.sets.push_back(static_cast<uint32_t>(n));
                        n += set.count;
                    }
                    s.end = static_cast<uint32_t>(n);
                    for (const auto& block : a.broad.blocks) {
                        nnz += std::get<SparseBlock>(block.payload).vals.size();
                    }
                }
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(ctx_.physical_device(), &props);
                if (!n || n * sizeof(Rgb) > props.limits.maxStorageBufferRange ||
                    nnz * sizeof(Rgb) > props.limits.maxStorageBufferRange ||
                    (n + 255) / 256 > props.limits.maxComputeWorkGroupCount[0]) {
                    return false;
                }
                Rows<Rgb> f(static_cast<uint32_t>(n));
                std::vector<uint32_t> owner(n);
                // A row of a private set can take entries from several blocks.
                const auto visit = [&](int c, auto&& add) {
                    const auto& s = cells_[c];
                    const auto block = [&](const SparseBlock& b, uint32_t dst, uint32_t src) {
                        for (size_t k = 0; k < b.vals.size(); ++k) {
                            add(dst + b.rows[k], src + b.cols[k], b.vals[k]);
                        }
                    };
                    for (const auto& b : s.asset->broad.blocks) {
                        block(std::get<SparseBlock>(b.payload), b.to.kind == SetKind::OUT ? s.y : s.sets.at(b.to.index),
                              b.from.kind == SetKind::IN ? s.x : s.sets.at(b.from.index));
                    }
                    block(s.asset->through, s.through, s.x);
                    for (int h = 0; h < gaze::SOLVED; ++h) {
                        block(s.asset->through, s.pass(h), s.in(h));
                    }
                };
                gaze::in_parallel(held.size(), [&](size_t k) {
                    const int c = held[k];
                    std::fill(owner.begin() + cells_[c].y, owner.begin() + cells_[c].end, c);
                    visit(c, [&](uint32_t row, uint32_t, Colour) { f.count(row); });
                });
                f.allocate();
                gaze::in_parallel(held.size(), [&](size_t k) {
                    visit(held[k], [&](uint32_t row, uint32_t col, Colour w) { f.put(row, col, rgb(w)); });
                });
                if (!f.pack(ctx_, &owner)) {
                    return false;
                }
                assets_.cell_count = static_cast<uint32_t>(cells_.size());
                assets_.entry_count = entries;
                assets_.total_rows = f.buckets.total_rows;
                assets_.total_nnz = static_cast<uint32_t>(f.col.size());
                assets_.buckets = f.buckets;
                assets_.host_bucket_info = std::move(f.records);
                assets_.col_idx = ctx_.create_device_buffer(f.col, SSBO);
                assets_.val_rgb = ctx_.create_device_buffer(f.val, SSBO);
                // Only the compact bucket descriptor is consumed by the masked solver.
                assets_.bucket_info = ctx_.create_device_buffer(assets_.host_bucket_info, SSBO);
                assets_.unknown_count = static_cast<uint32_t>(n);
                return true;
            }

            // One permanently deposited source and one matrix row per asked in-entry. Read a line's
            // extra incident light exactly once (met or laid), independently of the iterative row.
            bool build_links(const gaze::Region& region, const gaze::Sources& sources,
                             const std::vector<uint8_t>& active, std::vector<Colour>& rhs, std::vector<Colour>& laid) {
                const uint32_t n = assets_.unknown_count;
                Rows<Real> h(assets_.entry_count);
                Rows<Rgb> g(n);
                std::vector<const gaze::CellSource*> src(cells_.size());
                for (const auto& [id, value] : sources.laid) {
                    src[id] = &value;
                }
                gaze::in_parallel(region.cells.size(), [&](size_t k) {
                    const int id = region.cells[k];
                    const Slice& s = cells_[id];
                    if (src[id]) {
                        const auto& from = *src[id];
                        std::copy(from.in.begin(), from.in.end(), laid.begin() + s.x);
                        std::copy(from.out.begin(), from.out.end(), rhs.begin() + s.y);
                        auto sets = from.sets;
                        sets.resize(s.sets.size());
                        gaze::sum_rings(s.asset->rings, &sets);
                        for (size_t p = 0; p < sets.size(); ++p) {
                            std::copy(sets[p].begin(), sets[p].end(), rhs.begin() + s.sets[p]);
                        }
                    }
                    for (int i = 0; i < gaze::SOLVED; ++i) {
                        const auto it = sources.apart[i].find(id);
                        if (it != sources.apart[i].end()) {
                            const auto& a = it->second;
                            const auto& forward = a.onward.empty() ? a.in : a.onward;
                            std::copy(forward.begin(), forward.end(), laid.begin() + s.in(i));
                        }
                    }
                });
                const auto visit = [&](size_t k, auto&& scalar, auto&& row, bool deposit) {
                    const int c = region.cells[k];
                    const Slice& dst = cells_[c];
                    const auto end = region.relations.lower_bound({c + 1, 0});
                    for (auto it = region.relations.lower_bound({c, 0}); it != end; ++it) {
                        const auto& [port, r] = *it;
                        const int e = port.entry;
                        const uint32_t x = dst.x + e, scattered = dst.in(gaze::SCATTERED) + e;
                        for (const auto& seen : r.seen) {
                            if (!active[seen.out.cell] || !(seen.measure > 0)) {
                                continue;
                            }
                            const Slice& from = cells_[seen.out.cell];
                            const int j = seen.out.entry;
                            const Real w = seen.measure / from.asset->entries.out_measure[j];
                            scalar(x, from.y + j, w);
                            scalar(scattered, from.y + j, w);
                            if (r.by == gaze::Through::FIELD && !from.asset->through.vals.empty()) {
                                for (int i = 0; i < gaze::SOLVED; ++i) {
                                    scalar(x, from.pass(i) + j, w);
                                    scalar(dst.in(i) + e, from.pass(i) + j, w);
                                }
                            }
                        }
                        if (!r.ends.empty()) {
                            // G and the incident term live at u[x]. Every line end is scattered.
                            scalar(scattered, x, Real(1));
                        }
                        for (const auto& line : r.ends) {
                            if (!active[line.cell]) {
                                continue;
                            }
                            const Slice& from = cells_[line.cell];
                            const auto* source = src[line.cell];
                            for (const auto& [u, w] : line.row) {
                                const bool on_in = u.set.kind == SetKind::IN;
                                const uint32_t first = on_in ? from.x : from.sets.at(u.set.index);
                                row(x, first + u.index, rgb(w));
                                if (deposit && on_in && line.laid.empty() && source && !source->met.empty()) {
                                    rhs[x] = rhs[x] + w * source->met[u.index];
                                }
                            }
                            if (deposit && source) {
                                for (const auto& [u, w] : line.laid) {
                                    const auto set = size_t(u.set.index);
                                    if (set < source->incident.size() && !source->incident[set].empty()) {
                                        rhs[x] = rhs[x] + w * source->incident[set][u.index];
                                    }
                                }
                            }
                        }
                    }
                };
                gaze::in_parallel(region.cells.size(), [&](size_t k) {
                    visit(
                        k, [&](uint32_t r, uint32_t, Real) { h.count(r); },
                        [&](uint32_t r, uint32_t, Rgb) { g.count(r); }, true);
                });
                h.allocate();
                g.allocate();
                gaze::in_parallel(region.cells.size(), [&](size_t k) {
                    visit(
                        k, [&](uint32_t r, uint32_t j, Real w) { h.put(r, j, w); },
                        [&](uint32_t r, uint32_t j, Rgb w) { g.put(r, j, w); }, false);
                });
                if (!h.pack(ctx_) || !g.pack(ctx_)) {
                    return false;
                }
                links_.entry_count = assets_.entry_count;
                links_.unknown_count = n;
                links_.has_relation = !g.col.empty();
                links_.h_nnz = static_cast<uint32_t>(h.col.size());
                links_.h_buckets = h.buckets;
                links_.g_nnz = static_cast<uint32_t>(g.col.size());
                links_.g_buckets = g.buckets;

                // Preserve u[x] at publication. The scattered H row also reads it.
                if (links_.is_in_entry.size < n * sizeof(uint32_t)) {
                    ctx_.destroy_buffer(links_.is_in_entry);
                    links_.is_in_entry = ctx_.create_device_buffer(std::vector<uint32_t>(n), SSBO);
                }
                struct Upload {
                    VkBuffer dst;
                    const void* data;
                    VkBufferCopy copy;
                };
                std::vector<Upload> copies;
                VkDeviceSize bytes = 0;
                const auto stage = [&](GpuBuffer& dst, const auto& values) {
                    const VkDeviceSize size = values.size() * sizeof(values[0]);
                    if (!dst.handle || dst.size < size) {
                        // Allocate before releasing, so the solver sees a changed descriptor handle.
                        auto bigger = ctx_.create_buffer(std::max<VkDeviceSize>(size, 16),
                                                         SSBO | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                        ctx_.destroy_buffer(dst);
                        dst = bigger;
                    }
                    if (size) {
                        copies.push_back({dst.handle, values.data(), {bytes, 0, size}});
                        bytes += size;
                    }
                };
                stage(links_.h_row_ptr, h.ptr);
                stage(links_.h_col_idx, h.col);
                stage(links_.h_vals, h.val);
                stage(links_.h_bucket_info, h.records);
                stage(links_.g_row_ptr, g.ptr);
                stage(links_.g_col_idx, g.col);
                stage(links_.g_val_rgb, g.val);
                stage(links_.g_bucket_info, g.records);
                reserve_staging(std::max(bytes, (VkDeviceSize(n) + assets_.entry_count) * sizeof(Rgb)));
                for (const auto& upload : copies) {
                    std::memcpy(static_cast<char*>(staging_.mapped) + upload.copy.srcOffset, upload.data,
                                upload.copy.size);
                }
                ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                    cmd_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                    for (const auto& upload : copies) {
                        vkCmdCopyBuffer(cmd, staging_.handle, upload.dst, 1, &upload.copy);
                    }
                    cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                });
                return true;
            }

            void publish(const gaze::Region& region, const gaze::Sources& sources, const std::vector<Colour>& laid,
                         gaze::Light& light) const {
                const auto& work = solver_.working_buffers();
                const VkDeviceSize bytes = assets_.unknown_count * sizeof(Rgb);
                ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                    cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
                    const VkBufferCopy a{0, 0, bytes}, b{0, bytes, assets_.entry_count * sizeof(Rgb)};
                    vkCmdCopyBuffer(cmd, work.u.handle, staging_.handle, 1, &a);
                    vkCmdCopyBuffer(cmd, work.xu.handle, staging_.handle, 1, &b);
                    cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
                });
                const auto* u = static_cast<const Rgb*>(staging_.mapped);
                const auto* hu = u + assets_.unknown_count;
                const auto colour = [](const Rgb& v) { return Colour{v[0], v[1], v[2]}; };
                std::vector<gaze::CellLight> solved(region.cells.size());
                std::vector<long> lit(cells_.size());
                gaze::in_parallel(region.cells.size(), [&](size_t k) {
                    const int id = region.cells[k];
                    const Slice& s = cells_[id];
                    const auto& a = *s.asset;
                    auto& dst = solved[k];
                    const auto set = [&](Colour& target, Colour v) {
                        target = v;
                        lit[id] += v.x != 0 || v.y != 0 || v.z != 0;
                    };
                    dst.in.resize(a.entries.in_count());
                    for (size_t i = 0; i < dst.in.size(); ++i) {
                        set(dst.in[i], laid[s.x + i] + colour(hu[s.x + i]) + colour(u[s.x + i]));
                    }
                    for (int h = 0; h < gaze::SOLVED; ++h) {
                        const auto source = sources.apart[h].find(id);
                        auto& part = dst.apart[h];
                        if (source != sources.apart[h].end()) {
                            part = source->second.in;
                        }
                        part.resize(dst.in.size());
                        for (size_t i = 0; i < part.size(); ++i) {
                            part[i] = part[i] + colour(hu[s.in(h) + i]);
                        }
                    }
                    const auto copy = [&](uint32_t first, int count, std::vector<Colour>& values) {
                        values.resize(count);
                        for (int i = 0; i < count; ++i) {
                            set(values[i], colour(u[first + i]));
                        }
                    };
                    copy(s.y, a.entries.out_count(), dst.out);
                    if (a.through.vals.empty()) {
                        dst.through.resize(dst.out.size());
                    } else {
                        copy(s.through, a.entries.out_count(), dst.through);
                    }
                    dst.sets.resize(s.sets.size());
                    for (size_t i = 0; i < s.sets.size(); ++i) {
                        copy(s.sets[i], a.broad.sets[i].count, dst.sets[i]);
                    }
                });
                // As in drive(), an unlit receiver is touched if any of its linked senders was lit.
                const auto sends = [&](int c) {
                    const auto it = sources.laid.find(c);
                    return lit[c] ||
                           (it != sources.laid.end() && (!it->second.met.empty() || !it->second.incident.empty()));
                };
                for (size_t k = 0; k < region.cells.size(); ++k) {
                    const int c = region.cells[k];
                    bool touched = lit[c] || sources.laid.count(c);
                    for (auto it = region.relations.lower_bound({c, 0});
                         !touched && it != region.relations.end() && it->first.cell == c; ++it) {
                        const auto& r = it->second;
                        touched =
                            std::any_of(r.seen.begin(), r.seen.end(),
                                        [&](const auto& seen) { return seen.measure > 0 && sends(seen.out.cell); }) ||
                            std::any_of(r.ends.begin(), r.ends.end(), [&](const auto& end) { return sends(end.cell); });
                    }
                    if (touched) {
                        light.unknowns_touched += lit[c];
                        light.cells.emplace(c, std::move(solved[k]));
                    }
                }
            }
        };

    }  // namespace

    struct GazeGpu::Impl {
        LiveLook look;
        LiveDrive drive;
        GazeGpuStats stats;
        gaze::Hooks hooks;

        Impl(const VkContext& ctx, const GpuScene& scene, gaze::World& world)
            : look(ctx, scene, world), drive(ctx, world) {
            hooks.look_out = [this](auto& w, const auto& asked, const auto& counts, auto& done, auto& result) {
                return look.run(w, asked, counts, done, result, stats);
            };
            hooks.drive = [this](auto& w, const auto& region, const auto& sources, const auto& counts, auto& light) {
                return drive.run(w, region, sources, counts, light, stats);
            };
        }
    };

    GazeGpu::GazeGpu(const VkContext& ctx, const GpuScene& scene, gaze::World& world)
        : impl_(std::make_unique<Impl>(ctx, scene, world)) {
    }

    GazeGpu::~GazeGpu() = default;

    const gaze::Hooks* GazeGpu::begin_view() {
        impl_->stats = {};
        return &impl_->hooks;
    }

    const GazeGpuStats& GazeGpu::stats() const {
        return impl_->stats;
    }

    GazeLookParityReport benchmark_gaze_look(GazeLookGpu& runner, const GpuScene& gpu_scene, gaze::World& world,
                                             const gaze::Frame& frame, const gaze::GazeCounts& counts,
                                             const GazeLookBenchOptions& opts) {
        GazeLookParityReport rep{};
        const Carrier& carrier = world.carrier();
        const int n_cells = carrier.count();
        std::vector<std::unique_ptr<CellPieces>> cell_info(static_cast<size_t>(n_cells));
        const auto get_info = [&](int c) -> CellPieces& {
            const auto uc = static_cast<size_t>(c);
            if (!cell_info[uc]) {
                cell_info[uc] = make_cell_pieces(world, c);
            }
            return *cell_info[uc];
        };

        const float scene_r = gpu_scene.info.scene_radius > 0.0f ? gpu_scene.info.scene_radius : 1.0f;
        const float t_min = opts.t_min;
        const float t_max = std::max(1000.0f, 500.0f * scene_r);
        const int look_side = std::max(1, counts.look_side);

        // ---------------- Part A: ray-level parity across all active Gaze faces ----------------
        struct FaceA {
            int cell = -1, face = -1;
            std::vector<int> entries;
        };
        std::vector<FaceA> faces_a;
        size_t reserve_faces = 0;
        for (const int c : frame.region.cells) {
            if (c >= 0 && c < n_cells && world.cell(c).geometry.has_region()) {
                reserve_faces += world.cell(c).geometry.faces.size();
            }
        }
        faces_a.reserve(reserve_faces);
        for (const int c : frame.region.cells) {
            if (c < 0 || c >= n_cells || !world.cell(c).geometry.has_region()) {
                continue;
            }
            ++rep.active_cells;
            const CellPieces& info = get_info(c);
            const int nf = static_cast<int>(world.cell(c).geometry.faces.size());
            std::vector<std::vector<int>> by_face(static_cast<size_t>(nf));
            for (int e = 0; e < info.entries->in_count(); ++e) {
                const int p = info.entries->in_ref[static_cast<size_t>(e)].piece;
                const int f = info.entries->pieces[static_cast<size_t>(p)].face;
                if (!info.piece_shared[static_cast<size_t>(p)] && f >= 0 && f < nf) {
                    by_face[static_cast<size_t>(f)].push_back(e);
                }
            }
            for (int f = 0; f < nf; ++f) {
                if (by_face[static_cast<size_t>(f)].empty()) {
                    continue;
                }
                FaceA fa;
                fa.cell = c;
                fa.face = f;
                fa.entries = std::move(by_face[static_cast<size_t>(f)]);
                faces_a.push_back(std::move(fa));
            }
        }
        rep.active_faces_total = faces_a.size();
        rep.asked_faces_total = frame.region.asked.size();

        uint64_t sum_in_a = 0;
        for (const FaceA& fa : faces_a) {
            sum_in_a += fa.entries.size();
        }
        const uint64_t target_a = std::max<uint64_t>(1, opts.target_entries_a);
        const uint64_t stride_a = sum_in_a > 0 ? std::max<uint64_t>(1, (sum_in_a + target_a - 1) / target_a) : 1;

        std::vector<GpuGazeLookQuery> queries_a;
        std::vector<std::uint64_t> keys_a;
        for (size_t fi = 0; fi < faces_a.size(); ++fi) {
            const FaceA& fa = faces_a[fi];
            const CellPieces& info = *cell_info[static_cast<size_t>(fa.cell)];
            const UnifiedCell& cell = *info.cell;
            const FaceGeometry& fg = cell.geometry.faces[static_cast<size_t>(fa.face)];
            const Frame fframe = fg.frame();
            const Placement& pl = cell.placement;
            const int K = cell.geometry.K;
            bool added = false;
            for (size_t j = 0; j < fa.entries.size(); ++j) {
                if (j != 0 && (j + fi) % stride_a != 0) {
                    continue;
                }
                const int e = fa.entries[j];
                const EntryRef ref = info.entries->in_ref[static_cast<size_t>(e)];
                const std::vector<Vec2>& pts = info.piece_samples[static_cast<size_t>(ref.piece)];
                if (pts.empty()) {
                    continue;
                }
                const size_t n_use = std::min<size_t>(pts.size(), 2);
                const Real nu = info.entries->in_measure[static_cast<size_t>(e)];
                const Real w = nu / static_cast<Real>(look_side * look_side * static_cast<int>(n_use));
                for (int b = 0; b < look_side; ++b) {
                    for (int a = 0; a < look_side; ++a) {
                        const Vec3 dl = entry_look_dir(fframe, K, ref.square, a, b, look_side);
                        const Vec3 d = pl.to_world_direction(dl);
                        for (size_t k = 0; k < n_use; ++k) {
                            const Vec2 st = pts[k];
                            const Vec3 o = pl.to_world(fg.point(st));
                            queries_a.push_back(make_query(o, d, w, fa.cell, fa.face,
                                                           static_cast<int32_t>(keys_a.size()), t_min, t_max));
                            keys_a.push_back(
                                mix64(0x67617a655f6c6f6fULL ^ static_cast<std::uint64_t>(queries_a.size())));
                        }
                    }
                }
                added = true;
            }
            if (added) {
                ++rep.active_faces_sampled;
            }
        }

        rep.rays = queries_a.size();
        const size_t na = queries_a.size();
        if (na > 0) {
            std::vector<int32_t> cpu_cell(na, -1), cpu_face(na, -1);
            std::vector<float> cpu_t(na, -1.0f);
#pragma omp parallel for schedule(static)
            for (long i = 0; i < static_cast<long>(na); ++i) {
                const size_t k = static_cast<size_t>(i);
                CarrierHit h;
                if (carrier.first_region(query_origin(queries_a[k]), query_dir(queries_a[k]), queries_a[k].ids[0],
                                         keys_a[k], &h, nullptr)) {
                    cpu_cell[k] = h.cell;
                    cpu_face[k] = h.face;
                    cpu_t[k] = static_cast<float>(h.distance);
                }
            }

            std::vector<int32_t> sink_c(na, -1), sink_f(na, -1);
            const auto t_s0 = Clock::now();
            for (size_t k = 0; k < na; ++k) {
                CarrierHit h;
                if (carrier.first_region(query_origin(queries_a[k]), query_dir(queries_a[k]), queries_a[k].ids[0],
                                         keys_a[k], &h, nullptr)) {
                    sink_c[k] = h.cell;
                    sink_f[k] = h.face;
                } else {
                    sink_c[k] = -1;
                    sink_f[k] = -1;
                }
            }
            rep.cpu_serial_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_s0).count();

            const auto t_p0 = Clock::now();
#pragma omp parallel for schedule(static)
            for (long i = 0; i < static_cast<long>(na); ++i) {
                const size_t k = static_cast<size_t>(i);
                CarrierHit h;
                if (carrier.first_region(query_origin(queries_a[k]), query_dir(queries_a[k]), queries_a[k].ids[0],
                                         keys_a[k], &h, nullptr)) {
                    sink_c[k] = h.cell;
                    sink_f[k] = h.face;
                } else {
                    sink_c[k] = -1;
                    sink_f[k] = -1;
                }
            }
            rep.cpu_omp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_p0).count();

            (void)runner.trace(gpu_scene, queries_a, nullptr, 5);
            const auto boost_t0 = Clock::now();
            while (std::chrono::duration<double, std::milli>(Clock::now() - boost_t0).count() < 250.0) {
                (void)runner.trace(gpu_scene, queries_a, nullptr, 20);
            }

            std::vector<GpuGazeLookHit> hits_a;
            std::vector<double> all_gpu_ms, wall_ms_vec;
            for (int r = 0; r < std::max(1, opts.bench_reps); ++r) {
                double wall_ms = 0.0;
                const auto v = runner.trace(gpu_scene, queries_a, &hits_a, opts.bench_iters, &wall_ms);
                all_gpu_ms.insert(all_gpu_ms.end(), v.begin(), v.end());
                wall_ms_vec.push_back(wall_ms);
            }
            rep.gpu_dispatch_ms = median_of(all_gpu_ms);
            rep.gpu_roundtrip_ms = median_of(wall_ms_vec);

            double t_err_sum = 0.0;
            uint64_t both_hit = 0;
            for (size_t k = 0; k < na; ++k) {
                const GpuGazeLookHit& g = hits_a[k];
                const bool gpu_sky = g.ids[3] != 0;
                const bool cpu_sky = cpu_cell[k] < 0;
                if (gpu_sky)
                    ++rep.sky_rays_gpu;
                else
                    ++rep.hit_rays_gpu;
                if (cpu_sky)
                    ++rep.sky_rays_cpu;
                else
                    ++rep.hit_rays_cpu;
                if (gpu_sky == cpu_sky) {
                    if (gpu_sky) {
                        ++rep.exact_face_sky_match;
                        ++rep.cell_sky_match;
                    } else if (g.ids[0] == cpu_cell[k]) {
                        ++rep.cell_sky_match;
                        if (g.ids[1] == cpu_face[k]) {
                            ++rep.exact_face_sky_match;
                        }
                    }
                }
                if (!gpu_sky && !cpu_sky) {
                    const double tg = static_cast<double>(g.pos_t[3]);
                    const double tc = static_cast<double>(cpu_t[k]);
                    const double re = std::fabs(tg - tc) / std::max<double>(1.0e-4, std::fabs(tc));
                    t_err_sum += re;
                    ++both_hit;
                    rep.max_rel_t_err = std::max(rep.max_rel_t_err, re);
                }
            }
            rep.face_sky_parity_pct = 100.0 * static_cast<double>(rep.exact_face_sky_match) / static_cast<double>(na);
            rep.cell_sky_parity_pct = 100.0 * static_cast<double>(rep.cell_sky_match) / static_cast<double>(na);
            rep.mean_rel_t_err = both_hit > 0 ? t_err_sum / static_cast<double>(both_hit) : 0.0;
            rep.speedup_vs_serial_dispatch = rep.gpu_dispatch_ms > 0.0 ? rep.cpu_serial_ms / rep.gpu_dispatch_ms : 0.0;
            rep.speedup_vs_omp_dispatch = rep.gpu_dispatch_ms > 0.0 ? rep.cpu_omp_ms / rep.gpu_dispatch_ms : 0.0;
            rep.speedup_vs_serial_roundtrip =
                rep.gpu_roundtrip_ms > 0.0 ? rep.cpu_serial_ms / rep.gpu_roundtrip_ms : 0.0;
        }

        // ---------------- Part B: gaze::look_seen comparison on asked faces ----------------
        struct LsCand {
            gaze::Face face{};
            std::vector<gaze::Port> in;
            size_t shared_skipped = 0;
        };
        std::vector<LsCand> cands;
        uint64_t total_ls_nonshared = 0;
        rep.ls_asked_faces = frame.region.asked.size();
        for (const gaze::Face& f : frame.region.asked) {
            if (f.cell < 0 || f.cell >= n_cells || !world.cell(f.cell).geometry.has_region()) {
                continue;
            }
            const CellPieces& info = get_info(f.cell);
            LsCand c;
            c.face = f;
            for (int e = 0; e < info.entries->in_count(); ++e) {
                const int p = info.entries->in_ref[static_cast<size_t>(e)].piece;
                if (info.entries->pieces[static_cast<size_t>(p)].face != f.face) {
                    continue;
                }
                if (info.piece_shared[static_cast<size_t>(p)]) {
                    ++c.shared_skipped;
                    continue;
                }
                c.in.push_back(gaze::Port{f.cell, e});
            }
            total_ls_nonshared += c.in.size();
            if (!c.in.empty()) {
                cands.push_back(std::move(c));
            }
        }
        const uint64_t ls_budget = std::max<uint64_t>(1, opts.max_entries_look_seen);
        const size_t ls_stride =
            total_ls_nonshared > 0
                ? static_cast<size_t>(std::max<uint64_t>(1, (total_ls_nonshared + ls_budget - 1) / ls_budget))
                : 1;
        std::vector<LsCand> ls_sel;
        for (size_t i = 0; i < cands.size(); i += ls_stride) {
            ls_sel.push_back(std::move(cands[i]));
        }
        rep.ls_faces = ls_sel.size();

        std::vector<std::vector<gaze::Relation>> ls_rel(ls_sel.size());
        gaze::LookCounts ls_done;
        if (!ls_sel.empty()) {
            std::exception_ptr failure;
            const auto ls_t0 = Clock::now();
#pragma omp parallel
            {
                gaze::LookCounts here;
#pragma omp for schedule(dynamic, 1)
                for (long k = 0; k < static_cast<long>(ls_sel.size()); ++k) {
                    const auto uk = static_cast<size_t>(k);
                    try {
                        ls_rel[uk] = gaze::look_seen(world, ls_sel[uk].face, ls_sel[uk].in, counts, &here, 0);
                    } catch (...) {
#pragma omp critical(gaze_look_gpu_ls_failure)
                        {
                            if (!failure) {
                                failure = std::current_exception();
                            }
                        }
                    }
                }
#pragma omp critical(gaze_look_gpu_ls_counts)
                { ls_done.add(here); }
            }
            rep.ls_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - ls_t0).count();
            rep.ls_cpu_points = ls_done.points;
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        size_t n_slots = 0;
        for (size_t fi = 0; fi < ls_sel.size(); ++fi) {
            if (ls_rel[fi].size() != ls_sel[fi].in.size()) {
                throw std::runtime_error("gaze::look_seen returned relation count != in count");
            }
            rep.ls_entries += ls_sel[fi].in.size();
            rep.ls_shared_entries_skipped += ls_sel[fi].shared_skipped;
            n_slots += ls_sel[fi].in.size();
        }

        std::vector<double> slot_nu(n_slots, 0.0);
        std::vector<int> slot_origin_face(n_slots, -1);
        std::vector<const gaze::Relation*> slot_rel(n_slots, nullptr);
        size_t s_idx = 0;
        for (size_t fi = 0; fi < ls_sel.size(); ++fi) {
            const CellPieces& info = get_info(ls_sel[fi].face.cell);
            for (size_t j = 0; j < ls_sel[fi].in.size(); ++j) {
                const int e = ls_sel[fi].in[j].entry;
                slot_nu[s_idx] = static_cast<double>(info.entries->in_measure[static_cast<size_t>(e)]);
                slot_origin_face[s_idx] = ls_sel[fi].face.face;
                slot_rel[s_idx] = &ls_rel[fi][j];
                ++s_idx;
            }
        }

        std::vector<GpuGazeLookQuery> queries_b;
        std::vector<size_t> slot_ray_begin(n_slots + 1, 0);
        s_idx = 0;
        const Real part_dir = Real(1) / static_cast<Real>(look_side * look_side);
        const size_t want_pts = static_cast<size_t>(std::max(1, counts.look_points) * std::max(1, counts.look_points));
        for (size_t fi = 0; fi < ls_sel.size(); ++fi) {
            const CellPieces& info = get_info(ls_sel[fi].face.cell);
            const UnifiedCell& cell = *info.cell;
            const FaceGeometry& fg = cell.geometry.faces[static_cast<size_t>(ls_sel[fi].face.face)];
            const Frame fframe = fg.frame();
            const Placement& pl = cell.placement;
            const int K = cell.geometry.K;
            for (size_t j = 0; j < ls_sel[fi].in.size(); ++j) {
                const int e = ls_sel[fi].in[j].entry;
                const EntryRef ref = info.entries->in_ref[static_cast<size_t>(e)];
                const Real nu = info.entries->in_measure[static_cast<size_t>(e)];
                const std::vector<Vec2>& pts = info.piece_samples[static_cast<size_t>(ref.piece)];
                const size_t n_use = std::min(pts.size(), want_pts);
                if (n_use > 0 && nu > Real(0)) {
                    const Real w = nu * part_dir / static_cast<Real>(n_use);
                    for (int b = 0; b < look_side; ++b) {
                        for (int a = 0; a < look_side; ++a) {
                            const Vec3 dl = entry_look_dir(fframe, K, ref.square, a, b, look_side);
                            const Vec3 d = pl.to_world_direction(dl);
                            for (size_t m = 0; m < n_use; ++m) {
                                const Vec2 st = pts[m];
                                const Vec3 o = pl.to_world(fg.point(st));
                                queries_b.push_back(make_query(o, d, w, ls_sel[fi].face.cell, ls_sel[fi].face.face,
                                                               static_cast<int32_t>(s_idx), t_min, t_max));
                            }
                        }
                    }
                }
                ++s_idx;
                slot_ray_begin[s_idx] = queries_b.size();
            }
        }
        rep.ls_rays = queries_b.size();

        std::vector<GpuGazeLookHit> hits_b;
        std::vector<double> all_b_ms;
        if (!queries_b.empty()) {
            (void)runner.trace(gpu_scene, queries_b, nullptr, 5);
            const auto boost_t0 = Clock::now();
            while (std::chrono::duration<double, std::milli>(Clock::now() - boost_t0).count() < 250.0) {
                (void)runner.trace(gpu_scene, queries_b, nullptr, 20);
            }
            for (int r = 0; r < std::max(1, opts.bench_reps); ++r) {
                const auto v = runner.trace(gpu_scene, queries_b, &hits_b, opts.bench_iters, nullptr);
                all_b_ms.insert(all_b_ms.end(), v.begin(), v.end());
            }
        }
        rep.ls_gpu_dispatch_ms = median_of(all_b_ms);
        rep.ls_speedup_dispatch = rep.ls_gpu_dispatch_ms > 0.0 ? rep.ls_cpu_ms / rep.ls_gpu_dispatch_ms : 0.0;

        if (n_slots > 0) {
            std::vector<std::unique_ptr<HitLookup>> hlook(static_cast<size_t>(n_cells));
            const auto ensure_hlook = [&](int c) {
                if (c >= 0 && c < n_cells && !hlook[static_cast<size_t>(c)]) {
                    auto hl = std::make_unique<HitLookup>();
                    hl->build(world, c);
                    hlook[static_cast<size_t>(c)] = std::move(hl);
                }
            };
            for (const GpuGazeLookHit& h : hits_b) {
                if (h.ids[3] == 0) {
                    ensure_hlook(h.ids[0]);
                }
            }
            for (size_t fi = 0; fi < ls_sel.size(); ++fi) {
                ensure_hlook(ls_sel[fi].face.cell);
                for (const gaze::Relation& r : ls_rel[fi]) {
                    for (const gaze::Seen& s : r.seen) {
                        ensure_hlook(s.out.cell);
                    }
                }
            }

            std::vector<std::unordered_map<uint64_t, double>> slot_mu_b(n_slots);
            std::vector<double> sky_gpu(n_slots, 0.0), lost_gpu(n_slots, 0.0);
#pragma omp parallel for schedule(static)
            for (long ls = 0; ls < static_cast<long>(n_slots); ++ls) {
                const size_t s = static_cast<size_t>(ls);
                auto& mu_map = slot_mu_b[s];
                double sky = 0.0, lost = 0.0;
                for (size_t ridx = slot_ray_begin[s]; ridx < slot_ray_begin[s + 1]; ++ridx) {
                    const GpuGazeLookHit& h = hits_b[ridx];
                    const double w = static_cast<double>(queries_b[ridx].dir_weight[3]);
                    if (h.ids[3] != 0 || h.ids[0] < 0) {
                        sky += w;
                        continue;
                    }
                    const int hc = h.ids[0], hf = h.ids[1];
                    const HitLookup& hl = *hlook[static_cast<size_t>(hc)];
                    const UnifiedCell& hcell = *hl.cell;
                    Vec3 hp{static_cast<Real>(h.pos_t[0]), static_cast<Real>(h.pos_t[1]),
                            static_cast<Real>(h.pos_t[2])};
                    const Vec2 there =
                        hcell.geometry.faces[static_cast<size_t>(hf)].coords(hcell.placement.to_local(hp));
                    int piece_there = hl.at(hf, there);
                    if (piece_there >= 0 && hl.piece_shared[static_cast<size_t>(piece_there)]) {
                        piece_there = -1;
                    }
                    if (piece_there < 0) {
                        lost += w;
                        continue;
                    }
                    std::pair<int, Real> held[4];
                    const Frame hframe = hcell.geometry.faces[static_cast<size_t>(hf)].frame();
                    const Vec3 into = Real(-1) * hcell.placement.to_local_direction(query_dir(queries_b[ridx]));
                    const int n_held = squares_holding_into(hframe, into, hcell.geometry.K, held);
                    const int first_out = hl.entries->out_group[static_cast<size_t>(piece_there)].first;
                    for (int k = 0; k < n_held; ++k) {
                        const int out_e = first_out + held[k].first;
                        if (out_e >= 0 && out_e < hl.entries->out_count()) {
                            mu_map[port_key(hc, out_e)] += w * static_cast<double>(held[k].second);
                        }
                    }
                }
                sky_gpu[s] = sky;
                lost_gpu[s] = lost;
            }

            std::unordered_map<FacePair, double, FacePairHash> face_mu_cpu, face_mu_gpu;
            double face_sky_cpu = 0.0, face_sky_gpu = 0.0, b1_abs_err = 0.0, b1_total_nu = 0.0;
            double l1_mu_sum = 0.0, sky_l1_sum = 0.0;
            size_t valid_slots = 0;
            for (size_t s = 0; s < n_slots; ++s) {
                const gaze::Relation& r = *slot_rel[s];
                const int in_c = r.in.cell, in_f = slot_origin_face[s];
                double sky_c = 0.0;
                std::unordered_map<uint64_t, double> mu_c;
                mu_c.reserve(r.seen.size() * 2);
                for (const gaze::Seen& seen : r.seen) {
                    mu_c[port_key(seen.out.cell, seen.out.entry)] += static_cast<double>(seen.measure);
                    const int of =
                        hlook[static_cast<size_t>(seen.out.cell)]->out_face[static_cast<size_t>(seen.out.entry)];
                    face_mu_cpu[FacePair{in_c, in_f, seen.out.cell, of}] += static_cast<double>(seen.measure);
                }
                for (const gaze::SkySeen& sk : r.sky) {
                    sky_c += static_cast<double>(sk.measure);
                }
                double l1 = 0.0, mu_b1 = 0.0;
                for (const auto& [key, vc] : mu_c) {
                    auto it = slot_mu_b[s].find(key);
                    l1 += (it != slot_mu_b[s].end()) ? std::fabs(it->second - vc) : std::fabs(vc);
                }
                for (const auto& [key, vg] : slot_mu_b[s]) {
                    if (mu_c.find(key) == mu_c.end()) {
                        l1 += std::fabs(vg);
                    }
                    mu_b1 += vg;
                }
                for (size_t ridx = slot_ray_begin[s]; ridx < slot_ray_begin[s + 1]; ++ridx) {
                    const GpuGazeLookHit& h = hits_b[ridx];
                    if (h.ids[3] == 0 && h.ids[0] >= 0) {
                        const double w = static_cast<double>(queries_b[ridx].dir_weight[3]);
                        face_mu_gpu[FacePair{in_c, in_f, h.ids[0], h.ids[1]}] += w;
                    }
                }
                face_sky_cpu += sky_c;
                face_sky_gpu += sky_gpu[s];
                const double nu = std::max<double>(0.0, slot_nu[s]);
                if (nu > 0.0) {
                    ++valid_slots;
                    l1_mu_sum += l1 / nu;
                    sky_l1_sum += std::fabs(sky_gpu[s] - sky_c) / nu;
                    b1_abs_err += std::fabs(mu_b1 + sky_gpu[s] + lost_gpu[s] - nu);
                    b1_total_nu += nu;
                }
            }

            double mu_l1_all = 0.0, mu_cpu_all = 0.0;
            for (const auto& [fp, vc] : face_mu_cpu) {
                auto it = face_mu_gpu.find(fp);
                const double vg = it != face_mu_gpu.end() ? it->second : 0.0;
                mu_l1_all += std::fabs(vg - vc);
                mu_cpu_all += vc;
            }
            for (const auto& [fp, vg] : face_mu_gpu) {
                if (face_mu_cpu.find(fp) == face_mu_cpu.end()) {
                    mu_l1_all += std::fabs(vg);
                }
            }
            rep.ls_mu_face_l1_rel = mu_cpu_all > 0.0 ? mu_l1_all / mu_cpu_all : 0.0;
            rep.ls_sky_rel_err = face_sky_cpu > 0.0 ? std::fabs(face_sky_gpu - face_sky_cpu) / face_sky_cpu : 0.0;
            rep.ls_entry_mu_l1_mean = valid_slots > 0 ? l1_mu_sum / static_cast<double>(valid_slots) : 0.0;
            rep.ls_entry_sky_l1_mean = valid_slots > 0 ? sky_l1_sum / static_cast<double>(valid_slots) : 0.0;
            rep.ls_b1_rel_err = b1_total_nu > 0.0 ? b1_abs_err / b1_total_nu : 0.0;
        }

        return rep;
    }

}  // namespace bolt::vk
