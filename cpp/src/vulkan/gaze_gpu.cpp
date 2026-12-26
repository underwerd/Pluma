// GPU Region-TLAS Gaze look-transfer host wrapper and Pluma CPU visibility / look_seen
// verification. Uses GpuScene::region_tlas with existing region face lookup buffers.

#include "bolt/vulkan/gaze_gpu.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt::vk {

    namespace {

        using Clock = std::chrono::steady_clock;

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

        // Public-header equivalent of PieceGrid::at built from CellEntries.
        struct HitLookup {
            const UnifiedCell* cell = nullptr;
            const CellEntries* entries = nullptr;
            std::vector<char> piece_shared;
            std::vector<int32_t> out_face;
            std::vector<int32_t> face_grid_base;
            std::vector<int32_t> grid_offsets;
            std::vector<int32_t> grid_whole;
            std::vector<int32_t> grid_pieces;

            void build(gaze::World& world, int c) {
                cell = &world.cell(c);
                const gaze::Asset& asset = world.asset(c);
                entries = &asset.entries;
                const size_t np = entries->pieces.size();
                piece_shared.resize(np, 0);
                for (size_t p = 0; p < np; ++p) {
                    piece_shared[p] = world.piece_across(c, static_cast<int>(p)).cell >= 0 ? 1 : 0;
                }
                out_face.resize(static_cast<size_t>(entries->out_count()));
                for (int e = 0; e < entries->out_count(); ++e) {
                    const EntryRef ref = entries->out_ref[static_cast<size_t>(e)];
                    out_face[static_cast<size_t>(e)] = entries->pieces[static_cast<size_t>(ref.piece)].face;
                }
                const int nf = static_cast<int>(cell->geometry.faces.size());
                face_grid_base.assign(static_cast<size_t>(nf), 0);
                int32_t total_cells = 0;
                for (int f = 0; f < nf; ++f) {
                    face_grid_base[static_cast<size_t>(f)] = total_cells;
                    const FaceGeometry& fg = cell->geometry.faces[static_cast<size_t>(f)];
                    total_cells += std::max(1, fg.grid.nu) * std::max(1, fg.grid.nv);
                }
                grid_offsets.assign(static_cast<size_t>(total_cells) + 1, 0);
                grid_whole.assign(static_cast<size_t>(total_cells), -1);
                grid_pieces.resize(np);
                for (size_t p = 0; p < np; ++p) {
                    const EntryPiece& ep = entries->pieces[p];
                    const int nu = std::max(1, cell->geometry.faces[static_cast<size_t>(ep.face)].grid.nu);
                    const int g = face_grid_base[static_cast<size_t>(ep.face)] + ep.iu + nu * ep.iv;
                    ++grid_offsets[static_cast<size_t>(g + 1)];
                }
                for (int32_t g = 0; g < total_cells; ++g) {
                    grid_offsets[static_cast<size_t>(g + 1)] += grid_offsets[static_cast<size_t>(g)];
                }
                std::vector<int32_t> cursor(grid_offsets.begin(), grid_offsets.end() - 1);
                for (size_t p = 0; p < np; ++p) {
                    const EntryPiece& ep = entries->pieces[p];
                    const int nu = std::max(1, cell->geometry.faces[static_cast<size_t>(ep.face)].grid.nu);
                    const int g = face_grid_base[static_cast<size_t>(ep.face)] + ep.iu + nu * ep.iv;
                    grid_pieces[static_cast<size_t>(cursor[static_cast<size_t>(g)]++)] = static_cast<int32_t>(p);
                }
                for (int f = 0; f < nf; ++f) {
                    const FaceGeometry& fg = cell->geometry.faces[static_cast<size_t>(f)];
                    const int nu = std::max(1, fg.grid.nu), nv = std::max(1, fg.grid.nv);
                    const int base = face_grid_base[static_cast<size_t>(f)];
                    for (int g_local = 0; g_local < nu * nv; ++g_local) {
                        const int g = base + g_local;
                        const int32_t b = grid_offsets[static_cast<size_t>(g)];
                        const int32_t e = grid_offsets[static_cast<size_t>(g + 1)];
                        if (e - b == 1) {
                            const int p = grid_pieces[static_cast<size_t>(b)];
                            const Real a = area(entries->pieces[static_cast<size_t>(p)].polygons);
                            if (a * static_cast<Real>(nu * nv) >= Real(1) - numerics().piece_sliver) {
                                grid_whole[static_cast<size_t>(g)] = p;
                            }
                        }
                    }
                }
            }

            int at(int face, Vec2 st) const {
                if (face < 0 || face >= static_cast<int>(cell->geometry.faces.size())) {
                    return -1;
                }
                const FaceGeometry& fg = cell->geometry.faces[static_cast<size_t>(face)];
                const int nu = std::max(1, fg.grid.nu), nv = std::max(1, fg.grid.nv);
                const int iu = std::clamp(static_cast<int>(st.x * static_cast<Real>(nu)), 0, nu - 1);
                const int iv = std::clamp(static_cast<int>(st.y * static_cast<Real>(nv)), 0, nv - 1);
                const int g = face_grid_base[static_cast<size_t>(face)] + iu + nu * iv;
                const int32_t w = grid_whole[static_cast<size_t>(g)];
                if (w >= 0) {
                    return w;
                }
                Real best = -std::numeric_limits<Real>::infinity();
                int found = -1;
                for (int32_t k = grid_offsets[static_cast<size_t>(g)]; k < grid_offsets[static_cast<size_t>(g + 1)];
                     ++k) {
                    const int p = grid_pieces[static_cast<size_t>(k)];
                    for (const Polygon& poly : entries->pieces[static_cast<size_t>(p)].polygons) {
                        const Real margin = inside_margin(poly, st);
                        if (margin > best) {
                            best = margin;
                            found = p;
                        }
                    }
                }
                return best >= -numerics().entry_settle / static_cast<Real>(std::max(nu, nv)) ? found : -1;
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
        const VkMemoryPropertyFlags base_host =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(ctx_->physical_device(), &mp);
        const VkMemoryPropertyFlags want_cached = base_host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        bool has_cached = false;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mp.memoryTypes[i].propertyFlags & want_cached) == want_cached) {
                has_cached = true;
                break;
            }
        }
        const VkMemoryPropertyFlags host_props = has_cached ? want_cached : base_host;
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
        const int n_iter = std::clamp(iters, 1, 200);
        ensure_capacity(static_cast<uint32_t>(queries.size()));
        bind_scene(scene);

        const auto t0 = Clock::now();
        const uint32_t count = static_cast<uint32_t>(queries.size());
        const VkDeviceSize q_bytes = static_cast<VkDeviceSize>(count) * sizeof(GpuGazeLookQuery);
        const VkDeviceSize h_bytes = static_cast<VkDeviceSize>(count) * sizeof(GpuGazeLookHit);
        std::memcpy(query_staging_.mapped, queries.data(), static_cast<size_t>(q_bytes));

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
        if (hits != nullptr) {
            hits->resize(queries.size());
            std::memcpy(hits->data(), hit_staging_.mapped, static_cast<size_t>(h_bytes));
        }
        if (wall_ms != nullptr) {
            *wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        return ms;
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
