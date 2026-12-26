#include "bolt/vulkan/operator_build_gpu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>

#include "bolt/core/for_all.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/box_index.hpp"
#include "bolt/vulkan/scene_gpu.hpp"
#include "../frontend/formula/formula_geometry.hpp"
#include "../frontend/formula/formula_tau.hpp"

namespace bolt::vk {
    namespace {
        using Clock = std::chrono::steady_clock;
        using detail::TauHits;
        using Layers = detail::TriangleTree::Layers;
        using detail::TauRay;
        constexpr uint32_t NONE = UINT32_MAX;
        constexpr uint32_t CAPACITY = 8;
        constexpr uint32_t GROUP = 64;

        struct GpuLayers {
            uint32_t count, recovered;
            struct Hit {
                Real t;
                uint32_t piece;
            } hits[CAPACITY];
        };
        struct LocalPiece {
            Vec3 base;
            uint32_t next;
            Vec3 e1;
            uint32_t index;
            Vec3 e2;
            uint32_t leaf;
        };
        struct Node {
            Vec3 lo;
            uint32_t skip;
            Vec3 hi;
            uint32_t leaf;
        };
        struct Push {
            Vec3 translation;
            uint32_t count, first_tri, num_tri, num_nodes;
        };
        static_assert(sizeof(TauRay) == 32 && sizeof(LocalPiece) == 48 && sizeof(Node) == 32);
        static_assert(sizeof(GpuLayers) == 72 && sizeof(Push) == 28);

        // The BLAS contains uncut parents assigned by centroid. A parent's links are only the
        // interior pieces in this batch, including those owned across an instance boundary.
        struct Cell {
            uint32_t first = NONE;
            std::vector<uint32_t> heads;
            std::vector<LocalPiece> local;
            std::vector<Node> nodes;

            Cell(const std::vector<Piece>& pieces, const std::vector<uint32_t>& global) {
                std::vector<int> members;
                std::vector<Box3> boxes(pieces.size(), empty_box());
                uint32_t last = 0;
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    const Piece& p = pieces[j];
                    if (p.face >= 0) {
                        continue;
                    }
                    const auto g = global.at(p.triangle);
                    first = std::min(first, g);
                    last = std::max(last, g);
                    for (Vec3 v : p.p) {
                        widen(&boxes[j], v);
                    }
                    members.push_back(static_cast<int>(j));
                }
                if (members.empty()) {
                    return;
                }
                heads.assign(last - first + 1, NONE);

                // Flatten the local padded slabs in preorder with escape links. These are a guard
                // against hardware misses, particularly for patch rays originating on the mesh.
                // Use the same split and leaf size as formula_geometry's TriangleTree.
                std::vector<uint32_t> leaf(pieces.size());
                const auto build = [&](auto&& self, int begin, int end) -> void {
                    const uint32_t id = static_cast<uint32_t>(nodes.size());
                    Box3 bounds = boxes[members[begin]];
                    for (int k = begin + 1; k < end; ++k) {
                        const Box3& b = boxes[members[k]];
                        widen(&bounds, b.lo);
                        widen(&bounds, b.hi);
                    }
                    const Vec3 extent = bounds.hi - bounds.lo;
                    const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
                    bounds = padded(bounds, numerics().piece_tree_pad * extent[axis]);
                    nodes.push_back({bounds.lo, 0, bounds.hi, 0});
                    if (end - begin <= 4) {
                        for (int k = begin; k < end; ++k) {
                            leaf[members[k]] = id;
                        }
                        nodes[id].leaf = (static_cast<uint32_t>(begin) << 3) | static_cast<uint32_t>(end - begin);
                    } else {
                        const int mid = begin + (end - begin) / 2;
                        const auto centre = [&](int j) { return boxes[j].lo[axis] + boxes[j].hi[axis]; };
                        std::nth_element(members.begin() + begin, members.begin() + mid, members.begin() + end,
                                         [&](int a, int b) { return centre(a) < centre(b); });
                        self(self, begin, mid);
                        self(self, mid, end);
                    }
                    nodes[id].skip = static_cast<uint32_t>(nodes.size());
                };
                build(build, 0, static_cast<int>(members.size()));
                local.reserve(members.size());
                for (int j : members) {
                    const auto& p = pieces[j].p;
                    uint32_t& head = heads[global[pieces[j].triangle] - first];
                    local.push_back({p[0], head, p[1] - p[0], static_cast<uint32_t>(j), p[2] - p[0], leaf[j]});
                    head = static_cast<uint32_t>(local.size() - 1);
                }
            }
        };

        void reference(const detail::TriangleTree& tree, const TauRay& ray, Layers& hits) {
            tree.all_hits(ray.origin, ray.direction, ray.t_max, &hits);
            if (ray.t_min > 0) {
                std::erase_if(hits, [&](const auto& h) { return h.first <= ray.t_min; });
            }
        }
    }  // namespace

    struct ScopedFormulaTauGpu::Impl final : detail::TauTracer {
        const VkContext& ctx;
        const Scene& scene;
        const GpuScene& gpu;
        const bool audit;
        std::vector<uint32_t> global;
        std::mutex mutex;
        OperatorBuildStats total;
        ComputePipeline pipe{};
        TimestampProfiler timer;
        GpuBuffer rays{}, heads{}, local{}, nodes{}, results{};
        uint32_t max_range = 0, max_batch = 0;
        static constexpr VkMemoryPropertyFlags HOST =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryPropertyFlags readback = HOST;

        Impl(const VkContext& ctx, const Scene& scene, const GpuScene& gpu, bool audit)
            : ctx(ctx), scene(scene), gpu(gpu), audit(audit), global(scene.triangles.size(), NONE),
              timer(ctx.create_profiler(1)) {
            if (!gpu.scene_tlas || !gpu.cell_tri_offset || gpu.host_tri_meta.size() != global.size()) {
                throw std::invalid_argument("Tau requires the uploaded scene");
            }
            for (uint32_t g = 0; g < global.size(); ++g) {
                const auto& meta = gpu.host_tri_meta[g];
                const auto& p = scene.triangles.at(meta.orig_tri_idx).p;
                if (global[meta.orig_tri_idx] != NONE || std::memcmp(&p[0], meta.p0, sizeof(Vec3)) ||
                    std::memcmp(&p[1], meta.p1, sizeof(Vec3)) || std::memcmp(&p[2], meta.p2, sizeof(Vec3))) {
                    throw std::invalid_argument("Tau scene geometry differs from the Scene-TLAS");
                }
                global[meta.orig_tri_idx] = g;
            }
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &memory);
            constexpr auto cached = HOST | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                if ((memory.memoryTypes[i].propertyFlags & cached) == cached) {
                    readback = cached;
                }
            }
            max_range = props.limits.maxStorageBufferRange;
            const uint64_t groups = props.limits.maxComputeWorkGroupCount[0];
            max_batch =
                static_cast<uint32_t>(std::min<uint64_t>({1u << 20, groups * GROUP, max_range / sizeof(GpuLayers)}));
            std::vector<VkDescriptorSetLayoutBinding> bindings(7);
            for (uint32_t i = 0; i < bindings.size(); ++i) {
                bindings[i] = {
                    i, i == 0 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                    VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            }
            pipe =
                ctx.create_compute_pipeline(VkContext::shader_path("cell_tau_build.comp.spv"), bindings, sizeof(Push));
        }

        ~Impl() override {
            ctx.destroy_compute_pipeline(pipe);
            for (auto* b : {&rays, &heads, &local, &nodes, &results}) {
                ctx.destroy_buffer(*b);
            }
        }

        // Coherent, persistent storage. A complete cell (both families) usually fits a single submit.
        void ensure(GpuBuffer& buffer, std::size_t bytes, VkMemoryPropertyFlags flags = HOST) {
            if (buffer.size < bytes) {
                ctx.destroy_buffer(buffer);
                const auto size = std::min<std::size_t>(max_range, std::bit_ceil(bytes));
                buffer = ctx.create_buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, flags);
            }
        }

        template <class T> void upload(GpuBuffer& buffer, const std::vector<T>& v) {
            const std::size_t bytes = v.size() * sizeof(T);
            ensure(buffer, bytes);
            std::memcpy(buffer.mapped, v.data(), bytes);
        }

        void bind() {
            VkWriteDescriptorSetAccelerationStructureKHR as{};
            as.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &gpu.scene_tlas.handle;
            const GpuBuffer* buffers[] = {&gpu.cell_tri_offset, &rays, &heads, &local, &nodes, &results};
            VkDescriptorBufferInfo infos[6]{};
            VkWriteDescriptorSet writes[7]{};
            for (uint32_t i = 0; i < 7; ++i) {
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe.desc_set;
                w.dstBinding = i;
                w.descriptorCount = 1;
                if (i == 0) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                    w.pNext = &as;
                } else {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    infos[i - 1] = {buffers[i - 1]->handle, 0, VK_WHOLE_SIZE};
                    w.pBufferInfo = &infos[i - 1];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), 7, writes, 0, nullptr);
        }

        void dispatch(Vec3 origin, const Cell& cell, std::span<const TauRay> batch, GpuLayers* found) {
            // Queue, command pool, descriptors and staging storage are shared by formula workers.
            // Never run a task loop under this lock. Nested cells can execute on a waiting worker.
            std::lock_guard lock(mutex);
            const auto start = Clock::now();
            const auto count = std::min<std::size_t>(batch.size(), max_batch);
            ensure(rays, count * sizeof(TauRay));
            ensure(results, count * sizeof(GpuLayers), readback);
            upload(heads, cell.heads);
            upload(local, cell.local);
            upload(nodes, cell.nodes);
            bind();

            while (!batch.empty()) {
                const uint32_t n = static_cast<uint32_t>(std::min<std::size_t>(count, batch.size()));
                const Push pc{origin, n, cell.first, static_cast<uint32_t>(cell.heads.size()),
                              static_cast<uint32_t>(cell.nodes.size())};
                std::memcpy(rays.mapped, batch.data(), n * sizeof(TauRay));
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    timer.reset(cmd);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                            nullptr);
                    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    const auto id = timer.begin(cmd, "cell_tau_build");
                    vkCmdDispatch(cmd, (n + GROUP - 1) / GROUP, 1, 1);
                    timer.end(cmd, id);
                    VkMemoryBarrier barrier{};
                    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                         &barrier, 0, nullptr, 0, nullptr);
                });
                total.kernel_ms += timer.resolve().front().milliseconds;
                ++total.submits;
                std::memcpy(found, results.mapped, n * sizeof(GpuLayers));
                found += n;
                batch = batch.subspan(n);
            }
            ++total.batches;
            total.dispatch_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        bool trace(const Scene& source, Vec3 origin, const std::vector<Piece>& pieces, const detail::TauTree& cpu_tree,
                   std::span<const TauRay> batch, TauHits& out) override {
            if (&source != &scene || batch.empty()) {
                return false;
            }
            Cell cell(pieces, global);
            if (cell.local.empty() || cell.heads.size() * sizeof(uint32_t) > max_range ||
                cell.local.size() * sizeof(LocalPiece) > max_range || cell.nodes.size() * sizeof(Node) > max_range) {
                return false;
            }
            auto lists = std::make_unique_for_overwrite<GpuLayers[]>(batch.size());
            dispatch(origin, cell, batch, lists.get());

            // Only exceptional rays revisit the CPU tree. The original walk evaluates
            // parent barycentrics, per-piece facing and material events at the returned t's.
            OperatorBuildStats stats;
            out.starts.resize(batch.size() + 1);
            out.layers.reserve(batch.size() * 2);
            Layers fallback;
            for (std::size_t i = 0; i < batch.size(); ++i) {
                const auto& list = lists[i];
                if (list.count > CAPACITY) {
                    ++stats.overflow_rays;
                    reference(cpu_tree(), batch[i], fallback);
                    out.layers.insert(out.layers.end(), fallback.begin(), fallback.end());
                } else {
                    stats.recovered_hits += list.recovered;
                    for (uint32_t k = 0; k < list.count; ++k) {
                        out.layers.emplace_back(list.hits[k].t, static_cast<int>(list.hits[k].piece));
                    }
                }
                out.starts[i + 1] = out.layers.size();
                stats.rays += batch[i].t_max > batch[i].t_min;
                stats.max_hits = std::max<uint64_t>(stats.max_hits, out[i].size());
            }
            if (audit) {
                const auto& tree = cpu_tree();
                constexpr std::size_t BLOCK = 256;
                for_all((batch.size() + BLOCK - 1) / BLOCK, 1, [&](std::size_t block) {
                    Layers check;
                    for (std::size_t i = block * BLOCK; i < std::min(batch.size(), (block + 1) * BLOCK); ++i) {
                        reference(tree, batch[i], check);
                        const auto hits = out[i];
                        if (!std::equal(check.begin(), check.end(), hits.begin(), hits.end())) {
                            throw std::runtime_error("Tau ordered layer mismatch on ray " + std::to_string(i) +
                                                     ", expected " + std::to_string(check.size()) + ", got " +
                                                     std::to_string(hits.size()));
                        }
                    }
                });
            }
            std::lock_guard lock(mutex);
            total.rays += stats.rays;
            total.hits += out.layers.size();
            total.max_hits = std::max(total.max_hits, stats.max_hits);
            total.overflow_rays += stats.overflow_rays;
            total.recovered_hits += stats.recovered_hits;
            total.audited_rays += audit ? stats.rays : 0;
            return true;
        }
    };

    ScopedFormulaTauGpu::ScopedFormulaTauGpu(const VkContext& ctx, const Scene& scene, const GpuScene& gpu, bool audit)
        : impl_(std::make_shared<Impl>(ctx, scene, gpu, audit)) {
        detail::register_tau_tracer(impl_);
    }

    ScopedFormulaTauGpu::~ScopedFormulaTauGpu() {
        detail::unregister_tau_tracer();
    }

    OperatorBuildStats ScopedFormulaTauGpu::stats() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->total;
    }

    std::vector<std::vector<CellTauHit>> ScopedFormulaTauGpu::trace(uint32_t cell_id,
                                                                    std::span<const CellTauRay> rays) {
        const auto& offsets = impl_->gpu.host_cell_tri_offset;
        if (cell_id >= impl_->gpu.info.cell_count) {
            throw std::out_of_range("Tau cell index");
        }
        std::vector<TauRay> batch;
        batch.reserve(rays.size());
        for (const auto& r : rays) {
            if (!(r.t_min >= 0 && r.t_max >= r.t_min) || !std::isfinite(r.t_min) ||
                !std::isfinite(dot(r.origin, r.origin)) || !std::isfinite(dot(r.direction, r.direction)) ||
                !(dot(r.direction, r.direction) > 0)) {
                throw std::invalid_argument("Invalid Tau ray");
            }
            batch.push_back({r.origin, r.t_min, r.direction, r.t_max});
        }
        std::vector<Piece> pieces;
        std::vector<std::array<Vec3, 3>> triangles;
        for (int g = offsets[cell_id]; g < offsets[cell_id + 1]; ++g) {
            const int parent = impl_->gpu.host_tri_meta[g].orig_tri_idx;
            auto& p = pieces.emplace_back();
            p.triangle = parent;
            p.p = impl_->scene.triangles[parent].p;
            triangles.push_back(p.p);
        }
        std::vector<int> planes(pieces.size()), members(pieces.size());
        std::iota(members.begin(), members.end(), 0);
        std::vector<std::vector<CellTauHit>> result(batch.size());
        if (members.empty() || batch.empty()) {
            return result;
        }
        std::optional<detail::TriangleTree> tree;
        const auto cpu_tree = [&]() -> const detail::TriangleTree& {
            if (!tree) {
                tree.emplace(triangles, planes, std::move(members));
            }
            return *tree;
        };
        TauHits layers;
        if (!impl_->trace(impl_->scene, {}, pieces, cpu_tree, batch, layers)) {
            throw std::length_error("Cell geometry exceeds the shader storage range");
        }
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& r = batch[i];
            for (const auto& [t, j] : layers[i]) {
                const auto& p = pieces[j].p;
                const bool front = dot(r.direction, cross(p[1] - p[0], p[2] - p[0])) < 0;
                result[i].push_back({t, pieces[j].triangle, detail::barycentric(p, r.origin + t * r.direction), front});
            }
        }
        return result;
    }
}  // namespace bolt::vk
