#include "bolt/vulkan/operator_synth_gpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

#include "bolt/core/for_all.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/frontend/common/triangle_barycentric.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/vulkan/scene_gpu.hpp"
#include "../frontend/formula/formula_tau.hpp"

namespace bolt::vk {
    namespace {
        using detail::PatchSet;
        using detail::TauProjection;
        using detail::TauSample;
        using detail::TauSegment;

        enum Kind : int { UNIFORM, LAMBERT, MIRROR, ROUGH };
        struct Arrival {
            Vec3 t1;
            Kind kind;
            Vec3 t2;
            int material;
            Vec3 normal;
            uint32_t key_lo;
            Vec3 wo;
            uint32_t key_hi;
            Vec3 geometric;
            int shaded;
            Vec3 u;
            int first;
            Vec3 v;
            int unused;
            Vec3 axis;
            int textured;
            Colour base;
            int pad;
        };
        struct Term {
            Colour rgb;
            float tag;
        };
        struct Result {
            Term info, budget[2], raw[2], dropped[2], loss[2], bins[32];
        };
        struct MaterialPush {
            uint32_t count;
            int k, lattice;
        };
        struct BalancePush {
            uint32_t rows, edges, iteration;
            float limit;
        };
        static_assert(sizeof(Arrival) == 144 && sizeof(Result) == 656 && sizeof(TauSegment) == 36);

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags from,
                     VkAccessFlags to) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = from;
            b.dstAccessMask = to;
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        void bind(VkCommandBuffer cmd, const ComputePipeline& pipe) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0, nullptr);
        }

        // TriangleRegion::pack_surface stores the two components in the front frame.
        // Recover precisely the viewer used by met_surface, including on the back.
        Vec3 viewer(const Piece& pc, const Handle& h, bool back) {
            const auto bits = h.word[pc.two_sided ? 2 : 3];
            const auto component = [](uint32_t w) { return static_cast<Real>(w) * 0x1p-30f - 1; };
            const Real x = component(bits >> 32), y = component(bits);
            const Real z = std::sqrt(std::max<Real>(0, 1 - x * x - y * y));
            return -(x * pc.frame.t1 + y * pc.frame.t2 + (back ? z : -z) * pc.frame.m);
        }

        // Reject exotic laws before decoding a handle. Their original arrival
        // and denominator stay in the ordered collector.
        bool pack(const Scene& scene, const UnifiedCell& cell, const PatchSet& patches, const Piece& pc,
                  const TauSample& s, Arrival& a) {
            if (pc.triangle < 0 || s.handle.collision)
                return false;
            const auto& m = scene.materials[pc.material];
            const auto& p = patches.patch(s.patch);
            a.material = pc.material;
            a.kind = p.uniform ? UNIFORM : m.gltf ? ROUGH : m.mirror ? MIRROR : LAMBERT;
            a.textured = m.base_texture >= 0;
            if (a.kind == UNIFORM)
                return !a.textured;
            const auto key = s.handle.word[0];
            if ((key >> 33) != 0 || static_cast<int>(uint32_t(key)) != s.piece ||
                s.lines != (a.kind == LAMBERT ? 0 : 1))
                return false;
            const bool back = (key >> 32) != 0;
            const auto& tri = scene.triangles[pc.triangle];
            if ((back && !tri.two_sided) || (back != (s.side < 0)))
                return false;
            a.key_lo = static_cast<uint32_t>(key);
            a.key_hi = key >> 32;
            a.wo = viewer(pc, s.handle, back);
            a.geometric = back ? -pc.frame.m : pc.frame.m;
            if (a.textured) {
                // Reconstruct the event point from the handle. A re-intersection
                // at the walk point can choose a different texel at a seam.
                const auto component = [](uint32_t q) { return static_cast<Real>(q) * 0x1p-31f * 3 - 1; };
                auto coord = [](uint64_t q) { return std::bit_cast<float>(static_cast<uint32_t>(q)); };
                const auto w = s.handle.word[1];
                const Vec2 b =
                    pc.two_sided ? Vec2{component(w >> 32), component(w)} : Vec2{coord(w), coord(s.handle.word[2])};
                const Vec3 pt = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
                const Vec2 at = triangle_barycentric(tri.p, pt + cell.placement.origin);
                a.base = base_colour(scene, pc.triangle, {1 - at.x - at.y, at.x, at.y});
            }
            a.shaded = tri.smooth() || m.normal.present();
            Frame f{pc.frame.t1, back ? -pc.frame.t2 : pc.frame.t2, a.geometric};
            if (a.shaded) {
                if (!cell.abilities.law)
                    return false;
                const auto n = cell.abilities.law(s.handle).normal;
                // A smooth face can return its geometric normal. The public
                // law does not expose which of the two tangent frames it used.
                if (n.x == f.m.x && n.y == f.m.y && n.z == f.m.z)
                    return false;
                f = frame_about_normal(n);
            }
            a.t1 = f.t1;
            a.t2 = f.t2;
            a.normal = f.m;
            a.u = p.frame.t1;
            a.v = p.frame.t2;
            a.axis = p.frame.m;
            a.first = patches.leaving_first(s.patch);
            return true;
        }

        bool finite(Colour c) {
            return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z);
        }

        std::unique_ptr<TauProjection> unpack(const Arrival& a, const Result& r, int n, int squares) {
            if (!(r.info.tag >= 0 && r.info.tag <= 32) || !finite(r.info.rgb))
                return {};
            auto p = std::make_unique<TauProjection>();
            p->albedo = r.info.rgb;
            if (a.kind == UNIFORM)
                return p;
            auto& out = p->response;
            const int terms = static_cast<int>(r.info.tag);
            if (a.kind == MIRROR) {
                if (terms != 1 || !(r.bins[0].tag >= 0 && r.bins[0].tag < squares))
                    return {};
                out.branch_sum = p->albedo;
                out.branches.push_back({{}, p->albedo});
                p->leaving.push_back(a.first + static_cast<int>(r.bins[0].tag));
                p->draws = 3 + n;
                return p;
            }
            const int lobes = a.kind == ROUGH ? 2 : 1;
            p->draws = n * lobes + (a.kind == ROUGH ? 2 : 0);
            Colour stored[2]{};
            for (int narrow = 0; narrow <= 1; ++narrow) {
                for (int i = 0; i < terms; ++i) {
                    const Term& t = r.bins[i];
                    if (!(t.tag >= 0 && t.tag < 16 * lobes) || !finite(t.rgb))
                        return {};
                    const int tag = static_cast<int>(t.tag), l = tag / 16;
                    if (r.budget[l].tag != narrow)
                        continue;
                    if (tag % 16 >= squares)
                        return {};
                    (narrow ? out.narrow : out.density).push_back({{}, t.rgb});
                    p->leaving.push_back(a.first + tag % 16);
                    stored[l] = stored[l] + t.rgb;
                }
            }
            for (int l = 0; l < lobes; ++l) {
                const Colour budget = r.budget[l].rgb, raw = r.raw[l].rgb;
                const Colour loss = r.loss[l].rgb, dropped = r.dropped[l].rgb;
                if (!finite(budget) || !finite(raw) || !finite(loss) || !finite(dropped))
                    return {};
                out.budget = out.budget + budget;
                out.dropped = out.dropped + dropped;
                out.loss = out.loss + loss;
                out.lobes.push_back({l, budget, raw, stored[l], dropped, loss});
                const auto positive = [](Colour v) {
                    return Colour{std::max<Real>(0, v.x), std::max<Real>(0, v.y), std::max<Real>(0, v.z)};
                };
                out.excess = out.excess + positive(raw - budget);
                out.shortfall = out.shortfall + positive(budget - raw);
            }
            return p;
        }
    }  // namespace

    struct ScopedFormulaTauSynthGpu::Impl final : detail::TauSynth {
        const VkContext& ctx;
        const Scene& scene;
        const GpuScene& gpu;
        OperatorSynthStats total;
        ComputePipeline material{}, segment{}, balance{};
        GpuBuffer input{}, output{}, local{};
        TimestampProfiler timer;
        static constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryPropertyFlags cached = host;
        static constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        static constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        static constexpr auto write = VK_ACCESS_SHADER_WRITE_BIT;
        static constexpr auto rw = write | VK_ACCESS_SHADER_READ_BIT;
        static constexpr uint32_t capacity = 1u << 26;

        Impl(const VkContext& ctx, const Scene& scene, const GpuScene& gpu)
            : ctx(ctx), scene(scene), gpu(gpu), timer(ctx.create_profiler(1)) {}

        void init() {
            VkPhysicalDeviceMemoryProperties props{};
            vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &props);
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
                constexpr auto flags = host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                if ((props.memoryTypes[i].propertyFlags & flags) == flags)
                    cached = flags;
            }
            VkPhysicalDeviceFeatures features{};
            vkGetPhysicalDeviceFeatures(ctx.physical_device(), &features);
            if (!features.shaderFloat64 || !gpu.materials || !gpu.rough_tables)
                return;
            const auto make = [&](const char* name, uint32_t count, uint32_t bytes) {
                std::vector<VkDescriptorSetLayoutBinding> bindings;
                for (uint32_t i = 0; i < count; ++i)
                    bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
                return ctx.create_compute_pipeline(VkContext::shader_path(name), bindings, bytes);
            };
            material = make("cell_tau_synth.comp.spv", 4, sizeof(MaterialPush));
            segment = make("p56_w2_segments.comp.spv", 2, sizeof(uint32_t));
            balance = make("p56_w2_balance.comp.spv", 1, sizeof(BalancePush));
        }

        ~Impl() override {
            for (auto* pipe : {&material, &segment, &balance})
                ctx.destroy_compute_pipeline(*pipe);
            for (auto* b : {&input, &output, &local})
                ctx.destroy_buffer(*b);
        }

        bool accepts(const Scene& source, const FormulaCounts& counts, const PatchSet& patches, const UnifiedCell& cell,
                     std::span<const Piece> pieces) const override {
            if (&scene != &source || !material.pipeline || counts.report || counts.order != 0 ||
                !cell.abilities.has(Ability::LENDS_TRIANGLES) || patches.sigma() != 0 || counts.l_u < 1 ||
                counts.l_u > 4 || cell.geometry.K > 4 || numerics().rough_alpha_min != 1e-4f)
                return false;
            // Mixed cells keep the same CPU balancing and projection as the exotic law.
            return std::none_of(pieces.begin(), pieces.end(), [&](const Piece& pc) {
                const auto& m = scene.materials[pc.material];
                return pc.triangle < 0 || m.transmission > 0 || m.opacity.partial() || m.coat.present();
            });
        }

        void ensure(GpuBuffer& buffer, size_t bytes, VkMemoryPropertyFlags flags) {
            if (buffer.size >= bytes)
                return;
            ctx.destroy_buffer(buffer);
            buffer = ctx.create_buffer(std::bit_ceil(bytes),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       flags);
        }

        void descriptors(const ComputePipeline& pipe, std::initializer_list<const GpuBuffer*> buffers) {
            uint32_t i = 0;
            for (const auto* b : buffers) {
                const VkDescriptorBufferInfo info{b->handle, 0, b->size};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = pipe.desc_set;
                w.dstBinding = i++;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &info;
                vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            }
        }

        template <class Push> double run(const ComputePipeline& pipe, const Push& pc, uint32_t groups) {
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                timer.reset(cmd);
                bind(cmd, pipe);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                const auto id = timer.begin(cmd, "synthesize");
                vkCmdDispatch(cmd, groups, 1, 1);
                timer.end(cmd, id);
                barrier(cmd, compute, VK_PIPELINE_STAGE_HOST_BIT, write, VK_ACCESS_HOST_READ_BIT);
            });
            return timer.resolve().front().milliseconds;
        }

        void project(const UnifiedCell& cell, const PatchSet& patches, const std::vector<Piece>& pieces, int lattice,
                     std::span<const TauSample> samples, std::span<std::unique_ptr<TauProjection>> out) override {
            if (samples.size() < 128)
                return;
            constexpr size_t chunk = 32768;
            for (size_t base = 0; base < samples.size(); base += chunk) {
                const size_t count = std::min(chunk, samples.size() - base);
                std::vector<Arrival> events(count);
                std::vector<char> valid(count);
                for_all(count, 128, [&](size_t k) {
                    const auto& s = samples[base + k];
                    valid[k] = pack(scene, cell, patches, pieces[s.piece], s, events[k]);
                });
                const auto n = static_cast<uint32_t>(std::count(valid.begin(), valid.end(), 1));
                if (!n) {
                    std::lock_guard guard(queue);
                    total.fallback += count;
                    continue;
                }
                std::vector<uint32_t> indices;
                indices.reserve(n);
                for (uint32_t k = 0; k < count; ++k)
                    if (valid[k])
                        indices.push_back(k);
                auto result = std::make_unique_for_overwrite<Result[]>(n);
                {
                    std::lock_guard guard(queue);
                    ensure(input, n * sizeof(Arrival), host);
                    ensure(output, n * sizeof(Result), cached);
                    auto* mapped = static_cast<Arrival*>(input.mapped);
                    for (uint32_t i = 0; i < n; ++i)
                        mapped[i] = events[indices[i]];
                    descriptors(material, {&input, &output, &gpu.materials, &gpu.rough_tables});
                    total.material_ms += run(material, MaterialPush{n, cell.geometry.K, lattice}, (n + 63) / 64);
                    std::memcpy(result.get(), output.mapped, n * sizeof(Result));
                }
                for_all(n, 64, [&](size_t i) {
                    const auto k = indices[i];
                    out[base + k] = unpack(events[k], result[i], lattice * lattice, patches.square_count());
                });
                uint64_t projected = 0, glossy = 0;
                for (auto k : indices) {
                    if (!out[base + k])
                        continue;
                    ++projected;
                    glossy += events[k].kind == ROUGH;
                }
                std::lock_guard guard(queue);
                total.projected += projected;
                total.glossy += glossy;
                total.fallback += count - projected;
            }
        }

        void reduce(std::vector<TauSegment>& sorted) override {
            const size_t bytes = sizeof(TauSegment) * sorted.size();
            if (sorted.size() < 4096 || bytes > capacity)
                return;
            std::lock_guard guard(queue);
            ensure(input, bytes, host);
            ensure(output, bytes, cached);
            std::memcpy(input.mapped, sorted.data(), bytes);
            descriptors(segment, {&input, &output});
            const auto n = static_cast<uint32_t>(sorted.size());
            total.segment_ms += run(segment, n, (n + 127) / 128);
            total.segments += n;
            const auto* sums = static_cast<const TauSegment*>(output.mapped);
            size_t written = 0;
            for (uint32_t i = 0; i < n;) {
                const auto& s = sums[i];
                if (s.gap <= static_cast<int>(i) || s.gap > static_cast<int>(n))
                    throw std::runtime_error("invalid segment reduction range");
                sorted[written++] = s;
                i = static_cast<uint32_t>(s.gap);
            }
            sorted.resize(written);
        }

        bool sweep(std::span<const int> start, std::span<const int> to, std::span<const char> active,
                   std::span<const Real> log_e, std::span<const Real> log_r, std::span<Real> log_j,
                   std::span<Real> log_s, int count) override {
            const size_t bytes = 4 * (6 * active.size() + 2 * to.size() + count);
            if (active.size() < 256 || bytes > capacity || count > 4096)
                return false;
            const auto n = static_cast<uint32_t>(active.size()), m = static_cast<uint32_t>(to.size());
            const uint32_t edge = 4 * n + m;
            const uint32_t status = 6 * n + 2 * m;
            std::lock_guard guard(queue);
            ensure(input, bytes, cached);
            ensure(local, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            descriptors(balance, {&local});
            auto* words = static_cast<uint32_t*>(input.mapped);
            for (uint32_t i = 0; i < n; ++i) {
                words[4 * i] = start[i];
                words[4 * i + 1] = start[i + 1];
                words[4 * i + 2] =
                    std::bit_cast<uint32_t>(active[i] ? log_e[i] : -std::numeric_limits<float>::infinity());
                words[4 * i + 3] = std::bit_cast<uint32_t>(log_s[i]);
                words[edge + m + i] = std::bit_cast<uint32_t>(active[i] ? 0.5f * (log_e[i] - log_r[i]) : 0.f);
            }
            std::memcpy(words + 4 * n, to.data(), to.size_bytes());
            std::memcpy(words + edge, log_j.data(), log_j.size_bytes());
            std::fill_n(words + status, count, 0);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                timer.reset(cmd);
                const VkBufferCopy copy{0, 0, bytes};
                vkCmdCopyBuffer(cmd, input.handle, local.handle, 1, &copy);
                barrier(cmd, transfer, compute, VK_ACCESS_TRANSFER_WRITE_BIT, rw);
                bind(cmd, balance);
                const auto id = timer.begin(cmd, "pair and balance");
                for (int i = 0; i < count; ++i) {
                    if (i)
                        barrier(cmd, compute, compute, write, rw);
                    const BalancePush pc{n, m, static_cast<uint32_t>(i), -std::log1p(-numerics().solve_stop)};
                    vkCmdPushConstants(cmd, balance.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, (n + 127) / 128, 1, 1);
                }
                timer.end(cmd, id);
                barrier(cmd, compute, transfer, write, VK_ACCESS_TRANSFER_READ_BIT);
                vkCmdCopyBuffer(cmd, local.handle, input.handle, 1, &copy);
                barrier(cmd, transfer, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_HOST_READ_BIT);
            });
            total.balance_ms += timer.resolve().front().milliseconds;
            for (int i = 0; i < count; ++i)
                if (words[status + i] != 1)
                    return false;
            for (uint32_t i = 0; i < n; ++i)
                log_s[i] = std::bit_cast<float>(words[4 * i + 3]);
            std::memcpy(log_j.data(), words + edge, log_j.size_bytes());
            total.sweeps += count;
            return true;
        }
    };

    ScopedFormulaTauSynthGpu::ScopedFormulaTauSynthGpu(const VkContext& ctx, const Scene& scene, const GpuScene& gpu)
        : trace_(ctx, scene, gpu), impl_(std::make_shared<Impl>(ctx, scene, gpu)) {
        impl_->init();
        detail::register_tau_synth(impl_);
    }
    ScopedFormulaTauSynthGpu::~ScopedFormulaTauSynthGpu() {
        detail::unregister_tau_synth();
    }
    OperatorSynthStats ScopedFormulaTauSynthGpu::stats() const {
        std::lock_guard guard(impl_->queue);
        auto result = impl_->total;
        result.trace = trace_.stats();
        return result;
    }
}  // namespace bolt::vk
