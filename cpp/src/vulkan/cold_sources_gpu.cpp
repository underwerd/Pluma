#include "bolt/vulkan/cold_sources_gpu.hpp"
#include "cold_solve.hpp"
#include "cold_launch.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>

namespace bolt::vk {
    using namespace cold;
    namespace {
        struct Push {
            U n, jobs, stream, capacity, terms, phase, step, cells;
            Real cutoff, limit;
            U lattice, depth;
        };
        struct Counts {
            U next, terms, fault, reserved;
        };
        static_assert(sizeof(Push) == 48 && sizeof(Counts) == 16);
    }  // namespace

    struct ColdSourcesGpu::Impl : Storage {
        const GpuScene& gpu;
        const AssembledScene& scene;
        std::shared_ptr<full::Layout> layout;
        std::array<GpuBuffer, 58> b{};
        ComputePipeline trace{}, pack{};
        Push pc{};
        Counts status{};
        GpuSolveBuffers solution{};
        Impl(const VkContext& ctx, const GpuScene& g, const KindChoice& kind, const AssembledScene& a)
            : Storage(ctx), gpu(g), scene(a),
              layout(std::dynamic_pointer_cast<full::Layout>(kind.lattice.batch.lock())) {
            if (!layout || layout->entries != scene.cell_entries.data()) {
                throw std::logic_error("Expected built formula batch");
            }
            pc.n = a.numbering.unknown_count;
            pc.cells = layout->cells.size();
            pc.lattice = kind.lattice.l_u;
            pc.limit = 4 * g.info.scene_radius;
            pc.cutoff = numerics().walk_cut_weight;
            pc.capacity = std::max(65536u, pc.n * 4);
            pc.terms = std::max(65536u, pc.n * 64);
        }
        void prepare(const Departures& d, const Lamps& lamps, const TransportBuilderGpu& transport) {
            auto& h = *layout;
            // Index all clipped pieces, including those lying on a face.
            using Pair = std::array<U, 2>;
            std::vector<Pair> ranges(gpu.host_tri_meta.size()), pieces(h.pieces.size());
            for (auto& p : h.pieces) {
                ranges[p.tri][1]++;
            }
            U count = 0;
            for (auto& r : ranges) {
                U n = r[1];
                r = {count, count};
                count += n;
            }
            for (U c = 0; c < pc.cells; c++) {
                U end = c + 1 < pc.cells ? h.cells[c + 1].pieces : h.pieces.size();
                for (U j = h.cells[c].pieces; j < end; j++) {
                    pieces[ranges[h.pieces[j].tri][1]++] = {c, j};
                }
            }
            b.fill(allocate(16));
            b[1] = gpu.cell_tri_offset;
            b[2] = gpu.tri_meta;
            b[3] = gpu.materials;
            b[4] = gpu.textures;
            b[5] = gpu.texels;
            b[6] = gpu.srgb_lut;
            b[7] = gpu.rough_tables;
            b[8] = upload(h.cells);
            b[9] = upload(h.nodes);
            b[10] = upload(h.faces);
            b[12] = upload(h.planes);
            b[14] = upload(h.pieces);
            b[15] = upload(h.fragments);
            b[16] = upload(h.patches);
            b[27] = allocate(4ull * ((pc.n + 127) / 128));
            b[42] = upload(d.exits);
            b[43] = upload(d.fallback);
            b[44] = allocate(16ull * d.exits.size());
            b[45] = allocate(sizeof(Ray) * pc.capacity);
            b[46] = allocate(sizeof(Ray) * pc.capacity);
            b[47] = allocate(32ull * pc.terms);
            b[48] = upload(lamps.source);
            b[49] = allocate(16ull * pc.n);
            b[50] = allocate(sizeof(Counts));
            b[51] = upload(ranges);
            b[52] = upload(pieces);
            b[53] = allocate(4ull * pc.n);
            b[54] = transport.escape_fractions();
            b[55] = upload(lamps.sky);
            b[56] = upload(lamps.laid);
            b[57] = allocate(16);
            trace = pipeline("cold_trace", sizeof(pc), b, gpu.scene_tlas.handle);
            pack = pipeline("cold_pack", sizeof(pc), b, gpu.scene_tlas.handle);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                barrier(cmd);
                for (U j : {44, 49, 50, 57}) {
                    clear(cmd, j);
                }
                if (!lamps.sky.empty()) {
                    stage(cmd, 7, lamps.sky.size());
                }
                barrier(cmd);
            });
        }
        void clear(VkCommandBuffer cmd, U j) { vkCmdFillBuffer(cmd, b[j].handle, 0, VK_WHOLE_SIZE, 0); }
        void stage(VkCommandBuffer cmd, U step, U jobs) {
            pc.step = step;
            pc.jobs = jobs;
            dispatch(cmd, pack, pc, (jobs + 127) / 128);
        }
        void check() {
            ctx.download_buffer(b[50], &status, sizeof(status));
            if (status.fault) {
                throw std::runtime_error("Cold path fault " + std::to_string(status.fault) +
                                         " terms=" + std::to_string(status.terms));
            }
        }
        void walk(const std::vector<Ray>& rays, U depth) {
            if (rays.empty()) {
                return;
            }
            if (rays.size() > pc.capacity) {
                throw std::length_error("Ray queue capacity");
            }
            ctx.upload_buffer(b[45], rays.data(), rays.size() * sizeof(Ray));
            pc.jobs = rays.size();
            for (U step = 0; step < depth && pc.jobs; step++) {
                pc.phase = step % 2;
                pc.step = step;
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd);
                    vkCmdFillBuffer(cmd, b[50].handle, 0, 4, 0);
                    dispatch(cmd, trace, pc, (pc.jobs + 127) / 128);
                    barrier(cmd);
                });
                check();
                pc.jobs = status.next;
            }
        }
        void illuminate(const Carrier& carrier, const Operators& ops, const FieldBuildCounts& builder,
                        const Lamps& lamps) {
            int density = declared_lines_a_entry(carrier, scene, ops.built);
            long asked = std::max(1, density) * 16 * 16;
            bool final = false;
            for (int round = 0;; round++) {
                auto rays = lamps.lines(carrier, asked, builder.stream);
                if (rays.empty()) {
                    return;
                }
                if (round) {
                    ctx.upload_buffer(b[48], lamps.source.data(), pc.n * sizeof(Quad));
                    ctx.immediate_submit([&](VkCommandBuffer cmd) {
                        barrier(cmd);
                        clear(cmd, 49);
                        clear(cmd, 57);
                        barrier(cmd);
                    });
                }
                walk(rays, builder.max_events);
                std::printf("lamp_asked=%ld drawn=%zu\n", asked, rays.size());
                if (final || round >= int(numerics().lamp_rule_doublings)) {
                    return;
                }
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    stage(cmd, 8, (pc.n + 127) / 128);
                    barrier(cmd);
                });
                Quad sums{};
                ctx.download_buffer(b[57], sums.data(), sizeof(sums));
                for (const auto& ray : rays) {
                    sums[2] += (ray.weight.x + ray.weight.y + ray.weight.z) / 3;
                }
                if (!(sums[0] > 0 && sums[2] > 0)) {
                    return;
                }
                Real power = sums[0] / sums[2];
                Real inverse = sums[1] / (sums[0] * sums[0]) - 1 / (rays.size() * power);
                if (inverse > 0 && 1 / inverse < pc.n) {
                    Real want = density / inverse / power;
                    if (rays.size() >= want) {
                        return;
                    }
                    if (rays.size() >= LampCounts{}.pilot_fraction * want) {
                        asked = std::ceil(want);
                        final = true;
                        continue;
                    }
                }
                asked *= 2;
            }
        }
        void assemble(GpuTransportLinks& links) {
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                stage(cmd, 0, scene.numbering.entry_count);
                barrier(cmd);
            });
            check();
            auto replace = [&](U j, GpuBuffer& dst, VkDeviceSize size) {
                links.vram_bytes -= dst.size;
                ctx.destroy_buffer(dst);
                b[j] = dst = make(size);
                links.vram_bytes += dst.size;
            };
            replace(28, links.g_row_ptr, 4ull * (pc.n + 1));
            replace(29, links.g_bucket_info, 16ull * pc.n);
            replace(30, links.g_col_idx, 4ull * status.terms);
            replace(31, links.g_val_rgb, 16ull * status.terms);
            bind(pack, b, gpu.scene_tlas.handle);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                barrier(cmd);
                clear(cmd, 28);
                vkCmdFillBuffer(cmd, b[50].handle, 0, 4, 0);
                stage(cmd, 1, status.terms);
                stage(cmd, 2, (pc.n + 127) / 128);
                stage(cmd, 3, 1);
                stage(cmd, 4, (pc.n + 127) / 128);
                stage(cmd, 5, status.terms);
                barrier(cmd);
            });
            check();
            links.has_relation = true;
            links.g_nnz = status.terms;
            auto& g = links.g_buckets;
            g.total_rows = pc.n;
            g.non_empty_rows = g.b32_count = status.next;
            g.empty_rows = pc.n - status.next;
            g.total_nnz = g.b32_nnz = status.terms;
        }
    };

    ColdSourcesGpu::ColdSourcesGpu(const VkContext& ctx, const GpuScene& gpu, const KindChoice& kind,
                                   const AssembledScene& scene)
        : impl_(std::make_unique<Impl>(ctx, gpu, kind, scene)) {
    }
    ColdSourcesGpu::~ColdSourcesGpu() = default;
    const GpuSolveBuffers& ColdSourcesGpu::buffers() const {
        return impl_->solution;
    }
    void ColdSourcesGpu::build(const Carrier& carrier, const Operators& ops, const FieldBuildCounts& builder,
                               const TransportBuilderGpu& transport, GpuTransportLinks& links) {
        using Clock = std::chrono::steady_clock;
        auto& a = *impl_;
        auto t = Clock::now();
        auto elapsed = [&]() {
            auto now = Clock::now();
            Real ms = std::chrono::duration<Real, std::milli>(now - t).count();
            t = now;
            return ms;
        };
        Departures d(a.scene, *a.layout, ops, builder.stream + 2000);
        Lamps lamps(carrier, a.scene);
        a.prepare(d, lamps, transport);
        Real prep = elapsed();
        a.pc.depth = builder.max_events;
        a.pc.stream = builder.stream;
        a.illuminate(carrier, ops, builder, lamps);
        Real lamp = elapsed();
        a.pc.stream = builder.stream + 2000;
        a.walk(d.rays, builder.max_events + 1);
        Real relation = elapsed();
        a.assemble(links);
        std::printf("prepare_ms=%.3f emit_ms=%.3f exits_ms=%.3f pack_ms=%.3f probes=%zu g_terms=%u\n", prep, lamp,
                    relation, elapsed(), d.rays.size(), links.g_nnz);
    }
    GpuSolveResult ColdSourcesGpu::solve(const GpuCellAssetTable& a, const GpuTransportLinks& links,
                                         const GpuSolveOptions& options) {
        return solve_device(*impl_, a, links, options, impl_->b[48], impl_->b[56], impl_->solution);
    }
    std::vector<Colour> ColdSourcesGpu::incident() {
        auto& a = *impl_;
        a.b[35] = a.solution.in_field;
        a.bind(a.pack, a.b, a.gpu.scene_tlas.handle);
        a.ctx.immediate_submit([&](VkCommandBuffer cmd) {
            a.stage(cmd, 6, a.status.terms);
            barrier(cmd);
        });
        return a.colours(a.b[49], a.pc.n);
    }
}  // namespace bolt::vk
