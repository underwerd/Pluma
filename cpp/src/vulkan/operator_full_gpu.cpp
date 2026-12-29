#include "bolt/vulkan/operator_full_gpu.hpp"
#include "operator_full_layout.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace bolt::vk {
    using namespace full;
    namespace {
        struct Push {
            U nodes, jobs, max_pairs, max_events, max_terms, phase, step, cells;
            Real loss_share, gain;
            U lattice, max_sweeps;
        };
        static_assert(sizeof(Push) == 48 && sizeof(OperatorFullStats) == 72);

        void barrier(VkCommandBuffer cmd) {
            VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m,
                                 0, nullptr, 0, nullptr);
        }

        constexpr auto STORAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        constexpr U COUNT = 42;
        enum Kernel { GRAPH, TRACE, MATERIAL, BALANCE, CHECKPOINT, PRODUCT, ARRIVAL, SCALE, KERNELS };
        constexpr std::array<const char*, KERNELS> SHADERS = {"graph",      "trace",   "material", "balance",
                                                              "checkpoint", "product", "arrival",  "scale"};
    }  // namespace

    struct OperatorFullGpu::Impl {
        const VkContext& ctx;
        const Scene& scene;
        const GpuScene& gpu;
        std::shared_ptr<Layout> layout = std::make_shared<Layout>();
        std::array<GpuBuffer, COUNT> buffer{};
        std::array<ComputePipeline, KERNELS> pipes{};
        OperatorFullStats stats{};
        std::vector<TimestampScope> timings;
        GpuCellAssetTable table{};
        Push pc{};
        U max_range = 0;
        bool attached = false, scaled = false;
        uint64_t bytes = 0;
        Impl(const VkContext& context, const Scene& scene, const GpuScene& gpu) : ctx(context), scene(scene), gpu(gpu) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
            max_range = props.limits.maxStorageBufferRange;
        }
        ~Impl() {
            for (auto& p : pipes) {
                ctx.destroy_compute_pipeline(p);
            }
            for (U j = 8; j < COUNT; j++) {
                ctx.destroy_buffer(buffer[j]);
            }
        }

        void allocate(U j, uint64_t size) {
            size = std::max<uint64_t>(16, size);
            if (size > max_range) {
                throw std::length_error("Operator buffer exceeds storage range at " + std::to_string(j));
            }
            buffer[j] = ctx.create_buffer(size, STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            bytes += size;
        }

        void descriptors(Kernel kernel, const GpuSolveBuffers* solved = nullptr) {
            auto& pipe = pipes[kernel];
            if (!pipe.pipeline) {
                std::vector<VkDescriptorSetLayoutBinding> bindings(COUNT);
                for (U j = 0; j < COUNT; j++) {
                    bindings[j] = {
                        j, j == 0 ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                }
                pipe = ctx.create_compute_pipeline(
                    VkContext::shader_path(std::string("operator_") + SHADERS[kernel] + ".comp.spv"), bindings,
                    sizeof(Push));
            }
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &gpu.scene_tlas.handle;
            std::array<VkWriteDescriptorSet, COUNT> writes{};
            std::array<VkDescriptorBufferInfo, COUNT> info{};
            for (U j = 0; j < COUNT; j++) {
                auto& w = writes[j];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe.desc_set;
                w.dstBinding = j;
                w.descriptorCount = 1;
                if (j == 0) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                    w.pNext = &as;
                } else {
                    const auto& b = solved && j == 34 ? solved->u : solved && j == 35 ? solved->in_field : buffer[j];
                    const auto& use = b ? b : buffer[20];
                    info[j] = {use.handle, 0, use.size};
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w.pBufferInfo = &info[j];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), COUNT, writes.data(), 0, nullptr);
        }

        void dispatch(VkCommandBuffer cmd, Kernel k, U n, U step) {
            if (!n) {
                return;
            }
            pc.step = step;
            const auto& p = pipes[k];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            U groups = (n + 127) / 128;
            U y = (groups + 65534) / 65535;
            vkCmdDispatch(cmd, (groups + y - 1) / y, y, 1);
            barrier(cmd);
        }

        void run(bool export_exits, bool profile) {
            auto& h = *layout;
            pc.nodes = h.nodes.size();
            pc.jobs = h.jobs.size();
            pc.cells = h.cells.size();
            if (!pc.nodes || !pc.jobs || pc.jobs > UINT32_MAX / 16) {
                throw std::length_error("Invalid operator batch extent");
            }
            pc.max_pairs = pc.jobs * 4;
            pc.max_events = pc.jobs * 4;
            pc.max_terms = pc.jobs * 12;
            buffer[1] = gpu.cell_tri_offset;
            buffer[2] = gpu.tri_meta;
            buffer[3] = gpu.materials;
            buffer[4] = gpu.textures;
            buffer[5] = gpu.texels;
            buffer[6] = gpu.srgb_lut;
            buffer[7] = gpu.rough_tables;
            struct Copy {
                U binding;
                const void* data;
                size_t size, offset;
            };
            std::vector<Copy> copies;
            size_t total = 0;
            auto input = [&](U j, const auto& v) {
                size_t size = v.size() * sizeof(v.front());
                allocate(j, size);
                if (size) {
                    copies.push_back({j, v.data(), size, total});
                    total += size;
                }
            };
            input(8, h.cells);
            input(9, h.nodes);
            input(10, h.faces);
            input(11, h.polygons);
            input(12, h.planes);
            input(13, h.heads);
            input(14, h.pieces);
            input(15, h.fragments);
            input(16, h.patches);
            input(17, h.points);
            input(18, h.jobs);
            input(39, h.directions);
            std::vector<Real> scale(pc.nodes, 1);
            input(40, scale);
            size_t n = pc.nodes;
            allocate(19, 64 * n);
            allocate(20, sizeof(stats));
            for (U j : {21, 22, 23}) {
                allocate(j, 16ull * pc.max_pairs);
            }
            allocate(24, 48ull * pc.max_events);
            allocate(25, 16ull * h.bin_count);
            allocate(26, 20 * n);
            allocate(27, 4 * ((n + 127) / 128 + 130));
            allocate(28, 4 * (n + 1));
            allocate(29, 16 * n);
            allocate(30, 4ull * pc.max_terms);
            allocate(31, 16ull * pc.max_terms);
            allocate(32, 16 * pc.cells);
            if (export_exits) {
                allocate(33, 16 * n);
                allocate(41, 32ull * pc.max_pairs);
            }
            allocate(36, 16ull * table.unknown_count);
            allocate(37, 64ull * table.cell_count);
            allocate(38, 4 * n);
            for (Kernel k : {GRAPH, TRACE, MATERIAL, BALANCE, CHECKPOINT, PRODUCT, SCALE}) {
                descriptors(k);
            }
            TimestampProfiler timer;
            if (profile) {
                timer = ctx.create_profiler();
            }
            auto staging =
                ctx.create_buffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            try {
                for (const auto& copy : copies) {
                    std::memcpy(static_cast<char*>(staging.mapped) + copy.offset, copy.data, copy.size);
                }
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    if (profile) {
                        timer.reset(cmd);
                    }
                    auto pass = [&](const char* label, auto f) {
                        U stamp = profile ? timer.begin(cmd, label) : 0;
                        f();
                        if (profile) {
                            timer.end(cmd, stamp);
                        }
                    };
                    auto clear = [&](U j) { vkCmdFillBuffer(cmd, buffer[j].handle, 0, VK_WHOLE_SIZE, 0); };
                    pass("upload", [&] {
                        for (const auto& copy : copies) {
                            VkBufferCopy region{copy.offset, 0, copy.size};
                            vkCmdCopyBuffer(cmd, staging.handle, buffer[copy.binding].handle, 1, &region);
                        }
                        for (U j : {20, 25, 26, 27, 28, 37}) {
                            clear(j);
                        }
                        barrier(cmd);
                    });
                    auto scan = [&](U stage) {
                        dispatch(cmd, GRAPH, n, stage);
                        dispatch(cmd, GRAPH, 128, stage + 1);
                        dispatch(cmd, GRAPH, n, stage + 2);
                    };
                    for (U phase = 0; phase < 2; phase++) {
                        pc.phase = phase;
                        pass("trace", [&] {
                            clear(32);
                            if (phase) {
                                vkCmdFillBuffer(cmd, buffer[20].handle, 0, 8, 0);
                                vkCmdFillBuffer(cmd, buffer[20].handle, 20, 4, 0);
                            }
                            barrier(cmd);
                            dispatch(cmd, GRAPH, n, 0);
                            dispatch(cmd, TRACE, pc.jobs, 0);
                        });
                        if (phase) {
                            pass("material", [&] { dispatch(cmd, MATERIAL, pc.max_events, 0); });
                        }
                        pass("radix", [&] {
                            scan(1);
                            dispatch(cmd, GRAPH, pc.max_pairs, 4);
                            dispatch(cmd, GRAPH, n, 5);
                        });
                        pass("balance", [&] {
                            U limit = phase ? pc.max_sweeps : std::min<U>(pc.max_sweeps, formula_constants::LOSS_LOOK);
                            for (U sweep = 0; sweep <= limit; sweep++) {
                                dispatch(cmd, BALANCE, n, sweep);
                                if (sweep == 0 ||
                                    (sweep >= formula_constants::BALANCE_FIRST_CHECK && !(sweep & (sweep - 1)))) {
                                    for (U j = 0; j < 4; j++) {
                                        dispatch(cmd, CHECKPOINT, n, (sweep << 3) | j);
                                    }
                                }
                            }
                            dispatch(cmd, CHECKPOINT, n, phase ? 5 : 4);
                        });
                    }
                    pass("product", [&] {
                        pc.phase = export_exits ? 3 : 1;
                        dispatch(cmd, PRODUCT, n, 0);
                        scan(6);
                        dispatch(cmd, GRAPH, pc.cells, 9);
                        dispatch(cmd, PRODUCT, n, 1);
                    });
                });
            } catch (...) {
                ctx.destroy_buffer(staging);
                throw;
            }
            ctx.destroy_buffer(staging);
            if (profile) {
                timings = timer.resolve();
            }
            ctx.download_buffer(buffer[20], &stats, sizeof(stats));
            if (stats.fault) {
                throw std::runtime_error("Operator capacity or arithmetic fault mask " + std::to_string(stats.fault));
            }
            table.total_rows = pc.nodes;
            table.total_nnz = stats.terms;
            table.cell_descs = buffer[37];
            table.row_target = buffer[38];
            table.row_ptr = buffer[28];
            table.col_idx = buffer[30];
            table.val_rgb = buffer[31];
            table.bucket_info = buffer[29];
            auto& buckets = table.buckets;
            buckets.total_rows = pc.nodes;
            buckets.b1_count = stats.bucket_rows[0];
            buckets.b8_count = stats.bucket_rows[1];
            buckets.b32_count = stats.bucket_rows[2];
            buckets.b8_offset = buckets.b1_count;
            buckets.b32_offset = buckets.b8_offset + buckets.b8_count;
            buckets.non_empty_rows = buckets.b32_offset + buckets.b32_count;
            buckets.empty_rows = pc.nodes - buckets.non_empty_rows;
            buckets.b1_nnz = stats.bucket_terms[0];
            buckets.b8_nnz = stats.bucket_terms[1];
            buckets.b32_nnz = stats.bucket_terms[2];
            buckets.total_nnz = stats.terms;
            if (buckets.total_nnz != buckets.b1_nnz + buckets.b8_nnz + buckets.b32_nnz ||
                buckets.non_empty_rows > pc.nodes) {
                throw std::runtime_error("Inconsistent solver bucket counts");
            }
            for (U j : {28, 29, 30, 31, 37, 38}) {
                table.vram_bytes += buffer[j].size;
            }
        }

        void export_relation(Operators& ops) {
            auto& h = *layout;
            std::vector<Quad> rays(pc.nodes);
            std::vector<Index> exits(stats.exits);
            ctx.download_buffer(buffer[33], rays.data(), rays.size() * sizeof(Quad));
            if (stats.exits) {
                ctx.download_buffer(buffer[41], exits.data(), exits.size() * sizeof(Index));
            }
            std::vector<std::vector<Index>> by_cell(pc.cells);
            for (const auto& e : exits) {
                by_cell[h.nodes.at(e[0]).cell].push_back(e);
            }
            for (U c = 0; c < pc.cells; c++) {
                const auto& cell = h.cells[c];
                const auto& entries = h.entries[c];
                auto part = std::make_shared<FieldPart>(*ops.parts[c]);
                auto& first = part->first_rays.emplace();
                std::vector<int> groups, rows, cols;
                std::vector<Colour> vals;
                for (U j = cell.first; j < cell.entry_end; j++) {
                    first.push_back({rays[j][0], rays[j][1], rays[j][2]});
                    groups.push_back(entries.in_ref[j - cell.first].piece);
                }
                for (auto e : by_cell[c]) {
                    auto ref = entries.in_ref.at(e[1] - cell.first);
                    rows.push_back(entries.out_group[ref.piece].first + reversed_square(ref.square, cell.k));
                    cols.push_back(e[0] - cell.first);
                    Real v = std::bit_cast<Real>(e[2]);
                    vals.push_back({v, v, v});
                }
                Block b;
                b.from = {SetKind::IN, 0};
                b.to = {SetKind::OUT, 0};
                b.arrival = Arrival::KEPT;
                b.payload = make_sparse_block(rows, cols, vals, groups, entries.pieces.size());
                part->blocks.push_back(std::move(b));
                ops.parts[c] = part;
            }
        }
    };

    OperatorFullGpu::OperatorFullGpu(const VkContext& ctx, const Scene& s, const GpuScene& gpu)
        : impl_(std::make_unique<Impl>(ctx, s, gpu)) {
    }
    OperatorFullGpu::~OperatorFullGpu() = default;

    bool OperatorFullGpu::attach(KindChoice& choice, int k) {
        auto& a = *impl_;
        auto& l = choice.lattice;
        if (!choice.formula || !a.scene.media.empty() || k > 4 || l.order || l.report || l.l_u > 4 || l.l_p != 1 ||
            l.l_d != 1 || l.loss_rounds != 1 || l.balance_sweeps != formula_constants::BALANCE_SWEEPS_DEFAULT) {
            return false;
        }
        for (const auto& r : a.scene.regions) {
            if (r.K > 4) {
                return false;
            }
        }
        if (!a.ctx.features().shader_atomic_float) {
            throw std::runtime_error("Device float atomics required");
        }
        l.batch = a.layout;
        a.pc.loss_share = l.loss_share;
        a.pc.gain = formula_constants::BALANCE_GAIN;
        a.pc.lattice = l.l_u;
        a.pc.max_sweeps = l.balance_sweeps;
        a.attached = true;
        return true;
    }

    Operators OperatorFullGpu::build(std::vector<UnifiedCell>& cells, AssembledScene& assembled,
                                     const FieldBuildCounts& counts, const Carrier& carrier, const Channels& channels,
                                     bool export_exits, bool timestamps) {
        auto& a = *impl_;
        if (!a.attached || a.layout->entries) {
            throw std::logic_error("Expected a fresh attached operator batch");
        }
        a.layout->entries = assembled.cell_entries.data();
        a.layout->bindings.resize(cells.size());
        auto ops = prepare_operators(cells, assembled, counts, {}, &carrier, &channels, true);
        a.table.unknown_count = assembled.numbering.unknown_count;
        a.table.entry_count = assembled.numbering.entry_count;
        a.table.cell_count = cells.size();
        a.layout->pack(a.scene, a.gpu, assembled);
        a.run(export_exits, timestamps);
        if (export_exits) {
            a.export_relation(ops);
        }
        return ops;
    }

    const GpuCellAssetTable& OperatorFullGpu::assets(const EntryRelation& r) {
        auto& a = *impl_;
        if (a.scaled || !a.table.total_rows) {
            throw std::logic_error("Expected fresh solver assets");
        }
        std::vector<Real> scale(a.pc.nodes, 1);
        for (U i = 0; i < a.pc.cells; i++) {
            if (!r.chosen(i)) {
                throw std::invalid_argument("Full operator expects a relation for each region");
            }
            const auto& c = a.layout->cells[i];
            for (U j = c.first; j < c.entry_end; j++) {
                scale[j] = r.scale_of(a.layout->nodes[j].target);
            }
        }
        if (!r.exit_scale.empty()) {
            a.ctx.upload_buffer(a.buffer[40], scale.data(), scale.size() * sizeof(Real));
            a.ctx.immediate_submit([&](VkCommandBuffer cmd) {
                barrier(cmd);
                a.dispatch(cmd, SCALE, a.pc.nodes, 0);
            });
        }
        a.scaled = true;
        return a.table;
    }

    void OperatorFullGpu::release_build_storage() {
        auto& a = *impl_;
        if (!a.scaled || !a.table.val_rgb) {
            throw std::logic_error("Expected live, scaled FP32 assets");
        }
        // ARRIVAL reads nodes, rows and edges and writes the pre-response flux.
        // Keep the small stats buffer as the descriptor fallback for unused bindings.
        for (U j = 8; j < COUNT; ++j) {
            if (j != 9 && j != 19 && j != 20 && j != 22 && j != 36) {
                a.bytes -= a.buffer[j].size;
                a.ctx.destroy_buffer(a.buffer[j]);
            }
        }
        auto& t = a.table;
        t.cell_descs = t.row_target = t.row_ptr = t.col_idx = t.val_rgb = t.bucket_info = {};
        t.vram_bytes = 0;
    }

    FieldSolution OperatorFullGpu::flight(const GpuSolveResult& solved, const GpuSolveBuffers& buffers,
                                          const EntryRelation& r, const std::vector<Colour>& incident) {
        auto& a = *impl_;
        if (solved.in_field.size() != a.table.unknown_count || buffers.unknown_count != a.table.unknown_count) {
            throw std::invalid_argument("Flight requires the solved incoming field and device buffers");
        }
        a.descriptors(ARRIVAL, &buffers);
        a.ctx.immediate_submit([&](VkCommandBuffer cmd) {
            barrier(cmd);
            a.dispatch(cmd, ARRIVAL, a.pc.nodes, 0);
        });
        std::vector<Quad> flux(a.table.unknown_count);
        a.ctx.download_buffer(a.buffer[36], flux.data(), flux.size() * sizeof(Quad));
        std::vector<Colour> landed(flux.size());
        auto input = solved.u;
        for (const auto& n : a.layout->nodes) {
            if (n.patch < 0) {
                input[n.col] = solved.in_field[n.col];
            }
        }
        apply_relation_incident(r, input, landed);
        FieldSolution out;
        out.products.resize(a.table.cell_count);
        for (U i = 0; i < a.pc.cells; i++) {
            const auto& cell = a.layout->cells[i];
            auto& arr = out.products[i]["arrival_field"];
            const auto& set = *a.layout->bindings[i].patches;
            for (U j = cell.entry_end; j < cell.end; j++) {
                U id = a.layout->nodes[j].col;
                const auto& p = set.patch(set.patch_of_arriving(j - cell.entry_end));
                Colour v{flux[id][0], flux[id][1], flux[id][2]};
                if (p.uniform) {
                    v = v + landed[id] + (incident.empty() ? Colour{} : incident.at(id));
                }
                arr.push_back(p.measure > 0 ? (Real(1) / p.measure) * v : Colour{});
            }
            out.products[i]["slopes"].resize(arr.size() * 2);
        }
        return out;
    }
    std::vector<Colour> OperatorFullGpu::lift_flux(const std::vector<Colour>& u, int grid) const {
        const auto& a = *impl_;
        if (grid < 1 || grid > 4 || !a.table.total_rows || u.size() != a.table.unknown_count) {
            throw std::invalid_argument("Invalid flux grid or solution");
        }
        std::vector<Colour> out;
        const auto& h = *a.layout;
        for (const auto& cell : h.cells) {
            if (grid % cell.k) {
                throw std::invalid_argument("Flux grids must be nested");
            }
            const int side = grid / cell.k;
            for (U j = cell.first; j < cell.end;) {
                const auto& node = h.nodes[j];
                if (node.patch >= 0 && h.patches[node.patch].uniform) {
                    out.push_back(u.at(node.target));
                    ++j;
                    continue;
                }
                // Entry nodes already enumerate OUT in reversed-square order.
                // Reversal commutes with subdivision on these nested grids.
                for (int y = 0; y < grid; ++y) {
                    for (int x = 0; x < grid; ++x) {
                        auto id = h.nodes.at(j + (y / side) * cell.k + x / side).target;
                        out.push_back((Real(1) / (side * side)) * u.at(id));
                    }
                }
                j += cell.k * cell.k;
            }
        }
        return out;
    }

    OperatorFullStats OperatorFullGpu::stats() const {
        return impl_->stats;
    }
    uint64_t OperatorFullGpu::bytes() const {
        return impl_->bytes;
    }
    const std::vector<TimestampScope>& OperatorFullGpu::timings() const {
        return impl_->timings;
    }
}  // namespace bolt::vk
