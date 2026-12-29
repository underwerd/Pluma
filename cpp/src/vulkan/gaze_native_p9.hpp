// P9's public exit export constructs host sparse blocks. Use the same
// Layout and compute pipelines with PRODUCT in its all-columns phase so
// passage and reflection stay together until the device splits the rows.
#pragma once

#include "gaze_native_batch.hpp"
#include <bit>
#include <cstring>
#include "bolt/core/numerics.hpp"

namespace bolt::vk::native {
    using PackedCell = std::pair<NativeOperator, std::vector<uint32_t>>;

    inline void storage_barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0,
                             nullptr, 0, nullptr);
    }

    class DeviceBatch {
        using U = uint32_t;
        static constexpr U COUNT = 42;
        enum Kernel { GRAPH, TRACE, MATERIAL, BALANCE, CHECKPOINT, PRODUCT, PACK, KERNELS };
        static constexpr const char* names[KERNELS] = {"operator_graph",   "operator_trace",      "operator_material",
                                                       "operator_balance", "operator_checkpoint", "operator_product",
                                                       "gaze_native_pack"};
        struct Push {
            U nodes, jobs, pairs, events, terms, phase, step, cells;
            Real loss_share, gain;
            U lattice, sweeps;
        } pc{};
        static_assert(sizeof(Push) == 48 && sizeof(OperatorFullStats) == 72);
        const VkContext& ctx;
        std::array<GpuBuffer, COUNT> buf{};
        GpuBuffer staging{};
        std::array<ComputePipeline, KERNELS> pipes{};
        std::vector<std::array<U, 16>> desc;
        U limit{};
        void allocate(U j, VkDeviceSize size) {
            if (size > limit) {
                throw std::length_error("P9 storage range exceeded at binding " + std::to_string(j));
            }
            buf[j] = ctx.create_buffer(std::max<VkDeviceSize>(16, size),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        void stage(size_t size) {
            ctx.destroy_buffer(staging);
            staging = ctx.create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        void pipelines(const GpuScene& scene) {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            std::array<VkDescriptorBufferInfo, COUNT> info{};
            std::array<VkWriteDescriptorSet, COUNT> writes{};
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &scene.scene_tlas.handle;
            for (U j = 0; j < COUNT; ++j) {
                auto type = j ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                bindings.push_back({j, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
                auto& w = writes[j];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.descriptorType = type;
                w.dstBinding = j;
                w.descriptorCount = 1;
                if (j) {
                    const auto& b = buf[j] ? buf[j] : buf[20];
                    info[j] = {b.handle, 0, b.size};
                    w.pBufferInfo = &info[j];
                } else {
                    w.pNext = &as;
                }
            }
            for (U i = 0; i < KERNELS; ++i) {
                pipes[i] = ctx.create_compute_pipeline(VkContext::shader_path(std::string(names[i]) + ".comp.spv"),
                                                       bindings, sizeof(pc));
            }
            for (auto& w : writes) {
                w.dstSet = pipes[0].desc_set;
            }
            vkUpdateDescriptorSets(ctx.device(), COUNT, writes.data(), 0, nullptr);
        }
        void run(VkCommandBuffer cmd, Kernel k, U count, U step = 0) {
            pc.step = step;
            const auto& p = pipes[k];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &pipes[0].desc_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            const U groups = (count + 127) / 128, y = (groups + 65534) / 65535;
            vkCmdDispatch(cmd, (groups + y - 1) / y, y, 1);
            storage_barrier(cmd);
        }
        void measure(VkCommandBuffer cmd) {
            auto scan = [&](U start) {
                run(cmd, GRAPH, pc.nodes, start);
                run(cmd, GRAPH, 128, start + 1);
                run(cmd, GRAPH, pc.nodes, start + 2);
            };
            for (pc.phase = 0; pc.phase < 2; ++pc.phase) {
                vkCmdFillBuffer(cmd, buf[32].handle, 0, VK_WHOLE_SIZE, 0);
                if (pc.phase) {
                    vkCmdFillBuffer(cmd, buf[20].handle, 0, 8, 0);
                    vkCmdFillBuffer(cmd, buf[20].handle, 20, 4, 0);
                }
                storage_barrier(cmd);
                run(cmd, GRAPH, pc.nodes);
                run(cmd, TRACE, pc.jobs);
                if (pc.phase) {
                    run(cmd, MATERIAL, pc.events);
                }
                scan(1);
                run(cmd, GRAPH, pc.pairs, 4);
                run(cmd, GRAPH, pc.nodes, 5);
                U last = pc.phase ? pc.sweeps : std::min<U>(pc.sweeps, formula_constants::LOSS_LOOK);
                for (U sweep = 0; sweep <= last; ++sweep) {
                    run(cmd, BALANCE, pc.nodes, sweep);
                    if (!sweep || (sweep >= formula_constants::BALANCE_FIRST_CHECK && !(sweep & (sweep - 1)))) {
                        for (U j = 0; j < 4; ++j) {
                            run(cmd, CHECKPOINT, j == 3 ? pc.cells : pc.nodes, (sweep << 3) | j);
                        }
                    }
                }
                run(cmd, CHECKPOINT, pc.nodes, 4 + pc.phase);
            }
            pc.phase = 0;
            run(cmd, PRODUCT, pc.nodes);
            scan(6);
            run(cmd, GRAPH, pc.cells, 9);
            run(cmd, PRODUCT, pc.nodes, 1);
            run(cmd, PACK, pc.cells);
        }
        OperatorFullStats audit() const {
            OperatorFullStats stats{};
            ctx.download_buffer(buf[20], &stats, sizeof(stats));
            if (stats.fault || !(stats.max_column >= 0 && stats.max_column <= 1 + numerics().check_table_sum)) {
                throw std::runtime_error("Invalid native P9 operator, fault " + std::to_string(stats.fault));
            }
            return stats;
        }

    public:
        explicit DeviceBatch(const VkContext& context) : ctx(context) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
            limit = props.limits.maxStorageBufferRange;
        }
        DeviceBatch(const DeviceBatch&) = delete;
        ~DeviceBatch() {
            for (auto& p : pipes) {
                ctx.destroy_compute_pipeline(p);
            }
            for (U j = 8; j < COUNT; ++j) {
                ctx.destroy_buffer(buf[j]);
            }
            ctx.destroy_buffer(staging);
        }

        // Inputs are the P9 quadrature geometry. Only counters and allocation
        // extents (64 bytes per cell) cross back before packing.
        void build(const GpuScene& g, const full::Layout& h, const KindChoice& kind) {
            if (h.nodes.empty() || h.jobs.empty() || h.jobs.size() > UINT32_MAX / 16) {
                throw std::length_error("Invalid native P9 batch size");
            }
            U n = h.nodes.size(), jobs = h.jobs.size();
            auto& l = kind.lattice;
            pc = {n,
                  jobs,
                  4 * jobs,
                  4 * jobs,
                  12 * jobs,
                  0,
                  0,
                  U(h.cells.size()),
                  l.loss_share,
                  formula_constants::BALANCE_GAIN,
                  U(l.l_u),
                  U(l.balance_sweeps)};
            buf[1] = g.cell_tri_offset;
            buf[2] = g.tri_meta;
            buf[3] = g.materials;
            buf[4] = g.textures;
            buf[5] = g.texels;
            buf[6] = g.srgb_lut;
            buf[7] = g.rough_tables;
            struct Input {
                U index;
                const void* data;
                VkBufferCopy copy;
            };
            std::vector<Input> inputs;
            size_t bytes = 0;
            auto source = [&](U j, const auto& v) {
                size_t len = v.size() * sizeof(v.front());
                allocate(j, len);
                if (len) {
                    inputs.push_back({j, v.data(), {bytes, 0, len}});
                    bytes += len;
                }
            };
            source(8, h.cells);
            source(9, h.nodes);
            source(10, h.faces);
            source(11, h.polygons);
            source(12, h.planes);
            source(13, h.heads);
            source(14, h.pieces);
            source(15, h.fragments);
            source(16, h.patches);
            source(17, h.points);
            source(18, h.jobs);
            source(39, h.directions);
            allocate(19, 64ull * n);
            allocate(20, sizeof(OperatorFullStats));
            for (U j : {21, 22, 23}) {
                allocate(j, 16ull * pc.pairs);
            }
            allocate(24, 48ull * pc.events);
            allocate(25, 16ull * h.bin_count);
            allocate(26, 20ull * n);
            allocate(27, 4ull * ((n + 127) / 128 + 130));
            allocate(28, 4ull * (n + 1));
            allocate(29, 16ull * n);
            allocate(30, 4ull * pc.terms);
            allocate(31, 16ull * pc.terms);
            allocate(32, 16ull * pc.cells);
            allocate(37, 64ull * pc.cells);
            allocate(38, 4ull * n);
            allocate(40, 4ull * n);
            pipelines(g);
            stage(bytes);
            for (auto& in : inputs) {
                std::memcpy(static_cast<char*>(staging.mapped) + in.copy.srcOffset, in.data, in.copy.size);
            }
            ctx.immediate_submit([&](auto cmd) {
                storage_barrier(cmd);
                for (auto& in : inputs) {
                    vkCmdCopyBuffer(cmd, staging.handle, buf[in.index].handle, 1, &in.copy);
                }
                for (U j : {20, 25, 26, 27, 28, 37}) {
                    vkCmdFillBuffer(cmd, buf[j].handle, 0, VK_WHOLE_SIZE, 0);
                }
                vkCmdFillBuffer(cmd, buf[40].handle, 0, VK_WHOLE_SIZE, std::bit_cast<U>(Real(1)));
                storage_barrier(cmd);
                measure(cmd);
            });
            audit();
            desc.resize(pc.cells);
            ctx.download_buffer(buf[37], desc.data(), buf[37].size);
        }
        void pack(std::vector<PackedCell>& cells) {
            size_t size = 0;
            for (auto& [op, data] : cells) {
                size += 4 * (data.size() + 1);
            }
            stage(size);
            std::vector<VkBufferCopy> copies;
            size_t offset = 0;
            for (size_t j = 0; j < cells.size(); ++j) {
                auto& [op, data] = cells[j];
                auto& d = desc.at(j);
                if (op.entries != d[4] || op.unknowns != d[6] || 3 * op.entries + op.unknowns > 65536) {
                    throw std::length_error("Native P9 cell extent mismatch");
                }
                op.rows = data.size() + 1;
                op.terms = op.rows + 4 * (op.entries + op.unknowns);
                op.arrivals = op.terms + 2 * d[3];
                op.storage = ctx.create_buffer(4ull * (op.arrivals + 2ull * d[9]),
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                data.push_back(op.arrivals);
                d[10] = op.rows;
                d[11] = op.terms;
                d[12] = op.arrivals;
                std::memcpy(&d[14], &op.storage.address, sizeof(VkDeviceAddress));
                copies.push_back({offset, 0, data.size() * 4});
                std::memcpy(static_cast<char*>(staging.mapped) + offset, data.data(), copies.back().size);
                offset += copies.back().size;
            }
            ctx.immediate_submit([&](auto cmd) {
                storage_barrier(cmd);
                for (size_t i = 0; i < copies.size(); ++i) {
                    vkCmdCopyBuffer(cmd, staging.handle, cells[i].first.storage.handle, 1, &copies[i]);
                }
                vkCmdUpdateBuffer(cmd, buf[37].handle, 0, buf[37].size, desc.data());
                storage_barrier(cmd);
                run(cmd, PACK, pc.nodes, 1);
            });
            auto stats = audit();
            for (auto& [op, data] : cells) {
                op.largest_column = stats.max_column;
                std::vector<U>{}.swap(data);
            }
        }
    };
}  // namespace bolt::vk::native
