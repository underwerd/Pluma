// Flight sees only the complementary field. Reconstruct the pre-material
// arrival on all states, including absorbing and directional surfaces.
#pragma once

#include "gaze_native_full.hpp"

namespace bolt::vk::native {
    inline front::Complement::Cell complement(std::map<std::string, std::vector<Colour>>& products) {
        front::Complement::Cell result;
        result.arriving = std::move(products.at("arrival_field"));
        result.slopes = std::move(products.at("slopes"));
        result.leaving = std::move(products["leaving_landed"]);
        result.given = !result.arriving.empty();
        for (const auto& c : result.arriving) {
            if (!(c.x >= 0 && c.y >= 0 && c.z >= 0 && std::isfinite(c.x + c.y + c.z))) {
                throw std::runtime_error("invalid Flight arrival");
            }
        }
        return result;
    }

    // Match hand_to_read on the scattered field. A direct landing already
    // enters p and is not itself a scattered incident term at the same hit.
    inline GpuFlightField host_projection(const VkContext& ctx, const Scene& scene, const GpuScene& gpu,
                                          gaze::World& world, std::span<const NativeField> fields) {
        front::Complement light;
        std::vector<UnifiedCell> bound;
        std::vector<const UnifiedCell*> refs;
        for (int i = 0; i < world.carrier().count(); ++i) {
            refs.push_back(&world.cell(i));
        }
        light.cells.resize(refs.size());
        bound.reserve(fields.size());
        for (const auto& f : fields) {
            const auto& a = world.asset(f.id);
            bound.push_back(a.bound);
            auto& cell = bound.back();
            cell.placement = world.cell(f.id).placement;
            refs[f.id] = &cell;
            if (!f.unknowns || !cell.callbacks.items.contains("arrival")) {
                continue;
            }
            auto read = [&](uint32_t offset, uint32_t length) {
                std::vector<full::Quad> data(length);
                ctx.download_buffer(f.field, data.data(), 16ull * length, 16ull * offset);
                std::vector<Colour> x;
                x.reserve(length);
                for (auto c : data) {
                    x.push_back({c[0], c[1], c[2]});
                }
                return x;
            };
            auto x = read(4 * f.entries + 2 * f.unknowns, f.entries);
            auto p = read(3 * f.entries, f.unknowns);
            std::vector<Colour> zero(p.size());
            for (size_t i = 0; i < p.size(); ++i) {
                p[i] = p[i] + a.emitted_again.at(0).at(i);
            }
            std::map<std::string, std::vector<Colour>> products;
            CellVectors v;
            v.in_field = x;
            v.private_solutions.push_back(p);
            v.right_hand_sides.push_back(zero);
            v.relation_landed.push_back(zero);
            v.incident.push_back(zero);
            v.relation_incident.push_back(zero);
            v.products = &products;
            cell.callbacks.items.at("arrival").run(v);
            light.cells[f.id] = complement(products);
        }
        Carrier carrier(std::move(refs));
        return upload_flight_field(ctx, scene, carrier, {}, {}, &light, gpu);
    }

    // The two vectors have disjoint global indices. Copy the active slot
    // ranges into one device buffer, with no per-cell solution download.
    inline void gpu_arrivals(FullBatch& batch, const std::map<int, NativeField>& fields, front::Complement& light) {
        const auto& ctx = batch.ctx;
        const auto& num = batch.assembly.numbering;
        GpuSolveBuffers work{};
        work.unknown_count = num.unknown_count;
        work.u = ctx.create_buffer(16ull * num.unknown_count,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        work.in_field = work.u;
        try {
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                auto sync = [&]() {
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                         1, &memory, 0, nullptr, 0, nullptr);
                };
                sync();
                vkCmdFillBuffer(cmd, work.u.handle, 0, VK_WHOLE_SIZE, 0);
                sync();
                for (size_t j = 0; j < batch.ids.size(); ++j) {
                    auto it = fields.find(batch.ids[j]);
                    if (it == fields.end()) {
                        continue;
                    }
                    const auto& f = it->second;
                    VkBufferCopy ranges[] = {
                        {16ull * (4 * f.entries + 2 * f.unknowns), 16ull * num.in_global[j].front(), 16ull * f.entries},
                        {16ull * 3 * f.entries, 16ull * num.private_first[j].front(), 16ull * f.unknowns}};
                    vkCmdCopyBuffer(cmd, f.field.handle, work.u.handle, f.unknowns ? 2 : 1, ranges);
                }
                sync();
            });
            // P9 checks host vector extents. With no host relation, only the
            // device vectors participate in its reciprocal arrival dispatch.
            GpuSolveResult result;
            result.in_field.resize(num.unknown_count);
            result.u.resize(num.unknown_count);
            auto solution = batch.builder.flight(result, work, {}, {});
            for (size_t j = 0; j < batch.ids.size(); ++j) {
                int id = batch.ids[j];
                if (!fields.contains(id)) {
                    continue;
                }
                auto& rec = light.cells[id];
                rec = complement(solution.products.at(j));
                const auto& set = *batch.layout->bindings[j].patches;
                for (int p = 0; p < set.count(); ++p) {
                    if (!set.patch(p).uniform) {
                        rec.leaving.resize(set.leaving_count());
                        break;
                    }
                }
            }
        } catch (...) {
            ctx.destroy_buffer(work.u);
            throw;
        }
        ctx.destroy_buffer(work.u);
    }
}  // namespace bolt::vk::native
