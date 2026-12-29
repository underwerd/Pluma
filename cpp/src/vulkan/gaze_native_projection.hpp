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
            std::vector<char> open;
            auto read = [&](uint32_t offset, uint32_t length, bool with_mask = false) {
                std::vector<full::Quad> data(length);
                ctx.download_buffer(f.field, data.data(), 16ull * length, 16ull * offset);
                std::vector<Colour> x;
                x.reserve(length);
                for (auto c : data) {
                    x.push_back({c[0], c[1], c[2]});
                    if (with_mask)
                        open.push_back(c[3] != 0);
                }
                return x;
            };
            auto x = read(4 * f.entries + 2 * f.unknowns, f.entries);
            auto p = read(3 * f.entries, f.unknowns, true);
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
            light.cells[f.id].open = std::move(open);
        }
        Carrier carrier(std::move(refs));
        return upload_flight_field(ctx, scene, carrier, {}, {}, &light, gpu);
    }

    // Only compact incident RGB reaches the existing chart constructor.
    // Copy all active cells in one submission, without a global solution.
    inline void gpu_arrivals(const VkContext& ctx, std::span<const NativeField> fields, front::Complement& light) {
        size_t states = 0;
        for (const auto& f : fields)
            states += f.unknowns;
        if (!states)
            return;
        // Readback is sequential. Prefer cached memory to a write-combined
        // upload heap when a coherent cached type is available.
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &memory);
        constexpr VkMemoryPropertyFlags required =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        constexpr auto preferred = required | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        VkMemoryPropertyFlags flags = required;
        for (uint32_t j = 0; j < memory.memoryTypeCount; ++j) {
            if ((memory.memoryTypes[j].propertyFlags & preferred) == preferred)
                flags = preferred;
        }
        auto host = ctx.create_buffer(16ull * states, VK_BUFFER_USAGE_TRANSFER_DST_BIT, flags);
        try {
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                storage_barrier(cmd);
                size_t first = 0;
                for (const auto& f : fields) {
                    if (!f.unknowns)
                        continue;
                    VkBufferCopy region{16ull * (6 * f.entries + 4 * f.unknowns), 16ull * first, 16ull * f.unknowns};
                    vkCmdCopyBuffer(cmd, f.field.handle, host.handle, 1, &region);
                    first += f.unknowns;
                }
            });
            std::vector<full::Quad> flux(states);
            std::memcpy(flux.data(), host.mapped, states * sizeof(full::Quad));
            size_t j = 0;
            for (const auto& f : fields) {
                auto& r = light.cells[f.id];
                r.given = f.unknowns != 0;
                r.arriving.reserve(f.unknowns);
                r.open.reserve(f.unknowns);
                for (uint32_t i = 0; i < f.unknowns; ++i) {
                    auto a = flux[j++];
                    Colour x = f.op->inverse_area.at(i) * Colour{a[0], a[1], a[2]};
                    if (!(x.x >= 0 && x.y >= 0 && x.z >= 0 && std::isfinite(x.x + x.y + x.z)))
                        throw std::runtime_error("Invalid native arrival");
                    r.arriving.push_back(x);
                    r.open.push_back(a[3] != 0);
                }
                r.slopes.resize(2 * f.unknowns);
                if (f.op->directional)
                    r.leaving.resize(f.unknowns);
            }
        } catch (...) {
            ctx.destroy_buffer(host);
            throw;
        }
        ctx.destroy_buffer(host);
    }
}  // namespace bolt::vk::native
