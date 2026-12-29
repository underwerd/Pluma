// Residency metadata and Flight's fixed-stride patch atlas. Victims are
// selected by the device. Only requested slots have operator allocations.
#pragma once

#include "bolt/vulkan/gaze_native_gpu.hpp"

#include <array>
#include <stdexcept>

namespace bolt::vk::native {
    constexpr uint32_t CAP = 256;
    using Pair = std::array<uint32_t, 2>;
    using Quad = std::array<uint32_t, 4>;
    struct State {
        uint32_t count, visible, misses, faults;
        uint32_t ids[CAP];
        Pair requests[CAP];
        uint32_t keys[CAP * 2], bits[CAP / 16], tail[2], queue[2][CAP], prefix[CAP];
        alignas(16) Quad draw, groups;
        uint32_t paths[2], direct, continued, edges, truncated, landed;
        Real change, energy;
    };

    inline GpuBuffer storage(const VkContext& ctx, VkDeviceSize size, bool address = false) {
        return ctx.create_buffer(size,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, address);
    }

    inline void clear(const VkContext& ctx, const GpuBuffer& buffer) {
        ctx.immediate_submit([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, buffer.handle, 0, VK_WHOLE_SIZE, 0); });
    }

    struct Asset {
        NativeOperator op{};
        GpuBuffer field{};
        VkDeviceSize field_bytes{};
        uint32_t id{};
    };
    struct GpuAsset {
        VkDeviceAddress data, field, rows, scratch;
        Quad shape, base, atlas;
    };
    static_assert(sizeof(GpuAsset) == 80);

    struct AssetCache {
        const VkContext& ctx;
        std::vector<Asset> assets;
        GpuBuffer records{}, lru{};
        GpuFlightField flight{};
        static constexpr uint32_t PATCHES = 4096, REFS = 131072, SIDE = 8, VOXELS = SIDE * SIDE * SIDE;

        explicit AssetCache(const VkContext& context) : ctx(context) {}
        AssetCache(const AssetCache&) = delete;
        AssetCache& operator=(const AssetCache&) = delete;
        void init(const GpuScene& scene, uint32_t capacity) {
            assets.resize(capacity);
            records = storage(ctx, capacity * sizeof(GpuAsset));
            lru = storage(ctx, capacity * sizeof(Pair));
            clear(ctx, lru);
            auto cells = scene.info.cell_count;
            flight.cell_ranges = storage(ctx, cells * sizeof(GpuCellFieldRange));
            flight.tri_field_irradiance = storage(ctx, scene.info.triangle_count * 16ull);
            clear(ctx, flight.cell_ranges);
            clear(ctx, flight.tri_field_irradiance);
            flight.total_patches = capacity * PATCHES;
            flight.total_grid_voxels = capacity * (VOXELS + 1);
            flight.total_grid_refs = capacity * REFS;
            flight.patches = storage(ctx, flight.total_patches * sizeof(GpuPatchField));
            flight.grid_descs = storage(ctx, cells * sizeof(GpuCellGridDesc));
            flight.grid_voxel_ptr = storage(ctx, 4ull * flight.total_grid_voxels);
            flight.grid_patch_idx = storage(ctx, 4ull * flight.total_grid_refs);
        }
        void release(Asset& a) {
            ctx.destroy_buffer(a.op.storage);
            ctx.destroy_buffer(a.field);
        }
        ~AssetCache() {
            for (auto& a : assets) {
                release(a);
            }
            ctx.destroy_buffer(records);
            ctx.destroy_buffer(lru);
            destroy_flight_field(ctx, flight);
        }

        // Record small immutable metadata directly in one command buffer.
        // Each slot has its own byte ranges, including the voxel sentinel.
        static void write(VkCommandBuffer cmd, const GpuBuffer& buffer, const void* data, size_t size, size_t offset) {
            if (offset + size > buffer.size || (offset | size) % 4)
                throw std::logic_error("invalid cache upload range");
            for (size_t j = 0; j < size; j += 65536) {
                vkCmdUpdateBuffer(cmd, buffer.handle, offset + j, std::min<size_t>(65536, size - j),
                                  static_cast<const char*>(data) + j);
            }
        }

        // Place every patch in each voxel meeting the radius-three kernel.
        // The per-slot sentinel permits independent eviction in any order.
        void grid(VkCommandBuffer cmd, uint32_t slot, uint32_t id, const NativeOperator& op) {
            const auto& patches = op.patches;
            if (patches.empty()) {
                return;
            }
            if (patches.size() > PATCHES) {
                throw std::runtime_error("native patch atlas capacity exceeded");
            }
            write(cmd, flight.patches, patches.data(), patches.size() * sizeof(GpuPatchField),
                  slot * PATCHES * sizeof(GpuPatchField));
            // Clipped P9 triangles address their supports directly.
            if (op.landing)
                return;
            GpuCellGridDesc desc{};
            Real inv[3];
            for (int k = 0; k < 3; ++k) {
                Real lo = patches.front().centroid[k], hi = lo;
                for (const auto& p : patches) {
                    lo = std::min(lo, p.centroid[k] - p.radius);
                    hi = std::max(hi, p.centroid[k] + p.radius);
                }
                desc.origin_inv_dx[k] = lo;
                desc.dims_cell_offset[k] = hi > lo ? SIDE : 1;
                inv[k] = hi > lo ? Real(SIDE) / (hi - lo) : 0;
            }
            desc.origin_inv_dx[3] = inv[0];
            desc.inv_dy_inv_dz_pad[0] = inv[1];
            desc.inv_dy_inv_dz_pad[1] = inv[2];
            desc.dims_cell_offset[3] = slot * (VOXELS + 1);
            std::array<std::vector<uint32_t>, VOXELS> voxels;
            for (uint32_t i = 0; i < patches.size(); ++i) {
                const auto& p = patches[i];
                auto index = [&](int k, int sign) {
                    auto x = (p.centroid[k] + sign * 3 * p.radius - desc.origin_inv_dx[k]) * inv[k];
                    return uint32_t(std::clamp(int(x), 0, int(SIDE) - 1));
                };
                for (auto z = index(2, -1); z <= index(2, 1); ++z) {
                    for (auto y = index(1, -1); y <= index(1, 1); ++y) {
                        for (auto x = index(0, -1); x <= index(0, 1); ++x) {
                            voxels[x + SIDE * (y + SIDE * z)].push_back(slot * PATCHES + i);
                        }
                    }
                }
            }
            std::vector<uint32_t> refs, ptr{slot * REFS};
            for (const auto& v : voxels) {
                refs.insert(refs.end(), v.begin(), v.end());
                ptr.push_back(slot * REFS + refs.size());
            }
            if (refs.size() > REFS) {
                throw std::runtime_error("native patch grid capacity exceeded");
            }
            write(cmd, flight.grid_descs, &desc, sizeof(desc), id * sizeof(desc));
            write(cmd, flight.grid_voxel_ptr, ptr.data(), ptr.size() * 4, slot * (VOXELS + 1) * 4);
            write(cmd, flight.grid_patch_idx, refs.data(), refs.size() * 4, slot * REFS * 4);
        }

        void populate(const State& s, CellOperatorProvider& provider, uint32_t rays) {
            if (!s.misses) {
                return;
            }
            std::vector<int> ids;
            for (uint32_t i = 0; i < s.misses; ++i) {
                ids.push_back(s.requests[i][0]);
            }
            std::sort(ids.begin(), ids.end());
            for (uint32_t i = 0; i < s.misses; ++i) {
                auto& a = assets.at(s.requests[i][1]);
                if (a.op.storage) {
                    provider.evict(a.id);
                }
            }
            provider.prepare(ids);
            for (uint32_t i = 0; i < s.misses; ++i) {
                auto [id, slot] = s.requests[i];
                auto& a = assets.at(slot);
                release(a);
                a.id = id;
                a.op = provider.supply(ctx, id);
                auto& op = a.op;
                uint32_t n = op.entries;
                // These three address ranges always have the same lifetime.
                // The CSR and its sample cache require only 8-byte alignment.
                a.field_bytes = 16ull * (6 * n + (op.rows ? 5 : 4) * op.unknowns);
                a.field = storage(ctx, a.field_bytes + 8ull * n * (1 + rays), true);
            }
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                for (uint32_t i = 0; i < s.misses; ++i) {
                    auto [id, slot] = s.requests[i];
                    auto& a = assets.at(slot);
                    auto& op = a.op;
                    uint32_t n = op.entries;
                    vkCmdFillBuffer(cmd, a.field.handle, 0, a.field_bytes, 0);
                    grid(cmd, slot, id, op);
                    GpuAsset gpu{op.storage.address,
                                 a.field.address,
                                 a.field.address + a.field_bytes,
                                 a.field.address + a.field_bytes + 8ull * n,
                                 {n, op.unknowns, op.squares, op.rows},
                                 {op.terms, op.faces, op.pieces, op.planes},
                                 {slot * PATCHES, uint32_t(op.patches.size()), op.emission, op.landing}};
                    write(cmd, records, &gpu, sizeof(gpu), slot * sizeof(gpu));
                    op.patches.clear();
                }
            });
        }
    };
}  // namespace bolt::vk::native
