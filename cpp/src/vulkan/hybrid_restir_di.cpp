#include "bolt/vulkan/hybrid_restir_di.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>

namespace bolt::vk {
    namespace {
        // The proposal is a discrete PMF times uniform measure on each triangle.
        // Store area * Le (intensity for delta lamps) to absorb the area Jacobian.
        struct alignas(16) Light {
            float origin[3], inner;
            float edge_u[3], outer;  // axis and outer cosine for a spot
            float edge_v[3], pmf;
            float normal[3];
            int32_t triangle;  // -1 point, -2 spot
            float energy[3];
            uint32_t two_sided;
        };
        struct Alias {
            float threshold;
            uint32_t other;
        };
        static_assert(sizeof(Light) == 80 && sizeof(Alias) == 8);

        template <class T> std::vector<T> read_table(const VkContext& ctx, const GpuBuffer& buffer, uint32_t count) {
            std::vector<T> result(count);
            if (count)
                ctx.download_buffer(buffer, result.data(), sizeof(T) * count);
            return result;
        }

        // Only executed during setup. The scene retains host triangle metadata but no lamp/material mirrors.
        std::vector<Light> gather_lights(const VkContext& ctx, const GpuScene& scene,
                                         std::array<VkBool32, 2>& specialization) {
            const auto& info = scene.info;
            const auto materials = read_table<GpuMaterial>(ctx, scene.materials, info.material_count);
            // Opacity modes are immutable under relighting. Include mask and blend,
            // even if the current camera sees only opaque surfaces.
            specialization[0] = std::all_of(materials.begin(), materials.end(),
                                            [](const GpuMaterial& m) { return m.opacity_mode == 0; });
            // Eliminate texture and glossy BRDF temporaries from every candidate
            // on untextured diffuse scenes. Smooth vertex normals remain active.
            specialization[1] = std::all_of(materials.begin(), materials.end(), [](const GpuMaterial& m) {
                constexpr int rough_or_gltf = (1 << 2) | (1 << 3);
                return !(m.flags & rough_or_gltf) && m.coat_factor == 0 && m.normal_texture < 0 && m.base_texture < 0;
            });
            std::vector<Light> lights;
            for (const auto& a : read_table<GpuAreaLight>(ctx, scene.area_lights, info.area_light_count)) {
                const auto& tri = scene.host_tri_meta.at(a.tri_idx);
                const auto& mat = materials.at(a.material);
                Light l{};
                l.triangle = a.tri_idx;
                l.two_sided = tri.flags & 1;
                for (int c = 0; c < 3; ++c) {
                    l.origin[c] = tri.p0[c];
                    l.edge_u[c] = tri.p1[c] - tri.p0[c];
                    l.edge_v[c] = tri.p2[c] - tri.p0[c];
                    l.normal[c] = tri.geo_n[c];
                    l.energy[c] = a.area * mat.emitted[c];
                }
                lights.push_back(l);
            }
            for (const auto& s : read_table<GpuSpotLamp>(ctx, scene.spot_lamps, info.spot_lamp_count)) {
                Light l{};
                l.triangle = -2;
                l.inner = s.cos_inner;
                l.outer = s.cos_outer;
                std::copy_n(s.position, 3, l.origin);
                std::copy_n(s.axis, 3, l.edge_u);
                std::copy_n(s.intensity, 3, l.energy);
                lights.push_back(l);
            }
            for (const auto& p : read_table<GpuPointLamp>(ctx, scene.point_lamps, info.point_lamp_count)) {
                Light l{};
                l.triangle = -1;
                std::copy_n(p.position, 3, l.origin);
                std::copy_n(p.intensity, 3, l.energy);
                lights.push_back(l);
            }
            return lights;
        }

        std::vector<Alias> build_alias(std::span<Light> lights) {
            const auto n = lights.size();
            std::vector<double> mass;
            for (const Light& l : lights) {
                const double lum =
                    0.2126L * l.energy[0] + (1 - 0.2126L - 0.0722L) * l.energy[1] + 0.0722L * l.energy[2];
                // Integrate the quadratic cone falloff of bolt_spot_cone_law over solid angle.
                double angle = l.two_sided ? 2 : 1;
                if (l.triangle == -1)
                    angle = 4;
                if (l.triangle == -2)
                    angle = 2 * (1.0L - l.inner + std::max(0.0f, l.inner - l.outer) / 3.0L);
                mass.push_back(lum * angle * std::numbers::pi);
            }
            const double total = std::accumulate(mass.begin(), mass.end(), double{0});
            if (total == 0)
                return {};
            std::vector<Alias> table(n);
            std::vector<uint32_t> small, large;
            for (uint32_t i = 0; i < n; ++i) {
                mass[i] *= n / total;
                if (!std::isfinite(mass[i]) || mass[i] < 0)
                    throw std::invalid_argument("Invalid lamp power");
                (mass[i] < 1 ? small : large).push_back(i);
                table[i] = {1.0f, i};
            }
            while (!small.empty() && !large.empty()) {
                const uint32_t s = small.back(), l = large.back();
                small.pop_back();
                large.pop_back();
                table[s] = {static_cast<float>(mass[s]), l};
                mass[l] -= 1 - mass[s];
                (mass[l] < 1 ? small : large).push_back(l);
            }
            // Use the actual PMF represented by the rounded thresholds.
            std::fill(mass.begin(), mass.end(), 0.0);
            for (uint32_t i = 0; i < n; ++i) {
                mass[i] += table[i].threshold;
                mass[table[i].other] += double{1} - table[i].threshold;
            }
            for (uint32_t i = 0; i < n; ++i)
                lights[i].pmf = static_cast<float>(mass[i] / n);
            return table;
        }

        struct Push {
            GpuCamera camera;
            uint32_t frame, seed, lights, candidates;
            uint32_t max_history, neighbors, spatial_passes, iteration;
            float radius, scale;
            uint32_t temporal, test_neighbors;
        };
        static_assert(sizeof(Push) == 128);

        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr auto read_write = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes, VkPipelineStageFlags dst,
                     VkAccessFlags accesses) {
            VkMemoryBarrier mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mem.srcAccessMask = writes;
            mem.dstAccessMask = accesses;
            vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &mem, 0, nullptr, 0, nullptr);
        }

        constexpr uint32_t binding_count = 20;
        std::vector<VkDescriptorSetLayoutBinding> bindings() {
            std::vector<VkDescriptorSetLayoutBinding> result;
            for (uint32_t i = 0; i < binding_count; ++i) {
                const auto type = i == 0   ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                                  : i == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                result.push_back({i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            return result;
        }

        // All descriptors stay fixed for the lifetime of the scene and visibility target.
        void bind_resources(const VkContext& ctx, VkDescriptorSet set, const GpuScene& scene,
                            const GpuVisibilityBuffer& vis,
                            const std::array<const GpuBuffer*, binding_count - 2>& buffers) {
            VkWriteDescriptorSetAccelerationStructureKHR as{};
            as.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &scene.scene_tlas.handle;
            const VkDescriptorImageInfo image{VK_NULL_HANDLE, vis.vis_image.view, VK_IMAGE_LAYOUT_GENERAL};
            std::array<VkDescriptorBufferInfo, binding_count> infos{};
            std::array<VkWriteDescriptorSet, binding_count> writes{};
            for (const auto& b : bindings()) {
                auto& w = writes[b.binding];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = set;
                w.dstBinding = b.binding;
                w.descriptorCount = 1;
                w.descriptorType = b.descriptorType;
                if (b.binding == 0)
                    w.pNext = &as;
                else if (b.binding == 1)
                    w.pImageInfo = &image;
                else {
                    infos[b.binding] = {buffers[b.binding - 2]->handle, 0, VK_WHOLE_SIZE};
                    w.pBufferInfo = &infos[b.binding];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), binding_count, writes.data(), 0, nullptr);
        }
    }  // namespace

    HybridRestirDiGpu::HybridRestirDiGpu(const VkContext& ctx, const GpuScene& scene, const GpuVisibilityBuffer& vis,
                                         uint32_t exact_lamp_budget)
        : ctx_(ctx), width_(vis.width), height_(vis.height), profiler_(ctx.create_profiler(6)) {
        if (!width_ || !height_ || !vis.vis_image || !scene.scene_tlas)
            throw std::invalid_argument("ReSTIR requires a scene and visibility buffer");
        const VkDeviceSize pixels = VkDeviceSize(width_) * height_;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
        if (pixels > props.limits.maxStorageBufferRange / 32)
            throw std::invalid_argument("ReSTIR image exceeds maxStorageBufferRange");
        try {
            std::array<VkBool32, 2> specialization{};
            auto lights = gather_lights(ctx, scene, specialization);
            // A bright, occluded spot would otherwise win most samples below
            // a blocker. Keep the area proposal normalized on its own domain.
            // If it has no power, fall back to the original all-light proposal.
            const size_t areas = scene.info.area_light_count;
            const size_t lamps = lights.size() - areas;
            std::vector<Alias> aliases;
            if (areas && lamps && lamps <= exact_lamp_budget)
                aliases = build_alias(std::span<Light>(lights).first(areas));
            if (aliases.empty())
                aliases = build_alias(lights);
            if (aliases.empty())
                lights.clear();
            sampled_count_ = static_cast<uint32_t>(aliases.size());
            light_count_ = static_cast<uint32_t>(lights.size());
            for (const auto& light : lights)
                if (light.triangle == -1)
                    point_pmf_.push_back(light.pmf);
            constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            lights_ = ctx.create_device_buffer(lights, storage);
            aliases_ = ctx.create_device_buffer(aliases, storage);
            output_ = ctx.create_buffer(pixels * 3 * sizeof(float), storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local);
            prev_camera_ = ctx.create_buffer(sizeof(GpuCamera), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
            initial_ = ctx.create_buffer(pixels * 32, storage, local);
            spatial_ = ctx.create_buffer(pixels * 32, storage, local);
            for (int i = 0; i < 2; ++i) {
                hits_[i] = ctx.create_buffer(pixels * 16, storage, local);
                history_res_[i] = ctx.create_buffer(pixels * 32, storage, local);
            }
            const VkSpecializationMapEntry entries[]{{0, 0, sizeof(VkBool32)}, {1, sizeof(VkBool32), sizeof(VkBool32)}};
            const VkSpecializationInfo spec{2, entries, sizeof(specialization), specialization.data()};
            const char* names[] = {"initial", "temporal", "spatial", "shade"};
            for (size_t i = 0; i < pipes_.size(); ++i) {
                const auto path = ctx.shader_path(std::string("hybrid_restir_") + names[i] + ".comp.spv");
                pipes_[i] = ctx.create_compute_pipeline(path, bindings(), sizeof(Push), &spec);
            }
            // Identical layouts allow every pipeline to share either parity's immutable set.
            for (int i = 0; i < 2; ++i) {
                bind_resources(ctx, pipes_[i].desc_set, scene, vis,
                               {&scene.info_buf, &scene.tri_meta, &scene.materials, &scene.textures, &scene.texels,
                                &scene.srgb_lut, &scene.rough_tables, &scene.cell_tri_offset, &lights_, &aliases_,
                                &hits_[1 - i], &hits_[i], &initial_, &history_res_[1 - i], &history_res_[i], &spatial_,
                                &output_, &prev_camera_});
            }
        } catch (...) {
            destroy();
            throw;
        }
    }

    HybridRestirDiGpu::~HybridRestirDiGpu() {
        destroy();
    }

    void HybridRestirDiGpu::destroy() noexcept {
        for (auto& pipe : pipes_)
            ctx_.destroy_compute_pipeline(pipe);
        for (auto& hit : hits_)
            ctx_.destroy_buffer(hit);
        for (auto& res : history_res_)
            ctx_.destroy_buffer(res);
        for (auto* buf : {&lights_, &aliases_, &initial_, &spatial_, &output_, &prev_camera_})
            ctx_.destroy_buffer(*buf);
    }

    void HybridRestirDiGpu::update_point_lamp(uint32_t index, const GpuPointLamp& lamp) {
        if (index >= point_pmf_.size() || (sampled_count_ == light_count_ && !(point_pmf_[index] > 0)))
            throw std::invalid_argument("ReSTIR: point lamp outside sampling support");
        for (int i = 0; i < 3; ++i)
            if (!std::isfinite(lamp.position[i]) || !std::isfinite(lamp.intensity[i]) || lamp.intensity[i] < 0)
                throw std::invalid_argument("ReSTIR: invalid point lamp");
        // gather_lights appends the point lamps last. Only overwrite the two float3 fields:
        // the alias table, represented probability and light type are still valid.
        const VkDeviceSize offset = (light_count_ - point_pmf_.size() + index) * sizeof(Light);
        ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            barrier(cmd, compute | transfer, VK_ACCESS_TRANSFER_WRITE_BIT, transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdUpdateBuffer(cmd, lights_.handle, offset + offsetof(Light, origin), sizeof(lamp.position),
                              lamp.position);
            vkCmdUpdateBuffer(cmd, lights_.handle, offset + offsetof(Light, energy), sizeof(lamp.intensity),
                              lamp.intensity);
            barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, compute, VK_ACCESS_SHADER_READ_BIT);
        });
        history_ = false;
    }

    void HybridRestirDiGpu::dispatch(VkCommandBuffer cmd, const GpuCamera& camera, const HybridRestirOptions& o,
                                     TimestampProfiler* profiler) {
        if (camera.width != width_ || camera.height != height_ || (o.candidates != 16 && o.candidates != 32) ||
            o.neighbors < 3 || o.neighbors > 5 || o.spatial_passes > 2 || !(o.radius > 0 && o.radius <= 65535) ||
            !(o.light_scale >= 0 && std::isfinite(o.light_scale)) || o.max_history > (1u << 24))
            throw std::invalid_argument("Invalid ReSTIR camera or options");
        const bool reuse = o.temporal && history_ && !o.reset_history && o.max_history > 0;
        Push pc{camera,          frame_,           o.seed,
                sampled_count_,  o.candidates,     reuse ? o.max_history : 0u,
                o.neighbors,     o.spatial_passes, o.adaptive_candidates,
                o.radius,        o.light_scale,    o.temporal,
                o.test_neighbors};
        // Room attachment writes are published by the render pass dependency.
        barrier(cmd, compute | transfer, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, compute,
                read_write);
        uint32_t total = 0;
        if (profiler) {
            profiler->reset(cmd);
            total = profiler->begin(cmd, "total", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }
        const auto set = pipes_[frame_ & 1].desc_set;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[0].layout, 0, 1, &set, 0, nullptr);
        auto run = [&](uint32_t index, const char* name) {
            const auto id = profiler ? profiler->begin(cmd, name, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) : 0;
            const auto& p = pipes_[index];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (width_ + 7) / 8, (height_ + 7) / 8, 1);
            if (index == 1) {
                // Temporal is the final reader of the old camera. Update it in
                // parallel with spatial reuse and shade after this dependency.
                barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute | transfer,
                        read_write | VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdUpdateBuffer(cmd, prev_camera_.handle, 0, sizeof(camera), &camera);
            } else if (index != 3) {
                barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute, read_write);
            }
            if (profiler)
                profiler->end(cmd, id);
        };
        run(0, "initial");
        if (o.temporal)
            run(1, "temporal");
        for (pc.iteration = 0; pc.iteration < o.spatial_passes; ++pc.iteration)
            run(2, "spatial");
        run(3, "shade");
        barrier(cmd, compute | transfer, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, compute | transfer,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (profiler)
            profiler->end(cmd, total);
        history_ = o.temporal;
        ++frame_;
    }

    void HybridRestirDiGpu::record(VkCommandBuffer cmd, const GpuCamera& cam, const HybridRestirOptions& o) {
        dispatch(cmd, cam, o, nullptr);
    }

    HybridRestirResult HybridRestirDiGpu::render(const GpuCamera& cam, const HybridRestirOptions& o) {
        ctx_.immediate_submit([&](VkCommandBuffer cmd) { dispatch(cmd, cam, o, &profiler_); });
        HybridRestirResult result;
        for (const auto& t : profiler_.resolve()) {
            if (t.name == "initial")
                result.initial_ms = t.milliseconds;
            if (t.name == "temporal")
                result.temporal_ms = t.milliseconds;
            if (t.name == "spatial")
                result.spatial_ms += t.milliseconds;
            if (t.name == "shade")
                result.shade_ms = t.milliseconds;
            if (t.name == "total")
                result.total_ms = t.milliseconds;
        }
        if (o.download_rgb) {
            result.direct_rgb.resize(size_t(width_) * height_ * 3);
            ctx_.download_buffer(output_, result.direct_rgb.data(), output_.size);
        }
        return result;
    }
}  // namespace bolt::vk
