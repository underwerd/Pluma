#include "bolt/vulkan/hybrid_denoiser.hpp"

#include <cmath>
#include <cstring>

namespace bolt::vk {
    namespace {
        float radical_inverse(uint64_t index, unsigned base) {
            double value = 0, factor = 1;
            for (; index; index /= base) {
                factor /= base;
                value += (index % base) * factor;
            }
            return float(value - 0.5);
        }

        PixelJitter offset(const GpuCamera& c, PixelJitter j) {
            if (!c.width || !c.height) throw std::invalid_argument("jitter requires a nonempty camera");
            return {2 * c.tan_half_x * j[0] / c.width, -2 * c.tan_half_y * j[1] / c.height};
        }

        struct Frame {
            GpuCamera previous;
            PixelJitter jitter, previous_jitter;
            uint32_t has_motion;
        };
        struct Temporal {
            uint32_t width, height, reset;
            float alpha;
            PixelJitter correction;
            uint32_t packed_actor;
        };
        struct Atrous {
            uint32_t width, height, stride, final_pass;
            float sigma_n, sigma_l;
            uint32_t compose;
        };
        struct Taa {
            uint32_t width, height;
            float alpha, gamma;
        };
        static_assert(offsetof(Frame, has_motion) == 96 && sizeof(Temporal) == 28 && sizeof(Atrous) == 28 &&
                      sizeof(Taa) == 16);

        constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        using Layout = std::vector<VkDescriptorSetLayoutBinding>;

        Layout buffers_layout(uint32_t count, uint32_t first = 0) {
            Layout layout;
            for (uint32_t i = 0; i < count; ++i)
                layout.push_back({first + i, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            return layout;
        }

        void bind_buffers(VkDevice device, VkDescriptorSet set, uint32_t first,
                          std::initializer_list<const GpuBuffer*> buffers) {
            std::array<VkDescriptorBufferInfo, 10> infos{};
            std::array<VkWriteDescriptorSet, 10> writes{};
            uint32_t i = 0;
            for (const auto* buf : buffers) {
                infos.at(i) = {buf->handle, 0, buf->size};
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = set;
                w.dstBinding = first + i;
                w.descriptorType = storage;
                w.descriptorCount = 1;
                w.pBufferInfo = &infos[i++];
            }
            vkUpdateDescriptorSets(device, i, writes.data(), 0, nullptr);
        }

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            if (from & VK_PIPELINE_STAGE_TRANSFER_BIT) {
                b.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
            }
            if (to & VK_PIPELINE_STAGE_TRANSFER_BIT) {
                b.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT;
            }
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        bool camera_cut(const HybridDenoiserInput& in) {
            float cosine = 0, distance2 = 0;
            for (int k = 0; k < 3; ++k) {
                cosine += in.camera.forward[k] * in.previous_camera.forward[k];
                const float d = in.camera.eye[k] - in.previous_camera.eye[k];
                distance2 += d * d;
            }
            const float limit = 0.2f * in.scene.info.scene_radius;
            return cosine < 0.85f || (limit > 0 && distance2 > limit * limit);
        }
    }  // namespace

    PixelJitter halton_jitter(uint64_t frame_idx) {
        return {radical_inverse(frame_idx + 1, 2), radical_inverse(frame_idx + 1, 3)};
    }

    GpuCamera jitter_visibility_camera(GpuCamera camera, PixelJitter jitter) {
        const auto shift = offset(camera, jitter);
        // Translate clip.xy by a multiple of clip.w without moving the eye.
        for (int k = 0; k < 3; ++k) {
            camera.right[k] -= shift[0] * camera.forward[k];
            camera.up[k] -= shift[1] * camera.forward[k];
        }
        return camera;
    }

    GpuCamera jitter_flight_camera(GpuCamera camera, PixelJitter jitter) {
        const auto shift = offset(camera, jitter);
        for (int k = 0; k < 3; ++k)
            camera.forward[k] += shift[0] * camera.right[k] + shift[1] * camera.up[k];
        return camera;
    }

    struct HybridDenoiserGpu::Impl {
        const VkContext& ctx;
        TimestampProfiler profiler;
        ComputePipeline gbuffer{}, temporal{}, wavelet{}, taa{};
        VkSampler sampler = VK_NULL_HANDLE;
        VkDescriptorPool wave_pool = VK_NULL_HANDLE;
        // First, even-to-odd, odd-to-even. Pass four reuses the second set.
        std::array<VkDescriptorSet, 3> wave_sets{};
        GpuBuffer frame{}, albedo{}, motion{}, signal{}, footprint{};
        struct History {
            GpuBuffer geom, color, moments, rgba;
        } history[2]{};
        GpuBuffer ping[2]{};
        uint32_t width = 0, height = 0, current = 0;
        VkBuffer scene_key = VK_NULL_HANDLE;
        bool reset = true;

        explicit Impl(const VkContext& context) : ctx(context), profiler(ctx.create_profiler(4)) {}

        void initialize() {
            auto layout = buffers_layout(6, 2);  // Flight material inputs
            layout.push_back({1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            layout.push_back({32, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            for (auto b : buffers_layout(7, 33)) layout.push_back(b);
            const auto make = [&](const char* file, const Layout& bindings, uint32_t bytes) {
                return ctx.create_compute_pipeline(VkContext::shader_path(file), bindings, bytes);
            };
            // Flight's shared push block is 112 bytes. Only its camera is used.
            gbuffer = make("hybrid_gbuffer.comp.spv", layout, 112);
            temporal = make("hybrid_svgf_temporal.comp.spv", buffers_layout(10), sizeof(Temporal));
            wavelet = make("hybrid_svgf_atrous.comp.spv", buffers_layout(5), sizeof(Atrous));
            taa = make("hybrid_taa.comp.spv", buffers_layout(4), sizeof(Taa));
            wave_sets[0] = wavelet.desc_set;
            VkDescriptorPoolSize size{storage, 10};
            VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pool.maxSets = 2;
            pool.poolSizeCount = 1;
            pool.pPoolSizes = &size;
            BOLT_VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool, nullptr, &wave_pool));
            VkDescriptorSetLayout layouts[]{wavelet.set_layout, wavelet.set_layout};
            VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            alloc.descriptorPool = wave_pool;
            alloc.descriptorSetCount = 2;
            alloc.pSetLayouts = layouts;
            BOLT_VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc, wave_sets.data() + 1));
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            BOLT_VK_CHECK(vkCreateSampler(ctx.device(), &sci, nullptr, &sampler));
            frame = ctx.create_buffer(sizeof(Frame), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }

        void release_images() {
            for (auto& h : history)
                for (auto* b : {&h.geom, &h.color, &h.moments, &h.rgba}) ctx.destroy_buffer(*b);
            for (auto* b : {&ping[0], &ping[1], &albedo, &motion, &signal, &footprint}) ctx.destroy_buffer(*b);
            width = height = 0;
            scene_key = VK_NULL_HANDLE;
        }

        ~Impl() {
            vkDestroyDescriptorPool(ctx.device(), wave_pool, nullptr);
            for (auto* p : {&gbuffer, &temporal, &wavelet, &taa}) ctx.destroy_compute_pipeline(*p);
            vkDestroySampler(ctx.device(), sampler, nullptr);
            ctx.destroy_buffer(frame);
            release_images();
        }

        void resize(uint32_t w, uint32_t h) {
            if (w == width && h == height) return;
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
            if (uint64_t(w) * h > props.limits.maxStorageBufferRange / 16u)
                throw std::invalid_argument("denoiser extent exceeds storage buffer limit");
            release_images();
            auto allocate = [&](unsigned bytes) {
                return ctx.create_buffer(VkDeviceSize(w) * h * bytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            };
            for (auto& slot : history)
                for (auto* b : {&slot.geom, &slot.color, &slot.moments, &slot.rgba}) *b = allocate(16);
            for (auto* b : {&ping[0], &ping[1], &albedo, &signal}) *b = allocate(16);
            motion = allocate(8);
            footprint = allocate(8);
            width = w;
            height = h;
        }

        void prepare(const HybridDenoiserInput& in, const HybridDenoiserOptions& o) {
            const auto& v = in.visibility;
            const auto& s = in.scene;
            const VkDeviceSize pixels = VkDeviceSize(v.width) * v.height;
            const auto fits = [pixels](const GpuBuffer& b, unsigned bytes) {
                return b.handle && b.size / bytes >= pixels;
            };
            if (!pixels || !v.vis_image.view || !v.depth_image.view || v.width != in.camera.width ||
                v.height != in.camera.height || !fits(in.radiance, in.packed_actor ? 16 : 12) ||
                (in.packed_actor && !in.motion) || (in.motion && !fits(*in.motion, in.packed_actor ? 4 : 8)) ||
                (in.direct && !fits(*in.direct, 12)))
                throw std::invalid_argument("invalid denoiser input or camera extent");
            if ((o.atrous_passes != 3 && o.atrous_passes != 4) || !(o.alpha_min > 0 && o.alpha_min <= 1) ||
                !(o.taa_alpha > 0 && o.taa_alpha <= 1) || !(o.sigma_n > 0 && o.sigma_l > 0 && o.taa_gamma > 0) ||
                !std::isfinite(o.sigma_n + o.sigma_l + o.taa_gamma))
                throw std::invalid_argument("invalid denoiser options");
            resize(v.width, v.height);
            const bool has_previous = in.previous_camera.width == width && in.previous_camera.height == height;
            reset = !has_previous || scene_key != s.tri_meta.handle || o.reset_history || camera_cut(in);
            scene_key = s.tri_meta.handle;
            // Invalidate history independently of motion extraction. Consumers
            // still need the supplied projection on a lighting edit or cut.
            Frame data{has_previous ? in.previous_camera : in.camera, in.jitter,
                       has_previous ? in.previous_jitter : in.jitter,
                       in.packed_actor ? 2u : uint32_t(in.motion != nullptr)};
            std::memcpy(frame.mapped, &data, sizeof(data));
            current ^= 1u;
            const auto& h = history[current];
            const auto& old = history[current ^ 1u];
            VkDescriptorImageInfo vis{VK_NULL_HANDLE, v.vis_image.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo depth{sampler, v.depth_image.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet writes[] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gbuffer.desc_set, 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vis, nullptr, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gbuffer.desc_set, 32, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth, nullptr, nullptr}};
            VkDevice d = ctx.device();
            vkUpdateDescriptorSets(d, 2, writes, 0, nullptr);
            bind_buffers(d, gbuffer.desc_set, 2,
                         {&s.info_buf, &s.tri_meta, &s.materials, &s.textures, &s.texels, &s.srgb_lut});
            bind_buffers(d, gbuffer.desc_set, 33, {&frame, &in.radiance, in.motion ? in.motion : &frame,
                                                 &albedo, &h.geom, &motion, &signal});
            bind_buffers(d, temporal.desc_set, 0,
                         {&h.geom, &old.geom, &signal, &motion, &old.color, &old.moments, &h.color, &h.moments,
                          &footprint, in.packed_actor ? in.motion : &frame});
            for (unsigned i = 0; i < wave_sets.size(); ++i)
                bind_buffers(d, wave_sets[i], 0, {&h.geom, &albedo, i ? &ping[(i-1) & 1] : &h.color,
                                                 &ping[i & 1], in.direct ? in.direct : &frame});
            bind_buffers(d, taa.desc_set, 0, {&ping[(o.atrous_passes - 1) & 1], &footprint, &old.rgba, &h.rgba});
        }

        void dispatch(VkCommandBuffer cmd, const HybridDenoiserInput& in, const HybridDenoiserOptions& o,
                      bool measure) {
            constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
            auto begin = [&](const char* name, VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) {
                return measure ? profiler.begin(cmd, name, stage) : 0u;
            };
            auto end = [&](uint32_t id) {
                if (measure) profiler.end(cmd, id);
            };
            auto launch = [&](const ComputePipeline& pipe, VkDescriptorSet set, const auto& params) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
                vkCmdDispatch(cmd, (width + 15) / 16, (height + 7) / 8, 1);
            };
            if (measure) profiler.reset(cmd);
            auto id = begin("gbuffer", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            // The actor publishes its packed outputs and both attachments to compute.
            if (!in.packed_actor) {
                barrier(cmd, compute | transfer, compute);
            }
            launch(gbuffer, gbuffer.desc_set, in.camera);
            barrier(cmd, compute, compute);
            end(id);

            id = begin("temporal");
            launch(temporal, temporal.desc_set,
                   Temporal{width,
                            height,
                            reset,
                            o.alpha_min,
                            {in.previous_jitter[0] - in.jitter[0], in.previous_jitter[1] - in.jitter[1]},
                            in.packed_actor});
            barrier(cmd, compute, compute);
            end(id);

            id = begin("atrous");
            for (unsigned i = 0; i < o.atrous_passes; ++i) {
                launch(wavelet, wave_sets[i == 3 ? 1 : i],
                       Atrous{width, height, 1u << i, i + 1 == o.atrous_passes, o.sigma_n, o.sigma_l,
                              in.direct != nullptr});
                barrier(cmd, compute, compute);
            }
            end(id);

            id = begin("taa");
            launch(taa, taa.desc_set, Taa{width, height, o.taa_alpha, o.taa_gamma});
            barrier(cmd, compute, compute | transfer);
            end(id);
        }
    };

    HybridDenoiserGpu::HybridDenoiserGpu(const VkContext& ctx) : impl_(std::make_unique<Impl>(ctx)) {
        impl_->initialize();
    }
    HybridDenoiserGpu::~HybridDenoiserGpu() = default;

    void HybridDenoiserGpu::record(VkCommandBuffer cmd, const HybridDenoiserInput& input,
                                   const HybridDenoiserOptions& options) {
        impl_->prepare(input, options);
        impl_->dispatch(cmd, input, options, false);
    }

    HybridDenoiserTimings HybridDenoiserGpu::run(const HybridDenoiserInput& input,
                                                const HybridDenoiserOptions& options) {
        impl_->prepare(input, options);
        impl_->ctx.immediate_submit([&](VkCommandBuffer cmd) { impl_->dispatch(cmd, input, options, true); });
        const auto t = impl_->profiler.resolve();
        return {t[0].milliseconds, t[1].milliseconds, t[2].milliseconds, t[3].milliseconds};
    }

    HybridDenoiserBuffers HybridDenoiserGpu::buffers() const {
        const auto& h = impl_->history[impl_->current];
        return {h.rgba, impl_->albedo, h.geom, impl_->motion, impl_->signal, h.color, h.moments};
    }
}  // namespace bolt::vk
