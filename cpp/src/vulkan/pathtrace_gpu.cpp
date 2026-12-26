#include "bolt/vulkan/pathtrace_gpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bolt::vk {

    namespace {

        constexpr uint32_t PT_FLAG_JITTER = 1u;
        constexpr uint32_t PT_FLAG_NEE = 2u;
        constexpr double kPi = 3.14159265358979323846;

        struct alignas(16) PtPushConstants {
            GpuCamera cam;
            uint32_t sample_offset;
            uint32_t batch_spp;
            uint32_t max_bounces;
            uint32_t roulette_from;
            uint32_t flags;
            uint32_t sharp_cut;
            uint32_t stream_lo;
            uint32_t stream_hi;
        };
        static_assert(sizeof(PtPushConstants) == 112, "PtPushConstants must match pathtrace.comp (112 B)");

        void cmd_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                             VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        // Per-sample upper bounds on counters to guarantee 32-bit GPU counters never overflow.
        void counter_bounds(const GpuScene& scene, uint32_t width, uint32_t height, uint32_t batch_spp,
                            const PathTraceOptions& options, uint64_t& max_closest_per_batch,
                            uint64_t& max_shadow_per_batch) {
            const uint64_t pixels = static_cast<uint64_t>(width) * height;
            const uint64_t bspp = std::max<uint32_t>(1u, batch_spp);
            const uint64_t max_iters = static_cast<uint64_t>(options.max_bounces) + options.max_sharp_bounces + 2u;
            const uint64_t shadow_per_bounce = static_cast<uint64_t>(scene.info.point_lamp_count) +
                                               scene.info.spot_lamp_count + scene.info.directional_lamp_count + 4u;
            const uint64_t shadow_per_sample = std::max<uint64_t>(1u, options.max_bounces) * shadow_per_bounce;

            max_closest_per_batch = pixels * bspp * std::max<uint64_t>(1u, max_iters);
            max_shadow_per_batch = pixels * bspp * shadow_per_sample;
        }

        // Largest single-dispatch batch_spp such that every uint32 counter stays below 1e9 even
        // if every pixel traces the worst-case number of rays.
        uint32_t safe_batch_spp_cap(const GpuScene& scene, uint32_t width, uint32_t height,
                                    const PathTraceOptions& options) {
            uint64_t closest = 0, shadow = 0;
            counter_bounds(scene, width, height, 1u, options, closest, shadow);
            const uint64_t per_sample_max = std::max<uint64_t>(1u, std::max(closest, shadow));
            const uint64_t cap = 1000000000ULL / per_sample_max;
            return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(cap, 1ULL), 0x40000000ULL));
        }

        uint32_t max_batches_for_group(const GpuScene& scene, uint32_t width, uint32_t height, uint32_t batch_spp,
                                       const PathTraceOptions& options) {
            uint64_t closest = 0, shadow = 0;
            counter_bounds(scene, width, height, batch_spp, options, closest, shadow);
            const uint64_t per_batch_max = std::max<uint64_t>(1u, std::max(closest, shadow));
            const uint64_t g = 2000000000ULL / per_batch_max;
            return static_cast<uint32_t>(std::clamp<uint64_t>(g, 1ULL, static_cast<uint64_t>(PT_MAX_GROUP_BATCHES)));
        }

        PtPushConstants make_push_constants(const GpuCamera& camera, uint32_t sample_offset, uint32_t batch_spp,
                                            const PathTraceOptions& options) {
            PtPushConstants pc{};
            pc.cam = camera;
            pc.cam.width = camera.width;
            pc.cam.height = camera.height;
            pc.sample_offset = sample_offset;
            pc.batch_spp = batch_spp;
            pc.max_bounces = options.max_bounces;
            pc.roulette_from = options.roulette_from;
            pc.flags = (options.jitter ? PT_FLAG_JITTER : 0u) | (options.enable_nee ? PT_FLAG_NEE : 0u);
            pc.sharp_cut = options.max_sharp_bounces;
            pc.stream_lo = static_cast<uint32_t>(options.stream & 0xFFFFFFFFull);
            pc.stream_hi = static_cast<uint32_t>((options.stream >> 32) & 0xFFFFFFFFull);
            return pc;
        }

        std::vector<float> build_power_cdf(const VkContext& ctx, const GpuScene& scene, bool refresh = false) {
            const uint32_t na = scene.info.area_light_count;
            if (na == 0) {
                return std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f};
            }
            std::vector<GpuAreaLight> lights(na);
            ctx.download_buffer(scene.area_lights, lights.data(), static_cast<VkDeviceSize>(na * sizeof(GpuAreaLight)));

            // Preserve the reference renderer's precomputed distribution on initial upload.
            // Interactive relighting changes the emission without rebuilding the area table.
            const uint32_t nm = refresh ? scene.info.material_count : 0u;
            std::vector<GpuMaterial> mats(nm);
            if (nm > 0) {
                ctx.download_buffer(scene.materials, mats.data(), static_cast<VkDeviceSize>(nm * sizeof(GpuMaterial)));
            }

            std::vector<double> weights(na, 0.0);
            double total = 0.0;
            for (uint32_t i = 0; i < na; ++i) {
                double p = static_cast<double>(lights[i].power);
                if (lights[i].material >= 0 && static_cast<uint32_t>(lights[i].material) < nm) {
                    const auto& em = mats[static_cast<uint32_t>(lights[i].material)].emitted;
                    const double live_e = static_cast<double>(em[0]) + static_cast<double>(em[1]) +
                                          static_cast<double>(em[2]);
                    p = static_cast<double>(lights[i].area) * live_e;
                }
                weights[i] = p > 0.0 && std::isfinite(p) ? p : 0.0;
                total += weights[i];
            }
            if (!(total > 0.0)) {
                total = 0.0;
                for (uint32_t i = 0; i < na; ++i) {
                    weights[i] = static_cast<double>(lights[i].area);
                    total += weights[i];
                }
            }
            std::vector<float> cdf(na, 0.0f);
            if (total > 0.0) {
                double cum = 0.0;
                for (uint32_t i = 0; i < na; ++i) {
                    cum += weights[i];
                    cdf[i] = static_cast<float>(cum / total);
                }
            } else {
                for (uint32_t i = 0; i < na; ++i) {
                    cdf[i] = static_cast<float>(i + 1u) / static_cast<float>(na);
                }
            }
            cdf[na - 1] = 1.0f;
            return cdf;
        }

        std::vector<float> build_sky_cdf(const VkContext& ctx, const GpuScene& scene) {
            const uint32_t sw = scene.info.sky_width, sh = scene.info.sky_height;
            if (sw == 0 || sh == 0) {
                return std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f};
            }
            const size_t np = static_cast<size_t>(sw) * sh;
            std::vector<float> sky(3u * np, 0.0f);
            ctx.download_buffer(scene.sky_rgb, sky.data(), static_cast<VkDeviceSize>(sky.size() * sizeof(float)));

            std::vector<float> cdf(np, 0.0f);
            double total = 0.0;
            for (uint32_t j = 0; j < sh; ++j) {
                const double omega = (2.0 * kPi / static_cast<double>(sw)) *
                                     (std::cos(kPi * static_cast<double>(j) / static_cast<double>(sh)) -
                                      std::cos(kPi * static_cast<double>(j + 1u) / static_cast<double>(sh)));
                for (uint32_t i = 0; i < sw; ++i) {
                    const size_t p = static_cast<size_t>(j) * sw + i;
                    const double s3 = static_cast<double>(sky[3u * p]) + static_cast<double>(sky[3u * p + 1u]) +
                                      static_cast<double>(sky[3u * p + 2u]);
                    total += s3 * omega;
                    cdf[p] = static_cast<float>(total);
                }
            }
            return cdf;
        }

    }  // namespace

    PathtraceGpu::PathtraceGpu(const VkContext& ctx, const GpuScene& scene) : ctx_(&ctx), scene_(&scene) {
        std::vector<float> power_cdf = build_power_cdf(ctx, *scene_);
        area_power_cdf_buf_ = ctx.create_device_buffer_from_data(
            power_cdf.data(), static_cast<VkDeviceSize>(power_cdf.size() * sizeof(float)),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        std::vector<float> sky_cdf = build_sky_cdf(ctx, *scene_);
        sky_cdf_buf_ = ctx.create_device_buffer_from_data(
            sky_cdf.data(), static_cast<VkDeviceSize>(sky_cdf.size() * sizeof(float)),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        const std::array<uint32_t, 4> zero_stats = {0u, 0u, 0u, 0u};
        stats_buf_ = ctx.create_device_buffer_from_data(zero_stats.data(), sizeof(zero_stats),
                                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        stats_staging_ = ctx.create_buffer(PT_MAX_GROUP_BATCHES * 4u * sizeof(uint32_t),
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.reserve(18);
        for (uint32_t b = 0; b < 18; ++b) {
            VkDescriptorSetLayoutBinding bind{};
            bind.binding = b;
            bind.descriptorType = (b == 0) ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bind.descriptorCount = 1;
            bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings.push_back(bind);
        }

        const auto t0 = std::chrono::steady_clock::now();
        pipe_ = ctx.create_compute_pipeline(VkContext::shader_path("pathtrace_opt.spv"), bindings,
                                            sizeof(PtPushConstants));
        const auto t1 = std::chrono::steady_clock::now();
        pipeline_compile_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

        profiler_ = ctx.create_profiler(PT_MAX_GROUP_BATCHES);

        VkWriteDescriptorSetAccelerationStructureKHR as_info{};
        as_info.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
        as_info.accelerationStructureCount = 1;
        as_info.pAccelerationStructures = &scene.scene_tlas.handle;

        // Bindings 16 and 17 are accum and stats respectively: write 1..15 and 17 here, 16 on demand.
        const std::array<const GpuBuffer*, 16> bufs = {
            nullptr,              // 0: acceleration structure (written via pNext above)
            &scene.info_buf,      // 1
            &scene.tri_meta,      // 2
            &scene.materials,     // 3
            &scene.textures,      // 4
            &scene.texels,        // 5
            &scene.srgb_lut,      // 6
            &scene.rough_tables,  // 7
            &scene.area_lights,   // 8
            &scene.point_lamps,   // 9
            &scene.spot_lamps,    // 10
            &scene.directional_lamps,  // 11
            &scene.sky_rgb,       // 12
            &scene.cell_tri_offset,    // 13
            &area_power_cdf_buf_,      // 14
            &sky_cdf_buf_,             // 15
        };
        std::array<VkDescriptorBufferInfo, 18> buf_infos{};
        std::array<VkWriteDescriptorSet, 17> writes{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].pNext = &as_info;
        writes[0].dstSet = pipe_.desc_set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

        for (uint32_t b = 1; b <= 15; ++b) {
            buf_infos[b].buffer = bufs[b]->handle;
            buf_infos[b].offset = 0;
            buf_infos[b].range = VK_WHOLE_SIZE;
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = pipe_.desc_set;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo = &buf_infos[b];
        }
        // writes[16] writes binding 17 (stats_buf).
        buf_infos[17].buffer = stats_buf_.handle;
        buf_infos[17].offset = 0;
        buf_infos[17].range = VK_WHOLE_SIZE;
        writes[16].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[16].dstSet = pipe_.desc_set;
        writes[16].dstBinding = 17u;
        writes[16].descriptorCount = 1;
        writes[16].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[16].pBufferInfo = &buf_infos[17];

        vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        // Ensure all uploaded scene SSBOs and our CDF buffers are visible to compute shaders.
        ctx.immediate_submit([](VkCommandBuffer cmd) {
            cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        });
    }

    PathtraceGpu::~PathtraceGpu() {
        if (ctx_ != nullptr) {
            ctx_->destroy_compute_pipeline(pipe_);
            ctx_->destroy_buffer(accum_buf_);
            ctx_->destroy_buffer(stats_buf_);
            ctx_->destroy_buffer(stats_staging_);
            ctx_->destroy_buffer(area_power_cdf_buf_);
            ctx_->destroy_buffer(sky_cdf_buf_);
        }
    }

    double PathtraceGpu::pipeline_compile_ms() const {
        return pipeline_compile_ms_;
    }

    void PathtraceGpu::ensure_accum_capacity(uint32_t pixel_count) {
        if (pixel_count <= accum_pixels_ && accum_buf_.handle != VK_NULL_HANDLE) {
            return;
        }
        ctx_->destroy_buffer(accum_buf_);
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(pixel_count) * 3u * sizeof(float);
        accum_buf_ = ctx_->create_buffer(bytes,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        accum_pixels_ = pixel_count;
        update_accum_descriptor();
    }

    void PathtraceGpu::update_accum_descriptor() {
        if (accum_buf_.handle == VK_NULL_HANDLE) return;
        VkDescriptorBufferInfo bi{};
        bi.buffer = accum_buf_.handle;
        bi.offset = 0;
        bi.range = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = pipe_.desc_set;
        w.dstBinding = 16u;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(ctx_->device(), 1, &w, 0, nullptr);
    }

    void PathtraceGpu::clear_accum() {
        // Offline rendering shares the SSBO, so it also invalidates the progressive stream.
        progressive_spp_ = 0;
        prog_width_ = prog_height_ = 0;
        if (accum_buf_.handle == VK_NULL_HANDLE) return;
        ctx_->immediate_submit([&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, accum_buf_.handle, 0, VK_WHOLE_SIZE, 0);
            cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        });
    }

    PathtraceGpu::BatchGroupResult PathtraceGpu::submit_group(
        const GpuCamera& camera, const PathTraceOptions& options,
        const std::vector<std::pair<uint32_t, uint32_t>>& group) {
        if (group.empty() || group.size() > PT_MAX_GROUP_BATCHES) {
            throw std::invalid_argument("PathtraceGpu::submit_group: invalid group size");
        }
        ctx_->immediate_submit([&](VkCommandBuffer cmd) {
            profiler_.reset(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &pipe_.desc_set, 0,
                                    nullptr);

            for (size_t bi = 0; bi < group.size(); ++bi) {
                // Reset per-batch GPU counters and synchronise accum/stats with previous batch.
                if (bi > 0) {
                    cmd_mem_barrier(cmd,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                        VK_ACCESS_TRANSFER_READ_BIT,
                                    VK_ACCESS_TRANSFER_WRITE_BIT);
                }
                vkCmdFillBuffer(cmd, stats_buf_.handle, 0, 4u * sizeof(uint32_t), 0);
                cmd_mem_barrier(cmd,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                const uint32_t scope =
                    profiler_.begin(cmd, "pt_batch", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                PtPushConstants pc = make_push_constants(camera, group[bi].first, group[bi].second, options);
                vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (camera.width + 7u) / 8u, (camera.height + 7u) / 8u, 1u);
                profiler_.end(cmd, scope, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

                cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferCopy copy{0, static_cast<VkDeviceSize>(bi * 4u * sizeof(uint32_t)), 4u * sizeof(uint32_t)};
                vkCmdCopyBuffer(cmd, stats_buf_.handle, stats_staging_.handle, 1, &copy);
            }

            cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        });

        const std::vector<TimestampScope> scopes = profiler_.resolve();
        BatchGroupResult out;
        out.batch_ms.reserve(group.size());
        out.batch_counters.resize(group.size());
        for (size_t bi = 0; bi < group.size(); ++bi) {
            out.batch_ms.push_back(bi < scopes.size() ? scopes[bi].milliseconds : 0.0);
            std::memcpy(out.batch_counters[bi].data(),
                        static_cast<const char*>(stats_staging_.mapped) + bi * 4u * sizeof(uint32_t),
                        4u * sizeof(uint32_t));
        }
        return out;
    }

    PathTraceResult PathtraceGpu::finish_result(uint32_t width, uint32_t height, uint64_t spp_completed,
                                                double total_gpu_ms, const PathTraceStats& accum_stats) const {
        PathTraceResult res{};
        res.width = width;
        res.height = height;
        res.spp_completed = spp_completed;
        res.stats = accum_stats;
        res.stats.width = width;
        res.stats.height = height;
        res.stats.spp_completed = spp_completed;
        res.stats.total_gpu_ms = total_gpu_ms;
        res.stats.ms_per_spp = spp_completed > 0 ? total_gpu_ms / static_cast<double>(spp_completed) : 0.0;
        res.stats.total_rays = res.stats.primary_rays + res.stats.bounce_rays;
        res.stats.total_segments = res.stats.total_rays + res.stats.shadow_rays;
        const double npix = static_cast<double>(width) * static_cast<double>(height);
        res.stats.segments_per_pixel = npix > 0.0 ? static_cast<double>(res.stats.total_segments) / npix : 0.0;
        res.stats.segments_per_pixel_per_spp =
            (npix > 0.0 && spp_completed > 0)
                ? static_cast<double>(res.stats.total_segments) / (npix * static_cast<double>(spp_completed))
                : 0.0;
        res.stats.msegs_per_s =
            total_gpu_ms > 0.0 ? static_cast<double>(res.stats.total_segments) / (total_gpu_ms * 1e3) : 0.0;
        res.stats.pipeline_compile_ms = pipeline_compile_ms_;

        std::vector<float> sum(static_cast<size_t>(width) * height * 3u, 0.0f);
        ctx_->download_buffer(accum_buf_, sum.data(), static_cast<VkDeviceSize>(sum.size() * sizeof(float)));
        res.rgb.resize(sum.size());
        if (spp_completed > 0) {
            const float inv_spp = 1.0f / static_cast<float>(spp_completed);
            for (size_t i = 0; i < sum.size(); ++i) {
                res.rgb[i] = sum[i] * inv_spp;
            }
        }
        return res;
    }

    PathTraceResult PathtraceGpu::render_spp(const GpuCamera& camera, uint32_t spp, uint32_t batch_spp,
                                             const PathTraceOptions& options) {
        const uint32_t w = camera.width, h = camera.height;
        if (w == 0 || h == 0) throw std::invalid_argument("PathtraceGpu::render_spp: zero resolution");
        batch_spp = std::max<uint32_t>(1u, batch_spp);
        batch_spp = std::min(batch_spp, safe_batch_spp_cap(*scene_, w, h, options));
        ensure_accum_capacity(static_cast<uint32_t>(static_cast<uint64_t>(w) * h));

        PathTraceStats st{};
        if (spp == 0) {
            return finish_result(w, h, 0, 0.0, st);
        }

        // Clear accumulation and warm up pipeline + GPU clocks (not counted in spp or timings).
        clear_accum();
        {
            const uint32_t warm_bspp = std::min<uint32_t>(batch_spp, 4u);
            (void)submit_group(camera, options, {{0u, warm_bspp}});
        }
        clear_accum();

        uint64_t spp_done = 0;
        double total_ms = 0.0;
        const uint32_t max_group = max_batches_for_group(*scene_, w, h, batch_spp, options);

        while (spp_done < spp) {
            std::vector<std::pair<uint32_t, uint32_t>> group;
            uint64_t next_s = spp_done;
            while (next_s < spp && group.size() < max_group) {
                const uint32_t bspp = static_cast<uint32_t>(
                    std::min<uint64_t>(batch_spp, static_cast<uint64_t>(spp) - next_s));
                group.emplace_back(static_cast<uint32_t>(next_s), bspp);
                next_s += bspp;
            }
            BatchGroupResult gr = submit_group(camera, options, group);
            for (size_t i = 0; i < group.size(); ++i) {
                total_ms += gr.batch_ms[i];
                spp_done += group[i].second;
                st.primary_rays += gr.batch_counters[i][0];
                st.bounce_rays += gr.batch_counters[i][1];
                st.shadow_rays += gr.batch_counters[i][2];
                st.shader_nan_samples += gr.batch_counters[i][3];
            }
        }
        return finish_result(w, h, spp_done, total_ms, st);
    }

    PathTraceResult PathtraceGpu::render_time_budget(const GpuCamera& camera, double time_budget_ms,
                                                     uint32_t batch_spp, uint32_t max_spp,
                                                     const PathTraceOptions& options) {
        const uint32_t w = camera.width, h = camera.height;
        if (w == 0 || h == 0) {
            throw std::invalid_argument("PathtraceGpu::render_time_budget: zero resolution");
        }
        if (!(time_budget_ms > 0.0)) {
            throw std::invalid_argument("PathtraceGpu::render_time_budget: time_budget_ms must be > 0");
        }
        batch_spp = std::max<uint32_t>(1u, batch_spp);
        batch_spp = std::min(batch_spp, safe_batch_spp_cap(*scene_, w, h, options));
        ensure_accum_capacity(static_cast<uint32_t>(static_cast<uint64_t>(w) * h));

        clear_accum();
        // Warmup batch (untimed, excluded from image and statistics).
        double est_batch_ms = 0.0;
        {
            BatchGroupResult warm = submit_group(camera, options, {{0u, batch_spp}});
            est_batch_ms = warm.batch_ms.empty() ? 1.0 : warm.batch_ms[0];
        }
        clear_accum();

        PathTraceStats st{};
        uint64_t spp_done = 0;
        double total_ms = 0.0;
        const uint32_t max_group = max_batches_for_group(*scene_, w, h, batch_spp, options);
        const auto wall_start = std::chrono::steady_clock::now();

        while (total_ms < time_budget_ms) {
            // Guard against non-advancing GPU timestamps on platforms with coarse counters.
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - wall_start).count();
            if (wall_ms > time_budget_ms * 20.0 + 1000.0) break;
            if (max_spp > 0 && spp_done >= max_spp) break;

            uint32_t chunk = 1u;
            if (est_batch_ms > 1e-6) {
                const double remaining = time_budget_ms - total_ms;
                const double want = std::floor(remaining / est_batch_ms);
                // Keep GPU saturated mid-run, finish with fine single-batch granularity near budget end.
                if (want >= 4.0) {
                    chunk = static_cast<uint32_t>(
                        std::min<double>(std::min<double>(want, 32.0), static_cast<double>(max_group)));
                }
            }
            if (chunk > max_group) chunk = max_group;

            std::vector<std::pair<uint32_t, uint32_t>> group;
            uint64_t next_s = spp_done;
            for (uint32_t b = 0; b < chunk; ++b) {
                if (max_spp > 0 && next_s >= max_spp) break;
                uint32_t bspp = batch_spp;
                if (max_spp > 0) {
                    bspp = static_cast<uint32_t>(
                        std::min<uint64_t>(bspp, static_cast<uint64_t>(max_spp) - next_s));
                }
                group.emplace_back(static_cast<uint32_t>(next_s), bspp);
                next_s += bspp;
            }
            if (group.empty()) break;

            BatchGroupResult gr = submit_group(camera, options, group);
            double group_ms = 0.0;
            uint64_t group_samples = 0;
            for (size_t i = 0; i < group.size(); ++i) {
                total_ms += gr.batch_ms[i];
                group_ms += gr.batch_ms[i];
                spp_done += group[i].second;
                group_samples += group[i].second;
                st.primary_rays += gr.batch_counters[i][0];
                st.bounce_rays += gr.batch_counters[i][1];
                st.shadow_rays += gr.batch_counters[i][2];
                st.shader_nan_samples += gr.batch_counters[i][3];
            }
            if (group_samples > 0 && group_ms > 0.0) {
                const double ms_per_sample = group_ms / static_cast<double>(group_samples);
                est_batch_ms = ms_per_sample * static_cast<double>(batch_spp);
            }
        }
        return finish_result(w, h, spp_done, total_ms, st);
    }

    void PathtraceGpu::ensure_resolution(uint32_t width, uint32_t height) {
        const uint64_t pixels = uint64_t(width) * height;
        if (!pixels || pixels > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("PathtraceGpu: invalid progressive image size");
        if (width == prog_width_ && height == prog_height_)
            return;
        ensure_accum_capacity(static_cast<uint32_t>(pixels));
        clear_accum();
        prog_width_ = width;
        prog_height_ = height;
    }

    void PathtraceGpu::refresh_light_cdfs() {
        progressive_spp_ = 0;
        prog_width_ = prog_height_ = 0;
        std::vector<float> power_cdf = build_power_cdf(*ctx_, *scene_, true);
        ctx_->upload_buffer(area_power_cdf_buf_, power_cdf.data(),
                            static_cast<VkDeviceSize>(power_cdf.size() * sizeof(float)));
        std::vector<float> sky_cdf = build_sky_cdf(*ctx_, *scene_);
        ctx_->upload_buffer(sky_cdf_buf_, sky_cdf.data(),
                            static_cast<VkDeviceSize>(sky_cdf.size() * sizeof(float)));
        ctx_->immediate_submit([](VkCommandBuffer cmd) {
            cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        });
    }

    ProgressiveTraceStep PathtraceGpu::step_progressive(const GpuCamera& camera, uint32_t batch_spp,
                                                        bool reset_accum, const PathTraceOptions& options) {
        const uint32_t w = camera.width, h = camera.height;
        batch_spp = std::clamp(batch_spp, 1u, safe_batch_spp_cap(*scene_, w, h, options));
        if (reset_accum || progressive_spp_ + batch_spp > std::numeric_limits<uint32_t>::max())
            prog_width_ = 0;
        ensure_resolution(w, h);
        BatchGroupResult gr = submit_group(camera, options, {{static_cast<uint32_t>(progressive_spp_), batch_spp}});
        progressive_spp_ += batch_spp;

        ProgressiveTraceStep step{};
        step.spp_completed = progressive_spp_;
        step.batch_gpu_ms = gr.batch_ms.empty() ? 0.0 : gr.batch_ms[0];
        if (!gr.batch_counters.empty()) {
            step.primary_rays = gr.batch_counters[0][0];
            step.bounce_rays = gr.batch_counters[0][1];
            step.shadow_rays = gr.batch_counters[0][2];
            step.shader_nan_samples = gr.batch_counters[0][3];
        }
        return step;
    }

}  // namespace bolt::vk
