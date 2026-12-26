// Matched-camera Flight comparison, temporal probes and path-traced reference.
#include <algorithm>
#include <bit>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#include "bolt/io/npy.hpp"
#include "bolt/vulkan/hybrid_denoiser.hpp"
#include "bolt/vulkan/pathtrace_gpu.hpp"
#include "bolt/vulkan/snapshot_gpu.hpp"

#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    namespace fs = std::filesystem;
    using Image = std::vector<float>;

    struct Options {
        fs::path snapshot, ref, out;
        std::string scene;
        int device = -1, n = 8, K = 4, frames = 30, stationary = 16, warmup = 8, spp = 512;
        int width = 1920, height = 1080, passes = 3;
        bool validation = false, jitter = true;
    };

    Options parse(int argc, char** argv) {
        Options o;
        std::vector<std::string> pos;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() -> std::string {
                if (++i == argc || !argv[i][0]) throw std::invalid_argument("missing value for " + a);
                return argv[i];
            };
            auto number = [&](int min, int max) {
                const auto s = value();
                int v = 0;
                auto end = s.data() + s.size();
                auto r = std::from_chars(s.data(), end, v);
                if (r.ec != std::errc{} || r.ptr != end || v < min || v > max)
                    throw std::invalid_argument("invalid value for " + a);
                return v;
            };
            if (a == "--snapshot") o.snapshot = value();
            else if (a == "--ref-npy") o.ref = value();
            else if (a == "--out") o.out = value();
            else if (a == "--device") o.device = number(0, INT_MAX);
            else if (a == "--n") o.n = number(1, 1000);
            else if (a == "--K") o.K = number(1, 1000);
            else if (a == "--frames") o.frames = number(1, 10000);
            else if (a == "--static-frames") o.stationary = number(1, 10000);
            else if (a == "--warmup") o.warmup = number(0, 10000);
            else if (a == "--passes") o.passes = number(3, 4);
            else if (a == "--spp") o.spp = number(0, 65536);
            else if (a == "--width") o.width = number(1, 16384);
            else if (a == "--height") o.height = number(1, 16384);
            else if (a == "--validation") o.validation = true;
            else if (a == "--no-jitter") o.jitter = false;
            else if (a.starts_with("-")) throw std::invalid_argument("unknown option " + a);
            else pos.push_back(a);
        }
        if (o.snapshot.empty() && pos.size() == 1) o.scene = pos.front();
        else if (o.snapshot.empty() || !pos.empty()) throw std::invalid_argument("supply SCENE or --snapshot PATH");
        return o;
    }

    void enable_sync() {
        const char* previous = std::getenv("VK_LAYER_ENABLES");
        std::string features = previous ? previous : "";
        const std::string sync = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT";
        if (features.find(sync) == std::string::npos) features += (features.empty() ? "" : ",") + sync;
        if (setenv("VK_LAYER_ENABLES", features.c_str(), 1) || setenv("VK_LAYER_VALIDATE_SYNC", "1", 1))
            throw std::runtime_error("cannot request synchronization validation");
        std::printf("requested VK_LAYER_KHRONOS_validation %s\n", features.c_str());
    }

    void load(Options& o, SnapshotGpu& gpu, FrameSnapshot& s) {
        if (!o.snapshot.empty()) {
            s = load_snapshot(o.snapshot);
            upload_snapshot(gpu, s, SnapshotStage::Read, s.fp16);
            o.scene = s.name;
            return;
        }
        const auto keys = setup::make_read_keys({{"reader", "flight"}, {"read", "lookup"}, {"g", "2"},
                                                {"n", std::to_string(o.n)}, {"K", std::to_string(o.K)}});
        setup::ReadFrame f;
        setup::build_read_frame(f, o.scene, o.width, o.height, keys, false, true);
        const auto& a = f.frame->scene();
        gpu.scene = upload_scene(gpu.ctx, *f.scene, &a, &f.carrier());
        gpu.field = upload_flight_field(gpu.ctx, *f.scene, f.carrier(), a, f.frame->solution(), f.complement.get(),
                                        gpu.scene);
        s.camera = make_gpu_camera(f.scene->camera, gpu.scene.info.scene_radius);
        s.n = o.n;
        s.K = o.K;
        s.stream = f.stream;
        s.shadow_lamps = f.scene->spots;
        for (const auto& t : gpu.scene.host_tri_meta)
            if (f.scene->materials.at(t.material).opacity.mode == AlphaMode::OPAQUE)
                s.opaque_triangles.push_back(uint32_t(&t - gpu.scene.host_tri_meta.data()));
    }

    Image download(const VkContext& ctx, const GpuBuffer& b, size_t count) {
        Image data(count);
        ctx.download_buffer(b, data.data(), sizeof(float) * count);
        for (float x : data)
            if (!std::isfinite(x)) throw std::runtime_error("non-finite GPU output");
        return data;
    }

    Image resolve_rgb(const VkContext& ctx, const GpuBuffer& rgba, size_t pixels) {
        auto data = download(ctx, rgba, 4 * pixels);
        for (size_t p = 0; p < pixels; ++p)
            for (int k = 0; k < 3; ++k) data[3*p+k] = data[4*p+k];
        data.resize(3 * pixels);
        return data;
    }

    // FlightReaderGpu owns a private RGB buffer. Bind the production modules
    // to a checker-owned SSBO and verify both sampling rates against read().
    struct Flight {
        const SnapshotGpu& gpu;
        const VkContext& ctx;
        RasterizerGpu raster;
        TimestampProfiler timer;
        GpuVisibilityBuffer vis{};
        GpuCellLightMask mask{};
        GpuSpotShadowMaps spots{};
        GpuBuffer rgb{}, queue{}, stats{}, indirect{};
        ComputePipeline diffuse{}, prepare{}, alpha{}, metal{}, sharp{};
        struct Push {
            GpuCamera camera;
            uint32_t g, reps, bounces, flags, lo, hi, spots, masks;
        };
        static_assert(sizeof(Push) == 112);

        explicit Flight(const SnapshotGpu& data)
            : gpu(data), ctx(data.ctx), raster(ctx), timer(ctx.create_profiler(1)) {}

        ~Flight() {
            for (auto* p : {&diffuse, &prepare, &alpha, &metal, &sharp}) ctx.destroy_compute_pipeline(*p);
            for (auto* b : {&rgb, &queue, &stats, &indirect}) ctx.destroy_buffer(*b);
            raster.destroy_cell_light_mask(mask);
            raster.destroy_spot_shadow_maps(spots);
            raster.destroy_visibility_buffer(vis);
        }

        void initialize(const FrameSnapshot& s) {
            auto& scene = gpu.scene;
            const auto& field = gpu.field;
            const auto& caustics = gpu.caustics;
            vis = raster.create_visibility_buffer(s.camera.width, s.camera.height);
            if (scene.info.area_light_count) mask = raster.build_cell_light_masks(scene, s.bounds);
            Scene lamps;
            lamps.spots = s.shadow_lamps;
            uint32_t count = scene.info.spot_lamp_count;
            // Clear a single dummy layer when the scene has no spots.
            spots = raster.create_spot_shadow_maps(std::max(1u, count), count ? 512 : 1);
            raster.render_spot_shadow_maps(lamps, scene, spots, &s.opaque_triangles);
            auto allocate = [&](VkDeviceSize bytes, VkBufferUsageFlags more = 0) {
                return ctx.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | more,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            };
            VkDeviceSize size = VkDeviceSize(vis.width) * vis.height * 12;
            rgb = allocate(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            queue = allocate(size);
            stats = allocate(32, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            indirect = allocate(48, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (uint32_t i = 0; i < 32; ++i) {
                auto type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                if (i == 0) type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                if (i == 1) type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                if (i == 26 || i == 27) type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                bindings.push_back({i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            const uint32_t mode = caustics.empty() ? 0u : (caustics.per_hit ? 2u : 1u);
            const VkSpecializationMapEntry entry{0, 0, sizeof(mode)};
            const VkSpecializationInfo spec{1, &entry, sizeof(mode), &mode};
            const auto make = [&](const char* file, bool specialize = true) {
                return ctx.create_compute_pipeline(VkContext::shader_path(file), bindings, sizeof(Push),
                                                   specialize ? &spec : nullptr);
            };
            diffuse = make("flight_diffuse.comp.spv");
            prepare = make("flight_prepare_indirect.comp.spv", false);
            alpha = make("flight_wf_alpha.comp.spv");
            metal = make("flight_wf_metal.comp.spv");
            sharp = make("flight_wf_sharp.comp.spv");

            // All modules use identical layouts, so a single set stays bound.
            const GpuBuffer* buffers[] = {
                nullptr, nullptr, &scene.info_buf, &scene.tri_meta, &scene.materials, &scene.textures, &scene.texels,
                &scene.srgb_lut, &scene.rough_tables, &scene.area_lights, &scene.point_lamps, &scene.spot_lamps,
                &scene.directional_lamps, &scene.sky_rgb, &scene.cell_tri_offset, &field.cell_ranges, &field.patches,
                &field.tri_field_irradiance, &rgb, &stats, &field.grid_descs, &field.grid_voxel_ptr,
                &field.grid_patch_idx, &queue, &indirect, &spots.desc_buffer, nullptr, nullptr, &mask.mask_buffer,
                &caustics.triangles, &caustics.samples, &caustics.places};
            static_assert(std::size(buffers) == 32);
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &scene.scene_tlas.handle;
            VkDescriptorImageInfo images[] = {
                {VK_NULL_HANDLE, vis.vis_image.view, VK_IMAGE_LAYOUT_GENERAL},
                {spots.sampler, spots.depth_all.view, VK_IMAGE_LAYOUT_GENERAL},
                {spots.sampler, spots.depth_opaque.view, VK_IMAGE_LAYOUT_GENERAL}};
            VkDescriptorBufferInfo infos[32]{};
            VkWriteDescriptorSet writes[32]{};
            for (uint32_t i = 0; i < 32; ++i) {
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = diffuse.desc_set;
                w.dstBinding = i;
                w.descriptorType = bindings[i].descriptorType;
                w.descriptorCount = 1;
                if (i == 0) w.pNext = &as;
                else if (!buffers[i]) w.pImageInfo = &images[i == 1 ? 0 : i-25];
                else {
                    infos[i] = {buffers[i]->handle ? buffers[i]->handle : scene.info_buf.handle, 0, VK_WHOLE_SIZE};
                    w.pBufferInfo = &infos[i];
                }
            }
            vkUpdateDescriptorSets(ctx.device(), 32, writes, 0, nullptr);
        }

        double read(const GpuCamera& camera, uint32_t g, uint64_t stream) {
            const uint32_t nspots = gpu.scene.info.spot_lamp_count;
            uint32_t flags = 1u | (4u << 8) | (nspots ? 4u : 0u) | (mask.cell_count ? 8u : 0u) |
                             (gpu.caustics.place_draws << 16);
            Push pc{camera, g, 1u, 16u, flags, uint32_t(stream), uint32_t(stream >> 32), nspots, mask.cell_count};
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                timer.reset(cmd);
                auto id = timer.begin(cmd, "flight");
                auto sync = [&] {
                    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         0, 1, &b, 0, nullptr, 0, nullptr);
                };
                auto bind = [&](const ComputePipeline& p, const auto& push) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
                    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                };
                auto compact = [&](uint32_t mode) {
                    bind(prepare, mode);
                    vkCmdDispatch(cmd, 1, 1, 1);
                    sync();
                };
                auto wave = [&](const ComputePipeline& p, unsigned slice) {
                    bind(p, pc);
                    vkCmdDispatchIndirect(cmd, indirect.handle, slice * sizeof(VkDispatchIndirectCommand));
                    sync();
                };
                vkCmdFillBuffer(cmd, stats.handle, 0, 32, 0);
                vkCmdFillBuffer(cmd, indirect.handle, 0, 48, 0);
                sync();
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, diffuse.layout, 0, 1,
                                        &diffuse.desc_set, 0, nullptr);
                bind(diffuse, pc);
                vkCmdDispatch(cmd, (camera.width+7)/8, (camera.height+7)/8, 1);
                sync();
                compact(0);
                wave(alpha, 0);
                wave(metal, 1);
                compact(1);
                wave(sharp, 2);
                timer.end(cmd, id);
            });
            return timer.resolve()[0].milliseconds;
        }

        void parity(const FrameSnapshot& s) {
            FlightReaderGpu reader(ctx);
            raster.render_camera_visibility(gpu.scene, s.camera, vis);
            for (int g : {1, 2}) {
                GpuReadOptions options;
                options.g = g;
                options.stream = s.stream;
                options.spot_shadow_maps = gpu.scene.info.spot_lamp_count ? &spots : nullptr;
                options.cell_light_mask = mask.cell_count ? &mask : nullptr;
                options.unfound_caustics = &gpu.caustics;
                auto ref = reader.read(gpu.scene, s.camera, vis, gpu.field, options);
                read(s.camera, g, s.stream);
                auto own = download(ctx, rgb, ref.rgb.size());
                if (own != ref.rgb) throw std::runtime_error("Flight parity failure");
                std::printf("flight_parity g=%d exact=%zu shadow_rays=%llu sharp_segments=%llu\n", g, own.size(),
                            static_cast<unsigned long long>(ref.shadow_rays_traced),
                            static_cast<unsigned long long>(ref.sharp_segments_traced));
            }
        }
    };

    struct Cost {
        double vis, g1, g2;
        HybridDenoiserTimings d;
    };

    void summarize(const char* path, const std::vector<Cost>& costs) {
        auto median = [&](auto value) {
            std::vector<double> v;
            for (auto c : costs) v.push_back(value(c));
            std::sort(v.begin(), v.end());
            return (v[v.size()/2] + v[(v.size()-1)/2]) * 0.5;
        };
        std::printf("median path=%s frames=%zu vis_ms=%.6f flight_g1_ms=%.6f gbuffer_ms=%.6f temporal_ms=%.6f "
                    "atrous_ms=%.6f taa_ms=%.6f flight_g2_ms=%.6f total_g1_svgf_taa_ms=%.6f total_g2_raw_ms=%.6f\n",
                    path, costs.size(), median([](Cost c){return c.vis;}), median([](Cost c){return c.g1;}),
                    median([](Cost c){return c.d.gbuffer_ms;}), median([](Cost c){return c.d.temporal_ms;}),
                    median([](Cost c){return c.d.atrous_ms;}), median([](Cost c){return c.d.taa_ms;}),
                    median([](Cost c){return c.g2;}), median([](Cost c){return c.vis+c.g1+c.d.total_ms();}),
                    median([](Cost c){return c.vis+c.g2;}));
    }

    double srgb(double x) {
        x = std::max<double>(0., x);
        x /= 1. + x;
        return x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1./2.4) - 0.055;
    }

    void quality(const Options& o, const std::string& label, const Image& rgb, const Image& ref) {
        if (!o.out.empty()) write_picture((o.out / label).string(), o.width, o.height, rgb);
        if (ref.empty()) return;
        double mse = 0, mae = 0;
        for (size_t i = 0; i < rgb.size(); ++i) {
            double d = srgb(rgb[i]) - srgb(ref[i]);
            mse += d * d;
            mae += std::abs(double(rgb[i]) - ref[i]);
        }
        std::printf("quality image=%s srgb_psnr_db=%.6f linear_mae=%.9f\n", label.c_str(),
                    -10. * std::log10(std::max<double>(1.e-30, mse / rgb.size())), mae / rgb.size());
        if (o.scene != "workshop" || o.width != 1920 || o.height != 1080) return;
        auto roi = [&](const char* name, int left, int top, int width, int height) {
            auto y = [](const Image& a, int i) {
                return 0.25 * (srgb(a[3*i]) + 2 * srgb(a[3*i+1]) + srgb(a[3*i+2]));
            };
            double edges = 0, baseline = 0, error = 0;
            for (int j = top; j < top+height; ++j) for (int x = left; x < left+width; ++x) {
                int i = j*o.width+x;
                for (int k : {1, o.width}) {
                    double h = y(ref,i+k) - y(ref,i);
                    double g = y(rgb,i+k) - y(rgb,i);
                    edges += g * h;
                    baseline += h * h;
                    error += std::abs(g-h);
                }
            }
            std::printf("roi image=%s region=%s gradient_gain=%.6f gradient_mae=%.8f\n", label.c_str(), name,
                        edges / std::max<double>(1.e-30, baseline), error / (2 * width * height));
        };
        roi("pegboard", 910, 280, 320, 172);
        roi("grout", 1320, 220, 360, 360);
        roi("wood", 800, 528, 428, 88);
    }

    GpuCamera viewpoint(GpuCamera c, float step, float radius) {
        const float angle = step * 0.065f;
        for (int k = 0; k < 3; ++k) {
            c.eye[k] -= 0.022f * radius * step * c.right[k];
            const float f = c.forward[k], r = c.right[k];
            c.forward[k] = std::cos(angle)*f + std::sin(angle)*r;
            c.right[k] = std::cos(angle)*r - std::sin(angle)*f;
        }
        return c;
    }

    void sequence(const Options& o, const FrameSnapshot& s, Flight& flight, HybridDenoiserGpu& denoiser,
                  const Image& ref, bool fly) {
        const auto& scene = flight.gpu.scene;
        const auto& ctx = flight.ctx;
        const int frames = fly ? o.frames : o.stationary;
        size_t pixels = size_t(o.width) * o.height;
        std::string path = fly ? "fly" : "static";
        GpuCamera prev = s.camera;
        PixelJitter last{};
        std::vector<Cost> costs;
        std::vector<std::pair<std::string, Image>> outputs;
        HybridDenoiserOptions config;
        config.atrous_passes = o.passes;
        for (int f = -o.warmup; f < frames; ++f) {
            const float step = fly && frames > 1 ? 1.f - float(std::max(0,f)) / (frames-1) : 0.f;
            GpuCamera cam = viewpoint(s.camera, step, scene.info.scene_radius);
            // All three paths see identical samples. Land on the exact reference
            // pixel centers on the last frame, after Halton-jittered history.
            PixelJitter jitter = o.jitter && f+1 < frames ? halton_jitter(std::max(0,f)) : PixelJitter{};
            auto rays = jitter_flight_camera(cam, jitter);
            auto clip = jitter_visibility_camera(cam, jitter);
            uint64_t stream = s.stream + std::max(0,f);
            Cost c{};
            c.vis = flight.raster.render_camera_visibility(scene, clip, flight.vis);
            c.g1 = flight.read(rays, 1, stream);
            config.reset_history = f == 0 || f == -o.warmup;
            HybridDenoiserInput in{scene, flight.vis, flight.rgb, cam, prev, jitter, last};
            c.d = denoiser.run(in, config);
            if (f+1 == frames)
                outputs.emplace_back(path+"_g1", download(ctx, flight.rgb, pixels*3));
            c.g2 = flight.read(rays, 2, stream);
            if (f+1 == frames)
                outputs.emplace_back(path+"_g2", download(ctx, flight.rgb, pixels*3));
            if (f+1 == frames || (!fly && (f == 0 || f == 3 || f == 7))) {
                auto image = resolve_rgb(ctx, denoiser.buffers().rgba, pixels);
                outputs.emplace_back(path+"_filtered_"+std::to_string(f+1), std::move(image));
            }
            if (f >= 0) costs.push_back(c);
            last = jitter;
            prev = cam;
        }
        summarize(path.c_str(), costs);
        for (const auto& [name, data] : outputs) quality(o, name, data, ref);
        std::fflush(stdout);
    }

    // Compare actual moving-camera samples to a double-precision CPU projection
    // of the raster barycentrics. Check disocclusion without a global reset.
    void motion_check(Flight& flight, const HybridDenoiserInput& input, const HybridDenoiserBuffers& b) {
        const auto& cam = input.camera;
        const size_t pixels = size_t(cam.width) * cam.height;
        std::vector<uint32_t> vis;
        Image depth;
        flight.raster.download_visibility(flight.vis, vis, depth);
        auto motion = download(flight.ctx, b.motion, 2*pixels);
        auto stats = download(flight.ctx, b.moments, 4*pixels);
        size_t samples = 0, outside = 0, reused = 0;
        double max_error = 0;
        for (size_t i = 0; i < pixels; ++i) {
            double x = double(i % cam.width) + motion[2*i];
            double y = double(i / cam.width) + motion[2*i+1];
            bool offscreen = x < -0.5 || y < -0.5 || x >= cam.width - 0.5 || y >= cam.height - 0.5;
            if (offscreen) {
                ++outside;
                if (stats[4*i+2] != 1) throw std::runtime_error("off-screen history reached the filter");
            }
            if (stats[4*i+2] > 1) ++reused;
            if (offscreen || i % 13 != 0 || vis[4*i+1] >= input.scene.host_tri_meta.size()) continue;
            const auto& t = input.scene.host_tri_meta[vis[4*i+1]];
            double u = std::bit_cast<float>(vis[4*i+2]), v = std::bit_cast<float>(vis[4*i+3]);
            auto project = [&](const GpuCamera& c, PixelJitter j) {
                double right = 0, up = 0, forward = 0;
                for (int k = 0; k < 3; ++k) {
                    double r = (1-u-v)*t.p0[k] + u*t.p1[k] + v*t.p2[k] - c.eye[k];
                    right += c.right[k]*r;
                    up += c.up[k]*r;
                    forward += c.forward[k]*r;
                }
                return std::array<double, 2>{0.5*c.width*right/(forward*c.tan_half_x) - j[0],
                                             -0.5*c.height*up/(forward*c.tan_half_y) - j[1]};
            };
            auto old = project(input.previous_camera, input.previous_jitter);
            auto now = project(cam, input.jitter);
            for (int k = 0; k < 2; ++k) {
                double error = std::abs(old[k] - now[k] - motion[2*i+k]);
                if (!std::isfinite(error)) throw std::runtime_error("invalid CPU motion reference");
                max_error = std::max(max_error, error);
            }
            ++samples;
        }
        std::printf("dolly_samples=%zu dolly_max_px=%.9g offscreen_reset=%zu retained=%zu\n",
                    samples, max_error, outside, reused);
        if (max_error > 0.01) throw std::runtime_error("moving-camera reprojection error exceeds 0.01 px");
    }

    void probes(const FrameSnapshot& s, Flight& flight, HybridDenoiserGpu& d) {
        const auto& scene = flight.gpu.scene;
        const auto& ctx = flight.ctx;
        const auto& cam = s.camera;
        const size_t pixels = size_t(cam.width)*cam.height;
        HybridDenoiserInput input{scene, flight.vis, flight.rgb, cam, cam};
        HybridDenoiserOptions config;
        auto render = [&] {
            flight.raster.render_camera_visibility(scene, jitter_visibility_camera(input.camera, input.jitter),
                                                   flight.vis);
            flight.read(jitter_flight_camera(input.camera, input.jitter), 1, s.stream);
            d.run(input, config);
        };
        auto check_reset = [&] {
            auto m = download(ctx, d.buffers().moments, 4*pixels);
            size_t reused = 0;
            for (size_t i = 0; i < pixels; ++i) reused += m[4*i+2] != 1.f;
            return reused;
        };
        auto output = [&] { return resolve_rgb(ctx, d.buffers().rgba, pixels); };

        // Known static subpixel motion. Also check bit preservation of
        // alpha-pass-through, delta, emissive, backface and sky samples.
        input.jitter = halton_jitter(2);
        render();
        auto guides = d.buffers();
        auto motion = download(ctx, guides.motion, 2*pixels);
        auto raw = download(ctx, flight.rgb, 3*pixels);
        auto filtered = output();
        auto base = download(ctx, guides.albedo_rough, 4*pixels);
        download(ctx, guides.color_var, 4*pixels);
        download(ctx, guides.irradiance, 4*pixels);
        float error = 0, sharp = 0;
        size_t protected_count = 0;
        for (size_t i = 0; i < pixels; ++i) {
            if (base[4*i+3] < 0) {
                ++protected_count;
                for (int k = 0; k < 3; ++k)
                    sharp = std::max(sharp, std::abs(filtered[3*i+k] - raw[3*i+k]));
            } else {
                for (int k = 0; k < 2; ++k)
                    error = std::max(error, std::abs(motion[2*i+k] - input.jitter[k]));
            }
        }
        std::printf("motion_max_px=%.9g bypass_pixels=%zu bypass_max=%.9g\n", error, protected_count, sharp);
        if (error > 0.001f || sharp != 0) throw std::runtime_error("motion or sharp bypass failure");

        // Unannounced all-lights-off event with unchanged geometry and vectors.
        input.previous_jitter = input.jitter;
        Image black(pixels*3, 0.f);
        struct Inputs {
            const VkContext& ctx;
            GpuBuffer black{}, motion{};
            ~Inputs() { ctx.destroy_buffer(black); ctx.destroy_buffer(motion); }
        } test{ctx};
        test.black = ctx.create_device_buffer(black, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        HybridDenoiserInput dark{scene, flight.vis, test.black, cam, cam, input.jitter, input.jitter};
        d.run(dark);
        const auto off = output();
        auto remain = check_reset();
        auto residual = *std::max_element(off.begin(), off.end());
        std::printf("blackout_reused=%zu blackout_max=%.9g\n", remain, residual);

        // Restore exactly the same radiance, without announcing a lighting
        // change. Compare with an independent cold history on that frame.
        d.run(input);
        auto relit = output();
        const auto relight_reused = check_reset();
        HybridDenoiserOptions fresh;
        fresh.reset_history = true;
        d.run(input, fresh);
        const bool restored = relit == output();
        std::printf("relight_reused=%zu relight_exact=%d\n", relight_reused, restored);

        // Off-screen actor vectors force local reset even with unchanged depth.
        // Inject the original light after a four-step filter of the black signal.
        Image vectors(pixels*2, -float(std::max(cam.width, cam.height)));
        test.motion = ctx.create_device_buffer(vectors, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        dark.motion = &test.motion;
        dark.direct = &flight.rgb;
        config.atrous_passes = 4;
        ctx.immediate_submit([&](VkCommandBuffer cmd){ d.record(cmd, dark, config); });
        if (check_reset() || output() != raw) throw std::runtime_error("motion rejection or composition failure");

        config.atrous_passes = 3;
        render();
        input.camera = viewpoint(cam, 0.75f, scene.info.scene_radius);
        input.jitter = halton_jitter(3);
        render();
        motion_check(flight, input, d.buffers());
        input.previous_camera = input.camera;
        input.previous_jitter = input.jitter;
        input.camera = viewpoint(cam, 10.f, scene.info.scene_radius);
        input.jitter = {};
        render();
        auto jumped = output();
        auto reused = check_reset();
        config.reset_history = true;
        d.run(input, config);
        bool exact = jumped == output();
        std::printf("actor_reused=0 compose_exact=1 camera_cut_reused=%zu camera_cut_exact=%d\n", reused, exact);
        if (remain || reused || !exact || residual != 0.f || relight_reused || !restored)
            throw std::runtime_error("history survived a hard transition");
    }

    int program(int argc, char** argv) {
        if (argc == 1 || std::string(argv[1]) == "--help") {
            std::puts("vk_hybrid_denoiser_check [--device N] [--validation] [--frames F] [--static-frames S] "
                      "[--passes 3|4] [--warmup W] [--no-jitter] [--spp N | --ref-npy FILE] [--out DIR] "
                      "([--n N --K K --width W --height H] SCENE | --snapshot FILE)");
            return argc == 1 ? 2 : 0;
        }
        Options o = parse(argc, argv);
        if (o.validation) enable_sync();
        ContextConfig config;
        config.enable_validation = o.validation;
        config.device_index = o.device;
        VkContext ctx(config);
        SnapshotGpu gpu(ctx);
        FrameSnapshot s;
        load(o, gpu, s);
        o.width = int(s.camera.width);
        o.height = int(s.camera.height);
        std::printf("gpu=%s device=%d scene=%s resolution=%dx%d n=%d K=%d passes=%d jitter=%d\n",
                    ctx.features().device_name.c_str(), o.device, o.scene.c_str(), o.width, o.height, s.n, s.K,
                    o.passes, o.jitter);
        if (!o.out.empty()) fs::create_directories(o.out);
        Image ref;
        if (!o.ref.empty()) {
            ref = read_npy_f8(o.ref.string());
            if (ref.size() != size_t(o.width)*o.height*3) throw std::invalid_argument("reference size mismatch");
        } else if (o.spp) {
            auto gt = PathtraceGpu(ctx, gpu.scene).render_spp(s.camera, o.spp, 1);
            if (gt.stats.shader_nan_samples) throw std::runtime_error("non-finite PT samples");
            std::printf("pt_spp=%llu pt_gpu_ms=%.6f\n", static_cast<unsigned long long>(gt.spp_completed),
                        gt.stats.total_gpu_ms);
            ref = std::move(gt.rgb);
            if (!o.out.empty()) write_picture((o.out/"pt").string(), o.width, o.height, ref);
        }
        for (auto x : ref)
            if (!std::isfinite(x)) throw std::invalid_argument("non-finite reference");
        Flight flight(gpu);
        flight.initialize(s);
        flight.parity(s);
        HybridDenoiserGpu denoiser(ctx);
        sequence(o, s, flight, denoiser, ref, true);
        sequence(o, s, flight, denoiser, ref, false);
        probes(s, flight, denoiser);
        std::puts("PASS NaN/Inf=0");
        return 0;
    }
}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program, argc, argv);
}
