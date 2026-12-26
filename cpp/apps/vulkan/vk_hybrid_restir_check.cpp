// Direct-light certification on identical primary samples. See docs/p7_w2_restir_report.md.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/entry.hpp"
#include "bolt/scene/image.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/vulkan/hybrid_restir_di.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    struct Options {
        ContextConfig context;
        HybridRestirOptions di;
        int width = 1920, height = 1080, iterations = 21, spp = 256, trials = 1;
        bool timing_only = false, flight = true;
        std::string scene;
        std::filesystem::path out = std::filesystem::path(BOLT_OUT_DIR) / "restir";
    };

    Options parse(int argc, char** argv) {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() {
                if (++i >= argc)
                    throw std::invalid_argument("Missing value for " + arg);
                return std::string(argv[i]);
            };
            auto number = [&](int low, int high) {
                auto s = next();
                int n;
                auto end = s.data() + s.size();
                auto [p, err] = std::from_chars(s.data(), end, n);
                if (err != std::errc{} || p != end || n < low || n > high)
                    throw std::invalid_argument("Invalid value for " + arg);
                return n;
            };
            if (arg == "--device")
                o.context.device_index = number(0, std::numeric_limits<int>::max());
            else if (arg == "--validation")
                o.context.enable_validation = true;
            else if (arg == "--width")
                o.width = number(1, 16384);
            else if (arg == "--height")
                o.height = number(1, 16384);
            else if (arg == "--iterations")
                o.iterations = number(1, 10000);
            else if (arg == "--spp")
                o.spp = number(1, 4096);
            else if (arg == "--trials")
                o.trials = number(1, 1000);
            else if (arg == "--seed")
                o.di.seed = number(0, std::numeric_limits<int>::max());
            else if (arg == "--candidates") {
                o.di.candidates = number(16, 32);
                if (o.di.candidates != 16 && o.di.candidates != 32)
                    throw std::invalid_argument("Use 16 or 32 candidates");
            } else if (arg == "--neighbors")
                o.di.neighbors = number(3, 5);
            else if (arg == "--spatial-passes")
                o.di.spatial_passes = number(1, 2);
            else if (arg == "--radius")
                o.di.radius = number(1, 1024);
            else if (arg == "--test-neighbors")
                o.di.test_neighbors = true;
            else if (arg == "--timing-only")
                o.timing_only = true;
            else if (arg == "--skip-flight")
                o.flight = false;
            else if (arg == "--out")
                o.out = next();
            else if (!arg.empty() && arg.front() != '-' && o.scene.empty())
                o.scene = arg;
            else
                throw std::invalid_argument("Unknown argument " + arg);
        }
        if (o.scene.empty())
            throw std::invalid_argument("Expected [--device N] [--validation] [--spp N] SCENE");
        return o;
    }

    using Rgb = std::vector<float>;

    struct Targets {
        const VkContext& ctx;
        RasterizerGpu raster;
        GpuVisibilityBuffer vis;
        GpuScene scene;

        Targets(const VkContext& c, const Scene& s) : ctx(c), raster(c) {
            vis = raster.create_visibility_buffer(s.camera.width, s.camera.height);
            try {
                scene = upload_scene(ctx, s);
            } catch (...) {
                raster.destroy_visibility_buffer(vis);
                throw;
            }
        }
        ~Targets() {
            destroy_scene(ctx, scene);
            raster.destroy_visibility_buffer(vis);
        }
    };

    enum class Method : uint32_t { Nee, Flight, FlightSurface };

    // Original Flight bindings used by the separately compiled reference entry point.
    class Reference {
        const VkContext& ctx;
        ComputePipeline pipe{};
        GpuBuffer rgb{}, counters{};
        struct Push {
            GpuCamera cam;
            uint32_t spp, reps, bounces;
            Method method;
            uint32_t seed, high, spots, cells;
        };
        static_assert(sizeof(Push) == 112);

    public:
        explicit Reference(const Targets& t) : ctx(t.ctx) {
            const auto& s = t.scene;
            const std::array<const GpuBuffer*, 20> buffers{
                nullptr,   nullptr,     &s.info_buf,        &s.tri_meta,    &s.materials,   &s.textures,
                &s.texels, &s.srgb_lut, &s.rough_tables,    &s.area_lights, &s.point_lamps, &s.spot_lamps,
                nullptr,   nullptr,     &s.cell_tri_offset, nullptr,        nullptr,        nullptr,
                &rgb,      &counters};
            std::vector<VkDescriptorSetLayoutBinding> desc;
            for (uint32_t i = 0; i < buffers.size(); ++i) {
                if (i >= 2 && !buffers[i])
                    continue;
                auto type = i == 0   ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                            : i == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                     : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                desc.push_back({i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
            pipe = ctx.create_compute_pipeline(ctx.shader_path("hybrid_restir_reference.spv"), desc, sizeof(Push));
            constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            try {
                rgb = ctx.create_buffer(VkDeviceSize(t.vis.width) * t.vis.height * 12, storage,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                counters = ctx.create_buffer(16, storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            } catch (...) {
                ctx.destroy_buffer(rgb);
                ctx.destroy_compute_pipeline(pipe);
                throw;
            }
            VkWriteDescriptorSetAccelerationStructureKHR as{};
            as.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &s.scene_tlas.handle;
            VkDescriptorImageInfo image{VK_NULL_HANDLE, t.vis.vis_image.view, VK_IMAGE_LAYOUT_GENERAL};
            for (auto b : desc) {
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pipe.desc_set;
                w.dstBinding = b.binding;
                w.descriptorType = b.descriptorType;
                w.descriptorCount = 1;
                VkDescriptorBufferInfo info{};
                if (b.binding == 0)
                    w.pNext = &as;
                else if (b.binding == 1)
                    w.pImageInfo = &image;
                else {
                    info = {buffers[b.binding]->handle, 0, VK_WHOLE_SIZE};
                    w.pBufferInfo = &info;
                }
                vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            }
        }
        Reference(const Reference&) = delete;
        Reference& operator=(const Reference&) = delete;
        ~Reference() {
            ctx.destroy_compute_pipeline(pipe);
            ctx.destroy_buffer(rgb);
            ctx.destroy_buffer(counters);
        }

        Rgb run(GpuCamera cam, uint32_t spp, Method method, uint32_t seed) {
            const Push pc{cam, spp, 1, 0, method, seed, 0, 0, 0};
            auto times = ctx.create_profiler(1);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                times.reset(cmd);
                vkCmdFillBuffer(cmd, counters.handle, 0, VK_WHOLE_SIZE, 0);
                auto barrier = [&] {
                    VkMemoryBarrier mem{};
                    mem.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    mem.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                    mem.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                         1, &mem, 0, nullptr, 0, nullptr);
                };
                barrier();
                uint32_t id = times.begin(cmd, "reference", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, (cam.width + 7) / 8, (cam.height + 7) / 8, 1);
                times.end(cmd, id);
                barrier();
            });
            Rgb result(rgb.size / sizeof(float));
            ctx.download_buffer(rgb, result.data(), rgb.size);
            std::array<uint32_t, 4> stats{};
            ctx.download_buffer(counters, stats.data(), sizeof(stats));
            const char* names[] = {"NEE", "Flight_all", "Flight_surface"};
            std::printf("reference=%s samples=%u ms=%.4f shadow_rays_mod32=%u alpha_queries=%u\n",
                        names[static_cast<unsigned>(method)], spp, times.resolve()[0].milliseconds, stats[0], stats[1]);
            return result;
        }
    };

    double srgb(double x) {
        x = std::clamp(x, double{0}, double{1});
        return x <= 0.0031308L ? 12.92L * x : 1.055L * std::pow(x, double{5} / 12) - 0.055L;
    }

    double check_image(const Options& o, const char* name, const Rgb& image, const Rgb& gt) {
        if (image.size() != gt.size() || gt.size() != size_t(o.width) * o.height * 3)
            throw std::runtime_error("Missing pixels");
        Image preview{o.width, o.height, 3, {}};
        preview.bytes.resize(image.size());
        double sum = 0, truth = 0, absolute = 0, square = 0, peak = 0;
        size_t peak_pixel = 0, outliers = 0;
        for (size_t k = 0; k < image.size(); ++k) {
            const double v = image[k], g = gt[k];
            if (!std::isfinite(v) || v < 0 || !std::isfinite(g) || g < 0)
                throw std::runtime_error(std::string(name) + " invalid radiance at channel " + std::to_string(k));
            sum += v;
            truth += g;
            absolute += std::abs(v - g);
            if (v > peak) {
                peak = v;
                peak_pixel = k / 3;
            }
            // Flag isolated high-energy errors before the sRGB transfer function clips them.
            if (k % 3 == 2) {
                const float value = std::max({image[k - 2], image[k - 1], image[k]});
                const float reference = std::max({gt[k - 2], gt[k - 1], gt[k]});
                if (value > 1 && value > 8 * reference)
                    ++outliers;
            }
            const double mapped = srgb(v);
            double diff = mapped - srgb(g);
            square += diff * diff;
            preview.bytes[k] = static_cast<uint8_t>(std::lround(255 * mapped));
        }
        double n = image.size();
        double rel = truth > 0 ? (sum - truth) / truth : (sum == 0 ? 0 : std::numeric_limits<double>::infinity());
        double psnr = square == 0 ? std::numeric_limits<double>::infinity() : 10 * std::log10(n / square);
        std::printf("mode=%s mean=%.10g rel_mean=%.7g signed=%.7g psnr_db=%.4f linear_mae=%.8g max=%.6g "
                    "peak_xy=%zu,%zu hdr_outliers=%zu nonfinite=0\n",
                    name, sum / n, std::abs(rel), rel, psnr, absolute / n, peak, peak_pixel % o.width,
                    peak_pixel / o.width, outliers);
        const auto file = o.out / (std::filesystem::path(o.scene).filename().string() + "_" + name + ".png");
        std::ofstream out(file, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << encode_png(preview);
        out.close();
        return rel;
    }

    struct MeanErrors {
        double sum = 0, sum2 = 0, worst = 0;
        int outside = 0;

        void add(double error) {
            sum += error;
            sum2 += error * error;
            worst = std::max(worst, std::abs(error));
            outside += std::abs(error) >= 0.01L;
        }
        bool report(const char* name, int count) const {
            double avg = sum / count;
            double se = std::sqrt(std::max(double{0}, (sum2 / count - avg * avg) / (count - 1)));
            std::printf("repeat=%s n=%d signed_mean=%.8g stderr=%.8g max_abs=%.8g outside_1pct=%d\n", name, count, avg,
                        se, worst, outside);
            return std::abs(avg) < 0.01L;
        }
    };

    double energy(const Rgb& image) {
        double total = 0;
        for (float v : image) {
            if (!std::isfinite(v) || v < 0)
                throw std::runtime_error("Invalid trial radiance");
            total += v;
        }
        return total;
    }

    void benchmark(HybridRestirDiGpu& di, const GpuCamera& cam, const Options& o) {
        std::vector<HybridRestirResult> frames;
        for (int k = 0; k < 5; ++k)
            di.render(cam, o.di);
        for (int k = 0; k < o.iterations; ++k) {
            auto f = di.render(cam, o.di);
            if (!f.direct_rgb.empty())
                throw std::runtime_error("Unexpected readback");
            frames.push_back(std::move(f));
        }
        std::sort(frames.begin(), frames.end(), [](const auto& a, const auto& b) { return a.total_ms < b.total_ms; });
        const auto& m = frames[frames.size() / 2];
        std::printf(
            "median_frame_ms n=%d initial=%.5f temporal=%.5f spatial=%.5f shade=%.5f total=%.5f min=%.5f p90=%.5f\n",
            o.iterations, m.initial_ms, m.temporal_ms, m.spatial_ms, m.shade_ms, m.total_ms, frames.front().total_ms,
            frames[frames.size() * 9 / 10].total_ms);
    }

    void check_record(const VkContext& ctx, HybridRestirDiGpu& di, const GpuCamera& cam) {
        // The same command buffer can chain multiple frames, change intensity and reset history.
        HybridRestirOptions opts;
        opts.reset_history = true;
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            di.record(cmd, cam, opts);
            opts.reset_history = false;
            opts.light_scale = 0;
            opts.spatial_passes = 2;
            opts.test_neighbors = true;
            di.record(cmd, cam, opts);
        });
        Rgb rgb(di.direct_rgb().size / sizeof(float));
        ctx.download_buffer(di.direct_rgb(), rgb.data(), di.direct_rgb().size);
        if (!std::all_of(rgb.begin(), rgb.end(), [](float v) { return v == 0; }))
            throw std::runtime_error("Zero light scale left stale pixels");
        std::puts("chained_record=PASS scale_zero=PASS");
    }

    std::array<Rgb, 3> capture(HybridRestirDiGpu& di, const Targets& t, GpuCamera cam, HybridRestirOptions opt) {
        const auto passes = opt.spatial_passes;
        opt.download_rgb = true;
        opt.temporal = false;
        opt.spatial_passes = 0;
        auto initial = di.render(cam, opt);
        opt.spatial_passes = passes;
        auto spatial = di.render(cam, opt);
        opt.temporal = true;
        HybridRestirResult st;
        for (int k = 0; k < 16; ++k) {
            // Dolly sideways over 0.4% of the scene radius. The final pose exactly matches all references.
            GpuCamera moving = cam;
            for (int a = 0; a < 3; ++a)
                moving.eye[a] += cam.right[a] * (0.004f * t.scene.info.scene_radius * (k - 15) / 15);
            t.raster.render_camera_visibility(t.scene, moving, t.vis);
            opt.download_rgb = k == 15;
            st = di.render(moving, opt);
        }
        return {std::move(initial.direct_rgb), std::move(spatial.direct_rgb), std::move(st.direct_rgb)};
    }

    int run(int argc, char** argv) {
        const auto o = parse(argc, argv);
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        if (o.context.enable_validation)
            setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        VkContext ctx(o.context);
        auto scene = load_scene(o.scene, o.width, o.height);
        Targets t(ctx, scene);
        const auto& info = t.scene.info;
        const auto cam = make_gpu_camera(scene.camera, info.scene_radius);
        std::printf("device=%d gpu=%s scene=%s size=%ux%u triangles=%u areas=%u spots=%u points=%u candidates=%u "
                    "neighbors=%u radius=%.1f spatial=%u test_neighbors=%u seed=%u\n",
                    o.context.device_index, ctx.features().device_name.c_str(), o.scene.c_str(), cam.width, cam.height,
                    info.triangle_count, info.area_light_count, info.spot_lamp_count, info.point_lamp_count,
                    o.di.candidates, o.di.neighbors, o.di.radius, o.di.spatial_passes, unsigned(o.di.test_neighbors),
                    o.di.seed);
        HybridRestirDiGpu di(ctx, t.scene, t.vis);
        t.raster.render_camera_visibility(t.scene, cam, t.vis);
        if (o.timing_only) {
            benchmark(di, cam, o);
            return 0;
        }

        std::filesystem::create_directories(o.out);
        Reference ref(t);
        const auto gt = ref.run(cam, o.spp, Method::Nee, o.di.seed + 1000);
        check_image(o, "gt", gt, gt);
        const double truth = energy(gt);
        const char* modes[] = {"initial", "spatial", "st16"};
        MeanErrors errors[3]{};
        bool passed = true;
        for (int trial = 0; trial < o.trials; ++trial) {
            auto opt = o.di;
            opt.seed += trial;
            auto images = capture(di, t, cam, opt);
            for (int i = 0; i < 3; ++i) {
                // The primary capture always has to pass on its own. Repeats estimate
                // sampling variability at fixed GT and never alter the saved images.
                if (trial == 0) {
                    double error = check_image(o, modes[i], images[i], gt);
                    passed &= std::abs(error) < 0.01L;
                    errors[i].add(error);
                } else {
                    double measured = energy(images[i]);
                    if (truth == 0 && measured != 0)
                        throw std::runtime_error("Expected zero direct illumination");
                    errors[i].add(truth == 0 ? 0 : measured / truth - 1);
                }
            }
        }
        if (o.trials > 1)
            for (int i = 0; i < 3; ++i)
                passed &= errors[i].report(modes[i], o.trials);
        benchmark(di, cam, o);
        check_record(ctx, di, cam);
        check_image(o, "nee1", ref.run(cam, 1, Method::Nee, o.di.seed + 2000), gt);
        check_image(o, "nee16", ref.run(cam, 16, Method::Nee, o.di.seed + 3000), gt);
        if (o.flight) {
            uint32_t lights = info.area_light_count + info.spot_lamp_count + info.point_lamp_count;
            check_image(o, "flight_all", ref.run(cam, lights, Method::Flight, o.di.seed), gt);
            check_image(o, "flight_surface", ref.run(cam, lights, Method::FlightSurface, o.di.seed), gt);
        }
        std::printf("rel_mean_lt_1pct=%s\n", passed ? "PASS" : "FAIL");
        return passed ? 0 : 1;
    }
}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
