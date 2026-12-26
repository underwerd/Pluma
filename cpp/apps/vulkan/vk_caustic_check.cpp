// Fixed-centre A/B measurement of Flight T, with an independent 512-spp vk_pathtrace control.
// Usage: vk_caustic_check [--device 0] [--out DIR] [--validate] blog_spheres 640 360
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/vulkan/pathtrace_gpu.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using Clock = std::chrono::steady_clock;
    using Image = std::vector<Real>;

    double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    struct Region {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        bool contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
    };

    // Fixed world-space receiver footprints, including the part of the floor seen through the ball.
    // Never choose a crop by the brightness of either picture.
    Region receiver_region(const Scene& scene, const Camera& cam) {
        const bool ball = scene.name == "blog_spheres";
        if (!ball && scene.name != "workshop") {
            return {};
        }
        Vec3 centre = ball ? Vec3{0.2, 0, 0.1} : Vec3{-0.45, 0.9, -1.75};
        Real radius = ball ? Real(0.27) : Real(0.35);
        Region r{cam.width, cam.height, 0, 0};
        for (int i : {-1, 1}) {
            for (int j : {-1, 1}) {
                const Vec3 p = centre + radius * Vec3{Real(i), 0, Real(j)} - cam.eye;
                const Real z = dot(p, cam.forward);
                const Real x = (1 + dot(p, cam.right) / (z * cam.tan_half_x)) * cam.width / 2;
                const Real y = (1 - dot(p, cam.up) / (z * cam.tan_half_y)) * cam.height / 2;
                r.x0 = std::min(r.x0, std::max(0, int(std::floor(x))));
                r.y0 = std::min(r.y0, std::max(0, int(std::floor(y))));
                r.x1 = std::max(r.x1, std::min(cam.width, int(std::ceil(x))));
                r.y1 = std::max(r.y1, std::min(cam.height, int(std::ceil(y))));
            }
        }
        return r;
    }

    double srgb(double v) {
        v = std::max<double>(0, v);
        v /= 1 + v;
        return v <= 0.0031308L ? 12.92L * v : 1.055L * std::pow(v, 5 / double(12)) - 0.055L;
    }

    void compare(const char* label, const char* reference, const Image& rgb, const Image& ref, int w, int h,
                 Region roi) {
        double sum = 0, base = 0, abs_err = 0, mse = 0, blocks = 0, block_ref = 0;
        double roi_err = 0, roi_ref = 0, roi_sum = 0;
        size_t items = 0;
        for (int y0 = 0; y0 < h; y0 += 8) {
            for (int x0 = 0; x0 < w; x0 += 8) {
                double a[3]{}, b[3]{};
                int n = 0;
                for (int y = y0; y < std::min(y0 + 8, h); ++y) {
                    for (int x = x0; x < std::min(x0 + 8, w); ++x) {
                        ++n;
                        for (int j = 0; j < 3; ++j) {
                            size_t k = 3 * (size_t(y) * w + x) + j;
                            const double v = rgb[k], r = ref[k], e = std::abs(v - r);
                            sum += v;
                            base += r;
                            abs_err += e;
                            const double d = srgb(v) - srgb(r);
                            mse += d * d;
                            a[j] += v;
                            b[j] += r;
                            if (roi.contains(x, y)) {
                                roi_err += e;
                                roi_sum += v;
                                roi_ref += r;
                                ++items;
                            }
                        }
                    }
                }
                for (int j = 0; j < 3; ++j) {
                    const double d = (a[j] - b[j]) / n;
                    blocks += d * d;
                    block_ref += (b[j] / n) * (b[j] / n);
                }
            }
        }
        std::printf("metrics %s vs %s mean=%.9g ref_mean=%.9g linear_MAE=%.9g sRGB_PSNR_dB=%.7f "
                    "rel_mean=%.7f%% signed=%+.7f%% block8_rel=%.7f%% ",
                    label, reference, sum / rgb.size(), base / rgb.size(), abs_err / rgb.size(),
                    10 * std::log10(rgb.size() / mse), 100 * std::abs(sum - base) / base, 100 * (sum - base) / base,
                    100 * std::sqrt(blocks / block_ref));
        if (items) {
            std::printf("ROI_MAE=%.9g ROI_mean=%.9g ROI_ref=%.9g\n", roi_err / items, roi_sum / items, roi_ref / items);
        } else {
            std::printf("ROI=n/a\n");
        }
    }

    bool parity(const char* label, const Image& a, const Image& b) {
        Real peak = 0;
        size_t mismatch = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            peak = std::max(peak, std::abs(a[i] - b[i]));
            mismatch += std::memcmp(&a[i], &b[i], sizeof(Real)) != 0;
        }
        std::printf("parity %s max_abs=%.9e differing_channels=%zu\n", label, double(peak), mismatch);
        return !mismatch;
    }

    struct Resources {
        const VkContext& ctx;
        RasterizerGpu raster;
        GpuScene scene;
        GpuFlightField field;
        GpuUnfoundCaustics caustics;
        GpuVisibilityBuffer vis;
        GpuSpotShadowMaps spot;
        GpuCellLightMask mask;
        explicit Resources(const VkContext& context) : ctx(context), raster(ctx) {}
        ~Resources() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_spot_shadow_maps(spot);
            raster.destroy_visibility_buffer(vis);
            destroy_unfound_caustics(ctx, caustics);
            destroy_flight_field(ctx, field);
            destroy_scene(ctx, scene);
        }
    };

    bool measure(Resources& r, FlightReaderGpu& flight, setup::ReadFrame& rf, Reader& reader, int w, int h, int iters,
                 int spp, const std::string& dir) {
        std::printf("resolution=%dx%d off=baseline %s\n", w, h,
                    r.field.calibrated_count ? "turned=T on=T+calibrated_C" : "on=T");
        Camera camera = rf.scene->camera;
        CarryCamera cpu_camera = rf.camera;
        cpu_camera.width = camera.width = w;
        cpu_camera.height = camera.height = h;
        const GpuCamera cam = make_gpu_camera(camera, r.scene.info.scene_radius);
        const auto& t = r.caustics;
        r.vis = r.raster.create_visibility_buffer(w, h);
        r.raster.render_camera_visibility(r.scene, cam, r.vis);
        GpuReadOptions options;
        options.g = reader.options().g;
        options.stream = rf.stream;
        options.cell_light_mask = &r.mask;
        options.spot_shadow_maps = &r.spot;
        options.unfound_caustics = &t;
        // Keep three independent measurements: baseline, T alone, T with optional C calibration.
        const auto render = [&](int mode, bool wavefront, bool download) {
            options.use_unfound_caustics = mode != 0;
            options.enable_spatial_calibration = mode == 2;
            options.use_wavefront = wavefront;
            options.download_rgb = download;
            return flight.read(r.scene, cam, r.vis, r.field, options);
        };
        const std::array<const char*, 3> names{"off", r.field.calibrated_count ? "turned" : "on", "on"};
        const int modes = r.field.calibrated_count ? 3 : 2;
        std::array<Image, 3> frames;
        bool passed = true;
        for (int k = 0; k < modes; ++k) {
            frames[k] = render(k, true, true).rgb;
            passed &= parity(names[k], frames[k], render(k, false, true).rgb);
        }
        options.unfound_caustics = nullptr;
        passed &= parity("null-vs-off", frames[0], render(1, true, true).rgb);
        options.unfound_caustics = &t;
        if (t.empty()) {
            passed &= parity("empty-vs-off", frames[0], frames[1]);
        }
        auto start = Clock::now();
        do {
            render(0, true, false);
            render(modes - 1, true, false);
        } while (elapsed(start) < 800);
        std::array<std::vector<double>, 3> times;
        for (int i = 0; i < iters; ++i) {
            for (int j = 0; j < modes; ++j) {
                int k = (i + j) % modes;
                times[k].push_back(render(k, true, false).flight_gpu_ms);
            }
        }
        std::array<double, 3> ms{};
        for (int k = 0; k < modes; ++k) {
            auto& v = times[k];
            std::sort(v.begin(), v.end());
            ms[k] = (v[(iters - 1) / 2] + v[iters / 2]) / 2;
        }
        std::printf("Flight median/%d off_ms=%.5f turned_ms=%.5f on_ms=%.5f overhead_ms=%+.5f\n", iters, ms[0], ms[1],
                    ms[modes - 1], ms[modes - 1] - ms[0]);
        const std::string base = dir + "/" + rf.scene->name + "_" + std::to_string(w) + "x" + std::to_string(h) + "_";
        const auto save = [&](const std::string& label, const Image& img) {
            if (img.size() != size_t(w) * h * 3 ||
                std::any_of(img.begin(), img.end(), [](Real v) { return !std::isfinite(v) || v < 0; })) {
                throw std::runtime_error("invalid image " + label);
            }
            write_picture(base + label, w, h, img);
        };
        save("off", frames[0]);
        save("on", frames[modes - 1]);
        if (modes == 3) {
            save("turned", frames[1]);
        }
        PathTraceOptions pt_options;
        pt_options.jitter = false;
        const auto pt = PathtraceGpu(r.ctx, r.scene).render_spp(cam, spp, 1, pt_options);
        if (pt.stats.shader_nan_samples || pt.spp_completed != uint64_t(spp)) {
            throw std::runtime_error("invalid path tracer reference");
        }
        save("pt" + std::to_string(spp), pt.rgb);
        start = Clock::now();
        reader.build_gather(cpu_camera);
        const auto cpu = lookup_render(reader, rf.carrier(), cpu_camera, 1, 1, PencilMode::RASTER);
        std::printf("CPU_Flight_ms=%.3f PT_ms=%.3f PT_spp=%d\n", elapsed(start), pt.stats.total_gpu_ms, spp);
        save("cpu", cpu.mean);
        const Region roi = receiver_region(*rf.scene, camera);
        std::printf("ROI x=[%d,%d) y=[%d,%d)\n", roi.x0, roi.x1, roi.y0, roi.y1);
        for (int k = 0; k < modes; ++k) {
            const char* label = names[k];
            compare(label, "CPU", frames[k], cpu.mean, w, h, roi);
            compare(label, "PT", frames[k], pt.rgb, w, h, roi);
        }
        compare("CPU", "PT", cpu.mean, pt.rgb, w, h, roi);
        std::printf("output=%s* parity=%s\n", base.c_str(), passed ? "PASS" : "FAIL");
        r.raster.destroy_visibility_buffer(r.vis);
        return passed;
    }

    int positive(const std::string& s) {
        size_t end = 0;
        const int x = std::stoi(s, &end);
        if (end != s.size() || x <= 0) {
            throw std::invalid_argument("expected positive integer, got " + s);
        }
        return x;
    }

    int run(int argc, char** argv) {
        ContextConfig config{};
        config.device_index = 0;
        CausticCounts counts;
        int spp = 512, iters = 21;
        std::string dir = BOLT_OUT_DIR "/caustics";
        std::map<std::string, std::string> keys{{"reader", "flight"}, {"read", "lookup"}, {"g", "2"}, {"reps", "1"}};
        std::vector<std::string> pos;
        bool calibration = true, also_1080p = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto next = [&]() -> std::string {
                if (++i >= argc) {
                    throw std::invalid_argument("missing value for " + arg);
                }
                return argv[i];
            };
            if (arg == "--device") {
                const auto device = next();
                config.device_index = device == "0" ? 0 : positive(device);
            } else if (arg == "--out") {
                dir = next();
            } else if (arg == "--spp") {
                spp = positive(next());
            } else if (arg == "--bench-iters") {
                iters = positive(next());
            } else if (arg == "--lamp-side") {
                counts.lamp_side = positive(next());
            } else if (arg == "--bare-side") {
                const auto side = next();
                counts.bare_side = side == "0" ? 0 : positive(side);
            } else if (arg == "--tile-side") {
                counts.tile_side = positive(next());
            } else if (arg == "--receiver-side") {
                counts.receiver_side = positive(next());
            } else if (arg == "--n" || arg == "--K" || arg == "--g") {
                keys[arg.substr(2)] = std::to_string(positive(next()));
            } else if (arg == "--validate") {
                config.enable_validation = true;
            } else if (arg == "--per-hit") {
                counts.per_hit = true;
            } else if (arg == "--also-1080p") {
                also_1080p = true;
            } else if (arg == "--no-calibration") {
                calibration = false;
            } else if (arg == "-h" || arg == "--help") {
                std::printf(
                    "Usage: vk_caustic_check [--device N] [--out DIR] [--spp 512] [--bench-iters N] "
                    "[--n N] [--K K] [--g G] [--lamp-side N] [--bare-side N] [--tile-side N] [--receiver-side N] "
                    "[--validate] [--per-hit] [--no-calibration] [--also-1080p] SCENE WIDTH HEIGHT\n");
                return 0;
            } else if (arg.starts_with("-")) {
                throw std::invalid_argument("unknown option " + arg);
            } else {
                pos.push_back(arg);
            }
        }
        if (pos.size() != 3) {
            throw std::invalid_argument("expected SCENE WIDTH HEIGHT (see --help)");
        }
        const int w = positive(pos[1]), h = positive(pos[2]);
        if (uint64_t(w) * h > UINT32_MAX / 3u) {
            throw std::invalid_argument("image exceeds Flight's RGB indexing range");
        }
        if (also_1080p && 9LL * w != 16LL * h) {
            throw std::invalid_argument("--also-1080p requires a 16:9 camera");
        }
        std::filesystem::create_directories(dir);
        keys["out"] = dir;
        const auto rk = setup::make_read_keys(keys);
        setup::ReadFrame rf;
        const VkContext ctx(config);
        std::printf("device=%s validation=%d spp=%d jitter=0\n", ctx.features().device_name.c_str(),
                    config.enable_validation, spp);
        setup::build_read_frame(rf, pos[0], w, h, rk, false, true);
        if (!rf.frame || !rf.scene || !rf.complement) {
            throw std::runtime_error("Flight requires a solved frame with a complement");
        }
        const auto inputs = setup::make_read_inputs(rf, rk, false);
        const auto cpu_options = setup::make_read_options(rf, rk);
        Reader reader(rf.carrier(), inputs, cpu_options);
        Resources r(ctx);
        r.scene = upload_scene(ctx, *rf.scene, inputs.scene, &rf.carrier());
        const auto& info = r.scene.info;
        std::printf("sampling lamp_side=%d bare_side=%d tile_side=%d receiver_side=%d g=%d reps=1\n", counts.lamp_side,
                    counts.bare_side, counts.tile_side, counts.receiver_side, cpu_options.g);
        std::printf(
            "sources area_triangles=%u point=%u spot=%u directional=%u unfound=%d places=%zu nothing_turns=%d\n",
            info.area_light_count, info.point_lamp_count, info.spot_lamp_count, info.directional_lamp_count,
            rf.unfound != nullptr, rf.unfound ? rf.unfound->strength.size() : 0, rf.complement->nothing_turns);
        auto start = Clock::now();
        r.caustics = upload_unfound_caustics(ctx, *rf.scene, rf.carrier(), r.scene, reader, counts);
        const auto& t = r.caustics;
        std::printf(
            "T sheets=%llu beams=%llu samples=%u places=%u projected=%u per_hit=%d bytes=%llu build_upload_ms=%.3f\n",
            static_cast<unsigned long long>(t.sheets), static_cast<unsigned long long>(t.beams), t.sample_count,
            t.place_count, t.projected, t.per_hit, static_cast<unsigned long long>(t.vram_bytes), elapsed(start));
        start = Clock::now();
        r.field = upload_flight_field(ctx, *rf.scene, rf.carrier(), *inputs.scene, *inputs.solution, inputs.complement,
                                      r.scene, calibration && !t.empty() ? &reader : nullptr);
        std::printf("C calibrated=%u/%u field_build_upload_ms=%.3f\n", r.field.calibrated_count, r.field.total_patches,
                    elapsed(start));
        if (info.spot_lamp_count) {
            r.spot = r.raster.build_spot_shadow_maps(*rf.scene, r.scene, 512);
        }
        if (info.area_light_count) {
            r.mask = r.raster.build_cell_light_masks(r.scene);
        }
        FlightReaderGpu flight(ctx);
        bool passed = measure(r, flight, rf, reader, w, h, iters, spp, dir);
        if (also_1080p && w != 1920) {
            passed &= measure(r, flight, rf, reader, 1920, 1080, iters, spp, dir);
        }
        return passed ? 0 : 1;
    }
}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
