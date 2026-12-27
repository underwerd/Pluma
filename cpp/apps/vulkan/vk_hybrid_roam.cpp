// Persistent Vulkan renderer for tools/vk_web_roam. One full-state ASCII request
// per frame, followed by a JSON timing line and tightly packed RGB8 on stdout.
// Scene assembly is amortized across sessions with vk_snapshot_replay.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include <sys/stat.h>
#include <unistd.h>

#include "bolt/scene/scenes.hpp"
#include "bolt/vulkan/hybrid_denoiser.hpp"
#include "bolt/vulkan/hybrid_dynamic_actor.hpp"
#include "bolt/vulkan/hybrid_restir_di.hpp"
#include "bolt/vulkan/pathtrace_gpu.hpp"
#include "bolt/vulkan/snapshot_gpu.hpp"
#include "hybrid_frame_helpers.hpp"
#include "roam_present.hpp"

namespace bolt::vk::roam {

    namespace fs = std::filesystem;
    using Clock = std::chrono::steady_clock;
    using Triple = std::array<float, 3>;

    struct Lens {
        Triple eye{};
        float yaw = 0, pitch = 0, roll = 0, fov = 70;
        bool operator==(const Lens&) const = default;

        GpuCamera camera(int w, int h, float radius) const {
            const Vec3 origin{eye[0], eye[1], eye[2]};
            const Vec3 direction{std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
            auto c = look_at(origin, origin + direction, fov, w, h);
            auto original = c.right;
            c.right = std::cos(roll) * original + std::sin(roll) * c.up;
            c.up = std::cos(roll) * c.up - std::sin(roll) * original;
            return make_gpu_camera(c, radius);
        }

        bool jump(const Lens& last) const {
            float distance2 = 0;
            for (int i = 0; i < 3; ++i) {
                const float delta = eye[i] - last.eye[i];
                distance2 += delta * delta;
            }
            return distance2 > .45f * .45f || std::abs(fov - last.fov) > 8 || std::cos(yaw - last.yaw) < .97f ||
                   std::abs(pitch - last.pitch) > .25f || std::cos(roll - last.roll) < .97f;
        }
    };

    struct Lighting {
        float scale = 1, key = 0;
        Triple position{};
        bool operator==(const Lighting&) const = default;
        GpuPointLamp point() const {
            return {{position[0], position[1], position[2]}, 0, {key, .81f * key, .58f * key}, 0};
        }
    };

    struct Request {
        std::string scene;
        uint32_t width = 0, height = 0, left = 0, right = 0, rounds = 2;
        float split = 1, exposure = 0;
        Lens lens;
        Lighting light;
        ActorPose pose;
        bool actor = false, use_restir = false, reset = false;

        bool uses(Mode mode) const { return (split > 0 && left == mode) || (split < 1 && right == mode); }
        bool room() const { return uses(Hybrid) || uses(Raw) || uses(Normal) || uses(Albedo); }
        bool di() const { return uses(Restir) || (room() && use_restir); }
    };

    Request parse(const std::string& line) {
        Request r;
        auto& c = r.lens;
        auto& l = r.light;
        auto& a = r.pose;
        std::istringstream in(line);
        std::string extra;
        if (!(in >> r.scene >> r.width >> r.height >> r.left >> r.right >> r.split >> r.exposure >> r.rounds >>
              r.use_restir >> r.reset >> c.eye[0] >> c.eye[1] >> c.eye[2] >> c.yaw >> c.pitch >> c.roll >> c.fov >>
              l.scale >> l.key >> l.position[0] >> l.position[1] >> l.position[2] >> r.actor >> a.x >> a.z >> a.yaw >>
              a.phase) ||
            (in >> extra))
            throw std::invalid_argument("malformed frame request");
        if (r.scene != "workshop" && r.scene != "reading_room" && r.scene != "enclosure" && r.scene != "blog_spheres")
            throw std::invalid_argument("unknown room");
        if (r.width < 64 || r.height < 36 || r.width > 1920 || r.height > 1080 || r.width % 4 || r.left > Albedo ||
            r.right > Albedo || r.rounds < 1 || r.rounds > 6 ||
            !(r.split >= 0 && r.split <= 1 && std::abs(r.exposure) <= 8 && c.fov >= 25 && c.fov <= 120 &&
              std::abs(c.pitch) < 1.56f && l.scale >= 0 && l.scale <= 8 && l.key >= 0 && l.key <= 16))
            throw std::invalid_argument("frame dimensions or controls outside supported range");
        for (float x : {c.eye[0], c.eye[1], c.eye[2], c.yaw, c.roll, l.position[0], l.position[1], l.position[2], a.x,
                        a.z, a.yaw, a.phase})
            if (!(std::abs(x) <= 1000))
                throw std::invalid_argument("invalid pose");
        a.scale = r.scene == "workshop" ? .64f : .71f;
        a.breadth = r.scene == "workshop" ? .68f : 1.0f;
        return r;
    }

    struct Timings {
        double solve = 0, patch = 0, vis = 0, flight = 0, restir = 0, actor = 0, refit = 0, bridge = 0, denoise = 0,
               pt = 0, present = 0;
        uint64_t spp = 0, invalid_paths = 0;
        bool reset = false, pt_reset = false;

        std::string json(uint64_t frame, uint32_t bad, double cpu_ms) const {
            const double total = solve + patch + vis + flight + restir + actor + bridge + denoise + pt + present;
            std::ostringstream out;
            out << std::fixed << std::setprecision(5) << "{\"frame\":" << frame << ",\"total_ms\":" << total
                << ",\"gpu_fps\":" << (total > 0 ? 1000.0 / total : 0.0) << ",\"host_ms\":" << cpu_ms
                << ",\"u8_solve_ms\":" << solve + patch << ",\"patch_ms\":" << patch
                << ",\"gbuffer_flight_ms\":" << vis + flight << ",\"vis_ms\":" << vis << ",\"flight_ms\":" << flight
                << ",\"restir_ms\":" << restir << ",\"actor_ms\":" << actor + bridge << ",\"blas_refit_ms\":" << refit
                << ",\"bridge_ms\":" << bridge << ",\"denoiser_ms\":" << denoise << ",\"pt_ms\":" << pt
                << ",\"present_ms\":" << present << ",\"pt_spp\":" << spp << ",\"invalid_pixels\":" << bad
                << ",\"invalid_paths\":" << invalid_paths << ",\"reset\":" << reset << ",\"pt_reset\":" << pt_reset
                << "}\n";
            return out.str();
        }
    };

    struct World {
        std::string name;
        SnapshotGpu gpu;
        std::unique_ptr<GpuU8OperatorAssets> assets;
        std::unique_ptr<AmortizedSolverGpu> solver;
        GpuScene live;  // borrowed geometry, mutable emitter bindings from the solver
        std::unique_ptr<PathtraceGpu> trace;
        uint32_t key_index = 0;

        World(const VkContext& ctx, const fs::path& dir, const std::string& scene) : name(scene), gpu(ctx) {
            auto s = load_snapshot(dir / (name + ".snapshot"));
            if (s.name != name)
                throw std::runtime_error("snapshot name mismatch");
            // Reserve a nonzero ReSTIR proposal for a mobile point lamp. Its direct
            // energy can be varied without mutating the offline scene snapshot.
            key_index = s.info.point_lamp_count++;
            s.points.push_back(Lighting{1, 1, {0, 1.7f, 0}}.point());
            upload_snapshot(gpu, s, SnapshotStage::Solve, true);
            {
                SnapshotGpu read(ctx);
                upload_snapshot(read, s, SnapshotStage::Read, true);
                std::swap(gpu.scene, read.scene);
                std::swap(gpu.field, read.field);
            }
            assets = std::make_unique<GpuU8OperatorAssets>(ctx, gpu.assets, gpu.links);
            // A black frame has no indirect field left to rescale. Cache the
            // single unit response so restoring the gain while paused does
            // not leave a partially solved frame on screen.
            constexpr uint32_t unit_rounds = 64;
            solver = std::make_unique<AmortizedSolverGpu>(*assets, 1, collect_sources(s.source, s.laid_in),
                                                          unit_rounds);
            std::cerr << "Roam unit light cache " << solver->response_bytes() << " bytes\n";
            solver->step_frame(unit_rounds, DynamicLightScale{{Colour{1, 1, 1}}, false}, true);
            (void)solver->last_timing();
            solver->attach_flight(s.transport, gpu.scene, gpu.field);
            live = gpu.scene;
            const auto& lit = solver->flight_scene();
            live.info_buf = lit.info_buf;
            live.materials = lit.materials;
            live.point_lamps = lit.point_lamps;
            live.spot_lamps = lit.spot_lamps;
            live.directional_lamps = lit.directional_lamps;
            live.sky_rgb = lit.sky_rgb;
            trace = std::make_unique<PathtraceGpu>(ctx, live);
        }

        void key_light(const Lighting& light) const {
            auto key = light.point();
            for (auto& e : key.intensity)
                e *= light.scale;
            gpu.ctx.immediate_submit([&](VkCommandBuffer cmd) {
                vkCmdUpdateBuffer(cmd, live.point_lamps.handle, key_index * sizeof(key), sizeof(key), &key);
                const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                              VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
            });
        }
    };

    struct Visibility {
        const RasterizerGpu& raster;
        GpuVisibilityBuffer vis{};
        GpuCellLightMask mask{};
        ~Visibility() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_visibility_buffer(vis);
        }
    };

    struct Targets {
        Visibility target;
        std::unique_ptr<HybridRestirDiGpu> restir;
        std::unique_ptr<HybridDynamicActorGpu> actor;
        std::unique_ptr<BridgePass> bridge;
        GpuReadOptions options;

        Targets(const VkContext& ctx, World& world, const RasterizerGpu& raster, FlightReaderGpu& reader,
                const GpuCamera& camera, uint32_t exact_lamp_budget)
            : target{raster} {
            auto& vis = target.vis;
            auto& solver = *world.solver;
            vis = raster.create_visibility_buffer(camera.width, camera.height);
            target.mask = raster.build_cell_light_masks(world.live);
            options.g = 1;
            options.download_rgb = false;
            options.use_spot_shadow_cull = false;
            options.cell_light_mask = &target.mask;
            auto n = world.live.info.area_light_count;
            options.use_cell_light_mask = n > 0 && n <= 64;
            // Evaluate up to two analytical lamps separately from area-light
            // reservoirs, including the optional draggable lamp.
            restir = std::make_unique<HybridRestirDiGpu>(ctx, world.gpu.scene, vis, exact_lamp_budget);

            // Bake the actor's static probes once at unit room gain without the
            // mobile lamp. Moving illumination uses the live direct/shadow pass.
            solver.step_frame(2, DynamicLightScale{{Colour{1, 1, 1}}});
            (void)solver.last_timing();
            world.key_light(Lighting{});
            raster.render_camera_visibility(world.live, camera, vis);
            reader.read(world.live, camera, vis, solver.flight_field(), options);
            actor = std::make_unique<HybridDynamicActorGpu>(ctx, world.live, vis);
            actor->bind_flight(solver.flight_field(), reader.output_rgb_buffer(), 32);
            bridge = std::make_unique<BridgePass>(ctx, camera.width, camera.height);
        }
    };

    class Engine {
    public:
        Engine(const VkContext& ctx, const fs::path& dir, uint32_t pt_batch, uint64_t pt_stream,
               uint32_t exact_lamp_budget)
            : ctx_(ctx), dir_(dir), presenter_(ctx), raster_(ctx), reader_(ctx), denoiser_(ctx), pt_batch_(pt_batch),
              exact_lamp_budget_(exact_lamp_budget) {
            pt_options_.stream = pt_stream;
        }

        void frame(const Request& r, FILE* output, int rgb_fd) {
            const auto start = Clock::now();
            const bool changed = !world_ || world_->name != r.scene;
            if (changed) {
                targets_.reset();
                world_.reset();
                world_ = std::make_unique<World>(ctx_, dir_, r.scene);
            }
            auto& w = *world_;
            const auto cam = r.lens.camera(r.width, r.height, w.live.info.scene_radius);
            const bool rebuild = !targets_ || r.width != previous_.width || r.height != previous_.height;
            if (rebuild) {
                targets_.reset();
                targets_ = std::make_unique<Targets>(ctx_, w, raster_, reader_, cam, exact_lamp_budget_);
            }
            auto& view = *targets_;
            Timings t;
            const bool relight = rebuild || r.light != previous_.light;
            const bool cut = r.reset || relight || r.lens.jump(previous_.lens);
            t.reset = cut || !previous_.room() || previous_.actor != r.actor || previous_.use_restir != r.use_restir;
            if (r.room() || relight) {
                const float g = r.light.scale;
                w.solver->step_frame(r.rounds, DynamicLightScale{{Colour{g, g, g}}});
                auto time = w.solver->last_timing();
                t.solve = time.solve_step_gpu_ms;
                t.patch = time.patch_update_gpu_ms;
            }
            if (relight) {
                w.key_light(r.light);
                view.restir->update_point_lamp(w.key_index, r.light.point());
                if (w.live.info.sky_width && (rebuild || r.light.scale != previous_.light.scale))
                    w.trace->refresh_light_cdfs();
            }

            std::array<GpuBuffer, 6> inputs{};
            if (r.room() || r.di()) {
                const auto j = halton_jitter(frame_ + 1);
                const auto clip = jitter_visibility_camera(cam, j);
                auto& vis = view.target.vis;
                t.vis = raster_.render_camera_visibility(w.live, clip, vis);
                if (r.di()) {
                    HybridRestirOptions di;
                    di.light_scale = r.light.scale;
                    di.seed = 11 + uint32_t(frame_);
                    di.reset_history = cut || !previous_.di();
                    t.restir = view.restir->render(clip, di).total_ms;
                    inputs[Restir] = view.restir->direct_rgb();
                }
                if (r.room()) {
                    auto opt = view.options;
                    opt.stream = 11 + frame_ * 131;
                    opt.primary_direct = r.use_restir ? &view.restir->direct_rgb() : nullptr;
                    const auto read =
                        reader_.read(w.live, jitter_flight_camera(cam, j), vis, w.solver->flight_field(), opt);
                    t.flight = read.flight_gpu_ms;
                    inputs[Raw] = reader_.output_rgb_buffer();
                    if (r.actor) {
                        for (const auto& scope : view.actor->render(clip, r.pose, t.reset, r.light.scale)) {
                            if (scope.name == "total_dynamic_actor_overhead_ms")
                                t.actor = scope.milliseconds;
                            if (scope.name == "blas_refit_ms")
                                t.refit = scope.milliseconds;
                        }
                        t.bridge = view.bridge->run(view.actor->output(), view.actor->motion());
                        inputs[Raw] = view.bridge->rgb_buf;
                    }
                    HybridDenoiserInput in{w.live,
                                           vis,
                                           inputs[Raw],
                                           cam,
                                           t.reset ? cam : last_cam_,
                                           j,
                                           t.reset ? j : last_jitter_,
                                           r.actor ? &view.bridge->motion_buf : nullptr};
                    HybridDenoiserOptions options;
                    options.reset_history = t.reset;
                    t.denoise = denoiser_.run(in, options).total_ms();
                    auto buffers = denoiser_.buffers();
                    inputs[Hybrid] = buffers.rgba;
                    inputs[Normal] = buffers.normal_depth;
                    inputs[Albedo] = buffers.albedo_rough;
                    last_cam_ = cam;
                    last_jitter_ = j;
                }
            }
            if (r.uses(Pathtrace)) {
                t.pt_reset = cut || !previous_.uses(Pathtrace) || previous_.lens != r.lens;
                const auto step = w.trace->step_progressive(cam, pt_batch_, t.pt_reset, pt_options_);
                t.pt = step.batch_gpu_ms;
                t.spp = step.spp_completed;
                t.invalid_paths = step.shader_nan_samples;
                inputs[Pathtrace] = w.trace->accum_buffer();
            }
            const Display d{r.width,
                            r.height,
                            r.left,
                            r.right,
                            uint32_t(std::lround(r.width * r.split)),
                            std::exp2(r.exposure),
                            t.spp ? 1.f / float(t.spp) : 0.f,
                            uint32_t(r.actor && (r.uses(Normal) || r.uses(Albedo))),
                            r.pose.transform(),
                            {r.lens.eye[0], r.lens.eye[1], r.lens.eye[2], 1.f}};
            t.present = presenter_.capture(d, inputs, view.actor->curr_verts(), view.target.vis.vis_image.view);
            previous_ = r;
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const auto header = t.json(++frame_, presenter_.invalid(), ms);
            const size_t bytes = 3ull * r.width * r.height;
            // Optional single-slot shared frame. The following header publishes
            // the contents. The parent copies them before requesting a new frame.
            if (rgb_fd >= 0) {
                for (size_t done = 0; done < bytes;) {
                    const auto n = pwrite(rgb_fd, presenter_.pixels() + done, bytes - done, done);
                    if (n < 0 && errno == EINTR)
                        continue;
                    if (n <= 0)
                        throw std::runtime_error("shared frame write failed");
                    done += static_cast<size_t>(n);
                }
            }
            if (std::fwrite(header.data(), 1, header.size(), output) != header.size() ||
                (rgb_fd < 0 && std::fwrite(presenter_.pixels(), 1, bytes, output) != bytes) || std::fflush(output))
                throw std::runtime_error("frame stream closed");
        }

    private:
        const VkContext& ctx_;
        fs::path dir_;
        Presenter presenter_;
        RasterizerGpu raster_;
        FlightReaderGpu reader_;
        HybridDenoiserGpu denoiser_;
        std::unique_ptr<World> world_;
        std::unique_ptr<Targets> targets_;
        Request previous_;
        GpuCamera last_cam_{};
        PixelJitter last_jitter_{};
        uint64_t frame_ = 0;
        const uint32_t pt_batch_;
        const uint32_t exact_lamp_budget_;
        PathTraceOptions pt_options_{};
    };

}  // namespace bolt::vk::roam

int main(int argc, char** argv) try {
    using namespace bolt::vk;
    using namespace bolt::vk::roam;
    ContextConfig config;
    config.device_index = 0;
    int rgb_fd = -1;
    int pt_batch = 1;
    uint32_t exact_lamp_budget = 2;
    uint64_t pt_stream = 0;
    std::filesystem::path dir = std::filesystem::path(BOLT_OUT_DIR) / "roam-cache";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc)
            config.device_index = std::stoi(argv[++i]);
        else if (arg == "--validation")
            config.enable_validation = true;
        else if (arg == "--sample-all-lamps")
            exact_lamp_budget = 0;
        else if (arg == "--pt-batch" && i + 1 < argc)
            pt_batch = std::stoi(argv[++i]);
        else if (arg == "--pt-stream" && i + 1 < argc)
            pt_stream = std::stoull(argv[++i]);
        else if (arg == "--rgb-fd" && i + 1 < argc) {
            rgb_fd = std::stoi(argv[++i]);
            struct stat st {};
            if (rgb_fd < 3 || fstat(rgb_fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 1920 * 1080 * 3)
                throw std::invalid_argument("expected a shared 1080p RGB frame descriptor");
        } else if (arg == "--cache-dir" && i + 1 < argc)
            dir = argv[++i];
        else if (arg == "--help") {
            std::puts("vk_hybrid_roam [--device N] [--validation] [--cache-dir DIR] [--rgb-fd FD]\n"
                      "               [--pt-batch 1..16] [--pt-stream N] [--sample-all-lamps]\n"
                      "Run tools/vk_web_roam/server.py for the browser UI and automatic snapshot setup.");
            return 0;
        } else
            throw std::invalid_argument("invalid option " + arg);
    }
    if (pt_batch < 1 || pt_batch > 16)
        throw std::invalid_argument("expected 1 to 16 PT samples per frame");
    if (config.device_index < 0)
        throw std::invalid_argument("expected nonnegative device index");
    if (config.enable_validation) {
        setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        setenv("VK_LAYER_ENABLES", "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", 1);
    }
    // The existing Vulkan tools may print setup diagnostics to stdout. Route
    // those to stderr and reserve the original pipe for framed output only.
    std::unique_ptr<FILE, decltype(&std::fclose)> output(fdopen(dup(STDOUT_FILENO), "wb"), std::fclose);
    if (!output || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        throw std::runtime_error("cannot open frame stream");
    VkContext ctx(config);
    std::cerr << "Roam GPU " << config.device_index << " " << ctx.features().device_name << "\n";
    Engine engine(ctx, dir, static_cast<uint32_t>(pt_batch), pt_stream, exact_lamp_budget);
    std::string line;
    while (std::getline(std::cin, line))
        engine.frame(parse(line), output.get(), rgb_fd);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "vk_hybrid_roam: " << e.what() << "\n";
    return 1;
}
