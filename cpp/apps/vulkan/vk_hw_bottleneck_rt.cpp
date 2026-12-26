// Headless RT bottleneck experiments. Use --sync-validation separately from timing.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/geometry/box_index.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"
#include "../../src/frontend/formula/formula_tau.hpp"
#include "../common/read_frame.hpp"

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using Ray = bolt::detail::TauRay;
    using Clock = std::chrono::steady_clock;
    constexpr uint32_t width = 1920, height = 1080, pixels = width * height;
    constexpr uint32_t sm_count = 82;
    constexpr auto ssbo = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto accel = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;

    struct Options {
        int device = 2, n = 8, k = 4, trials = 7;
        std::string scene, dump;
        bool validation = false, clock = true;
    };

    void require(bool ok, const char* message) {
        if (!ok)
            throw std::runtime_error(message);
    }

    Options parse(int argc, char** argv) {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                require(++i < argc, "missing option value");
                return argv[i];
            };
            if (a == "--n")
                o.n = std::stoi(next());
            else if (a == "--K")
                o.k = std::stoi(next());
            else if (a == "--device")
                o.device = std::stoi(next());
            else if (a == "--trials")
                o.trials = std::stoi(next());
            else if (a == "--dump")
                o.dump = next();
            else if (a == "--no-clock")
                o.clock = false;
            else if (a == "--sync-validation")
                o.validation = true;
            else if (!a.starts_with("-") && o.scene.empty())
                o.scene = a;
            else
                throw std::invalid_argument("unknown argument " + a);
        }
        require(!o.scene.empty() && o.n > 0 && o.k > 0 && o.trials > 0 && o.device >= 0,
                "usage: vk_hw_bottleneck_rt [--device N] [--n N] [--K K] [--trials N] "
                "[--dump PREFIX] [--sync-validation] [--no-clock] SCENE");
        return o;
    }

    void describe(const VkContext& ctx) {
        const auto& f = ctx.features();
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device(), &n, families.data());
        std::printf("GPU %s driver=%s subgroup=%u clock=%d period_ns=%.2f primary=%u async=%u\n", f.device_name.c_str(),
                    f.driver_info.c_str(), f.subgroup_size, ctx.has_shader_clock(), f.timestamp_period_ns,
                    ctx.queue_family(), ctx.async_queue_family());
        for (uint32_t i = 0; i < n; ++i) {
            auto q = families[i];
            std::printf("FAMILY %u queues=%u flags=%x bits=%u\n", i, q.queueCount, q.queueFlags, q.timestampValidBits);
            if (i == ctx.queue_family() || i == ctx.async_queue_family())
                require(q.timestampValidBits == 64, "64-bit timestamps required for this benchmark");
        }
        require(f.subgroup_size == 32, "this audit requires 32-lane subgroups");
    }

    // Capture the real batches during frame construction, then leave the CPU path
    // in charge of solving. Copy only data used by the ordered intersection pass.
    struct TauCapture final : bolt::detail::TauTracer {
        struct Batch {
            Vec3 origin;
            std::vector<Piece> pieces;
            std::vector<Ray> rays;
        };
        std::mutex lock;
        std::vector<Batch> batches;
        bool trace(const Scene&, Vec3 origin, const std::vector<Piece>& pieces, const bolt::detail::TauTree&,
                   std::span<const Ray> rays, bolt::detail::TauHits&) override {
            Batch batch{origin, pieces, {}};
            for (const auto& ray : rays)
                if (ray.t_max > ray.t_min)
                    batch.rays.push_back(ray);
            if (!batch.rays.empty()) {
                std::lock_guard guard(lock);
                batches.push_back(std::move(batch));
            }
            return false;
        }
    };

    struct AuditFrame {
        const VkContext& ctx;
        setup::ReadFrame cpu;
        std::shared_ptr<TauCapture> tau = std::make_shared<TauCapture>();
        RasterizerGpu raster;
        GpuScene gpu;
        GpuFlightField field;
        GpuVisibilityBuffer vis;
        GpuSpotShadowMaps spot;
        GpuCellLightMask mask;
        GpuCamera camera{};
        GpuReadOptions read;
        explicit AuditFrame(const VkContext& ctx) : ctx(ctx), raster(ctx) {}
        void prepare(const Options& o) {
            auto keys = setup::make_read_keys({{"reader", "flight"},
                                               {"read", "lookup"},
                                               {"g", "2"},
                                               {"reps", "1"},
                                               {"n", std::to_string(o.n)},
                                               {"K", std::to_string(o.k)}});
            bolt::detail::register_tau_tracer(tau);
            try {
                setup::build_read_frame(cpu, o.scene, width, height, keys, false, true);
            } catch (...) {
                bolt::detail::unregister_tau_tracer();
                throw;
            }
            bolt::detail::unregister_tau_tracer();
            auto& scene = cpu.frame->scene();
            gpu = upload_scene(ctx, *cpu.scene, &scene, &cpu.carrier());
            field = upload_flight_field(ctx, *cpu.scene, cpu.carrier(), scene, cpu.frame->solution(),
                                        cpu.complement.get(), gpu);
            vis = raster.create_visibility_buffer(width, height);
            camera = make_gpu_camera(cpu.scene->camera, gpu.info.scene_radius);
            raster.render_camera_visibility(gpu, camera, vis);
            auto lamps = gpu.info.spot_lamp_count;
            spot = raster.create_spot_shadow_maps(std::max(1u, lamps), lamps ? 512 : 4);
            if (lamps) {
                raster.render_spot_shadow_maps(*cpu.scene, gpu, spot);
                read.spot_shadow_maps = &spot;
            }
            mask = raster.build_cell_light_masks(gpu);
            read.cell_light_mask = &mask;
            read.stream = cpu.stream;
            size_t rays = 0;
            for (auto& b : tau->batches)
                rays += b.rays.size();
            std::printf("SCENE %s n=%d K=%d triangles=%u regions=%u batches=%zu rays=%zu stream=%llu\n",
                        o.scene.c_str(), o.n, o.k, gpu.info.triangle_count, gpu.info.region_face_count,
                        tau->batches.size(), rays, static_cast<unsigned long long>(cpu.stream));
        }
        ~AuditFrame() {
            raster.destroy_cell_light_mask(mask);
            raster.destroy_spot_shadow_maps(spot);
            raster.destroy_visibility_buffer(vis);
            destroy_flight_field(ctx, field);
            destroy_scene(ctx, gpu);
        }
    };

    void run(AuditFrame& f, const Options& o) {
        FlightReaderGpu reader(f.ctx);
        auto ref = reader.read(f.gpu, f.camera, f.vis, f.field, f.read);
        for (float v : ref.rgb)
            require(std::isfinite(v) && v >= 0, "invalid reference RGB");
        std::printf("REFERENCE pixels=%zu mean=%.10f alpha=%llu metal=%llu sharp=%llu fallback=%llu trials=%d\n",
                    ref.rgb.size() / 3, std::accumulate(ref.rgb.begin(), ref.rgb.end(), 0.0) / ref.rgb.size(),
                    (unsigned long long)ref.alpha_pixels, (unsigned long long)ref.metal_pixels,
                    (unsigned long long)ref.sharp_pixels, (unsigned long long)ref.sharp_fallback_pixels, o.trials);
    }
}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const auto o = parse(argc, argv);
    if (o.validation) {
        setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        setenv("VK_LAYER_ENABLES", "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", 1);
    }
    bolt::vk::VkContext ctx({o.device, o.validation, true, true, o.clock});
    describe(ctx);
    AuditFrame f(ctx);
    f.prepare(o);
    run(f, o);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vk_hw_bottleneck_rt: %s\n", e.what());
    return 1;
}
