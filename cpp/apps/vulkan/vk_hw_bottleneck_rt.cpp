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

    uint32_t groups(uint32_t n) {
        return (n + 63u) / 64u;
    }
    double quantile(std::vector<double> v, double q = 0.5) {
        require(!v.empty(), "no timing samples");
        std::sort(v.begin(), v.end());
        return v.at(static_cast<size_t>(std::ceil(q * v.size())) - 1);
    }
    void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    template <class T> std::vector<T> download(const VkContext& ctx, const GpuBuffer& b, size_t n, size_t offset = 0) {
        std::vector<T> v(n);
        if (n)
            ctx.download_buffer(b, v.data(), sizeof(T) * n, offset);
        return v;
    }
    template <class T> void bind_compute(VkCommandBuffer cmd, const ComputePipeline& p, const T& pc) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.desc_set, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, compute, 0, sizeof(pc), &pc);
    }
    struct Resources {
        const VkContext& ctx;
        std::deque<GpuBuffer> buffers;
        std::deque<ComputePipeline> pipes;
        explicit Resources(const VkContext& c) : ctx(c) {}
        Resources(const Resources&) = delete;
        ~Resources() {
            for (auto& p : pipes)
                ctx.destroy_compute_pipeline(p);
            for (auto& b : buffers)
                ctx.destroy_buffer(b);
        }
        GpuBuffer& allocate(size_t bytes, VkBufferUsageFlags extra = 0) {
            auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra;
            return buffers.emplace_back(
                ctx.create_buffer(std::max(size_t(16), bytes), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        }
        template <class T> GpuBuffer& upload(const std::vector<T>& v) {
            auto& b = allocate(sizeof(T) * v.size());
            ctx.upload_buffer(b, v.data(), sizeof(T) * v.size());
            return b;
        }
        ComputePipeline& pipeline(const std::string& shader, uint32_t push, std::vector<VkDescriptorType> types,
                                  uint32_t mode = 0) {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (uint32_t i = 0; i < types.size(); i++)
                bindings.push_back({i, types[i], 1, compute, nullptr});
            VkSpecializationMapEntry entry{0, 0, sizeof(mode)};
            VkSpecializationInfo spec{1, &entry, sizeof(mode), &mode};
            return pipes.emplace_back(
                ctx.create_compute_pipeline(VkContext::shader_path(shader + ".spv"), bindings, push, &spec));
        }
        void descriptor(const ComputePipeline& p, uint32_t i, VkDescriptorType type, const void* next,
                        const VkDescriptorBufferInfo* b, const VkDescriptorImageInfo* image) const {
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = p.desc_set;
            w.dstBinding = i;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pNext = next;
            w.pBufferInfo = b;
            w.pImageInfo = image;
            vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
        }
        void buffer(const ComputePipeline& p, uint32_t i, const GpuBuffer& b) const {
            require(bool(b), "unbound storage buffer");
            VkDescriptorBufferInfo info{b.handle, 0, VK_WHOLE_SIZE};
            descriptor(p, i, ssbo, nullptr, &info, nullptr);
        }
        void tlas(const ComputePipeline& p, const AccelerationStructure& as) const {
            VkWriteDescriptorSetAccelerationStructureKHR w{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            w.accelerationStructureCount = 1;
            w.pAccelerationStructures = &as.handle;
            descriptor(p, 0, accel, &w, nullptr, nullptr);
        }
        void image(const ComputePipeline& p, uint32_t i, const GpuImage& img,
                   VkSampler sampler = VK_NULL_HANDLE) const {
            VkDescriptorImageInfo info{sampler, img.view, VK_IMAGE_LAYOUT_GENERAL};
            descriptor(p, i, sampler ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       nullptr, nullptr, &info);
        }
        double time_gpu(const std::function<void(VkCommandBuffer)>& record) const {
            auto prof = ctx.create_profiler(1);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                prof.reset(cmd);
                barrier(cmd);
                auto id = prof.begin(cmd, "elapsed", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                record(cmd);
                barrier(cmd);
                prof.end(cmd, id);
            });
            return prof.resolve()[0].milliseconds;
        }
    };
    struct FlightPush {
        GpuCamera camera;
        uint32_t g = 2, reps = 1, depth = 16, flags = 1u | (4u << 8);
        uint32_t lo, hi, spots, cells;
    };
    static_assert(sizeof(FlightPush) == 112);

    struct FlightProbe : Resources {
        AuditFrame& f;
        const Options& opt;
        FlightPush pc{};
        GpuBuffer& out = allocate(12 * pixels);
        GpuBuffer& stats = allocate(32);
        GpuBuffer& queue = allocate(12 * pixels);
        GpuBuffer& args = allocate(48, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        GpuBuffer& dummy = allocate(16);
        GpuBuffer& diag = allocate(size_t(pixels) * 12);
        uint32_t nx = 0, ny = 0;
        FlightProbe(AuditFrame& f, const Options& opt) : Resources(f.ctx), f(f), opt(opt) {
            pc.camera = f.camera;
            pc.lo = uint32_t(f.cpu.stream);
            pc.hi = uint32_t(f.cpu.stream >> 32);
            pc.spots = f.gpu.info.spot_lamp_count;
            pc.cells = f.mask.mask_buffer ? f.mask.cell_count : 0;
            if (pc.spots)
                pc.flags |= 4;
            if (pc.cells)
                pc.flags |= 8;
        }

        ComputePipeline& flight(const std::string& name) {
            auto& g = f.gpu;
            auto& h = f.field;
            std::vector<VkDescriptorType> types(36, ssbo);
            types[0] = accel;
            types[1] = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            types[26] = types[27] = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            auto& p = pipeline(name, sizeof(pc), types);
            tlas(p, g.scene_tlas);
            image(p, 1, f.vis.vis_image);
            const GpuBuffer* source[] = {&g.info_buf,
                                         &g.tri_meta,
                                         &g.materials,
                                         &g.textures,
                                         &g.texels,
                                         &g.srgb_lut,
                                         &g.rough_tables,
                                         &g.area_lights,
                                         &g.point_lamps,
                                         &g.spot_lamps,
                                         &g.directional_lamps,
                                         &g.sky_rgb,
                                         &g.cell_tri_offset,
                                         &h.cell_ranges,
                                         &h.patches,
                                         &h.tri_field_irradiance,
                                         &out,
                                         &stats,
                                         &h.grid_descs,
                                         &h.grid_voxel_ptr,
                                         &h.grid_patch_idx,
                                         &queue,
                                         &args,
                                         &f.spot.desc_buffer};
            for (uint32_t i = 0; i < std::size(source); ++i)
                buffer(p, i + 2, *source[i]);
            image(p, 26, f.spot.depth_all, f.spot.sampler);
            image(p, 27, f.spot.depth_opaque, f.spot.sampler);
            buffer(p, 28, pc.cells ? f.mask.mask_buffer : dummy);
            for (uint32_t i = 29; i < 36; i++)
                buffer(p, i, i == 32 ? diag : dummy);
            return p;
        }

        void dispatch(VkCommandBuffer cmd, const ComputePipeline& p, uint32_t x, uint32_t y = 1) const {
            bind_compute(cmd, p, pc);
            vkCmdDispatch(cmd, x, y, 1);
            barrier(cmd);
        }
        void clear(VkCommandBuffer cmd) const {
            vkCmdFillBuffer(cmd, stats.handle, 0, 32, 0);
            barrier(cmd);
        }
        // Freeze a genuine pass-1 queue, including any fallbacks from alpha and metal.
        std::vector<uint32_t> classify() {
            auto& diffuse = flight("flight_diffuse.comp");
            auto& alpha = flight("flight_wf_alpha.comp");
            auto& metal = flight("flight_wf_metal.comp");
            auto& prep = flight("flight_prepare_indirect.comp");
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                clear(cmd);
                dispatch(cmd, diffuse, width / 8, height / 8);
                bind_compute(cmd, prep, uint32_t(0));
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier(cmd);
                bind_compute(cmd, alpha, pc);
                vkCmdDispatchIndirect(cmd, args.handle, 0);
                barrier(cmd);
                bind_compute(cmd, metal, pc);
                vkCmdDispatchIndirect(cmd, args.handle, 12);
                barrier(cmd);
                bind_compute(cmd, prep, uint32_t(1));
                vkCmdDispatch(cmd, 1, 1, 1);
                barrier(cmd);
            });
            return download<uint32_t>(ctx, stats, 8);
        }

        void clocks(const char* label, const std::string& stage) {
            if (!ctx.has_shader_clock()) {
                std::printf("CLOCK %s unavailable\n", label);
                return;
            }
            auto& p = flight("clock_" + stage);
            auto record = [&](VkCommandBuffer cmd) {
                if (stage == "DIFFUSE")
                    clear(cmd);
                dispatch(cmd, p, nx, ny);
            };
            // Use the same dispatch for timestamps and device-clock spans.
            double ms = 0;
            auto until = Clock::now() + std::chrono::milliseconds(80);
            do {
                ms = time_gpu(record);
            } while (Clock::now() < until);
            std::vector<double> p50, p90, p99, longest, ratios, spans, tail;
            for (int j = 0; j < opt.trials; ++j) {
                ms = time_gpu(record);
                auto stamps = download<uint64_t>(ctx, diag, 2 * nx * ny);
                std::vector<double> elapsed;
                uint64_t start = UINT64_MAX, end = 0;
                std::vector<uint64_t> finishes;
                for (size_t i = 0; i < stamps.size(); i += 2) {
                    require(stamps[i + 1] > stamps[i], "invalid workgroup clock sample");
                    elapsed.push_back(double(stamps[i + 1] - stamps[i]));
                    start = std::min(start, stamps[i]);
                    end = std::max(end, stamps[i + 1]);
                    finishes.push_back(stamps[i + 1]);
                }
                std::sort(finishes.begin(), finishes.end());
                p50.push_back(quantile(elapsed));
                p90.push_back(quantile(elapsed, 0.9));
                p99.push_back(quantile(elapsed, 0.99));
                longest.push_back(quantile(elapsed, 1.0));
                ratios.push_back(longest.back() / p50.back());
                spans.push_back(double(end - start));
                tail.push_back(double(end - finishes[std::ceil(0.90 * finishes.size()) - 1]) / double(end - start));
            }
            std::printf(
                "CLOCK %s wg=%u p50=%.0f p90=%.0f p99=%.0f max=%.0f ratio=%.4f span=%.0f tail90=%.5f last_ms=%.6f\n",
                label, nx * ny, quantile(p50), quantile(p90), quantile(p99), quantile(longest), quantile(ratios),
                quantile(spans), quantile(tail), ms);
        }
        struct Work {
            std::vector<uint32_t> active;
            uint64_t visits = 0, slots = 0, issued = 0;
            uint32_t longest = 0;
        };

        Work measure(const std::string& stage, const char* label, uint32_t count) {
            if (count == 0) {
                std::printf("EMPTY %s\n", label);
                return {};
            }
            nx = stage == "DIFFUSE" ? width / 8 : groups(count);
            ny = stage == "DIFFUSE" ? height / 8 : 1u;
            clocks(label, stage);
            auto& p = flight("hw_" + stage);
            uint32_t warps = 2 * nx * ny;
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                if (stage == "DIFFUSE")
                    clear(cmd);
                vkCmdFillBuffer(cmd, diag.handle, 0, warps * 64 * 4, 0);
                barrier(cmd);
                dispatch(cmd, p, nx, ny);
            });
            auto words = download<uint32_t>(ctx, diag, warps * 96);
            Work w;
            std::array<uint64_t, 17> lanes{}, live{}, depth{}, groups_at_depth{};
            std::vector<double> ratios;
            uint64_t ballots = 0;
            for (uint32_t i = 0; i < warps; i++) {
                const auto* r = &words[i * 64];
                for (uint32_t j = 0; j <= 16; ++j) {
                    lanes[j] += r[j];
                    live[j] += r[j] != 0;
                    groups_at_depth[j] += r[23 + j];
                    depth[j] += r[40 + j];
                }
                w.visits += r[17];
                w.slots += 32 * r[18];
                w.longest = std::max(w.longest, r[18]);
                if (r[17])
                    ratios.push_back(std::bit_cast<float>(r[20]));
                w.issued += 32 * r[21];
                ballots += r[22];
            }
            require(w.visits && w.visits == ballots &&
                        w.visits == std::accumulate(depth.begin(), depth.end(), uint64_t(0)),
                    "dynamic subgroup ballots disagree with visits");
            w.active.resize(w.longest + 1);
            for (size_t i = warps * 64; i < words.size(); ++i) {
                require(words[i] <= w.longest, "lane count outside warp maximum");
                for (uint32_t j = 0; j < words[i]; ++j)
                    ++w.active[j];
            }
            std::printf("WARP %s n=%u warps=%zu max=%u visits=%llu slots=%llu issued=%llu ratio=%.5f "
                        "meanRatio=%.5f p99Ratio=%.5f maxRatio=%.5f\n",
                        label, count, ratios.size(), w.longest, (unsigned long long)w.visits,
                        (unsigned long long)w.slots, (unsigned long long)w.issued, double(w.slots) / w.visits,
                        std::accumulate(ratios.begin(), ratios.end(), 0.0) / ratios.size(), quantile(ratios, 0.99),
                        quantile(ratios, 1.0));
            for (uint32_t j = 0; j <= 16; ++j) {
                require(lanes[j] == (j < w.active.size() ? w.active[j] : 0), "serial ballot mismatch");
                std::printf("LANE %s %u %llu %llu %.5f %.5f %llu %llu %.5f\n", label, j, (unsigned long long)lanes[j],
                            (unsigned long long)live[j], live[j] ? lanes[j] / (32.0 * live[j]) : 0,
                            double(live[j]) / sm_count, (unsigned long long)depth[j],
                            (unsigned long long)groups_at_depth[j],
                            groups_at_depth[j] ? depth[j] / (32.0 * groups_at_depth[j]) : 0);
            }
            if (!opt.dump.empty()) {
                std::vector<int32_t> raw(words.begin(), words.end());
                write_npy(opt.dump + "_" + label + "_warps.npy", raw);
            }
            return w;
        }

        void set_count(uint32_t n) const {
            ctx.upload_buffer(stats, &n, 4, 16);
            uint32_t x = groups(n);
            ctx.upload_buffer(args, &x, 4, 24);
        }

        void audit(const GpuReadResult& ref) {
            measure("DIFFUSE", "diffuse", pixels);
            auto counts = classify();
            require(counts[3] == ref.metal_pixels && counts[4] == ref.sharp_pixels, "queue size changed");
            measure("METAL", "metal", counts[3]);
            if (!counts[4]) {
                // A zero-count indirect dispatch cannot test SSBO traffic. Also
                // exercise 64 real centre pixels without labelling them sharp.
                std::vector<uint32_t> ids(64);
                std::iota(ids.begin(), ids.end(), pixels / 2 + width / 2 - 32);
                ctx.upload_buffer(queue, ids.data(), ids.size() * 4, 2 * pixels * 4);
                counts[4] = 64;
                set_count(counts[4]);
                std::printf("CANARY empty sharp queue, replaying 64 centre pixels\n");
            }
            for (bool legacy : {true, false}) {
                const char* label = legacy ? "s4" : "tg_p25";
                if (legacy)
                    pc.flags |= 16;
                else
                    pc.flags &= ~16u;
                if (counts[5] && counts[5] != counts[4]) {
                    set_count(counts[5]);
                    measure("SHARP", legacy ? "primary_s4" : "primary_tg", counts[5]);
                    set_count(counts[4]);
                }
                auto work = measure("SHARP", label, counts[4]);
                require(work.active.front() == counts[4], "Q2 primary count mismatch");
            }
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
        FlightProbe(f, o).audit(ref);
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
