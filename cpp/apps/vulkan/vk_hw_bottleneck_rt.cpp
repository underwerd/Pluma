// Headless RT bottleneck experiments. Use --sync-validation separately from timing.
#include <thread>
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

        std::map<std::string, ComputePipeline*> variants;
        ComputePipeline& flight(const std::string& name) {
            if (auto it = variants.find(name); it != variants.end())
                return *it->second;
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
            variants.emplace(name, &p);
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
            auto until = Clock::now() + std::chrono::milliseconds(1200);
            do {
                time_gpu([&](VkCommandBuffer cmd) {
                    for (int k = 0; k < 4; k++)
                        record(cmd);
                });
            } while (Clock::now() < until);
            std::vector<double> p50, p90, p99, longest, ratios, spans, tail, in_flight, under_one, gpu_ms;
            for (int j = 0; j < opt.trials; ++j) {
                ms = time_gpu(record);
                gpu_ms.push_back(ms);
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
                size_t count = finishes.size();
                tail.push_back(double(end - finishes[(9 * count + 9) / 10 - 1]) / spans.back());
                // Two subgroups per workgroup. A finished warp may be waiting
                // at the end barrier, so this population is an upper bound.
                double sum = std::accumulate(elapsed.begin(), elapsed.end(), double(0));
                in_flight.push_back(2 * sum / (spans.back() * sm_count));
                constexpr size_t limit = (sm_count - 1) / 2;
                uint64_t cutoff = count > limit ? finishes[count - limit - 1] : start;
                under_one.push_back(double(end - cutoff) / spans.back());
            }
            std::printf("CLOCK %s wg=%u p50=%.0f p90=%.0f p99=%.0f max=%.0f ratio=%.4f span=%.0f tail90=%.5f "
                        "avgWarps=%.5f tailUnderOne=%.5f gpu_ms=%.6f\n",
                        label, nx * ny, quantile(p50), quantile(p90), quantile(p99), quantile(longest),
                        quantile(ratios), quantile(spans), quantile(tail), quantile(in_flight), quantile(under_one),
                        quantile(gpu_ms));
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
                        std::accumulate(ratios.begin(), ratios.end(), double(0)) / ratios.size(),
                        quantile(ratios, 0.99), quantile(ratios, 1.0));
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

        // Record a full chain without host readbacks, including steps after
        // serial step 15. Stop at the independently measured maximum and
        // require the produced queue to be empty at that point.
        void compact(const char* label, const Work& w, const GpuReadResult& ref, bool legacy) {
            auto& baseline = flight(legacy ? "hw_s4" : "flight_wf_sharp.comp");
            auto& step = flight("bench_q2_midbounce.comp");
            auto& spill = flight("hw_spill");
            const uint32_t n = w.active.front();
            const uint32_t steps = std::max(16u, w.longest);
            auto& even = allocate(n * 96ull);
            auto& odd = allocate(n * 96ull);
            auto& stack = allocate(n * 8ull * 64);
            auto& commands = allocate((steps + 1) * 16, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            for (auto* p : {&step, &spill}) {
                buffer(*p, 32, even);
                buffer(*p, 33, odd);
                buffer(*p, 34, stack);
                buffer(*p, 35, commands);
            }
            auto indices = download<uint32_t>(ctx, queue, n, 2 * pixels * 4);
            auto poison = ref.rgb;
            for (uint32_t i : indices) {
                require(i < pixels && std::isfinite(poison[3 * i]), "duplicate or invalid sharp pixel");
                std::fill_n(&poison[3 * i], 3, NAN);
            }
            auto invalidate = [&]() { ctx.upload_buffer(out, poison.data(), out.size); };
            using Command = std::array<uint32_t, 4>;
            std::vector<Command> init(steps + 1, {0, 1, 1, 0});
            init.front() = {groups(n), 1, 1, n};
            require(commands.size <= 65536, "too many continuation commands");
            enum Mode { Static, Compact, Spill, Empty };
            auto record = [&](VkCommandBuffer cmd, Mode mode, TimestampProfiler* timer) {
                auto reset = timer ? timer->begin(cmd, "setup", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) : 0;
                if (mode == Static) {
                    bind_compute(cmd, baseline, pc);
                    vkCmdDispatchIndirect(cmd, args.handle, 24);
                    return;
                }
                init.front()[0] = mode == Empty ? 0 : groups(n);
                vkCmdUpdateBuffer(cmd, commands.handle, 0, commands.size, init.data());
                barrier(cmd);
                if (timer)
                    timer->end(cmd, reset);
                const auto& p = mode == Spill ? spill : step;
                bind_compute(cmd, p, pc);
                for (uint32_t s = 0; s < steps; s++) {
                    auto id = timer ? timer->begin(cmd, "step", VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) : 0;
                    auto push = pc;
                    push.flags |= s << 16;
                    if (mode == Spill) {
                        push.cells = s + 1 < w.active.size() ? w.active[s + 1] : 0u;
                        if (!ref.sharp_pixels && s + 1 < steps)
                            push.cells = n;
                    }
                    vkCmdPushConstants(cmd, p.layout, compute, 0, sizeof(push), &push);
                    vkCmdDispatchIndirect(cmd, commands.handle, s * 16u);
                    barrier(cmd);
                    if (timer)
                        timer->end(cmd, id);
                }
            };
            auto once = [&](Mode mode) { return time_gpu([&](VkCommandBuffer cmd) { record(cmd, mode, nullptr); }); };
            auto reset_counts = [&]() {
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    barrier(cmd);
                    vkCmdFillBuffer(cmd, stats.handle, 0, 8, 0);
                    vkCmdFillBuffer(cmd, stats.handle, 24, 8, 0);
                    barrier(cmd);
                });
            };
            invalidate();
            reset_counts();
            once(Static);
            auto gold = download<float>(ctx, out, 3 * pixels);
            auto gold_counts = download<uint32_t>(ctx, stats, 8);
            invalidate();
            reset_counts();
            once(Compact);
            auto result = download<float>(ctx, out, 3 * pixels);
            auto compact_counts = download<uint32_t>(ctx, stats, 8);
            auto active = download<Command>(ctx, commands, steps + 1);
            double maxerr = 0, referr = 0, err2 = 0, gold2 = 0;
            size_t mismatches = 0;
            for (size_t i = 0; i < gold.size(); ++i) {
                require(std::isfinite(gold[i]) && std::isfinite(result[i]) && result[i] >= 0,
                        "nonfinite or missing Q2 output");
                double delta = double(gold[i]) - result[i];
                maxerr = std::max(maxerr, std::abs(delta));
                referr = std::max(referr, std::abs(double(gold[i]) - ref.rgb[i]));
                err2 += delta * delta;
                gold2 += double(gold[i]) * gold[i];
                mismatches += gold[i] != result[i];
            }
            if (!opt.dump.empty()) {
                write_npy(opt.dump + "_" + label + "_static.npy", gold, {height, width, 3});
                write_npy(opt.dump + "_" + label + "_compact.npy", result, {height, width, 3});
            }
            double rel = std::sqrt(err2 / std::max<double>(gold2, 1e-30));
            std::printf("PARITY %s n=%u mean=%.10f compact=%.10f max=%.9g mismatch=%zu rel=%.9g refMax=%.9g "
                        "trace=%u/%u shadows=%u/%u invalid=%u remaining=%u\n",
                        label, n, std::accumulate(gold.begin(), gold.end(), double(0)) / gold.size(),
                        std::accumulate(result.begin(), result.end(), double(0)) / result.size(), maxerr, mismatches,
                        rel, referr, gold_counts[1], compact_counts[1], gold_counts[0], compact_counts[0],
                        compact_counts[6], active.back()[3]);
            require(!compact_counts[6] && rel <= 1e-5 && (legacy || !ref.sharp_pixels || referr <= 1e-5),
                    "compact or static Q2 disagrees with its reference");
            require(gold_counts[0] == compact_counts[0] && gold_counts[1] == compact_counts[1],
                    "different Q2 ray sets");
            for (uint32_t s = 0; s <= steps; s++) {
                uint32_t count = s < w.active.size() ? w.active[s] : 0;
                require(active[s] == Command{groups(count), 1, 1, count},
                        "compaction and diagnostic survival disagree");
            }

            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                barrier(cmd);
                vkCmdFillBuffer(cmd, even.handle, 0, even.size, 0);
                vkCmdFillBuffer(cmd, odd.handle, 0, odd.size, 0);
                barrier(cmd);
            });
            once(Spill);
            auto warm = Clock::now() + std::chrono::milliseconds(1200);
            do {
                once(Static);
                once(Compact);
            } while (Clock::now() < warm);
            std::array<std::vector<double>, 4> times;
            std::array<std::vector<std::vector<double>>, 4> detail;
            for (auto& a : detail)
                a.resize(steps + 1);
            auto prof = ctx.create_profiler(steps + 1);
            for (int j = 0; j < opt.trials; j++) {
                for (int k = 0; k < 4; k++) {
                    Mode m = Mode((j + k) % 4);
                    times[m].push_back(once(m));
                    if (m == Static)
                        continue;
                    ctx.immediate_submit([&](VkCommandBuffer cmd) {
                        prof.reset(cmd);
                        barrier(cmd);
                        record(cmd, m, &prof);
                    });
                    auto scopes = prof.resolve();
                    for (uint32_t s = 0; s <= steps; ++s)
                        detail[m][s].push_back(scopes[s].milliseconds);
                }
            }
            double base = quantile(times[Static]), packed = quantile(times[Compact]);
            std::printf("TIMES %s static=%.6f compact=%.6f speedup=%.4f spill=%.6f empty=%.6f setup=%.6f "
                        "static_lo=%.6f static_hi=%.6f compact_lo=%.6f compact_hi=%.6f "
                        "warp_rate=%.3f ideal=%.6f\n",
                        label, base, packed, base / packed, quantile(times[Spill]), quantile(times[Empty]),
                        quantile(detail[Compact][0]), quantile(times[Static], 0.1), quantile(times[Static], 0.9),
                        quantile(times[Compact], 0.1), quantile(times[Compact], 0.9), w.slots / (32.0 * base),
                        base * w.visits / w.slots);
            for (uint32_t s = 0; s < steps; ++s)
                std::printf("STEP %s %u %u %.6f %.6f %.6f\n", label, s, active[s][3], quantile(detail[Compact][s + 1]),
                            quantile(detail[Spill][s + 1]), quantile(detail[Empty][s + 1]));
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
                compact(label, work, ref, legacy);
            }
        }
    };

    // Transfer once, after the last primary-queue RT test. Queue A retains
    // only its independent solve allocations. No ownership traffic is timed.
    void handoff(AuditFrame& f, const VkContext& other) {
        const auto& ctx = f.ctx;
        auto& g = f.gpu;
        auto& h = f.field;
        const auto src = ctx.queue_family(), dst = other.queue_family();
        std::vector<VkBufferMemoryBarrier> buffers;
        std::vector<VkImageMemoryBarrier> images;
        auto add = [&](const GpuBuffer& b) {
            if (!b || src == dst)
                return;
            VkBufferMemoryBarrier x{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            x.srcQueueFamilyIndex = src;
            x.dstQueueFamilyIndex = dst;
            x.buffer = b.handle;
            x.size = VK_WHOLE_SIZE;
            x.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            x.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
            buffers.push_back(x);
        };
        for (auto b : {g.tri_meta,
                       g.materials,
                       g.textures,
                       g.texels,
                       g.srgb_lut,
                       g.rough_tables,
                       g.area_lights,
                       g.point_lamps,
                       g.spot_lamps,
                       g.directional_lamps,
                       g.sky_rgb,
                       g.info_buf,
                       g.cell_tri_offset,
                       g.region_face_of_tri,
                       g.cell_region_tri_offset,
                       g.scene_tlas.buffer,
                       g.region_tlas.buffer,
                       h.cell_ranges,
                       h.patches,
                       h.tri_field_irradiance,
                       h.grid_descs,
                       h.grid_voxel_ptr,
                       h.grid_patch_idx,
                       f.spot.desc_buffer,
                       f.mask.mask_buffer})
            add(b);
        for (auto& b : g.scene_blases)
            add(b.buffer);
        for (auto& b : g.region_blases)
            add(b.buffer);
        for (auto im : {f.vis.vis_image, f.spot.depth_all, f.spot.depth_opaque}) {
            if (src == dst)
                break;
            VkImageMemoryBarrier x{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            x.srcQueueFamilyIndex = src;
            x.dstQueueFamilyIndex = dst;
            x.image = im.handle;
            x.oldLayout = x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            auto aspect = im.format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            x.subresourceRange = {VkImageAspectFlags(aspect), 0, 1, 0, im.layers};
            x.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            x.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
            images.push_back(x);
        }
        auto transfer = [&](VkCommandBuffer cmd) {
            if (src != dst)
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                     nullptr, uint32_t(buffers.size()), buffers.data(), uint32_t(images.size()),
                                     images.data());
        };
        ctx.immediate_submit(transfer);
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem{};
        BOLT_VK_CHECK(vkCreateSemaphore(ctx.device(), &ci, nullptr, &sem));
        VkSubmitInfo signal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        signal.signalSemaphoreCount = 1;
        signal.pSignalSemaphores = &sem;
        BOLT_VK_CHECK(vkQueueSubmit(ctx.queue(), 1, &signal, VK_NULL_HANDLE));
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo wait{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        wait.pWaitDstStageMask = &stage;
        wait.waitSemaphoreCount = 1;
        wait.pWaitSemaphores = &sem;
        BOLT_VK_CHECK(vkQueueSubmit(other.queue(), 1, &wait, VK_NULL_HANDLE));
        other.immediate_submit(transfer);
        vkDestroySemaphore(ctx.device(), sem, nullptr);
    }

    struct Interval {
        double gpu, wall;
    };
    using BatchFn = std::function<double(int)>;
    Interval timed(const BatchFn& fn, int loops) {
        auto t = Clock::now();
        double gpu = fn(loops);
        return {gpu, std::chrono::duration<double, std::milli>(Clock::now() - t).count()};
    }
    // Both executors wait for their own Vulkan fences. Start simultaneously
    // after thread creation, including normal host gaps and convergence checks.
    void overlap(const char* label, const BatchFn& left, const BatchFn& right, int trials) {
        // Exclude the initial power-state ramp. Time multi-call pilots so that
        // the command recording cost of one short dispatch cannot set the ratio.
        auto until = Clock::now() + std::chrono::milliseconds(1000);
        do {
            left(1);
            right(1);
        } while (Clock::now() < until);
        auto calibrate = [](const BatchFn& fn) {
            std::vector<double> pilots;
            for (int i = 0; i < 5; ++i)
                pilots.push_back(timed(fn, 4).wall / 4);
            return std::clamp(int(std::round(20 / quantile(pilots))), 1, 128);
        };
        int a = calibrate(left), b = calibrate(right);
        std::vector<double> sa, sb, wa, wb, ca, cb, walls;
        for (int t = 0; t < trials; ++t) {
            auto solo = [&]() {
                auto x = timed(left, a);
                auto y = timed(right, b);
                sa.push_back(x.gpu);
                sb.push_back(y.gpu);
                wa.push_back(x.wall);
                wb.push_back(y.wall);
            };
            if (!(t & 1))
                solo();
            std::promise<void> ready, go;
            auto start = go.get_future();
            auto partner = std::async(std::launch::async, [&]() {
                ready.set_value();
                start.wait();
                double gpu = right(b);
                return std::pair{gpu, Clock::now()};
            });
            ready.get_future().wait();
            auto begin = Clock::now();
            go.set_value();
            double gpu = left(a);
            auto end = Clock::now();
            auto other = partner.get();
            ca.push_back(gpu);
            cb.push_back(other.first);
            walls.push_back(std::chrono::duration<double, std::milli>(std::max(end, other.second) - begin).count());
            if (t & 1)
                solo();
            std::printf("PAIR %s %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n", label, t, sa.back(), sb.back(), wa.back(),
                        wb.back(), ca.back(), cb.back(), walls.back());
        }
        double x = quantile(sa), y = quantile(sb), z = quantile(walls), seq = quantile(wa) + quantile(wb);
        std::printf("ASYNC %s a=%d b=%d soloA=%.6f soloB=%.6f wallA=%.6f wallB=%.6f concA=%.6f concB=%.6f "
                    "wall=%.6f gpuOverWall=%.4f speedup=%.4f slowA=%.4f slowB=%.4f lo=%.6f hi=%.6f\n",
                    label, a, b, x, y, quantile(wa), quantile(wb), quantile(ca), quantile(cb), z, (x + y) / z, seq / z,
                    quantile(ca) / x, quantile(cb) / y, quantile(walls, 0.1), quantile(walls, 0.9));
    }

    // Match the instruction stream and useful bytes while changing only the
    // number of distinct addresses. Use public GPU time, never infer hit rates.
    void pressure_controls(AuditFrame& f, const BatchFn& transport, const BatchFn& read, int trials) {
        Resources r(f.ctx);
        constexpr uint32_t n = 1u << 18, large = 1u << 24;
        std::mt19937 random(31);
        std::vector<uint32_t> payload(large);
        for (auto& v : payload)
            v = random();
        auto& input = r.upload(payload);
        auto& output = r.allocate(4 * n);
        auto& dummy = r.allocate(32);
        std::vector<VkDescriptorType> types(8, ssbo);
        types.front() = accel;
        for (uint32_t mode : {3u, 4u}) {
            auto& p = r.pipeline("bench_rt_multihit.comp", 28, types, mode);
            // This specialization contains no AS access. Bind a valid descriptor
            // without using it on the primary queue after handoff.
            r.tlas(p, f.gpu.scene_tlas);
            r.buffer(p, 1, input);
            for (uint32_t i = 2; i <= 6; ++i)
                r.buffer(p, i, dummy);
            r.buffer(p, 7, output);
            for (uint32_t words : {n, large}) {
                if (mode == 4 && words == n)
                    continue;
                std::array<uint32_t, 7> push = {0, 0, 0, n, 0, words - 1, 0};
                BatchFn pressure = [&](int loops) {
                    return r.time_gpu([&](VkCommandBuffer cmd) {
                        bind_compute(cmd, p, push);
                        for (int j = 0; j < 16 * loops; ++j) {
                            vkCmdDispatch(cmd, groups(n), 1, 1);
                            barrier(cmd);
                        }
                    });
                };
                const std::string tag = mode == 4 ? "alu" : words == n ? "ring1" : "ring64";
                overlap((tag + "_transport").c_str(), pressure, transport, trials);
                overlap((tag + "_flight").c_str(), pressure, read, trials);
                auto check = download<float>(f.ctx, output, 32);
                for (uint32_t i = 0; i < check.size(); ++i) {
                    uint32_t x = 0;
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t sum = i;
                        for (uint32_t j = k; j < 128; j += 4) {
                            uint32_t index = (i + j * n) & (words - 1);
                            sum = sum * 1664525u + (mode == 3 ? payload[index] : index);
                        }
                        x ^= sum;
                    }
                    require(check[i] == float(x), "traffic control checksum mismatch");
                }
            }
        }
    }

    struct SolveInputs {
        const VkContext& ctx;
        GpuCellAssetTable assets;
        GpuTransportLinks links;
        explicit SolveInputs(const VkContext& ctx) : ctx(ctx) {}
        ~SolveInputs() {
            destroy_transport_links(ctx, links);
            destroy_cell_assets(ctx, assets);
        }
    };

    void async_study(AuditFrame& f, const Options& o, const GpuReadResult& reference) {
        auto& ctx = f.ctx;
        if (!ctx.async_queue()) {
            std::printf("ASYNC unavailable\n");
            return;
        }
        auto other = ctx.async_context();
        auto& frame = *f.cpu.frame;
        auto& scene = frame.scene();
        auto& products = frame.products;
        auto* relation =
            products.has(product::KEPT_RELATION) ? &products.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
        auto& S = products.get<std::vector<Colour>>(product::S);
        auto& laid = products.get<std::vector<Colour>>(product::LAID_IN);
        SolveInputs inputs(ctx);
        inputs.assets = upload_cell_assets(ctx, frame.operators(), scene, relation, true);
        inputs.links = upload_transport_links(ctx, make_transport(scene), scene, relation, true);
        SolverGpu solver(ctx);
        GpuSolveOptions opts;
        opts.check_interval = 4;
        opts.fp16_weights = true;
        opts.keep_gpu_buffers = false;
        opts.download_vectors = false;
        auto run_solve = [&]() { return solver.solve(inputs.assets, inputs.links, S, laid, opts); };
        int rounds = run_solve().rounds;
        std::printf("SOLVER assets=%llu links=%llu unknowns=%u rounds=%d\n",
                    (unsigned long long)inputs.assets.vram_bytes, (unsigned long long)inputs.links.vram_bytes,
                    inputs.assets.unknown_count, rounds);
        handoff(f, other);
        TransportBuilderGpu builder(other, f.gpu, scene);
        auto build = builder.run();
        FlightReaderGpu reader(other);
        auto flight = [&]() { return reader.read(f.gpu, f.camera, f.vis, f.field, f.read); };
        auto partner = flight();
        require(partner.rgb == reference.rgb, "Flight changed after queue handoff");
        f.read.download_rgb = false;
        std::printf("HANDOFF exact=1 transportRays=%llu entries=%u\n", (unsigned long long)build.rays_traced,
                    build.exposed_out_count);
        BatchFn solve = [&](int n) {
            double ms = 0;
            while (n--) {
                auto r = run_solve();
                require(r.rounds == rounds, "solver round count changed");
                ms += r.total_gpu_ms;
            }
            return ms;
        };
        BatchFn transport = [&](int n) {
            double ms = 0;
            for (auto r : builder.run_batch(n))
                ms += r.gpu_total_ms;
            return ms;
        };
        BatchFn read = [&](int n) {
            double ms = 0;
            while (n--)
                ms += flight().flight_gpu_ms;
            return ms;
        };
        overlap("transport", solve, transport, o.trials);
        overlap("flight", solve, read, o.trials);
        pressure_controls(f, transport, read, o.trials);
    }

    // Mirror the private packing ABI and stackless escape layout in
    // operator_build_gpu.cpp. Check the ordered layers against TriangleTree.
    namespace tau {
        constexpr uint32_t NONE = UINT32_MAX, CAPACITY = 8;
        struct GpuLayers {
            uint32_t count, recovered;
            struct Hit {
                Real t;
                uint32_t piece;
            } hits[CAPACITY];
        };
        struct LocalPiece {
            Vec3 base;
            uint32_t next;
            Vec3 e1;
            uint32_t index;
            Vec3 e2;
            uint32_t leaf;
        };
        struct Node {
            Vec3 lo;
            uint32_t skip;
            Vec3 hi;
            uint32_t leaf;
        };
        struct Push {
            Vec3 translation;
            uint32_t count, first_tri, num_tri, num_nodes;
        };
        static_assert(sizeof(Ray) == 32 && sizeof(LocalPiece) == 48 && sizeof(Node) == 32);
        static_assert(sizeof(GpuLayers) == 72 && sizeof(Push) == 28);

        // The BLAS contains uncut parents assigned by centroid. A parent's links are only the
        // interior pieces in this batch, including those owned across an instance boundary.
        struct Cell {
            uint32_t first = NONE;
            std::vector<uint32_t> heads;
            std::vector<LocalPiece> local;
            std::vector<Node> nodes;

            Cell(const std::vector<Piece>& pieces, const std::vector<uint32_t>& global) {
                std::vector<int> members;
                std::vector<Box3> boxes(pieces.size(), empty_box());
                uint32_t last = 0;
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    const Piece& p = pieces[j];
                    if (p.face >= 0) {
                        continue;
                    }
                    const auto g = global.at(p.triangle);
                    first = std::min(first, g);
                    last = std::max(last, g);
                    for (Vec3 v : p.p) {
                        widen(&boxes[j], v);
                    }
                    members.push_back(static_cast<int>(j));
                }
                if (members.empty()) {
                    return;
                }
                heads.assign(last - first + 1, NONE);

                // Flatten the local padded slabs in preorder with escape links. These are a guard
                // against hardware misses, particularly for patch rays originating on the mesh.
                // Use the same split and leaf size as formula_geometry's TriangleTree.
                std::vector<uint32_t> leaf(pieces.size());
                const auto build = [&](auto&& self, int begin, int end) -> void {
                    const uint32_t id = static_cast<uint32_t>(nodes.size());
                    Box3 bounds = boxes[members[begin]];
                    for (int k = begin + 1; k < end; ++k) {
                        const Box3& b = boxes[members[k]];
                        widen(&bounds, b.lo);
                        widen(&bounds, b.hi);
                    }
                    const Vec3 extent = bounds.hi - bounds.lo;
                    const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
                    bounds = padded(bounds, numerics().piece_tree_pad * extent[axis]);
                    nodes.push_back({bounds.lo, 0, bounds.hi, 0});
                    if (end - begin <= 4) {
                        for (int k = begin; k < end; ++k) {
                            leaf[members[k]] = id;
                        }
                        nodes[id].leaf = (static_cast<uint32_t>(begin) << 3) | static_cast<uint32_t>(end - begin);
                    } else {
                        const int mid = begin + (end - begin) / 2;
                        const auto centre = [&](int j) { return boxes[j].lo[axis] + boxes[j].hi[axis]; };
                        std::nth_element(members.begin() + begin, members.begin() + mid, members.begin() + end,
                                         [&](int a, int b) { return centre(a) < centre(b); });
                        self(self, begin, mid);
                        self(self, mid, end);
                    }
                    nodes[id].skip = static_cast<uint32_t>(nodes.size());
                };
                build(build, 0, static_cast<int>(members.size()));
                local.reserve(members.size());
                for (int j : members) {
                    const auto& p = pieces[j].p;
                    uint32_t& head = heads[global[pieces[j].triangle] - first];
                    local.push_back({p[0], head, p[1] - p[0], static_cast<uint32_t>(j), p[2] - p[0], leaf[j]});
                    head = static_cast<uint32_t>(local.size() - 1);
                }
            }
        };
        using Results = std::vector<GpuLayers>;
        void verify(const std::vector<Piece>& pieces, std::span<const Ray> rays, const Results& out, size_t& overflow,
                    size_t& recovered, size_t& hits) {
            std::vector<std::array<Vec3, 3>> triangles;
            std::vector<int> planes, ids;
            for (auto& p : pieces) {
                if (p.face < 0)
                    ids.push_back(int(planes.size()));
                triangles.push_back(p.p);
                planes.push_back(p.plane);
            }
            bolt::detail::TriangleTree tree(triangles, planes, std::move(ids));
            bolt::detail::TriangleTree::Layers expected;
            for (size_t i = 0; i < rays.size(); ++i) {
                auto& r = rays[i];
                tree.all_hits(r.origin, r.direction, r.t_max, &expected);
                if (r.t_min > 0)
                    std::erase_if(expected, [&](auto h) { return h.first <= r.t_min; });
                hits += expected.size();
                if (out[i].count > CAPACITY) {
                    ++overflow;
                    continue;
                }
                recovered += out[i].recovered;
                require(out[i].count == expected.size(), "closed-edge layer count disagrees with CPU");
                for (size_t k = 0; k < expected.size(); ++k) {
                    auto h = out[i].hits[k];
                    require(h.t == expected[k].first && int(h.piece) == expected[k].second && std::isfinite(h.t),
                            "closed-edge ordered hit disagrees with CPU");
                }
            }
        }

        std::vector<VkDescriptorType> layout() {
            std::vector<VkDescriptorType> types(8, ssbo);
            types[0] = accel;
            return types;
        }
        // The same production module runs with and without recovery. Each mode
        // reuses resident rays, clipped pieces, tree, result stride and dispatch size.
        void study(AuditFrame& f, const Options& opt, bool region) {
            const auto& ctx = f.ctx;
            const auto& g = f.gpu;
            Resources pipes(ctx);
            auto& a = pipes.pipeline("bench_rt_multihit.comp", sizeof(Push), layout(), 0);
            auto& b = pipes.pipeline("bench_rt_multihit.comp", sizeof(Push), layout(), 1);
            auto& cd = pipes.pipeline("cell_tau_build.comp", sizeof(Push), layout());
            std::vector<uint32_t> global;
            // Region is a geometry control. Its BLAS primitives are already
            // clipped boundary triangles, not parents of scene surfaces.
            // Use the actual AS inputs in order and one piece per primitive.
            using Vertex = std::array<float, 4>;
            std::vector<Vertex> boundary;
            std::vector<Piece> faces;
            if (region) {
                require(g.region_vertices.size % 48 == 0, "invalid region vertex layout");
                boundary = download<Vertex>(ctx, g.region_vertices, g.region_vertices.size / sizeof(Vertex));
                faces.resize(boundary.size() / 3);
                global.resize(faces.size());
                std::iota(global.begin(), global.end(), 0u);
            } else {
                global.resize(g.host_tri_meta.size(), NONE);
                for (size_t i = 0; i < global.size(); ++i)
                    global.at(g.host_tri_meta[i].orig_tri_idx) = uint32_t(i);
            }
            size_t rays = 0, overflow = 0, recovered = 0, hits = 0;
            std::array<size_t, 4> stored{};
            std::array<double, 4> total{};
            for (const auto& batch : f.tau->batches) {
                for (size_t i = 0; i < faces.size(); ++i) {
                    faces[i].triangle = faces[i].plane = int(i);
                    for (size_t k = 0; k < 3; ++k) {
                        auto v = boundary[3 * i + k];
                        faces[i].p[k] = Vec3{v[0], v[1], v[2]} - batch.origin;
                    }
                }
                const auto& geometry = region ? faces : batch.pieces;
                Cell cell(geometry, global);
                require(!cell.local.empty(), "empty formula cell submitted");
                Resources inputs(ctx);
                auto& ray = inputs.upload(batch.rays);
                auto& heads = inputs.upload(cell.heads);
                auto& pieces = inputs.upload(cell.local);
                auto& nodes = inputs.upload(cell.nodes);
                auto& out = inputs.allocate(sizeof(GpuLayers) * batch.rays.size());
                auto& dummy = inputs.allocate(16);
                uint32_t n = uint32_t(batch.rays.size());
                require(groups(n) <= 65535, "tau batch too large");
                rays += n;
                Push pc{batch.origin, n, cell.first, uint32_t(cell.heads.size()), 0};

                for (int mode = 0; mode < 4; ++mode) {
                    auto& p = mode == 0 ? a : mode == 1 ? b : cd;
                    inputs.tlas(p, region ? g.region_tlas : g.scene_tlas);
                    inputs.buffer(p, 1, region ? g.cell_region_tri_offset : g.cell_tri_offset);
                    inputs.buffer(p, 2, ray);
                    inputs.buffer(p, 3, heads);
                    inputs.buffer(p, 4, pieces);
                    inputs.buffer(p, 5, nodes);
                    inputs.buffer(p, 6, out);
                    inputs.buffer(p, 7, dummy);
                    pc.num_nodes = mode == 3 ? uint32_t(cell.nodes.size()) : 0;
                    uint32_t repeats = std::clamp(262144u / n, 1u, 64u);
                    auto run = [&](VkCommandBuffer cmd) {
                        bind_compute(cmd, p, pc);
                        for (uint32_t i = 0; i < repeats; ++i) {
                            vkCmdDispatch(cmd, groups(n), 1, 1);
                            barrier(cmd);
                        }
                    };
                    // Size a train of identical dispatches to keep short
                    // batches from spending most of a sample at idle clocks.
                    auto until = Clock::now() + std::chrono::milliseconds(total[mode] == 0 ? 500 : 16);
                    do {
                        double ms = inputs.time_gpu(run);
                        require(ms > 0, "empty tau timestamp interval");
                        repeats = uint32_t(std::clamp<double>(std::round(3.0 * repeats / ms), 1.0, 512.0));
                    } while (Clock::now() < until);
                    inputs.time_gpu(run);
                    std::vector<double> times;
                    for (int j = 0; j < opt.trials; ++j)
                        times.push_back(inputs.time_gpu(run) / repeats);
                    total[mode] += quantile(times);
                    auto records = download<GpuLayers>(ctx, out, n);
                    for (const auto& r : records)
                        stored[mode] += r.count;
                    if (mode == 3)
                        verify(geometry, batch.rays, records, overflow, recovered, hits);
                }
            }
            const char* name = region ? "region" : "scene";
            std::printf("TAU %s rays=%zu cpuHits=%zu recovered=%zu replay=%zu\n", name, rays, hits, recovered,
                        overflow);
            if (rays)
                for (int mode = 0; mode < 4; mode++)
                    std::printf("HIT %s %c %.7f %.6f %.4f %zu\n", name, 'A' + mode, total[mode],
                                rays / (1e6 * total[mode]), total[mode] / total[0], stored[mode]);
        }
    }  // namespace tau

    // Transport-style spatial strata on actual exposed pieces, with the
    // same projected-solid-angle square map and segment limits as the builder.
    // Hold the complete ray set fixed. Only permute the resident SSBO.
    std::vector<Ray> make_bundles(const AuditFrame& f, uint32_t count) {
        const auto& itf = f.cpu.frame->scene().faces;
        std::vector<const PositionPiece*> exposed;
        for (const auto& p : itf.pieces)
            if (!itf.parts[p.part].shared && !p.polygons.empty() && p.polygons[0].size() >= 3)
                exposed.push_back(&p);
        require(!exposed.empty(), "no exposed transport pieces");
        std::mt19937 rng(11);
        auto random = [&]() { return float(rng() >> 8) * 0x1p-24f; };
        std::vector<Ray> rays;
        rays.reserve(count);
        float r = f.gpu.info.scene_radius;
        // 256 rays per sampled face entry. Stratify a 4x4 position lattice
        // and a 4x4 direction lattice and vary the face and square per packet.
        while (rays.size() < count) {
            auto& p = *exposed[rng() % exposed.size()];
            auto& poly = p.polygons.front();
            auto face = itf.regions[p.cell].face(p.face);
            auto frame = itf.regions[p.cell].frame(p.face);
            uint32_t K = itf.K_of(p.cell), x = rng() % K, y = rng() % K;
            for (uint32_t i = 0; i < 256; ++i) {
                auto stratum = [&](int shift) { return (float((i >> shift) & 3) + random()) / 4; };
                Vec2 st = bolt::detail::triangle_map(poly[0], poly[1], poly[2], stratum(0), stratum(2));
                Vec2 uv{(x + stratum(4)) / K, (y + stratum(6)) / K};
                rays.push_back(
                    {face.point(st), std::max(1e-5f, 1e-5f * r), normalize(square_direction(frame, uv)), 4 * r});
            }
        }
        return rays;
    }

    void coherence(AuditFrame& f, const Options& opt) {
        constexpr uint32_t n = 1u << 20;
        auto& ctx = f.ctx;
        auto rays = make_bundles(f, n);
        Resources res(ctx);
        auto& p = res.pipeline("bench_rt_multihit.comp", sizeof(tau::Push), tau::layout(), 2);
        auto& buf = res.allocate(n * sizeof(Ray));
        auto& dist = res.allocate(n * sizeof(float));
        auto& dummy = res.allocate(16);
        res.buffer(p, 2, buf);
        for (uint32_t i = 3; i <= 6; i++)
            res.buffer(p, i, dummy);
        res.buffer(p, 7, dist);
        std::vector<uint32_t> order(n);
        std::vector<Ray> input(n);
        std::vector<float> gold(n);
        const tau::Push push{{}, n, 0, 0, 0};
        std::mt19937 rng(42);
        for (bool region : {true, false}) {
            res.tlas(p, region ? f.gpu.region_tlas : f.gpu.scene_tlas);
            res.buffer(p, 1, region ? f.gpu.cell_region_tri_offset : f.gpu.cell_tri_offset);
            for (uint32_t packet : {0u, 1u, 4u, 16u, 64u, 256u}) {
                if (packet == 0) {
                    std::iota(order.begin(), order.end(), 0);
                    rng.seed(42);
                    std::shuffle(order.begin(), order.end(), rng);
                } else {
                    // Interleave 4096 independent face entries at this granularity.
                    for (uint32_t i = 0; i < n; ++i) {
                        uint32_t chunk = i / packet;
                        order[i] = (chunk % (n / 256)) * 256 + (chunk / (n / 256)) * packet + i % packet;
                    }
                }
                for (uint32_t i = 0; i < n; ++i)
                    input[i] = rays[order[i]];
                ctx.upload_buffer(buf, input.data(), buf.size);
                // A host round trip per short kernel lets the memory
                // clock drop between permutations, confounding locality.
                constexpr uint32_t repeats = 32;
                auto dispatch = [&](VkCommandBuffer cmd) {
                    bind_compute(cmd, p, push);
                    for (uint32_t i = 0; i < repeats; ++i) {
                        vkCmdDispatch(cmd, groups(n), 1, 1);
                        barrier(cmd);
                    }
                };
                auto until = Clock::now() + std::chrono::milliseconds(packet ? 300 : 1000);
                do {
                    res.time_gpu(dispatch);
                } while (Clock::now() < until);
                std::vector<double> times;
                for (int j = 0; j < opt.trials; ++j)
                    times.push_back(res.time_gpu(dispatch) / repeats);
                auto t = download<float>(ctx, dist, n);
                uint32_t hits = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    require(std::isfinite(t[i]), "nonfinite bundle distance");
                    hits += t[i] >= 0;
                    if (packet == 0)
                        gold[order[i]] = t[i];
                    else
                        require(t[i] == gold[order[i]], "reordered TLAS hit distance changed");
                }
                std::printf("BUNDLE %s %u rays=%u hits=%u ms=%.6f rate=%.6f lo=%.6f hi=%.6f\n",
                            region ? "region" : "scene", packet, n, hits, quantile(times), n / (1e6 * quantile(times)),
                            quantile(times, 0.1), quantile(times, 0.9));
            }
        }
    }

    void run(AuditFrame& f, const Options& o) {
        FlightReaderGpu reader(f.ctx);
        auto ref = reader.read(f.gpu, f.camera, f.vis, f.field, f.read);
        for (float v : ref.rgb)
            require(std::isfinite(v) && v >= 0, "invalid reference RGB");
        std::printf("REFERENCE pixels=%zu mean=%.10f alpha=%llu metal=%llu sharp=%llu fallback=%llu trials=%d\n",
                    ref.rgb.size() / 3, std::accumulate(ref.rgb.begin(), ref.rgb.end(), double(0)) / ref.rgb.size(),
                    (unsigned long long)ref.alpha_pixels, (unsigned long long)ref.metal_pixels,
                    (unsigned long long)ref.sharp_pixels, (unsigned long long)ref.sharp_fallback_pixels, o.trials);
        FlightProbe(f, o).audit(ref);
        coherence(f, o);
        tau::study(f, o, false);
        tau::study(f, o, true);
        async_study(f, o, ref);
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
