// A sequence starts at the scene camera. Repeat --then-cam for each move.
// --dump adds host image and local x/y/z/p readback for independent checks.
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/vulkan/gaze_native_gpu.hpp"

#include "../common/camera_key.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"
#include "../common/read_keys.hpp"

using namespace bolt;

namespace {
    constexpr auto USAGE = "vk_gaze_native --device N [--validation] [--then-cam EX,EY,EZ,TX,TY,TZ,FOV[,v]] "
                           "[--provider cpu|gpu] [--capacity N] [--waves N] [--transport N] [--photons N] [--crossings "
                           "N] [--source-batches N] [--cold N] [--warm N] "
                           "[--n N] [--K N] [--g N] [--repeat N] [--dump DIR] SCENE WIDTH HEIGHT";

    int number(const std::string& s) {
        int value{};
        auto result = std::from_chars(s.data(), s.data() + s.size(), value);
        if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || value < 0) {
            throw std::invalid_argument(USAGE);
        }
        return value;
    }
    void dump(const std::string& stem, const Camera& cam, const vk::NativeFrame& frame,
              const vk::GazeNativeGpu& engine) {
        write_picture(stem, cam.width, cam.height, frame.rgb);
        std::vector<int32_t> shape;
        std::vector<Real> light, scattered;
        std::vector<int32_t> faces, open;
        for (auto& c : engine.light()) {
            shape.insert(shape.end(), {int(c.id), int(c.entries), int(c.unknowns)});
            faces.insert(faces.end(), c.faces.begin(), c.faces.end());
            open.insert(open.end(), c.open.begin(), c.open.end());
            scattered.insert(scattered.end(), c.scattered.begin(), c.scattered.end());
            light.insert(light.end(), c.values.begin(), c.values.end());
        }
        write_npy(stem + "_shape.npy", shape);
        write_npy(stem + "_light.npy", light);
        write_npy(stem + "_faces.npy", faces);
        write_npy(stem + "_open.npy", open);
        write_npy(stem + "_scattered.npy", scattered);
        write_npy(stem + "_visibility.npy", engine.visibility(), {size_t(cam.height), size_t(cam.width)});
    }
    struct OwnedScene {
        const vk::VkContext& ctx;
        vk::GpuScene gpu;
        ~OwnedScene() { vk::destroy_scene(ctx, gpu); }
    };
    int run(int argc, char** argv) {
        numerics_from_args(argc, argv);
        vk::ContextConfig cfg{};
        vk::NativeCounts counts{192, 3, 8, 524288, 12, 64, 2, 1, 0};
        std::map<std::string, uint32_t*> args{{"--capacity", &counts.capacity},
                                              {"--waves", &counts.waves},
                                              {"--transport", &counts.transport_samples},
                                              {"--photons", &counts.photons},
                                              {"--crossings", &counts.crossings},
                                              {"--source-batches", &counts.source_batches},
                                              {"--cold", &counts.cold_rounds},
                                              {"--warm", &counts.warm_rounds},
                                              {"--g", &counts.gather}};
        std::map<std::string, std::string> keys{{"reader", "flight"},   {"read", "lookup"}, {"order", "0"},
                                                {"arrival", "connect"}, {"lampdraws", "0"}, {"reps", "1"}};
        std::vector<std::string> pos, specs;
        int repeat = 1;
        bool use_gpu = false;
        std::string out;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--help") {
                std::puts(USAGE);
                return 0;
            } else if (key == "--validation") {
                cfg.enable_validation = true;
            } else if (!key.starts_with("--")) {
                pos.push_back(key);
            } else {
                if (++i == argc) {
                    throw std::invalid_argument(USAGE);
                }
                std::string val = argv[i];
                if (key == "--device") {
                    cfg.device_index = number(val);
                } else if (key == "--provider" && (val == "gpu" || val == "cpu")) {
                    use_gpu = val == "gpu";
                } else if (key == "--dump") {
                    out = val;
                } else if (key == "--then-cam") {
                    specs.push_back(val);
                } else if (key == "--n" || key == "--K") {
                    keys[key.substr(2)] = std::to_string(number(val));
                } else if (key == "--repeat") {
                    repeat = number(val);
                } else if (args.contains(key)) {
                    *args.at(key) = number(val);
                } else {
                    throw std::invalid_argument(USAGE);
                }
            }
        }
        if (pos.size() != 3 || !repeat || cfg.device_index < 0 || !number(pos[1]) || !number(pos[2])) {
            throw std::invalid_argument(USAGE);
        }
        if (!out.empty()) {
            std::filesystem::create_directories(out);
        }
        if (cfg.enable_validation) {
            setenv("VK_LAYER_ENABLES", "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", 1);
        }
        vk::VkContext ctx(cfg);
        int w = number(pos[1]), h = number(pos[2]);
        keys["g"] = std::to_string(counts.gather);
        auto rk = setup::make_read_keys(keys);
        if (!setup::check_read_keys(rk, stderr, argv[0], USAGE)) {
            return 2;
        }
        const int n = rk.key("n"), k = rk.key("K");
        auto scene = std::make_shared<const Scene>(load_scene(pos[0], w, h));
        counts.stream = rk.key("stream");
        OwnedScene uploaded{ctx, {}};
        KindChoice kind;
        kind.lattice.l_p = rk.key("lp");
        kind.lattice.l_d = rk.key("ld");
        kind.lattice.l_u = rk.key("lu");
        kind.lattice.order = rk.key("order");
        auto binding = use_gpu ? vk::native_batch(ctx, *scene, uploaded.gpu, kind, k) : nullptr;
        auto cut = unified_scene(scene, n, k, {}, kind);
        if (binding && std::ranges::any_of(cut.kinds, [](const auto& name) { return name != "formula"; })) {
            binding.reset();
        }
        std::vector<const UnifiedCell*> cells;
        for (auto& c : cut.cells) {
            cells.push_back(&c);
        }
        Carrier carrier(cells);
        uploaded.gpu = vk::upload_scene(ctx, *scene, nullptr, &carrier);
        std::printf("provider=%s fallback=%d\n", binding ? "gpu" : "cpu", use_gpu && !binding);
        std::vector<Camera> cameras{scene->camera};
        for (auto& spec : specs) {
            Real params[7]{};
            const char* end = parse_numbers(spec.c_str(), params, 7);
            if (std::count(spec.begin(), spec.end(), ',') < 6 || (*end && std::string(end) != ",v") ||
                !(params[6] > 0 && params[6] < 180)) {
                throw std::invalid_argument(USAGE);
            }
            Scene tmp;
            apply_camera_key(tmp, spec, w, h);
            if (!std::isfinite(length(tmp.camera.eye) + length(tmp.camera.right)) || !(length(tmp.camera.right) > 0)) {
                throw std::invalid_argument(USAGE);
            }
            cameras.push_back(tmp.camera);
        }
        FieldBuildCounts builder{};
        builder.l_p = rk.key("lp");
        builder.l_d = rk.key("ld");
        builder.max_events = walk_cut(largest_albedo(*scene));
        builder.stream = counts.stream;
        builder.further_lines = 256;
        builder.private_places = true;
        std::printf(
            "native scene=%s device=%d validation=%d capacity=%u photons=%u batches=%u transport=%u waves=%u g=%u\n",
            pos[0].c_str(), cfg.device_index, cfg.enable_validation, counts.capacity, counts.photons,
            counts.source_batches, counts.transport_samples, counts.waves, counts.gather);
        for (int run = 1; run <= repeat; ++run) {
            gaze::AssetStore store;
            gaze::World world(carrier, builder, store);
            auto provider = binding ? vk::operator_full_provider(ctx, *scene, uploaded.gpu, carrier, kind, k, builder)
                                    : vk::native_provider(world, scene.get());
            vk::GazeNativeGpu engine(ctx, uploaded.gpu, carrier, *provider, counts, w, h);
            for (size_t i = 0; i < cameras.size(); ++i) {
                auto f = engine.render(cameras[i], !out.empty());
                std::printf("frame run=%d view=%zu visible=%u active_cells=%u/%d hits=%u misses=%u edges=%u direct=%u "
                            "continued=%u "
                            "truncated=%u landed=%u k=%u column=%.8g largest_row=%.7g excess=%u raster_vis=%.4f "
                            "bfs_region=%.4f "
                            "cache_miss_measure=%.4f "
                            "transport=%.4f gpu_sources=%.4f warm_solve=%.4f projection=%.4f readout=%.4f "
                            "total_frame_ms=%.4f download=%d\n",
                            run, i + 1, f.visible, f.active, carrier.count(), f.active - f.misses, f.misses, f.edges,
                            f.direct, f.continued, f.truncated, f.landed, f.rounds, f.largest_column, f.largest_row,
                            f.excess_rows, f.raster_vis, f.bfs_region, f.cache_miss_measure, f.transport, f.gpu_sources,
                            f.warm_solve, f.projection, f.readout, f.total_frame_ms, !out.empty());
                const auto& p = provider->profile;
                if (binding && (f.misses || f.projection)) {
                    std::printf("profile build_ms=%.4f prepare_ms=%.4f layout_ms=%.4f geometry_ms=%.4f "
                                "device_pack_ms=%.4f arrivals_ms=%.4f "
                                "flight_ms=%.4f\n",
                                p.build, p.prepare, p.layout, p.geometry, p.pack, p.arrivals, p.flight);
                }
                std::fflush(stdout);
                if (!out.empty()) {
                    dump(out + "/" + std::filesystem::path(pos[0]).stem().string() + "_v" + std::to_string(i + 1),
                         cameras[i], f, engine);
                }
            }
        }
        return 0;
    }
}  // namespace
int main(int argc, char** argv) {
    return setup::run_program(run, argc, argv);
}
