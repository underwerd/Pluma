#include "operator_full_frame.hpp"
#include <omp.h>

namespace {
    using namespace bolt;
    using namespace bolt::vk::frame;
    void compare(const Result& a, const Result& b) {
        require(a.u.size() == b.u.size() && a.rgb.size() == b.rgb.size(), "Shape mismatch");
        CompensatedSum diff, norm, mse, sum, other;
        for (size_t i = 0; i < a.u.size(); i++) {
            for (int k = 0; k < 3; k++) {
                Real x = a.u[i][k], d = x - b.u[i][k];
                diff += d * d;
                norm += x * x;
            }
        }
        for (size_t i = 0; i < a.rgb.size(); i++) {
            Real d = srgb(a.rgb[i]) - srgb(b.rgb[i]);
            mse += d * d;
            sum += a.rgb[i];
            other += b.rgb[i];
        }
        require(norm.value() > 0 && sum.value() > 0, "Empty reference field or image");
        Real rel = std::sqrt(diff.value() / norm.value());
        Real psnr = mse.value() > 0 ? 10 * std::log10(Real(a.rgb.size()) / mse.value()) : INFINITY;
        Real mean = std::abs(sum.value() - other.value()) / sum.value();
        std::printf("rounds=%d/%d u_rel_L2=%.9g srgb_psnr=%.6g rel_mean_err=%.9g operator_speedup=%.3fx\n", a.rounds,
                    b.rounds, rel, psnr, mean, a.build / b.build);
        require(rel < Real(.01) && psnr >= 45 && mean <= Real(.005), "Physics or image parity");
    }
}  // namespace

int main(int argc, char** argv) try {
    using namespace bolt;
    using namespace bolt::vk;
    using namespace bolt::vk::frame;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    numerics_from_args(argc, argv);
    Options o;
    o.read.use_cell_light_mask = o.read.use_spot_shadow_cull = false;
    ContextConfig cfg;
    cfg.device_index = 0;
    std::string mode;
    bool explicit_mode = false;
    std::vector<std::string> scenes;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() {
            require(++i < argc, "Missing argument");
            return std::string(argv[i]);
        };
        if (a == "--device") {
            cfg.device_index = std::stoi(value());
        } else if (a == "--gpu-cold") {
            o.gpu_cold = true;
        } else if (a == "--validation") {
            cfg.enable_validation = true;
        } else if (a == "--operator-only") {
            o.operator_only = true;
        } else if (a == "--audit") {
            o.audit = true;
        } else if (a == "--profile") {
            o.profile = true;
        } else if (a == "--out") {
            o.out = value();
        } else if (a == "--mode") {
            mode = value();
            explicit_mode = true;
        } else if (a == "--n") {
            o.n = std::stoi(value());
        } else if (a == "--K") {
            o.k = std::stoi(value());
        } else if (a == "--width") {
            o.width = std::stoi(value());
        } else if (a == "--height") {
            o.height = std::stoi(value());
        } else if (a == "--order") {
            o.order = std::stoi(value());
        } else if (a == "--report") {
            o.report = true;
        } else if (a == "--help") {
            std::puts("vk_operator_full_check [--mode compare|independent|full|cpu|synth] [--device N] [--validation] "
                      "[--audit] [--gpu-cold] "
                      "[--profile] [--operator-only] [--out DIR] [--n N] [--K K] [--order N] [--report] [--width W "
                      "--height H] [scene ...]\n"
                      "Defaults to compare. With --gpu-cold the default is full. "
                      "Use --gpu-cold --mode independent for a fresh CPU comparison.");
            return 0;
        } else {
            require(!a.starts_with("-"), "Unknown option " + a);
            scenes.push_back(a);
        }
    }
    if (!explicit_mode) {
        mode = o.gpu_cold ? "full" : "compare";
    }
    require(o.n > 0 && o.k > 0 && o.width > 0 && o.height > 0 &&
                (mode == "compare" || mode == "independent" || mode == "cpu" || mode == "full" || mode == "synth"),
            "Invalid options");
    require(!o.operator_only || (mode != "independent" && !o.audit && o.out.empty()),
            "Operator-only timing skips exit export, the post-solve audit and image output");
    require(!o.gpu_cold || (!o.operator_only && mode != "synth" && mode != "cpu"),
            "Use --gpu-cold with full, compare or independent mode");
    VkContext ctx(cfg);
    std::printf("device=%d %s threads=%d n=%d K=%d size=%dx%d validation=%d\n", cfg.device_index,
                ctx.features().device_name.c_str(), omp_get_max_threads(), o.n, o.k, o.width, o.height,
                cfg.enable_validation);
    if (scenes.empty()) {
        scenes = {"enclosure", "blog_spheres", "workshop"};
    }
    for (auto& name : scenes) {
        Sources light;
        if (mode == "compare" || mode == "independent") {
            AssembledScene cache;
            auto ref = run(ctx, name, o, "cpu", light, false, nullptr, o.gpu_cold ? nullptr : &cache);
            auto gpu =
                run(ctx, name, o, "full", light, !o.gpu_cold && mode == "compare", o.gpu_cold ? nullptr : &cache);
            if (o.operator_only) {
                std::printf("paired_build_ms=%.3f/%.3f operator_speedup=%.3fx\n", ref.build, gpu.build,
                            ref.build / gpu.build);
            } else {
                compare(ref, gpu);
            }
        } else {
            run(ctx, name, o, mode, light);
        }
        std::printf("vk_operator_full_check %s PASS\n", name.c_str());
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vk_operator_full_check FAIL %s\n", e.what());
    return 1;
}
