#include "operator_full_frame.hpp"
#include <omp.h>

namespace {
    using namespace bolt::vk::frame;
    void compare(const Result& a, const Result& b) {
        require(a.u.size() == b.u.size() && a.rgb.size() == b.rgb.size(), "Shape mismatch");
        long double diff = 0, norm = 0, mse = 0, sum = 0, other = 0;
        for (size_t i = 0; i < a.u.size(); i++) {
            for (int k = 0; k < 3; k++) {
                long double x = a.u[i][k], d = x - b.u[i][k];
                diff += d * d;
                norm += x * x;
            }
        }
        for (size_t i = 0; i < a.rgb.size(); i++) {
            long double d = srgb(a.rgb[i]) - srgb(b.rgb[i]);
            mse += d * d;
            sum += a.rgb[i];
            other += b.rgb[i];
        }
        long double rel = norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
        long double psnr = mse > 0 ? 10 * std::log10(a.rgb.size() / mse) : INFINITY;
        long double mean = sum > 0 ? std::abs(sum - other) / sum : other;
        std::printf("rounds=%d/%d u_rel_L2=%.9Lg srgb_psnr=%.6Lg rel_mean_err=%.9Lg operator_speedup=%.3fx\n", a.rounds,
                    b.rounds, rel, psnr, mean, a.build / b.build);
        require(rel < .01L && psnr >= 45 && mean <= .005L, "Physics or image parity");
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
    std::string mode = "compare";
    std::vector<std::string> scenes;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() {
            require(++i < argc, "Missing argument");
            return std::string(argv[i]);
        };
        if (a == "--device") {
            cfg.device_index = std::stoi(value());
        } else if (a == "--validation") {
            cfg.enable_validation = true;
        } else if (a == "--audit") {
            o.audit = true;
        } else if (a == "--profile") {
            o.profile = true;
        } else if (a == "--out") {
            o.out = value();
        } else if (a == "--mode") {
            mode = value();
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
            std::puts(
                "vk_operator_full_check [--mode compare|full|cpu|synth] [--device N] [--validation] [--audit] "
                "[--profile] [--out DIR] [--n N] [--K K] [--order N] [--report] [--width W --height H] [scene ...]");
            return 0;
        } else {
            require(!a.starts_with("-"), "Unknown option " + a);
            scenes.push_back(a);
        }
    }
    require(o.n > 0 && o.k > 0 && o.width > 0 && o.height > 0 &&
                (mode == "compare" || mode == "cpu" || mode == "full" || mode == "synth"),
            "Invalid options");
    VkContext ctx(cfg);
    std::printf("device=%d %s threads=%d n=%d K=%d size=%dx%d validation=%d\n", cfg.device_index,
                ctx.features().device_name.c_str(), omp_get_max_threads(), o.n, o.k, o.width, o.height,
                cfg.enable_validation);
    if (scenes.empty()) {
        scenes = {"enclosure", "blog_spheres", "workshop"};
    }
    for (auto& name : scenes) {
        Sources light;
        if (mode == "compare") {
            AssembledScene cache;
            auto ref = run(ctx, name, o, "cpu", light, false, nullptr, &cache);
            auto gpu = run(ctx, name, o, "full", light, true, &cache);
            compare(ref, gpu);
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
