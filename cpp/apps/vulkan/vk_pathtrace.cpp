// Unbiased Vulkan 1.3 Path Tracer Reference CLI driver (Pluma materials + NEE + MIS + Russian
// roulette on shared VkContext / GpuScene / Scene-TLAS).
//
// Usage:
//   vk_pathtrace [--device N] [--spp S] [--batch-spp B] [--time-budget-ms T] [--max-bounces M]
//                [--ref-npy PATH] [--out DIR] [--tag TAG] [--jitter 0|1] [--stream N] SCENE WIDTH HEIGHT

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "bolt/io/npy.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/pathtrace_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

#include "../common/entry.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {

    struct ImageStats {
        double mean = 0.0;
        double mean_r = 0.0, mean_g = 0.0, mean_b = 0.0;
        float min_v = 0.0f, max_v = 0.0f;
        size_t nan_count = 0, inf_count = 0, neg_count = 0;
    };

    ImageStats compute_stats(const std::vector<float>& img) {
        ImageStats s{};
        if (img.empty()) return s;
        s.min_v = img[0];
        s.max_v = img[0];
        double sum = 0.0, sr = 0.0, sg = 0.0, sb = 0.0;
        const size_t npix = img.size() / 3u;
        for (size_t i = 0; i < img.size(); ++i) {
            const float v = img[i];
            if (std::isnan(v)) {
                ++s.nan_count;
                continue;
            }
            if (std::isinf(v)) {
                ++s.inf_count;
                continue;
            }
            if (v < 0.0f) ++s.neg_count;
            s.min_v = std::min(s.min_v, v);
            s.max_v = std::max(s.max_v, v);
            sum += static_cast<double>(v);
            if (i % 3u == 0u) sr += v;
            else if (i % 3u == 1u) sg += v;
            else sb += v;
        }
        s.mean = sum / static_cast<double>(img.size());
        if (npix > 0) {
            s.mean_r = sr / static_cast<double>(npix);
            s.mean_g = sg / static_cast<double>(npix);
            s.mean_b = sb / static_cast<double>(npix);
        }
        return s;
    }

    struct CompareMetrics {
        double ref_mean = 0.0, gpu_mean = 0.0;
        double ref_mean_r = 0.0, ref_mean_g = 0.0, ref_mean_b = 0.0;
        double gpu_mean_r = 0.0, gpu_mean_g = 0.0, gpu_mean_b = 0.0;
        double rel_mean_err = 0.0;         // |gpu_mean - ref_mean| / ref_mean
        double rel_mean_signed = 0.0;      // (gpu_mean - ref_mean) / ref_mean
        double pixel_mae = 0.0;
        double pixel_rmse = 0.0;
        double block8_rmse = 0.0;
        double block8_rel = 0.0;
        double psnr_db = 0.0;              // peak = 1.0 HDR linear
        double psnr_db_refmax = 0.0;       // peak = max(ref)
    };

    CompareMetrics compare_rgb(const std::vector<float>& gpu, const std::vector<float>& ref, int w, int h) {
        CompareMetrics m{};
        const size_t n = std::min(gpu.size(), ref.size());
        if (n == 0) return m;
        const size_t npix = n / 3u;
        double sum_g = 0.0, sum_r = 0.0, sq = 0.0, ab = 0.0;
        double gr = 0.0, gg = 0.0, gb = 0.0, rr = 0.0, rg = 0.0, rb = 0.0;
        float max_ref = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(gpu[i]);
            const double r = static_cast<double>(ref[i]);
            sum_g += g;
            sum_r += r;
            const double d = g - r;
            sq += d * d;
            ab += std::fabs(d);
            if (ref[i] > max_ref) max_ref = ref[i];
            if (i % 3u == 0u) { gr += g; rr += r; }
            else if (i % 3u == 1u) { gg += g; rg += r; }
            else { gb += g; rb += r; }
        }
        m.gpu_mean = sum_g / static_cast<double>(n);
        m.ref_mean = sum_r / static_cast<double>(n);
        m.rel_mean_err = m.ref_mean > 1e-12 ? std::fabs(m.gpu_mean - m.ref_mean) / m.ref_mean : 0.0;
        m.rel_mean_signed = m.ref_mean > 1e-12 ? (m.gpu_mean - m.ref_mean) / m.ref_mean : 0.0;
        m.pixel_rmse = std::sqrt(sq / static_cast<double>(n));
        m.pixel_mae = ab / static_cast<double>(n);
        if (npix > 0) {
            const double inv_np = 1.0 / static_cast<double>(npix);
            m.gpu_mean_r = gr * inv_np; m.gpu_mean_g = gg * inv_np; m.gpu_mean_b = gb * inv_np;
            m.ref_mean_r = rr * inv_np; m.ref_mean_g = rg * inv_np; m.ref_mean_b = rb * inv_np;
        }
        m.psnr_db = m.pixel_rmse > 0.0 ? 20.0 * std::log10(1.0 / m.pixel_rmse) : 99.0;
        m.psnr_db_refmax = (m.pixel_rmse > 0.0 && max_ref > 0.0f)
                               ? 20.0 * std::log10(static_cast<double>(max_ref) / m.pixel_rmse)
                               : 99.0;

        const int bx_n = (w + 7) / 8;
        const int by_n = (h + 7) / 8;
        double b_sq = 0.0, b_ref2 = 0.0;
        int b_cnt = 0;
        for (int by = 0; by < by_n; ++by) {
            for (int bx = 0; bx < bx_n; ++bx) {
                double bg[3] = {0.0, 0.0, 0.0};
                double br[3] = {0.0, 0.0, 0.0};
                int pix = 0;
                for (int dy = 0; dy < 8 && by * 8 + dy < h; ++dy) {
                    for (int dx = 0; dx < 8 && bx * 8 + dx < w; ++dx) {
                        const size_t idx = (static_cast<size_t>(by * 8 + dy) * w + (bx * 8 + dx)) * 3u;
                        if (idx + 2u >= n) continue;
                        for (int ch = 0; ch < 3; ++ch) {
                            bg[ch] += static_cast<double>(gpu[idx + ch]);
                            br[ch] += static_cast<double>(ref[idx + ch]);
                        }
                        ++pix;
                    }
                }
                if (pix > 0) {
                    for (int ch = 0; ch < 3; ++ch) {
                        bg[ch] /= pix;
                        br[ch] /= pix;
                        const double d = bg[ch] - br[ch];
                        b_sq += d * d;
                        b_ref2 += br[ch] * br[ch];
                    }
                    b_cnt += 3;
                }
            }
        }
        m.block8_rmse = b_cnt > 0 ? std::sqrt(b_sq / b_cnt) : 0.0;
        m.block8_rel = b_ref2 > 0.0 ? std::sqrt(b_sq / b_ref2) : 0.0;
        return m;
    }

    // Minimal .npy reader supporting little-endian float32 (<f4) and float64 (<f8) arrays.
    std::vector<float> load_npy_float(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("vk_pathtrace: cannot open ref npy: " + path);

        char magic[6];
        in.read(magic, 6);
        if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
            throw std::runtime_error("vk_pathtrace: invalid npy magic in " + path);
        }
        unsigned char ver[2];
        in.read(reinterpret_cast<char*>(ver), 2);
        uint32_t header_len = 0;
        if (ver[0] == 1) {
            unsigned char lb[2];
            in.read(reinterpret_cast<char*>(lb), 2);
            header_len = static_cast<uint32_t>(lb[0]) | (static_cast<uint32_t>(lb[1]) << 8);
        } else {
            unsigned char lb[4];
            in.read(reinterpret_cast<char*>(lb), 4);
            header_len = static_cast<uint32_t>(lb[0]) | (static_cast<uint32_t>(lb[1]) << 8) |
                         (static_cast<uint32_t>(lb[2]) << 16) | (static_cast<uint32_t>(lb[3]) << 24);
        }
        if (header_len == 0 || header_len > (1u << 20)) {
            throw std::runtime_error("vk_pathtrace: bad npy header length in " + path);
        }
        std::string header(header_len, ' ');
        in.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (!in) throw std::runtime_error("vk_pathtrace: short npy header in " + path);
        if (header.find("'fortran_order': True") != std::string::npos ||
            header.find("\"fortran_order\": True") != std::string::npos) {
            throw std::runtime_error("vk_pathtrace: Fortran-order npy not supported: " + path);
        }

        bool is_f8 = header.find("<f8") != std::string::npos || header.find("|f8") != std::string::npos ||
                     header.find("=f8") != std::string::npos;
        bool is_f4 = header.find("<f4") != std::string::npos || header.find("|f4") != std::string::npos ||
                     header.find("=f4") != std::string::npos;
        if (!is_f4 && !is_f8) {
            throw std::runtime_error("vk_pathtrace: ref npy must be <f4 or <f8: " + path);
        }

        const std::string shape_key = header.find("'shape'") != std::string::npos ? "'shape'" : "\"shape\"";
        const size_t sk = header.find(shape_key);
        const size_t lp = sk != std::string::npos ? header.find('(', sk) : std::string::npos;
        const size_t rp = lp != std::string::npos ? header.find(')', lp) : std::string::npos;
        if (lp == std::string::npos || rp == std::string::npos) {
            throw std::runtime_error("vk_pathtrace: npy shape missing in " + path);
        }
        std::vector<size_t> dims;
        std::string dstr = header.substr(lp + 1, rp - lp - 1);
        size_t pos = 0;
        while (pos < dstr.size()) {
            size_t comma = dstr.find(',', pos);
            std::string tok = dstr.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const size_t first = tok.find_first_of("0123456789");
            if (first != std::string::npos) {
                dims.push_back(std::stoull(tok.substr(first)));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        size_t count = dims.empty() ? 0 : 1;
        for (size_t d : dims) count *= d;

        std::vector<float> out(count, 0.0f);
        if (count == 0) return out;
        if (is_f4) {
            in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
            if (!in) throw std::runtime_error("vk_pathtrace: short npy float data in " + path);
        } else {
            std::vector<double> tmp(count, 0.0);
            in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(count * sizeof(double)));
            if (!in) throw std::runtime_error("vk_pathtrace: short npy double data in " + path);
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(tmp[i]);
        }
        return out;
    }

    bool env_enables_validation() {
        const char* v = std::getenv("VK_INSTANCE_LAYERS");
        return v != nullptr && std::string(v).find("VK_LAYER_KHRONOS_validation") != std::string::npos;
    }

    void print_usage(const char* argv0) {
        std::printf("Usage: %s [--device N] [--spp S] [--batch-spp B] [--time-budget-ms T] [--max-bounces M] "
                    "[--ref-npy PATH] [--out DIR] [--tag TAG] [--jitter 0|1] [--roulette-from N] "
                    "[--max-sharp-bounces N] [--stream N] SCENE WIDTH HEIGHT\n",
                    argv0);
    }

}  // namespace

static int program_main(int argc, char** argv) {
    int device_index = -1;
    uint32_t spp = 64;
    bool spp_explicit = false;
    uint32_t batch_spp = 1;
    double time_budget_ms = 0.0;
    uint32_t max_bounces = 16;
    uint32_t roulette_from = 3;
    uint32_t max_sharp_bounces = 64;
    uint64_t stream = 0;
    bool jitter = true;
    bool enable_nee = true;
    bool validate = false;
    std::string ref_npy;
    std::string out_dir = BOLT_OUT_DIR;
    std::string tag;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string inline_val;
        bool has_inline = false;
        if (a.rfind("--", 0) == 0) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                inline_val = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_inline = true;
            }
        }
        auto next_val = [&](const char* name) -> std::string {
            if (has_inline) return inline_val;
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for option ") + name);
            }
            return std::string(argv[++i]);
        };

        if (a == "--device") {
            device_index = std::stoi(next_val("--device"));
        } else if (a == "--spp") {
            spp = static_cast<uint32_t>(std::max(0, std::stoi(next_val("--spp"))));
            spp_explicit = true;
        } else if (a == "--batch-spp") {
            batch_spp = static_cast<uint32_t>(std::max(1, std::stoi(next_val("--batch-spp"))));
        } else if (a == "--time-budget-ms") {
            time_budget_ms = std::stod(next_val("--time-budget-ms"));
        } else if (a == "--max-bounces") {
            max_bounces = static_cast<uint32_t>(std::max(1, std::stoi(next_val("--max-bounces"))));
        } else if (a == "--roulette-from") {
            roulette_from = static_cast<uint32_t>(std::max(0, std::stoi(next_val("--roulette-from"))));
        } else if (a == "--max-sharp-bounces") {
            max_sharp_bounces = static_cast<uint32_t>(std::max(1, std::stoi(next_val("--max-sharp-bounces"))));
        } else if (a == "--stream") {
            stream = std::stoull(next_val("--stream"));
        } else if (a == "--jitter") {
            jitter = std::stoi(next_val("--jitter")) != 0;
        } else if (a == "--no-jitter") {
            jitter = false;
        } else if (a == "--no-nee") {
            enable_nee = false;
        } else if (a == "--ref-npy") {
            ref_npy = next_val("--ref-npy");
        } else if (a == "--out") {
            out_dir = next_val("--out");
        } else if (a == "--tag") {
            tag = next_val("--tag");
        } else if (a == "--validate" || a == "--validation") {
            validate = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a.rfind("--", 0) == 0) {
            throw std::invalid_argument("unknown option: " + a);
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() < 3) {
        print_usage(argv[0]);
        return 2;
    }
    const std::string scene_name = pos[0];
    const int width = std::stoi(pos[1]);
    const int height = std::stoi(pos[2]);
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("invalid resolution");
    }
    if (time_budget_ms > 0.0 && !spp_explicit) {
        spp = 0;  // uncapped samples in equal-time mode
    }

    std::filesystem::create_directories(out_dir);

    ContextConfig cfg{};
    cfg.device_index = device_index;
    cfg.enable_validation = validate || env_enables_validation();

    VkContext ctx(cfg);
    std::printf("[vk_pathtrace] GPU: %s | Vulkan %u.%u.%u | validation=%d\n", ctx.features().device_name.c_str(),
                VK_API_VERSION_MAJOR(ctx.features().api_version), VK_API_VERSION_MINOR(ctx.features().api_version),
                VK_API_VERSION_PATCH(ctx.features().api_version), cfg.enable_validation ? 1 : 0);
    std::fflush(stdout);

    Scene scene = load_scene(scene_name, width, height);
    GpuScene gpu_scene = upload_scene(ctx, scene);

    GpuCamera gcam = make_gpu_camera(scene.camera, gpu_scene.info.scene_radius);
    gcam.width = static_cast<uint32_t>(width);
    gcam.height = static_cast<uint32_t>(height);

    PathTraceResult pt_res;
    {
        PathtraceGpu pt(ctx, gpu_scene);
        std::printf("[vk_pathtrace] Scene tris=%u mats=%u cells=%u lights(area=%u pt=%u spot=%u dir=%u) "
                    "pipeline_compile_ms=%.2f\n",
                    gpu_scene.info.triangle_count, gpu_scene.info.material_count, gpu_scene.info.cell_count,
                    gpu_scene.info.area_light_count, gpu_scene.info.point_lamp_count,
                    gpu_scene.info.spot_lamp_count, gpu_scene.info.directional_lamp_count,
                    pt.pipeline_compile_ms());
        std::fflush(stdout);

        PathTraceOptions opts{};
        opts.max_bounces = max_bounces;
        opts.roulette_from = roulette_from;
        opts.max_sharp_bounces = max_sharp_bounces;
        opts.stream = stream;
        opts.jitter = jitter;
        opts.enable_nee = enable_nee;

        if (time_budget_ms > 0.0) {
            pt_res = pt.render_time_budget(gcam, time_budget_ms, batch_spp, spp, opts);
        } else {
            pt_res = pt.render_spp(gcam, spp, batch_spp, opts);
        }
    }

    destroy_scene(ctx, gpu_scene);

    const PathTraceStats& st = pt_res.stats;
    const ImageStats is = compute_stats(pt_res.rgb);

    std::vector<Real> rgb_real(pt_res.rgb.begin(), pt_res.rgb.end());
    const std::string base_name =
        out_dir + "/" + scene_name + "_vk_pt" + (tag.empty() ? std::string() : "_" + tag);
    write_picture(base_name, width, height, rgb_real);

    std::printf("spp_completed=%llu\n", static_cast<unsigned long long>(st.spp_completed));
    std::printf("total_gpu_ms=%.6f\n", st.total_gpu_ms);
    std::printf("ms_per_spp=%.6f\n", st.ms_per_spp);
    std::printf("primary_rays=%llu\n", static_cast<unsigned long long>(st.primary_rays));
    std::printf("bounce_rays=%llu\n", static_cast<unsigned long long>(st.bounce_rays));
    std::printf("shadow_rays=%llu\n", static_cast<unsigned long long>(st.shadow_rays));
    std::printf("total_rays=%llu\n", static_cast<unsigned long long>(st.total_rays));
    std::printf("total_segments=%llu\n", static_cast<unsigned long long>(st.total_segments));
    std::printf("segments_per_pixel=%.6f\n", st.segments_per_pixel);
    std::printf("segments_per_pixel_per_spp=%.6f\n", st.segments_per_pixel_per_spp);
    std::printf("Msegs/s=%.3f\n", st.msegs_per_s);
    std::printf("mean=%.8f\nmean_r=%.8f\nmean_g=%.8f\nmean_b=%.8f\n", is.mean, is.mean_r, is.mean_g, is.mean_b);
    std::printf("min=%.8f\nmax=%.8f\nnan=%zu\ninf=%zu\nneg=%zu\nshader_nan=%llu\n", is.min_v, is.max_v,
                is.nan_count, is.inf_count, is.neg_count,
                static_cast<unsigned long long>(st.shader_nan_samples));
    std::printf("out_base=%s\n", base_name.c_str());

    if (!ref_npy.empty()) {
        const std::vector<float> ref = load_npy_float(ref_npy);
        const size_t expected = static_cast<size_t>(width) * height * 3u;
        if (ref.size() != expected) {
            throw std::runtime_error("ref npy element count mismatch (expected H*W*3)");
        }
        const CompareMetrics cm = compare_rgb(pt_res.rgb, ref, width, height);
        std::printf("ref_mean=%.8f\nref_mean_r=%.8f\nref_mean_g=%.8f\nref_mean_b=%.8f\n",
                    cm.ref_mean, cm.ref_mean_r, cm.ref_mean_g, cm.ref_mean_b);
        std::printf("rel_mean_err=%.6f\nrel_mean_err_pct=%.4f\nrel_mean_signed_pct=%.4f\n", cm.rel_mean_err,
                    100.0 * cm.rel_mean_err, 100.0 * cm.rel_mean_signed);
        std::printf("pixel_MAE=%.8f\npixel_RMSE=%.8f\nblock8_RMSE=%.8f\nblock8_rel=%.6f\nblock8_rel_pct=%.4f\n",
                    cm.pixel_mae, cm.pixel_rmse, cm.block8_rmse, cm.block8_rel, 100.0 * cm.block8_rel);
        std::printf("PSNR_dB=%.4f\nPSNR_dB_refmax=%.4f\n", cm.psnr_db, cm.psnr_db_refmax);
        std::printf("[vk_pathtrace] %s %dx%d spp=%llu gpu=%.3f ms ms/spp=%.4f Msegs/s=%.2f | mean=%.6f ref_mean=%.6f "
                    "rel_mean_err=%.3f%% | MAE=%.6f RMSE=%.6f b8_RMSE=%.6f b8_rel=%.3f%% PSNR=%.2f dB\n",
                    scene_name.c_str(), width, height, static_cast<unsigned long long>(st.spp_completed),
                    st.total_gpu_ms, st.ms_per_spp, st.msegs_per_s, cm.gpu_mean, cm.ref_mean,
                    100.0 * cm.rel_mean_err, cm.pixel_mae, cm.pixel_rmse, cm.block8_rmse, 100.0 * cm.block8_rel,
                    cm.psnr_db);
    } else {
        std::printf("[vk_pathtrace] %s %dx%d spp=%llu gpu=%.3f ms ms/spp=%.4f segs=%llu Msegs/s=%.2f seg/px=%.2f | "
                    "mean=%.6f min=%.5f max=%.4f nan=%zu inf=%zu neg=%zu -> %s.npy\n",
                    scene_name.c_str(), width, height, static_cast<unsigned long long>(st.spp_completed),
                    st.total_gpu_ms, st.ms_per_spp, static_cast<unsigned long long>(st.total_segments),
                    st.msegs_per_s, st.segments_per_pixel, is.mean, is.min_v, is.max_v, is.nan_count,
                    is.inf_count, is.neg_count, base_name.c_str());
    }

    const bool clean = (is.nan_count == 0 && is.inf_count == 0 && is.neg_count == 0 && st.shader_nan_samples == 0);
    return clean ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
