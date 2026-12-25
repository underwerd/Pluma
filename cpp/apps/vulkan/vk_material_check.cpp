// Certification of GLSL keyed RNG (keyed_rng.glsl) and material/lamp laws (material_eval.glsl)
// against Pluma's CPU single-precision laws on Vulkan (RTX 3090 GPU 2 by default).
// Usage: vk_material_check [--device N]
//
// Exit status: 0 iff every parity gate passes with 0 NaN/Inf in outputs, else non-zero.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/normal_map.hpp"
#include "bolt/material/opacity.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/scene/texture.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

static_assert(sizeof(bolt::vk::GpuMaterial) == 128);
static_assert(sizeof(bolt::vk::GpuTextureDesc) == 32);
static_assert(sizeof(bolt::vk::GpuPointLamp) == 32);
static_assert(sizeof(bolt::vk::GpuSpotLamp) == 48);
static_assert(sizeof(bolt::vk::GpuDirectionalLamp) == 32);

static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_EMITTER) == 1);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_EMITTER_U) == 2);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_EMITTER_V) == 3);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_DIRECTION_U) == 4);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_DIRECTION_V) == 5);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_FLIGHT) == 6);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_LOBE) == 7);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_BRANCH) == 8);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_PENCIL_SHIFT_A) == 9);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_PENCIL_SHIFT_B) == 10);
static_assert(static_cast<std::uint64_t>(bolt::PURPOSE_ROULETTE) == 11);

namespace {

    constexpr float PI_F = 3.14159265358979323846f;
    constexpr float LAMP_DIST_INF = 3.0e38f;
    constexpr std::size_t IN_CAPACITY_WORDS = 1u << 18;
    constexpr std::size_t OUT_CAPACITY_WORDS = 1u << 18;
    constexpr std::size_t ROUGH_TABLE_FLOATS = 7056;

    constexpr uint32_t MODE_KEYED = 0;
    constexpr uint32_t MODE_DIELECTRIC = 1;
    constexpr uint32_t MODE_ROUGH_RESPONSE = 2;
    constexpr uint32_t MODE_ROUGH_SAMPLE = 3;
    constexpr uint32_t MODE_CLEARCOAT = 4;
    constexpr uint32_t MODE_OPACITY = 5;
    constexpr uint32_t MODE_SPOT_LAMP = 6;
    constexpr uint32_t MODE_POINT_DIR_LAMP = 7;
    constexpr uint32_t MODE_LAMBERT_MIRROR = 8;
    constexpr uint32_t MODE_NORMAL_MAP = 9;
    constexpr uint32_t MODE_TEXTURE = 10;

    float bits_to_f(std::uint32_t u) {
        return std::bit_cast<float>(u);
    }

    std::uint32_t f_to_bits(float f) {
        return std::bit_cast<std::uint32_t>(f);
    }

    void put_f(std::vector<std::uint32_t>& v, std::size_t at, float f) {
        v[at] = f_to_bits(f);
    }

    void put_v2(std::vector<std::uint32_t>& v, std::size_t at, bolt::Vec2 a) {
        v[at] = f_to_bits(a.x);
        v[at + 1] = f_to_bits(a.y);
    }

    void put_v3(std::vector<std::uint32_t>& v, std::size_t at, bolt::Vec3 a) {
        v[at] = f_to_bits(a.x);
        v[at + 1] = f_to_bits(a.y);
        v[at + 2] = f_to_bits(a.z);
    }

    void put_u64(std::vector<std::uint32_t>& v, std::size_t at, std::uint64_t x) {
        v[at] = static_cast<std::uint32_t>(x & 0xffffffffULL);
        v[at + 1] = static_cast<std::uint32_t>(x >> 32);
    }

    std::uint64_t get_u64(const std::vector<std::uint32_t>& v, std::size_t at) {
        return static_cast<std::uint64_t>(v[at]) | (static_cast<std::uint64_t>(v[at + 1]) << 32);
    }

    struct Rng {
        std::mt19937_64 mt;
        explicit Rng(std::uint64_t seed) : mt(seed) {}
        float u01() { return static_cast<float>(mt() >> 40) * (1.0f / 16777216.0f); }
        float range(float a, float b) { return a + (b - a) * u01(); }
        bolt::Vec3 unit() {
            const float z = range(-1.0f, 1.0f);
            const float phi = range(0.0f, 2.0f * PI_F);
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            return {r * std::cos(phi), r * std::sin(phi), z};
        }
    };

    // Per-field parity statistics.
    //   max_abs: max |gpu - cpu|.
    //   max_rel: max |gpu - cpu| / max(|cpu|, 1e-6) over scalar components.
    //   max_vrel: for add_vec3, max over items of max_c |gpu_c - cpu_c| / max(max_k |cpu_k|, 1e-6).
    //   bad: count of components failing the gate predicate (nonfinite inputs excluded, counted separately).
    struct FieldStat {
        double max_abs = 0.0;
        double max_rel = 0.0;
        double max_vrel = 0.0;
        uint64_t nonfinite = 0;
        uint64_t bad = 0;
        double tol_abs = 1e-5;
        double tol_rel = 1e-4;
        bool abs_or_rel = false;  // false: abs gate (ad < tol_abs); true: (ad < tol_abs || rel < tol_rel)

        void add(float gpu, float ref) {
            if (!std::isfinite(gpu) || !std::isfinite(ref)) {
                ++nonfinite;
                return;
            }
            const double ad = std::fabs(static_cast<double>(gpu) - static_cast<double>(ref));
            const double rd = ad / std::max(std::fabs(static_cast<double>(ref)), static_cast<double>(1e-6));
            max_abs = std::max(max_abs, ad);
            max_rel = std::max(max_rel, rd);
            const bool ok = abs_or_rel ? (ad < tol_abs || rd < tol_rel) : (ad < tol_abs);
            if (!ok) {
                ++bad;
            }
        }

        void add_vec3(const std::vector<std::uint32_t>& g, std::size_t off, bolt::Vec3 ref) {
            const double vs = std::max({std::fabs(static_cast<double>(ref.x)),
                                        std::fabs(static_cast<double>(ref.y)),
                                        std::fabs(static_cast<double>(ref.z))});
            const double vden = std::max(vs, static_cast<double>(1e-6));
            double item_rel = 0.0;
            for (int c = 0; c < 3; ++c) {
                const float gv = bits_to_f(g[off + static_cast<std::size_t>(c)]);
                add(gv, static_cast<float>(ref[c]));
                if (std::isfinite(gv) && std::isfinite(static_cast<float>(ref[c]))) {
                    item_rel = std::max(item_rel, std::fabs(static_cast<double>(gv) - static_cast<double>(ref[c])) / vden);
                }
            }
            max_vrel = std::max(max_vrel, item_rel);
        }

        bool pass() const { return nonfinite == 0 && bad == 0; }
    };

    struct GroupResult {
        std::string name;
        double max_abs = 0.0;
        double max_rel = 0.0;
        uint64_t nonfinite = 0;
        bool pass = false;
        std::string note;
    };

    std::string fmt_vrel(const char* label, const FieldStat& st) {
        char b[128];
        std::snprintf(b, sizeof(b), "%s(abs=%.3e,vrel=%.3e) ", label, st.max_abs, st.max_vrel);
        return b;
    }

    std::string fmt_srel(const char* label, const FieldStat& st) {
        char b[128];
        std::snprintf(b, sizeof(b), "%s(abs=%.3e,rel=%.3e) ", label, st.max_abs, st.max_rel);
        return b;
    }

    void accumulate_group(GroupResult& g, const std::vector<const FieldStat*>& stats, bool ok) {
        for (const FieldStat* st : stats) {
            g.max_abs = std::max(g.max_abs, st->max_abs);
            g.max_rel = std::max(g.max_rel, st->max_rel);
            g.nonfinite += st->nonfinite;
        }
        g.pass = ok && g.nonfinite == 0;
    }

    std::uint32_t synth_texel_word(std::uint32_t k) {
        std::uint32_t h = (k * 2654435761u) ^ (k * 40503u + 0x9e3779b9u) ^ 0x5bd1e995u;
        h ^= h >> 13;
        const std::uint32_t b0 = (h >> 8) & 255u;
        const std::uint32_t b1 = (h >> 16) & 255u;
        const std::uint32_t b2 = (h >> 24) & 255u;
        const std::uint32_t b3 = (h >> 3) & 255u;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    float cpu_fresnel_eta(float cos_i, float eta) {
        const float sin_t2 = (1.0f - cos_i * cos_i) / (eta * eta);
        if (sin_t2 > 1.0f) {
            return 1.0f;
        }
        const float cos_t = std::sqrt(1.0f - sin_t2);
        const float rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
        const float rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
        return 0.5f * (rs * rs + rp * rp);
    }

    float cpu_spot_law_c(float ci, float co, float cc) {
        if (cc >= ci) {
            return 1.0f;
        }
        if (!(ci > co)) {
            return 0.0f;
        }
        const float s = std::clamp((cc - co) / (ci - co), 0.0f, 1.0f);
        return s * s;
    }

    bolt::Vec3 cpu_about(bolt::Vec3 n, float cc, float phi) {
        const bolt::Vec3 h = std::fabs(n.x) < 0.5f ? bolt::Vec3{1.0f, 0.0f, 0.0f} : bolt::Vec3{0.0f, 1.0f, 0.0f};
        const bolt::Vec3 a = bolt::normalize(h - bolt::dot(h, n) * n);
        const bolt::Vec3 b = bolt::cross(n, a);
        const float s = std::sqrt(std::max(0.0f, 1.0f - cc * cc));
        return bolt::normalize((s * std::cos(phi)) * a + (s * std::sin(phi)) * b + cc * n);
    }

    int wrap_cpu(long i, long n, int mode) {
        long r = 0;
        if (mode == 1) {
            r = i < 0 ? 0 : (i >= n ? n - 1 : i);
        } else if (mode == 2) {
            const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
            r = m < n ? m : 2 * n - 1 - m;
        } else {
            r = ((i % n) + n) % n;
        }
        return static_cast<int>(r);
    }

    class CheckRunner {
    public:
        explicit CheckRunner(int device_index) {
            bolt::vk::ContextConfig cfg;
            cfg.device_index = device_index;
            ctx_ = std::make_unique<bolt::vk::VkContext>(cfg);

            const bolt::RoughTableData rt = bolt::rough_table_data();
            if (rt.nodes != 48) {
                throw std::runtime_error("rough_table_data nodes != 48");
            }
            std::vector<float> rough;
            rough.reserve(ROUGH_TABLE_FLOATS);
            auto append = [&](const float* p, std::size_t n) {
                for (std::size_t i = 0; i < n; ++i) {
                    rough.push_back(p[i]);
                }
            };
            // Packed order matching BOLT_ROUGH_OFF_* in material_eval.glsl.
            append(rt.a1, 48u * 48u);
            append(rt.a5, 48u * 48u);
            append(rt.mean1, 48u);
            append(rt.mean5, 48u);
            append(rt.cumulative, 48u * 48u);
            append(rt.total, 48u);
            if (rough.size() != ROUGH_TABLE_FLOATS) {
                throw std::runtime_error("rough table size mismatch");
            }
            rough_buf_ = ctx_->create_device_buffer(rough, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

            in_buf_ = ctx_->create_buffer(IN_CAPACITY_WORDS * sizeof(std::uint32_t),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            out_buf_ = ctx_->create_buffer(OUT_CAPACITY_WORDS * sizeof(std::uint32_t),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

            std::vector<VkDescriptorSetLayoutBinding> bindings(3);
            for (uint32_t i = 0; i < 3; ++i) {
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            }
            pipe_ = ctx_->create_compute_pipeline(bolt::vk::VkContext::shader_path("material_check.comp.spv"),
                                                  bindings, 8);

            VkDescriptorBufferInfo bi[3] = {
                {rough_buf_.handle, 0, rough_buf_.size},
                {in_buf_.handle, 0, in_buf_.size},
                {out_buf_.handle, 0, out_buf_.size},
            };
            VkWriteDescriptorSet w[3]{};
            for (uint32_t i = 0; i < 3; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = pipe_.desc_set;
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &bi[i];
            }
            vkUpdateDescriptorSets(ctx_->device(), 3, w, 0, nullptr);
        }

        ~CheckRunner() {
            if (ctx_) {
                ctx_->destroy_compute_pipeline(pipe_);
                ctx_->destroy_buffer(in_buf_);
                ctx_->destroy_buffer(out_buf_);
                ctx_->destroy_buffer(rough_buf_);
            }
        }

        CheckRunner(const CheckRunner&) = delete;
        CheckRunner& operator=(const CheckRunner&) = delete;

        const bolt::vk::VkContext& ctx() const { return *ctx_; }

        std::vector<std::uint32_t> run(uint32_t mode, const std::vector<std::uint32_t>& in_words,
                                       uint32_t count, uint32_t out_stride_words) const {
            if (in_words.size() > IN_CAPACITY_WORDS ||
                static_cast<std::size_t>(count) * out_stride_words > OUT_CAPACITY_WORDS) {
                throw std::runtime_error("test buffer capacity exceeded");
            }
            const std::size_t out_words = static_cast<std::size_t>(count) * out_stride_words;
            std::memcpy(in_buf_.mapped, in_words.data(), in_words.size() * sizeof(std::uint32_t));
            std::memset(out_buf_.mapped, 0, out_words * sizeof(std::uint32_t));

            struct Push {
                uint32_t mode;
                uint32_t count;
            } push{mode, count};

            ctx_->immediate_submit([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &pipe_.desc_set, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
                vkCmdDispatch(cmd, (count + 63u) / 64u, 1, 1);
            });

            std::vector<std::uint32_t> out(out_words);
            std::memcpy(out.data(), out_buf_.mapped, out_words * sizeof(std::uint32_t));
            return out;
        }

    private:
        std::unique_ptr<bolt::vk::VkContext> ctx_;
        bolt::vk::GpuBuffer rough_buf_{};
        bolt::vk::GpuBuffer in_buf_{};
        bolt::vk::GpuBuffer out_buf_{};
        bolt::vk::ComputePipeline pipe_{};
    };

    GroupResult test_keyed(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "keyed_uniform";
        constexpr uint32_t N = 10000;
        std::vector<std::uint32_t> in(N * 8u);
        std::vector<std::array<std::uint64_t, 4>> keys(N);

        for (uint32_t i = 0; i < N; ++i) {
            std::uint64_t s = 0, sid = 0, eid = 0, p = 0;
            if (i == 0) {
                s = 0; sid = 0; eid = 0; p = 0;
            } else if (i == 1) {
                s = ~0ULL; sid = ~0ULL; eid = ~0ULL; p = ~0ULL;
            } else if (i < 66) {
                const uint32_t bit = (i - 2) % 32;
                s = (1ULL << bit) | ((i & 1u) ? (1ULL << (bit + 32)) : 0ULL);
                sid = 1ULL << (63 - (bit % 64));
                eid = 0xffffffff00000000ULL ^ (1ULL << bit);
                p = static_cast<std::uint64_t>((i % 11) + 1);
            } else {
                s = rng.mt();
                sid = rng.mt();
                eid = rng.mt();
                p = (i % 2 == 0) ? static_cast<std::uint64_t>((i % 11) + 1) : rng.mt();
            }
            keys[i] = {s, sid, eid, p};
            put_u64(in, i * 8u + 0u, s);
            put_u64(in, i * 8u + 2u, sid);
            put_u64(in, i * 8u + 4u, eid);
            put_u64(in, i * 8u + 6u, p);
        }

        const auto out = runner.run(MODE_KEYED, in, N, 12);
        double max_abs = 0.0;
        uint64_t bit_mismatch = 0, chain_mismatch = 0, u64_mismatch = 0, nonfinite = 0, range_fail = 0;
        uint64_t purpose_mismatch = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const auto& k = keys[i];
            const float cpu_u = static_cast<float>(bolt::keyed_uniform(k[0], k[1], k[2], k[3]));
            const float gpu_u = bits_to_f(out[i * 12u + 0u]);
            const float gpu_chain = bits_to_f(out[i * 12u + 1u]);

            const uint64_t cpu_kp = bolt::mix64(bolt::mix64(k[0]) ^ k[1]);
            const uint64_t cpu_ke = bolt::mix64(cpu_kp ^ k[2]);

            if (f_to_bits(gpu_u) != f_to_bits(cpu_u)) {
                ++bit_mismatch;
            }
            if (f_to_bits(gpu_chain) != f_to_bits(gpu_u) || f_to_bits(gpu_chain) != f_to_bits(cpu_u)) {
                ++chain_mismatch;
            }
            if (get_u64(out, i * 12u + 2u) != bolt::mix64(k[0] ^ k[1] ^ k[2] ^ k[3]) ||
                get_u64(out, i * 12u + 4u) != cpu_kp || get_u64(out, i * 12u + 6u) != cpu_ke) {
                ++u64_mismatch;
            }
            const float u_l = bits_to_f(out[i * 12u + 8u]);
            const float u_f = bits_to_f(out[i * 12u + 9u]);
            const float u_pb = bits_to_f(out[i * 12u + 10u]);
            const float u_r = bits_to_f(out[i * 12u + 11u]);
            if (f_to_bits(u_l) != f_to_bits(static_cast<float>(
                                   bolt::keyed_uniform(k[0], k[1], k[2], static_cast<std::uint64_t>(bolt::PURPOSE_LOBE)))) ||
                f_to_bits(u_f) != f_to_bits(static_cast<float>(
                                    bolt::keyed_uniform(k[0], k[1], k[2], static_cast<std::uint64_t>(bolt::PURPOSE_FLIGHT)))) ||
                f_to_bits(u_pb) != f_to_bits(static_cast<float>(
                                     bolt::keyed_uniform(k[0], k[1], k[2], static_cast<std::uint64_t>(bolt::PURPOSE_PENCIL_SHIFT_B)))) ||
                f_to_bits(u_r) != f_to_bits(static_cast<float>(
                                    bolt::keyed_uniform(k[0], k[1], k[2], static_cast<std::uint64_t>(bolt::PURPOSE_ROULETTE))))) {
                ++purpose_mismatch;
            }
            const float vals[6] = {gpu_u, gpu_chain, u_l, u_f, u_pb, u_r};
            for (float v : vals) {
                if (!std::isfinite(v)) {
                    ++nonfinite;
                } else if (!(v >= 0.0f && v < 1.0f)) {
                    ++range_fail;
                }
            }
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(gpu_u) - static_cast<double>(cpu_u)));
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(gpu_chain) - static_cast<double>(cpu_u)));
        }
        g.max_abs = max_abs;
        g.nonfinite = nonfinite;
        g.pass = (bit_mismatch == 0 && chain_mismatch == 0 && u64_mismatch == 0 && purpose_mismatch == 0 &&
                  nonfinite == 0 && range_fail == 0 && max_abs == 0.0);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "N=%u bit_mismatch=%llu chain_mismatch=%llu u64_mismatch=%llu purpose_mismatch=%llu range_fail=%llu "
                      "(key_number(key_event(key_path)) == keyed_uniform bit-for-bit)",
                      N, static_cast<unsigned long long>(bit_mismatch),
                      static_cast<unsigned long long>(chain_mismatch),
                      static_cast<unsigned long long>(u64_mismatch),
                      static_cast<unsigned long long>(purpose_mismatch),
                      static_cast<unsigned long long>(range_fail));
        g.note = buf;
        return g;
    }

    GroupResult test_dielectric(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "smooth_dielectric";
        constexpr uint32_t N = 1000;
        std::vector<std::uint32_t> in(N * 12u);
        std::vector<bolt::Vec3> ds(N), ns(N), attens(N);
        std::vector<float> nis(N), nts(N), dists(N);
        uint32_t tir_count = 0, refr_count = 0;

        for (uint32_t i = 0; i < N; ++i) {
            float n_i = (i % 5 == 0) ? 1.0f + 0.05f * float(i % 40) : rng.range(1.02f, 2.6f);
            float n_t = (i % 3 == 0) ? 1.0f : rng.range(1.02f, 2.6f);
            if (i % 10 == 0) {
                n_i = 1.5f;
                n_t = 1.0f;
            } else if (i % 10 == 1) {
                n_i = 1.0f;
                n_t = 1.5f;
            }
            n_i = std::max(1.01f, n_i);
            n_t = std::max(1.0f, n_t);

            // Keep a 1e-3 margin in sin_t2 away from the exact critical branch (sin_t2 == 1) so
            // cross-vendor ulp differences cannot flip total internal reflection on a knife edge.
            const float eta = n_t / n_i;
            float theta = 0.0f;
            for (int tries = 0; tries < 100; ++tries) {
                theta = (i % 7 == 0) ? rng.range(0.0f, 0.08f)
                                     : ((i % 7 == 1) ? rng.range(1.35f, 1.545f) : rng.range(0.0f, 1.545f));
                const float cos_i_est = std::cos(theta);
                const float sin_t2 = (1.0f - cos_i_est * cos_i_est) / (eta * eta);
                if (std::fabs(sin_t2 - 1.0f) > 1e-3f) {
                    break;
                }
            }
            const bolt::Vec3 n = bolt::normalize(rng.unit());
            const auto across = bolt::across(n);
            bolt::Vec3 t = across.first;
            if (i % 4 == 0) {
                t = across.second;
            }
            const bolt::Vec3 d = bolt::normalize((-std::cos(theta)) * n + std::sin(theta) * t);

            const bolt::Vec3 atten = {rng.range(0.0f, 2.0f), rng.range(0.0f, 2.0f), rng.range(0.0f, 2.0f)};
            const float dist = (i % 11 == 0) ? 0.0f : rng.range(0.05f, 8.0f);

            const std::size_t b = static_cast<std::size_t>(i) * 12u;
            put_v3(in, b + 0u, d);
            put_v3(in, b + 3u, n);
            put_f(in, b + 6u, n_i);
            put_f(in, b + 7u, n_t);
            put_v3(in, b + 8u, atten);
            put_f(in, b + 11u, dist);

            const bolt::DielectricInterface ref = bolt::dielectric_interface(d, n, n_i, n_t);
            if (ref.total) {
                ++tir_count;
            } else {
                ++refr_count;
            }
            ds[i] = d;
            ns[i] = n;
            attens[i] = atten;
            nis[i] = n_i;
            nts[i] = n_t;
            dists[i] = dist;
        }

        const auto out = runner.run(MODE_DIELECTRIC, in, N, 26);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const std::size_t o = static_cast<std::size_t>(i) * 26u;
            const float cos_i = -static_cast<float>(bolt::dot(ds[i], ns[i]));
            const float n_i = nis[i], n_t = nts[i], eta = n_t / n_i;
            const bolt::DielectricInterface ref = bolt::dielectric_interface(ds[i], ns[i], n_i, n_t);

            st.add(bits_to_f(out[o + 0u]), static_cast<float>(bolt::fresnel_dielectric(cos_i, n_i, n_t)));
            st.add(bits_to_f(out[o + 1u]), cpu_fresnel_eta(cos_i, eta));
            st.add_vec3(out, o + 2u, ref.reflected);
            st.add(bits_to_f(out[o + 5u]), static_cast<float>(ref.fresnel));
            st.add_vec3(out, o + 6u, ref.refracted);
            st.add(bits_to_f(out[o + 9u]), ref.total ? 1.0f : 0.0f);
            st.add_vec3(out, o + 10u, ref.refracted);
            st.add(bits_to_f(out[o + 13u]), ref.total ? 0.0f : 1.0f);
            st.add_vec3(out, o + 14u, ref.refracted);

            bolt::Material m;
            m.attenuation = attens[i];
            const bolt::Colour vol = bolt::volume_factor(m, dists[i]);
            st.add_vec3(out, o + 17u, vol);
            st.add_vec3(out, o + 20u, vol);

            bolt::Material mr;
            mr.rho = {0.64f, 0.25f, 0.81f};
            st.add_vec3(out, o + 23u, bolt::refraction_weight(mr, n_i, n_t, true));
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "N=%u (TIR=%u refraction=%u) Fresnel(eta & n_i,n_t), Snell, dielectric_interface, Beer-Lambert, refraction_weight",
                      N, tir_count, refr_count);
        g.note = buf;
        return g;
    }

    struct RoughCases {
        static constexpr uint32_t N = 4096;
        std::vector<bolt::Vec3> rho, wo, wi, n;
        std::vector<float> metallic, roughness, u_lobe, u0, u1;
        std::vector<bolt::Frame> side;
    };

    // Single-precision conditioning notes (not law differences):
    //  - At exact normal incidence on a non-axis-aligned frame, wo = n has dot(n, t1) at the
    //    roundoff level (~1e-8) which makes visible_normal's azimuth basis random; exact pole
    //    cases therefore use n = (0,0,1) whose orthonormal frame gives dot = 0 exactly.
    //  - For rough_sample draws, u.x is capped at u0_cap (< 1) because the outermost rim strip
    //    of Heitz's disc map has sqrt(1 - t1^2 - t2^2) cancellation that amplifies 1-ulp sin/cos
    //    differences between GPU and glibc into O(1e-3) direction differences.
    RoughCases make_rough_cases(std::uint64_t seed, float r_min, float r_max, float u0_cap) {
        Rng rng(seed);
        RoughCases c;
        const uint32_t N = RoughCases::N;
        c.rho.resize(N); c.wo.resize(N); c.wi.resize(N); c.n.resize(N); c.side.resize(N);
        c.metallic.resize(N); c.roughness.resize(N); c.u_lobe.resize(N); c.u0.resize(N); c.u1.resize(N);

        const float m_grid[8] = {0.0f, 0.1f, 0.35f, 0.5f, 0.75f, 0.9f, 1.0f, 0.0f};
        const float r_grid[12] = {0.2f, 0.25f, 0.3f, 0.35f, 0.4f, 0.5f, 0.55f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f};
        const float lr0 = std::log(r_min), lr1 = std::log(r_max);

        for (uint32_t i = 0; i < N; ++i) {
            const float m = (i % 8 == 7) ? rng.u01() : m_grid[i % 8];
            float rough = std::exp(lr0 + (lr1 - lr0) * rng.u01());
            if (i % 3 == 0) {
                rough = r_grid[i % 12];
            }
            rough = std::clamp(rough, r_min, r_max);

            float co = 0.0f;
            if (i % 8 == 0) {
                co = rng.range(0.005f, 0.08f);  // grazing viewer
            } else if (i % 8 == 1) {
                co = 1.0f;  // exact normal incidence on axis-aligned frame
            } else {
                co = rng.range(0.02f, 0.9995f);
            }
            co = std::clamp(co, 0.005f, 1.0f);
            const bolt::Vec3 n = (co == 1.0f || i % 5 == 0) ? bolt::Vec3{0.0f, 0.0f, 1.0f} : bolt::normalize(rng.unit());
            const bolt::Frame frame = bolt::frame_about_normal(n);
            const float s_o = std::sqrt(std::max(0.0f, 1.0f - co * co));
            const float phi_o = rng.range(0.0f, 2.0f * PI_F);
            const bolt::Vec3 wo_local = {s_o * std::cos(phi_o), s_o * std::sin(phi_o), co};
            const bolt::Vec3 wo = bolt::normalize(wo_local.x * frame.t1 + wo_local.y * frame.t2 + co * n);

            bolt::Vec3 wi;
            const float pick = rng.u01();
            if (pick < 0.12f) {
                const float ci = -rng.range(0.001f, 1.0f);  // below-horizon wi -> zero response
                const float si = std::sqrt(std::max(0.0f, 1.0f - ci * ci));
                const float ph = rng.range(0.0f, 2.0f * PI_F);
                wi = (si * std::cos(ph)) * frame.t1 + (si * std::sin(ph)) * frame.t2 + ci * n;
            } else if (pick < 0.25f) {
                const float ci = rng.range(0.002f, 0.1f);  // grazing wi
                const float si = std::sqrt(std::max(0.0f, 1.0f - ci * ci));
                const float ph = rng.range(0.0f, 2.0f * PI_F);
                wi = (si * std::cos(ph)) * frame.t1 + (si * std::sin(ph)) * frame.t2 + ci * n;
            } else if (pick < 0.5f) {
                const bolt::Vec3 refl = bolt::normalize((2.0f * bolt::dot(wo, n)) * n - wo);
                const float tilt = rng.range(0.0f, 0.08f);
                const auto ac = bolt::across(refl);
                wi = bolt::normalize(std::cos(tilt) * refl + std::sin(tilt) * ac.first);
            } else {
                wi = bolt::normalize(rng.unit());
            }

            bolt::Vec3 base = {rng.range(0.02f, 0.98f), rng.range(0.02f, 0.98f), rng.range(0.02f, 0.98f)};
            if (i % 6 == 0) {
                base = {0.95f, 0.78f, 0.34f};
            } else if (i % 6 == 1) {
                base = {0.9f, 0.9f, 0.9f};
            } else if (i % 6 == 2) {
                base = {0.03f, 0.04f, 0.05f};
            }

            c.rho[i] = base;
            c.metallic[i] = m;
            c.roughness[i] = rough;
            c.n[i] = n;
            c.side[i] = frame;
            c.wo[i] = wo;
            c.wi[i] = wi;
            c.u_lobe[i] = (static_cast<float>(i % 1024u) + rng.u01()) / 1024.0f;
            c.u0[i] = u0_cap * rng.u01();
            c.u1[i] = rng.u01();
        }
        return c;
    }

    std::vector<std::uint32_t> pack_rough_inputs(const RoughCases& c, bool with_u) {
        std::vector<std::uint32_t> in(static_cast<std::size_t>(RoughCases::N) * 24u, 0u);
        for (uint32_t i = 0; i < RoughCases::N; ++i) {
            const std::size_t b = static_cast<std::size_t>(i) * 24u;
            put_v3(in, b + 0u, c.rho[i]);
            put_f(in, b + 3u, c.metallic[i]);
            put_f(in, b + 4u, c.roughness[i]);
            put_f(in, b + 5u, c.u_lobe[i]);
            put_f(in, b + 6u, with_u ? c.u0[i] : 0.5f);
            put_f(in, b + 7u, with_u ? c.u1[i] : 0.5f);
            put_v3(in, b + 8u, c.wo[i]);
            put_v3(in, b + 12u, c.wi[i]);
            put_v3(in, b + 16u, c.n[i]);
            in[b + 19u] = 4u;  // MAT_FLAG_ROUGH_LAW
        }
        return in;
    }

    GroupResult test_rough_response(const CheckRunner& runner, const RoughCases& c, const char* name) {
        GroupResult g;
        g.name = name;
        const uint32_t N = RoughCases::N;
        const auto in = pack_rough_inputs(c, false);
        const auto out = runner.run(MODE_ROUGH_RESPONSE, in, N, 16);

        // Gate: each component satisfies |g-c| < 1e-4 or |g-c|/max(|c|,1e-6) < 1e-4; 0 nonfinite.
        FieldStat st_f, st_ref, st_dif, st_pdf;
        for (FieldStat* st : {&st_f, &st_ref, &st_dif, &st_pdf}) {
            st->abs_or_rel = true;
            st->tol_abs = 1e-4;
            st->tol_rel = 1e-4;
        }
        FieldStat st_ov, st_ang;
        st_ov.tol_abs = 1e-12;
        st_ang.tol_abs = 1e-6;

        for (uint32_t i = 0; i < N; ++i) {
            bolt::Material m;
            m.gltf = true;
            m.rho = c.rho[i];
            m.metallic = c.metallic[i];
            m.roughness = c.roughness[i];
            const bolt::LawResponse ref = bolt::rough_response(m, c.side[i], c.wo[i], c.wi[i]);
            const std::size_t o = static_cast<std::size_t>(i) * 16u;
            st_f.add_vec3(out, o + 0u, ref.f);
            st_ref.add_vec3(out, o + 3u, ref.reflected);
            st_dif.add_vec3(out, o + 6u, ref.diffuse);
            st_pdf.add(bits_to_f(out[o + 9u]), static_cast<float>(ref.pdf));
            for (int k = 0; k < 3; ++k) {
                st_ov.add(bits_to_f(out[o + 10u + static_cast<std::size_t>(k)]),
                          bits_to_f(out[o + static_cast<std::size_t>(k)]));
            }
            st_ov.add(bits_to_f(out[o + 13u]), bits_to_f(out[o + 9u]));
            st_ang.add(bits_to_f(out[o + 14u]), static_cast<float>(bolt::dot(c.side[i].m, c.wo[i])));
            st_ang.add(bits_to_f(out[o + 15u]), static_cast<float>(bolt::dot(c.side[i].m, c.wi[i])));
        }

        g.nonfinite = st_f.nonfinite + st_ref.nonfinite + st_dif.nonfinite + st_pdf.nonfinite + st_ov.nonfinite +
                      st_ang.nonfinite;
        g.max_abs = std::max({st_f.max_abs, st_ref.max_abs, st_dif.max_abs, st_pdf.max_abs});
        g.max_rel = std::max({st_f.max_vrel, st_ref.max_vrel, st_dif.max_vrel, st_pdf.max_rel});
        g.pass = st_f.pass() && st_ref.pass() && st_dif.pass() && st_pdf.pass() && st_ov.pass() && st_ang.pass() &&
                 g.nonfinite == 0;
        std::string note = fmt_vrel("f", st_f) + fmt_vrel("reflected", st_ref) + fmt_vrel("diffuse", st_dif) +
                           fmt_srel("pdf", st_pdf);
        float rmin = 1.0f;
        for (float r : c.roughness) {
            rmin = std::min(rmin, r);
        }
        char buf[192];
        std::snprintf(buf, sizeof(buf), "| bad=%llu (component rel<1e-4 or abs<1e-4) rough_min=%.3f overload_abs=%.1e",
                      static_cast<unsigned long long>(st_f.bad + st_ref.bad + st_dif.bad + st_pdf.bad), rmin,
                      st_ov.max_abs);
        note += buf;
        g.note = note;
        return g;
    }

    GroupResult test_rough_sample(const CheckRunner& runner, const RoughCases& c) {
        GroupResult g;
        g.name = "rough_sample";
        const uint32_t N = RoughCases::N;
        const auto in = pack_rough_inputs(c, true);
        const auto out = runner.run(MODE_ROUGH_SAMPLE, in, N, 16);

        FieldStat st_dir, st_w, st_pdf;
        for (FieldStat* st : {&st_dir, &st_w, &st_pdf}) {
            st->abs_or_rel = true;
            st->tol_abs = 1e-4;
            st->tol_rel = 1e-4;
        }
        FieldStat st_ov, st_len;
        st_ov.tol_abs = 1e-12;
        st_len.tol_abs = 1e-4;

        for (uint32_t i = 0; i < N; ++i) {
            bolt::Material m;
            m.gltf = true;
            m.rho = c.rho[i];
            m.metallic = c.metallic[i];
            m.roughness = c.roughness[i];
            const bolt::LawSample ref =
                bolt::rough_sample(m, c.side[i], c.wo[i], c.u_lobe[i], bolt::Vec2{c.u0[i], c.u1[i]});
            const std::size_t o = static_cast<std::size_t>(i) * 16u;
            st_dir.add_vec3(out, o + 0u, ref.direction);
            st_w.add_vec3(out, o + 3u, ref.weight);
            st_pdf.add(bits_to_f(out[o + 6u]), static_cast<float>(ref.pdf));
            st_len.add(bits_to_f(out[o + 7u]), 1.0f);
            for (int k = 0; k < 3; ++k) {
                st_ov.add(bits_to_f(out[o + 8u + static_cast<std::size_t>(k)]),
                          bits_to_f(out[o + static_cast<std::size_t>(k)]));
                st_ov.add(bits_to_f(out[o + 11u + static_cast<std::size_t>(k)]),
                          bits_to_f(out[o + 3u + static_cast<std::size_t>(k)]));
            }
            st_ov.add(bits_to_f(out[o + 14u]), bits_to_f(out[o + 6u]));
        }

        g.nonfinite = st_dir.nonfinite + st_w.nonfinite + st_pdf.nonfinite + st_ov.nonfinite + st_len.nonfinite;
        g.max_abs = std::max({st_dir.max_abs, st_w.max_abs, st_pdf.max_abs});
        g.max_rel = std::max({st_dir.max_vrel, st_w.max_vrel, st_pdf.max_rel});
        g.pass = st_dir.pass() && st_w.pass() && st_pdf.pass() && st_ov.pass() && st_len.pass() && g.nonfinite == 0;
        std::string note = fmt_vrel("dir", st_dir) + fmt_vrel("weight", st_w) + fmt_srel("pdf", st_pdf);
        float rmin = 1.0f;
        for (float r : c.roughness) {
            rmin = std::min(rmin, r);
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "| bad=%llu (component rel<1e-4 or abs<1e-4) rough_min=%.3f u.x_max=0.98 len2_err=%.2e overload_abs=%.1e",
                      static_cast<unsigned long long>(st_dir.bad + st_w.bad + st_pdf.bad), rmin, st_len.max_abs,
                      st_ov.max_abs);
        note += buf;
        g.note = note;
        return g;
    }

    GroupResult test_clearcoat(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "clearcoat";
        constexpr uint32_t N = 2048;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 24u, 0u);
        struct Case {
            bolt::Material base;
            bolt::Coat coat;
            bolt::Frame side;
            bolt::Vec3 wo, wi;
            float u_tech, u_lobe, u0, u1, atten_r;
        };
        std::vector<Case> cases(N);

        for (uint32_t i = 0; i < N; ++i) {
            const bool rough = (i % 2 == 0);
            const float cf = (i % 9 == 0) ? 0.0f : ((i % 9 == 1) ? 1.0f : rng.range(0.05f, 1.0f));
            const float cr = (i % 7 == 0) ? 1.0f : rng.range(0.5f, 1.0f);
            const float base_r = rng.range(0.5f, 1.0f);
            const float met = rough ? rng.u01() : 0.0f;
            const bolt::Vec3 base_rgb = {rng.range(0.03f, 0.95f), rng.range(0.03f, 0.95f), rng.range(0.03f, 0.95f)};
            const bolt::Vec3 n = (i % 4 == 0) ? bolt::Vec3{0.0f, 0.0f, 1.0f} : bolt::normalize(rng.unit());
            const bolt::Frame side = bolt::frame_about_normal(n);

            float co = (i % 10 == 0) ? rng.range(0.01f, 0.1f) : rng.range(0.05f, 1.0f);
            co = std::min(co, 1.0f);
            const float so = std::sqrt(std::max(0.0f, 1.0f - co * co)), pho = rng.range(0.0f, 2.0f * PI_F);
            const bolt::Vec3 wo = (so * std::cos(pho)) * side.t1 + (so * std::sin(pho)) * side.t2 + co * n;

            const float ci = (i % 12 == 0) ? -rng.range(0.01f, 0.5f) : rng.range(0.02f, 1.0f);
            const float si = std::sqrt(std::max(0.0f, 1.0f - ci * ci)), phi = rng.range(0.0f, 2.0f * PI_F);
            const bolt::Vec3 wi = (si * std::cos(phi)) * side.t1 + (si * std::sin(phi)) * side.t2 + ci * n;

            Case cs;
            cs.base.gltf = rough;
            cs.base.rho = base_rgb;
            cs.base.metallic = met;
            cs.base.roughness = base_r;
            cs.coat = {cf, cr};
            cs.side = side;
            cs.wo = wo;
            cs.wi = wi;
            cs.u_tech = rng.u01();
            cs.u_lobe = rng.u01();
            cs.u0 = 0.98f * rng.u01();
            cs.u1 = rng.u01();
            cs.atten_r = (i % 5 == 0) ? rng.range(0.02f, 0.2f) : rng.range(0.2f, 1.0f);  // low-roughness attenuation too
            cases[i] = cs;

            const std::size_t b = static_cast<std::size_t>(i) * 24u;
            put_v3(in, b + 0u, base_rgb);
            put_f(in, b + 3u, met);
            put_f(in, b + 4u, base_r);
            put_f(in, b + 5u, cs.u_lobe);
            put_f(in, b + 6u, cs.u0);
            put_f(in, b + 7u, cs.u1);
            put_v3(in, b + 8u, wo);
            put_f(in, b + 11u, cf);
            put_v3(in, b + 12u, wi);
            put_f(in, b + 15u, cr);
            put_v3(in, b + 16u, n);
            in[b + 19u] = rough ? 8u : 0u;  // MAT_FLAG_GLTF for rough base, 0 for Lambert base
            put_f(in, b + 20u, cs.u_tech);
            put_f(in, b + 21u, cs.atten_r);
        }

        const auto out = runner.run(MODE_CLEARCOAT, in, N, 24);
        FieldStat st_eval, st_sdir;
        st_eval.tol_abs = 1e-5;
        st_sdir.tol_abs = 1e-5;

        for (uint32_t i = 0; i < N; ++i) {
            const Case& c = cases[i];
            const std::size_t o = static_cast<std::size_t>(i) * 24u;
            const float co = static_cast<float>(bolt::dot(c.side.m, c.wo));
            const float ci = static_cast<float>(bolt::dot(c.side.m, c.wi));
            const float oh = static_cast<float>(bolt::dot(c.wo, bolt::normalize(c.wo + c.wi)));

            st_eval.add(bits_to_f(out[o + 0u]), static_cast<float>(bolt::coat_attenuation(c.coat, co, ci)));
            st_eval.add(bits_to_f(out[o + 1u]), static_cast<float>(
                bolt::coat_attenuation(bolt::Coat{c.coat.factor, c.atten_r}, co, ci)));
            st_eval.add(bits_to_f(out[o + 2u]), static_cast<float>(bolt::coat_fresnel(oh)));
            st_eval.add(bits_to_f(out[o + 3u]), static_cast<float>(bolt::coat_lobe_albedo(c.coat.roughness, co)));
            st_eval.add(bits_to_f(out[o + 4u]), static_cast<float>(bolt::coat_lobe_albedo(c.coat.roughness, ci)));
            st_eval.add(bits_to_f(out[o + 5u]), static_cast<float>(
                bolt::coat_lobe_albedo(c.atten_r, co)));

            const bolt::LawResponse cl = bolt::coat_lobe(c.coat, c.side, c.wo, c.wi);
            st_eval.add_vec3(out, o + 6u, cl.f);
            st_eval.add(bits_to_f(out[o + 9u]), static_cast<float>(cl.pdf));

            const bolt::LawResponse cr = bolt::coated_response(c.base, c.coat, c.side, c.wo, c.wi);
            st_eval.add_vec3(out, o + 10u, cr.f);
            st_eval.add(bits_to_f(out[o + 13u]), static_cast<float>(cr.pdf));
            st_eval.add_vec3(out, o + 14u, cr.f);
            st_eval.add(bits_to_f(out[o + 17u]), static_cast<float>(cr.pdf));

            const bolt::LawSample cs = bolt::coated_sample(c.base, c.coat, c.side, c.wo, c.u_tech, c.u_lobe,
                                                           bolt::Vec2{c.u0, c.u1});
            st_sdir.add_vec3(out, o + 18u, cs.direction);
            const bolt::LawSample cls = bolt::coat_lobe_sample(c.coat, c.side, c.wo, bolt::Vec2{c.u0, c.u1});
            st_sdir.add_vec3(out, o + 21u, cls.direction);
        }
        accumulate_group(g, {&st_eval, &st_sdir}, st_eval.pass() && st_sdir.pass());
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "N=%u eval_max_abs=%.3e sample_dir_max_abs=%.3e (bolt_coat_eval, coat_attenuation down to r=0.02, "
                      "coat_lobe, coat_fresnel, coat_lobe_albedo, sample dirs)",
                      N, st_eval.max_abs, st_sdir.max_abs);
        g.note = buf;
        return g;
    }

    GroupResult test_opacity(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "opacity";
        constexpr uint32_t N = 4096;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 8u, 0u);
        std::vector<bolt::OpacityLaw> laws(N);
        std::vector<float> tas(N);

        for (uint32_t i = 0; i < N; ++i) {
            const int mode = static_cast<int>(i % 3u);
            bolt::OpacityLaw law;
            law.mode = mode == 0 ? bolt::AlphaMode::OPAQUE : (mode == 1 ? bolt::AlphaMode::MASK : bolt::AlphaMode::BLEND);
            law.cutoff = (i % 8 == 0) ? 0.5f : rng.range(0.05f, 0.95f);
            law.factor = (i % 10 == 0) ? 1.0f : rng.range(0.0f, 1.3f);
            law.texture = -1;
            float ta = rng.u01();
            if (i % 4 == 0 && law.factor > 0.0f) {
                ta = law.cutoff / law.factor;  // exact MASK cutoff tie
            }
            laws[i] = law;
            tas[i] = ta;
            const std::size_t b = static_cast<std::size_t>(i) * 8u;
            put_f(in, b + 0u, static_cast<float>(law.cutoff));
            put_f(in, b + 1u, static_cast<float>(law.factor));
            put_f(in, b + 2u, ta);
            in[b + 3u] = static_cast<std::uint32_t>(mode);
        }

        const auto out = runner.run(MODE_OPACITY, in, N, 4);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const std::size_t o = static_cast<std::size_t>(i) * 4u;
            const float alpha = static_cast<float>(bolt::surface_alpha(laws[i], tas[i]));
            const float cov = static_cast<float>(bolt::coverage(laws[i], alpha));
            st.add(bits_to_f(out[o + 0u]), cov);
            st.add(bits_to_f(out[o + 1u]), cov);
            st.add(bits_to_f(out[o + 2u]), alpha);
            st.add(bits_to_f(out[o + 3u]), cov);
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[128];
        std::snprintf(buf, sizeof(buf), "N=%u (OPAQUE/MASK/BLEND, exact-cutoff ties, GpuMaterial & scalar overloads)", N);
        g.note = buf;
        return g;
    }

    GroupResult test_spot_lamp(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "spot_lamp";
        constexpr uint32_t N = 2048;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 20u, 0u);
        struct L {
            bolt::Vec3 pos, axis, intensity, x;
            float ci, co, probe;
        };
        std::vector<L> ls(N);

        for (uint32_t i = 0; i < N; ++i) {
            const float inner = (i % 11 == 0) ? 0.0f : rng.range(0.0f, 1.0f);
            const float outer = (i % 13 == 0) ? inner : (inner + rng.range(0.08f, 0.5f));
            const float ia = std::min(inner, 1.5f), oa = std::min(outer, 1.5f);
            const float ci = std::cos(ia), co = std::cos(oa);
            const bolt::Vec3 axis = bolt::normalize(rng.unit());
            const bolt::Vec3 pos = {rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f)};
            const bolt::Vec3 dir_to_x = rng.unit();
            const float r = rng.range(1.5f, 20.0f);
            const bolt::Vec3 x = pos + (-r) * dir_to_x;
            float probe;
            if (i % 5 == 0) {
                probe = ci;
            } else if (i % 5 == 1) {
                probe = co;
            } else if (i % 5 == 2) {
                probe = rng.range(co, ci);
            } else {
                probe = rng.range(-1.0f, 1.0f);
            }
            const bolt::Vec3 inten = {rng.range(0.1f, 3.0f), rng.range(0.1f, 3.0f), rng.range(0.1f, 3.0f)};

            ls[i] = {pos, axis, inten, x, ci, co, probe};
            const std::size_t b = static_cast<std::size_t>(i) * 20u;
            put_v3(in, b + 0u, pos);
            put_f(in, b + 3u, ci);
            put_v3(in, b + 4u, axis);
            put_f(in, b + 7u, co);
            put_v3(in, b + 8u, inten);
            put_f(in, b + 11u, probe);
            put_v3(in, b + 12u, x);
        }

        const auto out = runner.run(MODE_SPOT_LAMP, in, N, 12);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const L& l = ls[i];
            const std::size_t o = static_cast<std::size_t>(i) * 12u;
            const bolt::Vec3 to_l = l.pos - l.x;
            const float r = static_cast<float>(bolt::length(to_l));
            const bolt::Vec3 dir = (1.0f / r) * to_l;
            const float cc = static_cast<float>(-bolt::dot(l.axis, dir));
            const float s = cpu_spot_law_c(l.ci, l.co, cc);
            const bolt::Vec3 value = (s / (r * r)) * l.intensity;

            st.add_vec3(out, o + 0u, dir);
            st.add(bits_to_f(out[o + 3u]), r);
            st.add_vec3(out, o + 4u, value);
            st.add(bits_to_f(out[o + 7u]), 0.0f);
            st.add(bits_to_f(out[o + 8u]), cpu_spot_law_c(l.ci, l.co, l.probe));
            st.add(bits_to_f(out[o + 9u]), cpu_spot_law_c(l.ci, l.co, l.probe));
            st.add(bits_to_f(out[o + 10u]), static_cast<float>(value.x));
            st.add(bits_to_f(out[o + 11u]),
                   cpu_spot_law_c(l.ci, l.co, static_cast<float>(-bolt::dot(l.axis, dir))));
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[160];
        std::snprintf(buf, sizeof(buf), "N=%u (core, s^2 ramp, outer cone, inner==outer cones; bolt_eval_spot_lamp & bolt_spot_law)", N);
        g.note = buf;
        return g;
    }

    GroupResult test_point_dir_lamp(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "point_directional_lamp";
        constexpr uint32_t N = 2048;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 24u, 0u);
        struct L {
            bolt::Vec3 ppos, pint, ddir, dirr, x;
            float ha, u0, u1;
        };
        std::vector<L> ls(N);
        for (uint32_t i = 0; i < N; ++i) {
            const bolt::Vec3 ppos = {rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f)};
            const bolt::Vec3 dunit = rng.unit();
            const float r = rng.range(1.0f, 15.0f);
            const bolt::Vec3 x = ppos + (-r) * dunit;
            const bolt::Vec3 pint = {rng.range(0.1f, 4.0f), rng.range(0.1f, 4.0f), rng.range(0.1f, 4.0f)};
            const float ha = (i % 3 == 0) ? 0.0f : rng.range(0.5f, 1.2f);
            const bolt::Vec3 ddir = bolt::normalize(rng.unit());
            const bolt::Vec3 dirr = {rng.range(0.5f, 3.0f), rng.range(0.5f, 3.0f), rng.range(0.5f, 3.0f)};
            L l{ppos, pint, ddir, dirr, x, ha, rng.u01(), rng.u01()};
            ls[i] = l;
            const std::size_t b = static_cast<std::size_t>(i) * 24u;
            put_v3(in, b + 0u, ppos);
            put_v3(in, b + 4u, pint);
            put_f(in, b + 7u, ha);
            put_v3(in, b + 8u, ddir);
            put_v3(in, b + 12u, dirr);
            put_v3(in, b + 16u, x);
            put_f(in, b + 20u, l.u0);
            put_f(in, b + 21u, l.u1);
        }

        const auto out = runner.run(MODE_POINT_DIR_LAMP, in, N, 28);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const L& l = ls[i];
            const std::size_t o = static_cast<std::size_t>(i) * 28u;
            const bolt::Vec3 to_l = l.ppos - l.x;
            const float r = static_cast<float>(bolt::length(to_l));
            const bolt::Vec3 pdir = (1.0f / r) * to_l;
            const bolt::Vec3 pval = (1.0f / (r * r)) * l.pint;
            st.add_vec3(out, o + 0u, pdir);
            st.add(bits_to_f(out[o + 3u]), r);
            st.add_vec3(out, o + 4u, pval);
            st.add(bits_to_f(out[o + 7u]), 0.0f);

            bolt::Vec3 dirdir;
            float dpdf = 0.0f, cap = 0.0f;
            if (!(l.ha > 0.0f)) {
                dirdir = -l.ddir;
            } else {
                const float c_ha = std::cos(l.ha);
                const float cc = 1.0f - l.u0 * (1.0f - c_ha);
                dirdir = cpu_about(-l.ddir, cc, 2.0f * PI_F * l.u1);
                cap = 2.0f * PI_F * (1.0f - c_ha);
                dpdf = 1.0f / (2.0f * PI_F * (1.0f - c_ha));
            }
            st.add_vec3(out, o + 8u, dirdir);
            st.add(bits_to_f(out[o + 11u]), LAMP_DIST_INF);
            st.add_vec3(out, o + 12u, l.dirr);
            st.add(bits_to_f(out[o + 15u]), dpdf);

            auto pdf_at = [&](bolt::Vec3 d) -> float {
                return l.ha > 0.0f && -static_cast<float>(bolt::dot(d, l.ddir)) >= std::cos(l.ha) ? dpdf : 0.0f;
            };
            auto rad_at = [&](bolt::Vec3 d) -> bolt::Vec3 {
                return l.ha > 0.0f && -static_cast<float>(bolt::dot(d, l.ddir)) >= std::cos(l.ha)
                           ? (1.0f / cap) * l.dirr
                           : bolt::Vec3{};
            };
            st.add(bits_to_f(out[o + 16u]), pdf_at(dirdir));
            st.add(bits_to_f(out[o + 17u]), pdf_at(-dirdir));
            st.add_vec3(out, o + 18u, rad_at(dirdir));
            st.add_vec3(out, o + 21u, rad_at(-dirdir));
            st.add(bits_to_f(out[o + 24u]), r);
            st.add(bits_to_f(out[o + 25u]), LAMP_DIST_INF);
            st.add(bits_to_f(out[o + 26u]), static_cast<float>(l.dirr.x));
            st.add(bits_to_f(out[o + 27u]), cap);
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[160];
        std::snprintf(buf, sizeof(buf), "N=%u (point, directional delta half_angle=0 & disc cones; eval/pdf/radiance/cap)", N);
        g.note = buf;
        return g;
    }

    GroupResult test_lambert_mirror(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "lambert_mirror_frame";
        constexpr uint32_t N = 2048;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 20u, 0u);
        struct C {
            bolt::Vec3 rho, n, wo, wi;
            bool back;
            bolt::Vec2 u;
        };
        std::vector<C> cs(N);
        for (uint32_t i = 0; i < N; ++i) {
            C c;
            c.rho = {rng.range(0.0f, 1.0f), rng.range(0.0f, 1.0f), rng.range(0.0f, 1.0f)};
            c.n = (i % 4 == 0) ? bolt::Vec3{0.0f, 0.0f, 1.0f} : bolt::normalize(rng.unit());
            c.wo = rng.unit();
            c.wi = rng.unit();
            c.back = (i % 2 == 1);
            c.u = {rng.u01(), rng.u01()};
            cs[i] = c;
            const std::size_t b = static_cast<std::size_t>(i) * 20u;
            put_v3(in, b + 0u, c.rho);
            put_v3(in, b + 4u, c.n);
            put_v3(in, b + 8u, c.wo);
            put_v3(in, b + 12u, c.wi);
            in[b + 16u] = c.back ? 1u : 0u;
            put_v2(in, b + 17u, c.u);
        }
        const auto out = runner.run(MODE_LAMBERT_MIRROR, in, N, 20);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const C& c = cs[i];
            const std::size_t o = static_cast<std::size_t>(i) * 20u;
            const bolt::Frame front = bolt::frame_about_normal(c.n);
            const bolt::Frame side = bolt::side_frame(front, c.back);
            const float co = static_cast<float>(bolt::dot(side.m, c.wo));
            const float ci = static_cast<float>(bolt::dot(side.m, c.wi));
            const bolt::Vec3 lf = (ci > 0.0f) ? (1.0f / static_cast<float>(bolt::PI)) * c.rho : bolt::Vec3{};
            st.add_vec3(out, o + 0u, lf);
            st.add(bits_to_f(out[o + 3u]), ci > 0.0f ? static_cast<float>(ci / bolt::PI) : 0.0f);
            const bolt::Vec3 lr_f = (co > 0.0f && ci > 0.0f) ? (1.0f / static_cast<float>(bolt::PI)) * c.rho
                                                            : bolt::Vec3{};
            st.add_vec3(out, o + 4u, lr_f);
            st.add(bits_to_f(out[o + 7u]),
                   (co > 0.0f && ci > 0.0f) ? static_cast<float>(ci / bolt::PI) : 0.0f);
            const bolt::Vec3 mir = (2.0f * static_cast<float>(bolt::dot(c.wo, side.m))) * side.m - c.wo;
            st.add_vec3(out, o + 8u, mir);
            st.add_vec3(out, o + 11u, bolt::square_direction(side, c.u));
            st.add_vec3(out, o + 14u, side.m);
            st.add_vec3(out, o + 17u, side.t2);
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[128];
        std::snprintf(buf, sizeof(buf), "N=%u (Lambert eval/pdf/response, mirror, concentric cosine sample, side_frame front/back)", N);
        g.note = buf;
        return g;
    }

    GroupResult test_normal_map(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "normal_map_shading";
        constexpr uint32_t N = 2048;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 44u, 0u);
        struct C {
            bolt::Vec3 p0, p1, p2, tangent, texel, n, ng, wo;
            bolt::Vec2 uv0, uv1, uv2;
            float sign_t, scale;
        };
        std::vector<C> cs(N);
        for (uint32_t i = 0; i < N; ++i) {
            C c;
            c.p0 = {0.0f, 0.0f, 0.0f};
            c.p1 = {1.0f + rng.range(0.0f, 0.5f), 0.1f, 0.0f};
            c.p2 = {0.1f, 1.0f + rng.range(0.0f, 0.5f), 0.0f};
            c.uv0 = {0.0f, 0.0f};
            c.uv1 = {1.0f, 0.0f};
            c.uv2 = {0.0f, 1.0f};
            if (i % 3 == 0) {
                c.uv1 = {1.0f, rng.range(-0.2f, 0.2f)};
                c.uv2 = {rng.range(-0.2f, 0.2f), (i % 9 == 0) ? 0.0f : rng.range(0.5f, 1.5f)};
                if (i % 27 == 0) {
                    c.uv1 = {0.0f, 0.0f};  // det == 0 -> invalid frame
                }
                c.tangent = {0.0f, 0.0f, 0.0f};
                c.sign_t = 1.0f;
            } else {
                c.tangent = bolt::normalize(rng.unit());
                c.sign_t = (i % 2 == 0) ? 1.0f : -1.0f;
                if (i % 10 == 4) {
                    c.tangent = {0.0f, 0.0f, 1.0f};  // parallel to n -> along == 0
                }
            }
            c.n = bolt::normalize(bolt::Vec3{rng.range(-0.2f, 0.2f), rng.range(-0.2f, 0.2f), 1.0f});
            if (i % 10 == 4) {
                c.n = {0.0f, 0.0f, 1.0f};
            }
            c.ng = bolt::Vec3{0.0f, 0.0f, 1.0f};
            c.texel = {rng.u01(), rng.u01(), rng.u01()};
            if (i % 7 == 0) {
                c.texel = {0.5f, 0.5f, 1.0f};  // flat normal map (x == y == 0 path)
            }
            c.scale = rng.range(0.2f, 2.5f);
            c.wo = bolt::normalize(bolt::Vec3{rng.range(-0.6f, 0.6f), rng.range(-0.6f, 0.6f), 1.0f});
            cs[i] = c;

            const std::size_t b = static_cast<std::size_t>(i) * 44u;
            put_v3(in, b + 0u, c.p0);
            put_v3(in, b + 4u, c.p1);
            put_v3(in, b + 8u, c.p2);
            put_v2(in, b + 12u, c.uv0);
            put_v2(in, b + 16u, c.uv1);
            put_v2(in, b + 20u, c.uv2);
            put_v3(in, b + 24u, c.tangent);
            put_f(in, b + 27u, c.sign_t);
            put_v3(in, b + 28u, c.texel);
            put_f(in, b + 31u, c.scale);
            put_v3(in, b + 32u, c.n);
            put_v3(in, b + 36u, c.ng);
            put_v3(in, b + 40u, c.wo);
        }

        const auto out = runner.run(MODE_NORMAL_MAP, in, N, 20);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const C& c = cs[i];
            const std::size_t o = static_cast<std::size_t>(i) * 20u;
            const std::array<bolt::Vec3, 3> p = {c.p0, c.p1, c.p2};
            const std::array<bolt::Vec2, 3> uv = {c.uv0, c.uv1, c.uv2};
            const bolt::TangentFrame tf = bolt::tangent_frame(c.n, c.tangent, c.sign_t, p, uv);
            const bolt::Vec3 mapped = bolt::mapped_normal(tf, c.texel, c.scale);
            const bolt::ShadingNormals sn = bolt::shading_normals(c.ng, mapped, c.wo);

            st.add_vec3(out, o + 0u, mapped);
            st.add_vec3(out, o + 3u, tf.t);
            st.add_vec3(out, o + 6u, tf.b);
            st.add(bits_to_f(out[o + 9u]), tf.valid ? 1.0f : 0.0f);
            st.add_vec3(out, o + 10u, sn.glossy);
            st.add_vec3(out, o + 13u, sn.diffuse);
            st.add_vec3(out, o + 16u, mapped);
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[160];
        std::snprintf(buf, sizeof(buf), "N=%u (explicit/derived/degenerate tangent frames, flat texel, normal scale, shading normals)", N);
        g.note = buf;
        return g;
    }

    GroupResult test_texture(const CheckRunner& runner, Rng& rng) {
        GroupResult g;
        g.name = "texture_decode_wrap";
        constexpr uint32_t N = 4096;
        std::vector<std::uint32_t> in(static_cast<std::size_t>(N) * 8u, 0u);
        std::array<std::uint32_t, 64> words{};
        for (uint32_t k = 0; k < 64; ++k) {
            words[k] = synth_texel_word(k);
        }
        struct T {
            bolt::Vec2 uv;
            int ch, wu, wv, nearest, off, w, h, code;
            bool linear;
            float sc;
        };
        std::vector<T> ts(N);

        for (uint32_t i = 0; i < N; ++i) {
            T t;
            t.uv = {rng.range(-1.7f, 2.6f), rng.range(-1.7f, 2.6f)};
            t.ch = static_cast<int>(1 + (i % 4));
            t.wu = static_cast<int>((i / 4) % 3);
            t.wv = static_cast<int>((i / 12) % 3);
            t.nearest = static_cast<int>(i % 2);
            t.off = static_cast<int>((i * 7u) % 33u);
            t.w = 1 + static_cast<int>((i / 5) % 6);
            t.h = 1 + static_cast<int>((i / 9) % 6);
            if (t.off + t.w * t.h > 64) {
                t.w = 2;
                t.h = 2;
            }
            t.linear = (i % 2) != 0;
            t.sc = rng.u01();
            t.code = static_cast<int>((i * 53u) % 256u);
            ts[i] = t;

            const std::uint32_t cfg = static_cast<std::uint32_t>(t.ch) |
                                      (static_cast<std::uint32_t>(t.wu) << 4) |
                                      (static_cast<std::uint32_t>(t.wv) << 8) |
                                      (static_cast<std::uint32_t>(t.nearest) << 16) |
                                      (static_cast<std::uint32_t>(t.linear ? 1u : 0u) << 24);
            const std::size_t b = static_cast<std::size_t>(i) * 8u;
            put_v2(in, b + 0u, t.uv);
            in[b + 2u] = cfg;
            in[b + 3u] = static_cast<std::uint32_t>(t.off);
            in[b + 4u] = static_cast<std::uint32_t>(t.w);
            in[b + 5u] = static_cast<std::uint32_t>(t.h);
            put_f(in, b + 6u, t.sc);
            in[b + 7u] = static_cast<std::uint32_t>(t.code);
        }

        const auto out = runner.run(MODE_TEXTURE, in, N, 12);
        FieldStat st;
        st.tol_abs = 1e-5;
        for (uint32_t i = 0; i < N; ++i) {
            const T& t = ts[i];
            const std::size_t o = static_cast<std::size_t>(i) * 12u;
            auto decode = [&](long x, long y) -> std::array<float, 4> {
                const int wx = wrap_cpu(x, t.w, t.wu), wy = wrap_cpu(y, t.h, t.wv);
                const std::uint32_t word = words[static_cast<std::size_t>(t.off + wy * t.w + wx)];
                const float b0 = static_cast<float>(word & 255u), b1 = static_cast<float>((word >> 8) & 255u),
                            b2 = static_cast<float>((word >> 16) & 255u), b3 = static_cast<float>((word >> 24) & 255u);
                const float a = t.ch == 4 ? b3 / 255.0f : (t.ch == 2 ? b1 / 255.0f : 1.0f);
                auto dec = [&](float byte_v) -> float {
                    return t.linear ? static_cast<float>(bolt::srgb_to_linear(static_cast<int>(byte_v)))
                                    : byte_v / 255.0f;
                };
                if (t.ch < 3) {
                    const float gv = dec(b0);
                    return {gv, gv, gv, a};
                }
                return {dec(b0), dec(b1), dec(b2), a};
            };

            const float x = static_cast<float>(t.uv.x) * static_cast<float>(t.w);
            const float y = static_cast<float>(t.uv.y) * static_cast<float>(t.h);
            std::array<float, 4> cf{};
            int i0x = 0, i0y = 0;
            float wa = 1.0f;
            if (t.nearest != 0) {
                i0x = wrap_cpu(static_cast<long>(std::floor(x)), t.w, t.wu);
                i0y = wrap_cpu(static_cast<long>(std::floor(y)), t.h, t.wv);
                cf = decode(static_cast<long>(std::floor(x)), static_cast<long>(std::floor(y)));
            } else {
                const float fx = x - 0.5f, fy = y - 0.5f;
                const long ii = static_cast<long>(std::floor(fx)), jj = static_cast<long>(std::floor(fy));
                const float ax = fx - static_cast<float>(ii), ay = fy - static_cast<float>(jj);
                const auto a = decode(ii, jj), b = decode(ii + 1, jj), c = decode(ii, jj + 1), d = decode(ii + 1, jj + 1);
                wa = (1.0f - ay) * (1.0f - ax);
                const float wb = (1.0f - ay) * ax, wc = ay * (1.0f - ax), wd = ay * ax;
                for (int k = 0; k < 4; ++k) {
                    cf[static_cast<std::size_t>(k)] = wa * a[static_cast<std::size_t>(k)] +
                                                      wb * b[static_cast<std::size_t>(k)] +
                                                      wc * c[static_cast<std::size_t>(k)] +
                                                      wd * d[static_cast<std::size_t>(k)];
                }
                i0x = wrap_cpu(ii, t.w, t.wu);
                i0y = wrap_cpu(jj, t.h, t.wv);
            }
            for (int k = 0; k < 4; ++k) {
                st.add(bits_to_f(out[o + static_cast<std::size_t>(k)]), cf[static_cast<std::size_t>(k)]);
            }
            const auto dec00 = decode(i0x, i0y);
            for (int k = 0; k < 4; ++k) {
                st.add(bits_to_f(out[o + 4u + static_cast<std::size_t>(k)]), dec00[static_cast<std::size_t>(k)]);
            }
            const float cpu_srgb_f = t.sc <= 0.04045f ? t.sc / 12.92f : std::pow((t.sc + 0.055f) / 1.055f, 2.4f);
            st.add(bits_to_f(out[o + 8u]), cpu_srgb_f);
            st.add(bits_to_f(out[o + 9u]), static_cast<float>(bolt::srgb_to_linear(t.code)));
            st.add(bits_to_f(out[o + 10u]), static_cast<float>(t.off + i0y * t.w + i0x));
            st.add(bits_to_f(out[o + 11u]), wa);
        }
        accumulate_group(g, {&st}, st.pass());
        char buf[192];
        std::snprintf(buf, sizeof(buf), "N=%u (repeat/clamp/mirror, nearest/bilinear, channels 1..4, sRGB & linear, out-of-range UVs)", N);
        g.note = buf;
        return g;
    }

    void print_group(const GroupResult& g, const char* label) {
        std::printf("VK_MATERIAL_CHECK %-24s PASS=%d max_abs_diff=%.6e max_rel_err=%.6e nonfinite=%llu [%s] %s\n",
                    g.name.c_str(), g.pass ? 1 : 0, g.max_abs, g.max_rel,
                    static_cast<unsigned long long>(g.nonfinite), label, g.note.c_str());
        std::fflush(stdout);
    }

}  // namespace

int main(int argc, char** argv) {
    int device_index = 2;  // RTX 3090 GPU 2 (override with --device N or --device=N).
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        } else if (std::strncmp(argv[i], "--device=", 9) == 0) {
            device_index = std::atoi(argv[i] + 9);
        }
    }

    try {
        CheckRunner runner(device_index);
        const auto& f = runner.ctx().features();
        std::printf("VK_MATERIAL_CHECK device_index=%d name=\"%s\" driver=\"%s\" api=%u.%u.%u rough_alpha_min=%.6e "
                    "(rel in stats uses denominator max(|ref|, 1e-6))\n",
                    device_index, f.device_name.c_str(), f.driver_info.c_str(), VK_API_VERSION_MAJOR(f.api_version),
                    VK_API_VERSION_MINOR(f.api_version), VK_API_VERSION_PATCH(f.api_version),
                    static_cast<double>(bolt::numerics().rough_alpha_min));
        std::fflush(stdout);

        Rng rng(0x5eed1234abcdULL);
        std::vector<GroupResult> results;

        results.push_back(test_keyed(runner, rng));
        print_group(results.back(), "GATE1");

        results.push_back(test_dielectric(runner, rng));
        print_group(results.back(), "GATE2");

        const RoughCases rc_resp = make_rough_cases(135790ULL + 7ULL * 1237ULL, 0.25f, 1.0f, 0.98f);
        results.push_back(test_rough_response(runner, rc_resp, "rough_response"));
        print_group(results.back(), "GATE3");

        const RoughCases rc_samp = make_rough_cases(135790ULL + 7ULL * 1237ULL, 0.2f, 1.0f, 0.98f);
        results.push_back(test_rough_sample(runner, rc_samp));
        print_group(results.back(), "GATE3");

        results.push_back(test_clearcoat(runner, rng));
        print_group(results.back(), "GATE4");

        results.push_back(test_opacity(runner, rng));
        print_group(results.back(), "GATE4");

        results.push_back(test_spot_lamp(runner, rng));
        print_group(results.back(), "GATE4");

        results.push_back(test_point_dir_lamp(runner, rng));
        print_group(results.back(), "EXTRA");

        results.push_back(test_lambert_mirror(runner, rng));
        print_group(results.back(), "EXTRA");

        results.push_back(test_normal_map(runner, rng));
        print_group(results.back(), "EXTRA");

        results.push_back(test_texture(runner, rng));
        print_group(results.back(), "EXTRA");

        bool all_pass = true;
        uint64_t total_nonfinite = 0;
        for (const auto& r : results) {
            all_pass = all_pass && r.pass;
            total_nonfinite += r.nonfinite;
        }
        std::printf("VK_MATERIAL_CHECK SUMMARY groups=%zu all_pass=%d total_nonfinite=%llu\n",
                    results.size(), all_pass ? 1 : 0, static_cast<unsigned long long>(total_nonfinite));
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_MATERIAL_CHECK FAILED: %s\n", e.what());
        return 4;
    }
}
