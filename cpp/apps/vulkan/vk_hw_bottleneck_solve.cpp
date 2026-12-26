// Inspect the exact uploaded sparse operator streams and time the production GPU solver.
#include <algorithm>
#include <array>
#include <utility>
#include <bit>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/declaration.hpp"
#include "bolt/vulkan/operators_gpu.hpp"

namespace {
    using namespace bolt;
    using namespace bolt::vk;
    using U = uint32_t;
    using Count = uint64_t;
    using Row = GpuBucketRecord;
    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    void require(bool ok, const char* what) {
        if (!ok)
            throw std::runtime_error(what);
    }

    struct Upload {
        const VkContext& ctx;
        GpuCellAssetTable f;
        GpuTransportLinks t;
        explicit Upload(const VkContext& c) : ctx(c) {}
        Upload(const Upload&) = delete;
        ~Upload() {
            destroy_cell_assets(ctx, f);
            destroy_transport_links(ctx, t);
        }
    };

    struct Buffer {
        const VkContext& ctx;
        GpuBuffer b;
        Buffer(const VkContext& c, GpuBuffer buf) : ctx(c), b(buf) {}
        Buffer(const Buffer&) = delete;
        ~Buffer() { ctx.destroy_buffer(b); }
    };

    struct Push {
        U count = 0, extra = 0;
        U b1 = 0, b8 = 0, b32 = 0;
        U w1 = 0, w8 = 0, warps = 0;
        U scalar = 0, index_mask = UINT32_MAX, x_mask = UINT32_MAX;
    };

    void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                             nullptr, 0, nullptr);
    }

    struct Kernel {
        const VkContext& ctx;
        ComputePipeline pipeline;
        Kernel(const VkContext& c, U mode) : ctx(c) {
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (U i = 0; i < 8; i++)
                bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            const VkSpecializationMapEntry entry{0, 0, sizeof(mode)};
            const VkSpecializationInfo spec{1, &entry, sizeof(mode), &mode};
            pipeline = ctx.create_compute_pipeline(ctx.shader_path("bench_solve_oracle.comp.spv"), bindings,
                                                   sizeof(Push), &spec);
        }
        Kernel(const Kernel&) = delete;
        ~Kernel() { ctx.destroy_compute_pipeline(pipeline); }
        void bind(std::initializer_list<GpuBuffer> buffers) const {
            U i = 0;
            for (const auto& buf : buffers) {
                const VkDescriptorBufferInfo info{buf.handle, 0, buf.size};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = pipeline.desc_set;
                w.dstBinding = i++;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &info;
                vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            }
            require(i == 8, "missing probe binding");
        }
        void dispatch(VkCommandBuffer cmd, const Push& push, U groups, U height = 1) const {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &pipeline.desc_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
            vkCmdDispatch(cmd, groups, height, 1);
        }
        template <class T> std::vector<T> read(const GpuBuffer& src, Count count) const {
            static_assert(sizeof(T) % 4 == 0);
            if (!count)
                return {};
            const Count bytes = count * sizeof(T);
            require(bytes <= src.size, "read outside production buffer");
            Buffer stage(ctx,
                         ctx.create_buffer(bytes, storage,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
            bind({src, stage.b, src, stage.b, src, src, src, src});
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                barrier(cmd);
                const U words = U(bytes / 4);
                dispatch(cmd, {words}, std::min(16384u, (words + 255) / 256));
            });
            std::vector<T> out(count);
            std::memcpy(out.data(), stage.b.mapped, bytes);
            return out;
        }
    };

    // Match vk_arch_profile's CPU-built geometric H, formula lattice and lamp options.
    LampSide assemble_problem(const std::string& name, int n, int k, Upload& single, Upload& half) {
        auto scene = std::make_shared<const Scene>(load_scene(name, 1920, 1080));
        const int events = walk_cut(largest_albedo(*scene));
        KindChoice kind;
        kind.lattice.l_p = kind.lattice.l_d = 1;
        kind.lattice.l_u = k;
        kind.lattice.order = 0;
        kind.lattice.direction_tent = true;
        auto cells = unified_scene(scene, n, k, {}, kind).cells;
        auto assembly = assemble(cells, 8, 8, EMPTY_TABLE_C_DEFAULT);
        std::vector<const UnifiedCell*> refs;
        for (const auto& cell : cells)
            refs.push_back(&cell);
        Carrier carrier(refs);
        Channels channels(carrier, assembly);
        FieldBuildCounts build;
        build.l_p = build.l_d = 1;
        build.max_events = events;
        build.stream = 11;
        build.share = ShareSetting::NEEDED;
        build.hand_on = HandOn::NONE;
        auto ops = prepare_operators(cells, assembly, build, StorageMode{}, &carrier, &channels);
        std::vector<char> chosen(cells.size());
        for (size_t i = 0; i < cells.size(); ++i) {
            auto& c = cells[i];
            const bool region = c.geometry.has_region();
            const bool field = c.declaration.gives == Gives::FIELD_ONLY;
            if (region && (field || !c.rays.present()))
                c.rays = rays_from_field(c, assembly.cell_entries[i]);
            chosen[i] = region && !field && c.rays.present();
        }
        LampCounts lamp;
        lamp.lines_a_entry = declared_lines_a_entry(carrier, assembly, ops.built);
        lamp.direction_side = 16;
        lamp.max_events = events;
        lamp.max_steps = 4 * events;
        lamp.sequence_length = 4;
        lamp.field_sources = SOURCES_AS_DECLARED;
        lamp.pencil_first = PencilFirst::OFF;
        lamp.stream = 11;
        lamp.share = ShareSetting::NEEDED;
        lamp.event_share = 0;
        lamp.event_depth = 1;
        auto side = lamp_side(carrier, assembly, lamp, {}, &channels, &ops.spread, &ops.fine);
        KeptCounts kept;
        kept.l_p = kept.l_d = 1;
        kept.max_events = events;
        kept.max_steps = 64 * std::max(1, events);
        kept.stream = 2011;
        kept.share = ShareSetting::NEEDED;
        const auto relation = exit_relation(carrier, assembly, ops, chosen, kept, nullptr, &channels);
        const auto transport = make_transport(assembly, ops.mode);
        for (Upload* u : {&single, &half}) {
            u->f = upload_cell_assets(u->ctx, ops, assembly, &relation, u == &half);
            u->t = upload_transport_links(u->ctx, transport, assembly, &relation, u == &half);
        }
        return side;
    }

    struct Layout {
        RowBuckets buckets;
        GpuBuffer info, ptr, col, weight;
    };

    Layout layout(const Upload& u, char id) {
        const auto& f = u.f;
        const auto& t = u.t;
        if (id == 'H')
            return {t.h_buckets, t.h_bucket_info, t.h_row_ptr, t.h_col_idx, t.h_vals};
        if (id == 'F')
            return {f.buckets, f.bucket_info, f.row_ptr, f.col_idx, f.fp16_weights ? f.val_rgb_f16 : f.val_rgb};
        return {t.g_buckets, t.g_bucket_info, t.g_row_ptr, t.g_col_idx, t.fp16_weights ? t.g_val_rgb_f16 : t.g_val_rgb};
    }

    struct Matrix {
        char id;
        RowBuckets buckets;
        std::vector<Row> rows;
        std::vector<U> col;
        std::vector<float> weights;
        U width() const { return id == 'H' ? 1 : 4; }
        Count nnz() const { return col.size(); }
        Count weight_bytes(bool half) const { return half ? 4 * ((nnz() * width() + 1) / 2) : 4 * nnz() * width(); }
    };

    Matrix inspect(const Kernel& reader, const Upload& single, const Upload& half, char id) {
        auto a = layout(single, id), b = layout(half, id);
        const auto& rb = a.buckets;
        const auto count = rb.non_empty_rows;
        require(b.buckets.total_nnz == rb.total_nnz && b.buckets.non_empty_rows == count, "precision layout mismatch");
        Matrix m{id, rb, reader.read<Row>(a.info, count), reader.read<U>(a.col, rb.total_nnz)};
        const auto ptr = reader.read<U>(a.ptr, rb.total_rows + 1);
        const auto rows16 = reader.read<Row>(b.info, count);
        require((!count || std::memcmp(m.rows.data(), rows16.data(), 16ull * count) == 0) &&
                    m.col == reader.read<U>(b.col, m.nnz()) && ptr == reader.read<U>(b.ptr, ptr.size()),
                "different CSR uploads");
        const auto targets = id == 'F' ? reader.read<U>(single.f.row_target, rb.total_rows) : std::vector<U>{};
        require(ptr.front() == 0 && ptr.back() == m.nnz() && std::is_sorted(ptr.begin(), ptr.end()),
                "invalid CSR offsets");
        std::vector<bool> seen(single.f.unknown_count);
        Count covered = 0, wide = 0, unsorted = 0;
        for (const Row& r : m.rows) {
            require(r.begin < r.end && r.end <= m.nnz() && r.target < seen.size() && !seen[r.target],
                    "invalid bucket record");
            seen[r.target] = true;
            const U row = id == 'F' ? U(std::lower_bound(ptr.begin(), ptr.end(), r.begin) - ptr.begin()) : r.target;
            require(row < rb.total_rows && ptr[row] == r.begin && ptr[row + 1] == r.end &&
                        (id != 'F' || targets[row] == r.target),
                    "CSR and buckets disagree");
            covered += r.end - r.begin;
            const auto start = m.col.begin() + r.begin, end = m.col.begin() + r.end;
            const auto [lo, hi] = std::minmax_element(start, end);
            require(*hi < seen.size(), "unmapped column");
            wide += (*hi - *lo > 65535);
            unsorted += !std::is_sorted(start, end);
        }
        require(covered == m.nnz(), "missing nonzeros");
        m.weights = reader.read<float>(a.weight, m.nnz() * m.width());
        for (float v : m.weights)
            require(std::isfinite(v) && v >= 0, "invalid optical coefficient");
        for (U v : reader.read<U>(b.weight, m.weight_bytes(true) / 4))
            require((v & 0x7c00) != 0x7c00 && (v & 0x7c000000) != 0x7c000000, "nonfinite half");
        std::cout << "matrix " << id << " rows=" << rb.total_rows << " active=" << count << " nnz=" << m.nnz()
                  << " b1=" << rb.b1_count << " b8=" << rb.b8_count << " b32=" << rb.b32_count << " wide=" << wide
                  << " unsorted=" << unsorted << " ptr=" << ptr.size() * 4 << '\n';
        return m;
    }


    using Matrices = std::array<Matrix, 3>;
    constexpr int samples = 21;

    struct Traffic {
        Count weight = 0, index = 0, info = 0, gather = 0, update = 0, reduction = 0, publish = 0, flops = 0;
        Count sparse() const { return weight + index + info + gather + update; }
        Count round() const { return sparse() + reduction; }
        Count timed(int rounds) const { return round() * rounds + publish; }
    };

    U partial_groups(U n) {
        return std::min(128u, (n + 255) / 256);
    }

    // Logical device bytes, counting records once per row and the local side of partial D2H copies.
    Traffic anatomy(const Matrices& matrices, Count n, Count entries, Count in, bool half) {
        Traffic b;
        for (const Matrix& m : matrices) {
            b.weight += m.weight_bytes(half);
            b.index += 4 * m.nnz();
            b.info += 16 * m.rows.size();
            b.gather += 16 * m.nnz();
            b.update += 32 * m.rows.size();
            b.flops += 6 * m.nnz() + 3 * m.rows.size();
        }
        b.reduction = 80 * n + 64 * partial_groups(n);
        // Publish walks H by row pointer and reads one IN flag for each unknown.
        const auto& h = matrices.front();
        b.publish = 68 * n + 16 * in + 8 * entries + 20 * h.nnz() + h.weight_bytes(half);
        std::cout << "bytes " << (half ? 16 : 32) << " w=" << b.weight << " col=" << b.index << " info=" << b.info
                  << " x=" << b.gather << " y=" << b.update << " reduce=" << b.reduction << " publish=" << b.publish
                  << " round=" << b.round() << " flop=" << b.flops << " oi=" << double(b.flops) / b.round()
                  << " meta=" << 100.0L * (b.index + b.info) / b.round() << '\n';
        return b;
    }

    double relative(const std::vector<Colour>& values, const std::vector<Colour>& ref) {
        require(values.size() == ref.size(), "field length mismatch");
        long double error = 0, norm = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            for (int c = 0; c < 3; c++) {
                const long double a = values[i][c], b = ref[i][c];
                require(std::isfinite(a) && std::isfinite(b), "nonfinite field");
                error += (a - b) * (a - b);
                norm += b * b;
            }
        require(norm > 0, "null reference field");
        return std::sqrt(error / norm);
    }

    GpuSolveResult solve_once(SolverGpu& solver, const Upload& u, const LampSide& lamp, bool download, int fixed = 0) {
        GpuSolveOptions opt;
        opt.check_interval = 4;
        if (fixed) {
            opt.max_rounds = fixed;
            opt.stop_tol = -1;
        }
        opt.download_vectors = download;
        opt.keep_gpu_buffers = false;
        opt.fp16_weights = u.f.fp16_weights;
        auto r = solver.solve(u.f, u.t, lamp.S, lamp.laid_in, opt);
        require((fixed ? r.rounds == fixed : r.rounds < opt.max_rounds) && std::isfinite(r.last_change),
                "unconverged solve");
        for (const auto* v : {&r.u, &r.xu, &r.in_field})
            for (const auto& rgb : *v)
                for (int c = 0; c < 3; ++c)
                    require(std::isfinite(rgb[c]), "nonfinite solver output");
        return r;
    }

    struct Times {
        std::vector<double> ms;
        double report(const std::string& name, Count bytes, int rounds) {
            require(ms.size() == samples, "bad sample count");
            std::sort(ms.begin(), ms.end());
            const double t = ms[samples / 2];
            require(ms.front() > 0 && std::isfinite(ms.back()), "invalid GPU interval");
            std::cout << "time " << name << " rounds=" << rounds << " bytes=" << bytes << " ms=" << t
                      << " p25=" << ms[5] << " p75=" << ms[15] << " GBs=" << bytes / (1.e6L * t) << std::endl;
            return t;
        }
    };

    GpuSolveResult benchmark_real(SolverGpu& solver, const Upload& u, const LampSide& lamp, const Traffic& b) {
        Times times;
        const auto ref = solve_once(solver, u, lamp, true);
        for (int i = -3; i < samples; ++i) {
            auto r = solve_once(solver, u, lamp, false);
            require(r.rounds == ref.rounds, "unstable round count");
            if (i >= 0)
                times.ms.push_back(r.total_gpu_ms);
        }
        times.report(u.f.fp16_weights ? "Real-FP16" : "Real-FP32", b.timed(ref.rounds), ref.rounds);
        return ref;
    }


    enum class Format { Linear, Log, E4M3 };

    // Unsigned optical values. E4M3FN uses an implicit leading one from 2^-6 up,
    // seven subnormal levels, ties-to-even and finite saturation at 448.
    float round_weight(float v, float peak, Format format) {
        if (!v)
            return 0;
        if (format == Format::E4M3) {
            const int exponent = std::max(-6, std::ilogb(v));
            const double step = std::ldexp(1.0L, exponent - 3);
            return float(std::min<double>(448, std::nearbyint(v / step) * step));
        }
        const double ratio = double(v) / peak;
        if (format == Format::Linear)
            return float(peak * (std::round(ratio * 255) / 255));
        // Reserve zero. The other 255 levels cover 16 stops below the row maximum.
        const int code = std::clamp<int>(std::lround(255 + std::log2(ratio) * (254.0L / 16)), 1, 255);
        return ratio < std::ldexp(1.0L, -17) ? 0 : float(peak * std::exp2((code - 255) * (16.0L / 254)));
    }

    // A concrete lossless index cost, distinct from the idealized three-byte shader.
    // Store the initial base in the unused fourth bucket word for all-active solves.
    void delta_cost(const Matrices& matrices) {
        Count escapes = 0, indices = 0, channels = 0, rows = 0;
        for (const auto& m : matrices) {
            rows += m.rows.size();
            channels += m.nnz() * (m.id == 'H' ? 1 : 3);
            indices += m.nnz();
            for (const Row& r : m.rows) {
                U previous = m.col[r.begin], decoded = previous;
                for (U j = r.begin; j < r.end; ++j) {
                    const U delta = m.col[j] - previous;
                    const uint16_t code = uint16_t(std::min(delta, 65535u));
                    if (code == 65535u) {
                        decoded = m.col[j];
                        ++escapes;
                    } else
                        decoded += code;
                    require(decoded == m.col[j], "lossy delta");
                    previous = m.col[j];
                }
            }
        }
        std::cout << "delta escapes=" << escapes << " bytes=" << 2 * indices + 4 * escapes << " rgb8=" << channels
                  << " scales=" << 4 * rows << '\n';
    }

    void precision(SolverGpu& solver, const Upload& u, const LampSide& lamp, const Matrices& matrices,
                   const GpuSolveResult& ref) {
        require(round_weight(1.0625, 1, Format::E4M3) == 1 && round_weight(1.1875, 1, Format::E4M3) == 1.25 &&
                    round_weight(1.f / 1024, 1, Format::E4M3) == 0 && round_weight(500, 500, Format::E4M3) == 448,
                "E4M3 rounding");
        delta_cost(matrices);
        for (auto format : {Format::Linear, Format::Log, Format::E4M3}) {
            Count lost = 0;
            for (const Matrix& m : matrices) {
                if (!m.nnz())
                    continue;
                auto values = m.weights;
                for (const auto& r : m.rows) {
                    const auto begin = values.begin() + Count(m.width()) * r.begin;
                    const auto end = values.begin() + Count(m.width()) * r.end;
                    const float peak = *std::max_element(begin, end);
                    for (auto it = begin; it != end; ++it) {
                        const float rounded = round_weight(*it, peak, format);
                        lost += (*it > 0 && !rounded);
                        *it = rounded;
                    }
                }
                u.ctx.upload_buffer(layout(u, m.id).weight, values.data(), values.size() * sizeof(float));
            }
            auto result = solve_once(solver, u, lamp, true);
            const double fixed_error = result.rounds == ref.rounds
                                           ? relative(result.u, ref.u)
                                           : relative(solve_once(solver, u, lamp, true, ref.rounds).u, ref.u);
            const char* name = format == Format::Linear ? "linear" : format == Format::Log ? "log" : "e4m3";
            std::cout << "precision " << name << " rel=" << relative(result.u, ref.u) << " rounds=" << result.rounds
                      << " fixed=" << fixed_error << " lost=" << lost << std::endl;
        }
        for (const Matrix& m : matrices)
            if (m.nnz())
                u.ctx.upload_buffer(layout(u, m.id).weight, m.weights.data(), m.weights.size() * sizeof(float));
        require(relative(solve_once(solver, u, lamp, true).u, ref.u) == 0, "restored solve mismatch");
    }


    void structure(const Matrix& m, U columns) {
        if (!m.nnz())
            return;
        struct Tile {
            U h, w;
            Count count = 0;
            std::vector<U> last;
        };
        std::array<Tile, 4> tiles{{{4, 4}, {8, 8}, {16, 8}, {16, 16}}};
        for (auto& t : tiles)
            t.last.assign((columns + t.w - 1) / t.w, UINT32_MAX);
        std::array<Count, 5> groups{};
        std::vector<U> mask((columns + 3) / 4), touched;
        std::vector<U> lengths(m.buckets.empty_rows, 0);
        auto rows = m.rows;
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.begin < b.begin; });
        Count unique = 0;
        for (U i = 0; i < rows.size(); ++i) {
            const Row r = rows[i];
            const U row = m.id == 'F' ? i : r.target;  // Physical F row permutation, full H entry lattice.
            lengths.push_back(r.end - r.begin);
            for (U j = r.begin; j < r.end; ++j) {
                const U c = m.col[j];
                require(c < columns, "invalid tile column");
                const auto v = m.weights.data() + Count(j) * m.width();
                if (v[0] == 0 && (m.width() == 1 || (v[1] == 0 && v[2] == 0)))
                    continue;
                U& bits = mask[c / 4];
                if (!bits)
                    touched.push_back(c / 4);
                bits |= 1u << (c % 4);
                for (auto& t : tiles) {
                    auto& last = t.last[c / t.w];
                    if (last != row / t.h) {
                        last = row / t.h;
                        ++t.count;
                    }
                }
            }
            for (U q : touched) {
                const int used = std::popcount(mask[q]);
                ++groups[used];
                unique += used;
                mask[q] = 0;
            }
            touched.clear();
        }
        const Count occupied = std::accumulate(groups.begin(), groups.end(), Count{});
        groups[0] = lengths.size() * mask.size() - occupied;
        require(unique && unique <= m.nnz(), "bad tile occupancy");
        std::cout << "tiles " << m.id << " unique=" << unique;
        for (const auto& t : tiles)
            std::cout << " t" << t.h << "x" << t.w << "=" << t.count << " d" << t.h << "x" << t.w << "="
                      << 100.0L * unique / (t.count * t.h * t.w);
        for (U i = 0; i <= 4; ++i)
            std::cout << " q" << i << "=" << groups[i];
        std::cout << '\n';
        std::sort(lengths.begin(), lengths.end());
        for (auto first : {size_t(0), size_t(m.buckets.empty_rows)}) {
            const size_t n = lengths.size() - first;
            long double sum2 = 0, gini = 0;
            for (size_t j = 0; j < n; ++j) {
                const long double v = lengths[first + j];
                sum2 += v * v;
                gini += (2.0L * j + 1 - n) * v;
            }
            const auto percentile = [&](U p) { return lengths[first + (p * n + 99) / 100 - 1]; };
            std::cout << "length " << m.id << " n=" << n << " min=" << lengths[first] << " p50=" << percentile(50)
                      << " p90=" << percentile(90) << " p99=" << percentile(99) << " max=" << lengths.back()
                      << " gini=" << gini / n / m.nnz()
                      << " cv=" << std::sqrt(std::max(0.0L, sum2 * n / m.nnz() / m.nnz() - 1)) << '\n';
            if (!m.buckets.empty_rows)
                break;
        }
    }


    // One request per distinct sector of one warp instruction. Buffer bases are synthetic,
    // line aligned and contiguous. The low bits hold the sector number within that layout.
    enum Stream : U { Weight, Index, Header, X, Source, Dest, Rhs, Partial };
    constexpr U store = 1u << 31, kind_shift = 28, address_mask = (1u << kind_shift) - 1;
    struct Trace {
        std::vector<U> sectors;
        U next = 0;
        U reserve(Stream kind, Count bytes) {
            U base = next;
            next += 4 * ((bytes + 127) / 128);
            require(next <= address_mask, "trace exceeds sector address space");
            return base | (U(kind) << kind_shift);
        }
        U x, src, dst, b, partial, groups;
        explicit Trace(U n)
            : x(reserve(X, 16ull * n)), src(reserve(Source, 16ull * n)), dst(reserve(Dest, 16ull * n)),
              b(reserve(Rhs, 16ull * n)), partial(reserve(Partial, 4 * 32 * partial_groups(n))),
              groups(partial_groups(n)) {}
        void span(U base, U start, U end) {
            for (U s = start; s < end; ++s)
                sectors.push_back(base + s);
        }
        void reduce(U n) {
            // Grid-stride loops in increasing k, followed by workgroup partials.
            for (U i = 0; i < n; i += 32) {
                const U first = i / 2, end = (std::min(i + 32, n) + 1) / 2;
                for (U buf : {dst, src, x | store, b, src | store})
                    span(buf, first, end);
            }
            span(partial | store, 0, groups);
        }
    };

    struct Lanes {
        std::array<U, 32> ids;
        U size = 0;
        void push(U i) { ids[size++] = i; }
        void sort() { std::sort(ids.begin(), ids.begin() + size); }
        void issue(Trace& trace, U base, U shift) const {
            U prev = UINT32_MAX;
            for (U lane = 0; lane < size; ++lane) {
                const U sector = ids[lane] >> shift;
                if (prev != sector)
                    trace.sectors.push_back(base + sector);
                prev = sector;
            }
        }
    };

    struct Gather {
        Count steps = 0, active = 0, distinct = 0, sectors = 0, lines = 0, ideal32 = 0, ideal128 = 0, staged = 0;
        void step(Trace& trace, U base, Lanes& x) {
            ++steps;
            active += x.size;
            ideal32 += (x.size + 1) / 2;
            ideal128 += (x.size + 7) / 8;
            x.sort();
            for (U i = 0; i < x.size; ++i) {
                const U v = x.ids[i], prev = i ? x.ids[i - 1] : UINT32_MAX;
                distinct += v != prev;
                lines += (v >> 3) != (prev >> 3);
                if ((v >> 1) != (prev >> 1)) {
                    trace.sectors.push_back(base + (v >> 1));
                    ++sectors;
                }
            }
        }
        void report(char id, U lanes) const {
            if (!steps)
                return;
            std::cout << "warp " << id << " b=" << lanes << " steps=" << steps << " active=" << active
                      << " distinct=" << distinct << " sec=" << sectors << " lines=" << lines << " i32=" << ideal32
                      << " i128=" << ideal128 << " staged=" << staged << " use=" << 1200.0L * distinct / (32 * sectors)
                      << " lane=" << 100.0L * active / (32 * steps) << '\n';
        }
    };

    void trace_matrix(Trace& t, const Matrix& m, bool half) {
        const auto& rb = m.buckets;
        const U info = t.reserve(Header, 16 * m.rows.size());
        const U index = t.reserve(Index, 4 * m.nnz());
        const U weight = t.reserve(Weight, m.weight_bytes(half));
        const bool h = m.id == 'H';
        const U x = h ? t.src : t.x, input = h ? t.src : t.dst, output = h ? t.x : t.dst;
        // H half2[j/2] gives the same sector as a 2-byte element j.
        const U shift = (h ? 3 : 1) + U(half);
        Count visited = 0;
        for (U lanes : {1u, 8u, 32u}) {
            const U start = lanes == 1 ? rb.b1_offset : lanes == 8 ? rb.b8_offset : rb.b32_offset;
            const U count = lanes == 1 ? rb.b1_count : lanes == 8 ? rb.b8_count : rb.b32_count;
            Gather g;
            for (U first = start; first < start + count; first += 32 / lanes) {
                const U end = std::min(start + count, first + 32 / lanes);
                t.span(info, first / 2, (end + 1) / 2);
                const auto& front = m.rows[first];
                const U len = front.end - front.begin;
                bool staged = m.id == 'F' && lanes == 1 && end - first == 32;
                if (m.id == 'F' && lanes == 1)
                    t.sectors.push_back(info + first / 2);  // finfo broadcast
                Lanes targets;
                for (U i = first; i < end; ++i) {
                    const Row& r = m.rows[i];
                    staged &= r.end - r.begin == len && r.begin == front.begin + (i - first) * len;
                    targets.push(r.target);
                }
                if (staged) {
                    ++g.staged;
                    for (U j = front.begin; j < front.begin + 32 * len; j += 32) {
                        t.span(index, j / 8, (j + 31) / 8 + 1);
                        t.span(weight, j >> shift, ((j + 31) >> shift) + 1);
                    }
                }
                for (U step = 0;; step += lanes) {
                    Lanes indices, cols;
                    for (U i = first; i < end; ++i) {
                        const auto& r = m.rows[i];
                        for (U j = r.begin + step; j < std::min(r.end, r.begin + step + lanes); ++j) {
                            indices.push(j);
                            cols.push(m.col[j]);
                        }
                    }
                    if (!cols.size)
                        break;
                    if (!staged) {
                        indices.sort();
                        indices.issue(t, index, 3);
                        indices.issue(t, weight, shift);
                    }
                    g.step(t, x, cols);
                }
                targets.sort();
                targets.issue(t, input, 1);
                targets.issue(t, output | store, 1);
            }
            visited += g.active;
            if (half)
                g.report(m.id, lanes);
        }
        require(visited == m.nnz(), "warp trace does not cover CSR");
    }

    Trace trace_round(const Matrices& matrices, U n, bool half) {
        Trace trace(n);
        for (const Matrix& m : matrices)
            trace_matrix(trace, m, half);
        trace.reduce(n);
        std::cout << "trace " << (half ? 16 : 32) << " sectors=" << trace.sectors.size() << " ws=" << 32ull * trace.next
                  << std::endl;
        return trace;
    }


    struct Misses {
        std::array<Count, 8> fills{};
        Count evicted = 0, requests = 0;
        Count total() const { return std::accumulate(fills.begin(), fills.end(), Count{}); }
        double hit() const { return 100.0L * (requests - total()) / requests; }
        void add(const Misses& other) {
            for (size_t i = 0; i < fills.size(); ++i)
                fills[i] += other.fills[i];
            evicted += other.evicted;
            requests += other.requests;
        }
    };

    struct CacheLine {
        U tag = UINT32_MAX, valid = 0, dirty = 0;
        bool operator==(const CacheLine&) const = default;
    };

    // A sector miss allocates one 32 B sector, including write misses. LRU replacement
    // operates on the parent 128 B line. Only dirty sectors are written back on eviction.
    using Set = std::array<CacheLine, 16>;
    struct L2 {
        std::vector<Set> sets;
        explicit L2(U mib) : sets(mib * 512) {}
        void access(U sector, U kind, bool write, Misses& stats) {
            ++stats.requests;
            const U tag = sector >> 2, bit = 1u << (sector & 3);
            Set& set = sets[tag % sets.size()];
            U i = 0;
            while (i < set.size() && set[i].tag != tag)
                ++i;
            CacheLine line;
            if (i == set.size()) {
                stats.evicted += std::popcount(set.back().dirty);
                --i;
                line.tag = tag;
            } else
                line = set[i];
            if (!(line.valid & bit)) {
                line.valid |= bit;
                ++stats.fills[kind];
            }
            if (write)
                line.dirty |= bit;
            for (; i > 0; --i)
                set[i] = set[i - 1];
            set.front() = line;
        }
        Misses round(const Trace& t, U phase) {
            Misses stats;
            const U stride = (t.dst - t.src) & address_mask;
            std::array<U, 8> offset{};
            if (phase & 1) {
                offset[Source] = stride;
                offset[Dest] = 0u - stride;
            }
            offset[Partial] = phase * t.groups;
            for (U event : t.sectors) {
                const U kind = (event >> kind_shift) & 7;
                access((event & address_mask) + offset[kind], kind, (event & store) != 0, stats);
            }
            if (phase == 3)
                for (U i = 0; i < 4 * t.groups; ++i)
                    access((t.partial & address_mask) + i, Partial, false, stats);
            return stats;
        }
    };

    struct Replay {
        std::array<Misses, 8> rounds;
        bool periodic = false;
        void run(const Trace& trace, U mib) {
            L2 cache(mib);
            for (U r = 0; r < 4; ++r)
                rounds[r] = cache.round(trace, r);
            const auto snapshot = cache.sets;
            for (U r = 0; r < 4; ++r)
                rounds[4 + r] = cache.round(trace, r);
            periodic = snapshot == cache.sets;
        }
        void report(U bits, U mib) const {
            require(periodic, "LRU state did not repeat at phase boundary");
            Misses all, steady;
            std::cout << "cache " << bits << " cap=" << mib << " hits=";
            for (U r = 0; r < 24; ++r) {
                const auto& round = rounds[r < 4 ? r : 4 + r % 4];
                all.add(round);
                if (r >= 4)
                    steady.add(round);
                std::cout << (r ? "," : "") << round.hit();
            }
            const auto& f = steady.fills;
            std::cout << " all=" << all.hit() << " steady=" << steady.hit() << " refs=" << steady.requests
                      << " misses=" << steady.total() << " weight=" << f[Weight] << " index=" << f[Index]
                      << " header=" << f[Header] << " wb=" << steady.evicted
                      << " dram=" << 32.0L * (steady.total() + steady.evicted) / 20 << std::endl;
        }
    };

    void sensitivity(const Trace& trace, bool half) {
        std::vector<U> capacities{6, 16, 32, 64, 128, 256};
        while (Count(capacities.back()) * 32768 < trace.next)
            capacities.push_back(capacities.back() * 2);
        std::vector<Replay> sims(capacities.size());
#pragma omp parallel for schedule(dynamic) num_threads(6)
        for (int i = 0; i < int(sims.size()); ++i)
            sims[i].run(trace, capacities[i]);
        for (size_t i = 0; i < sims.size(); ++i) {
            sims[i].report(half ? 16 : 32, capacities[i]);
            if (Count(capacities[i]) * 32768 >= trace.next)
                for (U r = 4; r < 8; ++r)
                    require(!sims[i].rounds[r].total(), "miss despite full residency");
        }
    }


    struct Arena {
        const VkContext& ctx;
        std::vector<GpuBuffer> buffers;
        explicit Arena(const VkContext& c) : ctx(c) {}
        Arena(const Arena&) = delete;
        ~Arena() {
            for (auto& b : buffers)
                ctx.destroy_buffer(b);
        }
        GpuBuffer empty(Count bytes) {
            buffers.push_back(
                ctx.create_buffer(std::max<Count>(bytes, 16),
                                  storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
            return buffers.back();
        }
        template <class T> GpuBuffer upload(const std::vector<T>& data) {
            buffers.push_back(ctx.create_device_buffer(data, storage));
            return buffers.back();
        }
        GpuBuffer pattern(Count bytes) {
            std::vector<U> data((bytes + 3) / 4);
            U rnd = 1;
            for (auto& word : data) {
                rnd = rnd * 1664525u + 1013904223u;
                word = (rnd & 0x007fffffu) | 0x3f000000u;
            }
            return upload(data);
        }
    };

    // Pre-record outside the measured interval. A single timestamp pair spans even
    // the multi-submit case. No host wait separates its 24 submissions.
    struct Commands {
        const VkContext& ctx;
        TimestampProfiler timer;
        std::vector<VkCommandBuffer> cmds;
        Commands(const VkContext& c, U submissions, const std::function<void(VkCommandBuffer, U)>& record)
            : ctx(c), timer(c.create_profiler(1)), cmds(submissions) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = c.command_pool();
            ai.commandBufferCount = submissions;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            BOLT_VK_CHECK(vkAllocateCommandBuffers(c.device(), &ai, cmds.data()));
            for (U i = 0; i < submissions; ++i) {
                const auto cmd = cmds[i];
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                BOLT_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                if (!i) {
                    barrier(cmd);
                    timer.reset(cmd);
                    timer.begin(cmd, "elapsed");
                } else
                    barrier(cmd);
                record(cmd, i);
                if (i + 1 == submissions)
                    timer.end(cmd, 0);
                BOLT_VK_CHECK(vkEndCommandBuffer(cmd));
            }
        }
        ~Commands() { vkFreeCommandBuffers(ctx.device(), ctx.command_pool(), U(cmds.size()), cmds.data()); }
        double run() const {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            for (const auto& cmd : cmds) {
                si.pCommandBuffers = &cmd;
                BOLT_VK_CHECK(vkQueueSubmit(ctx.queue(), 1, &si, VK_NULL_HANDLE));
            }
            BOLT_VK_CHECK(vkQueueWaitIdle(ctx.queue()));
            return timer.resolve().at(0).milliseconds;
        }
        void measure(const std::string& name, Count bytes, int rounds) const {
            Times t;
            for (int i = -4; i < samples; ++i) {
                const double ms = run();
                if (i >= 0)
                    t.ms.push_back(ms);
            }
            t.report(name, bytes, rounds);
        }
    };

    constexpr Count calibration = 512ull << 20;
    struct StreamCopy {
        Arena arena;
        Kernel copy;
        GpuBuffer input, output;
        Commands heat;
        void issue(VkCommandBuffer cmd, Count bytes) const {
            const U count = U(bytes / 32);
            copy.dispatch(cmd, {count, U(bytes % 32)}, std::clamp((count + 255) / 256, 1u, 65535u));
        }
        StreamCopy(const VkContext& c, const Traffic& traffic)
            : arena(c), copy(c, 1),
              input(arena.pattern((std::max({calibration, traffic.round(), traffic.publish}) / 32 + 1) * 16)),
              output(arena.empty(input.size)), heat(c, 1, [&](VkCommandBuffer cmd, U) {
                  GpuBuffer tail = arena.empty(16);
                  copy.bind({input, tail, input, output, input, input, input, input});
                  for (int i = 0; i < 16; ++i) {
                      if (i)
                          barrier(cmd);
                      issue(cmd, calibration);
                  }
              }) {}
        void warm() const {
            const auto start = std::chrono::steady_clock::now();
            do {
                heat.run();
            } while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(300));
        }
        void measure(const Traffic& traffic, int rounds) const {
            const auto& ctx = arena.ctx;
            heat.measure("Stream-large", 16 * calibration, 16);
            Commands matched(ctx, 1, [&](VkCommandBuffer cmd, U) {
                for (int r = 0; r <= rounds; ++r) {
                    if (r)
                        barrier(cmd);
                    issue(cmd, r < rounds ? traffic.round() : traffic.publish);
                }
            });
            matched.measure("Oracle-Stream", traffic.timed(rounds), rounds);
            std::array<U, 4> check{};
            ctx.download_buffer(output, check.data(), sizeof(check));
            require(check[0] == (((1664525u + 1013904223u) & 0x007fffffu) | 0x3f000000u), "copy verification");
        }
    };

    void launch_tax(const StreamCopy& heater, U n) {
        const auto& ctx = heater.arena.ctx;
        Arena arena(ctx);
        Kernel kernel(ctx, 2);
        const Count bytes = 24ull * 16 * n;
        const auto src = arena.pattern(bytes), dst = arena.empty(bytes);
        const auto scratch = arena.empty(16);
        kernel.bind({src, scratch, src, dst, src, src, src, src});
        const U groups = (n + 255) / 256;
        require(groups <= 65535, "launch grid too large");
        heater.warm();
        for (U submits : {24u, 1u, 0u}) {
            Commands cmd(ctx, std::max(1u, submits), [&](VkCommandBuffer c, U index) {
                if (!submits)
                    kernel.dispatch(c, {n}, groups, 24);
                else if (submits == 24)
                    kernel.dispatch(c, {n, index}, groups);
                else
                    for (U r = 0; r < 24; ++r) {
                        if (r)
                            barrier(c);
                        kernel.dispatch(c, {n, r}, groups);
                    }
            });
            cmd.measure(submits == 24 ? "Launch-24" : submits ? "Launch-batched" : "Launch-fused", 2 * bytes, 24);
        }
    }


    enum class Control { Native, Sequential, Packed, Decoded, Full, Resident };

    Push routing(const Matrix& m) {
        Push p{};
        p.b1 = m.buckets.b1_count;
        p.b8 = m.buckets.b8_count;
        p.b32 = m.buckets.b32_count;
        p.w1 = (p.b1 + 31) / 32;
        p.w8 = p.w1 + (p.b8 + 3) / 4;
        p.warps = p.w8 + p.b32;
        p.scalar = m.id == 'H';
        return p;
    }

    // Replace only the column stream. Step through compact active lanes, even at row tails.
    GpuBuffer sequential(Arena& arena, const Matrix& m, U n) {
        std::vector<U> cols(m.nnz(), UINT32_MAX);
        U sector = 0;
        const auto p = routing(m);
        U first = 0;
        for (auto [lanes, count] : {std::pair{1u, p.b1}, {8u, p.b8}, {32u, p.b32}}) {
            const U end = first + count;
            for (; first < end; first = std::min(first + 32 / lanes, end)) {
                for (U step = 0;; step += lanes) {
                    U rank = 0;
                    for (U i = first; i < std::min(end, first + 32 / lanes); ++i) {
                        const auto r = m.rows[i];
                        for (U j = r.begin + step; j < std::min(r.end, r.begin + step + lanes); ++j)
                            cols[j] = (32 * sector + rank++) % n;
                    }
                    if (!rank)
                        break;
                    sector = (sector + 1) % std::max(n / 32, 1u);
                }
            }
        }
        require(std::find(cols.begin(), cols.end(), UINT32_MAX) == cols.end(), "incomplete coalesced gather");
        return arena.upload(cols);
    }

    // Separate word arrays pack two local indices per word and four synthetic weight
    // codes per word. In wide rows some code bits select a page. The independent
    // RGB8 control keeps all weight bits and pays for an extra index byte.
    Count pack_stream(Arena& arena, const Matrix& m, Layout& buffers, bool decoded) {
        const bool h = m.id == 'H';
        auto rows = m.rows;
        const U per_word = decoded ? (h ? 2 : 1) : 4;
        std::vector<U> col((m.nnz() + 1) / 2), values((m.nnz() + per_word - 1) / per_word);
        Count shared = 0;
        for (auto& r : rows) {
            auto [lo, hi] = std::minmax_element(m.col.begin() + r.begin, m.col.begin() + r.end);
            require(*hi < (1u << 24), "control needs 24-bit addresses");
            const U mask = std::bit_ceil(((*hi - *lo) >> 16) + 1) - 1;
            const auto it = m.weights.begin();
            const float peak = *std::max_element(it + Count(r.begin) * m.width(), it + Count(r.end) * m.width());
            r.cell = decoded ? std::bit_cast<U>(peak) : *lo | (mask << 24);
            for (U j = r.begin; j < r.end; ++j) {
                const U address = decoded ? m.col[j] : m.col[j] - *lo;
                col[j / 2] |= (address & 65535u) << ((j % 2) * 16);
                const auto quant = [&](U c) {
                    return peak ? U(std::round(double(m.weights[Count(j) * m.width() + c]) / peak * 255)) : 0u;
                };
                U word = address >> 16;
                if (decoded) {
                    word |= quant(0) << 8;
                    if (!h)
                        word |= (quant(1) << 16) | (quant(2) << 24);
                } else {
                    word |= quant(0) & ~mask;
                    shared += (mask != 0);
                }
                values[j / per_word] |= word << ((j % per_word) * (32 / per_word));
            }
            for (U j = r.begin; j < r.end; ++j) {
                const U low = (col[j / 2] >> ((j % 2) * 16)) & 65535u;
                const U code = values[j / per_word] >> ((j % per_word) * (32 / per_word));
                const U high = decoded ? (code & 255u) : (code & (r.cell >> 24));
                require((decoded ? 0u : (r.cell & 0xffffffu)) + low + (high << 16) == m.col[j],
                        "packed address mismatch");
            }
        }
        buffers.col = arena.upload(col);
        buffers.weight = arena.upload(values);
        buffers.info = arena.upload(rows);
        if (!decoded)
            std::cout << "packed " << m.id << " shared=" << shared << " entries=" << m.nnz() << '\n';
        return 4 * (col.size() + values.size());
    }

    // Preserve even the row tails. Use one base per warp and byte lengths for b1/b8.
    // Fold only column, value and input-vector addresses in the resident variant.
    Count slice_stream(Arena& arena, const Matrix& m, Layout& buffers, Push& p, bool resident, const Kernel& reader,
                       U n, U groups) {
        if (resident) {
            p.index_mask = 65535;
            p.x_mask = 8191;
        }
        const auto weights = reader.read<U>(buffers.weight, m.weight_bytes(true) / 4);
        const U prefix = (p.b1 + p.b8 + 3) / 4;
        std::vector<U> lengths(prefix + p.b32), bases((p.warps + 3) / 4 * 4);
        const Count limit = std::min(m.nnz(), Count(p.index_mask) + 1);
        std::vector<U> cols(limit), values(p.scalar ? (limit + 1) / 2 : limit * 2);
        U pos = 0, warp = 0;
        for (U i = 0; i < m.rows.size(); ++i) {
            const Row& r = m.rows[i];
            const U len = r.end - r.begin;
            if (i < p.b1 + p.b8)
                lengths[i / 4] |= len << ((i % 4) * 8);
            else
                lengths[prefix + i - p.b1 - p.b8] = len;
            if (i < p.b1 ? i % 32 == 0 : i < p.b1 + p.b8 ? (i - p.b1) % 4 == 0 : true)
                bases[warp++] = pos;
            for (U j = r.begin; j < r.end; ++j, ++pos) {
                if (pos >= limit)
                    continue;
                cols[pos] = m.col[j];
                if (p.scalar)
                    values[pos / 2] |= ((weights[j / 2] >> ((j % 2) * 16)) & 65535u) << ((pos % 2) * 16);
                else {
                    values[pos * 2] = weights[j * 2];
                    values[pos * 2 + 1] = weights[j * 2 + 1];
                }
            }
        }
        require(warp == p.warps && pos == m.nnz(), "slice work mismatch");
        buffers.info = arena.upload(bases);
        buffers.ptr = arena.upload(lengths);
        buffers.col = arena.upload(cols);
        buffers.weight = arena.upload(values);
        const Count footprint = 4 * (bases.size() + lengths.size() + cols.size() + values.size()) +
                                16 * (std::min(Count(n), Count(p.x_mask) + 1) + Count(groups) * 256);
        require(!resident || footprint <= 3u << 20, "resident control exceeds 3 MiB");
        std::cout << "slice " << m.id << " resident=" << resident << " footprint=" << footprint << '\n';
        return 4 * (bases.size() + lengths.size());
    }

    void sparse_control(const StreamCopy& heater, const Kernel& reader, const Upload& half, const Matrices& matrices,
                        int rounds, Control control, const std::string& label) {
        const bool folded = control == Control::Full || control == Control::Resident;
        const bool packed = control == Control::Packed, decoded = control == Control::Decoded;
        const U mode = folded ? 5 : packed ? 4 : decoded ? 6 : 3;
        const auto& ctx = half.ctx;
        const U n = half.f.unknown_count;
        Arena arena(ctx);
        const auto x = arena.pattern(16ull * n);
        const auto y = arena.empty(16ull * (folded ? 32768 : n));
        const auto scratch = arena.empty(16);
        ctx.immediate_submit([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, y.handle, 0, y.size, 0); });
        std::array<std::unique_ptr<Kernel>, 3> kernels;
        std::array<Push, 3> pushes;
        std::array<U, 3> groups{};
        Count bytes = 0;
        for (U i = 0; i < 3; ++i) {
            const Matrix& m = matrices[i];
            if (!m.nnz())
                continue;
            auto buffers = layout(half, m.id);
            auto& p = pushes[i];
            p = routing(m);
            groups[i] = (p.warps + 7) / 8;
            Count headers = 16 * m.rows.size(), data = 4 * m.nnz() + m.weight_bytes(true);
            if (control == Control::Sequential)
                buffers.col = sequential(arena, m, n);
            if (packed || decoded)
                data = pack_stream(arena, m, buffers, decoded);
            if (folded) {
                groups[i] = std::min(groups[i], 128u);
                headers = slice_stream(arena, m, buffers, p, control == Control::Resident, reader, n, groups[i]);
            }
            require(groups[i] <= 65535, "sparse grid too large");
            bytes += headers + data + 16 * m.nnz() + 32 * m.rows.size();
            kernels[i] = std::make_unique<Kernel>(ctx, mode);
            kernels[i]->bind({buffers.col, scratch, x, y, buffers.info, buffers.weight, buffers.weight, buffers.ptr});
        }
        Commands cmds(ctx, 1, [&](VkCommandBuffer cmd, U) {
            auto apply = [&](U i) {
                if (kernels[i]) {
                    kernels[i]->dispatch(cmd, pushes[i], groups[i]);
                    barrier(cmd);
                }
            };
            // Keep one folded operand resident across the repeated passes.
            if (folded) {
                for (U i = 0; i < 3; ++i)
                    for (int r = 0; r < rounds; ++r)
                        apply(i);
            } else {
                for (int r = 0; r < rounds; ++r)
                    for (U i = 0; i < 3; ++i)
                        apply(i);
            }
        });
        heater.warm();
        cmds.measure(label, bytes * rounds, rounds);
        std::vector<float> results(y.size / 4);
        ctx.download_buffer(y, results.data(), y.size);
        double sum = 0;
        for (float value : results) {
            require(std::isfinite(value) && value >= 0, "invalid oracle result");
            sum += value;
        }
        require(sum > 0, "null sparse control");
        std::cout << "sum " << label << " value=" << sum << std::endl;
    }


    void audit(const VkContext& ctx, const std::string& name, int n, int k) {
        std::cout << "scene " << name << " n=" << n << " K=" << k << std::endl;
        Upload single(ctx), half(ctx);
        auto lamp = assemble_problem(name, n, k, single, half);
        Kernel reader(ctx, 0);
        std::array<Matrix, 3> matrices;
        for (U i = 0; i < 3; ++i)
            matrices[i] = inspect(reader, single, half, "HFG"[i]);
        const U size = single.f.unknown_count;
        const auto flags = reader.read<U>(single.t.is_in_entry, size);
        require(flags == reader.read<U>(half.t.is_in_entry, size), "IN flag mismatch");
        const auto in = std::count(flags.begin(), flags.end(), 1u);
        std::cout << "shape N=" << size << " entries=" << single.t.entry_count << " IN=" << in
                  << " cells=" << single.f.cell_count << std::endl;
        const auto fp32 = anatomy(matrices, size, single.t.entry_count, in, false);
        const auto fp16 = anatomy(matrices, size, single.t.entry_count, in, true);
        SolverGpu solver(ctx);
        StreamCopy heater(ctx, fp16);
        heater.warm();
        const auto ref = benchmark_real(solver, single, lamp, fp32);
        const auto packed = benchmark_real(solver, half, lamp, fp16);
        heater.measure(fp16, packed.rounds);
        std::cout << "precision fp16 rel=" << relative(packed.u, ref.u) << std::endl;
        precision(solver, single, lamp, matrices, ref);
        structure(matrices[0], single.t.entry_count);
        structure(matrices[1], size);
        for (bool is_half : {true, false})
            sensitivity(trace_round(matrices, size, is_half), is_half);
        launch_tax(heater, size);
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Native, "CSR");
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Sequential, "Oracle-Coalesced-Gather");
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Packed, "Oracle-Packed-U16Idx-U8Wt");
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Decoded, "Decoded-RGB8");
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Full, "Slice-full");
        sparse_control(heater, reader, half, matrices, packed.rounds, Control::Resident, "Oracle-L2-Resident");
    }
}  // namespace

int main(int argc, char** argv) try {
    int n = 8, k = 4;
    bool validate = false;
    std::vector<std::string> scenes;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sync-validation")
            validate = true;
        else if (arg == "--device" || arg == "--n" || arg == "--K") {
            require(++i < argc, "missing integer");
            const int v = std::stoi(argv[i]);
            if (arg == "--n")
                n = v;
            else if (arg == "--K")
                k = v;
            else
                require(v == 1, "this audit requires --device 1");
        } else if (!arg.starts_with('-'))
            scenes.push_back(arg);
        else
            throw std::invalid_argument("unknown option " + arg);
    }
    require(n > 0 && k > 0, "invalid lattice");
    if (scenes.empty())
        scenes = {"enclosure", "blog_spheres", "workshop", "three_rooms", "two_lamps", "reading_room", "arcade"};
    if (validate) {
        setenv("VK_LAYER_VALIDATE_SYNC", "1", 1);
        setenv("VK_LAYER_ENABLES", "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", 1);
    }
    VkContext ctx({1, validate});
    const auto& f = ctx.features();
    std::cout << std::setprecision(10) << "device 1 " << f.device_name << " " << f.driver_info
              << " warp=" << f.subgroup_size << " ns=" << f.timestamp_period_ns << " sync=" << validate << std::endl;
    require(f.subgroup_size == 32 && f.device_name.find("RTX 3090") != std::string::npos,
            "expected a 3090 with subgroup size 32");
    for (const auto& name : scenes)
        audit(ctx, name, n, k);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "Audit failed: " << ex.what() << std::endl;
    return 1;
}
