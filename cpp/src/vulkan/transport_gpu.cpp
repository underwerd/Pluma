#include "bolt/vulkan/transport_gpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/unified/ray_share.hpp"

namespace bolt::vk {

    namespace {

        using Clock = std::chrono::steady_clock;

        double ms_since(Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        uint32_t float_bits(float f) {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(uint32_t));
            return u;
        }

        float from_bits(uint32_t u) {
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(uint32_t));
            return f;
        }

        struct TransportPush {
            uint32_t mode;
            uint32_t exposed_out_count;
            uint32_t entry_count;
            uint32_t row_ptr_len;
            uint32_t handover_nnz;
            uint32_t num_chunks;
            uint32_t total_rays;
            uint32_t pos_side;
            uint32_t dir_side;
            uint32_t pos_count;
            float inv_total_rays;
            float tmin;
            float tmax;
            float entry_settle;
            uint32_t seed;
            uint32_t pad0;
        };
        static_assert(sizeof(TransportPush) == 64, "TransportPush must be 64 bytes (16 uint/float words)");

        struct PackPush {
            uint32_t mode, rows, fp16, use_b8;
        };
        static_assert(sizeof(PackPush) == 16);

        // Prefix of transport_pack_solver.comp's scratch buffer. Ranks stay on the device.
        struct PackSummary {
            uint32_t nnz;
            uint32_t counts[3];
            uint32_t weights[3];
            uint32_t row_end;
        };
        static_assert(sizeof(PackSummary) == 32);

        RowBuckets solver_buckets(const PackSummary& summary, uint32_t rows) {
            RowBuckets rb{};
            rb.total_rows = rows;
            rb.b1_count = summary.counts[0];
            rb.b8_count = summary.counts[1];
            rb.b32_count = summary.counts[2];
            rb.b8_offset = rb.b1_count;
            rb.b32_offset = rb.b8_offset + rb.b8_count;
            rb.non_empty_rows = rb.b32_offset + rb.b32_count;
            rb.empty_rows = rows - rb.non_empty_rows;
            rb.b1_nnz = summary.weights[0];
            rb.b8_nnz = summary.weights[1];
            rb.b32_nnz = summary.weights[2];
            rb.total_nnz = rb.b1_nnz + rb.b8_nnz + rb.b32_nnz;
            if (rb.non_empty_rows > rows || rb.total_nnz != summary.nnz || summary.row_end != summary.nnz) {
                throw std::runtime_error("TransportBuilderGpu: inconsistent GPU bucket summary");
            }
            return rb;
        }

        constexpr VkBufferUsageFlags kSsboUsage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        void barrier_start(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            mb.dstAccessMask = mb.srcAccessMask;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        void barrier_transfer_to_compute(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }

        void barrier_compute(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &mb, 0, nullptr, 0, nullptr);
        }

        void barrier_indirect(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }

        void barrier_compute_to_transfer(VkCommandBuffer cmd) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }

        Vec3 to_vec3(const float p[3]) {
            return Vec3{static_cast<Real>(p[0]), static_cast<Real>(p[1]), static_cast<Real>(p[2])};
        }

        void set_vec3(float dst[3], Vec3 v) {
            dst[0] = static_cast<float>(v.x);
            dst[1] = static_cast<float>(v.y);
            dst[2] = static_cast<float>(v.z);
        }

        bool face_matches(const RegionFace& rf, const GpuRegionFace& gf) {
            const Real scale = std::max<Real>(Real(1.0), std::max(length(rf.eu), length(rf.ev)));
            return length(rf.origin - to_vec3(gf.origin)) <= Real(1e-3) * scale &&
                   length(rf.eu - to_vec3(gf.eu)) <= Real(1e-3) * scale &&
                   length(rf.ev - to_vec3(gf.ev)) <= Real(1e-3) * scale;
        }

    }  // namespace

    void TransportBuilderGpu::sample_grid(int samples_per_entry, uint32_t& pos_side, uint32_t& dir_side,
                                          uint32_t& total_rays) {
        const uint32_t target = static_cast<uint32_t>(std::max(1, samples_per_entry));
        uint32_t ps = 1u;
        while (static_cast<uint64_t>(2u * ps) * (2u * ps) * (2u * ps) * (2u * ps) <= target) {
            ps *= 2u;
        }
        const uint32_t pos_count = ps * ps;
        const uint32_t dir_count = std::max(1u, (target + pos_count - 1u) / pos_count);
        uint32_t ds = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(dir_count))));
        while (ds * ds < dir_count) {
            ++ds;
        }
        if (ds < 1u) {
            ds = 1u;
        }
        pos_side = ps;
        dir_side = ds;
        total_rays = pos_count * ds * ds;
    }

    TransportBuilderGpu::TransportBuilderGpu(const VkContext& ctx, const GpuScene& gpu_scene,
                                             const AssembledScene& scene, const TransportGpuOptions& options)
        : ctx_(&ctx), gpu_scene_(&gpu_scene), scene_(&scene), options_(options), profiler_(ctx.create_profiler(512)) {
        const Interface& itf = scene.faces;
        const int entry_count_itf = itf.entry_count();
        if (scene.numbering.entry_count > 0 && scene.numbering.entry_count != entry_count_itf) {
            throw std::invalid_argument("TransportBuilderGpu: numbering entry_count differs from interface");
        }
        entry_count_ = static_cast<uint32_t>(entry_count_itf);
        const uint32_t row_ptr_len = entry_count_ + 1u;
        num_chunks_ = (row_ptr_len + 127u) / 128u;
        entry_settle_ = static_cast<float>(numerics().entry_settle);
        default_tmin_ = std::max(1.0e-5f, 1.0e-5f * gpu_scene.info.scene_radius);
        default_tmax_ = 4.0f * std::max(gpu_scene.info.scene_radius, 1.0e-3f);

        // 1. Face descriptors indexed by GpuScene region-face index (rf_idx) + grid bucket CSR.
        const int num_rg_faces = static_cast<int>(gpu_scene.host_region_faces.size());
        std::vector<GpuTransportFace> faces_host(num_rg_faces);
        std::vector<int> rf_of_iface_face(static_cast<std::size_t>(itf.face_total()), -1);
        std::vector<uint32_t> bucket_ptr_host{0u};
        std::vector<uint32_t> bucket_piece_host;
        const int num_iface_cells = static_cast<int>(itf.face_start.size()) - 1;

        for (int rf_idx = 0; rf_idx < num_rg_faces; ++rf_idx) {
            const GpuRegionFace& gf = gpu_scene.host_region_faces[static_cast<std::size_t>(rf_idx)];
            int icell = -1, iface = -1;
            if (gf.cell >= 0 && static_cast<std::size_t>(gf.cell) < scene.face_cell_of.size()) {
                const int cand = scene.face_cell_of[static_cast<std::size_t>(gf.cell)];
                if (cand >= 0 && cand < num_iface_cells && gf.face >= 0 && gf.face < itf.face_count(cand)) {
                    if (face_matches(itf.regions[static_cast<std::size_t>(cand)].face(gf.face), gf)) {
                        icell = cand;
                        iface = gf.face;
                    }
                }
            }
            if (icell < 0) {
                for (int c = 0; c < num_iface_cells && icell < 0; ++c) {
                    const int nf = itf.face_count(c);
                    for (int f = 0; f < nf; ++f) {
                        if (face_matches(itf.regions[static_cast<std::size_t>(c)].face(f), gf)) {
                            icell = c;
                            iface = f;
                            break;
                        }
                    }
                }
            }

            GpuTransportFace out{};
            const uint32_t boff = static_cast<uint32_t>(bucket_ptr_host.size() - 1u);
            if (icell >= 0) {
                const int fi = itf.face_index(icell, iface);
                rf_of_iface_face[static_cast<std::size_t>(fi)] = rf_idx;
                const RegionFace rf = itf.regions[static_cast<std::size_t>(icell)].face(iface);
                const Frame fr = itf.regions[static_cast<std::size_t>(icell)].frame(iface);
                const int nu = itf.face_nu[static_cast<std::size_t>(fi)];
                const int nv = itf.face_nv[static_cast<std::size_t>(fi)];
                const int K = itf.K_of(icell);
                const PlaneCoords pc = itf.plane(icell, iface);

                set_vec3(out.origin, rf.origin);
                out.inv_uu = static_cast<float>(Real(1.0) / dot(rf.eu, rf.eu));
                set_vec3(out.eu, rf.eu);
                out.inv_vv = static_cast<float>(Real(1.0) / dot(rf.ev, rf.ev));
                set_vec3(out.ev, rf.ev);
                out.area = static_cast<float>(rf.area());
                set_vec3(out.normal, rf.normal);
                out.cell_area = static_cast<float>(length(pc.eu) * length(pc.ev) / Real(nu * nv));
                set_vec3(out.u_axis, fr.t1);
                set_vec3(out.v_axis, fr.t2);
                out.nu = nu;
                out.nv = nv;
                out.K = K;
                out.bucket_offset = static_cast<int32_t>(boff);
                out.iface_cell = icell;
                out.face_id = iface;
                out.fi = fi;
                out.valid = 1;

                for (int g = 0; g < nu * nv; ++g) {
                    const std::vector<int>& pids = itf.grid[static_cast<std::size_t>(fi)][static_cast<std::size_t>(g)];
                    for (const int pid : pids) {
                        const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
                        if (!itf.parts[static_cast<std::size_t>(pp.part)].shared) {
                            bucket_piece_host.push_back(static_cast<uint32_t>(pid));
                        }
                    }
                    bucket_ptr_host.push_back(static_cast<uint32_t>(bucket_piece_host.size()));
                }
            } else {
                set_vec3(out.origin, to_vec3(gf.origin));
                set_vec3(out.eu, to_vec3(gf.eu));
                set_vec3(out.ev, to_vec3(gf.ev));
                out.inv_uu = static_cast<float>(1.0 / std::max(gf.uu * gf.uu, 1e-20));
                out.inv_vv = static_cast<float>(1.0 / std::max(gf.vv * gf.vv, 1e-20));
                out.area = gf.area;
                out.nu = 1;
                out.nv = 1;
                out.K = 1;
                out.bucket_offset = static_cast<int32_t>(boff);
                out.iface_cell = -1;
                out.face_id = gf.face;
                out.fi = -1;
                out.valid = 0;
                bucket_ptr_host.push_back(static_cast<uint32_t>(bucket_piece_host.size()));
            }
            faces_host[static_cast<std::size_t>(rf_idx)] = out;
        }

        // 2. Piece descriptors: fan-triangulated area CDF in (s, t), polygon CSR for find_entry, IN base.
        const int num_pieces = static_cast<int>(itf.pieces.size());
        std::vector<GpuTransportPiece> pieces_host(num_pieces);
        std::vector<std::array<float, 4>> tris_host;
        std::vector<std::array<int32_t, 4>> polys_host;
        std::vector<std::array<float, 2>> verts_host;

        for (int pid = 0; pid < num_pieces; ++pid) {
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(pid)];
            const int fi = itf.face_index(pp.cell, pp.face);
            const int nu = (fi >= 0) ? itf.face_nu[static_cast<std::size_t>(fi)] : 1;
            const int nv = (fi >= 0) ? itf.face_nv[static_cast<std::size_t>(fi)] : 1;
            float s_lo = 0.0f, t_lo = 0.0f, s_hi = 0.0f, t_hi = 0.0f;
            if (!pp.polygons.empty()) {
                Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
                for (const Polygon& poly : pp.polygons) {
                    for (const Vec2 v : poly) {
                        lo.x = std::min(lo.x, v.x);
                        lo.y = std::min(lo.y, v.y);
                        hi.x = std::max(hi.x, v.x);
                        hi.y = std::max(hi.y, v.y);
                    }
                }
                const float pad = std::max(1.0e-3f, (entry_settle_ / static_cast<float>(std::max(nu, nv))) * 4.0f);
                s_lo = static_cast<float>(lo.x) - pad;
                t_lo = static_cast<float>(lo.y) - pad;
                s_hi = static_cast<float>(hi.x) + pad;
                t_hi = static_cast<float>(hi.y) + pad;
            }

            std::vector<std::array<float, 6>> raw_tris;
            std::vector<double> tri_areas;
            double area_sum = 0.0;
            for (const Polygon& poly : pp.polygons) {
                const std::size_t nvx = poly.size();
                if (nvx < 3) {
                    continue;
                }
                for (std::size_t k = 1; k + 1 < nvx; ++k) {
                    const Vec2 a = poly[0], b = poly[k], c = poly[k + 1];
                    const double ar = 0.5 * std::abs(static_cast<double>(cross(b - a, c - a)));
                    raw_tris.push_back({static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(b.x),
                                        static_cast<float>(b.y), static_cast<float>(c.x), static_cast<float>(c.y)});
                    tri_areas.push_back(ar);
                    area_sum += ar;
                }
            }
            const int32_t tri_start = static_cast<int32_t>(tris_host.size() / 2u);
            int32_t tri_count = 0;
            if (area_sum > 0.0) {
                double cum = 0.0;
                const std::size_t nt = raw_tris.size();
                for (std::size_t t = 0; t < nt; ++t) {
                    cum += tri_areas[t];
                    const float cdf_hi = (t + 1 == nt) ? 1.0f : static_cast<float>(cum / area_sum);
                    const auto& r = raw_tris[t];
                    tris_host.push_back({r[0], r[1], r[2], r[3]});
                    tris_host.push_back({r[4], r[5], cdf_hi, 0.0f});
                    ++tri_count;
                }
            }

            const int32_t poly_start = static_cast<int32_t>(polys_host.size());
            int32_t poly_count = 0;
            for (const Polygon& poly : pp.polygons) {
                if (poly.size() < 3) {
                    continue;
                }
                const int32_t vstart = static_cast<int32_t>(verts_host.size());
                polys_host.push_back({vstart, static_cast<int32_t>(poly.size()), 0, 0});
                for (const Vec2 v : poly) {
                    verts_host.push_back({static_cast<float>(v.x), static_cast<float>(v.y)});
                }
                ++poly_count;
            }

            GpuTransportPiece out{};
            out.bbox[0] = s_lo;
            out.bbox[1] = t_lo;
            out.bbox[2] = s_hi;
            out.bbox[3] = t_hi;
            out.tri_start = tri_start;
            out.tri_count = tri_count;
            out.poly_start = poly_start;
            out.poly_count = poly_count;
            out.in_base = itf.entry(pid, SIDE_IN, 0);
            if (!options_.emitting_cells.empty()) {
                out.adaptive = options_.emitting_cells.at(scene.cell_of_face_cell.at(pp.cell));
            }
            if (options_.receiver_spread) {
                const auto m = piece_medians(pp.polygons);
                out.median_s = m.x;
                out.median_t = m.y;
            }
            pieces_host[static_cast<std::size_t>(pid)] = out;
        }

        // 3. Exposed out-entry descriptors.
        std::vector<GpuTransportOutEntry> out_host;
        for (int p = 0; p < num_pieces; ++p) {
            const PositionPiece& pp = itf.pieces[static_cast<std::size_t>(p)];
            if (itf.parts[static_cast<std::size_t>(pp.part)].shared) {
                continue;
            }
            const int fi = itf.face_index(pp.cell, pp.face);
            const int rf_idx = (fi >= 0 && fi < static_cast<int>(rf_of_iface_face.size()))
                                   ? rf_of_iface_face[static_cast<std::size_t>(fi)]
                                   : -1;
            if (rf_idx < 0) {
                continue;
            }
            const int squares = itf.squares_of(pp.cell);
            for (int sq = 0; sq < squares; ++sq) {
                out_host.push_back({itf.entry(p, SIDE_OUT, sq), p, sq, rf_idx});
            }
        }
        exposed_out_count_ = static_cast<uint32_t>(out_host.size());

        // 4. Handover triplets pre-packed as COO prefix (row = in-entry, col = out-entry, val bits).
        if (options_.include_handover) {
            const Triplets& ho = scene.handover;
            handover_nnz_ = static_cast<uint32_t>(ho.vals.size());
            handover_coo_raw_.reserve(static_cast<std::size_t>(handover_nnz_) * 4u);
            for (uint32_t i = 0; i < handover_nnz_; ++i) {
                const int r = ho.rows[i], c = ho.cols[i];
                if (r < 0 || r >= entry_count_itf || c < 0 || c >= entry_count_itf) {
                    throw std::runtime_error("TransportBuilderGpu: handover triplet index out of range");
                }
                handover_coo_raw_.push_back(static_cast<uint32_t>(r));
                handover_coo_raw_.push_back(static_cast<uint32_t>(c));
                handover_coo_raw_.push_back(float_bits(static_cast<float>(ho.vals[i])));
                handover_coo_raw_.push_back(0u);
            }
        }

        // 5. Upload static descriptors and allocate fixed buffers.
        out_desc_buf_ = ctx.create_device_buffer(out_host, kSsboUsage);
        face_buf_ = ctx.create_device_buffer(faces_host, kSsboUsage);
        piece_buf_ = ctx.create_device_buffer(pieces_host, kSsboUsage);
        tri_buf_ = ctx.create_device_buffer(tris_host, kSsboUsage);
        poly_buf_ = ctx.create_device_buffer(polys_host, kSsboUsage);
        poly_vert_buf_ = ctx.create_device_buffer(verts_host, kSsboUsage);
        bucket_ptr_buf_ = ctx.create_device_buffer(bucket_ptr_host, kSsboUsage);
        bucket_piece_buf_ = ctx.create_device_buffer(bucket_piece_host, kSsboUsage);

        ctrl_buf_ = ctx.create_buffer(16, kSsboUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        sink_buf_ = ctx.create_buffer(VkDeviceSize(entry_count_) * sizeof(float) * (options_.receiver_spread ? 2 : 1),
                                      kSsboUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        row_ptr_buf_ = ctx.create_buffer(VkDeviceSize(row_ptr_len) * sizeof(uint32_t), kSsboUsage,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        const VkDeviceSize prefix = std::max<VkDeviceSize>(num_chunks_ * sizeof(uint32_t), sizeof(PackSummary));
        scan_tmp_buf_ = ctx.create_buffer(prefix + VkDeviceSize(entry_count_) * sizeof(uint32_t), kSsboUsage,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        summary_buf_ = ctx.create_buffer(sizeof(PackSummary), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        indirect_buf_ = ctx.create_buffer(16, kSsboUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

        uint32_t pos_side = 0, dir_side = 0, total_rays = 0;
        sample_grid(options_.samples_per_entry, pos_side, dir_side, total_rays);
        ensure_coo_capacity(static_cast<uint64_t>(handover_nnz_) +
                            static_cast<uint64_t>(exposed_out_count_) * total_rays + 1024u);

        // 6. Compute pipeline + descriptors.
        std::vector<VkDescriptorSetLayoutBinding> bindings(18);
        for (uint32_t b = 0; b < 18; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType =
                (b == 0) ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        pipe_ = ctx.create_compute_pipeline(VkContext::shader_path("transport_build.comp.spv"), bindings,
                                            sizeof(TransportPush));
        write_descriptors();
        bindings.resize(8);
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pack_pipe_ = ctx.create_compute_pipeline(VkContext::shader_path("transport_pack_solver.comp.spv"), bindings,
                                                 sizeof(PackPush));

        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = ctx.command_pool();
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        BOLT_VK_CHECK(vkAllocateCommandBuffers(ctx.device(), &ai, &cmd_));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        BOLT_VK_CHECK(vkCreateFence(ctx.device(), &fi, nullptr, &fence_));

        stats_.exposed_out_count = exposed_out_count_;
        stats_.entry_count = entry_count_;
        stats_.vram_bytes = vram_bytes();
    }

    TransportBuilderGpu::~TransportBuilderGpu() {
        vkDestroyFence(ctx_->device(), fence_, nullptr);
        vkFreeCommandBuffers(ctx_->device(), ctx_->command_pool(), 1, &cmd_);
        ctx_->destroy_compute_pipeline(pack_pipe_);
        ctx_->destroy_compute_pipeline(pipe_);
        const auto d = [this](GpuBuffer& b) { ctx_->destroy_buffer(b); };
        d(out_desc_buf_);
        d(face_buf_);
        d(piece_buf_);
        d(tri_buf_);
        d(poly_buf_);
        d(poly_vert_buf_);
        d(bucket_ptr_buf_);
        d(bucket_piece_buf_);
        d(ctrl_buf_);
        d(sink_buf_);
        d(row_ptr_buf_);
        d(scan_tmp_buf_);
        d(summary_buf_);
        d(indirect_buf_);
        d(coo_buf_);
        d(csr_kv_buf_);
    }

    // Sequential build and pack submissions share one command buffer and fence.
    void TransportBuilderGpu::submit(const std::function<void(VkCommandBuffer)>& record) {
        BOLT_VK_CHECK(vkResetCommandBuffer(cmd_, 0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BOLT_VK_CHECK(vkBeginCommandBuffer(cmd_, &begin));
        record(cmd_);
        BOLT_VK_CHECK(vkEndCommandBuffer(cmd_));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd_;
        BOLT_VK_CHECK(vkQueueSubmit(ctx_->queue(), 1, &info, fence_));
        BOLT_VK_CHECK(vkWaitForFences(ctx_->device(), 1, &fence_, VK_TRUE, UINT64_MAX));
        BOLT_VK_CHECK(vkResetFences(ctx_->device(), 1, &fence_));
    }

    void TransportBuilderGpu::ensure_coo_capacity(uint64_t entries) {
        if (entries <= coo_capacity_ && coo_buf_.handle != VK_NULL_HANDLE && csr_kv_buf_.handle != VK_NULL_HANDLE) {
            return;
        }
        const uint64_t new_cap = std::max<uint64_t>(entries, coo_capacity_ * 2u + 1024u);
        ctx_->destroy_buffer(coo_buf_);
        ctx_->destroy_buffer(csr_kv_buf_);
        coo_buf_ = ctx_->create_buffer(new_cap * sizeof(uint32_t) * 4u, kSsboUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       false);
        csr_kv_buf_ = ctx_->create_buffer(new_cap * sizeof(uint32_t) * 2u, kSsboUsage,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        coo_capacity_ = new_cap;
        if (!handover_coo_raw_.empty()) {
            ctx_->upload_buffer(coo_buf_, handover_coo_raw_.data(),
                                static_cast<VkDeviceSize>(handover_coo_raw_.size() * sizeof(uint32_t)), 0);
        }
        if (pipe_.pipeline != VK_NULL_HANDLE) {
            write_descriptors();
        }
    }

    void TransportBuilderGpu::write_descriptors() {
        const VkAccelerationStructureKHR as_handle = gpu_scene_->region_tlas.handle;
        VkWriteDescriptorSetAccelerationStructureKHR as_info{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        as_info.accelerationStructureCount = 1;
        as_info.pAccelerationStructures = &as_handle;

        const std::array<const GpuBuffer*, 17> ssbos = {
            &gpu_scene_->cell_region_tri_offset,  // 1
            &gpu_scene_->region_face_of_tri,      // 2
            &out_desc_buf_,                       // 3
            &face_buf_,                           // 4
            &piece_buf_,                          // 5
            &tri_buf_,                            // 6
            &poly_buf_,                           // 7
            &poly_vert_buf_,                      // 8
            &bucket_ptr_buf_,                     // 9
            &bucket_piece_buf_,                   // 10
            &coo_buf_,                            // 11
            &ctrl_buf_,                           // 12
            &sink_buf_,                           // 13
            &row_ptr_buf_,                        // 14
            &csr_kv_buf_,                         // 15
            &scan_tmp_buf_,                       // 16
            &indirect_buf_,                       // 17
        };

        std::array<VkDescriptorBufferInfo, 17> bi{};
        std::array<VkWriteDescriptorSet, 18> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].pNext = &as_info;
        writes[0].dstSet = pipe_.desc_set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        for (size_t i = 0; i < ssbos.size(); ++i) {
            bi[i].buffer = ssbos[i]->handle;
            bi[i].offset = 0;
            bi[i].range = VK_WHOLE_SIZE;
            VkWriteDescriptorSet& w = writes[i + 1];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = pipe_.desc_set;
            w.dstBinding = static_cast<uint32_t>(i + 1);
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    void TransportBuilderGpu::record_build(VkCommandBuffer cmd, uint32_t total_rays, uint32_t pos_side,
                                           uint32_t dir_side, bool with_timestamps) {
        TransportPush push{};
        push.exposed_out_count = exposed_out_count_;
        push.entry_count = entry_count_;
        push.row_ptr_len = entry_count_ + 1u;
        push.handover_nnz = handover_nnz_;
        push.num_chunks = num_chunks_;
        push.total_rays = total_rays;
        push.pos_side = pos_side;
        push.dir_side = dir_side;
        push.pos_count = pos_side * pos_side;
        push.inv_total_rays = 1.0f / static_cast<float>(total_rays);
        push.tmin = options_.tmin > 0.0f ? options_.tmin : default_tmin_;
        push.tmax = options_.tmax > 0.0f ? options_.tmax : default_tmax_;
        push.entry_settle = entry_settle_;
        push.seed = options_.seed;
        push.pad0 = options_.receiver_spread;

        const auto dispatch_mode = [&](uint32_t mode, uint32_t groups) {
            if (groups == 0u) {
                return;
            }
            push.mode = mode;
            vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TransportPush), &push);
            // Workshop has more exposed columns than the portable X limit.
            const uint32_t y = (groups + 65534u) / 65535u;
            vkCmdDispatch(cmd, (groups + y - 1u) / y, y, 1u);
        };
        const auto dispatch_mode_indirect = [&](uint32_t mode) {
            push.mode = mode;
            vkCmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TransportPush), &push);
            vkCmdDispatchIndirect(cmd, indirect_buf_.handle, 0);
        };

        uint32_t s_total = 0, s_trace = 0, s_csr = 0;
        if (with_timestamps) {
            s_total = profiler_.begin(cmd, "build_total", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        barrier_start(cmd);
        vkCmdFillBuffer(cmd, row_ptr_buf_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, sink_buf_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, ctrl_buf_.handle, 0, VK_WHOLE_SIZE, handover_nnz_);
        barrier_transfer_to_compute(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &pipe_.desc_set, 0, nullptr);

        if (with_timestamps) {
            s_trace = profiler_.begin(cmd, "trace", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        dispatch_mode(0u, exposed_out_count_);
        barrier_compute(cmd);
        if (with_timestamps) {
            profiler_.end(cmd, s_trace, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            s_csr = profiler_.begin(cmd, "csr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        dispatch_mode(6u, 1u);
        barrier_indirect(cmd);
        dispatch_mode_indirect(1u);
        barrier_compute(cmd);
        dispatch_mode(2u, num_chunks_);
        barrier_compute(cmd);
        dispatch_mode(3u, 1u);
        barrier_compute(cmd);
        dispatch_mode(4u, num_chunks_);
        barrier_compute(cmd);
        dispatch_mode_indirect(5u);
        barrier_compute(cmd);
        if (with_timestamps) {
            profiler_.end(cmd, s_csr, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        barrier_compute_to_transfer(cmd);
        if (with_timestamps) {
            profiler_.end(cmd, s_total, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }
    }

    TransportGpuStats TransportBuilderGpu::run() {
        uint32_t pos_side = 0, dir_side = 0, total_rays = 0;
        sample_grid(options_.samples_per_entry, pos_side, dir_side, total_rays);
        const uint64_t max_coo =
            static_cast<uint64_t>(handover_nnz_) + static_cast<uint64_t>(exposed_out_count_) * total_rays;
        ensure_coo_capacity(max_coo);

        stats_ = {};
        stats_.entry_count = entry_count_;
        stats_.exposed_out_count = exposed_out_count_;
        stats_.pos_side = pos_side;
        stats_.dir_side = dir_side;
        stats_.rays_per_entry = total_rays;
        stats_.rays_traced = static_cast<uint64_t>(exposed_out_count_) * total_rays;
        stats_.vram_bytes = vram_bytes();

        const auto t0 = Clock::now();
        submit([&](VkCommandBuffer cmd) {
            profiler_.reset(cmd);
            record_build(cmd, total_rays, pos_side, dir_side, true);
        });
        stats_.wall_ms = ms_since(t0);

        const std::vector<TimestampScope> scopes = profiler_.resolve();
        if (scopes.size() != 3) {
            throw std::runtime_error("TransportBuilderGpu: unexpected timestamp scope count");
        }
        stats_.gpu_total_ms = scopes[0].milliseconds;
        stats_.gpu_trace_ms = scopes[1].milliseconds;
        stats_.gpu_csr_ms = scopes[2].milliseconds;
        return stats_;
    }

    std::vector<TransportGpuStats> TransportBuilderGpu::run_batch(uint32_t repeats) {
        repeats = std::max<uint32_t>(1u, std::min<uint32_t>(repeats, 128u));
        uint32_t pos_side = 0, dir_side = 0, total_rays = 0;
        sample_grid(options_.samples_per_entry, pos_side, dir_side, total_rays);
        const uint64_t max_coo =
            static_cast<uint64_t>(handover_nnz_) + static_cast<uint64_t>(exposed_out_count_) * total_rays;
        ensure_coo_capacity(max_coo);

        submit([&](VkCommandBuffer cmd) {
            profiler_.reset(cmd);
            for (uint32_t r = 0; r < repeats; ++r) {
                record_build(cmd, total_rays, pos_side, dir_side, true);
            }
        });
        const std::vector<TimestampScope> scopes = profiler_.resolve();
        if (scopes.size() != 3u * repeats) {
            throw std::runtime_error("TransportBuilderGpu: unexpected batch timestamp scope count");
        }
        std::vector<TransportGpuStats> out(repeats);
        for (uint32_t r = 0; r < repeats; ++r) {
            TransportGpuStats& st = out[r];
            st.entry_count = entry_count_;
            st.exposed_out_count = exposed_out_count_;
            st.pos_side = pos_side;
            st.dir_side = dir_side;
            st.rays_per_entry = total_rays;
            st.rays_traced = static_cast<uint64_t>(exposed_out_count_) * total_rays;
            st.gpu_total_ms = scopes[3u * r].milliseconds;
            st.gpu_trace_ms = scopes[3u * r + 1u].milliseconds;
            st.gpu_csr_ms = scopes[3u * r + 2u].milliseconds;
            st.vram_bytes = vram_bytes();
        }
        stats_ = out.back();
        return out;
    }

    GpuTransportLinks TransportBuilderGpu::build_solver_links(const AssembledScene& scene,
                                                              const EntryRelation* relation, bool fp16_weights) {
        if (stats_.rays_per_entry == 0u) {
            throw std::logic_error("TransportBuilderGpu: build_solver_links requires run or run_batch");
        }
        if (scene.numbering.entry_count != static_cast<int>(entry_count_) ||
            scene.numbering.unknown_count < scene.numbering.entry_count) {
            throw std::invalid_argument("TransportBuilderGpu: incompatible solver numbering");
        }

        // Reuse the canonical G conversion, bucket sort and IN mask. The empty CSR supplies
        // a correctly sized output row buffer and valid descriptors for the count pass.
        const auto start = Clock::now();
        Transport empty;
        empty.H.start.resize(entry_count_ + 1u);
        GpuTransportLinks links = upload_transport_links(*ctx_, empty, scene, relation, fp16_weights);
        try {
            repack_solver_links(links);
            links.upload_ms = ms_since(start);
        } catch (...) {
            destroy_transport_links(*ctx_, links);
            throw;
        }
        return links;
    }

    void TransportBuilderGpu::repack_solver_links(GpuTransportLinks& links) {
        if (stats_.rays_per_entry == 0u || links.entry_count != entry_count_ || !links.h_row_ptr || !links.h_col_idx ||
            !links.h_vals || !links.h_bucket_info) {
            throw std::invalid_argument("TransportBuilderGpu: repack requires a build and matching solver links");
        }
        const bool fp16_weights = links.fp16_weights;
        const auto pack_start = Clock::now();
        const uint32_t sg = ctx_->features().subgroup_size;
        const bool use_b8 = sg >= 8u && (sg & (sg - 1u)) == 0u;
        const auto bind_buffers = [&]() {
            const std::array<const GpuBuffer*, 8> buffers = {&ctrl_buf_,     &row_ptr_buf_,       &csr_kv_buf_,
                                                             &scan_tmp_buf_, &links.h_row_ptr,    &links.h_col_idx,
                                                             &links.h_vals,  &links.h_bucket_info};
            std::array<VkDescriptorBufferInfo, 8> info{};
            std::array<VkWriteDescriptorSet, 8> writes{};
            for (uint32_t i = 0; i < buffers.size(); ++i) {
                info[i] = {buffers[i]->handle, 0, VK_WHOLE_SIZE};
                auto& w = writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = pack_pipe_.desc_set;
                w.dstBinding = i;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &info[i];
            }
            vkUpdateDescriptorSets(ctx_->device(), writes.size(), writes.data(), 0, nullptr);
        };
        const auto dispatch = [&](VkCommandBuffer cmd, uint32_t mode, uint32_t count) {
            const PackPush push{mode, entry_count_, fp16_weights, use_b8};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack_pipe_.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack_pipe_.layout, 0, 1, &pack_pipe_.desc_set,
                                    0, nullptr);
            vkCmdPushConstants(cmd, pack_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            const uint32_t groups = std::max(1u, (count + 255u) / 256u);
            const uint32_t y = (groups + 65534u) / 65535u;
            vkCmdDispatch(cmd, (groups + y - 1u) / y, y, 1u);
        };

        // Split submissions at the one allowed readback so the returned allocations
        // scale with the actual CSR, even if nearly all rays escaped.
        bind_buffers();
        submit([&](VkCommandBuffer cmd) {
            profiler_.reset(cmd);
            const auto scope = profiler_.begin(cmd, "classify");
            barrier_start(cmd);
            vkCmdFillBuffer(cmd, scan_tmp_buf_.handle, 0, sizeof(PackSummary), 0u);
            barrier_transfer_to_compute(cmd);
            dispatch(cmd, 0u, entry_count_);
            barrier_compute_to_transfer(cmd);
            const VkBufferCopy copy{0u, 0u, sizeof(PackSummary)};
            vkCmdCopyBuffer(cmd, scan_tmp_buf_.handle, summary_buf_.handle, 1, &copy);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                                 0, nullptr);
            profiler_.end(cmd, scope);
        });
        PackSummary summary{};
        std::memcpy(&summary, summary_buf_.mapped, sizeof(summary));
        if (summary.nnz < handover_nnz_ || summary.nnz > coo_capacity_) {
            throw std::runtime_error("TransportBuilderGpu: invalid solver CSR size");
        }
        links.h_nnz = summary.nnz;
        links.h_buckets = solver_buckets(summary, entry_count_);
        const uint32_t words = fp16_weights ? (summary.nnz + 1u) / 2u : summary.nnz;
        const auto resize = [&](GpuBuffer& buffer, VkDeviceSize bytes) {
            if (buffer.size < bytes) {
                links.vram_bytes -= buffer.size;
                ctx_->destroy_buffer(buffer);
                buffer = ctx_->create_buffer(bytes, kSsboUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                links.vram_bytes += buffer.size;
            }
        };
        resize(links.h_col_idx, VkDeviceSize(summary.nnz) * sizeof(uint32_t));
        resize(links.h_vals, VkDeviceSize(words) * sizeof(uint32_t));
        resize(links.h_bucket_info, VkDeviceSize(links.h_buckets.non_empty_rows) * sizeof(GpuBucketRecord));
        bind_buffers();
        submit([&](VkCommandBuffer cmd) {
            const auto scope = profiler_.begin(cmd, "pack");
            barrier_start(cmd);
            dispatch(cmd, 1u, std::max(entry_count_, words));
            barrier_compute(cmd);
            profiler_.end(cmd, scope);
        });
        const auto scopes = profiler_.resolve();
        stats_.pack_gpu_ms = scopes.at(0).milliseconds + scopes.at(1).milliseconds;
        stats_.h_nnz = summary.nnz;
        stats_.pack_wall_ms = ms_since(pack_start);
    }

    uint32_t TransportBuilderGpu::h_nnz() const {
        uint32_t nnz = 0;
        ctx_->download_buffer(ctrl_buf_, &nnz, sizeof(uint32_t), 0);
        return nnz;
    }

    Transport TransportBuilderGpu::download_transport() {
        const auto t0 = Clock::now();
        uint32_t nnz = 0;
        ctx_->download_buffer(ctrl_buf_, &nnz, sizeof(uint32_t), 0);
        if (nnz < handover_nnz_ || static_cast<uint64_t>(nnz) > coo_capacity_) {
            throw std::runtime_error("TransportBuilderGpu: invalid COO count read back from GPU");
        }

        std::vector<uint32_t> rp_raw(entry_count_ + 1u, 0u);
        ctx_->download_buffer(row_ptr_buf_, rp_raw.data(), static_cast<VkDeviceSize>(rp_raw.size() * sizeof(uint32_t)),
                              0);
        if (rp_raw[0] != 0u || rp_raw[entry_count_] != nnz) {
            throw std::runtime_error("TransportBuilderGpu: CSR row_ptr endpoints mismatch nnz");
        }

        std::vector<uint32_t> kv_raw(static_cast<std::size_t>(nnz) * 2u, 0u);
        if (nnz > 0u) {
            ctx_->download_buffer(csr_kv_buf_, kv_raw.data(),
                                  static_cast<VkDeviceSize>(kv_raw.size() * sizeof(uint32_t)), 0);
        }
        std::vector<float> sink_f(entry_count_, 0.0f);
        ctx_->download_buffer(sink_buf_, sink_f.data(), static_cast<VkDeviceSize>(sink_f.size() * sizeof(float)), 0);

        Transport t{};
        t.mode = StorageMode{};
        t.H.start.resize(entry_count_ + 1u);
        for (uint32_t i = 0; i <= entry_count_; ++i) {
            if (rp_raw[i] > nnz || (i > 0 && rp_raw[i] < rp_raw[i - 1])) {
                throw std::runtime_error("TransportBuilderGpu: non-monotonic CSR row_ptr");
            }
            t.H.start[i] = static_cast<int>(rp_raw[i]);
        }
        t.H.cols.resize(nnz);
        t.H.vals.resize(nnz);
        for (uint32_t j = 0; j < nnz; ++j) {
            const uint32_t col = kv_raw[2u * j];
            if (col >= entry_count_) {
                throw std::runtime_error("TransportBuilderGpu: CSR column index out of range");
            }
            t.H.cols[j] = static_cast<int>(col);
            t.H.vals[j] = static_cast<Real>(from_bits(kv_raw[2u * j + 1u]));
        }
        t.sink.assign(entry_count_, Real(0.0));
        t.lost.assign(entry_count_, Real(0.0));
        t.lines.assign(entry_count_, Real(0.0));
        std::vector<Real> colsum(entry_count_, Real(0.0));
        for (uint32_t i = 0; i < entry_count_; ++i) {
            const float s = sink_f[i];
            t.sink[i] = static_cast<Real>(s);
            for (int k = t.H.start[i]; k < t.H.start[i + 1]; ++k) {
                colsum[static_cast<std::size_t>(t.H.cols[k])] += t.H.vals[k];
            }
        }
        const Interface& itf = scene_->faces;
        for (uint32_t e = 0; e < entry_count_; ++e) {
            if (itf.entry_side(static_cast<int>(e)) == SIDE_OUT) {
                t.lost[e] = Real(1.0) - colsum[e] - t.sink[e];
            }
        }

        stats_.h_nnz = nnz;
        stats_.download_ms = ms_since(t0);
        return t;
    }

    uint64_t TransportBuilderGpu::vram_bytes() const {
        const std::array<const GpuBuffer*, 16> bufs = {
            &out_desc_buf_,   &face_buf_,         &piece_buf_,  &tri_buf_,     &poly_buf_,    &poly_vert_buf_,
            &bucket_ptr_buf_, &bucket_piece_buf_, &ctrl_buf_,   &sink_buf_,    &row_ptr_buf_, &scan_tmp_buf_,
            &indirect_buf_,   &coo_buf_,          &csr_kv_buf_, &summary_buf_,
        };
        uint64_t total = 0;
        for (const GpuBuffer* b : bufs) {
            total += static_cast<uint64_t>(b->size);
        }
        return total;
    }

}  // namespace bolt::vk
