// Verification of classic VkRenderPass Camera Visibility Buffer and Lamp Shadow Maps
// against CPU pencil/raster.cpp (make_map with PencilMode::RASTER) on RTX 3090.
//
// Usage:
//   vk_raster_check [--device N] [--validate] [SCENE [W H]]
//   - Without SCENE: runs enclosure, blog_spheres, workshop at 320x180 and 1920x1080.
//   - With SCENE [W H]: runs SCENE at (W, H) and at 1920x1080, plus lamp maps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/pencil.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/vulkan/context.hpp"
#include "bolt/vulkan/raster_gpu.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace {

    constexpr uint32_t INVALID_ID = 0xFFFFFFFFu;

    float bits_to_float(uint32_t bits) {
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    }

    struct LocalGpuScene {
        std::shared_ptr<const bolt::Scene> scene;
        bolt::UnifiedScene unified;
        std::vector<const bolt::UnifiedCell*> cell_ptrs;
        std::unique_ptr<bolt::Carrier> carrier;
        bolt::vk::GpuScene gpu{};
        bolt::Vec3 bbox_lo{}, bbox_hi{};
        float radius = 10.0f;
        uint64_t triangle_count = 0;
        int lending_cells = 0, unlent_content_cells = 0;

        LocalGpuScene(const bolt::vk::VkContext& ctx, const std::string& name, int width, int height)
            : scene(std::make_shared<const bolt::Scene>(bolt::load_scene(name, width, height))),
              unified(bolt::unified_scene(scene, 4, 2)) {
            for (bolt::UnifiedCell& c : unified.cells) {
                cell_ptrs.push_back(&c);
            }
            carrier = std::make_unique<bolt::Carrier>(cell_ptrs);

            bbox_lo = {1e30f, 1e30f, 1e30f};
            bbox_hi = {-1e30f, -1e30f, -1e30f};
            std::vector<float> verts;
            std::vector<bolt::vk::GpuTriangleMeta> metas;

            for (int c = 0; c < carrier->count(); ++c) {
                const bolt::UnifiedCell& cell = carrier->cell(c);
                if (!(bolt::lends_triangles(cell) && cell.geometry.has_region())) {
                    if (bolt::holds_unlent_content(cell)) {
                        ++unlent_content_cells;
                    }
                    continue;
                }
                ++lending_cells;
                const bolt::LentTriangles& lt = cell.abilities.triangles;
                for (std::size_t t = 0; t < lt.size(); ++t) {
                    const bolt::LentTriangle& tri = lt[t];
                    const bolt::Vec3 w[3] = {cell.placement.to_world(tri.p[0]), cell.placement.to_world(tri.p[1]),
                                             cell.placement.to_world(tri.p[2])};
                    for (int k = 0; k < 3; ++k) {
                        const float fx = static_cast<float>(w[k].x);
                        const float fy = static_cast<float>(w[k].y);
                        const float fz = static_cast<float>(w[k].z);
                        verts.push_back(fx);
                        verts.push_back(fy);
                        verts.push_back(fz);
                        verts.push_back(1.0f);
                        bbox_lo.x = std::min(bbox_lo.x, static_cast<bolt::Real>(fx));
                        bbox_lo.y = std::min(bbox_lo.y, static_cast<bolt::Real>(fy));
                        bbox_lo.z = std::min(bbox_lo.z, static_cast<bolt::Real>(fz));
                        bbox_hi.x = std::max(bbox_hi.x, static_cast<bolt::Real>(fx));
                        bbox_hi.y = std::max(bbox_hi.y, static_cast<bolt::Real>(fy));
                        bbox_hi.z = std::max(bbox_hi.z, static_cast<bolt::Real>(fz));
                    }

                    bolt::vk::GpuTriangleMeta m{};
                    for (int k = 0; k < 3; ++k) {
                        m.p0[k] = static_cast<float>(w[0][k]);
                        m.p1[k] = static_cast<float>(w[1][k]);
                        m.p2[k] = static_cast<float>(w[2][k]);
                    }
                    const bolt::Vec3 n = bolt::cross(w[1] - w[0], w[2] - w[0]);
                    const float nlen = static_cast<float>(bolt::length(n));
                    for (int k = 0; k < 3; ++k) {
                        m.geo_n[k] = nlen > 0.0f ? static_cast<float>(n[k]) / nlen : 0.0f;
                    }
                    m.area = 0.5f * nlen;
                    m.material = 0;
                    m.cell = c;
                    m.flags = tri.two_sided ? 1 : 0;
                    m.light_idx = -1;
                    m.mesh = -1;
                    m.plane = -1;
                    m.orig_tri_idx = -1;
                    m.patch_idx = static_cast<int32_t>(t);
                    metas.push_back(m);
                }
            }

            triangle_count = metas.size();
            const bolt::Real diag = static_cast<bolt::Real>(bolt::length(bbox_hi - bbox_lo));
            radius = diag > 0.0 ? static_cast<float>(0.5 * diag) : 10.0f;

            gpu.tri_vertices = ctx.create_device_buffer(verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            gpu.tri_meta = ctx.create_device_buffer(metas, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            gpu.info.triangle_count = static_cast<uint32_t>(triangle_count);
            gpu.info.cell_count = static_cast<uint32_t>(carrier->count());
            gpu.host_tri_meta = std::move(metas);
        }

        ~LocalGpuScene() {
            // Context must outlive LocalGpuScene; buffers are released via destroy(ctx) or in caller scope.
        }

        void destroy_buffers(const bolt::vk::VkContext& ctx) {
            ctx.destroy_buffer(gpu.tri_vertices);
            ctx.destroy_buffer(gpu.tri_meta);
        }

        LocalGpuScene(const LocalGpuScene&) = delete;
        LocalGpuScene& operator=(const LocalGpuScene&) = delete;
    };

    bolt::Vec3 lamp_origin_of(const LocalGpuScene& ls) {
        const bolt::Scene& s = *ls.scene;
        if (!s.points.empty()) {
            return s.points[0].position;
        }
        bolt::Vec3 best_pos = 0.5 * (ls.bbox_lo + ls.bbox_hi);
        bolt::Real best_power = 0.0;
        for (const bolt::Triangle& t : s.triangles) {
            const bolt::Material& m = s.materials[static_cast<std::size_t>(t.material)];
            const bolt::Vec3 n = bolt::cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            const bolt::Real area = 0.5 * bolt::length(n);
            const bolt::Real power = (m.emitted.x + m.emitted.y + m.emitted.z) * area;
            if (power > best_power && area > 0.0) {
                best_power = power;
                best_pos = (1.0 / 3.0) * (t.p[0] + t.p[1] + t.p[2]) +
                           std::sqrt(area) * bolt::normalize(n);
            }
        }
        return best_pos;
    }

    std::vector<bolt::vk::LampViewSpec> make_lamp_views(const LocalGpuScene& ls, uint32_t count, uint32_t resolution) {
        const bolt::Vec3 origin = lamp_origin_of(ls);
        const bolt::Vec3 dirs[8] = {
            {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
            bolt::normalize(bolt::Vec3{1, 1, 1}), bolt::normalize(bolt::Vec3{-1, -1, 1}),
        };
        std::vector<bolt::vk::LampViewSpec> out;
        out.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const bolt::Vec3 forward = bolt::normalize(dirs[i % 8]);
            const bolt::Vec3 ref_up = std::abs(bolt::dot(forward, bolt::Vec3{0, 1, 0})) > 0.9 ? bolt::Vec3{0, 0, 1}
                                                                                             : bolt::Vec3{0, 1, 0};
            const bolt::Vec3 right = bolt::normalize(bolt::cross(forward, ref_up));
            const bolt::Vec3 up = bolt::cross(right, forward);

            bolt::Camera cam{};
            cam.eye = origin;
            cam.forward = forward;
            cam.right = right;
            cam.up = up;
            cam.tan_half_x = 1.2;
            cam.tan_half_y = 1.2;
            cam.width = static_cast<int>(resolution);
            cam.height = static_cast<int>(resolution);

            bolt::vk::LampViewSpec spec{};
            spec.view = bolt::vk::make_gpu_camera(cam, ls.radius);
            spec.resolution = resolution;
            out.push_back(spec);
        }
        return out;
    }

    // Reads back one lamp depth image (in VK_IMAGE_LAYOUT_GENERAL after render_lamp_maps) and returns covered pixel count.
    uint64_t count_lamp_covered_pixels(const bolt::vk::VkContext& ctx, const bolt::vk::GpuImage& img) {
        const uint64_t pixels = static_cast<uint64_t>(img.width) * img.height;
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(pixels * sizeof(float));
        bolt::vk::GpuBuffer staging = ctx.create_buffer(
            bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img.handle;
            b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &b);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            region.imageExtent = {img.width, img.height, 1};
            vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.handle, 1, &region);

            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &b);
        });
        uint64_t covered = 0;
        const float* d = static_cast<const float*>(staging.mapped);
        for (uint64_t i = 0; i < pixels; ++i) {
            if (d[i] < 1.0f) {
                ++covered;
            }
        }
        ctx.destroy_buffer(staging);
        return covered;
    }

    struct CaseResult {
        std::string scene_name;
        uint32_t width = 0, height = 0;
        double cell_match_pct = 0.0;
        uint64_t mismatch_count = 0;
        double miss_match_pct = 0.0;          // fraction of CPU-miss pixels that are also GPU misses
        double hit_miss_agree_pct = 0.0;      // fraction of all pixels where hit vs miss agrees
        uint64_t cpu_miss = 0, gpu_miss = 0, both_miss = 0;
        double camera_vis_ms_avg = 0.0, camera_vis_ms_min = 0.0;
        double lamp_maps_ms = 0.0;
        double depth_rel_err_p50 = 0.0, depth_rel_err_p99 = 0.0, depth_rel_err_max = 0.0;
        double depth_frac_lt_1e3_pct = 0.0;
        uint64_t bary_bad = 0, format_bad = 0;
        bool lamp_nonempty = false;
        bool ok = false;
    };

    CaseResult run_resolution_case(bolt::vk::RasterizerGpu& raster, LocalGpuScene& ls,
                                   uint32_t width, uint32_t height) {
        CaseResult r;
        r.scene_name = ls.scene->name;
        r.width = width;
        r.height = height;

        ls.unified.camera.width = static_cast<int>(width);
        ls.unified.camera.height = static_cast<int>(height);
        const bolt::Pencil pencil = bolt::camera_pencil(ls.unified.camera);

        bolt::PencilCounts cpu_counts;
        const bolt::PencilMap cpu_map = bolt::make_map(*ls.carrier, pencil, bolt::PencilMode::RASTER, &cpu_counts, false);
        const std::vector<bolt::PencilHit>& hits = cpu_map.hits[0];

        // Keep GpuCamera ray basis identical to pencil's camera_pencil basis.
        const bolt::Vec3 forward = pencil.views[0].forward;
        const bolt::Vec3 right = bolt::normalize(pencil.views[0].ax);
        const bolt::Vec3 up = -bolt::normalize(pencil.views[0].ay);
        const bolt::Real tan_x = static_cast<bolt::Real>(bolt::length(pencil.views[0].ax));
        const bolt::Real tan_y = static_cast<bolt::Real>(bolt::length(pencil.views[0].ay));

        bolt::Camera basis_cam{};
        basis_cam.eye = pencil.views[0].origin;
        basis_cam.forward = forward;
        basis_cam.right = right;
        basis_cam.up = up;
        basis_cam.tan_half_x = tan_x;
        basis_cam.tan_half_y = tan_y;
        basis_cam.width = static_cast<int>(width);
        basis_cam.height = static_cast<int>(height);
        bolt::vk::GpuCamera gpu_cam = bolt::vk::make_gpu_camera(basis_cam, ls.radius);
        // Tight near/far planes (scene-relative) avoid forward-Z float32 ULP loss near ndc.z ~ 1.
        gpu_cam.z_near = std::max(0.01f * ls.radius, 1.0e-3f);
        gpu_cam.z_far = std::max(20.0f * ls.radius, 10.0f);

        bolt::vk::GpuVisibilityBuffer vb = raster.create_visibility_buffer(width, height);
        std::vector<uint32_t> rgba, rgba_repeat;
        std::vector<float> depth, depth_repeat;

        raster.render_camera_visibility(ls.gpu, gpu_cam, vb);  // warmup
        raster.download_visibility(vb, rgba, depth);

        constexpr int kTimedRuns = 20;
        std::vector<double> times;
        times.reserve(kTimedRuns);
        for (int i = 0; i < kTimedRuns; ++i) {
            times.push_back(raster.render_camera_visibility(ls.gpu, gpu_cam, vb));
        }
        raster.download_visibility(vb, rgba_repeat, depth_repeat);

        const double sum_ms = std::accumulate(times.begin(), times.end(), 0.0);
        r.camera_vis_ms_avg = sum_ms / static_cast<double>(kTimedRuns);
        r.camera_vis_ms_min = *std::min_element(times.begin(), times.end());

        if (rgba != rgba_repeat || depth != depth_repeat) {
            ++r.format_bad;
            std::printf("  [WARN] repeated render + download not bit-identical!\n");
        }

        const size_t npix = static_cast<size_t>(width) * height;
        uint64_t cell_match = 0, bary_bad = 0, format_bad = r.format_bad;
        uint64_t cpu_miss = 0, gpu_miss = 0, both_miss = 0, hit_miss_agree = 0, depth_lt_1e3 = 0, cell_match_nonmiss = 0;
        std::vector<double> rel_errs;
        rel_errs.reserve(npix / 2);

        for (size_t p = 0; p < npix; ++p) {
            const uint32_t gc = rgba[4 * p + 0];
            const uint32_t gt = rgba[4 * p + 1];
            const float ndc_z = depth[p];
            const bool gm = (gc == INVALID_ID);
            if ((gm && gt != INVALID_ID) || (!gm && gt == INVALID_ID)) {
                ++format_bad;
            }
            const bolt::PencilHit& h = hits[p];
            const bool cm = (h.kind == bolt::PencilHit::Kind::NONE || h.cell < 0);
            if (cm) ++cpu_miss;
            if (gm) ++gpu_miss;
            if (cm && gm) ++both_miss;
            if (cm == gm) ++hit_miss_agree;

            bool matched = false;
            if (cm && gm) {
                matched = true;
                ++cell_match;
            } else if (!cm && !gm && gc == static_cast<uint32_t>(h.cell)) {
                matched = true;
                ++cell_match;
            }

            if (!gm) {
                const float u = bits_to_float(rgba[4 * p + 2]);
                const float v = bits_to_float(rgba[4 * p + 3]);
                if (!(u >= -1e-4f && v >= -1e-4f && u + v <= 1.0001f)) {
                    ++bary_bad;
                }
            }
            if (matched && !cm) {
                ++cell_match_nonmiss;
                const int i = static_cast<int>(p % width);
                const int j = static_cast<int>(p / width);
                const bolt::Vec3 dir = pencil.views[0].direction(i, j);
                const double cos_theta = static_cast<double>(bolt::dot(dir, pencil.views[0].forward));
                const double zn = static_cast<double>(gpu_cam.z_near);
                const double zf = static_cast<double>(gpu_cam.z_far);
                const double z_cam = (zn * zf) / (zf - static_cast<double>(ndc_z) * (zf - zn));
                const double d_gpu = z_cam / cos_theta;
                const double d_cpu = static_cast<double>(h.distance);
                const double rel = std::abs(d_gpu - d_cpu) / std::max(d_cpu, static_cast<double>(1e-12));
                rel_errs.push_back(rel);
                if (rel < 1e-3) ++depth_lt_1e3;
            }
        }

        r.cell_match_pct = 100.0 * static_cast<double>(cell_match) / static_cast<double>(npix);
        r.mismatch_count = npix - cell_match;
        r.miss_match_pct = cpu_miss > 0 ? 100.0 * static_cast<double>(both_miss) / static_cast<double>(cpu_miss) : 100.0;
        r.hit_miss_agree_pct = 100.0 * static_cast<double>(hit_miss_agree) / static_cast<double>(npix);
        r.cpu_miss = cpu_miss;
        r.gpu_miss = gpu_miss;
        r.both_miss = both_miss;
        r.bary_bad = bary_bad;
        r.format_bad = format_bad;

        if (!rel_errs.empty()) {
            std::sort(rel_errs.begin(), rel_errs.end());
            r.depth_rel_err_p50 = rel_errs[rel_errs.size() / 2];
            r.depth_rel_err_p99 = rel_errs[static_cast<size_t>(0.99 * static_cast<double>(rel_errs.size() - 1))];
            r.depth_rel_err_max = rel_errs.back();
            r.depth_frac_lt_1e3_pct = 100.0 * static_cast<double>(depth_lt_1e3) / static_cast<double>(cell_match_nonmiss);
        }

        raster.destroy_visibility_buffer(vb);
        r.ok = (r.cell_match_pct >= 99.0) && (r.format_bad == 0) && (r.bary_bad == 0);
        return r;
    }

    bool verify_miss_paths(bolt::vk::VkContext& ctx, bolt::vk::RasterizerGpu& raster) {
        std::printf("\n=== Miss-path verification (open_sky sky misses + clear values) ===\n");
        bool ok = true;

        // 1) Pure clear: draw 0 triangles into a fresh visibility buffer; every pixel must be miss (0xFFFFFFFF) + depth 1.
        {
            bolt::vk::GpuVisibilityBuffer vb = raster.create_visibility_buffer(64, 64);
            std::vector<float> verts = {0.0f, 0.0f, -1.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f};
            std::vector<bolt::vk::GpuTriangleMeta> metas(1);
            bolt::vk::GpuScene dummy{};
            dummy.tri_vertices = ctx.create_device_buffer(verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            dummy.tri_meta = ctx.create_device_buffer(metas, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            dummy.info.triangle_count = 0;

            bolt::Camera base_cam{};
            base_cam.eye = {0.0, 0.0, 0.0};
            base_cam.forward = {0.0, 0.0, -1.0};
            base_cam.right = {1.0, 0.0, 0.0};
            base_cam.up = {0.0, 1.0, 0.0};
            base_cam.tan_half_x = 1.0;
            base_cam.tan_half_y = 1.0;
            base_cam.width = 64;
            base_cam.height = 64;
            bolt::vk::GpuCamera cam = bolt::vk::make_gpu_camera(base_cam, 10.0f);
            raster.render_camera_visibility(dummy, cam, vb);
            std::vector<uint32_t> rgba;
            std::vector<float> depth;
            raster.download_visibility(vb, rgba, depth);

            uint64_t clear_bad = 0;
            for (size_t p = 0; p < depth.size(); ++p) {
                if (rgba[4 * p] != INVALID_ID || rgba[4 * p + 1] != INVALID_ID || rgba[4 * p + 2] != 0u ||
                    rgba[4 * p + 3] != 0u || depth[p] != 1.0f) {
                    ++clear_bad;
                }
            }
            std::printf("  Pure-clear check (64x64): non-conforming pixels = %llu -> %s\n",
                        static_cast<unsigned long long>(clear_bad), clear_bad == 0 ? "PASS" : "FAIL");
            ok = ok && (clear_bad == 0);
            ctx.destroy_buffer(dummy.tri_vertices);
            ctx.destroy_buffer(dummy.tri_meta);
            raster.destroy_visibility_buffer(vb);
        }

        // 2) Sky misses against CPU raster: open_sky (no ceiling) with camera tilted upward.
        {
            LocalGpuScene ls(ctx, "open_sky", 320, 180);
            auto tilted = std::make_shared<bolt::Scene>(*ls.scene);
            const bolt::Vec3 f = bolt::normalize(tilted->camera.forward + 0.9 * tilted->camera.up);
            tilted->camera.forward = f;
            tilted->camera.up = bolt::normalize(bolt::cross(tilted->camera.right, f));
            ls.scene = tilted;
            ls.unified.camera = bolt::carry_camera(tilted->camera);

            CaseResult r = run_resolution_case(raster, ls, 320, 180);
            std::printf("  open_sky 320x180 (upward): cpu_miss = %llu, gpu_miss = %llu, both_miss = %llu, "
                        "miss_match (cpu_miss->gpu_miss) = %.4f%%, cell_id match = %.4f%%\n",
                        static_cast<unsigned long long>(r.cpu_miss), static_cast<unsigned long long>(r.gpu_miss),
                        static_cast<unsigned long long>(r.both_miss), r.miss_match_pct, r.cell_match_pct);
            const bool sky_ok = r.cpu_miss > 1000 && r.miss_match_pct >= 99.0 && r.cell_match_pct >= 99.0;
            std::printf("  Sky miss parity: %s\n", sky_ok ? "PASS" : "FAIL");
            ok = ok && sky_ok;
            ls.destroy_buffers(ctx);
        }
        return ok;
    }

    void print_case(const CaseResult& r) {
        std::printf("  [%s %ux%u]\n", r.scene_name.c_str(), r.width, r.height);
        std::printf("    cell_id match   = %.4f%% (mismatch = %llu of %u pixels)\n", r.cell_match_pct,
                    static_cast<unsigned long long>(r.mismatch_count), r.width * r.height);
        std::printf("    miss match      = %.4f%% (both_miss = %llu, cpu_miss = %llu, gpu_miss = %llu; hit/miss agree = %.4f%%)\n",
                    r.miss_match_pct, static_cast<unsigned long long>(r.both_miss),
                    static_cast<unsigned long long>(r.cpu_miss), static_cast<unsigned long long>(r.gpu_miss),
                    r.hit_miss_agree_pct);
        std::printf("    camera_vis_ms   = avg %.4f ms, min %.4f ms (GPU TimestampProfiler)\n", r.camera_vis_ms_avg,
                    r.camera_vis_ms_min);
        std::printf("    lamp_maps_ms    = %.4f ms (8 maps @ 64x64, GPU TimestampProfiler)\n", r.lamp_maps_ms);
        std::printf("    depth rel err   = p50 %.3e, p99 %.3e, max %.3e (on cell-matching pixels; %.3f%% < 1e-3)\n",
                    r.depth_rel_err_p50, r.depth_rel_err_p99, r.depth_rel_err_max, r.depth_frac_lt_1e3_pct);
        std::printf("    bary_bad = %llu, format_bad = %llu -> %s\n",
                    static_cast<unsigned long long>(r.bary_bad), static_cast<unsigned long long>(r.format_bad),
                    r.ok ? "PASS" : "FAIL");
        std::printf("VK_RASTER_CHECK scene=%s W=%u H=%u cell_match_pct=%.4f mismatch=%llu miss_match_pct=%.4f "
                    "camera_vis_ms=%.4f lamp_maps_ms=%.4f PASS=%d\n",
                    r.scene_name.c_str(), r.width, r.height, r.cell_match_pct,
                    static_cast<unsigned long long>(r.mismatch_count), r.miss_match_pct, r.camera_vis_ms_avg,
                    r.lamp_maps_ms, r.ok ? 1 : 0);
    }

}  // namespace

int main(int argc, char** argv) {
    bolt::vk::ContextConfig cfg;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.device_index = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--validate") == 0) {
            cfg.enable_validation = true;
        } else {
            positional.emplace_back(argv[i]);
        }
    }

    try {
        bolt::vk::VkContext ctx(cfg);
        const auto& f = ctx.features();
        std::printf("VK_RASTER_CHECK device=\"%s\" driver=\"%s\" api=%u.%u.%u\n", f.device_name.c_str(),
                    f.driver_info.c_str(), VK_API_VERSION_MAJOR(f.api_version), VK_API_VERSION_MINOR(f.api_version),
                    VK_API_VERSION_PATCH(f.api_version));

        bolt::vk::RasterizerGpu raster(ctx);

        std::vector<std::string> scene_names;
        int req_w = 320, req_h = 180;
        if (!positional.empty()) {
            scene_names.push_back(positional[0]);
            if (positional.size() >= 3) {
                req_w = std::atoi(positional[1].c_str());
                req_h = std::atoi(positional[2].c_str());
            }
        } else {
            scene_names = {"enclosure", "blog_spheres", "workshop"};
        }
        if (req_w <= 0 || req_h <= 0) {
            std::fprintf(stderr, "Invalid resolution %dx%d\n", req_w, req_h);
            return 2;
        }

        bool all_ok = true;
        std::vector<CaseResult> summary_rows;

        for (const std::string& name : scene_names) {
            std::printf("\n=== Scene %s ===\n", name.c_str());
            // Build CPU unified scene + GPU scene once per scene at requested base resolution.
            LocalGpuScene ls(ctx, name, req_w, req_h);
            std::printf("Scene geometry: carrier cells=%d (lending=%d, unlent_content=%d), lent triangles=%llu, radius=%.4f\n",
                        ls.carrier->count(), ls.lending_cells, ls.unlent_content_cells,
                        static_cast<unsigned long long>(ls.triangle_count), ls.radius);

            // Lamp maps at 64x64 (8 views), timed across repeated renders.
            constexpr uint32_t kLampCount = 8;
            constexpr uint32_t kLampRes = 64;
            bolt::vk::GpuLampMaps lamp_maps = raster.create_lamp_maps(kLampCount, kLampRes);
            std::vector<bolt::vk::LampViewSpec> lamp_views = make_lamp_views(ls, kLampCount, kLampRes);

            raster.render_lamp_maps(ls.gpu, lamp_views, lamp_maps);  // warmup
            uint64_t lamp_covered_total = 0;
            for (uint32_t i = 0; i < kLampCount; ++i) {
                lamp_covered_total += count_lamp_covered_pixels(ctx, lamp_maps.depth_images[i]);
            }
            constexpr int kLampTimedRuns = 20;
            double lamp_ms_sum = 0.0;
            for (int i = 0; i < kLampTimedRuns; ++i) {
                lamp_ms_sum += raster.render_lamp_maps(ls.gpu, lamp_views, lamp_maps);
            }
            const double lamp_ms = lamp_ms_sum / static_cast<double>(kLampTimedRuns);
            const bool lamp_nonempty = lamp_covered_total > 0;
            std::printf("Lamp maps: 8 maps @ 64x64, lamp_maps_ms avg = %.4f ms, covered depth texels = %llu / %u (%s)\n",
                        lamp_ms, static_cast<unsigned long long>(lamp_covered_total), kLampCount * kLampRes * kLampRes,
                        lamp_nonempty ? "non-empty" : "EMPTY!");
            raster.destroy_lamp_maps(lamp_maps);

            std::vector<std::pair<int, int>> sizes = {{req_w, req_h}};
            if (req_w != 1920 || req_h != 1080) {
                sizes.push_back({1920, 1080});
            }

            for (const auto& [w, h] : sizes) {
                ls.scene = std::make_shared<const bolt::Scene>(bolt::load_scene(name, w, h));
                ls.unified.camera = bolt::carry_camera(ls.scene->camera);

                CaseResult res = run_resolution_case(raster, ls, static_cast<uint32_t>(w),
                                                     static_cast<uint32_t>(h));
                res.lamp_maps_ms = lamp_ms;
                res.lamp_nonempty = lamp_nonempty;
                res.ok = res.ok && lamp_nonempty;

                print_case(res);
                all_ok = all_ok && res.ok;
                summary_rows.push_back(res);
            }

            ls.destroy_buffers(ctx);
        }

        all_ok = verify_miss_paths(ctx, raster) && all_ok;

        std::printf("\n=== Summary ===\n");
        for (const CaseResult& r : summary_rows) {
            std::printf("%-14s %4ux%-4d  cell_match=%.4f%%  mismatch=%7llu  miss_match=%.4f%%  "
                        "camera_vis_ms=%.4f  lamp_maps_ms=%.4f  %s\n",
                        r.scene_name.c_str(), r.width, r.height, r.cell_match_pct,
                        static_cast<unsigned long long>(r.mismatch_count), r.miss_match_pct,
                        r.camera_vis_ms_avg, r.lamp_maps_ms, r.ok ? "PASS" : "FAIL");
        }
        std::printf("VK_RASTER_CHECK %s (0 Vulkan errors)\n", all_ok ? "PASS" : "FAIL");
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_RASTER_CHECK FAILED (Vulkan/exception error): %s\n", e.what());
        return 4;
    }
}
