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
#include <unordered_map>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/pencil/pencil.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/texture.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/lent_triangles.hpp"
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

    namespace {
        constexpr VkBufferUsageFlags kAsInputUsage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

        void set3f(float* dst, bolt::Vec3 v) {
            dst[0] = static_cast<float>(v.x);
            dst[1] = static_cast<float>(v.y);
            dst[2] = static_cast<float>(v.z);
        }

        bolt::vk::AccelerationStructure create_local_as(const bolt::vk::VkContext& ctx, VkDeviceSize size,
                                                        VkAccelerationStructureTypeKHR type) {
            bolt::vk::AccelerationStructure as;
            as.buffer = ctx.create_buffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            try {
                VkAccelerationStructureCreateInfoKHR aci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                aci.buffer = as.buffer.handle;
                aci.offset = 0;
                aci.size = size;
                aci.type = type;
                bolt::vk::check_vk(ctx.pfn_create_as(ctx.device(), &aci, nullptr, &as.handle), "pfn_create_as",
                                   __FILE__, __LINE__);
            } catch (...) {
                ctx.destroy_buffer(as.buffer);
                throw;
            }
            VkAccelerationStructureDeviceAddressInfoKHR ai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            ai.accelerationStructure = as.handle;
            as.address = ctx.pfn_get_as_device_address(ctx.device(), &ai);
            return as;
        }

        void local_as_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage,
                              VkPipelineStageFlags dst_stage, VkAccessFlags src_access,
                              VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        // Builds a single-BLAS Scene-TLAS over all scene.tri_vertices (3 x vec4 stride 16).
        // instanceCustomIndex = 0 and cell_tri_offset = [0, ...] so rayQuery primitive index == global
        // tri_meta index (matching camera_vis's v_tri_id = gl_VertexIndex / 3).
        void build_flat_scene_tlas(const bolt::vk::VkContext& ctx, bolt::vk::GpuScene& gpu) {
            const uint32_t ntri = gpu.info.triangle_count;
            if (ntri == 0) return;

            VkAccelerationStructureGeometryTrianglesDataKHR td{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            td.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            td.vertexData.deviceAddress = gpu.tri_vertices.address;
            td.vertexStride = 16;
            td.maxVertex = ntri * 3u - 1u;
            td.indexType = VK_INDEX_TYPE_NONE_KHR;

            VkAccelerationStructureGeometryKHR bgeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            bgeom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            bgeom.flags = 0;  // non-opaque BLAS geometry: all intersections reported as candidates
            bgeom.geometry.triangles = td;

            VkAccelerationStructureBuildGeometryInfoKHR bbgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            bbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            bbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            bbgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bbgi.geometryCount = 1;
            bbgi.pGeometries = &bgeom;

            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &as_props;
            vkGetPhysicalDeviceProperties2(ctx.physical_device(), &props2);
            const VkDeviceSize align =
                std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1u);
            auto align_up = [align](VkDeviceSize v) { return ((v + align - 1) / align) * align; };

            uint32_t bprim = ntri;
            VkAccelerationStructureBuildSizesInfoKHR bsize{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bbgi,
                                       &bprim, &bsize);
            gpu.scene_blases.resize(1);
            gpu.scene_blases[0] = create_local_as(ctx, bsize.accelerationStructureSize,
                                                  VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);

            VkAccelerationStructureInstanceKHR inst{};
            inst.transform.matrix[0][0] = 1.0f;
            inst.transform.matrix[1][1] = 1.0f;
            inst.transform.matrix[2][2] = 1.0f;
            inst.instanceCustomIndex = 0;
            inst.mask = 0xFFu;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = gpu.scene_blases[0].address;
            std::vector<VkAccelerationStructureInstanceKHR> insts(1, inst);
            gpu.scene_instances = ctx.create_device_buffer(insts, kAsInputUsage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                           true);

            VkAccelerationStructureGeometryInstancesDataKHR id{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
            id.arrayOfPointers = VK_FALSE;
            id.data.deviceAddress = gpu.scene_instances.address;
            VkAccelerationStructureGeometryKHR tgeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            tgeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            tgeom.geometry.instances = id;

            VkAccelerationStructureBuildGeometryInfoKHR tbgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            tbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            tbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            tbgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            tbgi.geometryCount = 1;
            tbgi.pGeometries = &tgeom;

            uint32_t tprim = 1;
            VkAccelerationStructureBuildSizesInfoKHR tsize{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbgi,
                                       &tprim, &tsize);
            gpu.scene_tlas = create_local_as(ctx, tsize.accelerationStructureSize,
                                             VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);

            const VkDeviceSize bscr_off = 0;
            const VkDeviceSize tscr_off = align_up(bsize.buildScratchSize);
            bolt::vk::GpuBuffer scratch = ctx.create_buffer(align_up(tscr_off + tsize.buildScratchSize),
                                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            try {
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    local_as_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

                    bbgi.dstAccelerationStructure = gpu.scene_blases[0].handle;
                    bbgi.scratchData.deviceAddress = scratch.address + bscr_off;
                    VkAccelerationStructureBuildRangeInfoKHR brange{};
                    brange.primitiveCount = ntri;
                    const VkAccelerationStructureBuildRangeInfoKHR* branges[1] = {&brange};
                    ctx.pfn_cmd_build_as(cmd, 1, &bbgi, branges);

                    local_as_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                     VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                     VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                     VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                         VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

                    tbgi.dstAccelerationStructure = gpu.scene_tlas.handle;
                    tbgi.scratchData.deviceAddress = scratch.address + tscr_off;
                    VkAccelerationStructureBuildRangeInfoKHR trange{};
                    trange.primitiveCount = 1;
                    const VkAccelerationStructureBuildRangeInfoKHR* tranges[1] = {&trange};
                    ctx.pfn_cmd_build_as(cmd, 1, &tbgi, tranges);

                    local_as_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                     VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);
                });
            } catch (...) {
                ctx.destroy_buffer(scratch);
                throw;
            }
            ctx.destroy_buffer(scratch);
        }
    }  // namespace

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
        uint32_t unmatched_tris = 0;

        LocalGpuScene(const bolt::vk::VkContext& ctx, const std::string& name, int width, int height)
            : scene(std::make_shared<const bolt::Scene>(bolt::load_scene(name, width, height))),
              unified(bolt::unified_scene(scene, 4, 2)),
              ctx_(ctx) {
            for (bolt::UnifiedCell& c : unified.cells) {
                cell_ptrs.push_back(&c);
            }
            carrier = std::make_unique<bolt::Carrier>(cell_ptrs);
            try {
                build_upload(ctx);
            } catch (...) {
                destroy_buffers(ctx);
                throw;
            }
        }

        ~LocalGpuScene() { destroy_buffers(ctx_); }

        void destroy_buffers(const bolt::vk::VkContext& ctx) {
            if (destroyed_) return;
            destroyed_ = true;
            ctx.destroy_as(gpu.scene_tlas);
            for (auto& b : gpu.scene_blases) {
                ctx.destroy_as(b);
            }
            gpu.scene_blases.clear();
            ctx.destroy_buffer(gpu.scene_instances);
            ctx.destroy_buffer(gpu.tri_vertices);
            ctx.destroy_buffer(gpu.tri_meta);
            ctx.destroy_buffer(gpu.materials);
            ctx.destroy_buffer(gpu.textures);
            ctx.destroy_buffer(gpu.texels);
            ctx.destroy_buffer(gpu.srgb_lut);
            ctx.destroy_buffer(gpu.area_lights);
            ctx.destroy_buffer(gpu.point_lamps);
            ctx.destroy_buffer(gpu.spot_lamps);
            ctx.destroy_buffer(gpu.directional_lamps);
            ctx.destroy_buffer(gpu.cell_tri_offset);
            ctx.destroy_buffer(gpu.info_buf);
        }

        LocalGpuScene(const LocalGpuScene&) = delete;
        LocalGpuScene& operator=(const LocalGpuScene&) = delete;

    private:
        const bolt::vk::VkContext& ctx_;
        bool destroyed_ = false;

        void build_upload(const bolt::vk::VkContext& ctx) {
            const bolt::Scene& s = *scene;
            const size_t ntri = s.triangles.size();

            bbox_lo = {1e30f, 1e30f, 1e30f};
            bbox_hi = {-1e30f, -1e30f, -1e30f};
            for (const bolt::Triangle& t : s.triangles) {
                for (int k = 0; k < 3; ++k) {
                    const bolt::Vec3& p = t.p[k];
                    bbox_lo.x = std::min(bbox_lo.x, p.x);
                    bbox_lo.y = std::min(bbox_lo.y, p.y);
                    bbox_lo.z = std::min(bbox_lo.z, p.z);
                    bbox_hi.x = std::max(bbox_hi.x, p.x);
                    bbox_hi.y = std::max(bbox_hi.y, p.y);
                    bbox_hi.z = std::max(bbox_hi.z, p.z);
                }
            }
            const bolt::Real diag = bolt::length(bbox_hi - bbox_lo);
            radius = diag > 0.0f ? static_cast<float>(0.5 * diag) : 10.0f;

            // Map each original scene triangle to its owning carrier cell (for m.cell / vis.x parity
            // with CPU pencil maps) via a spatial hash of carrier world-space lent triangles.
            struct LentRef {
                int cell;
                bolt::Vec3 w[3];
                bolt::Vec3 centroid;
            };
            std::vector<LentRef> lrefs;
            auto qkey = [](bolt::Vec3 c) -> uint64_t {
                auto q = [](float v) -> uint64_t {
                    const int64_t iv = static_cast<int64_t>(std::llround(static_cast<double>(v) * 4096.0));
                    return static_cast<uint64_t>(iv + (1ll << 20)) & 0x1FFFFFull;
                };
                return q(static_cast<float>(c.x)) | (q(static_cast<float>(c.y)) << 21u) |
                       (q(static_cast<float>(c.z)) << 42u);
            };
            auto pack_cell = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
                const uint64_t x = static_cast<uint64_t>(ix + (1ll << 20)) & 0x1FFFFFull;
                const uint64_t y = static_cast<uint64_t>(iy + (1ll << 20)) & 0x1FFFFFull;
                const uint64_t z = static_cast<uint64_t>(iz + (1ll << 20)) & 0x1FFFFFull;
                return x | (y << 21u) | (z << 42u);
            };

            std::unordered_map<uint64_t, std::vector<uint32_t>> lent_hash;
            for (int c = 0; c < carrier->count(); ++c) {
                const bolt::UnifiedCell& cell = carrier->cell(c);
                if (!(bolt::lends_triangles(cell) && cell.geometry.has_region())) {
                    if (bolt::holds_unlent_content(cell)) ++unlent_content_cells;
                    continue;
                }
                ++lending_cells;
                const bolt::LentTriangles& lt = cell.abilities.triangles;
                for (std::size_t t = 0; t < lt.size(); ++t) {
                    LentRef r{};
                    r.cell = c;
                    for (int k = 0; k < 3; ++k) r.w[k] = cell.placement.to_world(lt[t].p[k]);
                    r.centroid = (1.0f / 3.0f) * (r.w[0] + r.w[1] + r.w[2]);
                    const uint32_t idx = static_cast<uint32_t>(lrefs.size());
                    lrefs.push_back(r);
                    lent_hash[qkey(r.centroid)].push_back(idx);
                }
            }

            std::vector<int32_t> cell_of_tri(ntri, 0);
            for (size_t ti = 0; ti < ntri; ++ti) {
                const bolt::Triangle& t = s.triangles[ti];
                const bolt::Vec3 wc = (1.0f / 3.0f) * (t.p[0] + t.p[1] + t.p[2]);
                int64_t ix, iy, iz;
                ix = static_cast<int64_t>(std::llround(static_cast<double>(wc.x) * 4096.0));
                iy = static_cast<int64_t>(std::llround(static_cast<double>(wc.y) * 4096.0));
                iz = static_cast<int64_t>(std::llround(static_cast<double>(wc.z) * 4096.0));
                int best_c = -1;
                float best_err = 1e30f;
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            auto it = lent_hash.find(pack_cell(ix + dx, iy + dy, iz + dz));
                            if (it == lent_hash.end()) continue;
                            for (uint32_t li : it->second) {
                                const LentRef& r = lrefs[li];
                                float err = 0.0f;
                                for (int k = 0; k < 3; ++k) {
                                    err = std::max(err, static_cast<float>(bolt::length(r.w[k] - t.p[k])));
                                }
                                if (err < best_err) {
                                    best_err = err;
                                    best_c = r.cell;
                                }
                            }
                        }
                    }
                }
                if (best_c >= 0 && best_err < 1e-3f) {
                    cell_of_tri[ti] = best_c;
                } else {
                    cell_of_tri[ti] = 0;
                    ++unmatched_tris;
                }
            }

            const std::vector<int> tri_planes = bolt::plane_groups(s);
            std::vector<float> verts;
            verts.reserve(ntri * 12u);
            std::vector<bolt::vk::GpuTriangleMeta> metas(ntri);
            for (size_t i = 0; i < ntri; ++i) {
                const bolt::Triangle& t = s.triangles[i];
                bolt::vk::GpuTriangleMeta& m = metas[i];
                m = bolt::vk::GpuTriangleMeta{};
                set3f(m.p0, t.p[0]);
                set3f(m.p1, t.p[1]);
                set3f(m.p2, t.p[2]);
                m.u0 = static_cast<float>(t.uv[0].x);
                m.v0 = static_cast<float>(t.uv[0].y);
                m.u1 = static_cast<float>(t.uv[1].x);
                m.v1 = static_cast<float>(t.uv[1].y);
                m.u2 = static_cast<float>(t.uv[2].x);
                m.v2 = static_cast<float>(t.uv[2].y);

                const bolt::Vec3 cr = bolt::cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
                const float nlen = static_cast<float>(bolt::length(cr));
                const bolt::Vec3 gn = nlen > 0.0f ? (1.0f / nlen) * cr : bolt::Vec3{0.0f, 1.0f, 0.0f};
                set3f(m.geo_n, gn);
                m.area = 0.5f * nlen;

                const bool smooth = t.smooth();
                const bool has_tan = t.has_tangent();
                for (int k = 0; k < 3; ++k) {
                    float* nk = (k == 0 ? m.n0 : k == 1 ? m.n1 : m.n2);
                    if (smooth) set3f(nk, t.normal[static_cast<size_t>(k)]);
                    float* tk = (k == 0 ? m.t0 : k == 1 ? m.t1 : m.t2);
                    if (has_tan) set3f(tk, t.tangent[static_cast<size_t>(k)]);
                }
                m.tw0 = has_tan ? static_cast<float>(t.tangent_w[0]) : 0.0f;
                m.tw1 = has_tan ? static_cast<float>(t.tangent_w[1]) : 0.0f;
                m.tw2 = has_tan ? static_cast<float>(t.tangent_w[2]) : 0.0f;

                m.material = t.material;
                m.cell = cell_of_tri[i];
                m.flags = (t.two_sided ? 1 : 0) | (smooth ? 2 : 0) | (has_tan ? 4 : 0);
                m.light_idx = -1;
                m.mesh = t.mesh;
                m.plane = tri_planes.empty() ? -1 : tri_planes[i];
                m.orig_tri_idx = static_cast<int32_t>(i);
                m.patch_idx = -1;

                for (int k = 0; k < 3; ++k) {
                    verts.push_back(static_cast<float>(t.p[k].x));
                    verts.push_back(static_cast<float>(t.p[k].y));
                    verts.push_back(static_cast<float>(t.p[k].z));
                    verts.push_back(1.0f);
                }
            }

            triangle_count = metas.size();

            std::vector<bolt::vk::GpuMaterial> materials(s.materials.size());
            for (size_t mi = 0; mi < s.materials.size(); ++mi) {
                const bolt::Material& x = s.materials[mi];
                bolt::vk::GpuMaterial d{};
                set3f(d.rho, x.rho);
                d.metallic = static_cast<float>(x.metallic);
                set3f(d.emitted, x.emitted);
                d.roughness = static_cast<float>(x.roughness);
                set3f(d.attenuation, x.attenuation);
                d.ior = static_cast<float>(x.ior);
                d.opacity_cutoff = static_cast<float>(x.opacity.cutoff);
                d.opacity_factor = static_cast<float>(x.opacity.factor);
                d.coat_factor = static_cast<float>(x.coat.factor);
                d.coat_roughness = static_cast<float>(x.coat.roughness);
                d.normal_scale = static_cast<float>(x.normal.scale);
                d.transmission = static_cast<float>(x.transmission);
                d.base_texture = x.base_texture;
                d.normal_texture = x.normal.texture;
                d.opacity_texture = x.opacity.texture;
                d.coat_factor_texture = x.coat.factor_texture;
                d.coat_roughness_texture = x.coat.roughness_texture;
                d.opacity_mode = x.opacity.mode == bolt::AlphaMode::MASK
                                     ? 1
                                     : (x.opacity.mode == bolt::AlphaMode::BLEND ? 2 : 0);
                int flags = 0;
                if (bolt::is_sharp(x)) flags |= (1 << 0);
                if (bolt::is_smooth_dielectric(x)) flags |= (1 << 1);
                if (x.gltf && !bolt::is_smooth_dielectric(x)) flags |= (1 << 2);
                if (x.gltf) flags |= (1 << 3);
                if (x.emitted.x > 0.0f || x.emitted.y > 0.0f || x.emitted.z > 0.0f) flags |= (1 << 4);
                d.flags = flags;
                materials[mi] = d;
            }

            std::vector<bolt::vk::GpuTextureDesc> textures(s.textures.size());
            std::vector<uint32_t> texel_words;
            for (size_t ti = 0; ti < s.textures.size(); ++ti) {
                const bolt::Texture& x = s.textures[ti];
                bolt::vk::GpuTextureDesc& d = textures[ti];
                d.width = x.image.width;
                d.height = x.image.height;
                d.channels = x.image.channels;
                const uint64_t offset = static_cast<uint64_t>(texel_words.size());
                d.texel_offset_lo = static_cast<uint32_t>(offset & 0xFFFFFFFFull);
                d.texel_offset_hi = static_cast<uint32_t>(offset >> 32u);
                d.wrap_u = x.wrap_u == bolt::Wrap::CLAMP ? 1 : (x.wrap_u == bolt::Wrap::MIRROR ? 2 : 0);
                d.wrap_v = x.wrap_v == bolt::Wrap::CLAMP ? 1 : (x.wrap_v == bolt::Wrap::MIRROR ? 2 : 0);
                d.nearest = x.nearest ? 1 : 0;
                const size_t count = static_cast<size_t>(std::max(0, d.width)) *
                                     static_cast<size_t>(std::max(0, d.height));
                const size_t ch = static_cast<size_t>(std::max(1, d.channels));
                for (size_t p = 0; p < count; ++p) {
                    const uint8_t* b = &x.image.bytes[p * ch];
                    const unsigned r = b[0];
                    const unsigned g = ch >= 3 ? b[1] : b[0];
                    const unsigned bl = ch >= 3 ? b[2] : b[0];
                    unsigned a = 255u;
                    if (ch == 2) a = b[1];
                    else if (ch >= 4) a = b[3];
                    texel_words.push_back(static_cast<uint32_t>(r | (g << 8u) | (bl << 16u) | (a << 24u)));
                }
            }

            std::vector<float> srgb_lut(256);
            for (int k = 0; k < 256; ++k) srgb_lut[static_cast<size_t>(k)] = static_cast<float>(bolt::srgb_to_linear(k));

            std::vector<bolt::vk::GpuAreaLight> area_lights;
            float light_area_sum = 0.0f;
            for (size_t orig = 0; orig < ntri; ++orig) {
                const bolt::Triangle& t = s.triangles[orig];
                const bolt::Material& m = s.materials[static_cast<size_t>(t.material)];
                const bolt::Colour e = m.emitted;
                if ((e.x > 0.0f || e.y > 0.0f || e.z > 0.0f) && !bolt::is_sharp(m)) {
                    const float a = metas[orig].area;
                    light_area_sum += a;
                    bolt::vk::GpuAreaLight al{};
                    al.tri_idx = static_cast<int32_t>(orig);
                    al.cell = metas[orig].cell;
                    al.material = t.material;
                    al.area = a;
                    al.cdf = light_area_sum;
                    al.power = a * static_cast<float>(e.x + e.y + e.z);
                    metas[orig].light_idx = static_cast<int32_t>(area_lights.size());
                    area_lights.push_back(al);
                }
            }

            std::vector<bolt::vk::GpuSpotLamp> spot_lamps(s.spots.size());
            for (size_t i = 0; i < s.spots.size(); ++i) {
                const bolt::SpotLamp& sp = s.spots[i];
                set3f(spot_lamps[i].position, sp.position);
                spot_lamps[i].cos_inner = static_cast<float>(std::cos(static_cast<double>(sp.inner_angle)));
                set3f(spot_lamps[i].axis, sp.axis);
                spot_lamps[i].cos_outer = static_cast<float>(std::cos(static_cast<double>(sp.outer_angle)));
                set3f(spot_lamps[i].intensity, sp.intensity);
            }
            std::vector<bolt::vk::GpuPointLamp> point_lamps(s.points.size());
            for (size_t i = 0; i < s.points.size(); ++i) {
                set3f(point_lamps[i].position, s.points[i].position);
                set3f(point_lamps[i].intensity, s.points[i].intensity);
            }
            std::vector<bolt::vk::GpuDirectionalLamp> dir_lamps(s.directionals.size());
            for (size_t i = 0; i < s.directionals.size(); ++i) {
                set3f(dir_lamps[i].direction, s.directionals[i].direction);
                dir_lamps[i].half_angle = static_cast<float>(s.directionals[i].half_angle);
                set3f(dir_lamps[i].irradiance, s.directionals[i].irradiance);
            }

            constexpr VkBufferUsageFlags SSBO =
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            gpu.tri_vertices = ctx.create_device_buffer(
                verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | kAsInputUsage | SSBO, true);
            gpu.tri_meta = ctx.create_device_buffer(metas, SSBO);
            gpu.materials = ctx.create_device_buffer(materials, SSBO);
            gpu.textures = ctx.create_device_buffer(textures, SSBO);
            gpu.texels = ctx.create_device_buffer(texel_words, SSBO);
            gpu.srgb_lut = ctx.create_device_buffer(srgb_lut, SSBO);
            gpu.area_lights = ctx.create_device_buffer(area_lights, SSBO);
            gpu.point_lamps = ctx.create_device_buffer(point_lamps, SSBO);
            gpu.spot_lamps = ctx.create_device_buffer(spot_lamps, SSBO);
            gpu.directional_lamps = ctx.create_device_buffer(dir_lamps, SSBO);

            const uint32_t cell_count = static_cast<uint32_t>(std::max(1, carrier->count()));
            std::vector<int32_t> cell_off(cell_count + 1u, 0);  // instanceCustomIndex = 0 -> gtri = prim
            gpu.host_cell_tri_offset = cell_off;
            gpu.cell_tri_offset = ctx.create_device_buffer(cell_off, SSBO);
            gpu.host_tri_meta = metas;

            gpu.info = bolt::vk::GpuSceneInfo{};
            set3f(gpu.info.environment, s.environment);
            gpu.info.total_light_area = light_area_sum;
            gpu.info.triangle_count = static_cast<uint32_t>(ntri);
            gpu.info.material_count = static_cast<uint32_t>(materials.size());
            gpu.info.texture_count = static_cast<uint32_t>(textures.size());
            gpu.info.area_light_count = static_cast<uint32_t>(area_lights.size());
            gpu.info.point_lamp_count = static_cast<uint32_t>(point_lamps.size());
            gpu.info.spot_lamp_count = static_cast<uint32_t>(spot_lamps.size());
            gpu.info.directional_lamp_count = static_cast<uint32_t>(dir_lamps.size());
            gpu.info.cell_count = cell_count;
            gpu.info.scene_radius = radius;
            gpu.info.scene_aabb_min[0] = static_cast<float>(bbox_lo.x);
            gpu.info.scene_aabb_min[1] = static_cast<float>(bbox_lo.y);
            gpu.info.scene_aabb_min[2] = static_cast<float>(bbox_lo.z);
            gpu.info.scene_aabb_max[0] = static_cast<float>(bbox_hi.x);
            gpu.info.scene_aabb_max[1] = static_cast<float>(bbox_hi.y);
            gpu.info.scene_aabb_max[2] = static_cast<float>(bbox_hi.z);
            gpu.info_buf = ctx.create_device_buffer(std::vector<bolt::vk::GpuSceneInfo>{gpu.info},
                                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | SSBO);

            build_flat_scene_tlas(ctx, gpu);
        }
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

    struct CellLightPushC {
        uint32_t mode = 0;
        uint32_t cell_count = 0;
        uint32_t area_light_count = 0;
        uint32_t spot_count = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t flags = 0;
        uint32_t pad0 = 0;
        float plane_eps = 0.0f;
        float depth_bias = 0.0f;
        float scene_radius = 1.0f;
        uint32_t pad1 = 0;
        float cam_eye[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    };
    static_assert(sizeof(CellLightPushC) == 64, "CellLightPushC must be 64 bytes");

    std::vector<VkDescriptorSetLayoutBinding> make_cl_bindings() {
        std::vector<VkDescriptorSetLayoutBinding> b;
        auto add = [&](uint32_t binding, VkDescriptorType type) {
            VkDescriptorSetLayoutBinding x{};
            x.binding = binding;
            x.descriptorType = type;
            x.descriptorCount = 1;
            x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            b.push_back(x);
        };
        add(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
        for (int i = 1; i <= 7; ++i) add(static_cast<uint32_t>(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        add(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        add(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        for (int i = 10; i <= 13; ++i) add(static_cast<uint32_t>(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        add(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        add(15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        return b;
    }

    struct PipeGuard {
        const bolt::vk::VkContext& ctx;
        bolt::vk::ComputePipeline pipe{};
        explicit PipeGuard(const bolt::vk::VkContext& c) : ctx(c) {}
        ~PipeGuard() { ctx.destroy_compute_pipeline(pipe); }
        PipeGuard(const PipeGuard&) = delete;
        PipeGuard& operator=(const PipeGuard&) = delete;
    };

    struct BufGuard {
        const bolt::vk::VkContext& ctx;
        bolt::vk::GpuBuffer b{};
        BufGuard(const bolt::vk::VkContext& c, VkDeviceSize size, VkBufferUsageFlags usage,
                 VkMemoryPropertyFlags props) : ctx(c), b(c.create_buffer(size, usage, props)) {}
        ~BufGuard() { ctx.destroy_buffer(b); }
        BufGuard(const BufGuard&) = delete;
        BufGuard& operator=(const BufGuard&) = delete;
    };

    struct VisGuard {
        bolt::vk::RasterizerGpu& r;
        bolt::vk::GpuVisibilityBuffer vb{};
        VisGuard(bolt::vk::RasterizerGpu& rr, uint32_t w, uint32_t h) : r(rr), vb(rr.create_visibility_buffer(w, h)) {}
        ~VisGuard() { r.destroy_visibility_buffer(vb); }
        VisGuard(const VisGuard&) = delete;
        VisGuard& operator=(const VisGuard&) = delete;
    };

    struct SpotMapsGuard {
        bolt::vk::RasterizerGpu& r;
        bolt::vk::GpuSpotShadowMaps m{};
        ~SpotMapsGuard() { r.destroy_spot_shadow_maps(m); }
        SpotMapsGuard(const SpotMapsGuard&) = delete;
        SpotMapsGuard& operator=(const SpotMapsGuard&) = delete;
        explicit SpotMapsGuard(bolt::vk::RasterizerGpu& rr) : r(rr) {}
    };

    struct MaskGuard {
        bolt::vk::RasterizerGpu& r;
        bolt::vk::GpuCellLightMask m{};
        explicit MaskGuard(bolt::vk::RasterizerGpu& rr) : r(rr) {}
        ~MaskGuard() { r.destroy_cell_light_mask(m); }
        MaskGuard(const MaskGuard&) = delete;
        MaskGuard& operator=(const MaskGuard&) = delete;
    };

    struct DummyDepthArray {
        const bolt::vk::VkContext& ctx;
        bolt::vk::GpuImage img{};
        VkSampler sampler = VK_NULL_HANDLE;
        explicit DummyDepthArray(const bolt::vk::VkContext& c) : ctx(c) {
            img = c.create_image_2d(1, 1, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT,
                                    VK_IMAGE_ASPECT_DEPTH_BIT, 1);
            try {
                vkDestroyImageView(c.device(), img.view, nullptr);
                img.view = VK_NULL_HANDLE;
                VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                iv.image = img.handle;
                iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                iv.format = VK_FORMAT_D32_SFLOAT;
                iv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                BOLT_VK_CHECK(vkCreateImageView(c.device(), &iv, nullptr, &img.view));
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                sci.magFilter = VK_FILTER_NEAREST;
                sci.minFilter = VK_FILTER_NEAREST;
                sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.maxLod = 0.0f;
                BOLT_VK_CHECK(vkCreateSampler(c.device(), &sci, nullptr, &sampler));
                c.immediate_submit([&](VkCommandBuffer cmd) {
                    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                    b.srcAccessMask = 0;
                    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = img.handle;
                    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &b);
                });
            } catch (...) {
                if (sampler != VK_NULL_HANDLE) vkDestroySampler(c.device(), sampler, nullptr);
                sampler = VK_NULL_HANDLE;
                c.destroy_image(img);
                throw;
            }
        }
        ~DummyDepthArray() {
            if (sampler != VK_NULL_HANDLE) vkDestroySampler(ctx.device(), sampler, nullptr);
            ctx.destroy_image(img);
        }
        DummyDepthArray(const DummyDepthArray&) = delete;
        DummyDepthArray& operator=(const DummyDepthArray&) = delete;
    };

    struct ClDescInputs {
        VkAccelerationStructureKHR as = VK_NULL_HANDLE;
        VkBuffer bufs[16] = {};
        VkImageView sh_all = VK_NULL_HANDLE, sh_opaque = VK_NULL_HANDLE, vis_img = VK_NULL_HANDLE;
        VkSampler sh_sampler = VK_NULL_HANDLE;
    };

    void update_cl_descs(const bolt::vk::VkContext& ctx, const bolt::vk::ComputePipeline& pipe,
                         const ClDescInputs& in) {
        VkDescriptorBufferInfo binfo[16]{};
        for (int i = 0; i < 16; ++i) {
            binfo[i].buffer = in.bufs[i];
            binfo[i].offset = 0;
            binfo[i].range = VK_WHOLE_SIZE;
        }
        VkDescriptorImageInfo im8{in.sh_sampler, in.sh_all, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo im9{in.sh_sampler, in.sh_opaque, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo imv{VK_NULL_HANDLE, in.vis_img, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSetAccelerationStructureKHR asw{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asw.accelerationStructureCount = 1;
        asw.pAccelerationStructures = &in.as;

        VkWriteDescriptorSet w[16]{};
        for (int i = 0; i < 16; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = pipe.desc_set;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
        }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        w[0].pNext = &asw;
        for (int i : {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15}) {
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &binfo[i];
        }
        w[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[8].pImageInfo = &im8;
        w[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[9].pImageInfo = &im9;
        w[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[14].pImageInfo = &imv;
        vkUpdateDescriptorSets(ctx.device(), 16, w, 0, nullptr);
    }

    double dispatch_cl(const bolt::vk::VkContext& ctx, const bolt::vk::ComputePipeline& pipe,
                       const CellLightPushC& pc, VkBuffer out_buf, uint32_t work_items) {
        auto prof = ctx.create_profiler(2);
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            prof.reset(cmd);
            const uint32_t s = prof.begin(cmd, "cell_light_mask_pass");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<uint32_t>(sizeof(CellLightPushC)), &pc);
            vkCmdDispatch(cmd, (work_items + 63u) / 64u, 1u, 1u);

            VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.buffer = out_buf;
            bb.offset = 0;
            bb.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                                 &bb, 0, nullptr);
            prof.end(cmd, s);
        });
        const auto scopes = prof.resolve();
        return scopes.empty() ? 0.0 : scopes[0].milliseconds;
    }

    bolt::vk::GpuCamera pencil_gpu_camera(LocalGpuScene& ls, uint32_t width, uint32_t height,
                                          bolt::Pencil* out_pencil = nullptr) {
        ls.unified.camera.width = static_cast<int>(width);
        ls.unified.camera.height = static_cast<int>(height);
        const bolt::Pencil pencil = bolt::camera_pencil(ls.unified.camera);
        const bolt::Vec3 forward = pencil.views[0].forward;
        const bolt::Vec3 right = bolt::normalize(pencil.views[0].ax);
        const bolt::Vec3 up = -bolt::normalize(pencil.views[0].ay);
        bolt::Camera cam{};
        cam.eye = pencil.views[0].origin;
        cam.forward = forward;
        cam.right = right;
        cam.up = up;
        cam.tan_half_x = static_cast<bolt::Real>(bolt::length(pencil.views[0].ax));
        cam.tan_half_y = static_cast<bolt::Real>(bolt::length(pencil.views[0].ay));
        cam.width = static_cast<int>(width);
        cam.height = static_cast<int>(height);
        bolt::vk::GpuCamera g = bolt::vk::make_gpu_camera(cam, ls.radius);
        g.z_near = std::max(0.01f * ls.radius, 1.0e-3f);
        g.z_far = std::max(20.0f * ls.radius, 10.0f);
        if (out_pencil != nullptr) *out_pencil = pencil;
        return g;
    }

    bool cpu_sees_light(uint64_t m, uint32_t i) {
        return i < 64u && ((m >> i) & 1ull) != 0ull;
    }

    struct SpotClassStats {
        uint64_t total = 0, lit = 0, occ = 0, unc = 0, false_lit = 0, false_lit_zero = 0, false_occ = 0;
        void add(int32_t cls, float t_exact) {
            ++total;
            if (cls == 1) {
                ++lit;
                if (t_exact < 0.9999f) ++false_lit;
                if (t_exact <= 0.0f) ++false_lit_zero;
            } else if (cls == 0) {
                ++occ;
                if (t_exact > 0.0f) ++false_occ;
            } else {
                ++unc;
            }
        }
        double skip_pct() const { return total ? 100.0 * double(lit + occ) / double(total) : 0.0; }
        double lit_pct() const { return total ? 100.0 * double(lit) / double(total) : 0.0; }
        double occ_pct() const { return total ? 100.0 * double(occ) / double(total) : 0.0; }
        double unc_pct() const { return total ? 100.0 * double(unc) / double(total) : 0.0; }
        double err_pct() const {
            return total ? 100.0 * double(false_lit + false_occ) / double(total) : 0.0;
        }
    };

    void debug_false_pixel(const LocalGpuScene& ls, const std::vector<uint32_t>& vis_rgba, size_t pix_idx,
                           const bolt::vk::GpuSpotShadowDesc& desc, int32_t cls, float t_exact) {
        const size_t nt = ls.gpu.host_tri_meta.size();
        if (pix_idx * 4 + 1 >= vis_rgba.size()) return;
        const uint32_t tri_id = vis_rgba[4 * pix_idx + 1];
        if (tri_id >= nt) return;
        const float bu = bits_to_float(vis_rgba[4 * pix_idx + 2]);
        const float bv = bits_to_float(vis_rgba[4 * pix_idx + 3]);
        const auto& tm = ls.gpu.host_tri_meta[tri_id];
        bolt::Vec3 p0{tm.p0[0], tm.p0[1], tm.p0[2]}, p1{tm.p1[0], tm.p1[1], tm.p1[2]}, p2{tm.p2[0], tm.p2[1], tm.p2[2]};
        bolt::Vec3 pos = (1.0f - bu - bv) * p0 + bu * p1 + bv * p2;
        bolt::Vec3 gn{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
        bolt::Vec3 eye{desc.pos_znear[0], desc.pos_znear[1], desc.pos_znear[2]};
        bolt::Vec3 facing = gn;
        bolt::Vec3 to_l = eye - pos;
        const float max_t = bolt::length(to_l);
        bolt::Vec3 ldir = (1.0f / max_t) * to_l;
        if (bolt::dot(ldir, gn) < 0.0f) facing = -1.0f * gn;
        const float n_eps = std::max(1e-5f, 1e-4f * ls.radius);
        bolt::Vec3 orig = pos + n_eps * facing;
        // Find closest segment intersection (not origin_tri, matching rayQuery skip of coplanar planes roughly).
        double best_t = 2.0;
        int best_g = -1;
        for (size_t g = 0; g < nt; ++g) {
            if (g == tri_id) continue;
            const auto& m2 = ls.gpu.host_tri_meta[g];
            bolt::Vec3 A{m2.p0[0], m2.p0[1], m2.p0[2]}, B{m2.p1[0], m2.p1[1], m2.p1[2]}, C{m2.p2[0], m2.p2[1], m2.p2[2]};
            bolt::Vec3 d = (max_t - n_eps) * ldir, e1 = B - A, e2 = C - A;
            bolt::Vec3 h = bolt::cross(d, e2);
            double a = bolt::dot(e1, h);
            if (std::abs(a) < 1e-12) continue;
            double f = 1.0 / a;
            bolt::Vec3 s = orig - A;
            double u = f * bolt::dot(s, h);
            if (u < 0.0 || u > 1.0) continue;
            bolt::Vec3 q = bolt::cross(s, e1);
            double v = f * bolt::dot(d, q);
            if (v < 0.0 || u + v > 1.0) continue;
            double hit_t = f * bolt::dot(e2, q);
            if (hit_t <= 1e-4 || hit_t >= max_t - 1e-4 || hit_t >= best_t) continue;
            best_t = hit_t;
            best_g = static_cast<int>(g);
        }
        bolt::Vec3 axis{desc.axis_zfar[0], desc.axis_zfar[1], desc.axis_zfar[2]};
        const double z_surf = bolt::dot(pos - eye, axis);
        std::printf("      [debug cls=%d t_exact=%.4f] pixel_idx=%zu tri=%d pos=(%.4f,%.4f,%.4f) facing=(%.3f,%.3f,%.3f) "
                    "z_surf=%.5f ray_hit_t=%.5f hit_tri=%d hit_z=%.5f dz(z_surf-z_hit)=%.5f\n",
                    cls, t_exact, pix_idx, tri_id, pos.x, pos.y, pos.z, facing.x, facing.y, facing.z, z_surf, best_t,
                    best_g, best_g >= 0 ? bolt::dot((orig + static_cast<float>(best_t) * ldir) - eye, axis) : -1.0,
                    best_g >= 0 ? z_surf - bolt::dot((orig + static_cast<float>(best_t) * ldir) - eye, axis) : -1.0);
    }

    bool verify_spot_shadows_at(const bolt::vk::VkContext& ctx, const LocalGpuScene& ls,
                                const bolt::vk::GpuVisibilityBuffer& vb,
                                const std::vector<uint32_t>& vis_rgba,
                                const bolt::vk::GpuCamera& gpu_cam, const bolt::vk::GpuSpotShadowMaps& maps,
                                float depth_bias, double render_avg_ms, double render_min_ms,
                                double* crosscheck_ms_out, bool is_gate_scene, bool verbose) {
        const uint32_t width = vb.width, height = vb.height;
        const size_t npix = static_cast<size_t>(width) * height;
        const uint32_t scount = std::max<uint32_t>(maps.spot_count, 1u);

        PipeGuard pg(ctx);
        pg.pipe = ctx.create_compute_pipeline(bolt::vk::VkContext::shader_path("cell_light_mask.comp.spv"), make_cl_bindings(),
                                              static_cast<uint32_t>(sizeof(CellLightPushC)));
        DummyDepthArray dummy(ctx);
        BufGuard out_b(ctx, static_cast<VkDeviceSize>(npix * scount * 4u * sizeof(uint32_t)),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        ClDescInputs in{};
        in.as = ls.gpu.scene_tlas.handle;
        in.bufs[1] = ls.gpu.tri_meta.handle;
        in.bufs[2] = ls.gpu.area_lights.handle;
        in.bufs[3] = ls.gpu.materials.handle;
        in.bufs[4] = ls.gpu.textures.handle;
        in.bufs[5] = ls.gpu.texels.handle;
        in.bufs[6] = ls.gpu.cell_tri_offset.handle;
        in.bufs[7] = ls.gpu.spot_lamps.handle;
        in.sh_all = maps.depth_all.view;
        in.sh_opaque = maps.depth_opaque.view;
        in.sh_sampler = maps.sampler != VK_NULL_HANDLE ? maps.sampler : dummy.sampler;
        in.bufs[10] = maps.desc_buffer.handle;  // unused in mode 1, valid buffer
        in.bufs[11] = maps.desc_buffer.handle;
        in.bufs[12] = maps.desc_buffer.handle;
        in.bufs[13] = maps.desc_buffer.handle;
        in.vis_img = vb.vis_image.view;
        in.bufs[15] = out_b.b.handle;
        update_cl_descs(ctx, pg.pipe, in);

        CellLightPushC pc{};
        pc.mode = 1;
        pc.width = width;
        pc.height = height;
        pc.spot_count = maps.spot_count;
        pc.depth_bias = depth_bias;
        pc.scene_radius = ls.radius;
        for (int k = 0; k < 3; ++k) pc.cam_eye[k] = gpu_cam.eye[k];

        dispatch_cl(ctx, pg.pipe, pc, out_b.b.handle, static_cast<uint32_t>(npix));  // warmup
        const double cc_ms = dispatch_cl(ctx, pg.pipe, pc, out_b.b.handle, static_cast<uint32_t>(npix));
        if (crosscheck_ms_out != nullptr) *crosscheck_ms_out = cc_ms;

        std::vector<uint32_t> data(npix * scount * 4u);
        std::memcpy(data.data(), out_b.b.mapped, data.size() * sizeof(uint32_t));

        // view_proj CPU matrix sanity check against bolt_project_pinhole formula on first desc.
        double vp_max_err = 0.0;
        if (!maps.host_descs.empty()) {
            const bolt::vk::GpuSpotShadowDesc& d0 = maps.host_descs[0];
            const bolt::Vec3 eye{d0.pos_znear[0], d0.pos_znear[1], d0.pos_znear[2]};
            const bolt::Vec3 axis{d0.axis_zfar[0], d0.axis_zfar[1], d0.axis_zfar[2]};
            bolt::Vec3 ref_up = std::abs(axis.y) > 0.9 ? bolt::Vec3{0, 0, 1} : bolt::Vec3{0, 1, 0};
            bolt::Vec3 right = bolt::normalize(bolt::cross(axis, ref_up));
            bolt::Vec3 up = bolt::cross(right, axis);
            for (int k = 0; k < 32; ++k) {
                bolt::Vec3 p = eye + (1.0f + 0.03f * k) * axis + (0.01f * (k % 5 - 2)) * right +
                               (0.01f * ((k / 5) % 5 - 2)) * up;
                const bolt::Vec3 rel = p - eye;
                const double zc = bolt::dot(rel, axis);
                const double cx = bolt::dot(rel, right) / (d0.params[0] * zc);
                const double cy = -bolt::dot(rel, up) / (d0.params[1] * zc);
                const double cz = d0.axis_zfar[3] * (zc - d0.pos_znear[3]) /
                                  ((d0.axis_zfar[3] - d0.pos_znear[3]) * zc);
                // Matrix multiply column-major m[col*4 + row].
                const float* m = d0.view_proj;
                const double mx = double(m[0]) * p.x + double(m[4]) * p.y + double(m[8]) * p.z + double(m[12]);
                const double my = double(m[1]) * p.x + double(m[5]) * p.y + double(m[9]) * p.z + double(m[13]);
                const double mz = double(m[2]) * p.x + double(m[6]) * p.y + double(m[10]) * p.z + double(m[14]);
                const double mw = double(m[3]) * p.x + double(m[7]) * p.y + double(m[11]) * p.z + double(m[15]);
                vp_max_err = std::max(vp_max_err, std::abs(mx / mw - cx));
                vp_max_err = std::max(vp_max_err, std::abs(my / mw - cy));
                vp_max_err = std::max(vp_max_err, std::abs(mz / mw - cz));
            }
        }

        uint64_t total_hits = 0, false_occ_total = 0, false_lit_total = 0;
        std::vector<SpotClassStats> all_stats(maps.spot_count), act_stats(maps.spot_count);
        for (size_t p = 0; p < npix; ++p) {
            for (uint32_t s = 0; s < maps.spot_count; ++s) {
                const size_t ob = 4u * (p * scount + s);
                const int32_t cls = static_cast<int32_t>(data[ob]);
                const bool active = data[ob + 1u] != 0u;
                const float t_exact = bits_to_float(data[ob + 2u]);
                const bool hit = data[ob + 3u] != INVALID_ID;
                if (!hit) continue;
                ++total_hits;
                all_stats[s].add(cls, t_exact);
                if (active) {
                    act_stats[s].add(cls, t_exact);
                    const bool is_fl = (cls == 1 && t_exact < 0.9999f);
                    const bool is_fo = (cls == 0 && t_exact > 0.0f);
                    if ((is_fl || is_fo) && (act_stats[s].false_lit + act_stats[s].false_occ) <= 5) {
                        if (s < maps.host_descs.size()) {
                            debug_false_pixel(ls, vis_rgba, p, maps.host_descs[s], cls, t_exact);
                        }
                    }
                }
            }
        }
        for (uint32_t s = 0; s < maps.spot_count; ++s) {
            false_lit_total += act_stats[s].false_lit;
            false_occ_total += act_stats[s].false_occ;
        }

        double weighted_skip = 0.0, wsum = 0.0;
        for (uint32_t s = 0; s < maps.spot_count; ++s) {
            weighted_skip += act_stats[s].total * act_stats[s].skip_pct();
            wsum += act_stats[s].total;
        }
        const double mean_skip_pct = wsum > 0.0 ? weighted_skip / wsum : 100.0;
        const double mean_err_pct =
            wsum > 0.0 ? 100.0 * double(false_lit_total + false_occ_total) / wsum : 0.0;

        if (!verbose) {
            double lit_w = 0.0, occ_w = 0.0, unc_w = 0.0;
            for (uint32_t s = 0; s < maps.spot_count; ++s) {
                lit_w += act_stats[s].total * act_stats[s].lit_pct();
                occ_w += act_stats[s].total * act_stats[s].occ_pct();
                unc_w += act_stats[s].total * act_stats[s].unc_pct();
            }
            std::printf("    [sweep depth_bias=%.5f] active_skip=%.4f%% (LIT=%.3f%%, OCC=%.3f%%, UNC=%.3f%%), "
                        "false_lit=%llu, false_occluded=%llu, err=%.5f%%\n",
                        depth_bias, mean_skip_pct, wsum > 0 ? lit_w / wsum : 0.0,
                        wsum > 0 ? occ_w / wsum : 0.0, wsum > 0 ? unc_w / wsum : 0.0,
                        static_cast<unsigned long long>(false_lit_total),
                        static_cast<unsigned long long>(false_occ_total), mean_err_pct);
            return true;
        }

        std::printf("  [Spot shadow maps %s %ux%u | maps %ux%u x %u layers, classic VkRenderPass D32_SFLOAT]\n",
                    ls.scene->name.c_str(), width, height, maps.resolution, maps.resolution, maps.spot_count);
        std::printf("    render ms: repeated avg=%.4f min=%.4f, camera hits=%llu (Pass A all + Pass B opaque-only, "
                    "opaque indices=%u, has_non_opaque=%d); view_proj CPU max err=%.3e\n",
                    render_avg_ms, render_min_ms, static_cast<unsigned long long>(total_hits),
                    maps.opaque_index_count, maps.has_non_opaque ? 1 : 0, vp_max_err);
        std::printf("    crosscheck rayQuery compute ms = %.4f, depth_bias = %.5f\n", cc_ms, depth_bias);
        for (uint32_t s = 0; s < maps.spot_count; ++s) {
            const SpotClassStats& a = act_stats[s];
            const SpotClassStats& al = all_stats[s];
            std::printf("    spot %u ACTIVE cone rays (NEE would trace rayQuery): N=%llu\n", s,
                        static_cast<unsigned long long>(a.total));
            std::printf("      LIT (skip, T=1)      = %llu (%.3f%%), OCCLUDED (skip, T=0) = %llu (%.3f%%), "
                        "UNCERTAIN = %llu (%.3f%%)\n",
                        static_cast<unsigned long long>(a.lit), a.lit_pct(),
                        static_cast<unsigned long long>(a.occ), a.occ_pct(),
                        static_cast<unsigned long long>(a.unc), a.unc_pct());
            std::printf("      SKIPPED = %.4f%% of active spot rays; false_lit = %llu (%.5f%%, t==0: %llu), "
                        "false_occluded = %llu (%.5f%%), total error = %.5f%%\n",
                        a.skip_pct(), static_cast<unsigned long long>(a.false_lit),
                        a.total ? 100.0 * a.false_lit / a.total : 0.0,
                        static_cast<unsigned long long>(a.false_lit_zero),
                        static_cast<unsigned long long>(a.false_occ),
                        a.total ? 100.0 * a.false_occ / a.total : 0.0, a.err_pct());
            std::printf("      All hit pixels: LIT=%.3f%%, OCCLUDED=%.3f%%, UNCERTAIN=%.3f%%, skip=%.4f%%\n",
                        al.lit_pct(), al.occ_pct(), al.unc_pct(), al.skip_pct());
            std::printf("VK_SPOT_SHADOW_CHECK scene=%s W=%u H=%u spot=%u active_rays=%llu active_skip_pct=%.4f "
                        "lit_pct=%.4f occ_pct=%.4f unc_pct=%.4f false_lit=%llu false_occ=%llu err_pct=%.5f "
                        "skip_all_pct=%.4f ms=%.4f depth_bias=%.5f\n",
                        ls.scene->name.c_str(), width, height, s,
                        static_cast<unsigned long long>(a.total), a.skip_pct(), a.lit_pct(), a.occ_pct(),
                        a.unc_pct(), static_cast<unsigned long long>(a.false_lit),
                        static_cast<unsigned long long>(a.false_occ), a.err_pct(), al.skip_pct(), render_avg_ms,
                        depth_bias);
        }

        const bool pass = !is_gate_scene ||
                          ((mean_skip_pct > 75.0 || wsum == 0.0) && (mean_err_pct <= 0.05 || wsum == 0.0) &&
                           vp_max_err < 1e-4);
        std::printf("VK_SPOT_SHADOW_GATE scene=%s W=%u H=%u mean_active_skip_pct=%.4f mean_active_err_pct=%.5f "
                    "false_lit_total=%llu false_occ_total=%llu PASS=%d\n",
                    ls.scene->name.c_str(), width, height, mean_skip_pct, mean_err_pct,
                    static_cast<unsigned long long>(false_lit_total),
                    static_cast<unsigned long long>(false_occ_total), pass ? 1 : 0);
        return pass;
    }

    bool verify_cell_light_masks(const bolt::vk::VkContext& ctx, bolt::vk::RasterizerGpu& raster, LocalGpuScene& ls,
                                 const bolt::vk::GpuVisibilityBuffer& vb, const bolt::vk::GpuCamera& gpu_cam,
                                 const std::vector<uint32_t>& vis_rgba) {
        const uint32_t cell_count = ls.gpu.info.cell_count;
        const uint32_t n_area = ls.gpu.info.area_light_count;
        if (cell_count == 0 || n_area == 0 || n_area > 64u) {
            std::printf("  Cell light masks: skipped (cell_count=%u, n_area=%u outside 1..64)\n", cell_count, n_area);
            return true;
        }

        // Build per-cell convex-region AABBs from carrier cell geometry face polygons.
        std::vector<bolt::vk::GpuCellBounds> cbounds(cell_count);
        for (uint32_t c = 0; c < cell_count; ++c) {
            cbounds[c] = bolt::vk::GpuCellBounds{};
            if (static_cast<int>(c) >= ls.carrier->count()) continue;
            const bolt::UnifiedCell& uc = ls.carrier->cell(static_cast<int>(c));
            if (!uc.geometry.has_region()) continue;
            bolt::Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
            auto add_pt = [&](bolt::Vec3 lp) {
                const bolt::Vec3 w = uc.placement.to_world(lp);
                lo.x = std::min(lo.x, w.x); lo.y = std::min(lo.y, w.y); lo.z = std::min(lo.z, w.z);
                hi.x = std::max(hi.x, w.x); hi.y = std::max(hi.y, w.y); hi.z = std::max(hi.z, w.z);
            };
            for (const bolt::FaceGeometry& fg : uc.geometry.faces) {
                add_pt(fg.point({0.0f, 0.0f}));
                add_pt(fg.point({1.0f, 0.0f}));
                add_pt(fg.point({1.0f, 1.0f}));
                add_pt(fg.point({0.0f, 1.0f}));
                for (const bolt::Vec2 st : fg.polygon) add_pt(fg.point(st));
            }
            cbounds[c].aabb_min[0] = static_cast<float>(lo.x);
            cbounds[c].aabb_min[1] = static_cast<float>(lo.y);
            cbounds[c].aabb_min[2] = static_cast<float>(lo.z);
            cbounds[c].aabb_min[3] = 1.0f;
            cbounds[c].aabb_max[0] = static_cast<float>(hi.x);
            cbounds[c].aabb_max[1] = static_cast<float>(hi.y);
            cbounds[c].aabb_max[2] = static_cast<float>(hi.z);
        }

        MaskGuard mg(raster);
        mg.m = raster.build_cell_light_masks(ls.gpu, cbounds, 64u, 0.0f);

        // Independent CPU reference (double precision) of the exact analytical rules.
        const size_t ntri = ls.gpu.host_tri_meta.size();
        std::vector<std::vector<uint32_t>> cell_tris(cell_count);
        for (size_t g = 0; g < ntri; ++g) {
            const int32_t c = ls.gpu.host_tri_meta[g].cell;
            if (c >= 0 && static_cast<uint32_t>(c) < cell_count) {
                cell_tris[static_cast<size_t>(c)].push_back(static_cast<uint32_t>(g));
            }
        }
        std::vector<uint64_t> ref_masks(cell_count, 0);
        uint64_t analytic_proof_failures = 0, ref_diff_bits = 0;
        // Download area_lights host descriptors for CPU reference via a tiny staging readback.
        std::vector<bolt::vk::GpuAreaLight> host_al(n_area);
        ctx.download_buffer(ls.gpu.area_lights, host_al.data(),
                            static_cast<VkDeviceSize>(n_area * sizeof(bolt::vk::GpuAreaLight)));
        for (uint32_t c = 0; c < cell_count; ++c) {
            uint64_t mref = 0;
            bool bounds_valid = cbounds[c].aabb_min[3] > 0.5f;
            bolt::Vec3 lo{cbounds[c].aabb_min[0], cbounds[c].aabb_min[1], cbounds[c].aabb_min[2]};
            bolt::Vec3 hi{cbounds[c].aabb_max[0], cbounds[c].aabb_max[1], cbounds[c].aabb_max[2]};
            for (uint32_t i = 0; i < n_area; ++i) {
                const int32_t lt_idx = host_al[i].tri_idx;
                if (lt_idx < 0 || static_cast<size_t>(lt_idx) >= ntri) {
                    mref |= (1ull << i);
                    continue;
                }
                const auto& ltm = ls.gpu.host_tri_meta[static_cast<size_t>(lt_idx)];
                bolt::Vec3 lp0{ltm.p0[0], ltm.p0[1], ltm.p0[2]};
                bolt::Vec3 lp1{ltm.p1[0], ltm.p1[1], ltm.p1[2]};
                bolt::Vec3 lp2{ltm.p2[0], ltm.p2[1], ltm.p2[2]};
                bolt::Vec3 lnr = bolt::cross(lp1 - lp0, lp2 - lp0);
                if (bolt::length(lnr) < 1e-12f) {
                    mref |= (1ull << i);
                    continue;
                }
                bolt::Vec3 ln = bolt::normalize(lnr);
                const bool two_sided_l = (ltm.flags & 1) != 0;
                bool plane_cull = false;
                if (!two_sided_l && bounds_valid) {
                    double max_d = -1e30;
                    for (int m = 0; m < 8; ++m) {
                        bolt::Vec3 v{(m & 1) ? hi.x : lo.x, (m & 2) ? hi.y : lo.y, (m & 4) ? hi.z : lo.z};
                        max_d = std::max(max_d, static_cast<double>(bolt::dot(ln, v - lp0)));
                    }
                    if (max_d <= 0.0) plane_cull = true;
                }
                bool tri_cull = !cell_tris[c].empty();
                for (uint32_t g : cell_tris[c]) {
                    const auto& tm = ls.gpu.host_tri_meta[g];
                    if ((tm.flags & 1) != 0) { tri_cull = false; break; }
                    bolt::Vec3 n{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                    bolt::Vec3 tp0{tm.p0[0], tm.p0[1], tm.p0[2]};
                    double md = std::max({static_cast<double>(bolt::dot(n, lp0 - tp0)),
                                         static_cast<double>(bolt::dot(n, lp1 - tp0)),
                                         static_cast<double>(bolt::dot(n, lp2 - tp0))});
                    if (md > 0.0) { tri_cull = false; break; }
                }
                if (!plane_cull && !tri_cull) {
                    mref |= (1ull << i);
                } else {
                    // Analytical audit with tiny tolerance (1e-5 m << ray n_eps ~ 1e-4*radius).
                    bool audit_ok = false;
                    if (!two_sided_l && bounds_valid) {
                        double max_d = -1e30;
                        for (int m = 0; m < 8; ++m) {
                            bolt::Vec3 v{(m & 1) ? hi.x : lo.x, (m & 2) ? hi.y : lo.y, (m & 4) ? hi.z : lo.z};
                            max_d = std::max(max_d, static_cast<double>(bolt::dot(ln, v - lp0)));
                        }
                        if (max_d <= 1e-5) audit_ok = true;
                    }
                    if (!audit_ok && !cell_tris[c].empty()) {
                        audit_ok = true;
                        for (uint32_t g : cell_tris[c]) {
                            const auto& tm = ls.gpu.host_tri_meta[g];
                            if ((tm.flags & 1) != 0) { audit_ok = false; break; }
                            bolt::Vec3 n{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                            bolt::Vec3 tp0{tm.p0[0], tm.p0[1], tm.p0[2]};
                            double md = std::max({static_cast<double>(bolt::dot(n, lp0 - tp0)),
                                                 static_cast<double>(bolt::dot(n, lp1 - tp0)),
                                                 static_cast<double>(bolt::dot(n, lp2 - tp0))});
                            if (md > 1e-5) { audit_ok = false; break; }
                        }
                    }
                    if (!audit_ok) ++analytic_proof_failures;
                }
            }
            ref_masks[c] = mref;
            uint64_t diff = mref ^ mg.m.host_masks[c];
            while (diff) {
                ++ref_diff_bits;
                diff &= (diff - 1);
            }
        }

        // Per-light culled cell breakdown.
        std::printf("  [Per-cell area-light visibility masks: cells=%u, area_lights=%u]\n", cell_count, n_area);
        std::string per_light_str;
        for (uint32_t i = 0; i < n_area; ++i) {
            uint32_t cnt = 0;
            for (uint32_t c = 0; c < cell_count; ++c) {
                if (!cpu_sees_light(mg.m.host_masks[c], i)) ++cnt;
            }
            if (i > 0) per_light_str += ", ";
            per_light_str += std::to_string(cnt);
        }
        const uint64_t total_cell_pairs = static_cast<uint64_t>(cell_count) * n_area;
        const double pair_cull_pct = 100.0 * static_cast<double>(mg.m.culled_pair_count) /
                                     static_cast<double>(total_cell_pairs);
        std::printf("    build_cell_light_masks GPU ms = %.4f, total (cell,light) pairs = %llu, culled = %llu "
                    "(%.3f%%), remaining = %llu\n",
                    mg.m.build_ms, static_cast<unsigned long long>(total_cell_pairs),
                    static_cast<unsigned long long>(mg.m.culled_pair_count), pair_cull_pct,
                    static_cast<unsigned long long>(total_cell_pairs - mg.m.culled_pair_count));
        std::printf("    culled cells per light [0..%u]: [%s]\n", n_area - 1, per_light_str.c_str());
        std::printf("    CPU double-precision reference diff bits = %llu (1-ULP ties possible at eps=0), "
                    "analytical proof audit failures = %llu\n",
                    static_cast<unsigned long long>(ref_diff_bits),
                    static_cast<unsigned long long>(analytic_proof_failures));

        // Per-pixel GPU rayQuery + geometric ground-truth cross-check on camera hits.
        const uint32_t width = vb.width, height = vb.height;
        const size_t npix = static_cast<size_t>(width) * height;
        PipeGuard pg(ctx);
        pg.pipe = ctx.create_compute_pipeline(bolt::vk::VkContext::shader_path("cell_light_mask.comp.spv"), make_cl_bindings(),
                                              static_cast<uint32_t>(sizeof(CellLightPushC)));
        DummyDepthArray dummy(ctx);
        BufGuard out_b(ctx, static_cast<VkDeviceSize>(npix * 4u * sizeof(uint32_t)),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        ClDescInputs in{};
        in.as = ls.gpu.scene_tlas.handle;
        in.bufs[1] = ls.gpu.tri_meta.handle;
        in.bufs[2] = ls.gpu.area_lights.handle;
        in.bufs[3] = ls.gpu.materials.handle;
        in.bufs[4] = ls.gpu.textures.handle;
        in.bufs[5] = ls.gpu.texels.handle;
        in.bufs[6] = ls.gpu.cell_tri_offset.handle;
        in.bufs[7] = ls.gpu.spot_lamps.handle;
        in.sh_all = dummy.img.view;
        in.sh_opaque = dummy.img.view;
        in.sh_sampler = dummy.sampler;
        in.bufs[10] = out_b.b.handle;  // unused by mode 2, valid binding
        in.bufs[11] = out_b.b.handle;
        in.bufs[12] = out_b.b.handle;
        in.bufs[13] = out_b.b.handle;
        in.vis_img = vb.vis_image.view;
        in.bufs[15] = out_b.b.handle;
        update_cl_descs(ctx, pg.pipe, in);

        CellLightPushC pc{};
        pc.mode = 2;
        pc.width = width;
        pc.height = height;
        pc.cell_count = cell_count;
        pc.area_light_count = n_area;
        pc.scene_radius = ls.radius;
        for (int k = 0; k < 3; ++k) pc.cam_eye[k] = gpu_cam.eye[k];

        const double m2_ms = dispatch_cl(ctx, pg.pipe, pc, out_b.b.handle, static_cast<uint32_t>(npix));
        std::vector<uint32_t> data(npix * 4u);
        std::memcpy(data.data(), out_b.b.mapped, data.size() * sizeof(uint32_t));

        uint64_t hit_pixels = 0, false_culls_geom = 0, false_culls_rayq = 0;
        uint64_t pixel_culled_pairs = 0, pixel_rayq_visible_pairs = 0, pixel_geom_cand_pairs = 0;
        uint64_t rayq_vis_lights_skipped = 0;
        for (size_t p = 0; p < npix; ++p) {
            const uint32_t vc = vis_rgba[4u * p + 0u];
            const uint32_t vt = vis_rgba[4u * p + 1u];
            if (vc == INVALID_ID || vt == INVALID_ID || vc >= cell_count) continue;
            ++hit_pixels;
            const uint64_t cm = mg.m.host_masks[vc];
            const uint32_t g_lo = data[4u * p], g_hi = data[4u * p + 1u];
            const uint32_t v_lo = data[4u * p + 2u], v_hi = data[4u * p + 3u];
            for (uint32_t i = 0; i < n_area; ++i) {
                const bool sees = cpu_sees_light(cm, i);
                const bool geom_vis = (i < 32u) ? (((g_lo >> i) & 1u) != 0u) : (((g_hi >> (i - 32u)) & 1u) != 0u);
                const bool ray_vis = (i < 32u) ? (((v_lo >> i) & 1u) != 0u) : (((v_hi >> (i - 32u)) & 1u) != 0u);
                if (!sees) ++pixel_culled_pairs;
                if (geom_vis) ++pixel_geom_cand_pairs;
                if (ray_vis) ++pixel_rayq_visible_pairs;
                if (!sees && geom_vis) ++false_culls_geom;
                if (!sees && ray_vis) {
                    ++false_culls_rayq;
                    if (false_culls_rayq <= 5) {
                        std::printf("    [FALSE CULL RAYQ] pixel=(%zu,%zu) cell=%u light=%u\n", p % width, p / width,
                                    vc, i);
                    }
                }
                if (ray_vis && !geom_vis) ++rayq_vis_lights_skipped;
            }
        }

        const uint64_t total_pixel_light_pairs = hit_pixels * static_cast<uint64_t>(n_area);
        std::printf("    Per-pixel rayQuery cross-check @ %ux%u (%u hit pixels, compute ms = %.4f):\n", width,
                    height, static_cast<uint32_t>(hit_pixels), m2_ms);
        std::printf("      (pixel,light) pairs: total=%llu, masked-off by cell mask=%llu (%.3f%%), "
                    "geometric NEE-eligible=%llu, rayQuery-visible (7 samples/light)=%llu\n",
                    static_cast<unsigned long long>(total_pixel_light_pairs),
                    static_cast<unsigned long long>(pixel_culled_pairs),
                    total_pixel_light_pairs ? 100.0 * pixel_culled_pairs / total_pixel_light_pairs : 0.0,
                    static_cast<unsigned long long>(pixel_geom_cand_pairs),
                    static_cast<unsigned long long>(pixel_rayq_visible_pairs));
        std::printf("      FALSE CULLS vs geometric NEE eligibility = %llu, FALSE CULLS vs rayQuery visibility = %llu\n",
                    static_cast<unsigned long long>(false_culls_geom),
                    static_cast<unsigned long long>(false_culls_rayq));

        const bool pass = (false_culls_geom == 0) && (false_culls_rayq == 0) && (analytic_proof_failures == 0);
        std::printf("VK_CELL_LIGHT_MASK scene=%s cells=%u lights=%u culled_pairs=%llu total_pairs=%llu "
                    "culled_pct=%.4f false_culls_geom=%llu false_culls_rayq=%llu build_ms=%.4f PASS=%d\n",
                    ls.scene->name.c_str(), cell_count, n_area,
                    static_cast<unsigned long long>(mg.m.culled_pair_count),
                    static_cast<unsigned long long>(total_cell_pairs), pair_cull_pct,
                    static_cast<unsigned long long>(false_culls_geom),
                    static_cast<unsigned long long>(false_culls_rayq), mg.m.build_ms, pass ? 1 : 0);
        return pass;
    }

    bool verify_shadow_culling_suite(bolt::vk::VkContext& ctx, bolt::vk::RasterizerGpu& raster, LocalGpuScene& ls,
                                     uint32_t width, uint32_t height) {
        std::printf("\n--- Phase 2 Shadow Culling Verification (%s, %ux%u) ---\n", ls.scene->name.c_str(), width,
                    height);
        std::printf("  LocalGpuScene: tris=%llu, area_lights=%u, spots=%u, cell_count=%u, unmatched_carrier_map=%u\n",
                    static_cast<unsigned long long>(ls.triangle_count), ls.gpu.info.area_light_count,
                    ls.gpu.info.spot_lamp_count, ls.gpu.info.cell_count, ls.unmatched_tris);

        bolt::vk::GpuCamera gpu_cam = pencil_gpu_camera(ls, width, height);
        VisGuard vg(raster, width, height);
        raster.render_camera_visibility(ls.gpu, gpu_cam, vg.vb);
        std::vector<uint32_t> rgba;
        std::vector<float> depth;
        raster.download_visibility(vg.vb, rgba, depth);

        bool ok = true;

        // 1. Spot shadow maps (only on scenes with spot lamps).
        if (ls.gpu.info.spot_lamp_count > 0 && !ls.scene->spots.empty()) {
            SpotMapsGuard smg(raster);
            double first_ms = 0.0;
            smg.m = raster.build_spot_shadow_maps(*ls.scene, ls.gpu, 512, &first_ms);
            raster.render_spot_shadow_maps(*ls.scene, ls.gpu, smg.m);  // warmup
            constexpr int kRuns = 20;
            std::vector<double> times;
            for (int i = 0; i < kRuns; ++i) {
                times.push_back(raster.render_spot_shadow_maps(*ls.scene, ls.gpu, smg.m));
            }
            const double avg_ms = std::accumulate(times.begin(), times.end(), 0.0) / kRuns;
            const double min_ms = *std::min_element(times.begin(), times.end());
            std::printf("  Spot shadow map build_once ms = %.4f, steady-state avg = %.4f, min = %.4f\n", first_ms,
                        avg_ms, min_ms);

            const bool is_workshop = (ls.scene->name == "workshop");
            if (is_workshop) {
                // Small depth_bias sweep to document sensitivity (not gated; primary bias below is gated).
                const float biases[4] = {0.0005f, 0.001f, 0.002f, 0.004f};
                for (float b : biases) {
                    verify_spot_shadows_at(ctx, ls, vg.vb, rgba, gpu_cam, smg.m, b, avg_ms, min_ms, nullptr, false, false);
                }
            }
            double cc_ms = 0.0;
            const bool spot_ok = verify_spot_shadows_at(ctx, ls, vg.vb, rgba, gpu_cam, smg.m, 0.001f, avg_ms, min_ms,
                                                        &cc_ms, true, true);
            ok = ok && spot_ok;

            // Extra 1080p camera-hit cross-check of the same spot shadow maps.
            if (width != 1920u || height != 1080u) {
                bolt::vk::GpuCamera cam_hd = pencil_gpu_camera(ls, 1920u, 1080u);
                VisGuard vg_hd(raster, 1920u, 1080u);
                raster.render_camera_visibility(ls.gpu, cam_hd, vg_hd.vb);
                std::vector<uint32_t> rgba_hd;
                std::vector<float> depth_hd;
                raster.download_visibility(vg_hd.vb, rgba_hd, depth_hd);
                const bool spot_ok_hd = verify_spot_shadows_at(ctx, ls, vg_hd.vb, rgba_hd, cam_hd, smg.m, 0.001f,
                                                               avg_ms, min_ms, nullptr, true, true);
                ok = ok && spot_ok_hd;
            }
        }

        // 2. Per-cell area-light visibility bitmask (for 1 <= n_area <= 64).
        pencil_gpu_camera(ls, width, height);
        ok = verify_cell_light_masks(ctx, raster, ls, vg.vb, gpu_cam, rgba) && ok;

        std::printf("  Phase 2 shadow culling verification (%s): %s\n", ls.scene->name.c_str(),
                    ok ? "PASS" : "FAIL");
        return ok;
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

            all_ok = verify_shadow_culling_suite(ctx, raster, ls, static_cast<uint32_t>(req_w),
                                                 static_cast<uint32_t>(req_h)) && all_ok;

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
