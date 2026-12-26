// Offline input to the Vulkan frame. No handles, pointers or driver-specific AS blobs on disk.
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include "bolt/vulkan/read_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"

namespace bolt::vk {

    struct FrameSnapshot {
        std::string name;
        GpuCamera camera{};
        int n = 8, K = 4, g = 2, reps = 1, check_interval = 1, max_rounds = 2000;
        uint64_t stream = 0;
        uint32_t fp16 = 0, with_caustics = 0, subgroup_size = 0;
        double mean = 0, cpu_u_rel_l2 = 0, cpu_setup_ms = 0;
        uint32_t image_crc = 0;
        std::vector<Colour> reference_u;

        GpuSceneInfo info{};
        using Float4 = std::array<float, 4>;
        std::vector<Float4> vertices, region_vertices;
        std::vector<GpuTriangleMeta> triangles;
        std::vector<GpuMaterial> materials;
        std::vector<GpuTextureDesc> textures;
        std::vector<uint32_t> texels;
        std::vector<float> srgb, rough, sky;
        std::vector<GpuAreaLight> area;
        std::vector<GpuPointLamp> points;
        std::vector<GpuSpotLamp> spots;
        std::vector<GpuDirectionalLamp> suns;
        std::vector<GpuRegionFace> region_faces;
        std::vector<int> face_of_tri, offsets, region_offsets;
        std::vector<GpuCellBounds> bounds;
        std::vector<SpotLamp> shadow_lamps;  // original angles, avoiding acos(cos(angle))
        std::vector<uint32_t> opaque_triangles;

        // The geometry inputs of TransportBuilderGpu plus the solver's ready-to-bind CSR layouts.
        AssembledScene transport;
        struct LinkTable {
            std::vector<uint32_t> rows, columns, weights;
            std::vector<GpuBucketRecord> records;
            RowBuckets buckets{};
        };
        LinkTable h, relation;  // h is consumed exclusively by solve-only replay
        uint32_t has_relation = 0;
        std::vector<uint32_t> is_in;
        std::vector<Colour> source, laid_in;
        std::vector<GpuCellDesc> cells;
        std::vector<uint32_t> targets, rows, columns, weights;
        std::vector<GpuBucketRecord> records;
        RowBuckets buckets{};

        std::vector<GpuCellFieldRange> ranges;
        std::vector<GpuPatchField> patches;
        std::vector<Float4> irradiance;
        std::vector<GpuCellGridDesc> grids;
        std::vector<uint32_t> voxels, refs;
        using Words4 = std::array<uint32_t, 4>;
        std::vector<Words4> sides, samples;
        std::vector<std::array<uint32_t, 24>> places;
        uint32_t projected = 0, place_draws = 0;
        uint64_t beams = 0, sheets = 0;
    };

    // Capture the exact uploaded layouts once, including precomputed complementary light.
    void capture_tables(FrameSnapshot& s, const VkContext& ctx, const Scene& scene, const GpuScene& gpu,
                        const AssembledScene& assembled, const GpuCellAssetTable& assets, const GpuFlightField& field,
                        const GpuUnfoundCaustics& caustics);
    void capture_links(FrameSnapshot& s, const VkContext& ctx, const GpuTransportLinks& links);
    uint32_t snapshot_crc(const std::vector<float>& rgb);
    void save_snapshot(const std::filesystem::path& path, const FrameSnapshot& snapshot);
    FrameSnapshot load_snapshot(const std::filesystem::path& path);

    // The destination owns every successfully allocated resource, including during partial upload.
    struct SnapshotGpu {
        explicit SnapshotGpu(const VkContext& context) : ctx(context) {}
        ~SnapshotGpu();
        SnapshotGpu(const SnapshotGpu&) = delete;
        SnapshotGpu& operator=(const SnapshotGpu&) = delete;

        const VkContext& ctx;
        GpuScene scene;
        GpuCellAssetTable assets;
        GpuTransportLinks links;
        GpuFlightField field;
        GpuUnfoundCaustics caustics;
    };

    enum class SnapshotStage { All, Transport, Solve, Read };
    void upload_snapshot(SnapshotGpu& gpu, const FrameSnapshot& s, SnapshotStage stage, bool fp16);

}  // namespace bolt::vk
