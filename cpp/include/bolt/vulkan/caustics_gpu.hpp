// Flight's turned light T. The source-side construction is independent of camera and image size.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt {
    class Reader;
}

namespace bolt::vk {

    struct GpuPatchField;
    struct GpuCellFieldRange;

    struct CausticCounts {
        int lamp_side = 3;        // points per edge of an area emitter triangle
        int bare_side = 8;        // bare_side squared lobe samples per point, spot or sun. Zero omits this path.
        int tile_side = 24;       // tiles along the longer edge of the turning cell in a lamp view
        int receiver_side = 256;  // samples across a scene diameter on a broad receiver
        Real branch_target = Real(0.05);
        bool per_hit = false;  // use the actual outgoing direction on glossy Unfound receivers
    };

    // Bindings 29..31. Each triangle side locates a triangular lattice of filtered broad light
    // and indices into the original, directional Unfound patch ranges. Empty owns no buffers.
    struct GpuUnfoundCaustics {
        GpuBuffer triangles{}, samples{}, places{};
        uint32_t triangle_count = 0, sample_count = 0, place_count = 0, place_draws = 0;
        bool per_hit = false;
        uint32_t projected = 0;
        uint64_t vram_bytes = 0, beams = 0, sheets = 0;
        bool empty() const { return sample_count == 0; }
    };

    // Uses reader.inputs().unfound for zero-extent sources. A null Unfound does not exclude area emitters.
    // Rebuild when the scene, lights or material response change. A camera move only requires another read().
    // Area footprints and Unfound field rows use the normal-view broad kernel at each receiver site.
    // With per_hit=false, the GPU also integrates directional places at these sites during upload.
    GpuUnfoundCaustics upload_unfound_caustics(const VkContext& ctx, const Scene& scene, const Carrier& carrier,
                                               const GpuScene& gpu_scene, const Reader& reader,
                                               const CausticCounts& counts = {});
    void destroy_unfound_caustics(const VkContext& ctx, GpuUnfoundCaustics& light);

    // Optional, independent calibration of C by continuation rows at diffuse patch centres.
    // Returns the number of patches adjusted. Does not accumulate any direct or turned emission.
    uint32_t calibrate_flight_patches(const Carrier& carrier, const Reader& reader,
                                      const std::vector<GpuCellFieldRange>& ranges,
                                      std::vector<GpuPatchField>& patches);

}  // namespace bolt::vk
