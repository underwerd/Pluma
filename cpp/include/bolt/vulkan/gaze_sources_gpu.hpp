#pragma once

#include <cstdint>
#include <memory>

#include "bolt/backend/gaze/demand.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk {

    struct SourceVisibilityStats {
        uint64_t rays = 0, retries = 0, batches = 0, audited = 0;
        double kernel_ms = 0;
    };

    // Compose with the live region and light hooks, or pass nullptr for sources
    // alone. The context, scene, carrier and any wrapped hooks must outlive the view.
    class GazeSourcesGpu {
    public:
        GazeSourcesGpu(const VkContext&, const GpuScene&, const Carrier&, bool audit = false);
        ~GazeSourcesGpu();
        const gaze::Hooks* begin_view(const gaze::Hooks* base = nullptr);
        SourceVisibilityStats stats() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::vk
