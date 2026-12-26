#pragma once

#include <cstdint>
#include <memory>

#include "bolt/vulkan/operator_build_gpu.hpp"

namespace bolt::vk {

    struct OperatorSynthStats {
        OperatorBuildStats trace;
        uint64_t projected = 0, glossy = 0, fallback = 0, segments = 0, sweeps = 0;
        double material_ms = 0, segment_ms = 0, balance_ms = 0;
    };

    // Scoped registration for a single static scene. The context, scene and upload
    // must outlive the scope and every cell build. Includes the all-hit service.
    class ScopedFormulaTauSynthGpu {
    public:
        ScopedFormulaTauSynthGpu(const VkContext&, const Scene&, const GpuScene&);
        ~ScopedFormulaTauSynthGpu();
        ScopedFormulaTauSynthGpu(const ScopedFormulaTauSynthGpu&) = delete;
        ScopedFormulaTauSynthGpu& operator=(const ScopedFormulaTauSynthGpu&) = delete;
        OperatorSynthStats stats() const;

    private:
        struct Impl;
        ScopedFormulaTauGpu trace_;
        std::shared_ptr<Impl> impl_;
    };

}  // namespace bolt::vk
