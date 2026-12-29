#pragma once
#include "bolt/vulkan/operator_full_gpu.hpp"
#include "bolt/vulkan/transport_gpu.hpp"

namespace bolt::vk {
    // One static batch, consuming the formula declaration and exported D/R.
    // The caller owns H/G links. All other buffers live through Flight.
    class ColdSourcesGpu {
    public:
        ColdSourcesGpu(const VkContext&, const GpuScene&, const KindChoice&, const AssembledScene&);
        ~ColdSourcesGpu();
        void build(const Carrier&, const Operators&, const FieldBuildCounts&, const TransportBuilderGpu&,
                   GpuTransportLinks&);
        GpuSolveResult solve(const GpuCellAssetTable&, const GpuTransportLinks&, const GpuSolveOptions&);
        const GpuSolveBuffers& buffers() const;
        const GpuBuffer& source() const;
        std::vector<Colour> incident();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}  // namespace bolt::vk
