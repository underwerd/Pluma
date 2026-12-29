// One P9 build for a sorted cache-miss batch.
#pragma once

#include <chrono>
#include "gaze_native_p9.hpp"
#include "bolt/core/numerics.hpp"
#include "../backend/gaze/world/world_turned.hpp"

namespace bolt::vk::native {
    struct Stopwatch {
        using Clock = std::chrono::steady_clock;
        Clock::time_point start = Clock::now();
        Real ms() const { return std::chrono::duration<Real, std::milli>(Clock::now() - start).count(); }
    };

    struct FullBatch {
        const VkContext& ctx;
        Scene subset;
        OperatorFullGpu builder;
        std::vector<int> ids;
        std::vector<std::vector<gaze::OtherSide>> across;
        AssembledScene assembly;
        std::vector<UnifiedCell> cells;
        std::shared_ptr<full::Layout> layout;
        DeviceBatch device;
        FieldBuildCounts counts;

        FullBatch(const VkContext& context, const Scene& scene, const GpuScene& gpu, const Carrier& carrier,
                  const gaze::SpaceIndex& space, std::span<const int> misses, KindChoice kind, int k,
                  FieldBuildCounts build, NativeProfile& profile)
            : ctx(context), subset(scene), builder(ctx, subset, gpu), ids(misses.begin(), misses.end()),
              assembly(local_entries(carrier, space, misses, across)), device(ctx), counts(build) {
            subset.regions.clear();
            for (int id : ids) {
                subset.regions.push_back(scene.regions.at(id));
                cells.push_back(carrier.cell(id));
            }
            auto binding = std::dynamic_pointer_cast<BatchBinding>(kind.lattice.batch.lock());
            if (!binding || !builder.attach(kind, k)) {
                throw std::invalid_argument("unsupported native formula batch");
            }
            layout = std::dynamic_pointer_cast<full::Layout>(kind.lattice.batch.lock());
            if (!layout) {
                throw std::logic_error("missing P9 formula layout");
            }
            binding->layout = layout;
            // ALL_FIELD disables host landing. The native shader builds all
            // inter-cell links, so no host channel graph participates here.
            const Carrier empty({});
            const AssembledScene links;
            const Channels channels(empty, links);
            counts.share = ShareSetting::ALL_FIELD;
            counts.hand_on = HandOn::NONE;
            Stopwatch timer;
            layout->entries = assembly.cell_entries.data();
            layout->bindings.resize(cells.size());
            try {
                prepare_operators(cells, assembly, counts, {}, &empty, &channels, true);
            } catch (...) {
                binding->layout.reset();
                throw;
            }
            binding->layout.reset();
            profile.prepare = timer.ms();
            layout->pack(subset, gpu, assembly);
            profile.layout = timer.ms() - profile.prepare;
            device.build(gpu, *layout, kind);
            profile.build = timer.ms();
        }
    };
}  // namespace bolt::vk::native
