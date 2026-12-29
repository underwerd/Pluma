# Runtime frame on GPU 1

## First capture at fd28d730

The baseline uses the prebuilt enclosure (36,550 triangles, 12 cells) and workshop
(267,038 triangles, 36 cells) snapshots on an RTX 3090, driver 610.43.03.
Build from the worktree root with the Vulkan 1.4.321 SDK (revision 1) on the environment path.

```sh
cmake -S cpp -B cpp/out/build -G Ninja -DCMAKE_CXX_COMPILER=g++-11 \
  -DBOLT_WITH_VULKAN=ON -DBOLT_RESEARCH_FP64=ON
cmake --build cpp/out/build -j 8
ctest --test-dir cpp/out/build --output-on-failure -j 8
python3 tools/backend_includes.py
nvidia-smi -i 1 --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,power.draw --format=csv
cpp/out/build/vk_hybrid_realtime --device 1 --snapshot "$snapshot" --frames 60 \
  --width 1920 --height 1080 --k-rounds 2 --g 1 --with-restir --out cpp/out/frames
```

Repeat at 128 × 72, with and without `--with-restir`, saving frames on the
first run. Each entry is the median of three run medians in ms after four warmups.
The camera and actor move, with lighting switches on frames 20 and 40.
The application reports ReSTIR as a separate benchmark. The sum below includes it
when enabled. Wall spans the first solve timestamp to the end of TAA on the GPU
clock, including submission gaps, scheduling delays and preemption. Totals are
computed per frame before taking medians. Filtering includes the bridge, G-buffer,
SVGF temporal, three wavelet scales and TAA.

| Scene | Width | DI | GI | Vis | Flight | Actor | Filtering | ReSTIR | Sum | Wall |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | off | .075 | .100 | .704 | .472 | 1.689 | — | 3.052 | 14.531 |
| enclosure | 1920 | on | .075 | .100 | .704 | .473 | 1.698 | 1.841 | 5.200 | 12.153 |
| enclosure | 128 | off | .075 | .012 | .070 | .174 | .035 | — | .366 | 5.890 |
| enclosure | 128 | on | .076 | .012 | .069 | .174 | .035 | .054 | .421 | 10.347 |
| workshop | 1920 | off | .868 | .183 | 6.020 | .819 | 1.631 | — | 9.498 | 16.532 |
| workshop | 1920 | on | .870 | .182 | 5.962 | .814 | 1.610 | 2.538 | 12.318 | 20.618 |
| workshop | 128 | off | .871 | .040 | 2.663 | .239 | .042 | — | 3.845 | 10.774 |
| workshop | 128 | on | .867 | .040 | 2.513 | .237 | .040 | .085 | 3.812 | 10.925 |

Two background workloads shared GPU 1. Before/after utilization across 24 runs
was 6–100% / 16–100% (medians 60% / 63%). SM clocks were 1935–1950 MHz.
This first sample is load-sensitive. All sampled frame checks returned zero
nonfinite or negative values. PPM keyframes 0, 15, 22, 35, 45 and 59 stay in
ignored output directories.

A local Vulkan call counter resets at command buffer begin, counts both explicit
pipeline barrier APIs per buffer and sums them at queue submission. Timestamp
query results delimit frames and individual passes. Exclude setup, warmup and
image readback. Both scenes and sizes give 14 GI + 0 room + 7 Flight + 6 actor +
1 bridge + 7 denoiser = **35** steady barriers, **42** with ReSTIR. The two
light changes each add six. All are legacy calls. The simulator's 566 events
cannot be used as the per-frame API count.
