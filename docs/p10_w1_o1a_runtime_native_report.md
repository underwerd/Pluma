# Runtime frame on GPU 1

## Review summary

The 1080p runs with standalone ReSTIR showed **1.19×** elapsed speedup for
enclosure and **1.11×** for workshop. The steady frame with DI used six fewer
barrier calls. The resolved image exceeded 69 dB sRGB PSNR on both scenes.
The timing data do not establish a general GPU throughput gain. Summed pass
time increased in both cases, enclosure without DI slowed down and the GPU
was shared. Filtering stayed above 0.7 ms and metal still used 128 registers.
The production realtime path passed Khronos and synchronization
validation. The standalone denoiser checker's separate layout issue is detailed
at the end.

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

## Implementation and trade-offs

### Direct light

* `HybridRestirDiGpu` specializes on the complete material table at setup.
  ID 0 requires all opacity modes to be opaque. ID 1 allows Lambert evaluation
  with no base or normal maps, coating or rough/glTF law. Vertex normals still apply.
  A material classification change requires rebuilding the pass. Enclosure takes
  both paths. Workshop has a masked pegboard and retains general shading.
* The query uses `gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT` on
  `scene_tlas`. Both paths stop at the sampled distance minus one scene epsilon
  (already the baseline bound). A committed receiver, coplanar face or emitter
  forces a retry with the exclusion loop so it cannot hide a real blocker.
  Mask and blend use the full coverage product. With fixed candidates the first
  shadow specialization reproduced all twelve direct and resolved captures.
* Temporal reuse delays loading the local reservoir until after reprojection.
  Zero-weight sources still contribute their counts. Spatial reuse stores up to
  five index/count pairs per lane in shared memory. Shading carries segment
  parameters across traversal and avoids a redundant local visibility branch.
* `HybridRestirOptions::adaptive_candidates` defaults off. Realtime enables it
  with 16 candidates, three neighbors and one spatial pass. On valid history the
  previous target times visible weight (unoccluded weight when pending) supplies
  a luminance proxy. Use eight draws if the subgroup maximum is below 0.006 or
  below 0.04 with spread below 0.002. Store the actual count in MIS. These lanes
  defer the local shadow test and evaluate the reused winner only. Full budgets
  keep the equal local/reuse mixture. History resets use the full budget.
  This is a stochastic variance trade-off. The separate DI captures below test
  it independently of the resolved Flight image.

### Reconstruction

`HybridDenoiserInput::packed_actor` selects the actor's four-float color and
packed half motion. The G-buffer reads RGB at stride four and SVGF temporal
unpacks motion, preserving the dense diagnostic output. This removes one dispatch,
one submission and two intermediate buffers (20 bytes/pixel or 39.55 MiB at
1080p). The dense input path remains available. Bridge removal alone matched
the baseline PPM captures exactly.

A 16 × 8 group loads 20 × 12 and 24 × 16 footprints at strides one and two.
Shared storage is 9,216 bytes. Depth and key retain their full bits. Normals,
slope, RGB and standard deviation use half pairs. Out-of-range HDR values
trigger an exact reread. Partial groups finish the load barrier before exiting.
The wide scale samples globally and skips converged pixels at 4% relative
standard deviation. The near threshold is 2%. A trial with 4% and 8% thresholds
had minimum PPM PSNR 55.51 dB but changed a channel by 78 codes. We reverted
it to limit local changes. Packing reduces register count yet adds unpacking
and halo work. The 0.5–0.7 ms filtering goal remains open.

### Transport, dependencies and queues

`hybrid_solve_u8` marks nonempty H destinations in routing bit 1 while packing.
Bit 0 retains the deposit predicate. A single dispatch combines sparse H rows
with dense workgroups that reset the alternate iterate and fill empty rows.
The last round also publishes outgoing and incident light. Each destination has
one writer. The scalar, eight-lane and subgroup reductions keep their original
order. At two rounds, the steady GI path including patch work goes from 12 to
9 direct dispatches. In a separate two-run 128 × 72 comparison before enabling
the second queue, GI fell from 0.0755 to 0.0661 ms on enclosure and 0.8673 to
0.8390 ms on workshop. GPU utilization ranged from 35–93% before runs and
37–93% after them.

`AmortizedSolverGpu::step_with_graphics` records the solve on the existing
async context. GPU 1 selected graphics family 0 and compute family 2.
A graphics release signals a binary semaphore. Compute acquires the exclusive
matrix and solver buffers, solves, releases them back and signals a second
semaphore. Graphics runs room visibility and optional DI independently, then
acquires the buffers before patch publication and Flight. The scene and Flight
views stay on graphics. Fences guard command and semaphore reuse. Absent or
shared compute families use the original queue and call the same callback.
Actor deformation and BLAS/TLAS work remain on graphics.

Compute/transfer dependencies replace broad memory barriers. The conservative
all-commands wait applies to legacy semaphore ownership transfer. The final H
release and patch publication each replace a redundant dependency. Temporal DI
is the last old-camera reader, so the camera update can run alongside spatial
reuse. The packed denoiser uses the actor's existing compute publication.
AS construction, vertex input, render-pass attachment dependencies and Flight
publication remain intact. The frame counter includes the extra queue handoffs.

| Work per frame | GI | Room | DI | Flight | Actor | Bridge | Denoiser | With DI | Without DI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base, steady | 14 | 0 | 7 | 7 | 6 | 1 | 7 | 42 | 35 |
| Native, steady | 12 | 0 | 5 | 7 | 6 | 0 | 6 | 36 | 31 |
| Base, light change | 20 | 0 | 7 | 7 | 6 | 1 | 7 | 48 | 41 |
| Native, light change | 18 | 0 | 5 | 7 | 6 | 0 | 6 | 42 | 37 |

These are `vkCmdPipelineBarrier` calls, with zero `vkCmdPipelineBarrier2` calls.
Each run contained 58 steady frames and two changes. The new GI count includes
one graphics release, seven barriers on compute and four on return to graphics.
The steady reductions are 14.3% with DI and 11.4% without DI. A single barrier
can describe several buffers. Semaphore waits and render-pass dependencies are
separate from these counts.

### Shader diagnostics

A separate diagnostic run enabled `VK_KHR_pipeline_executable_properties` and
`VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` and read the driver's Register
Count and Binary Size for executable 0. No statistics capture in timing runs.
SPIR-V sizes are before driver specialization. Byte counts and reported
register allocations are specific to this build and driver.

| Pass | SPIR-V bytes base → native | Registers base | Native enclosure | Native workshop | Driver bytes base | Native enclosure | Native workshop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 155356 → 158516 | 72 | 63 | 72 | 148224 | 30336 | 149888 |
| Temporal DI | 103728 → 105096 | 80 | 64 | 80 | 86528 | 14464 | 88704 |
| Spatial DI | 125376 → 127180 | 96 | 72 | 96 | 115968 | 34688 | 114176 |
| Shade | 198384 → 183668 | 72 | 64 | 72 | 189056 | 46592 | 161408 |
| Wavelet | 6888 → 9892 | 56 | 43 | 43 | 16384 | 37888 | 37888 |
| Flight metal | 2667668 → 1063572 | 128 | 128 | 128 | 2251648 | 910464 | 910464 |

The metallic shader generates and traces one VNDF sample at a time, descending
from stratum 3 to 0 with unrolling disabled. Valid-task IDs and the alpha draw
stream retain LIFO order. Six workshop PPM captures matched the previous shader.
Static ray-query initializations fell from 29 to 11 and driver binary size fell
59.6%. The allocation stayed at 128 registers and reported shared storage rose
from 6,400 to 12,544 bytes. A separate variant staging all four samples in shared
memory still used 128 registers and 12,672 shared bytes. It was discarded.
No occupancy gain is claimed. The 1080p workshop metal pass regressed.

## Interleaved benchmark at 0dff2d5a

For the final comparison, we reran the saved fd28d730 executable with its matching
shader directory alongside the new executable. The paired runs alternated
base/native, native/base, base/native for each case. Each side has 24 runs
and 1,440 measured frames. Each table cell is the median of three per-run
medians in ms. Other workloads shared this machine and GPU. A CPU test suite
also ran during this comparison.

| Binary | GPU utilization before, range (median) | After, range (median) | Memory range MiB | SM clock range MHz |
|---|---:|---:|---:|---:|
| Base | 0–80% (3.5%) | 0–92% (4.5%) | 831–3697 | 570–1965 |
| Native | 0–92% (3%) | 0–57% (4.5%) | 885–3697 | 525–1965 |

`nvidia-smi` samples bracket each process. They include idle and reduced-clock
intervals. They cannot identify intraframe stalls. The probe reads the
64-bit results from `vkGetQueryPoolResults` (1 ns ticks). For each frame, wall
is the end of TAA minus the earlier of solve start and room start. It includes
queue gaps, host submission delays and contention. It excludes setup, initial
release before that interval, and final download. Overlap is the intersection
of the solve interval with room and DI on this device's GPU clock. Treat the
cross-queue measurements as device-specific. The sum adds all timed passes
including standalone DI, counting simultaneous work twice. The application's
unified pass sum omits DI. Neither sum measures elapsed frame latency.

| Scene | Width | DI | Version | GI | Room | Flight | Actor | Filtering | DI time | Sum | Wall | Overlap |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.082 | 0.107 | 0.806 | 0.515 | 1.407 | 1.676 | 4.594 | 10.396 | 0.000 |
| enclosure | 1920 | on | native | 0.075 | 0.106 | 0.804 | 0.572 | 1.398 | 1.710 | 4.669 | 8.721 | 0.000 |
| enclosure | 1920 | off | base | 0.082 | 0.106 | 0.806 | 0.514 | 1.403 | — | 2.916 | 7.307 | 0.000 |
| enclosure | 1920 | off | native | 0.076 | 0.106 | 0.804 | 0.572 | 1.411 | — | 2.968 | 9.975 | 0.000 |
| enclosure | 128 | on | base | 0.076 | 0.012 | 0.067 | 0.174 | 0.035 | 0.053 | 0.415 | 10.224 | 0.000 |
| enclosure | 128 | on | native | 0.075 | 0.013 | 0.066 | 0.195 | 0.038 | 0.051 | 0.440 | 6.952 | 0.000 |
| enclosure | 128 | off | base | 0.082 | 0.013 | 0.069 | 0.196 | 0.038 | — | 0.399 | 6.084 | 0.000 |
| enclosure | 128 | off | native | 0.075 | 0.013 | 0.068 | 0.194 | 0.037 | — | 0.389 | 4.127 | 0.000 |
| workshop | 1920 | on | base | 0.870 | 0.183 | 5.259 | 0.813 | 1.444 | 2.121 | 10.691 | 15.739 | 0.000 |
| workshop | 1920 | on | native | 1.075 | 0.297 | 5.126 | 0.960 | 1.490 | 2.306 | 11.244 | 14.158 | 0.297 |
| workshop | 1920 | off | base | 0.898 | 0.191 | 5.654 | 0.886 | 1.439 | — | 9.077 | 12.851 | 0.000 |
| workshop | 1920 | off | native | 1.092 | 0.299 | 5.229 | 0.967 | 1.498 | — | 8.977 | 11.980 | 0.299 |
| workshop | 128 | on | base | 0.910 | 0.044 | 2.554 | 0.264 | 0.044 | 0.093 | 3.908 | 9.062 | 0.000 |
| workshop | 128 | on | native | 0.944 | 0.133 | 2.359 | 0.236 | 0.040 | 0.082 | 3.882 | 8.088 | 0.133 |
| workshop | 128 | off | base | 0.903 | 0.043 | 2.384 | 0.242 | 0.041 | — | 3.613 | 7.466 | 0.000 |
| workshop | 128 | off | native | 0.979 | 0.133 | 2.363 | 0.261 | 0.043 | — | 3.749 | 6.709 | 0.133 |

### Individual passes with DI enabled

Metal is part of Flight. The three wavelet iterations share a timestamp range.
The final transfer to the camera buffer follows temporal reuse. Individual
medians need not add up to the median total.

| Scene | Width | DI | Version | Solve | Patch | Metal | Bridge | G-buffer | SVGF | Wavelet | TAA | Initial | Temporal DI | Spatial DI | Shade |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.067 | 0.015 | 0.001 | 0.100 | 0.339 | 0.401 | 0.430 | 0.140 | 0.649 | 0.314 | 0.466 | 0.240 |
| enclosure | 1920 | on | native | 0.059 | 0.016 | 0.001 | 0.000 | 0.227 | 0.501 | 0.534 | 0.140 | 0.608 | 0.323 | 0.540 | 0.234 |
| enclosure | 128 | on | base | 0.062 | 0.013 | 0.001 | 0.003 | 0.007 | 0.007 | 0.012 | 0.005 | 0.021 | 0.007 | 0.009 | 0.010 |
| enclosure | 128 | on | native | 0.059 | 0.016 | 0.001 | 0.000 | 0.008 | 0.007 | 0.018 | 0.003 | 0.021 | 0.007 | 0.009 | 0.009 |
| workshop | 1920 | on | base | 0.845 | 0.025 | 0.526 | 0.099 | 0.352 | 0.392 | 0.468 | 0.139 | 0.943 | 0.324 | 0.529 | 0.319 |
| workshop | 1920 | on | native | 1.051 | 0.025 | 0.618 | 0.000 | 0.320 | 0.508 | 0.517 | 0.139 | 0.993 | 0.328 | 0.657 | 0.327 |
| workshop | 128 | on | base | 0.883 | 0.026 | 0.507 | 0.004 | 0.013 | 0.007 | 0.014 | 0.005 | 0.040 | 0.012 | 0.015 | 0.020 |
| workshop | 128 | on | native | 0.919 | 0.026 | 0.462 | 0.000 | 0.013 | 0.007 | 0.017 | 0.003 | 0.038 | 0.011 | 0.013 | 0.017 |

### Individual passes with DI disabled

| Scene | Width | DI | Version | Solve | Patch | Metal | Bridge | G-buffer | SVGF | Wavelet | TAA |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | off | base | 0.067 | 0.015 | 0.001 | 0.100 | 0.340 | 0.401 | 0.433 | 0.140 |
| enclosure | 1920 | off | native | 0.059 | 0.016 | 0.001 | 0.000 | 0.228 | 0.505 | 0.538 | 0.140 |
| enclosure | 128 | off | base | 0.067 | 0.015 | 0.001 | 0.004 | 0.008 | 0.007 | 0.013 | 0.005 |
| enclosure | 128 | off | native | 0.059 | 0.016 | 0.001 | 0.000 | 0.008 | 0.007 | 0.018 | 0.003 |
| workshop | 1920 | off | base | 0.872 | 0.026 | 0.575 | 0.099 | 0.354 | 0.397 | 0.444 | 0.139 |
| workshop | 1920 | off | native | 1.067 | 0.026 | 0.621 | 0.000 | 0.321 | 0.508 | 0.523 | 0.139 |
| workshop | 128 | off | base | 0.875 | 0.026 | 0.496 | 0.004 | 0.012 | 0.007 | 0.013 | 0.005 |
| workshop | 128 | off | native | 0.953 | 0.027 | 0.489 | 0.000 | 0.014 | 0.007 | 0.019 | 0.003 |

### Elapsed time and variability

Each triple gives run medians in repetition order. Speedup divides the base
median by the native median. A value below one is a slowdown.

| Scene | Width | DI | Base wall ms | Native wall ms | Wall speedup | Pass sum speedup |
|---|---:|:---:|---|---|---:|---:|
| enclosure | 128 | off | 3.972, 7.488, 6.084 | 4.127, 4.113, 6.783 | 1.474× | 1.027× |
| enclosure | 128 | on | 9.326, 12.753, 10.224 | 5.046, 6.952, 9.834 | 1.471× | 0.944× |
| enclosure | 1920 | off | 7.307, 6.957, 11.362 | 11.841, 6.14, 9.975 | 0.732× | 0.983× |
| enclosure | 1920 | on | 11.876, 9.32, 10.396 | 9.307, 8.409, 8.721 | 1.192× | 0.984× |
| workshop | 128 | off | 8.375, 7.466, 7.336 | 6.709, 8.311, 6.518 | 1.113× | 0.964× |
| workshop | 128 | on | 9.115, 9.062, 8.399 | 8.088, 8.627, 6.738 | 1.120× | 1.007× |
| workshop | 1920 | off | 12.606, 12.851, 13.493 | 14.016, 11.98, 11.907 | 1.073× | 1.011× |
| workshop | 1920 | on | 15.58, 16.86, 15.739 | 15.532, 14.158, 14.007 | 1.112× | 0.951× |

At 1080p with DI, elapsed time fell 16.1% on enclosure and 10.0% on workshop,
while summed pass time grew 1.6% and 5.2%. The workshop solve overlapped
0.297 ms of visibility work, but both passes took longer while competing for
resources. On enclosure the short solve usually finished before room work
started. Its wall-time change cannot be attributed to async overlap.
At 1080p without DI, enclosure wall time rose 36.5%. In an earlier paired
series at 31d60d25 the same no-DI case fell from 8.354 to 6.312 ms. The
reversal illustrates the uncertainty from shared load and submission gaps.
The 128 × 72 elapsed improvements likewise exceed the saved kernel time.

Enclosure's 1080p initial pass fell 0.649 → 0.608 ms, but spatial reuse rose
0.466 → 0.540 ms. Workshop spatial reuse went from 0.529 to 0.657 ms.
Standalone DI and aggregate filtering therefore show no consistent win.
On enclosure the bridge and G-buffer savings are nearly canceled by temporal
and wavelet costs. On workshop, filtering grew by 0.046 ms with DI.
For a follow-up, isolate GPU load, fix the clocks and compare lane-local
neighbor storage against shared storage on mixed-material scenes.

## Quality at 1920 × 1080

For numerical capture, an untracked diagnostic build writes float RGBA after
the existing denoiser download and downloads `HybridRestirDiGpu::direct_rgb()`
as float triples on the same frame. Both snapshots use seed 11 plus the frame
index and the same warmup count as the baseline. RGB excludes alpha. For
each channel, clamp linear x to [0, 1], then use 12.92x at x ≤ 0.0031308 and
1.055 x^(1/2.4) − 0.055 otherwise. Compute −10 log10 of the mean squared
difference over all encoded RGB channels, with range one. Relative mean error
is 100 × abs(mean(test) / mean(base) − 1) on unclamped linear RGB using
double-precision reductions. The PPM comparison separately uses the application's
quantized output. Standalone DI is timed alongside Flight and never added a
second time to the resolved image.

| Scene | Frame | Resolved dB | Mean error % | DI dB | DI mean error % | PPM dB |
|---|---:|---:|---:|---:|---:|---:|
| enclosure | 0 | 69.012 | 0.0013017 | exact | 0 | 69.495 |
| enclosure | 15 | 74.015 | 0.0006919 | 70.023 | 0.0000118 | 72.674 |
| enclosure | 22 | 71.966 | 0.0011470 | 72.357 | 0.0000355 | 69.270 |
| enclosure | 35 | 76.447 | 0.0013634 | 73.740 | 0.0000004 | 69.658 |
| enclosure | 45 | 69.458 | 0.0032795 | 74.100 | 0.0000030 | 68.334 |
| enclosure | 59 | 72.947 | 0.0005064 | 73.282 | 0.0000267 | 69.171 |
| workshop | 0 | 70.827 | 0.0032402 | exact | 0 | 68.974 |
| workshop | 15 | 72.268 | 0.0062302 | 64.690 | 0.0004864 | 70.527 |
| workshop | 22 | 74.096 | 0.0028481 | 63.893 | 0.0000194 | 70.723 |
| workshop | 35 | 74.340 | 0.0069624 | 63.870 | 0.0002552 | 71.013 |
| workshop | 45 | 70.328 | 0.0038500 | 58.825 | 0.0002704 | 68.205 |
| workshop | 59 | 72.413 | 0.0075740 | 62.784 | 0.0002665 | 70.054 |

The resolved minimum was 69.012 dB, and maximum linear mean error was
0.0075740%. For standalone DI these bounds were 58.825 dB and 0.0004864%.
The largest absolute linear differences were 0.066467 resolved and 1.1351 DI.
The sample-weight changes are visible numerically, especially in noisy direct
shadows. In paired PNG views and 400 × 300 crops I saw no new trails around
the moving boot or cape, bright specks or light leaks around the box, stool
legs and contact shadows. Both raw DI views show grain beneath the workbench.

An additional diagnostic read back both buffers after every measured frame
and tested each float with `isfinite(v) && v >= 0`. All 120 frames passed.
With the same diagnostic executable rebuilt using
`cfg.request_async_compute = false`, the fallback also passed all 120 frames.
The 12 pairs of resolved float, direct float and PPM captures were byte-identical
across the two queue configurations. A separate 12-frame 129 × 73 workshop
run with the fallback and validation enabled passed. Timing measurements
exclude these extra readbacks.

## Reproduction and checks

The commands below use `enclosure` and `workshop` as shell variables pointing to
the corresponding prebuilt snapshots. Use the build command above and the same
Vulkan SDK tools and layer manifest directory for every run.

```sh
b=cpp/out/build
for shader in "$b"/shaders/*.spv
do
  spirv-val --target-env vulkan1.3 "$shader" || exit 1
done
export VK_LOADER_DEBUG=layer VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
for snapshot in "$enclosure" "$workshop"
do
  "$b"/vk_hybrid_realtime --device 1 --snapshot "$snapshot" --frames 60 \
    --width 1920 --height 1080 --with-restir --validation
done
"$b"/vk_hybrid_realtime --device 1 --snapshot "$enclosure" --frames 9 \
  --width 129 --height 73 --with-restir --validation
"$b"/vk_hybrid_restir_check --device 1 --validation --out cpp/out/check/di enclosure
for scene in opacity_leaf opacity_pane
do
  "$b"/vk_hybrid_restir_check --device 1 --validation --out "cpp/out/check/$scene" \
    --width 512 --height 288 --iterations 5 "$scene"
done
"$b"/vk_hybrid_actor_check --device 1 --validation enclosure
"$b"/vk_hybrid_amortized_check --device 1 --validation --snapshot "$enclosure"
"$b"/vk_hybrid_amortized_check --device 1 --validation --uncached --solve-only --snapshot "$workshop"
"$b"/vk_hybrid_denoiser_check --device 1 --snapshot "$enclosure" --spp 64
```

| Check | Result |
|---|---|
| Build | GCC 11, zero warnings with `-Wall -Wextra -Wpedantic`. GLSL 460 via `glslc --target-env=vulkan1.3 -O`. All 62 SPIR-V modules passed validation. |
| Backend includes | 368 files, 8,535 includes followed, zero violations |
| CTest | 61/61 passed in the final run (812.79 s) |
| Realtime Khronos + SyncVal | Both 60-frame sequences and the partial-tile sequence passed. Zero validation errors, sync hazards or reported leaks. Both instance and device layer insertion logged. An independent control recorded two unsynchronized fills into the same word without submitting them and triggered `SYNC-HAZARD-WRITE-AFTER-WRITE`. |
| ReSTIR checker | Enclosure, leaf mask and blended pane passed. Relative mean errors for st16 were 0.00001812285, 0.0001991195 and 0.000008836953. Chained recording and zero scale passed. |
| Actor checker | Passed, zero depth mismatches across 4,147,200 pixels, zero invalid motion and history mismatches |
| Amortized checker | Cached enclosure and uncached workshop passed. U relative L2 against FP16 was 0.000239518503 and 0.000406392121 respectively. Zero NaN/Inf. |
| Denoiser checker | Numerical PASS with zero NaN/Inf, exact relighting, composition and camera cut. Static filtered frame 16 scored 36.038 dB against the checker's separate sampling reference. |

### Standalone validation exception

The denoiser checker's extra `--validation` run also returned numerical PASS
but emitted `VUID-VkComputePipelineCreateInfo-layout-07988` once and
`VUID-vkCmdDispatch-None-08114` ten times before duplicate suppression.
Its private Flight descriptor layout in `vk_hybrid_denoiser_check.cpp`
ends at 31 while `flight_diffuse.comp` declares PrimaryDirect at 32. Both
files have the same mismatch at fd28d730 and are outside this track's write
scope. The checker needs that binding in its layout and descriptor writes.

The realtime validation runs used the production Flight reader.
