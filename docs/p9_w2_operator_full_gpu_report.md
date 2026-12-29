# Batched Vulkan cell operators for the static Flight reader

Branch `vk-p9-w2` from `fd28d730`. The target is FP32, n=8, K=4, order zero, Vulkan 1.3 compute and a classic render pass on GPU 0 (GeForce RTX 3090). This is an opt-in static-scene path. The normal `vk_read_scene` invocation keeps its CPU operator construction. Use `vk_read_scene --device 0 --operator-full --n 8 --K 4 workshop 1920 1080` to opt in.

The paired six-thread Workshop build with the result left on device took **1.264 s** at the median, **12.63×** relative to its CPU control.

In the eight-thread frame benchmark, the Workshop operator including the exit export took **1.599 s** at the median, **15.58×** faster than CPU construction (24.922 s). That frame-path median missed the 1.5 s goal by 99 ms. Whole-frame speedup was **1.56×**. All three scenes passed the physics and image thresholds with zero CPU material fallback in the full path.

## What runs where

1. The application attaches `OperatorFullGpu` to the formula choice before `unified_scene`. The formula cell supplies immutable polygons, clipped fragments, patch frames, measures and source declarations through `FormulaBatch::bind`. The CPU prepares the same private unknown numbering, coarse and fine position supports and direction basis. Position supports are shared across directions. Independent declarations can run in the outer OpenMP team. Opposite sides share a geometric edge sweep only when their ordered fragment lists are identical. A separate flag distinguishes a uniform patch from a glossy patch with only one direction bin.
2. `OperatorFullGpu::build` uploads that layout once. One command buffer covers all regions and both lattices. `operator_trace.comp` generates directions, clips against convex boundary planes, queries `GpuScene::scene_tlas` with `rayQueryEXT`, checks local triangle pieces, orders intersections and tracks opaque mesh depth. Each free interval contributes a pair or a sink. Endpoint postings stay in storage buffers. The second pass selects refined nodes using pilot loss.
3. `operator_material.comp` reads the scene triangle metadata, texture descriptors, packed texels, sRGB and roughness tables. It uses `material_eval.glsl` and `keyed_rng.glsl` for the surface laws. Smooth glass splits Fresnel reflection and transmission including total internal reflection and path attenuation. Rough transmission uses visible-normal quadrature. The clearcoat lobe attenuates the base by incoming and outgoing angle. Alpha passes its uncovered fraction to the opposite side. The shader handles mirror, diffuse, metallic roughness, tangent frames and shading normals. Directional lobe quadrature apportions the material's energy budget before geometric rejection. A failed passivity test stops the check. The code never rescales a completed column to force a pass.
4. `operator_graph.comp` counts both orientations, scans source counts in 128-lane tiles, scatters by source, uses stable binary radix passes on varying destination bits and folds equal destinations into a sparse adjacency. Concurrent union operations link only roots. `operator_balance.comp` updates two alternating log-scale arrays with an online base-two log sum. `operator_checkpoint.comp` retains the least refused mass by connected component. The pilot allows 64 sweeps and the main pass allows 1024. The device tests gain at power-of-two checkpoints and skips stopped cells. There is no host decision between sweeps.
5. For reciprocal proposals `a(i,j)` and `a(j,i)`, the accepted weight is `min(a(i,j), a(j,i) * measure(j) / measure(i))`. `operator_product.comp` counts and scatters the sparse block product into the solver's actual row pointers, column indices and RGB values. The final scan also builds a row-length histogram and dispatch records for one-lane, eight-lane and subgroup solver rows. Empty rows need no record. The two input families use incoming and private flux. Contributions to the same output may occupy separate CSR slots that the solver adds. The gross sent-energy check includes replaced passage and first-ray energy. `assets(relation)` incorporates the complementary private exit share on device. The returned table borrows buffers owned by the builder, which must live through the solve. The active-cell host mirrors used by dynamic Gaze are absent.
6. `OperatorFullGpu::flight` evaluates pre-response flux from the reciprocal graph and the solver's device `u` and `in_field`. It preserves incidence even on absorbing patches. Both arms use the same unpruned support policy, raster camera, Flight reader, stream 11, g=2, one repetition, complement, wavefront and no spot or cell masks. The CPU control obtains arrival flux from the formula callback on the GPU-solved vectors.

### Transfer boundary

The device keeps crossings, gap pairs, material postings, per-direction responses, scans, components, sweep state and sparse products through construction. The 72-byte status read at completion contains counts, the maximum sent mass and a fault mask. `build(..., export_exits=false, ...)` needs no coefficient readback. `--audit` explicitly downloads the final packed columns and weights after the timed read.

A standalone frame also needs external illumination and the kept relation G. The independent driver requests CPU export of the final entry passage E_x and first-ray totals R, then runs the existing `lamp_side` and `exit_relation`. That export is inside operator timing. Relation scales and H/G links are in the sources/links interval. CPU assembly, light tracing, G, solver-vector download, the final incident-field handoff to the existing Flight uploader and the image read remain in whole-frame timing. The zero-intermediate-transfer claim concerns the cell builder. The whole renderer still crosses the host boundary.

## Measurement method

`vk_operator_full_check` reports steady-clock milliseconds. Each timing invocation loads enclosure, blog_spheres and workshop in that order. Each scene creates fresh cells, assembly, uploads, operator buffers, links, solver and reader. The wall interval begins at scene loading and ends when the 1920×1080 RGB read returns. It includes CPU transport assembly, upload, operator preparation, independent lighting and relation construction, solve, visibility and Flight. Vulkan context creation, final checks, file writes and teardown are excluded. This measures cold scene construction with a shared process context and the driver's ordinary shader disk cache. The first scene can pay pipeline compilation.

The operator interval begins after scene upload, before `prepare_operators` or the builder call, and includes allocations, pipeline creation, staging, device completion and requested exit export. The controls time the corresponding CPU or scoped synth builder. Subsequent host CSR upload for those controls is charged to links. Speedups divide medians of elapsed time. No GPU timestamp sum or worker-time sum is used as a speedup.

### Observed times

Three uninstrumented invocations per arm, eight OpenMP threads, passive waiting, Release GCC 11. No per-pass profiler, validation, coefficient audit or image save was requested in these timings. The machine has 64 logical CPUs (Xeon Gold 5218). The machine and GPU were shared, with overlapping benchmark processes, validation, builds and unrelated activity. GPU 0 utilization at process launches ranged from 1% to 91% and one-minute machine load from 35.76 to 128.95. These are snapshots. Cache state, start order and contention differ. The table cannot establish an exclusive-device latency guarantee.

#### Median operator build in seconds

| Scene | CPU | P5 | W1 | W2 | CPU/W2 | P5/W2 | W1/W2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 2.4899 | 2.3469 | 1.7687 | 0.4383 | 5.68× | 5.35× | 4.04× |
| blog_spheres | 11.0891 | 8.2479 | 10.2742 | 0.8357 | 13.27× | 9.87× | 12.29× |
| workshop | 24.9222 | 22.4528 | 12.9655 | 1.5991 | 15.58× | 14.04× | 8.11× |

#### Median cold scene through 1080p read in seconds

| Scene | CPU | P5 | W1 | W2 | CPU/W2 | P5/W2 | W1/W2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 13.9449 | 14.5669 | 15.3811 | 10.2786 | 1.36× | 1.42× | 1.50× |
| blog_spheres | 30.5893 | 29.2318 | 31.1250 | 16.6578 | 1.84× | 1.75× | 1.87× |
| workshop | 141.7738 | 146.5476 | 125.5641 | 90.7438 | 1.56× | 1.61× | 1.38× |

#### W2 median stage times in milliseconds

| Scene | Setup and H | Operator | Sources and links | Support and solve | Flight incl. preparation |
| --- | --- | --- | --- | --- | --- |
| enclosure | 9018.75 | 438.31 | 269.40 | 112.83 | 499.15 |
| blog_spheres | 12582.18 | 835.66 | 2501.32 | 177.49 | 527.82 |
| workshop | 41147.23 | 1599.13 | 47205.02 | 420.90 | 530.86 |

Each stage has its own median, so the row need not sum to the median total. The driver uses the existing CPU-assembled H for the comparison. Independent exit export, host-side G construction and an actual image download are enabled in every W2 full-frame timing trial.

#### Individual elapsed times in milliseconds

| Scene | Arm | Build 1 / 2 / 3 | Whole 1 / 2 / 3 | Launch GPU % |
| --- | --- | --- | --- | --- |
| enclosure | CPU | 1945.055 / 2581.698 / 2489.928 | 11472.071 / 14093.805 / 13944.930 | 54 / 1 / 68 |
| enclosure | P5 | 1634.155 / 2403.668 / 2346.894 | 14566.900 / 13458.864 / 15675.561 | 2 / 40 / 1 |
| enclosure | W1 | 1768.679 / 2060.416 / 943.514 | 15879.055 / 15381.101 / 7653.664 | 45 / 10 / 59 |
| enclosure | W2 | 3624.904 / 438.312 / 383.881 | 15983.061 / 10278.631 / 8201.883 | 28 / 3 / 91 |
| blog_spheres | CPU | 6364.033 / 11089.145 / 11920.543 | 22219.805 / 30589.271 / 31230.475 | 54 / 1 / 68 |
| blog_spheres | P5 | 9045.966 / 8247.875 / 7837.605 | 29231.773 / 27189.871 / 31921.637 | 2 / 40 / 1 |
| blog_spheres | W1 | 10529.007 / 10274.165 / 5326.120 | 31834.438 / 31125.021 / 17800.240 | 45 / 10 / 59 |
| blog_spheres | W2 | 1199.958 / 835.662 / 592.933 | 20616.770 / 16657.842 / 12978.152 | 28 / 3 / 91 |
| workshop | CPU | 19589.277 / 24922.166 / 24933.727 | 121684.664 / 141773.766 / 158347.422 | 54 / 1 / 68 |
| workshop | P5 | 23538.621 / 22452.844 / 12149.957 | 154830.328 / 146547.562 / 99658.695 | 2 / 40 / 1 |
| workshop | W1 | 27380.477 / 12965.487 / 12365.341 | 147592.578 / 125564.109 / 100209.547 | 45 / 10 / 59 |
| workshop | W2 | 2444.498 / 1537.250 / 1599.135 | 129965.883 / 83124.234 / 90743.773 | 28 / 3 / 91 |

The earlier all-rows eight-lane packing experiment measured 1.323, 1.831 and 1.834 s for the Workshop operator. The tables above use the final compact solver row buckets. Since load and cache state changed, the difference cannot be attributed to bucketing alone.

### Build-only controls with no exit export

The cell builder can stop at the device-resident product. The trials below ran without validation or instrumentation. These times include the host declaration, input preparation, device allocation, pipeline creation, all kernels, waits and the 72-byte status. They exclude exit export, external relation construction, solve and image read. The end-to-end checks below verify the solve and rendered image separately. Subtracting timings from separate runs would confound export cost and variation in load.

#### Six threads, sequential pairs

This control uses the earlier study's six threads, passive waiting and scene order. Three fresh processes ran sequentially, with no concurrent benchmark or test of this track. Each scene runs the CPU arm first, retains a copy of the pre-operator assembly, destroys that arm and builds the GPU arm on new cells with the same numbering. Both arms pay their own declaration cost. The fixed order may benefit the second arm through system caches. GPU 0 utilization at launch was 91, 99, 53 percent and the corresponding one-minute loads were 37.23, 37.52, 27.34. For Workshop the measured ratio was **12.63×** (15.965 to 1.264 s).

| Scene | CPU builds (ms) | GPU builds (ms) | CPU median (ms) | GPU median (ms) | CPU/GPU |
| --- | --- | --- | --- | --- | --- |
| enclosure | 1074.762 / 1077.490 / 1021.937 | 2356.697 / 349.993 / 313.078 | 1074.762 | 349.993 | 3.07× |
| blog_spheres | 2343.703 / 2090.456 / 2036.388 | 484.658 / 510.179 / 474.842 | 2090.456 | 484.658 | 4.31× |
| workshop | 16345.482 / 15965.476 / 15382.396 | 1227.555 / 1303.049 / 1264.057 | 15965.476 | 1264.057 | 12.63× |

#### Eight threads, separate processes

CPU and GPU series ran concurrently in separate processes with eight threads each. Other work, including regressions, overlapped. Workshop's resident median was 1.537 s. The 8.30× ratio differs substantially from the ratio of operator medians in the full-frame table. CPU times in particular varied with contention. Treat speedups as conditional on the measured runs.

| Scene | CPU builds (ms) | GPU builds (ms) | CPU median (ms) | GPU median (ms) | CPU/GPU |
| --- | --- | --- | --- | --- | --- |
| enclosure | 1129.919 / 1181.066 / 1139.479 | 2289.733 / 335.802 / 506.118 | 1139.479 | 506.118 | 2.25× |
| blog_spheres | 3955.709 / 4065.960 / 3949.274 | 570.653 / 563.129 / 823.301 | 3955.709 | 570.653 | 6.93× |
| workshop | 12765.718 / 14197.605 / 12654.350 | 1239.450 / 1579.863 / 1537.492 | 12765.718 | 1537.492 | 8.30× |

To repeat these builder-only runs using the environment from the reproduction section, run the first loop on its own and launch the other two series together.

```bash
for trial in 1 2 3; do
  OMP_NUM_THREADS=6 out/build/vk_operator_full_check --device 0 --mode compare --operator-only
done
for mode in cpu full; do
  (for trial in 1 2 3; do
    OMP_NUM_THREADS=8 out/build/vk_operator_full_check --device 0 --mode "$mode" --operator-only
  done) >"out/build-only-$mode.log" 2>&1 &
done
wait
```

## Physics and image validation

In the matched check the CPU control constructs the sources, laid-in light and relation. Both worlds start from the same pre-operator assembly, check private numbering and feed the same inputs to the same GPU solver. The cell declaration and construction run again in the GPU arm. This mode avoids exit export. Its second-arm setup time is deliberately excluded from the cold-start comparisons.

| Scene | Rounds CPU/GPU | Max sent | Max packed | u relative L2 | sRGB PSNR (dB) | Mean error | Bad weights / field / pixels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 30/30 | 1.00000107 | 1.00000048 | 0.006777% | 59.9958 | 0.067476% | 0 / 0 / 0 |
| blog_spheres | 26/26 | 1.00000203 | 1.00000203 | 0.018819% | 89.8209 | 0.010752% | 0 / 0 / 0 |
| workshop | 23/23 | 1.00000536 | 1.00000536 | 0.389360% | 82.478 | 0.010377% | 0 / 0 / 0 |

The independent check also reconstructs the lamp side and relation from the GPU builder's final exported E_x and R. This exercises the reader's export route. Both arms still start with identical scene geometry.

| Scene | Rounds CPU/GPU | Max sent | Max packed | u relative L2 | sRGB PSNR (dB) | Mean error | Bad weights / field / pixels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 30/30 | 1.00000107 | 1.00000048 | 0.004676% | 61.6533 | 0.043514% | 0 / 0 / 0 |
| blog_spheres | 26/26 | 1.00000203 | 1.00000203 | 0.342319% | 70.609 | 0.070337% | 0 / 0 / 0 |
| workshop | 23/23 | 1.00000536 | 1.00000536 | 0.400381% | 81.687 | 0.011366% | 0 / 0 / 0 |

The audit adds the actual packed RGB values by global input column and channel with compensated sums. The GPU also checks gross sent mass before the relation replaces passage. Both maxima must be at most 1.0001. The checks reject nonfinite or negative coefficients, solver vectors, arrival fields and linear pixels, an empty patch table under audit, empty reference energy or exhaustion of the solver round limit. Relative field error is the RGB Euclidean norm of the difference in u divided by the reference norm, strictly below 0.01. PSNR uses continuous sRGB values clipped at 1, unit peak and mean square over all RGB samples before output quantization. The minimum is 45 dB. Mean error is the absolute difference of linear RGB sums divided by the reference sum, at most 0.005.

The largest matched field error was 0.3894% and the smallest matched PSNR was 59.9958 dB. With a freshly reconstructed exit relation the corresponding values were 0.4004% and 61.6533 dB. Each scene converged in the same number of rounds as its control.

## Device passes and memory

One matched validation run with timestamps, milliseconds. The upload includes device clears, trace includes row initialization, radix includes scan and component construction, and product includes row packing. Queue contention can affect timestamps. These samples describe workload composition, separately from the cold wall measurements.

| Pass (ms) | enclosure | blog_spheres | workshop |
| --- | --- | --- | --- |
| Upload | 1.3206 | 3.2144 | 8.5964 |
| Pilot tracing | 0.0969 | 0.1843 | 1.2601 |
| Pilot radix | 0.6687 | 0.7486 | 5.1970 |
| Pilot balance | 1.4487 | 1.9679 | 10.5203 |
| Refined tracing | 0.3422 | 0.3601 | 1.6408 |
| Material response | 0.0802 | 0.6283 | 14.6759 |
| Refined radix | 2.4908 | 1.9981 | 7.3113 |
| Refined balance | 23.4490 | 24.3017 | 279.7546 |
| Product and pack | 0.4267 | 0.4221 | 6.2885 |
| Sum | 30.3238 | 33.8255 | 335.2449 |

| Counter | enclosure | blog_spheres | workshop |
| --- | --- | --- | --- |
| Refined launch rays | 131,766 | 271,343 | 1,654,741 |
| Refined nodes | 6,876 | 24,827 | 126,619 |
| Gap pairs | 141,745 | 389,708 | 2,446,925 |
| Endpoint events | 105,364 | 357,498 | 2,827,398 |
| Solver terms | 71,914 | 555,166 | 7,754,240 |
| Glass events | 0 | 140,818 | 1,228,943 |
| Coat events | 0 | 0 | 542,991 |
| Alpha events | 0 | 0 | 18,948 |
| Normal map events | 0 | 0 | 24,496 |
| Flight patches | 1,470 | 1,472 | 817 |
| Builder bytes, matched | 217,796,904 | 382,588,896 | 1,898,431,416 |
| Builder bytes with export | 259,574,536 | 448,497,888 | 2,215,109,064 |
| Passage terms exported | 27,250 | 61,206 | 163,170 |

Allocated bytes sum the requested device-local storage sizes, including capacity headroom. These exclude driver allocation granularity, scene acceleration structures, the mapped initial staging buffer, transport, solver work vectors and the Flight reader. Export capacity can be much larger than the used payload. The exporter downloads one 16-byte record per node and one 16-byte record per used passage term. The audit additionally reads 20 bytes per final term. The builder performs no projection, event, segment or per-sweep readbacks. In the profiled Workshop run, final balancing accounted for 279.75 ms of the 335.24 ms of device passes. That build took 1,267.30 ms on the host clock, including CPU input preparation and submission.

## Visual review and validation receipt

I checked side-by-side PNGs from the matched 1920×1080 PPMs and 2× nearest-neighbour crops. The enclosure retained its penumbra, the glass and metal spheres retained the light shapes, and the bottle necks, shelf shadows, perforations and lit worktop lined up. There was no visible new speckle pattern, seam or overall energy shift. Both images show the same sampling grain in highlights and shadows at g=2. The linear mean differences above are small and nonzero.

| Matched image or crop | Top left (x, y) | Size | Largest absolute 8-bit sRGB channel change |
| --- | --- | --- | --- |
| enclosure | 0, 0 | 1920×1080 | 3 |
| blog_spheres | 0, 0 | 1920×1080 | 1 |
| workshop | 0, 0 | 1920×1080 | 1 |
| Glass sphere | 911, 473 | 280×150 | 1 |
| Metal sphere | 1260, 455 | 280×150 | 1 |
| Pegboard | 895, 320 | 280×150 | 0 |
| Bottles and lit bench | 924, 444 | 280×150 | 1 |
| Shelf bottles | 145, 264 | 280×150 | 1 |

An early smoke render had no patch support. It was discarded. Both reference and device paths now run the same support callback before the solve and the audit rejects an empty GPU patch table. An early union implementation could disconnect an already-linked subtree. Root-only compare/exchange replaced it. The subsequent enclosure probe found zero edges crossing component IDs.

Both audited 1080p processes returned 0. Each loader log recorded the following events, including the validation layer's own enablement message.

```text
Loading layer library libVkLayer_khronos_validation.so
Insert instance layer "VK_LAYER_KHRONOS_validation" (libVkLayer_khronos_validation.so)
Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT.
Inserted device layer "VK_LAYER_KHRONOS_validation" (libVkLayer_khronos_validation.so)
Unloading layer library libVkLayer_khronos_validation.so
```

| Gate | Observed result |
| --- | --- |
| Release build with `-Wall -Wextra -Wpedantic` | 0 compiler warnings |
| GLSL and SPIR-V | All eight new kernels built with `glslc --target-env=vulkan1.3 -O`. All 70 build-directory modules passed `spirv-val --target-env vulkan1.3` |
| Backend and unified includes | 368 files, 8,535 includes followed, 0 violations |
| CTest | 4/4 |
| Khronos plus synchronization validation | 0 validation errors, 0 sync hazards, 0 reported leaked objects through teardown |
| CPU operator fallback | `cell_medium`, `glass_ball_in_fog`, K=5, order 1 and report all selected the CPU builder and completed a finite solve and read |
| Single-bin directional case | K=1 blog_spheres took the GPU path with 2,373 glass events |
| Existing operator checkers | Both passed all three scenes at n=4, K=2, including gaze |
| Reader | Default, full and full plus GPU transport produced 160×90 enclosure frames |
| Hybrid | Three validated enclosure frames, zero NaN or negative samples |

The fallback checks cover construction and finite end-to-end execution of this driver. They do not establish a separate accuracy bound on higher-order corrections. The shared scene uploader reported 192 carrier ownership disagreements against its alternate lent-triangle owner check on enclosure and blog_spheres, zero on workshop. Both controls use the same upload. The crossing shader resolves local pieces by triangle metadata and the cell's ownership list.

## Reproduction

Use a Vulkan SDK with `glslc`, `spirv-val` and the Khronos layer. From the repository root with `VULKAN_SDK` set to the SDK's platform directory, run the following.

```bash
export PATH="$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:$LD_LIBRARY_PATH"
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-11 -DBOLT_WITH_VULKAN=ON \
  -DBOLT_RASTER_CONSTRUCTION=OFF -DBOLT_RESEARCH_FP64=OFF
cmake --build cpp/out/build -j 8
OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE ctest --test-dir cpp/out/build -j 2 --output-on-failure
python3 tools/backend_includes.py
cd cpp
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
export __GL_SHADER_DISK_CACHE=1 __GL_SHADER_DISK_CACHE_PATH="$PWD/out/driver"
export __GL_SHADER_DISK_CACHE_SIZE=4294967296
mkdir -p out/driver
for mode in cpu synth full; do
  for trial in 1 2 3; do
    out/build/vk_operator_full_check --device 0 --mode "$mode" \
      --n 8 --K 4 --width 1920 --height 1080 enclosure blog_spheres workshop
  done
done
```

For the W1 control, use a separate disposable source copy of this harness, overlay **only** the C++ and GLSL sources listed by `git diff --name-only fd28d730 0ab45399 -- cpp` from revision `0ab45399`, build in its own binary directory and run its `--mode synth` three times. This lets the same timer include the earlier accelerated path, its fallback work, links, GPU solve and full image read. Each executable uses its own compiled shaders. The P5 synth path is the one at the integration base. The optimized shared patch-edge sweep is present in the current source builds. W1 was built separately before that change.

For the contract checks use the following in the same directory, separately from benchmark runs.

```bash
export VK_LOADER_DEBUG=layer VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_REPORT_FLAGS=error,warn,info
export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
export OMP_NUM_THREADS=12
out/build/vk_operator_full_check --device 0 --validation --audit --profile --out out/hd
out/build/vk_operator_full_check --device 0 --validation --audit --profile --mode independent --out out/ind
export OMP_NUM_THREADS=6
check_frame() {
  out/build/vk_operator_full_check --device 0 --validation --audit --mode full \
    --width 160 --height 90 "$@"
}
check_frame --n 4 --K 2 cell_medium glass_ball_in_fog
check_frame --n 2 --K 5 enclosure
check_frame --n 4 --K 2 --order 1 enclosure
check_frame --n 4 --K 2 --report enclosure
check_frame --n 4 --K 1 blog_spheres
out/build/vk_operator_build_check --device 0 --validation --audit --n 4 --K 2 enclosure blog_spheres workshop
out/build/vk_operator_synth_check --device 0 --validation --audit --n 4 --K 2 --out out/gaze enclosure blog_spheres workshop
out/build/vk_read_scene --device 0 --validation --n 4 --K 2 --out out/read enclosure 160 90
out/build/vk_read_scene --device 0 --validation --operator-full --n 4 --K 2 --out out/fullreader enclosure 160 90
out/build/vk_read_scene --device 0 --validation --operator-full --gpu-transport --n 4 --K 2 --out out/fulltransport enclosure 160 90
out/build/vk_hybrid_realtime --device 0 --validation --n 4 --K 2 --frames 3 --width 160 --height 90 --out out/hybrid enclosure
```

## Review boundaries

- The fast path targets all-region static formula solves with a chosen kept relation, one position and direction lattice per bin, up to four samples per side of the response lattice, one loss-refinement round and the standard balance limit. Device FP32 atomics and ray queries are required. The output uses the static all-active solver. The legacy CPU block callbacks cannot consume the device-only arrival tables. Use `OperatorFullGpu::flight` for that state.
- The full reader mode emits one FP32 frame with the usual file naming. It disables shadow culling and cell masks, and rejects incompatible FP16, CPU reference, transport verification and repeated benchmark combinations. The checker supplies the matched control. With `--gpu-transport`, the reader builds device H for the solver while assembly data still supports the CPU lighting and exit calculations.
- Supports are shared across directions and the shader uses geometric gap sampling and FP32 atomic reductions. A tie on an edge or a refinement checkpoint can change summation order or the selected lattice. These trials bound whole-field and image differences for these inputs only. The scene set exercises transmission, rough reflection, coat, alpha and normal maps. It does not independently certify every possible combination of material extensions or every rough dielectric parameter.
- There is a hard limit of 32 local crossings per ray, 32 distinct response targets per non-uniform arrival family and preallocated capacities of four gap pairs, four endpoint events and twelve product terms per maximum ray job across the batch. A fault discards the build. No failed GPU cell is silently substituted in the measured runs. Larger scenes may require larger buffers or splitting the batch.
- The implementation keeps scratch allocations until the builder is destroyed. Most of the fixed-capacity memory is temporary. Static-scene use could release more of it after packing. The remaining large cold costs are CPU transport assembly and light/exit tracing, so the relative operator gain cannot be applied to the full frame.

## Commit guide for integration

| Commits in dependency order | Review focus |
| --- | --- |
| `a87d1a36` | Formula batch declaration hook |
| `412a9ea1`, `250bfd36`, `e8aed8cd`, `5c3c4a3b`, `b261b64d` | Crossings, graph, balance, material and sparse product kernels |
| `2c1fcc5a`, `95264103`, `6f139a95`, `5e5867dd` | Host layout, component union fix, Vulkan submission and library build |
| `904da877`, `47e2caa5`, `ac4aee80` | Flight incidence, comparison harness and checker build |
| `2025f7ed`, `2e1682d8`, `b3a3e99d`, `455b1647` | Backend scheduling, callback guards and parallel input preparation |
| `c7bb6a36`, `c6fd0219` | Scan bounds and online log sums |
| `7609b8c2`, `1673a63e`, `a7f142ff` | Opt-in reader, linking, compensated audits and independent comparison |
| `3ce41b9f`, `6e8fcfa0`, `1a87406f`, `1f904516`, `ed0b6925` | Edge reuse, indexed face partitioning, single-bin fix, solver bucket packing and resident benchmark |
| `a54cba05` | Sequential paired CPU and resident timing mode |

## 进展概览

### 第一步、让复杂材质一起在显卡上计算

目标是让工作室中的玻璃、清漆和半透明物体都走同一条计算路径。过去一件玻璃制品就可能让整个区域回到处理器上计算。现在所有区域一起提交，显卡直接处理折射、反射、遮挡和材质贴图。三个场景都没有因材质回退。含雾场景和暂未支持的计算设置继续使用原有构建方式。

### 第二步、检查能量和画面

主要难点是并行计算会改变求和顺序，几何分界处也可能选到不同的面片。我们按连通区域共同选择平衡结果，再逐列检查光能，并比较求解结果和高清画面。三个场景的迭代次数均与参考结果一致。在光源和出口关系相同的条件下，工作室的光场相对误差为 0.389%，图像峰值信噪比为 82.48 分贝。放大玻璃瓶、洞洞板、工作台和球体后，没有发现新增亮点或整体明暗偏移。

### 第三步、区分局部加速和整帧收益

六线程连续对照时，工作室的算子构建从 15.965 秒降至 1.264 秒，加速 12.63 倍。八线程完整流程还要把出口数据交给处理器，构建中位数为 1.599 秒。共享机器上的其他任务使耗时有明显波动。完整场景从加载到读回高清画面的中位时间从 141.77 秒降到 90.74 秒，加速 1.56 倍。下一步应优先缩短场景连接和光源传播的计算时间，再复测独占设备下的稳定延迟。
