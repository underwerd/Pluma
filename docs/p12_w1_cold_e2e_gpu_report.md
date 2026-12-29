# Cold static frames on GPU 0

The opt-in path replaces the CPU empty-space integration and the CPU lamp and exit walks. Every scene is loaded, cut and assembled from scratch. The renderer still needs host geometry construction, the formula batch's D/R export, source declarations, scalar checks and the existing Flight product bridge. The table measures that whole frame through linear RGB readback.

| Scene | CPU s | P9-W2 s | Cold GPU s | CPU / cold | P9-W2 / cold | Saved vs CPU s |
| --- | --- | --- | --- | --- | --- | --- |
| enclosure | 8.670 | 12.623 | 1.773 | 4.89× | 7.12× | 6.897 |
| blog_spheres | 16.191 | 13.764 | 3.471 | 4.66× | 3.97× | 12.720 |
| workshop | 118.929 | 93.057 | 9.185 | 12.95× | 10.13× | 109.744 |

Use `vk_read_scene --gpu-cold` or `vk_operator_full_check --gpu-cold` for a standalone cold frame. Add `--mode independent --audit` to the checker to build a separate CPU reference as well. Neither program enables the new renderer by default.

## Measurement boundary

These are three-run medians on one RTX 3090, device 0, Release FP32, eight OpenMP threads, n=8, K=4, 1920×1080, g=2, one repetition, glass depth 4, unculled Flight. The timer starts before `load_scene` and ends after `FlightReaderGpu::read`. Vulkan context creation, audit downloads, writing images and destruction are outside. The operator time includes the exit export. The scene timers include pipeline creation where it occurs within that window. There is no frame, geometry, operator, light or solution reuse. The driver disk cache is enabled. The three scenes run in the listed order per process.

The controls use the original frame algorithms with timers from c54fe629 on eec6ccbb. The cpu mode builds the CPU operators, H and lamp relation and uses the project's GPU solver and reader. The full mode is the previous full GPU operator with CPU H and CPU sources. The cold mode adds the work here. Speedups divide the medians in this run. The earlier 141.77 s and 90.74 s are historical targets only.

### Raw wall times in ms

| Scene | Mode | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| enclosure | cpu | 93670.59 | 8670.08 | 7541.90 |
| enclosure | full | 105006.34 | 11104.48 | 12623.47 |
| enclosure | cold | 68225.98 | 1699.51 | 1773.36 |
| blog_spheres | cpu | 16190.50 | 22683.33 | 14441.45 |
| blog_spheres | full | 13638.65 | 13764.10 | 18148.23 |
| blog_spheres | cold | 3470.67 | 3155.96 | 3624.32 |
| workshop | cpu | 126110.55 | 118929.10 | 95183.90 |
| workshop | full | 99921.70 | 93056.52 | 79138.33 |
| workshop | cold | 9184.79 | 9137.36 | 11236.57 |

Each mode ran as a separate executable name. The first enclosure in each series includes a large driver compilation cost. The first Flight and read times were 81.626 s for cpu, 91.790 s for full and 61.500 s for cold. The first complete GPU cold enclosure run was 68.226 s. All three samples were retained. The medians describe cold scene builds with an available driver cache. They do not predict first launch on a clean machine.

### Load at launch

Each cell gives GPU utilisation, occupied MiB and one-minute host load average. These are nvidia-smi and uptime snapshots before each process. GPU 0 and the host were shared. Other builds, tests, validation and diagnostic jobs were active during parts of the study. The controls were measured earlier under higher host load. The change in load helps explain why the enclosure full control took longer than the CPU control. The ratios describe these runs on a shared machine.

| Mode | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- |
| cpu | 1% / 2702 / 66.57 | 0% / 38 / 66.74 | 3% / 7325 / 50.44 |
| full | 0% / 25 / 35.31 | 0% / 485 / 73.46 | 0% / 51 / 65.80 |
| cold | 100% / 450 / 16.76 | 0% / 9 / 11.91 | 22% / 25 / 11.87 |

## Stage breakdown in ms

Each column has its own median. They need not sum to the median wall. Setup includes load, cut and upload. The pack of H into the solver layout is charged to sources and links. Solve includes the support callback. Flight includes preparation of the arrival products, their upload, raster visibility, shading and readback.

| Scene | Mode | Setup incl H | Operator | Sources + links | Solve | Flight + read | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | cpu | 6577.48 | 1240.02 | 309.46 | 119.60 | 471.84 | 8670.08 |
| enclosure | full | 9637.12 | 622.30 | 281.89 | 129.99 | 552.36 | 12623.47 |
| enclosure | cold | 893.82 | 359.74 | 88.82 | 93.97 | 385.67 | 1773.36 |
| blog_spheres | cpu | 9314.54 | 4317.56 | 1761.90 | 188.19 | 434.38 | 16190.50 |
| blog_spheres | full | 11269.32 | 838.08 | 1641.37 | 108.67 | 450.98 | 13764.10 |
| blog_spheres | cold | 1939.93 | 658.64 | 180.89 | 122.42 | 402.68 | 3470.67 |
| workshop | cpu | 34574.68 | 19739.31 | 55708.14 | 663.66 | 449.96 | 118929.10 |
| workshop | full | 36301.98 | 1595.47 | 53612.60 | 688.12 | 503.91 | 93056.52 |
| workshop | cold | 6594.94 | 1097.73 | 725.19 | 370.11 | 486.16 | 9184.79 |

### Setup and transport

| Scene | Mode | Load | Init | Scene + cut | Assembly | Channels | Upload scene | GPU H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | cpu | 10.78 | 12.04 | 364.64 | 5753.80 | 43.35 | 392.81 | – |
| enclosure | full | 13.52 | 43.11 | 501.97 | 8551.02 | 49.89 | 485.19 | – |
| enclosure | cold | 9.70 | 10.91 | 352.08 | 22.86 | 32.72 | 326.29 | 81.35 |
| blog_spheres | cpu | 42.27 | 16.27 | 1384.72 | 7201.12 | 48.91 | 622.90 | – |
| blog_spheres | full | 52.75 | 24.22 | 1702.54 | 8229.43 | 50.69 | 578.22 | – |
| blog_spheres | cold | 40.57 | 7.74 | 1185.97 | 28.42 | 39.68 | 532.45 | 174.48 |
| workshop | cpu | 517.37 | 19.52 | 4922.90 | 28218.73 | 270.05 | 627.94 | – |
| workshop | full | 678.92 | 18.79 | 4088.43 | 30551.57 | 376.83 | 852.18 | – |
| workshop | cold | 458.46 | 7.34 | 4346.73 | 274.01 | 244.01 | 631.23 | 615.31 |

### CPU assembly and light work

The three empty-space timings below are included in assembly. The control called assemble before any possible transport substitution. Its empty_table already traced, intersected and integrated receiver polygons. A later GPU transport call could not recover that time. On Workshop, the previous full path evaluated 6,747,758 direction nodes and emitted 4,118,597 empty terms. The exit relation dominated the second stage. Spending time on the light pilot alone would leave almost all of it intact.

| Scene | Mode | Empty setup | Empty loop | Empty merge | Lamp | Exit relation | Assets | Upload links |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | cpu | 0.54 | 5708.52 | 28.66 | 11.08 | 148.97 | 45.49 | 103.78 |
| enclosure | full | 0.71 | 8465.23 | 30.62 | 10.64 | 182.51 | 8.28 | 80.99 |
| blog_spheres | cpu | 0.66 | 7146.47 | 42.48 | 25.80 | 1432.26 | 134.65 | 119.75 |
| blog_spheres | full | 0.64 | 8162.08 | 54.59 | 15.78 | 1551.47 | 6.92 | 85.44 |
| workshop | cpu | 1.94 | 27621.56 | 209.45 | 228.62 | 52078.77 | 2080.38 | 868.58 |
| workshop | full | 1.96 | 29960.90 | 236.69 | 340.14 | 52592.32 | 13.89 | 666.25 |

### Cold GPU detail

Ownership, mesh and texture indexing and region construction are subsets of scene + cut. Interface, shared handover and entries are subsets of assembly. Preparation includes host ray declarations, clipped surface indices, scratch and descriptor allocation and pipeline creation. The lamp column here times the device walk and pilot. A pure field light is already staged in preparation.

| Scene | Ownership | Index | Regions | Interface | Shared | Entries | Pack H | Prepare | Lamp | Exit walk | Pack G |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 254.69 | 7.64 | 73.10 | 8.84 | 7.11 | 7.63 | 13.93 | 63.42 | 0.00 | 7.15 | 5.32 |
| blog_spheres | 1037.83 | 28.26 | 122.69 | 9.62 | 7.05 | 12.15 | 17.42 | 136.06 | 0.00 | 21.22 | 6.07 |
| workshop | 1300.89 | 51.30 | 3040.32 | 149.56 | 13.81 | 108.90 | 27.89 | 291.54 | 34.60 | 343.44 | 18.71 |

On Workshop the two medians for setup and sources fell from 36.302 s and 53.613 s to 6.595 s and 0.725 s. The source stage reached the two-second target. Setup missed it on Workshop. H itself took 615 ms. The scene cut and construction still took 4347 ms, including 1301 ms in ownership. Region construction varied from 232 ms in the separate paired run to 2876–3882 ms in the timing series. The fast paired frame of 6.376 s is excluded from the medians. Workshop reached the 10× whole-frame goal against both controls. The smaller scenes improved by less than 10×.

## Physics and image checks

The independent checker creates the CPU and GPU frames from separate scene loads. It compares the complete solved u by relative Euclidean norm, applies the clamped sRGB transfer to each float channel for PSNR with unit peak and compares sums in linear RGB for the relative mean. There is no exposure fit or 8-bit quantisation in these metrics. Acceptance requires u error below 1%, PSNR at least 45 dB and linear mean error at most 0.5%.

| Scene | Rounds CPU / GPU | u relative L2 | sRGB PSNR in dB | Relative linear mean error |
| --- | --- | --- | --- | --- |
| enclosure | 30 / 30 | 0.231280% | 51.3031 | 0.036372% |
| blog_spheres | 26 / 26 | 0.940436% | 62.6599 | 0.071966% |
| workshop | 23 / 23 | 0.699827% | 75.4941 | 0.015554% |

The audit sums the actual packed FP32 solver values per source column, separately per colour for F and F+G, using compensated sums. H includes the shared handover. Incident values measure incoming flux before the material response and are excluded from the outgoing budget. The next two tables use the validated cold run. Parallel FP32 accumulation can change the last few bits and occasionally the number of emitted terms.

| Scene | F max | F+G max | H max | Bad weights | Bad fields or pixels |
| --- | --- | --- | --- | --- | --- |
| enclosure | 1.00000036 | 1.00000036 | 1 | 0 | 0 |
| blog_spheres | 1.00000203 | 1.00000203 | 1 | 0 | 0 |
| workshop | 1.00000536 | 1.00000536 | 1 | 0 | 0 |

| Scene | Exposed columns | H rays | Packed H terms | G terms | Flight patches |
| --- | --- | --- | --- | --- | --- |
| enclosure | 24,800 | 77,772,800 | 2,870,705 | 7,808 | 1,470 |
| blog_spheres | 32,624 | 102,308,864 | 3,944,021 | 276,614 | 1,472 |
| workshop | 81,504 | 255,596,544 | 10,231,608 | 19,195,558 | 817 |

The ceiling is 1.0001. Counts cover negative and nonfinite values in the packed matrices, S, laid_in, RHS, solved u, xu, input field, incident flux, arrival field and RGB. The shader rejects invalid deposits and capacity overruns. The paired pass independently produced the same peak column values at the precision shown. All three runs had nonempty patch tables, zero operator faults and no fallback. The shared scene uploader still reported 192 disagreements between its two triangle ownership methods for enclosure and blog_spheres, zero for workshop. Both controls use that uploader. The cold shader locates the clipped piece at the actual hit.

### Visual review

I inspected paired PNG views and 2× nearest-neighbour crops from the 1080p checker PPMs with the CPU on the left. Each crop is 280×150 at the stated pixel origin. The table reports absolute 8-bit sRGB channel differences.

| Scene | Full peak | Mean absolute | Crop top left and peak |
| --- | --- | --- | --- |
| enclosure | 10 | 0.3692 | (481, 655) 10, (833, 670) 4 |
| blog_spheres | 2 | 0.1351 | (911, 473) 1, (1260, 455) 1 |
| workshop | 2 | 0.0044 | (895, 320) 0, (924, 444) 1, (145, 264) 1 |

The enclosure floor shadow and the sphere's contact edge line up. The rim has a few dark samples in both pictures. The glass light shape and the metal highlight retain their outlines. The Workshop pegboard holes, shelf silhouettes and the bright edge of the bench line up. Sampling grain is visible in both versions, especially at the reflections and bottle shadows. I found no new seam, missing surface or broad colour shift.

## Engineering decisions and limits

1. **Geometry on the host.** cold_cells uses the existing exact own_scene clipping and rejects unsupported formula regions. It prepares the mesh index and texture numbers once and constructs independent TriangleRegion and formula cells into ordered slots with for_all. The source sphere follows the region bounds. The reference still uses unified_scene. cold_assembly uses build_interface, hand_over and the original entry ordering and neighbours, leaving the exposed table empty. The channels and shared overlap rules remain on CPU. This avoids substituting approximate clipping for the frontend's ownership and plane rules. A host-only region probe on Workshop took 1725 ms serial and 337 ms parallel in its second trial. The first pair was 6057 and 260 ms, showing high variability.
2. **Resident H.** TransportBuilderGpu::run traces region_tlas. build_solver_links packs the actual CSR directly on device, reading a compact summary. A 2D dispatch fixes the 65,535 workgroup X limit, exceeded by Workshop's 81,504 exposed columns. Each sample goes to a single receiver or escape. There is no column rescaling. The optional receiver statistic uses the same intersections, four position quarters and a shared receiving-face histogram with 128 keys and one overflow class. The mean absolute spread discrepancies against the CPU on shared-event pieces were 0.00273 and 0.00463 for blog_spheres and workshop in the initial 3136-sample probe.
3. **Direction rule.** A 1024-ray jittered H gave only 44.6861 dB in enclosure. Raising the count to 3136 alone gave 49.183 dB there. On blog_spheres, the 4096-ray H isolation with reference sources and G still gave 0.9753% field error. Fixed 8×8, 12×12 and 16×16 direction centres at 4096 rays gave 2.423%, 2.316% and 1.356%. These centre grids were rejected. The selected K=4 rule follows the sampled subrectangle by projected motion on the receiving face, up to 16 subdivisions per axis and in normal cosine. It uses the piece bounding-box centre, a three-point approximation for mean cosine and an 8×8 angular subrule for receiving bins. Adaptive sampling everywhere gave 0.9231% and 62.78 dB on blog_spheres. Restricting the extra probes to declared field emitters kept 0.9404% and 62.66 dB. Looking only at populated field vectors before expression missed the emitter and gave 1.2665%. The callback is checked too. Remaining columns retain stratified jitter. The default is 3136 rays per exposed column. The reader permits explicit sample counts, whose quality is not covered by these bounds.
4. **Source and relation walks.** ColdSourcesGpu::build consumes the formula batch and its exported direct passage D and first-ray R. cold_launch.hpp expands field declarations and uses the existing keyed source planner for area, point, spot and directional rays. The sky callback is integrated on a 32×32 host grid per direction square. A device pass applies the reverse escape fraction to laid_in. The GPU traces scene_tlas, tests alpha coverage, maps the hit to a clipped fragment, handles diffuse, mirror, dielectric Fresnel, volume attenuation, rough and coat responses, and advances weighted child lines. The lamp pilot keeps the accumulation on device and reads scalar power statistics. The workshop pilot requested 271 lines versus 272 for the CPU in the initial probe. Both drew 1024. An additional n=4, K=4, 320×180 audit passed light_rect, point_room, spot_room, sun_room, sky_room and env_constant. Those are execution and passivity checks, without a separate image parity claim.
5. **Energy partition.** The original independent relation mixes private departures with the stored F columns. The expanded audit exposed max F+G of 1.43354762 on the older blog_spheres path with F at 1.00000203. Consequently the new combined audit would reject that legacy run. The legacy solve is unchanged. The opt-in path leaves private columns wholly in F. For IN columns it distributes the operator's D and R budgets conditionally over sampled paths before continuation. A passage with no probe retains its original D destinations. A missing R sample has no resolved continuation. Secondary sampling carries the total RGB child budget. No matrix column is clipped or renormalised after construction. This is an approximation to the CPU split, especially for rare branches and narrow lobes. The preliminary unaligned exit ABI produced a capacity fault. Matching the std430 32-byte stride fixed it.
6. **Diffuse events.** Depositing all diffuse energy at the first patch failed blog_spheres at 4.668% u error, 40.07 dB and 4.352% mean error. cold_pack.comp now groups uniform boundary arrivals by origin and piece, measures unevenness per channel in median quarters, takes the maximum needed share over bundles and continues a keyed cosine draw once. This gave 1.2665%, 58.26 dB and 0.4891% before the adaptive H change. The GPU uses the four-quarter test without the CPU's finer high-count grid. Nonuniform responses use the material lattice. The incident twin is stored before albedo, and reduced against the solved input for Flight. Exact equality of path histories is not expected.
7. **Sparse layout and scheduling.** cold_trace.comp and cold_pack.comp retain the ray queues and G terms on the GPU. The G pack builds CSR and lists nonempty rows for the subgroup kernel. Duplicate source-target terms are legal. The keyed relative cutoff reduced an early Workshop stream from 26.63 million terms to 16.27 million before diffuse continuation was enabled. Its final size is about 19.2 million. With per-bounce status reads the exit stage took 2515 ms in a Workshop trial. Indirect dispatch in batches of 64 cut that to 413 ms in a validation trial. Only a 16-byte status is read at batch boundaries. Capacity is bounded by four rays and 64 terms per unknown with 65,536 minimum for each. Unsupported sizes fail rather than silently truncate. At 3136 samples the worst-case Workshop H COO allocation is about 4.09 GB and the temporary CSR pair allocation about 2.05 GB. This is a high-memory path.
8. **Solver and Flight.** The public SolverGpu call accepts host source arrays. cold_solve.hpp dispatches the existing FP32 transport, cell, relation and reduction kernels against the device links, with a device copy for S and an application to laid_in. The stopping rule is unchanged. There is no CPU H or G construction, no download and re-upload of S, laid_in, H or G to solve, and no cached reference data. The existing operator exports D/R to the host. Ray seeds, declaration arrays and lookup data are uploaded. Solver norms, final fields and incident products cross the host boundary for the existing Flight interface. Full matrix and source downloads for the optional audit occur after timing. Raster visibility uses the existing classic render pass. This route targets the static FP32 formula subset without media, higher order or K above four.

## Reproduction and review

Use the Vulkan SDK 1.4.321 environment with its bin, lib and explicit layers available. The Release build used g++-11 with -Wall -Wextra -Wpedantic. The entire build completed with zero compiler warnings. All four tests passed and backend_includes reported zero violations across 368 files and 8535 include traversals. Both modified transport shaders and both new cold shaders compiled as GLSL 460 and passed spirv-val.

```sh
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
python3 tools/backend_includes.py
cd cpp
export __GL_SHADER_DISK_CACHE=1 __GL_SHADER_DISK_CACHE_PATH="$PWD/out/driver"
export __GL_SHADER_DISK_CACHE_SIZE=4294967296
mkdir -p out/driver
cmake -S . -B out/build -DCMAKE_CXX_COMPILER=g++-11 -DCMAKE_BUILD_TYPE=Release \
  -DBOLT_WITH_VULKAN=ON -DBOLT_RASTER_CONSTRUCTION=OFF -DBOLT_RESEARCH_FP64=OFF
cmake --build out/build -j 8
ctest --test-dir out/build -j 2 --output-on-failure
for shader in shaders/vulkan/transport_*.comp shaders/vulkan/cold_*.comp
do
  glslc --target-env=vulkan1.3 -O "$shader" -o out/recheck.spv
  spirv-val --target-env vulkan1.3 out/recheck.spv
done
app=out/build/vk_operator_full_check
set -- --device 0 --n 8 --K 4 --width 1920 --height 1080 enclosure blog_spheres workshop
"$app" "$@" --gpu-cold --mode independent --audit --out out/pair
```

For the table, run each of the following in three fresh processes. Use the same environment and scene order. To reproduce the differing first-launch costs use distinct executable copies per mode, with the first two built at the profiling revision. Record the two load commands before each invocation. Do not use audit, validation or paired runs for timing.

```sh
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
uptime
"$app" "$@" --mode cpu
"$app" "$@" --mode full
"$app" "$@" --mode full --gpu-cold
```

Both validation processes returned success. Loader output confirmed insertion of VK_LAYER_KHRONOS_validation for instance and device and the validation status identified VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT under Current Enables. Both logs ended with layer unload. There were zero validation errors, synchronization hazards or leaked-object reports. The loader warned that the Mesa device-selection layer was disabled by the explicit filter.

```sh
export VK_LOADER_DEBUG=layer VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_REPORT_FLAGS=error,warn,info
export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
"$app" "$@" --gpu-cold --mode full --audit --validation --out out/val
out/build/vk_read_scene --gpu-cold --device 0 --n 8 --K 4 --validation --g 2 \
  --out out/read enclosure 1920 1080
```

## 人工复核摘要

### 第一步，定位首帧耗时

目标是让场景从文件加载到读回图像的全过程变快。逐段计时发现，工坊场景在旧版加速路径中仍需约 30 秒计算空域传输，另需约 53 秒追踪离开单元的光线。只加速单元内部计算，无法消除这两项开销。

### 第二步，转移光线计算并检查能量

保留处理三角形归属的精确裁剪，并行构造各区域。图形处理器计算空域传输、光源入射和后续反射。最初把漫反射能量全部留在第一个落点，球体场景的图像信噪比只有 40.07 分贝。改用落点分布决定继续追踪的比例，再细分发光区域的方向采样，信噪比升至 62.66 分贝。三个场景的最大能量列和均低于 1.0001。

### 第三步，复核画质和实际收益

三次运行的首帧中位数分别为 1.77 秒、3.47 秒和 9.185 秒。工坊相对原始对照提速 12.95 倍，光源和连接阶段缩短至 0.73 秒。三张全高清图像的信噪比均超过 51 分贝，局部放大检查未发现新增接缝。工坊的准备阶段仍需 6.59 秒，未达到两秒目标。下一步应优先分析不同运行间区域构造耗时的波动，并减少传输表临时显存。当前功能需显式开启。
