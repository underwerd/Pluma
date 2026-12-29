# Native Gaze visual parity and device-side P9 packing

## 进展概览

### 第一步　定位画面差异

目标是让四个场景的前两个视角都达到 45 dB。增加射线数量后，工作间的墙角、工具和阅览室的书架、门洞仍有明显误差。我们逐像素定位误差，再分开核对每个接收面的天空光、散射光和方向采样。阅览室天花板外侧确实收到很强的天空光。旧求解器只查询部分表面，新路径却把整间屋子的所有面都当作已知，导致插值时混入了本应排除的区域。

### 第二步　修正采样和表面重建

从接收面出发复现原来的方向和位置采样，按裁剪后的三角形分片落光，再按反射方向分配能量。接触面不能一律屏蔽。工作间的打孔板是一个反例。现在显卡探测表面与观察区域之间是否存在通路，并保留透明开孔。前两个视角的最低分为工作间 48.18 dB、阅览室 46.84 dB，其他两个场景均超过 51 dB。明亮的工具边缘和部分书脊仍有局部差异。

### 第三步　缩短首次出图时间

显卡直接生成单元内稀疏行并压缩系数。主机仍负责几何准备和最终光照插值表的构建。三次测量的中位数显示，工作间首次出图由同版本的主机算子路径 11.07 秒降至 1.31 秒，阅览室由 15.95 秒降至 2.85 秒。四个场景后续视角的显卡路径中位数最高为 8.71 毫秒。下一步应检查跨房间移动且缓存单元集合保持不变时的可见性，以及高光处的局部误差。

## Review result

The GPU provider clears **45 dB on 8/8 requested images**. The additional translated and return views also clear 45 dB. All measurements use device 2, 1920 × 1080, single-precision rendering, one gather, the same cameras as the previous run and freshly rendered `vk_render_gaze` GPU-hook references. Only the native implementation and this report changed from `eec6ccbb`. The native CPU provider also passes all eight requested images. It constructs the cell operators on the host, with the same GPU transport, solve and reader. Its additional V3 workshop score is 44.16 dB.

| Scene | P9 V1 | V2 | V3 | V4 | Cold CPU provider → P9, seconds | Ratio | Warm P9 V2 / V3 / V4, ms |
|---|---|---|---|---|---|---|---|
| enclosure | 51.95528 | 52.06083 | 50.94534 | 51.94451 | 0.990 → 0.329 | 3.01× | 3.89 / 3.73 / 3.77 |
| blog_spheres | 54.64822 | 55.93253 | 51.55744 | 54.64822 | 1.636 → 0.469 | 3.49× | 5.51 / 5.79 / 5.54 |
| workshop | 48.19694 | 48.18300 | 46.07322 | 48.11852 | 11.071 → 1.309 | 8.46× | 8.71 / 8.70 / 8.69 |
| reading_room | 46.83705 | 48.67012 | 47.17087 | 46.83457 | 15.952 → 2.855 | 5.59× | 8.01 / 7.87 / 7.94 |

Both difficult scenes met the cold latency targets. The reading_room ratio fell short of the suggested 6× against the current CPU provider. Its improved 15.952 s CPU time makes that a stricter target than the historical 22.50 s comparison. The slowest individual warm P9 frame across 36 samples took 14.6004 ms on reading_room V2.

PSNR uses all RGB samples. For each linear FP32 dump, convert to FP64, clamp to [0,1], use `12.92 x` through 0.0031308 and `1.055 x^(1/2.4) − 0.055` above it. The score is `−10 log10(mean((reference − native)²))` on unquantized sRGB. No registration, rescaling, crop exclusion, exposure adjustment or reference data enters the renderer. Different atomic addition orders can move the last digits. An earlier validated P9 build before the slot allocation and readback changes measured 48.19713 / 48.18309 and 46.85895 / 48.66364 on the two difficult pairs.

## Why additional samples plateaued

- **Direction and location.** The previous forward scatter sampled outgoing squares independently of the legacy receiving quadrature. Extra rays converge toward a different discrete operator. The [earlier R512 experiment](p10_w2_gaze_native_report.md) reached 42.194 / 42.396 dB on workshop and 40.860 / 41.830 on reading_room. Its H + source + solve penalties were 623.289 and 1,198.400 ms. The current 64-ray gather uses the original face, square and stream keys, a stratified 4 × 4 direction lattice, four shifted locations per direction and area-weighted fan triangles on cut faces. The receiver samples sender radiance, so a sample carries the ratio of the two entry measures divided by R. This preserves the radiance of a constant field on a fully connected row. Existing exact contacts still take precedence over region TLAS hits.
- **Which support a lamp lights.** Nearest-centroid lookup could assign a hit to another part of a large triangle or a nearby sheet. P9 already clips each triangle against entry pieces. The new index keeps those clip planes and both sides in the slot. The shader picks the fragment with greatest minimum inward margin. Smooth and rough directional lobes previously went into a uniform background and one peak square. The 4 × 4 material draws now normalize reflected and diffuse contributions separately and use four linear tent weights in the receiving frame. Fully metallic uncoated cells at `roughness × K = 1` join the sharp route when every triangle qualifies. This resolution heuristic approximates the host projected-lobe classifier.
- **Demand and the sky.** In reading_room V1, cell 1 summed x was 12.563 in the reference and 231.685 before the fix. Direct plus turned flux was 1.055 versus 216.856 and scattered flux 11.509 versus 14.829. Face 3 alone received 198.6 units of sky across 768 entries with zero legacy requests. Face 2 had 832 requested entries out of 2,672. A separate sky-only launch retained the original emitter probabilities, random streams and queue budget, and discarded non-sky launches. It isolated 5.077 sky units out of the 5.730 direct-plus-turned units on face 2. The baseline's exterior surplus was real, but suppressing the sky globally would remove wanted illumination. The final field still holds exterior light. Flight excludes unknown surface states when it reconstructs the interior.
- **Contact and cutouts.** Workshop floor, back wall and left wall accounted for 65.136% of V1 squared error. Legacy Flight excluded 4,864 of 9,200 floor states. The previous native projection marked none unknown. Excluding every contact removed light under furniture, and an opaque visibility test sealed the perforated pegboard. Treating alpha cutouts as possible openings recovered the back wall. The corrected floor marks 5,120 states unknown and the left wall matches 1,632 of 2,464 by count. Exact mask equality is not claimed.

### Device and provider interfaces

1. `CellOperatorProvider::prepare(span<const int>)` receives sorted misses. `FullBatch` preserves `OperatorFullGpu::attach` eligibility, `prepare_operators` and `full::Layout::pack`. The public P9 build path exports KEPT through host sparse blocks. To avoid that export within the ownership boundary, `native::DeviceBatch` dispatches the existing P9 graph, trace, material, balance, checkpoint and product kernels directly. The product uses phase 0, unit exit scale and both count and emit passes. This keeps passage with response in the same device CSR. The adapter mirrors P9's 42 bindings, 48-byte push block and 72-byte statistics ABI. Changes to the upstream ABI or schedule require joint review.
2. `gaze_native_pack.comp` first records private graph extents. Two 72-byte statistics reads and a 64-byte descriptor per missed cell are the measurement and packing readbacks. **Zero coefficient bytes** return to the host. Geometry, ownership metadata, clipping, support shapes and buffer addresses are still supplied from the host. `DeviceBatch::pack` uploads the geometry and descriptor updates in a batch. Every entry output grows its private-to-exit row from the left and passage row from the right. Each private state also gets a reciprocal pre-material row with `weight × source_measure / destination_measure`. This handles absorbing surfaces without dividing by reflectance. Columns are local to the slot. A source column outside its cell or an invalid weight raises a fault.
3. `NativeOperator::storage` holds passage shares, face geometry, fragment metadata, the reciprocal term offset, paired row bounds, packed responses and reciprocal terms. `shape.w != 0` selects these bounds. The CPU control retains offset CSR at word zero. Row order is reflected, through, private response, reciprocal arrival. The transfer record is a 16-bit local column and three nonnegative FP16 values rounded down, accumulated in FP32. `3n + m ≤ 65,536` for n entry bins and m private states. The pre-quantization P9 maximum includes first-ray mass. Truncation cannot increase a nonnegative weight. The reported passivity bound is on the local response operator. H uses an adjoint sampling budget of at most one per receiving radiance row, and its flux-space column sums are not independently normalized or measured.
4. `supply` transfers the buffer once. Unsupplied storage is released on reset or destruction. Eviction removes the slot without retaining a batch or downloading sparse rows. One allocation holds the field, row indices and sample cache. No field clear overwrites the latter two ranges. The external provider still owns no cache slots. One submission installs records and support metadata. P9 skips the centroid grid when a clip index is present.
5. `gaze_native_transport.comp` probes planar support connectivity directly to the eye and through 63 cosine-hemisphere directions. The second segment starts 80% along available free space. Starting just inside the source catches adjoining opaque walls. Interior and alpha-covered supports stay eligible. This approximates demanded states on the GPU. It cannot reconstruct all multi-bounce paths or the host solve's per-direction stopping history. A graph rebuild refreshes the mask. Camera moves within a retained graph reuse the mask. Flux drift can trigger chart reconstruction using that mask. A disconnected new vantage with identical active cells remains a risk.
6. `gaze_native_solve.comp` evaluates reciprocal arrivals into the field tail, preserving the unknown bit. `native::gpu_arrivals` copies 16 bytes per private state into one coherent staging buffer, preferring cached memory. The CPU constructs `front::Complement` with the inverse patch measure. The existing `upload_flight_field` still builds and uploads the reader charts. No global solution or sparse coefficients participate in this readback. Warm views on this trajectory had zero misses and no chart reconstruction. All use the existing classic render pass, framebuffer and compute ray queries on the scene and region TLAS.

Each H sample uses eight bytes of scratch plus at most eight bytes in the active CSR. Reading Room stored 43,784,957 edges, about 334 MiB of live edge records. Capacity remains bounded by the configured slot count, storage range and per-cell shapes. The two photon queues together reserve 96 bytes per photon of batch capacity and are reused across batches. Warm relaxation remains two rounds, cold relaxation 64.

## Accepted and rejected probes

Times below are single diagnostic observations in ms. They are deliberately separated from the three-run benchmark. H + source + solve is the sum of GPU timestamps on V1. Projection is host wall time. Warm solve is the V2 solve timestamp alone. Differences use the named parent, and can include frequency changes, compilation, other jobs and diagnostic instrumentation. In particular, the contact probe also printed per-patch metadata. The final row has validation enabled. Use the median tables for speed claims.

The base uses the previous sample counts, R64 on workshop and R32 on reading_room. The back probe changes both the direction of H and the room budget to R64. The sky probe replaced forwarded sky with reverse scene queries. Its small gain did not justify the extra cost. Only the room had this sky control. The dev control changes the provider with the original shaders for sources and transport. The early gather probes used a single green-channel throughput on colored sharp paths. Production carries all three channels, uses the stored entry measure, and preserves the measured fallback for larger grids. The alpha probe allowed cutout traversal. Production checks the patch material itself and preserves a direct eye connection at degenerate distances.

Disabling both legacy cell masks and spot shadow culling on workshop produced pixel-identical V1 and V2 arrays. The measured legacy vis + read times changed from 5.686 to 5.872 ms and 5.769 to 6.480 ms, or +0.186 and +0.711 ms. No reader change was needed.

**workshop**

| Trial | Decision | Parent | V1 / V2 dB | Δ dB | H + source + solve | Δ ms | Projection | Δ ms | Warm solve |
|---|---|---|---|---|---|---|---|---|---|
| base | Reproduce | base | 41.6991 / 41.7398 | +0.0000 / +0.0000 | 118.329 | +0.000 | 574.639 | +0.000 | 2.950 |
| back | Keep keyed gather | base | 42.6690 / 43.0023 | +0.9699 / +1.2625 | 112.212 | -6.117 | 859.648 | +285.009 | 7.481 |
| exact | Keep clipped hit | back | 43.4335 / 43.5657 | +0.7645 / +0.5634 | 57.111 | -55.101 | 493.962 | -365.686 | 1.356 |
| tent | Keep tent lobes | exact | 43.7502 / 44.4487 | +0.3167 / +0.8830 | 120.793 | +63.682 | 756.656 | +262.694 | 16.141 |
| metal | Keep inclusive metal | tent | 44.1210 / 44.8371 | +0.3708 / +0.3884 | 104.272 | -16.521 | 559.108 | -197.548 | 1.127 |
| contact | Reject blanket contact mask | metal | 30.2880 / 29.3907 | -13.8330 / -15.4464 | 113.798 | +9.526 | 613.487 | +54.379 | 15.993 |
| dev | Device pack control | base | 41.6993 / 41.7401 | +0.0002 / +0.0003 | 119.993 | +1.664 | 413.674 | -160.965 | 40.802 |
| prodkey | RGB gather + pack check | exact | 43.2544 / 43.4041 | -0.1791 / -0.1616 | 57.791 | +0.680 | 450.720 | -43.242 | 0.887 |
| reach | Trial opaque reach + device pack | metal | 35.4428 / 34.3978 | -8.6782 / -10.4393 | 62.273 | -41.999 | 394.209 | -164.899 | 0.866 |
| close | Reject any nearby hit | reach | 35.4469 / 34.3977 | +0.0041 / -0.0001 | 62.517 | +0.244 | 501.422 | +107.213 | 1.526 |
| alpha | Keep cutout-aware reach | reach | 48.0786 / 48.0494 | +12.6358 / +13.6516 | 62.357 | +0.084 | 446.221 | +52.012 | 0.875 |
| final | Production + validation | alpha | 48.1969 / 48.1830 | +0.1183 / +0.1336 | 62.986 | +0.629 | 435.082 | -11.139 | 7.772 |

**reading_room**

| Trial | Decision | Parent | V1 / V2 dB | Δ dB | H + source + solve | Δ ms | Projection | Δ ms | Warm solve |
|---|---|---|---|---|---|---|---|---|---|
| base | Reproduce | base | 37.2884 / 39.9457 | +0.0000 / +0.0000 | 192.333 | +0.000 | 1942.766 | +0.000 | 24.894 |
| back | Keep keyed gather | base | 41.9102 / 42.5601 | +4.6218 / +2.6144 | 352.867 | +160.534 | 2631.895 | +689.129 | 57.833 |
| exact | Keep clipped hit | back | 42.2278 / 42.7727 | +0.3176 / +0.2126 | 277.866 | -75.001 | 2316.248 | -315.647 | 25.601 |
| sky | Reject backward sky | exact | 42.3522 / 42.9189 | +0.1244 / +0.1462 | 486.574 | +208.708 | 1822.662 | -493.586 | 25.316 |
| tent | Keep tent lobes | exact | 43.4749 / 46.6032 | +1.2471 / +3.8305 | 452.852 | +174.986 | 1848.268 | -467.980 | 25.598 |
| metal | Keep inclusive metal | tent | 43.4756 / 46.5863 | +0.0007 / -0.0169 | 454.751 | +1.899 | 1402.396 | -445.872 | 3.915 |
| contact | Reject blanket contact mask | metal | 42.1962 / 47.0611 | -1.2794 / +0.4748 | 335.630 | -119.121 | 1382.379 | -20.017 | 25.603 |
| dev | Device pack control | base | 37.2885 / 39.9421 | +0.0001 / -0.0036 | 186.839 | -5.494 | 1092.933 | -849.833 | 5.284 |
| reach | Trial opaque reach + device pack | metal | 46.8122 / 48.6529 | +3.3366 / +2.0666 | 310.764 | -143.987 | 1267.522 | -134.874 | 2.543 |
| close | Reject any nearby hit | reach | 42.4972 / 48.1522 | -4.3150 / -0.5007 | 309.100 | -1.664 | 1052.814 | -214.708 | 3.991 |
| alpha | Keep cutout-aware reach | reach | 46.8273 / 48.6459 | +0.0151 / -0.0070 | 312.307 | +1.543 | 1051.784 | -215.738 | 4.058 |
| final | Production + validation | alpha | 46.8370 / 48.6701 | +0.0097 / +0.0242 | 310.185 | -2.122 | 1006.701 | -45.083 | 26.267 |

### Slot allocation and arrival readback

Two validated P9 runs bracket the change from three allocations per slot to one and the preference for host-cached staging memory. The later build also splits the preparation timer. Each row compares single runs with dumps enabled. Miss time includes operator construction and all other cache setup, so these comparisons cannot isolate allocation costs. The clearest change is the time to retrieve the private arrivals. Unordered photon deposits can also change the scores across runs.

| Scene | V1 / V2 before | V1 / V2 after | Δ dB | Miss ms before → after | Δ ms | Arrival ms before → after | Δ ms |
|---|---|---|---|---|---|---|---|
| workshop | 48.19713 / 48.18309 | 48.11849 / 48.18295 | −0.07864 / −0.00014 | 1624.0563 → 1796.5852 | +172.5289 | 35.4960 → 10.7965 | −24.6995 |
| reading_room | 46.85895 / 48.66364 | 46.81288 / 48.66914 | −0.04607 / +0.00550 | 3215.7131 → 2941.8594 | −273.8537 | 74.4215 → 32.4994 | −41.9221 |

## Timing and transport measurements

All table times below are ms. Each cell is a median of three measurements. Ratios use the unrounded medians. The machine was shared. GPU 2 was a GeForce RTX 3090, 24,576 MiB, driver 610.43.03. Each load observation gives utilization percent, used MiB and SM MHz immediately before or after the process. These endpoints cannot identify every overlap. The old provider profile, diagnostic ablations and some legacy runs overlapped tests or other probes. No background time has been subtracted.

Native runs used 16 OpenMP threads with passive waiting. The two native providers ran sequentially with identical budgets, `--repeat 3` and no dumps. Each repetition creates an empty operator cache, new world and new engine, reusing the scene, Vulkan context and acceleration structures. Cold V1 includes cache misses, sources, transport, relaxation, projection, readout and submission waits. It excludes scene creation and driver initialization before `render`. A process cold start can be slower. V2 turns, V3 translates and V4 returns. The native times are frame wall times. They exclude the diagnostic readback.

The legacy GPU-hook and CPU Gaze controls each used three separate 24-thread invocations of `vk_render_gaze`. Their comparable end-to-end quantity is the sum of reported `solve_from + hand_to_read + upload + vis+read` for each view, followed by the median. `solve_from` already includes measurement, region, sources and lighting. Legacy timing excludes startup and output writing. The first GPU invocation also produced the reference dumps. It can include diagnostic overhead. These ratios compare different estimators on the same camera trajectory. They do not measure isolated kernel throughput or an implementation-independent hardware advantage.

The old profile uses the diagnostic build before device packing. Its P9 build includes the public builder and exit export. The old download timer covers explicit row pointers, columns and RGB values. The earlier API also materializes passage internally during build. Old CPU packing includes geometry and the sparse expansion. Old upload measures the per-cell operator uploads. In the new path, zeros in those columns mean the corresponding coefficient operations have been removed. Device pack includes buffer allocation, batched geometry transfer and the pack dispatch. The P9 build breakdown separates formula preparation, layout packing and the remaining allocation, GPU measurement, submit and metadata costs. Other miss costs include the initial subset and contact cuts, storage lifetimes, cache installation and graph allocation. Flight charts and upload include the reader's CPU chart construction. Independent medians need not sum exactly.

| Scene | Provider | V1 samples | Median V1 | Median V2 | Median V3 | Median V4 | Load before → after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | cpu | 1,198.31 / 990.27 / 982.38 | 990.27 | 3.82 | 3.84 | 3.95 | 0/6/1020 → 0/6/495 |
| enclosure | gpu | 520.74 / 318.26 / 329.07 | 329.07 | 3.89 | 3.73 | 3.77 | 0/6/1920 → 0/6/1695 |
| blog_spheres | cpu | 1,636.44 / 1,541.65 / 1,821.62 | 1,636.44 | 5.53 | 5.57 | 5.61 | 0/6/495 → 14/6/1695 |
| blog_spheres | gpu | 703.44 / 469.45 / 459.01 | 469.45 | 5.51 | 5.79 | 5.54 | 0/6/1695 → 0/6/1245 |
| workshop | cpu | 11,142.52 / 11,071.02 / 10,830.31 | 11,071.02 | 9.47 | 9.74 | 9.51 | 0/6/1140 → 0/6/1695 |
| workshop | gpu | 1,854.53 / 1,308.97 / 1,281.86 | 1,308.97 | 8.71 | 8.70 | 8.69 | 8/6/1935 → 39/6/1920 |
| reading_room | cpu | 16,292.50 / 15,952.33 / 15,770.50 | 15,952.33 | 7.86 | 8.07 | 7.99 | 0/6/1695 → 0/6/1020 |
| reading_room | gpu | 3,825.57 / 2,815.29 / 2,854.85 | 2,854.85 | 8.01 | 7.87 | 7.94 | 39/6/1920 → 0/6/1920 |

### Legacy comparisons

| Scene | View | CPU provider | P9 | Cold or warm provider ratio | Legacy GPU hook | GPU hook / P9 | Legacy CPU | Legacy CPU / P9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 1 | 990.27 | 329.07 | 3.01× | 1,697.04 | 5.16× | 1,535.00 | 4.66× |
| enclosure | 2 | 3.82 | 3.89 | 0.98× | 384.50 | 98.94× | 472.43 | 121.56× |
| enclosure | 3 | 3.84 | 3.73 | 1.03× | 577.94 | 154.99× | 515.79 | 138.33× |
| enclosure | 4 | 3.95 | 3.77 | 1.05× | 710.89 | 188.32× | 481.54 | 127.56× |
| blog_spheres | 1 | 1,636.44 | 469.45 | 3.49× | 3,725.81 | 7.94× | 3,106.50 | 6.62× |
| blog_spheres | 2 | 5.53 | 5.51 | 1.00× | 1,166.41 | 211.60× | 1,256.93 | 228.02× |
| blog_spheres | 3 | 5.57 | 5.79 | 0.96× | 1,120.15 | 193.42× | 1,338.06 | 231.05× |
| blog_spheres | 4 | 5.61 | 5.54 | 1.01× | 1,101.85 | 199.05× | 1,308.63 | 236.41× |
| workshop | 1 | 11,071.02 | 1,308.97 | 8.46× | 17,349.14 | 13.25× | 27,412.42 | 20.94× |
| workshop | 2 | 9.47 | 8.71 | 1.09× | 3,591.11 | 412.40× | 6,723.22 | 772.08× |
| workshop | 3 | 9.74 | 8.70 | 1.12× | 3,427.55 | 394.02× | 5,006.61 | 575.54× |
| workshop | 4 | 9.51 | 8.69 | 1.09× | 3,200.19 | 368.35× | 5,170.50 | 595.13× |
| reading_room | 1 | 15,952.33 | 2,854.85 | 5.59× | 26,424.09 | 9.26× | 27,079.95 | 9.49× |
| reading_room | 2 | 7.86 | 8.01 | 0.98× | 6,468.10 | 807.72× | 10,078.23 | 1,258.55× |
| reading_room | 3 | 8.07 | 7.87 | 1.02× | 6,116.01 | 776.65× | 9,586.89 | 1,217.40× |
| reading_room | 4 | 7.99 | 7.94 | 1.01× | 5,043.48 | 635.08× | 7,917.81 | 997.02× |

### Cold miss and projection profile

| Scene | Path | V1 | Miss | P9 build | Coefficient download | Host packing | Per-cell upload | Geometry | Device pack | Projection | Arrival handoff | Flight charts and upload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | final | 329.07 | 154.66 | 103.96 | 0 | 0 | 0 | 9.75 | 10.49 | 109.45 | 1.22 | 108.22 |
| blog_spheres | final | 469.45 | 249.47 | 157.84 | 0 | 0 | 0 | 20.38 | 18.32 | 148.94 | 2.54 | 146.38 |
| workshop | old | 4,091.55 | 3,124.85 | 917.56 | 1,282.93 | 149.94 | 142.26 | — | — | 713.28 | 104.67 | 594.54 |
| workshop | final | 1,308.97 | 862.94 | 599.09 | 0 | 0 | 0 | 19.13 | 37.84 | 337.57 | 8.65 | 328.92 |
| reading_room | old | 11,086.52 | 8,669.42 | 1,947.17 | 2,566.18 | 852.59 | 593.81 | — | — | 1,936.14 | 405.82 | 1,503.86 |
| reading_room | final | 2,854.85 | 1,622.98 | 1,074.73 | 0 | 0 | 0 | 39.03 | 77.00 | 848.58 | 20.26 | 828.42 |

| Scene | Bind | P9 layout | Device setup and measurement | Other miss costs | H | Sources | Cold solve | Warm solve V2 / V3 / V4 | Warm read V2 / V3 / V4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 33.87 | 18.00 | 52.20 | 31.29 | 0.93 | 0.66 | 7.29 | 0.26 / 0.26 / 0.26 | 0.81 / 0.81 / 0.81 |
| blog_spheres | 38.18 | 44.14 | 75.55 | 52.58 | 15.66 | 3.92 | 10.38 | 0.45 / 0.44 / 0.44 | 2.23 / 2.40 / 2.26 |
| workshop | 43.68 | 240.23 | 315.66 | 217.23 | 21.93 | 17.13 | 24.56 | 0.90 / 0.91 / 0.92 | 4.97 / 5.07 / 4.90 |
| reading_room | 121.77 | 349.98 | 607.61 | 433.51 | 55.99 | 180.85 | 71.71 | 2.54 / 2.44 / 2.44 | 2.50 / 2.56 / 2.49 |

### P9 transport and local column checks

The scalar count covers one diagnostic frame including the scattered entries. The transport counters are from the first undumped P9 run. Column maxima are over the three timed runs.

| Scene | Active | Edges | First / later hits | Landed | Truncated | Max P9 column | Max CPU column | Scalars per frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 12 | 2050048 | 1048576 / 343 | 0 | 0 | 1.0000011 | 1.0 | 6681018 |
| blog_spheres | 11 | 2950123 | 479490 / 51816 | 44791 | 7 | 1.000002 | 1.0 | 6912960 |
| workshop | 36 | 9793113 | 563761 / 20054 | 455746 | 1009 | 1.0000054 | 1.0000002 | 8835555 |
| reading_room | 172 | 43784957 | 7431466 / 6878 | 11576718 | 0 | 1.0000039 | 1.0 | 16744764 |

### Earlier timing control

The first complete three-run matrix preceded the CPU mask change. It measured P9 cold V1 at 1,613.83 ms for workshop and 2,955.94 ms for reading_room. Their CPU-built controls took 14,055.17 and 17,901.38 ms, giving 8.71× and 6.06× respectively. P9 warm V2 / V3 / V4 medians were 8.58 / 8.62 / 8.53 and 7.75 / 7.73 / 7.88 ms. The main tables use the repeated matrix after both providers shared the mask. CPU preparation and GPU clocks vary across runs.

Compared with the earlier published 3.29 s and 8.83 s P9 baselines, the final medians save 1.98 and 5.98 s on the two scenes. The old-profile rows above are independent remeasurements under the current load, so their absolute times differ from the published values. The change in build time also includes removal of the public passage export. The device pack result cannot be attributed to bus bandwidth alone.

## Validation receipt

The Release build used GCC 11 under the project flags `-Wall -Wextra -Wpedantic -Wno-missing-field-initializers`. No compiler warnings. All nine native compute shaders and one vertex shader passed optimized Vulkan 1.3 compilation and standalone SPIR-V validation. The backend scan followed 8,535 includes across 368 files with zero violations. CTest passed 61/61 in 169.41 s. The scene runs are separate from CTest.

The final logs recorded `Inserted device layer "VK_LAYER_KHRONOS_validation"`, `Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` and `Unloading layer library libVkLayer_khronos_validation.so` once each per process. The selected driver line named the NVIDIA GeForce RTX 3090. The SDK status line containing `WARNING-CreateInstance-status-message` is a validation information record. The earlier loader also warned about the older implicit Mesa selector. Final runs disabled that unrelated selector with `NODEVICE_SELECT=1`. All eight full trajectories exited successfully with validation enabled, zero validation errors or warnings, zero synchronization hazards, zero VUID failures and zero leaked-object reports.

| Scene | Provider | V1 / V2 dB | V3 / V4 dB | V1 / V2 p99 RMS | V1 / V2 peak RMS | Peak column | Invalid samples |
|---|---|---|---|---|---|---|---|
| enclosure | gpu | 51.95528 / 52.06083 | 50.94534 / 51.94451 | 0.00805 / 0.00848 | 0.1017 / 0.1350 | 1.0000011 | 0 |
| enclosure | cpu | 52.34645 / 52.62803 | 51.29457 / 52.34645 | 0.00787 / 0.00788 | 0.1021 / 0.1351 | 1.0000000 | 0 |
| blog_spheres | gpu | 54.64822 / 55.93253 | 51.55744 / 54.64822 | 0.00602 / 0.00590 | 0.1415 / 0.2437 | 1.0000020 | 0 |
| blog_spheres | cpu | 54.68607 / 55.87408 | 51.59292 / 54.68607 | 0.00591 / 0.00578 | 0.1415 / 0.2437 | 1.0000000 | 0 |
| workshop | gpu | 48.19694 / 48.18300 | 46.07322 / 48.11852 | 0.00789 / 0.00802 | 0.5499 / 0.5508 | 1.0000054 | 0 |
| workshop | cpu | 45.36999 / 45.70220 | 44.15605 / 45.36999 | 0.01236 / 0.01258 | 0.5511 / 0.5520 | 1.0000002 | 0 |
| reading_room | gpu | 46.83705 / 48.67012 | 47.17087 / 46.83457 | 0.01245 / 0.00977 | 0.6092 / 0.6648 | 1.0000039 | 0 |
| reading_room | cpu | 46.53773 / 46.88728 | 45.86644 / 46.54875 | 0.01336 / 0.01354 | 0.6073 / 0.6631 | 1.0000000 | 0 |

Across all four views of each scene, each provider passed checks on **156,697,188** scalar values from linear RGB, x/y/z/p and scattered entry RGB, with zero NaN, infinity or negative values. Every open flag was binary and its extent matched the private count. A local row sum can exceed one. For instance the CPU provider reports super-unit rows on the two complex scenes. The GPU path reports no row audit. The measured local column maximum is the passivity check.

The CPU provider's extra translated Workshop view falls below 45 dB. The required V1 and V2 pairs pass with both providers. P9 uses clipped lookup, while the CPU-built path locates lamp hits by the support grid. The two providers also differ in how they identify surface sides. To recover a face on the CPU-built path, the provider compares each local support to the oriented boundary plane within the configured tolerance. The transport pass preserves fully perforated cells. It writes the mask to the fourth component of p, which is already copied for CPU projection. These control changes do not require extra CPU field reads.

| CPU mask change | V1 / V2 before | V1 / V2 after | Δ dB | V1 H + source + solve before → after | Δ ms | Projection before → after | Δ ms |
|---|---|---|---|---|---|---|---|
| enclosure | 51.36084 / 51.50415 | 52.34645 / 52.62803 | 0.98561 / 1.12388 | 8.591 → 9.064 | +0.473 | 231.009 → 145.084 | -85.925 |
| blog_spheres | 54.15472 / 54.48656 | 54.68607 / 55.87408 | 0.53135 / 1.38752 | 149.278 → 112.996 | -36.282 | 275.755 → 217.701 | -58.054 |
| workshop | 42.59332 / 43.35218 | 45.36999 / 45.70220 | 2.77667 / 2.35002 | 301.456 → 354.808 | +53.352 | 785.155 → 717.163 | -67.992 |
| reading_room | 43.30276 / 45.28212 | 46.53773 / 46.88728 | 3.23497 / 1.60516 | 405.794 → 406.572 | +0.778 | 1879.292 → 1976.690 | +97.398 |

These control deltas come from individual validated dump runs. Validation, power state and competing CPU work can dominate the stage times.

### Eviction and re-entry

An additional validated reading_room process ran at capacity 172 with R8 and 524,288 photons in one batch. It used the default camera followed by the three keys below. It also returned zero validation errors, hazards or object leaks. No hit fraction is defined for the empty view.

| Camera | Active | Hits | Misses | Edges | Rounds |
|---|---|---|---|---|---|
| Initial | 172 | 0 | 172 | 5473227 | 64 |
| `-1.45,1.3,-3.0,-1.45,1,-4.8,55,v` | 104 | 99 | 5 | 2964666 | 64 |
| `0,12,0,1,16,1,45,v` | 0 | 0 | 0 | 0 | 2 |
| `2.6,1.5,2.2,-2,1,-2.4,55,v` | 172 | 167 | 5 | 5473227 | 64 |

## Inspection and limits

I inspected side-by-side PNGs from the floating-point output and 8× absolute sRGB differences. For the hard scenes I also inspected 260 × 120 pixel crops, showing baseline, reference, new output and difference at the same coordinates. The crop coordinates use zero-based array order. No images or binary traces are committed.

- Workshop V1 and V2 show consistent wall tone around the pegboard, the shelf, the floor junction and the stool. At (864,537) the bright tool still differs. Near (1140,540) the jar highlights and the top of a small stack differ. The peak error of individual pixels can stay large even when the walls dominate the aggregate improvement.
- Reading Room V1 at (709,670) shows a substantial reduction in the narrow doorway and wall-edge band. Around (345,650) the lamp's needle highlights remain noisy in both images. At (1380,660) the tops of a few book spines still differ. V2 retains a thin highlight near the right image boundary. The 99th percentile of per-pixel RMS error is much smaller than the peak.
- Enclosure retains the sphere silhouette and diffuse contact shadow, with low-amplitude differences inside the box. Blog Spheres retains the reflected scene and transmitted background, with residuals at sphere edges and floor contacts.

Passivity, finite values and full-frame PSNR establish distinct properties. Exterior flux is still present on unqueried entries. The sky-only probe does not separate individual lamp paths in the legacy reference. The reader still runs on an approximation of the demanded surface states. Remaining point errors, limited continuation depth and stochastic variation preclude a bit-exact or unbiased rendering claim. The performance results apply to these static scenes, this fixed residency budget and these views. Wider camera motion can cause new projection work.

## Reproduction

Use Vulkan SDK 1.4.321 with its bin, libraries and explicit layers on the search paths. Select the installed NVIDIA ICD. The device index refers to the resulting NVIDIA enumeration. Run these Bash blocks from the worktree root. The `views` file has scene, photons per batch, batch count and the three subsequent camera keys. The first view is the built-in camera.

```bash
set -eu
B=cpp/out/build
S=cpp/shaders/vulkan
D=cpp/out/p12/reproduce
mkdir -p "$D/sync" "$D/ref" "$D/control" "$D/cpu" "$D/gpu"
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 NODEVICE_SELECT=1
cmake -S cpp -B "$B" -G Ninja -DCMAKE_CXX_COMPILER=g++-11 -DCMAKE_BUILD_TYPE=Release \
  -DBOLT_WITH_VULKAN=ON -DBOLT_RESEARCH_FP64=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$B" -j8
python3 tools/backend_includes.py
OMP_NUM_THREADS=4 ctest --test-dir "$B" --output-on-failure -j6
for src in "$S"/gaze_native_*.comp "$S"/gaze_native_*.vert
do
  spv="$D/$(basename "$src").spv"
  glslc --target-env=vulkan1.3 -O -I "$S" "$src" -o "$spv"
  spirv-val --target-env vulkan1.3 "$spv"
done
cat >"$D/sync/vk_layer_settings.txt" <<'SETTINGS'
khronos_validation.enables = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
khronos_validation.report_flags = info,warn,error
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
khronos_validation.log_filename = stdout
khronos_validation.validate_sync = true
SETTINGS
cat >"$D/views" <<'VIEWS'
enclosure 1048576 1 0,.85,2.05,.45,.48,-.3,40,v .32,.85,1.7,.15,.5,-.35,40,v 0,.85,2.05,0,.4,-.3,40,v
blog_spheres 524288 1 0,1.15,2.5,.5,.52,-.4,42,v -.35,1.05,2.15,0,.45,-.4,42,v 0,1.15,2.5,0,.45,-.4,42,v
workshop 1048576 1 1.9,1.7,1.75,-1.7,1,-.7,55,v 1.3,1.6,1.4,-1.2,1,-1.55,55,v 1.9,1.7,1.75,-.8,.9,-1.6,55,v
reading_room 2097152 16 2.6,1.5,2.2,-2.6,1,.1,55,v 1.7,1.5,1.6,-1.8,1,-2.4,55,v 2.6,1.5,2.2,-2,1,-2.4,55,v
VIEWS
```

The commands explicitly set R64. The app defaults were left intact. Both paths use n=8, K=4, order zero, stream 11, three frontier waves, capacity 192, crossing limit 12 and cold / warm rounds 64 / 2. The P9 provider must log `provider=gpu fallback=0`. Reference view suffixes are empty, `_v1`, `_v2`, `_v3`. Native suffixes start at `_v1`.

```bash
while read -r scene photons batches a b c
do
  cameras=(--then-cam "$a" --then-cam "$b" --then-cam "$c")
  for i in 1 2 3
  do
    out=(--out "$D/control")
    if [[ "$i" == 1 ]]
    then
      out=(--out "$D/ref" --dump-gaze)
    fi
    OMP_NUM_THREADS=24 "$B/vk_render_gaze" --device 2 --g 1 --bench-iters 1 \
      "${cameras[@]}" "${out[@]}" "$scene" 1920 1080 >"$D/$scene.hook.$i" 2>&1
    OMP_NUM_THREADS=24 "$B/vk_render_gaze" --device 2 --g 1 --bench-iters 1 --cpu-gaze \
      "${cameras[@]}" --out "$D/control" "$scene" 1920 1080 >"$D/$scene.legacy.$i" 2>&1
  done
  for provider in gpu cpu
  do
    args=(--device 2 --provider "$provider" --transport 64 --photons "$photons" --source-batches "$batches" "${cameras[@]}")
    log="$D/$scene.$provider.validation"
    VK_LOADER_DEBUG=layer VK_LAYER_SETTINGS_PATH="$PWD/$D/sync" \
      VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT \
      "$B/vk_gaze_native" "${args[@]}" --validation --dump "$D/$provider" "$scene" 1920 1080 >"$log" 2>&1
    grep -F 'Inserted device layer "VK_LAYER_KHRONOS_validation"' "$log"
    grep -F 'Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT' "$log"
    grep -F 'Unloading layer library libVkLayer_khronos_validation.so' "$log"
    if grep -Ei 'Validation (Error|Warning)|VUID-|SYNC-HAZARD|leaked|object leak' "$log"
    then
      exit 1
    fi
    "$B/vk_gaze_native" "${args[@]}" --repeat 3 "$scene" 1920 1080 >"$D/$scene.$provider.timing" 2>&1
  done
done <"$D/views"
```

```bash
python3 - "$D" <<'PY'
from pathlib import Path
import re, sys
import numpy as np
d = Path(sys.argv[1])
def srgb(a):
    a = np.clip(a.astype(np.float64), 0, 1)
    return np.where(a <= .0031308, 12.92*a, 1.055*a**(1/2.4)-.055)
for line in (d/'views').read_text().splitlines():
    scene = line.split()[0]
    for provider in ('gpu', 'cpu'):
        log = (d/f'{scene}.{provider}.validation').read_text()
        cols = [float(v) for v in re.findall(r' column=(\S+)',log)]
        assert len(cols)==4 and min(cols)>=0 and max(cols)<=1.0001
        for v in range(1,5):
            suffix = '' if v==1 else f'_v{v-1}'
            ref = np.load(d/'ref'/f'{scene}_vk_gaze{suffix}.npy')
            stem = d/provider/f'{scene}_v{v}'
            for tag in ('_light','_scattered',''):
                image = np.load(str(stem)+tag+'.npy')
                assert np.isfinite(image).all() and image.min()>=0
            mse = ((srgb(ref)-srgb(image))**2).mean()
            db = -10*np.log10(mse)
            print(scene, provider, v, db)
            if v<=2:
                assert db>=45
PY
```

For the diagnostic joins, read `_shape` as per-cell triples (ID, n, m). Slice `_light` into (x, y, z, p) of lengths (n, n, n, m), each RGB. `_faces` and `_scattered` use n entries per cell, `_open` uses m and `_visibility` is the raster ID plane. Match by cell ID, then by the original local entry order. Use the reference's `_layout`, `_cells`, `_apart`, `_ports` and `_faces` dumps. No references, cached weights, trial shader variants or machine-local build outputs belong in version control.

## Diagnostic appendix

The ranking uses the original native frame against the same legacy image. Each pixel's squared sRGB error is assigned to the rasterized cell ID, then summed. Tables show the ten largest cell contributions plus any additional cells that own a top-ten pixel. SSE is the percentage of total squared error. Pixel scores are RMS over the three channels. Pixel ties are retained. The before and after columns use the same coordinates. The ten worst pixels can belong to different cells than the ten highest total errors.

L denotes legacy, B the reproduced baseline and F the final P9 provider. `Asked / n` counts legacy entry requests from `_ports` against all native bins in the cell or face. All listed cells were native-resident. Native traces all n bins. Its previous chart construction sent zero unknown flags. `Open L / F / m` counts unknown arriving states in the legacy layout and the new `_open` dump out of m states. An open state is excluded from reconstruction. It is distinct from a ray escaping to the sky.

The dominant receiving face maximizes the absolute RGB difference in x summed across its entries. Per-face figures are sums of linear flux over RGB and entries. `D+T` is the sum of legacy direct and turned histories or native x minus its scattered part. S denotes scattered input, from the last legacy `_apart` history or native `_scattered`. Analytic hits can land directly in private states. `Sky B` isolates x minus scattered input for an environment-only diagnostic launch with the original light-selection PDF and sample indices. The same static source applies to both views. Workshop has area and spot lights and no sky. Full face breakdowns for the principal receivers follow V1. On each dominant face the reported square maximizes the absolute L versus B difference in scattered flux, with the first index winning ties. The detailed 16-square sequences also show how many asks landed in each direction. The mask, face and square are properties of the support or transport bin. A final pixel can integrate several of them.

### workshop

**V1**

| Cell | SSE % | Asked / n | Open L / F / m | Dominant face | Sky B | D+T L / B | S L / B / F | Bin | S bin L / B / F |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 26.571 | 4064 / 8944 | 4864 / 5120 / 9200 | 3 | 0 | 26.65 / 26.4 | 17.55 / 17.01 / 17.37 | 15 | 0.9551 / 0.8785 / 0.9338 |
| 2 | 25.920 | 2784 / 4512 | 1728 / 1712 / 4512 | 5 | 0 | 7.217 / 6.753 | 16.46 / 16.26 / 16.17 | 8 | 1.339 / 1.222 / 1.314 |
| 4 | 12.645 | 832 / 2464 | 1632 / 1632 / 2464 | 1 | 0 | 9.692 / 8.618 | 13.9 / 13.41 / 14.11 | 15 | 1.342 / 1.165 / 1.394 |
| 16 | 7.074 | 1862 / 1952 | 112 / 0 / 3904 | 5 | 0 | 1.204 / 1.235 | 3.858 / 4.276 / 3.891 | 14 | 0.729 / 0.9598 / 0.7343 |
| 7 | 4.881 | 358 / 1616 | 488 / 112 / 832 | 2 | 0 | 0 / 0 | 0 / 0.1928 / 0.07565 | 5 | 0 / 0.01714 / 0.005231 |
| 1 | 3.522 | 1296 / 3312 | 122 / 122 / 203 | 2 | 0 | 0 / 0 | 26.75 / 26.22 / 26.39 | 13 | 1.446 / 1.228 / 1.315 |
| 11 | 3.124 | 2142 / 4832 | 1683 / 864 / 4512 | 0 | 0 | 0.003647 / 0.004004 | 0 / 0.1994 / 0.2324 | 11 | 0 / 0.03287 / 0.03508 |
| 17 | 2.056 | 3408 / 9440 | 6032 / 5072 / 9440 | 2 | 0 | 2.359 / 3.347 | 0.7811 / 0.6637 / 0.7199 | 12 | 0.08464 / 0.05914 / 0.07028 |
| 33 | 2.001 | 2504 / 2800 | 0 / 384 / 14528 | 2 | 0 | 0 / 0 | 0.4708 / 1.218 / 0.5382 | 10 | 0.04295 / 0.1342 / 0.03937 |
| 32 | 1.808 | 2443 / 2752 | 5 / 320 / 14464 | 2 | 0 | 0 / 0 | 0.4843 / 0.9241 / 0.5567 | 6 | 0.03659 / 0.09758 / 0.0352 |
| 8 | 1.734 | 0 / 1184 | 981 / 288 / 992 | 3 | 0 | 0.009733 / 0.005523 | 0 / 0 / 0.01671 | 0 | 0 / 0 / 0.000795 |

| x | y | Cell | RMS before | RMS after |
|---|---|---|---|---|
| 864 | 537 | 8 | 0.52839 | 0.54991 |
| 863 | 537 | 8 | 0.52775 | 0.54927 |
| 862 | 537 | 8 | 0.52686 | 0.54837 |
| 861 | 537 | 8 | 0.52600 | 0.54749 |
| 860 | 537 | 8 | 0.52532 | 0.54681 |
| 859 | 537 | 8 | 0.52441 | 0.54589 |
| 858 | 537 | 8 | 0.52351 | 0.54498 |
| 857 | 537 | 8 | 0.51061 | 0.53212 |
| 842 | 530 | 7 | 0.50860 | 0.45522 |
| 844 | 530 | 7 | 0.48616 | 0.42281 |

| Cell | Face | Series | 16 squares in row-major order |
|---|---|---|---|
| 0 | 3 | Asked | 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254 |
| 0 | 3 | S L | 1.281, 1.498, 1.443, 1.116, 0.9713, 1.14, 1.224, 1.02, 0.8921, 1.067, 1.18, 0.936, 0.8653, 0.9628, 0.9962, 0.9551 |
| 0 | 3 | S B | 1.224, 1.451, 1.412, 1.119, 0.9578, 1.115, 1.194, 0.9526, 0.8812, 1.033, 1.138, 0.9059, 0.8288, 0.9346, 0.981, 0.8785 |
| 0 | 3 | S F | 1.293, 1.464, 1.403, 1.099, 0.9792, 1.132, 1.199, 1.012, 0.9076, 1.068, 1.17, 0.9192, 0.8514, 0.9407, 0.9978, 0.9338 |
| 2 | 5 | Asked | 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174 |
| 2 | 5 | S L | 0.9483, 0.9136, 0.8565, 0.8495, 1.014, 0.7987, 0.6732, 0.687, 1.339, 1.047, 0.868, 0.7811, 1.442, 1.491, 1.315, 1.431 |
| 2 | 5 | S B | 0.9374, 0.9217, 0.8471, 0.844, 0.9984, 0.8243, 0.6749, 0.6341, 1.222, 1.012, 0.9014, 0.7907, 1.457, 1.427, 1.431, 1.34 |
| 2 | 5 | S F | 0.9163, 0.8866, 0.833, 0.8261, 0.9772, 0.7863, 0.6622, 0.6365, 1.314, 1.027, 0.8632, 0.7873, 1.512, 1.451, 1.325, 1.366 |
| 16 | 5 | Asked | 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32 |
| 16 | 5 | S L | 0.1061, 0.1174, 0.1268, 0.1056, 0.1517, 0.08318, 0.05528, 0.07038, 0.1658, 0.103, 0.07982, 0.1179, 0.5568, 0.7788, 0.729, 0.5103 |
| 16 | 5 | S B | 0.108, 0.1191, 0.1241, 0.09938, 0.1464, 0.08921, 0.05647, 0.0608, 0.1727, 0.1056, 0.09542, 0.1074, 0.5867, 0.9169, 0.9598, 0.5277 |
| 16 | 5 | S F | 0.1017, 0.1171, 0.127, 0.106, 0.1484, 0.08262, 0.05521, 0.06991, 0.1726, 0.103, 0.08183, 0.1067, 0.6091, 0.7732, 0.7343, 0.5027 |

| Cell | Face | Asked / n | Sky B | D+T L / B | S L / B / F |
|---|---|---|---|---|---|
| 0 | 0 | 0 / 96 | 0 | 0 / 0 | 0 / 0 / 0 |
| 0 | 1 | 0 / 96 | 0 | 0 / 0 | 0 / 0 / 0 |
| 0 | 2 | 0 / 768 | 0 | 0 / 0 | 0 / 0 / 0 |
| 0 | 3 | 4064 / 7728 | 0 | 26.65 / 26.4 | 17.55 / 17.01 / 17.37 |
| 0 | 4 | 0 / 128 | 0 | 0 / 0 | 0 / 0 / 0 |
| 0 | 5 | 0 / 128 | 0 | 0 / 0 | 0 / 0 / 0 |
| 2 | 0 | 0 / 80 | 0 | 0 / 0 | 0 / 0 / 0 |
| 2 | 1 | 0 / 80 | 0 | 0 / 0 | 0 / 0 / 0 |
| 2 | 2 | 0 / 192 | 0 | 0 / 0 | 0 / 0.0004322 / 0.0002127 |
| 2 | 3 | 0 / 192 | 0 | 0 / 0 | 0 / 0.002397 / 0 |
| 2 | 4 | 0 / 640 | 0 | 0 / 0 | 0 / 0 / 0 |
| 2 | 5 | 2784 / 3328 | 0 | 7.217 / 6.753 | 16.46 / 16.26 / 16.17 |
| 4 | 0 | 0 / 768 | 0 | 0 / 0 | 0 / 0 / 0 |
| 4 | 1 | 832 / 992 | 0 | 9.692 / 8.618 | 13.9 / 13.41 / 14.11 |
| 4 | 2 | 0 / 192 | 0 | 0 / 0 | 0 / 0.0004737 / 0.0003672 |
| 4 | 3 | 0 / 192 | 0 | 0 / 0 | 0 / 0.0004025 / 0 |
| 4 | 4 | 0 / 160 | 0 | 0 / 0 | 0 / 0.0002683 / 0 |
| 4 | 5 | 0 / 160 | 0 | 0 / 0 | 0 / 0.0004296 / 5.278e-05 |

**V2**

| Cell | SSE % | Asked / n | Open L / F / m | Dominant face | Sky B | D+T L / B | S L / B / F | Bin | S bin L / B / F |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 23.757 | 4544 / 8944 | 4384 / 5120 / 9200 | 3 | 0 | 26.6 / 26.4 | 17.56 / 17.01 / 17.37 | 15 | 0.9589 / 0.8785 / 0.9338 |
| 4 | 15.853 | 832 / 2464 | 1632 / 1632 / 2464 | 1 | 0 | 9.683 / 8.618 | 13.89 / 13.41 / 14.11 | 15 | 1.363 / 1.165 / 1.394 |
| 2 | 15.632 | 2768 / 4512 | 1744 / 1712 / 4512 | 5 | 0 | 7.185 / 6.753 | 16.51 / 16.26 / 16.17 | 15 | 1.482 / 1.34 / 1.366 |
| 16 | 9.950 | 1845 / 1952 | 130 / 0 / 3904 | 5 | 0 | 1.203 / 1.235 | 3.873 / 4.276 / 3.891 | 14 | 0.7301 / 0.9598 / 0.7343 |
| 1 | 8.067 | 1296 / 3312 | 122 / 122 / 203 | 2 | 0 | 0.01764 / 0 | 26.66 / 26.22 / 26.39 | 13 | 1.447 / 1.228 / 1.315 |
| 3 | 4.840 | 640 / 2080 | 1440 / 1440 / 2080 | 4 | 0 | 14.85 / 14.79 | 16.68 / 16.03 / 16.59 | 11 | 0.9888 / 0.8268 / 0.916 |
| 7 | 4.800 | 359 / 1616 | 485 / 112 / 832 | 2 | 0 | 0 / 0 | 0 / 0.1928 / 0.07565 | 5 | 0 / 0.01714 / 0.005231 |
| 11 | 4.350 | 2142 / 4832 | 1683 / 864 / 4512 | 0 | 0 | 0.003606 / 0.004004 | 0 / 0.1994 / 0.2324 | 11 | 0 / 0.03287 / 0.03508 |
| 33 | 2.359 | 2497 / 2800 | 0 / 384 / 14528 | 2 | 0 | 0 / 0 | 0.4638 / 1.218 / 0.5382 | 10 | 0.04307 / 0.1342 / 0.03937 |
| 8 | 1.997 | 0 / 1184 | 981 / 288 / 992 | 3 | 0 | 0.01142 / 0.005523 | 0 / 0 / 0.01671 | 0 | 0 / 0 / 0.000795 |

| x | y | Cell | RMS before | RMS after |
|---|---|---|---|---|
| 1168 | 566 | 8 | 0.52925 | 0.55079 |
| 1167 | 566 | 8 | 0.52809 | 0.54961 |
| 1167 | 565 | 8 | 0.52770 | 0.54922 |
| 1166 | 566 | 8 | 0.52740 | 0.54892 |
| 1166 | 565 | 8 | 0.52676 | 0.54827 |
| 1165 | 565 | 8 | 0.52631 | 0.54781 |
| 1164 | 565 | 8 | 0.52518 | 0.54667 |
| 1163 | 565 | 8 | 0.52489 | 0.54638 |
| 1162 | 565 | 8 | 0.52368 | 0.54515 |
| 1161 | 565 | 8 | 0.52342 | 0.54488 |

| Cell | Face | Series | 16 squares in row-major order |
|---|---|---|---|
| 0 | 3 | Asked | 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284 |
| 0 | 3 | S L | 1.284, 1.499, 1.444, 1.12, 0.9715, 1.137, 1.222, 1.018, 0.8942, 1.067, 1.178, 0.9356, 0.8669, 0.968, 0.9943, 0.9589 |
| 0 | 3 | S B | 1.224, 1.451, 1.412, 1.119, 0.9578, 1.115, 1.194, 0.9526, 0.8812, 1.033, 1.138, 0.9059, 0.8288, 0.9346, 0.981, 0.8785 |
| 0 | 3 | S F | 1.293, 1.464, 1.403, 1.099, 0.9792, 1.132, 1.199, 1.012, 0.9076, 1.068, 1.17, 0.9192, 0.8514, 0.9407, 0.9978, 0.9338 |
| 2 | 5 | Asked | 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173 |
| 2 | 5 | S L | 0.946, 0.9116, 0.8531, 0.8463, 1.018, 0.7991, 0.6709, 0.6953, 1.324, 1.048, 0.8658, 0.8085, 1.435, 1.487, 1.32, 1.482 |
| 2 | 5 | S B | 0.9374, 0.9217, 0.8471, 0.844, 0.9984, 0.8243, 0.6749, 0.6341, 1.222, 1.012, 0.9014, 0.7907, 1.457, 1.427, 1.431, 1.34 |
| 2 | 5 | S F | 0.9163, 0.8866, 0.833, 0.8261, 0.9772, 0.7863, 0.6622, 0.6365, 1.314, 1.027, 0.8632, 0.7873, 1.512, 1.451, 1.325, 1.366 |
| 16 | 5 | Asked | 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32 |
| 16 | 5 | S L | 0.1061, 0.1167, 0.1251, 0.105, 0.1518, 0.08341, 0.05516, 0.07039, 0.1658, 0.1032, 0.0798, 0.1197, 0.5567, 0.775, 0.7301, 0.529 |
| 16 | 5 | S B | 0.108, 0.1191, 0.1241, 0.09938, 0.1464, 0.08921, 0.05647, 0.0608, 0.1727, 0.1056, 0.09542, 0.1074, 0.5867, 0.9169, 0.9598, 0.5277 |
| 16 | 5 | S F | 0.1017, 0.1171, 0.127, 0.106, 0.1484, 0.08262, 0.05521, 0.06991, 0.1726, 0.103, 0.08183, 0.1067, 0.6091, 0.7732, 0.7343, 0.5027 |

### reading_room

**V1**

| Cell | SSE % | Asked / n | Open L / F / m | Dominant face | Sky B | D+T L / B | S L / B / F | Bin | S bin L / B / F |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 15.276 | 1472 / 4656 | 199 / 199 / 291 | 4 | 10.91 | 0 / 10.91 | 0.07648 / 3.469 / 3.466 | 3 | 0.008753 / 0.3529 / 0.3553 |
| 0 | 6.161 | 7232 / 13136 | 5568 / 5952 / 12880 | 2 | 65.51 | 0 / 65.51 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 89 | 4.249 | 768 / 3808 | 3040 / 3008 / 3808 | 5 | 0.0006543 | 0.001295 / 0.0006543 | 0.002709 / 0.01296 / 0.002905 | 11 | 0.0005347 / 0.01197 / 0.0006054 |
| 27 | 3.787 | 3856 / 8032 | 4176 / 4448 / 8032 | 2 | 0.0005268 | 0 / 0.0005268 | 0.1035 / 0.135 / 0.1156 | 12 | 0.04186 / 0.08421 / 0.03977 |
| 1 | 3.532 | 832 / 3888 | 191 / 183 / 243 | 3 | 198.6 | 0 / 198.6 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 9 | 2.623 | 1408 / 1744 | 21 / 21 / 109 | 5 | 0.03312 | 0.03034 / 0.03312 | 0.2886 / 0.2576 / 0.2914 | 13 | 0.03339 / 0.01366 / 0.03534 |
| 170 | 2.580 | 7500 / 9344 | 104 / 105 / 723 | 4 | 0.06538 | 0.06179 / 0.5581 | 0.9763 / 0.9986 / 0.9921 | 1 | 0.114 / 0.1031 / 0.1149 |
| 4 | 2.522 | 592 / 1552 | 60 / 28 / 97 | 0 | 11.06 | 0 / 11.06 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 7 | 2.432 | 896 / 4864 | 248 / 208 / 304 | 0 | 14.51 | 0 / 14.51 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 156 | 2.416 | 800 / 5408 | 4608 / 4720 / 5408 | 5 | 0.0007239 | 0.0008132 / 0.0007239 | 0.002725 / 0.01363 / 0.002845 | 15 | 0.000849 / 0.01199 / 0.0008841 |

| x | y | Cell | RMS before | RMS after |
|---|---|---|---|---|
| 344 | 650 | 7 | 0.61032 | 0.60919 |
| 346 | 694 | 7 | 0.29105 | 0.28890 |
| 709 | 676 | 4 | 0.28387 | 0.00460 |
| 709 | 677 | 4 | 0.28384 | 0.00460 |
| 709 | 669 | 4 | 0.28333 | 0.00459 |
| 709 | 668 | 4 | 0.28296 | 0.00459 |
| 708 | 619 | 4 | 0.28239 | 0.00458 |
| 709 | 667 | 4 | 0.28220 | 0.00458 |
| 709 | 665 | 4 | 0.28178 | 0.00457 |
| 709 | 666 | 4 | 0.28178 | 0.00457 |

| Cell | Face | Series | 16 squares in row-major order |
|---|---|---|---|
| 1 | 2 | Asked | 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52 |
| 1 | 2 | S L | 0.417, 0.4125, 0.4818, 0.589, 0.4912, 0.6007, 0.7784, 0.838, 0.6549, 0.7855, 0.8939, 1.094, 0.7254, 0.8647, 0.911, 0.9707 |
| 1 | 2 | S B | 0.7052, 0.5426, 0.5079, 0.5938, 0.9564, 0.8846, 0.9075, 0.8346, 1.073, 1.093, 1.088, 1.068, 1.143, 1.112, 1.211, 1.109 |
| 1 | 2 | S F | 0.743, 0.5512, 0.5272, 0.6174, 0.9383, 0.9171, 0.933, 0.8592, 1.083, 1.111, 1.088, 1.16, 1.109, 1.385, 1.193, 1.076 |
| 10 | 4 | Asked | 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 10 | 4 | S L | 0.002864, 0.004541, 0.007053, 0.008753, 0.002623, 0.004736, 0.00599, 0.006678, 0.002408, 0.004131, 0.005178, 0.005743, 0.002212, 0.002929, 0.004531, 0.006111 |
| 10 | 4 | S B | 0.2249, 0.3186, 0.3337, 0.3529, 0.05333, 0.09221, 0.1627, 0.3362, 0.05134, 0.06255, 0.141, 0.3189, 0.2015, 0.2133, 0.2977, 0.3078 |
| 10 | 4 | S F | 0.2199, 0.3246, 0.3616, 0.3553, 0.06693, 0.09114, 0.1544, 0.3246, 0.0567, 0.06312, 0.1328, 0.319, 0.1858, 0.2142, 0.2875, 0.3083 |
| 89 | 5 | Asked | 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 |
| 89 | 5 | S L | 0.0001698, 0.0001365, 0.0001891, 0.0003245, 0.0001889, 0.0001333, 0.0001614, 0.0002242, 0.0001167, 7.597e-05, 5.394e-05, 0.0005347, 7.706e-05, 4.831e-05, 4.966e-05, 0.0002244 |
| 89 | 5 | S B | 0, 0.0001603, 0, 8.344e-05, 0, 0.0002163, 4.437e-05, 5.78e-05, 5.803e-06, 8.02e-06, 3.644e-05, 0.01197, 2.315e-05, 1.723e-05, 0.000163, 0.000174 |
| 89 | 5 | S F | 0.0001775, 0.0001459, 0.0002038, 0.0003311, 0.0001896, 0.0001463, 0.0001742, 0.0002209, 0.0001336, 7.774e-05, 5.527e-05, 0.0006054, 7.785e-05, 4.909e-05, 5.158e-05, 0.0002656 |

| Cell | Face | Asked / n | Sky B | D+T L / B | S L / B / F |
|---|---|---|---|---|---|
| 1 | 0 | 0 / 128 | 3.574 | 0 / 3.574 | 0 / 0 / 0 |
| 1 | 1 | 0 / 128 | 3.406 | 0 / 3.406 | 0 / 0 / 0 |
| 1 | 2 | 832 / 2672 | 5.077 | 1.055 / 5.73 | 11.51 / 14.83 / 15.29 |
| 1 | 3 | 0 / 768 | 198.6 | 0 / 198.6 | 0 / 0 / 0 |
| 1 | 4 | 0 / 96 | 2.733 | 0 / 2.733 | 0 / 0 / 0 |
| 1 | 5 | 0 / 96 | 2.823 | 0 / 2.823 | 0 / 0 / 0 |
| 0 | 0 | 0 / 128 | 3.59 | 0 / 3.59 | 0 / 0 / 0 |
| 0 | 1 | 0 / 128 | 3.378 | 0 / 3.378 | 0 / 0 / 0 |
| 0 | 2 | 0 / 768 | 65.51 | 0 / 65.51 | 0 / 0 / 0 |
| 0 | 3 | 7232 / 11920 | 15.01 | 2.561 / 15.62 | 9.223 / 13.98 / 13.69 |
| 0 | 4 | 0 / 96 | 2.738 | 0 / 2.738 | 0 / 0 / 0 |
| 0 | 5 | 0 / 96 | 2.835 | 0 / 2.835 | 0 / 0 / 0 |
| 10 | 0 | 64 / 160 | 0.04146 | 0.04182 / 0.04146 | 0.08194 / 0.09154 / 0.08373 |
| 10 | 1 | 0 / 80 | 1.203 | 0 / 1.203 | 0 / 0 / 0 |
| 10 | 2 | 0 / 304 | 0 | 0 / 0 | 0 / 0.2188 / 0.0002951 |
| 10 | 3 | 0 / 224 | 0 | 0 / 0 | 0 / 0.00327 / 0.0002612 |
| 10 | 4 | 240 / 912 | 10.91 | 0 / 10.91 | 0.07648 / 3.469 / 3.466 |
| 10 | 5 | 1168 / 2976 | 0.5982 | 0.6166 / 0.5982 | 4.182 / 4.777 / 4.342 |

**V2**

| Cell | SSE % | Asked / n | Open L / F / m | Dominant face | Sky B | D+T L / B | S L / B / F | Bin | S bin L / B / F |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 37.006 | 1472 / 4656 | 199 / 199 / 291 | 4 | 10.91 | 0 / 10.91 | 0.07715 / 3.469 / 3.466 | 3 | 0.008796 / 0.3529 / 0.3553 |
| 9 | 6.757 | 1408 / 1744 | 21 / 21 / 109 | 5 | 0.03312 | 0.03034 / 0.03312 | 0.2896 / 0.2576 / 0.2914 | 13 | 0.03347 / 0.01366 / 0.03534 |
| 7 | 6.330 | 896 / 4864 | 248 / 208 / 304 | 0 | 14.51 | 0 / 14.51 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 22 | 6.296 | 128 / 5120 | 4991 / 4272 / 5120 | 0 | 0.09777 | 0.1045 / 0.09777 | 0.6694 / 0.7864 / 0.712 | 2 | 0.05702 / 0.1435 / 0.05467 |
| 4 | 5.715 | 592 / 1552 | 60 / 28 / 97 | 0 | 11.06 | 0 / 11.06 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 0 | 5.172 | 7040 / 13136 | 5760 / 5952 / 12880 | 2 | 65.51 | 0 / 65.51 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 8 | 4.909 | 624 / 1216 | 37 / 29 / 76 | 0 | 1.284 | 0 / 1.284 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 2 | 4.156 | 512 / 1808 | 81 / 77 / 113 | 5 | 52.76 | 0 / 52.76 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 1 | 2.961 | 832 / 3888 | 191 / 183 / 243 | 3 | 198.6 | 0 / 198.6 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| 175 | 2.691 | 896 / 2624 | 1708 / 1408 / 2624 | 1 | 0 | 0.0002489 / 0.06633 | 0.3824 / 0.3572 / 0.3798 | 15 | 0.09507 / 0.08358 / 0.09127 |
| 172 | 0.670 | 3179 / 5568 | 749 / 576 / 5824 | 0 | 0.07127 | 0.07023 / 0.07127 | 0.1687 / 0.1852 / 0.1949 | 15 | 0.01087 / 0.01522 / 0.01522 |

| x | y | Cell | RMS before | RMS after |
|---|---|---|---|---|
| 816 | 611 | 7 | 0.66584 | 0.66483 |
| 816 | 615 | 7 | 0.60434 | 0.60313 |
| 816 | 617 | 7 | 0.58637 | 0.58507 |
| 816 | 620 | 7 | 0.55647 | 0.55504 |
| 796 | 635 | 172 | 0.45343 | 0.45343 |
| 820 | 634 | 172 | 0.44626 | 0.44626 |
| 816 | 613 | 7 | 0.38813 | 0.38637 |
| 1127 | 608 | 4 | 0.28010 | 0.00882 |
| 1127 | 607 | 4 | 0.27926 | 0.00880 |
| 1127 | 609 | 4 | 0.27921 | 0.00880 |

| Cell | Face | Series | 16 squares in row-major order |
|---|---|---|---|
| 1 | 2 | Asked | 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52 |
| 1 | 2 | S L | 0.421, 0.4138, 0.4792, 0.5857, 0.4957, 0.6021, 0.7786, 0.8376, 0.6579, 0.7876, 0.8972, 1.106, 0.721, 0.8758, 0.9151, 0.9793 |
| 1 | 2 | S B | 0.7052, 0.5426, 0.5079, 0.5938, 0.9564, 0.8846, 0.9075, 0.8346, 1.073, 1.093, 1.088, 1.068, 1.143, 1.112, 1.211, 1.109 |
| 1 | 2 | S F | 0.743, 0.5512, 0.5272, 0.6174, 0.9383, 0.9171, 0.933, 0.8592, 1.083, 1.111, 1.088, 1.16, 1.109, 1.385, 1.193, 1.076 |
| 10 | 4 | Asked | 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 10 | 4 | S L | 0.002882, 0.004565, 0.00708, 0.008796, 0.002638, 0.004742, 0.006006, 0.006706, 0.00242, 0.004137, 0.005193, 0.005851, 0.002222, 0.002938, 0.004531, 0.006441 |
| 10 | 4 | S B | 0.2249, 0.3186, 0.3337, 0.3529, 0.05333, 0.09221, 0.1627, 0.3362, 0.05134, 0.06255, 0.141, 0.3189, 0.2015, 0.2133, 0.2977, 0.3078 |
| 10 | 4 | S F | 0.2199, 0.3246, 0.3616, 0.3553, 0.06693, 0.09114, 0.1544, 0.3246, 0.0567, 0.06312, 0.1328, 0.319, 0.1858, 0.2142, 0.2875, 0.3083 |
| 89 | 5 | Asked | 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8 |
| 89 | 5 | S L | 0.00017, 0.0001378, 0.0001912, 0.0003249, 0.0001891, 0.0001354, 0.0001662, 0.0002252, 0.0001162, 7.588e-05, 5.379e-05, 0.0005433, 7.678e-05, 4.83e-05, 4.974e-05, 0.000231 |
| 89 | 5 | S B | 0, 0.0001603, 0, 8.344e-05, 0, 0.0002163, 4.437e-05, 5.78e-05, 5.803e-06, 8.02e-06, 3.644e-05, 0.01197, 2.315e-05, 1.723e-05, 0.000163, 0.000174 |
| 89 | 5 | S F | 0.0001775, 0.0001459, 0.0002038, 0.0003311, 0.0001896, 0.0001463, 0.0001742, 0.0002209, 0.0001336, 7.774e-05, 5.527e-05, 0.0006054, 7.785e-05, 4.909e-05, 5.158e-05, 0.0002656 |
