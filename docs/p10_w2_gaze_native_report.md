# GPU-native gaze streaming at 1920 × 1080

This is the standalone Option 2 implementation on `vk-p10-w2`. Its integration point is `bolt_vulkan_gaze_native`. Existing Gaze, operator, hybrid, backend and Flight sources are unchanged. All Vulkan runs used device 2.

## Review decision

**Ready for review as a streaming implementation. Visual parity remains open.** Warm frame medians across the four scenes ranged from 6.28 to 16.18 ms, all under 30 ms. Workshop V2 took 14.05 ms with all 36 demanded cells resident. Its measured accounted speedups were 242.02× against GPU-hook Gaze and 341.21× against CPU Gaze. The cold provider still dominates. Workshop V1 took 39.64 s, slower than both measured controls.

Only enclosure reached 45 dB on both matched views. Blog Spheres, Workshop and Reading Room ranged from 30.20 to 36.21 dB. The implementation passes the finite-value, transfer-column, build and Vulkan validation checks. The full image-quality target, the 500× CPU target and a consistent sub-millisecond solve remain open. The current provider still builds cold assets on the host.

## 人工评审摘要

### 第一步　按视野建立需求区域

目标是让每帧只处理当前需要的区域。原来的逐轮主机查询开销很大。现在由显卡筛选可见单元、光栅化，再用两组队列扩展三轮。工作间四个视角都用到 37 个单元中的 36 个。阅览室转身时从 172 个降到 164 个，总数 178 个。相机看向空中时降到零。常规视角仍覆盖了大部分场景，后续需要检查更大、遮挡更多的场景。

### 第二步　复用单元和光场

目标是转身或走动时保留已求得的光场。困难在于换入新单元时可能误删本帧仍要使用的单元。显卡先固定命中的槽位，再按最近使用时间淘汰。四组常规路线中，后三个视角均全部命中。缩小缓存并跨房间移动时，去程和回程各需换入五个单元。当前首次构建单元仍占用大量主机时间，已预留设备端构建接口。

### 第三步　核对速度和画质

用相同相机对比全高清图像和光场。工作间转身、走动、返回分别耗时 14.05、13.55、13.88 毫秒，阅览室分别耗时 12.06、13.28、13.61 毫秒。增加采样后，箱内球体场景的两个视角都超过 45 分贝。另三个场景仍有偏差，尤其是玻璃球偏暗和凳腿出现暗带。下一步先对齐灯光进入单元的方式和表面覆盖范围，再判断能否替换旧渲染路径。

## Execution and ownership

```text
scene setup   Carrier + GpuScene (scene_tlas, region_tlas)   lamp powers → Walker table
                     │                                                     │
camera → centre rays → candidate IDs → indirect draw in classic render pass  │
                  depth winners → hash + bitset → Frontier_0                │
                       └→ indirect BFS 0 ↔ 1 → active IDs → pin / LRU       │
                                                   │                       │
                             compact miss list → provider → device slots    │
                                                   │                       │
                outgoing face samples → H_active CSR    ← direct / line bins
                                         │                   ↑             │
                                         │            photon queue 0 ↔ 1 ←─┘
                             resident F, G, K and x, y, z, p
                                         ↓
                             local relaxation → patch atlas
                                         ↓
                   original depth winners + FlightReaderGpu → 1080p
```

* **Visibility** — `gaze_native_visibility.comp` uses pixel-centre opaque rays against `scene_tlas` to avoid submitting every cell's triangles. A prefix over those candidate ranges drives a single indirect draw of real geometry through `CameraPass`, the existing classic `VkRenderPass` / `VkFramebuffer` and camera fragment shader. A fresh table consumes the integer depth winners. Within a subgroup only the first lane submits the leading ID. Lanes with a different ID still submit it. Linear probing with atomic compare-and-swap on 512 keys and a 512-bit occupied-slot mask appends each ID once. The centre-ray preselection can disagree with raster coverage at boundaries and ties. It assumes opaque first hits.
* **Region** — `gaze_native_prepare.comp` and `gaze_native_bfs.comp` alternate two queues with indirect dispatch counts. Each newly reached cell launches 64 seeded cosine rays from its face parameter domains. `enterRegion` accepts entering faces on `region_tlas`, excludes the source cell and uses no origin displacement. Three waves were measured. Four are supported. Face-domain sampling for demand can overselect irregular faces or miss small openings. No host visit separates waves.
* **Residency** — `gaze_native_cache.comp` clears only previously active Flight ranges, marks the current epoch, pins all hits, then assigns empty or least-recently-used slots to misses. Ties use slot order. The host reads the fixed prefix through `offsetof(State, keys)` (3,088 bytes) once after BFS, including IDs and requests. It checks capacity, compares sorted active IDs and updates only missing assets. The shader uses cell IDs to index a persistent slot directory. A second small status read returns counters and faults after lighting. There are blocking submissions and a host boundary even on hits.
* **Transport** — For each outgoing bin, sample the face fragment by polygon area and fan-triangle area, then the directional square. Each ray routes at most one share of size `1/R` to a demanded receiving face, grid bucket, contact polygon and direction bin. The four device passes clear counts, count destinations, reserve contiguous row spans, then scatter source-slot and source-bin pairs. Repeated edges are separate samples. The column sum is bounded by one. Escaped, blocked and inactive destinations keep no share. No CPU adjacency assembly occurs. Identical sets retain the CSR. For a hit-only subset of the last traced set, count and scatter filter saved destinations by epoch and rebuild compact spans. Returning to the larger set works because the original samples are intact. Any miss or move outside that traced set forces a full active retrace.
* **Sources** — The device builds a power-weighted Walker alias table once per static engine. Area, point, spot, directional and sky proposals account for area, solid angle or scene disk as appropriate. Sky importance uses 32 × 16 quadrature. Each sampled ray carries RGB power divided by proposal probability and photon count. A scene query determines the physical endpoint excluding its emitting triangle. Two compact queues advance the same line through region entries up to that endpoint. The first and subsequent deposits are counted separately. FP32 atomic additions feed incident bins. Only the scalar free-passage share can continue from a deposited bin. No recursive host lamp walk occurs. The straight queue stops at scene geometry and does not model bent or transmissive continuation through that geometry.
* **Solve and readout** — Device-addressable slots keep the previous light and immutable local CSR. In the stored basis the updates are `x = H(y + z + scattered_emission) + a`, `p_next = S x + M p`, `y_next = O x + E p`, `z_next = K (x − a)`, where `a` is the straight source field and the kernel stores the diffuse component directly. This avoids spending the same direct passage twice. Eight lanes reduce a row. Private fields alternate, with even iteration counts leaving the primary buffer current. Cold start uses 64 rounds. Later views use two rounds on active cells, including any newly allocated zero-initialized fields. Allowed warm counts are 2, 4, 6 and 8. Surface rows project scattered arrival and internal re-emission into an 8³ grid of Flight patches per resident cell. Flight reads this field and the existing visibility buffer directly. The timed path does not download RGB or full fields.

### Provider contract and limits

`cpp/include/bolt/vulkan/gaze_native_gpu.hpp` exports `GazeNativeGpu(ctx, scene, carrier, provider, counts, width, height)`, `render(camera, download)` and the optional diagnostic `light()`. The context, static scene and provider outlive the engine. Recreate the engine on resolution or scene changes. Supply a `CellOperatorProvider` with `prepare(std::span<const int>)` for a sorted batch of misses and `supply(const VkContext&, int)` for each requested cell. The default `native_provider(world)` calls `World::make_assets` and packs measured assets on the CPU. The underlying host `AssetStore` can retain previously requested assets independently of GPU eviction. The device cache bounds slot count, with variable bytes per cell.

A GPU builder can provide a ready device-addressable `NativeOperator::storage` and transfer ownership to the cache. The producer must finish writing before consumption and supply shape, offsets, diagnostic maxima and host patch geometry for grid construction. No hook in the legacy builder is required. The current adapter constructs the grid on the host and handles misses synchronously.

* Offsets are 32-bit words. The CSR row order is reflected, free passage, private, surface. A transfer term packs a 16-bit local column and three nonnegative FP16 coefficients, rounded toward zero. Accumulation, persistent light, emission and the surface projection use FP32. Projection terms have a full column and three full coefficients. The invalid column denotes a constant. The scalar passage block sums follow the terms immediately before the piece table. The remaining offsets address the face buckets, contact polygons and optional scattered exit emission. See `gaze_native_provider.cpp` and `gaze_native_asset.glsl`.
* The measured adapter supports paired in/out directional groups, at most one private set, and `3n + m ≤ 65536` for `n` incident bins and `m` private unknowns. Slot limits are 4,096 patches and 131,072 voxel references. The fixed frontier holds 256 distinct IDs at each visibility or demand step. The cache defaults to 192 slots and accepts up to 256. An oversized working set, invalid weights, unsupported shape or excess storage range fails explicitly. Use a device supporting buffer device address, ray query, FP32 storage atomics, subgroup ballot and shuffle with compatible subgroup width. Tests used 32-lane hardware.
* The shader uses up to 512 samples per outgoing bin and up to 4,194,304 photons, subject to device memory and storage buffer range. Sample scratch costs `8 R n` bytes per slot plus up to `8 R Σ n` bytes for the active edge buffer, retained at its high-water allocation. Photon queues cost `96 P` bytes. Retained resources also include the Flight atlas, per-ID directory and scene acceleration structures.

### No per-frame world scan

Initialization cuts and uploads the scene, enumerates faces and initializes world-indexed directories and Flight buffers. These operations are outside `render`. Within a frame, raster work follows pixels and candidate triangles. BFS follows the new IDs. LRU work is bounded by the configured capacity `C` and `misses × C`. The host sorts the active IDs, scans bounded slots and prepares misses. Transport work follows active outgoing bins and samples on changes. Source work is bounded by the photon and crossing budgets. Relaxation follows active CSR entries, local response terms and projected patches. Flight uses per-pixel lookups and its existing direct-light logic. TLAS traversal, scene memory, lamp count, fixed screen work and cache capacity still matter. This is a structural argument against a linear per-frame world-cell loop. The four indoor cameras alone cannot establish asymptotic speedup. Workshop reaches all bounded regions, and Reading Room reaches most of them.

## Measurement protocol

Device 2 was an NVIDIA GeForce RTX 3090 with 24,576 MiB, driver 610.43.03. The system was shared. CPU load, other GPU users, driver compilation and queue scheduling varied materially across runs. No load subtraction was applied. The tables use the median of three independently cold cache sequences per scene. V1 uses the built-in scene camera, V2 turns, V3 translates and V4 returns to V1. Each native repeat recreates the world store, provider and engine. The cut scene, uploaded acceleration structures and context are shared. All tests use 1920 × 1080, FP32, formula cells, `n=8`, `K=4`, `lp=ld=1`, `g=1`, one repetition per image and stream 11. Native runs used 16 OpenMP threads with passive waiting. Legacy runs used 24 threads. These are observed workload ratios under different estimators and system load, with no claim of matched image quality or isolated hardware performance.

| Scene | Samples per exit bin R | Source photons P | Direct deposits V1…V4 | Continued deposits V1…V4 | Truncated |
|---|---:|---:|---|---:|---:|
| enclosure | 256 | 1048576 | 1048576 each | 343 each | 0 |
| blog_spheres | 64 | 524288 | 524288 each | 50427 each | 0 |
| workshop | 16 | 262144 | 255961 each | 16670 each | 0 |
| reading_room | 8 | 1048576 | 591692, 591691, 591692, 591692 | 237 each | 0 |

### Native stage medians in milliseconds

`raster_vis` includes centre-ray culling, indirect draw and frontier extraction. `bfs_region` includes LRU selection and the compact request copy. `cache_miss_measure` is host time for residency checks, missing asset measurement, uploads and any buffer growth. `transport` times construction or filtering of the active CSR, with an empty timestamp interval on unchanged sets. `gpu_sources` covers reset and line queues. `warm_solve` includes projection, with 64 rounds on V1 and two thereafter. `readout` is the GPU Flight interval.

`total_frame_ms` uses a host steady clock from the start of `render` through completion of the device-resident image. It includes command recording, queue waits, the provider boundary and any lazy Flight setup in that call. It excludes process start, scene cutting, scene upload, engine construction, the scene-once alias build, diagnostics, image download and file I/O. Validation and image capture ran separately. Stage timestamps omit some host work, and column medians need not belong to the same run. The wall range is min–max across the three runs.

| Scene | V | Visible | Active/total | Hits/misses | CSR edges | raster_vis | bfs_region | cache_miss_measure | transport | gpu_sources | warm_solve | readout | total_frame_ms | Wall range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1 | 10 | 12/13 | 0/12 | 7569972 | 0.3963 | 0.0832 | 1753.2122 | 2.7957 | 0.7320 | 39.2959 | 0.7602 | 1864.6941 | 1750.79–2380.35 |
| enclosure | 2 | 9 | 12/13 | 12/0 | 7569972 | 0.4123 | 0.0775 | 0.0084 | 0.0001 | 0.5425 | 3.4295 | 0.7516 | 13.6657 | 13.05–26.08 |
| enclosure | 3 | 10 | 12/13 | 12/0 | 7569972 | 0.4040 | 0.0760 | 0.0090 | 0.0001 | 0.5618 | 1.2749 | 0.7573 | 11.1538 | 6.73–18.40 |
| enclosure | 4 | 10 | 12/13 | 12/0 | 7569972 | 0.3972 | 0.0758 | 0.0071 | 0.0001 | 0.5717 | 1.2818 | 0.7606 | 6.2776 | 5.97–6.52 |
| blog_spheres | 1 | 8 | 11/12 | 0/11 | 2417643 | 0.4631 | 0.0838 | 3861.3792 | 0.9950 | 0.7611 | 24.9476 | 7.2897 | 3984.3037 | 3681.39–6758.39 |
| blog_spheres | 2 | 8 | 11/12 | 11/0 | 2417643 | 0.4564 | 0.0785 | 0.0067 | 0.0001 | 0.5549 | 2.9969 | 5.0959 | 16.1781 | 7.02–17.84 |
| blog_spheres | 3 | 8 | 11/12 | 11/0 | 2417643 | 0.4726 | 0.0772 | 0.0080 | 0.0001 | 0.5536 | 0.7492 | 3.0503 | 10.3374 | 6.91–18.56 |
| blog_spheres | 4 | 8 | 11/12 | 11/0 | 2417643 | 0.4571 | 0.0774 | 0.0077 | 0.0001 | 0.5485 | 0.7408 | 2.4840 | 8.1962 | 7.01–8.97 |
| workshop | 1 | 33 | 36/37 | 0/36 | 2249201 | 0.4751 | 0.1361 | 39505.9766 | 4.0710 | 2.1948 | 44.5260 | 6.5032 | 39635.0742 | 37195.43–45618.01 |
| workshop | 2 | 29 | 36/37 | 36/0 | 2249201 | 0.4748 | 0.0959 | 0.0123 | 0.0001 | 2.3600 | 1.4843 | 6.5199 | 14.0500 | 12.70–15.66 |
| workshop | 3 | 28 | 36/37 | 36/0 | 2249201 | 0.4688 | 0.0855 | 0.0102 | 0.0001 | 2.4844 | 1.5204 | 6.4686 | 13.5541 | 13.11–17.15 |
| workshop | 4 | 33 | 36/37 | 36/0 | 2249201 | 0.4691 | 0.0830 | 0.0115 | 0.0001 | 2.1604 | 1.3386 | 6.2769 | 13.8814 | 13.09–17.35 |
| reading_room | 1 | 127 | 172/178 | 0/172 | 5346218 | 0.4813 | 1.4176 | 19673.8359 | 6.8135 | 1.3695 | 85.4066 | 3.3436 | 19825.3984 | 17970.07–23771.77 |
| reading_room | 2 | 27 | 164/178 | 164/0 | 5016198 | 0.4435 | 0.1404 | 0.0284 | 0.9872 | 1.6412 | 2.5311 | 3.2018 | 12.0635 | 10.38–12.84 |
| reading_room | 3 | 119 | 172/178 | 172/0 | 5346218 | 0.4769 | 0.1338 | 0.0293 | 1.2665 | 1.3994 | 2.6273 | 3.6768 | 13.2847 | 12.03–13.86 |
| reading_room | 4 | 127 | 172/178 | 172/0 | 5346218 | 0.4764 | 0.1354 | 0.0276 | 0.0001 | 1.4459 | 2.6590 | 3.6307 | 13.6081 | 10.90–26.38 |

The denominator includes the extra carrier cell beyond the bounded regions. Each scene has 0% GPU cache hits on V1 and 100% on V2, V3 and V4. Reading Room V2 uses 164 of the 172 cached operators. V3 recovers the other eight. A hit means the device operator and previous light are resident. It says nothing about convergence of the new view.

In the earlier three-run Reading Room series with retracing, V2 transport and wall medians were 15.0905 and 38.5208 ms (GPU 36% → 1%). Filtering retained samples gave 0.9872 and 12.0635 ms in the final series (0% → 49%). Different background load prevents attributing the entire wall change to filtering. A separate before/after validation comparison retained the same visible, active, edge and deposition counts on all 16 views. Reading Room V2/V3 fields changed by 2.385e-8 / 2.604e-8 in relative L2. Over all scenes the maximum field change was below 1.20e-7. Image differences reached 0.00249 relative linear L2 on Workshop V1/V4, where the CSR did not use subset filtering. Atomic accumulation and candidate draw ordering are not bitwise deterministic. Warm BFS was below 1 ms throughout. Cold Reading Room BFS including LRU took 1.4176 ms. The warm solve with projection exceeded 1 ms on several views, even at two rounds.

### Eviction and empty-frontier probe

A separate validated Reading Room sequence used 172 slots, 8 transport samples, 524288 photons, the built-in camera and then the three camera keys below. This probe preceded the sample-reuse optimization. It filled the cache, entered a different room, looked at empty sky and returned. GPU utilization was 0% → 4%. This is one functional test, outside timing medians.

| View | Visible | Active/total | Hits | Misses | Hit fraction | Edges |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 127 | 172/178 | 0 | 172 | 0% | 5346218 |
| Other room | 47 | 104/178 | 99 | 5 | 95.19% | 2866811 |
| Sky | 0 | 0/178 | 0 | 0 | undefined | 0 |
| Return | 127 | 172/178 | 167 | 5 | 97.09% | 5346218 |

```text
-1.45,1.3,-3.0,-1.45,1,-4.8,55,v
0,12,0,1,16,1,45,v
2.6,1.5,2.2,-2,1,-2.4,55,v
```

### Legacy controls and speedups

The reference harness warms up raster and Flight before its timed readout and can use spot-shadow and cell light masks. Native Flight does not supply those optional culling aids. The GPU-hook and `--cpu-gaze` rows both use the original `vk_render_gaze` with GPU Flight. For each run, accounted time is the sum of the logged `solve_from`, `hand_to_read`, `upload` and `vis+read` intervals. The first four stages are already inside `solve_from`. Legacy `vis+read` is GPU time, so accounted time is an estimate of frame cost. The final two columns divide the median accounted cost and the median legacy solve-only cost respectively by **the entire native frame median**. The second ratio excludes legacy handoff, upload and readout. Only the native total is a directly timed full-frame wall interval.

| Scene | Gaze | V | Runs | measure | region | sources | light | solve_from | hand_to_read | upload | vis+read | Accounted ms | Accounted ratio | Solve-only ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | gpu | 1 | 3 | 1066.89 | 636.45 | 2.04 | 160.55 | 1817.83 | 27.00 | 154.08 | 0.83 | 1981.69 | 1.06× | 0.97× |
| enclosure | gpu | 2 | 3 | 26.17 | 370.84 | 1.67 | 57.64 | 501.05 | 16.51 | 155.56 | 0.83 | 670.10 | 49.04× | 36.66× |
| blog_spheres | gpu | 1 | 3 | 1981.94 | 1066.63 | 23.01 | 153.79 | 3107.19 | 80.60 | 292.88 | 2.20 | 3451.84 | 0.87× | 0.78× |
| blog_spheres | gpu | 2 | 3 | 56.19 | 859.30 | 10.61 | 64.63 | 980.64 | 24.82 | 197.39 | 4.85 | 1260.76 | 77.93× | 60.62× |
| workshop | gpu | 1 | 3 | 14213.35 | 2542.35 | 1497.30 | 647.33 | 19210.82 | 84.06 | 460.51 | 5.87 | 19738.45 | 0.50× | 0.48× |
| workshop | cpu | 1 | 3 | 10279.21 | 2328.53 | 1488.12 | 459.66 | 14616.03 | 69.96 | 471.62 | 5.91 | 15163.52 | 0.38× | 0.37× |
| workshop | gpu | 2 | 3 | 174.99 | 1230.55 | 1740.21 | 291.06 | 2893.56 | 63.83 | 437.15 | 5.89 | 3400.43 | 242.02× | 205.95× |
| workshop | cpu | 2 | 3 | 231.21 | 2775.56 | 1439.10 | 208.77 | 4309.25 | 54.56 | 430.20 | 12.18 | 4793.99 | 341.21× | 306.71× |
| reading_room | gpu | 1 | 3 | 19906.70 | 10354.02 | 2617.63 | 1427.08 | 35205.21 | 269.96 | 1062.28 | 2.63 | 36540.08 | 1.84× | 1.78× |
| reading_room | gpu | 2 | 3 | 200.77 | 4902.28 | 985.52 | 1450.57 | 7540.46 | 232.47 | 867.45 | 2.59 | 8646.75 | 716.77× | 625.06× |

Workshop V2 measured 14.05 ms, compared with 3,400.43 ms for the GPU-hook control and 4,793.99 ms for CPU Gaze on the accounted basis. This is 242.02× and 341.21× respectively. Relative to the brief's historical 5,900 ms, the ratio is 419.93×. The 500× CPU target remains open. V1 was 39,635.07 ms against the historical 25,500 ms (0.64×). Almost all cold wall time was inside the provider and upload boundary. The earlier pre-optimization Workshop set measured 14,933.87 ms cold and 28.63 ms on V2 (GPU 35% → 36%). The subset optimization does no work in the unchanged Workshop V2 graph. The spread illustrates the sensitivity to background load. The final Workshop sample includes three complete sequences after a process was interrupted before its first measured frame (GPU 32% → 9%).

### Background load

Each pair records `nvidia-smi` GPU utilization (%) and used memory (MiB) immediately before and after the indicated process. The native performance process contains three sequences. The validation process contains one sequence and dumps. Each control process contains a fresh V1/V2 pair. The two readings cannot establish average utilization or peak application memory.

| Scene | Native timing | Native validation | GPU-hook control 1 | GPU-hook control 2 | GPU-hook control 3 |
|---|---|---|---|---|---|
| enclosure | 60/3903 → 12/3971 | 33/3155 → 9/3201 | 77/4240 → 40/3687 | 64/3645 → 35/3645 | 35/3645 → 30/3645 |
| blog_spheres | 49/3947 → 42/4079 | 9/3201 → 9/3511 | 40/3687 → 65/3685 | 30/3645 → 62/3645 | 62/3645 → 79/3645 |
| workshop | 9/4145 → 17/4408 | 9/3511 → 64/3625 | 65/3685 → 45/3687 | 83/3687 → 60/3687 | 3/1644 → 0/1644 |
| reading_room | 0/4408 → 49/3645 | 29/3625 → 60/3903 | 45/3687 → 3/3687 | 71/3645 → 51/3647 | 51/3647 → 55/3647 |

The three Workshop CPU Gaze controls recorded 78/3687 → 83/3687, 60/3687 → 3/1644 and 0/1644 → 44/2348. The original GPU-hook reference runs overlapped other build or test activity. The timing series followed validation, so shader caches could be warm even for a cold operator cache.

## Physics and image comparison

The reference is the unmodified GPU-hook Gaze executable with its original region and lamp estimators. Match native V1/V2 to legacy view indices 0/1. The raw linear RGB NPY arrays have the same shape. For PSNR only, clip each channel to [0,1], apply the IEC sRGB transfer function at the 0.0031308 break point, and compute `−10 log10(mean((sRGB(native) − sRGB(ref))²))` with peak 1. No integer quantization or exposure fit is used. `rel_mean_err` is the absolute difference of unclipped linear RGB means divided by the reference mean. `u_rel_L2` divides the Euclidean norm of concatenated field differences by the reference norm. Metrics accumulate in FP64.

Match by cell ID, retain only cells with a recorded field on both sides, and use all RGB values of x, y, z, p in that order. Native `_shape.npy` stores triples (ID, incident count, private count). Each triple consumes `3(3n+m)` scalars in `_light.npy`. In the legacy dumps use `_cells.npy` and the present-light sections of `_layout.npy`, including all private extents. Skip the separate complement layout and open mask. Check lengths before comparing. The coverage column gives common / recorded reference / native counts. This avoids silently treating unrecorded states as zero. The field comparison includes differences in the representation of direct lamps and paths.

| Scene | V | Linear mean ref | Linear mean native | sRGB PSNR dB | rel_mean_err | u_rel_L2 | Common/ref/native |
|---|---:|---:|---:|---:|---:|---:|---|
| enclosure | 1 | 0.1872283 | 0.1875818 | 46.777 | 0.001888 | 0.168965 | 12/12/12 |
| enclosure | 2 | 0.1763617 | 0.1765652 | 46.684 | 0.001154 | 0.168955 | 12/12/12 |
| blog_spheres | 1 | 0.0513064 | 0.0451980 | 34.166 | 0.119056 | 0.271696 | 10/10/11 |
| blog_spheres | 2 | 0.0512872 | 0.0448856 | 33.823 | 0.124817 | 0.281571 | 10/10/11 |
| workshop | 1 | 0.1130105 | 0.1076250 | 30.743 | 0.047655 | 1.163577 | 36/36/36 |
| workshop | 2 | 0.1121646 | 0.1061738 | 30.199 | 0.053411 | 1.165747 | 36/36/36 |
| reading_room | 1 | 0.0456917 | 0.0454864 | 32.968 | 0.004493 | 1.728450 | 144/144/172 |
| reading_room | 2 | 0.0461935 | 0.0456790 | 36.205 | 0.011137 | 1.724383 | 104/108/164 |

### Passivity and numerical checks

For each incoming or private basis column, sum the **decoded** FP16 flux weights per channel over the one-event reflected, transmitted and private rows. The check rejects a maximum above `1 + numerics().check_table_sum` (FP32 tolerance 0.000345266977). Internal rings in a closed-form response can count multiple revisits. In a diagnostic Workshop run, summing those folded terms gave 3.597. Recovering the original one-event blocks for relaxation gives 1.0000002. No gain correction or normalization was applied. Geometry limits each outgoing sample to a single destination. Independent sky proposal quadrature, finite sampling, escape, omitted paths and quantization preclude a claim of exact global energy equality.

| Scene | Max transfer column | Builder max row | Rows above 1 + tolerance V1 / V2 | Nonfinite or negative image/field values V1–4 |
|---|---:|---:|---:|---:|
| enclosure | 1 | 1 | 0 / 0 | 0 |
| blog_spheres | 1 | 1.124428 | 28 / 28 | 0 |
| workshop | 1.0000002 | 1.538236 | 695 / 695 | 0 |
| reading_room | 1 | 1.562460 | 5085 / 4745 | 0 |

The last two builder diagnostics refer to the steady response to uniform incidence divided by outgoing measure, including through share. They are separate from the one-event flux-column bound. Radiance row excess remains and is visible in the legacy controls as well (Workshop 695, Reading Room 4327 on the smaller legacy V1 set). A strict uniform-radiance row bound would fail. The shaders check solved values for negative and nonfinite results. A separate scan checked all 16 downloaded images and the corresponding full active field arrays, including high-dynamic-range values above one.

### Sample tuning and visual review

Earlier development probes increased both counts. These are single V1/V2 image comparisons in dB, from before the final source and ring fixes. They motivated the per-scene budgets above. They cannot isolate the effect of any one change.

| Scene | R=8, P=524288 | GPU % before → after | R=64, P=2097152 | GPU % before → after |
|---|---|---|---|---|
| enclosure | 32.20 / 31.89 | 0 → 50 | 41.30 / 41.09 | 64 → 44 |
| blog_spheres | 34.47 / 34.20 | 53 → 75 | 34.54 / 34.18 | 44 → 83 |
| workshop | 30.72 / 30.23 | 75 → 88 | 31.41 / 30.63 | 83 → 91 |
| reading_room | 30.12 / 32.35 | 88 → missing | 31.99 / 33.62 | 91 → 57 |

The first exploratory Reading Room image run lacks its final utilization snapshot. All reported timing sequences have both readings. A further enclosure probe at R=512 and P=2097152 gave 49.25 / 49.30 dB with 15,139,436 edges (GPU 9% → 88%). The reported R=256 operating point clears 45 dB with about half that edge count. The other scenes remain below target. Increasing the sample counts changed V1 by less than 0.7 dB on both the spheres and Workshop in the initial sweep.

The reference adapts demand to contact and path history. Native transport samples forward out of each exit bin, and the direct queue deposits flux at face bins. A narrow analytic lamp can instead contribute directly to a private state in the reference. The native shader mixes within bins and traces straight segments up to scene geometry. It has no equivalent to the full recursive line history. It uses one kernel per private surface place, with no fitted slopes or additional uncovered-triangle probes. These differences survive higher sample counts. Fixed round counts also leave an unmeasured residual. Cold-start operator costs and warm response convergence are separate concerns.

On V1 the incoming x bins contribute 99.12% of the squared field difference for Workshop and 74.00% for Reading Room. The corresponding private-only relative errors are 0.14534 and 0.88172. Repeating the full comparison on the union with missing fields treated as zero changes the reported relative L2 by less than 0.000023 in all eight comparisons. The different field supports explain little of the discrepancy.

V4 compared with V1 on the same native camera gives 82.67, 170.43, 171.48 and 84.81 dB in table order, with field relative L2 at most 1.69e-6. The high values indicate very little image change on this return path. They do not establish accuracy relative to the reference or the convergence of newly loaded cells.

Inspection used the four-view PPM montage and side-by-side PNG crops of the V1 reference and native pictures. Enclosure retained the ball silhouette and shadow with visible floor grain. The glass and surrounding floor in Blog Spheres are darker. Workshop retains the bright worktop and shelf lights, but shows a darker region beneath the worktop, patchy reflected light and dark bands on stool legs. Reading Room shows uneven light and noise around the window and shade, plus a dark doorway. No rectangular invalid-pixel blocks were apparent. The finite checks do not rule out light leaks, misplaced illumination or missing indirect light.

The next correctness work is to reconcile the analytic lamp/private-state injection and history masks, then compare Flight coverage with the legacy support grouping and uncovered-triangle probes. Test each change on the same camera pairs before treating warm-frame speed as a parity result.

## Reproduction and validation

Use the Vulkan SDK environment with its binaries, runtime libraries, explicit layer manifests and CMake on the search paths. Run the Bash commands below from the worktree root. GCC 11 was used for C++20 support.

```bash
set -eu
B=cpp/out/build
D=cpp/out/gaze_native_check
S=cpp/shaders/vulkan
mkdir -p "$D/sync" "$D/ref" "$D/images"
cmake -S cpp -B "$B" -DCMAKE_CXX_COMPILER=g++-11 -DCMAKE_BUILD_TYPE=Release \
  -DBOLT_WITH_VULKAN=ON -DBOLT_RESEARCH_FP64=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$B" -j8
OMP_NUM_THREADS=4 ctest --test-dir "$B" -j4 --output-on-failure
for src in "$S"/gaze_native_*.comp "$S"/gaze_native_*.vert
do
  glslc --target-env=vulkan1.3 -O -I "$S" "$src" -o "$D/$(basename "$src").spv"
  spirv-val --target-env vulkan1.3 "$D/$(basename "$src").spv"
done
python3 tools/backend_includes.py
cat >"$D/sync/vk_layer_settings.txt" <<'SETTINGS'
khronos_validation.enables = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
khronos_validation.report_flags = info,warn,error
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
khronos_validation.log_filename = stdout
khronos_validation.validate_sync = true
SETTINGS
cat >"$D/views" <<'CAMERAS'
enclosure 256 1048576 0,.85,2.05,.45,.48,-.3,40,v .32,.85,1.7,.15,.5,-.35,40,v 0,.85,2.05,0,.4,-.3,40,v
blog_spheres 64 524288 0,1.15,2.5,.5,.52,-.4,42,v -.35,1.05,2.15,0,.45,-.4,42,v 0,1.15,2.5,0,.45,-.4,42,v
workshop 16 262144 1.9,1.7,1.75,-1.7,1,-.7,55,v 1.3,1.6,1.4,-1.2,1,-1.55,55,v 1.9,1.7,1.75,-.8,.9,-1.6,55,v
reading_room 8 1048576 2.6,1.5,2.2,-2.6,1,.1,55,v 1.7,1.5,1.6,-1.8,1,-2.4,55,v 2.6,1.5,2.2,-2,1,-2.4,55,v
CAMERAS
record_load() {
  nvidia-smi -i 2 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
}
while read -r s r p a b c
do
  args=(--device 2 --transport "$r" --photons "$p" --then-cam "$a" --then-cam "$b" --then-cam "$c")
  record_load
  VK_LOADER_DEBUG=layer VK_LAYER_SETTINGS_PATH="$PWD/$D/sync" \
    VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT \
    OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE \
    "$B/vk_gaze_native" "${args[@]}" --validation --dump "$D/images" "$s" 1920 1080 >"$D/$s.check" 2>&1
  record_load
  grep 'Inserted device layer "VK_LAYER_KHRONOS_validation"' "$D/$s.check"
  grep 'Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT' "$D/$s.check"
  if grep -Ei 'Validation Error|Validation Warning|SYNC-HAZARD|VUID-|leak|has not been destroyed' "$D/$s.check"
  then exit 1
  fi
  record_load
  OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE \
    "$B/vk_gaze_native" "${args[@]}" --repeat 3 "$s" 1920 1080 >"$D/$s.time" 2>&1
  record_load
  grep '^frame ' "$D/$s.time"
  for i in 1 2 3
  do
    dump=()
    if [ "$i" = 1 ]
    then dump=(--dump-gaze)
    fi
    record_load
    OMP_NUM_THREADS=24 "$B/vk_render_gaze" --device 2 --g 1 --bench-iters 1 \
      --then-cam "$a" "${dump[@]}" --out "$D/ref" "$s" 1920 1080 >"$D/$s.control.$i" 2>&1
    record_load
    grep 'stages_ms' "$D/$s.control.$i"
    if [ "$s" = workshop ]
    then
      record_load
      OMP_NUM_THREADS=24 "$B/vk_render_gaze" --device 2 --cpu-gaze --g 1 --bench-iters 1 \
        --then-cam "$a" --out "$D" "$s" 1920 1080 >"$D/$s.cpu.$i" 2>&1
      record_load
      grep 'stages_ms' "$D/$s.cpu.$i"
    fi
  done
done <"$D/views"
```

The full build and standalone native target emitted zero compiler warnings with the project Vulkan helper (`-Wall -Wextra -Wpedantic` and the existing missing-field-initializers suppression). All eight compute shaders and the vertex shader passed the explicit Vulkan 1.3 optimization and SPIR-V validation loop. The backend include check followed 8,535 includes across 368 files with zero violations. All 61 repository CTest cases passed. Those cases exercise the existing implementation. The four-scene executable matrix above directly exercises this module. The commands group the rerun by scene. The measured validation and timing suites were executed separately.

The loader inserted the Khronos layer at the instance and device levels on each run. Layer status explicitly listed `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`. All four logs showed layer unload, zero validation errors, zero sync hazards and zero reported object leaks. The loader separately warned that the implicit Mesa device-selection layer advertised API 1.2 for the 1.3 application. Early development caught a vertex push-range and storage-access declaration issue, corrected before these runs.

### Recompute the image and field table

With the same `D` as above, this NumPy check prints the scene, view, PSNR, relative mean error, relative field error and shared cell count. The legacy layout parser is specific to the single-private-set scenes in this matrix.

```bash
python3 - "$D" <<'PY'
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

def read(stem, suffix=""):
    return np.load(str(stem) + suffix + ".npy")

def ref_sizes(stem):
    ids, b = read(stem, "_cells"), read(stem, "_layout")
    @lru_cache(None)
    def parse(i, j):
        if i == len(ids):
            return [] if j == len(b) else None
        if j + 5 > len(b) or b[j] not in (0, 1):
            return None
        length = 0
        if b[j]:
            # Present flag, in/out/through, one private set, three histories.
            if j + 12 > len(b) or not b[j+1] == b[j+2] == b[j+3] > 0:
                return None
            length = 3 * sum(b[j+1:j+5])
            j += 7
        j += 1
        if 2 * b[j] != b[j+1] or b[j+3] not in (0, 1):
            return None
        # Four complement fields followed by an optional open mask.
        for mask in (0, b[j]):
            rest = parse(i+1, j+4+mask)
            if rest is not None:
                return [(ids[i], length)] + rest
        return None
    return parse(0, 0)

def fields(stem, sizes):
    raw = read(stem, "_light").astype("d")
    assert np.isfinite(raw).all() and raw.min() >= 0
    result, pos = {}, 0
    for cell, length in sizes:
        if length:
            result[cell] = raw[pos:pos+length]
            pos += length
    assert pos == raw.size
    return result

def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)

root = Path(sys.argv[1])
for scene in ("enclosure", "blog_spheres", "workshop", "reading_room"):
    for v in (1, 2):
        a = root / "ref" / (scene + "_vk_gaze" + ("" if v == 1 else "_v1"))
        b = root / "images" / f"{scene}_v{v}"
        x, y = [read(f).astype("d").reshape(1080, 1920, 3) for f in (a,b)]
        assert np.isfinite(y).all() and y.min() >= 0
        u = fields(a, ref_sizes(a))
        shape = read(b, "_shape").reshape(-1, 3)
        w = fields(b, [(i, 3*(3*n+m)) for i,n,m in shape])
        cells = u.keys() & w.keys()
        num = sum(np.sum((u[i]-w[i])**2) for i in cells)
        den = sum(np.sum(u[i]**2) for i in cells)
        print(scene, v, -10*np.log10(np.mean((srgb(x)-srgb(y))**2)),
              abs(x.mean()-y.mean())/x.mean(), np.sqrt(num/den), len(cells))
PY
```

## Review order

The following local commits are listed in dependency order. The report itself follows them in a separate documentation commit.

| Commit | Change |
|---|---|
| `d7f71536` | Compact visible draws and expand demand on the GPU |
| `724822c3` | Expose a per-cell operator provider and pack FP16 rows |
| `92a9e7fb` | Pin active cells and evict device assets by recency |
| `6e196223` | Assemble active CSR by forward face sampling |
| `0720259d` | Sample lamp power and queue straight line crossings |
| `54867b27` | Relax resident gaze blocks and project Flight patches |
| `651381f6` | Connect streaming passes to device Flight readout |
| `3ffceb72` | Add a multi-view driver and field diagnostics |
| `4d9e1b39` | Register the standalone native gaze target |
| `4a9e57f8` | Restrict the camera vertex interface to read-only data |
| `15e11150` | Budget continued source lines from free passage |
| `5cd43bfe` | Allow denser transport sampling on compact graphs |
| `5206d479` | Collapse repeated subgroup frontier inserts |
| `7ed9105c` | Split long transport and response rows across lanes |
| `d1185338` | Measure passivity before summing private rings |
| `b964ca32` | Carry scattered emission from inside lamp cells |
| `2ca08814` | Compact cached samples for active subsets |
