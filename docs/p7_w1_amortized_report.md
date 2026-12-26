# Amortized U8 global illumination and live Flight relighting

## 进展概览

### 第一步　压缩光传输表

**目标与行动**　在显卡上直接压缩每行权重，保留原有的分组和单精度累加。**难点与办法**　短行的比例因子和索引也占显存，因此分别统计权重和整张表。**结果与后续**　四个场景的整表相对单精度节省 39.61% 到 57.22%，收敛后的最大场误差为 0.06755%。需要分别评估独占显卡和共享显卡的耗时。

### 第二步　逐帧更新间接光

**目标与行动**　从上一帧继续迭代，每帧只做两轮或四轮。**难点与办法**　光源突变时保留上一帧会产生色彩滞后。对位置固定的少量光源，预先分别求解，切换时按新颜色在显卡上组合，再进行指定轮数的迭代。**结果与后续**　工坊在共享显卡上每帧两轮的中位耗时约为 0.89 毫秒，四轮有超时。建议先用两轮并监测长帧。

### 第三步　让灯光变化传到可见表面

**目标与行动**　独立开关工坊射灯和壁架灯带，并与重新求解的画面对比。**难点与办法**　同一区域的桌面和墙面受光不同，单靠区域总能量会在关闭射灯时高估亮度。用单灯预计算结果修正局部差异。**结果与后续**　关闭射灯后的画面从 31.30 提升到 45.81 分贝，平均亮度偏差降至约 0.33%。固定场景可在切换当帧生效，移动灯具或改变几何后需重建预计算数据。

## Engine contract

`bolt_vulkan_amortized` is opt-in. The two compute sources and the checker leave the existing solver and Flight pipelines unchanged. The checker uses the existing classic render pass and framebuffer for visibility and spot shadows, compute ray queries on the region TLAS for transport and the scene TLAS for Flight. Device selection goes through `VkContext`. Measurements used device 0, a GeForce RTX 3090 with 32-lane subgroups.

1. Construct `GpuU8OperatorAssets(ctx, cell_assets, links)` from live GPU buffers or the solve stage of `SnapshotGpu`. The compute packer reads storage buffers directly, including native FP16 input. The new assets own all runtime data. The original FP tables may be released after packing. Keep the context and compressed tables alive for the solver.
2. Construct `AmortizedSolverGpu(assets, group_count, deposits, response_rounds)`. Each `DynamicSource{unknown, group, value}` contributes RGB via a sparse per-unknown list. Overlapping groups are allowed. The IN mask routes contributions to `laid_in` or `S`. Pass 1 to 4096 groups with finite nonnegative RGB multipliers. The 64 KiB update limit and storage buffer range apply.
3. Run `step_frame(full, unit)` and then `attach_flight(assembled, scene, field, mapping, unit_fields)` once. Keep the original scene and field alive. Optional isolated fields are needed only during attachment. Include source assignments for environment, materials, points, spots and suns in `FlightLightGroups`. Empty assignments use group zero.
4. Call `step_frame(k, DynamicLightScale{groups, predict}, restart)` with any positive round count. Same-queue Flight consumes `flight_scene()` and `flight_field()` as borrowed views. `u()` and `in_field()` have stable buffer handles. Finish external consumers before destroying their resources. Cross-queue access requires caller synchronization.

### Operator and iteration

The packer retains column IDs, the original 16-byte row records and offsets, and a separate FP32 maximum for each nonempty row. For nonnegative weights, `q = round(255 w / max_row)` gives at most half a quantization step per component, up to FP32 rounding. Zero peaks encode zero. F and G share one peak across RGB and one `packUnorm4x8` word per entry. H uses four scalar bytes per word. Atomic OR into cleared H words handles adjacent rows sharing a word at setup. Runtime uses `unpackUnorm4x8`, FP32 accumulation and one final scale per row. A workgroup of 128 serves 1-lane, 8-lane or whole-subgroup rows. Supported subgroup widths divide 128 and are at least 8.

The internal iterate `v` keeps G deposits on IN. The update is

```text
b       = S + (F + G) laid_in
x       = v + H v
v_next  = b + (F + G) x
```

Restart initializes `v = b`. Every round prepares the alternate buffer with `b` and ends with a fresh `x`, including the final round. Publication zeros IN in `u` and writes `x + laid_in` on IN in `in_field`, zero elsewhere. A single command buffer and submission update scales, refresh the RHS when needed, run exactly k rounds, publish the field and relight Flight. No convergence test, CPU transfer of field values or GPU-to-CPU-to-GPU feedback occurs in this path. Three command buffers have reuse fences. A producer that laps the queue can block. `last_timing()` explicitly waits, and the checker alone downloads fields and images for diagnostics.

With `response_rounds = 0` the solver applies F and G to changed deposits on device. A proportional RGB change can rescale the previous x, except when restoring a channel from black. With a positive count, setup solves each isolated source and caches its converged x and b. On a change, `predict=true` recombines both fields before the k rounds, removing dependence on the old iterate even when restoring from black. `predict=false` recombines only b and keeps the old x for the step-response measurement. Unchanged frames reuse the previous iterate. The checker enables this cache for up to four groups unless `--uncached` is supplied.

### From incident energy to patches

The shader reduces incident RGB over each cell's IN entries using tiles of up to 1024 entries and a second reduction per cell. It captures a unit-gain reference once. The channel ratio `R = E_live / E_ref` falls back to the ratio of cell RGB sums below a reference of 1e-20, then to mean source gain if the entire cell is dark. A ratio alone cannot recover detail in a dark reference or separate two lamps illuminating different parts of one cell.

For each patch irradiance, signed slope and triangle irradiance P, optional calibration uses G−1 isolated lights with the last group as the anchor. All products are channelwise.

```text
D_i    = P_i − P_ref R_i
P_live = P_ref R_live + sum over i < G−1 of (scale_i − scale_last) D_i
```

Setup measures each `R_i` from the cached unit response after one extra round. The checker builds each `P_i` from an independent isolated CPU solve and Flight upload. It stores residuals on device. The mixed-light target images never enter calibration. The shader clamps irradiances to nonnegative values and preserves signed slopes and triangle metadata. Patch count mismatches fail, and unmatched centroids or normals use zero correction. Corrections cancel at uniform gain. The original field is immutable. The working copy disables any separate pre-calibrated patch override. Direct emission and sky RGB update on changes while keeping the geometry, sampling CDF, visibility, and shadow maps fixed. This measures lighting changes with fixed source support, geometry and materials. Moving lights, changing transport and rebuilding caustics are outside this update.

## Measurements

All primary runs used n=8, K=4. Live image tests used 1920×1080 and both g=2 and g=1. GPU timings cover GI solve and Flight field update only. They exclude setup, rasterization, Flight rendering, readback and CPU comparison. Shared compute jobs were active during the principal live sweep. Utilization samples ranged up to 100%. GPU timestamps include scheduling interruptions. The tables retain over-budget samples.

### Memory

Counts are exact Vulkan buffer lengths excluding allocator alignment, temporary input copies, pipelines and vectors. Baselines sum `GpuCellAssetTable::vram_bytes` and `GpuTransportLinks::vram_bytes` including their auxiliary metadata. U8 stores just the runtime bucket records, columns, quantized values, scales and IN mask. To recover exact savings in bytes multiply the saved 32-bit words by four.

| Scene | U8 table bytes | Words saved vs FP32 | Reduction | Words saved vs FP16 | Reduction |
|---|---|---|---|---|---|
| enclosure | 4,542,884 | 744,906 | 39.61% | 343,923 | 23.24% |
| blog_spheres | 11,686,616 | 2,822,930 | 49.14% | 1,094,789 | 27.26% |
| workshop | 170,579,744 | 57,033,505 | 57.22% | 19,643,227 | 31.54% |
| reading_room | 275,124,828 | 81,190,044 | 54.14% | 29,782,788 | 30.22% |

The weights-only comparison includes all U8 row scales and H tail padding.

| Scene | FP32 bytes | FP16 bytes | U8 bytes | Saved vs FP32 | Saved vs FP16 |
|---|---|---|---|---|---|
| enclosure | 3,207,864 | 1,603,932 | 1,037,956 | 67.64% | 35.29% |
| blog_spheres | 13,825,128 | 6,912,564 | 3,885,852 | 71.89% | 43.79% |
| workshop | 299,122,228 | 149,561,116 | 77,355,800 | 74.14% | 48.28% |
| reading_room | 411,258,052 | 205,629,028 | 112,032,664 | 72.76% | 45.52% |

Solver state adds seven FP32 vec4 vectors per unknown, 4 bytes per CSR offset, 16 per source term and 16 per group. Optional cached responses cost 32 bytes per group per unknown. The Flight column includes mutable copies, reduction maps, scratch and corrections. These allocations are additional to the operator table. The checker keeps full-precision inputs resident for comparison.

| Scene | Groups | Cached x and b bytes | Extra Flight bytes |
|---|---|---|---|
| enclosure | 2 | 4,956,032 | 909,428 |
| blog_spheres | 1 | 4,072,448 | 2,776,560 |
| workshop | 3 | 52,964,448 | 14,231,964 |

Adding the cached responses and live Flight buffers to the U8 table gives 237,776,156 bytes for Workshop, still 11,376,496 bytes below its FP16 table alone. For Enclosure and Blog spheres the same sum exceeds their FP16 tables by 4,489,768 and 2,469,852 bytes respectively. These comparisons exclude solver vectors and the base Flight scene. Choose the uncached path if the extra fixed-light storage outweighs the benefit of immediate switches.

Workshop uses the residual ray deposits for the overhead spot and separate field groups for `light_strip` and `skylight`. The patch layouts had 3,524 patches for each isolated field and the reference. Two correction arrays add 8,883,520 bytes over the ratio-only 5,348,444 bytes. Enclosure has one populated ceiling group and an empty residual. Blog spheres has one aggregate source. The live checker groups ray deposits together and requires distinct emissive materials for independent field lights. Engine callers can provide a finer decomposition if they have per-lamp deposits.

### Convergence and GPU cost per round

Four FP32 snapshots use GPU-built transport links. `SolverGpu` with the same tables, stop tolerance 1e-7 and check interval 4 is the field reference. U8 runs `max(64, reference rounds + 12)`, followed by one additional stability step. The gates are relative u error below 0.5% and final-step change at most 1e-6. Errors use the L2 norm over RGB, with absolute error for a zero reference. The incident-field metric is separate. This compares the runtime operator against its own FP32 inputs. Different transport sampling can change the result from a CPU H quantization study.

| Scene | FP32 rounds | U8 rounds | u error % | Incident error % | Extra step relative Δ | Timed rounds |
|---|---|---|---|---|---|---|
| enclosure | 72 | 84 | 0.02372 | 0.31840 | 1.522e-09 | 76 |
| blog_spheres | 60 | 72 | 0.06755 | 0.31852 | 6.322e-09 | 60 |
| workshop | 52 | 64 | 0.041519 | 0.24544 | 3.39e-09 | 52 |
| reading_room | 52 | 64 | 0.02803 | 0.04856 | 1.241e-09 | 52 |

Each timing is the median of seven GPU measurements after one warmup. The checker divides both times by the converged FP16 round count in that pair. FP16 includes its standard convergence checks. U8 executes a fixed batch with unchanged RHS and publishes once. These are amortized solver costs. The busy sweep shows how concurrent jobs can reverse the timing order. Load is a utilization sample immediately before each scene.

| Scene | Load % | U8 ms | FP16 ms | FP16 / U8 | Busy load % | Busy U8 ms | Busy FP16 ms |
|---|---|---|---|---|---|---|---|
| enclosure | 53 | 0.02892 | 0.03772 | 1.30 | 84 | 0.05781 | 0.03470 |
| blog_spheres | 15 | 0.05508 | 0.06889 | 1.25 | 83 | 0.13101 | 0.06550 |
| workshop | 0 | 0.42182 | 0.59850 | 1.42 | 100 | 1.58251 | 1.25021 |
| reading_room | 17 | 0.85371 | 0.94836 | 1.11 | 100 | 2.87675 | 2.41056 |

### Lighting references and accuracy

The live checker splits original deposits using the source-carrier tags and applies each gain to the appropriate source and first-event history. Field targets are freshly converged FP32 GPU solves. Image targets are separate CPU solves from the changed S, laid-in, incident, first-boundary, first-exit, first-emission and after-first terms with the original local Flight data. They include the standard second-order correction, complement rebuild and fresh Flight upload. A separate host-side reference path scales direct emitters. Flight then renders with the same view, shadow maps, stream 11, fixed sampling distribution and g. The reference measures agreement with the existing renderer under matched sampling.

The color step applies linear RGB gains (0.15, 0.85, 1.25) to all sources, half applies (0.5, 0.5, 0.5), and off zeros all sources. Spot and strip cases extinguish only that group. PSNR uses all floating-point sRGB samples after clamping linear RGB to [0,1] and applying the sRGB transfer curve, peak one, before PPM quantization. Infinity means identical encoded samples. Mean is the arithmetic mean of unclamped linear RGB channels. Bias is relative to the reference mean. Exact black uses absolute bias zero.

The next table compares the first predicted frame (k=2) and the same lighting after a full extra solve. The isolated first step immediately follows a long reset batch and can be slower than sustained switches. Both means and bias use the final image.

| Scene | Change | g | First ms | First dB | First u % | Final dB | Final u % | Mean | GT mean | Bias % |
|---|---|---|---|---|---|---|---|---|---|---|
| enclosure | tint | 2 | 0.098 | 135.64 | 0.02359 | 135.53 | 0.02359 | 0.13463301 | 0.13463300 | <0.00001 |
| enclosure | tint | 1 | 0.092 | 135.64 | 0.02359 | 135.52 | 0.02359 | 0.13463489 | 0.13463488 | <0.00001 |
| enclosure | half | 2 | 0.090 | 156.64 | 0.02372 | 146.98 | 0.02372 | 0.09389899 | 0.09389898 | <0.00001 |
| enclosure | half | 1 | 0.090 | 156.60 | 0.02372 | 146.94 | 0.02372 | 0.09390131 | 0.09390130 | <0.00001 |
| enclosure | off | 2 | 0.091 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| enclosure | off | 1 | 0.092 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| blog_spheres | tint | 2 | 0.158 | 119.64 | 0.06487 | 119.64 | 0.06487 | 0.03409998 | 0.03409989 | 0.00026 |
| blog_spheres | tint | 1 | 0.157 | 119.63 | 0.06487 | 119.63 | 0.06487 | 0.03409580 | 0.03409572 | 0.00026 |
| blog_spheres | half | 2 | 0.157 | ∞ | 0.06755 | 175.14 | 0.06755 | 0.02434511 | 0.02434511 | 0 |
| blog_spheres | half | 1 | 0.155 | ∞ | 0.06755 | 175.17 | 0.06755 | 0.02434112 | 0.02434112 | 0 |
| blog_spheres | off | 2 | 0.153 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| blog_spheres | off | 1 | 0.156 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| workshop | tint | 2 | 3.400 | 156.89 | 0.04000 | 156.89 | 0.04000 | 0.06048453 | 0.06048453 | <0.00001 |
| workshop | tint | 1 | 3.415 | 156.89 | 0.04000 | 156.89 | 0.04000 | 0.06048453 | 0.06048453 | <0.00001 |
| workshop | half | 2 | 5.835 | 167.33 | 0.041519 | 167.91 | 0.041519 | 0.05473118 | 0.05473118 | <0.00001 |
| workshop | half | 1 | 1.472 | 167.33 | 0.041519 | 167.91 | 0.041519 | 0.05473118 | 0.05473118 | <0.00001 |
| workshop | off | 2 | 3.389 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| workshop | off | 1 | 3.381 | ∞ | 0 | ∞ | 0 | 0 | 0 | 0 |
| workshop | spot off | 2 | 3.421 | 45.81 | 0.03535 | 45.81 | 0.03535 | 0.06469985 | 0.06448868 | 0.32745 |
| workshop | spot off | 1 | 1.189 | 45.81 | 0.03535 | 45.81 | 0.03535 | 0.06469985 | 0.06448868 | 0.32745 |
| workshop | strip off | 2 | 1.360 | 87.70 | 0.04085 | 87.70 | 0.04085 | 0.09429103 | 0.09429072 | 0.00033 |
| workshop | strip off | 1 | 3.407 | 87.70 | 0.04085 | 87.70 | 0.04085 | 0.09429103 | 0.09429072 | 0.00033 |

An earlier ratio-only Workshop run at g=2 reached 31.30 dB for spot off (0.071594 against 0.064489, +11.02%) and 38.39 dB for strip off (0.092383 against 0.094291). Calibration brings spot off to 45.81 dB with +0.327% mean bias and strip off to 87.70 dB. The spot-off residual includes spatial error. A cached switch removes stale history, but cannot guarantee exact agreement with a newly built complement. With all lights off the first frame was exactly black. A single k=1 frame restored the unit field to at least 155.49 dB in the live runs. Unit gain at initial attachment reproduced the original Flight pixels bit for bit.

### Ordinary warm start

The checker restarts at full illumination, runs frames 0–4 at unit gain, then switches on frame 5. Offset +0 is that first changed frame. Offsets +0…+29 correspond to frames 5…34. The following experiment deliberately disables x prediction while retaining GPU RHS updates and spatial correction. The first offsets exceeding each PSNR threshold count elapsed frames since the change. Add one to count rendered changed frames. Each timing column is the median of its own 30 samples. Hits include totals at or below 2 ms. Worst is the largest measured solve plus patch sum.

| Scene | Change | g | k | Solve ms | Patch ms | Total ms | Worst ms | Hits | >35 dB | >40 dB |
|---|---|---|---|---|---|---|---|---|---|---|
| enclosure | tint | 2 | 2 | 0.0648 | 0.0154 | 0.0799 | 0.0924 | 30/30 | +5 | +7 |
| enclosure | tint | 2 | 4 | 0.1176 | 0.0154 | 0.1328 | 0.1456 | 30/30 | +2 | +3 |
| enclosure | tint | 1 | 2 | 0.0649 | 0.0153 | 0.0798 | 0.0933 | 30/30 | +5 | +7 |
| enclosure | tint | 1 | 4 | 0.1172 | 0.0154 | 0.1324 | 0.1468 | 30/30 | +2 | +3 |
| blog_spheres | tint | 2 | 2 | 0.1167 | 0.0205 | 0.1376 | 0.1563 | 30/30 | +2 | +4 |
| blog_spheres | tint | 2 | 4 | 0.2213 | 0.0205 | 0.2422 | 0.2629 | 30/30 | +1 | +2 |
| blog_spheres | tint | 1 | 2 | 0.1169 | 0.0208 | 0.1379 | 0.1571 | 30/30 | +2 | +4 |
| blog_spheres | tint | 1 | 4 | 0.2210 | 0.0205 | 0.2420 | 0.2610 | 30/30 | +1 | +2 |
| workshop | tint | 2 | 2 | 0.8452 | 0.0389 | 0.8843 | 0.9614 | 30/30 | +3 | +4 |
| workshop | tint | 2 | 4 | 4.0596 | 0.0387 | 4.0986 | 5.3404 | 1/30 | +1 | +2 |
| workshop | tint | 1 | 2 | 0.8432 | 0.0389 | 0.8825 | 3.3795 | 29/30 | +3 | +4 |
| workshop | tint | 1 | 4 | 4.0620 | 0.0387 | 4.1009 | 5.4548 | 0/30 | +1 | +2 |
| workshop | spot off | 2 | 2 | 0.8464 | 0.0389 | 0.8857 | 0.9719 | 30/30 | +1 | +2 |
| workshop | spot off | 2 | 4 | 4.0500 | 0.0388 | 4.0889 | 4.3311 | 0/30 | +0 | +1 |
| workshop | spot off | 1 | 2 | 0.8467 | 0.0389 | 0.8856 | 0.9565 | 30/30 | +1 | +2 |
| workshop | spot off | 1 | 4 | 4.0577 | 0.0389 | 4.0966 | 4.3294 | 0/30 | +0 | +1 |

In the two-round Workshop cases, 119 of 120 frames met budget. At g=1, offset +0 of the tint change included a 2.437 ms patch interval. The other 479 warm-start samples across all scenes stayed below 0.1 ms for the patch stage. Four rounds missed the Workshop target under high load. The thresholds describe image quality even when the timing gate fails.

### Switching every frame

Each run alternates between the target and unit gain 15 times with prediction enabled. It renders all 30 frames and compares the last changed frame with the new target and the last restored frame with the all-on original. The entire x estimate is recomputed on each switch. Quality measurements in this table apply to that last pair, and timing statistics cover all 30 frames.

| Scene | Change | g | k | Solve ms | Patch ms | Total ms | Worst ms | Hits | Changed dB | Restored dB | Changed u % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| enclosure | tint | 2 | 2 | 0.0744 | 0.0158 | 0.0903 | 0.1077 | 30/30 | 135.64 | 154.06 | 0.02359 |
| enclosure | tint | 2 | 4 | 0.1271 | 0.0158 | 0.1428 | 0.1590 | 30/30 | 135.63 | 150.78 | 0.02359 |
| enclosure | tint | 1 | 2 | 0.0743 | 0.0161 | 0.0903 | 0.1015 | 30/30 | 135.64 | 154.04 | 0.02359 |
| enclosure | tint | 1 | 4 | 0.1270 | 0.0164 | 0.1428 | 0.1534 | 30/30 | 135.63 | 150.75 | 0.02359 |
| enclosure | off | 2 | 2 | 0.0741 | 0.0163 | 0.0902 | 0.1141 | 30/30 | ∞ | 154.06 | 0 |
| enclosure | off | 2 | 4 | 0.1268 | 0.0156 | 0.1425 | 0.1594 | 30/30 | ∞ | 150.78 | 0 |
| enclosure | off | 1 | 2 | 0.0740 | 0.0156 | 0.0897 | 0.0966 | 30/30 | ∞ | 154.04 | 0 |
| enclosure | off | 1 | 4 | 0.1266 | 0.0159 | 0.1425 | 0.1597 | 30/30 | ∞ | 150.75 | 0 |
| blog_spheres | tint | 2 | 2 | 0.1339 | 0.0215 | 0.1558 | 0.1612 | 30/30 | 119.64 | ∞ | 0.06487 |
| blog_spheres | tint | 2 | 4 | 0.2383 | 0.0215 | 0.2603 | 0.2660 | 30/30 | 119.64 | ∞ | 0.06487 |
| blog_spheres | tint | 1 | 2 | 0.1336 | 0.0215 | 0.1547 | 0.1697 | 30/30 | 119.63 | ∞ | 0.06487 |
| blog_spheres | tint | 1 | 4 | 0.2383 | 0.0212 | 0.2594 | 0.2767 | 30/30 | 119.63 | ∞ | 0.06487 |
| blog_spheres | off | 2 | 2 | 0.1336 | 0.0215 | 0.1551 | 0.1606 | 30/30 | ∞ | ∞ | 0 |
| blog_spheres | off | 2 | 4 | 0.2383 | 0.0215 | 0.2596 | 0.2659 | 30/30 | ∞ | ∞ | 0 |
| blog_spheres | off | 1 | 2 | 0.1339 | 0.0215 | 0.1553 | 0.1715 | 30/30 | ∞ | ∞ | 0 |
| blog_spheres | off | 1 | 4 | 0.2384 | 0.0215 | 0.2596 | 0.2667 | 30/30 | ∞ | ∞ | 0 |
| workshop | tint | 2 | 2 | 0.9569 | 0.0404 | 0.9976 | 1.0121 | 30/30 | 156.89 | 165.70 | 0.04000 |
| workshop | tint | 2 | 4 | 4.2158 | 0.0400 | 4.2564 | 5.5020 | 0/30 | 156.89 | 166.34 | 0.04000 |
| workshop | tint | 1 | 2 | 0.9582 | 0.0400 | 0.9991 | 1.0107 | 30/30 | 156.89 | 165.70 | 0.04000 |
| workshop | tint | 1 | 4 | 5.2954 | 0.0399 | 5.3359 | 6.7265 | 0/30 | 156.89 | 166.34 | 0.04000 |
| workshop | off | 2 | 2 | 0.9558 | 0.0399 | 0.9961 | 4.2797 | 28/30 | ∞ | 165.70 | 0 |
| workshop | off | 2 | 4 | 4.1684 | 0.0399 | 4.2073 | 5.4171 | 0/30 | ∞ | 166.34 | 0 |
| workshop | off | 1 | 2 | 0.9567 | 0.0402 | 0.9969 | 3.4072 | 29/30 | ∞ | 165.70 | 0 |
| workshop | off | 1 | 4 | 4.1656 | 0.0401 | 4.2055 | 6.9836 | 0/30 | ∞ | 166.34 | 0 |
| workshop | spot off | 2 | 2 | 0.9569 | 0.0399 | 0.9969 | 3.4195 | 29/30 | 45.81 | 165.70 | 0.03535 |
| workshop | spot off | 2 | 4 | 4.1723 | 0.0399 | 4.2126 | 4.6212 | 0/30 | 45.81 | 166.34 | 0.03535 |
| workshop | spot off | 1 | 2 | 0.9562 | 0.0399 | 0.9963 | 3.4183 | 29/30 | 45.81 | 165.70 | 0.03535 |
| workshop | spot off | 1 | 4 | 4.1665 | 0.0397 | 4.2064 | 4.7611 | 0/30 | 45.81 | 166.34 | 0.03535 |

For g=2 and k=2 the cached tint and spot switches already cleared both thresholds at +0 in the isolated first-frame checks, as did the final target frames of the alternating runs. The repeated Workshop test met budget on 175 of 180 two-round frames across the two g settings. Cached switching prevents iterative color lag here. The over-budget tails preclude a universal 2 ms guarantee.

### Workshop repeats and snapshot limits

The following repeat uses the same final binary at g=2 under changing GPU load. A second run uses a full-resolution FP32 snapshot. Snapshot v2 carries aggregate S and laid-in values without the per-light CPU histories, so the checker supports a common gain and uses linear scaling of the unit Flight render for snapshot image comparisons. Its field reference still uses a full GPU solve. The snapshot results do not validate individual lamp changes.

| Source | Mode | Change | k | Solve ms | Patch ms | Total ms | Worst ms | Hits | >35 dB | >40 dB |
|---|---|---|---|---|---|---|---|---|---|---|
| Live | Warm | tint | 2 | 0.8471 | 0.0389 | 0.8852 | 0.9572 | 30/30 | +3 | +4 |
| Live | Warm | tint | 4 | 1.9003 | 0.0384 | 1.9381 | 6.2230 | 20/30 | +1 | +2 |
| Live | Warm | spot off | 2 | 0.8451 | 0.0384 | 0.8835 | 0.9565 | 30/30 | +1 | +2 |
| Live | Warm | spot off | 4 | 1.9008 | 0.0382 | 1.9389 | 6.2332 | 19/30 | +0 | +1 |
| Live | Alternating | tint | 2 | 0.9559 | 0.0395 | 0.9955 | 1.0230 | 30/30 | — | — |
| Live | Alternating | tint | 4 | 1.9988 | 0.0392 | 2.0375 | 4.1052 | 4/30 | — | — |
| Live | Alternating | off | 2 | 0.9576 | 0.0399 | 0.9978 | 1.1844 | 30/30 | — | — |
| Live | Alternating | off | 4 | 2.0028 | 0.0390 | 2.0417 | 4.15 | 10/30 | — | — |
| Live | Alternating | spot off | 2 | 0.9553 | 0.0399 | 0.9949 | 1.014 | 30/30 | — | — |
| Live | Alternating | spot off | 4 | 1.9958 | 0.0390 | 2.0348 | 2.9298 | 7/30 | — | — |
| Snapshot | Warm | tint | 2 | 0.8790 | 0.0266 | 0.9060 | 0.9573 | 30/30 | +3 | +4 |
| Snapshot | Warm | tint | 4 | 1.8115 | 0.0256 | 1.8371 | 3.9907 | 21/30 | +1 | +2 |
| Snapshot | Alternating | tint | 2 | 0.9114 | 0.0276 | 0.9391 | 0.9550 | 30/30 | — | — |
| Snapshot | Alternating | tint | 4 | 1.8974 | 0.0274 | 1.9239 | 4.0568 | 20/30 | — | — |
| Snapshot | Alternating | off | 2 | 0.9124 | 0.0276 | 0.9407 | 0.9731 | 30/30 | — | — |
| Snapshot | Alternating | off | 4 | 1.8912 | 0.0274 | 1.9185 | 4.0506 | 28/30 | — | — |

The live repeat reached a four-round median below 2 ms for tint, yet only 20 of 30 frames met budget. The two-round path is the practical choice on this shared GPU. A separate native FP16 snapshot smoke test at 320×180, n=4, K=2 and g=1 passed with 0.12123% u error against the stored-precision FP16 reference. One cannot recover an FP32 reference from the half-only file.

## Frame samples

Each row pairs the two round counts at a single offset. Values are GPU solve time in ms, GPU patch update time in ms, relative u error in percent and sRGB PSNR in dB. Each block compares both k values against the same converged target. All offsets are available in the checker output.

### enclosure · tint

| g | Offset | k=2 solve | Patch | u % | dB | k=4 solve | Patch | u % | dB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | +0 | 0.0746 | 0.0179 | 8.69860 | 22.97 | 0.1272 | 0.0184 | 4.93044 | 25.46 |
| 2 | +1 | 0.0643 | 0.0154 | 4.93044 | 25.46 | 0.1177 | 0.015 | 1.64820 | 30.82 |
| 2 | +2 | 0.0654 | 0.0149 | 2.81707 | 28.20 | 0.1178 | 0.0151 | 0.58082 | 36.06 |
| 2 | +3 | 0.0643 | 0.0154 | 1.64820 | 30.82 | 0.1169 | 0.0151 | 0.21261 | 41.33 |
| 2 | +4 | 0.0647 | 0.0146 | 0.97536 | 33.44 | 0.1174 | 0.0155 | 0.08331 | 46.71 |
| 2 | +6 | 0.0648 | 0.0156 | 0.34967 | 38.68 | 0.1162 | 0.0154 | 0.02705 | 57.75 |
| 2 | +10 | 0.0640 | 0.0154 | 0.05525 | 49.44 | 0.1184 | 0.0154 | 0.02361 | 80.18 |
| 2 | +20 | 0.0652 | 0.0154 | 0.02362 | 77.38 | 0.1166 | 0.0154 | 0.02359 | 131.85 |
| 1 | +0 | 0.0759 | 0.0174 | 8.69860 | 22.96 | 0.1283 | 0.0184 | 4.93044 | 25.45 |
| 1 | +1 | 0.0651 | 0.014 | 4.93044 | 25.45 | 0.1173 | 0.0148 | 1.64820 | 30.81 |
| 1 | +2 | 0.0651 | 0.0148 | 2.81707 | 28.18 | 0.1166 | 0.0160 | 0.58082 | 36.04 |
| 1 | +3 | 0.0666 | 0.014 | 1.64820 | 30.81 | 0.1170 | 0.014 | 0.21261 | 41.31 |
| 1 | +4 | 0.0652 | 0.0155 | 0.97536 | 33.43 | 0.1219 | 0.014 | 0.08331 | 46.69 |
| 1 | +6 | 0.0639 | 0.0154 | 0.34967 | 38.66 | 0.1177 | 0.014 | 0.02705 | 57.73 |
| 1 | +10 | 0.0655 | 0.0147 | 0.05525 | 49.42 | 0.1182 | 0.014 | 0.02361 | 80.15 |
| 1 | +20 | 0.0650 | 0.0153 | 0.02362 | 77.35 | 0.1179 | 0.0159 | 0.02359 | 131.83 |

### blog_spheres · tint

| g | Offset | k=2 solve | Patch | u % | dB | k=4 solve | Patch | u % | dB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | +0 | 0.1327 | 0.0236 | 42.62862 | 27.94 | 0.2387 | 0.0242 | 24.97651 | 31.85 |
| 2 | +1 | 0.1161 | 0.0205 | 24.97651 | 31.85 | 0.2206 | 0.0215 | 8.91548 | 39.47 |
| 2 | +2 | 0.1175 | 0.0205 | 14.94248 | 35.45 | 0.2223 | 0.0215 | 3.19039 | 47.73 |
| 2 | +3 | 0.1166 | 0.0212 | 8.91548 | 39.47 | 0.2200 | 0.0205 | 1.14170 | 56.33 |
| 2 | +4 | 0.1156 | 0.0205 | 5.33493 | 43.52 | 0.2259 | 0.0205 | 0.40985 | 65.07 |
| 2 | +6 | 0.1169 | 0.0212 | 1.90878 | 52.00 | 0.2214 | 0.0215 | 0.07929 | 82.68 |
| 2 | +10 | 0.1168 | 0.0205 | 0.24826 | 69.46 | 0.2222 | 0.0205 | 0.06478 | 115.76 |
| 2 | +20 | 0.1173 | 0.0205 | 0.06473 | 112.65 | 0.2211 | 0.0205 | 0.06487 | 119.64 |
| 1 | +0 | 0.1335 | 0.0236 | 42.62862 | 27.93 | 0.2379 | 0.0231 | 24.97651 | 31.85 |
| 1 | +1 | 0.1169 | 0.0215 | 24.97651 | 31.85 | 0.2226 | 0.0215 | 8.91548 | 39.46 |
| 1 | +2 | 0.1164 | 0.0205 | 14.94248 | 35.44 | 0.2221 | 0.0205 | 3.19039 | 47.72 |
| 1 | +3 | 0.1173 | 0.0211 | 8.91548 | 39.46 | 0.2205 | 0.0200 | 1.14170 | 56.31 |
| 1 | +4 | 0.1170 | 0.0205 | 5.33493 | 43.51 | 0.2215 | 0.0205 | 0.40985 | 65.05 |
| 1 | +6 | 0.1169 | 0.0205 | 1.90878 | 51.98 | 0.2212 | 0.0217 | 0.07929 | 82.66 |
| 1 | +10 | 0.1171 | 0.0207 | 0.24826 | 69.44 | 0.2214 | 0.0199 | 0.06478 | 115.75 |
| 1 | +20 | 0.1160 | 0.0204 | 0.06473 | 112.63 | 0.2201 | 0.0211 | 0.06487 | 119.63 |

### workshop · tint

| g | Offset | k=2 solve | Patch | u % | dB | k=4 solve | Patch | u % | dB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | +0 | 0.9184 | 0.0430 | 27.48104 | 22.93 | 4.1987 | 0.0426 | 16.25172 | 26.86 |
| 2 | +1 | 0.8623 | 0.0389 | 16.25172 | 26.86 | 4.2213 | 0.0393 | 4.95551 | 35.52 |
| 2 | +2 | 0.8435 | 0.0390 | 8.80836 | 31.07 | 4.0612 | 0.0394 | 1.53360 | 44.97 |
| 2 | +3 | 0.8438 | 0.0389 | 4.95551 | 35.52 | 4.0922 | 0.0387 | 0.47636 | 54.80 |
| 2 | +4 | 0.8572 | 0.0379 | 2.74828 | 40.18 | 3.9669 | 0.0392 | 0.1514 | 64.77 |
| 2 | +6 | 0.8503 | 0.0399 | 0.85379 | 49.86 | 3.9607 | 0.0388 | 0.04172 | 84.84 |
| 2 | +10 | 0.8468 | 0.0379 | 0.08984 | 69.79 | 1.9277 | 0.0379 | 0.03999 | 125.03 |
| 2 | +20 | 0.8383 | 0.0389 | 0.03998 | 120.01 | 5.2111 | 0.0382 | 0.04000 | 156.89 |
| 1 | +0 | 0.9423 | 2.4372 | 27.48104 | 22.93 | 5.4122 | 0.0426 | 16.25172 | 26.86 |
| 1 | +1 | 0.8433 | 0.0399 | 16.25172 | 26.86 | 5.2165 | 0.0388 | 4.95551 | 35.52 |
| 1 | +2 | 0.8529 | 0.0389 | 8.80836 | 31.07 | 4.0853 | 0.0392 | 1.53360 | 44.97 |
| 1 | +3 | 0.8355 | 0.0397 | 4.95551 | 35.52 | 4.2472 | 0.0389 | 0.47636 | 54.80 |
| 1 | +4 | 0.8391 | 0.0389 | 2.74828 | 40.18 | 4.0467 | 0.0382 | 0.1514 | 64.77 |
| 1 | +6 | 0.8419 | 0.0390 | 0.85379 | 49.86 | 4.4096 | 0.0393 | 0.04172 | 84.84 |
| 1 | +10 | 0.8491 | 0.0379 | 0.08984 | 69.79 | 4.1380 | 0.0389 | 0.03999 | 125.03 |
| 1 | +20 | 0.8430 | 0.0388 | 0.03998 | 120.01 | 4.0649 | 0.0392 | 0.04000 | 156.89 |

### workshop · spot off

| g | Offset | k=2 solve | Patch | u % | dB | k=4 solve | Patch | u % | dB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | +0 | 0.9284 | 0.0435 | 15.19192 | 32.20 | 4.1308 | 0.0439 | 5.81271 | 36.82 |
| 2 | +1 | 0.8464 | 0.0394 | 5.81271 | 36.82 | 4.0820 | 0.0391 | 1.83484 | 43.07 |
| 2 | +2 | 0.8384 | 0.0374 | 3.50933 | 40.52 | 3.9482 | 0.0382 | 0.56445 | 45.20 |
| 2 | +3 | 0.8463 | 0.0404 | 1.83484 | 43.07 | 4.0642 | 0.0390 | 0.17243 | 45.67 |
| 2 | +4 | 0.8489 | 0.0397 | 1.03188 | 44.51 | 3.9887 | 0.0386 | 0.05806 | 45.77 |
| 2 | +6 | 0.8468 | 0.0389 | 0.31264 | 45.52 | 4.0415 | 0.0381 | 0.03450 | 45.81 |
| 2 | +10 | 0.8523 | 0.0389 | 0.04106 | 45.79 | 4.0641 | 0.0379 | 0.03534 | 45.81 |
| 2 | +20 | 0.8308 | 0.0396 | 0.03533 | 45.81 | 4.0444 | 0.0396 | 0.03535 | 45.81 |
| 1 | +0 | 0.9124 | 0.0440 | 15.19192 | 32.20 | 4.0433 | 0.0428 | 5.81271 | 36.82 |
| 1 | +1 | 0.8373 | 0.0383 | 5.81271 | 36.82 | 4.0032 | 0.0389 | 1.83484 | 43.07 |
| 1 | +2 | 0.8426 | 0.0389 | 3.50933 | 40.52 | 4.0796 | 0.0384 | 0.56445 | 45.20 |
| 1 | +3 | 0.8438 | 0.0389 | 1.83484 | 43.07 | 4.0678 | 0.0382 | 0.17243 | 45.67 |
| 1 | +4 | 0.8375 | 0.0399 | 1.03188 | 44.51 | 4.0554 | 0.0382 | 0.05806 | 45.77 |
| 1 | +6 | 0.8485 | 0.0379 | 0.31264 | 45.52 | 4.0938 | 0.0391 | 0.03450 | 45.81 |
| 1 | +10 | 0.8443 | 0.0399 | 0.04106 | 45.79 | 4.0548 | 0.0392 | 0.03534 | 45.81 |
| 1 | +20 | 0.8436 | 0.0389 | 0.03533 | 45.81 | 4.2631 | 0.0395 | 0.03535 | 45.81 |

## Reproduction and validation

Use the Vulkan SDK toolchain on PATH. All output paths below are relative to the worktree root. Use a new output directory for each sweep if keeping earlier samples.

```sh
set -e
export OMP_NUM_THREADS=16
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_WITH_VULKAN=ON
cmake --build cpp/out/build --target vk_hybrid_amortized_check vk_snapshot_replay -j8
python3 tools/backend_includes.py
R=cpp/out/p7
APP=cpp/out/build/vk_hybrid_amortized_check
mkdir -p "$R/snaps" "$R/final" "$R/layer"
for s in enclosure blog_spheres workshop reading_room
do
  cpp/out/build/vk_snapshot_replay --device 0 --n 8 --K 4 --g 2 \
    --dump "$R/snaps/$s.pluma_snap" "$s" 1920 1080
  "$APP" --device 0 --solve-only --snapshot "$R/snaps/$s.pluma_snap"
done
for s in enclosure blog_spheres workshop
do
  "$APP" --device 0 --n 8 --K 4 --both-g --out "$R/final" "$s" > "$R/final_$s.log" 2>&1
done
"$APP" --device 0 --g 2 --snapshot "$R/snaps/workshop.pluma_snap"
"$APP" --device 0 --n 8 --K 4 --g 2 --uncached workshop
```

The live defaults are 1920×1080. A snapshot supplies its own dimensions, n and K. `--out` writes binary P6 samples with suffixes `steady`, `plus0`, `plus1`, `plus3`, `plus10`, `gt`, `switch` and `converged`. The predicted switch uses two rounds. The k-specific samples use the ordinary warm start.

The release build used `-Wall -Wextra -Wpedantic` and the project's Vulkan initializer exception. Both new targets compiled with zero warnings. The include audit followed 8,535 includes over 368 files with zero violations. All 37 independently compiled shader variants and all 38 build-tree modules passed SPIR-V validation. The new shaders are GLSL 460. These commands recheck all four new variants independently.

```sh
S=cpp/shaders/vulkan
for shader in hybrid_solve_u8 hybrid_patch_update
do
  glslc --target-env=vulkan1.3 -O -I "$S" "$S/$shader.comp" -o "$R/$shader.spv"
  spirv-val --target-env vulkan1.3 "$R/$shader.spv"
done
for mode in PACK VECTOR
do
  glslc --target-env=vulkan1.3 -O "-DBOLT_HYBRID_$mode" "$S/hybrid_solve_u8.comp" -o "$R/$mode.spv"
  spirv-val --target-env vulkan1.3 "$R/$mode.spv"
done
for file in cpp/out/build/shaders/*.spv
do
  spirv-val --target-env vulkan1.3 "$file"
done
```

For the validation run, point `VK_LAYER_PATH` at the SDK explicit layer manifests and enable status reporting.

```sh
cat > "$R/layer/vk_layer_settings.txt" <<'SETTINGS'
khronos_validation.enables = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
khronos_validation.validate_sync = true
khronos_validation.report_flags = error,warn,info
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
SETTINGS
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export VK_LAYER_SETTINGS_PATH="$PWD/$R/layer"
export VK_LOADER_DEBUG=layer VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_REPORT_FLAGS=error,warn,info
"$APP" --device 0 --validation --n 4 --K 2 enclosure > "$R/validation_final.log" 2>&1
grep -E 'Loading layer library libVkLayer_khronos_validation.so|Current Enables|NaN/Inf' "$R/validation_final.log"
if grep -Ei 'validation error|VUID-|SYNC-HAZARD|has not been destroyed|leak' "$R/validation_final.log"
then
  exit 1
fi
```

The loader logged loading and unloading `libVkLayer_khronos_validation.so` and the layer status listed `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`. The 1080p Enclosure run exited successfully with zero validation errors, synchronization hazards and leaks. Separate 320×180 Workshop runs at n=4 and K=2 exercised both calibrated and uncached multi-light setups under SyncVal with the same result. The loader warned that the implicit Mesa device selector advertised API 1.2 while the application requested 1.3. No nonfinite field or pixel values were reported. Infinite PSNR denotes a zero difference.

### Visual inspection

All 146 PPMs had complete 1920×1080 RGB payloads. PNG contact sheets and zoom crops showed the initial warm cast fading over several ordinary iterations in the enclosure and on the Workshop wall. The predicted tint agreed visually with the target on the first frame. Glass and mirror edges stayed sharp. Switching the overhead spot off removed the workbench pool and stool shadows while the shelf remained lit. The reverse test preserved the overhead pool. No doubled shadows were visible. Fine sampling noise was visible in the reference and relit soft shadows and shelf details. Images, snapshots and logs remain under the ignored output tree.
