# Stage O1-B | Adaptive directions and Linear U8 with Delta16

**Leader review • P10-W3 • base `f01ad7b0` • GPU 0 • n = 8 • 1920 × 1080**

Keep the compact representation opt-in. The matched mixed grid and the compact matrix pass individually and together on all four scenes. Across 112 measurements of the accepted configurations and their controls, the largest flux error is **0.0560908%**, the lowest continuous sRGB PSNR is **75.50105 dB**, and the largest measured column sum is **1.00000679**. Every accepted solve converged with zero NaN/Inf values in the checked fields and images. The test includes all 48 accepted observations in each three-run series plus 16 under validation.

The main gain is storage. The table compares uniform FP16 with matched mixed U8 using the serial confirmation runs. The percentages use the complete F table and the separate FP32 transport and relation links. F contains the cell coefficients. H transfers flux between cells and G carries the ray continuation relation.

| Scene | Cells 1/2/4 | NNZ saved | F saved | F+links saved | GPU ms | L2 % | dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 10/0/2 | 45.47% | 61.81% | 46.51% | 11.265 → 7.801 | 0.0105106 | 82.47472 |
| blog_spheres | 6/0/5 | 7.61% | 45.15% | 27.32% | 2.398 → 2.367 | 0.0483352 | 83.99201 |
| workshop | 2/0/34 | 0.29% | 42.00% | 12.24% | 41.631 → 21.135 | 0.0552851 | 95.80654 |
| reading_room | 0/14/163 | 0.36% | 37.58% | 18.39% | 21.252 → 26.639 | 0.0110629 | 75.80989 |

**Integration decision.** Preserve the existing defaults. Use the conservative private-exit split for this experiment. Reuse the fine transport and lighting samples when changing grids. Account for readback, host sorting, auditing and re-upload before considering a production switch. Even on a static scene, the recommended path currently needs a fine-grid precomputation. Packing and solver times are separate. On the workshop, the apparent speed ranking reverses across runs. The U16 and M8 solve medians are 17.015 and 40.185 ms in the overlapping series and 41.631 and 21.135 ms in the serial series. This variation precludes a reliable speedup claim.

## Human progress overview

### 第一步　确认方向压缩的适用范围

- **目标与行动**　在四个真实场景中分别考察方向数和每项存储量。
- **困难**　玻璃、金属与聚光灯照明对方向敏感，稀疏矩阵的分块填充率很低。
- **解决方法**　保留敏感区域的精细方向网格，只合并满足条件的平面区域。
- **结果**　封闭箱场景的非零项减少了 45.47%，车间只减少了 0.29%。
- **现状与下一步**　保留自动分类，进一步压缩时应先检查场景内各类表面的占比。

### 第二步　校验能量与画面

- **目标与行动**　用相同光照样本对比四种组合，检查每个输入方向输出的总能量。
- **困难**　重新抽取光线时，镜面球场景的光场误差超过 3%。单独抽取内部出射光线还会重复计算能量。
- **解决方法**　按方向面积合并同一批光照样本，内部出射能量统一由单元矩阵分配。
- **结果**　四个场景通过误差和画质门槛。最差光场误差为 0.0560908%，最低峰值信噪比为 75.50105 分贝。
- **现状与下一步**　精细网格的预计算仍需保留。下一步可研究与方向编号无关的采样方式。

### 第三步　核对显存与执行时间

- **目标与行动**　压缩颜色权重和列号，逐项核对解码结果，并在释放构建缓存后重新求解和出图。
- **困难**　短行的额外记录较多，逐项解码也占用计算时间。共享设备负载会影响计时。
- **解决方法**　记录每组试验的设备负载，另行串行复测四种通过的组合。
- **结果**　四个场景的单元矩阵均变小。大场景的求解耗时仍受解码开销影响。
- **现状与下一步**　当前作为可选模式交付。优先改进设备端打包与短行解码，再评估默认启用的价值。

## Engineering decisions

### Earlier kill-test and scope

The earlier four-snapshot study at n = 8, K = 4 rejected rank-128 per-cell SVD at 38–95.5% error and 4.2× memory, and 16 × 16 BSR at 0.4–0.5% fill. Neither was rerun. The earlier outgoing-field errors were 0.07% for one of 16 directions on `enclosure`, 1.05% and 1.27% for four of 16 on `blog_spheres` and `reading_room`. The workshop needed 8–12 directions in that study. Those are prior approximation measurements. Here each K is a square side and D = K². The dense directional-pair count would scale as K⁴. The measured sparse operator also contains private rows, nonuniform coverage, empty rows and protected cells, so that scaling cannot predict whole-scene NNZ.

### Matrix contract

1. Build `OperatorFullGpu` with exit export, then call `assets(relation)` once. Pass this transfer-readable scaled FP32 F into `pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, audit, &relation)` from `bolt/vulkan/solve_gpu.hpp`. The packer returns independently owned `GpuCellAssetTable` storage. Use `SolverGpu::solve` and `destroy_cell_assets` as for ordinary assets. Destroy only the independently packed table. The original table belongs to the builder.
2. `MatrixCompression::FP16` uses the ordinary 32-bit column and two half-pair words, with a zero fourth component. This specific control converts nonnegative FP32 values toward zero, including subnormals. It uses the existing FP16 SpMV. The original upload API retains its round-to-nearest conversion, and its FP16 and FP32 shaders and the H and G formats are unchanged. All comparisons in the ablation use FP32 H and G. A separate legacy CPU parity check is below.
3. Sort each row by global column and keep duplicates. Split into blocks of at most 16. Each block stores a 32-bit absolute base, three FP32 channel scales, ⌈n/2⌉ packed gap words including an initial zero, ⌈3n/4⌉ contiguous RGB words, and one 32-bit gap for each sentinel in lane order. Zero is a legal duplicate. Gaps of 65,535 and above use `0xffff`. No 16-bit limit applies to the base or the escaped gap. The solver still has 32-bit addressing and Vulkan storage range limits. Word-count and device-range checks reject unaddressable streams.
4. Each positive scale starts at the block channel maximum divided by 255. Take the next smaller float when the decoded maximum would be too high. Determine the greatest integer in [0,255] whose decoded FP32 product stays below or equal to the input, checking adjacent codes after division. Zero scales produce zero. Independent CPU decoding verifies every column, block boundary and coefficient and accumulates compensated **column** totals per channel. Negative, nonfinite, malformed or nonconservative inputs cause failure. Flooring can lose energy. The signed linear image mean change measures the net shift against FP16, including that control's rounding.
5. A full block without escapes costs 96 bytes, or 6 B/term, versus 12 B/term for the FP16 control. For n terms with e escapes the exact size is 4 × (4 + ⌈n/2⌉ + ⌈3n/4⌉ + e). Partial blocks can be expensive. Each one-term block costs 24 B. Payload B/term measures encoded matrix traffic for one logical traversal. Hardware cache traffic, repeated lane reads, vectors and row records are outside this figure.
6. The new stream occupies `col_idx` with both ordinary weight buffers empty. The bucket record holds the first word, first word plus term count, target and cell. Logical CSR offsets and row targets remain available. This representation is for `SolverGpu`. Consumers that directly interpret `col_idx` as an array of columns must keep the ordinary format. `solve_u8_delta.comp` is loaded lazily for the initial laid-in multiply and iterative F passes. Short rows use one invocation each. Longer rows use one subgroup with prefix sums for escape rank and column offsets. The existing nine bindings and active mask convention are retained.
7. `OperatorFullGpu::release_build_storage()` may be called after packing, once all raw operations are complete. It invalidates borrowed assets. It retains nodes, rows, edges, the descriptor fallback and arrival output used by `flight`. The validation run releases these other buffers before solving U8. Ordinary callers can keep all buffers until destruction.

### Classification and coupling

`adaptive_k_counts(scene, ownership, n, diffuse_k, min_roughness)` visits lent triangle pieces per region. A single sensitive piece protects the cell at K = 4. These include an interior piece, mirror, transmission, coat, normal map, partial opacity, emission, glTF metal or glTF roughness below the threshold. A front-facing triangle vertex inside a spot cone also protects the cell. That vertex test is a geometric proxy. A spot crossing only a face interior can be missed. Other glTF pieces and sun-facing diffuse pieces raise the minimum to K = 2. The remaining cells use the diffuse setting. There are no scene-name exceptions.

The per-region counts enter `unified_scene` before `assemble(cells, 8, 8)`. The existing full layout reads each grid's K, enumerates the actual nodes and builds the sparse operator natively. Only H and the lighting terms use a projected fine basis in the matched arm. No coarse F is obtained by dropping entries of a fine matrix.

| ID | Diffuse K | Roughness threshold | H | Lamp, G and incident samples | Decision |
| --- | --- | --- | --- | --- | --- |
| U | 4 | all protected | fine | fine | FP16 reference and format isolation |
| M | 1 | 1.0 | projected | projected | accepted guarded mixed grid |
| P | 1 | 1.0 | projected | redrawn | reject globally, tests source mismatch |
| B | 2 | 0.6 | native | redrawn | reject globally, balanced trial |
| A | 1 | 0.5 | native | redrawn | reject globally, aggressive trial |

The suffix **16** denotes FP16 CSR and **8** denotes Linear U8 with Delta16. Thus U8 keeps all K = 4, M16 isolates adaptive directions and M8 combines both. The guarded policy protects all angular private partitions that would change in these scenes. Projection requires the same spatial pieces, cell ordering and private indexing. It is intended for nested grids on the same planar partition. The implementation checks sizes, private offsets, completeness and unit source mass. It does not establish geometric identity for unrelated scenes.

`AdaptiveKProjection` maps both IN and OUT by nested coordinates on the projected-solid-angle square. For side K, each coarse bin has (4/K)² fine children. P distributes its flux equally with weight K²/16, R sums children and private states map identically. Each column of P and R sums to one, RP is the identity, and all entries are nonnegative. Consequently each column sum of RHP is a convex average of fine H column sums. Duplicate destinations are accumulated. The matched path also uses R on S, laid-in and incident flux, RGP on the relation and its incident twin, and a source-share average of exit scale. Native coarse F requires a separate measured F+G check.

The matched construction needs the fine pre-solve quadrature, including the fine build for exported exits, H, G and lamp samples. It consumes no solved reference vector or image. In this check the fine solve exists for scoring. The retained fine data on the host and extra precomputation are real costs. The global-ID dependence in the continuation sampler is a reason to investigate stable physical sample identifiers. The native build time in the tables is incremental. A new scene requiring both grids cannot substitute that number for total setup latency.

### Energy accounting and rejected lighting split

The initial path retained the inherited optional `rays.leaving` callback at `l_p = l_d = 1`. The private source in `kept_relation.cpp` uses a single global-ID-keyed departure. It sends a sampled share onward through G while the GPU builder removes the corresponding fraction of its independently integrated OUT mass from F. These two estimates need not agree per private source. The separate F and H tests passed even when the combined F+G test failed. The old uniform control reached 1.43305933 on `blog_spheres`. The full rejected run is recorded below.

This check clears that optional private departure before building the source terms, for the reference and all variants. F then carries private exits, while entry rays and their continuations still use G. There is no post-hoc column normalization. This changes the estimator and may lose sub-bin directional detail on private exits. The independent reference image comparison below bounds the observed effect on these four views only. Production callers remain unchanged.

The final gates are maximum gross builder column, decoded F, F+G and H each ≤ 1.0001. At a passive boundary, the outgoing states and private states enter H and the private identity before the next F+G step. Bounding each stage avoids counting the same transferred energy twice. Across accepted observations the maxima respectively were 1.00000536, 1.00000536, 1.00000536 and 1.00000679. The program also checks operator faults, convergence at the default FP32 tolerance 0.000345266977, nonnegative finite solve and arrival fields and finite nonnegative 1080p linear RGB.

## Measurement method

- The relative field error `u_rel_L2` is ‖u − u₄‖₂ / ‖u₄‖₂ over RGB flux. `OperatorFullGpu::lift_flux(u, 4)` distributes each OUT and angular private state over its fine children. Each uniform Lambertian patch appears once. The IN slots of published u are zero. The code checks matching lifted lengths and uses compensated sums. The gate is strictly below 1%.
- The image metric is 10 log₁₀(1/MSE) for all 6,220,800 channel values after clamping at one and applying the sRGB transfer curve, before 8-bit rounding. A perfect reference is shown as ∞. The minimum is 45 dB. Signed mean Δ is 100 × (sum of test linear RGB / sum of reference linear RGB − 1). The renderer uses classic raster visibility and the existing wavefront Flight reader with g = 2, one repetition, complement enabled, stream 11 and spot and cell-light culls disabled. All support remains enabled.
- Each grid gets three fresh native GPU builds with fixed geometry assembly and one set of source samples cached within the policy. Each trial tests both formats against the same raw F. The uniform pair uses its own FP16 reference. The other policies use the third uniform FP16 field and image. Numerics can vary slightly between builds due to FP32 reduction order. Timing, sizes, counts and quality columns are componentwise medians. Qualification requires every trial to pass. Minima and maxima below include all three observations. A rejected exploratory row is allowed to fail the quality gate in `--sweep`. Failure of any U or M row makes the program fail.
- **Build** is CPU elapsed time around `OperatorFullGpu::build` with exit export, excluding scene assembly, first source preparation, H construction, exit scaling and packing. **Pack** includes device readback, sorting, conversion, auditing and device upload. **F GPU** sums the timestamped iterative cell SpMV passes. **Solve GPU** sums solver batch timestamps and final publication. **Loop wall** measures the iterative call loop before publication. Timings are ms. Each timed solve follows one untimed warm solve. Image evaluation and transfers of the final vectors are outside those GPU times.
- **F MiB** counts requested device-local buffer bytes for descriptors, row offsets, targets, bucket records and the column and weight payload, divided by 1,048,576. **F+links** adds the independently measured FP32 H and G buffer tables. Exact byte counts include allocation minima. Pipeline objects, allocator alignment, scratch, host mirrors, solver vectors, scene data, acceleration structures and render targets are excluded. The timed pairs keep the same raw builder live for both formats. The separate release receipt gives the retained operator bytes. No table purports to measure peak process VRAM.


## Four-arm ablation • serial confirmation

| Scene | ID | F NNZ | Cut % | F MiB | F+links MiB | B/term | Build | Pack | F GPU | Solve GPU | Loop wall | L2 % | dB | Mean Δ % | Local |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 71914 | 0.000 | 1.4969 | 8.6574 | 12.0000 | 423.2133 | 42.7137 | 1.772544 | 11.265120 | 14.1146 | 0.0000000 | ∞ | +0.000000 | pass |
| enclosure | U8 | 71914 | 0.000 | 1.4677 | 8.6281 | 11.5739 | 423.2133 | 46.8768 | 2.531328 | 12.643808 | 15.9082 | 0.0104808 | 82.50710 | +0.015672 | pass |
| enclosure | M16 | 39214 | 45.471 | 0.6757 | 4.7351 | 12.0000 | 399.7692 | 49.5799 | 1.592320 | 7.963072 | 10.2771 | 0.0002288 | 118.17520 | -0.000387 | pass |
| enclosure | M8 | 39214 | 45.471 | 0.5716 | 4.6311 | 9.2172 | 399.7692 | 42.9929 | 2.123776 | 7.801184 | 10.4155 | 0.0105106 | 82.47472 | +0.015799 | pass |
| blog_spheres | U16 | 555166 | 0.000 | 7.7496 | 22.3946 | 12.0000 | 698.8449 | 114.4377 | 0.694272 | 2.398112 | 4.3506 | 0.0000000 | ∞ | +0.000000 | pass |
| blog_spheres | U8 | 555166 | 0.000 | 5.3141 | 19.9590 | 7.3999 | 698.8449 | 123.8680 | 0.746496 | 2.449856 | 4.4194 | 0.0484031 | 83.98674 | -0.032280 | pass |
| blog_spheres | M16 | 512926 | 7.609 | 6.7828 | 18.8096 | 12.0000 | 647.7091 | 107.1658 | 0.612352 | 2.282592 | 3.7037 | 0.0003204 | 137.73360 | +0.000000 | pass |
| blog_spheres | M8 | 512926 | 7.609 | 4.2506 | 16.2774 | 6.8234 | 647.7091 | 127.1173 | 0.697344 | 2.367232 | 3.7959 | 0.0483352 | 83.99201 | -0.032242 | pass |
| workshop | U16 | 7754240 | 0.000 | 97.2427 | 346.1084 | 12.0000 | 1192.0734 | 1733.2379 | 12.305408 | 41.630784 | 51.4802 | 0.0000000 | ∞ | +0.000000 | pass |
| workshop | U8 | 7754240 | 0.000 | 56.9554 | 305.8211 | 6.5521 | 1192.0734 | 1774.1324 | 11.247616 | 25.071776 | 38.5003 | 0.0545133 | 96.17211 | -0.002140 | pass |
| workshop | M16 | 7732130 | 0.285 | 96.7362 | 344.0691 | 12.0000 | 1339.8104 | 1830.0920 | 13.328384 | 48.108896 | 53.0881 | 0.0157728 | 125.39240 | +0.000069 | pass |
| workshop | M8 | 7732130 | 0.285 | 56.3983 | 303.7312 | 6.5297 | 1339.8104 | 1889.0164 | 8.373248 | 21.135424 | 24.4224 | 0.0552851 | 95.80654 | -0.002239 | pass |
| reading_room | U16 | 16554128 | 0.000 | 221.5585 | 488.2389 | 12.0000 | 2297.4431 | 3758.5142 | 6.816768 | 21.251744 | 28.7124 | 0.0000000 | ∞ | +0.000000 | pass |
| reading_room | U8 | 16554128 | 0.000 | 139.7879 | 406.4682 | 6.8205 | 2297.4431 | 3939.6445 | 11.708416 | 25.706080 | 33.9531 | 0.0153211 | 75.72044 | -0.068937 | pass |
| reading_room | M16 | 16494872 | 0.358 | 220.2022 | 480.3481 | 12.0000 | 2170.1987 | 3667.6750 | 6.617088 | 20.776384 | 28.6279 | 0.0007944 | 142.16430 | -0.000019 | pass |
| reading_room | M8 | 16494872 | 0.358 | 138.2903 | 398.4362 | 6.7929 | 2170.1987 | 3801.2791 | 12.139520 | 26.639328 | 34.7047 | 0.0110629 | 75.80989 | -0.067848 | pass |

This run used one benchmark process at a time after the validation and exploratory sweeps. GPU 0 was shared with the environment and free to change clocks. The serial U16 enclosure solves took 11.265, 22.143 and 1.532 ms. Their respective end-of-trial SM clocks were 210, 225 and 1,695 MHz. The endpoint variation is consistent with dynamic clocking but does not directly measure clocks during SpMV. One warm solve is insufficient to guarantee steady clocks. The table below gives the worst error, lowest PSNR and largest individual column sums of the three trials. Round counts are medians. GPU ranges are the minimum and maximum across the same three solves.

| Scene | ID | Rounds | Last change | Gross | F | F+G | H | Max L2 % | Min dB | GPU ms range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 30 | 0.00022209057 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0000000 | ∞ | 1.5316–22.1434 |
| enclosure | U8 | 30 | 0.0002228638 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0.0104850 | 82.49915 | 1.6333–22.8773 |
| enclosure | M16 | 30 | 0.0002220793 | 1.00000107 | 1 | 1.00000012 | 1.00000131 | 0.0003255 | 115.35900 | 7.9031–8.2096 |
| enclosure | M8 | 30 | 0.00022286242 | 1.00000107 | 1.00000012 | 1.00000012 | 1.00000131 | 0.0105107 | 82.47303 | 7.6021–9.5212 |
| blog_spheres | U16 | 26 | 0.00026417593 | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0.0000000 | ∞ | 2.3754–2.4083 |
| blog_spheres | U8 | 26 | 0.00026466628 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0.0487812 | 83.96408 | 2.4496–2.4530 |
| blog_spheres | M16 | 26 | 0.00026417643 | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0.0006552 | 129.86520 | 2.2732–2.2866 |
| blog_spheres | M8 | 26 | 0.00026466773 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0.0483357 | 83.99199 | 2.3645–2.3771 |
| workshop | U16 | 23 | 0.00033902295 | 1.00000536 | 1.00000083 | 1.00000095 | 1.00000322 | 0.0000000 | ∞ | 17.3189–41.9591 |
| workshop | U8 | 23 | 0.00033735816 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0.0552496 | 95.98540 | 20.6376–55.5768 |
| workshop | M16 | 23 | 0.00033921769 | 1.00000536 | 1.00000048 | 1.00000095 | 1.00000322 | 0.0157987 | 124.90020 | 47.7486–54.7162 |
| workshop | M8 | 23 | 0.0003373056 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0.0560908 | 95.80573 | 21.0579–113.8515 |
| reading_room | U16 | 16 | 0.00030601135 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.0000000 | ∞ | 20.6209–79.7823 |
| reading_room | U8 | 16 | 0.00030427697 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.0223380 | 75.50105 | 25.6441–25.9529 |
| reading_room | M16 | 16 | 0.00030601118 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.0009419 | 140.77870 | 20.7719–62.8340 |
| reading_room | M8 | 16 | 0.00030425971 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.0111710 | 75.71354 | 26.1393–26.6746 |

### Serial byte counts and grid distribution

| Scene | Policy | Cells 1/2/4 | Unknowns | H NNZ | G NNZ | Builder B | Links B | F16 B | F8 B | U8 payload B | Escapes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U | 0/0/12 | 77438 | 731768 | 8808 | 259574536 | 7508264 | 1569644 | 1539000 | 832324 | 0 |
| enclosure | M | 10/0/2 | 25658 | 447640 | 8808 | 98213804 | 4256632 | 708524 | 599400 | 361444 | 0 |
| blog_spheres | U | 0/0/11 | 127264 | 1185057 | 179165 | 448497888 | 15356324 | 8126092 | 5572248 | 4108148 | 0 |
| blog_spheres | M | 6/0/5 | 85024 | 936933 | 179165 | 316971468 | 12611012 | 7112332 | 4457112 | 3499892 | 0 |
| workshop | U | 0/0/36 | 551713 | 4198029 | 10847405 | 2215109064 | 260954572 | 101966396 | 59722088 | 50806572 | 72489 |
| workshop | M | 2/0/34 | 529483 | 4048977 | 10847405 | 2145582396 | 259347316 | 101435276 | 59137904 | 50488188 | 72489 |
| reading_room | U | 0/0/177 | 2146612 | 9481455 | 8299276 | 6192735020 | 279634640 | 232320932 | 146578200 | 112906804 | 44288 |
| reading_room | M | 0/14/163 | 2087356 | 8763033 | 8299276 | 6010801708 | 272782688 | 230898788 | 145007916 | 112047592 | 44288 |

Counts, allocations and round counts were constant across the three trials in each row.


## Threshold and coupling sweep

This is a separate three-build series with overlapping GPU and CPU jobs. Each group includes its own U16 control. Use the paired serial confirmation above to compare with these timings. For example, M8 on the workshop ran at 21.173, 40.185 and 52.609 ms in this shared sweep. Fewer terms did not guarantee a faster build. Local means the gates passed in this scene, regardless of failures of the same policy elsewhere.

| Scene | ID | F NNZ | Cut % | F MiB | F+links MiB | B/term | Build | Pack | F GPU | Solve GPU | Loop wall | L2 % | dB | Mean Δ % | Local |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 71914 | 0.000 | 1.4969 | 8.6574 | 12.0000 | 383.0656 | 35.8103 | 0.281600 | 1.522016 | 3.3714 | 0.0000000 | ∞ | +0.000000 | pass |
| enclosure | U8 | 71914 | 0.000 | 1.4677 | 8.6281 | 11.5739 | 383.0656 | 38.8276 | 0.386048 | 1.618880 | 3.5286 | 0.0104270 | 82.55980 | +0.015412 | pass |
| enclosure | M16 | 39214 | 45.471 | 0.6757 | 4.7351 | 12.0000 | 347.7585 | 106.8667 | 0.183296 | 1.008768 | 2.7936 | 0.0002318 | 118.26180 | -0.000380 | pass |
| enclosure | M8 | 39214 | 45.471 | 0.5716 | 4.6311 | 9.2172 | 347.7585 | 30.3176 | 0.309248 | 1.130208 | 3.7616 | 0.0105169 | 82.47620 | +0.015813 | pass |
| enclosure | P16 | 39214 | 45.471 | 0.6757 | 4.7154 | 12.0000 | 421.1337 | 26.8389 | 0.195584 | 1.131328 | 2.9938 | 0.0202590 | 55.28297 | +0.001448 | pass |
| enclosure | P8 | 39214 | 45.471 | 0.5716 | 4.6113 | 9.2172 | 421.1337 | 29.4129 | 0.340992 | 1.280736 | 4.8146 | 0.0229148 | 55.26050 | +0.017654 | pass |
| enclosure | B16 | 45754 | 36.377 | 0.8399 | 5.2519 | 12.0000 | 498.1915 | 79.2959 | 0.230400 | 1.203552 | 3.4213 | 0.0413247 | 54.94302 | -0.040614 | pass |
| enclosure | B8 | 45754 | 36.377 | 0.7484 | 5.1603 | 9.9009 | 498.1915 | 91.9946 | 1.637376 | 6.044416 | 15.5700 | 0.0422680 | 54.94159 | -0.025188 | pass |
| enclosure | A16 | 39214 | 45.471 | 0.6757 | 4.5991 | 12.0000 | 613.5464 | 26.1401 | 0.202752 | 1.140480 | 7.5328 | 0.0457842 | 54.71601 | -0.040396 | pass |
| enclosure | A8 | 39214 | 45.471 | 0.5716 | 4.4951 | 9.2172 | 613.5464 | 84.8048 | 0.342016 | 1.277376 | 5.0631 | 0.0458625 | 54.71436 | -0.024183 | pass |
| blog_spheres | U16 | 555166 | 0.000 | 7.7496 | 22.3946 | 12.0000 | 582.1436 | 271.6723 | 0.685056 | 2.341088 | 4.4587 | 0.0000000 | ∞ | +0.000000 | pass |
| blog_spheres | U8 | 555166 | 0.000 | 5.3141 | 19.9590 | 7.3999 | 582.1436 | 185.8513 | 0.730112 | 2.386208 | 4.2300 | 0.0483560 | 83.98311 | -0.032286 | pass |
| blog_spheres | M16 | 512926 | 7.609 | 6.7828 | 18.8096 | 12.0000 | 606.8882 | 134.2439 | 0.572416 | 2.113216 | 3.8810 | 0.0004358 | 134.36350 | -0.000083 | pass |
| blog_spheres | M8 | 512926 | 7.609 | 4.2506 | 16.2774 | 6.8234 | 606.8882 | 135.5205 | 0.634880 | 2.180736 | 3.5322 | 0.0483609 | 83.98251 | -0.032280 | pass |
| blog_spheres | P16 | 512926 | 7.609 | 6.7828 | 18.2068 | 12.0000 | 538.5419 | 128.0823 | 0.604160 | 2.210464 | 3.4716 | 3.7667900 | 45.33106 | +2.218531 | reject |
| blog_spheres | P8 | 512926 | 7.609 | 4.2506 | 15.6746 | 6.8234 | 538.5419 | 177.8178 | 0.698368 | 2.309696 | 3.6155 | 3.7574899 | 45.38293 | +2.185600 | reject |
| blog_spheres | B16 | 521374 | 6.087 | 6.9762 | 18.8709 | 12.0000 | 584.3765 | 129.3885 | 0.580608 | 2.016096 | 3.6188 | 2.9776234 | 50.82446 | +1.003077 | reject |
| blog_spheres | B8 | 521374 | 6.087 | 4.4601 | 16.3548 | 6.9397 | 584.3765 | 136.4760 | 0.699392 | 2.253632 | 3.7724 | 2.9724047 | 50.91406 | +0.970082 | reject |
| blog_spheres | A16 | 512926 | 7.609 | 6.7828 | 17.9341 | 12.0000 | 580.1130 | 158.6773 | 0.573440 | 1.991136 | 3.7588 | 3.7768003 | 45.28595 | +2.211743 | reject |
| blog_spheres | A8 | 512926 | 7.609 | 4.2506 | 15.4018 | 6.8234 | 580.1130 | 170.2561 | 0.637952 | 2.060864 | 3.5255 | 3.7676573 | 45.33695 | +2.178812 | reject |
| workshop | U16 | 7754240 | 0.000 | 97.2427 | 346.1089 | 12.0000 | 1181.6232 | 1982.9414 | 5.527552 | 17.014592 | 21.7255 | 0.0000000 | ∞ | +0.000000 | pass |
| workshop | U8 | 7754240 | 0.000 | 56.9554 | 305.8216 | 6.5521 | 1181.6232 | 2005.1665 | 8.089600 | 19.314304 | 25.0088 | 0.0548517 | 96.07729 | -0.002163 | pass |
| workshop | M16 | 7732130 | 0.285 | 96.7362 | 344.0696 | 12.0000 | 1321.5236 | 1966.0627 | 5.554176 | 18.215040 | 21.2209 | 0.0158343 | 125.48840 | +0.000069 | pass |
| workshop | M8 | 7732130 | 0.285 | 56.3983 | 303.7317 | 6.5297 | 1321.5236 | 2052.3735 | 15.935488 | 40.185312 | 44.3221 | 0.0545246 | 95.97464 | -0.002193 | pass |
| workshop | P16 | 7732130 | 0.285 | 96.7362 | 329.1983 | 12.0000 | 1306.1068 | 1985.2549 | 5.601280 | 18.768064 | 20.7187 | 0.8488860 | 64.85979 | +0.078269 | pass |
| workshop | P8 | 7732130 | 0.285 | 56.3983 | 288.8604 | 6.5297 | 1306.1068 | 1994.9067 | 17.559552 | 41.766176 | 47.0008 | 0.8200229 | 65.11604 | +0.075853 | pass |
| workshop | B16 | 7598596 | 2.007 | 94.9541 | 315.9387 | 12.0000 | 1160.7130 | 1779.8727 | 5.406720 | 16.205088 | 19.7390 | 2.5271364 | 75.12593 | +0.019241 | reject |
| workshop | B8 | 7598596 | 2.007 | 55.3256 | 276.3103 | 6.5314 | 1160.7130 | 1948.1648 | 8.132608 | 19.126624 | 22.6362 | 2.5267011 | 75.66850 | +0.017347 | reject |
| workshop | A16 | 7445494 | 3.982 | 92.8272 | 290.4348 | 12.0000 | 1443.6501 | 2003.5137 | 6.738944 | 19.099712 | 44.7635 | 2.6028139 | 65.03205 | +0.076574 | reject |
| workshop | A8 | 7445494 | 3.982 | 53.9465 | 251.5541 | 6.5243 | 1443.6501 | 2119.7156 | 30.124032 | 82.488352 | 93.5601 | 2.5960395 | 65.25011 | +0.074542 | reject |
| reading_room | U16 | 16554128 | 0.000 | 221.5585 | 488.2389 | 12.0000 | 2470.2461 | 3979.2771 | 6.678528 | 20.825408 | 28.2657 | 0.0000000 | ∞ | +0.000000 | pass |
| reading_room | U8 | 16554128 | 0.000 | 139.7879 | 406.4682 | 6.8205 | 2470.2461 | 4338.2979 | 11.930624 | 26.384768 | 34.7042 | 0.0177191 | 75.73760 | -0.068694 | pass |
| reading_room | M16 | 16494872 | 0.358 | 220.2022 | 480.3481 | 12.0000 | 2367.4841 | 4885.3853 | 6.650880 | 20.688032 | 28.2331 | 0.0005973 | 136.07480 | -0.000058 | pass |
| reading_room | M8 | 16494872 | 0.358 | 138.2903 | 398.4362 | 6.7929 | 2367.4841 | 4656.3384 | 11.987968 | 26.056000 | 33.5865 | 0.0110059 | 75.80607 | -0.067897 | pass |
| reading_room | P16 | 16494872 | 0.358 | 220.2022 | 480.2190 | 12.0000 | 2193.9417 | 3690.4026 | 6.617088 | 20.655264 | 27.9234 | 0.2174424 | 50.61201 | -0.096822 | pass |
| reading_room | P8 | 16494872 | 0.358 | 138.2903 | 398.3070 | 6.7929 | 2193.9417 | 3947.0437 | 11.896832 | 25.926432 | 33.2888 | 0.2151387 | 50.59222 | -0.164660 | pass |
| reading_room | B16 | 16413856 | 0.847 | 219.0960 | 475.1306 | 12.0000 | 2295.6899 | 3579.5256 | 6.726656 | 20.929024 | 30.3118 | 0.2052642 | 50.45876 | -0.059027 | pass |
| reading_room | B8 | 16413856 | 0.847 | 137.5946 | 393.6291 | 6.7934 | 2295.6899 | 3781.9443 | 12.136448 | 26.348512 | 34.2236 | 0.2027106 | 50.44441 | -0.126816 | pass |
| reading_room | A16 | 8531296 | 48.464 | 111.7046 | 320.3910 | 12.0000 | 2018.4554 | 1828.2188 | 9.278464 | 33.989152 | 37.7043 | 0.2035597 | 50.74694 | -0.065319 | pass |
| reading_room | A8 | 8531296 | 48.464 | 70.2960 | 278.9824 | 6.9105 | 2018.4554 | 1926.5907 | 22.362112 | 52.309216 | 60.0332 | 0.2010065 | 50.73147 | -0.133109 | pass |

### Measured Pareto frontiers

For each scene, first remove any configuration with a failed trial. The six-objective set minimizes F bytes, F NNZ, incremental build ms, solve GPU ms and relative L2 and maximizes PSNR. A point dominates if no metric is worse and at least one improves, using medians at logged precision before table rounding. The four-cost set drops both quality objectives after qualification. The third set substitutes F plus links for F and the sum of build and pack medians for incremental build. The last set keeps just F bytes and solve GPU ms. These frontiers cover the measured sweep, including locally feasible policies that fail on a different scene. The reference's zero error guarantees it a place in any quality-aware set. Clock variation can change these sets.

| Scene | Six objectives | Four costs | With links and pack | F and GPU |
| --- | --- | --- | --- | --- |
| enclosure | U16, M16, M8 | M16, M8 | U16, U8, M16, M8, P8, A16, A8 | M16, M8 |
| blog_spheres | U16, U8, M16, M8 | U16, U8, M16, M8 | U16, M16, M8 | M16, M8 |
| workshop | U16, U8, M16, M8, P16, P8 | U16, U8, M16, M8, P16, P8 | U16, U8, M16, M8, P16, P8 | U16, U8, M16, M8 |
| reading_room | U16, M16, M8, P16, P8, B16, B8, A16, A8 | P16, P8, B16, B8, A16, A8 | U16, U8, M16, M8, P16, P8, B16, B8, A16, A8 | P16, P8, B16, B8, A16, A8 |

### Exact allocation and term counts

| Scene | Policy | Cells 1/2/4 | Unknowns | H NNZ | G NNZ | Builder B | Links B | F16 B | F8 B | U8 payload B | Escapes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U | 0/0/12 | 77438 | 731768 | 8808 | 259574536 | 7508264 | 1569644 | 1539000 | 832324 | 0 |
| enclosure | M | 10/0/2 | 25658 | 447640 | 8808 | 98213804 | 4256632 | 708524 | 599400 | 361444 | 0 |
| enclosure | P | 10/0/2 | 25658 | 447640 | 7925 | 98213804 | 4235900 | 708524 | 599400 | 361444 | 0 |
| enclosure | B | 0/10/2 | 36014 | 471661 | 8046 | 130485952 | 4626264 | 880748 | 784704 | 453004 | 0 |
| enclosure | A | 10/0/2 | 25658 | 432405 | 7925 | 98213804 | 4114020 | 708524 | 599400 | 361444 | 0 |
| blog_spheres | U | 0/0/11 | 127264 | 1185057 | 179165 | 448497888 | 15356324 | 8126092 | 5572248 | 4108148 | 0 |
| blog_spheres | M | 6/0/5 | 85024 | 936933 | 179165 | 316971468 | 12611012 | 7112332 | 4457112 | 3499892 | 0 |
| blog_spheres | P | 6/0/5 | 85024 | 936933 | 147908 | 316971468 | 11978928 | 7112332 | 4457112 | 3499892 | 0 |
| blog_spheres | B | 0/6/5 | 93472 | 932299 | 166583 | 343276752 | 12472492 | 7315084 | 4676760 | 3618164 | 0 |
| blog_spheres | A | 6/0/5 | 85024 | 901179 | 147908 | 316971468 | 11692896 | 7112332 | 4457112 | 3499892 | 0 |
| workshop | U | 0/0/36 | 551713 | 4198029 | 10847432 | 2215109064 | 260955112 | 101966396 | 59722088 | 50806572 | 72489 |
| workshop | M | 2/0/34 | 529483 | 4048977 | 10847432 | 2145582396 | 259347856 | 101435276 | 59137904 | 50488188 | 72489 |
| workshop | P | 2/0/34 | 529483 | 4048977 | 10069682 | 2145582396 | 243754184 | 101435276 | 59137904 | 50488188 | 72489 |
| workshop | B | 0/3/33 | 513613 | 3919277 | 9532830 | 2101110280 | 231719216 | 99566572 | 58013116 | 49629696 | 72489 |
| workshop | A | 2/2/32 | 487927 | 3822650 | 8373475 | 1983305144 | 207206564 | 97336348 | 56567008 | 48576588 | 72489 |
| reading_room | U | 0/0/177 | 2146612 | 9481455 | 8299276 | 6192735020 | 279634640 | 232320932 | 146578200 | 112906804 | 44288 |
| reading_room | M | 0/14/163 | 2087356 | 8763033 | 8299276 | 6010801708 | 272782688 | 230898788 | 145007916 | 112047592 | 44288 |
| reading_room | P | 0/14/163 | 2087356 | 8763033 | 8293139 | 6010801708 | 272647292 | 230898788 | 145007916 | 112047592 | 44288 |
| reading_room | B | 0/16/161 | 2075548 | 8477287 | 8209547 | 5981448120 | 268471724 | 229738804 | 144278348 | 111505816 | 44288 |
| reading_room | A | 0/143/34 | 949468 | 7172562 | 7186570 | 3208280340 | 218823552 | 117130804 | 73710668 | 58955416 | 44288 |

Counts, allocations and round counts were constant across the three trials in each row.


### Sweep qualification

| Scene | ID | Rounds | Last change | Gross | F | F+G | H | Max L2 % | Min dB | GPU ms range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 30 | 0.00022209123 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0000000 | ∞ | 1.4003–2.8795 |
| enclosure | U8 | 30 | 0.0002228583 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0.0104371 | 82.52647 | 1.6107–3.3017 |
| enclosure | M16 | 30 | 0.00022207628 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0002321 | 118.04460 | 0.9937–1.1415 |
| enclosure | M8 | 30 | 0.00022286412 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0105169 | 82.47482 | 1.0835–1.2410 |
| enclosure | P16 | 30 | 0.00022208846 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0202590 | 55.28296 | 1.1284–1.1326 |
| enclosure | P8 | 30 | 0.00022287539 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0229148 | 55.26048 | 1.2794–1.2825 |
| enclosure | B16 | 30 | 0.00022203292 | 1.00000107 | 1 | 1.00000036 | 1.00000131 | 0.0413248 | 54.94302 | 1.0629–5.3019 |
| enclosure | B8 | 30 | 0.00022279535 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0.0422680 | 54.94156 | 1.3261–11.2449 |
| enclosure | A16 | 30 | 0.0002218642 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0457844 | 54.71601 | 1.1397–4.1902 |
| enclosure | A8 | 30 | 0.00022264317 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0458625 | 54.71434 | 1.2732–4.7026 |
| blog_spheres | U16 | 26 | 0.00026417602 | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0.0000000 | ∞ | 2.2061–2.3592 |
| blog_spheres | U8 | 26 | 0.00026466741 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0.0513406 | 83.85169 | 2.2166–2.3899 |
| blog_spheres | M16 | 26 | 0.00026417655 | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0.0006627 | 130.25040 | 2.1114–2.1216 |
| blog_spheres | M8 | 26 | 0.00026466703 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0.0483619 | 83.98232 | 2.1788–2.3676 |
| blog_spheres | P16 | 26 | 0.00028802978 | 1.00000203 | 1 | 1.00000024 | 1.00000191 | 3.7668370 | 45.33089 | 2.0676–5.2482 |
| blog_spheres | P8 | 26 | 0.000288565 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 3.7574902 | 45.38292 | 2.1271–2.3343 |
| blog_spheres | B16 | 26 | 0.00027822258 | 1.00000203 | 1 | 1.00000024 | 1.00000191 | 2.9776245 | 50.82445 | 2.0152–2.1534 |
| blog_spheres | B8 | 26 | 0.0002787378 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 2.9725173 | 50.91269 | 2.0864–2.2570 |
| blog_spheres | A16 | 26 | 0.00028792871 | 1.00000203 | 1 | 1.00000024 | 1.00000191 | 3.7768226 | 45.28584 | 1.9798–2.1439 |
| blog_spheres | A8 | 26 | 0.00028846395 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 3.7676573 | 45.33695 | 2.0541–2.2375 |
| workshop | U16 | 23 | 0.00033902642 | 1.00000536 | 1.00000048 | 1.00000095 | 1.00000322 | 0.0000000 | ∞ | 16.5317–47.4368 |
| workshop | U8 | 23 | 0.0003373393 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0.0549469 | 96.04446 | 19.2381–19.4337 |
| workshop | M16 | 23 | 0.00033921382 | 1.00000536 | 1.00000048 | 1.00000095 | 1.00000322 | 0.0159014 | 125.44480 | 17.8135–35.6210 |
| workshop | M8 | 23 | 0.00033733479 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0.0550292 | 95.84809 | 21.1732–52.6088 |
| workshop | P16 | 24 | 0.00020571172 | 1.00000536 | 1.00000083 | 1.00000167 | 1.00000322 | 0.8488890 | 64.85861 | 17.8686–53.5404 |
| workshop | P8 | 23 | 0.00034410789 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0.8201199 | 65.11453 | 19.7614–59.3850 |
| workshop | B16 | 23 | 0.00034155691 | 1.00000536 | 1.00000048 | 1.00000167 | 1.00000322 | 2.5271399 | 75.12518 | 15.8671–16.5157 |
| workshop | B8 | 23 | 0.00033998812 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 2.5269000 | 75.66268 | 18.2706–19.2459 |
| workshop | A16 | 24 | 0.00020568988 | 1.00000536 | 1.00000048 | 1.00000167 | 1.00000322 | 2.6029479 | 65.03204 | 17.0687–42.0258 |
| workshop | A8 | 23 | 0.00034408001 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 2.5960995 | 65.24940 | 59.0645–85.7412 |
| reading_room | U16 | 16 | 0.00030601083 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.0000000 | ∞ | 20.7089–66.0971 |
| reading_room | U8 | 16 | 0.00030427953 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.0223058 | 75.62179 | 25.8548–64.7588 |
| reading_room | M16 | 16 | 0.00030601094 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.0006008 | 125.93730 | 20.6690–20.7687 |
| reading_room | M8 | 16 | 0.00030426015 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.0110713 | 75.80255 | 25.3268–58.4540 |
| reading_room | P16 | 16 | 0.00030755266 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.2174452 | 50.61201 | 20.3010–64.4441 |
| reading_room | P8 | 16 | 0.00030579869 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.2151393 | 50.59222 | 25.8743–26.0687 |
| reading_room | B16 | 16 | 0.00030758104 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.2052731 | 50.45876 | 20.4941–75.6588 |
| reading_room | B8 | 16 | 0.00030583426 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.2028444 | 50.44434 | 25.8199–35.5700 |
| reading_room | A16 | 16 | 0.00030734661 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0.2035599 | 50.74693 | 13.7586–35.8537 |
| reading_room | A8 | 16 | 0.00030561557 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0.2010066 | 50.73137 | 15.5441–81.4276 |

### Acceptance and rejection rationale

- **U8** passes as a standalone format. Short rows leave `enclosure` at 11.5739 B/term. On `workshop` the same format reaches 6.5521 B/term. Sorting and prefix decoding have a cost. High storage efficiency alone does not imply higher SpMV throughput.
- **M16 and M8** pass every scene. Guarding the workshop leaves 34 of 36 regions at K = 4. Most of that scene's savings come from packing. The room retains 163 of 177 at K = 4. The matched policy trades potential further reduction for a stable fine source partition.
- **P** isolates a sampling failure. Using identical K histograms, native F and projected H, `blog_spheres` changes from 3.7667900% / 45.33106 dB to 0.0004358% / 134.36350 dB when source and continuation quadrature are also matched. The entry-ray sampler keys its stream by the global entry number in `kept_relation.cpp`. Grid changes renumber later entries. P also changes the sample count per face. This experiment isolates the aggregate source effect. It cannot separate renumbering noise from coarser sampling or establish a universal threshold.
- **B** fails on `blog_spheres` at 2.9724047% / 50.91406 dB and `workshop` at 2.5267011% / 75.66850 dB. The more cautious diffuse K = 2 still redraws source samples. Coarsening some glTF pieces also changes angular response. The B and A trials vary both the classifier and the quadrature relative to M.
- **A** fails on `blog_spheres` at 3.7676573% / 45.33695 dB and `workshop` at 2.5960395% / 65.25011 dB. The workshop passes the image gate while failing the flux gate, showing why both are required. On `reading_room` alone, A8 saves 48.464% NNZ and 68.272% of F at 0.2010065% / 50.73147 dB. This is a local opportunity. It is excluded from the cross-scene recommendation.
- PSNR exceeded 45 dB throughout this sweep. The closest approach was 45.28584 dB. All L2 and PSNR rejections, including the companion FP16 arms, are listed individually. The measured rank and fill failures in the earlier study were separate decisions.

## Earlier experiments and rejected formats

### Rejected quotient-only quantization

An early single diagnostic divided by the linear scale and truncated without checking whether the next code's product was still within the bound. For example, in FP32, 0.125 divided by its rounded scale of 0.0004901961 gives 254.99998. Truncating to 254 decodes to 0.12450981 while code 255 decodes to exactly 0.125. The exact synthetic multiply failed. The following figures are the complete initial U8 diagnostics before that fix, under the original exit policy, with the same byte layout. They are single correctness observations, excluded from all timing statistics. Testing this implementation stopped after the synthetic failure. The adjusted quantizer was used for every four-scene sweep.

| Scene | ID | F NNZ | F B | B/term | Rounds | L2 % | dB | Mean Δ % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U8 | 71914 | 1539000 | 11.5739 | 28 | 0.1822321 | 55.58021 | -0.56027 |
| enclosure | B8 | 45754 | 784704 | 9.9009 | 28 | 0.1895203 | 51.89812 | -0.60046 |
| enclosure | A8 | 39214 | 599400 | 9.2172 | 28 | 0.1930486 | 51.72417 | -0.59963 |
| blog_spheres | U8 | 555166 | 5572248 | 7.3999 | 26 | 0.3002039 | 69.34175 | -0.19068 |
| blog_spheres | B8 | 521374 | 4676760 | 6.9397 | 26 | 2.9442320 | 51.33474 | +0.80648 |
| blog_spheres | A8 | 512926 | 4457112 | 6.8234 | 26 | 3.7149992 | 45.59900 | +2.01008 |

The replacement checks both adjacent codes and verifies the packed product. The device probe builds two rows of lengths 5 and 21 over 200,000 unknowns. It includes unsorted input, duplicate columns, shifts across RGB words, gaps 65,534, 65,535 and 65,536, multiple escapes in a block and a partial final block. It checks source and laid-in contributions against exact binary fractions. Both FP16 and U8 now give zero error on both target rows. U8 reports the expected four escaped gaps.

### Rejected independent private exits

These are all three-run medians from `987f4418`, with the corrected quantizer and the previous private-ray sharing. The reference for this section uses the same original sharing as each variant. The original binary printed the combined column maximum but scored quality separately. Here the local decision also applies the combined energy limit to each trial. Even the uniform reference fails in three scenes. The largest F+G sum was 1.458498 on the original P16 reading-room grid. The revised estimator applies to the experiment only.

| Scene | ID | F NNZ | Cut % | F MiB | F+links MiB | B/term | Build | Pack | F GPU | Solve GPU | Loop wall | L2 % | dB | Mean Δ % | Local |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 71914 | 0.000 | 1.4969 | 8.6574 | 12.0000 | 425.6698 | 100.8884 | 1.006592 | 5.360352 | 8.4556 | 0.0000000 | ∞ | +0.000000 | pass |
| enclosure | U8 | 71914 | 0.000 | 1.4677 | 8.6281 | 11.5739 | 425.6698 | 38.7938 | 0.384000 | 1.634624 | 4.6439 | 0.0104701 | 82.50792 | +0.015637 | pass |
| enclosure | M16 | 39214 | 45.471 | 0.6757 | 4.7351 | 12.0000 | 372.5160 | 50.5130 | 0.811008 | 4.191392 | 6.2106 | 0.0002295 | 117.87140 | -0.000415 | pass |
| enclosure | M8 | 39214 | 45.471 | 0.5716 | 4.6311 | 9.2172 | 372.5160 | 36.0387 | 0.366592 | 1.379232 | 8.7100 | 0.0105054 | 82.48531 | +0.015777 | pass |
| enclosure | P16 | 39214 | 45.471 | 0.6757 | 4.7154 | 12.0000 | 535.8599 | 53.7526 | 1.443840 | 7.517408 | 9.4927 | 0.0202591 | 55.28296 | +0.001427 | pass |
| enclosure | P8 | 39214 | 45.471 | 0.5716 | 4.6113 | 9.2172 | 535.8599 | 53.4603 | 1.352704 | 7.410240 | 9.2128 | 0.0229095 | 55.26051 | +0.017619 | pass |
| enclosure | B16 | 45754 | 36.377 | 0.8399 | 5.2519 | 12.0000 | 446.7415 | 28.9812 | 0.504832 | 2.709888 | 4.6182 | 0.0413245 | 54.94300 | -0.040642 | pass |
| enclosure | B8 | 45754 | 36.377 | 0.7484 | 5.1603 | 9.9009 | 446.7415 | 56.6667 | 1.656832 | 6.345792 | 8.9578 | 0.0422654 | 54.94158 | -0.025223 | pass |
| enclosure | A16 | 39214 | 45.471 | 0.6757 | 4.5991 | 12.0000 | 397.1333 | 31.2936 | 0.193536 | 1.137280 | 3.1857 | 0.0457850 | 54.71599 | -0.040431 | pass |
| enclosure | A8 | 39214 | 45.471 | 0.5716 | 4.4951 | 9.2172 | 397.1333 | 24.7695 | 0.306176 | 1.258720 | 3.3070 | 0.0458606 | 54.71432 | -0.024211 | pass |
| blog_spheres | U16 | 555166 | 0.000 | 7.7496 | 22.3952 | 12.0000 | 1204.8171 | 243.1394 | 0.695296 | 2.357856 | 24.0080 | 0.0000000 | ∞ | +0.000000 | reject |
| blog_spheres | U8 | 555166 | 0.000 | 5.3141 | 19.9597 | 7.3999 | 1204.8171 | 228.1192 | 0.727040 | 2.405696 | 5.1148 | 0.0487795 | 83.96515 | -0.032376 | reject |
| blog_spheres | M16 | 512926 | 7.609 | 6.7828 | 18.8103 | 12.0000 | 802.5624 | 147.7281 | 0.928768 | 3.693792 | 5.5018 | 0.0005867 | 136.91970 | -0.000032 | reject |
| blog_spheres | M8 | 512926 | 7.609 | 4.2506 | 16.2781 | 6.8234 | 802.5624 | 170.4708 | 1.073152 | 3.836704 | 6.3060 | 0.0482975 | 83.98439 | -0.032280 | reject |
| blog_spheres | P16 | 512926 | 7.609 | 6.7828 | 18.2073 | 12.0000 | 495.4080 | 129.7526 | 0.934912 | 3.574240 | 5.7398 | 3.7668038 | 45.33098 | +2.218583 | reject |
| blog_spheres | P8 | 512926 | 7.609 | 4.2506 | 15.6750 | 6.8234 | 495.4080 | 164.1602 | 1.321984 | 4.338432 | 6.1582 | 3.7574880 | 45.38292 | +2.185607 | reject |
| blog_spheres | B16 | 521374 | 6.087 | 6.9762 | 18.8711 | 12.0000 | 843.5496 | 142.9764 | 0.615424 | 2.159392 | 7.8078 | 2.9776109 | 50.82444 | +1.003077 | reject |
| blog_spheres | B8 | 521374 | 6.087 | 4.4601 | 16.3550 | 6.9397 | 843.5496 | 180.8243 | 4.178944 | 16.804640 | 18.8255 | 2.9725134 | 50.91267 | +0.970721 | reject |
| blog_spheres | A16 | 512926 | 7.609 | 6.7828 | 17.9345 | 12.0000 | 750.0083 | 120.1427 | 0.604160 | 2.148992 | 3.8475 | 3.7768219 | 45.28583 | +2.211801 | reject |
| blog_spheres | A8 | 512926 | 7.609 | 4.2506 | 15.4023 | 6.8234 | 750.0083 | 129.2072 | 0.703488 | 2.245536 | 3.6747 | 3.7676558 | 45.33693 | +2.178819 | reject |
| workshop | U16 | 7754240 | 0.000 | 97.2427 | 346.2083 | 12.0000 | 1231.9431 | 1994.4017 | 5.519360 | 17.121696 | 21.0057 | 0.0000000 | ∞ | +0.000000 | reject |
| workshop | U8 | 7754240 | 0.000 | 56.9554 | 305.9210 | 6.5521 | 1231.9431 | 2131.1511 | 8.602624 | 20.158688 | 24.0666 | 0.0549225 | 95.92930 | -0.002209 | reject |
| workshop | M16 | 7732130 | 0.285 | 96.7362 | 344.1690 | 12.0000 | 1166.2340 | 2088.0232 | 5.553152 | 18.343136 | 21.2528 | 0.0159269 | 126.07600 | +0.000061 | reject |
| workshop | M8 | 7732130 | 0.285 | 56.3983 | 303.8311 | 6.5297 | 1166.2340 | 2236.6875 | 8.469504 | 21.131552 | 24.1840 | 0.0552444 | 95.90244 | -0.002209 | reject |
| workshop | P16 | 7732130 | 0.285 | 96.7362 | 329.3008 | 12.0000 | 1215.1772 | 2061.8384 | 5.805056 | 18.572832 | 25.4769 | 0.8485252 | 64.86678 | +0.078200 | reject |
| workshop | P8 | 7732130 | 0.285 | 56.3983 | 288.9629 | 6.5297 | 1215.1772 | 1990.4684 | 8.429568 | 20.793600 | 26.6595 | 0.8195748 | 65.11780 | +0.075838 | reject |
| workshop | B16 | 7598596 | 2.007 | 94.9541 | 316.0418 | 12.0000 | 1072.9708 | 1741.0522 | 5.643264 | 16.679904 | 23.6792 | 2.5272999 | 75.11600 | +0.019272 | reject |
| workshop | B8 | 7598596 | 2.007 | 55.3256 | 276.4133 | 6.5314 | 1072.9708 | 1899.7549 | 8.178688 | 19.229888 | 23.0001 | 2.5269473 | 75.65604 | +0.017378 | reject |
| workshop | A16 | 7445494 | 3.982 | 92.8272 | 290.5066 | 12.0000 | 1089.5022 | 1895.2299 | 5.468160 | 16.580672 | 20.4240 | 2.6029482 | 65.04230 | +0.076490 | reject |
| workshop | A8 | 7445494 | 3.982 | 53.9465 | 251.6259 | 6.5243 | 1089.5022 | 1955.3960 | 7.733248 | 18.769600 | 28.7006 | 2.5962837 | 65.26067 | +0.074450 | reject |
| reading_room | U16 | 16554128 | 0.000 | 221.5585 | 488.2677 | 12.0000 | 3347.6335 | 4076.5105 | 6.662144 | 20.567712 | 28.0759 | 0.0000000 | ∞ | +0.000000 | reject |
| reading_room | U8 | 16554128 | 0.000 | 139.7879 | 406.4971 | 6.8205 | 3347.6335 | 4568.2114 | 11.917312 | 26.400768 | 33.6349 | 0.0213609 | 75.72355 | -0.068908 | reject |
| reading_room | M16 | 16494872 | 0.358 | 220.2022 | 480.3769 | 12.0000 | 2419.7131 | 4006.3965 | 6.454272 | 21.001248 | 27.8911 | 0.0001600 | 129.40870 | +0.000097 | reject |
| reading_room | M8 | 16494872 | 0.358 | 138.2903 | 398.4650 | 6.7929 | 2419.7131 | 4897.8848 | 11.846656 | 25.822016 | 33.3082 | 0.0109704 | 75.81909 | -0.067634 | reject |
| reading_room | P16 | 16494872 | 0.358 | 220.2022 | 480.2434 | 12.0000 | 2556.5029 | 3600.2864 | 6.626304 | 20.636384 | 27.4490 | 0.2174410 | 50.61272 | -0.095324 | reject |
| reading_room | P8 | 16494872 | 0.358 | 138.2903 | 398.3315 | 6.7929 | 2556.5029 | 4033.1499 | 11.803648 | 25.891648 | 32.9787 | 0.2150589 | 50.59322 | -0.163337 | reject |
| reading_room | B16 | 16413856 | 0.847 | 219.0960 | 475.1726 | 12.0000 | 2716.4563 | 3838.6177 | 11.179008 | 34.667456 | 41.8987 | 0.2052574 | 50.44553 | -0.034050 | reject |
| reading_room | B8 | 16413856 | 0.847 | 137.5946 | 393.6712 | 6.7934 | 2716.4563 | 4212.5684 | 12.001280 | 25.797504 | 32.8916 | 0.2026202 | 50.43682 | -0.101986 | reject |
| reading_room | A16 | 8531296 | 48.464 | 111.7046 | 320.4250 | 12.0000 | 2447.8887 | 1857.9229 | 9.304064 | 35.114336 | 36.7503 | 0.2035629 | 50.74855 | -0.063958 | reject |
| reading_room | A8 | 8531296 | 48.464 | 70.2960 | 279.0164 | 6.9105 | 2447.8887 | 1923.0308 | 5.580800 | 15.014944 | 19.1786 | 0.2010129 | 50.73328 | -0.131913 | reject |

#### Original exit policy • allocations

| Scene | Policy | Cells 1/2/4 | Unknowns | H NNZ | G NNZ | Builder B | Links B | F16 B | F8 B | U8 payload B | Escapes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U | 0/0/12 | 77438 | 731768 | 8808 | 259574536 | 7508264 | 1569644 | 1539000 | 832324 | 0 |
| enclosure | M | 10/0/2 | 25658 | 447640 | 8808 | 98213804 | 4256632 | 708524 | 599400 | 361444 | 0 |
| enclosure | P | 10/0/2 | 25658 | 447640 | 7925 | 98213804 | 4235900 | 708524 | 599400 | 361444 | 0 |
| enclosure | B | 0/10/2 | 36014 | 471661 | 8046 | 130485952 | 4626264 | 880748 | 784704 | 453004 | 0 |
| enclosure | A | 10/0/2 | 25658 | 432405 | 7925 | 98213804 | 4114020 | 708524 | 599400 | 361444 | 0 |
| blog_spheres | U | 0/0/11 | 127264 | 1185057 | 179200 | 448497888 | 15357024 | 8126092 | 5572248 | 4108148 | 0 |
| blog_spheres | M | 6/0/5 | 85024 | 936933 | 179200 | 316971468 | 12611712 | 7112332 | 4457112 | 3499892 | 0 |
| blog_spheres | P | 6/0/5 | 85024 | 936933 | 147930 | 316971468 | 11979368 | 7112332 | 4457112 | 3499892 | 0 |
| blog_spheres | B | 0/6/5 | 93472 | 932299 | 166595 | 343276752 | 12472732 | 7315084 | 4676760 | 3618164 | 0 |
| blog_spheres | A | 6/0/5 | 85024 | 901179 | 147930 | 316971468 | 11693336 | 7112332 | 4457112 | 3499892 | 0 |
| workshop | U | 0/0/36 | 551713 | 4198029 | 10852605 | 2215109064 | 261059340 | 101966396 | 59722088 | 50806572 | 72489 |
| workshop | M | 2/0/34 | 529483 | 4048977 | 10852605 | 2145582396 | 259452084 | 101435276 | 59137904 | 50488188 | 72489 |
| workshop | P | 2/0/34 | 529483 | 4048977 | 10075053 | 2145582396 | 243861620 | 101435276 | 59137904 | 50488188 | 72489 |
| workshop | B | 0/3/33 | 513613 | 3919277 | 9538218 | 2101110280 | 231827232 | 99566572 | 58013116 | 49629696 | 72489 |
| workshop | A | 2/2/32 | 487927 | 3822650 | 8377227 | 1983305144 | 207281876 | 97336348 | 56567008 | 48576588 | 72489 |
| reading_room | U | 0/0/177 | 2146612 | 9481455 | 8300787 | 6192735020 | 279664876 | 232320932 | 146578200 | 112906804 | 44288 |
| reading_room | M | 0/14/163 | 2087356 | 8763033 | 8300787 | 6010801708 | 272812924 | 230898788 | 145007916 | 112047592 | 44288 |
| reading_room | P | 0/14/163 | 2087356 | 8763033 | 8294419 | 6010801708 | 272672892 | 230898788 | 145007916 | 112047592 | 44288 |
| reading_room | B | 0/16/161 | 2075548 | 8477287 | 8211738 | 5981448120 | 268515800 | 229738804 | 144278348 | 111505816 | 44288 |
| reading_room | A | 0/143/34 | 949468 | 7172562 | 7188273 | 3208280340 | 218859212 | 117130804 | 73710668 | 58955416 | 44288 |

Counts, allocations and round counts were constant across the three trials in each row.


#### Original exit policy • worst trial checks

| Scene | ID | Rounds | Last change | Gross | F | F+G | H | Max L2 % | Min dB | GPU ms range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U16 | 30 | 0.00022209079 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0000000 | ∞ | 1.5326–10.3148 |
| enclosure | U8 | 30 | 0.00022286082 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0.0104882 | 82.49969 | 1.4951–7.8610 |
| enclosure | M16 | 30 | 0.00022207692 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0002327 | 117.59300 | 0.9999–7.1391 |
| enclosure | M8 | 30 | 0.00022286204 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0105057 | 82.48402 | 1.2650–6.1466 |
| enclosure | P16 | 30 | 0.00022209094 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0202598 | 55.28295 | 1.1532–7.8212 |
| enclosure | P8 | 30 | 0.00022287577 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0229096 | 55.26048 | 1.2670–9.0782 |
| enclosure | B16 | 30 | 0.00022203173 | 1.00000107 | 1 | 1.00000036 | 1.00000131 | 0.0413263 | 54.94296 | 1.2038–10.4373 |
| enclosure | B8 | 30 | 0.00022279492 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0.0422654 | 54.94117 | 1.3537–12.3826 |
| enclosure | A16 | 30 | 0.00022186476 | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0.0457863 | 54.71598 | 1.1229–1.2549 |
| enclosure | A8 | 30 | 0.00022264311 | 1.00000107 | 1.00000012 | 1.00000024 | 1.00000131 | 0.0458606 | 54.71429 | 1.2370–1.2870 |
| blog_spheres | U16 | 26 | 0.00026417716 | 1.00000203 | 1 | 1.43305933 | 1.00000191 | 0.0000000 | ∞ | 2.3491–20.8937 |
| blog_spheres | U8 | 26 | 0.00026466596 | 1.00000203 | 1.00000203 | 1.43075204 | 1.00000191 | 0.0488473 | 83.96103 | 2.2393–7.5352 |
| blog_spheres | M16 | 26 | 0.00026417637 | 1.00000203 | 1 | 1.43305933 | 1.00000191 | 0.0005868 | 136.91970 | 2.2800–4.1305 |
| blog_spheres | M8 | 26 | 0.00026466744 | 1.00000203 | 1.00000203 | 1.43075204 | 1.00000191 | 0.0482981 | 83.98438 | 2.3786–16.5863 |
| blog_spheres | P16 | 26 | 0.00028802958 | 1.00000203 | 1 | 1.42733741 | 1.00000191 | 3.7668038 | 45.33098 | 2.2102–4.7409 |
| blog_spheres | P8 | 26 | 0.00028856593 | 1.00000203 | 1.00000203 | 1.42235196 | 1.00000191 | 3.7574884 | 45.38292 | 3.6028–6.8818 |
| blog_spheres | B16 | 26 | 0.00027822211 | 1.00000203 | 1 | 1.24208128 | 1.00000191 | 2.9776324 | 50.82427 | 2.0421–6.0642 |
| blog_spheres | B8 | 26 | 0.00027873664 | 1.00000203 | 1.00000203 | 1.23904049 | 1.00000191 | 2.9725136 | 50.91267 | 2.0637–17.7802 |
| blog_spheres | A16 | 26 | 0.00028792972 | 1.00000203 | 1 | 1.42733741 | 1.00000191 | 3.7768219 | 45.28583 | 2.1412–2.1535 |
| blog_spheres | A8 | 26 | 0.00028846264 | 1.00000203 | 1.00000203 | 1.42235196 | 1.00000191 | 3.7676562 | 45.33693 | 2.2449–4.3331 |
| workshop | U16 | 23 | 0.00033901678 | 1.00000536 | 1.00000048 | 1.35767174 | 1.00000322 | 0.0000000 | ∞ | 16.5435–39.6110 |
| workshop | U8 | 23 | 0.00033738642 | 1.00000536 | 1.00000536 | 1.35767174 | 1.00000322 | 0.0551837 | 95.90388 | 20.1497–53.9813 |
| workshop | M16 | 23 | 0.00033920771 | 1.00000536 | 1.00000048 | 1.35767174 | 1.00000322 | 0.0159274 | 125.91210 | 18.2238–20.6966 |
| workshop | M8 | 23 | 0.00033726962 | 1.00000536 | 1.00000536 | 1.35767174 | 1.00000322 | 0.0556961 | 95.77114 | 20.2756–41.7130 |
| workshop | P16 | 24 | 0.00020570059 | 1.00000536 | 1.00000048 | 1.40298247 | 1.00000322 | 0.8489567 | 64.86636 | 17.9348–33.1580 |
| workshop | P8 | 23 | 0.00034406621 | 1.00000536 | 1.00000536 | 1.40025175 | 1.00000322 | 0.8203169 | 65.11740 | 20.7194–20.9713 |
| workshop | B16 | 23 | 0.00034151337 | 1.00000536 | 1.00000083 | 1.35295928 | 1.00000322 | 2.5274470 | 75.11564 | 16.4563–32.6952 |
| workshop | B8 | 23 | 0.00033995073 | 1.00000536 | 1.00000536 | 1.35164249 | 1.00000322 | 2.5269652 | 75.65028 | 19.1156–41.8373 |
| workshop | A16 | 24 | 0.00020563569 | 1.00000536 | 1.00000048 | 1.30760205 | 1.00000322 | 2.6030937 | 65.04194 | 16.4673–17.9353 |
| workshop | A8 | 23 | 0.00034400643 | 1.00000536 | 1.00000536 | 1.30520964 | 1.00000322 | 2.5963882 | 65.25635 | 17.7313–30.5511 |
| reading_room | U16 | 16 | 0.00030603842 | 1.00000393 | 1.00000072 | 1.27356768 | 1.00000679 | 0.0000000 | ∞ | 20.5303–21.5563 |
| reading_room | U8 | 16 | 0.00030430712 | 1.00000393 | 1.00000274 | 1.27323461 | 1.00000679 | 0.0223039 | 75.72252 | 25.6852–26.5719 |
| reading_room | M16 | 16 | 0.0003060383 | 1.00000393 | 1.00000072 | 1.27356768 | 1.00000679 | 0.0003499 | 129.40760 | 20.6465–21.2382 |
| reading_room | M8 | 16 | 0.00030430223 | 1.00000393 | 1.00000274 | 1.27323461 | 1.00000679 | 0.0109991 | 75.81739 | 25.3084–25.8527 |
| reading_room | P16 | 16 | 0.00030756844 | 1.00000393 | 1.00000072 | 1.458498 | 1.00000679 | 0.2174427 | 50.61271 | 20.3536–20.7435 |
| reading_room | P8 | 16 | 0.00030581441 | 1.00000393 | 1.00000274 | 1.45719838 | 1.00000679 | 0.2151383 | 50.59312 | 25.4261–45.1193 |
| reading_room | B16 | 16 | 0.00030780418 | 1.00000393 | 1.00000072 | 1.4429481 | 1.00000679 | 0.2052577 | 50.44553 | 21.2039–44.0594 |
| reading_room | B8 | 16 | 0.00030605766 | 1.00000393 | 1.00000274 | 1.4429481 | 1.00000679 | 0.2027965 | 50.43678 | 25.2411–27.7620 |
| reading_room | A16 | 16 | 0.00030736707 | 1.00000393 | 1.00000072 | 1.38946939 | 1.00000679 | 0.2035701 | 50.74852 | 13.8186–38.3185 |
| reading_room | A8 | 16 | 0.00030563597 | 1.00000393 | 1.00000274 | 1.38949502 | 1.00000679 | 0.2011395 | 50.73322 | 15.0005–15.6032 |

## Visual checks and estimator sensitivity

The image files are the final P6 captures from each three-trial sweep. The old reference column compares the earlier U16 to the current U16. The combined column compares M8 to current U16. This second check uses 8-bit sRGB codes with peak 255. Max and mean absolute error (MAE) are in code values. Coarse rounding can dominate the small continuous-sRGB error. Cross-run differences also include floating-point and sampling variation. The original split has no role in the accepted error denominator.

| Scene | Old ref dB | Max | MAE | Combined dB | Max | MAE |
| --- | --- | --- | --- | --- | --- | --- |
| enclosure | 93.25893 | 1 | 0.00003070 | 66.41946 | 1 | 0.01482976 |
| blog_spheres | 99.83677 | 1 | 0.00000675 | 66.77835 | 1 | 0.01365355 |
| workshop | 103.51654 | 1 | 0.00000289 | 80.85658 | 1 | 0.00053385 |
| reading_room | 85.13155 | 1 | 0.00019949 | 64.69013 | 1 | 0.02208349 |

I inspected paired full-frame PNG previews and 2× crops of 240 × 136 pixels starting at (820,624), (1210,415), (926,424) and (1080,570) in scene order. The sphere silhouette and gradient, metal highlight, illuminated bottles and pegboard, and window-light boundary and chair edges aligned. The workshop's bright worktop, grain around reflective highlights, and speckle on the reading-room wall are shared by both images. I saw no new stripe, hole or directional seam. The illumination has no independent ground-truth comparison here. The inherited carrier diagnostic reported 192 differing ownership assignments among 36,550 region triangles on `enclosure`. Both controls share that setup.

## Verification receipt

| Build | Shader validation | Layering | CTest | Validation errors | Sync hazards | Reported leaks | NaN/Inf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `build=0w` | `spirv-val=PASS` | `backend_includes=0` | 61/61 | 0 | 0 | 0 | 0 |

- GCC 11, C++20 and the project's optimized FP32 Vulkan targets with `-Wall -Wextra -Wpedantic` compiled with zero warnings. The default older compiler lacked the C++20 support required for the configure/build. Configuring a fresh build with `g++-11` resolved that prerequisite. CMake enabled both Vulkan and the research FP64 suite.
- All 71 SPIR-V modules passed `spirv-val --target-env vulkan1.3`, including the new GLSL 460 module built with `glslc --target-env=vulkan1.3 -O`. No new graphics pass or ray pipeline is introduced. The existing classic render pass and compute ray-query paths remain in use.
- `python3 tools/backend_includes.py` reported 368 files, 8,535 includes followed and 0 violations. CTest passed 61/61 in the single-job run and 61/61 in the final four-job rerun. The large-gap GPU probe passed at the start of every completed final run. Its two formats agree exactly with the expected binary result. Use `--device 0 --probe-only` to run just this check.
- GPU 0 was an NVIDIA GeForce RTX 3090 with 24,576 MiB, driver 610.43.03, subgroup size 32. The dedicated validation runs covered all four scenes, five grids and two encodings through solve, 1080p Flight and destruction. Both logs contain `Inserted device layer "VK_LAYER_KHRONOS_validation"`, `Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT.` and the layer unload message after PASS. Across both logs there were **0 validation errors, 0 synchronization hazards and 0 reported object leaks**. The loader notes that Mesa device selection was explicitly disabled, and the layer prints its enablement status. Those are separate from compiler diagnostics.
- The earlier independent-exit experiment and a preliminary quotient diagnostic are retained as negative controls. Interrupted jobs were discarded and the affected sweeps restarted. The data below use complete runs only. No timing under validation is used for performance.

### Validation with the builder released

Retained B is the actual builder buffer count after releasing build-only storage before the U8 solve. Each set adds the corresponding measured F table and links to that retained count. The FP16 set is the projected footprint if the same release is made after packing FP16. The validation process needs raw F until both formats have been packed, so only U8 exercised this release. The retained graph explains the smaller savings of the complete set compared with F alone. The pass count covers the numerical gates, independent of validation-layer diagnostics. Every row converged without invalid values.

| Scene | Grid | Retained B | FP16 set MiB | U8 set MiB | 16 L2 % | 16 dB | 8 L2 % | 8 dB | Max F+G | Pass of 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | U | 26231112 | 33.6733 | 33.6441 | 0.0000000 | ∞ | 0.0104824 | 82.50642 | 1.00000036 | 2 |
| enclosure | M | 9368232 | 13.6694 | 13.5653 | 0.0002289 | 118.03680 | 0.0105065 | 82.47385 | 1.00000024 | 2 |
| enclosure | P | 9368232 | 13.6496 | 13.5455 | 0.0202589 | 55.28296 | 0.0229102 | 55.26050 | 1.00000024 | 2 |
| enclosure | B | 12740808 | 17.4025 | 17.3109 | 0.0413251 | 54.94300 | 0.0422096 | 54.94119 | 1.00000036 | 2 |
| enclosure | A | 9368232 | 13.5334 | 13.4293 | 0.0457868 | 54.71593 | 0.0458611 | 54.71432 | 1.00000024 | 2 |
| blog_spheres | U | 42846536 | 63.2562 | 60.8207 | 0.0000000 | ∞ | 0.0483291 | 83.99307 | 1.00000203 | 2 |
| blog_spheres | M | 29099336 | 46.5609 | 44.0287 | 0.0005832 | 132.94070 | 0.0483394 | 83.99237 | 1.00000203 | 2 |
| blog_spheres | P | 29099336 | 45.9581 | 43.4259 | 3.7667859 | 45.33105 | 3.7575010 | 45.38285 | 1.00000203 | 0 |
| blog_spheres | B | 31848776 | 49.2443 | 46.7282 | 2.9776107 | 50.82449 | 2.9725194 | 50.91256 | 1.00000203 | 0 |
| blog_spheres | A | 29099336 | 45.6854 | 43.1531 | 3.7768334 | 45.28576 | 3.7676685 | 45.33687 | 1.00000203 | 0 |
| workshop | U | 207911112 | 544.3878 | 504.1004 | 0.0000000 | ∞ | 0.0549904 | 95.96069 | 1.00000536 | 2 |
| workshop | M | 200650392 | 535.4241 | 495.0862 | 0.0156023 | 125.52120 | 0.0556670 | 95.78479 | 1.00000536 | 2 |
| workshop | P | 200650392 | 520.5586 | 480.2207 | 0.8500563 | 64.85979 | 0.8207477 | 65.11348 | 1.00000536 | 2 |
| workshop | B | 196161480 | 503.0162 | 463.3877 | 2.5271446 | 75.12547 | 2.5267959 | 75.66581 | 1.00000536 | 0 |
| workshop | A | 184883160 | 466.7646 | 427.8839 | 2.6031502 | 65.03175 | 2.5964148 | 65.24863 | 1.00000536 | 0 |
| reading_room | U | 625220936 | 1084.4960 | 1002.7254 | 0.0000000 | ∞ | 0.0175732 | 75.83483 | 1.00000274 | 2 |
| reading_room | M | 606152840 | 1058.4205 | 976.5086 | 0.0005100 | 140.43390 | 0.0109708 | 75.81149 | 1.00000274 | 2 |
| reading_room | P | 606152840 | 1058.2914 | 976.3794 | 0.2174399 | 50.61213 | 0.2152569 | 50.59222 | 1.00000274 | 2 |
| reading_room | B | 603082376 | 1050.2748 | 968.7733 | 0.2052642 | 50.45876 | 0.2027018 | 50.44436 | 1.00000203 | 2 |
| reading_room | A | 312468104 | 618.3838 | 576.9752 | 0.2035598 | 50.74695 | 0.2010063 | 50.73144 | 1.00000274 | 2 |

### Backward compatibility

The existing `vk_solve_check` on `enclosure` passed 3/3 for each legacy upload format including natural convergence, backwards compatibility and active subsets. The first two numerical columns are median relative errors against its CPU reference at 30 rounds. The timing is the median of three reported medians for its built-in ten-solve, 32-round persistent check. Trial columns show before → after GPU utilization percent and memory MiB.

| Legacy | u L2 ratio | IN L2 ratio | GPU ms | Trial 1 | Trial 2 | Trial 3 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 2.283413e-08 | 7.701681e-08 | 1.4594 | 0 3100 → 5 9724 | 5 9724 → 58 16103 | 58 16103 → 59 10119 |
| FP16 | 7.705059e-05 | 0.0002131275 | 1.3721 | 99 10119 → 7 6926 | 7 7085 → 84 7996 | 84 7996 → 2 3445 |

## Load log

All adaptive performance trials logged `nvidia-smi -i 0` before and after the paired run. Times are local on 2026-12-29, UTC+8. Values after a timestamp are GPU utilization %, memory used MiB, power W and SM clock MHz in that order. Snapshots are endpoint samples. They may include the current process and overlapping jobs and cannot isolate background utilization during a kernel. This is why the repeat series uses one benchmark process at a time. Even the serial series allows the device to idle and boost.

Run names ending in `small` cover enclosure and blog_spheres, `bench` covers workshop and `room` covers reading_room. Bare names denote the original exit split, `new` the corrected sweep and `solo` the separate serial confirmation. `finalval` covers the first three scenes, `valroom` the fourth. The one-minute host load is included to indicate CPU contention. A trial holds a fixed policy and compares both formats. Rejected rows are included.

| Run | Start | End | Host 1 min load |
| --- | --- | --- | --- |
| small | 19:18:02.352 0 1259 56.24 240 | 19:21:14.376 18 11288 84.22 705 | 32.75 → 37.18 |
| bench | 19:18:45.703 0 10425 89.77 1695 | 19:27:24.638 1 970 115.86 1695 | 42.36 → 39.68 |
| room | 19:18:08.113 0 1397 54.96 210 | 19:34:11.418 7 765 75.67 1050 | 33.17 → 50.20 |
| newsmall | 19:22:30.441 0 9618 115.26 1695 | 19:25:27.371 21 18647 135.14 1695 | 38.33 → 38.41 |
| newbench | 19:22:53.727 0 1253 120.12 1695 | 19:30:10.585 9 9062 156.36 1935 | 37.24 → 42.12 |
| newroom | 19:34:46.421 0 6899 114.39 1695 | 19:44:52.285 63 25 110.56 1200 | 41.39 → 12.12 |
| finalval | 19:34:51.615 0 7037 92.90 285 | 19:40:50.881 1 6674 95.68 900 | 40.48 → 28.28 |
| valroom | 19:31:29.340 24 7637 139.01 1935 | 19:39:35.822 0 2608 102.97 480 | 39.88 → 37.56 |
| solosmall | 19:44:52.586 63 25 101.88 1095 | 19:45:44.568 5 9 99.83 465 | 12.12 → 8.79 |
| solobench | 19:45:44.610 5 9 96.39 465 | 19:47:29.648 0 9 115.32 1695 | 8.79 → 12.62 |
| soloroom | 19:47:29.693 0 9 115.37 1695 | 19:51:09.714 3 9 103.19 1695 | 12.62 → 8.02 |

### Serial confirmation

| Scene | Grid | Trial 1 | Trial 2 | Trial 3 |
| --- | --- | --- | --- | --- |
| enclosure | U | 19:44:53.651 3/92/109.37/1695 → 19:44:58.737 0/268/40.38/210 | 19:44:58.789 0/268/40.38/210 → 19:45:01.810 5/268/40.36/225 | 19:45:01.862 5/268/40.43/225 → 19:45:04.456 0/268/114.43/1695 |
| enclosure | M | 19:45:04.493 0/268/114.43/1695 → 19:45:08.192 1/268/39.36/210 | 19:45:08.242 1/268/39.38/210 → 19:45:10.878 0/255/39.64/390 | 19:45:10.926 0/255/39.65/390 → 19:45:13.426 0/255/39.53/360 |
| blog_spheres | U | 19:45:14.299 0/255/38.87/210 → 19:45:21.699 0/255/96.95/390 | 19:45:21.739 0/255/94.06/390 → 19:45:25.944 0/255/112.17/465 | 19:45:25.984 0/255/112.17/465 → 19:45:30.002 0/255/114.57/1695 |
| blog_spheres | M | 19:45:30.040 0/255/114.79/615 → 19:45:35.619 0/255/114.74/1695 | 19:45:35.656 0/255/114.74/555 → 19:45:39.947 0/255/109.18/450 | 19:45:39.994 0/255/109.18/450 → 19:45:44.048 0/255/114.75/555 |
| workshop | U | 19:45:47.296 0/79/114.31/1695 → 19:46:22.196 0/255/114.72/1695 | 19:46:22.233 0/255/114.72/1695 → 19:46:33.493 0/255/116.98/1695 | 19:46:33.532 0/255/116.98/1695 → 19:46:44.899 0/255/117.16/1695 |
| workshop | M | 19:46:44.946 0/255/117.16/1695 → 19:47:05.000 4/255/114.99/1695 | 19:47:05.036 4/255/114.99/1695 → 19:47:16.938 4/255/118.51/1695 | 19:47:16.978 4/255/115.58/1695 → 19:47:29.046 0/255/112.31/1695 |
| reading_room | U | 19:47:32.641 0/79/114.16/1695 → 19:48:36.567 7/259/116.59/1695 | 19:48:36.604 7/259/116.59/1950 → 19:49:04.226 0/259/103.35/825 | 19:49:04.268 0/259/100.70/825 → 19:49:31.733 12/259/112.60/1620 |
| reading_room | M | 19:49:31.808 12/259/113.44/1950 → 19:50:17.951 69/259/103.27/1695 | 19:50:17.987 69/259/103.27/1695 → 19:50:43.322 0/259/115.64/1695 | 19:50:43.361 100/259/115.64/1965 → 19:51:09.114 1/259/103.47/465 |

### Full sweep

| Scene | Grid | Trial 1 | Trial 2 | Trial 3 |
| --- | --- | --- | --- | --- |
| enclosure | U | 19:22:31.703 0/12032/158.97/1935 → 19:22:38.738 3/19189/91.32/1695 | 19:22:38.794 3/19193/93.69/1695 → 19:22:41.673 0/16829/123.52/1695 | 19:22:41.717 0/16829/123.52/1695 → 19:22:44.994 36/19363/133.02/1935 |
| enclosure | M | 19:22:45.042 36/19363/133.02/1935 → 19:22:50.090 6/10514/142.67/1695 | 19:22:50.137 5/10514/142.67/1695 → 19:22:53.007 0/1252/135.31/1695 | 19:22:53.052 0/1252/133.56/1695 → 19:22:55.802 0/1320/116.04/1695 |
| enclosure | P | 19:22:55.846 0/1320/116.04/1695 → 19:23:00.762 1/1390/116.71/1695 | 19:23:00.803 1/1390/116.71/1695 → 19:23:04.278 0/1403/116.59/1695 | 19:23:04.413 0/1403/116.43/1695 → 19:23:09.345 0/1403/115.39/1695 |
| enclosure | B | 19:23:09.477 0/1403/115.41/1695 → 19:23:18.573 0/3610/117.80/1935 | 19:23:18.658 13/3610/126.52/1935 → 19:23:23.092 0/6049/113.10/1695 | 19:23:23.210 4/6065/113.40/1695 → 19:23:27.792 13/6109/48.07/330 |
| enclosure | A | 19:23:27.942 13/6109/49.09/615 → 19:23:36.350 0/5738/115.15/1695 | 19:23:36.449 0/5738/115.21/1695 → 19:23:40.410 0/6106/43.15/1695 | 19:23:40.520 0/6110/45.99/1695 → 19:23:44.745 0/5738/71.02/375 |
| blog_spheres | U | 19:23:46.481 0/5738/66.18/1695 → 19:24:00.149 14/12312/120.14/1695 | 19:24:00.217 14/12299/120.14/1695 → 19:24:06.686 11/12732/115.95/1695 | 19:24:06.740 11/12732/116.05/1695 → 19:24:12.516 0/16428/123.62/1695 |
| blog_spheres | M | 19:24:12.560 0/16428/121.90/1695 → 19:24:20.305 0/10248/121.25/1695 | 19:24:20.345 0/10248/117.97/1695 → 19:24:25.051 53/4253/144.18/1950 | 19:24:25.092 53/4253/144.18/1950 → 19:24:30.230 3/6364/89.51/795 |
| blog_spheres | P | 19:24:30.283 3/6290/89.51/735 → 19:24:38.135 12/4077/124.70/600 | 19:24:38.173 12/4077/124.70/600 → 19:24:43.383 1/9629/176.94/1950 | 19:24:43.429 1/9629/179.11/1950 → 19:24:48.444 0/7272/116.53/1695 |
| blog_spheres | B | 19:24:48.491 0/7272/116.53/1695 → 19:24:58.154 13/9773/116.66/1695 | 19:24:58.197 13/9773/116.66/1695 → 19:25:03.048 0/3233/116.98/1695 | 19:25:03.083 0/3233/116.98/1695 → 19:25:07.744 2/3319/117.29/1695 |
| blog_spheres | A | 19:25:07.788 2/3319/117.29/1695 → 19:25:16.781 2/5657/117.33/1695 | 19:25:16.841 2/5657/117.26/1695 → 19:25:21.941 6/9462/130.50/1695 | 19:25:21.984 6/9462/130.50/1695 → 19:25:27.026 1/18862/139.63/1695 |
| workshop | U | 19:22:57.080 0/1320/116.13/1695 → 19:24:17.489 6/10679/152.01/1950 | 19:24:17.544 6/10679/150.92/1950 → 19:24:30.510 3/3799/83.38/705 | 19:24:30.557 3/3799/83.48/705 → 19:24:44.129 1/7219/140.18/1950 |
| workshop | M | 19:24:44.184 6/7218/140.18/1950 → 19:25:17.109 2/3309/115.58/1470 | 19:25:17.205 2/3325/114.46/1695 → 19:25:30.383 49/15958/87.83/690 | 19:25:30.428 49/15958/87.90/930 → 19:25:43.552 7/8802/119.95/1695 |
| workshop | P | 19:25:43.631 7/7690/120.53/1695 → 19:26:47.845 0/9045/81.45/405 | 19:26:47.888 0/9045/81.62/405 → 19:27:01.410 0/13146/102.93/1695 | 19:27:01.454 0/13146/102.93/1695 → 19:27:14.048 0/7396/137.26/945 |
| workshop | B | 19:27:14.116 0/7396/125.54/945 → 19:28:15.796 4/7206/115.84/1695 | 19:28:15.835 4/7219/115.84/1695 → 19:28:28.164 0/7477/129.62/840 | 19:28:28.210 88/7477/129.62/990 → 19:28:41.069 0/1765/117.52/1695 |
| workshop | A | 19:28:41.160 0/1785/117.87/1695 → 19:29:42.488 0/7255/81.68/585 | 19:29:42.535 0/7255/81.86/585 → 19:29:55.620 0/6807/115.86/1695 | 19:29:55.665 0/6807/115.86/1695 → 19:30:10.233 9/9306/150.04/1935 |
| reading_room | U | 19:34:49.676 0/6966/114.40/1695 → 19:36:09.408 15/6604/91.62/435 | 19:36:09.454 15/6604/91.62/1695 → 19:36:40.310 100/1248/114.90/990 | 19:36:40.353 100/1248/114.90/990 → 19:37:12.106 11/777/118.16/1860 |
| reading_room | M | 19:37:12.238 0/777/119.74/1860 → 19:38:17.640 0/4286/175.47/1935 | 19:38:17.690 0/4286/176.50/1935 → 19:38:50.637 0/2897/48.77/1695 | 19:38:50.682 0/2897/51.51/1695 → 19:39:23.596 6/4384/69.84/1695 |
| reading_room | P | 19:39:23.678 6/4384/73.22/1695 → 19:40:29.084 12/2482/88.18/1560 | 19:40:29.123 12/2482/88.71/1560 → 19:40:56.953 0/272/104.05/1695 | 19:40:56.992 0/272/104.05/1695 → 19:41:25.731 0/272/110.06/1695 |
| reading_room | B | 19:41:25.811 100/272/110.05/1695 → 19:42:27.535 0/272/103.24/825 | 19:42:27.577 0/272/100.66/825 → 19:42:54.612 11/272/116.86/1695 | 19:42:54.653 11/272/116.86/1695 → 19:43:20.738 0/272/116.56/1950 |
| reading_room | A | 19:43:20.806 53/272/119.21/1950 → 19:44:10.079 10/259/80.05/420 | 19:44:10.121 10/259/80.05/420 → 19:44:30.997 0/272/88.13/690 | 19:44:31.040 0/272/81.93/690 → 19:44:51.818 63/272/115.98/1695 |

### Original exit sharing

| Scene | Grid | Trial 1 | Trial 2 | Trial 3 |
| --- | --- | --- | --- | --- |
| enclosure | U | 19:18:03.630 0/1326/78.57/1695 → 19:18:12.430 0/1583/114.76/1695 | 19:18:12.469 0/1583/115.00/1695 → 19:18:15.676 0/3744/135.33/1950 | 19:18:15.715 0/3744/135.33/1950 → 19:18:19.403 0/3744/79.53/210 |
| enclosure | M | 19:18:19.450 0/3744/76.51/210 → 19:18:25.175 0/9736/139.12/1950 | 19:18:25.213 0/9736/139.12/1950 → 19:18:28.847 0/9749/114.60/1695 | 19:18:28.893 0/9749/114.60/1695 → 19:18:32.503 0/9749/39.48/210 |
| enclosure | P | 19:18:32.569 0/9749/39.43/210 → 19:18:39.381 0/9749/38.77/210 | 19:18:39.436 0/9749/38.74/210 → 19:18:43.184 0/10013/40.15/315 | 19:18:43.230 0/10013/40.03/315 → 19:18:47.009 0/10308/115.80/1695 |
| enclosure | B | 19:18:47.055 0/10308/115.85/1695 → 19:18:53.786 0/10627/39.78/210 | 19:18:53.934 0/10858/39.66/210 → 19:18:56.895 10/10401/104.95/900 | 19:18:56.946 10/10401/101.85/840 → 19:18:59.814 0/7883/44.32/300 |
| enclosure | A | 19:18:59.873 0/7883/44.33/300 → 19:19:06.271 0/1766/100.65/1695 | 19:19:06.313 0/1766/100.65/1695 → 19:19:09.956 0/1734/57.62/375 | 19:19:10.021 0/1734/51.60/375 → 19:19:13.388 0/1367/115.02/1695 |
| blog_spheres | U | 19:19:15.066 0/3482/69.76/330 → 19:19:33.385 0/5572/114.82/1695 | 19:19:33.458 0/5572/114.74/1695 → 19:19:41.139 95/13681/153.99/1935 | 19:19:41.188 95/13681/153.99/1935 → 19:19:49.531 0/13681/43.90/210 |
| blog_spheres | M | 19:19:49.633 24/13681/43.89/210 → 19:20:00.836 0/14258/44.09/270 | 19:20:00.897 0/14258/43.68/270 → 19:20:07.056 1/14601/107.63/450 | 19:20:07.101 18/14601/104.68/450 → 19:20:13.193 4/19026/82.66/1695 |
| blog_spheres | P | 19:20:13.261 4/19033/82.66/1695 → 19:20:23.027 0/21415/82.25/585 | 19:20:23.075 0/21415/82.25/585 → 19:20:27.544 16/14612/68.80/300 | 19:20:27.600 21/14510/65.55/300 → 19:20:33.057 0/11317/66.57/780 |
| blog_spheres | B | 19:20:33.112 18/11352/62.98/735 → 19:20:44.454 0/11317/44.54/210 | 19:20:44.513 0/11317/44.28/210 → 19:20:50.998 6/14148/133.97/780 | 19:20:51.042 6/14148/133.97/780 → 19:20:55.552 0/14404/55.23/210 |
| blog_spheres | A | 19:20:55.592 0/14404/52.04/210 → 19:21:04.004 0/14099/82.14/525 | 19:21:04.047 0/14099/82.14/525 → 19:21:08.850 0/11675/112.70/465 | 19:21:08.906 0/11675/109.78/435 → 19:21:14.077 0/11532/103.73/540 |
| workshop | U | 19:18:49.375 0/10284/113.99/1695 → 19:21:24.571 6/8765/115.70/1695 | 19:21:24.613 49/8765/115.92/1695 → 19:21:38.627 59/7746/125.15/1695 | 19:21:38.676 59/7746/125.27/1695 → 19:21:54.530 4/1018/116.27/1695 |
| workshop | M | 19:21:54.597 4/1018/116.37/1695 → 19:22:25.429 0/9222/116.90/1695 | 19:22:25.472 0/9222/116.94/1695 → 19:22:39.296 3/16603/105.76/1695 | 19:22:39.337 3/16603/105.76/1695 → 19:22:52.949 0/1327/135.31/1695 |
| workshop | P | 19:22:53.023 0/1252/135.31/1695 → 19:24:08.799 1/10312/116.37/1695 | 19:24:08.840 1/10312/116.94/1695 → 19:24:21.833 4/8156/116.92/1695 | 19:24:21.902 4/8157/116.92/1695 → 19:24:35.818 4/4134/128.08/1695 |
| workshop | B | 19:24:35.895 4/4134/128.08/1815 → 19:25:31.502 0/13444/101.07/1695 | 19:25:31.540 0/13444/101.07/1695 → 19:25:43.724 7/7623/120.38/1695 | 19:25:43.781 7/7625/120.38/1695 → 19:25:56.006 3/7980/126.39/1695 |
| workshop | A | 19:25:56.068 3/7980/126.39/1695 → 19:26:58.826 0/15646/91.89/1110 | 19:26:58.870 0/15646/87.08/1110 → 19:27:11.355 10/16385/84.22/1215 | 19:27:11.404 10/16385/84.61/1395 → 19:27:24.201 1/1214/115.89/1695 |
| reading_room | U | 19:18:12.983 0/1669/114.73/1695 → 19:21:40.282 39/1018/117.98/1695 | 19:21:40.321 39/1018/117.98/1950 → 19:22:15.850 0/9295/110.16/1695 | 19:22:15.891 0/9295/110.94/1935 → 19:22:51.072 0/3784/124.76/1935 |
| reading_room | M | 19:22:51.157 2/3781/124.94/1935 → 19:24:24.645 53/4722/145.54/1950 | 19:24:24.688 53/4722/145.54/1950 → 19:24:59.856 58/3233/118.20/1935 | 19:24:59.899 58/3233/118.20/1935 → 19:25:35.245 7/7235/98.82/1935 |
| reading_room | P | 19:25:35.317 7/7235/103.78/1935 → 19:27:19.627 0/3374/130.38/1695 | 19:27:19.670 100/3374/131.32/1695 → 19:27:59.723 100/3308/87.60/450 | 19:27:59.776 100/3308/85.06/1695 → 19:28:33.747 98/3660/192.42/1965 |
| reading_room | B | 19:28:33.844 98/3739/186.76/1965 → 19:30:21.354 22/2964/85.24/1695 | 19:30:21.397 22/2964/85.24/1695 → 19:30:55.519 0/6894/102.53/885 | 19:30:55.558 0/6894/102.53/1800 → 19:31:28.203 57/9393/140.60/1935 |
| reading_room | A | 19:31:28.311 57/9393/140.68/1935 → 19:33:18.836 81/9013/81.45/600 | 19:33:18.888 81/9013/81.36/600 → 19:33:46.189 0/10338/138.81/1950 | 19:33:46.235 51/10338/138.81/1950 → 19:34:10.872 5/1012/76.49/1050 |

## Reproduction

Run at repository root with the Vulkan 1.4.321 SDK environment active, CMake and Ninja on PATH and access to the same scene assets. `--benchmark` takes three paired samples internally and emits the GPU endpoint log for each. The wrapper also records the outer endpoints. Per-scene directories below retain only the last PPM for each grid and format. Use separate output directories for each invocation. The timing runs use validation disabled. The enclosure, spheres and workshop sweep timings were collected at `65f2ceff` before the mapping refactor. The subsequent room sweep, serial confirmation and validation exercise the consolidated map and the release-capable builder at `78cebd08`. Run the last group in its own shell or subshell.

```bash
export PATH="$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:${LD_LIBRARY_PATH:-}"
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
B=cpp/out/build
O=cpp/out/p10_w3
mkdir -p "$O"
cmake -S cpp -B "$B" -G Ninja -DCMAKE_CXX_COMPILER=g++-11 \
  -DBOLT_WITH_VULKAN=ON -DBOLT_RESEARCH_FP64=ON
cmake --build "$B" -j 8
python3 tools/backend_includes.py
OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE ctest --test-dir "$B" -j 4 --output-on-failure
glslc --target-env=vulkan1.3 -O cpp/shaders/vulkan/solve_u8_delta.comp -o "$O/check.spv"
for spv in "$B"/shaders/*.spv "$O/check.spv"
do
  spirv-val --target-env vulkan1.3 "$spv" || exit 1
done

snapshot() {
  nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm \
    --format=csv,noheader,nounits
  cat /proc/loadavg
}
run_check() {
  name=$1
  shift
  snapshot > "$O/$name.load"
  code=0
  "$B/vk_adaptive_k_check" --device 0 --out "$O/$name" "$@" > "$O/$name.log" 2>&1 || code=$?
  snapshot >> "$O/$name.load"
  return "$code"
}
export OMP_WAIT_POLICY=PASSIVE
OMP_NUM_THREADS=12 run_check newsmall --benchmark --sweep enclosure blog_spheres
OMP_NUM_THREADS=12 run_check newbench --benchmark --sweep workshop
OMP_NUM_THREADS=24 run_check newroom --benchmark --sweep reading_room

export OMP_NUM_THREADS=24
run_check solosmall --benchmark enclosure blog_spheres
run_check solobench --benchmark workshop
run_check soloroom --benchmark reading_room
for flag in --no-fp16 --fp16
do
  for trial in 1 2 3
  do
    snapshot
    OMP_NUM_THREADS=8 "$B/vk_solve_check" --device 0 "$flag" enclosure
    snapshot
  done
done
(
  export VK_LOADER_DEBUG=layer VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select
  export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
  export VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_REPORT_FLAGS=error,warn,info
  export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
  OMP_NUM_THREADS=20 run_check finalval --validation --sweep enclosure blog_spheres workshop
  OMP_NUM_THREADS=14 run_check valroom --validation --sweep reading_room
)
grep -E 'Inserted device layer|Current Enables|vk_adaptive_k_check PASS|Unloading layer' \
  "$O"/{finalval,valroom}.log
! grep -E 'Validation Error|VUID-|SYNC-HAZARD|ERROR|object leak' "$O"/{finalval,valroom}.log
```

The original split can be reproduced in a separate checkout at `987f4418` with the same three `--benchmark --sweep` invocations, 12 threads for all scenes, and separate output names. Apply the combined gate to the logged `peak_fg` explicitly for that revision. The quotient diagnostic predates the final packer commit. To reconstruct its rounding behavior, omit the adjacent higher-code acceptance in `quantize` on a diagnostic copy. The new exact probe will intentionally reject this change. Never score a failed probe as an accepted benchmark.

For a table entry, group `result` records by scene, policy and format. Divide payload bytes by F NNZ, compute savings relative to the same series' U16, convert ratios to percentages and use the middle of three samples for each median. Retain the maximum error and minimum PSNR for the quality gate and the maxima of `sent`, `peak`, `peak_fg` and `peak_h` for passivity. Re-evaluate the Pareto comparisons before rounding. Build directories, telemetry, PPMs and PNGs are local experiment outputs and are excluded from the commit.
