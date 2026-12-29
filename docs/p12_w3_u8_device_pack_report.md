# Device packing and subgroup SpMV for U8 + Delta16

Leader review • P12-W3 • base `eec6ccbb` • tested code `9e59df56` • GPU 1, GeForce RTX 3090, driver 610.43.03 • 2026-12-29

**Decision** — Accept the device packer and row-length dispatch for the optional U8 solver. On GPU 1 the final decoder won all 512 paired SpMV comparisons. The serial run saved 6.41–21.54% of F time across the eight grids. Uniform workshop and reading room went from seconds of CPU work to 12.3 and 28.1 ms per warm pack. The first calls took 54.8 and 107.1 ms. Keep FP16 as the control and leave production defaults unchanged.

## Human progress overview

### 第一步　把矩阵压缩移到显卡

- **目标与行动**　直接读取显存中的单元矩阵，完成行内排序、分块、量化和列能量检查。
- **困难**　原方法要把数百万项读回主机，排序后再上传。极小权重还会在不同设备上出现一位舍入误差。
- **解决方法**　用原始位置区分重复列，在寄存器中处理短行。极小的缩放系数按最小浮点单位计算，逐行对照主机结果。
- **实测结果**　均匀网格下，车间和阅览室的主机压缩分别用时 2,014 和 4,368 毫秒。显卡首次压缩分别用时 54.8 和 107.1 毫秒，预热后降至 12.3 和 28.1 毫秒。
- **现状与下一步**　首次调用仍受显卡降频和内存分配影响。下一步可在连续重建时复用流水线和临时缓冲区。

### 第二步　验证求解速度与画质

- **目标与行动**　用相同的光照、传输和收敛条件，交替测量半精度矩阵和压缩矩阵。
- **困难**　阅览室有超过一百万条短行。一次只解一个块会让许多线程空等。
- **解决方法**　最短的行交给单个线程，稍长的行由八个线程协作，长行按两个块并行解码。同时连续记录显卡频率。
- **实测结果**　在均匀网格下，车间的矩阵乘法从 5.33 降至 4.24 毫秒，阅览室从 6.49 降至 5.74 毫秒。两轮计时和独立验证的最大光场误差为 0.05543%，最低峰值信噪比为 75.60 分贝，最大列和为 1.00000679。
- **现状与下一步**　保留可选压缩路径。小矩阵的时间差很小，应在目标设备和实际负载上复测。

## Interface and storage contract

Call `pack_solver_matrix(ctx, raw, MatrixCompression::U8Delta16, audit, nullptr, &links)` on the scaled FP32 table returned by `full.assets(relation)`. The last argument supplies existing FP32 G column indices and weights. A caller with just a host relation may still pass it as argument five, which stages G alone. Do not pass both. With neither, the check covers F alone. `FP16` keeps the existing CPU control. `U8Delta16Reference` is the independent CPU encoding used by `--audit`.

1. The two new compute shaders are included by the existing CMake glob. The ordering pass maps each populated cell slice, checks CSR bounds and sorts keys by (column, original position). One subgroup sorts a register tile with a bitonic network. Larger rows merge sorted runs by binary rank in the opposing run. Empty cell slots can have a zero start after a populated slice. The final mapping checks the preceding populated slice and total row coverage.
2. Per-length histograms allocate record and word ranges, with logarithmic bins beyond 128 terms. The second pass forms blocks of up to 16. A block uses a 32-bit absolute base, three binary32 scales, ⌈n/2⌉ gap words, ⌈3n/4⌉ RGB words and one extra word per gap ≥65,535 in lane order. The first gap is zero, as are duplicate gaps. The sentinel is `0xffff`. There is no padding to 16 terms. A full block without escapes is 96 bytes.
3. The scale uses correctly rounded peak/255, stepped down once if the decoded peak is too high. The shader divides the significand as an integer and checks adjacent byte codes against the actual decoded product. Subnormal scales use units of 2⁻¹⁴⁹. The CPU control decodes every coefficient independently, checking its column, extent and conservative rounding. GPU record placement may vary within a bin. The audit matches by unique target, checks bucket, cell and length, then compares every packed word including padding and escape data.
4. Each channel of a column uses two atomic 32-bit words in unsigned Q16.48. For a represented nonnegative binary32 addend, truncation loses less than 2⁻⁴⁸ before final conversion back to binary32. The low-word atomic returns the carry input for the high word. Reduce maxima once for decoded F and again after adding G by source. Reject invalid weights, faults and maxima over 1.0001. The CPU audit uses compensated channel sums and requires the maxima to agree within one binary32 epsilon. H is unchanged and independently checked on the host. No post-hoc energy normalization.
5. Two synchronous submissions read back **two 48-byte summaries** for exact sizing and the final check. No F rows, indices, weights or stream cross to the host during device packing. The output owns GPU copies of the descriptor table, logical CSR offsets and targets, its record buffer and packed `col_idx`. Both ordinary weight buffers are empty. Destroy it with `destroy_cell_assets`. The correctness run releases builder scratch and raw F before solving either format. Masked `SolverGpu` calls fetch just the records on demand for filtering and NNZ accounting. The separate host-only bucket builder still requires a host mirror. The unmasked path never requests one.
6. The packer needs arithmetic, shuffle and ballot subgroup operations. The decoder also uses relative shuffles. Both need full subgroups of at least 16 lanes dividing 128. GPU 1 uses 32. Scratch requested in bytes is approximately 16 × NNZ + 16 × rows + 24 × unknowns, plus counters, before the output. Retained F sizes below exclude scratch, input, H, G, alignment and scene data. The API creates and destroys the pipelines and scratch per call. Passing full storage ranges remains subject to device limits.

## Timings and crossover

**U** uses uniform K = 4. **M** uses the matched guarded grid with diffuse K = 1 and minimum roughness 1.0. **16** is sorted FP16 CSR rounded toward zero. **8** is linear U8 + Delta16. Both use FP32 H and G, n = 8 and the same conservative private-exit split as the [earlier experiment](p10_w3_adaptive_k_u8_delta_report.md). M projects fine-grid lighting and transport, so the fine precomputation remains a setup cost. The two formats in each pair share the same underlying FP32 F. This test holds optics and raster visibility fixed. No production default or other pipeline changed.

### Pack elapsed time, ms

CPU is the independently timed U8 reference with stable sorting, readback, conservative audit and upload. First is the device call following scene setup, before FP16 preparation. Warm is the median of three separate complete device repacks after interleaved solves. Each call includes pipeline setup, allocation, GPU execution, synchronization, both summaries and temporary cleanup. Output destruction and optional stream comparisons are outside the intervals. Speedups divide CPU by the indicated device time. The CPU control and optional audit are outside the timed device path.

| Grid | CPU | First | × first | Warm | × warm | Warm observations |
|---|---:|---:|---:|---:|---:|---|
| enclosure U | 66.41 | 13.04 | 5.1 | 4.68 | 14.2 | 6.63, 4.68, 4.54 |
| enclosure M | 27.33 | 6.83 | 4.0 | 4.44 | 6.2 | 6.91, 4.44, 4.28 |
| blog\_spheres U | 140.37 | 5.43 | 25.9 | 5.82 | 24.1 | 7.63, 5.82, 5.21 |
| blog\_spheres M | 131.71 | 5.33 | 24.7 | 5.54 | 23.8 | 9.12, 5.54, 5.20 |
| workshop U | 2014.16 | 54.83 | 36.7 | 12.25 | 164.4 | 17.78, 12.17, 12.25 |
| workshop M | 2130.82 | 11.89 | 179.1 | 11.92 | 178.8 | 15.49, 11.92, 11.65 |
| reading\_room U | 4367.91 | 107.05 | 40.8 | 28.11 | 155.4 | 38.34, 28.11, 26.60 |
| reading\_room M | 4931.06 | 39.76 | 124.0 | 28.23 | 174.6 | 27.55, 28.23, 36.30 |

For uniform workshop and reading room, first-call speedups of **36.7× and 40.8×** clear the 30× goal, but both first calls exceeded 50 ms. Warm medians were below 20 ms for workshop and 50 ms for reading room. This is the elapsed time to pack resident F, including G in the passivity check. It excludes creating F, lighting and transport. The 1.77 s and 3.94 s figures from the earlier GPU 0 study are historical context. All ratios here use a same-run CPU control on GPU 1. The original CPU implementation and the audit variant have different sort costs. The separate run below shows the spread in packing time even with identical code.

### Steady interleaved solves, GPU ms

Each run builds a fresh operator per grid. Warmup lasts at least 12 complete pairs and at least 2 seconds. Measurement covers 32 pairs with alternating first format, keeping both tables resident in one solver. Every measured solve checks convergence at the normal tolerance every round, without vector downloads. **F** sums the iterative cell timestamps. **Solve** sums GPU batch times including initialization and final publication. A separate solve outside the measurement window downloads vectors and scores images. The `pair` lines are the timing source. The single `result` timings can include large idle-clock changes after evaluation and are excluded.

Times are componentwise medians. Savings are 100 × (1 − median of the paired U8/FP16 F ratio). Wins count pairs with lower U8 F time. The ratio band spans the fourth through 29th ordered pair ratios and describes the observed spread.

| Grid | Rounds | F16 | F8 | Solve16 | Solve8 | F saved % | Wins / 32 | F ratio band |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| enclosure U | 30 | 0.2529 | 0.2371 | 1.3958 | 1.3833 | 6.41 | 32 | 0.908–0.947 |
| enclosure M | 30 | 0.1853 | 0.1592 | 1.0198 | 0.9815 | 13.85 | 32 | 0.845–0.878 |
| blog\_spheres U | 26 | 0.6543 | 0.5151 | 2.2173 | 2.0858 | 21.27 | 32 | 0.777–0.794 |
| blog\_spheres M | 26 | 0.5668 | 0.4582 | 2.1198 | 2.0142 | 19.24 | 32 | 0.802–0.816 |
| workshop U | 23 | 5.3289 | 4.2383 | 16.5430 | 15.4730 | 20.48 | 32 | 0.794–0.799 |
| workshop M | 23 | 5.3903 | 4.2291 | 17.6694 | 16.4993 | 21.54 | 32 | 0.784–0.786 |
| reading\_room U | 16 | 6.4886 | 5.7375 | 20.3988 | 19.6613 | 11.57 | 32 | 0.883–0.886 |
| reading\_room M | 16 | 6.4225 | 5.5941 | 20.2508 | 19.4333 | 12.89 | 32 | 0.870–0.872 |

**Where the change pays off** — in both final runs, U8 won on median F from 39,214 to 16,554,128 terms, spanning means of 2.95–22.08 terms per nonempty row. The clearest crossover was on uniform reading room. With 63.37% of its terms in rows of length ≤16, the paired long-block variant still took 11.100 ms against 6.487 ms FP16. Sharing 5–16 terms across eight lanes brought that to 5.709 ms against 6.500 ms. Uniform workshop had only 20.80% of terms in short rows and already won after pairing blocks (4.985 vs 5.361 ms).

There is no universal break-even row length in these data. The earlier eight-lane variant lost on the 39,214-term matched enclosure at 1965 MHz (0.1915 vs 0.1669 ms). Small-grid differences can be tens of microseconds, and blog spheres favored the earlier paired decoder among the U8 variants. Keep the common fast path for both large scenes. Recheck tiny scenes before introducing a format switch.

### Clock evidence

A continuous `nvidia-smi -i 1` process requested 10 ms samples. These are the nearest SM readings before and after each measured interval and the range and median of the in-window readings. The system-clock markers align the trace. All elapsed host times use `steady_clock`. The benchmark also takes outer snapshots. Clocks were free to boost. Utilization includes our work and cannot separate background activity. The primary run was serial after CTest and validation. Other cards were in use. GPU 1 was shared with the environment and no clock lock or power limit change was requested.

| Grid | Warm pairs | Window ms | Samples | Before MHz | During MHz | Median MHz | After MHz | GPU busy % | Memory MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| enclosure U | 217 | 256 | 25 | 1965 | 1965 | 1965 | 1965 | 53 | 9751 |
| enclosure M | 255 | 219 | 22 | 1965 | 1965 | 1965 | 1965 | 43–44 | 9751 |
| blog\_spheres U | 187 | 348 | 34 | 1965 | 1965 | 1965 | 1965 | 52–53 | 9751 |
| blog\_spheres M | 214 | 294 | 29 | 1965 | 1965 | 1965 | 1965 | 54 | 9751 |
| workshop U | 37 | 1528 | 146 | 1950 | 1950 | 1950 | 1950 | 74–77 | 9751 |
| workshop M | 33 | 1580 | 152 | 1950 | 1950 | 1950 | 1950 | 76–79 | 9751 |
| reading\_room U | 19 | 2917 | 266 | 1965 | 1950–1965 | 1965 | 1950 | 53–61 | 9751 |
| reading\_room M | 19 | 2679 | 256 | 1965 | 1965 | 1965 | 1965 | 57–69 | 9751 |

### Independent run and original CPU times

The main tables use the serial repeat. This earlier run of the same final code overlapped CPU checks through part of reading room. It used the same 32-pair protocol, including a fresh build for each grid. The original CPU column is from the unmodified encoder at `380c7033`. All times are ms. The clock range covers the earlier solve pairs.

| Grid | Original CPU | Audit CPU | First | Warm | F16 | F8 | Solve16 | Solve8 | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure U | 69.29 | 60.46 | 13.03 | 5.73 | 0.2540 | 0.2376 | 1.3962 | 1.3824 | 1965 |
| enclosure M | 49.98 | 27.35 | 6.72 | 4.31 | 0.1843 | 0.1597 | 1.0198 | 0.9821 | 1965 |
| blog\_spheres U | 189.83 | 141.09 | 6.48 | 4.95 | 0.6574 | 0.5140 | 2.2214 | 2.0858 | 1965 |
| blog\_spheres M | 158.52 | 120.68 | 5.47 | 5.07 | 0.5693 | 0.4582 | 2.1291 | 2.0195 | 1950 |
| workshop U | 2205.92 | 2210.89 | 54.76 | 38.79 | 5.3279 | 4.2373 | 16.5159 | 15.4260 | 1950–1965 |
| workshop M | 2379.90 | 2124.30 | 26.66 | 24.02 | 5.3796 | 4.2276 | 17.6874 | 16.5654 | 1935–1950 |
| reading\_room U | 4245.84 | 3840.14 | 111.94 | 32.63 | 6.4799 | 5.7288 | 20.3999 | 19.6430 | 1950–1965 |
| reading\_room M | 4356.10 | 4185.72 | 55.43 | 30.47 | 6.4251 | 5.6064 | 20.2603 | 19.4386 | 1950–1965 |

### Storage and row distribution

Mean and maximum lengths use nonempty rows. Short % counts terms in rows of at most 16. MiB includes all retained F buffers. Same-grid savings isolate encoding, while the next column also includes adaptive directions for M. B/term uses payload alone, with 12 B/term for FP16.

| Grid | NNZ | Rows | Max | Mean | Short % | Escapes | F16 MiB | F8 MiB | Same-grid saved % | Saved vs U16 % | U8 B/term |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure U | 71914 | 24388 | 111 | 2.95 | 75.72 | 0 | 1.497 | 1.468 | 1.95 | 1.95 | 11.5739 |
| enclosure M | 39214 | 8038 | 111 | 4.88 | 55.47 | 0 | 0.676 | 0.572 | 15.40 | 61.81 | 9.2172 |
| blog\_spheres U | 555166 | 53690 | 118 | 10.34 | 29.16 | 0 | 7.750 | 5.314 | 31.43 | 31.43 | 7.3999 |
| blog\_spheres M | 512926 | 32570 | 118 | 15.75 | 23.33 | 0 | 6.783 | 4.251 | 37.33 | 45.15 | 6.8234 |
| workshop U | 7754240 | 361183 | 234 | 21.47 | 20.80 | 72489 | 97.243 | 56.955 | 41.43 | 41.43 | 6.5521 |
| workshop M | 7732130 | 350128 | 234 | 22.08 | 20.57 | 72489 | 96.736 | 56.398 | 41.70 | 42.00 | 6.5297 |
| reading\_room U | 16554128 | 1393028 | 182 | 11.88 | 63.37 | 44288 | 221.559 | 139.788 | 36.91 | 36.91 | 6.8205 |
| reading\_room M | 16494872 | 1363400 | 182 | 12.10 | 63.24 | 44288 | 220.202 | 138.290 | 37.20 | 37.58 | 6.7929 |

### Accepted and rejected shader and layout decisions

| Decision | Disposition | Evidence |
|---|---|---|
| Sort, size, encode and check columns on device | Accept | Exact stream parity on all scene grids. A separate probe verifies the decoded product for duplicate columns and large gaps. Retain the host path for independent checks. |
| Search all cell starts as one ordered list | Reject | The enclosure exposed empty trailing slots. The probe alone did not exercise that ownership layout. |
| Multiply a subnormal scale directly during the conservative check | Reject | Workshop target 487881 had scale word `0x2ebd3` in a 34-term row where the CPU returned `0x2ebd2`. The corrected integer-unit check reproduces the CPU word. |
| Keep adjacent gaps, compact tails and a separate full-gap list | Accept | Preserves the format and exact storage. A row with one term still costs 24 B. |
| One scalar lane through 16 terms and one 16-term block per subgroup step | Reject | Leaves most lanes idle and repeats escape scans on long rows. |
| Paired blocks with ballot ranks and a scalar short-row loop | Retain the long-row part | Speculatively read the next gap word only inside the row. A first-block escape defers the second block until its actual start is known. Scalar-only short rows remained costly in reading room. |
| One lane at 1–4 terms, eight at 5–16, subgroup above 16 | Accept | Eight lanes decode two gaps apiece with a segmented scan, two ballots and a reduction. Two-dimensional dispatch covers the larger bucket counts. The tradeoff is visible on small grids below. |
| Count short-row escapes before writing sorted keys, derive totals in the prefix pass | Accept | Single-tile rows avoid a second read of sorted keys and cross-subgroup synchronization. Allocation and clock variation limit conclusions about pack wall time alone. |
| Single warmup, endpoint-only telemetry or treating the whole solve as SpMV | Reject | Earlier clocks swung from 210 to 1695 MHz. Paired GPU scopes and continuous telemetry distinguish the two costs. |

**Decoder comparison** — iterative F GPU ms, medians of 32 interleaved pairs per grid. Original uses the CPU stream and prior shader at `380c7033`. Paired uses device placement and the scalar short path at `21e331b0`. Eight uses `dd40a1da` before register counting. Final uses the last packing revision. Original and Paired warmed for at least 1.2 seconds, Eight and Final for at least 2 seconds. All warmed for at least 12 pairs. Between-run comparisons also include independent builds, record order, boost and host load. The original enclosure samples included a clock change from 1830 to 1980 MHz on U and a steady 1710 MHz on M. The original room run also had a brief diagnostic process at its boundary. Use the final paired measurements for speed claims.

| Grid | Original | Paired | Eight | Final |
|---|---:|---:|---:|---:|
| enclosure U | 0.3348 | 0.2847 | 0.2314 | 0.2371 |
| enclosure M | 0.2949 | 0.1577 | 0.1915 | 0.1592 |
| blog\_spheres U | 0.6646 | 0.4823 | 0.5212 | 0.5151 |
| blog\_spheres M | 0.6308 | 0.4372 | 0.4700 | 0.4582 |
| workshop U | 7.9514 | 4.9848 | 4.2337 | 4.2383 |
| workshop M | 8.0742 | 4.9244 | 4.3315 | 4.2291 |
| reading\_room U | 11.3792 | 11.0996 | 5.7093 | 5.7375 |
| reading\_room M | 11.5410 | 10.9901 | 6.0600 | 5.5941 |

## Numerical and validation results

The field metric is 100 × ‖u − u₄‖₂ / ‖u₄‖₂ on fine-lifted RGB flux against the same scene's uniform FP16 result. PSNR uses all 6,220,800 continuous sRGB channel samples at 1920 × 1080 before 8-bit rounding. ∞ denotes the reference compared with itself. Bad counts invalid field, arrival or image values. No NaN or infinity occurred in those outputs. Gross is the builder maximum. The next three columns are independent passivity gates.

| Arm | u_rel_L2 % | PSNR dB | Gross | F | F+G | H | Bad |
|---|---:|---:|---:|---:|---:|---:|---:|
| enclosure U16 | 0.0000000 | ∞ | 1.00000107 | 1 | 1.00000024 | 1.00000131 | 0 |
| enclosure U8 | 0.0104340 | 82.6512 | 1.00000107 | 1.00000036 | 1.00000036 | 1.00000131 | 0 |
| enclosure M16 | 0.0002289 | 117.8063 | 1.00000083 | 1 | 1.00000024 | 1.00000131 | 0 |
| enclosure M8 | 0.0105040 | 82.4860 | 1.00000083 | 1.00000012 | 1.00000024 | 1.00000131 | 0 |
| blog\_spheres U16 | 0.0000000 | ∞ | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0 |
| blog\_spheres U8 | 0.0488978 | 83.9464 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0 |
| blog\_spheres M16 | 0.0001848 | 148.3960 | 1.00000203 | 1 | 1.00000048 | 1.00000191 | 0 |
| blog\_spheres M8 | 0.0483779 | 83.9787 | 1.00000203 | 1.00000203 | 1.00000203 | 1.00000191 | 0 |
| workshop U16 | 0.0000000 | ∞ | 1.00000536 | 1.00000048 | 1.00000095 | 1.00000322 | 0 |
| workshop U8 | 0.0552176 | 95.9433 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0 |
| workshop M16 | 0.0155250 | 123.4264 | 1.00000536 | 1.00000048 | 1.00000095 | 1.00000322 | 0 |
| workshop M8 | 0.0540056 | 95.9787 | 1.00000536 | 1.00000536 | 1.00000536 | 1.00000322 | 0 |
| reading\_room U16 | 0.0000000 | ∞ | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0 |
| reading\_room U8 | 0.0113976 | 75.6008 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0 |
| reading\_room M16 | 0.0007807 | 131.4449 | 1.00000393 | 1.00000072 | 1.00000072 | 1.00000679 | 0 |
| reading\_room M8 | 0.0110198 | 75.8322 | 1.00000393 | 1.00000274 | 1.00000274 | 1.00000679 | 0 |

Across both final-code benchmark runs and the validation run, all 48 results passed. The worst field error was **0.0554278%**, the minimum PSNR was **75.60083 dB** and the greatest column sum was **1.00000679**. Every run checked 83,762,741 packed words with zero mismatches. The gates are 0.1%, 75 dB and 1.0001, respectively.

### Khronos and synchronization validation

Release build with GCC 11.5, `-Wall -Wextra -Wpedantic`, zero compiler warnings. All three GLSL 460 shaders compiled independently for Vulkan 1.3 with optimization, matched the built binaries byte for byte and passed validation. All 82 build shader modules passed `spirv-val`. The backend include check walked 8,535 includes across 368 files and found zero violations. CTest passed 61/61. The existing enclosure solver checks passed on GPU 1 with both FP32 and FP16 weights, including active subset parity.

The separate probe and the four-scene validation run used GPU 1 with 24 OpenMP threads. The loader recorded insertion and unloading of the Khronos device layer. Both logs explicitly list synchronization validation as enabled. The full run exercised all 16 results, including solves and Flight after releasing raw F for each grid. There were zero validation errors, synchronization hazards, VUIDs, validation warnings or reported leaks through teardown. The loader warned that the requested Mesa selector disable filter was applied. The layer's informational instance status includes the identifier `WARNING-CreateInstance-status-message`.

```text
Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT.
Inserted device layer "VK_LAYER_KHRONOS_validation" (libVkLayer_khronos_validation.so)
Delta16 GPU probe PASS escapes=4
vk_adaptive_k_check PASS
Unloading layer library libVkLayer_khronos_validation.so
```

Retained B is builder storage after release. These are validation-only U8 results, excluded from performance statistics.

| Grid | Retained B | Audited words | L2 % | PSNR dB | F | F+G | H | Bad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure U | 26231112 | 208081 | 0.0104860 | 82.49737 | 1.00000036 | 1.00000036 | 1.00000131 | 0 |
| enclosure M | 9368232 | 90361 | 0.0105061 | 82.47829 | 1.00000012 | 1.00000024 | 1.00000131 | 0 |
| blog\_spheres U | 42846536 | 1027037 | 0.0483867 | 83.9791 | 1.00000203 | 1.00000203 | 1.00000191 | 0 |
| blog\_spheres M | 29099336 | 874973 | 0.0483619 | 83.98109 | 1.00000203 | 1.00000203 | 1.00000191 | 0 |
| workshop U | 207911112 | 12701643 | 0.0537828 | 96.25675 | 1.00000536 | 1.00000536 | 1.00000322 | 0 |
| workshop M | 200650392 | 12622047 | 0.0536415 | 96.22012 | 1.00000536 | 1.00000536 | 1.00000322 | 0 |
| reading\_room U | 625220936 | 28226701 | 0.0260117 | 75.83333 | 1.00000274 | 1.00000274 | 1.00000679 | 0 |
| reading\_room M | 606152840 | 28011898 | 0.0109609 | 75.83194 | 1.00000203 | 1.00000203 | 1.00000679 | 0 |

An earlier validation process ended with SIGTERM before all scenes finished. Its partial log is excluded. The validation table uses the complete rerun through layer unload.

**Synthetic probe** — unsorted rows of lengths 5, 21, 145 and 3 over 200,000 unknowns, duplicate columns, gaps 65,534 / 65,535 / 65,536, multiple escapes, merge levels, partial blocks, source and laid-in contributions. Exactly four escapes, zero difference from the binary CPU sums for FP16 and device U8. Both mask strategies pass with the single cell active and inactive. The probe checks a subnormal scale and zero channels. It also requires rejection of negative, negative subnormal, NaN, infinity, overfull duplicate columns and F = 0.5 plus G = 0.75 at one source.

**Visual inspection** — inspected U16, U8 and M8 PNG previews and 2× crops of 200 × 112 pixels from the first final-code run. The origins in scene order were (820,624), (1210,415), (926,424) and (1080,570). The enclosure silhouette, metal highlight, bottle and pegboard outlines, chair edges and diagonal light boundary agree visually. Highlight grain, the bright worktop and wall speckle persist across formats. I saw no new directional seam or missing geometry. Existing ownership diagnostics reported 192 disagreements on each of enclosure and blog_spheres, shared by both controls. This comparison measures changes against uniform FP16 without an independent physical ground truth.

## Reproduction

Run at the worktree root with Vulkan SDK 1.4.321 build 1, CMake and Ninja available. Set `VULKAN_SDK` to the SDK architecture directory. A fresh checkout needs the same scene data. Build products, logs and images go under the ignored output directory.

```bash
set -eu
export PATH="$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:${LD_LIBRARY_PATH:-}"
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=24
B=cpp/out/build
O=cpp/out/p12_w3
mkdir -p "$O"
cmake -S cpp -B "$B" -G Ninja -DCMAKE_CXX_COMPILER=g++-11 \
  -DCMAKE_BUILD_TYPE=Release -DBOLT_WITH_VULKAN=ON -DBOLT_RESEARCH_FP64=ON
cmake --build "$B" -j 8
python3 tools/backend_includes.py
OMP_NUM_THREADS=4 ctest --test-dir "$B" -j 6 --output-on-failure
for f in cpp/shaders/vulkan/solve_u8*.comp
do
  glslc --target-env=vulkan1.3 -O "$f" -o "$O/check.spv"
  spirv-val --target-env vulkan1.3 "$O/check.spv"
  cmp "$O/check.spv" "$B/shaders/$(basename "$f").spv"
done
for f in "$B"/shaders/*.spv
do
  spirv-val --target-env vulkan1.3 "$f"
done
(
  export VK_LOADER_DEBUG=layer VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select
  export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
  export VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_REPORT_FLAGS=error,warn,info
  export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
  "$B/vk_adaptive_k_check" --device 1 --validation --audit --probe-only >"$O/probe.log" 2>&1
  "$B/vk_adaptive_k_check" --device 1 --validation --audit --out "$O/validated" \
    enclosure blog_spheres workshop reading_room >"$O/validated.log" 2>&1
)
grep -E 'Inserted device layer|Current Enables|PASS|Unloading layer' "$O/validated.log"
if grep -Ei 'Validation Error|Validation Warning|VUID-|SYNC-HAZARD|ERROR|object leak|not been destroyed' "$O/validated.log"
then
  exit 1
fi
(
  nvidia-smi -i 1 --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,clocks.mem \
    --format=csv,noheader,nounits -lms 10 >"$O/serial.csv" &
  monitor=$!
  trap 'kill "$monitor" || true' EXIT
  "$B/vk_adaptive_k_check" --device 1 --benchmark --trials 1 --audit --out "$O/serial" \
    enclosure blog_spheres workshop reading_room >"$O/serial.log" 2>&1
)
OMP_NUM_THREADS=8 "$B/vk_solve_check" --device 1 --no-fp16 enclosure
OMP_NUM_THREADS=8 "$B/vk_solve_check" --device 1 --fp16 enclosure
```

Group `pair` by scene, policy, trial and pair index. Join timestamps from the same host by converting local time to Unix milliseconds. Read the CPU control from `audit`, first device time from U8 `result`, and repeated calls from `repack`. Omit `--audit` to skip the U8 CPU oracle. The comparative executable still prepares FP16 for scoring. The default benchmark uses three trial builds if `--trials` is omitted.
