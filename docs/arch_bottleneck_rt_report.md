# RT tail latency, queue overlap and ordered traversal on GA102

**Result.** In Workshop the throughput gate reduced sharp readout from 6.450 to 2.392 ms. Exact software compaction after each segment took 5.697 ms on that same gated queue. Concurrent solve increased Flight GPU time by 69%. The largest traversal gap came from preserving closed-edge semantics. Sorting and resolving candidates took 2.25× closest-hit time, rising to 36.89× with complete recovery. These results motivate a continuation experiment and an intersection correctness experiment. They do not prove that software has exhausted its options.

## Progress in four steps

**第一步 · Find the long paths.** Only 0.49% of Workshop pixels entered the sharp queue. Counting physical bounces and checking workgroup clocks revealed two different effects. Deep events had about one active lane per warp, and a few late groups extended the dispatch. The next model should predict both effects.

**第二步 · Test a software remedy.** Packing survivors after every segment preserved the output. The queue had too few survivors to keep the GPU busy late in the frame. Packing was slower in both glass scenes under both policies. Keep the production gate and compare cheaper ways to schedule continuations.

**第三步 · Share the GPU.** Run the real solve and readout on separate queues and time both. A shorter combined schedule can hide a much slower readout. A controlled change in the address footprint reproduced much of the slowdown. Model memory contention alongside scheduling before recommending overlap on a latency-critical frame.

**第四步 · Account for missing intersections.** Replay identical rays and check ordered layers against the CPU. The expensive recovery pass restores hits that candidate sorting alone cannot supply. Test conservative boundary reporting first. Larger ray bundles gave little evidence for a large throughput gain on these rays.

## Experimental setup

All figures come from the headless `vk_hw_bottleneck_rt` target. Device 2 was a GeForce RTX 3090, GA102, driver 610.43.03. The architectural model uses 82 SMs, 82 second-generation RT cores, 32 lanes and a shared 6 MB L2. Vulkan reported subgroup size 32, timestamp period 1.00 ns and 64 valid timestamp bits on both selected queues. The 1 ns number converts **query ticks**, with no implication of 1 ns measurement precision. Hardware performance counters were unavailable. Observables below are subgroup masks, software events, shader clocks, timestamp queries, fence time and numerical outputs.

The raster stage uses classic render passes and framebuffers. All RT work uses compute-stage `rayQueryEXT` against the actual `GpuScene` structures. A single CPU-built lookup frame supplies a fixed fp32 Flight solution, complementary irradiance, camera visibility, spot maps and cell masks. The asynchronous solve has its own independent buffers. All frames use 1,920 × 1,080, `n=8 K=4 g=2 reps=1`, stream 11, a sharp bounce limit of 16 and split depth four. No unfound caustic field is passed. Spheres, Rooms and Lamps denote `blog_spheres`, `three_rooms` and `two_lamps`. The last two are supplementary controls.

### Scene census

| Scene | Triangles | Region faces | τ batches | τ rays | Alpha | Metal | Direct sharp | Forwarded | Total sharp | Trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop | 267,038 | 216 | 54 | 1,662,418 | 23,137 | 13,416 | 9,979 | 103 | 10,082 | 7 |
| Spheres | 145,994 | 66 | 10 | 253,476 | 0 | 77,962 | 237,091 | 6,793 | 243,884 | 7 |
| Enclosure | 36,550 | 72 | 2 | 56,648 | 0 | 0 | 0 | 0 | 0 | 7 |
| Rooms | 64 | 72 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| Lamps | 50 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |

Each figure uses the median of the indicated number of samples unless specified. Quantiles use the nearest rank. With seven samples, p10 and p90 describe the observed range. The tables give no confidence interval. Count rows describe one frozen GPU classification. The initial pass fills three queues. Alpha and metal append fallbacks before the application finalizes indirect counts for replay. A second measurement restricts sharp processing to the direct entries. GPU append order can vary across fresh classifications. Pixel identities, counts, and path keys stay fixed during each comparison.

A scene with no sharp pixels gets a 64-pixel center replay solely to exercise the indirect path. It contributes no natural glass statistics. GPU-only times exclude pipeline creation, scene preparation, CPU checking and image downloads. Dedicated timing submissions use query pools, memory dependencies and bottom-of-pipe timestamps. The production executors retain their own timing scopes. Normal clock management stayed enabled.

Each primary run started with 0% device utilization and 6 MiB allocated. The benchmark processes ran sequentially on device 2. The CPU host was shared. A 1 Hz device-specific log showed 1,530–1,950 MHz graphics and 5,001–9,751 MHz memory across primary-run samples with at least 30% GPU utilization, up to 66 °C. Spheres and Enclosure held memory at 9,751 MHz in those samples. Those samples include ramps and cannot certify a constant frequency for individual kernels. A pilot with a host round trip per short traversal showed the memory clock dropping to 405 MHz. The bundle and multi-hit results below use repeated dispatches in each submission to reduce this effect. The cold pilot and interrupted runs are excluded.

**Supplementary runs have a load caveat.** The Rooms run began with 6 MiB allocated. At the transition to Lamps the device still held 825 MiB with 0% sampled utilization. Another allocation appears to have overlapped. Memory ran at 9,501 MHz during much of this interval. Treat these three-trial rows as exploratory, including the Rooms ordering result. No conclusion about capacity depends on these rows alone.

## 1. How much of each warp survives?

`p56_w4_hw_rt.cmake` builds private copies with checked substitutions. Production shaders stay unchanged. `bench_rt_diag.comp` has disjoint counting and clock builds. Diffuse counts immediate output including sky. Metal counts its primary and each valid VNDF trace, up to four at depth one. A replayed metal fallback exits before appending a second time. Sharp counts a primary visit, often a cached visibility hit, and each subsequent iteration of the real depth-first walk, including reflected siblings and glossy tasks. Shadow rays are counted separately. The policy `s4` removes the throughput test. “Gated” is production `tg_p25` with maximum incident RGB throughput strictly above 0.25 for a split.

For a lane with `nᵢ` visits, serial step `j` uses a reconverged ballot of `nᵢ > j`. For physical depth `d`, ballot the currently executing lanes whose depth is `d` at **each** visit. These quantities differ because a pixel can return to a shallow sibling after a deep task. The denominators are respectively 32 times the nonempty warp count and 32 times the number of nonempty warp events at that depth. A mixed-depth instruction can contribute to multiple depth rows. The separately recorded `ballot(true)` counts it once. The total lane visits, dynamic ballots and depth histogram are checked for equal lane sums.

### Divergence including padded lanes

Let V be total visits, S = 32 Σ max(nᵢ) over warps, and I = 32 times the number of nonempty dynamic visit ballots. S − V is the exact number of idle lane slots in the serialized equal-work model. I captures additional splitting at the instrumented program point. Neither quantity times a particular instruction or measures actual wasted hardware cycles. For each occupied warp the shader records max, mean over 32 lanes and max/mean. The last three columns summarize those ratios without weighting by length. S/32 and I/32 are warp visits and dynamic ballot events, respectively.

| Queue | Warps | Max visits | V | S/32 | I/32 | S/V | Mean | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop diffuse | 64,370 | 1 | 2,027,068 | 64,370 | 64,370 | 1.016 | 1.073 | 2.667 | 32.000 |
| Workshop metal | 420 | 5 | 66,157 | 2,100 | 2,100 | 1.016 | 1.023 | 1.176 | 4.571 |
| Workshop s4 primary | 312 | 98 | 275,733 | 16,104 | 25,222 | 1.869 | 1.865 | 3.026 | 5.514 |
| Workshop s4 | 316 | 98 | 280,614 | 16,411 | 25,881 | 1.871 | 1.909 | 3.068 | 16.000 |
| Workshop gated primary | 312 | 64 | 174,701 | 9,824 | 13,661 | 1.799 | 1.800 | 2.858 | 3.380 |
| Workshop gated | 316 | 64 | 176,448 | 9,929 | 13,822 | 1.801 | 1.844 | 3.256 | 16.000 |
| Spheres diffuse | 55,261 | 1 | 1,758,547 | 55,261 | 55,261 | 1.006 | 1.044 | 1.103 | 32.000 |
| Spheres metal | 2,437 | 5 | 371,168 | 12,104 | 12,104 | 1.044 | 1.066 | 2.025 | 3.200 |
| Spheres s4 primary | 7,410 | 40 | 1,225,354 | 44,231 | 44,911 | 1.155 | 1.121 | 3.000 | 11.294 |
| Spheres s4 | 7,622 | 44 | 1,353,227 | 50,743 | 53,182 | 1.200 | 1.139 | 3.122 | 6.234 |
| Spheres gated primary | 7,410 | 22 | 929,090 | 34,672 | 35,841 | 1.194 | 1.149 | 2.732 | 12.444 |
| Spheres gated | 7,622 | 22 | 993,862 | 37,485 | 39,206 | 1.207 | 1.155 | 2.704 | 6.234 |
| Enclosure diffuse | 64,800 | 1 | 2,073,600 | 64,800 | 64,800 | 1.000 | 1.000 | 1.000 | 1.000 |

### Workgroup durations and tail

Each 64-thread workgroup brackets its shader with barriers and writes lane zero’s pair of `clockRealtimeEXT` samples. There are no counting atomics in this variant. Each row gives medians across dispatches of the within-dispatch quantiles, maximum and max/median ratio. Ratios are computed before taking the median. Workgroup times are in thousands of raw device ticks. Comparing the full span in millions of ticks to the same dispatch’s GPU milliseconds is an empirical scale check. Timestamp scopes also cover command overhead. Four dispatches per warmup batch for 1.2 s precede measurement.

The average column integrates two warps per measured workgroup interval, divided by the device-clock span and 82 SMs. It overcounts useful warps waiting at the end barrier and excludes work outside the clock pair. Tail 90 is the share of the span remaining at the 90th percentile of completion times. Tail <1 starts when at most 40 workgroups remain unfinished, hence at most 80 warps across 82 SMs. These are bounds on available work in this dispatch. They cannot measure hardware residency, eligible warps or the activity of other kernels.

| Queue | Groups | p50 k ticks | p90 | p99 | Max | Max/p50 | Span M ticks | GPU ms | Avg warps/SM | Tail 90 % | Tail <1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop diffuse | 32,400 | 43.01 | 52.22 | 67.58 | 113.66 | 2.643 | 2.2508 | 2.2604 | 15.53 | 10.52 | 0.59 |
| Workshop metal | 210 | 357.38 | 433.15 | 498.69 | 570.37 | 1.597 | 0.5704 | 0.5772 | 3.27 | 24.33 | 28.90 |
| Workshop s4 primary | 156 | 2304.00 | 3189.76 | 3856.38 | 4256.77 | 1.845 | 4.2568 | 4.2636 | 2.08 | 25.17 | 32.03 |
| Workshop s4 | 158 | 2345.98 | 3211.26 | 6421.50 | 6436.86 | 2.745 | 6.4369 | 6.4454 | 1.43 | 50.23 | 53.43 |
| Workshop gated primary | 156 | 1296.38 | 1735.68 | 2311.17 | 2396.16 | 1.848 | 2.3962 | 2.4043 | 2.09 | 27.63 | 35.88 |
| Workshop gated | 158 | 1303.55 | 1732.61 | 2311.17 | 2391.04 | 1.835 | 2.3910 | 2.3985 | 2.14 | 27.54 | 35.18 |
| Spheres diffuse | 32,400 | 20.48 | 36.86 | 47.10 | 60.42 | 2.950 | 1.1254 | 1.1347 | 15.29 | 13.40 | 0.36 |
| Spheres metal | 1,219 | 165.89 | 210.94 | 246.78 | 293.89 | 1.772 | 0.4106 | 0.4179 | 12.36 | 12.22 | 8.73 |
| Spheres s4 primary | 3,705 | 119.81 | 265.22 | 521.22 | 1340.42 | 11.188 | 1.5974 | 1.6044 | 7.75 | 51.03 | 38.46 |
| Spheres s4 | 3,811 | 125.95 | 285.70 | 1373.18 | 1661.95 | 13.195 | 2.3839 | 2.3905 | 6.56 | 65.38 | 12.54 |
| Spheres gated primary | 3,705 | 96.26 | 214.02 | 455.68 | 861.18 | 8.905 | 1.0834 | 1.0904 | 9.41 | 40.27 | 21.27 |
| Spheres gated | 3,811 | 108.54 | 243.71 | 583.68 | 857.09 | 7.896 | 1.2708 | 1.2770 | 9.15 | 46.42 | 9.59 |
| Enclosure diffuse | 32,400 | 18.43 | 25.60 | 31.74 | 36.86 | 2.000 | 1.0066 | 1.0160 | 15.40 | 10.82 | 0.40 |

Workshop’s 10,082 sharp pixels are 0.486% of the frame. They amount to 315.06 full-warp equivalents or 3.84 per SM. The actual dispatch rounds up to 158 groups, 316 warps or 3.85 per SM. At depth 16 the gated path has 400 lane visits in 286 warp events, or 4.37% utilization. The serial view still has 4,072 pixels in 315 warps at step 16, or 40.40%. For s4 the respective fractions are 4.20% and 89.93%. Counting queue length alone would miss the divergence between tasks in the same warp.

The 103 forwarded pixels add only 4,881 visits to Workshop s4. Yet the clocked dispatch changes from 4.264 to 6.445 ms and the last tenth of workgroups accounts for half of elapsed time. On the gated path the same inclusion barely changes the span. The observation is specific to the captured queue ordering. It motivates scheduling by likely remaining work as well as material.

Spheres illustrates a different tail. Its s4 workgroup maximum is 13.20× the within-dispatch median and the final tenth consumes 65.38% of the measured span. Yet its integrated population is 6.56 warps/SM. The maximum/median ratio by itself does not indicate whether the GPU had enough parallel work.

## 2. Does mid-bounce compaction pay?

`bench_q2_midbounce.comp` advances one segment per live pixel. A 96-byte std430 `CompactRayState` holds the ray, accumulation, stable pixel queue index, stack pointer, task sequence, coverage draw and outer sample index. Two state buffers alternate as input and output. A separate eight-entry stack of 64-byte ray tasks per starting pixel is accessed on push/pop. Keeping one continuation per pixel preserves the original LIFO order, random keys, 20-task bound and floating-point accumulation. This tests dense software compaction with exact sibling order. A design scheduling all siblings independently would require a separate ordering and reduction protocol.

After each segment the subgroup ballots surviving lanes. One elected lane reserves output space with an atomic add and raises the next dispatch size with an atomic max. Set bits supply exclusive prefix offsets. Each command record is `{ceil(live / 64), 1, 1, live}`. The command buffer initializes the records and issues one indirect dispatch plus a full write→read/write dependency per step. It uses the independent diagnostic maximum, with at least 16 steps, so no per-step CPU wait is needed. Every count and command is checked, including zero at the end. This gives the software approach advance knowledge of the drain length. A fixed 16-dispatch schedule would silently drop work.

### Matched GPU time and parity

Static uses an uninstrumented sharp pass on the same frozen queue. Compact includes record initialization, traversal, state traffic, queue generation and barriers. Spill replays the same counts with dense-prefix survival, a 96-byte read and surviving writes, without shading or the sibling stack. It reads an initialized state even on step zero. Empty records the same dispatch sequence with zero X groups. These controls measure separate experiments. Caches, occupancy, instruction overlap and changed control flow prevent an additive decomposition. A rotating order after a 1.2 s alternating warmup reduces order bias. Ranges are p10–p90. Times are milliseconds.

| Queue | Steps | Static [range] | Compact [range] | Compact/static | Spill | Empty | Reset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop s4 | 98 | 6.4501 [6.4441–6.4702] | 10.0388 [9.9653–10.1268] | 1.556 | 0.5715 | 0.2387 | 0.00518 |
| Workshop gated | 64 | 2.3922 [2.3845–2.3973] | 5.6969 [5.6692–5.7470] | 2.381 | 0.3604 | 0.1613 | 0.00502 |
| Spheres s4 | 44 | 2.3378 [2.2998–2.4135] | 4.1535 [4.1419–4.1697] | 1.777 | 0.7640 | 0.1123 | 0.00493 |
| Spheres gated | 22 | 1.2600 [1.2294–1.2820] | 2.2902 [2.2708–2.3041] | 1.818 | 0.4863 | 0.0604 | 0.00490 |

The timed paths have separate parity runs. Each starts from the reference frame with **all selected pixels poisoned with NaN**. Remaining pixels are copied unchanged. The means cover all 6,220,800 RGB components. Ray and shadow counts below match across both implementations. Gated static also matches the full production readout. The two split policies use different samples and are compared only against their respective baselines.

| Queue | Pixels | Static mean | Compact mean | Max Δ | Unequal | Trace calls | Shadow rays | Invalid | Left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop s4 | 10,082 | 0.1094624733 | 0.1094624733 | 0 | 0 | 270,532 | 504,129 | 0 | 0 |
| Workshop gated | 10,082 | 0.1094623653 | 0.1094623653 | 0 | 0 | 166,366 | 323,918 | 0 | 0 |
| Spheres s4 | 243,884 | 0.0486937952 | 0.0486937952 | 0 | 0 | 1,109,343 | 1,591,966 | 0 | 0 |
| Spheres gated | 243,884 | 0.0486902238 | 0.0486902238 | 0 | 0 | 749,978 | 1,272,003 | 0 | 0 |

An independent raw-word comparison of the dumped static and compact images found zero unequal components and zero NaN/Inf in the four glass runs. Full-frame sRGB views and zoomed bottle and sphere crops were inspected for both policies. Small highlights and grain vary across policies, particularly at the sphere’s upper reflection. In Workshop the largest absolute policy difference was 0.9551 in linear RGB, despite the similar means. This sampling difference existed before compaction.

### An explicit continuation model

For a peak service rate R in full warp visits per millisecond, perfect packing with no queue cost needs at least **V / (32 R)** milliseconds. Its speedup ceiling at that rate is static time divided by this value. The first calibration fixes R to the row’s measured warp-equivalent rate S / (32 T_static), isolating only the loss from incomplete warps. The second gives every row the fastest rate observed among the four, 29,749.2 warp visits/ms. It also assumes away the small launch and tail. This is highly optimistic for glass because a visit can perform very different work, including shadow queries. Neither calibration establishes a physical RT-core peak or a guaranteed hardware speedup.

| Queue | V | S − V | Local R | Packed ms | Packing ceiling × | Fastest R ms | Ceiling × |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop s4 | 280,614 | 244,538 | 2544.3 | 3.44662 | 1.8714 | 0.29477 | 21.882 |
| Workshop gated | 176,448 | 141,280 | 4150.6 | 1.32847 | 1.8007 | 0.18535 | 12.906 |
| Spheres s4 | 1,353,227 | 270,549 | 21705.2 | 1.94830 | 1.1999 | 1.42149 | 1.645 |
| Spheres gated | 993,862 | 205,658 | 29749.2 | 1.04400 | 1.2069 | 1.04400 | 1.207 |

In Workshop, throughput gating alone removes 104,166 visits and 180,211 shadow rays. The gated compact chain still costs 3.305 ms more than static. Empty costs 0.161 ms and the dense spill control costs 0.360 ms. Even subtracting that entire control as a thought experiment leaves a large gap. Repeated short waves, loss of register locality, stack traffic, shading and changed ray ordering remain entangled. This experiment rules out this particular every-segment implementation as a win on the captured frames. A persistent work queue, grouping several segments, or grouping by next operation remains an open software comparison.

The gated Workshop queue falls below 82 dense warps at step 20. At step 40 it has just 49 lanes and still takes 81.86 µs. Steps 16–63 account for 30,097 of 176,448 visits (17.1%) and 3.903 of 5.705 ms (68.4%) when summing the separately timed steps. In Spheres, the gated queue falls below 82 dense warps at step 11. Only 84 visits remain from step 16 onward. A reforming mechanism must also address dispatch granularity and late scheduling.

## 3. How much useful overlap do two queues deliver?

`VkContext` defaults to one combined queue with the clock disabled. The two opt-ins are `request_async_compute` and `request_shader_clock`. The first prefers a compute family without graphics, then queue index one of the combined family if available. `async_context()` borrows the device and owns a second command pool. Its parent outlives it. A missing second queue skips overlap. The clock requires both the extension and `shaderDeviceClock`. When absent or disabled with `--no-clock`, ballot, query and parity work still runs. This card exposed the following families.

| Family | Queues | Flags, hex | Timestamp bits | Assignment |
|---|---:|---:|---:|---|
| 0 | 16 | 0xf | 64 | A, combined graphics/compute/transfer |
| 1 | 2 | 0xc | 64 | Unused |
| 2 | 8 | 0xe | 64 | B, compute/transfer without graphics |
| 3 | 1 | 0x2c | 32 | Unused |
| 4 | 1 | 0x4c | 32 | Unused |
| 5 | 1 | 0x10c | 64 | Unused |

The scene, both acceleration structures, read fields, masks and sampled images transfer once via release, binary semaphore and acquire before timing. A complete Flight readback on B must match the pre-transfer frame. A and B do not access the same live outputs. Both are compute queues on one GPU. A separate family permits concurrent submission and does not imply a separate set of SMs.

- **A** runs `SolverGpu::solve` using the frame’s operators, `make_transport`, kept relation, source and laid-in field. Packed fp16 weights, convergence checked every four rounds, limit 2,000, no vector download. The round count must stay constant. Reported device time sums round batches and publish. Host staging, initialization, convergence checks and submission gaps affect wall time.
- **B transport** runs `TransportBuilderGpu::run_batch` on Region, 256 rays per exposed entry, including fills, per-entry reduction and CSR construction. The quoted rate is rays divided by total build time.
- **B Flight** runs `FlightReaderGpu::read` on Scene with fixed visibility and solved field. The measured scope is `flight_gpu_ms` with RGB download off. This measures an independent frame overlap opportunity. A same-frame data dependency would constrain the schedule.

### Footprints and solo GPU cost

Buffer sizes use the resident operator and link tables reported by the actual uploader. One working vector costs another 16 bytes per unknown. These allocations give no direct measure of DRAM traffic. H denotes a complete transport build. T and F identify the two experiments, pairing solve with transport or Flight. The two solve times are per call in these separately calibrated experiments.

| Scene | Unknowns | Rounds | Assets MiB | Links MiB | Sum MiB | Vector MiB | H rays | Solve ms T / F | H ms | H Gray/s | Flight ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop | 551,713 | 24 | 92.357 | 158.126 | 250.483 | 8.418 | 20,865,024 | 18.028 / 18.019 | 4.121 | 5.063 | 6.749 |
| Spheres | 127,264 | 28 | 7.041 | 11.025 | 18.066 | 1.942 | 8,351,744 | 2.465 / 2.464 | 1.328 | 6.289 | 4.188 |
| Enclosure | 77,438 | 32 | 1.372 | 5.696 | 7.068 | 1.182 | 6,348,800 | 1.601 / 1.605 | 0.939 | 6.763 | 1.732 |
| Rooms | 42,000 | 48 | 0.544 | 2.459 | 3.003 | 0.641 | 3,448,832 | 1.347 / 1.346 | 0.529 | 6.520 | 1.239 |
| Lamps | 32,100 | 24 | 0.269 | 1.802 | 2.070 | 0.490 | 2,867,200 | 0.517 / 0.522 | 0.367 | 7.804 | 1.733 |

### Sequential and concurrent execution

After a 1 s alternating warmup, the median of five four-call wall pilots selects each loop count to target 20 ms, clamped to 1–128. Sequential and concurrent runs use identical counts. Even trials time sequential first, odd trials reverse the order. A host rendezvous releases two threads to submit to distinct Vulkan queues. The joined wall clock ends at the later completion after both executors’ own fences.

The overlap tables below use **batch milliseconds**. Slash pairs are A / B, in that order. Slowdowns divide each concurrent GPU median by its solo GPU median. GPU sum/wall is (solo GPU A + solo GPU B) / concurrent wall. It is sensitive to CPU gaps. The second table divides the sum of solo **wall** medians by concurrent wall for a consistent end-to-end speedup. Medians are taken before division.

| Pair | Calls | Solo GPU | Sum | Concurrent GPU | Slowdowns × | GPU sum/wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop transport | 1 / 5 | 18.028 / 20.604 | 38.632 | 18.251 / 36.442 | 1.012 / 1.769 | 1.047 |
| Workshop flight | 1 / 3 | 18.019 / 20.248 | 38.267 | 19.887 / 34.203 | 1.104 / 1.689 | 1.008 |
| Spheres transport | 4 / 14 | 9.860 / 18.593 | 28.453 | 11.207 / 25.803 | 1.137 / 1.388 | 1.072 |
| Spheres flight | 4 / 4 | 9.855 / 16.752 | 26.608 | 12.993 / 24.140 | 1.318 / 1.441 | 0.949 |
| Enclosure transport | 6 / 20 | 9.609 / 18.774 | 28.383 | 10.898 / 23.531 | 1.134 / 1.253 | 1.162 |
| Enclosure flight | 5 / 8 | 8.027 / 13.853 | 21.880 | 9.293 / 17.533 | 1.158 / 1.266 | 0.865 |
| Rooms transport | 6 / 34 | 8.080 / 17.985 | 26.066 | 10.809 / 20.803 | 1.338 / 1.157 | 1.046 |
| Rooms flight | 6 / 10 | 8.075 / 12.392 | 20.468 | 10.434 / 14.673 | 1.292 / 1.184 | 0.752 |
| Lamps transport | 13 / 48 | 6.727 / 17.636 | 24.363 | 9.562 / 20.390 | 1.421 / 1.156 | 1.035 |
| Lamps flight | 11 / 7 | 5.738 / 12.134 | 17.872 | 7.510 / 13.812 | 1.309 / 1.138 | 0.670 |

A positive overlap check means concurrent GPU interval sums exceeded joined wall in that individual trial. It proves overlap of timed intervals, which can include stalls and preemption. An inconclusive check does not prove serialization. No raw timestamp from one family is subtracted from a timestamp on the other.

| Pair | Solo wall | Sequential wall | Concurrent wall | Wall p10–p90 | Wall speedup × | Positive checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop transport | 27.425 / 20.924 | 48.349 | 36.913 | 36.760–37.050 | 1.310 | 7/7 |
| Workshop flight | 25.126 / 23.736 | 48.863 | 37.952 | 37.643–38.146 | 1.288 | 7/7 |
| Spheres transport | 20.015 / 19.019 | 39.033 | 26.551 | 26.300–26.693 | 1.470 | 7/7 |
| Spheres flight | 20.548 / 20.627 | 41.175 | 28.050 | 27.047–28.546 | 1.468 | 7/7 |
| Enclosure transport | 22.250 / 19.464 | 41.714 | 24.425 | 24.229–24.509 | 1.708 | 7/7 |
| Enclosure flight | 18.715 / 21.139 | 39.854 | 25.299 | 24.620–26.262 | 1.575 | 7/7 |
| Rooms transport | 22.271 / 19.095 | 41.366 | 24.930 | 23.256–25.761 | 1.659 | 3/3 |
| Rooms flight | 20.329 / 20.461 | 40.790 | 27.223 | 26.296–29.391 | 1.498 | 0/3 |
| Lamps transport | 21.111 / 19.034 | 40.145 | 23.547 | 23.411–25.955 | 1.705 | 3/3 |
| Lamps flight | 19.739 / 20.285 | 40.025 | 26.655 | 24.332–39.609 | 1.502 | 0/3 |

Workshop’s two uploaded tables occupy 262.65 decimal MB (250.48 MiB) before vectors. Enclosure’s occupy 7.41 MB. Even Enclosure exceeds nominal L2 if both tables must fit at once. These figures cannot establish the active cache footprint. Scene changes also alter sparsity, convergence, and the RT workload.

For Workshop, five transport builds move from 20.604 to 36.442 ms while solve moves from 18.028 to 18.251 ms. The summed solo GPU time divided by the joined wall is only 1.047×. Three Flight reads move from 20.248 to 34.203 ms, giving only 1.008× by the same measure. End-to-end wall gains include hiding CPU and submission time. A readout with a deadline still incurs the longer GPU interval.

Rooms and Lamps give the sub-capacity **table** controls missing in the main sweep, about 3.00 and 2.07 MiB. Their transport slowdowns are both 1.16×, rising to 1.25× on Enclosure, 1.39× on Spheres and 1.77× on Workshop. The reverse direction does not follow this trend. The tiny solves slow by 1.34–1.42× with transport, while the Workshop solve loses just over 1%. A single symmetric interference parameter would miss this behavior. Working vectors and the competing pipeline can exceed L2 even for the small scenes.

### Memory footprint controls

Replacing A with a synthetic kernel holds B unchanged. A loop runs 16 dispatches of 262,144 threads. Each thread consumes 128 coalesced 32-bit elements through four integer recurrences and emits one checksum. Ring1 and ring64 use the same shader with a runtime address mask. Each dispatch requests 128 MiB of logical reads from a 1 or 64 MiB footprint plus a 1 MiB output. Actual transactions depend on caching, broadcast and compiler choices. ALU keeps the recurrence on indices and the store with input loads specialized away. The first 32 checksums must equal the CPU reconstruction. Durations are calibrated independently. Compare **B slowdown** within a scene since the three controls differ in instruction cost and time spent in overlap.

| B | A | Calls | Solo GPU | Concurrent GPU | Slowdowns × | Wall ms | Wall speedup × |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop transport | alu | 47 / 5 | 7.914 / 20.661 | 9.646 / 23.533 | 1.22 / 1.14 | 23.918 | 1.351 |
| Workshop transport | ring1 | 35 / 5 | 10.468 / 21.071 | 12.785 / 25.414 | 1.22 / 1.21 | 25.791 | 1.357 |
| Workshop transport | ring64 | 7 / 5 | 16.771 / 21.022 | 15.429 / 34.401 | 0.92 / 1.64 | 34.845 | 1.138 |
| Workshop flight | alu | 46 / 3 | 7.682 / 20.396 | 8.662 / 21.811 | 1.13 / 1.07 | 25.253 | 1.375 |
| Workshop flight | ring1 | 37 / 3 | 11.035 / 20.511 | 12.639 / 23.942 | 1.15 / 1.17 | 27.337 | 1.370 |
| Workshop flight | ring64 | 7 / 3 | 16.758 / 20.412 | 16.655 / 35.109 | 0.99 / 1.72 | 38.880 | 1.080 |
| Spheres transport | alu | 45 / 14 | 7.617 / 18.748 | 9.018 / 21.523 | 1.18 / 1.15 | 22.431 | 1.360 |
| Spheres transport | ring1 | 40 / 14 | 12.021 / 19.034 | 14.403 / 24.160 | 1.20 / 1.27 | 24.800 | 1.393 |
| Spheres transport | ring64 | 7 / 14 | 16.773 / 19.091 | 15.522 / 32.372 | 0.93 / 1.70 | 33.401 | 1.130 |
| Spheres flight | alu | 55 / 4 | 9.217 / 16.882 | 10.536 / 18.579 | 1.14 / 1.10 | 22.732 | 1.499 |
| Spheres flight | ring1 | 38 / 4 | 11.358 / 16.908 | 13.288 / 20.222 | 1.17 / 1.20 | 24.227 | 1.458 |
| Spheres flight | ring64 | 7 / 4 | 16.764 / 17.062 | 16.354 / 31.861 | 0.98 / 1.87 | 36.281 | 1.084 |
| Enclosure transport | alu | 53 / 20 | 8.977 / 18.940 | 10.550 / 21.929 | 1.18 / 1.16 | 22.738 | 1.386 |
| Enclosure transport | ring1 | 40 / 20 | 12.178 / 19.535 | 14.331 / 24.196 | 1.18 / 1.24 | 24.933 | 1.432 |
| Enclosure transport | ring64 | 7 / 19 | 16.792 / 18.234 | 15.580 / 31.442 | 0.93 / 1.72 | 32.589 | 1.149 |
| Enclosure flight | alu | 40 / 7 | 6.680 / 12.120 | 7.435 / 13.609 | 1.11 / 1.12 | 20.640 | 1.329 |
| Enclosure flight | ring1 | 42 / 7 | 12.490 / 12.259 | 14.291 / 15.375 | 1.14 / 1.25 | 21.844 | 1.534 |
| Enclosure flight | ring64 | 7 / 8 | 16.785 / 14.016 | 16.532 / 28.086 | 0.98 / 2.00 | 36.726 | 1.071 |
| Rooms transport | alu | 56 / 34 | 9.376 / 18.153 | 11.144 / 21.713 | 1.19 / 1.20 | 22.844 | 1.390 |
| Rooms transport | ring1 | 40 / 34 | 11.903 / 18.255 | 14.414 / 23.719 | 1.21 / 1.30 | 24.898 | 1.367 |
| Rooms transport | ring64 | 7 / 34 | 17.199 / 18.481 | 15.964 / 31.996 | 0.93 / 1.73 | 33.123 | 1.150 |
| Rooms flight | alu | 53 / 10 | 8.860 / 12.512 | 9.780 / 14.579 | 1.10 / 1.17 | 24.327 | 1.337 |
| Rooms flight | ring1 | 38 / 9 | 11.359 / 11.256 | 12.831 / 14.003 | 1.13 / 1.24 | 24.150 | 1.345 |
| Rooms flight | ring64 | 7 / 9 | 17.200 / 11.295 | 16.965 / 24.062 | 0.99 / 2.13 | 34.557 | 1.079 |
| Lamps transport | alu | 50 / 46 | 8.313 / 16.919 | 9.609 / 20.097 | 1.16 / 1.19 | 21.666 | 1.368 |
| Lamps transport | ring1 | 36 / 46 | 10.756 / 17.238 | 13.000 / 21.599 | 1.21 / 1.25 | 23.359 | 1.386 |
| Lamps transport | ring64 | 7 / 47 | 17.129 / 17.483 | 16.100 / 30.759 | 0.94 / 1.76 | 32.274 | 1.161 |
| Lamps flight | alu | 48 / 7 | 8.012 / 12.130 | 8.854 / 14.010 | 1.11 / 1.16 | 21.457 | 1.426 |
| Lamps flight | ring1 | 40 / 8 | 11.926 / 13.923 | 13.604 / 17.039 | 1.14 / 1.22 | 25.290 | 1.473 |
| Lamps flight | ring64 | 7 / 7 | 17.120 / 12.140 | 16.894 / 26.960 | 0.99 / 2.22 | 35.391 | 1.028 |

On Workshop, transport slowdown increases from 1.139× under arithmetic pressure to 1.206× with a 1 MiB ring and 1.636× with a 64 MiB ring. Flight moves from 1.069× to 1.167× to 1.720×. The memory footprint matters even with the scene fixed. The large ring also changes main-memory demand, cache reuse, memory-level parallelism and time spent contending. The timing ratios cannot distinguish L2 evictions from DRAM saturation, nor identify a particular SM port. They are interference factors. Any stronger assignment needs cache counters or a validated cache and scheduling model.

## 4. What does ordered traversal cost?

A registered `TauTracer` copies the real translated piece lists and every positive-length `formula_tau` interval, then declines the call so normal CPU preparation continues. Rooms and Lamps submit no positive-length formula batches, so their multi-hit rows are omitted. Every traversal uses the same uploaded array of local origins, directions and bounds with the original batch translation. Scene uses the original parent-to-clipped-piece chains, including cross-instance ownership. Region repeats the ray set against the convex cell boundaries. Those are already clipped, with one local piece per actual Region BLAS input triangle. Its recovery tree covers all boundary primitives expressed in that batch’s coordinates. This is a geometry control. Only Scene is the production formula problem.

| Mode | Computation | Count field |
|---|---|---|
| A | Opaque closest committed triangle | 0 or 1 |
| B | Non-opaque candidate enumeration, no confirmation, no shortening | All triangle candidates, retaining the first eight |
| C | Production `cell_tau_build.comp` with zero recovery nodes, linked piece lookup, leaf bounds test, precise Möller–Trumbore, deduplication and insertion sort by (t, piece) | Ordered local layers or replay sentinel |
| D | Same shader plus the full padded stackless local tree and closed-edge recovery | Ordered local layers or replay sentinel |

All four use 64-thread groups, a resident 32-byte ray record and 72-byte result stride. The amount of useful output varies. Repetitions are calibrated per batch and mode toward a 3 ms GPU interval, bounded to 1–512. The first batch warms each mode for 500 ms, later batches for 16 ms. Trial time is normalized by repetition count with a dependency between dispatches. Total time sums medians over batches. Rates equal total input rays divided by total time. This measures repeated warm working sets, including small-cell launch costs. It excludes CPU packing, query readback, exceptional CPU replay and later optical evaluation. The reference checks every D ray against `TriangleTree::all_hits` in local coordinates. Count nine requests CPU replay for more than eight layers or exceptional reciprocal inputs. The application computes an unbounded CPU reference for those rays and excludes them from GPU parity claims.

### Same-ray throughput

Gray/s denotes billions of rays per second throughout this report. The first slowdown divides by A on the same TLAS. The next isolates the incremental time ratio versus the preceding mode. Count sums include the sentinel where present.

| TLAS | Mode | Total ms | Gray/s | Time / A | Time / prior | Count sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop scene | A | 0.684 | 2.429663 | 1.000 | 1.000 | 1,215,622 |
| Workshop scene | B | 1.14 | 1.454036 | 1.671 | 1.671 | 2,978,126 |
| Workshop scene | C | 1.54 | 1.079961 | 2.250 | 1.346 | 2,441,384 |
| Workshop scene | D | 25.2 | 0.065864 | 36.889 | 16.397 | 2,541,464 |
| Workshop region | A | 0.527 | 3.157414 | 1.000 | 1.000 | 848,274 |
| Workshop region | B | 0.663 | 2.507280 | 1.259 | 1.259 | 1,126,015 |
| Workshop region | C | 0.816 | 2.037854 | 1.549 | 1.230 | 293,626 |
| Workshop region | D | 4.36 | 0.380857 | 8.290 | 5.351 | 578,020 |
| Spheres scene | A | 0.108 | 2.346721 | 1.000 | 1.000 | 154,823 |
| Spheres scene | B | 0.166 | 1.529231 | 1.535 | 1.535 | 291,031 |
| Spheres scene | C | 0.223 | 1.138025 | 2.062 | 1.344 | 251,087 |
| Spheres scene | D | 2.69 | 0.094284 | 24.890 | 12.070 | 255,494 |
| Spheres region | A | 0.0825 | 3.071972 | 1.000 | 1.000 | 106,992 |
| Spheres region | B | 0.102 | 2.479774 | 1.239 | 1.239 | 127,188 |
| Spheres region | C | 0.132 | 1.913775 | 1.605 | 1.296 | 26,028 |
| Spheres region | D | 0.603 | 0.420449 | 7.306 | 4.552 | 71,298 |
| Enclosure scene | A | 0.0236 | 2.397950 | 1.000 | 1.000 | 32,827 |
| Enclosure scene | B | 0.0364 | 1.558044 | 1.539 | 1.539 | 64,371 |
| Enclosure scene | C | 0.0493 | 1.148683 | 2.088 | 1.356 | 60,045 |
| Enclosure scene | D | 0.648 | 0.087437 | 27.425 | 13.137 | 60,496 |
| Enclosure region | A | 0.0176 | 3.220887 | 1.000 | 1.000 | 14,857 |
| Enclosure region | B | 0.021 | 2.694538 | 1.195 | 1.195 | 15,602 |
| Enclosure region | C | 0.0266 | 2.132251 | 1.511 | 1.264 | 2,206 |
| Enclosure region | D | 0.124 | 0.457100 | 7.046 | 4.665 | 3,965 |

Recovery counts are additional layers on GPU-accepted rays. The percentage uses the full CPU hit count as denominator. Every accepted distance and piece ID matched the CPU in order with zero tolerance.

| TLAS | Rays | CPU hits | Recovered layers | CPU replays | Recovered % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Workshop scene | 1,662,418 | 2,541,464 | 100,080 | 0 | 3.938 |
| Workshop region | 1,662,418 | 578,020 | 284,394 | 0 | 49.201 |
| Spheres scene | 253,476 | 255,494 | 4,407 | 0 | 1.725 |
| Spheres region | 253,476 | 71,298 | 45,270 | 0 | 63.494 |
| Enclosure scene | 56,648 | 60,496 | 451 | 0 | 0.746 |
| Enclosure region | 56,648 | 3,965 | 1,759 | 0 | 44.363 |

Workshop Scene isolates the cost. Candidate enumeration adds 0.459 ms, accurate piece processing adds 0.396 ms, and recovery adds 23.701 ms for 1.66 million rays. The last increment is 93.9% of D. The local tree finds 100,080 layers missed by the native candidates after refinement. C can be much faster while silently changing visibility. An ordered candidate FIFO alone cannot supply a layer missed because of parent clipping, boundary conventions or rounding. The Region case stresses boundary contact even more, so its ordered count can be far below the native world-space candidate count after enforcing strict local endpoints.

### Equal-ray bundle experiment

A second test addresses coherence. It uses the transport face parameterization and ray limits with a fixed set of 1,048,576 rays from 4,096 exposed position-piece and direction-square entries sampled with replacement. Each entry combines a jittered 4 × 4 position lattice with a 4 × 4 projected direction lattice. The first triangle of the first polygon is sampled, so this is a controlled distribution with a geometric bias. The async experiment above uses the full unmodified transport builder.

Hold these rays fixed. Interleave entries in runs of 1, 4, 16, 64 or 256 consecutive rays, plus a fully shuffled permutation. Both permutations and entry selection use deterministic generators with seeds 42 and 11 respectively. The CPU packs the input in final order before timing. Every invocation reads contiguous ray records and writes one closest distance or −1. Distances must match exactly after inverse permutation on each TLAS. Each sample normalizes a train of 32 dispatches with barriers. The first permutation warms for 1 s, others for 300 ms. The scalar reference is one independent query per invocation. The peak is the best measured median in the sweep, with no architectural peak assumed.

| TLAS | Hits | Shuffle | 1 | 4 | 16 | 64 | 256 | 256 / shuffle × | Peak Gray/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop region | 973,824 | 7.9970 | 7.9743 | 8.0721 | 7.9558 | 7.7254 | 7.7157 | 0.965 | 8.0721 |
| Workshop scene | 973,824 | 8.2656 | 8.2325 | 8.4364 | 8.4664 | 8.2661 | 8.2795 | 1.002 | 8.4664 |
| Spheres region | 872,704 | 8.3398 | 8.3469 | 8.3757 | 8.2676 | 8.1087 | 8.1019 | 0.971 | 8.3757 |
| Spheres scene | 872,704 | 8.6949 | 8.4660 | 8.6271 | 8.7629 | 8.8070 | 8.8495 | 1.018 | 8.8495 |
| Enclosure region | 794,368 | 8.7057 | 8.7011 | 8.7621 | 8.6548 | 8.4542 | 8.4446 | 0.970 | 8.7621 |
| Enclosure scene | 794,360 | 8.8972 | 8.8776 | 9.1415 | 9.1538 | 9.0021 | 9.0525 | 1.017 | 9.1538 |
| Rooms region | 759,040 | 8.015 | 7.4478 | 8.0183 | 7.9192 | 8.7752 | 8.7578 | 1.093 | 8.7752 |
| Rooms scene | 759,034 | 9.7148 | 9.7141 | 9.8214 | 9.8213 | 9.6094 | 9.5963 | 0.988 | 9.8214 |
| Lamps region | 516,352 | 10.4170 | 10.4231 | 10.4977 | 10.3574 | 10.0432 | 10.0348 | 0.963 | 10.4977 |
| Lamps scene | 516,346 | 12.0494 | 12.0436 | 12.1717 | 12.2041 | 11.9983 | 11.9862 | 0.995 | 12.2041 |

On the primary scenes, Region at 256 rays per entry is about 3% slower than shuffling. Scene is within 2% of shuffle at 256. The best measured independent-query rate in those scenes is 9.154 Gray/s on Enclosure Scene. These orderings do not expose a large packet speedup. Adjacent input and output traffic, small upper trees, leaf divergence and hardware scheduling can all mask redundant tests. A timing ratio is insufficient to count duplicate node fetches. The high rate of this traversal-only test also cannot be assigned directly to a complete transport build.

On Rooms, Region at 256 measured 9.3% above random order. That supplemental run spans a power-state change and possible background work. The apparent gain is inconclusive.

## Design priorities and falsifiable simulator tests

1. **SpectraSim-RT, intersection semantics.** Model a small ordered buffer keyed by distance and piece ID, including equal-distance duplicates, with a visible overflow path. Sweep 1/2/4/8 entries. Independently vary conservative boundary candidate reporting and support for cell-local piece links. Validate hit sets before timing. A successful design must remove a substantial part of D − C with zero lost closed contacts. Matching B’s rate with only nearest-hit semantics fails that test.
2. **SpectraSim-RT, continuation scheduling.** Replay the measured depth and serial distributions separately. Start with a per-SM queue, then allow exchange within a scheduling cluster. Sweep width 8/16/32, wait timeout, on-chip state capacity and spill bandwidth. Preserve per-pixel keys and reduction order. Measure the last 40 groups and the time integral of unfinished warps. Re-forming masks alone leaves the final serial dependency chain intact.
3. **SpectraSim-GF, concurrent pipelines.** Retain the two submission streams, host gaps and dependency fences. Share SM allocation, L2 banks, miss queues and memory controllers. Calibrate solo times before predicting concurrent slowdowns in both directions. Compare shared replacement, selective streaming bypass and a small capacity reservation for traversal. Require the model to distinguish the two rings from arithmetic pressure. Evaluate Flight latency alongside aggregate frame throughput.
4. **SpectraSim-RT, packet traversal.** Count shared nodes, repeated node tests and bytes per ray at constant permutation-independent hit results. Compare a pinned upper tree with packet traversal and ordinary independent queries. The weak ordering signal makes packet hardware a lower priority until the model shows a benefit that survives split packets, coherence detection and queue costs.

The measurements support isolating these mechanisms. They do not establish unique cache hit rates, per-SM occupancy counters, hardware cycle attribution or a universal limit on software techniques.

## Appendix A. Active lanes and exact depth histograms

For each step or depth 0–16 the first triplet is serial surviving lanes, occupied warps and utilization in percent. W/SM divides that warp count by 82. It measures available work across the grid and can exceed resident capacity. The second triplet is depth visits, nonempty events and depth utilization in percent. Counts are exact, including when expressed as full-warp equivalents × 32. An entirely empty row has utilization marked “–”. Diffuse has only depth and step zero. The raw dump also carries the per-lane serial lengths beyond step 16.

### Workshop · metal

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13,416 | 420 | 99.821 | 5.122 | 13,416 | 420 | 99.821 |
| 1 | 13,375 | 420 | 99.516 | 5.122 | 52,741 | 1,680 | 98.105 |
| 2 | 13,341 | 420 | 99.263 | 5.122 | 0 | 0 | – |
| 3 | 13,306 | 420 | 99.003 | 5.122 | 0 | 0 | – |
| 4 | 12,719 | 420 | 94.635 | 5.122 | 0 | 0 | – |
| 5 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 6 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 7 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 8 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 9 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 10 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 11 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 12 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 13 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 14 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 15 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 16 | 0 | 0 | – | 0.000 | 0 | 0 | – |

### Workshop · s4 primary

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9,979 | 312 | 99.950 | 3.805 | 9,979 | 312 | 99.950 |
| 1 | 9,979 | 312 | 99.950 | 3.805 | 19,948 | 1,266 | 49.240 |
| 2 | 9,979 | 312 | 99.950 | 3.805 | 23,069 | 1,771 | 40.706 |
| 3 | 9,933 | 312 | 99.489 | 3.805 | 41,019 | 2,807 | 45.666 |
| 4 | 9,933 | 312 | 99.489 | 3.805 | 54,927 | 4,286 | 40.048 |
| 5 | 9,911 | 312 | 99.269 | 3.805 | 43,936 | 3,729 | 36.820 |
| 6 | 9,910 | 312 | 99.259 | 3.805 | 33,818 | 3,210 | 32.923 |
| 7 | 9,890 | 312 | 99.058 | 3.805 | 17,374 | 2,759 | 19.679 |
| 8 | 9,267 | 312 | 92.819 | 3.805 | 9,097 | 2,389 | 11.900 |
| 9 | 9,237 | 312 | 92.518 | 3.805 | 7,204 | 2,101 | 10.715 |
| 10 | 9,089 | 312 | 91.036 | 3.805 | 4,970 | 1,665 | 9.328 |
| 11 | 9,075 | 312 | 90.895 | 3.805 | 3,410 | 1,382 | 7.711 |
| 12 | 9,040 | 312 | 90.545 | 3.805 | 2,285 | 1,188 | 6.011 |
| 13 | 9,034 | 312 | 90.485 | 3.805 | 1,807 | 1,000 | 5.647 |
| 14 | 9,020 | 312 | 90.345 | 3.805 | 1,286 | 788 | 5.100 |
| 15 | 9,004 | 312 | 90.184 | 3.805 | 940 | 632 | 4.648 |
| 16 | 8,997 | 312 | 90.114 | 3.805 | 664 | 491 | 4.226 |

### Workshop · gated primary

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9,979 | 312 | 99.950 | 3.805 | 9,979 | 312 | 99.950 |
| 1 | 9,979 | 312 | 99.950 | 3.805 | 19,948 | 1,103 | 56.516 |
| 2 | 9,979 | 312 | 99.950 | 3.805 | 21,551 | 1,424 | 47.294 |
| 3 | 9,933 | 312 | 99.489 | 3.805 | 29,950 | 1,788 | 52.345 |
| 4 | 9,932 | 312 | 99.479 | 3.805 | 30,042 | 2,041 | 45.998 |
| 5 | 9,866 | 312 | 98.818 | 3.805 | 21,103 | 1,783 | 36.986 |
| 6 | 9,850 | 312 | 98.658 | 3.805 | 13,083 | 1,596 | 25.617 |
| 7 | 9,760 | 312 | 97.756 | 3.805 | 11,316 | 1,373 | 25.756 |
| 8 | 9,156 | 312 | 91.707 | 3.805 | 4,954 | 1,164 | 13.300 |
| 9 | 9,136 | 312 | 91.506 | 3.805 | 3,837 | 1,036 | 11.574 |
| 10 | 9,034 | 312 | 90.485 | 3.805 | 2,792 | 880 | 9.915 |
| 11 | 8,679 | 312 | 86.929 | 3.805 | 2,138 | 764 | 8.745 |
| 12 | 8,570 | 312 | 85.837 | 3.805 | 1,285 | 640 | 6.274 |
| 13 | 8,504 | 312 | 85.176 | 3.805 | 1,007 | 536 | 5.871 |
| 14 | 8,176 | 312 | 81.891 | 3.805 | 739 | 438 | 5.273 |
| 15 | 4,475 | 312 | 44.822 | 3.805 | 579 | 370 | 4.890 |
| 16 | 4,026 | 312 | 40.325 | 3.805 | 398 | 284 | 4.379 |

### Workshop · s4

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,082 | 316 | 99.703 | 3.854 | 10,082 | 316 | 99.703 |
| 1 | 10,082 | 316 | 99.703 | 3.854 | 20,355 | 1,320 | 48.189 |
| 2 | 10,082 | 316 | 99.703 | 3.854 | 23,530 | 1,874 | 39.238 |
| 3 | 10,036 | 316 | 99.248 | 3.854 | 41,501 | 2,922 | 44.384 |
| 4 | 10,036 | 316 | 99.248 | 3.854 | 55,844 | 4,455 | 39.172 |
| 5 | 10,014 | 316 | 99.031 | 3.854 | 44,650 | 3,872 | 36.036 |
| 6 | 10,013 | 316 | 99.021 | 3.854 | 34,381 | 3,337 | 32.197 |
| 7 | 9,990 | 316 | 98.794 | 3.854 | 17,759 | 2,878 | 19.283 |
| 8 | 9,367 | 316 | 92.633 | 3.854 | 9,340 | 2,498 | 11.684 |
| 9 | 9,337 | 316 | 92.336 | 3.854 | 7,410 | 2,194 | 10.554 |
| 10 | 9,188 | 316 | 90.862 | 3.854 | 5,120 | 1,741 | 9.190 |
| 11 | 9,174 | 316 | 90.724 | 3.854 | 3,507 | 1,445 | 7.584 |
| 12 | 9,138 | 316 | 90.368 | 3.854 | 2,338 | 1,229 | 5.945 |
| 13 | 9,132 | 316 | 90.309 | 3.854 | 1,846 | 1,029 | 5.606 |
| 14 | 9,117 | 316 | 90.160 | 3.854 | 1,315 | 809 | 5.080 |
| 15 | 9,101 | 316 | 90.002 | 3.854 | 958 | 646 | 4.634 |
| 16 | 9,094 | 316 | 89.933 | 3.854 | 678 | 504 | 4.204 |

### Workshop · gated

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,082 | 316 | 99.703 | 3.854 | 10,082 | 316 | 99.703 |
| 1 | 10,082 | 316 | 99.703 | 3.854 | 20,355 | 1,119 | 56.845 |
| 2 | 10,082 | 316 | 99.703 | 3.854 | 21,792 | 1,439 | 47.325 |
| 3 | 10,036 | 316 | 99.248 | 3.854 | 30,175 | 1,803 | 52.300 |
| 4 | 10,035 | 316 | 99.239 | 3.854 | 30,267 | 2,056 | 46.004 |
| 5 | 9,969 | 316 | 98.586 | 3.854 | 21,302 | 1,798 | 37.024 |
| 6 | 9,949 | 316 | 98.388 | 3.854 | 13,170 | 1,611 | 25.547 |
| 7 | 9,859 | 316 | 97.498 | 3.854 | 11,388 | 1,387 | 25.658 |
| 8 | 9,249 | 316 | 91.466 | 3.854 | 5,022 | 1,178 | 13.322 |
| 9 | 9,210 | 315 | 91.369 | 3.841 | 3,892 | 1,049 | 11.594 |
| 10 | 9,103 | 315 | 90.308 | 3.841 | 2,813 | 889 | 9.888 |
| 11 | 8,747 | 315 | 86.776 | 3.841 | 67.25 × 32 | 773 | 8.700 |
| 12 | 8,635 | 315 | 85.665 | 3.841 | 1,296 | 647 | 6.260 |
| 13 | 8,561 | 315 | 84.931 | 3.841 | 1,015 | 541 | 5.863 |
| 14 | 8,229 | 315 | 81.637 | 3.841 | 744 | 442 | 5.260 |
| 15 | 4,523 | 315 | 44.871 | 3.841 | 583 | 373 | 4.884 |
| 16 | 4,072 | 315 | 40.397 | 3.841 | 400 | 286 | 4.371 |

### Spheres · metal

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 77,962 | 2,437 | 99.972 | 29.720 | 77,962 | 2,437 | 99.972 |
| 1 | 77,961 | 2,437 | 99.971 | 29.720 | 293,206 | 9,667 | 94.783 |
| 2 | 73,018 | 2,436 | 93.670 | 29.707 | 0 | 0 | – |
| 3 | 71,975 | 2,401 | 93.678 | 29.280 | 0 | 0 | – |
| 4 | 70,252 | 2,393 | 91.742 | 29.183 | 0 | 0 | – |
| 5 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 6 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 7 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 8 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 9 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 10 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 11 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 12 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 13 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 14 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 15 | 0 | 0 | – | 0.000 | 0 | 0 | – |
| 16 | 0 | 0 | – | 0.000 | 0 | 0 | – |

### Spheres · s4 primary

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 237,091 | 7,410 | 99.988 | 90.366 | 237,091 | 7,410 | 99.988 |
| 1 | 237,091 | 7,410 | 99.988 | 90.366 | 339,116 | 11,405 | 92.919 |
| 2 | 107,709 | 3,613 | 93.161 | 44.061 | 228,252 | 8,322 | 85.711 |
| 3 | 107,709 | 3,613 | 93.161 | 44.061 | 215,419 | 7,711 | 87.302 |
| 4 | 107,709 | 3,613 | 93.161 | 44.061 | 149,511 | 5,890 | 79.325 |
| 5 | 107,689 | 3,613 | 93.144 | 44.061 | 46,555 | 2,352 | 61.856 |
| 6 | 106,281 | 3,550 | 93.557 | 43.293 | 6,695 | 1,649 | 12.688 |
| 7 | 106,258 | 3,547 | 93.616 | 43.256 | 1,806 | 739 | 7.637 |
| 8 | 45,502 | 2,029 | 70.081 | 24.744 | 490 | 325 | 4.712 |
| 9 | 38,974 | 1,813 | 67.178 | 22.110 | 227 | 183 | 3.876 |
| 10 | 11,024 | 1,514 | 22.754 | 18.463 | 89 | 82 | 3.392 |
| 11 | 3,772 | 810 | 14.552 | 9.878 | 44 | 41 | 3.354 |
| 12 | 2,559 | 447 | 17.890 | 5.451 | 22 | 22 | 3.125 |
| 13 | 2,071 | 288 | 22.472 | 3.512 | 16 | 16 | 3.125 |
| 14 | 1,032 | 201 | 16.045 | 2.451 | 7 | 7 | 3.125 |
| 15 | 591 | 132 | 13.991 | 1.610 | 7 | 7 | 3.125 |
| 16 | 351 | 96 | 11.426 | 1.171 | 7 | 7 | 3.125 |

### Spheres · gated primary

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 237,091 | 7,410 | 99.988 | 90.366 | 237,091 | 7,410 | 99.988 |
| 1 | 237,091 | 7,410 | 99.988 | 90.366 | 339,116 | 11,000 | 96.340 |
| 2 | 107,709 | 3,613 | 93.161 | 44.061 | 225,492 | 8,262 | 85.290 |
| 3 | 107,709 | 3,613 | 93.161 | 44.061 | 110,941 | 4,324 | 80.178 |
| 4 | 106,766 | 3,613 | 92.345 | 44.061 | 13,150 | 3,399 | 12.090 |
| 5 | 105,873 | 3,612 | 91.598 | 44.049 | 2,335 | 1,176 | 6.205 |
| 6 | 16,613 | 3,017 | 17.208 | 36.793 | 501 | 364 | 4.301 |
| 7 | 4,494 | 1,119 | 12.550 | 13.646 | 221 | 167 | 4.135 |
| 8 | 2,385 | 459 | 16.238 | 5.598 | 87 | 74 | 3.674 |
| 9 | 1,689 | 257 | 20.537 | 3.134 | 55 | 49 | 3.508 |
| 10 | 702 | 176 | 12.464 | 2.146 | 33 | 32 | 3.223 |
| 11 | 353 | 122 | 9.042 | 1.488 | 22 | 22 | 3.125 |
| 12 | 220 | 82 | 8.384 | 1.000 | 14 | 14 | 3.125 |
| 13 | 153 | 58 | 8.244 | 0.707 | 11 | 11 | 3.125 |
| 14 | 96 | 38 | 7.895 | 0.463 | 7 | 7 | 3.125 |
| 15 | 67 | 25 | 8.375 | 0.305 | 7 | 7 | 3.125 |
| 16 | 42 | 19 | 6.908 | 0.232 | 7 | 7 | 3.125 |

### Spheres · s4

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 243,884 | 7,622 | 99.992 | 92.951 | 243,884 | 7,622 | 99.992 |
| 1 | 243,884 | 7,622 | 99.992 | 92.951 | 366,246 | 13,293 | 86.099 |
| 2 | 114,502 | 3,825 | 93.547 | 46.646 | 258,601 | 11,366 | 71.100 |
| 3 | 114,502 | 3,825 | 93.547 | 46.646 | 240,273 | 10,670 | 70.370 |
| 4 | 114,502 | 3,825 | 93.547 | 46.646 | 174,098 | 8,784 | 61.937 |
| 5 | 114,480 | 3,825 | 93.529 | 46.646 | 58,844 | 3,779 | 48.660 |
| 6 | 112,369 | 3,762 | 93.342 | 45.878 | 8,203 | 2,380 | 10.771 |
| 7 | 111,976 | 3,759 | 93.090 | 45.841 | 2,049 | 952 | 6.726 |
| 8 | 50,716 | 2,241 | 70.722 | 27.329 | 580 | 411 | 4.410 |
| 9 | 43,589 | 2,022 | 67.367 | 24.659 | 243 | 199 | 3.816 |
| 10 | 15,638 | 1,723 | 28.363 | 21.012 | 97 | 90 | 3.368 |
| 11 | 8,368 | 1,019 | 25.662 | 12.427 | 46 | 43 | 3.343 |
| 12 | 6,288 | 654 | 30.046 | 7.976 | 24 | 24 | 3.125 |
| 13 | 5,571 | 490 | 35.529 | 5.976 | 17 | 17 | 3.125 |
| 14 | 4,393 | 397 | 34.580 | 4.841 | 8 | 8 | 3.125 |
| 15 | 3,887 | 322 | 37.723 | 3.927 | 7 | 7 | 3.125 |
| 16 | 3,633 | 282 | 40.259 | 3.439 | 7 | 7 | 3.125 |

### Spheres · gated

| j | Lanes | Warps | Serial % | W/SM | Depth visits | Events | Depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 243,884 | 7,622 | 99.992 | 92.951 | 243,884 | 7,622 | 99.992 |
| 1 | 243,884 | 7,622 | 99.992 | 92.951 | 366,246 | 11,851 | 96.576 |
| 2 | 114,502 | 3,825 | 93.547 | 46.646 | 243,819 | 9,106 | 83.674 |
| 3 | 114,502 | 3,825 | 93.547 | 46.646 | 122,134 | 5,071 | 75.265 |
| 4 | 113,559 | 3,825 | 92.777 | 46.646 | 14,261 | 3,915 | 11.383 |
| 5 | 112,663 | 3,824 | 92.069 | 46.634 | 2,489 | 1,309 | 5.942 |
| 6 | 22,511 | 3,229 | 21.786 | 39.378 | 545 | 406 | 4.195 |
| 7 | 9,221 | 1,330 | 21.666 | 16.220 | 235 | 181 | 4.057 |
| 8 | 6,326 | 666 | 29.683 | 8.122 | 93 | 80 | 3.633 |
| 9 | 4,674 | 451 | 32.386 | 5.500 | 55 | 49 | 3.508 |
| 10 | 3,334 | 360 | 28.941 | 4.390 | 33 | 32 | 3.223 |
| 11 | 2,284 | 292 | 24.443 | 3.561 | 22 | 22 | 3.125 |
| 12 | 1,698 | 244 | 21.747 | 2.976 | 14 | 14 | 3.125 |
| 13 | 483 | 180 | 8.385 | 2.195 | 11 | 11 | 3.125 |
| 14 | 169 | 96 | 5.501 | 1.171 | 7 | 7 | 3.125 |
| 15 | 84 | 41 | 6.402 | 0.500 | 7 | 7 | 3.125 |
| 16 | 46 | 23 | 6.250 | 0.280 | 7 | 7 | 3.125 |

## Appendix B. Indirect dispatch costs through drain

The live count is the number of ready continuations. A sibling still on the DFS stack is not yet ready. Per-step times are **microseconds** from a separate instrumented submission. They include push constants, indirect dispatch and its following dependency, and exclude reset. Each entry is an independent median. Query overhead and sampling make a sum of step medians differ from whole-chain timing. Empty estimates the cost with zero groups. Spill includes queue allocation, survivor compaction and state traffic. The last record after each listed chain was verified empty.

### Workshop · s4

| Step | Live | Dense warps | Compact µs | Spill µs | Empty µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,082 | 316 | 59.81 | 8.96 | 3.84 |
| 1 | 10,082 | 316 | 104.00 | 8.35 | 3.07 |
| 2 | 10,082 | 316 | 107.90 | 8.16 | 2.59 |
| 3 | 10,036 | 314 | 94.56 | 8.26 | 2.69 |
| 4 | 10,036 | 314 | 101.54 | 8.35 | 2.69 |
| 5 | 10,014 | 313 | 96.06 | 8.38 | 2.69 |
| 6 | 10,013 | 313 | 94.94 | 8.26 | 2.69 |
| 7 | 9,990 | 313 | 106.46 | 8.10 | 2.82 |
| 8 | 9,367 | 293 | 138.66 | 8.32 | 2.69 |
| 9 | 9,337 | 292 | 110.37 | 8.06 | 2.69 |
| 10 | 9,188 | 288 | 108.54 | 8.38 | 2.69 |
| 11 | 9,174 | 287 | 135.90 | 8.03 | 2.59 |
| 12 | 9,138 | 286 | 122.94 | 8.06 | 2.59 |
| 13 | 9,132 | 286 | 107.26 | 8.06 | 2.75 |
| 14 | 9,117 | 285 | 141.63 | 8.16 | 2.75 |
| 15 | 9,101 | 285 | 117.89 | 8.13 | 2.72 |
| 16 | 9,094 | 285 | 134.53 | 8.03 | 2.62 |
| 17 | 9,084 | 284 | 128.93 | 8.35 | 2.62 |
| 18 | 9,047 | 283 | 119.58 | 8.10 | 2.66 |
| 19 | 8,976 | 281 | 129.06 | 8.19 | 2.66 |
| 20 | 8,965 | 281 | 128.06 | 8.29 | 2.66 |
| 21 | 8,818 | 276 | 155.97 | 7.39 | 2.59 |
| 22 | 6,193 | 194 | 131.68 | 6.98 | 2.59 |
| 23 | 5,657 | 177 | 125.79 | 6.59 | 2.66 |
| 24 | 5,308 | 166 | 130.40 | 6.34 | 2.66 |
| 25 | 4,598 | 144 | 124.67 | 6.46 | 2.75 |
| 26 | 3,936 | 123 | 122.85 | 6.43 | 2.72 |
| 27 | 3,607 | 113 | 123.71 | 6.30 | 2.69 |
| 28 | 3,341 | 105 | 118.11 | 6.27 | 2.56 |
| 29 | 3,100 | 97 | 126.11 | 5.73 | 2.82 |
| 30 | 2,682 | 84 | 121.02 | 5.34 | 2.69 |
| 31 | 2,484 | 78 | 128.26 | 5.28 | 2.69 |
| 32 | 2,263 | 71 | 124.06 | 5.47 | 2.66 |
| 33 | 2,106 | 66 | 119.74 | 5.44 | 2.53 |
| 34 | 1,929 | 61 | 113.44 | 5.57 | 2.59 |
| 35 | 1,808 | 57 | 112.86 | 5.44 | 2.56 |
| 36 | 1,722 | 54 | 116.83 | 5.60 | 2.72 |
| 37 | 1,620 | 51 | 118.69 | 5.44 | 2.66 |
| 38 | 1,527 | 48 | 110.14 | 5.28 | 2.66 |
| 39 | 1,446 | 46 | 123.17 | 5.44 | 2.69 |
| 40 | 1,366 | 43 | 111.39 | 5.38 | 2.56 |
| 41 | 1,262 | 40 | 116.67 | 5.47 | 2.69 |
| 42 | 1,180 | 37 | 105.50 | 5.38 | 2.56 |
| 43 | 1,128 | 36 | 111.39 | 5.28 | 2.69 |
| 44 | 1,060 | 34 | 125.54 | 5.38 | 2.69 |
| 45 | 972 | 31 | 119.07 | 5.41 | 2.66 |
| 46 | 921 | 29 | 114.11 | 5.28 | 2.69 |
| 47 | 860 | 27 | 109.66 | 5.41 | 2.53 |
| 48 | 796 | 25 | 118.40 | 5.41 | 2.56 |
| 49 | 740 | 24 | 119.01 | 5.44 | 2.62 |
| 50 | 690 | 22 | 119.30 | 5.54 | 2.69 |
| 51 | 649 | 21 | 116.99 | 5.38 | 2.69 |
| 52 | 606 | 19 | 115.94 | 5.44 | 2.69 |
| 53 | 546 | 18 | 123.84 | 5.38 | 2.69 |
| 54 | 504 | 16 | 121.98 | 5.41 | 2.72 |
| 55 | 462 | 15 | 117.89 | 5.44 | 2.66 |
| 56 | 426 | 14 | 119.46 | 5.41 | 2.56 |
| 57 | 392 | 13 | 102.78 | 5.34 | 2.62 |
| 58 | 354 | 12 | 116.32 | 5.34 | 2.66 |
| 59 | 321 | 11 | 115.07 | 5.28 | 2.56 |
| 60 | 279 | 9 | 118.62 | 5.44 | 2.50 |
| 61 | 237 | 8 | 113.79 | 5.18 | 2.50 |
| 62 | 199 | 7 | 111.33 | 5.44 | 2.53 |
| 63 | 173 | 6 | 109.15 | 5.57 | 2.72 |
| 64 | 155 | 5 | 125.44 | 5.50 | 2.50 |
| 65 | 134 | 5 | 120.93 | 5.41 | 2.50 |
| 66 | 115 | 4 | 98.05 | 5.63 | 2.82 |
| 67 | 103 | 4 | 104.67 | 5.41 | 2.50 |
| 68 | 96 | 3 | 103.04 | 5.54 | 2.66 |
| 69 | 84 | 3 | 91.39 | 5.41 | 2.59 |
| 70 | 72 | 3 | 100.00 | 5.73 | 2.53 |
| 71 | 64 | 2 | 98.05 | 5.25 | 2.62 |
| 72 | 56 | 2 | 86.66 | 5.28 | 2.50 |
| 73 | 49 | 2 | 107.39 | 5.28 | 2.62 |
| 74 | 48 | 2 | 84.80 | 5.31 | 2.62 |
| 75 | 42 | 2 | 105.66 | 4.86 | 2.69 |
| 76 | 40 | 2 | 92.64 | 4.90 | 2.69 |
| 77 | 35 | 2 | 96.32 | 4.90 | 2.62 |
| 78 | 31 | 1 | 96.77 | 4.58 | 2.66 |
| 79 | 27 | 1 | 60.26 | 4.80 | 2.66 |
| 80 | 25 | 1 | 76.13 | 4.61 | 2.53 |
| 81 | 21 | 1 | 68.32 | 4.67 | 2.43 |
| 82 | 18 | 1 | 82.78 | 4.64 | 2.53 |
| 83 | 15 | 1 | 84.58 | 4.54 | 2.69 |
| 84 | 12 | 1 | 70.91 | 4.61 | 2.85 |
| 85 | 10 | 1 | 78.37 | 4.61 | 2.46 |
| 86 | 7 | 1 | 59.26 | 4.51 | 2.66 |
| 87 | 6 | 1 | 71.36 | 4.51 | 2.50 |
| 88 | 4 | 1 | 13.44 | 4.48 | 2.69 |
| 89 | 4 | 1 | 71.23 | 4.32 | 2.53 |
| 90 | 4 | 1 | 69.50 | 4.64 | 2.69 |
| 91 | 2 | 1 | 13.09 | 4.48 | 2.66 |
| 92 | 2 | 1 | 12.10 | 4.51 | 2.69 |
| 93 | 2 | 1 | 12.48 | 4.54 | 2.69 |
| 94 | 2 | 1 | 44.80 | 4.51 | 2.56 |
| 95 | 2 | 1 | 13.38 | 4.45 | 2.59 |
| 96 | 2 | 1 | 44.77 | 4.38 | 2.66 |
| 97 | 2 | 1 | 62.94 | 4.03 | 2.56 |

### Workshop · gated

| Step | Live | Dense warps | Compact µs | Spill µs | Empty µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,082 | 316 | 60.86 | 8.83 | 3.62 |
| 1 | 10,082 | 316 | 104.80 | 8.58 | 2.85 |
| 2 | 10,082 | 316 | 108.61 | 8.77 | 2.69 |
| 3 | 10,036 | 314 | 93.63 | 8.51 | 2.69 |
| 4 | 10,035 | 314 | 112.67 | 8.74 | 2.72 |
| 5 | 9,969 | 312 | 95.33 | 8.80 | 2.56 |
| 6 | 9,949 | 311 | 96.83 | 8.74 | 2.46 |
| 7 | 9,859 | 309 | 105.92 | 8.38 | 2.69 |
| 8 | 9,249 | 290 | 133.63 | 8.74 | 2.69 |
| 9 | 9,210 | 288 | 112.06 | 8.61 | 2.72 |
| 10 | 9,103 | 285 | 114.18 | 8.64 | 2.66 |
| 11 | 8,747 | 274 | 134.62 | 8.35 | 2.50 |
| 12 | 8,635 | 270 | 129.41 | 8.67 | 2.62 |
| 13 | 8,561 | 268 | 135.94 | 8.29 | 2.69 |
| 14 | 8,229 | 258 | 138.78 | 6.02 | 2.53 |
| 15 | 4,523 | 142 | 124.58 | 6.59 | 2.69 |
| 16 | 4,072 | 128 | 127.81 | 6.56 | 2.69 |
| 17 | 3,845 | 121 | 128.16 | 6.66 | 2.56 |
| 18 | 3,161 | 99 | 125.66 | 5.73 | 2.56 |
| 19 | 2,656 | 83 | 120.70 | 5.76 | 2.69 |
| 20 | 2,393 | 75 | 115.52 | 5.89 | 2.69 |
| 21 | 2,218 | 70 | 120.29 | 5.66 | 2.56 |
| 22 | 1,938 | 61 | 128.93 | 5.70 | 2.69 |
| 23 | 1,481 | 47 | 117.60 | 5.76 | 2.66 |
| 24 | 1,300 | 41 | 116.48 | 5.66 | 2.82 |
| 25 | 1,190 | 38 | 123.36 | 5.66 | 2.53 |
| 26 | 1,003 | 32 | 116.38 | 5.86 | 2.69 |
| 27 | 834 | 27 | 117.44 | 5.60 | 2.69 |
| 28 | 723 | 23 | 103.62 | 5.76 | 2.69 |
| 29 | 667 | 21 | 116.00 | 5.63 | 2.53 |
| 30 | 546 | 18 | 125.86 | 5.70 | 2.72 |
| 31 | 415 | 13 | 115.97 | 5.57 | 2.66 |
| 32 | 332 | 11 | 95.65 | 5.66 | 2.69 |
| 33 | 289 | 10 | 128.06 | 5.54 | 2.56 |
| 34 | 227 | 8 | 117.06 | 5.73 | 2.69 |
| 35 | 148 | 5 | 93.44 | 5.44 | 2.69 |
| 36 | 122 | 4 | 79.62 | 5.66 | 2.69 |
| 37 | 111 | 4 | 95.81 | 5.41 | 2.53 |
| 38 | 87 | 3 | 91.68 | 5.50 | 2.69 |
| 39 | 64 | 2 | 95.30 | 5.25 | 2.43 |
| 40 | 49 | 2 | 81.86 | 5.18 | 2.69 |
| 41 | 41 | 2 | 90.75 | 4.80 | 2.46 |
| 42 | 31 | 1 | 101.31 | 4.93 | 2.82 |
| 43 | 24 | 1 | 84.74 | 4.70 | 2.56 |
| 44 | 21 | 1 | 79.65 | 4.54 | 2.59 |
| 45 | 20 | 1 | 84.77 | 4.48 | 2.72 |
| 46 | 16 | 1 | 86.56 | 4.61 | 2.69 |
| 47 | 12 | 1 | 74.14 | 4.54 | 2.66 |
| 48 | 10 | 1 | 57.50 | 4.58 | 2.66 |
| 49 | 9 | 1 | 15.90 | 4.51 | 2.66 |
| 50 | 8 | 1 | 65.06 | 4.58 | 2.69 |
| 51 | 6 | 1 | 55.81 | 4.58 | 2.72 |
| 52 | 5 | 1 | 55.58 | 4.67 | 2.59 |
| 53 | 4 | 1 | 13.89 | 4.48 | 2.56 |
| 54 | 3 | 1 | 53.70 | 4.54 | 2.69 |
| 55 | 2 | 1 | 12.70 | 4.64 | 2.56 |
| 56 | 2 | 1 | 12.32 | 4.48 | 2.53 |
| 57 | 2 | 1 | 11.97 | 4.54 | 2.82 |
| 58 | 2 | 1 | 11.30 | 4.58 | 2.69 |
| 59 | 2 | 1 | 12.93 | 4.38 | 2.72 |
| 60 | 2 | 1 | 11.17 | 4.48 | 2.43 |
| 61 | 2 | 1 | 52.03 | 4.51 | 2.50 |
| 62 | 1 | 1 | 11.97 | 4.48 | 2.62 |
| 63 | 1 | 1 | 49.06 | 4.16 | 2.66 |

### Spheres · s4

| Step | Live | Dense warps | Compact µs | Spill µs | Empty µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 243,884 | 7622 | 164.77 | 114.24 | 3.87 |
| 1 | 243,884 | 7622 | 293.86 | 73.79 | 2.91 |
| 2 | 114,502 | 3579 | 220.13 | 60.51 | 2.62 |
| 3 | 114,502 | 3579 | 171.87 | 61.12 | 2.66 |
| 4 | 114,502 | 3579 | 178.40 | 61.15 | 2.69 |
| 5 | 114,480 | 3578 | 163.68 | 60.83 | 2.62 |
| 6 | 112,369 | 3512 | 203.04 | 60.22 | 2.66 |
| 7 | 111,976 | 3500 | 179.62 | 36.58 | 2.53 |
| 8 | 50,716 | 1585 | 138.14 | 27.65 | 2.66 |
| 9 | 43,589 | 1363 | 138.24 | 12.70 | 2.72 |
| 10 | 15,638 | 489 | 88.86 | 7.90 | 2.66 |
| 11 | 8,368 | 262 | 84.64 | 7.55 | 2.66 |
| 12 | 6,288 | 197 | 79.10 | 7.39 | 2.66 |
| 13 | 5,571 | 175 | 79.36 | 6.85 | 2.66 |
| 14 | 4,393 | 138 | 76.03 | 6.56 | 2.66 |
| 15 | 3,887 | 122 | 77.70 | 6.75 | 2.62 |
| 16 | 3,633 | 114 | 79.81 | 6.56 | 2.59 |
| 17 | 3,530 | 111 | 75.55 | 6.85 | 2.62 |
| 18 | 3,465 | 109 | 72.32 | 6.50 | 2.62 |
| 19 | 3,054 | 96 | 68.93 | 6.75 | 2.66 |
| 20 | 2,923 | 92 | 70.21 | 6.62 | 2.62 |
| 21 | 2,844 | 89 | 73.79 | 6.78 | 2.62 |
| 22 | 2,813 | 88 | 69.12 | 6.56 | 2.66 |
| 23 | 2,802 | 88 | 73.34 | 6.66 | 2.53 |
| 24 | 2,791 | 88 | 77.92 | 6.43 | 2.66 |
| 25 | 2,777 | 87 | 74.56 | 5.89 | 2.66 |
| 26 | 2,182 | 69 | 68.10 | 5.60 | 2.72 |
| 27 | 1,925 | 61 | 67.14 | 5.86 | 2.62 |
| 28 | 1,836 | 58 | 61.95 | 5.70 | 2.66 |
| 29 | 1,785 | 56 | 71.17 | 5.89 | 2.66 |
| 30 | 1,772 | 56 | 65.95 | 5.73 | 2.66 |
| 31 | 1,755 | 55 | 75.07 | 5.79 | 2.66 |
| 32 | 1,753 | 55 | 74.08 | 5.60 | 2.66 |
| 33 | 633 | 20 | 73.92 | 5.82 | 2.69 |
| 34 | 235 | 8 | 72.19 | 5.38 | 2.66 |
| 35 | 97 | 4 | 73.31 | 5.09 | 2.62 |
| 36 | 35 | 2 | 66.69 | 4.77 | 2.66 |
| 37 | 19 | 1 | 66.85 | 4.74 | 2.66 |
| 38 | 7 | 1 | 54.69 | 4.51 | 2.59 |
| 39 | 5 | 1 | 46.66 | 4.51 | 2.53 |
| 40 | 4 | 1 | 55.78 | 4.45 | 2.72 |
| 41 | 1 | 1 | 28.58 | 4.64 | 2.62 |
| 42 | 1 | 1 | 12.70 | 4.48 | 2.62 |
| 43 | 1 | 1 | 40.58 | 4.03 | 2.62 |

### Spheres · gated

| Step | Live | Dense warps | Compact µs | Spill µs | Empty µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 243,884 | 7622 | 167.17 | 112.96 | 3.84 |
| 1 | 243,884 | 7622 | 292.74 | 73.73 | 2.91 |
| 2 | 114,502 | 3579 | 219.87 | 60.19 | 2.62 |
| 3 | 114,502 | 3579 | 1.5264e2 | 61.15 | 2.66 |
| 4 | 113,559 | 3549 | 189.47 | 60.22 | 2.66 |
| 5 | 112,663 | 3521 | 204.93 | 25.34 | 2.66 |
| 6 | 22,511 | 704 | 98.82 | 8.64 | 2.66 |
| 7 | 9,221 | 289 | 87.62 | 7.30 | 2.66 |
| 8 | 6,326 | 198 | 84.38 | 6.37 | 2.53 |
| 9 | 4,674 | 147 | 76.00 | 6.69 | 2.75 |
| 10 | 3,334 | 105 | 74.21 | 5.66 | 2.75 |
| 11 | 2,284 | 72 | 69.92 | 5.79 | 2.66 |
| 12 | 1,698 | 54 | 66.75 | 5.70 | 2.72 |
| 13 | 483 | 16 | 73.79 | 5.82 | 2.62 |
| 14 | 169 | 6 | 67.55 | 5.66 | 2.66 |
| 15 | 84 | 3 | 62.43 | 5.44 | 2.62 |
| 16 | 46 | 2 | 76.22 | 4.74 | 2.66 |
| 17 | 23 | 1 | 71.97 | 4.74 | 2.62 |
| 18 | 9 | 1 | 48.61 | 4.48 | 2.62 |
| 19 | 4 | 1 | 40.83 | 4.64 | 2.66 |
| 20 | 1 | 1 | 31.97 | 4.42 | 2.66 |
| 21 | 1 | 1 | 30.91 | 4.10 | 2.66 |

## Appendix C. Coherence timing spread

Values are median [p10–p90] milliseconds per 1,048,576 queries. Dispatch order was fixed from shuffled through 256, so percent-level deltas can include temperature and boost drift.

| TLAS | Shuffle | 1 | 4 | 16 | 64 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Workshop region | 0.1311 [0.1310–0.1311] | 0.1315 [0.1310–0.1323] | 0.1299 [0.1298–0.1300] | 0.1318 [0.1318–0.1319] | 0.1357 [0.1357–0.1358] | 0.1359 [0.1358–0.1359] |
| Workshop scene | 0.1269 [0.1268–0.1270] | 0.1274 [0.1273–0.1275] | 0.1243 [0.1242–0.1244] | 0.1239 [0.1238–0.1240] | 0.1269 [0.1267–0.1269] | 0.1266 [0.1265–0.1268] |
| Spheres region | 0.1257 [0.1257–0.1258] | 0.1256 [0.1256–0.1257] | 0.1252 [0.1251–0.1253] | 0.1268 [0.1268–0.1271] | 0.1293 [0.1292–0.1293] | 0.1294 [0.1293–0.1295] |
| Spheres scene | 0.1206 [0.1205–0.1207] | 0.1239 [0.1237–0.1242] | 0.1215 [0.1214–0.1219] | 0.1197 [0.1195–0.1199] | 0.1191 [0.1189–0.1192] | 0.1185 [0.1182–0.1185] |
| Enclosure region | 0.1204 [0.1204–0.1206] | 0.1205 [0.1205–0.1205] | 0.1197 [0.1196–0.1197] | 0.1212 [0.1211–0.1212] | 0.1240 [0.1239–0.1241] | 0.1242 [0.1240–0.1242] |
| Enclosure scene | 0.1179 [0.1178–0.1179] | 0.1181 [0.1180–0.1183] | 0.1147 [0.1146–0.1149] | 0.1146 [0.1142–0.1146] | 0.1165 [0.1163–0.1166] | 0.1158 [0.1156–0.1159] |
| Rooms region | 0.1308 [0.1211–0.1385] | 0.1408 [0.1224–0.1417] | 0.1308 [0.1307–0.1308] | 0.1324 [0.1324–0.1330] | 0.1195 [0.1195–0.1195] | 0.1197 [0.1197–0.1198] |
| Rooms scene | 0.1079 [0.1079–0.1080] | 0.1079 [0.1079–0.1081] | 0.1068 [0.1068–0.1068] | 0.1068 [0.1068–0.1068] | 0.1091 [0.1090–0.1092] | 0.1093 [0.1092–0.1093] |
| Lamps region | 0.1007 [0.1007–0.1007] | 0.1006 [0.1006–0.1006] | 0.0999 [0.0999–0.0999] | 0.1012 [0.1012–0.1013] | 0.1044 [0.1044–0.1044] | 0.1045 [0.1045–0.1046] |
| Lamps scene | 0.0870 [0.0869–0.0871] | 0.0871 [0.0870–0.0871] | 0.0861 [0.0861–0.0862] | 0.0859 [0.0859–0.0860] | 0.0874 [0.0874–0.0874] | 0.0875 [0.0875–0.0875] |

## Appendix D. Reproduction and data format

Run from the repository root with the Vulkan SDK and the project compiler on PATH. The SDK used here was 1.4.321, revision 1. All temporary exports go into the ignored build tree. Use a separate process per scene. Keep device 2 idle between runs.

```bash
export PATH="$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_WITH_VULKAN=ON
cmake --build cpp/out/build --target vk_hw_bottleneck_rt -j8
python3 tools/backend_includes.py
mkdir -p cpp/out/w4
exe=cpp/out/build/vk_hw_bottleneck_rt
for scene in workshop blog_spheres enclosure three_rooms two_lamps
do
    trials=7
    if [ "$scene" = three_rooms ] || [ "$scene" = two_lamps ]
    then
        trials=3
    fi
    "$exe" --device 2 --n 8 --K 4 --trials "$trials" \
        --dump "cpp/out/w4/$scene" "$scene" > "cpp/out/w4/$scene.log" 2>&1
done
```

For independent clock telemetry, sample device 2 once per second with `nvidia-smi -i 2 --query-gpu=timestamp,utilization.gpu,pstate,clocks.gr,clocks.mem,memory.used,temperature.gpu --format=csv -l 1`. No clock locking is required.

- `LANE` gives label, index, serial lanes, active warps, fraction, available warps/SM, depth visits, events and depth fraction. `STEP` gives label, step, live count and compact/spill/empty GPU ms. `TIMES` is the independent whole-chain measurement.
- `PAIR` gives test, trial, solo GPU A/B, solo wall A/B, concurrent GPU A/B and joined wall in ms. `ASYNC` reports ratios of medians. `HIT` gives TLAS, mode, total normalized ms, Gray/s, time/A and count sum. `BUNDLE` packet zero denotes the fully shuffled order.
- `--dump PREFIX` writes linear fp32 images as `PREFIX_POLICY_{static,compact}.npy` and per-warp records as `PREFIX_LABEL_warps.npy`. Interpret the latter as raw 32-bit words. For W = twice the workgroup count the first 64W words form W rows. Columns 0–16 are serial ballots, 17–18 sum/max visits, 19–20 fp32 mean and max/mean, 21–22 dynamic ballots and lane visits, 23–39 depth event counts, 40–56 depth visits. The subsequent 32W words are per-lane visit counts in warp order. Padding is included.
- Count conservation, CPU layer order and inverse-permutation distances are checked in the executable. Gates include finite nonnegative readout, matching trace and shadow counts, relative RGB L2 error ≤ 1e−5 and gated static max error ≤ 1e−5 against the original nonempty sharp queue. The observed image checks here were exact.

### Validation run

Run separately from all performance measurements. The environment below exercises the requested unmodified CLI. The optional `--sync-validation` switch also requests this validation feature.

```bash
(
    export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
    export VK_LOADER_DEBUG=layer VK_LAYER_REPORT_FLAGS=info,warn,error
    export NODEVICE_SELECT=1 VK_LAYER_VALIDATE_SYNC=1
    export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
    export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
    "$exe" --device 2 --n 4 --K 2 enclosure > cpp/out/w4/validation.log 2>&1
)
```

The release C++ target built with `-Wall -Wextra -Wpedantic` and the project’s Vulkan aggregate-initializer exception, with zero warnings. The three GLSL 460 sources and all private variants passed `glslc --target-env=vulkan1.3 -O` and `spirv-val --target-env vulkan1.3`. The backend include walk reached zero forbidden headers across 368 files and 8,535 followed includes.

The Enclosure loader log confirmed both instance and device insertion, the exact active synchronization validation feature, and layer unload at normal exit. It showed zero validation errors, zero sync hazards, and zero leaked objects. Enclosure has no natural sharp cohort. Both 64-pixel control runs wrote all outputs, agreed exactly, traced 256 shadow rays and drained. The handoff reproduced Flight exactly. Both real overlaps and all six pressure pairs ran with the layer active. The 3,344 captured validation rays produced 2,519 CPU scene layers and 295 boundary layers without replay.

A second validation run used the same layer settings with `--device 2 --n 4 --K 2 --no-clock --trials 1 blog_spheres`. All six clock records reported the feature as unavailable. Both compaction runs on all 243,884 real sharp entries matched the static trace counts, shadow counts and RGB exactly, with zero invalid outputs or remaining continuations. Flight after handoff also matched. This populated-queue run likewise completed with zero validation errors, sync hazards and leaked objects. Neither validation run supplies performance data.
