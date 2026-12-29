# GPU exploration decisions and remaining limits

A construction time buys a reusable scene. A solve time buys a field. A frame time
buys one view under a stated cache condition. The [architecture](gpu_architecture.md)
shows where the three intervals begin and end. Like [Limits](limits.md), this record
keeps the failures beside the results they qualify.

**Accepted** means retained in the named path. **Opt-in** means the caller must select
the path. **Pruned** means removed from the measured implementation after a trial.
**Rejected** means the evidence did not justify that use. A rejected policy may still
be available as a control. All timings here are from the RTX 3090 reports. Their
devices, host loads, clocks, sampling budgets and validation runs differ.

## 1. Where should cell construction end?

### Keep the CPU's order and accelerate its inner loops — rejected as the main route

The [original hook](p56_w2_opsynth_report.md) sped up `prepare_operators` over CPU
by 1.550×, 1.371× and 1.269× for `enclosure`, `blog_spheres` and `workshop`.
The next experiment moved more projection, folding and balancing work into shaders
while retaining host replay. Its archived report and code can be inspected with
`git show 0ab45399:docs/p9_w1_opsynth_fullgpu_report.md` and
`git show 0ab45399:cpp/src/vulkan/operator_synth_gpu.cpp`. The [full builder
report](p9_w2_operator_full_gpu_report.md) identifies this comparison revision.

| Six threads, median of three, ms | Earlier GPU hook | Extended hook | Earlier / extended |
| --- | ---: | ---: | ---: |
| enclosure | 900.646 | 774.815 | 1.162× |
| blog_spheres | 1,647.587 | 1,706.955 | 0.965× |
| workshop | 12,741.664 | 11,930.859 | 1.068× |

The sparse structure agreed. Numerical parity still allowed rounding differences.
Preserving the order of ambiguous events forced waits, replay and host-side assembly.
For `workshop` the lower bound on selected record payloads was
$130.99+671.34+473.15+109.66+55.35=1{,}440.49$ MiB (about 1.41 GiB).
Those are arrivals, projection readback, deposits, segment input and product output.
Physical PCIe traffic was unmeasured. Transmission excluded 14 whole-cell calls,
partial opacity 2 and coat 8 across pilot and adaptive passes. These 24 calls can
include the same region more than once. Under shared load the small changes in
elapsed time do not establish a stable advantage.

### Batch cells and test the result — accepted, opt-in for the static reader

The hypothesis was that crossings could stay with their recipients through material
response, reciprocal balancing and sparse assembly. [`OperatorFullGpu`](../cpp/src/vulkan/operator_full_gpu.cpp)
does this in one submission for both lattices. The host supplies geometry and
numbering. The device chooses checkpoints per connected component. The comparison
charges allocation, submission and waiting to the builder.

| `workshop`, `n=8 K=4` | CPU | Full GPU | Ratio | What the timer includes |
| --- | ---: | ---: | ---: | --- |
| Six-thread sequential pairs | 15.965 s | 1.264 s | 12.63× | Resident product, CPU first, no exit export |
| Eight-thread frame path | 24.922 s | 1.599 s | 15.58× | Operator including exit export, 99 ms over the 1.5 s goal |
| Eight-thread cold frame | 141.7738 s | 90.7438 s | 1.56× | Load through 1080p RGB read, shared context |

The trials used shared hardware. Cache order and contention differed. Subtracting
the first two rows would give a misleading export cost. In a separate instrumented
run the device passes including upload summed to **335.2449 ms**, of which refined
balance took 279.7546 ms. That build took 1,267.30 ms on the host clock.

| [Physics checks](p9_w2_operator_full_gpu_report.md), CPU construction as reference | Max sent | Matched $u$ error | Matched dB | Independent $u$ error | Independent dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| enclosure | 1.00000107 | 0.006777% | 59.9958 | 0.004676% | 61.6533 |
| blog_spheres | 1.00000203 | 0.018819% | 89.8209 | 0.342319% | 70.609 |
| workshop | 1.00000536 | 0.389360% | 82.478 | 0.400381% | 81.687 |

Matching holds the sources and exit relation fixed. The independent arm reconstructs
both from exported exits. All three scenes passed both comparisons with zero invalid
weights, fields or pixels and zero material fallbacks. The `workshop` counters include
1,228,943 glass, 542,991 coat and 18,948 alpha events. The audit tests column mass,
convergence and linear mean as well as field and continuous sRGB error. Fixed buffer
limits still apply, including 32 local crossings per ray. The builder rejects faults.

### Move empty-space H, sources and exit relation G to the GPU (`--gpu-cold`) — accepted, opt-in

Profiling the remaining 90.7 s cold static frame showed CPU empty-space `H` (`28–30 s`)
and CPU exit relation `G` (`52–53 s`) accounted for 97% of the post-operator cost.
The [end-to-end cold GPU pipeline](p12_w1_cold_e2e_gpu_report.md) bypasses CPU empty
integration, traces exposed `H` on GPU (`TransportBuilderGpu`) and runs direct lamp,
sky and conditioned exit continuation walks on GPU (`ColdSourcesGpu`) with indirect
continuation batches.

| Scene (`n=8 K=4`, 1080p, 8T) | CPU cold | Previous GPU | **Cold GPU (`--gpu-cold`)** | **CPU / Cold GPU** | $u$ rel L2 | sRGB PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 8.670 s | 12.623 s | **1.773 s** | **4.89×** | 0.231% | **51.30 dB** |
| blog_spheres | 16.191 s | 13.764 s | **3.471 s** | **4.66×** | 0.940% | **62.66 dB** |
| workshop | 118.929 s | 93.057 s | **9.185 s** | **12.95×** | 0.700% | **75.49 dB** |

On `workshop`, `sources + links` dropped from **55.71 s → 0.725 s (76.8×)** and `H`
assembly dropped from **28.22 s → 0.89 s (~32×)**. Max column sums held `F`/`F+G ≤ 1.00000536`
and `H = 1.0` with zero SyncVal errors. **Rejected cold shortcuts:** 1024-ray jittered
`H` (`44.69 dB` on `enclosure`, raised to 3136 rays + projected-footprint emitter
subdivision); fixed `8×8/12×12/16×16` centre grids (`1.36%–2.42%` L2); depositing all
diffuse energy at the first patch (`blog_spheres` failed at `4.67%` L2 / `40.07 dB`,
fixed by quarter-spread continuation splitting); and per-bounce host status reads
(`2,515 ms` → indirect 64-bounce batches `413 ms`). Remaining cold time on `workshop`
is led by exact host geometric region cutting (`4.35 s`).

## 2. Which part of the operator is compressible?

### Dense factors and Tensor Core tiles — rejected by the feasibility tests

A smooth image suggests a low-dimensional field. It says little about a matrix that
must route *every possible input*. A permutation has a single nonzero per column
and all its singular values equal to one. Distinct narrow transport paths can behave
like this even when their sum under one lamp looks smooth. This explains the risk
in $F_c\approx U_cV_c^T$. It does not assert that every cell has full rank.

| Hypothesis | Evidence | Decision and reason |
| --- | --- | --- |
| Two dense factors will replace sparse cell rows. | The [earlier four-snapshot test as recorded in the compression report](p10_w3_adaptive_k_u8_delta_report.md) gives **38–95.5%** error at rank 128 and **4.2×** memory. | Reject per-cell SVD here. Retaining many directions in two dense factors costs more than storing the sparse paths. |
| Natural 16 × 16 block sparse rows (BSR) will feed matrix hardware. | The same earlier test records **0.4–0.5%** fill, about **200–250 slots per occupied coordinate** by reciprocal fill. | Reject dense padding of these blocks. Most arithmetic would consume zeros, with only RGB right-hand sides to share the load. |
| A different physical row order might already give dense enough tiles. | The separate [seven-scene sparse audit](arch_bottleneck_solve_report.md) found 1.591–7.808% fill for $F$ and 0.565–1.013% for $H$ in nonempty 16 × 16 tiles. | Reject this layout for dense tiles as well. `workshop` would expand 31× for $F$ and 167× for $H$. These are structural counts, without hardware utilization counters. |

The compression study quotes the earlier test without rerunning it. This per-cell
trial differs from the [CPU storage option](../cpp/src/unified/storage.cpp) that
factors individual groups. The published summary gives no separate
$G$ fill or exact fraction for the interface-to-interface block of $F$. The
[formula decomposition](implementation.md) permits direct passage $E_x$.
Where a retained line takes it over, it must be removed from the local contribution.
The presence of private rows makes a measurement of all $F$ a different question.

### Reduce angular resolution only where justified — accepted as an option

For a $K\times K$ direction grid there are $K^2$ channels and up to $K^4$ dense
input–output direction pairs per spatial pair. In the earlier outgoing-field study
one of 16 directions cost 0.07% error on `enclosure`. Four cost 1.05% on
`blog_spheres` and 1.27% on `reading_room`. `workshop` needed 8–12 directions.
These approximation tests motivated a new solve on a mixed grid.

[`adaptive_k_counts`](../cpp/src/vulkan/adaptive_k_counts.cpp) protects a whole cell
if even one piece has a sensitive response, interior geometry or a tested spotlight
vertex. A beam intersecting only the interior of a face can escape this last test.
The guarded policy uses $K=1,2,4$. It builds $F$ on the chosen grid. For matched
quadrature, [`AdaptiveKProjection`](../cpp/include/bolt/vulkan/adaptive_k_transport.hpp)
splits flux equally among fine children with $P$, sums with $R$ and preserves private
indices. $RP=I$. A column sum of $RHP$ is a convex average of fine column sums.
Project $G$, source and incident samples too. The new $F+G$ still needs its own audit.

### Store the remaining weights and gaps cheaply — accepted as an option

[The packer](../cpp/src/vulkan/adaptive_k_matrix.cpp) sorts each row by global
column, keeps duplicates and forms blocks of at most 16 terms. Each carries a
32-bit base and three FP32 scales. A zero gap is legal. A gap ≥ 65,535 becomes
`0xFFFF` with a full 32-bit gap in escape order. Each channel uses the greatest
linear U8 code whose decoded FP32 product stays at or below the input.
[The shader](../cpp/shaders/vulkan/solve_u8_delta.comp) reconstructs offsets by
prefix sums. A full escape-free block costs 96 bytes, or 6 B/term. A one-term
block costs 24 bytes. The FP16 control takes 12 B/term for column and weights.

The [serial confirmation](p10_w3_adaptive_k_u8_delta_report.md) compares uniform
FP16 (`U16`) against the matched mixed grid with U8 and Delta16 (`M8`).
The link tables use FP32. Savings include $F$ metadata. Bytes per term count
payload only. PSNR uses continuous sRGB at 1080p, relative to uniform FP16.

| Scene | $K=1/2/4$ cells | F terms saved | F saved | F + links saved | M8 B/term | Lifted $u$ error | dB | GPU solve ms, U16 → M8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 10/0/2 | 45.47% | 61.81% | 46.51% | 9.2172 | 0.0105106% | 82.47472 | 11.265 → 7.801 |
| blog_spheres | 6/0/5 | 7.61% | 45.15% | 27.32% | 6.8234 | 0.0483352% | 83.99201 | 2.398 → 2.367 |
| workshop | 2/0/34 | 0.29% | 42.00% | 12.24% | 6.5297 | 0.0552851% | 95.80654 | 41.631 → 21.135 |
| reading_room | 0/14/163 | 0.36% | 37.58% | 18.39% | 6.7929 | 0.0110629% | 75.80989 | 21.252 → 26.639 |

Across all 112 accepted observations and controls the worst field error was
**0.0560908%**, minimum PSNR **75.50105 dB** and maximum checked column
**1.00000679**. Uniform U8 and mixed FP16 also passed separately. All 40
scene/grid/format combinations ran under Khronos synchronization validation with
zero errors, hazards or reported leaks. The numerical table gives **30/40** passes,
including **16/16** uniform and matched combinations. The ten failures came from the exploratory grids. [The checker](../cpp/apps/vulkan/vk_adaptive_k_check.cpp) scores
the required combinations separately. Both arms inherit the same `enclosure`
ownership discrepancy on 192 of 36,550 region triangles. A matched image cannot
validate that shared assumption.

### What failed inside the compression experiment

| Trial | Measurement | Decision and cause |
| --- | --- | --- |
| Truncate the quotient alone | Early `enclosure` U8 had −0.56027% linear mean shift and 55.58021 dB. Corrected serial U8 reached 82.50710 dB. | Reject. FP32 division can give 254.99998 even when 255 decodes exactly. The exact multiply probe failed. Check adjacent codes and the decoded product. The later sweep also changed the exit policy. |
| Estimate private exits independently | The old uniform `blog_spheres` control reached $F+G=1.43305933$. A `reading_room` projected trial reached 1.458498. | Reject. One sampled outgoing share in $G$ differed from the integrated share removed from $F$. In this experiment $F$ carries private exits and $G$ retains entry continuations. This may lose sub-bin detail. |
| Project $H$ alone (`P`) | On `blog_spheres` with the same grid and native $F$, matching source and relation quadrature as well changed FP16 error from 3.7667900% to 0.0004358%. | Reject redrawing the sources. [`kept_relation.cpp`](../cpp/src/backend/lamp/kept_relation.cpp) keys the stream by global entry ID. Coarsening renumbers later entries and also changes sample counts. This test cannot separate the two effects. |
| Redraw on balanced and aggressive grids (`B`, `A`) | `blog_spheres` errors across the redrawn trials were about 2.97–3.78%. `workshop` B8 reached 75.66850 dB yet missed the field gate at 2.5267011%. | Reject both as general policies. Changing classification and samples together can move angular energy the view barely sees. `reading_room` A8 alone saved 68.272% of $F$ at 0.2010065% and 50.73147 dB. |
| Enable packing by default | Initial host M8 packing took 1,889 ms (`workshop`) and 3,801 ms (`reading_room`). | **Resolved on device, kept opt-in** (below). |

### Move U8 + Delta16 packing to device and add 3-tier row-length SpMV — accepted, opt-in

The [device packing follow-up](p12_w3_u8_device_pack_report.md) eliminates host
readback, sorting and re-upload by sorting CSR rows (`solve_u8_pack_sort.comp`),
encoding conservative RGB8 + Delta16 blocks (`solve_u8_pack.comp`) and checking Q16.48
dual-word atomic column passivity directly on GPU (reading back only two 48-byte summaries;
**0 / 83,762,741 packed-word mismatches** vs independent CPU reference). It also replaces
scalar-only short-row decoding with a **3-tier dispatch** (1 lane for 1–4 terms, 8 lanes
for 5–16 terms, paired-block subgroup for >16 terms).

| Uniform `K=4` (GPU 1, steady 1,950–1,965 MHz) | CPU pack | **GPU warm pack** | **Pack speedup** | FP16 → **U8 F SpMV** | F saved | Interleaved wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 66.41 ms | **4.68 ms** | **14.2×** | 0.253 → **0.237 ms** | **-6.41%** | 32/32 |
| blog_spheres | 140.37 ms | **5.82 ms** | **24.1×** | 0.654 → **0.515 ms** | **-21.27%** | 32/32 |
| workshop | 2,014.16 ms | **12.25 ms** | **164.4×** | 5.329 → **4.238 ms** | **-20.48%** | 32/32 |
| reading_room | 4,367.91 ms | **28.11 ms** | **155.4×** | 6.489 → **5.738 ms** | **-11.57%** | 32/32 |

Across both uniform (`U`) and matched guarded (`M`) grids over two runs, the 3-tier
decoder won **512 / 512 interleaved SpMV pairs** against FP16 (`-6.41%` to `-21.54%` F
time, max `u_rel_L2 = 0.0554%`, min 1080p PSNR `75.60 dB`, max column `1.00000679`,
zero SyncVal errors). **Rejected device sub-variants:** multiplying subnormal scales in
float (1-bit flush difference on `workshop` target 487881 → fixed with exact integer
$2^{-149}$ units); treating all cell starts as one monotonic array (failed on empty
trailing slots in `enclosure`); and scalar-only short-row decoding (`reading_room`
stalled at `11.10 ms` until 8-lane sharing cut it to `5.74 ms`). Keep opt-in so production
FP16 defaults remain unchanged.


## 3. What shortened the hybrid frame?

The [interleaved trials](p10_w1_o1a_runtime_native_report.md) compare `fd28d730`
and `8cac3dd2` on identical snapshots. Each case uses a moving camera and actor,
two light changes, two GI rounds and `g=1`. The main series has three runs of
60 measured frames after four warmups. **Wall** spans GPU timestamps from first
solve or room work through TAA and includes submission gaps. **Pass sum** adds
non-overlapping stage categories, including standalone direct illumination (DI)
where enabled. The [demo](../cpp/apps/vulkan/vk_hybrid_realtime.cpp) prints DI
separately and excludes it from its total. The experiment used extra timestamps.

| Ordinary scheduling, 1080p | Wall ms | Saved | Pass sum ms | Saved |
| --- | ---: | ---: | ---: | ---: |
| enclosure, DI | 8.5816 → 7.5587 | 11.92% | 4.5412 → 4.2600 | 6.19% |
| enclosure, no DI | 6.3427 → 5.1963 | 18.07% | 2.8775 → 2.7006 | 6.15% |
| workshop, DI | 14.9491 → 13.6242 | 8.86% | 10.6558 → 10.5282 | 1.20% |
| workshop, no DI | 12.1641 → 10.8865 | 10.50% | 8.5852 → 8.4006 | 2.15% |

Summing the eight case medians, including 128 × 72, saved **10.61% wall and
2.67% pass time**. With CPU affinity the savings were 10.67% and 2.58%.
For 128 × 72 alone, the separate 300-frame series saved **15.31% wall**
($1-18.5531/21.9081$ from the four published medians). Some short small-frame
runs regressed, including a 21.70% wall increase on `enclosure` without DI.
All **12/12** sampled 1080p scene/frame pairs matched byte for byte across all
36 files. Khronos and synchronization validation reported zero errors, hazards or
leaks. Byte equality here measures regression against the previous renderer.

### Changes retained

| Hypothesis | Measured data | Decision and explanation |
| --- | --- | --- |
| Let SVGF read packed actor motion directly. | Removed 39.55 MiB and one bridge dispatch. Filtering fell 1.3751 → 1.2079 ms on `enclosure` and 1.4267 → 1.2660 ms on `workshop` (12.2% and 11.3%). | **Accepted.** Reproject from packed input, then write dense diagnostic motion with the outputs. This avoids an intermediate image and delays a store past history reads. |
| Specialize opaque shadow rays and untextured Lambert materials. | `enclosure` DI fell 1.6603 → 1.5598 ms (6.1%). Initial driver binary in the earlier capture fell 148,224 → 30,336 bytes (79.5%). Final DI kernels used 63–72 registers there. `workshop` DI rose 2.1194 → 2.1362 ms. | **Accepted conditionally.** Early ray termination and less material state help the simple scene. Alpha coverage in `workshop` needs the general path. Keep 16 initial candidates. |
| Combine U8 transport, initialization and publication. | Steady two-round GI including patches fell from 12 to 9 direct dispatches. Solve fell 0.0664 → 0.0552 ms and 0.8361 → 0.8004 ms (16.9% and 4.3%). | **Accepted.** [The last transport pass](../cpp/shaders/vulkan/hybrid_solve_u8.comp) also publishes. Each destination has one writer. Narrow dependencies reduce launch and synchronization cost. |
| Select async compute by work. | With DI, steady barrier calls fell 42 → 36 in the earlier async version and **42 → 34** in the final two-round single-queue comparison. Without DI the final count fell 35 → 29. | **Accepted as a policy.** Require a distinct compute family and at least 50 million sparse visits per frame. Two-round `workshop` has 40,358,066. Three rounds exercised the other family under validation. A speed gain above threshold remains unproven. |

### Changes pruned or left disabled

These are paired measurements from the indicated trials in the same report. The
hardware explanations are consistent with the work and driver statistics. No
cache-hit or stall counters were collected.

| Hypothesis | Measured data | Decision and explanation |
| --- | --- | --- |
| Stage an à-trous halo in shared memory and widen the skip. | Wavelet time rose 0.430 → 0.534 ms on `enclosure` and 0.468 → 0.517 ms on `workshop` (+24.2%, +10.5%). | **Pruned.** Direct L1TEX gathers won over 9,216 shared bytes, halo loads, half conversions and a group barrier. Keep the original skip. |
| Share spatial DI neighbour lists. | Spatial reuse rose 0.466 → 0.540 ms and 0.529 → 0.657 ms (+15.9%, +24.2%). | **Pruned.** The pairs belonged to individual lanes. Cross-lane reuse could not repay storage and reloads. |
| Generate one visible-normal (VNDF) sample at a time in reverse order. | `flight_wf_metal` fell 59.6% in driver binary size, stayed at 128 registers, grew 6,400 → 12,544 shared bytes and slowed 0.526 → 0.618 ms (+17.5%). | **Pruned.** The shorter program freed no registers. Restore the original four-stratum schedule. |
| Halve candidate count in dim stable subgroups. | Adaptive → fixed DI took 1.5668 → 1.5599 ms and 2.1525 → 2.1358 ms. | **Rejected as default.** Reservoir reads and subgroup luminance reduction outweighed saved draws. The API still allows the trial. |
| Unpack motion earlier or unroll temporal loops. | Moving unpacking to the G-buffer raised filtering 1.3077 → 1.3189 ms and 1.4071 → 1.4212 ms. Full unrolling cost 1.4132 and 1.5137 ms. | **Pruned.** Neither removed the dense output. Delaying the write gave the better measured schedule. |
| Always overlap the solve and graphics. | Earlier `enclosure` without DI rose 7.307 → 9.975 ms. In a `workshop` pilot 0.2880 ms of overlap raised solve 0.8026 → 1.0338 ms and room work 0.1798 → 0.2880 ms. | **Rejected.** Little independent work remains on a short solve. Queue transfers and competing work can consume the overlap. Shared load and submission gaps also varied. |

A separate [ray-query contention study](arch_bottleneck_rt_report.md) measured
1.689× slower Flight and 1.769× slower transport in concurrent `workshop` trials.
It supports testing shared memory-system pressure. It cannot identify the precise
stall responsible for the hybrid pilot.

## 4. Can a moving camera pay only for newly requested cells?

[Native Gaze](p10_w2_gaze_native_report.md) and its [parity and device-packing
closure](p12_w2_gaze_final_closure_report.md) start from visibility, keep active
operators in device slots and solve only the demanded subgraph. In the final Wave 3
closure on GPU 2 (`n=8 K=4 g=1`, 1920×1080, 3-run medians against fresh `vk_render_gaze`
controls), **all 4 scenes × 4 views (16/16 P9 GPU images) clear 45 dB sRGB PSNR**, and
`gaze_native_pack.comp` eliminates host coefficient download and repacking (**0 B**
coefficient readback):

| Scene | P9 PSNR V1 / V2 / V3 / V4 (dB) | Cold V1 (Legacy CPU → P9 GPU) | Cold speedup (vs CPU / vs GPU-hook) | Warm V2 (Legacy CPU / GPU-hook → P9 GPU) | **Warm V2 speedup (vs CPU / vs GPU-hook)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| enclosure | **51.96 / 52.06 / 50.95 / 51.94** ✅ | 1.535 → **0.329 s** | **4.66× / 5.16×** | 472.4 / 384.5 → **3.89 ms** | **121.6× / 98.9×** |
| blog_spheres | **54.65 / 55.93 / 51.56 / 54.65** ✅ | 3.107 → **0.469 s** | **6.62× / 7.94×** | 1,256.9 / 1,166.4 → **5.51 ms** | **228.0× / 211.6×** |
| workshop | **48.20 / 48.18 / 46.07 / 48.12** ✅ | 27.412 → **1.309 s** | **20.94× / 13.25×** | 6,723.2 / 3,591.1 → **8.71 ms** | **772.1× / 412.4×** |
| reading_room | **46.84 / 48.67 / 47.17 / 46.83** ✅ | 27.080 → **2.855 s** | **9.49× / 9.26×** | 10,078.2 / 6,468.1 → **8.01 ms** | **1,258.6× / 807.7×** |

Against the updated native CPU operator provider, device-side P9 packing delivered
**8.46×** (`11.07 → 1.31 s`) cold speedup on `workshop` and **5.59×** (`15.95 → 2.85 s`)
on `reading_room`. All warm medians stayed below **9 ms** (worst single warm frame across
36 samples was `14.60 ms`), with `0` SyncVal errors, max column `1.0000054`, and `0` invalid
scalars across 156,697,188 checked values per provider.

**What closed the final 3–5 dB parity gap (accepted vs rejected in closure):**
- **Accepted:** (1) Switching exposed transport from forward scatter to receiver-side
  64-ray keyed gather (`+0.97/+1.26 dB` on `workshop`, `+4.62/+2.61 dB` on `reading_room`);
  (2) associating lamp hits with clipped fragments by inward margin (`+0.76 dB`) and
  distributing 4×4 material draws via four linear tent lobes (`+1.25/+3.83 dB` on
  `reading_room`); (3) inclusive `roughness * K <= 1` on fully metallic uncoated cells;
  (4) GPU **cutout-aware support reachability probing** (excluding unreachable floor/wall
  and exterior-sky supports from Flight charts while preserving alpha cutouts like the
  perforated pegboard — jumping `workshop` **`+12.64/+13.65 dB`** to `48.20/48.18 dB` and
  `reading_room` to `46.84/48.67 dB`!); (5) device-side P9 packing (`gaze_native_pack.comp`,
  removing `1,283 / 2,566 ms` host downloads) + cached staging readback (`-25 / -42 ms`).
- **Rejected during closure:** (1) Blanket masking of all contact faces (`workshop`
  collapsed **`-13.83/-15.45 dB`** to `30.29 dB` by erasing under-furniture light);
  (2) opaque-only reachability without alpha cutouts (sealed the pegboard, dropping
  `workshop` **`-8.68/-10.44 dB`**); (3) treating any nearby hit as open (`reading_room`
  dropped **`-4.32 dB`**); (4) replacing forwarded sky with reverse scene queries
  (`+208.7 ms` for only `+0.12 dB`). Earlier Wave 1–2 accepted/rejected ablations remain
  archived in [the first Gaze report](p10_w2_gaze_native_report.md) and summarized below.

### Accepted in the streaming engine

| Hypothesis | Evidence | Why it was kept |
| --- | --- | --- |
| Compact visibility and grow demand without host visits between waves. | In the earlier `reading_room` V2 archive, legacy GPU region time was 4,902.28 ms. Native BFS including LRU and request copy took 0.1404 ms, about 35,000× smaller. | Classic `VkRenderPass` depth winners seed `Frontier_0` through open addressing and a bitset. Two indirect queues alternate. This compares different region algorithms and timing boundaries. Small openings can be missed. |
| Pin active cells before replacing the least recently used. | With capacity 172, the eviction test saw 172 initial misses, 5 in another room, an empty sky, then 167 hits and 5 misses on return. | [The device cache](../cpp/shaders/vulkan/gaze_native_cache.comp) protects all hits first. Re-entry after eviction gets 64 cold rounds. A live slot can retain a whole provider batch. |
| Batch misses with the full GPU provider. | Cold times improved 2.10–3.73×. `workshop` V1 combined field error changed only 1.16358 → 1.16357 in the provider-only probe. | **Opt-in.** Removes much construction work. The adapter still downloads, renumbers, packs and uploads local rows. Changing provider alone cannot fix the transport estimator. |
| Keep covered support and static source deposits. | Retaining 172 cells instead of shrinking to 164 took `reading_room` V2 projection from 1,959.748 to 0.000 ms. Source probes fell 4.068 → 0.000 ms on `workshop` and 7.111 → 0.000 ms on `reading_room`. | Preserve indirect links. Unchanged graphs skip source work. Refresh projection on graph change or excess field drift. The zeros mean skipped stages, with readout still required. |
| Deposit analytic and internal light at the first broad surface. | `workshop` V1 relative $x$ error fell 1.65229 → 0.17832 with private injection. Internal landing raised `reading_room` V1 from 30.316 to 33.593 dB. | Direct private deposits avoid smearing a beam over face bins and recover emission inside a cell. The private $p$ error initially grew 0.14399 → 0.15206. |
| Reconstruct full pre-material Flight support. | `workshop` V1 rose 31.513 → 35.472 dB for an additional 890.242 ms of projection in a diagnostic run. | A lone surface row omitted reciprocal arrival and chart grouping. The expense makes reuse important. |
| Continue transmitted and reflected lines, then restrict metal to unresolved lobes. | On `blog_spheres` bent source lines gained 1.426 dB on V1, sharp transport gained 8.302 dB and narrow conductors gained 4.160 dB in their respective pairs. | [The line path](../cpp/shaders/vulkan/gaze_native_path.glsl) follows Fresnel branches and attenuation. All interactions must qualify. Fully metallic uncoated lobes require `roughness * K < 1`. |
| Cross shared faces by exact adjacency. | `workshop` rose 35.949/35.582 → 40.001/41.178 dB. `blog_spheres` reached 51.191/51.617 dB. | A zero-distance neighbour can be missed by traversal. Use cut contact polygons and query the region structure only on exposed parts. |
| Increase sampling after correcting contacts. | Four times the outgoing and source budgets gained 1.698/0.562 dB in `workshop` and 3.381/2.819 dB in `reading_room`. | Sampling variance still mattered after fixing missing paths. Retain scene-specific budgets. The room uses 16 batches at a fixed queue size for rare deposits, with only 0.024/0.045 dB measured gain. |

The diagnostic pairs use intermediate versions and different loads. Their deltas
are local to the named stage and cannot be added to predict the final frame.

### Rejected in the streaming engine

| Hypothesis | Evidence | Reason |
| --- | --- | --- |
| Treat all metals as narrow, or include equality. | All-metal `workshop` lost 1.511/1.674 dB. Including equality gained 0.457/0.583 dB there. | Broad lobes need the operator. Equality would also discard it at a resolved bin width. Keep the strict test. |
| Exhaust the error by raising samples per outgoing bin $R$. | At 128, `workshop` and `reading_room` reached 41.870/42.151 and 38.798/40.915 dB. At 512 they reached 42.194/42.396 and 40.860/41.830 dB. | The latter builds used 78,606,772 and 350,271,026 edges. V2 solve alone cost 22.16 and 64.31 ms in dumps. More samples cannot restore omitted demand masks. A residual estimator difference is likely. |
| Iterate four or eight times on covered views. | `workshop` gained at most 0.00043 dB for +2.26/+16.95 ms. `reading_room` gained 0.00000/0.00109 dB for +2.97/+9.10 ms. | Keep two warm rounds. The extra work scarcely changed these images. This says nothing about convergence on misses. |
| Mark every zero arrival open. | `workshop` lost 3.425/2.064 dB and `reading_room` lost 2.758/0.830 dB. | A genuinely dark support is different from one never requested. Native Gaze lacks the legacy per-face demand certificate. |
| Shift a low-discrepancy sequence. | V1/V2 changed −0.030/+0.374 dB and −0.568/+0.365 dB respectively. | Both first views worsened. Keep the original sampler. The room probe used one batch. |
| Raise every lamp budget. | In `workshop` 16 batches cost 7.792 → 111.449 ms (+103.657) for +0.026/+0.046 dB. Earlier fourfold sampling on `blog_spheres` lost 0.001/0.017 dB. | Keep one batch in both. Extra deposits cannot compensate for a missing metal path. |

## What to measure next

1. **Cold static geometry & memory.** With empty-space `H`, operators, sources and `G`
   all on GPU (`workshop` cold frame `9.185 s`, GPU light transport only `3.30 s`),
   the dominant remaining cold cost is CPU geometric region cutting (`4.35 s`) plus
   peak temporary `H` COO scratch (~`4.09 GB` on `workshop`). Investigate streaming
   `H` compaction and deterministic parallel region construction.
2. **Streaming cold chart upload & point highlights.** Native Gaze now clears `45 dB`
   on all 16 P9 GPU views (`46.07–55.93 dB`) with zero host coefficient download, while
   host-side Flight chart construction (`329 ms` on `workshop`, `828 ms` on `reading_room`)
   leads remaining cold projection cost. Also verify reachability refreshes when a
   camera moves between disconnected rooms with an unchanged active-cell set, and
   inspect localized specular highlights on bright tools and book spines.
3. **Entry-ID-independent source keys & pipeline reuse.** Device U8+Delta16 packing
   now runs in `12.3–28.1 ms` warm and beats FP16 in `512/512` steady-clock SpMV pairs;
   reusing pack pipelines/scratch can cut first-call latency (`55–107 ms`), and keying
   continuation RNG by stable physical geometry instead of global entry ID would allow
   `Adaptive-K` to run without fine-grid source precomputation.
