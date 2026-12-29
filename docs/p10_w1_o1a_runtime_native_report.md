# Runtime frame on GPU 1

## Leader review

**Both scenes gained on wall time and summed GPU work.** Against
`fd28d730` on GPU 1, all four 1080p cases improved on both metrics in
each of two independent three-run series. Summing the eight case medians
gave 10.61% less wall time and 2.67% less pass time with ordinary scheduling,
then 10.67% and 2.58% less with GPU-local CPU affinity. Each total counts
each case once, so slower cases contribute more milliseconds.

At 128 × 72 the individual three-run medians were less stable. Two cases
missed one metric in the first series and a different case missed one in
the repeat. Pooling all six runs per side gave lower medians for both
metrics in all eight cases, with the smallest pass gain only 0.45%.
All four 128 × 72 cases gained on both metrics in separate 300-frame
runs. The tables below include the reversals. All 12 sampled 1080p frames
matched exactly. The realtime renderer passed Khronos and synchronization
validation.

## Exploration Decisions: Accepted vs Rejected Optimizations (with Data & Hardware Root Causes)

Four changes remain in the renderer. Three shader experiments were restored
to the exact source at `fd28d730`. Times below are milliseconds at 1920 × 1080
with DI unless marked otherwise. The accepted rows use the first Wave 2
series or the specified controlled trials. The rejected rows use the paired
Wave 1 runs that motivated pruning. Timings establish the cost of the tested
paths. The hardware explanations are interpretations of the work and driver
statistics, without cache hit or stall counters.

| Technique | Decision | Measured cost before → after (ms) | Reason on RTX 3090 |
|---|---|---|---|
| ReSTIR opaque shadows, untextured Lambert and temporal reuse | **Accept** with fixed 16 draws | Enclosure DI 1.6603 → 1.5598, including initial 0.6498 → 0.6000. Workshop DI 2.1194 → 2.1362. | Enclosure can terminate opaque rays early and eliminate general material state. Workshop needs alpha coverage. Delaying the local reservoir load preserves counts, but temporal DI alone rose 0.3055 → 0.3113 on enclosure. |
| Direct actor input and delayed SVGF motion output | **Accept** | Total filtering 1.3751 → 1.2079 on enclosure and 1.4267 → 1.2660 on workshop. Late store alone 0.4229 → 0.4056 and 0.4231 → 0.4073 for temporal. | Removing the bridge saves a dispatch, submission and 39.55 MiB. Use packed motion for reprojection before writing dense diagnostics alongside the other outputs. |
| Batched U8 transport and narrower dependencies | **Accept** | Solve 0.0664 → 0.0552 on enclosure and 0.8361 → 0.8004 on workshop. | The last H application also publishes the iterate. Fewer dispatches and barriers lower the small-workload launch cost. |
| GI queue selection by sparse work | **Accept with threshold** | At 40,358,066 visits, workshop overlap → single queue gave wall 13.9227 → 13.7550 and sum 11.0016 → 10.5428 in the pilot. The Wave 1 enclosure wall without DI rose 7.307 → 9.975 with unconditional async. | The enclosure solve usually finishes before room work starts. On workshop, simultaneous solves and visibility compete for resources. Avoid handoffs below 50 million visits. |
| Packed shared halos and wider wavelet skip (`6e8ec4e1`) | **Reject** | Wavelet 0.430 → 0.534 on enclosure and 0.468 → 0.517 on workshop. | Direct L1TEX gathers beat the 9,216-byte shared footprint, halo loads, half conversions and group barrier. Restore the original 2% skip at every stride. |
| Shared spatial DI neighbor lists (spatial part of `9aef611e`) | **Reject** | Spatial DI 0.466 → 0.540 on enclosure and 0.529 → 0.657 on workshop. | No cross-lane reuse offsets shared stores and reloads of up to five private index/count pairs per lane. Keep per-invocation storage. |
| Reverse VNDF loop (`b49c55ab`) | **Reject** | Workshop metal 0.526 → 0.618. | The smaller executable still used 128 registers. Shared allocation grew from 6,400 to 12,544 bytes. The original four-stratum schedule restores 6,400 bytes. |

### What the isolated tests changed

* **DI candidate budget.** With the other shaders fixed and the single queue
  selected, adaptive → fixed DI took 1.5668 → 1.5599 on enclosure and
  2.1525 → 2.1358 on workshop. Initial sampling alone took 0.6072 → 0.5998
  and 0.9979 → 0.9800. Reading the previous reservoir and reducing subgroup
  luminance cost more than the saved draws in these scenes. Realtime uses the
  default `HybridRestirOptions::adaptive_candidates = false`. The API retains
  the adaptive path for other workloads. This was a subtest of the DI changes.
* **Temporal motion.** Wave 1 enclosure spent 0.401 → 0.501 on temporal while
  the bridge went 0.100 → 0 and G-buffer 0.339 → 0.227. The packed-input flag
  is uniform per dispatch. The extra work consists of reading a packed word,
  unpacking two halves and publishing a dense vec2 for every pixel, including
  bypasses. The early store preceded history gathers. In a three-run trial with
  async requested and DI off, moving unpacking into G-buffer changed total
  filtering 1.3077 → 1.3189 and 1.4071 → 1.4212. Unrolling all temporal loops
  gave 1.4132 and 1.5137. Both trials were discarded. With identical serial
  scheduling and DI on, delaying the store instead reduced filtering
  1.2230 → 1.2104 and 1.2818 → 1.2627. The diagnostic layout is unchanged.
* **Queue threshold.** `--async-min-nnz N` counts visits per frame. For
  `k = --k-rounds`, require `F.nnz + G.nnz + H.nnz >= ceil(N / k)` and a
  distinct compute family. The comparison avoids overflow and excludes the
  64-round setup solve. Zero forces eligibility. A missing or shared family
  always falls back to graphics. At two rounds enclosure has 1,125,612
  visits and workshop 40,358,066. Both use family 0 only. A 14-million
  trial allowed workshop to overlap 0.2880 ms, yet solve and room rose from
  0.8026 and 0.1798 to 1.0338 and 0.2880. In the same single-pair pilot
  without DI, switching from async to serial reduced wall 10.9233 → 10.8700
  and sum 8.7927 → 8.3995 at 1080p. The 50-million default is a conservative
  policy above the workload where overlap lost time. Three rounds on
  workshop (60,537,099) exercised family 2 under validation. A performance
  benefit above the threshold remains unproven.

## Interleaved comparison of fd28d730 and 8cac3dd2

The baseline came from a fresh Git archive and independent build. Each process
used its own executable and shader directory. Both 60-frame series used
GPU 1, a GeForce RTX 3090 with driver 610.43.03, identical snapshots,
`--k-rounds 2 --g 1 --frames 60`, the moving actor and camera, and light
switches at frames 20 and 40. Widths 1920 and 128 mean 1920 × 1080 and
128 × 72. Each case alternated base/native, native/base, base/native.
One series comprises 48 processes and 2,880 measured frames after four warmups
per process. All three repetitions are included.

**Wall** runs from the first GPU timestamp of solve or room work through the end
of TAA, including submission gaps. **Pass sum** adds solve, patch, room, Flight,
actor, bridge, G-buffer, temporal, wavelets, TAA and optional standalone DI
per frame. It excludes nested counters such as metal. DI never feeds Flight.
The application prints the sum without DI. A local probe recorded the
64-bit timestamps with a 1 ns period and counted submitted barriers. Every
per-run sum excluding DI matched the printed value to rounding. Each cell is
the median of three run medians. Totals are formed before taking medians.
Savings use unrounded times and divide the decrease by baseline time.

### First series with ordinary CPU scheduling

| Scene | Width | DI | Wall ms | Saved | Speedup | Pass sum ms | Saved | Speedup |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | 8.5816 → 7.5587 | 11.92% | 1.135× | 4.5412 → 4.2600 | 6.19% | 1.066× |
| enclosure | 1920 | off | 6.3427 → 5.1963 | 18.07% | 1.221× | 2.8775 → 2.7006 | 6.15% | 1.065× |
| enclosure | 128 | on | 4.2186 → 3.4693 | 17.76% | 1.216× | 0.4626 → 0.4373 | 5.47% | 1.058× |
| enclosure | 128 | off | 3.5065 → 4.2676 | -21.70% | 0.822× | 0.3977 → 0.3845 | 3.32% | 1.034× |
| workshop | 1920 | on | 14.9491 → 13.6242 | 8.86% | 1.097× | 10.6558 → 10.5282 | 1.20% | 1.012× |
| workshop | 1920 | off | 12.1641 → 10.8865 | 10.50% | 1.117× | 8.5852 → 8.4006 | 2.15% | 1.022× |
| workshop | 128 | on | 7.5861 → 6.6731 | 12.04% | 1.137× | 3.6503 → 3.6798 | -0.81% | 0.992× |
| workshop | 128 | off | 6.6906 → 5.5695 | 16.76% | 1.201× | 3.5766 → 3.4274 | 4.17% | 1.044× |

The four case medians combined per scene fell 9.53% in wall and 6.00% in
pass sum on enclosure, 11.20% and 1.63% on workshop. Two small-frame results
went the other way. Enclosure without DI saved 0.0132 ms of GPU work but lost
0.7611 ms of elapsed time. Between Flight and actor, for example, the second
pair's median gap was 0.6717 ms on base and 1.0224 ms on native. Workshop
with DI lost 0.0295 ms on pass sum. Flight went 2.3633 → 2.4036 while GI
went 0.8934 → 0.8481. The workshop sum decreased in two of three pairs.
Host scheduling and clock variation limit conclusions from three runs.

As a sensitivity check, subtracting each native run median from its paired
base run median before taking the median gave positive savings for both
metrics in all eight cases. In the two cases above, paired wall savings were
+0.7839, −1.4981 and +1.2022 ms on enclosure and paired pass savings were
+0.1775, −0.1454 and +0.1286 ms on workshop. The table keeps the original
median-of-three convention to make both reversals visible.

### Replication with CPU affinity

To check sensitivity to submission gaps, I repeated the entire matrix
with `taskset -c 1,3,5,7,9,11` for both binaries. These CPUs share the GPU's
NUMA node per `nvidia-smi topo -m`. No clocks or device settings were changed.
The same revisions, shaders, snapshots, frame count, order and aggregation
were used. The test suite and image readbacks were complete before the rerun.

| Scene | Width | DI | Wall ms | Saved | Speedup | Pass sum ms | Saved | Speedup |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | 8.7311 → 7.8261 | 10.36% | 1.116× | 4.5397 → 4.2775 | 5.78% | 1.061× |
| enclosure | 1920 | off | 6.4776 → 5.4134 | 16.43% | 1.197× | 2.8819 → 2.6999 | 6.32% | 1.067× |
| enclosure | 128 | on | 4.5484 → 3.7303 | 17.99% | 1.219× | 0.4620 → 0.4373 | 5.35% | 1.057× |
| enclosure | 128 | off | 3.6983 → 2.7613 | 25.34% | 1.339× | 0.3976 → 0.3827 | 3.76% | 1.039× |
| workshop | 1920 | on | 14.8292 → 14.5710 | 1.74% | 1.018× | 10.6424 → 10.4840 | 1.49% | 1.015× |
| workshop | 1920 | off | 12.5517 → 11.7227 | 6.60% | 1.071× | 8.5666 → 8.3734 | 2.26% | 1.023× |
| workshop | 128 | on | 7.8951 → 6.5606 | 16.90% | 1.203× | 3.7530 → 3.6160 | 3.65% | 1.038× |
| workshop | 128 | off | 6.6532 → 5.8224 | 12.49% | 1.143× | 3.4616 → 3.5372 | -2.18% | 0.979× |

Both per-scene aggregates again fell. Wall and sum reductions were 15.88%
and 5.84% on enclosure, 7.76% and 1.56% on workshop. At 128 × 72 without DI,
workshop's summed work rose by 0.0756 ms. Flight rose 2.2510 → 2.3828 ms,
while GI fell 0.8696 → 0.8501. Restoring metal removed the code regression,
but identical SPIR-V does not guarantee identical timing. In the two 1080p
DI series, for example, workshop metal took 0.5335 → 0.5386 and
0.5330 → 0.5381 ms. Workshop initial DI also remained slower while shade
improved. No per-kernel zero-regression claim follows from the frame gains.

### All six runs per build

This supplementary summary pools both CPU scheduling conditions without
discarding any runs. The paired columns give the median of the six
base-minus-native differences in ms. A negative number denotes a loss.
The small workshop case without DI changes sign depending on aggregation,
so a gain there is uncertain.

| Scene | Width | DI | Wall ms | Saved | Paired ms | Pass sum ms | Saved | Paired ms |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | 8.6540 → 7.6527 | 11.57% | +1.0324 | 4.5404 → 4.2704 | 5.95% | +0.2705 |
| enclosure | 1920 | off | 6.3600 → 5.3483 | 15.91% | +1.0262 | 2.8781 → 2.7005 | 6.17% | +0.1773 |
| enclosure | 128 | on | 4.3322 → 3.6401 | 15.98% | +0.7636 | 0.4622 → 0.4373 | 5.37% | +0.0244 |
| enclosure | 128 | off | 3.6868 → 3.2356 | 12.24% | +0.8489 | 0.3977 → 0.3844 | 3.33% | +0.0134 |
| workshop | 1920 | on | 14.9453 → 13.7231 | 8.18% | +1.2158 | 10.6491 → 10.5061 | 1.34% | +0.1596 |
| workshop | 1920 | off | 12.5203 → 10.8868 | 13.05% | +1.1972 | 8.5790 → 8.3988 | 2.10% | +0.1805 |
| workshop | 128 | on | 7.7406 → 6.5730 | 15.08% | +0.9807 | 3.7016 → 3.6303 | 1.93% | +0.1185 |
| workshop | 128 | off | 6.6719 → 5.7374 | 14.01% | +0.8474 | 3.5191 → 3.5031 | 0.45% | -0.0211 |

### Sensitivity to run length at 128 × 72

The additional test used the same CPU affinity and three-pair order with
`--frames 300` for every 128 × 72 case. This extends the motion path over
more frames and moves the light switches to 100 and 200. It adds 7,200
measured frames and is kept separate from the two 60-frame series.

| Scene | Width | DI | Wall ms | Saved | Speedup | Pass sum ms | Saved | Speedup |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| enclosure | 128 | on | 4.3880 → 3.6225 | 17.44% | 1.211× | 0.4597 → 0.4196 | 8.74% | 1.096× |
| enclosure | 128 | off | 3.4283 → 2.9104 | 15.11% | 1.178× | 0.3927 → 0.3822 | 2.66% | 1.027× |
| workshop | 128 | on | 7.5502 → 6.3601 | 15.76% | 1.187× | 3.5608 → 3.4674 | 2.62% | 1.027× |
| workshop | 128 | off | 6.5416 → 5.6601 | 13.48% | 1.156× | 3.4526 → 3.3927 | 1.74% | 1.018× |

The three-run medians improved on both metrics in all four cases.
Wall savings ranged from 13.48% to 17.44% and pass savings
from 1.74% to 8.74%. Workshop without DI saved 0.0599 ms in pass time.
These results support a net gain at both resolutions, with less confidence
in small differences on individual short runs.

### GPU load

`nvidia-smi -i 1` sampled immediately before and after every process. Each
cell gives the range and median in parentheses. Utilization can reflect the
preceding process. Clocks were unlocked. Additional 100 ms samples include
initialization, readbacks and idle gaps.

| Series | Binary | Before % | After % | Memory MiB | SM MHz | Power W |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | base | 0–57 (7.5) | 0–48 (10.5) | 6–6 (6) | 210–1965 (1747.5) | 36.11–199.95 (143.67) |
| Ordinary | native | 0–56 (10) | 0–74 (12) | 6–6 (6) | 1695–1965 (1762.5) | 110.21–224.31 (144.56) |
| Local | base | 0–53 (10.5) | 0–49 (10.5) | 6–6 (6) | 210–1965 (1695) | 35.99–198.44 (134.785) |
| Local | native | 0–51 (6.5) | 0–53 (12) | 6–6 (6) | 705–1965 (1695) | 106.56–198.44 (133.855) |
| Longer | base | 0–53 (9.5) | 3–43 (11) | 6–6 (6) | 210–1965 (1920) | 36.44–185.32 (142.825) |
| Longer | native | 0–43 (11) | 0–53 (12) | 6–6 (6) | 1695–1965 (1950) | 120.92–185.32 (157.85) |

The 1,244 ordinary samples ranged from 0 to 76% utilization (median 5%).
The 1,579 GPU-local samples ranged from 0 to 72% (median 3%). The 844
longer-run samples ranged from 0 to 58% (median 10%). No other GPU 1
compute process appeared at the run boundaries. The host was shared.
During the GPU-local repeat the one-minute host load average was 36.97
at the start and 57.83 at the end.

### Pass breakdown

Filtering includes bridge, G-buffer, temporal, all three wavelet iterations
and TAA. Metal is part of Flight. For each series the tables show per-pass
medians, followed by all three run medians in chronological order. Values
are milliseconds. The individual medians need not add to the median total.

#### Ordinary CPU scheduling

| Scene | Width | DI | Version | GI | Room | Flight | Actor | Filtering | DI time | Sum | Wall |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.0811 | 0.1045 | 0.8051 | 0.5110 | 1.3751 | 1.6603 | 4.5412 | 8.5816 |
| enclosure | 1920 | on | native | 0.0700 | 0.1044 | 0.8054 | 0.5112 | 1.2079 | 1.5598 | 4.2600 | 7.5587 |
| enclosure | 1920 | off | base | 0.0809 | 0.1048 | 0.8057 | 0.5105 | 1.3752 | — | 2.8775 | 6.3427 |
| enclosure | 1920 | off | native | 0.0700 | 0.1046 | 0.8060 | 0.5111 | 1.2077 | — | 2.7006 | 5.1963 |
| enclosure | 128 | on | base | 0.0811 | 0.0129 | 0.0739 | 0.1958 | 0.0382 | 0.0596 | 0.4626 | 4.2186 |
| enclosure | 128 | on | native | 0.0700 | 0.0130 | 0.0741 | 0.1960 | 0.0325 | 0.0511 | 0.4373 | 3.4693 |
| enclosure | 128 | off | base | 0.0811 | 0.0129 | 0.0687 | 0.1964 | 0.0382 | — | 0.3977 | 3.5065 |
| enclosure | 128 | off | native | 0.0701 | 0.0129 | 0.0726 | 0.1962 | 0.0325 | — | 0.3845 | 4.2676 |
| workshop | 1920 | on | base | 0.8603 | 0.1798 | 5.2508 | 0.8117 | 1.4267 | 2.1194 | 10.6558 | 14.9491 |
| workshop | 1920 | on | native | 0.8252 | 0.1796 | 5.2858 | 0.8122 | 1.2660 | 2.1362 | 10.5282 | 13.6242 |
| workshop | 1920 | off | base | 0.8586 | 0.1801 | 5.2888 | 0.8114 | 1.4143 | — | 8.5852 | 12.1641 |
| workshop | 1920 | off | native | 0.8284 | 0.1797 | 5.3011 | 0.8128 | 1.2657 | — | 8.4006 | 10.8865 |
| workshop | 128 | on | base | 0.8934 | 0.0442 | 2.3633 | 0.2487 | 0.0430 | 0.0903 | 3.6503 | 7.5861 |
| workshop | 128 | on | native | 0.8481 | 0.0430 | 2.4036 | 0.2550 | 0.0372 | 0.0880 | 3.6798 | 6.6731 |
| workshop | 128 | off | base | 0.8665 | 0.0406 | 2.3791 | 0.2377 | 0.0401 | — | 3.5766 | 6.6906 |
| workshop | 128 | off | native | 0.8244 | 0.0395 | 2.2765 | 0.2344 | 0.0349 | — | 3.4274 | 5.5695 |

| Scene | Width | DI | Version | Solve | Patch | Metal | Bridge | G-buffer | SVGF | Wavelet | TAA | Initial | Temporal DI | Spatial DI | Shade |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.0664 | 0.0146 | 0.0010 | 0.0977 | 0.3323 | 0.3932 | 0.4195 | 0.1369 | 0.6498 | 0.3055 | 0.4649 | 0.2341 |
| enclosure | 1920 | on | native | 0.0552 | 0.0147 | 0.0010 | 0.0000 | 0.2504 | 0.4055 | 0.4193 | 0.1344 | 0.6000 | 0.3113 | 0.4157 | 0.2294 |
| enclosure | 1920 | off | base | 0.0662 | 0.0145 | 0.0010 | 0.0978 | 0.3320 | 0.3922 | 0.4193 | 0.1368 | — | — | — | — |
| enclosure | 1920 | off | native | 0.0551 | 0.0151 | 0.0010 | 0.0000 | 0.2507 | 0.4035 | 0.4200 | 0.1352 | — | — | — | — |
| enclosure | 128 | on | base | 0.0664 | 0.0143 | 0.0010 | 0.0037 | 0.0077 | 0.0072 | 0.0133 | 0.0054 | 0.0232 | 0.0082 | 0.0104 | 0.0108 |
| enclosure | 128 | on | native | 0.0552 | 0.0143 | 0.0010 | 0.0000 | 0.0083 | 0.0072 | 0.0133 | 0.0031 | 0.0205 | 0.0078 | 0.0100 | 0.0092 |
| enclosure | 128 | off | base | 0.0664 | 0.0146 | 0.0010 | 0.0037 | 0.0079 | 0.0072 | 0.0139 | 0.0053 | — | — | — | — |
| enclosure | 128 | off | native | 0.0552 | 0.0150 | 0.0010 | 0.0000 | 0.0082 | 0.0072 | 0.0133 | 0.0031 | — | — | — | — |
| workshop | 1920 | on | base | 0.8361 | 0.0246 | 0.5335 | 0.0960 | 0.3444 | 0.4029 | 0.4603 | 0.1355 | 0.9468 | 0.3164 | 0.5315 | 0.3195 |
| workshop | 1920 | on | native | 0.8004 | 0.0256 | 0.5386 | 0.0000 | 0.2672 | 0.4065 | 0.4582 | 0.1331 | 0.9788 | 0.3189 | 0.5345 | 0.3000 |
| workshop | 1920 | off | base | 0.8349 | 0.0246 | 0.5350 | 0.0960 | 0.3443 | 0.3934 | 0.4598 | 0.1356 | — | — | — | — |
| workshop | 1920 | off | native | 0.8043 | 0.0239 | 0.5396 | 0.0000 | 0.2665 | 0.4055 | 0.4617 | 0.1331 | — | — | — | — |
| workshop | 128 | on | base | 0.8672 | 0.0251 | 0.4910 | 0.0036 | 0.0129 | 0.0072 | 0.0132 | 0.0053 | 0.0398 | 0.0113 | 0.0143 | 0.0195 |
| workshop | 128 | on | native | 0.8241 | 0.0246 | 0.4946 | 0.0000 | 0.0132 | 0.0072 | 0.0133 | 0.0031 | 0.0397 | 0.0118 | 0.0143 | 0.0182 |
| workshop | 128 | off | base | 0.8427 | 0.0246 | 0.4874 | 0.0036 | 0.0122 | 0.0072 | 0.0131 | 0.0052 | — | — | — | — |
| workshop | 128 | off | native | 0.8008 | 0.0236 | 0.4649 | 0.0000 | 0.0126 | 0.0072 | 0.0123 | 0.0031 | — | — | — | — |

| Scene | Width | DI | Base wall | Native wall | Base pass sum | Native pass sum |
|---|---:|:---:|---|---|---|---|
| enclosure | 1920 | on | 8.5816, 8.5753, 8.5878 | 7.5212, 7.5587, 7.6336 | 4.5375, 4.5416, 4.5412 | 4.2600, 4.2636, 4.2593 |
| enclosure | 1920 | off | 6.0770, 6.3773, 6.3427 | 5.3957, 5.1907, 5.1963 | 2.8701, 2.8775, 2.8787 | 2.7006, 2.7013, 2.7003 |
| enclosure | 128 | on | 4.1957, 4.2665, 4.2186 | 3.6601, 3.0834, 3.4693 | 0.4107, 0.4632, 0.4626 | 0.4373, 0.3901, 0.4385 |
| enclosure | 128 | off | 3.5065, 3.4263, 5.4697 | 2.7227, 4.9244, 4.2676 | 0.3984, 0.3977, 0.3967 | 0.3843, 0.3851, 0.3845 |
| workshop | 1920 | on | 14.9491, 14.9416, 15.2614 | 13.4710, 13.6242, 13.7313 | 10.6223, 10.6558, 10.7113 | 10.4402, 10.5282, 10.5505 |
| workshop | 1920 | off | 12.1641, 13.0233, 12.0038 | 10.8865, 10.7199, 10.8871 | 8.5852, 9.3166, 8.5728 | 8.4996, 8.3971, 8.4006 |
| workshop | 128 | on | 7.5861, 7.2115, 8.6864 | 6.2537, 6.6731, 8.4710 | 3.6503, 3.5344, 3.8991 | 3.4727, 3.6798, 3.7704 |
| workshop | 128 | off | 6.5466, 6.6906, 7.4336 | 5.6827, 5.5695, 5.4846 | 3.4289, 3.5766, 3.8442 | 3.4893, 3.4156, 3.4274 |

#### GPU-local CPU affinity

| Scene | Width | DI | Version | GI | Room | Flight | Actor | Filtering | DI time | Sum | Wall |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.0816 | 0.1048 | 0.8058 | 0.5119 | 1.3745 | 1.6614 | 4.5397 | 8.7311 |
| enclosure | 1920 | on | native | 0.0699 | 0.1047 | 0.8053 | 0.5106 | 1.2100 | 1.5775 | 4.2775 | 7.8261 |
| enclosure | 1920 | off | base | 0.0815 | 0.1048 | 0.8057 | 0.5116 | 1.3736 | — | 2.8819 | 6.4776 |
| enclosure | 1920 | off | native | 0.0701 | 0.1047 | 0.8054 | 0.5113 | 1.2093 | — | 2.6999 | 5.4134 |
| enclosure | 128 | on | base | 0.0815 | 0.0129 | 0.0730 | 0.1960 | 0.0379 | 0.0598 | 0.4620 | 4.5484 |
| enclosure | 128 | on | native | 0.0701 | 0.0129 | 0.0739 | 0.1960 | 0.0325 | 0.0510 | 0.4373 | 3.7303 |
| enclosure | 128 | off | base | 0.0813 | 0.0129 | 0.0686 | 0.1967 | 0.0378 | — | 0.3976 | 3.6983 |
| enclosure | 128 | off | native | 0.0700 | 0.0129 | 0.0704 | 0.1962 | 0.0324 | — | 0.3827 | 2.7613 |
| workshop | 1920 | on | base | 0.8711 | 0.1798 | 5.2166 | 0.8143 | 1.4270 | 2.1171 | 10.6424 | 14.8292 |
| workshop | 1920 | on | native | 0.8265 | 0.1793 | 5.2845 | 0.8156 | 1.2629 | 2.1357 | 10.4840 | 14.5710 |
| workshop | 1920 | off | base | 0.8702 | 0.1798 | 5.2643 | 0.8135 | 1.4141 | — | 8.5666 | 12.5517 |
| workshop | 1920 | off | native | 0.8241 | 0.1795 | 5.2607 | 0.8115 | 1.2590 | — | 8.3734 | 11.7227 |
| workshop | 128 | on | base | 0.8967 | 0.0446 | 2.4397 | 0.2643 | 0.0439 | 0.0947 | 3.7530 | 7.8951 |
| workshop | 128 | on | native | 0.8604 | 0.0439 | 2.3775 | 0.2587 | 0.0378 | 0.0881 | 3.6160 | 6.5606 |
| workshop | 128 | off | base | 0.8696 | 0.0392 | 2.2510 | 0.2332 | 0.0395 | — | 3.4616 | 6.6532 |
| workshop | 128 | off | native | 0.8501 | 0.0420 | 2.3828 | 0.2523 | 0.0368 | — | 3.5372 | 5.8224 |

| Scene | Width | DI | Version | Solve | Patch | Metal | Bridge | G-buffer | SVGF | Wavelet | TAA | Initial | Temporal DI | Spatial DI | Shade |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 1920 | on | base | 0.0668 | 0.0143 | 0.0010 | 0.0977 | 0.3322 | 0.3919 | 0.4188 | 0.1368 | 0.6501 | 0.3062 | 0.4649 | 0.2345 |
| enclosure | 1920 | on | native | 0.0552 | 0.0143 | 0.0010 | 0.0000 | 0.2528 | 0.4045 | 0.4204 | 0.1347 | 0.6004 | 0.3113 | 0.4332 | 0.2294 |
| enclosure | 1920 | off | base | 0.0668 | 0.0143 | 0.0010 | 0.0978 | 0.3324 | 0.3914 | 0.4196 | 0.1368 | — | — | — | — |
| enclosure | 1920 | off | native | 0.0552 | 0.0154 | 0.0010 | 0.0000 | 0.2529 | 0.4035 | 0.4189 | 0.1351 | — | — | — | — |
| enclosure | 128 | on | base | 0.0667 | 0.0143 | 0.0010 | 0.0036 | 0.0077 | 0.0072 | 0.0133 | 0.0053 | 0.0236 | 0.0082 | 0.0104 | 0.0113 |
| enclosure | 128 | on | native | 0.0553 | 0.0149 | 0.0010 | 0.0000 | 0.0081 | 0.0072 | 0.0137 | 0.0031 | 0.0205 | 0.0074 | 0.0102 | 0.0092 |
| enclosure | 128 | off | base | 0.0667 | 0.0143 | 0.0010 | 0.0036 | 0.0077 | 0.0072 | 0.0137 | 0.0052 | — | — | — | — |
| enclosure | 128 | off | native | 0.0553 | 0.0148 | 0.0010 | 0.0000 | 0.0080 | 0.0072 | 0.0137 | 0.0031 | — | — | — | — |
| workshop | 1920 | on | base | 0.8468 | 0.0246 | 0.5330 | 0.0960 | 0.3441 | 0.4014 | 0.4597 | 0.1353 | 0.9466 | 0.3164 | 0.5304 | 0.3195 |
| workshop | 1920 | on | native | 0.8018 | 0.0256 | 0.5381 | 0.0000 | 0.2650 | 0.4064 | 0.4598 | 0.1331 | 0.9790 | 0.3186 | 0.5345 | 0.3002 |
| workshop | 1920 | off | base | 0.8459 | 0.0246 | 0.5407 | 0.0960 | 0.3439 | 0.3873 | 0.4608 | 0.1354 | — | — | — | — |
| workshop | 1920 | off | native | 0.8004 | 0.0246 | 0.5340 | 0.0000 | 0.2652 | 0.4053 | 0.4547 | 0.1336 | — | — | — | — |
| workshop | 128 | on | base | 0.8707 | 0.0256 | 0.5135 | 0.0040 | 0.0132 | 0.0072 | 0.0139 | 0.0052 | 0.0409 | 0.0120 | 0.0154 | 0.0205 |
| workshop | 128 | on | native | 0.8351 | 0.0246 | 0.4936 | 0.0000 | 0.0131 | 0.0072 | 0.0133 | 0.0031 | 0.0400 | 0.0113 | 0.0143 | 0.0182 |
| workshop | 128 | off | base | 0.8453 | 0.0246 | 0.4618 | 0.0036 | 0.0117 | 0.0072 | 0.0123 | 0.0049 | — | — | — | — |
| workshop | 128 | off | native | 0.8250 | 0.0246 | 0.4915 | 0.0000 | 0.0131 | 0.0072 | 0.0133 | 0.0031 | — | — | — | — |

| Scene | Width | DI | Base wall | Native wall | Base pass sum | Native pass sum |
|---|---:|:---:|---|---|---|---|
| enclosure | 1920 | on | 8.7311, 8.7201, 10.4645 | 7.8323, 7.6719, 7.8261 | 4.5397, 4.5397, 4.5410 | 4.2772, 4.2811, 4.2775 |
| enclosure | 1920 | off | 6.2891, 6.4776, 6.5238 | 5.3009, 5.4134, 6.3662 | 2.8751, 2.8819, 2.8833 | 2.6999, 2.7016, 2.6974 |
| enclosure | 128 | on | 4.3979, 4.6519, 4.5484 | 3.6200, 4.0537, 3.7303 | 0.4620, 0.4618, 0.4623 | 0.4373, 0.4376, 0.4370 |
| enclosure | 128 | off | 3.6983, 3.6752, 4.2390 | 2.7561, 2.7613, 3.7099 | 0.3979, 0.3976, 0.3971 | 0.3827, 0.3820, 0.3851 |
| workshop | 1920 | on | 14.6670, 15.5450, 14.8292 | 15.2990, 14.5710, 13.7148 | 10.6136, 10.7204, 10.6424 | 10.4161, 11.2993, 10.4840 |
| workshop | 1920 | off | 12.7359, 12.5517, 12.4889 | 11.7227, 11.9031, 10.7115 | 8.4831, 8.5854, 8.5666 | 8.2944, 8.9862, 8.3734 |
| workshop | 128 | on | 7.8951, 7.1896, 11.9009 | 6.5447, 6.5606, 6.5853 | 3.7530, 3.5372, 3.9307 | 3.6447, 3.6067, 3.6160 |
| workshop | 128 | off | 6.4749, 6.6532, 7.8945 | 5.7921, 5.8224, 8.3523 | 3.4311, 3.4616, 3.8319 | 3.5170, 3.5372, 3.8137 |

#### Longer 128 × 72 runs

| Scene | Width | DI | Version | GI | Room | Flight | Actor | Filtering | DI time | Sum | Wall |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 128 | on | base | 0.0808 | 0.0129 | 0.0734 | 0.1946 | 0.0376 | 0.0596 | 0.4597 | 4.3880 |
| enclosure | 128 | on | native | 0.0681 | 0.0125 | 0.0707 | 0.1875 | 0.0310 | 0.0493 | 0.4196 | 3.6225 |
| enclosure | 128 | off | base | 0.0803 | 0.0127 | 0.0673 | 0.1935 | 0.0369 | — | 0.3927 | 3.4283 |
| enclosure | 128 | off | native | 0.0701 | 0.0129 | 0.0716 | 0.1951 | 0.0321 | — | 0.3822 | 2.9104 |
| workshop | 128 | on | base | 0.8704 | 0.0394 | 2.2750 | 0.2361 | 0.0397 | 0.0844 | 3.5608 | 7.5502 |
| workshop | 128 | on | native | 0.8246 | 0.0389 | 2.2484 | 0.2342 | 0.0343 | 0.0807 | 3.4674 | 6.3601 |
| workshop | 128 | off | base | 0.8692 | 0.0393 | 2.2614 | 0.2337 | 0.0397 | — | 3.4526 | 6.5416 |
| workshop | 128 | off | native | 0.8252 | 0.0390 | 2.2631 | 0.2333 | 0.0343 | — | 3.3927 | 5.6601 |

| Scene | Width | DI | Version | Solve | Patch | Metal | Bridge | G-buffer | SVGF | Wavelet | TAA | Initial | Temporal DI | Spatial DI | Shade |
|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 128 | on | base | 0.0662 | 0.0143 | 0.0010 | 0.0036 | 0.0076 | 0.0072 | 0.0133 | 0.0052 | 0.0233 | 0.0082 | 0.0106 | 0.0110 |
| enclosure | 128 | on | native | 0.0538 | 0.0143 | 0.0010 | 0.0000 | 0.0077 | 0.0072 | 0.0132 | 0.0031 | 0.0198 | 0.0072 | 0.0092 | 0.0087 |
| enclosure | 128 | off | base | 0.0658 | 0.0143 | 0.0010 | 0.0035 | 0.0074 | 0.0072 | 0.0133 | 0.0052 | — | — | — | — |
| enclosure | 128 | off | native | 0.0553 | 0.0147 | 0.0010 | 0.0000 | 0.0081 | 0.0072 | 0.0133 | 0.0031 | — | — | — | — |
| workshop | 128 | on | base | 0.8462 | 0.0246 | 0.4716 | 0.0036 | 0.0119 | 0.0072 | 0.0123 | 0.0051 | 0.0366 | 0.0105 | 0.0133 | 0.0184 |
| workshop | 128 | on | native | 0.8008 | 0.0239 | 0.4680 | 0.0000 | 0.0123 | 0.0072 | 0.0123 | 0.0031 | 0.0365 | 0.0105 | 0.0133 | 0.0174 |
| workshop | 128 | off | base | 0.8450 | 0.0246 | 0.4690 | 0.0036 | 0.0119 | 0.0072 | 0.0123 | 0.0050 | — | — | — | — |
| workshop | 128 | off | native | 0.8012 | 0.0240 | 0.4690 | 0.0000 | 0.0122 | 0.0069 | 0.0123 | 0.0031 | — | — | — | — |

| Scene | Width | DI | Base wall | Native wall | Base pass sum | Native pass sum |
|---|---:|:---:|---|---|---|---|
| enclosure | 128 | on | 4.3880, 4.4849, 3.9808 | 3.6943, 3.6225, 3.4066 | 0.4597, 0.4612, 0.4424 | 0.4337, 0.4196, 0.4095 |
| enclosure | 128 | off | 3.6383, 3.4283, 3.1824 | 2.9104, 2.9292, 2.8915 | 0.3954, 0.3927, 0.3539 | 0.3813, 0.3825, 0.3822 |
| workshop | 128 | on | 7.3755, 7.6366, 7.5502 | 6.3601, 7.1072, 6.3077 | 3.5018, 3.5608, 3.5638 | 3.4674, 3.4602, 3.4774 |
| workshop | 128 | off | 6.5416, 7.0226, 6.5209 | 5.5652, 5.6908, 5.6601 | 3.4180, 3.5309, 3.4526 | 3.3636, 3.3927, 3.3933 |

### Submitted synchronization

In the two-round comparison the baseline used 14 GI, 0 room, 7 Flight,
6 actor, 1 bridge and 7 filter barriers, plus 7 with DI. The candidate used
10 GI, 0 room, 7 Flight, 6 actor, 0 bridge and 6 filter barriers, plus 5
with DI. Steady calls fell **42 → 34** with DI and **35 → 29** without.
Light changes add six to either side. The 60-frame runs had 58 steady
frames and the 300-frame runs had 298, each with two changes. I verified
the submitted counts and query sets on all 12,960 measured frames.
All barriers used `vkCmdPipelineBarrier`. The default two-round measurements
ran on one queue and avoided two queue ownership transfers, each with a
release and acquire.

## Image parity and validation

For each scene and binary, a diagnostic build checked every resolved RGBA
and DI RGB value after every measured frame with `isfinite(v) && v >= 0`.
All 240 frames passed. This readback was excluded from the timing series.
At frames 0, 15, 22, 35, 45 and 59, **all 36 file pairs** matched byte for
byte (linear RGBA, direct RGB and PPM for each of the 12 scene/frame pairs).
The sRGB MSE was zero, equivalent to infinite PSNR, and the relative linear
mean error was 0%. The sRGB transfer and unit peak are defined in the archive.
These comparisons use `fd28d730`. Reference-sampling scores from
the standalone denoiser measure a different property.

I inspected paired PNGs at frames 15, 22, 35, 45 and 59 plus 400 × 300
crops of frame 45. The moving actor, cape, enclosure box, stool legs and
contact shadows showed no new trails, fireflies or light leaks.

A byte comparison confirmed that wavelet and metal SPIR-V matched baseline.
The spatial DI source is also identical, but its shared include now
specializes the material path. The following are driver register
counts per thread and shared bytes per group, from executable 0. Capturing
statistics was disabled during benchmarks.

| Pass | Base registers | Enclosure | Workshop | Base shared bytes | Enclosure | Workshop |
|---|---:|---:|---:|---:|---:|---:|
| Initial DI | 72 | 63 | 72 | 1,280 | 0 | 1,792 |
| Temporal DI | 80 | 64 | 80 | 2,304 | 0 | 1,792 |
| Spatial DI | 96 | 72 | 96 | 6,912 | 5,888 | 6,912 |
| Shade | 72 | 64 | 72 | 6,400 | 1,280 | 4,352 |
| G-buffer | 64 | 64 | 64 | 12,800 | 12,800 | 12,800 |
| SVGF temporal | 56 | 59 | 59 | 0 | 0 | 0 |
| Wavelet | 56 | 56 | 56 | 0 | 0 | 0 |
| Flight metal | 128 | 128 | 128 | 6,400 | 6,400 | 6,400 |

| Gate | Wave 2 result |
|---|---|
| Build | GCC 11.5, C++20, `-Wall -Wextra -Wpedantic`, 0 warnings. CMake 4.4.4 from hbf and Vulkan SDK 1.4.321 revision 1. |
| Shaders and layering | GLSL 460, optimized Vulkan 1.3. All 62 SPIR-V modules passed. Backend includes found 0 violations across 368 files and 8,535 includes. |
| CTest | 61/61 passed after the final changes in 191.82 s. |
| Realtime with Khronos + SyncVal | Zero errors, sync hazards or reported leaks. Both 60-frame scenes with DI, forced async on workshop, three-round async and the 129 × 73 partial groups passed. The 1,125,612 boundary selected compute, 1,125,613 selected graphics, and zero forced compute. Negative, overflowing, empty and trailing-junk thresholds were rejected. |
| ReSTIR | Enclosure, masked leaf and blended pane passed with st16 relative mean errors of 0.00001812285, 0.0001991195 and 0.000008836953. Zero nonfinite values, chained recording and zero scale passed. |
| Dynamic actor | PASS, 0 depth mismatches in 4,147,200 pixels, 0 invalid motion values, 0 history mismatches and 0 black actor samples. |
| Amortized GI | Cached enclosure and uncached workshop passed. Relative U L2 versus FP16 was 0.000239518503 and 0.000406392121. Both reported zero NaN/Inf. |
| Standalone denoiser | Numerical PASS with 0 NaN/Inf, exact relight, composition and camera cut, 36.016134 dB against its 64-sample reference on static frame 16. |

The four-round alternating-light diagnostics under validation exceeded
the checker's 2 ms performance counter on both tint and blackout
(2.261408 and 2.204080 ms medians, 0/30 within budget each). Their numerical
parity tests passed. With validation disabled on the same cached enclosure
checker, the medians were 0.128272 and 0.127840 ms, both 30/30 within
budget. GPU utilization before and after that diagnostic was 0% and 7%.

All 16 validation logs show instance **and** device insertion. An
independent control recorded two unsynchronized fills to one word and
triggered `SYNC-HAZARD-WRITE-AFTER-WRITE` without submission. The intentional
control is separate from the clean renderer runs. The loader also reported
the older implicit Mesa device-selection layer. The standalone denoiser
checker ran numerically only. Its Wave 1 private Flight layout mismatch at
binding 32 remains outside this patch. The production dense-input path was
exercised separately under validation with `--no-actor`.

### Reproduction

Use separate builds of the two revisions, the same prebuilt snapshots and
the build and checker commands in the archive. Select each executable's
matching shader directory with `BOLT_VK_SHADER_DIR`. Omit `--out` and
`--validation` from timing runs. For the CPU affinity series prefix each
timed command with `taskset -c 1,3,5,7,9,11`. The following commands exercise
both sides of the inclusive gate, the automatic heavy case and dense fallback.

```sh
b=cpp/out/build
export OMP_NUM_THREADS=4
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export VK_LOADER_DEBUG=layer VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
for n in 1125612 1125613
do
  "$b"/vk_hybrid_realtime --device 1 --snapshot "$enclosure" --validation \
    --async-min-nnz "$n" --frames 9 --width 129 --height 73 --with-restir
done
"$b"/vk_hybrid_realtime --device 1 --snapshot "$workshop" --validation \
  --with-restir --frames 60 --k-rounds 3
"$b"/vk_hybrid_realtime --device 1 --snapshot "$workshop" --validation \
  --with-restir --frames 60 --async-min-nnz 0
"$b"/vk_hybrid_realtime --device 1 --snapshot "$enclosure" --validation \
  --no-actor --frames 9 --width 129 --height 73
```

To reproduce the probe, log 64-bit `vkGetQueryPoolResults` values and split
frames at the eight-query denoiser result. Keep the last 60 frames, or 300
in the longer series. Pairs 0 and 1 in the four-query result time solve
and patch. Pair 0 of each
10-, 12- and 14-query result times DI, Flight and actor respectively. The
two-query results time room and, on baseline, the bridge. Sum all four
denoiser pairs. Subtract the earlier of solve and room start from the last
TAA timestamp for wall. The solve result can arrive after Flight, so use
timestamp values for ordering. Reset barrier counters per command buffer
at begin and count each submission. The instrumented readback and driver
statistics runs are separate from all timing runs.

## Wave 1 archive

The following measurements, code descriptions and limitations apply to
the earlier implementation at `33934e39`. In particular, “native” below
still includes the three rejected shaders and unconditional async dispatch.
The Wave 2 sections above describe the current branch.

### First capture at fd28d730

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

### Implementation and trade-offs

#### Direct light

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

#### Reconstruction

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

#### Transport, dependencies and queues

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

#### Shader diagnostics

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

### Interleaved benchmark at 0dff2d5a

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

#### Individual passes with DI enabled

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

#### Individual passes with DI disabled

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

#### Elapsed time and variability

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

### Quality at 1920 × 1080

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

### Reproduction and checks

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

#### Standalone validation exception

The denoiser checker's extra `--validation` run also returned numerical PASS
but emitted `VUID-VkComputePipelineCreateInfo-layout-07988` once and
`VUID-vkCmdDispatch-None-08114` ten times before duplicate suppression.
Its private Flight descriptor layout in `vk_hybrid_denoiser_check.cpp`
ends at 31 while `flight_diffuse.comp` declares PrimaryDirect at 32. Both
files have the same mismatch at fd28d730 and are outside this track's write
scope. The checker needs that binding in its layout and descriptor writes.

The realtime validation runs used the production Flight reader.
