# Native Gaze quality and provider measurements at 1920 × 1080

## Leader review decision

**Keep the four-scene parity gate open.** With the GPU provider, Enclosure and Blog Spheres clear 45 dB in both views. Workshop is 3.30 and 3.26 dB below the gate. Reading Room is 7.71 and 5.06 dB below. The CPU operator control also misses those two scenes. Workshop's V1 x error dropped substantially, while its p error improved only slightly. Workshop cold V1 improved 3.73× and Reading Room 2.55× against the matching CPU provider. Both fall short of 10–20×.

## 本轮进展

### 第一步　修正光源路径

目标是让聚光灯、灯罩和玻璃后的光照落到正确的表面。原先所有光线都先进入单元边界，窄光束会被摊开，灯罩内的第一次散射还会丢失。现在由显卡追踪反射、折射和透射损耗，在首次发生漫反射等宽角散射的位置写入表面状态。球体场景还需要追踪金属球的窄反射。两幅图的峰值信噪比从 34.17 和 33.82 分贝升至 51.19 和 51.62 分贝。

### 第二步　补齐表面投影和接触面

工作台下方原来有大块暗带。射线从两个区域共用的平面出发时，可能错过距离为零的相邻面。现在直接用切分时记录的邻接关系跨过共用面，并按原有读图程序重建表面入射光。工作间第一幅图从 30.74 升至 41.70 分贝。阅读室的台灯恢复了照明，书架和门口仍有明暗不均。下一步应分别核对书架各方向的入射量和相机实际需要的表面范围。

### 第三步　测量首次出图和移动相机的耗时

首次计算需要构造大量单元。现在可将缺失单元分批交给显卡，原有的处理器实现仍可作为对照。工作间第一幅图耗时从 12.30 秒降至 3.29 秒，阅读室从 22.50 秒降至 8.83 秒。移动相机后，已有光场覆盖新画面时可以复用光照和表面投影。两处第二幅图分别耗时 11.39 和 8.87 毫秒。首次计算仍要在主机整理稀疏数据和上传表面信息。下一步可单独测量这两项开销，再决定如何缩短首次出图时间。

## Wave 2 measurements

The reference is the archived unmodified GPU-hook `vk_render_gaze` pair from the Wave 1 protocol below. The first native view matches the built-in camera and the second matches legacy view index 1. Both use n=8, K=4, gather=1, order=0 and stream 11. The renderer consumes scene and camera inputs only. The comparison script reads the reference separately. Each image uses all 1920 × 1080 RGB samples. Apply the continuous IEC sRGB function to linear channels clipped to [0,1], then compute −10 log10 of RGB mean squared difference at peak 1 in FP64. Mean error uses unclipped linear means. Field norms concatenate x, y, z and p for cells present in both dumps, keyed by cell ID. Coverage counts are shown for each view. Each dB pair is V1/V2.

| Scene | Wave 1 | CPU provider | P9 provider | Δ P9 vs Wave 1 | P9 mean error | P9 field relative L2 | Common / legacy / native |
|---|---:|---:|---:|---:|---:|---:|---|
| enclosure | 46.78/46.68 | 46.79/46.72 | 46.89/46.79 | +0.11/+0.10 | 0.128% / 0.049% | 0.16896/0.16895 | 12/12/12 · 12/12/12 |
| blog_spheres | 34.17/33.82 | 51.17/51.44 | 51.19/51.62 | +17.02/+17.79 | 0.381% / 0.299% | 0.23039/0.23574 | 10/10/11 · 10/10/11 |
| workshop | 30.74/30.20 | 41.32/41.30 | 41.70/41.74 | +10.96/+11.54 | 1.674% / 1.389% | 0.16320/0.16156 | 36/36/36 · 36/36/36 |
| reading_room | 32.97/36.21 | 37.32/39.97 | 37.29/39.94 | +4.32/+3.74 | 0.093% / 0.188% | 0.90539/0.90505 | 144/144/172 · 107/108/172 |

| Scene | R | Photons per batch × batches | Active V1 | H edges | First / later face hits | Private hits | Truncated source paths | Peak column CPU / P9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 256 | 1048576 × 1 | 12/13 | 8,200,192 | 1,048,576 / 343 | 0 | 0 | 1 / 1 |
| blog_spheres | 64 | 524288 × 1 | 11/12 | 2,950,126 | 479,490 / 51,816 | 44,791 | 7 | 1 / 1 |
| workshop | 64 | 1048576 × 1 | 36/37 | 9,825,743 | 564,340 / 20,056 | 455,424 | 826 | 1.0000002 / 1.0000005 |
| reading_room | 32 | 2097152 × 16 | 172/178 | 21,892,233 | 7,431,466 / 6,878 | 11,576,720 | 0 | 1 / 1.0000007 |

| Workshop V1 | x | y | z | p | Combined |
|---|---:|---:|---:|---:|---:|
| Wave 1 | 1.65221 | 0.16578 | 0.84186 | 0.14534 | 1.16358 |
| P9 only | 1.65229 | 0.16618 | 0.84226 | 0.14399 | 1.16357 |
| Private injection | 0.17832 | 0.29830 | 0.84944 | 0.15206 | 0.18215 |
| Full Flight | 0.17832 | 0.29831 | 0.84944 | 0.15206 | 0.18215 |
| Contacts and path fixes | 0.16783 | 0.29564 | 0.88333 | 0.14684 | 0.17509 |
| Final CPU | 0.14656 | 0.29559 | 0.85070 | 0.14178 | 0.16336 |
| Final P9 | 0.14636 | 0.29592 | 0.85227 | 0.14145 | 0.16320 |

The per-block numbers are relative L2 errors. Sharp-only paths can bypass a region's x and z entirely, so matching a visible reflection can still leave a large field discrepancy. In Reading Room V1 the GPU provider records 172 cells against 144 with legacy light. The early full projection probe already showed 231.67 versus 12.56 summed x in cell 1. There is substantial exterior illumination in the forward field. Matching the image mean does not establish local agreement. The remaining field error warrants a per-direction comparison of the legacy demand, sky and history masks.


## Wave 1 → Wave 2 Exploration Decision & Ablation Log

The original face-only source blurred narrow beams across angular bins, charged scalar passage on known sharp misses and stopped at glass. A single surface row omitted part of the reciprocal arrival and the reader's support grouping. At the bench, even a full projection could not recover links lost at a coincident boundary.

Each row gives the actual before and after values of a diagnostic pair. The first four rows compare the archived validated Wave 1 CPU probe with the first P9 probe. Those include different load and validation conditions. Use the separate three-run matrix for provider performance. Other rows use intermediate builds, including controls on alternative settings. The displayed cost covers the named stage in V1 unless labeled V2. Build means miss preparation, H means active transport, lamp means the source queues, solve includes the resident atlas pass, and Flight here means the additional host-timed reciprocal projection and upload. Its prior incremental cost was zero. Stage sums mix device timestamps only with other device timestamps. Dumps and validation perturb clocks. These single-probe deltas document the runs and cannot isolate a causal slowdown or speedup. Deltas use unrounded values.

| Decision and change | Scene | Before dB | After dB | Δ dB | Stage | Before → after ms | Δ ms |
|---|---|---:|---:|---:|---|---:|---:|
| Accept P9 | enclosure | 46.777/46.684 | 46.857/46.735 | +0.080/+0.051 | build | 2343.023 → 2403.763 | +60.740 |
| Accept P9 | blog_spheres | 34.166/33.823 | 34.270/33.922 | +0.104/+0.099 | build | 6584.807 → 838.322 | -5746.484 |
| Accept P9 | workshop | 30.743/30.199 | 30.698/30.220 | -0.045/+0.021 | build | 56880.289 → 3576.544 | -53303.745 |
| Accept P9 | reading_room | 32.968/36.205 | 29.889/32.051 | -3.079/-4.154 | build | 65748.641 → 7095.288 | -58653.353 |
| Accept analytic landing | enclosure | 46.857/46.735 | 46.855/46.725 | -0.002/-0.009 | lamp | 0.603 → 0.611 | +0.008 |
| Accept analytic landing | blog_spheres | 34.270/33.922 | 34.267/33.922 | -0.003/+0.000 | lamp | 0.625 → 1.377 | +0.752 |
| Accept analytic landing | workshop | 30.698/30.220 | 31.513/30.980 | +0.815/+0.760 | lamp | 3.520 → 2.226 | -1.294 |
| Accept analytic landing | reading_room | 29.889/32.051 | 29.798/32.194 | -0.091/+0.143 | lamp | 1.376 → 4.158 | +2.782 |
| Accept full Flight | enclosure | 46.855/46.725 | 46.857/46.732 | +0.002/+0.007 | Flight | 0.000 → 206.130 | +206.130 |
| Accept full Flight | blog_spheres | 34.267/33.922 | 34.330/33.975 | +0.063/+0.052 | Flight | 0.000 → 286.937 | +286.937 |
| Accept full Flight | workshop | 31.513/30.980 | 35.472/35.034 | +3.959/+4.054 | Flight | 0.000 → 890.242 | +890.242 |
| Accept full Flight | reading_room | 29.798/32.194 | 30.316/32.359 | +0.518/+0.165 | Flight | 0.000 → 1796.521 | +1796.521 |
| Accept internal landing | workshop | 35.472/35.034 | 35.468/35.034 | -0.004/+0.000 | lamp | 12.149 → 3.221 | -8.928 |
| Accept internal landing | reading_room | 30.316/32.359 | 33.593/36.683 | +3.278/+4.323 | lamp | 3.773 → 4.289 | +0.516 |
| Accept bent lines | enclosure | 46.857/46.732 | 46.855/46.727 | -0.002/-0.005 | lamp | 0.606 → 1.757 | +1.151 |
| Accept bent lines | blog_spheres | 34.330/33.975 | 35.756/35.356 | +1.426/+1.381 | lamp | 0.627 → 0.735 | +0.108 |
| Accept bent lines | workshop | 35.468/35.034 | 35.399/34.981 | -0.068/-0.054 | lamp | 3.221 → 4.185 | +0.964 |
| Accept bent lines | reading_room | 33.593/36.683 | 33.594/36.685 | +0.000/+0.002 | lamp | 4.289 → 3.192 | -1.097 |
| Accept resident support V2 | reading_room | 33.594/36.685 | 33.594/36.685 | -0.000/+0.000 | Flight | 1959.748 → 0.000 | -1959.748 |
| Accept sharp H | blog_spheres | 35.756/35.356 | 44.058/43.061 | +8.302/+7.705 | H | 1.113 → 12.653 | +11.540 |
| Accept sharp H | workshop | 35.399/34.981 | 35.707/35.289 | +0.308/+0.308 | H | 7.995 → 14.845 | +6.851 |
| Accept turned landing | blog_spheres | 44.058/43.061 | 44.794/43.768 | +0.736/+0.708 | lamp | 0.739 → 0.908 | +0.168 |
| Combined sharp H and landing | reading_room | 33.594/36.685 | 33.604/36.713 | +0.010/+0.027 | H + lamp | 19.612 → 332.709 | +313.097 |
| Reject 4× rays and photons | blog_spheres | 44.794/43.768 | 44.793/43.751 | -0.001/-0.017 | H + lamp + solve | 39.611 → 108.540 | +68.929 |
| Accept narrow conductor | blog_spheres | 44.794/43.768 | 48.954/49.320 | +4.160/+5.551 | H + lamp | 13.554 → 16.437 | +2.883 |
| Reject all metals | workshop | 35.707/35.289 | 34.196/33.614 | -1.511/-1.674 | H + lamp | 16.703 → 29.912 | +13.209 |
| Accept narrow restriction | workshop | 34.196/33.614 | 35.949/35.582 | +1.753/+1.968 | H + lamp | 29.912 → 38.072 | +8.160 |
| Accept exact contact | enclosure | 46.855/46.727 | 46.889/46.786 | +0.034/+0.059 | H | 8.980 → 1.831 | -7.150 |
| Accept exact contact | blog_spheres | 48.954/49.320 | 51.191/51.617 | +2.237/+2.297 | H | 15.454 → 21.357 | +5.902 |
| Accept exact contact | workshop | 35.949/35.582 | 40.001/41.178 | +4.052/+5.596 | H | 33.955 → 25.938 | -8.017 |
| Contact and narrow rule | reading_room | 33.604/36.713 | 33.884/37.078 | +0.280/+0.365 | H + lamp | 332.709 → 145.322 | -187.387 |
| Accept 4× rays and photons | workshop | 40.001/41.178 | 41.700/41.741 | +1.698/+0.562 | H + lamp + solve | 83.098 → 206.723 | +123.625 |
| Accept 4× rays and photons | reading_room | 33.884/37.078 | 37.264/39.897 | +3.381/+2.819 | H + lamp + solve | 212.546 → 295.892 | +83.346 |
| Reject 16 batches | workshop | 41.700/41.741 | 41.726/41.786 | +0.026/+0.046 | lamp | 7.792 → 111.449 | +103.657 |
| Accept 16 × 2M photons | reading_room | 37.264/39.897 | 37.288/39.942 | +0.024/+0.045 | lamp | 4.593 → 53.120 | +48.527 |
| Accept static reuse V2 | workshop | 41.700/41.741 | 41.726/41.786 | +0.026/+0.046 | lamp | 4.068 → 0.000 | -4.068 |
| Accept static reuse V2 | reading_room | 37.264/39.897 | 37.288/39.942 | +0.024/+0.045 | lamp | 7.111 → 0.000 | -7.111 |
| Reject R128 | workshop | 41.700/41.741 | 41.870/42.151 | +0.170/+0.411 | H + lamp + solve | 206.723 → 303.368 | +96.645 |
| Reject R128 | reading_room | 37.264/39.897 | 38.798/40.915 | +1.533/+1.019 | H + lamp + solve | 295.892 → 522.137 | +226.245 |
| Reject R512 | workshop | 41.700/41.741 | 42.194/42.396 | +0.494/+0.655 | H + lamp + solve | 206.723 → 830.012 | +623.289 |
| Reject R512 | reading_room | 37.288/39.942 | 40.860/41.830 | +3.571/+1.888 | H + lamp + solve | 353.195 → 1551.595 | +1198.400 |
| Reject inclusive threshold | workshop | 41.700/41.741 | 42.157/42.323 | +0.457/+0.583 | H + lamp | 55.242 → 28.726 | -26.517 |
| Reject shifted sequence | workshop | 41.700/41.741 | 41.670/42.114 | -0.030/+0.374 | H | 47.451 → 23.378 | -24.073 |
| Reject shifted sequence | reading_room | 37.264/39.897 | 36.696/40.261 | -0.568/+0.365 | H | 155.256 → 154.563 | -0.693 |
| Reject zero as open | workshop | 41.699/41.740 | 38.275/39.675 | -3.425/-2.064 | Flight | 493.956 → 813.457 | +319.501 |
| Reject zero as open | reading_room | 37.289/39.941 | 34.531/39.111 | -2.758/-0.830 | Flight | 1538.458 → 1792.948 | +254.490 |

* **Accepted path changes.** The P9-only adapter initially lost the emitting cell's internal glow. Local deposition restored it. Direct private injection substantially reduced Workshop x error, with a small initial increase in p error. Bending the source alone improved Blog Spheres and cost about 0.07 dB on Workshop V1. Passing indirect rays through sharp regions made the larger difference. The metal rule uses the same line treatment only when every interaction in the region qualifies and the uncoated, fully metallic roughness satisfies `roughness × K < 1`. The all-metal probe already satisfied this narrower condition on the gold sphere. The exact-contact rows include intervening cache housekeeping on unchanged sets. The Reading Room rows explicitly combine changes where a stand-alone intermediate pair was unavailable.
* **Rejected material and support shortcuts.** Sending all rough metals down the line path lost broad response in Workshop. Including equality in the roughness test improved that scene by about half a dB, but would discard the broad operator at a resolved bin width. The implementation keeps the strict boundary. Marking every zero-arrival state open removed legitimate black supports and hurt both difficult scenes. The native solve has no legacy per-face demand certificate for deciding which dark states were unasked.
* **Sampling.** The original budgets were R/P = 256/1048576, 64/524288, 16/262144 and 8/1048576 in table order. R counts outgoing samples per bin and P counts source paths. Four times both budgets barely changed Blog Spheres before the metal correction. The same increase helped after contact repair in Workshop and Reading Room. The R128 probes used 1,048,576 and 2,097,152 photons respectively. Reading Room used half as many photons as its 4× probe. Its 87.57 million total edges at R128 still left both views below 45 dB. At the maximum R=512, keeping the final photon budgets produced 78,606,772 and 350,271,026 edges in Workshop and Reading Room. Even that probe missed the quality target. Its V2 solve alone took 22.16 and 64.31 ms in the dump runs. We kept smaller edge buffers. A shifted low-discrepancy position/direction sequence traded a loss on V1 for a gain on V2. The final kernel keeps the original random sampler. That Reading Room trial used one 2,097,152-path batch.
* **Static source cache.** The multi-batch probes combined the new queue reuse and sampling option. V1 measures accumulated sampling and V2 measures the eliminated launch. We kept one 1,048,576-path batch in Workshop. Reading Room retained sixteen 2,097,152-path batches to reduce rare-hit sampling noise at a fixed queue size. The measured image improvement was small. Queue allocations scale with photons per batch. The CPU and GPU provider matrix uses identical budgets. A camera move only reuses sources while the exact resident graph is unchanged.

## Cold and warm frame timing

All Vulkan invocations used `--device 2` on a GeForce RTX 3090. `--provider cpu` changes the constructor of the local operators. Both providers use GPU visibility, transport, sources, solve and Flight. Each context loads and cuts the scene once. Each of three repetitions constructs a fresh world, asset store, provider and engine. Timed frames exclude initial scene cutting, upload and engine construction, start before visibility, and end after the reader returns. They include cold measurement and projection. There is no RGB or diagnostic field readback in the timed sequence. The initial P9 adapter downloads and repacks sparse coefficients and the reciprocal handoff brings arrivals through the host. Neither cost is hidden in setup.

Each column below is an independent median in ms. Miss preparation and projection are components of V1. The first matrix ran sequentially without other experiments from this worktree running in parallel. GPU load gives `nvidia-smi` utilization and memory just before and after each process. A sample can include work just submitted by the preceding process. These endpoints cannot reconstruct instantaneous contention or GPU frequency.

| Scene | Provider | Cold V1 | Miss preparation | Projection | Warm V2 | Warm V3 | Warm V4 | GPU load before → after |
|---|---|---:|---:|---:|---:|---:|---:|---|
| enclosure | cpu | 1303.78 | 1006.25 | 133.78 | 4.75 | 4.70 | 4.66 | 0% / 9 MiB → 100% / 9 MiB |
| enclosure | gpu | 547.64 | 305.22 | 133.87 | 4.97 | 4.91 | 4.78 | 0% / 9 MiB → 1% / 9 MiB |
| blog_spheres | cpu | 1782.74 | 1306.73 | 251.37 | 6.48 | 9.62 | 8.94 | 100% / 9 MiB → 23% / 9 MiB |
| blog_spheres | gpu | 850.94 | 523.21 | 205.13 | 6.55 | 6.84 | 6.75 | 1% / 9 MiB → 10% / 9 MiB |
| workshop | cpu | 12301.04 | 11153.37 | 605.17 | 11.17 | 11.07 | 11.26 | 23% / 9 MiB → 6% / 9 MiB |
| workshop | gpu | 3294.33 | 2630.76 | 469.66 | 11.39 | 11.48 | 11.52 | 10% / 9 MiB → 50% / 9 MiB |
| reading_room | cpu | 22496.61 | 20156.71 | 1800.55 | 17.42 | 17.64 | 17.50 | 6% / 9 MiB → 0% / 9 MiB |
| reading_room | gpu | 8825.22 | 7070.41 | 1449.40 | 8.87 | 8.84 | 8.81 | 50% / 9 MiB → 0% / 9 MiB |

| Scene | CPU → P9 V1 change (ms) | Cold speedup | P9 V1 range (ms) | P9 V2 solve (ms) | P9 V2 Flight read (ms) |
|---|---:|---:|---:|---:|---:|
| enclosure | -756.15 | 2.38× | 490.37–712.23 | 1.30 | 0.81 |
| blog_spheres | -931.80 | 2.10× | 758.67–1048.41 | 0.90 | 2.68 |
| workshop | -9006.71 | 3.73× | 3197.24–4496.78 | 3.06 | 5.27 |
| reading_room | -13671.39 | 2.55× | 8799.88–10835.52 | 3.26 | 2.64 |

All GPU-provider warm medians were below 12 ms. Individual frames exceeded 30 ms. The first GPU repetition reached 33.07 ms on Workshop V3 and 47.36/47.86/47.52 ms on Reading Room V2/V3/V4. The first Reading Room CPU repetition reached 42.07/42.69/42.72 ms on those views. The median is a steady-state summary, with no worst-case guarantee.

The earlier matrix overlapped some CPU tests, ablations and the eviction check. Both passes used 16 OpenMP threads with passive waits. The variation in the two controls is a reason to use the matching CPU provider run for a speedup calculation. The earlier 39.64 s Workshop figure came from the Wave 1 measurement conditions.

| Scene | Provider | Cold V1 | Miss preparation | Projection | Warm V2 | Warm V3 | Warm V4 | GPU load before → after |
|---|---|---:|---:|---:|---:|---:|---:|---|
| enclosure | cpu | 1446.49 | 1029.59 | 167.43 | 4.99 | 4.89 | 4.97 | 0% / 7 MiB → 6% / 7 MiB |
| enclosure | gpu | 542.21 | 297.62 | 140.89 | 4.75 | 4.40 | 4.29 | 0% / 501 MiB → 22% / 2815 MiB |
| blog_spheres | cpu | 2258.88 | 1714.69 | 258.95 | 9.09 | 6.72 | 6.78 | 6% / 7 MiB → 4% / 7 MiB |
| blog_spheres | gpu | 1099.66 | 732.87 | 229.48 | 9.50 | 9.67 | 9.31 | 22% / 2841 MiB → 6% / 8 MiB |
| workshop | cpu | 13552.56 | 12327.06 | 742.19 | 11.24 | 11.15 | 11.05 | 4% / 7 MiB → 0% / 61 MiB |
| workshop | gpu | 4013.76 | 3205.30 | 554.57 | 11.21 | 11.14 | 11.00 | 6% / 8 MiB → 4% / 8 MiB |
| reading_room | cpu | 35351.89 | 32980.21 | 2097.14 | 26.63 | 26.97 | 33.59 | 0% / 61 MiB → 0% / 501 MiB |
| reading_room | gpu | 9410.80 | 7471.33 | 1421.92 | 10.14 | 11.14 | 10.96 | 4% / 8 MiB → 62% / 8 MiB |

### Warm-round decision

Retain two rounds. The GPU-provider V2 PSNR values below come from separate dumps. The two-round time is the three-run median and four and eight rounds each have one additional undumped timing probe. A cached projection can be reused across all three settings. In this camera sequence V2 is fully covered by V1 in every scene. The Reading Room frontier originally fell to 164 cells. Keeping 172 preserves indirect links and removes the projection rebuild. These probes do not demonstrate two-round convergence on fresh misses. New misses request the cold budget. The independent re-entry check below exercises that path.

| Scene | V2 dB at 2 / 4 / 8 | V2 solve ms at 2 / 4 / 8 | V2 frame ms at 2 / 4 / 8 | Δ dB at 4 / 8 vs 2 | Δ frame ms at 4 / 8 vs 2 |
|---|---:|---:|---:|---:|---:|
| enclosure | 46.78799/46.77875/46.78585 | 1.298/2.581/5.090 | 4.97/6.33/8.85 | -0.00924/-0.00214 | +1.36/+3.88 |
| blog_spheres | 51.61659/51.61661/51.61662 | 0.895/3.177/3.445 | 6.55/13.29/9.31 | +0.00002/+0.00002 | +6.74/+2.76 |
| workshop | 41.73979/41.73970/41.74022 | 3.058/5.900/17.128 | 11.39/13.65/28.33 | -0.00009/+0.00043 | +2.26/+16.95 |
| reading_room | 39.94104/39.94104/39.94213 | 3.256/6.219/12.397 | 8.87/11.84/17.96 | +0.00000/+0.00109 | +2.97/+9.10 |

## Implementation for integration review

* **Provider selection.** The driver defaults to the measured CPU provider. `--provider gpu` requests `native_batch` before scene unification. `OperatorFullGpu::attach` rejects media, K above four, nonzero order and unsupported formula settings. The driver also checks cell kinds. The log records `provider` and `fallback`. Unsupported shapes that exceed the native packing or slot limits still fail explicitly. A validated `--provider gpu --n 3 --K 5` probe on Enclosure at 320 × 180 selected `provider=cpu fallback=1`.
* **Miss handling.** `CellOperatorProvider::prepare(std::span<const int>)` receives sorted misses. The P9 adapter cuts contact entries with the existing world geometry helpers, numbers in/out and private states for the subset and calls `OperatorFullGpu::build` with exported passage. The full-scene TLAS and original triangle indices remain in use. `assets` exposes response CSR. `FullBatch::rows` remaps the P9 targets into local rows and extracts KEPT passage. The same encoder rounds nonnegative transfer coefficients down to FP16 and accumulates in FP32. `supply` hands one device buffer to the cache. The CPU control calls `World::make_assets`. Batched GPU construction does not invoke a recursive host lamp walk. P9 measurement, host packing, per-cell uploads and per-view readout remain separate costs.
* **Histories and conservation.** Lines run on the GPU. The source pass tests alpha coverage, samples mirror and Fresnel branches with flux-mode refraction and path-length absorption, and traces qualifying metal events with the existing BSDF. A direct analytic or turned hit and a first local hit with no supplied scattered emission can feed a private RHS b. The support search uses chart orientation, plane distance and centroid distance. It approximates placement on curved or textured surfaces. Rough specular energy is assigned to a peak square. Other straight deposits feed a on the face queues. Once a broad cell has received the line only scalar passage continues. A physical miss through a line-only region keeps its power. The default crossing and turn bounds are both 12. A bound can discard nonzero energy. The source truncation counter includes the bounded turns, while H drops exhausted paths without incrementing that counter.
* **Transport.** Each contact polygon carries its exact facing cell and face. Exposed samples still query the region TLAS. The indirect pass follows sharp-only regions to the next broad cell and stores a slot and bin in the first edge word and bounded RGB10 throughput in the second. Each outgoing sample has at most one recipient with channel weight ≤ 1/R. Clamping a high-variance sample to one and quantizing it down can bias the result low. This forward approximation does not reproduce all the backward look, turned-line and demand masks of legacy Gaze. The native variables solve `d = H(y + z + scattered_emission)`, `x = d + a`, `p' = Sx + Mp + b`, `y' = Ox + Ep`, `z' = Kd`. The local lamp glow in the GPU provider is carried inside p. The measured provider can carry that term separately in its supplied emission.
* **Projection.** `CellOperatorProvider::project` receives active `NativeField` buffers. The GPU adapter copies d and p by global index to P9 work storage, calls `OperatorFullGpu::flight`, and sends pre-material arrivals through `upload_flight_field` with the existing carrier. The measured adapter uses the bound arrival callback and adds the cell's own solved emission. Both preserve absorbing-patch incidence, surface chart grouping, the slope vectors available at order zero and the reader's uncovered-triangle logic. Order zero has no independent higher-order fit. The directional GPU handoff supplies a zero landed-leaving vector for the missing relation. A fully matched legacy open-state mask is still unavailable. The original resident atlas remains available as a fallback for providers without a projected field.
* **Lifetime and refresh.** `evict(int)` releases the slot's relation to its batch. A surviving member keeps the full P9 batch and its patch shapes alive, including members since rebound. Memory use can thus exceed the sum of active slots. The slot arrays hold 6n + 4m vec4 values for n face bins and m private states, including a snapshot of the last projected d and p. With static inputs a subset can reuse the prior solved support. After an unchanged graph's warm rounds the device compares squared change with `solve_stop² × squared norm` of the current input, with `solve_stop = 0.000345266977`. Drift or a graph change refreshes the projection. This is a global update test. It can hide changes in dim states. Recreate the engine if the scene, material or light changes.

## Visual and validation receipt

Compared the four V1 reference/native PNG pairs and amplified absolute differences, then inspected paired full-resolution crops. All coordinates below are pixel origins from the upper left. Crops were 320 × 270 unless otherwise indicated.

| Scene | Inspection | Observed result |
|---|---|---|
| enclosure | Ball at (770,420) and floor | Silhouette and contact shadow agree closely. Broad shading on the ball differs slightly. |
| blog_spheres | Glass at (887,504), adjacent mirror and gold in the full view | The earlier dark surrounding floor is largely corrected. The highlight and refracted horizon line up. A faint residual remains around reflections. |
| workshop | Legs at (720,605), worktop at (835,480) | The broad dark area under the bench is gone. Thin legs remain continuous. Reflected light on tools, stools, shelf jars and right-hand crates still differs. |
| reading_room | Window at (635,276), shelf at (1320,386), doorway at (720,235) sized 500 × 340 and V2 overview | Lamp glow returns. Grain appears on both doorway walls. The native rendering has uneven bands above the opening and mismatched lighting on book spines. |

GCC 11 Release and the full build completed with zero warnings under the project flags `-Wall -Wextra -Wpedantic -Wno-missing-field-initializers`. All nine native shaders also passed a separate optimized Vulkan 1.3 compile and `spirv-val` run. The backend include check followed 8,535 includes across 368 files with zero violations. CTest passed 61/61 in 287.31 s on the repeat run. These are the existing repository tests. The standalone scene matrix exercises this module.

For each provider and each scene the loader recorded `Inserted device layer "VK_LAYER_KHRONOS_validation"`, `Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` and the RTX 3090 driver. All eight processes exited cleanly. The logs contain zero validation errors, synchronization hazards, VUID failures or leaked-object reports. The loader also reports the implicit Mesa device-selection layer's older API level. The first attempted eviction probe used a stale manifest directory and failed at instance creation. Setting the SDK's actual layer path enabled the verified rerun. Across 16 frames per provider, the RGB and x/y/z/p dumps contained 145,212,900 scalar values per provider, with zero NaN, infinity or negative values. Every logged column maximum was ≤ 1.0001. The worst packed column was 1.0000007. Row sums are a separate quantity. The measured provider reports rows above one in Workshop and Reading Room. The GPU adapter does not collect that legacy row statistic and its zero fields have no diagnostic meaning.

A separate GPU validation run with capacity 172, R=8, 524288 photons and the three eviction cameras in the archive below produced the following trace. No errors, synchronization hazards or object leaks appeared.

| View | Active | Hits | Misses | Edges | Rounds |
|---|---:|---:|---:|---:|---:|
| Initial | 172 | 0 | 172 | 5472958 | 64 |
| Other room | 104 | 99 | 5 | 2964615 | 64 |
| Empty sky | 0 | 0 | 0 | 0 | 2 |
| Return | 172 | 167 | 5 | 5472958 | 64 |

## Reproduction

Use the Wave 1 build, validation settings, camera list, reference-generation and FP64 comparison blocks below with the stated SDK and toolchain. Preserve all reference and diagnostic outputs outside version control. Set the Vulkan driver to the installed NVIDIA ICD. From the repository root, with the archive's `B` and `D` variables and camera list set, the following Bash loop reproduces the Wave 2 budgets and controls. The four- and eight-round timings were single runs with the same arguments and no dump. Use separate timing processes. The validation scan checks shutdown too.

```bash
set -eu
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
for provider in cpu gpu
do
  while read -r scene rays photons a b c
  do
    batches=1
    case "$scene" in
      workshop) rays=64; photons=1048576 ;;
      reading_room) rays=32; photons=2097152; batches=16 ;;
    esac
    args=(--device 2 --provider "$provider" --transport "$rays" --photons "$photons"
          --source-batches "$batches" --then-cam "$a" --then-cam "$b" --then-cam "$c")
    key="$D/wave2-$provider-$scene"
    mkdir -p "$key"
    nvidia-smi -i 2 --query-gpu=utilization.gpu,memory.used --format=csv
    "$B/vk_gaze_native" "${args[@]}" --repeat 3 "$scene" 1920 1080 >"$key/time.log" 2>&1
    nvidia-smi -i 2 --query-gpu=utilization.gpu,memory.used --format=csv
    VK_LOADER_DEBUG=layer VK_LAYER_SETTINGS_PATH="$PWD/$D/sync" \
      VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT \
      "$B/vk_gaze_native" "${args[@]}" --validation --dump "$key" "$scene" 1920 1080 >"$key/check.log" 2>&1
    grep 'Inserted device layer "VK_LAYER_KHRONOS_validation"' "$key/check.log"
    grep 'Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT' "$key/check.log"
    if grep -Ei 'Validation Error|Validation Warning|SYNC-HAZARD|VUID-|leak|has not been destroyed' "$key/check.log"
    then exit 1
    fi
  done < "$D/views"
done
```

The next quality comparison should split exterior sky and interior scattered flux by receiving face and compare demand-weighted open states before projection. The next cold optimization should time the P9 build, downloads, local row conversion and support upload separately. The current measurements cannot assign the entire cold gap to GPU operator construction.

---

# Wave 1 archive at 1920 × 1080

The following sections preserve the original implementation, controls and reproduction procedure at the Wave 1 checkpoint. Use the Wave 2 commands above for the current driver and sample budgets.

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
