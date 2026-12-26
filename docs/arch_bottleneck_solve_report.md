# What limits the Pluma sparse field solve on an RTX 3090?

**Seven measured scenes at `n=8 K=4` · device 1 · 21 samples per timing · GPU timestamps**

Memory capacity matters most on the larger solves. In Workshop, FP16 took **13.33 ms** for 24 rounds. Reducing the working set of a matched sparse replay to at most 3 MiB per matrix cut its time from 13.78 to 7.22 ms. The same experiment gained only 4% in Two lamps, whose entire FP16 round already fits in 6 MiB in the model. The two workloads call for different experiments.

## Progress overview

| Stage and domain | Goal and action | Challenge | Method and result | Status and next step |
|---|---|---|---|---|
| 第一步 · Graphics hardware measurement | Find where solve time goes by timing real FP32 and FP16 iterations. | Repeated requests to the same vector inflate effective bandwidth. | Compare a streaming copy with a sector trace. Workshop requests 1,230 GB/s of logical data and the streaming copy moves 862 GB/s. | Separate requested bytes, sector fills and external bandwidth in all comparisons. |
| 第二步 · Graphics pipeline modeling | Test whether more cache, compressed records or matrix hardware would help. | Some scenes fit in cache. Others have large, irregular sparse arrays. | The model needs 276 MiB for Workshop and 501 MiB for Reading room in FP16. Every tested H matrix has under 1.1% occupancy in nonempty 16×16 tiles. | Prioritize sparse data delivery and reuse, then test a smaller launch path for short solves. |
| 第三步 · Ray tracing and graphics benchmark alignment | Preserve the actual lighting problem when changing representation. | One byte cannot independently represent three optical channels. | Per-row linear U8 gave at most 0.155% field error. A separate color-preserving decoder gained 1.14× in the Workshop sparse replay. | Test decoding with real color and address costs in the simulator. Keep ray traversal outside the solve timing. |

## Scope and measurement contract

The probe uses [the production upload layouts](../cpp/include/bolt/vulkan/operators_gpu.hpp) and [the persistent solver](../cpp/src/vulkan/solve_gpu.cpp). It changes no renderer, scene, optics or production shader. The measurements have three levels of evidence.

* **Hardware timings** come from Vulkan timestamp queries. The driver reported a 1.00 ns timestamp period and 32-lane subgroups. A tick period does not guarantee a 1 ns measurement error.
* **Exact logical counts** come from the uploaded records, source-level layouts and the accounting convention below. Warp addresses are reconstructed from the executed algorithm. The trace does not observe an undocumented hardware scheduling order.
* **External traffic and hit rates** are predictions of a specified cache model. There were no privileged DRAM, L2 or Tensor Core counters. No experiment here proves that every possible software implementation has reached an absolute limit.

The test card was a GeForce RTX 3090, driver `610.43.03`, on an otherwise shared host. Device 1 was checked against its PCI bus before use. It showed 0% GPU activity before the run. Clocks were free to boost. The 400 ms device log peaked at 1,995 MHz graphics, 9,751 MHz memory and 49 °C. These are sampled maxima across the run, with no per-kernel clock guarantee. The [NVIDIA GA102 white paper, Appendix A](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf#page=44) lists 82 SMs, 328 Tensor Cores, 6,144 KiB L2, 35.6 TFLOP/s conventional FP32 and 936 GB/s nominal DRAM bandwidth. GB/s uses decimal bytes. Capacities use powers of two.

### Workload identity

[The audit executable](../cpp/apps/vulkan/vk_hw_bottleneck_solve.cpp) follows the formula and lamp configuration of `vk_arch_profile`. It calls `load_scene(name,1920,1080)`, builds the 1×1 lattice with direction tent and order zero, uses `assemble(cells,8,8,EMPTY_TABLE_C_DEFAULT)`, `prepare_operators`, `lamp_side`, `exit_relation` and CPU `make_transport(assembly,ops.mode)`. The field and lamp streams are 11, the relation stream is 2011. This fixes the geometric input across precision trials. Replacing H with sampled ray queries would introduce another source of numerical error.

All cells are active. The executable reads back the real storage buffers through a compute shader, including those without transfer-source usage. It checks FP32/FP16 equality of CSR offsets, columns, compact records and IN flags, disjoint row targets, full nnz coverage, index range and finite coefficients. `GpuCellAssetTable` owns F. `GpuTransportLinks` owns H and G. IN is a publish-time flag array, with no additional SpMV bucket. E is the entry count, N the full unknown count. Below, rows are **nonempty** and nnz counts stored entries, including explicit zeros.

| Scene | Cells | N | E | IN | F rows / nnz | H rows / nnz | G rows / nnz |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enclosure | 13 | 77,438 | 75,968 | 37,984 | 24,406 / 71,008 | 32,032 / 731,768 | 2,570 / 8,712 |
| Blog spheres | 12 | 127,264 | 103,456 | 51,728 | 53,598 / 507,964 | 46,096 / 1,185,057 | 7,792 / 179,677 |
| Workshop | 37 | 551,713 | 319,872 | 159,936 | 359,859 / 7,350,343 | 154,368 / 4,198,029 | 140,870 / 10,850,165 |
| Three rooms | 13 | 42,000 | 41,280 | 20,640 | 12,208 / 23,040 | 16,992 / 293,322 | 1,545 / 1,762 |
| Two lamps | 8 | 32,100 | 31,744 | 15,872 | 6,020 / 11,392 | 10,240 / 217,785 | 1,179 / 1,340 |
| Reading room | 178 | 2,146,612 | 1,450,336 | 725,168 | 1,391,949 / 16,179,704 | 717,291 / 9,481,455 | 209,085 / 8,289,040 |
| Arcade | 39 | 337,539 | 212,736 | 106,368 | 216,506 / 4,309,622 | 97,860 / 3,327,606 | 95,291 / 2,248,807 |

## 1. How many bytes and useful operations does one round request?

Let Z be total stored nnz, A total nonempty rows, ZH the H count, ZC the F plus G count and P = min(128, ceil(N/256)). The sequence is H → F → G → reduction. The reduction initializes the next pair of ping-pong vectors. Here `x = u + Hu` and `u_next = b + Fx + Gx`, with `b = S + (F + G) laid_in`. A compact record carries begin, end, target and a tag. The logical ledger charges each record and each packed word once per application, regardless of broadcasts, split instructions or reuse.

| Source | Read bytes | Write bytes | Reason |
|---|---:|---:|---|
| F and G weights | 16 ZC or 8 ZC | 0 | RGB in vec4 or two packed half pairs, including one padding component |
| H weights | 4 ZH or 4 ceil(ZH/2) | 0 | Scalar FP32 or paired halves |
| Columns and buckets | 4 Z + 16 A | 0 | uint32 indices and four-word records |
| Row pointers and IN flags during iteration | 0 | 0 | Begin and end are already in the bucket |
| Gather | 16 Z | 0 | xyz uses 12 B in a 16 B vector slot |
| Row update | 16 A | 16 A | Read the base vector and write one result per active row |
| Reduction and readback | 48 N + 32 P | 32 N + 32 P | Read new, old and RHS, write x and old, write then copy partials. Host destination excluded |

FP16 affects optical storage only. For example, FP16 H has two scalar entries per 32-bit word. Individual lanes may load the same word. The trace merges such requests per warp instruction. F's staging branch also reads one first-record broadcast per warp. This is why a unique-record ledger and a sector trace can differ even before L2.

| Scene · bits | Weights B | Columns B | Buckets B | Gather B | Row R+W B | Reduce MiB | Round B | Publish MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure 32 | 4,202,592 | 3,245,952 | 944,128 | 12,983,808 | 1,888,256 | 5.916 | 29,467,968 | 22.930 |
| Enclosure 16 | 2,101,296 | 3,245,952 | 944,128 | 12,983,808 | 1,888,256 | 5.916 | 27,366,672 | 21.534 |
| Blog spheres 32 | 15,742,484 | 7,490,792 | 1,719,776 | 29,963,168 | 3,439,552 | 9.717 | 68,545,084 | 36.955 |
| Blog spheres 16 | 7,871,244 | 7,490,792 | 1,719,776 | 29,963,168 | 3,439,552 | 9.717 | 60,673,844 | 34.695 |
| Workshop 32 | 308,000,244 | 89,594,148 | 10,481,552 | 358,376,592 | 20,963,104 | 42.100 | 831,560,872 | 136.745 |
| Workshop 16 | 154,000,124 | 89,594,148 | 10,481,552 | 358,376,592 | 20,963,104 | 42.100 | 677,560,752 | 128.738 |
| Three rooms 32 | 1,570,120 | 1,272,496 | 491,920 | 5,089,984 | 983,840 | 3.212 | 12,776,552 | 10.067 |
| Three rooms 16 | 785,060 | 1,272,496 | 491,920 | 5,089,984 | 983,840 | 3.212 | 11,991,492 | 9.508 |
| Two lamps 32 | 1,074,852 | 922,068 | 279,024 | 3,688,272 | 558,048 | 2.457 | 9,098,328 | 7.551 |
| Two lamps 16 | 537,428 | 922,068 | 279,024 | 3,688,272 | 558,048 | 2.457 | 8,560,904 | 7.135 |
| Reading room 32 | 429,425,724 | 135,800,796 | 37,093,200 | 543,203,184 | 74,186,400 | 163.781 | 1,391,446,456 | 378.351 |
| Reading room 16 | 214,712,864 | 135,800,796 | 37,093,200 | 543,203,184 | 74,186,400 | 163.781 | 1,176,733,596 | 360.267 |
| Arcade 32 | 118,245,288 | 39,544,140 | 6,554,512 | 158,176,560 | 13,109,024 | 25.760 | 362,640,836 | 101.298 |
| Arcade 16 | 59,122,644 | 39,544,140 | 6,554,512 | 158,176,560 | 13,109,024 | 25.760 | 303,518,192 | 94.951 |

The next table splits the exact round totals into reads and writes. The last two columns show stored bytes. They contribute zero iteration traffic.

| Scene | FP32 reads B | FP16 reads B | Writes B | Stored pointers B | IN flags B |
|---|---:|---:|---:|---:|---:|
| Enclosure | 26,041,728 | 23,940,432 | 3,426,240 | 711,260 | 309,752 |
| Blog spheres | 62,748,764 | 54,877,524 | 5,796,320 | 1,137,284 | 509,056 |
| Workshop | 803,420,408 | 649,420,288 | 28,140,464 | 4,925,788 | 2,206,852 |
| Three rooms | 10,936,536 | 10,151,476 | 1,840,016 | 381,964 | 168,000 |
| Two lamps | 7,788,072 | 7,250,648 | 1,310,256 | 279,468 | 128,400 |
| Reading room | 1,285,657,576 | 1,070,944,716 | 105,788,880 | 19,955,600 | 8,586,448 |
| Arcade | 345,280,980 | 286,158,336 | 17,359,856 | 3,067,136 | 1,350,156 |

The three row-pointer arrays occupy `4 × (F rows + E + N + 3)` bytes. The IN flags occupy `4 N`. The **one-time publish** reads H with two pointer references per entry and reads the IN flags. Its ledger is `68 N + 16 IN + 8 E + 20 ZH + H weight bytes`, including the two output vectors and zeroing the IN subset of u. The GPU solver's batch and publish timestamps exclude initial RHS formation, CPU convergence checks and final field downloads. We use `rounds × round bytes + publish bytes` for this timed scope.

### Roofline

One RGB multiply-add per entry counts as six useful FLOP. Adding the accumulated vector to the base contributes three per row. The numerator `6 Z + 3 A` excludes convergence bookkeeping, subgroup reduction overhead, unpacking and address arithmetic. This convention measures useful optical throughput. Round intensity includes reduction bytes. The last column removes those bytes. The FP32 ridge is 35,600 / 936 = **38.03 FLOP/B**. Metadata means columns plus buckets. The sparse-array denominator includes only metadata and optical weights.

| Scene · bits | Useful FLOP | Meta % | Weight % | Meta in sparse arrays % | FLOP/B | Ridge / OI | Sparse only FLOP/B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enclosure 32 | 5,045,952 | 14.22 | 14.26 | 49.93 | 0.1712 | 222.1 | 0.2169 |
| Enclosure 16 | 5,045,952 | 15.31 | 7.68 | 66.60 | 0.1844 | 206.3 | 0.2384 |
| Blog spheres 32 | 11,558,646 | 13.44 | 22.97 | 36.91 | 0.1686 | 225.6 | 0.1981 |
| Blog spheres 16 | 11,558,646 | 15.18 | 12.97 | 53.92 | 0.1905 | 199.6 | 0.2290 |
| Workshop 32 | 136,356,513 | 12.03 | 37.04 | 24.52 | 0.1640 | 231.9 | 0.1732 |
| Workshop 16 | 136,356,513 | 14.77 | 22.73 | 39.39 | 0.2012 | 189.0 | 0.2153 |
| Three rooms 32 | 2,000,979 | 13.81 | 12.29 | 52.91 | 0.1566 | 242.9 | 0.2127 |
| Three rooms 16 | 2,000,979 | 14.71 | 6.55 | 69.21 | 0.1669 | 227.9 | 0.2320 |
| Two lamps 32 | 1,435,419 | 13.20 | 11.81 | 52.77 | 0.1578 | 241.1 | 0.2201 |
| Two lamps 16 | 1,435,419 | 14.03 | 6.28 | 69.09 | 0.1677 | 226.8 | 0.2398 |
| Reading room 32 | 210,656,169 | 12.43 | 30.86 | 28.70 | 0.1514 | 251.2 | 0.1727 |
| Reading room 16 | 210,656,169 | 14.69 | 18.25 | 44.61 | 0.1790 | 212.5 | 0.2096 |
| Arcade 32 | 60,545,181 | 12.71 | 32.61 | 28.05 | 0.1670 | 227.8 | 0.1804 |
| Arcade 16 | 60,545,181 | 15.19 | 19.48 | 43.81 | 0.1995 | 190.7 | 0.2190 |

FP16 increases the metadata share of the sparse arrays to **39.39–69.21%**. Its useful intensity is **0.167–0.201 FLOP/B** at the logical interface. Comparing this to the DRAM ridge gives a workload scale, with a 189–228× gap. A hardware roofline must use external traffic at that interface. The modeled external intensities below narrow the gap, and the DRAM denominator vanishes for fully resident warm loops.

## 2. Where do the requests go?

### Warp-level gather replay

[Cell apply](../cpp/shaders/vulkan/solve_cell_apply.comp), [transport](../cpp/shaders/vulkan/solve_transport.comp) and [relation](../cpp/shaders/vulkan/solve_relation.comp) assign 1, 8 or 32 lanes to rows of lengths 1–16, 17–128 and above 128. The replay walks the real records in bucket order. For width w a warp owns 32/w rows. Its lane in a row addresses `begin + laneWithinRow + step × w` while in range. F's 128-thread groups can stage contiguous equal-length b1 streams. This changes the ordering of column and weight loads, while the later gather remains per row. H and G use 256-thread groups.

For each nonempty loop step with `a` active lanes, S counts distinct `floor(col/2)` sectors and L counts distinct `floor(col/8)` lines, corresponding to 32 and 128 bytes. An aligned sweep through a different vector per lane needs ceil(a/2) and ceil(a/8). We average counts per step and divide summed counts for amplification. A broadcast can drive the ratio below one. RGB utilization counts each distinct vector once within a step, `12 × distinct / (32 × S)` at sector granularity or `12 × distinct / (128 × L)` at line granularity. Lanes % is active lanes divided by 32 times the number of steps. Empty warps and subgroup shuffles are outside that measure.

| Scene | nnz | Steps | S | Ideal S | S × | L | Ideal L | L × | RGB S % | RGB L % | Lanes % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure | 811,488 | 27,218 | 24.45 | 14.92 | 1.640 | 21.35 | 3.77 | 5.663 | 41.23 | 11.80 | 93.17 |
| Blog spheres | 1,872,698 | 62,321 | 22.73 | 15.03 | 1.512 | 20.40 | 3.80 | 5.373 | 40.45 | 11.27 | 93.90 |
| Workshop | 22,398,537 | 731,907 | 20.60 | 15.31 | 1.345 | 17.50 | 3.85 | 4.542 | 40.09 | 11.79 | 95.63 |
| Three rooms | 318,124 | 10,712 | 23.75 | 14.86 | 1.599 | 20.23 | 3.76 | 5.385 | 41.75 | 12.25 | 92.81 |
| Two lamps | 230,517 | 7,783 | 24.66 | 14.82 | 1.664 | 20.92 | 3.75 | 5.583 | 42.11 | 12.41 | 92.56 |
| Reading room | 33,950,199 | 1,103,495 | 14.70 | 15.39 | 0.955 | 12.62 | 3.87 | 3.261 | 41.01 | 11.94 | 96.14 |
| Arcade | 9,886,035 | 328,051 | 16.95 | 15.08 | 1.125 | 14.66 | 3.80 | 3.854 | 40.66 | 11.75 | 94.17 |

Across all seven scenes a single round covers 69,467,598 stored entries in 2,271,487 nonempty warp steps. Two lamps touches 1.66× the sequential sector count. Reading room touches fewer sectors than an aligned stream because many lanes request the same column. Both use roughly 41% of sector bytes for distinct RGB. The line ratios describe tag pressure. A line touch need not fetch all four sectors. Appendix A separates the matrices and buckets.

### Cache model and capacity sensitivity

The simulation uses a cold, 16-way LRU cache with 128 B lines, four independently valid and dirty 32 B sectors per line and `line modulo set_count` indexing. Buffers start on consecutive 128 B boundaries. Every miss allocates and fetches a sector, including write misses. Each dirty sector costs one writeback on eviction. No final flush is charged. The model omits L1 filtering, address hashing, compression, prefetch, concurrent SM interleaving and other clients. The write allocation rule can overstate the cost of full stores. These choices define the simulator, with no claim to recover the vendor's exact replacement policy.

Within a warp, distinct sectors are issued in ascending order per modeled instruction. The replay includes headers, columns, weights, actual gathers, base-vector reads, writes, the three reduction inputs, two reduction outputs and partials. It traverses the reduction in increasing k, swaps source and destination each round, advances the partial slot and reads back all four slots every fourth round. It excludes setup and publish. WS is the line-rounded footprint of those streams, including all four slots. The cache simulation checks full tag order, validity and dirtiness at rounds 4 and 8. Equality plus the periodic input makes the next four-round block identical. **Rounds 9–24 repeat rounds 5–8 four times**. The last column below is weighted by requests over all 24 rounds, starting cold.

| Scene · bits | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 1–24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure 32 | 69.002 | 72.157 | 72.217 | 72.141 | 72.216 | 72.157 | 72.217 | 72.141 | 72.049 |
| Enclosure 16 | 72.846 | 76.217 | 76.239 | 76.198 | 76.239 | 76.217 | 76.239 | 76.198 | 76.082 |
| Blog spheres 32 | 62.712 | 63.680 | 63.678 | 63.673 | 63.676 | 63.680 | 63.678 | 63.673 | 63.636 |
| Blog spheres 16 | 68.668 | 69.782 | 69.760 | 69.773 | 69.758 | 69.782 | 69.760 | 69.773 | 69.723 |
| Workshop 32 | 55.401 | 55.410 | 55.401 | 55.409 | 55.401 | 55.410 | 55.401 | 55.409 | 55.405 |
| Workshop 16 | 65.583 | 65.594 | 65.583 | 65.593 | 65.583 | 65.594 | 65.583 | 65.593 | 65.588 |
| Three rooms 32 | 70.719 | 99.980 | 99.980 | 99.980 | 100.000 | 100.000 | 100.000 | 100.000 | 98.778 |
| Three rooms 16 | 73.756 | 99.979 | 99.979 | 99.980 | 100.000 | 100.000 | 100.000 | 100.000 | 98.904 |
| Two lamps 32 | 69.309 | 99.971 | 99.971 | 99.971 | 100.000 | 100.000 | 100.000 | 100.000 | 98.718 |
| Two lamps 16 | 72.239 | 99.971 | 99.971 | 99.971 | 100.000 | 100.000 | 100.000 | 100.000 | 98.840 |
| Reading room 32 | 44.707 | 44.602 | 44.707 | 44.601 | 44.707 | 44.602 | 44.707 | 44.601 | 44.654 |
| Reading room 16 | 53.135 | 53.012 | 53.135 | 53.012 | 53.135 | 53.012 | 53.135 | 53.012 | 53.074 |
| Arcade 32 | 55.303 | 55.309 | 55.303 | 55.308 | 55.303 | 55.309 | 55.303 | 55.308 | 55.306 |
| Arcade 16 | 64.625 | 64.636 | 64.625 | 64.634 | 64.625 | 64.636 | 64.625 | 64.634 | 64.630 |

Steady hit rate (%) is weighted over rounds 5–24. The model expands the sweep past 256 MiB until the full footprint fits. Dashes indicate capacities beyond the tested range.

| Scene · bits | WS MiB | WS / 6 | 6 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure 32 | 12.75 | 2.12 | 72.18 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Enclosure 16 | 10.74 | 1.79 | 76.22 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Blog spheres 32 | 31.58 | 5.26 | 63.68 | 67.15 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Blog spheres 16 | 24.07 | 4.01 | 69.77 | 75.61 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Workshop 32 | 422.86 | 70.48 | 55.40 | 56.39 | 57.19 | 58.06 | 58.70 | 59.27 | 100.00 | — |
| Workshop 16 | 276.00 | 46.00 | 65.59 | 66.54 | 67.42 | 68.72 | 69.26 | 70.82 | 100.00 | — |
| Three rooms 32 | 5.76 | 0.96 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Three rooms 16 | 5.01 | 0.84 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Two lamps 32 | 4.15 | 0.69 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Two lamps 16 | 3.63 | 0.61 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | — | — |
| Reading room 32 | 705.45 | 117.58 | 44.65 | 46.53 | 47.11 | 47.37 | 49.56 | 51.98 | 53.97 | 100.00 |
| Reading room 16 | 500.69 | 83.45 | 53.07 | 55.03 | 55.64 | 55.89 | 58.70 | 62.09 | 100.00 | — |
| Arcade 32 | 177.35 | 29.56 | 55.31 | 56.46 | 57.42 | 59.32 | 60.16 | 100.00 | — | — |
| Arcade 16 | 120.97 | 20.16 | 64.63 | 65.88 | 67.27 | 69.48 | 100.00 | 100.00 | — | — |

The first tested FP16 capacity with zero warm misses is 6 MiB for Three rooms and Two lamps, 16 MiB for Enclosure, 32 MiB for Blog spheres, 128 MiB for Arcade and 512 MiB for Workshop and Reading room. The line-rounded footprint is the capacity lower bound for full residency in this layout. A 256 MiB design still misses 29.18% of Workshop's sector requests. Cross-round residency for the full workload is a much larger target than retaining the frequently reused vectors.

### External traffic implied by this model

Each row is one average warm round on the 6 MiB model. Fill and eviction counts are multiplied by 32 B. Metadata and optical percentages use fills plus dirty writebacks as denominator. A dash denotes no external transfers. The percentage of actual GDDR traffic would require hardware counters. A fully resident loop still pays cold fills, launch, compute, cache bandwidth and publication costs.

| Scene · bits | Fill MiB | Writeback MiB | Total MiB | Meta % | Weight % | FLOP/B |
|---|---:|---:|---:|---:|---:|---:|
| Enclosure 32 | 12.37 | 2.44 | 14.82 | 26.99 | 27.07 | 0.325 |
| Enclosure 16 | 10.17 | 2.30 | 12.47 | 32.03 | 16.06 | 0.386 |
| Blog spheres 32 | 34.67 | 5.23 | 39.90 | 22.17 | 37.78 | 0.276 |
| Blog spheres 16 | 26.90 | 5.17 | 32.07 | 27.47 | 23.47 | 0.344 |
| Workshop 32 | 457.57 | 28.51 | 486.08 | 19.89 | 60.68 | 0.268 |
| Workshop 16 | 307.37 | 28.28 | 335.66 | 28.77 | 44.09 | 0.387 |
| Three rooms 32 | 0.00 | 0.00 | 0.00 | — | — | — |
| Three rooms 16 | 0.00 | 0.00 | 0.00 | — | — | — |
| Two lamps 32 | 0.00 | 0.00 | 0.00 | — | — | — |
| Two lamps 16 | 0.00 | 0.00 | 0.00 | — | — | — |
| Reading room 32 | 825.05 | 104.44 | 929.50 | 18.24 | 44.54 | 0.216 |
| Reading room 16 | 615.67 | 104.34 | 720.00 | 23.53 | 29.09 | 0.279 |
| Arcade 32 | 194.38 | 17.24 | 211.63 | 21.08 | 53.58 | 0.273 |
| Arcade 16 | 137.07 | 17.15 | 154.21 | 28.87 | 36.93 | 0.374 |

In Workshop, metadata takes **28.77%** of modeled FP16 external bytes versus **44.09%** for weights. In Enclosure the shares reverse to 32.03% and 16.06%. Across the five spilling scenes metadata consumes 23.53–32.03%. Reducing only the weight precision leaves most of that metadata in place.

## 3. Which changes buy time on silicon?

All paired timing cells below are **median GPU ms / effective GB/s**. For each scene the probe heats the device with copies for at least 300 ms, runs four warmups per series and collects 21 samples without validation. Real includes one downloaded warmup and three ordinary warmups. Real timings use the sum of production timestamps for four-round batches plus publish. Other timings use one timestamp pair around pre-recorded work, including any gaps between submissions. See Appendix B for quartiles. Trials use a fixed order on one card. Variations close to the interquartile spread warrant a repeat.

### Production solve and copy bandwidth

`Real-FP32` and `Real-FP16` call `SolverGpu::solve`, the persistent path behind `solve_gpu`, with `check_interval=4`, default tolerance, all cells active and no retained output copy. Each timed run must converge in the same number of rounds as its warmup. R gives those counts. `Oracle-Stream` copies exactly the FP16 logical device bytes, one vec4 stream per round plus publish. A scalar tail balances the remaining reads and writes including a single extra store for odd word counts. Large copy repeats a 512 MiB read-plus-write sweep 16 times using two device-local regions much larger than L2.

| Scene | R 32/16 | FP32 | FP16 | Stream | Large copy | 32/16 × | Stream/16 × | Model GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure | 32/32 | 1.6141 / 599.1 | 1.5309 / 586.8 | 1.1644 / 771.5 | 10.2543 / 837.7 | 1.054 | 0.761 | 273.4 |
| Blog spheres | 28/28 | 2.4580 / 796.6 | 2.2256 / 779.7 | 2.1175 / 819.5 | 9.9789 / 860.8 | 1.104 | 0.951 | 423.1 |
| Workshop | 24/24 | 17.4200 / 1,153.9 | 13.3303 / 1,230.0 | 19.0137 / 862.3 | 9.9774 / 860.9 | 1.307 | 1.426 | 633.7 |
| Three rooms | 48/48 | 1.4275 / 437.0 | 1.3332 / 439.2 | 0.8591 / 681.6 | 9.9776 / 860.9 | 1.071 | 0.644 | — |
| Two lamps | 24/24 | 0.5965 / 379.3 | 0.4962 / 429.2 | 0.2856 / 745.5 | 9.9733 / 861.3 | 1.202 | 0.576 | — |
| Reading room | 16/16 | 21.8067 / 1,039.1 | 17.7345 / 1,082.9 | 22.1826 / 865.8 | 9.9733 / 861.3 | 1.230 | 1.251 | 681.1 |
| Arcade | 20/20 | 6.9742 / 1,055.2 | 5.3423 / 1,154.9 | 7.2016 / 856.7 | 9.9669 / 861.8 | 1.305 | 1.348 | 605.4 |

Each rate uses the logical byte count divided by the median interval. The geometric mean FP32-to-FP16 speedup is **1.178×** with equal weight per scene. The ratios are time(FP32)/time(FP16) and time(Stream)/time(FP16). Model GB/s divides estimated warm external bytes times R by the full FP16 GPU interval. This last column omits cold and publish traffic in its numerator and serves only as a scale check.

The large copy reached 837.7–861.8 GB/s, about 90–92% of nominal peak. The smaller, workload-matched copies span 681.6–865.8 GB/s. In Workshop, the byte-matched copy takes **19.01 ms** to the solver's **13.33 ms**. The large stream spans distinct addresses within each sweep while many solver lanes reuse a small set of vectors. Consequently the solver's logical 1,230 GB/s cannot be interpreted as DRAM throughput. The approximate 634 GB/s warm traffic estimate is about 74% of the measured large-copy rate there. This experiment does not establish DRAM saturation.

### Matched sparse experiments

[The oracle shader](../cpp/shaders/vulkan/bench_solve_oracle.comp) runs on the same GPU. It preserves the H, F and G nonempty row counts, individual lengths, 1/8/32-lane assignments and RGB multiply-add count, repeated R times. All sparse controls read deterministic nonconstant x, accumulate into y, check the final outputs for non-finite values and require a positive sum. There is no feedback into x, convergence reduction, RHS or publication. The control kernel uses 256 threads, direct b1 loads and one base-vector read and write per row. The production F kernel also stages some b1 loads. In the replay, H performs the same base-vector read and output write using y as the accumulator, so its address reuse can differ from the production u-to-x update. **Compare each control against its paired baseline**. Dividing the end-to-end solver by a sparse-only interval would mix changes in algorithm and storage.

| Variant | What changes | Valid inference |
|---|---|---|
| CSR | Native FP16 streams and original addresses, H → F → G with a barrier after each pass | Reference for the next three variants |
| Oracle-Coalesced-Gather | Replace only the uint32 column stream, using consecutive indices for active lanes from an aligned base advanced by 32 each step, wrapping within N | Net effect of regularizing access, including changed reuse |
| Oracle-Packed-U16Idx-U8Wt | Read two low indices per word and four synthetic scalar codes per word, plus compact rows. The fourth row word holds a base and a page mask | Three-byte traffic experiment with identical x addresses and shader decode costs |
| Decoded-RGB8 | Keep the high address byte separately and use the fourth row word for the FP32 scale. Store H as U24 + U8 and F/G as U24 + three U8 values | Realizable 4/6 B data path, independently preserving all channels |
| Slice full | Reorder entries into bucket order, store one base per warp and lengths as bytes or 32-bit values for b32, reconstruct starts with a subgroup scan | Reference for the resident variant |
| Oracle-L2-Resident | Same kernel as Slice full. Mask j to 65,536 entries and col to 8,192 vectors. Repeat each matrix R times before switching | Capacity and locality sensitivity with the same amount of sparse work |

The three-byte stream stores a 16-bit local offset and one normalized byte. Where the column span exceeds 65,535, that byte shares low bits with the page number to preserve the exact column. All reconstructed indices are checked on the host. **Shared %** below counts nnz in such rows. With base equal to the row minimum, let p be the smallest number of high bits needed beyond the low 16 offset bits. The shader recovers the page from the low p bits of the test weight code. The remaining bits come from the quantized red or scalar coefficient. Even in narrow rows a single scalar code cannot encode arbitrary RGB. These are real GPU times for a synthetic compact stream. Hardware decompression latency and a speedup for an accuracy-preserving three-byte solver remain unknown.

The slice pair uses up to 128 workgroups per matrix, grid-stride warps and private per-invocation y slots. There are no colliding stores. The per-matrix bound includes both vectors, packed values, columns, warp bases and lengths. A small address range makes cache residence plausible. It cannot force a specific cache level or eliminate scheduling effects. Folding also changes vector reuse. Sparse effective bytes include one packed stream footprint per application (at the full logical nnz count), 16 B per gather, 32 B per active output and either ordinary records or compressed row descriptors. Padding to whole words is counted.

| Scene | CSR | Sequential | Packed | Decoded | Slice full | Slice resident |
|---|---:|---:|---:|---:|---:|---:|
| Enclosure | 1.4939 / 453.3 | 1.2732 / 531.9 | 1.1448 / 510.1 | 1.3378 / 459.8 | 1.1096 / 585.5 | 1.0200 / 636.9 |
| Blog spheres | 2.1591 / 654.7 | 2.0600 / 686.2 | 2.2379 / 509.7 | 2.4041 / 512.3 | 1.8060 / 758.5 | 1.2777 / 1,072.1 |
| Workshop | 16.7815 / 905.9 | 22.1079 / 687.6 | 11.6215 / 943.8 | 14.6950 / 842.4 | 13.7775 / 1,086.9 | 7.2220 / 2,073.6 |
| Three rooms | 1.3502 / 306.6 | 1.2400 / 333.8 | 1.2308 / 293.3 | 1.3733 / 275.7 | 1.2537 / 312.9 | 1.2093 / 324.4 |
| Two lamps | 0.5648 / 254.3 | 0.5060 / 283.8 | 0.5726 / 218.7 | 0.5886 / 223.2 | 0.6279 / 219.0 | 0.6048 / 227.4 |
| Reading room | 27.0655 / 594.1 | 32.1948 / 499.5 | 12.2667 / 986.5 | 18.6269 / 720.9 | 12.9769 / 1,197.1 | 7.7549 / 2,003.2 |
| Arcade | 5.8655 / 942.8 | 7.5494 / 732.5 | 3.7797 / 1,098.0 | 4.4431 / 1,037.6 | 4.7862 / 1,130.7 | 2.9067 / 1,861.8 |

The next table gives speedup relative to CSR for the first three ratios and relative to Slice full for Resident. Values below one are slowdowns. The last three columns show the maximum address footprint used during the corresponding matrix's resident sweep.

| Scene | Seq × | Packed × | Decoded × | Resident × | Shared % | H MiB | F MiB | G MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure | 1.173 | 1.305 | 1.117 | 1.088 | 10.48 | 1.308 | 1.049 | 0.278 |
| Blog spheres | 1.048 | 0.965 | 0.898 | 1.413 | 21.99 | 1.439 | 1.074 | 1.206 |
| Workshop | 0.759 | 1.444 | 1.142 | 1.908 | 76.31 | 1.880 | 1.239 | 1.617 |
| Three rooms | 1.089 | 1.097 | 0.983 | 1.037 | 0.00 | 0.589 | 1.024 | 0.174 |
| Two lamps | 1.116 | 0.986 | 0.960 | 1.038 | 0.00 | 0.356 | 1.015 | 0.161 |
| Reading room | 0.841 | 2.206 | 1.453 | 1.673 | 49.36 | 2.965 | 1.929 | 1.722 |
| Arcade | 0.777 | 1.552 | 1.320 | 1.647 | 71.29 | 1.676 | 1.173 | 1.508 |

The equal-scene geometric mean ratios were **0.958×** for sequential access, **1.313×** for the synthetic packed stream, **1.110×** for independent RGB8 and **1.362×** for the resident slice. As a cross-check, the aggregated output sums from CSR and Slice full agree within 4.23 × 10⁻⁶ relative across all scenes despite different accumulation order. This check is weaker than the field comparison in Section 5.

* **Locality.** Workshop loses time with sequential columns, from 16.78 to 22.11 ms. In particular its F b8 gathers already use 0.69× as many sectors as the sequential sweep. Reordering destroys broadcasts and changes the working set. Enclosure gains 1.17× from sequential access. An architecture model needs both effects.
* **Storage.** Reading room gains 2.21× from the synthetic stream and 1.45× from independently decoded RGB8. Arcade reaches 1.55× with the packed stream and 1.32× with independent RGB8. Blog spheres slows down on both. Saving bytes can lose to decoding and dispatch cost on smaller inputs.
* **Capacity.** Workshop's paired 1.91× resident gain is much larger than its 1.14× decoded gain. The different controls change overlapping traffic, so multiplying the gains would double count benefits.

### Oracle-Launch-Barrier-Tax

Each trial copies exactly 24 disjoint slices of N vec4 values, 768 N bytes including reads and writes. The first variant makes 24 separate command-buffer submissions with barriers. The second batches 24 barrier-separated dispatches into one submission. The third issues one 2D dispatch with 24 independent workgroup rows. They use the same shader, data and address map. The timer spans the first through last GPU command, with one host wait at the end. Submit Δ compares the first two, Dispatch Δ compares the last two. The final column divides the full difference by the 23 removed boundaries.

| Scene | 24 submits | Batched | Fused | Submit Δ µs | Dispatch Δ µs | Total Δ / 23 µs |
|---|---:|---:|---:|---:|---:|---:|
| Enclosure | 0.3892 / 153 | 0.1702 / 349 | 0.0739 / 805 | 218.9 | 96.3 | 13.71 |
| Blog spheres | 0.7472 / 131 | 0.3896 / 251 | 0.1197 / 816 | 357.6 | 269.9 | 27.28 |
| Workshop | 0.8224 / 515 | 0.6018 / 704 | 0.5052 / 839 | 220.6 | 96.6 | 13.79 |
| Three rooms | 0.3325 / 97 | 0.1316 / 245 | 0.0403 / 801 | 201.0 | 91.3 | 12.71 |
| Two lamps | 0.3232 / 76 | 0.1222 / 202 | 0.0317 / 777 | 201.0 | 90.5 | 12.67 |
| Reading room | 2.1974 / 750 | 1.9950 / 826 | 1.8999 / 868 | 202.5 | 95.1 | 12.94 |
| Arcade | 0.6276 / 413 | 0.4060 / 639 | 0.3104 / 835 | 221.6 | 95.6 | 13.79 |

In Two lamps the full gap is about 0.29 ms. Roughly 0.20 ms is associated with separate submissions and 0.09 ms with the barrier-separated dispatch sequence. Host scheduling, driver behavior and memory overlap contribute to these differences. The larger Blog spheres gap persisted through both quartiles and is included without adjustment. A real iteration depends on globally visible results. Production already batches four rounds and includes reductions. This independent-copy gap cannot simply be subtracted from solve time.

## 4. Tensor Core suitability and tails

The four optimized production solve SPIR-V modules contain **zero explicit cooperative-matrix or matrix multiply operations**. The shaders use ordinary FP32 vector arithmetic and subgroup reductions. This establishes zero explicit MMA work for the current mapping. It does not give an instruction-counter reading of physical Tensor Core utilization or rule out a future layout.

### Density of nonempty tiles

The audit uses the physical within-cell row permutation for F, full entry numbering for H, and unchanged global column IDs. It collapses duplicate coordinates, excludes all-zero RGB records and counts a coordinate when any channel is nonzero. This union is optimistic for any one channel. Tiles are origin-aligned, with boundary padding. Density is `100 × distinct nonzeros / (nonempty tiles × tile area)`. Expansion is the reciprocal fraction. The second column reports how many stored entries disappear from this structural count.

| Scene · matrix | Stored less distinct | 4×4 | 8×8 | 16×8 | 16×16 | 16×16 zeros % | 16×16 expansion × |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enclosure F | 64 | 15.585 | 6.487 | 4.079 | 2.859 | 97.141 | 35 |
| Enclosure H | 0 | 8.638 | 3.101 | 1.630 | 0.897 | 99.103 | 111 |
| Blog spheres F | 2,239 | 12.650 | 4.194 | 2.524 | 1.591 | 98.409 | 63 |
| Blog spheres H | 0 | 8.232 | 2.741 | 1.427 | 0.773 | 99.227 | 129 |
| Workshop F | 15,191 | 19.965 | 8.284 | 5.535 | 3.249 | 96.751 | 31 |
| Workshop H | 0 | 7.537 | 2.225 | 1.141 | 0.598 | 99.402 | 167 |
| Three rooms F | 32 | 24.531 | 12.084 | 7.947 | 5.992 | 94.008 | 17 |
| Three rooms H | 0 | 8.986 | 3.304 | 1.756 | 1.013 | 98.987 | 99 |
| Two lamps F | 32 | 24.851 | 12.413 | 8.187 | 6.163 | 93.837 | 16 |
| Two lamps H | 0 | 8.909 | 3.395 | 1.818 | 1.012 | 98.988 | 99 |
| Reading room F | 737 | 36.116 | 17.607 | 12.388 | 7.808 | 92.192 | 13 |
| Reading room H | 0 | 7.972 | 2.404 | 1.236 | 0.655 | 99.345 | 153 |
| Arcade F | 4,733 | 29.124 | 14.493 | 10.177 | 6.525 | 93.475 | 15 |
| Arcade H | 0 | 7.377 | 2.122 | 1.083 | 0.565 | 99.435 | 177 |

Even the best F 16×16 occupancy wastes **92.19%** of slots. H wastes at least **98.98%**. This is already costly before accounting for the short right-hand side. H shares one scalar matrix across three color channels. F may need a different matrix for each channel. A dense matrix product with many independent right-hand sides would be a different workload.

### 2:4 compliance

The [NVIDIA PTX sparse MMA specification](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#sparse-matrix-storage) defines the two retained positions per four contiguous FP16 operands. The local NVIDIA architecture index also covers this mechanism in `tensor_core/sparsity_ampere.md` under US11392829B1. This is background for the grouping rule. All counts here come from the uploaded matrices.

For a row, group columns by `floor(col/4)`. The table counts groups with one through four distinct nonzero positions. Zero groups follow from `rows × ceil(columns/4) − sum(occupied counts)`, using N columns for F and E for H. All-group compliance is one minus the reported invalid parts per million divided by a million. Active validity uses only occupied quartets. Padding is the singleton count divided by twice the number of valid active groups. It excludes padding unused groups altogether, which favors the sparse path.

| Scene · matrix | One | Two | Three | Four | All invalid ppm | Active valid % | Padding % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enclosure F | 35,582 | 5,829 | 960 | 5,206 | 13.050 | 87.04 | 42.96 |
| Enclosure H | 595,878 | 67,945 | 0 | 0 | 0.000 | 100.00 | 44.88 |
| Blog spheres F | 335,933 | 52,511 | 6,102 | 11,616 | 10.390 | 95.64 | 43.24 |
| Blog spheres H | 998,231 | 93,413 | 0 | 0 | 0.000 | 100.00 | 45.72 |
| Workshop F | 4,723,183 | 505,504 | 102,215 | 323,579 | 8.579 | 92.47 | 45.17 |
| Workshop H | 3,738,095 | 229,967 | 0 | 0 | 0.000 | 100.00 | 47.10 |
| Three rooms F | 11,520 | 0 | 0 | 2,872 | 22.405 | 80.04 | 50.00 |
| Three rooms H | 227,716 | 32,803 | 0 | 0 | 0.000 | 100.00 | 43.70 |
| Two lamps F | 5,696 | 0 | 0 | 1,416 | 29.310 | 80.09 | 50.00 |
| Two lamps H | 167,259 | 25,263 | 0 | 0 | 0.000 | 100.00 | 43.44 |
| Reading room F | 4,897,642 | 544,291 | 84,709 | 2,484,654 | 3.440 | 67.93 | 45.00 |
| Reading room H | 8,300,931 | 590,262 | 0 | 0 | 0.000 | 100.00 | 46.68 |
| Arcade F | 1,770,329 | 480,706 | 145,288 | 284,321 | 23.515 | 83.97 | 39.32 |
| Arcade H | 2,954,342 | 186,632 | 0 | 0 | 0.000 | 100.00 | 47.03 |

Every H quartet qualifies, yet 43–48% of the retained slots in occupied H groups would hold padding. F has invalid occupied groups in every scene. Reading room F appears almost perfectly compliant if all the empty groups count, while only **67.93%** of occupied groups qualify. Dropping the excess positions would change the physics. A lossless path must reroute them.

### Row lengths and imbalance

Quantiles use nearest rank on stored lengths. Gini is the sorted sum of `(2i − n − 1) × length[i]` for i starting at one, divided by n times the total length. CV is population standard deviation divided by mean. H includes empty rows. H + retains only active rows. F already contains only emitted rows.

| Scene · matrix | Rows | min | p50 | p90 | p99 | max | Gini | CV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure F | 24,406 | 1 | 1 | 6 | 40 | 109 | 0.595 | 2.396 |
| Enclosure H | 75,968 | 0 | 0 | 31 | 118 | 591 | 0.861 | 3.012 |
| Enclosure H + | 32,032 | 1 | 10 | 54 | 210 | 591 | 0.671 | 1.802 |
| Blog spheres F | 53,598 | 1 | 2 | 28 | 78 | 92 | 0.703 | 1.792 |
| Blog spheres H | 103,456 | 0 | 0 | 33 | 166 | 922 | 0.876 | 3.279 |
| Blog spheres H + | 46,096 | 1 | 8 | 63 | 275 | 922 | 0.721 | 2.058 |
| Workshop F | 359,859 | 1 | 16 | 60 | 126 | 230 | 0.604 | 1.293 |
| Workshop H | 319,872 | 0 | 0 | 26 | 230 | 2,184 | 0.910 | 4.737 |
| Workshop H + | 154,368 | 1 | 1 | 61 | 393 | 2,184 | 0.812 | 3.212 |
| Three rooms F | 12,208 | 1 | 1 | 1 | 16 | 16 | 0.442 | 1.872 |
| Three rooms H | 41,280 | 0 | 0 | 22 | 104 | 258 | 0.864 | 2.744 |
| Three rooms H + | 16,992 | 1 | 7 | 48 | 133 | 258 | 0.669 | 1.585 |
| Two lamps F | 6,020 | 1 | 1 | 1 | 16 | 16 | 0.443 | 1.869 |
| Two lamps H | 31,744 | 0 | 0 | 29 | 87 | 147 | 0.880 | 2.645 |
| Two lamps H + | 10,240 | 1 | 11 | 57 | 114 | 147 | 0.628 | 1.257 |
| Reading room F | 1,391,949 | 1 | 7 | 16 | 98 | 156 | 0.577 | 1.507 |
| Reading room H | 1,450,336 | 0 | 0 | 9 | 117 | 4,346 | 0.923 | 7.265 |
| Reading room H + | 717,291 | 1 | 1 | 25 | 204 | 4,346 | 0.844 | 5.059 |
| Arcade F | 216,506 | 1 | 16 | 51 | 121 | 148 | 0.593 | 1.241 |
| Arcade H | 212,736 | 0 | 0 | 33 | 297 | 1,467 | 0.907 | 3.691 |
| Arcade H + | 97,860 | 1 | 4 | 104 | 409 | 1,467 | 0.798 | 2.393 |

Reading room H has active median one and maximum 4,346. One b32 warp can therefore need 136 gather iterations. A b32 row of length 129 needs only five. Sorting and bucketing keep **92.56–96.14%** of lane slots active in the gather steps aggregated by scene, while long warps still finish later. The empirical tails are highly unequal. These statistics alone do not establish a power-law distribution or measure the number of idle SM cycles.

## 5. How far can optical precision fall?

For every variant, read the exact nonnegative FP32 coefficients of F, H and G, quantize all three at once on the host and upload decoded FP32 values into their original buffers. Recompute the RHS and solve from scratch with unchanged sources, iteration arithmetic, stopping tolerance and check interval. The reference is the production FP32 solution on that scene. The probe checks u, xu and in_field for finite components. It restores all original coefficients and requires a zero difference on re-solve. No reference field was zero.

* **Linear U8** uses one maximum m across a whole row including RGB. Round `255 v / m` to nearest, then decode by multiplying by m/255. Zero remains zero.
* **Log U8** reserves zero and spreads the other 255 levels over 16 stops below m. For positive v at least m/2¹⁷, use `q = clamp(round(255 + 254 log2(v/m)/16),1,255)`, then decode `m × 2^((q−255)16/254)`. Smaller values become zero.
* **E4M3FN** uses unscaled finite values, ties to even, minimum subnormal 2⁻⁹ and finite saturation at 448. The probe tests half-way and saturation cases. This is software rounding using the [FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433) convention.

Error is `100 × ||u_variant − u_FP32||₂ / ||u_FP32||₂` over every published RGB component using extended-precision sums. Error columns are percentages and R is the natural round count. In Enclosure, E4M3 stopped at 28 rounds and the FP32 reference at 32. The last column fixes the E4M3 iteration count to the corresponding FP32 count. All finite checks passed.

| Scene | FP16 % | Linear U8 % | Log U8 % | E4M3 % | E4M3 R | E4M3 fixed % |
|---|---:|---:|---:|---:|---:|---:|
| Enclosure | 0.00772 | 0.03824 | 0.13651 | 0.37753 | 28 | 0.37569 |
| Blog spheres | 0.00558 | 0.09525 | 0.10462 | 2.08605 | 28 | 2.08605 |
| Workshop | 0.00393 | 0.08278 | 0.31355 | 1.01147 | 24 | 1.01147 |
| Three rooms | 0.02575 | 0.05766 | 0.12687 | 1.70166 | 48 | 1.70166 |
| Two lamps | 0.00333 | 0.01598 | 0.04842 | 0.24544 | 24 | 0.24544 |
| Reading room | 0.00692 | 0.02515 | 0.42844 | 0.49745 | 16 | 0.49745 |
| Arcade | 0.00887 | 0.15427 | 0.31928 | 1.45090 | 20 | 1.45090 |

**Linear U8 and log U8 pass the 0.5% threshold on all seven scenes.** Linear U8 has the smaller worst case at 0.15427%. E4M3 passes three, with Reading room at 0.49745%, and reaches 2.08605% in Blog spheres. These are field-norm checks on this scene set. They give no per-channel maximum, rendered-image guarantee or guarantee for higher-albedo or differently scaled operators.

### A lossless delta budget

An all-active solve can use the otherwise unused fourth bucket word for the row's initial column. The observed column lists are nondecreasing within each row. The experiment encodes a 16-bit gap per entry including the first zero. A gap at least 65,535 requires the reserved escape and a 32-bit absolute column. The probe reconstructs every address and checks equality. Wide rows count rows whose entire column span exceeds 65,535, a different test from an individual large gap. The ideal byte budget ignores alignment, parallel prefix restart points, exception offsets and decode latency.

| Scene | Wide rows | Escapes | Idx B/nnz | Codec B/nnz | FP16 B/nnz | Shrink incl. rows × |
|---|---:|---:|---:|---:|---:|---:|
| Enclosure | 372 | 0 | 2.0000 | 3.487 | 6.589 | 1.67 |
| Blog spheres | 2,869 | 260 | 2.0006 | 3.965 | 8.203 | 1.87 |
| Workshop | 170,807 | 151,633 | 2.0271 | 4.769 | 10.875 | 2.17 |
| Three rooms | 0 | 0 | 2.0000 | 3.543 | 6.468 | 1.57 |
| Two lamps | 0 | 0 | 2.0000 | 3.413 | 6.331 | 1.63 |
| Reading room | 260,807 | 416,358 | 2.0491 | 4.764 | 10.324 | 1.95 |
| Arcade | 107,344 | 77,109 | 2.0312 | 4.524 | 9.980 | 2.05 |

Codec bytes per nnz include the index stream, a U8 for H or three U8 channels for F/G and one FP32 scale per row. The FP16 comparison includes uint32 indices. The last column adds 16 bytes per active row to both alternatives. Adding the scale separately avoids spending the same tag word twice. This representation needs **3.41–4.77 B/nnz** before bucket records. The measured Decoded variant instead spends 4/6 bytes and stores a scale in the tag word. Its arithmetic uses shader UNORM conversion. The numerical test uses offline decoding, so neither timing is an end-to-end accelerated delta solve.

## Implications for SpectraSim-RT and SpectraSim-GF

1. **Separate ray work from the field solve.** In SpectraSim-RT keep geometry and transport construction in their own measured phase. Hand the resulting H layout to the compute model and hold it fixed when comparing solver options. This experiment supplies no evidence of an RT traversal bottleneck during iteration.
2. **Model shared bandwidth and capacity in SpectraSim-GF.** Charge a sector once per warp instruction, retain line tags and dirty masks and feed H, F and G into the same modeled cache as the vectors. Sweep 6–512 MiB first, then vary associativity, address mapping and streaming bypass for the weights. Use both the 6 MiB miss rate and the footprint threshold as regression targets for this reference model. A useful next comparison is retaining x and the ping-pong vectors while streaming weights and columns.
3. **Price a row decoder explicitly.** Evaluate lossless base-plus-delta, parallel prefix restart costs and escape bandwidth together with per-row U8 scales. Preserve all three optical components and FP32 accumulation. Bound the expected benefit using the Decoded and Packed timings separately. The data do not justify a universal three-byte assumption.
4. **Keep global dependencies in performance predictions.** Track per-warp completion time, reduction traffic, barriers and the CPU check every four rounds. Compare an on-device convergence decision with the measured batched baseline before adding a grid synchronization primitive. For small scenes there is little room for L2 capacity alone to help.
5. **Defer dense MMA hardware for this mapping.** First test row permutation, local remapping and multiple independent fields. Charge empty tile slots, 2:4 padding, invalid-group fallback and the extra vector work needed to feed a matrix engine. A general sparse gather plus reduction unit is a more directly testable proposal.

## Reproduction and gates

Use a Vulkan 1.3 SDK with glslc, spirv-val and the Khronos validation layer. Select the NVIDIA ICD, verify that physical device index 1 is the assigned RTX 3090, and make the SDK's explicit layer directory discoverable. The executable rejects other device indices. The measured release build used GCC 11, OpenMP with 12 threads for scene construction and six threads for the capacity sweep. All file paths below are relative to the project root.

```sh
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_WITH_VULKAN=ON
cmake --build cpp/out/build --target vk_hw_bottleneck_solve -j8
python3 tools/backend_includes.py

export OMP_NUM_THREADS=12
export NODEVICE_SELECT=1
cpp/out/build/vk_hw_bottleneck_solve --device 1 --n 8 --K 4 \
  enclosure blog_spheres three_rooms two_lamps workshop arcade reading_room

VK_LOADER_DEBUG=layer VK_LAYER_VALIDATE_SYNC=1 \
VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT \
  cpp/out/build/vk_hw_bottleneck_solve --device 1 --n 4 --K 2 enclosure --sync-validation
```

The CMake shader rule applies `glslc --target-env=vulkan1.3 -O` and `spirv-val --target-env vulkan1.3`. For the MMA check, disassemble each `cpp/out/build/shaders/solve*.comp.spv` with `spirv-dis` and search for `CooperativeMatrix`, `OpMatrixTimes` and `MatrixMulAdd`.

The output records exact counts as `matrix`, `shape`, `bytes`, `tiles`, `length`, `warp`, `trace`, `cache`, `delta`, `slice` and `packed` lines. Each `cache` record in stdout includes the 24 individual hit percentages and steady totals over 20 rounds. Each `time` line includes total logical bytes, median, quartiles and effective GB/s. `precision` prints fractions before conversion to percent. The `sum` lines are finite-output diagnostics for independent controls, with no expectation of matching physical fields for synthetic streams.

| Check | Result |
|---|---|
| Target and dependencies with `-Wall -Wextra -Wpedantic` | Zero compiler warnings |
| All 25 GLSL 460 sources | Independently compiled with `glslc --target-env=vulkan1.3 -O`, passed `spirv-val --target-env vulkan1.3`, byte-identical to target shader outputs |
| Backend layering | 368 files, 8,535 includes followed, zero violations |
| Small Enclosure run | Loader inserted `VK_LAYER_KHRONOS_validation` at instance and device, loaded and unloaded `libVkLayer_khronos_validation.so`. Zero validation errors, synchronization hazards or object leaks |
| Separate validation negative control | Two overlapping `vkCmdFillBuffer` calls recorded without a barrier raised `SYNC-HAZARD-WRITE-AFTER-WRITE`. That command buffer was discarded without submission. |
| Field checks | Seven scenes, no NaN/Inf in checked weights or fields, zero restored FP32 field difference, lossless reconstructed column addresses |
| Repeatability | All recorded structural counts, cache results and precision errors agreed with an independent analysis run. Frequencies and timings are free to vary. |

## Appendix A. Gather details by matrix and bucket

The last number in the first column is lanes per row. Absent buckets contain no work. The denominators and units are those of Section 2. Differences between stored nnz and the structural counts in Section 4 reflect the work the shaders actually execute.

| Scene · matrix · lanes | nnz | Steps | S | Ideal S | S × | L | Ideal L | L × | RGB S % | RGB L % | Lanes % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enclosure F 1 | 54,032 | 1,698 | 16.81 | 15.91 | 1.057 | 14.92 | 3.98 | 3.746 | 40.03 | 11.28 | 99.44 |
| Enclosure F 8 | 16,976 | 568 | 24.33 | 14.96 | 1.626 | 17.21 | 3.79 | 4.545 | 45.46 | 16.06 | 93.40 |
| Enclosure H 1 | 70,955 | 2,235 | 22.79 | 15.87 | 1.436 | 17.88 | 3.98 | 4.495 | 43.29 | 13.80 | 99.21 |
| Enclosure H 8 | 503,202 | 17,137 | 24.30 | 14.68 | 1.655 | 21.03 | 3.72 | 5.657 | 41.41 | 11.96 | 91.76 |
| Enclosure H 32 | 157,611 | 5,282 | 27.98 | 14.95 | 1.871 | 26.17 | 3.79 | 6.910 | 39.99 | 10.69 | 93.25 |
| Enclosure G 1 | 5,839 | 190 | 27.56 | 15.38 | 1.792 | 25.97 | 3.90 | 6.660 | 38.25 | 10.15 | 96.04 |
| Enclosure G 8 | 2,873 | 108 | 25.36 | 13.35 | 1.899 | 23.43 | 3.43 | 6.838 | 38.87 | 10.52 | 83.13 |
| Blog spheres F 1 | 165,027 | 5,179 | 25.08 | 15.93 | 1.574 | 22.97 | 3.99 | 5.762 | 38.62 | 10.54 | 99.58 |
| Blog spheres F 8 | 342,937 | 11,553 | 13.38 | 14.84 | 0.901 | 11.65 | 3.75 | 3.105 | 41.00 | 11.77 | 92.76 |
| Blog spheres H 1 | 107,822 | 3,390 | 17.32 | 15.90 | 1.089 | 13.20 | 3.98 | 3.317 | 45.39 | 14.89 | 99.39 |
| Blog spheres H 8 | 677,682 | 22,960 | 23.72 | 14.76 | 1.607 | 21.30 | 3.73 | 5.706 | 40.79 | 11.35 | 92.24 |
| Blog spheres H 32 | 399,553 | 13,366 | 27.98 | 14.98 | 1.868 | 26.13 | 3.79 | 6.886 | 40.06 | 10.73 | 93.42 |
| Blog spheres G 1 | 19,877 | 645 | 9.84 | 15.43 | 0.638 | 9.58 | 3.88 | 2.468 | 37.84 | 9.72 | 96.30 |
| Blog spheres G 8 | 27,078 | 934 | 24.09 | 14.52 | 1.660 | 22.43 | 3.68 | 6.091 | 38.72 | 10.40 | 90.60 |
| Blog spheres G 32 | 132,722 | 4,294 | 29.36 | 15.47 | 1.898 | 25.01 | 3.89 | 6.424 | 39.48 | 11.59 | 96.59 |
| Workshop F 1 | 1,629,416 | 50,938 | 12.09 | 15.99 | 0.756 | 10.55 | 4.00 | 2.638 | 40.05 | 11.47 | 99.96 |
| Workshop F 8 | 5,227,019 | 176,522 | 10.26 | 14.81 | 0.693 | 8.57 | 3.74 | 2.289 | 41.21 | 12.34 | 92.53 |
| Workshop F 32 | 493,908 | 17,472 | 27.95 | 14.18 | 1.971 | 26.44 | 3.62 | 7.295 | 37.93 | 10.02 | 88.34 |
| Workshop H 1 | 365,197 | 11,431 | 15.65 | 15.97 | 0.979 | 11.40 | 4.00 | 2.853 | 47.14 | 16.18 | 99.84 |
| Workshop H 8 | 1,646,727 | 55,674 | 21.97 | 14.79 | 1.485 | 20.40 | 3.74 | 5.456 | 40.04 | 10.78 | 92.43 |
| Workshop H 32 | 2,186,105 | 71,674 | 29.35 | 15.27 | 1.922 | 28.20 | 3.85 | 7.319 | 38.96 | 10.14 | 95.31 |
| Workshop G 1 | 452,490 | 14,159 | 5.25 | 15.98 | 0.329 | 5.08 | 4.00 | 1.272 | 37.96 | 9.81 | 99.87 |
| Workshop G 8 | 1,825,652 | 61,530 | 9.71 | 14.84 | 0.654 | 9.15 | 3.75 | 2.440 | 38.30 | 10.16 | 92.72 |
| Workshop G 32 | 8,572,023 | 272,507 | 29.29 | 15.74 | 1.861 | 23.40 | 3.95 | 5.930 | 40.27 | 12.60 | 98.30 |
| Three rooms F 1 | 23,040 | 728 | 16.36 | 15.82 | 1.034 | 16.33 | 3.96 | 4.129 | 38.53 | 9.65 | 98.90 |
| Three rooms H 1 | 50,606 | 1,590 | 21.70 | 15.92 | 1.363 | 16.81 | 3.99 | 4.213 | 43.63 | 14.08 | 99.46 |
| Three rooms H 8 | 208,450 | 7,137 | 24.75 | 14.61 | 1.694 | 21.15 | 3.70 | 5.716 | 41.48 | 12.14 | 91.27 |
| Three rooms H 32 | 34,266 | 1,194 | 25.38 | 14.39 | 1.764 | 22.12 | 3.67 | 6.023 | 42.40 | 12.16 | 89.68 |
| Three rooms G 1 | 1,762 | 63 | 16.59 | 14.05 | 1.181 | 11.79 | 3.62 | 3.259 | 43.39 | 15.25 | 87.40 |
| Two lamps F 1 | 11,392 | 370 | 15.91 | 15.39 | 1.033 | 15.86 | 3.87 | 4.098 | 38.46 | 9.64 | 96.22 |
| Two lamps H 1 | 17,989 | 573 | 25.21 | 15.72 | 1.604 | 20.49 | 3.94 | 5.194 | 43.99 | 13.54 | 98.11 |
| Two lamps H 8 | 192,325 | 6,527 | 25.15 | 14.74 | 1.706 | 21.26 | 3.73 | 5.700 | 42.07 | 12.44 | 92.08 |
| Two lamps H 32 | 7,471 | 270 | 24.43 | 13.89 | 1.759 | 21.26 | 3.55 | 5.993 | 42.47 | 12.20 | 86.47 |
| Two lamps G 1 | 1,340 | 43 | 20.44 | 15.63 | 1.308 | 16.44 | 3.93 | 4.183 | 41.08 | 12.77 | 97.38 |
| Reading room F 1 | 10,490,447 | 327,843 | 4.79 | 16.00 | 0.300 | 3.99 | 4.00 | 0.998 | 43.70 | 13.12 | 99.99 |
| Reading room F 8 | 5,100,623 | 168,878 | 8.69 | 15.10 | 0.576 | 7.27 | 3.81 | 1.911 | 42.04 | 12.56 | 94.38 |
| Reading room F 32 | 588,634 | 20,930 | 27.79 | 14.12 | 1.968 | 26.15 | 3.61 | 7.243 | 37.95 | 10.08 | 87.89 |
| Reading room H 1 | 1,323,729 | 41,382 | 19.34 | 15.99 | 1.209 | 13.31 | 4.00 | 3.328 | 50.35 | 18.29 | 99.96 |
| Reading room H 8 | 3,836,126 | 130,524 | 23.09 | 14.70 | 1.571 | 21.20 | 3.72 | 5.700 | 40.55 | 11.04 | 91.84 |
| Reading room H 32 | 4,321,600 | 141,601 | 29.36 | 15.28 | 1.921 | 28.15 | 3.86 | 7.302 | 38.98 | 10.16 | 95.37 |
| Reading room G 1 | 683,526 | 21,372 | 4.11 | 15.99 | 0.257 | 4.03 | 4.00 | 1.009 | 37.70 | 9.59 | 99.94 |
| Reading room G 8 | 3,861,200 | 128,196 | 8.89 | 15.06 | 0.590 | 7.70 | 3.80 | 2.028 | 38.94 | 11.24 | 94.12 |
| Reading room G 32 | 3,744,314 | 122,769 | 27.68 | 15.27 | 1.813 | 20.08 | 3.85 | 5.217 | 41.32 | 14.24 | 95.31 |
| Arcade F 1 | 1,025,280 | 32,060 | 8.22 | 15.99 | 0.514 | 7.12 | 4.00 | 1.781 | 41.10 | 11.87 | 99.94 |
| Arcade F 8 | 3,042,374 | 102,592 | 7.64 | 14.83 | 0.515 | 5.36 | 3.75 | 1.429 | 45.06 | 16.06 | 92.67 |
| Arcade F 32 | 241,968 | 8,960 | 25.13 | 13.54 | 1.855 | 17.49 | 3.46 | 5.055 | 40.30 | 14.48 | 84.39 |
| Arcade H 1 | 238,107 | 7,451 | 18.10 | 15.98 | 1.133 | 13.99 | 4.00 | 3.502 | 45.76 | 14.80 | 99.86 |
| Arcade H 8 | 1,127,945 | 37,716 | 24.86 | 14.95 | 1.662 | 23.27 | 3.78 | 6.164 | 39.92 | 10.66 | 93.46 |
| Arcade H 32 | 1,961,554 | 65,225 | 28.94 | 15.07 | 1.921 | 27.92 | 3.81 | 7.325 | 38.97 | 10.10 | 93.98 |
| Arcade G 1 | 447,169 | 13,993 | 3.75 | 15.98 | 0.235 | 3.62 | 4.00 | 0.906 | 37.94 | 9.84 | 99.86 |
| Arcade G 8 | 610,560 | 21,639 | 8.50 | 14.11 | 0.603 | 7.92 | 3.59 | 2.208 | 38.49 | 10.33 | 88.17 |
| Arcade G 32 | 1,191,078 | 38,415 | 28.44 | 15.52 | 1.833 | 22.16 | 3.90 | 5.680 | 40.88 | 13.12 | 96.89 |

## Appendix B. Timing dispersion

Each cell is p25–p75 in GPU ms, the sixth and sixteenth sorted values out of 21. Group A follows FP32, FP16, Stream and Large copy. Group B follows CSR, Sequential, Packed and Decoded. Group C follows Slice full, Slice resident, 24 submits, Batched and Fused. The intervals describe observed variation within a run and are not confidence intervals.

| Scene · group | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Enclosure A | 1.6131–1.6156 | 1.5297–1.5325 | 1.1637–1.1654 | 10.2506–10.2561 | — |
| Enclosure B | 1.4828–1.4966 | 1.2718–1.2744 | 1.1381–1.1459 | 1.3359–1.3445 | — |
| Enclosure C | 1.1069–1.1172 | 1.0185–1.0251 | 0.3888–0.3899 | 0.1700–0.1707 | 0.0737–0.0742 |
| Blog spheres A | 2.4493–2.4619 | 2.2208–2.2284 | 2.1157–2.1192 | 9.9750–10.2520 | — |
| Blog spheres B | 2.1546–2.1725 | 2.0582–2.0660 | 2.2346–2.2455 | 2.3988–2.4077 | — |
| Blog spheres C | 1.8029–1.8142 | 1.2766–1.2869 | 0.7462–0.7479 | 0.3887–0.3901 | 0.1196–0.1200 |
| Workshop A | 17.3295–18.1531 | 13.3161–13.3413 | 19.0091–19.0176 | 9.9739–9.9788 | — |
| Workshop B | 16.7660–16.7947 | 22.0716–22.1168 | 11.6056–11.6284 | 14.6753–14.7128 | — |
| Workshop C | 13.7739–13.7802 | 7.2187–7.2238 | 0.8213–0.8228 | 0.6010–0.6021 | 0.5046–0.5056 |
| Three rooms A | 1.4268–1.4284 | 1.3325–1.3345 | 0.8585–0.8600 | 9.9744–9.9788 | — |
| Three rooms B | 1.3489–1.3595 | 1.2380–1.2415 | 1.2292–1.2366 | 1.3669–1.3749 | — |
| Three rooms C | 1.2524–1.2596 | 1.2088–1.2176 | 0.3319–0.3340 | 0.1314–0.1318 | 0.0401–0.0408 |
| Two lamps A | 0.5960–0.5970 | 0.4959–0.5476 | 0.2852–0.2859 | 9.9708–9.9749 | — |
| Two lamps B | 0.5646–0.5661 | 0.5049–0.5066 | 0.5719–0.5736 | 0.5883–0.5890 | — |
| Two lamps C | 0.6276–0.6283 | 0.6043–0.6061 | 0.3226–0.3238 | 0.1212–0.1228 | 0.0313–0.0320 |
| Reading room A | 21.7953–21.8258 | 17.7243–17.7441 | 22.1813–22.1845 | 9.9722–9.9759 | — |
| Reading room B | 27.0540–27.0859 | 32.1773–32.2090 | 12.2274–12.3166 | 18.5875–18.6751 | — |
| Reading room C | 12.9055–13.1187 | 7.7481–7.8080 | 2.1958–2.1992 | 1.9940–1.9962 | 1.8993–1.9005 |
| Arcade A | 6.8133–6.9879 | 5.3379–5.3519 | 7.1994–7.2033 | 9.9637–9.9691 | — |
| Arcade B | 5.8578–5.8779 | 7.5351–7.5564 | 3.7754–3.7855 | 4.4374–4.4448 | — |
| Arcade C | 4.7848–4.7879 | 2.8957–2.9190 | 0.6261–0.6285 | 0.4049–0.4064 | 0.3100–0.3107 |
