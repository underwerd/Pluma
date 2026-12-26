# GPU synthesis of formula operators and visibility of gaze sources

The two services are opt-in. The implementation lives in `bolt_vulkan_opsynth`, exercised by `vk_operator_synth_check`. The benchmark keeps the original P4 ray tracer available on its own and keeps the existing renderer unchanged. All measurements used GPU index 0, a GeForce RTX 3090, and a shared Xeon Gold 5218 host. Times are wall milliseconds unless marked as GPU timestamps. Smaller times are better.

## CPU measurements before implementation

I profiled the unmodified algorithms at revision `2779b640` first. Temporary copies under the ignored build tree added scoped C++ steady-clock timers to `formula_tau.cpp`, `sources.cpp`, `connections.cpp`, `light_line.cpp` and `narrow_lines.cpp`. I linked those objects before the original Release archives. The timers and traces are excluded from the repository. Single-thread execution with `OMP_NUM_THREADS=1` made the per-call measurements additive within a level and deferred the asynchronous source work. This run included timer overhead, including a clock read on each side of the short calls, and concurrent machine load. Use the separate uninstrumented measurements below for speedups. For a repeat of the profiler, use the timer boundaries described in each table, sum elapsed times and call counts by bucket, then reset after preparation and after each view. Compile the instrumented copies with `-O3 -DNDEBUG -DBOLT_REAL=float -DBOLT_RASTER_CONSTRUCTION=0 -std=c++20 -fsingle-precision-constant -ffp-contract=off -fopenmp` and the same include directories as the corresponding CMake targets.

I used the same scenes, camera, stream and lattice as the release runs. Each operator build used an independent unified scene and a fresh assembly. For this profile the gaze worlds used the CPU throughout. No source time from an earlier GPU path is in this table.

### Operator construction

The setup timer starts at the beginning of `compute_tau`. The next boundaries are the entry and state `in_order` calls, the combined triple vector, sorting, slot graph construction and initialization of `tau.matrix_x`. The last interval includes the remaining material tables, first rays and numerical checks. The total across all calls includes adaptive rebuilds. The rest of preparation includes work outside these timers and destruction after the result is built.

| Scene | Prepare | Tau | Setup | Entry | State | Transfer | Sort & fold | Graph & balance | B & checks | Outside |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 2,124.87 | 1,757.27 | 40.37 | 392.67 | 22.08 | 5.05 | 46.55 | 1,231.96 | 18.59 | 367.60 |
| blog_spheres | 12,470.18 | 10,460.02 | 146.45 | 3,931.71 | 1,040.72 | 93.85 | 186.68 | 4,949.08 | 111.54 | 2,010.16 |
| workshop | 103,315.57 | 96,952.45 | 816.18 | 44,934.67 | 22,695.04 | 2,595.24 | 1,166.69 | 22,781.52 | 1,963.12 | 6,363.12 |

These nested timers overlap the rows above. The walk includes arrivals. Primary response is the first `respond_by_scale` call. The projection interval starts immediately afterward and includes the shifted check. The event column times `lines.rays.answer` inside event lookup. Collector time measures `Collector::take`. The all-hits timer encloses only the tree call after the exit distance is known.

| Scene | Walk | All hits | Arrival | Event | Primary law | Projection & checks | Shift | Take |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 149.53 | 132.86 | 22.56 | 0.00 | 0.00 | 0.00 | 0.00 | 14.85 |
| blog_spheres | 3,712.63 | 677.30 | 2,617.85 | 1,045.83 | 1,489.95 | 519.84 | 182.49 | 213.00 |
| workshop | 53,901.37 | 4,964.52 | 45,093.14 | 8,017.84 | 28,605.95 | 11,791.57 | 3,436.60 | 5,049.25 |

On workshop the primary law took 29.51% of timed Tau work, another 3.54% went to the shifted check, 5.12% went to all-hits and 23.50% went to the graph, balancing and hand-out interval. On enclosure the uniform sides bypassed the primary law and that last interval took 70.11%. Those measurements motivated both the material shader and the reciprocal-row work.

### Gaze sources

Each row is one view of the all-CPU world. The first four columns after the view are the frame's own stage counters. Near, seen, looked, connected and narrow time the `NearLamps` construction and the corresponding `Laying` calls, including repeated entry-source calls. With one thread, `lit_region.cpp` runs the deferred work when it gets the result after region growth. The small remainder includes merging and correction of changed pieces.

| Scene & view | Measure | Region | Sources | Light | Near | Seen | Looked | Connected | Narrow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure 0 | 3,081.73 | 1,130.22 | 1,094.20 | 272.75 | 8.03 | 15.26 | 21.38 | 1,048.96 | 0.00 |
| enclosure 1 | 138.00 | 494.81 | 896.91 | 255.35 | 6.70 | 12.94 | 17.81 | 858.89 | 0.00 |
| blog_spheres 0 | 14,437.58 | 5,114.66 | 9,624.85 | 360.70 | 5.56 | 6.18 | 0.04 | 9,612.25 | 0.00 |
| blog_spheres 1 | 895.34 | 5,056.88 | 7,023.51 | 288.96 | 5.99 | 6.55 | 0.04 | 7,010.09 | 0.00 |
| workshop 0 | 200,535.30 | 36,551.70 | 38,301.06 | 1,430.59 | 30.80 | 30.40 | 7,061.99 | 9,452.35 | 21,720.66 |
| workshop 1 | 3,786.31 | 25,764.50 | 48,131.62 | 1,520.32 | 44.58 | 29.75 | 6,964.64 | 11,295.86 | 29,793.05 |

In `Connector::draw`, the way includes face or piece solid angles, polygon selection, point sampling and radiance. The first-region column times the `brings` or `brings_sky` decision including coplanar lookup and the first-region traversal where required. The segment column times `segment_transmittance`. The last three timings nest inside `Laying::narrow` and include entry, the cell's ray answer, and the whole light-line follow. A call can visit several cells.

| Scene & view | Draw selection | Way | Leaving | First region | Segment | Remainder | Enter next | Ray answer | Follow |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure 0 | 120.55 | 526.70 | 48.68 | 250.53 | 42.39 | 3.85 | 0.00 | 0.00 | 0.00 |
| enclosure 1 | 99.22 | 411.75 | 44.85 | 211.17 | 34.93 | 3.20 | 0.00 | 0.00 | 0.00 |
| blog_spheres 0 | 157.82 | 7,803.89 | 58.87 | 416.02 | 908.46 | 34.14 | 0.00 | 0.00 | 0.00 |
| blog_spheres 1 | 117.24 | 5,607.35 | 49.34 | 320.93 | 689.59 | 27.99 | 0.00 | 0.00 | 0.00 |
| workshop 0 | 312.94 | 6,021.60 | 80.23 | 920.72 | 1,625.61 | 120.26 | 211.31 | 6,685.52 | 14,410.74 |
| workshop 1 | 432.74 | 7,327.67 | 97.08 | 1,054.26 | 1,756.43 | 66.16 | 228.07 | 9,417.52 | 19,308.92 |

The draw timer reached the way calculation 410,278, 427,916 and 508,466 times on view 0 of enclosure, blog_spheres and workshop respectively. The direct visibility work is in `connections.cpp`. On blog_spheres, selecting a way was the largest cost. On workshop, following the narrow lines and asking the cell for its response were much costlier than entering the next region. The change accelerates the first spatial query for a connection. It leaves keyed material continuation, narrow-line branching, secondary chords and emission sampling on the host.

## Interfaces and numerical contract

### Operator service

Include `bolt/vulkan/operator_synth_gpu.hpp`. Construct one `bolt::vk::ScopedFormulaTauSynthGpu(ctx, scene, gpu)` around the call to `prepare_operators`. Read `stats()` before destruction. Keep the context, scene and upload alive until all workers have returned. The scope owns the existing `ScopedFormulaTauGpu` registration. Use the original P4 scope separately to run traversal alone. One active registration is visible to all worker threads. Synchronization on the synthesis service serializes its command pool with P4 traversal.

1. P4 enumerates ordered intersections with compute ray queries against `GpuScene::scene_tlas`. The host still performs geometric clipping, crossing orientation, gap construction, handle creation and denominator bookkeeping. A batch covers up to 8,192 collectors. A `detail::TauSample` retains the state and patch, piece and side, adaptive gap, position, weight, entry flag, original arrival ordinal, handle and line count.
2. `TauSynth::project` handles up to 32,768 arrivals per submission. `cell_tau_synth.comp` uses `material_eval.glsl`, the repository's `keyed_rng.glsl`, and the uploaded material and roughness tables. It evaluates the primary Lambert, mirror and metallic-roughness response, splits wide and narrow lobes, normalizes each channel to its budget and projects onto up to 16 squares per lobe. It sums the samples in lattice order. The host reconstructs the event's viewer, samples textures at the handle point and obtains the law normal for mapped or smooth pieces. The original shifted-lattice and conservation checks run during ordered replay. CPU code retains the adaptive weights, sparse placement and final assembly of F and B.
3. `TauSynth::reduce` receives pairs sorted by source and destination. One invocation per equal-key run in `p56_w2_segments.comp` sums weights and the five moment components and writes the next offset. Adaptive copies retain individual gap identities. The shader uses no floating-point atomics. Small lists below 4,096 items and buffers larger than 64 MiB keep the reference fold.
4. `p56_w2_balance.comp` advances reciprocal log rows between doubling checkpoints beginning after sweep 16. The short adaptive look, row residual, least-loss choice and stopping decisions stay on CPU. Range reduction and double-precision polynomials round each exp or log result to binary32 before updating a row. Native shader exp/log changed the winning checkpoint in one small-case workshop cell and produced a block error above the gate. The host retries a refused chunk, and restarts the cell balance on CPU if component losses are within eight float epsilons times component measure and a normalized edge differs by more than `1e-5`. Dispatched sweep counts include work subsequently replayed.
5. Reports, higher order, absent law or triangle capability, participating media, transmission, partial opacity, coats, unsupported lattice sizes and missing required device features keep CPU synthesis. The service supports `K <= 4`, `1 <= l_u <= 4` and the default roughness floor. A null projection invokes the original law for that event. Examples include ambiguous tangent frames, grazing angles, bin edges, unstable lobe splits, unsupported handle encodings and textured uniform sides. Very small batches stay on CPU. P4 can still handle the geometric trace of a cell that requires a CPU law. A medium with nonzero extinction also disables the P4 trace.

### Source service

Include `bolt/vulkan/gaze_sources_gpu.hpp`. For a static carrier use the same context and upload as the existing `GazeGpu live`. The audit flag requests independent CPU comparison for every accepted GPU result.

```cpp
bolt::vk::GazeSourcesGpu sources(ctx, gpu, carrier, audit);
counts.hooks = sources.begin_view(live.begin_view());
auto frame = bolt::gaze::solve_from(world, camera, counts);
auto visibility = sources.stats();
```

The hook must outlive the view including the beside world. `begin_view` resets counters and composes the live hooks. Pass a null base for source queries alone. The callback is pure backend code at the interface, `Hooks::source_regions(const Carrier&, std::span<SourceRay>)`. Each record contains a world origin, skipped cell, direction and first cell initialized to `SourceRay::RETRY`. No backend file includes a concrete accelerator or a frontend type.

* The caller gathers at most 128 blocks of 1,024 draws. An asked piece with no field row cannot receive a near or sky draw by this route. The batched path can discard that draw after recording the lamp's by-lines flag. This early rejection contributes to the measured speedup.
* `gaze_sources_vis.comp` uses a compute-stage `rayQueryEXT` against `region_tlas`. It checks the candidate with the actual carrier planes, including the positive chord condition, using explicit rounded quotients. A unique agreed cell is accepted. Ties, misses and disagreements request keyed CPU traversal. Coplanar neighbours take precedence on the host. For a non-near region lamp the brings decision is unconditional, so the query uses the rounded segment direction. A direct hit on a face lamp can then use the starting cell's transmission. Other cases keep the full transmission routine.
* The code resumes the original draw order and compensated sums. Region growth can continue while a beside world is preparing sources. The composition serializes the live look callback and the source callback when they use the same Vulkan command pool. Unavailable acceleration leaves the ordinary source loop intact.

## Release measurements

The final comparison uses three consecutive invocations with six OpenMP threads, passive waiting, validation and auditing off, and stream 11. Values in the main tables are per-column medians. A speedup divides the corresponding median baseline by the median accelerated time. Individual trials appear below. The order was fixed, so warm system caches may favor later paths. Shader clocks, shared CPU activity and other GPU allocations varied. An independent shader rebuild overlapped the start of the first run and low-priority CPU tests overlapped parts of the runs. The GPU was not reserved exclusively.

| Trial | Sample | One-minute host load | GPU busy | Free MiB |
| --- | --- | --- | --- | --- |
| 1 | before | 39.99 | 0% | 24,121 |
| 1 | after | 49.18 | 1% | 21,527 |
| 2 | before | 49.01 | 2% | 21,439 |
| 2 | after | 39.91 | 8% | 21,099 |
| 3 | before | 39.91 | 8% | 21,099 |
| 3 | after | 42.52 | 8% | 21,099 |

### Option 1

Each build has its own unified cells, carrier and channels, and starts from the same empty assembly. The timer covers `prepare_operators` including staging, GPU waits and fallback. It excludes scene creation, assembly, scene upload, pipeline creation, parity checks and solving. The configuration uses `n=8, K=4`, an 8 by 8 assembly, `l_p=l_d=1`, `l_u=4`, order zero, direction tent enabled, sharing as needed, no hand-on and the scene albedo walk limit.

| Scene | CPU | P4 | Synthesis | vs CPU | vs P4 |
| --- | --- | --- | --- | --- | --- |
| enclosure | 1,173.486 | 944.644 | 757.179 | 1.550× | 1.248× |
| blog_spheres | 2,527.073 | 2,191.942 | 1,843.044 | 1.371× | 1.189× |
| workshop | 17,669.508 | 16,646.340 | 13,921.610 | 1.269× | 1.196× |

The next table counts P4 traced rays, successful material projections, the rough subset, per-event retries within submitted batches, input triples and GPU sweep steps. Whole-cell exclusions and very small batches are outside the retry counter. The last four columns are accumulated GPU timestamp intervals in milliseconds. They exclude host bookkeeping and are not the wall-time savings.

| Scene | Rays | Projected | Rough | Retries | Triples | Sweeps | Trace | Laws | Pairs | Balance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 56,648 | 110,288 | 0 | 0 | 374,572 | 4,240 | 1.778 | 3.334 | 2.434 | 192.290 |
| blog_spheres | 253,476 | 251,050 | 60,651 | 1,391 | 703,432 | 3,520 | 7.404 | 18.231 | 5.002 | 114.237 |
| workshop | 1,662,418 | 1,058,641 | 992,425 | 104,359 | 3,194,094 | 6,784 | 45.755 | 198.262 | 19.447 | 303.611 |

I checked sparse block endpoints, ordered rows, columns, group offsets, private sets and first-ray presence. For nonzero references, each relative L2 is `sqrt(sum((test - ref)^2) / sum(ref^2))` over RGB components. A zero reference uses the absolute L2. Block totals include first rays. `max block` is the largest relative error of an individual sparse block. `F*x` uses a deterministic vector with seed 11. Both GPU solves use identical physical sources and exit relation. The first comparison varies only the operator. The second uses the independent CPU solve as reference. The table gives maximum errors across all trials. The hard limits for aggregate blocks, action, both solutions and combined fields are strictly below `1e-4`. P4's blocks and action were exact. There were zero non-finite field values.

| Scene | Nonzeros | Max block | Block L2 | F times x | GPU u | u vs CPU solve | Fields |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure | 98,084 | 3.489e-06 | 1.172e-06 | 2.917e-07 | 9.262e-10 | 2.282e-08 | 6.253e-09 |
| blog_spheres | 569,422 | 1.188e-06 | 5.608e-07 | 1.608e-07 | 4.899e-08 | 8.161e-08 | 8.296e-08 |
| workshop | 7,512,991 | 2.817e-06 | 4.295e-07 | 2.445e-07 | 7.68e-08 | 9.648e-08 | 9.609e-08 |

### Option 2

The two fresh worlds use the same existing GPU region and light hooks. This isolates the incremental source change. The earlier CPU-only profile used a different region path and recorded two more tested connections in each workshop view. The exact comparison here holds region and light fixed. Only the second adds source acceleration. Each world keeps its asset store across the two views. The first view uses the scene camera at 320 by 180. The second translates the eye 0.05 along camera right. Both use the fast gaze settings, history, 256 further lines, private places and two still waves. The frame's sources counter starts when region growth ends and includes the remaining wait, changed pieces and line work. It omits any source work already hidden by region growth. The complete solve timer surrounds `gaze::solve_from` and excludes handoff, upload, rasterization and reading.

| Scene & view | CPU sources | GPU sources | Source gain | CPU solve | GPU solve | Solve gain |
| --- | --- | --- | --- | --- | --- | --- |
| enclosure 0 | 153.069 | 72.780 | 2.103× | 1,655.343 | 1,723.986 | 0.960× |
| enclosure 1 | 149.908 | 77.725 | 1.929× | 301.188 | 240.600 | 1.252× |
| blog_spheres 0 | 1,303.240 | 1,460.640 | 0.892× | 5,732.974 | 5,735.195 | 1.000× |
| blog_spheres 1 | 1,149.989 | 1,315.340 | 0.874× | 1,498.771 | 1,717.476 | 0.873× |
| workshop 0 | 4,792.229 | 4,916.379 | 0.975× | 34,646.502 | 35,302.110 | 0.981× |
| workshop 1 | 4,831.074 | 5,069.590 | 0.953× | 5,949.532 | 6,147.850 | 0.968× |

The stage medians below use the same runs and are rounded to whole milliseconds. A frame can overlap work, and per-column medians need not sum to the median wall time.

| Scene & view | Sources path | Measure | Region | Sources | Light |
| --- | --- | --- | --- | --- | --- |
| enclosure 0 | CPU | 963 | 385 | 153 | 77 |
| enclosure 0 | GPU | 923 | 415 | 73 | 72 |
| enclosure 1 | CPU | 39 | 72 | 150 | 40 |
| enclosure 1 | GPU | 47 | 67 | 78 | 36 |
| blog_spheres 0 | CPU | 2,993 | 1,076 | 1,303 | 113 |
| blog_spheres 0 | GPU | 3,177 | 1,046 | 1,461 | 258 |
| blog_spheres 1 | CPU | 154 | 153 | 1,150 | 46 |
| blog_spheres 1 | GPU | 178 | 174 | 1,315 | 61 |
| workshop 0 | CPU | 25,534 | 3,664 | 4,792 | 435 |
| workshop 0 | GPU | 26,023 | 3,895 | 4,916 | 467 |
| workshop 1 | CPU | 515 | 425 | 4,831 | 126 |
| workshop 1 | GPU | 539 | 437 | 5,070 | 115 |

GPU milliseconds below are median visibility dispatch timestamps. The checker requires identical active cells, asked faces and active port keys, connection, line and segment counts, taken and by-lines sets, source arrays and individual history contributions. It compares all stored CellLight input, output, through, private and history arrays. Both worlds feed the same classic render-pass rasterizer and Flight reader at `g=2`, one repetition, with spot culling and light masking disabled. PSNR uses clamped, continuous sRGB, unit peak, and all RGB samples. The guard requires nonzero image energy, finite pixels, PSNR above 80 dB and light error below `1e-4`.

| Scene & view | Cells | Rows | Connections | Queries | Retries | Audited | GPU ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enclosure 0 | 12 | 21,665 | 15,600 | 88,624 | 20,879 | 67,745 | 0.537 |
| enclosure 1 | 12 | 21,665 | 15,590 | 89,148 | 21,385 | 67,763 | 0.531 |
| blog_spheres 0 | 11 | 18,845 | 360,035 | 360,035 | 39,136 | 320,899 | 3.264 |
| blog_spheres 1 | 11 | 18,856 | 358,661 | 358,661 | 39,119 | 319,542 | 1.614 |
| workshop 0 | 36 | 41,596 | 429,768 | 439,267 | 104,636 | 334,631 | 4.555 |
| workshop 1 | 36 | 41,712 | 436,890 | 447,105 | 106,557 | 340,548 | 4.538 |

The audited run verified every accepted first cell and left the other queries to the original traversal. All six views had zero source and CellLight error, zero non-finite values, and infinite sRGB PSNR. I also compared the six pairs of 8-bit PPMs byte for byte and inspected converted PNGs plus three enlarged central crops. The fast settings leave grain near the enclosure shadows and sphere highlights. The workshop pegboard pattern, bench light, stool shadows and shelf were unchanged. These checks isolate the source path. The rendered views use the standard gaze cell builder.

### Individual time samples

Each triple is in invocation order. The rows give enough precision to reconstruct the median comparisons without treating a single busy or idle interval as representative.

| Scene & view | Operation | CPU | P4 or GPU sources | Synthesis |
| --- | --- | --- | --- | --- |
| enclosure | Prepare | 1,173.486 / 1,298.356 / 1,137.327 | 839.733 / 1,011.465 / 944.644 | 885.411 / 757.179 / 677.179 |
| enclosure 0 | Sources | 128.760 / 161.058 / 153.069 | 68.529 / 81.372 / 72.780 | — |
| enclosure 0 | Solve | 1,655.343 / 1,944.918 / 1,558.013 | 1,723.986 / 1,773.673 / 1,438.497 | — |
| enclosure 1 | Sources | 160.956 / 149.908 / 125.402 | 77.725 / 89.628 / 71.147 | — |
| enclosure 1 | Solve | 415.547 / 301.188 / 276.190 | 268.350 / 240.600 / 224.293 | — |
| blog_spheres | Prepare | 2,389.834 / 2,994.191 / 2,527.073 | 2,173.750 / 2,378.570 / 2,191.942 | 1,843.044 / 1,901.534 / 1,759.466 |
| blog_spheres 0 | Sources | 1,303.240 / 1,591.189 / 1,148.455 | 1,402.916 / 1,726.884 / 1,460.640 | — |
| blog_spheres 0 | Solve | 5,732.974 / 6,328.683 / 5,139.964 | 5,632.310 / 6,504.541 / 5,735.195 | — |
| blog_spheres 1 | Sources | 1,149.989 / 1,412.768 / 1,146.398 | 1,259.811 / 1,526.447 / 1,315.340 | — |
| blog_spheres 1 | Solve | 1,495.124 / 1,795.127 / 1,498.771 | 1,599.163 / 2,174.691 / 1,717.476 | — |
| workshop | Prepare | 17,555.424 / 17,669.508 / 17,919.209 | 16,542.710 / 17,353.725 / 16,646.340 | 13,921.610 / 13,876.082 / 15,365.584 |
| workshop 0 | Sources | 5,013.492 / 3,973.576 / 4,792.229 | 5,185.951 / 4,039.841 / 4,916.379 | — |
| workshop 0 | Solve | 34,646.502 / 31,186.050 / 34,814.720 | 36,666.704 / 31,162.849 / 35,302.110 | — |
| workshop 1 | Sources | 4,831.074 / 4,380.733 / 5,222.245 | 5,301.591 / 4,253.212 / 5,069.590 | — |
| workshop 1 | Solve | 5,949.532 / 5,344.387 / 6,293.552 | 6,454.709 / 5,335.694 / 6,147.850 | — |

## Scope and next measurements

The median operator gain over P4 was 1.19–1.25×. The operator goal of a much larger improvement remains open. On workshop the GPU projected about 1.06 million arrivals, including about 992 thousand rough responses, and reduced 3.19 million input triples. Many glass and coated pieces still depend on the CPU. The host still builds the ordered gap ledger and sorts pairs. As a next experiment, measure host packing, response replay and sparse insertion separately before moving more of the ledger.

Keep source acceleration opt-in. On enclosure the no-field rejection and batched first-region queries saved about half the source time. A faster source stage did not consistently make the cold solve faster. On blog_spheres the batch overhead outweighed the visibility savings. On workshop, a substantial share of the time remains in cell answers and narrow-line propagation. The next candidates are batched solid-angle sampling and grouped light-line events with explicit tests for sampling boundaries and continuation order. The present timings give no basis for enabling the source hook globally.

## Reproduction and gates

Use a shell with the Vulkan SDK root set, the SDK tools on PATH, and GCC 11. These commands start at the worktree root. The project glob compiles every GLSL 460 entry point with `glslc --target-env=vulkan1.3 -O` and runs `spirv-val --target-env vulkan1.3`. A separate rebuild and validation matched the build outputs byte for byte for all 28 entry points.

```sh
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-11 \
    -DBOLT_WITH_VULKAN=ON -DBOLT_WITH_OPTIX=OFF -DBOLT_RESEARCH_FP64=OFF -DBOLT_RASTER_CONSTRUCTION=OFF
cmake --build cpp/out/build --target vk_operator_synth_check vk_operator_build_check vk_render_gaze -j8
cmake --build cpp/out/build --target check_scaled_tables check_slit check_turned_light check_turned_solve -j8
python3 tools/backend_includes.py
export OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE
ctest --test-dir cpp/out/build --output-on-failure
cd cpp
out/build/vk_operator_synth_check --device 0 --n 8 --K 4 --out out/w2/release8
out/build/vk_operator_synth_check --device 0 --n 8 --K 4
out/build/vk_operator_synth_check --device 0 --n 8 --K 4
```

The checker also accepts `--operator-only`, `--gaze-only` and explicit scene names. The following commands exercise the validation paths. The audit option checks the P4-only run against the CPU tree and GPU source results against the carrier. The synthesis path is compared at the sparse, action and solve boundaries. The loader logs the deliberately disabled Mesa device-selection layer. It also logs the loading and unloading of `libVkLayer_khronos_validation.so`. The layer status explicitly lists `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` in current enables.

```sh
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select VK_LOADER_DEBUG=layer
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_VALIDATE_SYNC=1 VK_LAYER_REPORT_FLAGS=error,warn,info
export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
out/build/vk_operator_synth_check --device 0 --validation --audit --n 4 --K 2 --out out/w2/val4
out/build/vk_operator_synth_check --device 0 --validation --audit --n 8 --K 4 --gaze-only --out out/w2/flight8
out/build/vk_operator_synth_check --device 0 --validation --operator-only --n 4 --K 2 cell_medium glass_ball_in_fog
out/build/vk_operator_synth_check --device 0 --validation --audit --operator-only --n 2 --K 5 enclosure
out/build/vk_operator_build_check --device 0 --validation --audit --n 4 --K 2 enclosure blog_spheres workshop
out/build/vk_render_gaze --device 0 --validation --quality fast --n 4 --K 2 --out out/w2/legacy7 \
    enclosure 160 90 --then-cam 0.25,1.2,1.6,0.0,1.0,-1.0,55
```

* The Release builds produced zero compiler warnings with `-Wall -Wextra -Wpedantic` and the Vulkan target's project settings. The backend dependency walker reported 368 files, 8,535 followed includes and zero violations.
* The combined small-lattice validation passed all three scenes. The traversal baseline audited 189,819 rays. The largest aggregate block, action and solution errors were `4.835e-7`, `2.660e-7` and `1.616e-8`. Both source views passed in each scene. At the larger lattice the separate source audit checked 1,451,128 accepted region queries. The validation logs contained zero errors, synchronization hazards and leaked-object reports.
* The `cell_medium` and `glass_ball_in_fog` tests retained CPU medium handling. Their whole-scene block errors were `2.547e-7` and `2.448e-7` respectively, with solution errors below `1e-8`. Other opaque cells still used the accelerator. In the unsupported K=5 enclosure test the service projected zero events, reduced zero segments and performed zero GPU sweeps. P4 traced 5,528 rays and the block, action and GPU solution differences were all exactly zero.
* The legacy operator check passed all three scenes including its segment cases. The two-view legacy gaze render completed with zero NaN, Inf and negative pixels. All four CTest regressions passed, covering scaled tables, slit, turned light and turned solve.
