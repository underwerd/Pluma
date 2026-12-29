# Pluma on Vulkan

A camera move changes the first surface a pixel sees. It leaves the transfer law of a
glass bottle alone. A lamp gain changes the energy sent through the bottle. It too
leaves that law alone. These two observations determine what the renderer keeps on the
device, what it solves again and what it reads for each view.

[Architecture](architecture.md) describes the cell boundary. [Implementation, sections
5–7](implementation.md) specifies the field and the read. This page follows the
buffers through the Vulkan programs. The [baseline](vulkan_baseline.md) records the
earlier implementations. Measurements below are from the linked RTX 3090 studies.

## The boundary of a build

The original [synthesis hook](p56_w2_opsynth_report.md) accelerated operations
inside a CPU walk. An extension kept the CPU's ordering and replay rules. In
`workshop` the selected records alone amounted to **1,440.49 MiB** of logical
payload, including 671.34 MiB of projection results read back and 473.15 MiB of
deposits sent back. There were 24 excluded whole-cell calls across passes, including
transmission, partial opacity and coat. Relative to the earlier GPU hook, preparation
speedups were 0.965× on `blog_spheres` and 1.068× on `workshop`. These are
shared-machine medians. The archived comparison is available with
`git show 0ab45399:docs/p9_w1_opsynth_fullgpu_report.md`. It counts record sizes,
not PCIe transactions. It matched sparse structure with small nonzero weight errors.

The [batched builder](p9_w2_operator_full_gpu_report.md) moves the boundary to the
whole set of formula cells. The host declares the supports once. The device retains
the crossings, arrival records, reciprocal graph, balancing state and sparse products.
This allows parallel reductions and a different order of tied events. The
[comparison program](../cpp/apps/vulkan/vk_operator_full_check.cpp) and its
[frame driver](../cpp/apps/vulkan/operator_full_frame.hpp) test the resulting physics
and image against a CPU construction with the same GPU solve and read.

| Check | Acceptance for the audited comparison |
| --- | --- |
| Passivity | Maximum per-channel gross sent mass and packed column sum each ≤ 1.0001. Include replaced passage in the gross check. Never repair a column by rescaling it. |
| Validity | Zero NaN, Inf or negative coefficients, fields and linear pixels. Require convergence, nonempty reference energy and patch support. |
| Field | `u_rel_L2` = $\lVert u-u_{\rm ref}\rVert_2/\lVert u_{\rm ref}\rVert_2 < 0.01$ over RGB flux. |
| Image | At 1920 × 1080, peak-one continuous sRGB PSNR ≥ 45 dB before file quantization, after clipping at one. Relative difference of linear RGB sums ≤ 0.005. |
| Vulkan | Verify the loader inserted `VK_LAYER_KHRONOS_validation` and the layer enabled synchronization validation. Require zero errors, hazards and reported leaks through shutdown. |

These gates apply to the static comparison. The hybrid regression compares bytes.
Native Gaze compares two finite estimators and still misses the image target on two
scenes. None of these comparisons measures accuracy against an independent path integral.

## The three products of a scene

**The operators.** A column answers what one unit of input flux can send on. A row
collects all contributions to one destination. `GpuCellAssetTable` holds the local
RGB response $F$ in cell slices. `GpuTransportLinks` holds the scalar hand-over
$H$ from OUT to IN, including empty space, and the RGB relation $G$ for light
continued by lines. A patch's private unknown stores leaving flux inside its cell.
It can feed another private state before any flux reaches the boundary. Where a
line replaces passage, the corresponding share must leave the field operator.

**The solution.** In the interface equation $y=s+MHy$ of the
[formulation](formulation.md), $y$ is leaving light. In the expanded system keep
the private states, and write $H_{\rm ext}$ for the hand-over that also passes them
through. With the relation included, the iteration is
$y^{(t+1)}=s+(F+G)H_{\rm ext}y^{(t)}$. The actual
[solver layout](../cpp/include/bolt/vulkan/operators_gpu.hpp) uses one global
numbering with slots for both sides. Its sparse $H$ writes only IN. During the loop
the identity also carries any relation deposits already in IN.

$$
b=S+(F+G)\,\mathrm{laid\_in},\qquad
x=u+Hu,\qquad u_{\rm next}=b+Fx+Gx .
$$

`solve_reduce.comp` computes the change and prepares both buffers for the next round.
At publication `solve_transport.comp` moves IN deposits into `in_field` together
with $Hu$ and `laid_in`, leaving IN slots of `u` zero. Reusing only published `u`
as the entire iterative state would lose those deposits.

**The read.** [Flight](read_halves.md) looks up *incident* light at a surface.
Dividing leaving light by albedo would fail on a black patch. `OperatorFullGpu::flight`
uses the reciprocal graph to recover pre-material arrival. `GpuFlightField` indexes
patches by cell range, voxel offsets and patch IDs, with triangle fallback.
Each [`GpuPatchField`](../cpp/include/bolt/vulkan/read_gpu.hpp) occupies 112 bytes
and carries a frame, area, radius, irradiance and slopes. A pixel uses visibility,
material response, direct light and sharp continuations as well as this atlas.

### What fits in memory

For `workshop` at `n=8 K=4` the following sizes answer different allocation questions.

| Object | Size and scope |
| --- | --- |
| Legacy FP16 solve | **276.00 MiB** modeled working set, including the vectors touched in the loop. The same [cache study](arch_bottleneck_solve_report.md) gives 422.86 MiB for FP32. |
| Batched builder's repacked solver tables | **346.1084 MiB** for uniform FP16 $F$ plus FP32 $H,G$ in the [serial compression trial](p10_w3_adaptive_k_u8_delta_report.md). $F$ alone occupies 97.2427 MiB. The guarded mixed grid with U8 and Delta16 takes 56.3983 MiB for $F$ and 303.7312 MiB with links. |
| One field vector | 551,713 slots × 3 channels × 4 bytes = **6,620,556 bytes** (6.62 MB, 6.31 MiB) of RGB payload. A shader `vec4` buffer takes **8.42 MiB**. Iterates, RHS and publication buffers are separate allocations. |
| Flight atlas | Depends on patch support and cell grids. The [matched build](p9_w2_operator_full_gpu_report.md) recorded 817 patches. Grid references and triangle data cost additional bytes. |

Across four scenes the optional format saves **37.58–61.81% of $F$**, including row
metadata, against its uniform FP16 control. These figures exclude live build scratch,
acceleration structures, render targets and allocator overhead. The two studies use
different operators and accounting. Their sizes cannot be subtracted to price a change
of precision.

## Option 1. A fixed room and a moving camera

```mermaid
flowchart LR
    C["Scene and unified cells"] --> F["Cell operators F"]
    C --> L["Assembly, lamps, H and G"]
    F --> S["Resident solve"]
    L --> S
    D["Light gains"] --> S
    S --> U["Flux and incident fields"]
    U --> P["Flight patch atlas"]
    V["Camera"] --> R["Classic visibility pass"]
    P --> T["Flight"]
    R --> T
    T --> A["Actor and packed motion"]
    A --> B["SVGF and TAA"]
    R --> I["Optional standalone ReSTIR DI"]
```

The static reader stops at Flight. The hybrid program adds the actor and reconstruction
stages. The two programs share the data model and have different setup paths.

1. **Build once.** In `vk_read_scene --operator-full`, call
   [`OperatorFullGpu::attach`](../cpp/include/bolt/vulkan/operator_full_gpu.hpp)
   before `unified_scene`. The host numbers private states and supplies patch and
   direction supports through `FormulaBatch::bind`. The GPU traces pilot and refined
   lattices, evaluates material response, sorts and folds pairs and balances reciprocal
   proposals by connected component. For proposals $a_{ij},a_{ji}$ and measures
   $\mu_i,\mu_j$, the accepted share is $\min(a_{ij},a_{ji}\mu_j/\mu_i)$.
   Sparse products go straight to row storage and dispatch buckets.
2. **Bind exits once.** With `export_exits=false` a resident build returns only a
   72-byte status to the host at completion. The independent reader exports passage
   and first-ray totals for `lamp_side` and `exit_relation`. `assets(relation)`
   applies the private exit share and lends the table to the solver. Keep the builder
   alive. `pack_solver_matrix` creates an independent table. After raw uses finish,
   `release_build_storage()` invalidates the borrowed table and retains the Flight
   graph. Destroy the independent table with `destroy_cell_assets`.
3. **Solve and read (plus `--gpu-cold` end-to-end static build).** The reader uses an
   all-active FP32 solve. Optional `--gpu-transport` supplies device $H$, while
   `--gpu-cold` ([cold frame report](p12_w1_cold_e2e_gpu_report.md)) replaces BOTH CPU
   empty-space `H` assembly and CPU `lamp_side` / `kept_relation` (`G`) walks with
   `TransportBuilderGpu` and `ColdSourcesGpu` (`cold_trace.comp`, `cold_pack.comp`),
   keeping $H, S, \mathrm{laid\_in}, G$ resident on device directly into the FP32 solver.
   On `workshop` (`n=8 K=4`, 1080p), `--gpu-cold` cuts full cold wall time from
   **118.929 s → 9.185 s (12.95×)** (`sources+G` from `55.71 s → 0.725 s`, **76.8×**)
   at **75.49 dB** sRGB PSNR (`u_rel_L2 = 0.70%`). Host geometric region cutting
   (`4.35 s`) and Flight arrival upload remain on CPU. Unsupported formula settings,
   including media, higher order or $K>4$, fall back to the CPU builder. Inspect `fallback`.
4. **Keep a room live.** [`vk_hybrid_realtime`](../cpp/apps/vulkan/vk_hybrid_realtime.cpp)
   loads a snapshot or prepares a live frame with the existing host operators and
   GPU transport. It builds `GpuU8OperatorAssets`, initializes with 64 rounds and
   attaches Flight. Its row-scaled U8 path is separate from the optional Delta16
   experiment. A view change alone needs new visibility and readout, with no change
   to $F,G,H$. The demo still schedules a fixed update each frame.
5. **Change a gain.** For fixed emitters, update the source terms and warm-start
   `AmortizedSolverGpu`. Two or three rounds of sparse matrix–vector products
   (SpMV) are a frame budget, without a convergence test. The
   [amortized study](p7_w1_amortized_report.md) measured 0.42182 ms per U8 round
   on `workshop` at low load and 1.58251 ms in its busy sweep. The
   [runtime study](p10_w1_o1a_runtime_native_report.md) measured 0.8004 ms for
   the two-round solve with DI enabled. Patch updates publish directly to Flight.
   Changing room geometry or materials can invalidate the operators.

`--with-restir` measures a separate direct-light output. It does not feed the demo's
Flight image. A distinct compute family is eligible only when the number of
$F,G,H$ terms visited across the frame's rounds reaches `--async-min-nnz`.
Room visibility and DI may then overlap the solve. Graphics reacquires its buffers
before patch publication. Actor deformation and acceleration-structure updates stay
on graphics.

## Option 2. A camera selects a working set

```mermaid
flowchart LR
    C["Camera and scene TLAS"] --> R["Candidate draw and classic depth winners"]
    R --> Q["Hash and bitset: Frontier_0"]
    Q --> B["Two BFS queues and region TLAS"]
    B --> L["Pin hits and assign LRU slots"]
    L -->|misses| M["CPU or GPU cell provider"]
    M --> A["Resident cell assets"]
    L -->|hits| A
    A --> H["Active transport and source deposits"]
    H --> S["Local field rounds"]
    S --> P["Refresh or reuse Flight support"]
    R --> F["Flight"]
    P --> F
```

[Native Gaze](p10_w2_gaze_native_report.md) uses a separate forward estimator.
The original [Gaze](gaze.md) grows demand backwards. A cell ID common to both
does not imply that the same directions were requested.

- **Find and pin.** Centre rays select candidate geometry. A classic indirect
  camera draw resolves depth. An open-addressed table and an occupied-slot bitset
  deduplicate IDs. Indirect breadth-first search (BFS) alternates queues. The
  device pins hits before assigning empty or least-recently-used slots to misses.
  The host reads a bounded request list and later a status record, even on hits.
- **Supply misses.** The [provider interface](../cpp/include/bolt/vulkan/gaze_native_gpu.hpp)
  takes sorted IDs in `prepare`. `supply` transfers ownership of an immutable
  device buffer. `evict` releases a slot's reference. `--provider gpu` runs the
  P9 compute shaders directly through `native::DeviceBatch` and packs sparse rows
  and reciprocal arrival terms entirely on device (`gaze_native_pack.comp`), with
  **zero coefficient bytes** downloaded to or repacked on the host
  ([final Gaze report](p12_w2_gaze_final_closure_report.md)). Check `provider=gpu fallback=0`.
  The default CPU provider still uses GPU visibility, transport, solve and read.
- **Move light.** Shared polygons identify an exact neighbour. Exposed faces use
  receiver-side 64-ray keyed gather (`gaze_native_transport.comp`) over region queries
  and cutout-aware GPU support reachability masks so interior Flight charts exclude
  unqueried exterior/backface states without sealing perforated surfaces. A line may
  pass through a sharp region before depositing onto clipped surface fragments via
  4×4 directional tent lobes. The local variables are incident light $x$, scattered
  exit $y$, passage $z$ and private flux $p$. With source deposits $a,b$, supplied
  emission $e$ and passage block $K$, the update is
  $d=H(y+z+e)$, $x=d+a$, $p'=Sx+Mp+b$, $y'=Ox+Ep$, $z'=Kd$.
  Only $d$ drives passage because the source walk already followed the direct
  share. Here $K$ names a block, distinct from the CLI direction count.
- **Reuse with a test.** The first view and misses use the cold budget. A covered
  view can retain the previous support and use two warm rounds. An unchanged graph
  reuses static sources. A graph change or excessive global field drift refreshes
  the projection via `project` and a host upload. A local change in a dark region
  can evade this global test. Recreate the engine for new scene, lighting, materials
  or dimensions. The default cache has 192 slots and the frontier holds 256 IDs.

## Where to change it

The table uses stems in [public headers](../cpp/include/bolt/vulkan/),
[implementations](../cpp/src/vulkan/) and [shaders](../cpp/shaders/vulkan/).
A matching stem means `.hpp` and `.cpp`. Compute shader names omit `.comp`.
The [build list](../cpp/src/vulkan/CMakeLists.txt) compiles GLSL 460 with
`glslc --target-env=vulkan1.3 -O` and checks it with `spirv-val --target-env vulkan1.3`.

| Module and entry point | Shaders | Contract |
| --- | --- | --- |
| `context` · `VkContext` | `common.glsl`, `probe_add` | Vulkan 1.3, queues, timestamps, buffer device address (BDA), acceleration structures and `VK_KHR_ray_query`. Full construction and native deposits require FP32 storage atomics. |
| `scene_gpu` · `GpuScene` | `scene_ray_check`, `material_eval.glsl`, `keyed_rng.glsl`, `material_check` | Upload geometry and texture tables. Compute `rayQueryEXT` traverses `scene_tlas` for surfaces and `region_tlas` for convex boundaries. |
| `raster_gpu` · `RasterizerGpu` | `camera_vis` and `lamp_map` (`.vert`, `.frag`), `cell_light_mask` | Classic `VkRenderPass` and `VkFramebuffer`, integer visibility and depth. No dynamic rendering. |
| `operator_build_gpu`, `operator_synth_gpu` | `cell_tau_build`, `cell_tau_synth`, `p56_w2_segments`, `p56_w2_balance` | Scoped traversal and synthesis services for the host builder. |
| `operator_full_gpu` and internal `operator_full_layout` | `operator_trace`, `operator_material`, `operator_graph`, `operator_balance`, `operator_checkpoint`, `operator_product`, `operator_scale`, `operator_arrival` | Batched formula construction, exit sharing and incident reconstruction. |
| `transport_gpu` · `TransportBuilderGpu` | `transport_build`, `transport_pack_solver` | Trace outgoing samples (2D tiled dispatch + projected light footprints) and pack solver H CSR on device. |
| `cold_sources_gpu` · `ColdSourcesGpu` and `cold_*.hpp` | `cold_paths.glsl`, `cold_trace`, `cold_pack` | End-to-end GPU direct lamp, sky and conditioned exit-relation (`G`) walks with indirect continuation queues. |
| `operators_gpu.hpp` · `operators_gpu.cpp`, `solve_gpu.cpp` | `solve_transport`, `solve_cell_apply`, `solve_relation`, `solve_reduce` | `SolverGpu`, compressed sparse rows (CSR), 1/8/32 lanes per row, optional half weights, FP32 accumulation. |
| `adaptive_k_counts`, `adaptive_k_transport.hpp`, `solve_gpu.hpp` and `adaptive_k_matrix.cpp` | `solve_u8_pack_sort`, `solve_u8_pack`, `solve_u8_delta` | Classify cells, project nested grids, sort/quantize/audit $F$ on device (RGB8 + FP32 scales + Delta16 escapes) and run 3-tier (1/8/subgroup) SpMV. |
| `hybrid_amortized_solve`, `hybrid_restir_di` | `hybrid_solve_u8`, `hybrid_patch_update`, `hybrid_restir_*` | Persistent GI state and optional reservoir-based direct light. |
| `hybrid_dynamic_actor`, `hybrid_denoiser` | `hybrid_actor_*`, `hybrid_gbuffer`, `hybrid_svgf_*`, `hybrid_taa` | Refit actor geometry, preserve room depth, consume packed motion and reconstruct history. |
| `gaze_gpu`, `gaze_sources_gpu` | `gaze_look`, `gaze_sources_vis` | Legacy Gaze hooks for region lookup and source visibility. |
| `gaze_native_gpu`, `gaze_native_provider.cpp` and internal `gaze_native_*.hpp` | `gaze_native_camera.vert`, `camera_vis.frag`, `gaze_native_visibility`, `gaze_native_prepare`, `gaze_native_bfs`, `gaze_native_cache`, `gaze_native_pack`, `gaze_native_alias`, `gaze_native_transport`, `gaze_native_sources`, `gaze_native_solve` | BDA slot directory, device-side P9 row packing, active keyed-gather CSR, photon queues, cutout-aware support masks and local field. |
| `read_gpu` · `FlightReaderGpu` and `caustics_gpu` | `flight_common.glsl`, `flight_diffuse`, `flight_prepare_indirect`, `flight_wf_*`, `flight_wavefront`, `flight_read`, `caustics_eval.glsl` | Complement lookup and queues for sharp, metal and alpha paths. |
| `snapshot_gpu`, `pathtrace_gpu` | Replay uses the stage shaders. `pathtrace` supplies the independent control. | Preserve inputs across timing runs and compare with a separate estimator. |

The application wires these services together. Back-end and unified code use
abstract hooks such as `Hooks::source_regions`. They must remain free of front-end,
scene, material, path-tracer and Vulkan includes. `python3 tools/backend_includes.py`
reports zero violations for its four forbidden trees. Check Vulkan includes separately.

## Run one path at a time

Use a Vulkan SDK with the validation layer, a C++20 compiler, OpenMP and CMake
3.22 or later. From the repository root, select a suitable device index and run
each example independently. Outputs belong under the ignored build tree.

```sh
cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_WITH_VULKAN=ON \
  -DCMAKE_CXX_COMPILER=g++-11
cmake --build cpp/out/build -j 8
python3 tools/backend_includes.py
cd cpp
B=out/build
"$B/vk_read_scene" --device 0 --gpu-cold --n 8 --K 4 --g 2 \
  --out out/static_cold workshop 1920 1080
"$B/vk_operator_full_check" --device 0 --gpu-cold --mode independent --audit \
  --n 8 --K 4 --width 1920 --height 1080 enclosure blog_spheres workshop
"$B/vk_hybrid_realtime" --device 0 --n 8 --K 4 --k-rounds 2 --g 1 \
  --frames 60 --width 1920 --height 1080 --with-restir --async-min-nnz 50000000 enclosure
"$B/vk_gaze_native" --device 0 --provider gpu --n 8 --K 4 --g 1 \
  --transport 64 --photons 1048576 --source-batches 1 --cold 64 --warm 2 \
  --then-cam 1.9,1.7,1.75,-1.7,1,-.7,55,v workshop 1920 1080
"$B/vk_adaptive_k_check" --device 0 --probe-only
"$B/vk_adaptive_k_check" --device 0 --benchmark enclosure blog_spheres workshop reading_room
```

For the builder use `--mode independent` to rebuild the lamp side and relation,
or `--mode compare --operator-only` for the paired resident build. The reader's
full path takes one FP32 frame. Use the checker for CPU comparison. Keep profiling,
auditing, image dumps and validation separate from performance runs. The
[builder receipt](p9_w2_operator_full_gpu_report.md) gives the full validation
environment and the [Gaze protocol](p10_w2_gaze_native_report.md) gives all camera moves.
