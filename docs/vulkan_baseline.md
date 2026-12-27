# VK_PLUMA: Vulkan 1.3 Software Baseline Architecture (RTX 3090 & SpectraSim-RT/GF)

## 1. Design Principles

1. **Option 1 (`read_scene`) First, Option 2 (`render_gaze`) Native**:
   - Every cell's operator (`S, M, O, E, [K]`) is stored as a **per-cell slice** in `GpuCellAssetTable` (indexed by `GpuCellDesc[cell_id]`), separated from inter-cell `GpuTransportLinks` (CSR).
   - Option 1 binds static `AssembledScene` transport `H` + `EntryRelation` `G` with all cells active. Option 2 reuses the exact same GPU assets, dual-TLAS, hardware rasterizer, and solver kernels with dynamic active cell masks and Gaze look links.
2. **SpectraSim-RT & SpectraSim-GF Friendly Core + Opt-In Optimization Arms**:
   - **Shader language**: GLSL 460 compiled with `glslc --target-env=vulkan1.3` and validated by `spirv-val` at build time.
   - **Graphics**: Classic `VkRenderPass` + `VkFramebuffer` (no hard `VK_KHR_dynamic_rendering` requirement).
   - **Ray tracing**: Compute Shader + `VK_KHR_ray_query` as the primary baseline workhorse (supported by RTX 3090, Ada L40, SpectraSim-RT, and SpectraSim-GF). Optional arms (`VK_KHR_cooperative_matrix`, Wavefront Compaction, `VK_KHR_ray_tracing_pipeline` / SER) are gated behind runtime flags.
3. **Zero Per-Frame PCIe Ping-Pong & Compact Screen Memory**:
   - Scene geometry, dual-TLAS (`Region-TLAS` + `Scene-TLAS`), bindless textures, and cell operators upload once and remain GPU-resident.
   - Camera readout uses a compact `RGBA32UI` Visibility Buffer + `D32_SFLOAT` depth (~20 B/pixel) instead of CPU's 544 MB/480p variable-length `Record` vectors.
4. **Hard Numerical Certification**:
   - Every milestone has an independent verification binary (`vk_probe`, `vk_scene_check`, `vk_solve_check`, `vk_raster_check`, `vk_material_check`, `vk_read_scene`) verified on RTX 3090 against CPU `fp32` outputs (`0 NaN`, `0 neg`, GPU hardware Timestamp Queries per pass).

## 2. Exact Pinhole Camera Projection Contract (Pluma <-> Vulkan)

Pluma pinhole ray (`bolt::Camera`, pixel `(i, j)` with `j = 0` at top):

```text
d(i, j) = forward + (2 * (i + 0.5) / W - 1) * tan_half_x * right
                  - (2 * (j + 0.5) / H - 1) * tan_half_y * up
```

For world point `P` with `rel = P - eye`:
- `x_cam = dot(rel, right)`
- `y_cam = dot(rel, up)`
- `z_cam = dot(rel, forward)` (positive in front)
- Vulkan clip space (top-left origin `ndc.y = -1` at `j = 0`, depth `[0, 1]`):
  - `gl_Position.x =  x_cam / tan_half_x`
  - `gl_Position.y = -y_cam / tan_half_y`
  - `gl_Position.z = (z_far * (z_cam - z_near)) / (z_far - z_near)`
  - `gl_Position.w =  z_cam`
- Rasterizer uses `VK_CULL_MODE_NONE`; front/back side is resolved by geometric normal in shaders.

## 3. Module Architecture & Verification Targets

| Module | Files | Verification Binary & Gate |
| :--- | :--- | :--- |
| **Core Context (M0)** | `cpp/include/bolt/vulkan/*.hpp`, `cpp/shaders/vulkan/common.glsl`, `cpp/src/vulkan/CMakeLists.txt`, `cpp/src/vulkan/context.cpp` | `vk_probe`: Vulkan 1.3 + `VK_KHR_ray_query` + Timestamp Query smoke test (`max_err = 0.0`) |
| **Scene & Dual-TLAS (M1a)** | `cpp/src/vulkan/scene_gpu.cpp`, `cpp/shaders/vulkan/scene_ray_check.comp` | `vk_scene_check`: `GpuScene` + `Scene-TLAS` (non-opaque for candidate loops) + `Region-TLAS` (opaque convex cell faces) hit parity vs CPU (`>= 99.99%`) |
| **Per-Cell Operators & Solver (M1b + P2-W1)** | `cpp/src/vulkan/operators_gpu.cpp`, `cpp/src/vulkan/solve_gpu.cpp`, `cpp/shaders/vulkan/solve_*.comp` | `vk_solve_check`: Per-cell sliced `GpuCellAssetTable` + CSR `GpuTransportLinks` + 1/8/32-lane row-bucketed solver + optional `packHalf2x16` FP16 weights + fused `solve_reduce` (`rel L2 < 1e-7` fp32, `< 1e-4` fp16) |
| **Classic RenderPass Raster & Shadow Cull (M1c + P2-W3)** | `cpp/src/vulkan/raster_gpu.cpp`, `cpp/shaders/vulkan/camera_vis.{vert,frag}`, `cpp/shaders/vulkan/lamp_map.{vert,frag}`, `cpp/shaders/vulkan/lamp_shadow_cull.glsl`, `cpp/shaders/vulkan/cell_light_mask.comp` | `vk_raster_check`: Classic `VkRenderPass` `RGBA32UI` Visibility Buffer + `D32_SFLOAT` depth + dual-pass conservative Spot Shadow Maps (93.4% skip, 0 false LIT/OCC) + analytical Per-Cell Area-Light Masks (42.9% culled, 0 false culls) |
| **Material Laws & RNG (M1d)** | `cpp/shaders/vulkan/keyed_rng.glsl`, `cpp/shaders/vulkan/material_eval.glsl`, `cpp/shaders/vulkan/material_check.comp` | `vk_material_check`: Binding-free GLSL 460 port of `keyed_uniform`, Lambert/Mirror/Glass/GGX+Kulla-Conty/Clearcoat/Opacity/NormalMap/Analytical Lamps (`<= 3.4e-5` max error, 11/11 groups PASS) |
| **Flight GPU Readout (M2 + P2-W2)** | `cpp/src/vulkan/read_gpu.cpp`, `cpp/shaders/vulkan/flight_common.glsl`, `cpp/shaders/vulkan/flight_diffuse.comp`, `cpp/shaders/vulkan/flight_prepare_indirect.comp`, `cpp/shaders/vulkan/flight_wavefront.comp`, `cpp/shaders/vulkan/flight_read.comp` | `vk_read_scene`: End-to-end Solve + Classic Raster VisBuffer + O(1) Per-Cell 3D Spatial Patch Grid + 2-Pass Wavefront Split (zero-stack Pass 1 diffuse + indirect Pass 2 sharp/glossy/alpha) + conservative shadow culling |
| **Unbiased Vulkan Path Tracer (P2-W4)** | `cpp/include/bolt/vulkan/pathtrace_gpu.hpp`, `cpp/src/vulkan/pathtrace_gpu.cpp`, `cpp/shaders/vulkan/pathtrace.comp`, `cpp/apps/vulkan/vk_pathtrace.cpp` | `vk_pathtrace`: Unbiased NEE + MIS + Russian Roulette Vulkan 1.3 Path Tracer on shared `GpuScene`/TLAS/GLSL materials (`0.0007%` BSDF vs NEE+MIS energy conservation on `sky_room`, `1.27–2.88 Gsegs/s` on RTX 3090) |

## 4. Baseline-VK v1 Verification & RTX 3090 Roofline Profile

All shaders (`12/12`) pass `glslc --target-env=vulkan1.3` + `spirv-val --target-env vulkan1.3`. All 6 targets build with zero warnings under `-Wall -Wextra -Wpedantic`, `python3 tools/backend_includes.py` reports **0 violations**, and genuine `VK_LAYER_KHRONOS_validation` reports **0 errors** across `enclosure`, `blog_spheres`, and `workshop`.

### 4.1 Component Parity Summary (NVIDIA GeForce RTX 3090)

| Component | `enclosure` | `blog_spheres` | `workshop` | Gate Status |
| :--- | :--- | :--- | :--- | :--- |
| **Scene / Region Dual-TLAS (`vk_scene_check`, 320×180)** | 100.000% / 100.000% | 99.998% / 100.000% | 100.000% / 100.000% | PASS (`0` auto-commits, `0` val errors) |
| **Classic RenderPass Raster (`vk_raster_check`, 1080p)** | 99.9997% (`0.121 ms`) | 99.9988% (`0.184 ms`) | 99.9992% (`0.186 ms`) | PASS (`0` sync/val messages) |
| **GPU Iterative Solver (`vk_solve_check`, `n=8 K=4`, matched rounds)** | `rel_L2(u)=1.83e-8` (`4.07 ms`) | `rel_L2(u)=3.27e-8` (`10.45 ms`) | `rel_L2(u)=2.38e-8` (`102.49 ms`) | PASS (`25.2x–234.6x` vs CPU) |
| **Material Laws & Keyed RNG (`vk_material_check`)** | `keyed_uniform=0.0`, `opacity=0.0`, `dielectric=1.88e-6`, `ggx_resp=5.14e-6`, `ggx_samp=3.38e-5`, `coat=3.76e-6` | — | — | PASS (11/11 groups, `0` NaN/Inf) |
| **End-to-End Flight Parity (`vk_read_scene`, `n=4 K=2`, 320×180, `g=2`)** | `rel_mean=0.06%`, `MAE=0.0039`, `block8=0.97%` (`2375x` vs CPU) | `rel_mean=5.31%`, `MAE=0.0042`, `block8=8.48%` (`158x` vs CPU) | `rel_mean=1.54%`, `MAE=0.0074`, `block8=5.91%` (`131x` vs CPU) | PASS (`0` NaN/Inf/neg, visual parity verified) |

### 4.2 1920×1080 RTX 3090 Roofline Table (Default `n=8 K=4`, `g=2 reps=1`)

| Metric | `enclosure` (36.6k tris, 12 cells) | `blog_spheres` (146k tris, 11 cells) | `workshop` (267k tris, 36 cells) |
| :--- | ---: | ---: | ---: |
| **Scene + Dual-TLAS VRAM** | 10.93 MiB | 43.28 MiB | 81.33 MiB |
| **Operators + Transport Links VRAM** | 8.17 MiB | 23.93 MiB | 387.35 MiB |
| **Flight Field VRAM (Patches)** | 0.71 MiB (1,470) | 2.43 MiB (1,893) | 4.45 MiB (3,524) |
| **BLAS / TLAS Build (one-time)** | 0.48 / 0.05 ms | 0.66 / 0.05 ms | 0.90 / 0.08 ms |
| **Solve GPU Total (`solve_gpu`)** | **3.95 ms** (24.9× vs CPU) | **10.42 ms** (26.2× vs CPU) | **102.87 ms** (28.7× vs CPU) |
| — `solve_transport` / `solve_cell_apply` / `solve_relation` / `reduce` | 2.31 / 0.73 / 0.48 / 0.16 ms | 2.96 / 0.91 / 6.06 / 0.19 ms | 9.16 / 20.34 / **72.01** / 0.61 ms |
| **Camera Visibility Raster (`cam_vis`, 1080p)** | **0.122 ms** | **0.185 ms** | **0.179 ms** |
| **Flight Readout Compute (`flight_read`, 1080p)** | **6.34 ms** | **41.93 ms** | **28.25 ms** |
| — Shadow Rays / Sharp+Glossy Segments | 8.13M / 0 | 9.23M / 1.39M | 17.38M / 636k |
| **1080p Readout Total (FPS)** | **6.46 ms (154.8 FPS)** | **42.12 ms (23.7 FPS)** | **28.43 ms (35.2 FPS)** |
| **1080p Full Solve + Readout (FPS)** | **10.41 ms (96.1 FPS)** | **52.54 ms (19.0 FPS)** | **131.30 ms (7.6 FPS)** |

*Coarse-grid reference (`n=4 K=2`, 1080p `g=2`): `enclosure` Read `3.76 ms (265.7 FPS)` / Solve+Read `4.92 ms (203.2 FPS)`; `blog_spheres` Read `17.10 ms (58.5 FPS)` / Solve+Read `18.68 ms (53.5 FPS)`; `workshop` Read `38.33 ms (26.1 FPS)` / Solve+Read `44.87 ms (22.3 FPS)`.*

## 5. Identified Roofline Bottlenecks & Phase 2 Optimization Roadmap

The Baseline-VK v1 measurements expose four concrete, high-leverage optimization targets for Phase 2 (all compatible with both RTX 3090 and SpectraSim-RT/GF):

1. **P0 — `solve_relation.comp` Warp-Level CSR-Adaptive SpMV + FP16 Weights (70% of `workshop` GPU solve)**:
   - Currently 1 thread per row achieves only ~73 GB/s on `workshop` (`72.0 ms`, 22.4M nnz) due to severe row-length skew.
   - Switching to subgroup/warp-cooperative CSR-Adaptive (plus optional `float16_t` weight storage, halving the 387 MiB working set) targets `5–10×` solve speedup (`102 ms -> ~12–20 ms`).
2. **P0 — Spatial Patch Acceleration Grid in `lookup_complement_irradiance` (`flight_read.comp`)**:
   - Currently linearly scans every `GpuPatchField` in a cell (`~100–350` patches/cell at `n=8 K=4`), inflating `enclosure` (`1.69 -> 6.34 ms`), `blog_spheres` (`7.4 -> 41.9 ms`), and `workshop` (`28.3 ms`).
   - Replacing the linear scan with a compact per-cell 3D/2D patch hash grid or 4-nearest-patch-per-triangle index table eliminates O(P) global memory scans (`3–6×` readout speedup).
3. **P1 — Wavefront Split / Register-Pressure Reduction for Sharp & Glossy Paths (`flight_read.comp`)**:
   - The in-register `RayTask stack[8]` causes local-memory spills even on pure diffuse pixels (raising `enclosure` from `1.69 ms` to `3.64 ms` at `n=4 K=2`).
   - Splitting diffuse fast-path pixels from sharp/glossy wavefront queues (compacted via subgroup ballot into a secondary pass) restores low register count and high warp occupancy across mixed-material scenes (`blog_spheres`, `workshop`).
4. **P1 — Persistent Pipeline/Descriptor Caching & Lamp-Map Shadow Culling**:
   - Cache `ComputePipeline` and persistent `VkDescriptorSet`s across frames in `FlightReaderGpu` and `RasterizerGpu` (eliminating host pipeline recreation overhead).
   - Bind W3's already-verified hardware `lamp_map` depth maps (`0.06–0.33 ms`) to cull/early-accept shadow rays on multi-light scenes (`workshop`: `17.4M` shadow rays at 1080p).
5. **P2 — Option 2 (`render_gaze` Fused Gaze + Flight/Quill) Transfer**:
   - Reuse `GpuScene` (Dual-TLAS), `GpuCellAssetTable`, `RasterizerGpu`, `material_eval.glsl`, and `flight_read.comp` directly; add GPU active-cell masking on `solve_*` kernels and GPU Region-TLAS gaze-cone discovery.

---

## 6. Phase 2 Optimization Results & Equal-Time / Equal-Quality Comparison

Phase 2 executed four parallel optimization and benchmarking tracks on top of Baseline-VK v1:
- **P2-W1 (Bucketed CSR Solver + FP16 Weights + Fused Reduce)**: Workgroup-uniform 1/8/32-lane row-length bucketing (`b1: 1..16`, `b8: 17..128` via `subgroupShuffleDown`, `b32: >128` via `subgroupAdd`, empty rows skipped) across `solve_transport`, `solve_cell_apply` (with subgroup-coalesced shared-memory transpose on uniform-length `b1`), and `solve_relation`; optional `packHalf2x16` FP16 weight storage (`uvec2` 8 B/nnz RGB, `uint` 2 B/nnz scalar `H`); fused `solve_reduce.comp` (norm + next-round `x_buf`/`u_dst` reset, removing per-round `vkCmdCopyBuffer`); batched `--check-interval N`.
- **P2-W2 (O(1) Spatial Patch Grid + 2-Pass Wavefront Split + Opaque-Alpha Fast-Path)**: Per-cell adaptive 3D spatial voxel grid (<=512 voxels/cell, bit-exact patch set & summation order) replacing O(P) linear patch scans; 2-pass compute split (`flight_diffuse.comp` zero-stack Pass 1 with subgroup-ballot queue compaction + `flight_prepare_indirect.comp` + `vkCmdDispatchIndirect` `flight_wavefront.comp` Pass 2); persistent `FlightReaderGpu` pipelines/buffers; Pass 1 opaque-alpha fast-path (`tri_coverage(mat0, uv) >= 1.0` shaded directly in Pass 1).
- **P2-W3 (Conservative Spot Shadow Maps + Analytical Per-Cell Area-Light Masks)**: Dual-pass classic `VkRenderPass` `D32_SFLOAT` Spot Shadow Maps (512×512, Pass A all-tris for conservative `LIT`, Pass B opaque-only cached index buffer for conservative `OCCLUDED` immune to alpha-masked geometry; **93.364% spot shadow rays skipped** on `workshop` 1080p with **`false_lit = 0`, `false_occluded = 0`**) and analytical zero-sampling `cell_light_mask.comp` (**42.86% (`216/504`)** `(cell, area_light)` pairs culled on `workshop` with **0 false culls**).
- **P2-W4 (Unbiased Vulkan Path Tracer Reference)**: `vk_pathtrace` sharing the exact `VkContext`, `GpuScene`, `Scene-TLAS`, and `material_eval.glsl` / `keyed_rng.glsl` libraries (NEE + MIS + Russian roulette, `-O` optimized SPIR-V), certified against BSDF-only (`0.0007%` mean difference / `48.74 dB` on `sky_room` 4096 spp) and CPU `render_reference` (`0.121%` on `enclosure` 1024 spp).

### 6.1 Validation & Compatibility Gate (All 7 Executables, All 18 Shaders)

- **Build**: `vk_probe`, `vk_scene_check`, `vk_solve_check`, `vk_raster_check`, `vk_material_check`, `vk_read_scene`, `vk_pathtrace` all compile cleanly with zero warnings; all 18 shaders pass `glslc --target-env=vulkan1.3` + `spirv-val --target-env vulkan1.3`.
- **Backend Isolation**: `python3 tools/backend_includes.py` reports **0 violations** (368 files, 8535 includes).
- **Khronos + Sync Validation**: Genuine `VK_LAYER_KHRONOS_validation` + `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` reports **0 validation errors, 0 sync hazards, and 0 resource leaks** across `vk_solve_check`, `vk_raster_check`, `vk_read_scene` (`enclosure` 0-wavefront-pixel edge case, `blog_spheres`, `workshop`), and `vk_pathtrace`.
- **SpectraSim-RT / SpectraSim-GF Compatibility**: Preserved 100% (GLSL 460, classic `VkRenderPass` + `VkFramebuffer`, compute `VK_KHR_ray_query`, zero `VK_KHR_dynamic_rendering` dependency).

### 6.2 True 1920×1080 RTX 3090 Roofline: CPU vs Baseline-VK v1 vs Phase 2 Optimized

Default production config (`n=8 K=4`, `g=2 reps=1`, solo RTX 3090 P0/P2 boost clocks, median of 5 timed runs; Phase 2 uses `--fp16 --check-interval 4`, wavefront + spatial grid + shadow cull):

| Scene (1920×1080, `n=8 K=4, g=2`) | Stage | CPU 32-core Xeon (`OMP=32`) | Baseline-VK v1 (RTX 3090) | **Phase 2 Optimized (RTX 3090)** | **Phase 2 vs v1** | **Phase 2 vs CPU** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`enclosure`** (36.6k tris, 12 cells) | Solve (`solve_gpu`) | `100.3 ms` | `3.98 ms` | `9.08 ms`* (`1.2 ms` P0*) | —* | `11.0×`* |
| **`enclosure`** | Read (`cam_vis + flight`) | `1998.2 ms` | `6.53 ms` | **`1.100 ms`** (`0.112 + 0.989 ms`, **909 FPS**) | **5.94×** | **1,817×** |
| **`enclosure`** | **Total (`solve + read`)** | `2098.5 ms` | `10.51 ms` (95.1 FPS) | **`10.176 ms`** (**98.3 FPS**) | `1.03×`* | **206×** |
| **`blog_spheres`** (146k tris, 11 cells) | Solve (`solve_gpu`) | `318.4 ms` | `10.45 ms` | **`2.049 ms`** (**488 Hz**, `-29.4%` VRAM) | **5.10×** | **155.4×** |
| **`blog_spheres`** | Read (`cam_vis + flight`) | `11006.6 ms` | `42.61 ms` | **`4.771 ms`** (`0.169 + 4.602 ms`, **210 FPS**) | **8.93×** | **2,307×** |
| **`blog_spheres`** | **Total (`solve + read`)** | `11325.0 ms` | `53.05 ms` (18.8 FPS) | **`6.820 ms`** (**146.6 FPS**) | **7.78×** | **1,661×** |
| **`workshop`** (267k tris, 36 cells) | Solve (`solve_gpu`) | `3186.7 ms` | `100.89 ms` | **`13.414 ms`** (`600 GB/s`, `-37.0%` VRAM) | **7.52×** | **237.6×** |
| **`workshop`** | Read (`cam_vis + flight`) | `16224.6 ms` | `37.18 ms` | **`12.954 ms`** (`0.172 + 12.782 ms`, **77.2 FPS**) | **2.87×** | **1,252×** |
| **`workshop`** | **Total (`solve + read`)** | `19411.3 ms` | `138.07 ms` (7.2 FPS) | **`26.368 ms`** (**37.9 FPS**) | **5.24×** | **736.2×** |

*\*Honest hardware note on `enclosure` `solve_gpu`: `enclosure`'s operator matrices are tiny (`71k` cell nnz, `7.07 MiB` fp16), so pipeline creation inside one-shot `solve_gpu()` allows the idle RTX 3090 (Persistence-M Off) to step down from P0 to P5 right before the 32 micro-rounds execute (`9.08 ms` vs `2.05 ms` on the `7×`-larger `blog_spheres` at P0). Caching persistent solver pipelines in an interactive loop eliminates this clock drop.*

*Reference comparison vs upstream CUDA `Pluma-GPU` (`blog/en/07-machines.html`, RTX 3090 1080p, standalone stages): `workshop` Solve `9 ms` vs VK_PLUMA Phase 2 `13.41 ms` (full Vulkan 1.3 GLSL compute); `workshop` Read (`P1, g=1`) `61 ms` vs VK_PLUMA Phase 2 (`g=2`, 4× samples) `12.95 ms` (**4.7× faster**).*

### 6.3 Component Ablation on `workshop` (1920×1080, `n=8 K=4, g=2 reps=1`, RTX 3090)

| Stage / Configuration | GPU Time | Speedup vs v1 | Key Metric / Accuracy Gate |
| :--- | ---: | ---: | :--- |
| **Solver: Baseline-VK v1** (1 thread/row fp32, `ci=1`) | `100.89 ms` | `1.00×` | `rel_L2(u) = 2.38e-8`, `397.4 MiB`, `solve_relation = 69.7 ms` |
| **Solver: +P2-W1 Bucketed FP32 (`ci=1`, 1/8/32-lane + fused reduce)** | `17.44 ms` | **`5.78×`** | **`671.3 GB/s`** (71.7% RTX 3090 peak!), `rel_L2(u) = 5.87e-8`, `solve_relation = 7.69 ms` (`9.1×`) |
| **Solver: +P2-W1 FP16 Packed + `ci=4`** | **`13.41 ms`** | **`7.52×`** | **`600.2 GB/s`**, **`250.5 MiB` (`-37.0%` VRAM)**, `rel_L2(u) = 3.93e-5` (at R=23) |
| **Readout: Baseline-VK v1** (linear patch scan, unified kernel) | `37.18 ms` | `1.00×` | `17.38M` shadow rays, `635.6k` sharp segs |
| **Readout: +P2-W2a O(1) Spatial Patch Grid (`--no-wavefront --no-shadow-cull`)** | `24.07 ms` | **`1.54×`** | `0.61 MiB` grid (`8,312` voxels), bit-exact vs linear scan |
| **Readout: +P2-W2b 2-Pass Wavefront Split (`--no-shadow-cull`)** | `14.79 ms` | **`2.51×`** | Pass 1 diffuse (`95.1%` px) = **`2.30 ms`**, Pass 2 wf (`101.5k` px) = `12.30 ms`, **bit-exact `max_abs = 0.000000` vs unified** |
| **Readout: +P2-W3 Spot Shadow Map + Cell Light Mask** | `15.35 ms` | `2.42×` | **Bit-exact `max_abs = 0.000000`** vs unculled (`-330k` spot rays, `93.4%` spot skip, `0` false culls; `+0.56 ms` net on `workshop` since only 1/15 lights is a spot lamp and `eval_direct_lighting` already back-face-culls area lights — engineered for multi-spot scenes) |
| **Readout: +Opaque-Alpha Pass-1 Fast-Path (Full Phase 2)** | **`12.95 ms`** | **`2.87×`** | `wf_px` cut **`-54%`** (`101.5k -> 46.5k`), `sharp_segs` `-45%`, `shadow_rays` `-12%`, **77.2 FPS**, CPU parity unchanged (`rel_mean=1.55%`, `block8_rel=5.91%`) |

### 6.4 Equal-Time & Equal-Quality Benchmark: Pluma-VK Phase 2 vs Unbiased Vulkan Path Tracer (`vk_pathtrace`)

Apples-to-apples comparison on the **exact same RTX 3090**, **exact same `GpuScene` / `Scene-TLAS` / GLSL materials**, **1920×1080**, pixel-center rays (`--jitter 0`), **zero denoiser**. All errors are measured against an independent **512-spp unbiased `vk_pathtrace` Ground-Truth Reference** (`1.27–2.88 Gsegs/s`, `3.10–6.20 s` GPU). Both linear HDR `MAE` and Reinhard-sRGB `MAE` / `PSNR` (immune to 285-nit specular fireflies in `workshop`) are reported:

| Scene (1920×1080, No Denoiser) | Renderer / Budget | GPU Time | Throughput / Rays | Linear MAE | sRGB MAE | **sRGB PSNR** | `block8_rel` | `rel_mean` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`enclosure`** | **Pluma-VK P2** (`read` / `solve+read`) | **`1.10 ms`** / `10.18 ms` | `8.1M` rays (`3.9/px`) | **`0.00575`** | **`0.00601`** | **`38.90 dB`** | `1.38%` | `0.00%` |
| | Equal-Time PT (2 spp, `solve+read`) | `12.34 ms` | `2.82 Gsegs/s` (`16.8/px`) | `0.04782` | `0.05028` | `22.61 dB` | `4.21%` | `0.01%` |
| | PT 64 spp | `384.07 ms` | `2.89 Gsegs/s` | `0.00994` | `0.01025` | `36.93 dB` | `0.79%` | `0.00%` |
| | **Equal-Quality PT (128 spp)** | **`770.21 ms`** | `2.89 Gsegs/s` (`1074/px`) | `0.00743` | `0.00767` | `39.47 dB` | `0.59%` | `0.00%` |
| **`blog_spheres`** | **Pluma-VK P2** (`read` / `solve+read`) | **`4.77 ms`** / **`6.82 ms`** | `10.6M` segs (`5.1/px`) | **`0.00572`** | **`0.01232`** | **`34.11 dB`** | `8.91%` | `8.63%` |
| | Equal-Time PT (1 spp, `solve+read`) | `9.00 ms` | `1.96 Gsegs/s` (`8.5/px`) | `0.01954` | `0.03951` | `24.66 dB` | `11.83%` | `0.03%` |
| | PT 64 spp | `513.32 ms` | `2.20 Gsegs/s` | `0.00666` | `0.01401` | `32.87 dB` | `1.56%` | `0.02%` |
| | **Equal-Quality PT (128 spp)** | **`1043.68 ms`** | `2.18 Gsegs/s` (`1091/px`) | `0.00564` | `0.01220` | `34.77 dB` | `1.20%` | `0.00%` |
| **`workshop`** | **Pluma-VK P2** (`read` / `solve+read`) | **`12.95 ms`** / **`26.37 ms`** | `15.7M` segs (`7.6/px`) | **`0.01173`** | **`0.01478`** | **`31.42 dB`** | **`17.45%`** | `3.85%` |
| | Equal-Time PT (1 spp, `read` budget) | `13.83 ms` | `1.11 Gsegs/s` (`7.4/px`) | `0.06524` | `0.08505` | `18.31 dB` | `29.96%` | `0.72%` |
| | Equal-Time PT (2 spp, `solve+read`) | `27.54 ms` | `1.11 Gsegs/s` (`14.8/px`) | `0.05467` | `0.07004` | `20.00 dB` | `20.95%` | `0.99%` |
| | PT 64 spp | `781.39 ms` | `1.26 Gsegs/s` | `0.01720` | `0.02057` | `29.61 dB` | `19.61%` | `0.47%` |
| | **PT 128 spp (still behind Pluma!)** | **`1572.22 ms`** | `1.25 Gsegs/s` (`947/px`) | `0.01424` | `0.01622` | `31.22 dB` | `21.39%` | `0.16%` |

#### Architectural Takeaways & Honest Limitations

1. **Equal-Time Advantage (Zero Denoiser)**: At identical RTX 3090 GPU frame times (`6.8–27.5 ms`), `Pluma-VK Phase 2` outperforms our `1.1–2.8 Gsegs/s` unbiased Vulkan Path Tracer by **`+9.45 dB` (`blog_spheres`), `+11.42 dB` (`workshop`, `+13.11 dB` at read-time), and `+16.29 dB` (`enclosure`)** in sRGB PSNR, with **`3.4×–8.3×` lower linear pixel MAE**.
2. **Equal-Quality Speedup**: To reach `Pluma-VK Phase 2`'s perceptual accuracy without a denoiser, `vk_pathtrace` requires **`>= 128 spp` (`770–1,572 ms`)** — making Pluma-VK **`60×–153×` faster including full dynamic solve+read** (`26.4 ms` vs `>1572 ms` on `workshop`, `6.8 ms` vs `1044 ms` on `blog_spheres`) and **`121×–700×` faster in interactive camera-flythrough (read-only) mode** (`12.95 ms` vs `>1572 ms` on `workshop`, `1.10 ms` vs `770 ms` on `enclosure`).
3. **Why Pluma Wins Structurally on GPU Hardware**: Path tracing pushes **100% of multi-bounce diffuse transport** through incoherent RT-core ray traversal (`~1,000` ray segments/pixel at 128 spp). Pluma-VK shifts multi-bounce diffuse GI onto a **600–671 GB/s bandwidth-bound SIMT sparse matrix solver (`13.4 ms`)** + **hardware rasterizer (`0.17 ms`)** + **O(1) spatial field lookup**, cutting per-pixel ray segments by **`125×–275×`** (`3.9–7.6` segs/px vs `947–1091` segs/px) and converting incoherent RT work into coherent memory-streaming SIMT compute.
4. **Honest Limitations & Next-Step Roadmap**:
   - **Systematic Bias Floor**: Unlike asymptotically unbiased PT (`rel_mean -> 0.00%`), Pluma-VK Phase 2 carries a `3.85%` (`workshop`) to `8.63%` (`blog_spheres`) mean-energy bias against unbiased PT due to finite `n=8 K=4` angular/spatial discretization, omitted refractive glass caustics on diffuse receivers (`blog_spheres` floor highlight), and single-order narrow-glossy termination (`workshop` copper pot).
   - **Offline Operator Build Cost (CPU)**: Currently Option 1 builds cell operators (`prepare_operators` + `exit_relation`) on CPU once per static scene (`3.8 s` on `enclosure`, `43.8 s` on `workshop`). Moving operator assembly / dynamic gaze updates to GPU (Option 2 `render_gaze`) and caching persistent solver pipelines are the direct Phase 3 targets.

---

## 7. Phase 3: Persistent Solver, 3-Queue Wavefront, Option 2 Gaze Transfer, GPU Transport Builder & 5-Scene SpectraSim Characterization

Phase 3 completes four coordinated tracks built on top of Phase 2 while preserving **100% SpectraSim-RT / SpectraSim-GF compatibility** (GLSL 460 + `glslc --target-env=vulkan1.3 -O` + `spirv-val`, classic `VkRenderPass`, compute `VK_KHR_ray_query`, `0` `backend_includes.py` violations, and `0` genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation errors across all 9 Vulkan executables).

### 7.1 Track Overview & Architectural Improvements

1. **Persistent Multi-Frame `SolverGpu` + Option 2 Active-Cell Subset Masking (`P3-W1`, `operators_gpu.{hpp,cpp}`, `solve_gpu.cpp`, `solve_cell_apply.comp`)**:
   - Eliminates per-call Vulkan pipeline, descriptor pool, command pool, and working-buffer teardown/creation overhead (`options.keep_gpu_buffers = false`), fixing the Phase 2 `enclosure` GPU P-state drop (`9.08 ms -> 1.041 ms` solo / `1.391 ms` inside `vk_read_scene`).
   - Encodes owning `cell_id` in `bucket_info.w` and adds `build_active_cell_buckets()` + `options.active_cell_mask` (supporting both compact O(`active_nnz`) bucket dispatch and direct `ActiveCellMask` SSBO skipping inside `b8`/`b32` kernels), achieving **1.66×** (`blog_spheres`, ideal `1.65×`) and **1.93×** (`workshop`, ideal `1.93×`) cell-apply speedup at 50% active cells with `rel_L2 < 1e-6` (fp32) / `< 1e-3` (fp16) parity.

2. **3-Queue Material-Classified Indirect Wavefront + `-O` SPIR-V + Throughput-Gated Glass Split (`P3-W2`, `read_gpu.{hpp,cpp}`, `flight_common.glsl`, `flight_diffuse.comp`, `flight_wf_{alpha,metal,sharp}.comp`)**:
   - Globally enables `glslc --target-env=vulkan1.3 -O` in `cpp/src/vulkan/CMakeLists.txt` (cuts cold NVIDIA driver JIT from ~92 s to ~16 s and yields an immediate bit-exact 20–40% runtime reduction across all Flight compute shaders).
   - Splits Pass 2 via 3 uniform `subgroupBallot` compactions into disjoint slices of `queue_pixels` (`Q0`: register-only alpha cutout pass-through, `Q1`: register-only 4-ray reverse-LIFO narrow-metal VNDF, `Q2`: mirror/smooth glass + rare Q0/Q1 fallbacks), maintaining **bit-exact parity (`max_abs = 0.000000e+00`)** against `--no-wavefront` unified `flight_read.comp`.
   - **Hollow-Glass Warp-Tail Fix (`throughput > 0.25` Gate)**: Profiling `Q2(sharp)` on `workshop` revealed that `10,082` glass-bottle pixels (`0.49%` of 1080p) consumed `68%–82%` of total Flight time because `bounce < 4` deterministically re-split weak `~4%` Fresnel reflections into exponential `R^2/R^3` sub-trees (`16` serial tasks/thread, `53×` slower per shadow ray than Pass 1). Gating Fresnel splitting on `bounce < glass_split_depth && bolt_max3(throughput) > 0.25` (default `glass_split_depth = 4`, configurable via `--glass-split N`) preserves deterministic splitting across all 4 walls of hollow glass vessels along the primary transmitted beam (**zero dark-speckle artifacts at 2× zoom**, **`62.26 dB` full-image sRGB PSNR** and exact 6-digit mean radiance `0.109462` vs ungated `s4`) while falling back to unbiased stochastic `bolt_glass_branch` on weak secondary branches — cutting `workshop` `Q2(sharp)` by **2.7×** (`7.10 ms -> 2.30–2.61 ms`).

3. **Option 2 Dynamic View-Driven Transfer (`P3-W3`, `gaze_gpu.{hpp,cpp}`, `gaze_look.comp`, `vk_render_gaze.cpp`)**:
   - Implements `GazeLookGpu` (`gaze_look.comp` on existing `GpuScene::region_tlas`) accelerating Option 2 `Carrier::first_region` visibility probing by **2,733×–3,416×** vs CPU serial (`0.042–0.050 ms` on RTX 3090, `100.000%` hit/sky parity on `enclosure` & `blog_spheres`, `99.987%` on `workshop`).
   - End-to-end `vk_render_gaze` driver supports repeatable `--then-cam` multi-view incremental flythrough on a persistent `bolt::gaze::World`: View 1 reuses **100%** of active cell assets (`12/12` on `enclosure`, `33/33` on `workshop`), cutting `measure` by **110×** (`9,759 ms -> 88.3 ms`) and total view build by **2.64×–3.31×**, paired with `155–939 FPS` 1080p GPU Flight readout.

4. **GPU Empty-Space Transport Matrix `H` Builder (`P3-W4`, `transport_gpu.{hpp,cpp}`, `transport_build.comp`)**:
   - Replaces CPU `assemble()` / `empty_table()` free-passage integration (`0.33–7.12 s`) with a single-submission Vulkan compute + `VK_KHR_ray_query` (on `GpuScene::region_tlas`) stratified tracer + shared-memory open-addressing hash deduplication + GPU indirect CSR builder (`6.7–9.1 Grays/s` end-to-end, `7.2–10.2 Grays/s` trace-only).
   - Achieves **exact energy conservation `max|sum_in H + sink - 1| = 0.000e+00`** across all 7 tested scenes (`enclosure`, `blog_spheres`, `workshop`, `three_rooms`, `two_lamps`, `slit`, `sun_room`), **980×–2,352× speedup** over CPU `assemble()` / `empty_table()`, and **`0.37%–1.20%` solved field `u` `rel_L2`** when plugged directly into `solve_gpu()`.

---

### 7.2 Phase 3 RTX 3090 1080p Progression (`n=8 K=4`, `g=2 reps=1`, `fp16 ci=4`)

Clean solo RTX 3090 measurements alongside integrated main-branch verification (noted with `*` where shared-host background PyTorch jobs occupied 22%–38% GPU util on the server during final integration verification):

| Scene (1920×1080) | Metric | Phase 1 (v1) | Phase 2 | **Phase 3 (Integrated)** | Gain vs P2 / v1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`enclosure`** | `solve_gpu` (persistent) | `3.98 ms` | `9.08 ms` (P5) | **`1.041 ms`** solo / `1.391 ms`* | **`6.5×–8.7×`** / `3.8×` |
| | `read_total` (`vis+flight`) | `6.53 ms` | `1.100 ms` | **`0.98–1.126 ms`** (`888–1020 FPS`) | ~parity / `5.8×` |
| | `solve+read` | `10.51 ms` | `10.18 ms` | **`2.14–2.517 ms`** (**`397–467 FPS`**) | **`4.0×–4.8×`** |
| **`blog_spheres`** | `solve_gpu` (persistent) | `10.45 ms` | `2.049 ms` | **`1.748 ms`** solo / `2.078 ms`* | **`1.17×`** / `6.0×` |
| | `read_total` (`vis+flight`) | `42.59 ms` | `4.771 ms` | **`2.73–3.004 ms`** (`333–366 FPS`)* | **`1.59×–1.75×`** / **`14×`** |
| | — `Q1(metal)` / `Q2(sharp)` | — | unified `3.51 ms` | `0.29–0.51 ms` / `1.235 ms` | `2.8×` sharp |
| **`workshop`** | `solve_gpu` (persistent) | `100.80 ms` | `13.414 ms` | **`12.799 ms`** solo (`636 GB/s`) | **`1.05×`** / `7.9×` |
| | `read_total` (legacy `s4`, bit-exact) | `37.13 ms` | `12.954 ms` | **`9.335 ms`** solo (`107 FPS`) | **`1.39×`** / `4.0×` |
| | `read_total` (`tg_p25`, `62.26 dB`, 0 speckles) | `37.13 ms` | `12.954 ms` | **`5.777 ms`** (`173 FPS`)* (`~5.1 ms` solo) | **`2.24×`** (**`10.6×`** vs CUDA `61 ms`) |
| | — `diff` / `Q0` / `Q1` / `Q2` | — | `2.14` / unified `11.05` | `2.68` / `0.094` / `0.425` / **`2.298 ms`** | **`4.8×`** on `Q2` |
| **`three_rooms`** | `solve_gpu` / `read_total` | — | — | **`1.230 ms`** / **`0.857 ms`** (**`1,167 FPS`**) | `2.09 ms` (`479 FPS`) total |
| **`two_lamps`** | `solve_gpu` / `read_total` | — | — | **`0.508 ms`** / **`1.11–1.31 ms`** (**`765–900 FPS`**) | `1.62–1.85 ms` (`541+ FPS`) total |

---

### 7.3 Five-Scene (+ `slit`, `sun_room`) SpectraSim-RT / SpectraSim-GF Workload Profile (`vk_arch_profile`, RTX 3090 Solo `--device 2`)

Measured by `vk_arch_profile --device 2 --n 8 --K 4 --width 1920 --height 1080 --spp 32 --bench-iters 5` (all 5 core scenes + 2 extended scenes `gates=PASS`, `0` NaN/Inf, `0` Khronos+SyncVal errors):

| Stage / Metric | `enclosure` | `blog_spheres` | `workshop` | `three_rooms` | `two_lamps` | `slit` | `sun_room` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **(1) CPU `assemble()` (ms)** | `1,051.4` | `1,393.9` | `5,233.8` | `474.0` | `329.8` | `411.0` | `582.0` |
| **(1) GPU `transport_build` (ms)** (`256` rays/entry) | **`0.794`** | **`1.083`** | **`3.115`** | **`0.433`** | **`0.314`** | **`0.415`** | **`0.513`** |
| **(1) Speedup vs CPU `assemble()`** | **`1,325×`** | **`1,287×`** | **`1,680×`** | **`1,094×`** | **`1,049×`** | **`990×`** | **`1,135×`** |
| **(1) Trace Throughput (Grays/s)** | `8.70` | `8.38` | `7.24` | `8.73` | `10.20` | — | — |
| **(1) Energy `max\|sum_in H + sink - 1\|`** | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| **(1) `solve_gpu(H_gpu)` `u rel_L2`** | `0.87%` | `1.19%` | `0.68%` | `1.20%` | `0.85%` | `1.17%` | `0.37%` |
| **(2) `solve_gpu` fp16 `ci=4` (ms)** | `1.376` | `2.056` | `13.395` | `1.230` | `0.511` | `1.150` | `0.541` |
| **(2) Effective Bandwidth (GB/s)** | `477.6` | `550.1` | `635.5` | `400.9` | `358.7` | — | — |
| **(3) `cam_vis` / `spot_map` / `cell_mask` (ms)** | `0.111 / 0 / 0.012` | `0.170 / 0 / 0.014` | `0.173 / 0.078 / 0.164` | `0.124 / 0 / 0.010` | `0.085 / 0 / 0.010` | `— / 0 / 0.009` | `— / 0 / 0.003` |
| **(4) Flight Read GPU (ms, `vk_arch_profile`)** | `0.980` | `3.240` | `6.878` | `0.702` | `1.024` | `0.772` | `0.768` |
| **(4) Flight `segs/px` vs PT `32 spp` `segs/px`** | `3.92` vs `268.5` | `5.12` vs `272.7` | `7.56` vs `236.7` | `1.78` vs `299.8` | `4.00` vs `245.7` | `2.14` | `2.91` |
| **(4) Vulkan-PT `ms/spp` (`Msegs/s`)** | `6.42` (`2712`) | `8.30` (`2131`) | `12.21` (`1256`) | `7.95` (`2444`) | `4.23` (`3766`) | `7.39` (`2560`) | `3.00` (`3510`) |
| **Heterogeneous RT / SIMT-GF Time Split (%)** | `53.2 / 46.8` | `65.4 / 34.6` | `41.4 / 58.6` | `44.5 / 55.5` | `68.2 / 31.8` | `47.2 / 52.8` | `65.3 / 34.7` |

**SpectraSim-RT / SpectraSim-GF Takeaway**: Across all 7 diverse scenes (closed boxes, glossy/glass spheres, multi-light architectural workshops, 3-room multi-portal indirect interiors, thin slits, and sunlit rooms), Pluma-VK splits GPU execution roughly **41%–68% RT-core ray queries** (`transport_build` coherent 7–10 Grays/s + Flight shadow/sharp rays) vs **32%–59% memory-streaming SIMT/GF compute + fixed-function rasterization** (`solve_gpu` 359–636 GB/s + `VkRenderPass` visibility/shadow maps). Unlike pure path tracing (99%+ incoherent RT), this balanced heterogeneous profile directly exposes RT/SIMT overlap, L2/VRAM bandwidth pressure, and warp-tail divergence opportunities for next-generation GPU architecture studies.

---

### 7.4 Verification & Validation Summary (All 9 Targets)

- **Build**: `cmake --build cpp/out/build --target vk_probe vk_scene_check vk_solve_check vk_raster_check vk_material_check vk_read_scene vk_pathtrace vk_render_gaze vk_arch_profile -j16` — **0 warnings** (`-Wall -Wextra -Wpedantic`), all **23 GLSL 460 shaders** compiled with `glslc --target-env=vulkan1.3 -O` and validated with `spirv-val --target-env vulkan1.3`.
- **Backend Layering**: `python3 tools/backend_includes.py` — **0 violations** (`368 files ... reaching frontend/, scene/, material/ or pathtracer/: 0`).
- **Genuine Khronos + Sync Validation**: Confirmed active via `VK_LOADER_DEBUG=layer` (`libVkLayer_khronos_validation.so`) and deliberate WAW negative-control probe (`[SYNC-HAZARD-WRITE-AFTER-WRITE]`); **0 validation errors / 0 sync hazards / 0 leaks** across `vk_solve_check`, `vk_read_scene` (`enclosure`, `workshop`), `vk_render_gaze --validation` (`enclosure` 2 views, `workshop`), and `vk_arch_profile --validate --sync-validation` (`enclosure`, `workshop`).
- **Remaining CPU Bottleneck for Future Phase 4**: Inside Option 2 `vk_render_gaze`, initial per-cell operator construction (`prepare_operators` / `measure`) and `World` bookkeeping remain on CPU (`4.7 s` on `enclosure`, `15.6 s` on `workshop` View 0; `5.3 s` View 1 with 100% asset reuse). Offloading cell-operator ray measurement onto GPU `Scene-TLAS` + keeping `TransportBuilderGpu` CSR directly device-resident for `SolverGpu` will close the final CPU-to-GPU gap.

---

## 8. Phase 4 (Route A): Full-GPU Pipeline Closure & GPU Flight Caustics

Phase 4 closes the remaining CPU-to-GPU data-transfer and optics gaps across four parallel tracks (`P4-W1`–`P4-W4`) integrated onto `feat/vulkan`, maintaining **100% SpectraSim-RT / SpectraSim-GF compliance** (GLSL 460 + `glslc --target-env=vulkan1.3 -O` + `spirv-val`, classic `VkRenderPass`, compute `VK_KHR_ray_query`, `0` `backend_includes.py` violations across 368 files / 8,535 includes, and `0` genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation errors across all 11 Vulkan executables and 25 SPIR-V shaders).

### 8.1 Track Technical Summary & Interfaces

1. **Zero-Copy Device-Resident `TransportBuilderGpu -> SolverGpu` Handoff (`P4-W2`, `3902cd17`, `c8535e5e`)**:
   - **Files**: `cpp/shaders/vulkan/transport_pack_solver.comp`, `cpp/include/bolt/vulkan/transport_gpu.hpp`, `cpp/src/vulkan/transport_gpu.cpp`, `cpp/apps/vulkan/vk_read_scene.cpp`, `cpp/src/vulkan/p3_w4_arch.cmake`.
   - **Design**: `TransportBuilderGpu::build_solver_links()` and `repack_solver_links()` pack GPU-traced `H` CSR directly on device into `SolverGpu`'s 1/8/32-lane FP32/FP16 bucketed link layout. Only a **32-byte summary header** crosses PCIe to host, completely removing the `84–2,346 ms` CSR download + CPU sort + re-upload round-trip.
   - **Metrics (RTX 3090)**:
     - Steady-state pack (`9`-iter median, `--device 1`): `0.022–0.059 ms` GPU / `0.179–0.306 ms` host (`workshop`: **`0.056 ms` GPU / `0.291 ms` host vs `2,346 ms` round-trip = `8,061×` faster**).
     - Exact **`0.0` relative L2 parity** (`u_rel_L2 = 0.0`, `xu_rel_L2 = 0.0`, `in_rel_L2 = 0.0`, `buckets = match`) vs download+reupload reference across all 6 fp32/fp16 configs; `u_rel_L2` vs CPU `H` = `0.69%–0.88%`.

2. **GPU `Scene-TLAS` `formula_tau` Cell-Operator Ray-Tracing Accelerator (`P4-W1`, `d9322364`)**:
   - **Files**: `cpp/include/bolt/vulkan/operator_build_gpu.hpp`, `cpp/src/vulkan/operator_build_gpu.cpp`, `cpp/shaders/vulkan/cell_tau_build.comp`, `cpp/apps/vulkan/vk_operator_build_check.cpp`, `cpp/src/frontend/formula/formula_tau.{hpp,cpp}`, `cpp/src/vulkan/p4_w1_opbuild.cmake`.
   - **Design**: Registers `ScopedFormulaTauGpu` into `frontend/formula/formula_tau.cpp` (accelerating both Option 1 `prepare_operators()` and Option 2 `gaze::measure()`). Uses IEEE-754 exact reciprocal + Möller-Trumbore intersection + stackless local BVH closed-edge recovery (`cell_tau_build.comp`) with deterministic CPU fallback for rare overflow rays.
   - **Metrics & Profiling Discovery**:
     - Audited **3,691,608 rays / 5,459,414 hits** across `enclosure`, `blog_spheres`, and `workshop` (`7.51M` entries): **exact `0.0` relative error** (`block_rel_L2 = 0`, `F*x_rel_L2 = 0`, `solve_gpu u_rel_L2 = 0`, `gaze event_rel_L2 = 0`).
     - End-to-end speedup: `1.04×–1.45×` (`prepare_operators`), `1.02×–1.29×` (`gaze::measure`).
     - **CPU Stack-Sampling Finding (`workshop`)**: `all_hits` ray traversal is only **4.38%** of `compute_tau`, whereas **material BRDF response sampling accounts for 29.54%** and segment pairing/accumulation dominates the remainder — pinpointing the exact Phase 5 GPU operator synthesis target.

3. **Live GPU Integration inside Option 2 `gaze::solve_from()` (`P4-W3`, `9a1d5cad`)**:
   - **Files**: `cpp/include/bolt/backend/gaze/{demand.hpp,types.hpp}`, `cpp/src/backend/gaze/demand/find_region.cpp`, `cpp/src/backend/gaze/drive/drive.cpp`, `cpp/include/bolt/vulkan/gaze_gpu.hpp`, `cpp/src/vulkan/gaze_gpu.cpp`, `cpp/apps/vulkan/vk_render_gaze.cpp`.
   - **Design**: Introduces 30 lines of 100%-pure-backend optional `gaze::Hooks` (`look_out`, `drive`) with `0` layering violations (`backend_includes.py = 0`). Wires `GazeLookGpu` (Region-TLAS batched visibility + cross-view unchanged-row cache) and persistent active-cell `SolverGpu` directly into live `gaze::solve_from()`.
   - **Metrics**:
     - **100% identical** active cell IDs, faces, and entries across all 6 tested views (`enclosure`, `blog_spheres`, `workshop` View 0 & View 1); **`103.96–113.06 dB` sRGB PSNR** (`rel_mean = 0.00078%–0.00260%`, `CellLight` error `0.002%–0.0068%`).
     - `workshop` View 1: `region` `8,148 -> 2,282 ms` (**`3.57×`**, reusing `59,803 / 67,295` rows + `0.302 ms` Region-TLAS dispatch), `light` `768 -> 396 ms` (**`1.94×`**), combined `region+light` **`3.33×`**, total `solve_from` **`2.00×`** (`blog_spheres` View 1: **`1.97×`**); `22/22` backend/gaze CTest PASS.

4. **GPU Flight Turned-Light & `Unfound` Caustics Integration (`P4-W4`, `b448e047`)**:
   - **Files**: `cpp/include/bolt/vulkan/caustics_gpu.hpp`, `cpp/src/vulkan/caustics_gpu.cpp`, `cpp/shaders/vulkan/caustics_eval.glsl`, `cpp/shaders/vulkan/flight_common.glsl`, `cpp/include/bolt/vulkan/read_gpu.hpp`, `cpp/src/vulkan/read_gpu.cpp`, `cpp/apps/vulkan/vk_caustic_check.cpp`, `cpp/src/vulkan/p4_w4_caustics.cmake`.
   - **Design & Scientific Finding**: `blog_spheres` uses 2 area-emitter triangles and `0` `Unfound` places, so recovering its glass-sphere floor caustic required **area-emitter `turned_light` projection**; `workshop` combines 14 area emitters + 1 spotlight + `19,603` `Unfound` places + `roughness=0.05` (`alpha=0.0025`) chrome spanners. Both channels + optional diffuse complement calibration (`C`) are integrated into GPU Flight behind specialization constant `CAUSTIC_MODE = 0 / 1 / 2` (`0` overhead `+0.001 ms` when absent).
   - **Metrics (1920×1080, RTX 3090, `51`-iter median)**:
     - **`blog_spheres`** vs `512`-spp unbiased `vk_pathtrace`: mean radiance bias **`8.65% -> 1.78%`** (vs CPU Flight: **`6.75% -> 0.27%`**), **sRGB PSNR `33.92 -> 36.93 dB` (`+3.01 dB`, surpassing 128-spp PT's `34.77 dB` by `+2.16 dB`!)**, floor caustic ROI MAE **`-53%`** (`0.01443 -> 0.00677`), Flight runtime **`3.017 ms` (`331 FPS`, `+0.271 ms` overhead)**.
     - **`workshop`** vs `512`-spp unbiased `vk_pathtrace`: full-image mean bias **`3.44% -> 2.56%`** (vs CPU Flight: `2.79% -> 1.90%`), Flight runtime **`5.543 ms` (`180 FPS`, `+0.401 ms` overhead)**. Crucially, in the ceiling ROI above the three `roughness=0.05` (`alpha=0.0025`) chrome spanners (`x=[650,1080], y=[0,180]`), `512`-spp PT (`6,192 ms`) suffers extreme `max = 144.75` HDR firefly noise (mean `0.0893`) trying to sample `spot -> chrome -> ceiling`, whereas GPU Caustics ON recovers **64%** of the missing ceiling caustic flux (`0.0736 -> 0.0836`) with **zero fireflies (`max = 0.7538`)** and crisp physically converged spanner caustics in **`5.54 ms` (`1,117×` faster than 512-spp PT)**.
     - `24/24` bit-exact 3-queue wavefront vs unified parity (`max_abs = 0.000000e+00`).

### 8.2 Integrated Main-Branch Verification (`feat/vulkan` @ `b448e047`)

- **Build**: All **11 Vulkan executables** (`vk_probe`, `vk_scene_check`, `vk_solve_check`, `vk_raster_check`, `vk_material_check`, `vk_read_scene`, `vk_pathtrace`, `vk_render_gaze`, `vk_arch_profile`, `vk_operator_build_check`, `vk_caustic_check`) built with `0` warnings (`-Wall -Wextra -Wpedantic`); all **25 SPIR-V shaders** (`-O` + `spirv-val --target-env vulkan1.3`) PASS; `python3 tools/backend_includes.py` = **0 violations** (`368 files, 8,535 includes`).
- **Genuine Khronos + Sync Validation (`VK_LOADER_DEBUG=layer` confirmed `libVkLayer_khronos_validation.so` + `SYNCHRONIZATION_VALIDATION_EXT`, RTX 3090 `--device 2`)**: **0 errors / 0 sync hazards / 0 leaks** across all four Phase 4 integrated paths:
  1. `vk_read_scene --device 2 --gpu-transport --verify-transport --fp16 --check-interval 4 --n 4 --K 2 enclosure 160 90` (`GPU H vs re-uploaded GPU H`: `u/xu/in rel_L2 = 0.0`, `buckets=match`, `gate=PASS`).
  2. `vk_operator_build_check --device 2 --validation --audit --n 4 --K 2 enclosure` (`block/F*x/u/gaze rel_L2 = 0`, `PASS`).
  3. `vk_caustic_check --device 2 --validate --n 4 --K 2 --spp 16 --bench-iters 3 blog_spheres 160 90` (`4/4` parity `max_abs=0.0`, `PASS`).
  4. `vk_render_gaze --device 2 --validation --quality fast --n 4 --K 2 enclosure 160 90 --then-cam 0.25,1.2,1.6,0.0,1.0,-1.0,55` (`2` views, `12/12` assets reused, `1,115/1,410` rows reused, `PASS`).
- **Solo Integrated RTX 3090 1080p Spot-Check (`--device 1`, `0%` background GPU util, `workshop 1920x1080`, `n=8 K=4`, `fp16 ci=4`, `--gpu-transport --no-cpu-ref --bench-iters 5`)**:
  - `transport_build` (`20.87M` rays, `H_nnz = 1.98M`): `med/5` **`3.568 ms` GPU** (`3.824 ms` wall).
  - Zero-copy `H -> SolverGpu` pack (`32` B summary): **`0.0573 ms` GPU** (`0.560 ms` host).
  - `solve_gpu (fp16 ci=4, H=GPU)`: **`13.920 ms`** (`24` rounds, `u_rel_L2 = 0.693%`, `NaN/Inf = 0`).
  - `Read GPU` (1080p `g=2 reps=1`, 3-queue Wavefront + Spot/Cell Cull + `tg_p25`): `vis = 0.179 ms`, `flight = 5.621 ms` (`diff=2.648`, `Q0=0.092`, `Q1=0.465`, `Q2=2.461 ms`), **`total_read = 5.800 ms` (`172.4 FPS`)**, `mean = 0.109462`, `nan=0 neg=0`.

### 8.3 Phase 5 Architecture & Simulator Roadmap

1. **GPU Cell-Operator Material BRDF & Accumulation Synthesis**: Move the `29.54%` material response evaluation and segment accumulation identified in `P4-W1` onto GPU compute to eliminate the remaining multi-second offline CPU operator-build step.
2. **Option 2 `sources` GPU Offload**: Accelerate the remaining CPU `sources` stage inside `gaze::solve_from()` now that `region + light` achieves `3.33×`.
3. **Offline Field Snapshot / Replay Mode & External glTF Scenes for `SpectraSim-RT` / `SpectraSim-GF`**: Serialize solved operators/fields so simulators can capture pure GPU frames (`transport_build` + `pack` + `solve_gpu` + `VkRenderPass` + `Flight`) directly without CPU setup latency, and extend to multi-million-triangle glTF architectural scenes (e.g., Sponza).

---

## 9. Phase 5: Offline GPU Snapshot Replay, Large/glTF Scenes & GPU Operator Synthesis

Phase 5 prepares `VK_PLUMA` for fast, zero-CPU-wait simulator trace capture (`SpectraSim-RT` / `SpectraSim-GF`), expands workload coverage past 1.39M triangles and native glTF assets, and evaluates GPU offloading of cell-operator material synthesis and Option 2 `sources` visibility. Full standalone reports live in [docs/p56_w1_snapshot_report.md](p56_w1_snapshot_report.md) and [docs/p56_w2_opsynth_report.md](p56_w2_opsynth_report.md).

### 9.1 Offline GPU Frame Snapshot & Pure-GPU Replay (`snapshot_gpu.{hpp,cpp}`, `vk_snapshot_replay.cpp`)

- **Binary Format (`.pluma_snap` v2)**: 32-byte header (`PLUMAGPU`, endian check, payload size, IEEE CRC32 of payload + header), strict pre-allocation size/index/monotone/SSBO-limit validation (**10/10 malformed snapshot rejection tests PASS**). Stores `GpuScene` host tables, minimal `AssembledScene` transport inputs, `GpuCellAssetTable` (`F`), `GpuTransportLinks` (`H`, `G`, `IN`), `GpuFlightField`, optional `GpuUnfoundCaustics`, and reference checksums with zero Vulkan handles or driver AS blobs.
- **Stage-Selective Replay (`--stage all|transport|solve|read --frames N --no-readback`)**: Completely eliminates CPU scene cutting, operator construction, Carrier creation, and Flight field preparation during replay.
- **Startup Speedup & Multi-Scene 1080p Coverage (RTX 3090, `n=8 K=4`, `fp16 ci=4`)**:
  - `enclosure` (`36.6K` tris, `19.0 MB`): `10.81 s -> 65–99 ms` (**`109×–166×`**), `read_total = 1.12 ms`.
  - `blog_spheres` (`146K` tris, `59.6 MB`): `15.45 s -> 139–237 ms` (**`65×–111×`**), `read_total = 2.91 ms`.
  - `workshop` (`267K` tris, `343.7 MB`): `106.36 s -> 432–1,059 ms` (**`100×–246×`**), `transport = 2.99 ms`, `pack = 0.055 ms`, `solve = 12.39 ms`, `read_total = 5.36 ms`.
  - `reading_room` (`225K` tris, `178` cells, **`3,904` area lights**, `547.9 MB`): `117.75 s -> 885–1,000 ms` (**`118×–133×`**), `transport = 7.85 ms`, `solve = 14.96 ms`, `read_total = 4.48 ms` (**`223 FPS`**).
  - `arcade` (**`1,393,276` triangles**, `39` cells, `481.1 MB`): `81.54 s -> 705–716 ms` (**`114×–116×`**), `transport = 4.28 ms`, `solve = 4.68 ms`, `read_total = 2.30 ms` (**`436 FPS`**).
  - Native textured `.gltf` (`card.gltf` + `.regions` sidecar): offline pure-GPU replay verified after moving original source assets away.
- **Bit-Exact Parity**: `max_abs = 0.0` (byte-identical 1080p linear RGB & CRC32) across all 6 scenes vs dump and vs live `vk_read_scene` (`enclosure`, `blog_spheres`, `workshop`); `u_rel_L2 = 0.0` in `--stage solve` and `<= 3.6e-8` with freshly rebuilt GPU `H`.

### 9.2 GPU Formula-Operator Synthesis & Opt-In Gaze Source Visibility (`operator_synth_gpu.{hpp,cpp}`, `gaze_sources_gpu.{hpp,cpp}`, `vk_operator_synth_check.cpp`)

- **Operator Synthesis (`cell_tau_synth.comp`, `p56_w2_segments.comp`, `p56_w2_balance.comp`)**:
  - Offloads primary Lambert/mirror/metallic-roughness BRDF lobe projection (`1.06M` arrivals on `workshop`), zero-atomic equal-key segment reduction (`3.19M` triples), and range-reduced reciprocal log-row balancing (`6,784` GPU sweeps) with automatic CPU fallback for media/fog/unsupported lattices (`cell_medium`, `glass_ball_in_fog`, `K=5` verified).
  - Accuracy: aggregate `block_rel_L2 <= 1.172e-6`, `F*x <= 2.917e-7`, `solve_gpu u <= 7.680e-8`, `0` NaN/Inf.
  - Honest Speedup (`n=8 K=4`): **`1.55×`** (`enclosure`), **`1.37×`** (`blog_spheres`), **`1.27×`** (`workshop`) over CPU (`1.19×–1.25×` over Phase 4 traversal-only). Host gap-ledger assembly, sorting, texture/glass lookups, and sparse insertion remain the next CPU target if offline preparation must be accelerated beyond snapshot replay.
- **Opt-In Gaze `sources` Visibility (`gaze_sources_vis.comp`, pure-backend `Hooks::source_regions`)**:
  - `0` backend layering violations (`backend_includes.py = 0`); `1,451,128` audited region queries across 6 views with `0` `CellLight` error and infinite sRGB PSNR (byte-identical PPMs).
  - Honest Finding: Halves `sources` time on `enclosure` (**`1.93×–2.10×`**), but on `blog_spheres` (`way` solid-angle sampling = 81% of `sources`) and `workshop` (`narrow-line` follow + cell ray answers = 62% of `sources`), batching only first-region visibility adds slight overhead (`0.87×–0.98×`). Therefore kept **opt-in** rather than enabled globally.

---

## 10. Phase 6: Real-Silicon RTX 3090 Hardware Bottleneck Characterization (Architecture Limit Study)

Phase 6 shifts from software optimization to rigorous computer-architecture characterization of **software-unsolvable hardware bottlenecks** on RTX 3090 (`GA102`: 82 SMs, 82 Gen2 RT Cores, 6 MiB L2, 32-lane warps, 328 Tensor Cores, dedicated Async Compute queue family). Complete methodologies, quartile spreads, and per-bucket appendices live in [docs/arch_bottleneck_solve_report.md](arch_bottleneck_solve_report.md) and [docs/arch_bottleneck_rt_report.md](arch_bottleneck_rt_report.md).

### 10.1 Sparse Field Solver Limits (`vk_hw_bottleneck_solve`, Solo GPU 1, 7 Scenes `n=8 K=4`, 21 Samples/Series)

1. **Roofline & Metadata Bandwidth Tax**: FP16 useful operational intensity is **`0.167–0.201 FLOP/B`** (`189×–228×` below GA102's `38.03 FLOP/B` nominal ridge). Inside sparse arrays, **`uint32` column indices + bucket records consume `39.39%–69.21%` of sparse bytes** (`23.53%–32.03%` of modeled external DRAM traffic on spilling scenes).
2. **L2 Capacity Wall & Unexpected Gather Locality**:
   - FP16 working sets span `3.63 MiB` (`two_lamps`) to **`276.0 MiB` (`workshop`, `46×` L2)** and **`500.7 MiB` (`reading_room`, `83.5×` L2)**; even a **256 MiB L2** still misses `29.18%` (`workshop`) and `37.91%` (`reading_room`).
   - Controlled `Oracle-L2-Resident` (matched row work folded into `<= 3 MiB`) speeds up `workshop` sparse replay **`1.91×`** (`13.78 -> 7.22 ms`, `2,074 GB/s`), `reading_room` **`1.67×`**, `arcade` **`1.65×`** (vs `1.04×` on L2-fitting `two_lamps`).
   - **Key Discovery**: `Oracle-Coalesced-Gather` actually **slows down** `workshop` (`0.76×`) and `reading_room` (`0.84×`) because real Pluma optical operators have heavy within-warp column broadcast reuse (`0.955×` sector amplification on `reading_room`) that naive sequentialization destroys.
   - **Launch/Barrier Tax**: On small scenes (`two_lamps`), `24` separate submits (`0.323 ms`) vs `batched` (`0.122 ms`) vs `fused` (`0.032 ms`) reveals `~0.29 ms` (`~12.7–13.8 µs/boundary`) of launch/barrier overhead.
3. **Tensor Core 0% Utilization Proof**: `0` explicit MMA ops in SPIR-V; nonempty `16×16` tiles waste **`92.19%–99.44%`** zeros (`13×–177×` expansion); under `2:4` structured sparsity, `H` wastes `43%–47%` retained slots as padding and `F` violates `2:4` in up to **`32.07%`** of occupied quartets (`reading_room`).
4. **Hardware Precision & Delta-Index Breakthrough**:
   - Per-row **Linear `U8`** optical weights pass `< 0.5%` on **all 7 scenes** (worst case **`0.154%`** `u_rel_L2`, `reading_room` **`0.025%`**; Log `U8` worst case `0.428%`; unscaled `E4M3` passes only 3/7).
   - Lossless `16-bit` column deltas need only **`2.00–2.05 B/nnz`**, shrinking sparse storage **`1.57×–2.17×`**. On real RTX 3090, synthetic 3B `Oracle-Packed` reaches **`1.44×` (`workshop`) / `1.55×` (`arcade`) / `2.21×` (`reading_room`)**, and a realizable color-preserving `Decoded-RGB8` shader already reaches **`1.14×` / `1.32×` / `1.45×`**.

### 10.2 RT Tail Latency, Software Compaction Proof, Async-Compute L2 Pollution & Multi-Hit Cliff (`vk_hw_bottleneck_rt`, Solo GPU 2, 1080p)

1. **Warp Tail-Divergence & Active-Lane Collapse (`bench_rt_diag.comp`)**:
   - `workshop` `Q2(sharp)` (`10,082` hollow-glass pixels = `0.486%` of 1080p, `3.85 warps/SM`) collapses to **`4.37%` active-lane utilization at depth 16**, and for the **final `35.18%`** of the gated dispatch (`53.43%` ungated `s4`), the GPU has **`< 1` unfinished warp per SM** (`Avg warps/SM = 2.14`).
   - On `blog_spheres s4`, workgroup `Max/p50 = 13.20×` and the final 10% of workgroups consume `65.38%` of elapsed time.
2. **Bit-Exact Software Mid-Bounce Compaction Proof (`bench_q2_midbounce.comp`)**:
   - Real per-segment ping-pong SSBO compaction matched static `Q2` **bit-for-bit (`0` unequal RGB out of `6,220,800`, NaN-poisoned test PASS)** across all 4 policies — and was **strictly slower on every single case**:
     - `workshop gated`: `2.392 -> 5.697 ms` (**`2.38×` slower**); `workshop s4`: `6.450 -> 10.039 ms` (**`1.56×` slower**).
     - `blog_spheres gated`: `1.260 -> 2.290 ms` (**`1.82×` slower**); `blog_spheres s4`: `2.338 -> 4.154 ms` (**`1.78×` slower**).
   - Steps `16–63` hold only `17.1%` of ray visits yet burn **`68.4%` (`3.903 ms`)** of total time because `< 82` dense warps remain after step 20 (`49` lanes at step 40 still pay `81.9 µs`). Proves **hardware sub-warp continuation / RTU autonomous ray-splitting queues** are needed to capture the `1.80×–1.87×` (local-rate) to `12.9×–21.9×` (peak-rate) headroom.
3. **Async-Compute Cross-Engine Overlap & Shared Memory-Hierarchy Interference**:
   - Running `solve_gpu` (`Queue Family 0`) concurrently with `transport_build` or `Flight` (`Queue Family 2`, dedicated Async Compute) on `workshop` (`250.5 MiB` tables) slows `solve` by only `1.01×–1.10×`, while **slowing `transport` by `1.77×`** and **`Flight` by `1.69×`** (net GPU-only overlap `1.047×` / `1.008×`, wall speedup `1.31×` / `1.29×`).
   - **Controlled Footprint Isolation** (`alu` vs `1 MiB` ring vs `64 MiB` ring on Queue A holding Queue B fixed): `workshop` `Flight` slowdown jumps **`1.07× -> 1.17× -> 1.72×`** (`enclosure` `Flight`: **`1.12× -> 1.25× -> 2.00×`**), directly implicating **shared L2/DRAM memory-hierarchy interference** rather than SM ALU contention and motivating **RTU BVH Cache Pinning / L2 Way Isolation** in `SpectraSim-RT`/`SpectraSim-GF`.
4. **Fixed-Function RT Core Ordered Multi-Hit Cliff vs Bundle Coherence (`bench_rt_multihit.comp`)**:
   - On `workshop Scene-TLAS` (`1.66M` real `formula_tau` rays): `Mode A` opaque closest-hit **`2.430 Grays/s`** (`0.684 ms`) -> `Mode B` non-opaque candidates `1.454 Grays/s` (`1.67×`) -> `Mode C` in-shader sort + Möller-Trumbore `1.080 Grays/s` (`2.25×`, **silently missing `100,080` = `3.94%` closed-edge hits**) -> `Mode D` exact closed-edge stackless local BVH recovery **`0.0659 Grays/s` (`25.2 ms`, `36.89×` slower; `93.9%` of runtime spent solely on closed-edge recovery!)**.
   - **Coherence Reality Check**: Sweeping `1..256` consecutive stratified rays vs fully shuffled rays on `Region-TLAS` (`216` faces) yields `0.965×–1.018×` (`~8.0 Grays/s`), proving the tiny convex-hull TLAS already fits in cache; **conservative boundary reporting + hardware K-Hit ordered multi-hit** has vastly higher architectural ROI than a small-TLAS packet unit.

### 10.3 Integrated Main-Branch Verification (All 15 Vulkan Targets, `feat/vulkan`)

- **Build**: All **15 Vulkan executables** (`vk_probe`, `vk_scene_check`, `vk_solve_check`, `vk_raster_check`, `vk_material_check`, `vk_read_scene`, `vk_pathtrace`, `vk_render_gaze`, `vk_arch_profile`, `vk_operator_build_check`, `vk_caustic_check`, `vk_snapshot_replay`, `vk_operator_synth_check`, `vk_hw_bottleneck_solve`, `vk_hw_bottleneck_rt`) built with **`0` compiler warnings** (`-Wall -Wextra -Wpedantic`); all **43 SPIR-V modules** compiled with `-O` and validated with `spirv-val --target-env vulkan1.3`.
- **Backend Layering**: `python3 tools/backend_includes.py` = **`0` violations** (`368 files, 8,535 includes`).
- **Integrated Genuine Khronos + Sync Validation (`libVkLayer_khronos_validation.so` + `SYNCHRONIZATION_VALIDATION_EXT`)**: **`0` errors / `0` sync hazards / `0` leaks** across `vk_snapshot_replay` (`enclosure`, `workshop`), `vk_operator_synth_check` (`enclosure --audit`), `vk_hw_bottleneck_solve` (`enclosure`), and `vk_hw_bottleneck_rt` (`enclosure`, including multi-queue async sync). Visual replay of `reading_room` (`178` cells, `3,904` lights) and `arcade` (`1.39M` tris) verified artifact-free with bit-exact CRC32 parity.

---

## 11. Phase 7: Universal Real-Time Game-Engine Hybrid GI Prototype (`vk_hybrid_realtime`)

Phase 7 proves end-to-end deployability of Vulkan Pluma inside a real-time game-engine architecture by building four orthogonal GPU-resident hybrid subsystems (`P7-W1..W4`, pure Vulkan 1.3 GLSL 460 + classic `VkRenderPass` + Compute `VK_KHR_ray_query`, `0` backend layering violations) and wiring them together zero-copy in **`vk_hybrid_realtime`**. Detailed standalone verification reports live in [docs/p7_w1_amortized_report.md](p7_w1_amortized_report.md), [docs/p7_w2_restir_report.md](p7_w2_restir_report.md), [docs/p7_w3_actor_report.md](p7_w3_actor_report.md), and [docs/p7_w4_denoiser_report.md](p7_w4_denoiser_report.md).

### 11.1 Four Composable Real-Time Hybrid Subsystems

1. **Amortized Multi-Frame Linear `U8` Pluma GI & Live Relighting (`bolt_vulkan_amortized`, `hybrid_amortized_solve.{hpp,cpp}`, `hybrid_{solve_u8,patch_update}.comp`, `vk_hybrid_amortized_check`)**:
   - Compresses `F`/`G`/`H` operator weights on GPU to per-row linear `U8` (`unpackUnorm4x8` + FP32 accumulation), reducing total operator table VRAM **`39.61%–57.22%` vs FP32** and **`23.24%–31.54%` vs FP16** (`workshop`: `162.68 MiB`, `reading_room`: `262.38 MiB`, `enclosure`: `4.33 MiB`), with converged field error **`0.0237%–0.0676%`** and **`1.11×–1.42×`** faster per-round speed than FP16 (`workshop`: `0.422 ms/round`).
   - Runs `k=2` amortized warm-start rounds + GPU cell incident reduction + patch/emission/sky relight in **`0.858 ms/frame`** (`workshop`), **`1.851 ms/frame`** (`reading_room`), and **`0.081 ms/frame`** (`enclosure`) solo on RTX 3090. With optional cached light-group responses + spatial residual calibration, sudden lighting cuts reach **`45.81 dB`** (spot off), **`87.70 dB`** (strip off), **`156.89 dB`** (color tint), and exact black on **frame `+0` (`< 1.0 ms`)**.
2. **Real-Time Compute ReSTIR DI (`bolt_vulkan_restir`, `hybrid_restir_di.{hpp,cpp}`, `hybrid_restir_{common.glsl,initial.comp,temporal.comp,spatial.comp,shade.comp}`, `vk_hybrid_restir_check`)**:
   - Power-weighted Walker Alias Table (`O(1)` sampling across area + spot + point lights, `0`-light safe on `arcade`), 4-pass spatiotemporal unbiased MIS resampling with `<= 2` shadow rays/pixel, `16`-trial signed mean bias **`<= 0.23%`** across all scenes (`0` NaN/Inf).
   - Beats 1-spp NEE by **`+8.24 dB`** (`reading_room`, 3,904 lights) and **`+12.07 dB`** (`workshop`, cutting HDR outliers `8,000 -> 96`). Solo RTX 3090 1080p runtime: **`2.279 ms`** on `reading_room` (**`256×` faster** than `584.01 ms` `O(L)` enumeration), **`2.103 ms`** on `workshop`, **`1.660 ms`** on `enclosure`.
3. **Dynamic Articulated & Deforming Non-Cell Actor Hybrid Layer (`bolt_vulkan_actor`, `hybrid_dynamic_actor.{hpp,cpp}`, `hybrid_actor_{deform.comp,vis.vert,vis.frag,shade.comp}`, `vk_hybrid_actor_check`)**:
   - 9,028-triangle articulated walking robot + GPU vertex-deformed waving cape rendered into the solved Pluma room with **ZERO convex-cell, `F`, or `H` rebuilds**.
   - In-place BLAS refit (`0.095 ms`) + combined TLAS update (`0.016 ms`) + classic `VkRenderPass` (`LOAD_OP_LOAD`, **`0 / 4,147,200`** depth/vis mismatches behind & in front of props) + `RG16F` motion vectors (max reprojection error **`0.0156 px`**) + bidirectional Pluma GI (**`+24.83%–+29.61%`** warm wall color-bleed on neutral armor) + moving floor shadow & contact AO. Solo overhead: **`0.793 ms`** (`workshop`), **`0.511 ms`** (`enclosure`).
4. **Albedo-Demodulated SVGF + 3-Pass À-Trous Wavelet + YCoCg TAA (`bolt_vulkan_denoiser`, `hybrid_denoiser.{hpp,cpp}`, `hybrid_{gbuffer,svgf_temporal,svgf_atrous,taa}.comp`, `vk_hybrid_denoiser_check`)**:
   - Beats raw `g=2` in PSNR and linear MAE vs 512-spp `vk_pathtrace` on **all 4 scenes** (`enclosure +4.35 dB / -31.8% MAE`, `reading_room +1.98 dB / -25.5% MAE`, `blog_spheres +0.54 dB / -8.3% MAE`, `workshop +0.27 dB / -4.2% MAE`), retaining **`99.99%`** pegboard / **`98.96%`** brick grout sharpness with zero ghosting on cuts/blackouts/relights.
   - Solo RTX 3090 1080p total denoiser cost: **`1.277–1.328 ms`**.

### 11.2 Unified 5-Stage Zero-Copy Engine (`vk_hybrid_realtime`, Solo RTX 3090 GPU 1, 1920×1080, `n=8 K=4`, `k=2`, `g=1`)

`vk_hybrid_realtime` chains all subsystems GPU-resident without host readbacks:
`AmortizedSolverGpu (k=2 U8 GI + patch relight)` → `RasterizerGpu (classic VkRenderPass room vis)` → `FlightReaderGpu (g=1, output_rgb_buffer())` → `HybridDynamicActorGpu (deform + BLAS/TLAS + LOAD_OP_LOAD vis + GI + floor shadow/AO)` → `hybrid_realtime_bridge.comp (0.096 ms vec4/RG16F -> packed RGB/vec2)` → `HybridDenoiserGpu (G-buffer with actor-bit bypass + SVGF + 3-pass À-Trous + YCoCg TAA)`, plus standalone `HybridRestirDiGpu` measurement on the same camera path.

| Scene (`1920×1080`, solo GPU 1) | U8 Table (vs FP16) | Amortized GI (`k=2`) | Room Vis | Flight (`g=1`) | Dynamic Actor (+Bridge) | SVGF + À-Trous + TAA | **Unified Frame Median (`p95`)** | **Real-Time FPS** | Standalone ReSTIR DI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`enclosure`** (`36.6K` tris, `2` lights, +robot, `60f`) | `4.33 MiB` (`5.64`) | `0.081 ms` | `0.105 ms` | `0.802 ms` | `0.511 ms` (`+0.098`) | `1.277 ms` | **`2.876 ms` (`2.899`)** | **`347.8 FPS`** | `1.660 ms` |
| **`reading_room`** (`225K` tris, **`3,904` lights**, `30f`) | `262.38 MiB` (`376.0`) | `1.851 ms` | `0.176 ms` | `2.715 ms` | `—` | `1.295 ms` | **`6.082 ms` (`6.701`)** | **`164.4 FPS`** | `2.279 ms` (`256×` vs `O(L)`) |
| **`workshop`** (`267K` tris, `15` lights, +robot, `60f`) | `162.68 MiB` (`237.6`) | `0.858 ms` | `0.179 ms` | `5.109 ms` | `0.793 ms` (`+0.096`) | `1.328 ms` | **`8.353 ms` (`9.298`)** | **`119.7 FPS`** | `2.103 ms` |

### 11.3 Integrated Main-Branch Verification (All 20 Vulkan Targets, `feat/vulkan`)

- **Build**: All **20 Vulkan executables** (`15` from Phases 1–6 + `vk_hybrid_amortized_check`, `vk_hybrid_restir_check`, `vk_hybrid_actor_check`, `vk_hybrid_denoiser_check`, `vk_hybrid_realtime`) built with **`0` compiler warnings** (`-Wall -Wextra -Wpedantic`); all **61 SPIR-V modules** compiled with `-O` and validated with `spirv-val --target-env vulkan1.3`.
- **Backend Layering**: `python3 tools/backend_includes.py` = **`0` violations**.
- **Genuine Khronos + Sync Validation (`libVkLayer_khronos_validation.so` + `SYNCHRONIZATION_VALIDATION_EXT`)**: **`0` errors / `0` sync hazards / `0` leaks / `0` NaN or negative RGB** across all four standalone checkers (`vk_hybrid_{amortized,restir,actor,denoiser}_check`) and the unified 5-stage `vk_hybrid_realtime` engine (`UNIFIED_RT_ZERO_VAL_ERRORS`). Visually inspected across all 4 module galleries and the 6-frame 1080p `workshop` unified storyboard (moving camera + walking robot behind/in front of stools + live Neutral → Twilight Blue → Golden Boost lighting transitions).

## 12. Browser flight workbench over SSH

### 12.1 Run and verify

From the repository root, use a Vulkan SDK with glslc, spirv-val and the Khronos validation layer, the NVIDIA driver ICD, Ninja, a C++20 compiler and Python 3.8+ with Pillow. The server needs no frontend build or third-party WebSocket library. Prefer a system Python with libjpeg-turbo and `os.memfd_create`. All measurements here used device 0.

```sh
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=12
cmake -S cpp -B cpp/out/build -G Ninja -DBOLT_WITH_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-11
cmake --build cpp/out/build --target vk_hybrid_roam vk_pathtrace --parallel 8
python3 tools/backend_includes.py
python3 tools/vk_web_roam/server.py --device 0 --prepare all
python3 tools/vk_web_roam/server.py --device 0 --scene workshop --resolution 1280x720 --quality 84
```

The optional preparation step builds four missing snapshots with `vk_snapshot_replay --dump … --fp16 --n 8 --K 4 --g 1 --reps 1` at 320×180. The server otherwise builds them on demand. Allow several minutes for the first launch and about 926 MiB for the cache. Pass a fresh `--cache-dir` after upstream scene or snapshot changes. The server and checker accept `--build-dir`, `--cache-dir` and `--pipe`. JPEG quality ranges from 70 to 92. Default `--host 127.0.0.1 --port 8766` supports one active controller. Keep this unauthenticated service on loopback.

On the client, run `ssh -N -L 8766:127.0.0.1:8766 <host>`, then open [the workbench](http://127.0.0.1:8766/). Drag to look around, scroll to change horizontal field of view, use WASD to fly, QE for altitude, ZC for roll, Shift to accelerate, Space to pause, 1–3 for presets, R to return, H for telemetry, F for fullscreen and P for PNG. Use the split button and drag the divider. The XZ pad moves the actor or point lamp. Moving a dark lamp sets its power to 2. The floor plan shows bounds, without collision constraints. The PNG captures the displayed sequence's pre-JPEG RGB8 buffer without controls. Close the tab to release the renderer. Ctrl+C stops the server. An idle WebSocket times out after 120 seconds by default.

Stop the manual server before running the checker. Each invocation owns its HTTP listener, one persistent renderer and its output directory.

```sh
python3 tools/vk_web_roam/check.py --device 0 --validation --out cpp/out/roam/check-val
python3 tools/vk_web_roam/check.py --device 0 --frames 300 --out cpp/out/roam/check-frames
python3 tools/vk_web_roam/check.py --device 0 --soak 6000 --out cpp/out/roam/check-soak
```

### 12.2 State, history and lighting

* `tools/vk_web_roam/server.py` serves three local files and a masked WebSocket at `/ws`. The opening JSON `hello` supplies scenes, camera presets, initial state, modes and sizes. Send `{"type":"frame","seq":1,"state":{"split":true,"mode_left":"hybrid","mode_right":"pathtrace","split_x":0.5}}`. Each validated patch updates the previous state atomically. Optional `status` messages precede one `frame` JSON with the same sequence number and one binary JPEG. Invalid controls produce `error` and retain the last state. See `controls.py` for field limits and the exact stdin text protocol.
* `cpp/apps/vulkan/vk_hybrid_roam.cpp` keeps a Vulkan context, static dual acceleration structures, solver, camera visibility, ReSTIR reservoirs, actor, denoiser and PT resources alive across frames. Scene changes rebuild the world in that process. Resolution changes rebuild view targets. The default output is newline-delimited JSON followed by exactly `width × height × 3` RGB8 bytes. With `--rgb-fd FD` the renderer publishes RGB to one shared slot before writing the header. The server copies it before the next request. The two transports matched on 102/102 CRCs.
* Flight uses horizontal FOV. The second preset converts the scene kit's vertical FOV for a 16:9 frame. Smooth motion retains SVGF/TAA history. A cut occurs on explicit reset, scene or size changes, relighting, translation over 0.45 m, FOV change over 8°, pitch change over 0.25 rad or yaw/roll delta with cosine below 0.97. Switching the actor or primary direct method resets the room filters. PT also resets after any camera change or re-entering PT. Changing exposure or moving an interior divider preserves PT samples.
* `hybrid` combines amortized U8 indirect illumination (1–6 rounds), Flight, optional ReSTIR for primary diffuse local lights, actor and SVGF/TAA. `u8_raw` shows the pre-filter composite. Sky, directional, secondary, alpha and sharp paths retain their Flight lighting. The actor has per-frame deformation, BLAS refit, motion, contact and cast shadow passes. Its static light probes follow global gain. The interactive actor pass approximates large area-emitter lists with at most 32 stratified representatives.
* `restir` is direct local lighting on the static room. `pathtrace` is progressive room PT, one sample per frame by default. Both omit the dynamic actor, so pose changes do not invalidate PT. Disable the actor for matched comparisons. `debug_normal` and `debug_albedo` combine the static G-buffer with deformed actor normals and material colours reconstructed at display time. The pad lamp affects direct lighting, shadows and PT. Its new indirect bounce is absent from the precomputed U8 field. Global gain scales both the existing indirect response and the emitters. Up to two spot and point emitters, including the draggable lamp, are evaluated explicitly when the scene supplies an area-light proposal. Section 12.7 covers the fallback. A gain change updates solver lamps before the mobile lamp is rewritten. Section 12.10 covers recovery from zero gain and the extra memory for the cached indirect response.
* `total_ms` sums GPU timestamp scopes for U8 including patch work, visibility plus Flight, ReSTIR, actor including bridge, denoiser, PT and display packing plus transfer. Nested counters such as `blas_refit_ms` must not be added again. It excludes setup, command submission gaps, CPU readback, JPEG and networking. `gpu_fps` is its reciprocal rate. Server `fps` smooths consecutive encoded replies. The HUD counts decoded browser draws and reports round trip separately.

### 12.3 Measured results on one RTX 3090

Historical streaming baseline from the build at `4b4a6f8f` before the actor inspection, snapshot and lighting changes. Release build, device 0, loopback, system Python 3.8 with Pillow 7, quality 84, shared memory. Each row follows the same sinusoidal camera and actor motion with Hybrid, ReSTIR, actor and two U8 rounds enabled. Exclude the initial frame and 24 warm-ups, then count 300 complete JPEG replies. Wall time runs from sending a request until the last binary byte arrives. This excludes client decoding and SSH latency. Columns with three numbers give p50 / p95 / p99 in milliseconds. Individual pass values are medians and need not add to the median total.

| Scene | Size | Received FPS | GPU total | Wall | U8 | Vis + Flight | Actor | ReSTIR | Filter | Output | JPEG |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| workshop | 1280x720 | 29.145 | 11.60 / 14.21 / 14.58 | 35.39 / 40.46 / 42.14 | 1.583 | 5.893 | 0.982 | 1.813 | 1.123 | 0.301 | 10.421 |
| workshop | 1920x1080 | 19.862 | 18.90 / 20.05 / 20.42 | 50.55 / 55.20 / 56.24 | 1.605 | 7.884 | 1.834 | 4.391 | 2.537 | 0.670 | 16.657 |
| enclosure | 1280x720 | 36.988 | 7.10 / 9.86 / 9.88 | 26.89 / 30.79 / 34.83 | 0.240 | 0.995 | 1.335 | 2.950 | 1.272 | 0.315 | 7.908 |
| enclosure | 1920x1080 | 20.335 | 18.09 / 19.07 / 19.10 | 49.04 / 52.57 / 55.38 | 0.303 | 2.686 | 2.727 | 8.448 | 3.270 | 0.682 | 15.720 |
| reading_room | 1280x720 | 28.531 | 13.23 / 13.55 / 13.74 | 34.90 / 38.00 / 40.25 | 3.603 | 3.984 | 1.913 | 2.246 | 1.139 | 0.305 | 9.329 |
| reading_room | 1920x1080 | 19.486 | 19.75 / 20.23 / 20.41 | 51.04 / 55.37 / 60.99 | 3.575 | 5.090 | 3.123 | 4.533 | 2.493 | 0.670 | 16.543 |
| blog_spheres | 1280x720 | 32.205 | 10.18 / 12.08 / 12.31 | 31.25 / 34.69 / 37.57 | 0.316 | 4.937 | 1.076 | 2.314 | 1.242 | 0.310 | 8.820 |
| blog_spheres | 1920x1080 | 20.192 | 19.21 / 19.88 / 20.00 | 49.48 / 52.83 / 54.36 | 0.329 | 8.287 | 1.764 | 5.304 | 2.781 | 0.678 | 15.559 |

The separate 89-frame Khronos run confirmed the synchronization feature in the layer's active settings and observed layer unload. It reported zero validation errors, synchronization hazards, leaks, non-finite paths and invalid pixels. HTTP returned 200 and WebSocket upgraded with 101. The camera move changed grayscale by 15.292 levels on average. Changed-pixel centroids moved from 59.5% to 30.0% of image width when dragging the actor. For five lighting states, the aligned right-hand PT crop after five samples matched PT alone exactly. Switching from no lamp to right, left, half gain, then off changed the crop by 41.45, 15.71, 25.37 and 9.95 grayscale levels. Validated hot switches into enclosure, reading room, spheres and workshop took 991, 2069, 1072 and 1543 ms, including the first frame.

The 6000-frame soak used 10 cycles of all four scenes at 1080p, changing the divider, path tracing and iteration count. One child survived the full sequence. Device-wide memory at the end of each cycle was 1334 MiB in all ten measurements, then 4 MiB after exit. Chrome also exercised input, lamp and actor dragging, pause, split, 1080p snapshot download, fullscreen, hot switches and responsive sizes from 340 to 1920 pixels wide with no JavaScript errors.

### 12.4 Matched quality audit

The optional audit needs NumPy in addition to Pillow. Use the same prepared snapshots as the viewer. The table below records the original all-light proposal at `4b4a6f8f`. Current defaults use the small-lamp split described in Section 12.7.

```sh
ref=cpp/out/roam/reference
mkdir -p "$ref"
for scene in workshop enclosure reading_room blog_spheres; do
  cpp/out/build/vk_pathtrace --device 0 --spp 4096 --batch-spp 4 --stream 65537 --tag ref4096 --out "$ref" "$scene" 1920 1080
done
python3 tools/vk_web_roam/quality.py --device 0 --samples 512 --references "$ref"
python3 tools/vk_web_roam/quality.py --device 0 --flythrough --samples 1024 --out cpp/out/roam/flythrough
```

All values below use full-HD pre-JPEG RGB8 with zero exposure compensation, Reinhard mapping and gamma 2.2. Static columns compare the original camera without actor or mobile lamp to independent 4096 spp PT. The moving column averages nine PSNR values over a 121-frame continuous flight without the actor. Each fifteenth camera position was held for an independent reference. The conservative counter limit reduced the requested eight-sample batch to five, yielding 1025 spp at the final whole batch. Separate actor-motion runs checked refits on every frame, uninterrupted history until a hard cut, and finite pixels.

| Scene | Raw + DI, 64th frame | Hybrid native, 64th | Hybrid + DI, 64th | PT 1 spp | PT 64 spp | PT 512 spp | Moving Hybrid + DI mean / minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| workshop | 27.833 | 31.669 | 30.867 | 18.672 | 30.453 | 35.131 | 29.105 / 28.588 |
| enclosure | 35.871 | 43.587 | 44.543 | 20.302 | 37.783 | 45.952 | 44.840 / 44.135 |
| reading_room | 29.232 | 32.713 | 32.904 | 15.962 | 28.285 | 34.585 | 32.087 / 31.650 |
| blog_spheres | 32.968 | 35.666 | 35.633 | 25.319 | 34.055 | 41.251 | 35.330 / 35.151 |

These are display-domain dB values. They do not establish radiometric agreement. The original all-light ReSTIR proposal reduced static PSNR in the workshop and left speckle below the table. Use the direct-light toggle for a native comparison. A 64-frame denoised image and a 64 spp PT image have different costs. For limited GPU time, run `vk_pathtrace --time-budget-ms T --batch-spp 1 --ref-npy REF` with the same scene and size, using the actual completed sample count and time. The following illustrative pilot runs crossed each target at a whole-sample boundary. These runs were separate from the controlled streaming benchmark.

| Scene | 16.67 ms target, spp / actual ms | 33.33 ms | 50 ms |
|---|---:|---:|---:|
| workshop | 2 / 25.216 | 3 / 41.552 | 4 / 55.306 |
| enclosure | 3 / 21.025 | 5 / 35.065 | 8 / 56.109 |
| reading_room | 1 / 20.093 | 2 / 40.266 | 3 / 60.208 |
| blog_spheres | 2 / 17.461 | 4 / 36.016 | 6 / 54.077 |

### 12.5 Actor surface inspection

The denoiser deliberately bypasses dynamic geometry. The display shader instead checks the actor bit in the visibility image, reads the three deformed vertices and interpolates the local position and normal with the raster barycentrics. The deformer already compensates for lateral scaling. The display pass applies the same uniform instance scale and rotation as the actor shader, normalizes, and orients the result toward the camera. Normal RGB8 encodes `0.5 + 0.5 × n` linearly. Albedo uses the shared eight-entry material palette and gamma 2.2. Exposure does not affect either view.

With NumPy and the workshop snapshot available, run `python3 tools/vk_web_roam/actor_debug.py --device 0 --validation`. Add `--baseline-build <previous-build-directory>` for an optional matched comparison to the executable and shaders from revision `4b4a6f8f`. Each build renders 13 frames at 640×360. Baseline comparison selects `--sample-all-lamps` in the current renderer to isolate the inspection change. PNGs and validation logs are under `cpp/out/roam/actor-debug`. This is a functional comparison on a shared RTX 3090 with about 3 GiB in other use. No performance claim follows from it.

| Workshop pose | Actor material pixels | Interior normal samples | Mean interior X, pixels | Minimum view cosine | Median view cosine |
|---|---:|---:|---:|---:|---:|
| Initial | 4781 | 3433 | 460.64 | 0.00571 | 0.84481 |
| Turned and moved | 4912 | 3674 | 305.80 | 0.00975 | 0.84764 |

All eight palette entries appeared in both poses. Every changed albedo pixel belonged to the former white silhouette. Across the 7107 interior samples, the largest normal length error was 0.006087, below the RGB8 bound `sqrt(3) / 255`. A two-pixel silhouette margin accounts for jitter between frames. The eight non-diagnostic or actor-hidden frames matched byte for byte, including Hybrid after a split PT frame. Both validation runs had zero non-finite pixels, validation errors, synchronization hazards or leaks.

### 12.6 Exact-frame PNG snapshots

The server retains up to three raw RGB8 frames per connection, at most 17.8 MiB at 1920×1080. Each `frame` request needs a distinct sequence number. The optional top-level `visible` field identifies the sequence currently on screen. For example, `{"type":"frame","seq":8,"visible":5,"state":{"split_x":0.72}}` keeps frame 5 available even if frames 6 and 7 were discarded after pause. When the window is full, the server evicts the oldest frame other than the acknowledged one. Omitting `visible` restores ordinary FIFO eviction.

The page sends `{"type":"snapshot","seq":N}` for the frame it actually drew. A `snapshot` JSON reply includes `scene`, `seq`, `frame`, `width`, `height`, `pt_spp` and `png_bytes`, followed by one binary PNG. If the sequence has left the window, the response is `{"type":"expired","seq":N}` without binary data. The server never substitutes another frame. The PNG preserves the GPU's tone-mapped RGB8 values and excludes onscreen controls. It does not export linear HDR.

After preparing workshop, run `python3 tools/vk_web_roam/check.py --device 0 --validation --snapshots --out cpp/out/roam/final-shot`. The six-frame test on the shared RTX 3090 rejected a malformed acknowledgement, returned five PNGs and sent three expected expiry notices. The paused image survived two skipped renders and the next edit. Repeated split snapshots were identical. PT advanced from one to two samples on the next render. Both the initial frame and the actor material PNG matched direct rendering byte for byte (691200 bytes each). The initial JPEG differed by 1.945 grayscale levels on average with the current lighting at quality 84. A separate 1280×720 Chrome session captured frame 8 in Hybrid and frame 15 after dragging the normal/albedo divider to 72%. Both downloads matched the visible sequences. Khronos and synchronization validation were active in both tests, with no errors, hazards or leaks.

### 12.7 Stable local illumination and reset checks

A bright spot above the workbench often won a sample even where the tabletop blocked its path to the floor. Testing more candidates still left a noisy shadow. `HybridRestirDiGpu` now accepts an optional fourth constructor parameter, `exact_lamp_budget`. The library default of zero preserves the all-light proposal. The viewer passes two. When the combined point and spot count fits that budget and the area emitters have positive power, the alias table is normalized over area emitters only. The shading pass adds each remaining lamp once with its BRDF, geometric factor and visibility. No proposal factor applies to this sum. The room gain scales the combined result. If the budget does not cover the full group or the area proposal is empty, the original all-light sampler handles the entire list. Explicit evaluation can add shadow rays. The shared-device tests below assess correctness and image quality only.

Run both short checks with Pillow, NumPy and prepared snapshots.

```sh
python3 tools/vk_web_roam/light_check.py --device 0 --validation --out cpp/out/roam/light-matched
python3 tools/vk_web_roam/light_check.py --device 0 --validation --other-scenes --out cpp/out/roam/light-roundtrip
```

The workshop run compares `vk_hybrid_roam --sample-all-lamps` against the new default on a shared RTX 3090. Both runs start at the same 640×360 pinhole camera with the actor off, zero extra lamp power, zero exposure compensation, ReSTIR enabled and two GI iterations. The held-camera PT reference uses stream 65537 and 32 batches of eight samples at that same resolution. The table averages display-domain PSNR over frames 5–18. Temporal MAE averages absolute RGB8 changes to the preceding frame. The table shows inclusive pixel ranges measured from the upper left.

| Region | Prior PSNR (dB) | New PSNR (dB) | Prior temporal MAE | New temporal MAE |
|---|---:|---:|---:|---:|
| Full frame | 28.209 | 28.877 | 2.0885 | 1.8710 |
| Under bench, X 247–318, Y 236–266 | 22.598 | 37.588 | 4.2107 | 0.0645 |
| Stool shadow, X 164–202, Y 319–333 | 27.971 | 37.251 | 3.0454 | 0.0455 |

The all-light replay matched the previous executable byte for byte on the final workshop frame. The split test kept PT accumulation through an exposure adjustment. A small yaw change reset PT and retained the Hybrid filters. Changing the lamp or gain reset both. For a half-power change, the predicted encoded value is `255 × (0.5 × y / (1 − 0.5 × y))^(1/2.2)`, where `y = (full_power_code / 255)^2.2`. The largest PT discrepancy was 1.1043 RGB8 levels. Each scene went entirely black at zero gain. After restoring the light, the fixed-seed PT half matched its original pixels exactly.

| Lamp moved from X −0.8 to +0.8 | Left view | Left MAE | Right PT MAE |
|---|---|---:|---:|
| Workshop | Hybrid | 12.9132 | 12.6579 |
| Enclosure | ReSTIR DI | 21.6027 | 21.2089 |
| Spheres | ReSTIR DI | 25.9291 | 30.8362 |
| Reading room | ReSTIR DI | 21.2299 | 18.9981 |

Both checks save PNGs and per-process validation logs in their output directories. The workshop used eight PT samples per update and the other three used one. The runs reported zero invalid paths, non-finite pixels, synchronization hazards, validation errors or leaks. These local shadow results do not estimate full-HD streaming speed or quality on other camera paths.

### 12.8 Browser controls under simulated delivery delay

The page can send the next pose after receiving the frame metadata, while the current JPEG is still in transit. It estimates body delivery time with a moving average (30% newest sample) and subtracts the shortest of the last six request-to-header times to schedule the next send. Completion of the current body also wakes the sender. At most two frames can be awaiting delivery or decode. Pausing freezes the visible sequence and discards already issued requests from the display. Explicit edits still work while paused. The divider, view labels and XYZ readout use the displayed request.

The optional CPU replay uses a local Chrome or Chromium binary, Python 3.8+ and Pillow. It starts a temporary loopback listener, injects test code into a private copy of the page and removes the profile afterward. No renderer, scene cache or browser automation library is required. Run `python3 tools/vk_web_roam/browser_replay.py` for one check or reproduce the paired comparison with the following commands.

```sh
base=cpp/out/roam/web-baseline
mkdir -p "$base"
for file in index.html studio.css studio.js
do
    git show "e92c4f8e:tools/vk_web_roam/static/$file" > "$base/$file"
done
for trial in 1 2 3
do
    for delay in 0 45 110
    do
        python3 tools/vk_web_roam/browser_replay.py --request-ms 35 --body-ms "$delay" --compare-static "$base"
    done
done
```

The replay used headless Chrome 159 with GPU acceleration disabled, Python 3.8.10 and Pillow 7.0. It generated marked 640×360 RGB frames after a fixed 35 ms delay, encoded them through the real server and delayed each binary message in a serial output queue. Both viewers used the same server. The first two draws warmed up the page. Each trial took the median of 20 consecutive draw intervals and request-to-draw times, then held W for 470 ms and measured the time from key release to the first draw at the final camera coordinates. Values below are medians across three trials per setting. Each pair is the previous page at `e92c4f8e` followed by the page at `cdecf413`, in milliseconds.

| Injected binary delay | Draw interval | Request to draw | Key release to final pose |
|---:|---:|---:|---:|
| 0 | 40.85 → 40.75 | 43.50 → 43.55 | 62.4 → 58.3 |
| 45 | 86.45 → 45.90 | 89.20 → 89.45 | 129.3 → 87.2 |
| 110 | 151.65 → 112.15 | 154.60 → 154.65 | 280.0 → 204.3 |

Overlap shortened draw intervals when binary delivery was slow. Individual request-to-draw times rose slightly. Key release depends on where the event falls within a frame. At 45 ms body delay, the new release-to-display values ranged from 74.8 to 122.0 ms. These controlled timings exclude Vulkan, SSH and real link variability.

All nine updated runs held the camera still after key release, accepted the flight shortcut from a slider and stayed within the two-frame limit. Moving the divider and immediately pausing advanced the previous viewer by two sequence numbers in each trial. The updated viewer stayed on the same frame, with no divider or coordinate mismatches. All 27 PNG filenames and pixel markers matched the displayed sequence during playback, pause and a subsequent paused edit.

### 12.9 Session recovery and small screens

Only one controller can connect at a time. Each accepted session starts a new renderer on the first frame request. Retry preserves camera, scene controls and pause state. A disconnect clears held flight keys and the connection overlay ignores further flight input. On reconnect, frame numbers start at one, the pause cutoff is cleared and the timing graph restarts. An already paused page requests exactly one fresh frame. Use a new flight key press to move again.

```sh
for delay in 0 45 110
do
    python3 tools/vk_web_roam/browser_replay.py --sessions --body-ms "$delay"
done
```

This CPU test sends a focus-loss event, attempts a second control connection, drops the first socket without releasing W and presses the key again while offline. It retries during playback and while paused. The page at `8579b11b` failed the offline-key check. All six reconnects with the fix preserved the camera. Each paused retry produced one new frame and a matching PNG. The original controller stayed active after each duplicate connection attempt.

A separate Chrome test used the production server with a CPU subprocess replaying a fixed workshop frame over the shared RGB slot. A second controller returned HTTP 409. While connected, one renderer child and one shared descriptor were open. Disconnecting or closing the tab left zero of each. A fresh tab could then connect. Terminating the server with that tab active returned status zero with no child remaining. This tested process lifetime without Vulkan or any GPU timing measurement.

The same replay covered 19 Chrome viewports from 320 to 1366 CSS pixels wide. In short landscape windows the image consumed vertical drags for camera control while the pause button sat below the viewport. At 844×390 the image and pause button ended at Y 579 and 623 before the change, then Y 347 and 380 after it. Landscape layouts from 480 through 1000 pixels wide and up to 620 pixels tall now cap preview height. From 660 pixels wide the settings column scrolls independently. The split line draws behind labels while its handle remains in front. The checks found no horizontal overflow, clipped selector text or obscured labels. Simulated touch at 390 and 844 pixels wide and mouse input at 320 and 1024 moved the split from 53% to 69%. These are Chrome emulations. Physical phones and other browser engines were outside the test.

### 12.10 First frame after restoring room light

With global gain at zero the uncached U8 solver lost its indirect field. Multiplying that zero field could not restore the preceding illumination. One or two iterations left visible darkening on the bench wall and floor. A paused viewer kept that image until the next edit.

The viewer now passes `response_rounds=64` to `AmortizedSolverGpu` for its single fixed light group. On scene load the solver performs one additional 64-round solve and stores the unit response and right-hand side. On a gain change it predicts the indirect field from that response before running the selected 1–6 iterations. The mobile point lamp still changes only direct lighting and shadows. The cache belongs to the loaded room. Changing resolution keeps it and switching rooms releases it.

The two cached vectors cost 32 bytes per unknown. `Roam unit light cache` logs the total for the current scene. These counts exclude allocator overhead and other render targets.

| Scene | Added bytes | MiB |
|---|---:|---:|
| Workshop | 17654816 | 16.84 |
| Enclosure | 2478016 | 2.36 |
| Spheres | 4072448 | 3.88 |
| Reading room | 68691584 | 65.51 |

Run `python3 tools/vk_web_roam/blackout_check.py --device 0 --validation` with the workshop snapshot, Pillow and NumPy. For the prior implementation add `--baseline-build <build-directory>` containing the renderer and its shaders from `54bc382a`. Each build runs two fresh 9-frame processes at 1280×720. Both use the first workshop preset with the actor hidden, point-lamp power 2, default exposure and Hybrid on the left 678 columns. The right 602 columns use one PT sample. One process holds the global gain at 1. The other cycles 1 → 0 → 1. Both reset filters and PT every frame and use the same per-frame Halton jitter and direct-light seeds. Compare the third frame of each triple, in iteration order 2, 1 and 6. The regression allows Hybrid mean absolute error up to 0.05 RGB8 levels and requires exact PT.

| Iterations | Prior Hybrid MAE | Prior Hybrid max | Cached Hybrid MAE | Cached Hybrid max | PT max, both builds |
|---:|---:|---:|---:|---:|---:|
| 1 | 27.1124 | 218 | 0 | 0 | 0 |
| 2 | 9.4838 | 42 | 0 | 0 | 0 |
| 6 | 2.1213 | 10 | 0 | 0 | 0 |

A separate end-to-end Chrome check used the live Vulkan renderer at 1280×720, JPEG quality 84 and two GI rounds. It played 14 frames, disconnected with W held, received an additional A press offline and reconnected for 20 frames. Camera coordinates remained identical through reconnect. The new renderer, browser sequence and timing history all restarted at one. All six PNG downloads matched their displayed frame IDs. The final normal/albedo split at 72% retained the cyan and gold actor materials.

In this browser test, paused frame 10 had the lamp on, frame 11 was black (maximum 0) and frame 12 restored the light. Frames 10 and 12 use different jitter and direct-light samples. Their Hybrid MAE fell from 10.1895 to 1.4757, while the PT halves matched exactly. The matched-frame table isolates the effect of the light cut. Across builds, the initial view, lit frame 10, black frame 11 and actor frame 20 matched byte for byte. The 15-frame `light_check.py --other-scenes` check also passed after enabling the cache. The shared-device checks recorded zero invalid pixels, invalid paths, validation errors, synchronization hazards or leaks. The streaming and memory figures in Section 12.3 predate this change.
