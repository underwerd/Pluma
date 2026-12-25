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
| **Per-Cell Operators & Solver (M1b)** | `cpp/src/vulkan/operators_gpu.cpp`, `cpp/src/vulkan/solve_gpu.cpp`, `cpp/shaders/vulkan/solve_*.comp` | `vk_solve_check`: Per-cell sliced `GpuCellAssetTable` + CSR `GpuTransportLinks` + GPU-resident iterative solver (`rel L2 < 1e-7` at matched rounds) |
| **Classic RenderPass Raster (M1c)** | `cpp/src/vulkan/raster_gpu.cpp`, `cpp/shaders/vulkan/camera_vis.{vert,frag}`, `cpp/shaders/vulkan/lamp_map.{vert,frag}` | `vk_raster_check`: Classic `VkRenderPass` `RGBA32UI` Visibility Buffer + `D32_SFLOAT` depth + Lamp Shadow Maps (`>= 99.99%` cell parity vs CPU) |
| **Material Laws & RNG (M1d)** | `cpp/shaders/vulkan/keyed_rng.glsl`, `cpp/shaders/vulkan/material_eval.glsl`, `cpp/shaders/vulkan/material_check.comp` | `vk_material_check`: Binding-free GLSL 460 port of `keyed_uniform`, Lambert/Mirror/Glass/GGX+Kulla-Conty/Clearcoat/Opacity/NormalMap/Analytical Lamps (`<= 3.4e-5` max error, 11/11 groups PASS) |
| **Flight GPU Readout (M2)** | `cpp/src/vulkan/read_gpu.cpp`, `cpp/shaders/vulkan/flight_read.comp` | `vk_read_scene`: End-to-end Solve + Classic Raster VisBuffer + Unified-Stack Flight Readout (Direct NEE + Deterministic Glass Splitting + Narrow Metallic VNDF Glossy + Complementary Indirect Field) |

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
