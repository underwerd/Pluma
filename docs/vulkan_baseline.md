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

## 3. Swarm Module Ownership (Disjoint File Boundaries)

| Role | Owned Files | Deliverable & Gate |
| :--- | :--- | :--- |
| **Leader (M0 + Integration)** | `cpp/include/bolt/vulkan/*.hpp`, `cpp/shaders/vulkan/common.glsl`, `cpp/src/vulkan/CMakeLists.txt`, `cpp/src/vulkan/context.cpp`, `cpp/apps/vulkan/vk_probe.cpp`, `cpp/src/vulkan/read_gpu.cpp`, `cpp/shaders/vulkan/flight_read.comp`, `cpp/apps/vulkan/vk_read_scene.cpp` | M0 `vk_probe` PASS on RTX 3090; M2 end-to-end `vk_read_scene` `.npy`/`.ppm` parity + 3090 per-pass GPU timestamps |
| **W1 (`qodercli`)** | `cpp/src/vulkan/scene_gpu.cpp`, `cpp/shaders/vulkan/scene_ray_check.comp`, `cpp/apps/vulkan/vk_scene_check.cpp` | `GpuScene` + `Scene-BLAS/TLAS` + `Region-BLAS/TLAS` + `rayQuery` hit parity vs CPU |
| **W2 (`qodercli`)** | `cpp/src/vulkan/operators_gpu.cpp`, `cpp/src/vulkan/solve_gpu.cpp`, `cpp/shaders/vulkan/solve_*.comp`, `cpp/apps/vulkan/vk_solve_check.cpp` | Per-cell sliced `CellAssetTable` + `TransportLinks` + GPU-resident `u = Au + b` solver; GPU `u`/`in_field` vs CPU `rel L2 < 1e-4` |
| **W3 (`qodercli`)** | `cpp/src/vulkan/raster_gpu.cpp`, `cpp/shaders/vulkan/camera_vis.{vert,frag}`, `cpp/shaders/vulkan/lamp_map.{vert,frag}`, `cpp/apps/vulkan/vk_raster_check.cpp` | Classic `VkRenderPass` Camera Visibility Buffer + Lamp Shadow Maps; pixel `cell_id` & depth parity vs CPU `pencil/raster.cpp` |
| **W4 (`qodercli`)** | `cpp/shaders/vulkan/keyed_rng.glsl`, `cpp/shaders/vulkan/material_eval.glsl`, `cpp/shaders/vulkan/material_check.comp`, `cpp/apps/vulkan/vk_material_check.cpp` | Exact GLSL 460 port of `keyed_uniform`, Lambert/Mirror/Glass/GGX/Clearcoat/Opacity/NormalMap + GPU vs CPU parity (`< 1e-4`) |
