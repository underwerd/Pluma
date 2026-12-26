# Dynamic actors in a solved Pluma room

## What changes when the robot moves

**First step — keep the room fixed.** The checker assembles one live Flight frame, uploads the room and solved complementary field once, and retains the original static visibility pass. No actor enters a convex cell's geometry, carrier, F or H. Movement changes the actor's vertices, its acceleration structures and the final picture. It never triggers an operator build or a solve.

**Second step — update geometry and visibility.** The 9,028-triangle robot has white diffuse armour, brass joints, a reflective visor, articulated legs and arms, and a pleated cape. A moving camera and the waving cape both require previous surface positions. The GPU saves the last vertex array, updates the rig and cloth, refits one BLAS and updates the combined TLAS. A depth-tested draw loads the original room attachments. Independent room and robot draws check both depth orders against a stool and the enclosure.

**Third step — exchange light.** Free space often has no surface patches. Static probes gather the light leaving surrounding surfaces, while the current surface cell supplies a local correction. A shadow ray that crosses the robot may already be blocked by a stool. A second visibility test prevents subtracting that light twice. A depth-aware filter softens the area shadows and leaves the spotlight edge sharp.

The layer supports one moving instance per target. It supplies local shadows, contact occlusion and room light on the actor. Light reflected by the robot is not propagated back through the global solve. Multiple actors, changing light sources and animation collisions would require additional integration.

## Integration contract

Link `bolt_vulkan_actor` and include `bolt/vulkan/hybrid_dynamic_actor.hpp`. Keep the context, scene, visibility target, field and static RGB storage alive through layer destruction. The actor owns its own framebuffer, acceleration structures, pipelines, scratch, probe cache, motion view and output buffers.

1. Create `HybridDynamicActorGpu(ctx, scene, vis)`. The constructor builds the initial pose, BLAS and TLAS once. Both structures use `VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR`. Scratch capacity covers both build and update and uses the device's alignment.
2. Call `bind_flight(field, static_rgb)` once for that static scene and target. Use a tightly packed linear fp32 RGB storage buffer with three floats per pixel. The checker obtains this from `FlightReaderGpu::read` and stages it back to a persistent buffer because the reader owns its private GPU output. Refresh the RGB contents when the camera changes. Recreate the layer if the field or target changes.
3. Before each actor draw, run `RasterizerGpu::render_camera_visibility` with the matching camera. Run any static Flight read before actor tags enter the buffer. Both images enter and leave the actor pass in `GENERAL`. The fixed-view benchmark reuses RGB but redraws room visibility and depth each frame.
4. Call `render(camera, pose, reset_history)`. The synchronous single-queue call returns independent GPU timestamp scopes. Set the reset flag on camera cuts. Without a Flight binding the call updates geometry and visibility alone. The pose supplies world translation, positive uniform scale, yaw and gait phase in radians. Local +X is forward and +Y is up. The optional breadth factor scales local Z in (0, 1] with inverse-transpose normal correction. It is fixed at 0.68 in the narrow workshop aisle and 1 in the enclosure.
5. Consume `output()` as fp32 RGB plus a diagnostic fourth lane, field-only irradiance luminance on the actor or contact AO in the room. On actor pixels `indirect()` contains the incident bounce RGB before actor material and direct lighting, plus world normal X. Room lanes are scratch. Sample `motion_view()` as `VK_FORMAT_R16G16_SFLOAT` or unpack `motion()` as two half floats. Motion is previous minus current pixel centre in top-left coordinates. Previous projection behind the camera is clamped to finite half range. Sky reprojection uses rotation alone.

### Geometry and synchronization

Each nonempty `GpuScene::scene_blases` entry keeps its identity transform and cell index under mask 1. The last instance uses custom index `0x00FFFFFF` and mask 2. The deform shader writes only the three transform rows of this instance, preserving flags, mask and address. The same transform drives raster and shading. The local vertex stream has a 32-byte stride. `curr_verts()` stores position plus part and normal plus material. `prev_verts()` stores one local position per unindexed corner. A reset copies the new pose into both histories.

A compute-write barrier exposes vertices and instance rows to acceleration-structure builds and vertex input. BLAS and TLAS each use `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` with identical source and destination handles. Build-write barriers make the refit available before TLAS update and compute queries. The classic single-sample `VkRenderPass` loads and stores RGBA32UI and D32 with `LESS` depth testing. External dependencies cover attachment access, compute and transfer reads. Visibility X is `0x80000000 | part`, Y is the zero-based actor triangle, and Z/W are the float bits of perspective-correct barycentrics for corners one and two. Check the all-ones miss first. Compute barriers order actor, room and penumbra dispatches.

### Irradiance and shadow estimates

- One static compute specialization traces 96 sphere directions per node on a 24 × 16 × 24 lattice over the scene bounds. Each non-emissive hit uses the existing Flight CSR grid lookup, triangle fallback, texture and diffuse reflectance. It adds shadow-tested direct light reflected by that surface to the solved complementary contribution. Six cosine lobes per node are trilinearly interpolated and combined with squared normal components. The fourth lane tracks the complementary term separately.
- Each actor pixel uses a Region-TLAS ray, AABB and opposing exit check for bounded regions. In open space it selects the facing region or the nearest bounded cell with patches. The local CSR lookup takes at most 12 stratified references, weighted by patch area, both facing cosines and inverse squared distance softened by patch radius. It blends up to 16% local incident light with the probe estimate. The nearest-bounds fallback scans cells, while the grid lookup itself has bounded cost.
- Compute ray queries test both instance masks for self and room shadows and one glossy reflection hit. The material response is approximate. Direct actor lighting samples emitter centroids and supports point, spot and directional lamps. Masked triangles use texture coverage. Blended alpha is thresholded. Reflected actor hits use a local radiance proxy.
- Room pixels test active light segments against the actor. Only candidate losses trace the static scene to reject existing blockers. Projected emitter and triangle field irradiance estimate the direct share of the original Flight result. Each 7 × 7 window stratifies area samples and averages losses within a 2.5% distance tolerance. Two short hemisphere rays within reach use a radius of 0.27 times actor scale. The AO attenuation is capped at 65%. The result is a local estimate and can differ from re-integrating Flight with a moving occluder.

## Reproduction and gates

Use a Release Vulkan build with the SDK set in `VULKAN_SDK` and CMake, glslc and spirv-val on PATH. Device selection goes through `ContextConfig::device_index`. The index below was the assigned RTX 3090. The executable accepts any valid Vulkan device index and the default follows the context's normal selection.

```bash
export OMP_NUM_THREADS=12 NODEVICE_SELECT=1
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
cmake -S cpp -B cpp/out/build -DBOLT_WITH_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/out/build --target vk_hybrid_actor_check -j8
python3 tools/backend_includes.py
exe=cpp/out/build/vk_hybrid_actor_check
images=$(mktemp -d)
"$exe" --device 2 --n 8 --K 4 --frames 60 --out "$images" workshop
"$exe" --device 2 --n 8 --K 4 --frames 60 --out "$images" enclosure
VK_LOADER_DEBUG=layer VK_LAYER_REPORT_FLAGS=info,warn,error \
  "$exe" --device 2 --validation --n 4 --K 2 --frames 4 enclosure >"$images/sync.log" 2>&1
VK_LOADER_DEBUG=layer VK_LAYER_REPORT_FLAGS=info,warn,error \
  "$exe" --device 2 --validation --n 4 --K 2 --frames 4 workshop >"$images/sync_workshop.log" 2>&1
```

The Release targets used C++20, `-Wall -Wextra -Wpedantic` and the repository's Vulkan aggregate initializer exception. The build had zero compiler warnings. All four GLSL 460 sources compiled with `glslc --target-env=vulkan1.3 -O`, passed `spirv-val --target-env vulkan1.3` and independently recompiled byte-for-byte to the CMake outputs. The backend scan found zero violations in 368 files and 8,535 followed includes.

With `--validation` the checker requests the layer from the context and enables synchronization validation before instance creation. The loader logged load and unload of `libVkLayer_khronos_validation.so` and device insertion of `VK_LAYER_KHRONOS_validation`. The active layer listed `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` under Current Enables. Both four-frame runs exited successfully with zero validation errors, warnings, synchronization hazards or leak reports. Their timings are excluded.

### Measurement method

Eight warmup frames precede 60 timed frames at 1920 × 1080. Vulkan timestamps bracket each stage and the complete actor submission. Stage boundaries use bottom-of-pipe timestamps. The total is the median of the measured whole intervals, so rounding and independent medians can leave a small difference from summing the rows. The shadow interval includes the penumbra filter. Static setup, the fixed-view Flight RGB read, room rasterization, host work, downloads and PNG encoding are outside the actor interval. A second pass replays all 60 poses and scans all 124,416,000 pixels per scene for negative or non-finite RGB values.

- **Depth.** Compare both D32 and all four visibility words with the nearer of independently drawn actor-only and room-only images. Use strict less-than so equal depths preserve the room. Two controlled poses supply 4,147,200 comparisons per room. Prop counts restrict the overlap to the left stool or the central enclosure.
- **Motion.** Move the camera and actor together, compare all prior local vertex positions to the preceding frame and independently project the old surface point for every geometry pixel. Each maximum component error must be at most 0.004 pixels plus 0.0005 times the maximum absolute component of the stored vector. This allows for fp16 quantization and fp32 projection. All 4,032 cape corners changed position.
- **Clearance.** The first workshop layout was too wide for the aisle. With the narrower rig, every replay frame checks all 27,084 world-space corners, including invisible geometry. Before the turn the whole mesh must lie between the bench front at Z = −1.20 and the nearest stool rim at Z = −0.87. After the turn starts, it must be between the bench end at X = 0.40 and crates at X = 2. In the enclosure it must stay in front of Z = 0.05. A planted sole must be within 0.00001 of floor height. These are discrete pose checks.
- **Color.** On visible neutral armour, group indirect RGB by world normal X below −0.55 and above +0.55. In the workshop the warm direction is left toward the terracotta wall. In the enclosure it is toward the orange box, excluding centre poses with absolute actor X at most 0.48. For each eligible pose divide the warm side's summed R/B by the other side's summed R/B, then average the ratios with equal pose weight. The threshold is 1.01. Pooling by visible pixel count gives different weights to different parts of the walk. For example, an eight-frame coarse workshop check gave 1.007 pooled and 1.274 paired. Both estimators are reported. These observations include the first diffuse bounce and the solved complementary light, excluding direct light on the actor and its specular colour.
- **Floor.** In four frames compare the same visible floor pixels with and without the actor. The footprint radius is 0.34 times actor scale. The check requires more than 1% aggregate luminance loss, pixels with nonzero contact AO and pixels with additional direct-light loss beyond AO. Counts can overlap.


## Results on the assigned RTX 3090

Both live builds used n = 8 and K = 4. Workshop had 267,038 static triangles, 36 regions, 3,524 patches, 14 emitting triangles and one spotlight. Enclosure had 36,550 static triangles, 12 regions, 1,470 patches and two emitting triangles. Neither scene exercised point or directional lamps. Workshop solved in 21 rounds and enclosure in one. Each solve included one free-space cell.

**Device load limits the timing comparison.** Two other compute jobs were present on device 2 during these runs. Utilization immediately before and after workshop was 98% and 77% at 1,935 and 1,920 MHz. For enclosure it was 100% at 1,920 MHz at both endpoints. These are shared-device observations. An isolated run is still needed to establish solo performance.

| GPU interval in ms | Workshop | Enclosure |
| --- | ---: | ---: |
| `actor_deform_ms` | 0.006976 | 0.006912 |
| `blas_refit_ms` | 0.094928 | 0.095856 |
| `combined_tlas_ms` | 0.015840 | 0.015392 |
| `actor_raster_ms` | 0.009056 | 0.011440 |
| `hybrid_actor_shade_ms` | 0.139264 | 0.086848 |
| `static_shadow_ao_delta_ms` | 0.540128 | 0.253952 |
| **`total_dynamic_actor_overhead_ms`** | **0.802512** | **0.469584** |
| Room raster median, excluded | 0.182688 | 0.100640 |
| Fixed Flight read, one sample, excluded | 6.0201 | 1.0118 |

The combined TLAS update stayed below 0.15 ms at the median in both rooms. The room shadow and contact pass took the most time. Workshop's median actor overhead exceeded 0.8 ms by 0.002512 ms and remained under 1.5 ms. Enclosure stayed below 0.8 ms.

### Geometry, motion and numerical checks

| Check | Workshop | Enclosure |
| --- | ---: | ---: |
| Mismatched depth or visibility pixels / 4,147,200 | 0 | 0 |
| Actor behind prop, pixels | 7,040 | 11,259 |
| Actor in front of prop, pixels | 10,151 | 39,889 |
| Maximum absolute room motion component, px | 22.78125 | 29.95312 |
| Maximum absolute actor motion component, px | 42.34375 | 46.28125 |
| Maximum room reprojection error, px | 0.008057 | 0.008080 |
| Maximum actor reprojection error, px | 0.015625 | 0.015686 |
| Invalid motion or incorrect vertex history | 0 | 0 |
| Minimum clearance, scene units | 0.0105051 | 0.0647828 |
| Maximum stance height error, scene units | 0.00000000 | 0.00000000 |
| Non-finite or negative RGB pixels over 60 frames | 0 | 0 |
| Black actor pixels / inspected pixels in four frames | 0 / 124,175 | 0 / 339,933 |

At static upload the existing centroid assignment agreed with the carrier's positive-area triangle ownership on every workshop triangle and 36,358 of 36,550 enclosure triangles. The diagnostic leaves the centroid assignment unchanged. The effect of the 192 enclosure disagreements on the light field is unquantified. The depth comparison uses the same uploaded room in both paths.

### Light reaching the actor and floor

| Four-frame sample | Workshop | Enclosure |
| --- | ---: | ---: |
| Mean actor irradiance luminance from the complementary field | 0.165263 | 0.345326 |
| Eligible pose pairs | 4 | 3 |
| Mean within-pose warm / opposite R/B | 1.248308 | 1.296072 |
| Pooled warm / opposite pixel counts | 7,111 / 9,429 | 44,166 / 4,145 |
| Pooled R/B toward warm surface | 2.375573 | 1.084235 |
| Pooled R/B away from warm surface | 2.196220 | 0.863354 |
| Pooled warm / opposite R/B | 1.081664 | 1.255841 |
| Floor pixels near the feet | 21,549 | 52,372 |
| Mean floor luminance before → after | 0.428712 → 0.171707 | 0.323905 → 0.136275 |
| **Floor luminance loss** | **59.948%** | **57.928%** |
| Direct shadow / contact AO pixels | 18,590 / 8,281 | 46,932 / 18,156 |

| Room | Frame | Actor pixels | Warm R/B | Opposite R/B | Floor loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Workshop | 0 | 34,903 | 2.79373 | 2.25175 | 36.475% |
| Workshop | 15 | 26,626 | 3.12315 | 2.32223 | 56.890% |
| Workshop | 30 | 33,315 | 2.29691 | 1.97816 | 85.029% |
| Workshop | 45 | 29,331 | 2.23379 | 1.79203 | 50.705% |
| Enclosure | 0 | 99,726 | 1.08840 | 0.75937 | 32.011% |
| Enclosure | 15 | 88,089 | 1.07201 | 0.89655 | 55.842% |
| Enclosure | 30 | 76,111 | centre | centre | 70.890% |
| Enclosure | 45 | 76,007 | 1.08872 | 0.86460 | 71.312% |

Neutral armour facing the warm surface had higher indirect R/B in all seven eligible pairs. The colour comparison combines reflected direct light and the complementary field. It does not isolate the chromatic contribution of individual bounce orders. The floor measurements include both shadow and contact attenuation.

These ratios use linear HDR measurements. For display the checker maps each nonnegative channel x to `(x / (1 + x))^(1 / 2.2)` and rounds to eight bits. The zoom crops use nearest-neighbour replication to preserve individual pixel boundaries.

### Visual review and next step

The checker writes `<room>_<frame>.png` and a 2× `<room>_<frame>_zoom.png` under the selected output directory. Inspection of all eight full frames and their crops showed the swinging arms, cape folds and changing floor shadows. The workshop stool occluded parts of the walk. The actor crossed in front of the orange enclosure. No Z-fighting, black actor patches or detached planted-foot shadows were visible in these samples. Fine edges show some aliasing, and grain remains near the bench and the orange box. The images and logs stay outside the repository.

For a moving-camera production benchmark, expose persistent Flight RGB storage to avoid the current readback and re-upload, then measure the whole frame on an idle device. The room shadow pass is the first candidate for further optimization.
