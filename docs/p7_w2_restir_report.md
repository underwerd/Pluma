# P7-W2 · Vulkan direct lighting with ReSTIR DI

## Progress overview

1. **Bound the lighting work per pixel.** A single weighted table covers triangular emitters, spots and points. The reading room has 3,904 emitting triangles on one bulb. The default path draws 16 candidates and launches at most two shadow rays per pixel. The sky-only test produced exact black.
2. **Reuse samples through camera motion.** The visibility of a light can change across a corner. The renderer retains a sample's unshadowed weight for transfer and tests visibility at the destination. The three moving-camera captures agreed with the 512-sample reference to within 1% in image mean. Individual repeats in the reading room sometimes exceeded that threshold.
3. **Measure cost and image quality.** The 101-frame median reached 2.98 ms in the reading room on a shared RTX 3090. The 1–2 ms target remains open. Sampling the solid angle along nearby strips reduced bright workshop outliers from 380 to 96 in frame 16. The next priorities are an idle-device timing run and further variance reduction around narrow emitters.

## Integration contract

Link `bolt_vulkan_restir` and include `bolt/vulkan/hybrid_restir_di.hpp`. Construct `bolt::vk::HybridRestirDiGpu(ctx, scene, visibility)` once per fixed `GpuScene` and `GpuVisibilityBuffer`. Render the matching `GpuCamera` through the existing classic render pass and framebuffer before invoking DI. Keep the scene, visibility target and context alive through the last GPU use. Recreate DI on resize, scene replacement, geometry or individual light edits.

- `record(cmd, camera, options)` records compute work, synchronization and an 80-byte previous-camera update without waiting, mapping the results or submitting a queue. Record once per frame and execute in order on one queue. Recording advances history, so reset it after a discarded frame. The next frame overwrites the persistent output.
- `direct_rgb()` returns a storage and transfer-source buffer with three tightly packed linear fp32 values per pixel in top-left row order. Compose it once with indirect light. Sky, sun, camera-visible emission, delta reflection/refraction and indirect transport are separate terms. The optional demodulated buffer is omitted.
- `render(camera, options)` submits synchronously and resolves GPU timestamps. Its default `download_rgb=false` skips the image copy. Set it true for a host vector in `HybridRestirResult::direct_rgb`. For a fully GPU-resident command chain use `record`.
- Defaults are `candidates=16` (also 32), `max_history=20` prior candidates, `temporal=true`, `neighbors=3` (3–5), `radius=16` pixels, `spatial_passes=1` (0–2), `seed=11`, `test_neighbors=false`. Set `reset_history` for cuts. A nonnegative `light_scale` multiplies the final integral, including zero, without invalidating the unscaled history. The checker records consecutive frames in one command buffer and verifies exact zero at scale zero.
- Four 32-byte reservoirs per pixel store initial, two alternating temporal buffers and spatial scratch. A second spatial iteration recycles the consumed previous buffer. Only temporal results feed the next frame. Two 16-byte hits preserve triangle ID, fp32 barycentrics and a packed normal for rejection. Reconstructing positions and depths halved hit storage and preserved all nine primary PNGs byte for byte. Including output, image-dependent storage is 172 bytes/pixel, about 340 MiB at 1080p. Light data uses 88 bytes/emitter.

## Sampling and support

The constructor downloads the scene's light records and relevant material table once, uses the host triangle mirror and builds a Walker alias table in linear time. The flux factors multiplying Rec. 709 luminance are area times π per emitting side, 4π for points, and `2π (1 − cos_inner + (cos_inner − cos_outer)/3)` for Pluma's quadratic spot falloff. The PMF is reconstructed from the actual fp32 thresholds using double accumulation. A synthetic 3,904-entry CPU test had maximum absolute PMF error below 3.2e−11. Empty and all-dark tables use dummy descriptors and return zero.

Each 8×8 compute group consumes the raster visibility image in GENERAL layout. The camera rasterizer does not alpha test. A fully transparent first hit triggers a separate closest-hit query through the cutout. Partial primary coverage is treated as a surface, without multilayer blend compositing. Shadow queries decode Scene-TLAS cell and primitive IDs, skip the emitting and receiving triangles and receiver plane, and multiply transmittance from material coverage. The two-ray bound counts shadows only. The default path can trace fewer, including zero on misses. The optional neighbor visibility mode can add up to one ray per accepted neighbor per iteration.

1. **Initial.** Reconstruct the geometric side, smooth and mapped normals, texture color, roughness and coat using `material_eval.glsl`. Sample a stratified mixture of alias columns. For more than 32 lights, an independent pilot tests proximity to emitting geometry. Distant samples share jitter across eight sub-strata within a tile. Each pixel independently selects its sub-stratum, alias branch, barycentrics and replacement draws. Sharing introduces correlation while preserving each stratum's marginal distribution. Near triangles use a conditional solid-angle proposal along a segment with 5% uniform support. The density relative to uniform area divides the initial weight. Delta lamps have unit conditional density.
2. **Temporal.** Project the current world point with `bolt_project_pinhole(prev_camera, pos)`. Reject out-of-frustum samples, triangle or material changes, relative depth error above 0.05 in the previous camera, or packed-normal dot below 0.90. Clamp the previous count before combining. The count is independent of whether a particular light was visible.
3. **Spatial.** Random disk offsets are shared per tile for memory locality. Each pixel has independent replacement draws. Apply depth, normal and material checks, then evaluate the selected sample's balance denominator across all accepted receivers. Reuse has bounded cost in the light count. TLAS traversal cost still depends on geometry, and masked layers add work.
4. **Shade.** Use cached local visibility or query the destination for a transferred sample. Evaluate exact RGB with the final weight. A fixed half-and-half average of the initial and resampled estimators retains the already traced local observation. Initial-only shading uses the initial estimator once. No radiance clipping or temporal image averaging is applied.

### Why the normalization works

Use counting measure on emitters and normalized area on each triangle. Let `F_x` be the unshadowed RGB integrand including area, `b_x` the geometric receiving cosine times the light-side falloff divided by squared distance, and `E` the emitter's area-weighted radiance or lamp intensity. The target `p_x = lum(F_x) + 0.001 lum(E) b_x` has positive support wherever the balance proxy is positive for an energized light. This extra density cancels from the estimate. It permits transfer even from a black texel. In the initial pass, the reservoir chooses with weight `p_x/q` and stores `W = sum(weights)/(M p_x)`. Conditioning on all candidates and summing over the choice gives the ordinary stratified importance estimate. The cached `visible_W` is zero behind an opaque blocker. Retaining `W` separately avoids losing support across a shadow boundary.

For a fixed set of compatible sources define `D(y) = Σ_k M_k b_k(y)`. Source j has balance fraction `M_j b_j(y)/D(y)`. At destination x draw a reservoir with mass `a_j = M_j W_j p_x(y_j) f_j`. For the center `f=1`. For transferred candidates `f=min(1,b_j/b_x)`, optionally multiplied by `0.05 + 0.95 T_x` for the extra shadow test. For selected j store

```text
W_new = (Σ a_k / p_x(y_j)) b_j(y_j) / (f_j D(y_j))
```

Conditioning on the source samples, the expectation of `W_new H(y_j)` over replacement draws equals `Σ_j W_j H(y_j) M_j b_j(y_j)/D(y_j)`. Each incoming reservoir integrates functions on its own support. The fractions sum to one wherever the center contributes because the center is included. The identity holds for correlated draws and for `H = F_x T_x`. A zero-mass source still participates in the denominator at the winning sample. This is an estimator argument under ideal sampling. Finite random precision, geometric ray tolerances, the material model and the finite reference all limit the empirical comparison.

## 1920 × 1080 measurements

The device was Vulkan index 1, GeForce RTX 3090. Other compute processes were active throughout testing. Before the dedicated timing runs, device utilization was 54%, 18% and 69% respectively. The SM clock reported 1965 MHz. No other device was used for dispatch. These measurements cannot certify idle-device performance.

### GPU milliseconds

After five warmups, the checker sorts 101 full frames by total and reports all passes from the median frame. GPU timestamps include inter-pass barriers. The total includes the previous-camera update and timestamp gaps. Setup, rasterization, reference work, host waits and image downloads are outside the timed interval.

| Scene | Lights | Initial | Temporal | Spatial | Shade | Total | Minimum | P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enclosure | 2 | 0.58566 | 0.31334 | 0.60790 | 0.23846 | 1.75120 | 1.55283 | 1.79792 |
| workshop | 14 + 1 spot | 0.89379 | 0.59379 | 0.54950 | 0.61600 | 2.65923 | 2.10618 | 3.62253 |
| reading_room | 3,904 | 0.96240 | 0.76413 | 0.66026 | 0.59098 | 2.98310 | 2.70000 | 7.12330 |

A separate 51-frame run following the quality checks returned medians of 3.96262, 2.52266 and 2.73840 ms. The wide spread, especially in the enclosure spatial pass, is consistent with shared-device scheduling. The fixed candidate and neighbor counts establish O(1) sampling work per pixel with respect to the light count. Different triangle counts, material costs and background work preclude inferring an exact scaling law from these three timings alone.

The reference variant uses original scene arrays, independent keyed draws, stratified uniform emitter selection, a square-root area map, Flight material helpers and exact ray queries. Its single-dispatch times include diagnostic ray counters. The two all-light runs use one Arvo sample per triangle plus every analytic lamp. Production Flight enumerates up to 32 area lights and switches to sampled NEE above that threshold. The checker forces enumeration for the requested O(L) comparison. These timings describe the isolated direct loop.

| Scene | NEE 1 | NEE 16 | NEE 512 | Flight all | Flight surface control | All-light shadow rays |
|---|---:|---:|---:|---:|---:|---:|
| enclosure | 0.1892 | 3.1974 | 120.5571 | 0.4082 | 0.3526 | 4,062,650 |
| workshop | 0.3436 | 2.0795 | 84.9241 | 4.2060 | 1.9617 | 14,736,452 |
| reading_room | 0.3661 | 3.3652 | 82.5735 | 584.0139 | 552.8889 | 3,371,615,336 |

**Shadow-origin control.** In the reading room the forced Flight loop had a −15.80% energy error. Launching from the surface and recomputing the endpoint distance with the same directions and samples reduced that discrepancy to +0.0248%. The normal offset changes the path relative to a tiny target facet and its neighbors. Both control runs used the same 3.37 billion shadow queries. ReSTIR launches from the surface with a positive minimum distance. This track made no changes to production Flight.

### Quality and repeated trials

GT is direct NEE at 512 spp with mean linear RGB of 0.1033897489, 0.05705915842 and 0.002071945548 respectively. Initial and spatial are individual frames. ST16 is the sixteenth frame after translating along camera right over 0.4% of the scene radius. Its final pose matches GT. Signed error is `100 (mean − GT mean) / GT mean` over all linear RGB components. The gate uses its absolute value. MAE uses unclipped linear RGB. PSNR uses unit peak and the sRGB transfer function after clamping to [0, 1]. An HDR outlier is a pixel whose peak linear channel exceeds both one and eight times the reference pixel peak. This diagnostic leaves all estimates unchanged.

| Scene | Method | Signed error % | PSNR dB | Linear MAE | HDR outliers |
|---|---|---:|---:|---:|---:|
| enclosure | Initial | +0.02232 | 25.5894 | 0.00595024 | 0 |
| | Spatial | −0.01592 | 27.6198 | 0.00452285 | 0 |
| | ST16 | +0.00220 | 28.2447 | 0.00416196 | 0 |
| | NEE 1 | −0.00736 | 24.3691 | 1.43538e−2 | 0 |
| | NEE 16 | −0.00351 | 38.7670 | 0.00290915 | 0 |
| | Flight all | −0.00051 | 29.2601 | 0.00467770 | 0 |
| | Flight surface | +0.00747 | 29.2654 | 0.00466952 | 0 |
| workshop | Initial | −0.12605 | 22.0218 | 0.01597840 | 342 |
| | Spatial | +0.02108 | 23.5201 | 0.01289086 | 166 |
| | ST16 | +0.06272 | 24.4464 | 0.01145576 | 96 |
| | NEE 1 | +0.69732 | 12.3796 | 0.09501565 | 8,000 |
| | NEE 16 | −0.06825 | 27.5221 | 0.01133957 | 74 |
| | Flight all | −0.14973 | 37.4633 | 0.00219255 | 0 |
| | Flight surface | −0.00985 | 37.7106 | 0.00216220 | 0 |
| reading_room | Initial | +0.18123 | 33.2103 | 0.00108723 | 0 |
| | Spatial | −0.51177 | 35.1682 | 0.00084349 | 0 |
| | ST16 | +0.93279 | 35.9312 | 0.00077237 | 0 |
| | NEE 1 | +0.68272 | 27.6942 | 0.00275442 | 40 |
| | NEE 16 | −0.28875 | 39.4653 | 0.00065139 | 0 |
| | Flight all | −15.80113 | 45.1832 | 0.00033423 | 0 |
| | Flight surface | +0.02480 | 62.2858 | 0.00004377 | 0 |

The primary seed was 11. Sixteen trials advanced the seed and frame stream and restarted temporal history for every sequence. The standard error describes between-trial scatter at fixed GT and excludes GT uncertainty. Each first capture and each repeated mean passed the 1% gate. The checker separately reports threshold misses on individual trials. No invalid radiance was found.

| Scene | Mode | Signed mean % | Standard error in percentage points | Worst absolute % | Trials ≥ 1% |
|---|---|---:|---:|---:|---:|
| enclosure | Initial | −0.00055 | 0.00294 | 0.02475 | 0/16 |
| | Spatial | −0.00529 | 0.00352 | 0.03567 | 0/16 |
| | ST16 | −0.00399 | 0.00256 | 0.02178 | 0/16 |
| workshop | Initial | +0.02421 | 0.02798 | 0.29546 | 0/16 |
| | Spatial | −0.00027 | 0.02447 | 0.16088 | 0/16 |
| | ST16 | +0.02979 | 0.01995 | 0.20608 | 0/16 |
| reading_room | Initial | +0.12182 | 0.20296 | 1.39420 | 5/16 |
| | Spatial | −0.15502 | 0.17697 | 2.01337 | 2/16 |
| | ST16 | +0.22930 | 0.18801 | 1.64429 | 2/16 |

**Visual inspection.** Inspected the four primary PNGs side by side for each scene, plus crops around the workshop pegboard and strip and the reading-room lamp. The hole pattern and shadow boundaries survive reuse. The workshop reference counted 23,137 camera cutout queries. Some bright samples persist near the strip, and single-frame penumbrae remain noisy. The bulb and its nearby surfaces dominate the very dark reading-room direct image. The estimator excludes the sun and environment there. ST16 beat 1-spp NEE in all three PSNR comparisons. The 16-spp reference still had higher PSNR in all three. These are raw estimates without denoising.

## Reproduction and gates

From the repository root, use the configured Vulkan SDK and a C++20 Release build with `BOLT_WITH_VULKAN=ON`. The device index is a CLI argument. The following commands reproduce the measured configuration.

```sh
export PATH="$VULKAN_SDK/bin:$PATH"
cmake -S cpp -B cpp/out/build -DBOLT_WITH_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/out/build --target vk_hybrid_restir_check -j8
python3 tools/backend_includes.py
exe=cpp/out/build/vk_hybrid_restir_check
for scene in enclosure workshop reading_room
do
    "$exe" --device 1 --timing-only --iterations 101 "$scene"
    "$exe" --device 1 --spp 512 --iterations 51 --trials 16 --out cpp/out/restir/final "$scene"
done
```

The checker defaults to 1920×1080, 256 reference samples and one trial. It saves `<scene>_{initial,spatial,st16,gt,nee1,nee16,flight_all,flight_surface}.png` beside the other ignored outputs. Use `--skip-flight` to omit the two exhaustive controls. The wrapper returns a nonzero status for a primary or trial-mean error of at least 1% or any invalid radiance.

```sh
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export VK_LOADER_LAYERS_DISABLE=VK_LAYER_MESA_device_select
export VK_LOADER_DEBUG=layer
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_REPORT_FLAGS=error,warn,info
export VK_LAYER_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG
"$exe" --device 1 --validation enclosure
"$exe" --device 1 --validation reading_room --spp 512
"$exe" --device 1 --validation workshop --width 960 --height 540 --spp 512 --iterations 5 \
    --candidates 32 --neighbors 5 --spatial-passes 2 --test-neighbors
for scene in point_room spot_room arcade blog_spheres
do
    "$exe" --device 1 --validation "$scene" --width 384 --height 216 --spp 128 --iterations 3 \
        --candidates 32 --neighbors 5 --spatial-passes 2 --test-neighbors
done
```

- The four GLSL 460 compute passes and separate `-DRESTIR_REFERENCE` shader passed `glslc --target-env=vulkan1.3 -O` and `spirv-val --target-env vulkan1.3`. Both C++ translation units passed GCC 11 with `-Wall -Wextra -Wpedantic -Werror` even with missing-field diagnostics enabled. The target build emitted zero warnings.
- The backend include check followed 8,535 includes from 368 files and found zero violations.
- Every validation log showed insertion of `VK_LAYER_KHRONOS_validation` on the device, `libVkLayer_khronos_validation.so` load and unload, and `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` under current enables. All seven runs passed with zero validation errors, sync hazards or reported leaks. The two-iteration case exercised the optional extra shadow mode. ST16 absolute mean errors for that mode were 0.1683% on workshop, 0.00349% on point_room, 0.1207% on spot_room, 0% on arcade and 0.1347% on blog_spheres.
- The only integration change outside this module is the single CMake include. No production Flight, material, raster or backend file changed.
