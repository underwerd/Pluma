# Hybrid Flight denoising at 1920 × 1080

The filtered g=1 path beat raw g=2 on PSNR and linear MAE at both endpoints in all four scenes. **Only reading_room also improved GPU time**, by 3.6% on the flythrough and 17.6% in the static test. Workshop executes the same number of shadow rays at both sampling rates. The target of beating raw g=2 on both measures across all scenes remains open.

## Integration

`bolt/vulkan/hybrid_denoiser.hpp` exposes `HybridDenoiserGpu` in `bolt::vk`. Link `bolt_vulkan_denoiser`. Create one instance per serial view and keep the context alive. The object holds its descriptors, pipelines and resolution-dependent device buffers across frames. Complete its submitted work before calling it again or destroying it.

```cpp
auto j = halton_jitter(frame_index);
auto clip_camera = jitter_visibility_camera(camera, j);
auto ray_camera = jitter_flight_camera(camera, j);
// Render classic visibility with clip_camera and run Flight with ray_camera.
HybridDenoiserInput input{scene, visibility, flight_rgb, camera, previous, j, previous_j};
HybridDenoiserOptions options;
options.reset_history = cut_or_lighting_edit;
denoiser.record(cmd, input, options);
auto linear_rgba = denoiser.buffers().rgba;
```

`record` appends six compute dispatches by default. Submit that command buffer once. The alternative `run(input, options)` submits, waits and returns GPU timestamp timings. Both leave an fp32 RGBA storage buffer on the GPU. The alpha channel is one. Outputs support transfer-source reads and are borrowed until the next call. The internal full-resolution buffers use 208 bytes per pixel including both history slots and wavelet scratch, about 411 MiB at this resolution.

The inputs are classic raster visibility (RGBA32UI and D32 in GENERAL), the original pinhole cameras, and a tightly packed fp32 RGB SSBO in linear Flight units. Optional `motion` supplies a dense fp32 vec2 of previous minus current pixel coordinates including jitter. For an indirect-only input, optional `direct` adds a second packed RGB buffer after the final wavelet pass and before TAA. Keep both inputs and visibility valid for the submission. Camera-dependent depth tests use the current world position, so a moving actor with substantial axial displacement can lose history even with correct screen motion. Signal cuts, topology changes and known lighting edits using `reset_history`.

### Passes and numerical conventions

1. **Surface and motion.** The shader reads the D32 miss value and reconstructs the world position from the triangle and the raster's perspective-correct barycentrics. View depth comes from projection of that point to avoid inverting D32 at a distance. The camera adapters apply the same centered Halton(2,3) pixel offset to projection and ray generation. Motion equals half the extent times the previous minus current NDC, plus current minus previous jitter. The GPU uses Flight's own texture, alpha, tangent and shading-normal routines. The four words of `normal_depth` contain two half pairs (world normal and relative plane depth slope), fp32 view depth bits and a material/mesh key. Out-of-range pairs use a triangle key. A key of `0xffffffff` excludes the pixel from history and spatial taps. Broad surfaces divide by the componentwise maximum of base RGB and 0.03. Remodulation uses the identical center factor. A negative `albedo_rough.w` signals bypass for sky, emissive, mirror, smooth glass, alpha pass-through, culled back faces and polished metallic receivers (metallic above 0.25 and roughness at most 0.10). This leaves rough gold and copper eligible for denoising.
2. **SVGF.** Each of four bilinear taps must match the key, have normal dot product above 0.90 and pass a 5% relative depth test in the previous view. Weights are renormalized. The 3 × 3 neighborhood bounds history to 2.5 standard deviations with a small tolerance. A coherent lighting step, black neighborhood, black prior second moment or steep within-surface normal change resets history. Otherwise the current weight is max(1/length, 0.10), with length capped at 32. The two raw luminance moments give nonnegative variance. Before four frames, local variance times 4/length provides a lower bound. A new triangle buffer, resized output, forward cosine below 0.85 or eye displacement over 20% of scene radius also triggers a reset.
3. **Wavelets.** Three or four 5 × 5 B3-spline passes use strides 1, 2, 4 and optionally 8. They weight neighbors by key, relative depth with a geometric grazing-angle slope, normal cosine raised to 64 and exponential luminance distance scaled by four standard deviations. A hard 5% depth cap protects silhouettes. Variance propagates with squared weights. Centers below 2% estimated relative noise skip the extra gathers and still participate in final composition.
4. **TAA.** The temporal stage supplies a jitter-corrected bilinear footprint restricted to accepted taps. TAA renormalizes the four UNORM8 weights, clips YCoCg history to the current 3 × 3 neighborhood at 1.25 standard deviations including the center, and blends with a current weight of 0.15 adjusted by Reinhard luminance. Rejected taps contribute nothing. Bypass pixels retain their exact current color. Reset and accepted-weight behavior can be inspected in `buffers().moments` (mean, second moment, history length, accepted weight).

### Reproduction

Use a Vulkan 1.3 SDK with the Khronos layer and `glslc`, and an fp32 Release build. Commands run at the worktree root. All generated data below belongs in the ignored output directory.

```sh
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
cmake -S cpp -B cpp/out/build -DBOLT_WITH_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/out/build --target vk_hybrid_denoiser_check vk_pathtrace vk_snapshot_replay -j8
python3 tools/backend_includes.py
B=cpp/out/build
D=cpp/out/p7
mkdir -p "$D"
for s in workshop blog_spheres enclosure reading_room; do
    "$B/vk_pathtrace" --device 0 --spp 512 --batch-spp 1 --out "$D" "$s" 1920 1080
    "$B/vk_snapshot_replay" --device 0 --dump "$D/$s.snap" --n 8 --K 4 "$s" 1920 1080
    "$B/vk_hybrid_denoiser_check" --device 0 --snapshot "$D/$s.snap" \
        --ref-npy "$D/${s}_vk_pt.npy" --out "$D/$s" --frames 30 --static-frames 16
done
VK_LOADER_DEBUG=layer VK_LAYER_REPORT_FLAGS=info,warn,error \
    "$B/vk_hybrid_denoiser_check" --device 0 --validation --n 4 --K 2 --frames 4 enclosure
```

A live scene argument builds the CPU frame once. A snapshot supplies its own extent, setup, lights and complement. `--ref-npy` takes the matching fp32 linear RGB reference. Without it, the checker runs the project's `PathtraceGpu` at 512 spp by default. Use `--spp 0` for timing and probes alone. `--width`, `--height`, `--no-jitter`, `--passes 4` and `--warmup` support smaller experiments. `--device` passes the selected physical-device index through to the context.

### Measurement method

The checker binds the four existing Flight wavefront modules and indirect preparation stage to a persistent checker-owned GPU RGB buffer. This avoids a host image transfer between Flight and denoising while keeping the production reader's private storage untouched. Both sampling rates are compared channel by channel against `FlightReaderGpu::read` at the original camera. The checker uses the existing compute ray queries, classic camera and spot passes, cell masks and stored complement. No calibration or optional caustic tables were included in these snapshots.

Both sequences begin with eight unmeasured warmups and independent cold histories. Flight uses one repetition, the same camera, jitter and stream at both rates, advancing the stream each frame. The 30-frame path starts 2.2% of a scene radius to the left, yawed by 0.065 radians, and returns linearly to the reference pose. The 16-frame sequence holds that pose. Each final frame is pixel-centered. Earlier frames use centered Halton offsets. The reference uses standard jittered subpixel path tracing, so coverage differences count as error.

Timings are device timestamps. Each run total is the median of per-frame sums including one visibility pass and the corresponding Flight read, plus all four filtering stages for the hybrid path. Different column medians need not add up. The timings exclude setup, solver, fixed lighting precomputation, pipeline compilation, host waits, downloads, image analysis and PT. Application frame latency also depends on host and submission overhead.

## Timing and ray budgets

The GPU was a shared GeForce RTX 3090, physical device 0. Measurements used n=8, K=4 and three wavelet passes. The table gives the median of three run medians in milliseconds, rounded to four decimals. One run used the saved reference and image export above. The two repeats used the same snapshots with `--spp 0` and no file export. Each run checks both raw rates and the complete hybrid path on 30 moving and 16 static frames. TAA includes history sampling, clipping and resolve. The preceding temporal stage prepares the common sample footprint.

| Scene | Path | Vis | Flight g=1 | G-buffer | Temporal | À-trous | TAA | Flight g=2 | Hybrid total | Raw g=2 total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| workshop | fly | 0.1800 | 12.3323 | 0.3426 | 0.3835 | 2.8241 | 0.1381 | 12.3516 | 16.1892 | 12.5333 |
| workshop | static | 0.1791 | 12.3009 | 0.3421 | 0.3830 | 2.7748 | 0.1382 | 12.2532 | 16.1262 | 12.4321 |
| blog_spheres | fly | 0.1741 | 7.2183 | 0.3424 | 0.3912 | 2.7726 | 0.1373 | 8.2852 | 11.0813 | 8.4625 |
| blog_spheres | static | 0.1753 | 7.2293 | 0.3424 | 0.3926 | 2.7347 | 0.1375 | 8.1730 | 10.8481 | 8.3484 |
| enclosure | fly | 0.1120 | 0.7283 | 0.3259 | 0.3860 | 2.8257 | 0.1413 | 1.0134 | 4.5250 | 1.1256 |
| enclosure | static | 0.1118 | 0.7281 | 0.3261 | 0.3852 | 2.8292 | 0.1415 | 1.0133 | 4.5258 | 1.1252 |
| reading_room | fly | 0.1756 | 7.4916 | 0.3397 | 0.4076 | 2.8718 | 0.1367 | 11.7104 | 11.4568 | 11.8867 |
| reading_room | static | 0.1762 | 7.6464 | 0.3394 | 0.4080 | 2.8727 | 0.1371 | 14.2122 | 11.8601 | 14.3893 |

Other compute jobs were active on the assigned device. Before individual runs, GPU utilization sampled 66–100%, memory in use ranged from 7,648 to 10,518 MiB and the reported SM clock was 1,935 MHz. GPU timestamps include scheduling delays. The ranges below give the smallest and largest run medians. These ranges describe the shared device only. All three paired runs favored the hybrid path only on reading_room. The TAA stage met its 0.2 ms target at the median. These tests do not establish a worst-case guarantee or sustained engine FPS.

| Scene | Path | Hybrid range, ms | Raw g=2 range, ms |
|---|---|---:|---:|
| workshop | fly | 14.170–16.344 | 12.400–12.638 |
| workshop | static | 16.025–16.554 | 11.647–12.604 |
| blog_spheres | fly | 8.710–13.257 | 7.845–8.618 |
| blog_spheres | static | 10.229–11.100 | 5.162–8.396 |
| enclosure | fly | 4.452–5.232 | 1.125–1.126 |
| enclosure | static | 4.514–4.534 | 1.125–1.126 |
| reading_room | fly | 11.187–11.502 | 11.763–13.939 |
| reading_room | static | 9.344–12.243 | 11.571–14.408 |

### Why the speed result varies by scene

Flight's production counters for the pixel-centered parity frame at stream 11 show the actual work. The nominal g × g sample budget does not scale the entire frame. The last three columns report ray and segment counts.

| Scene | Area triangles | g=1 shadow | g=2 shadow | Sharp segments at either rate |
|---|---:|---:|---:|---:|
| workshop | 14 | 15,154,284 | 15,154,284 | 242,244 |
| blog_spheres | 2 | 4,911,627 | 8,942,543 | 1,043,184 |
| enclosure | 2 | 4,062,650 | 8,125,296 | 0 |
| reading_room | 3,904 | 4,035,071 | 12,533,738 | 109,319 |

In `flight_common.glsl`, `eval_direct_lighting` visits every area emitter triangle for counts up to 32. For five through 32 it allocates max(1, floor(g²/4)) draws per triangle at one repetition. Workshop therefore has the same area draw count at both rates, and its spot light is deterministic. For two triangles Flight allocates max(1, floor(g²/2)) draws per triangle. Enclosure saves roughly 0.29 ms of Flight, less than the measured G-buffer pass alone. In blog_spheres the sharp segment count also stays fixed. Above 32 triangles Flight samples the emitter CDF, so reading_room benefits more from reducing g. Achieving the requested speedup on every scene would require changing the sampling work or integrating the filters more tightly into Flight. Production shader and reader sources are unchanged.

## Quality against 512-spp vk_pathtrace

The checker computes PSNR with unit peak over RGB after componentwise Reinhard compression and the standard sRGB transfer function. MAE is over the original linear HDR RGB. All four independent PT runs completed with zero nonfinite outputs and zero shader NaN events. PT GPU times were 9.056 s for workshop, 5.752 s for blog_spheres, 4.573 s for enclosure and 13.908 s for reading_room. Finite-sample noise remains in the references.

Each quality cell gives dB / MAE. Gains compare the filtered frame to raw g=2 at the same pose and stream. A positive MAE reduction is better.

| Scene | Endpoint | Raw g=1 | Hybrid | Raw g=2 | dB gained | MAE reduction |
|---|---|---:|---:|---:|---:|---:|
| workshop | fly 30 | 30.5638 / 0.0127215 | 30.8070 / 0.0122924 | 30.5638 / 0.0127215 | +0.2432 | 0.0004291 (3.37%) |
| workshop | static 16 | 30.5596 / 0.0127295 | 30.8307 / 0.0121913 | 30.5596 / 0.0127295 | +0.2711 | 0.0005383 (4.23%) |
| blog_spheres | fly 30 | 33.3451 / 0.0061188 | 34.3353 / 0.0053960 | 33.8080 / 0.0058446 | +0.5274 | 0.0004487 (7.68%) |
| blog_spheres | static 16 | 33.3367 / 0.0061335 | 34.3467 / 0.0053752 | 33.8094 / 0.0058600 | +0.5374 | 0.0004848 (8.27%) |
| enclosure | fly 30 | 36.314 / 0.0068868 | 42.9258 / 0.0039744 | 38.6022 / 0.0058135 | +4.3236 | 0.0018392 (31.64%) |
| enclosure | static 16 | 36.3240 / 0.0068884 | 42.9403 / 0.0039660 | 38.5927 / 0.0058153 | +4.3477 | 0.0018493 (31.80%) |
| reading_room | fly 30 | 27.2996 / 0.0094428 | 30.4307 / 0.0058107 | 28.4534 / 0.0077807 | +1.9774 | 0.0019700 (25.32%) |
| reading_room | static 16 | 27.3307 / 0.0093482 | 30.4340 / 0.0057737 | 28.4540 / 0.0077543 | +1.9801 | 0.0019806 (25.54%) |

### Static checkpoints

| Scene | Frame 1 | Frame 4 | Frame 8 | Frame 16 |
|---|---:|---:|---:|---:|
| workshop | 30.7177 / 0.0124333 | 30.6910 / 0.0124154 | 30.3529 / 0.0132771 | 30.8307 / 0.0121913 |
| blog_spheres | 34.3452 / 0.0054231 | 34.3090 / 0.0054225 | 34.2452 / 0.0054394 | 34.3467 / 0.0053752 |
| enclosure | 42.8634 / 0.0041821 | 42.5999 / 0.0040181 | 42.3092 / 0.0039998 | 42.9403 / 0.0039660 |
| reading_room | 30.5460 / 0.0057908 | 30.4354 / 0.0058138 | 30.1785 / 0.0059773 | 30.4340 / 0.0057737 |

The measured errors rise and fall between checkpoints. Jitter changes visible coverage, especially around the pegboard holes. The first frame already benefits from the local variance boost. In reading_room the frame-one PSNR is slightly higher than the centered final result. The constant-camera comparison measures both convergence and the subpixel sequence.

### Texture and reflection inspection

The workshop check uses horizontal and vertical first differences of Y = (R + 2G + B)/4 in the same display space. Gain is the dot product with the PT gradient divided by PT gradient energy. It measures alignment to PT, which is noisy, particularly on the wall. Retention divides hybrid gain by raw g=2 gain. The last column gives mean absolute gradient error against PT. Regions use top-left coordinates and width × height.

| Region | Rectangle | Raw gain | Hybrid gain | Retention | Raw / hybrid gradient error |
|---|---|---:|---:|---:|---:|
| pegboard | (910,280) 320 × 172 | 0.989728 | 0.989588 | 99.99% | 0.03846638 / 0.03814784 |
| grout | (1320,220) 360 × 360 | 0.338244 | 0.334739 | 98.96% | 0.00915431 / 0.00886593 |
| wood | (800,528) 428 × 88 | 0.936070 | 0.913614 | 97.60% | 0.0196 / 0.0153 |

I inspected the full-scene PNG comparisons and nearest-neighbor 2× crops of the static and flight endpoints. The holes stayed separated, the mortar relief remained legible, and the bench edge and tools remained distinct. The bench ROI includes highlights and tools, so it measures their edges along with wood grain. Grout has less absolute contrast than PT even in raw Flight. Some one-sample stair-stepping remains on cutouts and silhouettes. Gold and copper highlights became substantially smoother after limiting the polished-metal bypass. The glass bottles and mirror sphere kept sharp reflections, including noise already present in Flight. Enclosure's penumbra and the reading-room chair shadows lost most of the grain. Flight still differs from PT around glass caustics, the pot rim, the ceiling and the reading-room floor. The denoiser cannot reconstruct light missing from the input.

To inspect a workshop crop after the commands above, use ImageMagick. The columns are raw g=2, filtered static, filtered flight and PT. Other inspected rectangles use origins (1380,400), (792,480) and (1053,509).

```sh
convert "$D/workshop/static_g2.ppm" "$D/workshop/static_filtered_16.ppm" \
    "$D/workshop/fly_filtered_30.ppm" "$D/workshop_vk_pt.ppm" \
    -crop 154x105+975+315 +repage -sample 200% +append "$D/pegboard.png"
```

## Motion and discontinuity probes

The CPU check independently projects a subset of raster barycentrics in double precision during a combined translation and yaw. The table gives an upper bound on the largest measured per-axis difference in pixels, with a 0.01 px failure threshold. The static jitter-only maximum was below 0.000029 px. Every projected center outside the prior viewport had history length one. The last column counts pixels with history longer than one in the moving-camera probe.

| Scene | Max error px | Off-screen resets | Protected samples | Retained history |
|---|---:|---:|---:|---:|
| workshop | 0.0003393 | 92,438 | 35,044 | 1,632,433 |
| blog_spheres | 0.0002922 | 91,723 | 237,108 | 1,732,434 |
| enclosure | 0.0002472 | 93,839 | 102 | 1,964,648 |
| reading_room | 0.0003241 | 91,123 | 102,508 | 1,576,413 |

Each scene passed the following checks with zero nonfinite values.

- Protected samples matched the unfiltered g=1 channels exactly. Flight parity matched all 6,220,800 channels at each sampling rate.
- Replacing the incoming radiance with black, without changing geometry or declaring a cut, left exactly zero output and no retained history. Restoring the original noisy radiance without a reset also reused zero histories and matched a fresh render exactly. This simulates an all-lights toggle at the denoiser input.
- Dense off-screen external motion rejected every tap. Four wavelet passes on black plus the original direct RGB reproduced that RGB exactly through the command-recording API.
- A sudden camera jump to 0.65 radians yaw and 0.22 scene radii translation triggered the automatic cut rule. All histories reset immediately. The output matched an explicit cold frame exactly.

These tests bound the observed ghosting cases. They cannot establish zero ghosting under every partial lighting change, deformation, moving specular highlight or path of a real actor.

## Vulkan gates

The Release build used `-Wall -Wextra -Wpedantic` with the existing Vulkan target defaults and produced zero warnings. All four GLSL 460 sources passed direct `glslc --target-env=vulkan1.3 -O` and `spirv-val --target-env vulkan1.3` checks and matched the CMake binaries. All 39 built SPIR-V modules passed validation. Backend include checking followed 8,535 includes from 368 files with zero violations.

The live enclosure command above returned zero. Loader debug showed the instance and device insertion of `libVkLayer_khronos_validation.so` through layer shutdown. Khronos reported `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` in its current enables. The log contained zero validation errors, zero synchronization hazards and zero leaked objects. The validation run also exercised both sampling rates, PT, both wavelet counts and all discontinuity probes.

A second live SyncVal run at 317 × 179 with four wavelet passes, four moving and four stationary frames, zero warmup, no jitter and no PT exercised partial workgroups and the fourth ping-pong pass. It passed the same parity and transition checks.
