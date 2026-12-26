# Offline Vulkan frame snapshots and replay

## Running a capture

Build the fp32 Vulkan targets with zlib available. The snapshot library uses zlib's IEEE CRC32 implementation. Choose writable `SNAPS` and `RESULTS` directories outside the checkout. Commands run from the project root.

```sh
cmake --build cpp/out/build --target vk_snapshot_replay vk_read_scene -j8
app=cpp/out/build/vk_snapshot_replay
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE
"$app" --dump "$SNAPS/workshop.pluma_snap" --device 0 --n 8 --K 4 \
  --g 2 --reps 1 --fp16 --check-interval 4 --out "$RESULTS/dump" workshop 1920 1080

"$app" --replay "$SNAPS/workshop.pluma_snap" --device 0 --stage all \
  --warmup-ms 1000 --bench-iters 7 --out "$RESULTS/replay"

"$app" --replay "$SNAPS/workshop.pluma_snap" --device 0 --stage transport \
  --frames 3 --no-readback
```

Only dump calls `setup::build_read_frame`. It uses the same lookup Flight settings, carrier, operators, complement and GPU upload paths as `vk_read_scene`. Add `--with-caustics` at dump time to store the prebuilt unfound-light table. Replay accepts the file alone, including when original scene assets are offline. A working Vulkan installation and the compiled project shaders are still required.

| Stage | Work submitted |
| --- | --- |
| `all` | Rebuild both ray-query trees, build transport and pack fresh H, solve, rasterize and read Flight. |
| `transport` | Build both trees, then run transport and pack. Check the final H nonzero count. |
| `solve` | Upload the stored F, H, G, buckets and IN directly. Skip the scene upload, AS, builder and reader. |
| `read` | Rebuild both trees, upload the stored Flight tables and run raster and wavefront readout. |

`--frames N` runs N copies of the fixed camera and inputs. Each copy has `--bench-iters` iterations, default one. The product is bounded at one million. There is no automatic warmup. `--warmup-ms` adds unmeasured GPU work and should be omitted for short simulator traces. Only the last measured iteration downloads vectors and RGB. `--out` saves the available linear fp32 arrays as `NAME_u.npy` and `NAME_vk_flight.npy`, with a display PPM. `--no-readback` omits these downloads and their self-checks. It cannot be combined with `--out`.

Replay inherits precision and convergence interval. A precision override to fp16 on an fp32 file converts packed weights once on upload. An fp16 dump cannot recover discarded fp32 bits. For a changed precision or interval, `compare_settings=0` reports the field delta without enforcing the original convergence result. Non-finite checks and the Flight checksum still apply when downloaded.

## Data and execution contract

- `bolt::vk::FrameSnapshot` in `bolt/vulkan/snapshot_gpu.hpp` holds the camera, sampling controls, reference GPU u, CPU comparison, linear image mean and RGB CRC32. `capture_tables` reads the actual upload layouts. For buffers lacking transfer-source usage it binds a short-lived transfer view to the same single allocation at offset zero after checking size and memory type. This depends on the current `VkContext` allocator.
- The scene includes both vertex streams, cell offsets and bounds, triangle metadata, region-face mapping, material and texture tables, texels, sRGB and roughness lookup tables, lights, sky, original spot lamps and opaque triangle IDs. Each nonempty cell keeps its custom instance index. `upload_snapshot` batches static transfers and builds separate scene and region BLASes followed by the two TLASes. The snapshot contains no Vulkan handles or device addresses.
- The transport input is a minimal `AssembledScene` with numbering, handover, face-cell mapping, plane frames, partitions, pieces, polygons and grid bins. The existing `TransportBuilderGpu` flattens these descriptors once. Its compute ray queries use `scene_tlas` and `region_tlas`. `build_solver_links` produces the first fresh H. Repeated frames use `repack_solver_links`. Only a 32-byte count summary crosses to the host per pack. The solver binds those H buffers directly alongside snapshot G and IN. `capture_links` stores the dump's packed H for isolated solves.
- F includes cell descriptors, CSR rows, targets, columns, native weight words and bucket records. S and laid-in sources feed a persistent `SolverGpu`. The replay has no CPU frame, operator, carrier or Flight field construction. Vulkan submissions, the existing solver's source staging and convergence checks, the mask setup and timestamp collection still use the host.
- As in the live app, Flight samples the **stored complement** from the prepared frame, including per-cell patch ranges, patch slopes, triangle irradiance, 3D voxel offsets and references. The new GPU u is checked separately. Changing the solve settings does not regenerate the complement. The reader uses the classic camera and spot render passes, the static cell-light mask where applicable, and the alpha, metal and sharp queues. Per-hit caustics and calibrated Flight variants are outside this format.

### File layout and checks

`save_snapshot` writes a temporary sibling then renames the closed file. `load_snapshot` checks the mapped regular file before creating a Vulkan context. The version 2 header is 32 bytes, little-endian.

| Offset | Representation | Meaning |
| --- | --- | --- |
| 0 | 8 bytes | `PLUMAGPU` |
| 8, 12 | two u32 | Version 2 and endian marker `0x01020304` |
| 16 | u64 | Exact payload byte count |
| 24, 28 | two u32 | CRC32 of payload and of header bytes 0 through 27 |

`archive` in `snapshot_gpu.cpp` is the shared encoding and decoding order. Variable arrays have u32 element counts. POD tables use the project's little-endian fp32 ABI. Nested containers, booleans and geometry frames are encoded explicitly. A schema or GPU layout change requires a version bump. The solver bucket layout requires matching subgroup size.

Limits include 8 GiB each for the file and decoded allocation budget, 2 GiB per flat array, 255 name bytes, 1,024 cells, at most 2²² unknowns, 16,384 per image dimension and 2²⁵ pixels. Length and remaining-byte checks precede array allocation. Additional checks cover monotone CSR offsets, indices, weights, row buckets, triangle and material references, cell ranges, grid dimensions, patch references, caustic lattice bounds and the device SSBO limit. CRC32 detects corruption. Use trusted files built for the same ABI.

Ten negative cases returned exit code 3 before device setup. Cases included a short header, truncated or extended file, wrong magic, wrong version, corrupt payload, excessive name length, invalid camera width, excessive reference count and trailing bytes. The final four had recomputed CRCs.

## Measurements on device 0

All six frames were 1920 × 1080, n = 8, K = 4, g = 2, one repetition, fp16 weights, interval 4, default stream 11. The GPU was a GeForce RTX 3090. The host had two Xeon Gold 5218 sockets and 64 logical CPUs. Captures and replays ran sequentially on a shared machine. The pre-run device samples for the seven-iteration benchmarks ranged from 0 to 20% utilization and 243 to 937 MiB in use. The one-minute host load was about 57–60 during these runs. Other activity and clock changes affect wall time.

### Offline preparation

CPU setup covers scene loading through `build_read_frame`. Dump includes CPU setup, the GPU reference, extraction, the independent CPU solve, output files and snapshot writing. Both exclude context creation. Enclosure and workshop were dumped with validation enabled. MB uses decimal bytes. MiB is the sum of Vulkan scene buffers and AS, transport allocations, F, G, H, IN and Flight tables. It excludes transient staging, solver work buffers, raster targets, wavefront queues, alignment overhead and driver memory. Cells are scene cells followed by solver cells.

| Scene | Triangles | Cells | Textures | Patches | Table VRAM MiB | Snapshot MB | CPU setup s | Dump s | Write ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 36,550 | 12 / 13 | 0 | 1,470 | 164.79 | 18.977 | 10.805 | 24.383 | 45.0 |
| blog_spheres | 145,994 | 11 / 12 | 0 | 1,893 | 255.10 | 59.553 | 15.449 | 18.406 | 123.7 |
| workshop | 267,038 | 36 / 37 | 6 | 3,524 | 810.98 | 343.666 | 106.355 | 127.734 | 503.8 |
| reading_room | 224,916 | 177 / 178 | 8 | 8,580 | 1,710.08 | 547.944 | 117.748 | 134.079 | 702.2 |
| arcade | 1,393,276 | 38 / 39 | 3 | 10,347 | 906.10 | 481.055 | 81.536 | 97.026 | 589.6 |
| card.gltf | 2 | 1 / 2 | 1 | 96 | 11.98 | 0.393 | 0.389 | 1.296 | 1.2 |

### Replay setup

Each condition used three new processes, each with empty Vulkan objects. For the cold case, each test called `fsync` and `posix_fadvise(..., POSIX_FADV_DONTNEED)` on just the snapshot before launching. This requests file-cache eviction and cannot guarantee a cold storage controller. Cached runs reopened the same file without eviction. Load includes mapping, both CRCs, decoding and semantic checks. Flat arrays of at least 1 MiB decode in a team of up to eight threads. Static uploads reuse a 16 MiB staging window.

Each speedup uses the CPU time recorded in the corresponding benchmark snapshot divided by **load + static upload + both AS builds**. It measures the frame preparation replaced by the snapshot. Context creation, the builder's separate descriptor upload, driver pipeline creation, first link initialization and frame execution are excluded. Disk and host contention limited cold gains, particularly for blog_spheres. The final validation repeat under different host load took 8.873 s of CPU setup on enclosure and 70.070 s on workshop. Those baselines would yield 89.6× and 66.2× against the same cold medians. These measurements do not establish a 1,000× speedup.

All timings below are ms. Load and upload are from the trial with the median cold total. The range is the smallest and largest cold total.

| Scene | Load | Upload incl. AS | Cold median | Cold range | Cold speedup | Cached median | Cached speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 60.02 | 38.96 | 98.98 | 87–102 | 109.2× | 65.16 | 165.8× |
| blog_spheres | 154.73 | 82.35 | 237.07 | 228–246 | 65.2× | 138.95 | 111.2× |
| workshop | 827.11 | 231.52 | 1,058.63 | 1,013–1,079 | 100.5× | 431.65 | 246.4× |
| reading_room | 687.86 | 312.34 | 1,000.19 | 893–1,093 | 117.7× | 884.56 | 133.1× |
| arcade | 508.37 | 207.50 | 715.87 | 672–954 | 113.9× | 705.43 | 115.6× |
| card.gltf | 1.10 | 16.08 | 17.18 | 13–18 | 22.6× | 15.44 | 25.2× |

Additional detail from the same median-cold trials follows. BLAS and TLAS are GPU timestamps included in upload. Builder is a subset of pipeline initialization, which also includes raster targets and mask setup. Static links estimates the initial `build_solver_links` wall time less the pack wall time. Driver compilation can also happen lazily during the first frame. These are component times, so they cannot predict full process latency on a machine without a shader cache.

| Scene | BLAS | TLAS | Vulkan context | Pipeline init | Of which builder | Static links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 0.472 | 0.053 | 701.0 | 60.7 | 23.3 | 18.8 |
| blog_spheres | 0.666 | 0.052 | 555.8 | 78.1 | 30.8 | 20.8 |
| workshop | 0.895 | 0.076 | 661.6 | 122.7 | 54.9 | 31.5 |
| reading_room | 1.076 | 0.129 | 534.7 | 260.2 | 149.4 | 132.3 |
| arcade | 3.522 | 0.074 | 535.4 | 55.0 | 32.5 | 18.0 |
| card.gltf | 0.081 | 0.034 | 579.6 | 30.9 | 12.8 | 22.6 |

### Per-stage GPU times

Values are Vulkan timestamp medians in ms from seven full iterations after a one-second warmup, with validation disabled. Each column has its own median. Mask is a one-time build for fixed geometry. Zero for spot or mask means that the corresponding light type was absent. `read_total` measures camera visibility plus Flight, following the live reader's convention. Host wait time, image downloads and the spot pass are separate.

| Scene | transport_build | pack | solve_gpu | Rounds | spot_map | Mask once | cam_vis | Flight | read_total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| enclosure | 0.782 | 0.021 | 1.125 | 32 | 0 | 0.017 | 0.110 | 1.006 | 1.116 |
| blog_spheres | 1.071 | 0.027 | 1.873 | 28 | 0 | 0.022 | 0.170 | 2.735 | 2.905 |
| workshop | 2.992 | 0.055 | 12.392 | 24 | 0.077 | 0.325 | 0.173 | 5.188 | 5.360 |
| reading_room | 7.845 | 0.137 | 14.964 | 16 | 0 | 0.402 | 0.171 | 4.312 | 4.484 |
| arcade | 4.275 | 0.044 | 4.678 | 20 | 0 | 0 | 0.277 | 2.016 | 2.296 |
| card.gltf | 0.066 | 0.016 | 0.050 | 4 | 0 | 0 | 0.062 | 0.486 | 0.548 |

### Live, dump and replay parity

The stock control used this command for enclosure, blog_spheres and workshop.

```sh
cpp/out/build/vk_read_scene --device 0 --gpu-transport --fp16 --check-interval 4 \
  --n 8 --K 4 --g 2 --reps 1 --no-cpu-ref --out "$RESULTS/live" workshop 1920 1080
```

Stock writes the image and reports a norm against CPU solve. To compare actual live vectors, a temporary copy of that translation unit also wrote the XYZ components of `gpu_sol.u` as fp32 N × 3 immediately before `rel_l2_colours`. It used the stock target's compile flags and link line. Its three images matched stock byte for byte. The replay values here use the final iteration of the seven-iteration runs. The live column uses that independent execution. The dump column uses the GPU field in each file, which is what the replay CLI checks. Relative L2 uses fp64 accumulation of the squared differences divided by the squared reference norm, then the square root. The CPU column records the dump's GPU versus CPU solver discrepancy. A dash means no separate live control was run.

| Scene | u vs live | Max abs u vs live | u vs dump | Dump u vs CPU | Mean linear RGB | RGB CRC32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| enclosure | 8.298e-9 | 2.980e-8 | 8.841e-9 | 8.731e-3 | 0.187798 | d92eb658 |
| blog_spheres | 3.605e-8 | 7.451e-9 | 3.651e-8 | 8.829e-3 | 0.048690 | 705a832f |
| workshop | 1.718e-8 | 2.980e-8 | 1.896e-8 | 6.929e-3 | 0.109462 | 12db4a80 |
| reading_room | — | — | 1.904e-9 | 1.049e-3 | 0.045375 | 41fe3b2a |
| arcade | — | — | 1.505e-8 | 6.609e-3 | 0.373016 | 8a76279b |
| card.gltf | — | — | 0 | 3.756e-5 | 0.086122 | 94def49c |

All three live and all six dump comparisons had byte-identical linear RGB arrays with **max absolute difference 0**. The downloaded solver vectors and RGB contained zero NaN or Inf. The fresh-H field matched within the required relative threshold of 1e-6. The transport shader scatters contributions using `atomicAdd` in `transport_build.comp`, so CSR order and floating-point summation order can vary. Holding the dump's H fixed with `--stage solve --frames 2 --bench-iters 2` gave **exact u, relative L2 0** on all six files. The CLI's dump-side u comparison is a self-reference. The separate CPU metric and live controls above establish the numerical bounds.

Enclosure also passed isolated transport and read runs of two frames × two iterations, plus a three-frame full trace with vector and image downloads disabled. A separate fp32 `blog_spheres` capture at 640 × 360 with `--n 4 --K 2 --check-interval 4 --with-caustics` restored 137,406 samples and zero places. Full replay had u relative L2 3.798e-8, RGB CRC32 `c4744603`, max absolute pixel delta 0 and no non-finites. The fp16 conversion and interval 1 override on this file reported a 3.192e-4 field delta with `compare_settings=0`.

## Scene coverage and visual checks

The built-in workshop, reading room and arcade generators live under `cpp/src/scene/kit/complex`. Both requested large scenes completed, so no grid fallback was needed. The room exercised 3,904 area lights, 63,336 voxels and 466,979 patch references. Workshop exercised a spot map, an area-light mask and all three wavefront queues. Arcade exercised a million-plus triangles and the zero-area-light path.

The native loader in `cpp/src/scene/gltf/load.cpp` requires a matching `.regions` sidecar. The temporary glTF 2.0 fixture used a data-URI vertex/index buffer, a data-URI 2 × 2 RGB PNG and one double-sided nonmetallic material. Positions in winding order were (−1, −0.7, 0), (1, −0.7, 0), (1, 0.7, 0), (−1, 0.7, 0), with UVs (0,0), (1,0), (1,1), (0,1) and u16 indices 0,1,2,0,2,3. The texture used linear magnification and clamped edges. Its RGB8 pixels in row-major order were (235,107,47), (244,206,92), (45,97,177), (42,172,146). Base color was (0.7,0.7,0.7,1) and roughness was 1.

```text
box panel -1.05 -0.75 -0.05 1.05 0.75 0.05
camera 0 0 2.5 0 0 0 42
point 0.45 0.7 1.6 10 10 10
environment 0.02 0.02 0.02
```

The dump accepted the native file path in place of a built-in name.

```sh
"$app" --dump "$SNAPS/card.pluma_snap" --device 0 --fp16 --check-interval 4 \
  --out "$RESULTS/dump" "$FIXTURE/card.gltf" 1920 1080
"$app" --replay "$SNAPS/card.pluma_snap" --device 0 --out "$RESULTS/replay"
```

Both inputs were moved away before replay. The single-cell scene retained its texture and point light and exercised an empty H with 460 G entries. This is a native glTF import and offline replay check. It does not cover glTF export or a general external asset corpus.

I inspected PNG previews from all six PPMs and full-resolution crops of the two larger scenes. The workshop benches, stools and lit shelf were visible. Enclosure and blog_spheres retained the box shadow and sphere reflections respectively. The room showed its window, chairs and bookshelves. Arcade showed receding columns, long shadows, blue vases and reflective spheres. Both large-scene crops showed visible sampling speckle at g = 2 and one repetition, also present in their dump images. The card showed the interpolated four-color texture.

## Build and validation gates

Both C++ targets built with zero warnings under the project's `-Wall -Wextra -Wpedantic` flags. The backend include audit followed 8,535 includes in 368 files with zero violations. Independent optimized compilation and validation covered 25 GLSL 460 sources including the caustic projection variant. All 27 build-tree SPIR-V modules also passed. No shader or backend source changed.

```sh
python3 tools/backend_includes.py
cmake --build cpp/out/build --target bolt_vk_shaders bolt_vk_pathtrace_shader \
  bolt_vk_transport_shader bolt_vk_caustics_shader -j8
src=cpp/shaders/vulkan
mkdir -p "$RESULTS/shaders"
for f in "$src"/*.comp "$src"/*.vert "$src"/*.frag
do
  grep -q '^#version 460' "$f" || exit 1
  glslc --target-env=vulkan1.3 -O -I "$src" "$f" -o "$RESULTS/shaders/$(basename "$f").spv" || exit 1
done
glslc --target-env=vulkan1.3 -O -std=460 -fshader-stage=compute -DBOLT_PROJECT_PLACES=1 \
  -I "$src" "$src/caustics_eval.glsl" -o "$RESULTS/shaders/caustics_project.comp.spv"
for f in "$RESULTS/shaders/"*.spv cpp/out/build/shaders/*.spv
do
  spirv-val --target-env vulkan1.3 "$f" || exit 1
done
```

For the validation runs, use the SDK layer with informational logging to confirm the enabled feature and driver layer chain.

```sh
export VK_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export VK_LOADER_DEBUG=layer VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_REPORT_FLAGS=error,warn,info
export VK_LAYER_SETTINGS_PATH="$RESULTS/layer"
mkdir -p "$VK_LAYER_SETTINGS_PATH"
cat > "$VK_LAYER_SETTINGS_PATH/vk_layer_settings.txt" <<'LAYER'
khronos_validation.enables = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
khronos_validation.validate_sync = true
khronos_validation.report_flags = error,warn,info
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
LAYER
for scene in enclosure workshop
do
  "$app" --device 0 --sync-validation --dump "$SNAPS/$scene.pluma_snap" \
    --n 8 --K 4 --fp16 --check-interval 4 --g 2 --reps 1 --out "$RESULTS/dump" \
    "$scene" 1920 1080 > "$RESULTS/dump_$scene.log" 2>&1 || exit 1
  "$app" --device 0 --sync-validation --replay "$SNAPS/$scene.pluma_snap" \
    --frames 2 --out "$RESULTS/replay" > "$RESULTS/replay_$scene.log" 2>&1 || exit 1
  cmp "$RESULTS/dump/${scene}_vk_flight.npy" "$RESULTS/replay/${scene}_vk_flight.npy" || exit 1
done
```

All four logs showed load and unload of `libVkLayer_khronos_validation.so`, device insertion of `VK_LAYER_KHRONOS_validation` and `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` under current enables. Both captures and both two-frame replays exited successfully with zero validation errors, synchronization hazards or reported leaks. The loader warned that the implicit Mesa device-selection layer advertises Vulkan 1.2 while the application requests 1.3.
