# VK_PLUMA Engineering & Agent Workflow Rules

## 1. Milestone Commit Discipline (Mandatory Project Foundation)

Every agent and worker operating in this repository MUST commit progress incrementally at every verified milestone rather than batching an entire multi-stage task into a single commit:

1. **Build & Shader Milestone**: Commit as soon as new/edited C++ targets build with **0 warnings** (`-Wall -Wextra -Wpedantic`), all GLSL 460 shaders compile with `glslc --target-env=vulkan1.3 -O` and pass `spirv-val --target-env vulkan1.3`, and `python3 tools/backend_includes.py` reports **0 violations**.
2. **Parity & Accuracy Milestone**: Commit as soon as numerical parity / CPU-vs-GPU / bit-exact checks pass with `0` NaN/Inf.
3. **Validation & Benchmark Milestone**: Commit after genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation (`VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`) passes with **0 errors / 0 hazards / 0 leaks** and benchmark / visual checks are recorded.
4. **Review & Fix Milestone**: Every post-review bug fix, integration wiring step, and documentation update gets its own clean, atomic commit.

## 2. Git Hygiene & Privacy Gate

Before every commit, verify that staged changes and commit messages contain **zero** personal usernames, absolute local filesystem paths, internal server hostnames/IPs, secrets/tokens, or agent attribution trailers.

## 3. Hard Architecture Constraints (`SpectraSim-RT` / `SpectraSim-GF`)

- **Shaders**: GLSL 460 compiled with `glslc --target-env=vulkan1.3 -O` and validated by `spirv-val --target-env vulkan1.3`.
- **Render Passes**: Classic `VkRenderPass` + `VkFramebuffer` only (no `VK_KHR_dynamic_rendering`).
- **Ray Tracing**: Compute-stage `VK_KHR_ray_query` (`rayQueryEXT`) on `GpuScene::scene_tlas` / `region_tlas`.
- **Backend Layering**: `python3 tools/backend_includes.py` MUST remain **0 violations** — files under `cpp/include/bolt/backend/` and `cpp/src/backend/` must never `#include` `frontend/`, `scene/`, `material/`, `pathtracer/`, or `vulkan/`. Use pure-backend callback hooks when integrating GPU accelerators.
- **Validation**: Always verify with genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation (confirmed active via `VK_LOADER_DEBUG=layer` or a negative-control probe) with **0 errors / 0 sync hazards / 0 leaks**.
- **Visual & Scientific Integrity**: Report exact real measurements honestly (including shared-host load or physical bias), and visually inspect rendered PNGs/zoom crops after rendering changes.
