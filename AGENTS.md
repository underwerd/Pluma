# VK_PLUMA Project Management & Agent Workflow Standard

This document defines the mandatory project management, fine-grained atomic commit discipline, unified commit format, and verification standards for all human and AI agents (Codex, Antigravity, Claude Code, etc.) working in `VK_PLUMA`.

---

## 1. Parallel Swarm & Worktree Governance

- **Isolated Worktrees**: Parallel tracks MUST run in disjoint Git worktrees (`cpp/out/wt_p<phase>_w<n>`) on dedicated branches (`vk-p<phase>-w<n>`) with strictly non-overlapping owned files.
- **Leader Review-Fix-Integrate Loop**: Every worker deliverable must undergo line-by-line review (code, build warnings, layering, numerical parity, Sync Validation, and visual inspection). Issues must be fixed before merging into the integration branch.
- **Explicit Worker Briefing**: Every worker prompt or resume instruction MUST reference this `AGENTS.md` and require incremental atomic commits (Section 2) in the unified format (Section 3). Never run `git commit` inside an active worker's worktree concurrently while that worker is editing files.

---

## 2. Fine-Grained Atomic Commit Discipline

- **Granularity**: Commit locally after every completed independent logical step (single-module fix, feature, unit test, config change, or report). Multi-module bundled mega-commits are forbidden.
- **Separation of Concerns**: Keep `refactor` separate from `feat`/`fix`, source code separate from `config`, and code separate from `docs`.
- **Forbidden Commits & Pushes**: Never commit large trace files or build artifacts (`out/`, `.npy`, `.ppm`, `.log`, traces); never run `git push` without explicit user authorization.
- **Standardized Milestones**:
  1. `build`: new/edited C++ targets build with **0 warnings** (`-Wall -Wextra -Wpedantic`), GLSL 460 shaders compile with `glslc --target-env=vulkan1.3 -O` and pass `spirv-val --target-env vulkan1.3`, and `python3 tools/backend_includes.py` reports **0 violations**.
  2. `probe` / `parity`: diagnostic probes or numerical / CPU-vs-GPU / bit-exact parity checks pass with `0` NaN/Inf.
  3. `perf` / `validate`: genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation passes with **0 errors / 0 sync hazards / 0 leaks**, and benchmark / visual verification checks complete.
  4. `fix` / `integrate` / `docs`: every review bug-fix, integration wiring step, and documentation update gets its own atomic commit.

---

## 3. Unified Commit Message Format

All commits MUST follow this exact template:

```text
<type>(<scope>): <concise imperative summary, <=72 chars, no trailing period>

Milestone: <build | probe | parity | perf | validate | fix | integrate | docs>
Track: <P<phase>-W<n> | W<wave>-<id> | main>
Changes:
- <technical change and rationale>
Checks: <key=value; ... required build=... and tests/gate=... or NOT_RUN(reason); key measured metrics>
```

### Allowed `<type>`
`feat | perf | fix | refactor | test | build | docs | chore`

### Allowed `<scope>`
- **General**: `cmake | config | tests | eval | docs | repo`
- **Rendering / Graphics (`VK_PLUMA`)**: `vulkan | solver | flight | gaze | transport | operator | caustics | raster | scene | pathtrace | backend`
- **Simulation / Microarchitecture (`SpectraSim`)**: `rtu | ada-as | dram | l2 | icnt | capture | gfx | synth | accel-sim | probes`

### `Checks` Format Examples
- **Rendering**: `build=0w; spirv-val=PASS; backend_includes=0; syncval=0err|NOT_RUN(reason); <key measured metrics>`
- **Simulation**: `build=0w; ctest=34/34; unittest=170/170; parity=0-cycle; leakage=0-cycle; default_cfg=unchanged; app_names=0; <key measured metrics>`

### Strict Git Hygiene & Privacy Gate
Before every commit, verify that staged diffs and commit messages contain **ZERO**:
- personal usernames or absolute local filesystem paths,
- internal server hostnames or IP addresses,
- credentials, API keys, or session tokens,
- agent or AI attribution trailers.

---

## 4. Hard Architecture Constraints (`SpectraSim-RT` / `SpectraSim-GF`)

- **Shaders**: GLSL 460 compiled with `glslc --target-env=vulkan1.3 -O` and validated by `spirv-val --target-env vulkan1.3`.
- **Render Passes**: Classic `VkRenderPass` + `VkFramebuffer` only (NO `VK_KHR_dynamic_rendering`).
- **Ray Tracing**: Compute-stage `VK_KHR_ray_query` (`rayQueryEXT`) on `GpuScene::scene_tlas` / `region_tlas`.
- **Backend Layering**: `python3 tools/backend_includes.py` MUST report **0 violations**. Files under `cpp/include/bolt/backend/` and `cpp/src/backend/` MUST NEVER `#include` `frontend/`, `scene/`, `material/`, `pathtracer/`, or `vulkan/`. Integrate GPU accelerators into backend pipelines strictly via pure-backend callback hooks.
- **Genuine Validation**: Always verify `VK_LAYER_KHRONOS_validation` + Sync Validation is genuinely loaded (`VK_LOADER_DEBUG=layer` or negative-control hazard probe) and exits with **0 errors / 0 sync hazards / 0 leaks**.
- **Honest Scientific Reporting & Visual Verification**: Report real measured numbers honestly (disclosing background GPU load or physical bias), and visually inspect rendered PNGs/zoom crops after any shading or optics change.

---

## 5. Dual-Layer Documentation Standard (AI Technical Spec + Human Progress Overview)

- **AI / Engineering Technical Docs** (e.g., `docs/vulkan_baseline.md` and worker technical handoffs): Record exact code interfaces, numerical error bounds, validation commands, and full benchmark tables for downstream agents and reproducible engineering.
- **Human-Readable Progress Overview** (e.g., `docs/PROJECT_PROGRESS_OVERVIEW.md`): Convert technical milestones into plain-language summaries **without cryptic internal codes (`M0`, `A1/A2`, `P3-W2`)**. Organize strictly by clear sequential stages ("第一步、第二步、第三步…") and domain sub-tracks (e.g., RT Hardware Reverse-Engineering vs. Modeling vs. Benchmark Alignment; GF Graphics Reverse-Engineering vs. Full-Pipeline Modeling vs. Hybrid Benchmark Alignment), explicitly presenting: **Goal & Actions**, **Challenges Encountered**, **Solutions & New Methods**, **Benchmark Results**, and **Current Status / Next Step**.
