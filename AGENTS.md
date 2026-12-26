# VK_PLUMA Project Management & Agent Workflow Standard

This document defines the mandatory project management, commit discipline, commit format, and verification standards for all human and AI agents (Codex, Antigravity, Claude Code, etc.) working in `VK_PLUMA`.

---

## 1. Parallel Swarm & Worktree Governance

- **Isolated Worktrees**: Parallel tracks MUST run in disjoint Git worktrees (`cpp/out/wt_p<phase>_w<n>`) on dedicated branches (`vk-p<phase>-w<n>`) with strictly non-overlapping owned files.
- **Leader Review-Fix-Integrate Loop**: Every worker deliverable must undergo line-by-line review (code, build warnings, layering, numerical parity, Sync Validation, and visual inspection). Issues must be fixed before merging into the integration branch.
- **Explicit Worker Briefing**: Every worker prompt or resume instruction MUST reference this `AGENTS.md` and require incremental milestone commits (Section 2) in the standardized format (Section 3). Never run `git commit` inside an active worker's worktree concurrently while that worker is editing files.

---

## 2. Mandatory Milestone Commit Discipline

Progress MUST be committed incrementally at every verified milestone rather than batched into one monolithic commit at the end of a long run:

1. **Milestone `build`**: Commit as soon as new/edited C++ targets build with **0 warnings** (`-Wall -Wextra -Wpedantic`), all modified/added GLSL 460 shaders compile with `glslc --target-env=vulkan1.3 -O` and pass `spirv-val --target-env vulkan1.3`, and `python3 tools/backend_includes.py` reports **0 violations**.
2. **Milestone `parity`**: Commit as soon as numerical parity / CPU-vs-GPU / bit-exact checks pass with `0` NaN/Inf.
3. **Milestone `validate`**: Commit after genuine `VK_LAYER_KHRONOS_validation` + Synchronization Validation (`VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`) passes with **0 errors / 0 sync hazards / 0 leaks**, and benchmark / visual verification checks complete.
4. **Milestone `fix` / `integrate` / `docs`**: Every review bug-fix, branch integration wiring step, performance tuning iteration, and documentation update MUST receive its own atomic commit.

---

## 3. Standardized Commit Message Format

All commits MUST follow this Conventional Commit structure:

```text
<type>(<scope>): <concise imperative summary, <=72 chars, no trailing period>

Milestone: <build | parity | validate | fix | integrate | docs>
Track: <P<phase>-W<n> | main>
Changes:
- <what changed technically and why>
Checks: <build=0w; spirv-val=PASS; backend_includes=0; syncval=0err|NOT_RUN; key metrics>
```

### Allowed `<type>`
- `feat`: new GPU/CPU capability, kernel, CLI flag, or driver
- `perf`: performance optimization preserving physics/parity
- `fix`: bug fix, synchronization hazard fix, visual artifact fix
- `refactor`: structural cleanup without behavior change
- `test`: standalone certification / parity / benchmark harness
- `build`: CMake, shader compilation pipeline, dependency wiring
- `docs`: architecture docs, benchmark reports, project rules (`AGENTS.md`)
- `chore`: cleanup, formatting, non-code maintenance

### Allowed `<scope>`
`vulkan`, `solver`, `flight`, `gaze`, `transport`, `operator`, `caustics`, `raster`, `scene`, `pathtrace`, `backend`, `cmake`, `repo`

### Example
```text
perf(flight): add throughput-gated Fresnel split for hollow glass

Milestone: validate
Track: main
Changes:
- Gate smooth-glass Fresnel splitting on bolt_max3(throughput) > 0.25 with depth 4
- Preserve 4-wall hollow glass transmission without dark speckles while cutting Q2 warp tail
Checks: build=0w; spirv-val=PASS; backend_includes=0; syncval=0err; workshop Q2 7.10->2.30 ms, 62.26 dB PSNR, bit-exact 3Q vs unified
```

### Strict Git Hygiene & Privacy Gate
Before every commit, verify that staged diffs and commit messages contain **ZERO**:
- personal usernames or absolute local filesystem paths,
- internal server hostnames or IP addresses,
- credentials, API keys, or session tokens,
- agent attribution or co-author trailers.

---

## 4. Hard Architecture Constraints (`SpectraSim-RT` / `SpectraSim-GF`)

- **Shaders**: GLSL 460 compiled with `glslc --target-env=vulkan1.3 -O` and validated by `spirv-val --target-env vulkan1.3`.
- **Render Passes**: Classic `VkRenderPass` + `VkFramebuffer` only (NO `VK_KHR_dynamic_rendering`).
- **Ray Tracing**: Compute-stage `VK_KHR_ray_query` (`rayQueryEXT`) on `GpuScene::scene_tlas` / `region_tlas`.
- **Backend Layering**: `python3 tools/backend_includes.py` MUST report **0 violations**. Files under `cpp/include/bolt/backend/` and `cpp/src/backend/` MUST NEVER `#include` `frontend/`, `scene/`, `material/`, `pathtracer/`, or `vulkan/`. Integrate GPU accelerators into backend pipelines strictly via pure-backend callback hooks.
- **Genuine Validation**: Always verify `VK_LAYER_KHRONOS_validation` + Sync Validation is genuinely loaded (`VK_LOADER_DEBUG=layer` or negative-control hazard probe) and exits with **0 errors / 0 sync hazards / 0 leaks**.
- **Honest Scientific Reporting & Visual Verification**: Report real measured numbers honestly (disclosing background GPU load or physical bias), and visually inspect rendered PNGs/zoom crops after any shading or optics change.
