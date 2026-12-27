"""Optional image quality and deterministic movement audit (requires NumPy)."""

import argparse
from contextlib import contextmanager
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from controls import SCENES, initial, request


@contextmanager
def checked_renderer(args, build, label, *flags):
    """Run a short pre-JPEG audit and collect only this child's validation log."""
    cmd = [str(build / "vk_hybrid_roam"), "--device", str(args.device),
           "--cache-dir", str(args.cache_dir), *flags]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.device), NODEVICE_SELECT="1")
    if (build / "shaders").is_dir():
        env["BOLT_VK_SHADER_DIR"] = str(build / "shaders")
    if args.validation:
        cmd.append("--validation")
        env.update(VK_LOADER_DEBUG="layer", VK_LAYER_REPORT_FLAGS="info,warn,error")
        if "VULKAN_SDK" in env:
            layers = Path(env["VULKAN_SDK"]) / "share/vulkan/explicit_layer.d"
            if (layers / "VkLayer_khronos_validation.json").is_file():
                env["VK_LAYER_PATH"] = str(layers)
    log = args.out / f"{label}.log"
    with log.open("w") as stream, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                    stderr=stream, env=env) as process:
        yield process
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Renderer failed, see {log}")
    if args.validation:
        text = log.read_text()
        expected = ("Khronos Validation Layer Active",
                    "Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT",
                    "Unloading layer library libVkLayer_khronos_validation")
        errors = ("Validation Error", "VUID-", "SYNC-HAZARD", "not been destroyed", "leaked")
        if not all(s in text for s in expected) or any(s in text for s in errors):
            raise RuntimeError(f"Validation failed, see {log}")


def capture(process, state, reset=False):
    w, h, cmd = request(state, reset)
    process.stdin.write(cmd)
    process.stdin.flush()
    row = json.loads(process.stdout.readline())
    if row["invalid_pixels"] or row["invalid_paths"]:
        raise RuntimeError("non-finite image or path")
    raw = process.stdout.read(w * h * 3)
    return row, np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def quantile(samples, p):
    return round(sorted(samples)[math.ceil(p * len(samples)) - 1], 4)


def metrics(frame, target):
    delta = frame.astype(np.float32) - target.astype(np.float32)
    rmse = float(np.sqrt(np.mean(delta * delta)))
    return {"mae_8bit": round(float(np.mean(np.abs(delta))), 4),
            "psnr_db": round(20 * math.log10(255 / max(rmse, 1e-12)), 3)}


def audit(process, name, output, samples, references):
    state = initial(name, "1920x1080")
    state.update(SCENES[name]["views"][1], actor=False, exposure=0, key=0)
    ref = np.load(references / f"{name}_vk_pt_ref4096.npy")
    target = np.rint(255 * np.power(ref / (1 + ref), 1 / 2.2)).astype(np.uint8)
    for mode in ("u8_raw", "hybrid", "pathtrace"):
        for use_di in ([False, True] if mode != "pathtrace" else [False]):
            state.update(mode_left=mode, use_restir=use_di)
            n = samples if mode == "pathtrace" else 64
            times = []
            for f in range(n):
                row, frame = capture(process, state, reset=f == 0)
                if mode == "pathtrace" and row["pt_spp"] != f + 1:
                    raise RuntimeError("unexpected accumulation reset")
                if f >= 8:
                    times.append(row["total_ms"])
                if f in (0, 15, 63, n - 1):
                    result = dict(scene=name, mode=mode, restir=use_di, frames=f + 1, **metrics(frame, target))
                    if times:
                        result.update(gpu_p50_ms=quantile(times, .5), gpu_p95_ms=quantile(times, .95))
                    print(json.dumps(result), flush=True)
            Image.fromarray(frame).save(output / f"{name}-{mode}-{int(use_di)}.png")

    # Follow a smooth one-second camera/actor trajectory, then hard-cut back.
    state = initial(name, "1920x1080")
    state.update(actor=True)
    anchor = state["eye"]
    times = []
    for f in range(121):
        u = f / 120
        state.update(eye=[anchor[0] - .2 * u, *anchor[1:]], actor_phase=math.pi * 5 * u,
                     actor_x=SCENES[name]["actor"][0] - .48 * u)
        row, frame = capture(process, state, reset=f == 0)
        if bool(row["reset"]) != (f == 0) or row["blas_refit_ms"] <= 0:
            raise RuntimeError("motion history or BLAS update failed")
        if f >= 8:
            times.append(row["total_ms"])
        if f in (0, 60, 120):
            Image.fromarray(frame).save(output / f"{name}-motion-{f}.png")
    state.update(yaw=state["yaw"] + 1)
    if not capture(process, state)[0]["reset"]:
        raise RuntimeError("hard cut failed to reset history")
    print(json.dumps(dict(scene=name, mode="motion", frames=len(times),
                          gpu_p50_ms=round(statistics.median(times), 4),
                          gpu_p95_ms=quantile(times, .95), gpu_p99_ms=quantile(times, .99))), flush=True)


def moving_reference(process, name, output, samples):
    """Compare nine frames along one continuous path to independent, held-camera PT."""
    state = initial(name, "1920x1080")
    state.update(actor=False, exposure=0, use_restir=True)
    origin = state["eye"]
    yaw = state["yaw"]
    positions = []
    timings = []
    for f in range(121):
        u = f / 120
        state.update(eye=[origin[0] - .32 * u, origin[1] + .08 * u, origin[2] - .26 * u],
                     yaw=yaw + .23 * u)
        row, frame = capture(process, state, f == 0)
        if bool(row["reset"]) != (f == 0):
            raise RuntimeError("unexpected motion history reset")
        if f >= 8:
            timings.append(row["total_ms"])
        if f % 15 == 0:
            Image.fromarray(frame).save(output / f"{name}-view-{f}.png")
            positions.append((f, state.copy()))
    print(json.dumps(dict(scene=name, mode="camera", frames=len(timings),
                          gpu_p50_ms=quantile(timings, .5), gpu_p95_ms=quantile(timings, .95),
                          gpu_p99_ms=quantile(timings, .99))), flush=True)

    for f, pose in positions:
        pose["mode_left"] = "pathtrace"
        n = 0
        elapsed = 0
        while n < samples:
            row, ref = capture(process, pose, n == 0)
            if row["pt_spp"] <= n:
                raise RuntimeError("stalled PT history")
            n = row["pt_spp"]
            elapsed += row["pt_ms"]
        Image.fromarray(ref).save(output / f"{name}-pt-{f}.png")
        with Image.open(output / f"{name}-view-{f}.png") as view:
            print(json.dumps(dict(scene=name, mode="camera_vs_pt", frame=f, pt_spp=n,
                                  pt_gpu_ms=round(elapsed, 4), **metrics(np.asarray(view), ref))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("cpp/out/build"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cpp/out/roam-cache"))
    parser.add_argument("--out", type=Path, default=Path("cpp/out/roam/quality"))
    parser.add_argument("--references", type=Path, default=Path("cpp/out/roam/reference"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--samples", type=int, default=512, help="minimum PT samples, rounded up to complete batches")
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--flythrough", action="store_true", help="compare moving frames to held-camera PT")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Use positive PT sample counts.")
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [str(args.build_dir / "vk_hybrid_roam"), "--device", str(args.device),
           "--cache-dir", str(args.cache_dir)]
    if args.flythrough:
        cmd += ["--pt-batch", "8", "--pt-stream", "65537"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        for name in [args.scene] if args.scene else SCENES:
            if args.flythrough:
                moving_reference(process, name, args.out, args.samples)
            else:
                audit(process, name, args.out, args.samples, args.references)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("nonzero renderer exit")


if __name__ == "__main__":
    main()
