#!/usr/bin/env python3
"""Audit actor material and world-normal inspection using raw pre-JPEG frames."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageFilter

from controls import initial
from quality import capture

# Expected sRGB-like gamma-2.2 codes for the eight authored linear base colours.
PALETTE = [(234, 234, 234), (133, 145, 160), (241, 184, 104), (62, 81, 99),
           (81, 217, 236), (53, 141, 172), (253, 191, 81), (58, 64, 70)]
STEPS = [
    dict(mode_left="hybrid"),
    dict(mode_left="debug_albedo", actor=False),
    dict(mode_left="debug_normal", actor=False),
    dict(mode_left="debug_albedo", actor=True),
    dict(mode_left="debug_normal"),
    dict(mode_left="debug_albedo", actor_phase=1.3, actor_yaw=-1.2, actor_x=-.27),
    dict(mode_left="debug_normal"),
    dict(mode_left="debug_normal", mode_right="debug_albedo", split=True, split_x=.5),
    dict(mode_left="hybrid", mode_right="pathtrace"),
    dict(mode_left="u8_raw", split=False),
    dict(mode_left="restir"),
    dict(mode_left="pathtrace"),
    dict(mode_left="hybrid"),
]


def actor_mask(frame):
    mask = np.zeros(frame.shape[:2], dtype=bool)
    for color in PALETTE:
        selected = np.all(frame == color, axis=2)
        if not selected.any():
            raise RuntimeError(f"Missing actor material {color}")
        mask |= selected
    return mask


def check_normals(camera, normal, mask):
    # Adjacent views have different Halton jitter. Discard the two-pixel
    # silhouette band before comparing with analytic, unjittered camera rays.
    interior = np.asarray(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 0
    y, x = np.where(interior)
    if len(x) < 2500:
        raise RuntimeError("Too few interior actor pixels")
    n = normal[interior].astype(float) * 2 / 255 - 1
    h, w = mask.shape
    p, a = camera["pitch"], camera["yaw"]
    forward = np.array([math.sin(a) * math.cos(p), math.sin(p), -math.cos(a) * math.cos(p)])
    right = np.array([math.cos(a), 0, math.sin(a)])
    up = np.cross(right, forward)
    step = 2 * math.tan(math.radians(camera["fov"]) / 2) / w
    rays = forward + (x[:, None] + .5 - w / 2) * right * step - (y[:, None] + .5 - h / 2) * up * step
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    facing = np.sum(-rays * n, axis=1)
    error = float(np.max(np.abs(np.linalg.norm(n, axis=1) - 1)))
    # A reversed camera ray passes the unit test but has a median cosine near 1.
    if error > math.sqrt(3) / 255 or facing.min() < -.01 or np.median(facing) > .95:
        raise RuntimeError("Invalid, back-facing or placeholder actor normals")
    return dict(actor_pixels=int(mask.sum()), interior_pixels=len(x), center_x=float(x.mean()),
                max_length_error=error, min_facing=float(facing.min()), median_facing=float(np.median(facing)))


def render(args, build, label):
    cmd = [str(build / "vk_hybrid_roam"), "--device", str(args.device), "--cache-dir", str(args.cache_dir)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.device), NODEVICE_SELECT="1")
    if args.validation:
        cmd.append("--validation")
        env.update(VK_LOADER_DEBUG="layer", VK_LAYER_REPORT_FLAGS="info,warn,error")
    state = initial("workshop", "640x360")
    result = []
    log = args.out / f"{label}.log"
    with log.open("w") as stream, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                    stderr=stream, env=env) as process:
        for i, patch in enumerate(STEPS):
            state.update(patch)
            _, frame = capture(process, state, reset=i == 0)
            result.append(frame)
            Image.fromarray(frame).save(args.out / f"{label}-{i}.png")
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Renderer failed, see {log}")
    if args.validation:
        text = log.read_text()
        if not all(s in text for s in ("Khronos Validation Layer Active", "Current Enables: VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT",
                                       "Unloading layer library libVkLayer_khronos_validation")) or any(
                s in text for s in ("Validation Error", "VUID-", "SYNC-HAZARD", "not been destroyed")):
            raise RuntimeError(f"Validation failed, see {log}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("cpp/out/build"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cpp/out/roam-cache"))
    parser.add_argument("--baseline-build", type=Path, help="optional pre-fix build for exact regression checks")
    parser.add_argument("--out", type=Path, default=Path("cpp/out/roam/actor-debug"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = render(args, args.build_dir, "current")
    camera = initial("workshop", "640x360")
    masks = {i: actor_mask(frames[i]) for i in (3, 5)}
    stats = [check_normals(camera, frames[i + 1], mask) for i, mask in masks.items()]
    if stats[0]["center_x"] - stats[1]["center_x"] < 100:
        raise RuntimeError("Actor did not move")
    if args.baseline_build:
        baseline = render(args, args.baseline_build, "baseline")
        for i, (old, new) in enumerate(zip(baseline, frames)):
            changed = np.any(old != new, axis=2)
            if i in masks:
                valid = np.array_equal(changed, masks[i]) and np.all(old[changed] == 255)
            elif i in (4, 6, 7):
                valid = changed.sum() > 2500
            else:
                valid = not changed.any()
            if not valid:
                raise RuntimeError(f"Unexpected change on frame {i}")
    print(json.dumps(dict(poses=stats, materials=len(PALETTE), compared=bool(args.baseline_build),
                          syncval=args.validation, invalid=0)))


if __name__ == "__main__":
    main()
