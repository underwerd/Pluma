#!/usr/bin/env python3
"""Match Hybrid frames after a light cut against a continuously lit control."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from controls import initial
from quality import capture, checked_renderer


ROUNDS = (2, 1, 6)


def run(args, build, label, blackout):
    state = dict(initial("workshop", "1280x720"), actor=False, key=2, split=True, split_x=.53)
    frames = []
    with checked_renderer(args, build, label) as process:
        for iterations in ROUNDS:
            state["k_rounds"] = iterations
            for gain in (1, 0 if blackout else 1, 1):
                state["light_scale"] = gain
                # Identical frame indices keep the Halton jitter and DI seeds
                # identical. Reset filters even for the continuously lit path.
                row, image = capture(process, state, reset=True)
                if not row["reset"] or not row["pt_reset"] or row["pt_spp"] != 1:
                    raise RuntimeError("Unexpected filter or PT history")
                if (gain == 0) != (not image.any()):
                    raise RuntimeError("Wrong light state")
            frames.append(image)
            if iterations == 2:
                Image.fromarray(image).save(args.out / f"{label}.png")
    return frames


def compare(control, restored):
    column = round(control[0].shape[1] * .53)
    result = {}
    for iterations, lit, after in zip(ROUNDS, control, restored):
        delta = np.abs(lit.astype(np.int16) - after)
        result[iterations] = dict(hybrid_mae=float(delta[:, :column].mean()),
                                  hybrid_max=int(delta[:, :column].max()), pt_max=int(delta[:, column:].max()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("cpp/out/build"))
    parser.add_argument("--baseline-build", type=Path, help="optional build before unit response caching")
    parser.add_argument("--cache-dir", type=Path, default=Path("cpp/out/roam-cache"))
    parser.add_argument("--out", type=Path, default=Path("cpp/out/roam/blackout"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for label, build in (("previous", args.baseline_build), ("current", args.build_dir)):
        if not build:
            continue
        control = run(args, build, label + "-control", False)
        after = run(args, build, label + "-restored", True)
        errors = compare(control, after)
        print(json.dumps(dict(build=label, errors=errors)), flush=True)
        if label == "current" and any(e["hybrid_mae"] > .05 or e["pt_max"] for e in errors.values()):
            raise RuntimeError("First relit frame differs from its continuously lit control")


if __name__ == "__main__":
    main()
