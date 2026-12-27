#!/usr/bin/env python3
"""Matched room-light, shadow stability and history checks at 640×360."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from controls import initial
from quality import capture, checked_renderer, metrics


BATCH = 8
REGIONS = {
    "frame": np.s_[:, :],
    "desk_shadow": np.s_[236:267, 247:319],
    "stool_shadow": np.s_[319:334, 164:203],
}


def workshop():
    return dict(initial("workshop", "640x360"), actor=False, exposure=0)


def static(process, out, label):
    frames = []
    for i in range(18):
        row, image = capture(process, workshop(), reset=i == 0)
        if not row["restir_ms"] or bool(row["reset"]) != (i == 0):
            raise RuntimeError("Unexpected direct-light path or filter reset")
        frames.append(image)
    Image.fromarray(frames[-1]).save(out / f"{label}.png")
    return frames


def measure(frames, reference):
    results = {}
    for name, roi in REGIONS.items():
        stats = [metrics(frame[roi], reference[roi]) for frame in frames[4:]]
        delta = [np.mean(np.abs(a[roi].astype(float) - b[roi])) for a, b in zip(frames[3:], frames[4:])]
        results[name] = dict(psnr_db=round(float(np.mean([s["psnr_db"] for s in stats])), 3),
                             temporal_mae=round(float(np.mean(delta)), 4))
    return results


def relight(process):
    state = dict(workshop(), split=True, split_x=.5, mode_right="pathtrace")

    def step(expected, reset, **changes):
        state.update(changes)
        row, img = capture(process, state)
        if (row["pt_spp"] != expected or bool(row["pt_reset"]) != (expected == BATCH) or
                bool(row["reset"]) != reset):
            raise RuntimeError(f"Unexpected history after {changes}: {row}")
        return img

    original = step(BATCH, False)
    step(2 * BATCH, False, exposure=1)
    step(BATCH, False, yaw=state["yaw"] + .02)
    first = step(BATCH, True, exposure=0, key=4, light=[-.8, 1.65, -.1])
    second = step(BATCH, True, light=[.8, 1.65, -.1])
    response = [metrics(first[:, sl], second[:, sl])["mae_8bit"] for sl in (slice(0, 320), slice(320, 640))]
    if min(response) < 1:
        raise RuntimeError("Moving the mobile lamp had no visible effect")

    half = step(BATCH, True, light_scale=.5)
    # A gain edit must reset the same PT random stream. Invert tone mapping
    # algebraically so saturated values never divide by zero.
    y = (second[:, 320:].astype(float) / 255) ** 2.2
    predicted = 255 * (.5 * y / (1 - .5 * y)) ** (1 / 2.2)
    gain_error = float(np.max(np.abs(half[:, 320:] - predicted)))
    dark = step(BATCH, True, light_scale=0)
    restored = step(BATCH, True, yaw=workshop()["yaw"], light_scale=1, key=0)
    if gain_error > 1.51 or dark.any() or not np.array_equal(original[:, 320:], restored[:, 320:]):
        raise RuntimeError(f"Relighting mismatch: gain error {gain_error}, black max {dark.max()}")
    return dict(lamp_mae=response, gain_max_error=round(gain_error, 4),
                blackout_max=[int(dark[:, :320].max()), int(dark[:, 320:].max())])


def other_scenes(process, name, out):
    state = dict(initial(name, "640x360"), mode_left="restir", mode_right="pathtrace",
                 split=True, split_x=.5, actor=False, exposure=0)
    frames = []
    for x, key, gain in ((0, 0, 1), (-.8, 4, 1), (.8, 4, 1), (.8, 4, 0), (.8, 0, 1)):
        state.update(light=[x, 1.55, .2], key=key, light_scale=gain)
        row, image = capture(process, state)
        if not (row["pt_reset"] and row["pt_spp"] == 1 and row["restir_ms"] > 0):
            raise RuntimeError(f"{name} did not reset PT or run ReSTIR")
        frames.append(image)
    response = [metrics(frames[1][:, sl], frames[2][:, sl])["mae_8bit"]
                for sl in (slice(None, 320), slice(320, None))]
    if min(response) < 1 or frames[3].any() or not np.array_equal(frames[0][:, 320:], frames[-1][:, 320:]):
        raise RuntimeError(f"{name} failed the lamp, blackout or restoration check")
    Image.fromarray(frames[2]).save(out / f"{name}-lit.png")
    return dict(lamp_mae=response, blackout_max=int(frames[3].max()), restored=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("cpp/out/build"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cpp/out/roam-cache"))
    parser.add_argument("--out", type=Path, default=Path("cpp/out/roam/light-check"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--other-scenes", action="store_true", help="check the three other rooms only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.other_scenes:
        with checked_renderer(args, args.build_dir, "rooms") as process:
            results = {name: other_scenes(process, name, args.out)
                       for name in ("enclosure", "blog_spheres", "reading_room")}
        print(json.dumps(results))
        return
    with checked_renderer(args, args.build_dir, "sampled", "--sample-all-lamps") as process:
        sampled = static(process, args.out, "sampled")
    flags = ["--pt-batch", str(BATCH), "--pt-stream", "65537"]
    with checked_renderer(args, args.build_dir, "exact", *flags) as process:
        exact = static(process, args.out, "exact")
        checks = relight(process)
        pose = dict(workshop(), mode_left="pathtrace")
        for f in range(256 // BATCH):
            row, reference = capture(process, pose, reset=f == 0)
            if row["pt_spp"] != (f + 1) * BATCH:
                raise RuntimeError("Unexpected accumulation loss")
    Image.fromarray(reference).save(args.out / "reference.png")
    before, after = measure(sampled, reference), measure(exact, reference)
    print(json.dumps(dict(sampled=before, exact=after, relight=checks, syncval=args.validation)), flush=True)
    if after["frame"]["psnr_db"] < before["frame"]["psnr_db"]:
        raise RuntimeError("Overall image quality regressed")
    for name in ("desk_shadow", "stool_shadow"):
        if after[name]["temporal_mae"] >= before[name]["temporal_mae"]:
            raise RuntimeError(f"Shadow stability regressed: {name}")


if __name__ == "__main__":
    main()
