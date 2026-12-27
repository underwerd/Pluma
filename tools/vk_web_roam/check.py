#!/usr/bin/env python3
"""Exercise the real HTTP/WebSocket viewer. Run validation and timing separately."""

import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time

from PIL import Image, ImageChops, ImageStat

from controls import SCENES, initial

PASSES = ("u8_solve_ms", "gbuffer_flight_ms", "restir_ms", "actor_ms",
          "denoiser_ms", "pt_ms", "present_ms")
HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_http(port):
    for path, content in [("/", b"PLUMA"), ("/studio.js", b"WebSocket"), ("/studio.css", b"#stage")]:
        connection = http.client.HTTPConnection(HOST, port, timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            require(response.status == 200 and content in response.read(), f"Missing {path}")
        finally:
            connection.close()


class Viewer:
    """Small independent client for the viewer's masked frame request protocol."""

    def __init__(self, port):
        self.sock = socket.create_connection((HOST, port), timeout=600)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = self.sock.makefile("rb")
        key = base64.b64encode(os.urandom(16))
        self.sock.sendall((f"GET /ws HTTP/1.1\r\nHost: {HOST}:{port}\r\nOrigin: http://{HOST}:{port}\r\n"
                           "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                           f"Sec-WebSocket-Key: {key.decode()}\r\n\r\n").encode())
        header = self.reader.readline()
        require(b"101 Switching Protocols" in header, f"Handshake rejected: {header}")
        headers = {}
        while True:
            raw = self.reader.readline()
            if raw == b"\r\n":
                break
            name, value = raw.split(b":", 1)
            headers[name.lower()] = value.strip()
        digest = hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest()
        require(headers[b"sec-websocket-accept"] == base64.b64encode(digest), "Handshake mismatch")
        self.seq = 0
        self.hello = self.text()
        require(self.hello["type"] == "hello", "Missing capabilities")

    def send(self, code, payload):
        mask = os.urandom(4)
        n = len(payload)
        size = bytes([128 + n]) if n < 126 else struct.pack("!BH", 254, n)
        self.sock.sendall(bytes([128 + code]) + size + mask +
                          bytes(x ^ mask[i % 4] for i, x in enumerate(payload)))

    def read(self, code):
        a, n = self.reader.read(2)
        require(a == 128 + code and n < 128, f"Unexpected packet type {a}")
        if n == 126:
            n = struct.unpack("!H", self.reader.read(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self.reader.read(8))[0]
        require(n <= 16 * 1024 * 1024, "Oversized packet")
        return self.reader.read(n)

    def text(self):
        return json.loads(self.read(1))

    def frame(self, patch, decode=True, visible=None):
        self.seq += 1
        start = time.perf_counter()
        request = dict(type="frame", seq=self.seq, state=patch)
        if visible is not None:
            request["visible"] = visible
        self.send(1, json.dumps(request).encode())
        row = self.text()
        while row["type"] == "status":
            row = self.text()
        require(row["type"] == "frame" and row["seq"] == self.seq, str(row))
        data = self.read(2)
        row["wall_ms"] = (time.perf_counter() - start) * 1000
        require(row["jpeg_bytes"] == len(data) and data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"),
                "Incomplete JPEG frame")
        require(not row["invalid_pixels"] and not row["invalid_paths"], "Non-finite renderer output")
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in PASSES), "Invalid timestamps")
        require(abs(sum(row[k] for k in PASSES) - row["total_ms"]) < .001, "GPU times do not add up")
        image = None
        if decode:
            image = Image.open(io.BytesIO(data))
            require(image.format == "JPEG" and image.size == (row["width"], row["height"]), "Invalid JPEG size")
            require(max(ImageStat.Stat(image).mean) > 1, "Black frame")
        return row, image

    def snapshot(self, seq):
        self.send(1, json.dumps(dict(type="snapshot", seq=seq)).encode())
        meta = self.text()
        require(meta.get("seq") == seq, "Snapshot sequence changed")
        if meta["type"] == "expired":
            return None, None
        require(meta["type"] == "snapshot", "Missing snapshot header")
        raw = self.read(2)
        require(len(raw) == meta["png_bytes"], "Short PNG payload")
        image = Image.open(io.BytesIO(raw))
        require(image.format == "PNG" and image.mode == "RGB" and
                image.size == (meta["width"], meta["height"]), "Invalid snapshot format")
        image.load()
        return meta, image

    def close(self):
        try:
            self.send(8, struct.pack("!H", 1000))
            require(self.read(8) == struct.pack("!H", 1000), "Missing close response")
        finally:
            self.reader.close()
            self.sock.close()


def difference(a, b):
    return ImageStat.Stat(ImageChops.difference(a, b).convert("L")).mean[0]


def centroid(frame, background):
    changed = ImageChops.difference(frame, background).convert("L").point(lambda x: 255 if x >= 45 else 0)
    stripes = changed.resize((64, 1), Image.BOX)
    mass = sum(stripes.getdata())
    require(mass > 0, "No visible actor pixels")
    return sum((i + .5) * v for i, v in enumerate(stripes.getdata())) / (64 * mass)


def verify(viewer, out):
    viewer.send(9, b"probe")
    require(viewer.read(10) == b"probe", "Missing pong")
    viewer.send(1, b'{"type":"frame","state":{"k_rounds":8}}')
    require(viewer.text()["type"] == "error", "Invalid controls accepted")
    start = initial("workshop", "1280x720")
    row, a = viewer.frame(start)
    require(row["reset"] and row["actor_ms"] and row["restir_ms"], "Hybrid did not start")
    for _ in range(8):
        _, a = viewer.frame({})
    a.save(out / "workshop.png")
    row, moved = viewer.frame({"eye": [-.32, 1.30, 1.67]})
    camera_mae = difference(a, moved)
    require(not row["reset"] and camera_mae > 2, "Small camera move failed")
    row, _ = viewer.frame(dict(start, reset=True, actor=False))
    require(row["reset"], "Explicit cut not applied")
    for _ in range(7):
        _, clean = viewer.frame({})
    centres = []
    for x in (.8, -1.1):
        for phase in (.2, .4, .6, .8):
            row, actor = viewer.frame(dict(actor=True, actor_x=x, actor_phase=phase))
            require(row["blas_refit_ms"] > 0, "Actor not refitted")
        centres.append(centroid(actor, clean))
        actor.save(out / f"actor-{x}.png")
    require(centres[0] - centres[1] > .12, f"Actor not displaced: {centres}")
    for mode in ("debug_normal", "debug_albedo", "u8_raw", "restir"):
        row, image = viewer.frame(dict(mode_left=mode, actor=False))
        image.save(out / f"{mode}.png")
        if mode == "restir":
            require(row["restir_ms"] > 0 and row["actor_ms"] == 0, "Wrong DI path")

    row, _ = viewer.frame(dict(mode_left="hybrid", split=True, mode_right="pathtrace", split_x=.5))
    require(row["pt_spp"] == 1 and row["denoiser_ms"] > 0, "Split view did not run both paths")
    row, ab = viewer.frame({"split_x": .4})
    require(row["pt_spp"] == 2, "Moving the divider reset PT")
    ab.save(out / "comparison.png")
    row, _ = viewer.frame({"exposure": 0})
    require(row["pt_spp"] == 3, "Exposure reset PT")
    row, _ = viewer.frame({"roll": .02})
    require(row["pt_spp"] == 1 and row["pt_reset"] and not row["reset"], "PT camera reset failed")

    # The same independent PT stream runs on the right in split view. At an
    # aligned JPEG block boundary its crop must match the PT-only view.
    def lighting(split):
        crops = []
        for key, x, scale in [(0, 0, 1), (5, .8, 1), (5, -.8, 1), (5, -.8, .5), (0, 0, 1)]:
            row, _ = viewer.frame(dict(split=split, split_x=.5, mode_left="hybrid" if split else "pathtrace",
                                       key=key, light=[x, 1.65, -.1], light_scale=scale, reset=True))
            require(row["pt_spp"] == 1, "Lighting change did not reset PT")
            for _ in range(4):
                row, image = viewer.frame({})
            require(row["pt_spp"] == 5, "Stationary PT did not accumulate")
            crops.append(image.crop((656, 0, 1280, 720)))
        return crops
    reference, split = lighting(False), lighting(True)
    drift = [difference(x, y) for x, y in zip(reference, split)]
    effects = [difference(a, b) for a, b in zip(split, split[1:])]
    require(max(drift) < .1 and difference(split[0], split[-1]) < .1, f"Light overwrite: {drift}")
    require(min(effects) > 1, f"Light did not move or scale: {effects}")

    switches = {}
    for name in ("enclosure", "reading_room", "blog_spheres", "workshop"):
        row, image = viewer.frame(dict(initial(name, "960x540"), k_rounds=6))
        require(row["scene"] == name and row["reset"] and row["frame"] == viewer.seq, "Scene restart")
        switches[name] = round(row["wall_ms"], 1)
        image.save(out / f"switch-{name}.png")
    row, _ = viewer.frame(dict(resolution="1920x1080", k_rounds=1))
    require(row["width"] == 1920 and row["reset"], "Resize failed")
    print(json.dumps(dict(http=200, ws=101, camera_mae=camera_mae, actor_centres=centres,
                          light_response=effects, split_pt_difference=drift, switch_ms=switches,
                          frames=viewer.seq, invalid=0)), flush=True)


def snapshots(viewer, out):
    require(viewer.hello.get("snapshot_frames") == 3, "Unexpected snapshot window")
    require(viewer.snapshot(1) == (None, None), "Unrendered frame returned data")
    viewer.send(1, json.dumps(dict(type="frame", seq=1, visible=True)).encode())
    require(viewer.text()["type"] == "error", "Invalid visible sequence accepted")
    first, preview = viewer.frame(initial("workshop", "640x360"))
    skipped, _ = viewer.frame(dict(mode_left="debug_albedo", actor=False))
    viewer.frame(dict(mode_left="debug_normal"))
    meta, rgb = viewer.snapshot(first["seq"])
    require(meta["frame"] == first["frame"] and meta["scene"] == first["scene"], "Stale PNG")
    rgb.save(out / "snapshot-first.png")
    jpeg_mae = difference(rgb, preview)
    require(jpeg_mae > 0, "Snapshot appears to be a JPEG transcode")
    row, _ = viewer.frame(dict(mode_left="debug_albedo", actor=True), visible=first["seq"])
    _, held = viewer.snapshot(first["seq"])
    require(held is not None and held.tobytes() == rgb.tobytes(), "Paused frame was evicted or changed")
    require(viewer.snapshot(skipped["seq"]) == (None, None), "Skipped frame still occupies a slot")
    meta, actor = viewer.snapshot(row["seq"])
    actor.save(out / "snapshot-actor.png")
    require((81, 217, 236) in actor.getdata() and (241, 184, 104) in actor.getdata(),
            "PNG lost the exact cyan or gold actor material")
    pt, _ = viewer.frame(dict(mode_left="hybrid", split=True, split_x=.45))
    require(viewer.snapshot(first["seq"]) == (None, None), "Expired frame was substituted")
    meta, ab = viewer.snapshot(pt["seq"])
    require(meta["pt_spp"] == 1, "Snapshot did not preserve the PT sample counter")
    resumed, _ = viewer.frame({})
    require(resumed["pt_spp"] == 2 and resumed["frame"] == pt["frame"] + 1, "Snapshot advanced PT")
    _, repeated = viewer.snapshot(pt["seq"])
    require(ab.tobytes() == repeated.tobytes(), "Repeated snapshot changed")
    ab.save(out / "snapshot-split.png")
    print(json.dumps(dict(snapshots=5, jpeg_mae=jpeg_mae, pt_spp=resumed["pt_spp"], expired=3)), flush=True)


def percentiles(values):
    ordered = sorted(values)
    return [round(ordered[math.ceil(p * len(ordered)) - 1], 4) for p in (.50, .95, .99)]


def walk(base, index):
    t = index / 60
    return dict(eye=[base["eye"][0] - .16 * math.sin(t), *base["eye"][1:]],
                actor_x=base["actor_x"] + .27 * math.sin(1.3 * t),
                actor_phase=(t * 5) % (2 * math.pi))


def benchmark(viewer, args):
    for scene in [args.scene] if args.scene else SCENES:
        for size in ("1280x720", "1920x1080"):
            base = dict(initial(scene, size), actor=True, use_restir=True, k_rounds=2)
            first, _ = viewer.frame(base)
            for i in range(24):
                viewer.frame(walk(base, i), decode=False)
            rows = []
            start = time.perf_counter()
            for i in range(24, args.frames + 24):
                row, _ = viewer.frame(walk(base, i), decode=False)
                require(not row["reset"] and row["blas_refit_ms"] > 0, "Unexpected cut during benchmark")
                rows.append(row)
            elapsed = time.perf_counter() - start
            metrics = {key: percentiles([row[key] for row in rows])
                       for key in ("wall_ms", "total_ms", "engine_ms", "jpeg_ms", "jpeg_bytes", *PASSES)}
            print(json.dumps(dict(scene=scene, size=size, frames=args.frames,
                                  first_frame_ms=round(first["wall_ms"], 2),
                                  received_fps=round(args.frames / elapsed, 3),
                                  p50_p95_p99=metrics)), flush=True)


def vram(device):
    cmd = ["nvidia-smi", "-i", str(device), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd).strip())


def soak(viewer, args):
    # Repeated changes force resource reconstruction. Always sample memory at
    # the same resolution in the same room after a complete cycle of scenes.
    per_cycle = args.soak // 10
    memory = []
    for cycle in range(10):
        for scene in SCENES:
            base = dict(initial(scene, "1920x1080"), actor=True)
            first, _ = viewer.frame(base)
            require(first["reset"], "Missing scene cut")
            for i in range(1, per_cycle // len(SCENES)):
                patch = walk(base, i)
                patch.update(split=i % 50 >= 40, split_x=.5, k_rounds=(i // 20) % 6 + 1)
                row, _ = viewer.frame(patch, decode=False)
                require(row["frame"] == viewer.seq, "Renderer restarted during soak")
        memory.append(vram(args.device))
        print(json.dumps(dict(cycle=cycle + 1, frames=viewer.seq, device_MiB=memory)), flush=True)
    require(max(memory[1:]) - min(memory[1:]) < 128, "Device memory grew across cycles")


def run(args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.device), NODEVICE_SELECT="1")
    cmd = [sys.executable, str(HERE / "server.py"), "--device", str(args.device),
           "--host", HOST, "--port", str(args.port), "--quality", str(args.quality),
           "--cache-dir", str(args.cache_dir), "--build-dir", str(args.build_dir)]
    if args.validation:
        env.update(VK_LOADER_DEBUG="layer", VK_LAYER_REPORT_FLAGS="info,warn,error")
        cmd.append("--validation")
    if args.pipe:
        cmd.append("--pipe")
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "server.log"
    with log.open("w") as output:
        process = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            for _ in range(150):
                require(process.poll() is None, f"Viewer failed to start. See {log}.")
                if "PLUMA" in log.read_text():
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Viewer startup timeout")
            check_http(args.port)
            viewer = Viewer(args.port)
            try:
                if args.frames:
                    benchmark(viewer, args)
                elif args.soak:
                    soak(viewer, args)
                elif args.snapshots:
                    snapshots(viewer, args.out)
                else:
                    verify(viewer, args.out)
            finally:
                viewer.close()
        finally:
            process.terminate()
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    text = log.read_text()
    require(process.returncode == 0 and "Traceback" not in text, f"Server error. See {log}.")
    require(text.count("Roam GPU ") == 1, "Missing or unexpected additional renderer")
    if args.validation:
        require(re.search(r"Current Enables:.*SYNCHRONIZATION_VALIDATION_EXT", text), "Missing SyncVal")
        require("Khronos Validation Layer Active" in text, "Missing validation layer")
        require("Unloading layer library libVkLayer_khronos_validation" in text, "Incomplete teardown")
        require(not re.search(r"Validation Error|SYNC-HAZARD|VUID-|not been destroyed|leaked", text),
                f"Validation diagnostics. See {log}.")
    print(json.dumps(dict(exit=process.returncode, syncval=args.validation, frames=viewer.seq,
                          invalid=0, processes=1)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--quality", type=int, default=84)
    parser.add_argument("--scene", choices=SCENES, help="limit timing to one scene")
    parser.add_argument("--pipe", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("cpp/out/roam/check"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cpp/out/roam-cache"))
    parser.add_argument("--build-dir", type=Path, default=Path("cpp/out/build"))
    parser.add_argument("--validation", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--snapshots", action="store_true", help="six-frame pre-JPEG snapshot test")
    group.add_argument("--frames", type=int, default=0, help="benchmark frames per scene and resolution")
    group.add_argument("--soak", type=int, default=0, help="frames over 10 scene cycles, a multiple of 40")
    args = parser.parse_args()
    if args.validation and (args.frames or args.soak):
        parser.error("Run timing and soak tests without validation.")
    if args.frames < 0 or args.soak < 0 or args.soak % 40:
        parser.error("Use positive frame counts and a multiple of 40 for the soak test.")
    run(args)


if __name__ == "__main__":
    main()
