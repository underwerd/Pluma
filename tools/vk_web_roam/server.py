#!/usr/bin/env python3
"""Single-controller, localhost-first WebSocket viewer for vk_hybrid_roam."""

import argparse
import asyncio
import base64
from collections import deque
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import struct
import sys
import time
from urllib.parse import urlsplit

from PIL import Image

from controls import MODES, SCENES, SIZES, initial, request, update

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "cpp" / "out"
PAGES = {"index.html": "text/html; charset=utf-8", "studio.js": "text/javascript; charset=utf-8",
         "studio.css": "text/css; charset=utf-8"}
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_INPUT = 16384
# The browser can have two newer frames in flight while displaying a third.
# Keep RGB bytes only, no extra image copies or GPU work for normal streaming.
SNAPSHOT_FRAMES = 3


def child_env(args):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.device)
    env.setdefault("OMP_NUM_THREADS", str(min(12, os.cpu_count() or 1)))
    if args.validation:
        sdk = env.get("VULKAN_SDK")
        if sdk:
            directory = Path(sdk) / "share/vulkan/explicit_layer.d"
            if (directory / "VkLayer_khronos_validation.json").is_file():
                env["VK_LAYER_PATH"] = str(directory)
        env.setdefault("VK_LAYER_REPORT_FLAGS", "info,warn,error")
    return env


async def stop_child(child):
    if child is None or child.returncode is not None:
        return
    if child.stdin:
        child.stdin.close()
    else:
        with contextlib.suppress(ProcessLookupError):
            child.terminate()
    for action in (child.terminate, child.kill):
        try:
            await asyncio.wait_for(child.wait(), 8)
            return
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                action()
    await child.wait()


async def prepare(args, scene):
    """The checked snapshot writer uses an atomic rename on success."""
    path = args.cache_dir / f"{scene}.snapshot"
    if path.is_file():
        return
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {scene}. Cold scene assembly can take several minutes.", flush=True)
    cmd = [str(args.build_dir / "vk_snapshot_replay"), "--device", str(args.device),
           "--dump", str(path), "--fp16", "--n", "8", "--K", "4", "--g", "1", "--reps", "1"]
    if args.validation:
        cmd.append("--sync-validation")
    cmd.extend([scene, "320", "180"])
    child = await asyncio.create_subprocess_exec(*cmd, env=child_env(args), stdout=sys.stderr)
    try:
        if await child.wait() or not path.is_file():
            raise RuntimeError(f"Could not prepare {scene}. See the server log.")
    finally:
        await stop_child(child)


def jpeg(width, height, data, quality):
    image = Image.frombytes("RGB", (width, height), data)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality, subsampling=2)
    return output.getvalue()


def encode_snapshot(width, height, data):
    output = io.BytesIO()
    Image.frombytes("RGB", (width, height), data).save(output, format="PNG", compress_level=2)
    return output.getvalue()


async def send_snapshot(writer, recent, seq):
    for row, rgb in reversed(recent):
        if row["seq"] != seq:
            continue
        payload = await asyncio.get_running_loop().run_in_executor(
            None, encode_snapshot, row["width"], row["height"], rgb)
        writer.write(message(type="snapshot", seq=seq, scene=row["scene"], frame=row["frame"],
                             width=row["width"], height=row["height"], pt_spp=row["pt_spp"],
                             png_bytes=len(payload)))
        writer.write(frame(2, payload))
        break
    else:
        writer.write(message(type="expired", seq=seq))
    await writer.drain()


class Renderer:
    """One outstanding GPU request per child. No frame backlog in the renderer."""

    def __init__(self, args):
        self.args = args
        self.child = None
        self.fd = None

    async def start(self):
        a = self.args
        cmd = [str(a.build_dir / "vk_hybrid_roam"), "--device", str(a.device), "--cache-dir", str(a.cache_dir)]
        if a.validation:
            cmd.append("--validation")
        if hasattr(os, "memfd_create") and not a.pipe:
            self.fd = os.memfd_create("roam-rgb")
            os.ftruncate(self.fd, 1920 * 1080 * 3)
            cmd.extend(["--rgb-fd", str(self.fd)])
        self.child = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env=child_env(a), pass_fds=() if self.fd is None else (self.fd,),
        )

    async def close(self):
        try:
            await stop_child(self.child)
        finally:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None

    async def render(self, state, reset):
        width, height, cmd = request(state, reset)
        if self.child is None:
            await self.start()
        started = time.perf_counter()
        self.child.stdin.write(cmd)
        await self.child.stdin.drain()
        line = await self.child.stdout.readline()
        if not line:
            raise RuntimeError("The renderer exited. See the server log.")
        row = json.loads(line)
        count = 3 * width * height
        if self.fd is not None:
            data = os.pread(self.fd, count, 0)
            if len(data) != count:
                raise RuntimeError("Incomplete frame in shared memory.")
        else:
            data = await self.child.stdout.readexactly(count)
        row.update(width=width, height=height, engine_ms=(time.perf_counter() - started) * 1000)
        return row, data


def frame(opcode, payload):
    n = len(payload)
    size = bytes([n]) if n < 126 else struct.pack("!BH", 126, n) if n <= 65535 else struct.pack("!BQ", 127, n)
    return bytes([0x80 | opcode]) + size + payload


def message(**fields):
    return frame(1, json.dumps(fields, separators=(",", ":"), allow_nan=False).encode())


class ProtocolError(Exception):
    pass


async def receive(reader, writer):
    """Read a masked UTF-8 message. Control frames may interrupt fragments."""
    data = bytearray()
    first = True
    while True:
        a, b = await reader.readexactly(2)
        op = a & 15
        fin = a & 128
        n = b & 127
        if a & 112 or not b & 128 or (op >= 8 and (not fin or n > 125)):
            raise ProtocolError
        if n == 126:
            n, = struct.unpack("!H", await reader.readexactly(2))
            if n < 126:
                raise ProtocolError
        if n == 127 or n + len(data) > MAX_INPUT:
            raise ProtocolError
        mask = await reader.readexactly(4)
        payload = bytes(x ^ mask[i % 4] for i, x in enumerate(await reader.readexactly(n)))
        if op == 8:
            if n == 1:
                raise ProtocolError
            writer.write(frame(8, payload))
            await writer.drain()
            return None
        if op == 9:
            writer.write(frame(10, payload))
            await writer.drain()
            continue
        if op == 10:
            continue
        if op != int(first):
            raise ProtocolError
        data += payload
        if fin:
            return data.decode("utf8")
        first = False


async def reply(writer, status, body=b"", content_type="text/plain"):
    header = (f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}\r\n"
              "Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
              "Content-Security-Policy: default-src 'self'; img-src 'self' blob: data:; "
              "connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'none'\r\n\r\n")
    writer.write(header.encode() + body)
    await writer.drain()


def handshake(headers):
    origin = headers.get("origin")
    if origin:
        src = urlsplit(origin)
        if src.scheme not in ("http", "https") or src.netloc.lower() != headers["host"].lower():
            raise ValueError
    if (headers.get("upgrade", "").lower() != "websocket" or
            "upgrade" not in [s.strip().lower() for s in headers.get("connection", "").split(",")] or
            headers.get("sec-websocket-version") != "13"):
        raise ValueError
    key = headers["sec-websocket-key"]
    if len(base64.b64decode(key, validate=True)) != 16:
        raise ValueError
    accept = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
    return ("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode()


class Server:
    def __init__(self, args):
        self.args = args
        self.busy = False
        self.tasks = set()

    async def control(self, reader, writer):
        a = self.args
        state = initial(a.scene, a.resolution)
        renderer = Renderer(a)
        recent = deque(maxlen=SNAPSHOT_FRAMES)
        writer.write(message(type="hello", scenes=SCENES, modes=MODES, sizes=SIZES,
                             snapshot_frames=SNAPSHOT_FRAMES,
                             defaults={s: initial(s, a.resolution) for s in SCENES},
                             state=state, device=a.device, quality=a.quality))
        await writer.drain()
        last_reply = None
        rate = 0
        try:
            while True:
                text = await asyncio.wait_for(receive(reader, writer), a.idle)
                if text is None:
                    break
                try:
                    msg = json.loads(text)
                    if not isinstance(msg, dict) or msg.get("type") not in ("frame", "snapshot"):
                        raise ValueError("Send a frame or snapshot request.")
                    seq = msg.get("seq", 0)
                    if type(seq) is not int or not 0 <= seq < 2**53:
                        raise ValueError("Invalid sequence number.")
                    if msg["type"] == "snapshot":
                        await send_snapshot(writer, recent, seq)
                        continue
                    visible = msg.get("visible")
                    if visible is not None and (type(visible) is not int or not 0 <= visible < 2**53):
                        raise ValueError("Invalid displayed sequence number.")
                    candidate, reset = update(state, msg.get("state", {}))
                except (ValueError, RecursionError):
                    writer.write(message(type="error", detail="Invalid controls. Previous state retained."))
                    await writer.drain()
                    continue

                scene = candidate["scene"]
                if not (a.cache_dir / f"{scene}.snapshot").is_file():
                    writer.write(message(type="status", stage="prepare", scene=scene))
                    await writer.drain()
                    await prepare(a, scene)
                if renderer.child is None or scene != state["scene"] or candidate["resolution"] != state["resolution"]:
                    writer.write(message(type="status", stage="load", scene=scene))
                    await writer.drain()
                    last_reply = None

                state = candidate
                row, data = await renderer.render(state, reset)
                started = time.perf_counter()
                jpg = await asyncio.get_running_loop().run_in_executor(
                    None, jpeg, row["width"], row["height"], data, a.quality)
                now = time.perf_counter()
                if last_reply is not None:
                    current = 1 / max(1e-6, now - last_reply)
                    rate = current if not rate else .85 * rate + .15 * current
                else:
                    rate = 0
                last_reply = now
                row.update(type="frame", seq=seq, scene=scene, fps=round(rate, 2),
                           jpeg_ms=round((now - started) * 1000, 3), jpeg_bytes=len(jpg))
                # Pausing can discard both in-flight frames. The first edit
                # after that must not evict the still-visible PNG source.
                if len(recent) == SNAPSHOT_FRAMES and recent[0][0]["seq"] == visible:
                    del recent[1]
                recent.append((row, data))
                writer.write(message(**row))
                writer.write(frame(2, jpg))
                await writer.drain()
        except (ProtocolError, UnicodeError, asyncio.TimeoutError) as error:
            writer.write(frame(8, struct.pack("!H", 1001 if isinstance(error, asyncio.TimeoutError) else 1002)))
            await writer.drain()
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Viewer session ended: {error}", file=sys.stderr)
            if not writer.is_closing():
                writer.write(message(type="error", detail="Renderer unavailable. See the server log."))
                writer.write(frame(8, struct.pack("!H", 1011)))
                await writer.drain()
        finally:
            # A service stop can race with the WebSocket close handshake.
            # Reap the child even if the connection task is cancelled here.
            cleanup = asyncio.create_task(renderer.close())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise

    async def route(self, reader, writer):
        try:
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = header.decode("iso-8859-1").strip().split("\r\n")
            method, path, version = lines[0].split()
            headers = {}
            for raw in lines[1:]:
                key, value = raw.split(":", 1)
                headers[key.strip().lower()] = value.strip()
            if method != "GET" or version != "HTTP/1.1" or not headers.get("host"):
                raise ValueError
            path = path.partition("?")[0]
            if path == "/ws":
                response = handshake(headers)
            elif path == "/" or path in ("/" + key for key in PAGES):
                key = path[1:] or "index.html"
                return await reply(writer, "200 OK", (HERE / "static" / key).read_bytes(), PAGES[key])
            else:
                return await reply(writer, "404 Not Found")
        except (asyncio.TimeoutError, asyncio.LimitOverrunError, KeyError, ValueError, UnicodeError):
            return await reply(writer, "400 Bad Request")

        if self.busy:
            return await reply(writer, "409 Conflict", b"Another browser controls this GPU.")
        self.busy = True
        try:
            writer.write(response)
            await self.control(reader, writer)
        finally:
            self.busy = False

    async def connection(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        try:
            await self.route(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.tasks.discard(task)
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()


async def run(args):
    if args.prepare:
        for scene in (SCENES if args.prepare == "all" else (args.prepare,)):
            await prepare(args, scene)
        return
    app = Server(args)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    server = await asyncio.start_server(app.connection, args.host, args.port, limit=MAX_INPUT)
    async with server:
        print(f"PLUMA · http://{args.host}:{server.sockets[0].getsockname()[1]}/ · device {args.device}", flush=True)
        await stop.wait()
    tasks = list(app.tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--scene", choices=SCENES, default="workshop")
    parser.add_argument("--resolution", choices=SIZES, default="1280x720")
    parser.add_argument("--quality", type=int, default=84, help="JPEG quality, 70–92")
    parser.add_argument("--build-dir", type=Path, default=OUT / "build")
    parser.add_argument("--cache-dir", type=Path, default=OUT / "roam-cache")
    parser.add_argument("--validation", action="store_true", help="require Khronos + Sync Validation")
    parser.add_argument("--prepare", choices=["all", *SCENES], help="build missing snapshots, then exit")
    parser.add_argument("--idle", type=int, default=120, help="idle connection timeout in seconds")
    parser.add_argument("--pipe", action="store_true", help="transport RGB via stdout instead of shared memory")
    args = parser.parse_args()
    if not (70 <= args.quality <= 92 and 0 <= args.port <= 65535 and args.device >= 0 and args.idle > 0):
        parser.error("Invalid quality, port, device index or timeout.")
    if not all((args.build_dir / name).is_file() for name in ("vk_hybrid_roam", "vk_snapshot_replay")):
        parser.error("First build the CMake target vk_hybrid_roam.")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse()))
