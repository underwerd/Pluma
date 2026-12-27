#!/usr/bin/env python3
"""CPU-only browser replay with explicit request and binary-delivery delays."""

import argparse
import asyncio
import contextlib
import errno
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import server


class Frames:
    """Synthetic RGB8 marker per request. No Vulkan process is created."""

    def __init__(self, args):
        self.child = None
        self.index = 0
        self.wait = args.request_ms / 1000

    async def render(self, state, reset):
        await asyncio.sleep(self.wait)
        self.child = True
        self.index += 1
        row = dict(width=640, height=360, frame=self.index, reset=reset, invalid_pixels=0, invalid_paths=0,
                   total_ms=0, u8_solve_ms=0, gbuffer_flight_ms=0, restir_ms=0, actor_ms=0, denoiser_ms=0,
                   pt_ms=0, pt_spp=0, present_ms=0)
        return row, bytes([self.index % 256, 41, 107]) * (640 * 360)

    async def close(self):
        self.child = None


class Delivery:
    """Serialize packets while the server can already read the next pose."""

    def __init__(self, writer, body_ms):
        self.writer = writer
        self.wait = body_ms / 1000
        self.queue = asyncio.Queue(maxsize=12)

    def write(self, packet):
        self.queue.put_nowait(packet)

    async def drain(self):
        await asyncio.sleep(0)

    def is_closing(self):
        return self.writer.is_closing()

    async def flush(self):
        while True:
            packet = await self.queue.get()
            if packet[0] == 0x82:
                await asyncio.sleep(self.wait)
            self.writer.write(packet)
            await self.writer.drain()


class Replay(server.Server):
    async def control(self, reader, writer):
        delivery = Delivery(writer, self.args.body_ms)
        task = asyncio.create_task(delivery.flush())
        try:
            await super().control(reader, delivery)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def run_page(args, static, tmp):
    page = tmp / "static"
    page.mkdir()
    for name in server.PAGES:
        shutil.copyfile(static / name, page / name)
    with (page / "studio.js").open("a") as output:
        output.write("\n" + Path(__file__).with_suffix(".js").read_text())
    # Satisfy the cache lookup using a private empty fixture, never a real snapshot.
    (tmp / "workshop.snapshot").touch()
    config = SimpleNamespace(device=0, quality=84, resolution="640x360", scene="workshop",
                             idle=20, cache_dir=tmp, body_ms=args.body_ms, request_ms=args.request_ms)
    app = Replay(config)
    report = asyncio.get_running_loop().create_future()
    read = server.receive

    async def intercept(reader, writer):
        raw = await read(reader, writer)
        if raw:
            request = json.loads(raw)
            if request.get("type") == "report":
                report.set_result(request)
                return None
        return raw

    with patch.multiple(server, HERE=tmp, Renderer=Frames, receive=intercept), patch.object(
            server, "prepare", side_effect=AssertionError("Unexpected GPU preparation")):
        listener = await asyncio.start_server(app.connection, "127.0.0.1", 0)
        async with listener:
            port = listener.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/" + ("?sessions" if args.sessions else "")
            browser = await asyncio.create_subprocess_exec(
                args.browser, "--headless", "--disable-gpu", "--disable-extensions", "--no-first-run",
                "--disable-background-networking", "--no-default-browser-check",
                "--user-data-dir=" + str(tmp / "profile"), url,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            exited = asyncio.create_task(browser.wait())
            try:
                await asyncio.wait((report, exited), timeout=35, return_when=asyncio.FIRST_COMPLETED)
                if not report.done():
                    if exited.done():
                        raise RuntimeError(f"Browser exited with status {exited.result()} before reporting")
                    raise RuntimeError("Timed out waiting for the browser replay")
                result = report.result()
            finally:
                with contextlib.suppress(ProcessLookupError):
                    browser.terminate()
                try:
                    await asyncio.wait_for(asyncio.shield(exited), timeout=5)
                except asyncio.TimeoutError:
                    browser.kill()
                    await exited
                tasks = list(app.tasks)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


@contextlib.asynccontextmanager
async def replay_directory(work):
    tmp = Path(tempfile.mkdtemp(prefix="pluma-replay-", dir=work))
    try:
        yield tmp
    finally:
        # Chrome helpers can finish writing profile state after the main
        # process exits. Retry disappearing files or newly created entries.
        for attempt in range(5):
            try:
                shutil.rmtree(tmp)
                break
            except OSError as error:
                if error.errno == errno.ENOENT and not tmp.exists():
                    break
                if error.errno not in (errno.ENOENT, errno.ENOTEMPTY) or attempt == 4:
                    raise
                await asyncio.sleep(.05 * 2**attempt)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default="google-chrome", help="local Chrome or Chromium executable")
    parser.add_argument("--request-ms", type=int, default=35)
    parser.add_argument("--body-ms", type=int, default=45)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-static", type=Path, help="optional earlier viewer static directory")
    mode.add_argument("--sessions", action="store_true", help="test focus, second controller and reconnects")
    args = parser.parse_args()
    if not shutil.which(args.browser):
        parser.error("Supply a local Chrome or Chromium executable with --browser.")
    if not (0 <= args.request_ms <= 100 and 0 <= args.body_ms <= 200):
        parser.error("Use a request delay of 0–100 ms and a body delay of 0–200 ms.")
    work = server.OUT / "roam"
    work.mkdir(parents=True, exist_ok=True)
    current = "sessions" if args.sessions else "current"
    for name, directory in (("previous", args.compare_static), (current, server.HERE / "static")):
        if directory is None:
            continue
        async with replay_directory(work) as tmp:
            result = await run_page(args, directory, tmp)
        print(json.dumps(dict(cpu_replay=name, request_ms=args.request_ms, body_ms=args.body_ms, **result)), flush=True)
        if name == "current":
            if result["late_after_pause"] or result["wrongDivider"] or result["wrongPosition"]:
                raise RuntimeError("Late frame or stale browser labels")
            if not result["sliderFlight"] or result["maxPending"] > 2:
                raise RuntimeError("Flight shortcut or pending-frame bound failed")


if __name__ == "__main__":
    asyncio.run(main())
