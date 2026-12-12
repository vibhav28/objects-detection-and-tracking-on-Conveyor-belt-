"""Screenshot the running dashboard with headless Chrome (for the demo video).

    .venv/bin/python tools/snap_dashboard.py --url http://localhost:8501 --out runs/demo/dash_live.png --wait 8

Starts Chrome headless with its own empty profile (in a temp folder), opens the page, waits for Streamlit
to draw, and saves a PNG through the Chrome DevTools Protocol. Uses the `websockets` package, which
Streamlit already installs. --at waits until a unix time before capturing, to catch a moment.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import asyncio

import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


async def capture(ws_url: str, url: str, wait: float, out: Path, width: int, height: int, at: float | None):
    ws = await websockets.connect(ws_url, max_size=64 * 1024 * 1024)
    n = 0
    async def call(method, **params):
        nonlocal n
        n += 1; my = n
        await ws.send(json.dumps({"id": my, "method": method, "params": params}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("id") == my:
                return msg.get("result", {})
    await call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
    await call("Page.navigate", url=url)
    end = max(time.time() + wait, at or 0)
    while time.time() < end:
        await call("Runtime.evaluate", expression="1")         # keep the socket serviced while the page draws
        await asyncio.sleep(0.25)
    shot = await call("Page.captureScreenshot", format="png")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(shot["data"]))
    await ws.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8501"); ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=float, default=8.0); ap.add_argument("--at", type=float)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--port", type=int, default=9333)
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as prof:
        chrome = subprocess.Popen([CHROME, "--headless=new", "--hide-scrollbars", f"--user-data-dir={prof}",
                                   f"--remote-debugging-port={a.port}", "--no-first-run", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json"))
                    page = next(t for t in tabs if t.get("type") == "page")
                    break
                except Exception:
                    time.sleep(0.2)
            else:
                raise RuntimeError("Chrome didn't start")
            asyncio.run(capture(page["webSocketDebuggerUrl"], a.url, a.wait, Path(a.out), a.width, a.height, a.at))
        finally:
            chrome.terminate(); chrome.wait(10)
    print(a.out)


if __name__ == "__main__":
    main()
