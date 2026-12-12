"""A stand-in IP camera for testing the live path without hardware.

    .venv/bin/python tools/sim_camera.py data/synthetic_long/l01_ten_minutes/video.mp4 --port 8554 \
        --cut 600:15 --drop 900:5 --restart 1500 --log runs/stream/camera.jsonl

ffmpeg plays the file in a loop at its own frame rate (like a camera that never stops), encodes it as
H.264 in MPEG-TS and writes it to a pipe. This script sends that byte stream to every client connected
on tcp://127.0.0.1:PORT, so the worker reads it with source.path: tcp://127.0.0.1:8554.

Faults it can inject (times are seconds since the camera started):
  --cut AT:FOR     pulled network cable: for FOR seconds nothing is sent and new connections are refused.
                   Open connections are NOT closed (a pulled cable sends no goodbye), so the reader has to
                   notice the silence itself. If a connection is still open afterwards, sending resumes on
                   it, skipping what was filmed meanwhile. The camera keeps running and its clock goes on.
  --drop AT:FOR    the connection is closed cleanly (camera software restart, router reset) and new
                   connections are refused for FOR seconds.
  --restart AT     the camera reboots: ffmpeg is killed and started again, so its timestamps start over.

Every event goes to --log as one JSON line with the wall-clock time, so a run can be lined up against it.
"""
from __future__ import annotations

import argparse
import json
import select
import socket
import subprocess
import threading
import time
from pathlib import Path

CHUNK = 188 * 64          # whole MPEG-TS packets


class Camera:
    def __init__(self, video: str, port: int, ffmpeg: str, bitrate: str, log_path: Path | None):
        self.video, self.port, self.ffmpeg, self.bitrate = video, port, ffmpeg, bitrate
        self.log_path = log_path
        self.clients: list[socket.socket] = []
        self.lock = threading.Lock()
        self.listener: socket.socket | None = None
        self.proc: subprocess.Popen | None = None
        self.t0 = time.time()
        self.stop = False
        self.silent = False

    def log(self, event: str, **kw) -> None:
        row = {"wall": round(time.time(), 3), "t": round(time.time() - self.t0, 3), "event": event, **kw}
        print(json.dumps(row), flush=True)
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    # ---- encoder ----
    def start_encoder(self) -> None:
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-re", "-stream_loop", "-1", "-i", self.video,
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-g", "30", "-bf", "0",
               "-b:v", self.bitrate, "-f", "mpegts", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.log("encoder_start", pid=self.proc.pid)
        threading.Thread(target=self.pump, args=(self.proc,), daemon=True).start()

    def kill_encoder(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill(); self.proc.wait()
            self.log("encoder_stop", pid=self.proc.pid)

    def pump(self, proc: subprocess.Popen) -> None:
        """Read the encoder's output and send it to every client. A client that can't keep up is dropped."""
        while not self.stop:
            data = proc.stdout.read(CHUNK)
            if not data:
                return
            if self.silent:                       # cable pulled: what the camera films now goes nowhere
                continue
            with self.lock:
                for c in list(self.clients):
                    try:
                        c.sendall(data)
                    except OSError:
                        self.clients.remove(c); c.close()
                        self.log("client_dropped")

    # ---- network ----
    def open_listener(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", self.port)); s.listen(4)
        self.listener = s
        self.log("network_up", port=self.port)

    def go_silent(self) -> None:
        if self.listener:
            self.listener.close(); self.listener = None
        self.silent = True
        self.log("network_silent", clients_open=len(self.clients))

    def end_silence(self) -> None:
        self.silent = False
        self.log("network_back", clients_open=len(self.clients))

    def cut_network(self) -> None:
        if self.listener:
            self.listener.close(); self.listener = None
        with self.lock:
            for c in self.clients:
                try:
                    c.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                c.close()
            n = len(self.clients); self.clients.clear()
        self.log("network_down", clients_cut=n)

    def accept_ready(self) -> None:
        if not self.listener:
            return
        r, _, _ = select.select([self.listener], [], [], 0.05)
        if r:
            c, addr = self.listener.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            c.settimeout(2.0)                      # a stuck client is dropped instead of stalling everyone
            with self.lock:
                self.clients.append(c)
            self.log("client_connected", addr=f"{addr[0]}:{addr[1]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--port", type=int, default=8554)
    ap.add_argument("--ffmpeg", default="/opt/homebrew/bin/ffmpeg")
    ap.add_argument("--bitrate", default="4M")
    ap.add_argument("--cut", action="append", default=[], help="AT:FOR seconds, silent (pulled cable)")
    ap.add_argument("--drop", action="append", default=[], help="AT:FOR seconds, connection closed")
    ap.add_argument("--restart", action="append", type=float, default=[], help="AT seconds")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--log", type=Path)
    a = ap.parse_args(argv)

    if a.log:
        a.log.parent.mkdir(parents=True, exist_ok=True)
    cam = Camera(a.video, a.port, a.ffmpeg, a.bitrate, a.log)
    events = sorted([(float(c.split(":")[0]), "cut", float(c.split(":")[1])) for c in a.cut]
                    + [(float(c.split(":")[0]), "drop", float(c.split(":")[1])) for c in a.drop]
                    + [(r, "restart", 0.0) for r in a.restart])
    cam.log("camera_start", video=a.video, cuts=a.cut, drops=a.drop, restarts=a.restart)
    cam.start_encoder(); cam.open_listener()
    up_at = None
    try:
        while True:
            t = time.time() - cam.t0
            if a.duration and t >= a.duration:
                break
            if events and t >= events[0][0]:
                _, kind, dur = events.pop(0)
                if kind == "cut":
                    cam.go_silent(); up_at = t + dur
                elif kind == "drop":
                    cam.cut_network(); up_at = t + dur
                else:
                    cam.kill_encoder(); cam.start_encoder()
            if up_at is not None and t >= up_at:
                if cam.silent:
                    cam.end_silence()
                cam.open_listener(); up_at = None
            if cam.proc.poll() is not None:              # the encoder died on its own: say so and restart it
                cam.log("encoder_died", code=cam.proc.returncode); cam.start_encoder()
            if cam.listener:
                cam.accept_ready()
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop = True
        cam.cut_network(); cam.kill_encoder()
        cam.log("camera_stop")


if __name__ == "__main__":
    main()
