"""Video sources for the worker: a file, or a live stream that may drop out.

Both hand out `Frame`s with a timestamp `t_s` (seconds since the first frame). Everything downstream
(tracking, speeds, storage) uses `t_s`, never frame / fps, because a live stream can skip frames.

FileSource
    Every frame in order; t_s = frame index / fps. With pace "realtime" it waits so the file plays at
    its own speed, like a camera, but it never skips a frame.

StreamSource (rtsp://, http://, tcp://, udp:// ... anything OpenCV's FFmpeg backend opens)
    A reader thread pulls frames as fast as the stream delivers them, so neither the network nor
    FFmpeg builds up a backlog while the worker is busy. What the worker gets depends on `policy`:
      latest   the worker always gets the newest frame; older unread frames are dropped and counted.
               The results stay close to real time. This is the default.
      all      frames wait in a queue of `queue_max`; only when it is full is the oldest dropped. Every
               frame is processed while the worker keeps up, but the delay grows when it doesn't.
    When the stream fails (read error, or no frame for `read_timeout_s`), the thread closes it and
    reconnects with back-off: `backoff_s`, doubling up to `backoff_max_s`. Each connection is a
    "segment"; the worker resets tracking at a segment change because objects moved unseen meanwhile.

    Timestamps: within a segment t_s follows the stream's own clock (FFmpeg's presentation time), which
    doesn't jitter with the network. A new segment starts from the arrival time, because the camera's
    clock usually restarts with the connection. If the stream's clock goes backwards or jumps, the
    reader falls back to arrival time and records that in `clock_fallbacks`.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "tcp://", "udp://", "srt://")


def is_stream(path: str) -> bool:
    return str(path).lower().startswith(STREAM_PREFIXES)


@dataclass
class Frame:
    image: np.ndarray
    t_s: float              # seconds since the run's first frame (stream clock within a segment)
    seq: int                # frames received so far, dropped ones included (1-based)
    segment: int            # connection number, from 1; FileSource always 1
    arrived: float          # monotonic clock when the frame was read


class FileSource:
    def __init__(self, path: str, pace: str = "fast", clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"can't open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.pace, self.clock, self.sleep = pace, clock, sleep
        self.n = 0; self.t0 = None
        self.live = False

    def read(self, timeout: float | None = None) -> Frame | None:
        """The next frame, or None at the end of the file."""
        if self.pace == "realtime":
            if self.t0 is None:
                self.t0 = self.clock()
            wait = self.t0 + self.n / self.fps - self.clock()
            if wait > 0:
                self.sleep(wait)
        ok, img = self.cap.read()
        if not ok:
            return None
        self.n += 1
        return Frame(img, (self.n - 1) / self.fps, self.n, 1, self.clock())

    @property
    def finished(self) -> bool:
        return False                 # read() returning None is the end

    def stats(self) -> dict:
        return {"status": "file", "received": self.n, "dropped": 0, "reconnects": 0, "segment": 1,
                "fps_in": None, "clock_fallbacks": 0}

    def close(self) -> None:
        self.cap.release()


def open_ffmpeg(url: str, open_timeout_s: float, read_timeout_s: float):
    """OpenCV capture with FFmpeg timeouts, so a dead camera makes read() fail instead of hang."""
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_s * 1000),
                                                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout_s * 1000)])


class StreamSource:
    def __init__(self, url: str, fps: float | None = None, policy: str = "latest", queue_max: int = 64,
                 open_timeout_s: float = 5.0, read_timeout_s: float = 5.0, backoff_s: float = 0.5,
                 backoff_max_s: float = 10.0, max_clock_jump_s: float = 2.0,
                 opener: Callable | None = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, on_event: Callable[[str, dict], None] | None = None,
                 first_frame_timeout_s: float = 30.0):
        if policy not in ("latest", "all"):
            raise ValueError(f"policy must be 'latest' or 'all', not {policy!r}")
        self.url, self.fps_hint, self.policy = url, fps, policy
        self.buf: deque[Frame] = deque(maxlen=1 if policy == "latest" else queue_max)
        self.open_timeout_s, self.read_timeout_s = open_timeout_s, read_timeout_s
        self.backoff_s, self.backoff_max_s, self.max_jump = backoff_s, backoff_max_s, max_clock_jump_s
        self.opener = opener or (lambda u: open_ffmpeg(u, open_timeout_s, read_timeout_s))
        self.clock, self.sleep = clock, sleep
        self.on_event = on_event or (lambda kind, info: None)
        self.first_frame_timeout_s = first_frame_timeout_s
        self.cv = threading.Condition()
        self._stop = threading.Event()
        self.status = "connecting"
        self.received = self.dropped = self.reconnects = self.segment = self.clock_fallbacks = 0
        self.fps = fps; self.size = None
        self.t_origin = None; self.t_origin_wall = None; self.last_t = None
        self._arrivals: deque[float] = deque(maxlen=90)
        self.live = True
        self.thread = threading.Thread(target=self._run, name="stream-reader", daemon=True)

    # ---- worker side ----
    def start(self) -> "StreamSource":
        self.thread.start()
        return self

    def wait_first(self) -> None:
        """Block until the first frame arrives (fills fps and size), or raise after first_frame_timeout_s."""
        end = self.clock() + self.first_frame_timeout_s
        with self.cv:
            while self.received == 0:
                left = end - self.clock()
                if left <= 0 or self._stop.is_set():
                    raise TimeoutError(f"no frame from {self.url} in {self.first_frame_timeout_s:.0f} s")
                self.cv.wait(min(left, 0.5))

    def read(self, timeout: float | None = 1.0) -> Frame | None:
        """The next frame by the policy, or None if none arrived within `timeout` (the stream may be down:
        check `status`). Never raises for a stream failure; the thread keeps reconnecting."""
        with self.cv:
            if not self.buf:
                self.cv.wait(timeout)
            return self.buf.popleft() if self.buf else None

    def stats(self) -> dict:
        with self.cv:
            a = list(self._arrivals)
        fps_in = (len(a) - 1) / (a[-1] - a[0]) if len(a) > 2 and a[-1] > a[0] else None
        return {"status": self.status, "received": self.received, "dropped": self.dropped,
                "reconnects": self.reconnects, "segment": self.segment,
                "fps_in": round(fps_in, 1) if fps_in else None, "clock_fallbacks": self.clock_fallbacks}

    @property
    def finished(self) -> bool:
        return self._stop.is_set()

    def close(self) -> None:
        self._stop.set()
        with self.cv:
            self.cv.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=self.read_timeout_s + self.open_timeout_s + 1)

    # ---- reader thread ----
    def _event(self, kind: str, **info) -> None:
        try:
            self.on_event(kind, info)
        except Exception:                 # a logging failure must not kill the reader
            pass

    def _run(self) -> None:
        backoff = self.backoff_s
        while not self._stop.is_set():
            self.status = "connecting" if self.segment == 0 else "reconnecting"
            t_try = self.clock()
            try:
                cap = self.opener(self.url)
                opened = cap is not None and cap.isOpened()
            except Exception as ex:          # some backends raise instead of returning a closed capture
                cap, opened = None, False
                self._event("open_error", error=str(ex))
            if not opened:
                self._event("connect_failed", retry_in_s=backoff, took_s=round(self.clock() - t_try, 2))
                if cap is not None:
                    cap.release()
                self._stop.wait(backoff)
                backoff = min(backoff * 2, self.backoff_max_s)
                continue
            self.segment += 1
            if self.segment > 1:
                self.reconnects += 1
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not self.fps_hint and fps and 1 <= fps <= 240:       # some streams report 0 or 90000
                self.fps = fps
            self.fps = self.fps or 30.0
            self._event("connected", segment=self.segment, fps_reported=fps)
            n_seg = self._read_segment(cap)
            cap.release()
            if self._stop.is_set():
                break
            self._event("lost", segment=self.segment, frames=n_seg)
            if n_seg > 0:
                backoff = self.backoff_s      # it worked for a while: start the back-off again from the bottom
        self.status = "stopped"

    def _read_segment(self, cap) -> int:
        n = 0; pos0 = arr0 = t_seg0 = prev_pos = None
        self.status = "live"
        while not self._stop.is_set():
            ok, img = cap.read()
            now = self.clock()
            if not ok or img is None:
                return n
            if self.t_origin is None:
                self.t_origin = now
                self.t_origin_wall = time.time()          # lets a run be lined up with other logs
            if self.size is None:
                self.size = (img.shape[1], img.shape[0])
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            arr = now - self.t_origin
            if n == 0:                                    # segment start: arrival time, kept after the last t
                t_seg0 = arr if self.last_t is None else max(arr, self.last_t + 1.0 / self.fps)
                pos0, arr0 = pos, arr
                t = t_seg0
            else:
                ok_clock = (pos is not None and prev_pos is not None and pos > prev_pos      # moving forward
                            and abs((pos - pos0) / 1000 - (arr - arr0)) <= self.max_jump)  # and near our clock
                if ok_clock:
                    t = t_seg0 + (pos - pos0) / 1000
                else:                                     # no usable stream clock: re-anchor on arrival time
                    self.clock_fallbacks += 1
                    t_seg0, pos0, arr0 = max(arr, self.last_t + 1e-3), pos, arr
                    t = t_seg0
            prev_pos = pos
            n += 1
            f = Frame(img, t, self.received + 1, self.segment, now)
            with self.cv:
                self.received += 1
                self.last_t = t
                self._arrivals.append(now)
                if len(self.buf) == self.buf.maxlen:
                    self.dropped += 1                     # the oldest unread frame is pushed out
                self.buf.append(f)
                self.cv.notify()
        return n


def open_source(path: str, pace: str = "fast", stream_cfg: dict | None = None, on_event=None):
    """FileSource for a file path, a started StreamSource (first frame received) for a stream URL."""
    if not is_stream(path):
        return FileSource(path, pace)
    sc = dict(stream_cfg or {})
    src = StreamSource(path, on_event=on_event, **sc).start()
    src.wait_first()
    return src
