"""Phase 6: live sources. A fake capture stands in for the camera so drops, reconnects and timestamps
are tested exactly; one test runs the real worker against the simulated camera (tools/sim_camera.py)."""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from conveyor import storage
from conveyor.source import FileSource, StreamSource, is_stream
from conveyor.speed.belt import BeltConfig, BeltRectifier, BeltSpeed
from conveyor.speed.objects import CartonSpeed, RefPoint

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable                     # the Python running the tests
CLIP = ROOT / "data" / "synthetic" / "s08_tilted_two_heights" / "video.mp4"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="needs the s08 clip (tools/make_synthetic.py --only s08_tilted_two_heights)")


class FakeCap:
    """Gives frames with the listed stream times (ms), then fails like a dropped connection."""

    def __init__(self, pos_ms, opened=True, delay=0.0):
        self.pos_ms, self.opened, self.delay, self.k, self.cur = list(pos_ms), opened, delay, 0, None

    def isOpened(self):
        return self.opened

    def read(self):
        if self.delay:
            time.sleep(self.delay)
        if self.k >= len(self.pos_ms):
            return False, None
        self.cur = self.pos_ms[self.k]; self.k += 1
        return True, np.full((4, 6, 3), self.k, np.uint8)

    def get(self, prop):
        return {cv2.CAP_PROP_POS_MSEC: self.cur, cv2.CAP_PROP_FPS: 30.0}.get(prop, 0.0)

    def release(self):
        pass


def opener_from(caps):
    caps = list(caps)
    def opener(url):
        return caps.pop(0) if caps else FakeCap([], opened=False)
    return opener


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def frames_ms(n, start=1000.0, step=1000 / 30):
    return [start + i * step for i in range(n)]


def test_is_stream():
    assert is_stream("rtsp://cam/1") and is_stream("TCP://127.0.0.1:8554") and not is_stream("data/x/video.mp4")


def test_latest_policy_hands_out_newest_and_counts_drops():
    src = StreamSource("fake://", opener=opener_from([FakeCap(frames_ms(10))]), backoff_s=10).start()
    try:
        wait_for(lambda: src.received == 10)
        f = src.read(0.1)
        assert f.seq == 10 and src.dropped == 9
        assert src.read(0.05) is None              # nothing newer yet
    finally:
        src.close()


def test_all_policy_keeps_every_frame_in_order():
    src = StreamSource("fake://", policy="all", opener=opener_from([FakeCap(frames_ms(10))]), backoff_s=10).start()
    try:
        wait_for(lambda: src.received == 10)
        seqs = [src.read(0.1).seq for _ in range(10)]
        assert seqs == list(range(1, 11)) and src.dropped == 0
    finally:
        src.close()


def test_all_policy_drops_oldest_when_queue_is_full():
    src = StreamSource("fake://", policy="all", queue_max=4, opener=opener_from([FakeCap(frames_ms(10))]),
                       backoff_s=10).start()
    try:
        wait_for(lambda: src.received == 10)
        assert [src.read(0.1).seq for _ in range(4)] == [7, 8, 9, 10] and src.dropped == 6
    finally:
        src.close()


def test_reconnects_with_doubling_backoff_and_new_segment():
    ev = []
    caps = [FakeCap(frames_ms(3)), FakeCap([], opened=False), FakeCap([], opened=False), FakeCap(frames_ms(3))]
    src = StreamSource("fake://", policy="all", opener=opener_from(caps), backoff_s=0.01, backoff_max_s=0.03,
                       on_event=lambda k, i: ev.append((k, i))).start()
    try:
        wait_for(lambda: src.received == 6)
        got = [src.read(0.1) for _ in range(6)]
        assert [f.segment for f in got] == [1, 1, 1, 2, 2, 2] and src.reconnects == 1
        kinds = [k for k, _ in ev]
        assert kinds[:5] == ["connected", "lost", "connect_failed", "connect_failed", "connected"]
        wait_for(lambda: sum(k == "connect_failed" for k, _ in ev) >= 3)
        retries = [i["retry_in_s"] for k, i in ev if k == "connect_failed"]
        assert retries[:3] == [0.01, 0.02, 0.01]      # doubles, then starts low again after a good connection
        t = [f.t_s for f in got]
        assert all(b > a for a, b in zip(t, t[1:]))             # time never goes back across a reconnect
    finally:
        src.close()


def test_backoff_is_capped():
    ev = []
    src = StreamSource("fake://", opener=opener_from([]), backoff_s=0.01, backoff_max_s=0.04,
                       on_event=lambda k, i: ev.append(i.get("retry_in_s"))).start()
    try:
        wait_for(lambda: len(ev) >= 5)
        assert ev[:5] == [0.01, 0.02, 0.04, 0.04, 0.04] and src.status == "connecting"
    finally:
        src.close()


def test_timestamps_follow_stream_clock_not_arrival():
    """Frames arrive in a burst, but the stream says they are 1/30 s apart: t_s follows the stream."""
    src = StreamSource("fake://", policy="all", opener=opener_from([FakeCap(frames_ms(30))]), backoff_s=10).start()
    try:
        wait_for(lambda: src.received == 30)
        t = np.array([src.read(0.1).t_s for _ in range(30)])
        assert np.allclose(np.diff(t), 1 / 30, atol=1e-9) and t[0] == pytest.approx(0, abs=0.01)
        assert src.clock_fallbacks == 0
    finally:
        src.close()


def test_backwards_stream_clock_falls_back_to_arrival():
    pos = frames_ms(5) + [500.0] + frames_ms(4, start=533.3)       # the stream clock jumps back
    src = StreamSource("fake://", policy="all", opener=opener_from([FakeCap(pos)]), backoff_s=10).start()
    try:
        wait_for(lambda: src.received == 10)
        t = [src.read(0.1).t_s for _ in range(10)]
        assert src.clock_fallbacks == 1 and all(b > a for a, b in zip(t, t[1:]))
    finally:
        src.close()


def test_first_frame_timeout():
    src = StreamSource("fake://", opener=opener_from([]), backoff_s=0.01, first_frame_timeout_s=0.2).start()
    try:
        with pytest.raises(TimeoutError):
            src.wait_first()
    finally:
        src.close()


@needs_clip
def test_file_source_times_are_frame_over_fps():
    fs = FileSource(str(CLIP))
    try:
        t = [fs.read().t_s for _ in range(5)]
        assert t == pytest.approx([i / fs.fps for i in range(5)]) and fs.stats()["dropped"] == 0
    finally:
        fs.close()


# ---- speeds with skipped frames ----

def _belt_frames(n, speed_px, size=(640, 360)):
    rng = np.random.default_rng(1)
    big = cv2.GaussianBlur((rng.random((size[1], size[0] + 4 * n * int(speed_px) + 50)) * 255).astype(np.uint8),
                           (0, 0), 1.5)
    return [cv2.cvtColor(np.ascontiguousarray(big[:, int(i * speed_px): int(i * speed_px) + size[0]]),
                         cv2.COLOR_GRAY2BGR) for i in range(n)]


def _rect():
    # belt plane straight below the camera: 1 belt metre = 400 image px, image centre = belt origin
    H = np.array([[400.0, 0, 320], [0, -400.0, 180], [0, 0, 1]])
    return BeltRectifier(H, (640, 360), 0.8, 0.0, BeltConfig(x_range_m=(-0.7, 0.7)))


def test_belt_speed_uses_real_time_between_frames():
    """Skipping every other frame must give the same m/s, because the shift is divided by the real gap."""
    frames = _belt_frames(24, 4.0)               # 4 px/frame = 0.01 m/frame = 0.3 m/s at 30 fps
    every = BeltSpeed(_rect(), 30, BeltConfig(x_range_m=(-0.7, 0.7)))
    v_all = [every.step(i, f, [], t=i / 30)["raw"] for i, f in enumerate(frames)]
    skip = BeltSpeed(_rect(), 30, BeltConfig(x_range_m=(-0.7, 0.7)))
    v_skip = [skip.step(i, frames[i], [], t=i / 30)["raw"] for i in range(0, 24, 2)]
    a = np.median([v for v in v_all if v is not None]); b = np.median([v for v in v_skip if v is not None])
    assert abs(a) == pytest.approx(0.3, rel=0.03) and b == pytest.approx(a, rel=0.02)


def test_belt_speed_skips_pairs_across_a_gap():
    frames = _belt_frames(6, 4.0)
    bs = BeltSpeed(_rect(), 30, BeltConfig(x_range_m=(-0.7, 0.7)))
    bs.step(0, frames[0], [], t=0.0)
    out = bs.step(1, frames[1], [], t=2.0)       # 2 s later (a reconnect): not compared
    assert out["raw"] is None and "since the last frame" in out["raw_status"]


def test_carton_speed_with_dropped_frames():
    cs = CartonSpeed(30)
    rng = np.random.default_rng(0)
    keep = sorted(rng.choice(30, 22, replace=False))           # a quarter of the frames dropped
    for i in keep:
        cs.update(i, 7, RefPoint(0.25 * i / 30, "near"), t=i / 30)
    r = cs.reading(7, keep[-1], t=keep[-1] / 30)
    assert r.speed_mps == pytest.approx(0.25, rel=1e-6)


# ---- storage ----

def test_old_database_gets_stream_columns(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(storage.SCHEMA.split("CREATE TABLE IF NOT EXISTS progress")[0])
    con.execute("CREATE TABLE progress (run_id TEXT PRIMARY KEY, updated_at REAL NOT NULL, t_s REAL NOT NULL, "
                "frame INTEGER NOT NULL, count INTEGER NOT NULL, fps_proc REAL, lag_s REAL, belt_speed_mps REAL, "
                "belt_status TEXT)")
    con.commit(); con.close()
    ro = storage.connect(db, readonly=True)
    assert storage.stream_events(ro, "x") == []                 # read-only on an old file: no error
    con = storage.connect(db)
    cols = {r[1] for r in con.execute("PRAGMA table_info(progress)")}
    assert {"stream_status", "frames_dropped", "reconnects", "delay_s"} <= cols


# ---- the real worker against the simulated camera ----

def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


@needs_clip
def test_worker_survives_a_dropped_stream(tmp_path):
    port = _free_port()
    cam = subprocess.Popen([PY, "tools/sim_camera.py", str(CLIP), "--port", str(port), "--drop", "5:2",
                            "--duration", "40", "--log", str(tmp_path / "cam.jsonl")], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        db = tmp_path / "s.db"
        p = subprocess.run([PY, "-m", "conveyor.run", "--config", "config/live.yaml", "--source",
                            f"tcp://127.0.0.1:{port}", "--db", str(db), "--run-id", "live_test",
                            "--max-seconds", "12"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stderr[-2000:]
        res = json.loads(p.stdout[p.stdout.rindex("\n{\n") + 1:])
        assert res["status"] == "finished" and res["reconnects"] >= 1 and res["tracking_resets"] >= 1
        con = storage.connect(db, readonly=True)
        kinds = [e["event"] for e in storage.stream_events(con, "live_test")]
        assert "lost" in kinds and kinds.count("connected") >= 2 and "tracking_reset" in kinds
        prog = storage.progress(con, "live_test")
        assert prog["stream_status"] == "stopped" and prog["frames_received"] > 200
        ids = [r["track_id"] for r in storage.items(con, "live_test")]
        assert len(ids) == len(set(ids))                          # no id reused after the reset
    finally:
        cam.terminate(); cam.wait(10)
