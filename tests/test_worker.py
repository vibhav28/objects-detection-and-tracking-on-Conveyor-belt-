"""Worker end to end on a real synthetic clip (needs the Phase 2 weights; about 30 s in all)."""
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conveyor import storage

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data/synthetic/s08_tilted_two_heights/video.mp4"
WEIGHTS = ROOT / "models/conveyor-y26s-seg-oscd.pt"
pytestmark = pytest.mark.skipif(not (CLIP.exists() and WEIGHTS.exists()), reason="needs the s08 clip (tools/make_synthetic.py --only s08_tilted_two_heights) and the weights")
PY = sys.executable                     # the Python running the tests


def _cmd(db, run_id, *extra):
    return [PY, "-m", "conveyor.run", "--source", str(CLIP), "--calibration", "config/calib/synth_tilt25.json",
            "--db", str(db), "--run-id", run_id, *extra]


def _con(db):
    return storage.connect(db, readonly=True)


def test_finished_run_counts_match_and_exports_written(tmp_path):
    db = tmp_path / "w.db"
    vid = tmp_path / "annotated.mp4"
    p = subprocess.run(_cmd(db, "fin", "--pace", "fast", "--max-seconds", "6", "--save-video", str(vid),
                            "--video-from", "2"), cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    s = storage.summary(_con(db), "fin")
    worker = json.loads((tmp_path / "exports/fin/worker.json").read_text())
    assert s["status"] == "finished" and s["frames_done"] == 180
    assert s["count"] == worker["count_in_memory"]              # what the worker counted is what got stored
    assert (tmp_path / "frames/fin.jpg").stat().st_size > 10_000
    import cv2
    cap = cv2.VideoCapture(str(vid))                                # --save-video: every frame from 2 s on
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 120 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280


def test_ctrl_c_stops_cleanly(tmp_path):
    db = tmp_path / "w.db"
    p = subprocess.Popen(_cmd(db, "stop", "--pace", "realtime"), cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 120                                # wait until it is really processing
    while time.time() < deadline:
        if db.exists() and (pr := storage.progress(_con(db), "stop")) and pr["frame"] > 60:
            break
        time.sleep(0.5)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=60)
    s = storage.summary(_con(db), "stop")
    assert p.returncode == 0 and s["status"] == "stopped" and 60 < s["frames_done"] < 900


def test_crash_is_recorded(tmp_path):
    """A failure mid-run marks the run crashed with the error, keeps what was stored, and exits non-zero."""
    db = tmp_path / "w.db"
    code = (
        "import sys; from conveyor import run as R\n"
        "orig = R.BeltSpeed.step\n"
        "def boom(self, i, *a, **kw):\n"
        "    if i == 45: raise RuntimeError('injected failure')\n"
        "    return orig(self, i, *a, **kw)\n"
        "R.BeltSpeed.step = boom\n"
        f"sys.exit(R.main({_cmd(db, 'crash', '--pace', 'fast')[3:]!r}))\n")
    p = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode != 0 and "injected failure" in p.stderr
    r = storage.runs(_con(db))[0]
    assert r["status"] == "crashed" and "injected failure" in r["error"] and r["frames_done"] == 45
