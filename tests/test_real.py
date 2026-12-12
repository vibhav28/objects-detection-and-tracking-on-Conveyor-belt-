"""Tools added for the real-footage check: four-corner calibration, count matching, counter margin."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from calibrate_quad import focal_from_rectangle      # noqa: E402
from check_real import match                         # noqa: E402
from conveyor.speed.calibrate import load, to_image  # noqa: E402
from conveyor.track.counter import LineCounter       # noqa: E402

SYN = ROOT / "config/calib/synth_tilt25.json"


def _quad(cal, L=1.2, W=0.6, yaw_deg=30.0):
    """A rectangle on the belt, turned by yaw_deg in the belt plane.

    Turned, both of its directions have finite vanishing points. An unturned rectangle seen by a camera
    with no roll has its cross-belt vanishing point at infinity, and the rectangle constraint is then
    undefined (the tool falls back to an assumed field of view, as it did on all three real clips)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    xy = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]) @ np.array([[c, s], [-s, c]])
    return to_image(cal["H"], xy + [0.3, 0.0])


def test_rectangle_constraint_recovers_focal_length():
    cal = load(SYN)
    q = _quad(cal)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H0 = cv2.getPerspectiveTransform(unit, q.astype(np.float32)).astype(float)
    f = focal_from_rectangle(H0, (cal["image_size"][0] / 2, cal["image_size"][1] / 2))
    # 806 px vs the nominal 834: the synthetic calibration's H was fitted to markers, not built from K
    assert f is not None and abs(f - cal["K"][0, 0]) / cal["K"][0, 0] < 0.05


def test_rectangle_constraint_is_undefined_for_an_unturned_belt_rectangle():
    cal = load(SYN)
    q = _quad(cal, yaw_deg=0.0)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H0 = cv2.getPerspectiveTransform(unit, q.astype(np.float32)).astype(float)
    f = focal_from_rectangle(H0, (cal["image_size"][0] / 2, cal["image_size"][1] / 2))
    assert f is None                                      # so the tool uses its fallback field of view


def test_calibrate_quad_recovers_length_and_camera(tmp_path):
    cal = load(SYN)
    q = _quad(cal, L=1.2, W=0.6)
    out = tmp_path / "c.json"
    video = tmp_path / "v.mp4"                       # the tool only reads the frame size
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, tuple(cal["image_size"]))
    w.write(np.zeros((cal["image_size"][1], cal["image_size"][0], 3), np.uint8)); w.release()
    subprocess.run([sys.executable, str(ROOT / "tools/calibrate_quad.py"), str(video), "--quad",
                    *[f"{x:.3f},{y:.3f}" for x, y in q], "--width", "0.6", "--out", str(out)],
                   check=True, capture_output=True)
    c = json.loads(out.read_text())
    assert abs(c["quad_length_m"] - 1.2) < 0.03
    assert c["focal_source"] == "rectangle constraint"
    assert abs(c["camera_height_m"] - cal["camera_height_m"]) < 0.05


def test_match_is_one_to_one_and_nearest():
    m = match([1.0, 1.1, 5.0], [1.05, 4.0], tol=1.0)
    assert sorted(m) == [(1, 0), (2, 1)] or sorted(m) == [(0, 0), (2, 1)]
    assert len({i for i, _ in m}) == len(m) and len({j for _, j in m}) == len(m)
    assert match([10.0], [1.0], tol=1.0) == []


def test_counter_margin_counts_points_just_past_the_segment_end():
    plain = LineCounter((0, 0), (0, 100), (10, 50), dead_band_px=2)
    wide = LineCounter((0, 0), (0, 100), (10, 50), dead_band_px=2, margin_px=10)
    for c in (plain, wide):
        c.update(0, [1], [(-20, 105)]); c.update(1, [1], [(20, 105)])
    assert plain.count == 0 and wide.count == 1
