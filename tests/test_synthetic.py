"""The synthetic clips are only useful if their ground truth matches their pixels. These tests check that."""
import random, sys
from pathlib import Path
import cv2
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.synth.geometry import make_camera, speed_at, displacement
from conveyor.synth.belt_video import Renderer, plan_cartons, count_crossings, Carton, merge, periodic_noise

BASE = {
    "fps": 30, "size": [640, 360], "exposure_s": 0.0,
    "camera": {"height_m": 1.6, "tilt_deg": 0, "tilt_axis": "along", "hfov_deg": 75},
    "belt": {"width_m": 0.6, "texture": "modular", "edge_markers": False, "marker_side_mm": 50, "marker_spacing_m": 0.3},
    "light": {"gain": [[0, 1.0]], "noise_sigma": 0.0},
    "objects": {"slip": 1.0, "spacing_m": [0.35, 0.9], "touching_prob": 0.0, "group_size": [2, 3],
                "heights_m": [0.15, 0.30], "length_m": [0.2, 0.38], "width_m": [0.16, 0.34], "yaw_deg": 8},
}


# ---------- geometry ----------

def test_displacement_constant_and_ramp():
    assert displacement([[0, 0.5]], 4.0) == pytest.approx(2.0)
    keys = [[0, 0.0], [2, 1.0]]                                   # ramp 0 -> 1 m/s over 2 s, then constant
    assert displacement(keys, 2.0) == pytest.approx(1.0)
    assert displacement(keys, 3.0) == pytest.approx(2.0)
    assert speed_at(keys, 1.0) == pytest.approx(0.5)


def test_displacement_derivative_is_speed():
    keys = [[0, 0.3], [8, 0.3], [10, 0.8], [16, 0.8], [17, 0.0], [20, 0.0], [21, 0.5]]
    for t in np.linspace(0.05, 25, 60):
        num = (displacement(keys, t + 1e-4) - displacement(keys, t - 1e-4)) / 2e-4
        assert num == pytest.approx(speed_at(keys, t), abs=1e-3)


@pytest.mark.parametrize("tilt,axis", [(0, "along"), (25, "along"), (20, "across")])
def test_plane_homography_matches_projection(tilt, axis):
    cam = make_camera(1.6, tilt, axis, 75, (1280, 720))
    P = np.array([[0.3, -0.2, 0.0], [-0.8, 0.25, 0.0], [0.0, 0.0, 0.0]])
    uv, _ = cam.project(P)
    Hm = cam.plane_homography(0.0)
    q = np.column_stack([P[:, :2], np.ones(3)]) @ Hm.T
    assert np.allclose(q[:, :2] / q[:, 2:3], uv, atol=1e-6)
    assert np.allclose(cam.backproject(uv), P[:, :2], atol=1e-9)


def test_top_down_camera_centre_and_travel_direction():
    cam = make_camera(1.6, 0, "along", 75, (1280, 720))
    uv, _ = cam.project(np.array([[0, 0, 0.0], [0.1, 0, 0.0]]))
    assert np.allclose(uv[0], [640, 360])
    assert uv[1, 0] > uv[0, 0] and abs(uv[1, 1] - uv[0, 1]) < 1e-9   # +X (travel) is image right


def test_parallax_factor_for_tall_carton():
    """A carton top at height h moves Hc/(Hc-h) times faster in pixels than the belt (top-down camera)."""
    cam = make_camera(1.6, 0, "along", 75, (1280, 720))
    for h in (0.15, 0.30):
        a, _ = cam.project(np.array([[0, 0, h], [0.1, 0, h]]))
        b, _ = cam.project(np.array([[0, 0, 0.0], [0.1, 0, 0.0]]))
        assert (a[1, 0] - a[0, 0]) / (b[1, 0] - b[0, 0]) == pytest.approx(1.6 / (1.6 - h), rel=1e-9)


# ---------- scene planning and counting ----------

def test_cartons_never_overlap_and_touching_gap_is_zero():
    ocfg = merge(BASE["objects"], {"touching_prob": 0.7, "yaw_deg": 0})
    cs = plan_cartons(ocfg, 0.6, 1.5, 20.0, random.Random(3))
    for a, b in zip(cs, cs[1:]):                                   # b is upstream of a
        gap = (a.s - a.l / 2) - (b.s + b.l / 2)
        if a.group == b.group:
            assert gap == pytest.approx(0, abs=1e-9)
        else:
            assert gap >= 0.35 - 1e-9
    assert any(a.group == b.group for a, b in zip(cs, cs[1:]))


def test_count_crossings_rule():
    mk = lambda i, s: Carton(id=i, s=s, y=0, l=0.3, w=0.2, h=0.15, yaw=0, group=i)
    cs = [mk(0, 0.5), mk(1, -0.1), mk(2, -1.0), mk(3, -5.0)]     # 0 already past the line, 3 never reaches it
    disp = [0.02 * i for i in range(60)]                            # 1.18 m of travel
    got = count_crossings(cs, disp, 1.0, 0.0, 30)
    assert [c["id"] for c in got] == [1, 2]
    assert got[0]["frame"] == 5                                     # -0.1 + 0.02*5 = 0.0 -> crosses at frame 5
    assert [c["id"] for c in count_crossings(cs, disp, 0.5, 0.0, 30)] == [1]   # slip halves the travel


def test_periodic_noise_tiles():
    n = periodic_noise(32, 64, 4, np.random.default_rng(0))
    big = np.tile(n, (1, 2))
    assert np.abs(np.diff(big, axis=1)).max() < 3 * np.abs(np.diff(n, axis=1)).max()   # no seam jump


# ---------- pixels agree with ground truth (end to end) ----------

def test_calibration_marker_measures_150mm():
    cfg = merge(BASE, {"flat_markers": [{"id": 20, "side_mm": 150, "x": 0.0, "y": 0.0}]})
    cam = make_camera(1.6, 0, "along", 75, tuple(cfg["size"]))
    img = Renderer(cam, cfg, np.random.default_rng(0)).render(0.0, 0.0, [], 1.0, 1.0, 0.0)
    prm = cv2.aruco.DetectorParameters(); prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), prm)
    corners, ids, _ = det.detectMarkers(img)
    assert ids is not None and 20 in ids.ravel()
    c = corners[list(ids.ravel()).index(20)][0]
    w = cam.backproject(c.astype(float))
    sides = [np.linalg.norm(w[i] - w[(i + 1) % 4]) for i in range(4)]
    assert np.mean(sides) == pytest.approx(0.150, rel=0.015)
    assert np.allclose(w.mean(0), [0, 0], atol=0.01)


@pytest.mark.parametrize("v", [0.3, 0.8])
def test_belt_pixels_move_at_ground_truth_speed(v):
    """Median Lucas-Kanade flow on the belt, mapped to metres with the homography, equals the GT speed."""
    cam = make_camera(1.6, 0, "along", 75, tuple(BASE["size"]))
    r = Renderer(cam, BASE, np.random.default_rng(1))
    dt = 1 / 30
    a = cv2.cvtColor(r.render(1.234, v, [], 1.0, 1.0, 0.0), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(r.render(1.234 + v * dt, v, [], 1.0, 1.0, 0.0), cv2.COLOR_BGR2GRAY)
    m = (r.belt_mask > 0.99).astype(np.uint8) * 255
    p0 = cv2.goodFeaturesToTrack(a, 300, 0.01, 5, mask=m)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    w0, w1 = cam.backproject(p0[ok, 0].astype(float)), cam.backproject(p1[ok, 0].astype(float))
    speed = np.median(w1[:, 0] - w0[:, 0]) / dt
    assert speed == pytest.approx(v, rel=0.02)
    assert abs(np.median(w1[:, 1] - w0[:, 1])) < 0.002             # no sideways drift


def test_plain_belt_has_almost_no_trackable_texture():
    """Absolute corner strength (Shi-Tomasi min eigenvalue) on the belt, not OpenCV's relative threshold."""
    cfg = merge(BASE, {"belt": {"texture": "plain"}})
    cam = make_camera(1.6, 0, "along", 75, tuple(cfg["size"]))
    plain = Renderer(cam, cfg, np.random.default_rng(1)).render(0.0, 0.0, [], 1.0, 1.0, 0.0)
    rt = Renderer(cam, BASE, np.random.default_rng(1))
    textured = rt.render(0.0, 0.0, [], 1.0, 1.0, 0.0)
    m = rt.belt_mask > 0.99
    strength = lambda im: float(np.percentile(cv2.cornerMinEigenVal(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), 5)[m], 95))
    assert strength(plain) < 0.02 * strength(textured)


@pytest.mark.parametrize("tilt", [0, 25])
def test_carton_pixels_sit_inside_ground_truth_box(tilt):
    """Drawing a carton changes pixels only inside its projected 3D box, and fills most of the top face."""
    cam = make_camera(1.6, tilt, "along", 75, tuple(BASE["size"]))
    r = Renderer(cam, BASE, np.random.default_rng(2))
    c = Carton(id=0, s=0.1, y=0.05, l=0.3, w=0.22, h=0.30, yaw=np.radians(6), group=0)
    c.tex = np.full((88, 120, 3), (60, 140, 220), np.uint8)
    empty = r.render(0.0, 0.0, [], 1.0, 1.0, 0.0).astype(int)
    full = r.render(0.0, 0.0, [c], 1.0, 1.0, 0.0).astype(int)
    changed = np.abs(full - empty).sum(2) > 6
    uv, _ = cam.project(c.corners(0.1))
    hull = np.zeros(changed.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(uv.round().astype(np.int32)), 1)
    hull = cv2.dilate(hull, np.ones((5, 5), np.uint8))               # anti-aliased edges
    assert changed.sum() > 500
    assert (changed & (hull == 0)).sum() == 0                         # nothing drawn outside the GT box
    top = np.zeros(changed.shape, np.uint8)
    cv2.fillConvexPoly(top, uv[4:8].round().astype(np.int32), 1)
    top = cv2.erode(top, np.ones((5, 5), np.uint8)).astype(bool)
    assert changed[top].mean() > 0.95                                  # top face drawn where GT says
