import numpy as np
import pytest
import cv2

from conveyor.speed.belt import BeltConfig, BeltRectifier, BeltSpeed, band_pass, lk_shift, phase_shift
from conveyor.speed.calibrate import intrinsics, pose_from_homography, to_belt, to_image
from conveyor.speed.objects import CartonSpeed, RefPoint, fit_slope, reference_x
from conveyor.synth.geometry import make_camera


# ---------- calibration ----------

@pytest.mark.parametrize("tilt", [0, 25])
def test_pose_from_homography_recovers_camera(tilt):
    cam = make_camera(1.6, tilt, "along", 75, (1280, 720))
    H = cam.plane_homography(0.0)
    R, C = pose_from_homography(H, intrinsics((1280, 720), 75))
    assert np.allclose(C, cam.C, atol=1e-6)


def test_homography_round_trip():
    H = make_camera(1.6, 25, "along", 75, (1280, 720)).plane_homography(0.0)
    xy = np.array([[0.3, -0.2], [-0.5, 0.25], [0.0, 0.0]])
    assert np.allclose(to_belt(H, to_image(H, xy)), xy, atol=1e-9)


# ---------- carton speed ----------

def _box_poly(cam, x, y, l, w, h):
    pts = np.array([[x + a * l / 2, y + b * w / 2, z] for a in (-1, 1) for b in (-1, 1) for z in (0, h)])
    uv, _ = cam.project(pts)
    hull = cv2.convexHull(uv.astype(np.float32))
    return hull.reshape(-1, 2)


def test_reference_edge_is_the_footprint_on_both_sides():
    """Full mask (top + visible side): the camera-side extreme maps to the box's base edge exactly."""
    cam = make_camera(1.6, 0, "along", 75, (1280, 720)); H = cam.plane_homography(0.0)
    for x, want, side in ((0.5, 0.5 - 0.15, +1), (-0.5, -0.5 + 0.15, -1)):
        r = reference_x(_box_poly(cam, x, 0.0, 0.3, 0.2, 0.3), H, 0.0, (1280, 720))
        assert r.side == side and r.x == pytest.approx(want, abs=1e-3)


def test_straddling_and_border_give_no_sample():
    cam = make_camera(1.6, 0, "along", 75, (1280, 720)); H = cam.plane_homography(0.0)
    assert reference_x(_box_poly(cam, 0.05, 0, 0.3, 0.2, 0.3), H, 0.0, (1280, 720)).x is None
    assert "border" in reference_x(_box_poly(cam, 1.15, 0, 0.3, 0.2, 0.3), H, 0.0, (1280, 720)).reason


def test_fit_slope():
    t = np.linspace(0, 1, 31); v, rms = fit_slope(t, 0.2 + 0.5 * t)
    assert v == pytest.approx(0.5) and rms == pytest.approx(0, abs=1e-12)


def test_carton_speed_exact_with_full_mask_and_rejects_top_only_mask():
    cam = make_camera(1.6, 0, "along", 75, (1280, 720)); H = cam.plane_homography(0.0)
    fps, v, h = 30, 0.5, 0.3
    full = CartonSpeed(fps, camera_height_m=1.6, min_carton_height_m=0.10)
    top = CartonSpeed(fps, camera_height_m=1.6, min_carton_height_m=0.10)
    for i in range(30):
        x = 0.35 + v * i / fps
        full.update(i, 1, reference_x(_box_poly(cam, x, 0, 0.3, 0.2, h), H, 0.0, (1280, 720)))
        topf = _box_poly(cam, x, 0, 0.3, 0.2, h)          # build a top-face-only "mask"
        uv, _ = cam.project(np.array([[x + a * 0.15, b * 0.1, h] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        top.update(i, 1, reference_x(uv.astype(np.float32), H, 0.0, (1280, 720)))
    assert full.reading(1, 29).speed_mps == pytest.approx(v, rel=1e-3)
    r = top.reading(1, 29)
    assert r.speed_mps is None and "side face" in r.status


def test_carton_speed_needs_enough_samples():
    cs = CartonSpeed(30)
    for i in range(5):
        cs.update(i, 1, RefPoint(0.1 * i, 1, far=0.2 * i))
    assert cs.reading(1, 4).speed_mps is None


# ---------- belt speed ----------

def _texture(h=120, w=600, seed=0):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 1.5)
    return cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _shift(img, dx):
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_lk_measures_subpixel_shift():
    a = _texture(); b = _shift(a, 3.4)
    r = lk_shift(a, b, np.ones(a.shape, bool), BeltConfig())
    assert r.ok and r.speed == pytest.approx(3.4, abs=0.05)


def test_lk_refuses_plain_surface():
    a = np.full((120, 600), 128, np.uint8); a = (a + np.random.default_rng(0).normal(0, 2, a.shape)).astype(np.uint8)
    assert not lk_shift(a, a.copy(), np.ones(a.shape, bool), BeltConfig()).ok


def test_phase_refuses_static_shading_on_plain_belt():
    """A smooth static gradient (vignetting) must not give a confident zero."""
    yy, xx = np.mgrid[0:120, 0:600]
    a = (100 + 60 * np.exp(-((xx - 300) ** 2) / 2e4)).astype(np.uint8)
    r = phase_shift(a, a.copy(), np.zeros(a.shape, bool), np.ones(a.shape, bool), BeltConfig())
    assert not r.ok and r.speed is None


def test_phase_measures_textured_strip():
    a = _texture(); b = _shift(a, -5.0)
    r = phase_shift(a, b, np.zeros(a.shape, bool), np.ones(a.shape, bool), BeltConfig())
    assert r.ok and r.speed == pytest.approx(-5.0, abs=0.1)


def test_band_pass_removes_constant_offset():
    assert np.abs(band_pass(np.full((50, 50), 200, np.uint8))).max() < 1e-3


def test_belt_speed_no_reading_never_zero_on_plain_belt():
    cam = make_camera(1.6, 0, "along", 75, (640, 360))
    rect = BeltRectifier(cam.plane_homography(0.0), (640, 360), 0.6, 0.0, BeltConfig(x_range_m=(-0.5, 0.5)))
    bs = BeltSpeed(rect, 30, BeltConfig(x_range_m=(-0.5, 0.5)))
    frame = np.full((360, 640, 3), 120, np.uint8)
    outs = [bs.step(i, frame, []) for i in range(10)]
    assert all(o["speed"] is None and o["status"] == "NO READING" for o in outs)
