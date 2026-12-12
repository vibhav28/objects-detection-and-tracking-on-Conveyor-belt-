"""Calibration from four belt corners, for footage with no markers (the real Pexels clips).

    .venv/bin/python tools/calibrate_quad.py VIDEO --quad x,y x,y x,y x,y --width 0.8 --out config/calib/x.json

--quad gives a rectangle on the belt surface, in image pixels, in this order:
    upstream-left, downstream-left, downstream-right, upstream-right
where "left/right" are the two belt edges (Y = -W/2 and +W/2) and downstream is the way objects move (+X).

What can and can't be recovered:
- The belt's real width is unknown, so --width sets the scale. Every speed is in "assumed metres":
  right up to one unknown factor (true width / assumed width). Percentage comparisons against hand
  marks made through the same homography don't depend on that factor.
- The rectangle's length-to-width ratio and the focal length come from the rectangle constraint
  (the two belt directions must be at right angles in 3D), with the principal point at the image centre.
  If that is ill-conditioned (camera square-on to the belt), --hfov is used instead.
- The camera pose (needed by the carton-speed parallax fix) then follows from the homography.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.speed.calibrate import pose_from_homography  # noqa: E402


def focal_from_rectangle(H0: np.ndarray, c: tuple[float, float], far: float = 20.0) -> float | None:
    """f such that the images of the two rectangle directions are orthogonal in 3D (square pixels).

    None when either vanishing point lies more than `far` image widths from the centre: a direction
    parallel to the image plane (e.g. across the belt, camera with no roll) leaves f unconstrained."""
    a, b = H0[:, 0], H0[:, 1]
    span = far * 2 * max(abs(c[0]), abs(c[1]))
    for h in (a, b):
        if abs(h[2]) < 1e-12 or np.hypot(h[0] / h[2] - c[0], h[1] / h[2] - c[1]) > span:
            return None
    num = (a[0] - c[0] * a[2]) * (b[0] - c[0] * b[2]) + (a[1] - c[1] * a[2]) * (b[1] - c[1] * b[2])
    den = a[2] * b[2]
    if abs(den) < 1e-12 or -num / den <= 0:
        return None
    return float(np.sqrt(-num / den))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--quad", nargs=4, required=True)
    ap.add_argument("--width", type=float, required=True, help="assumed belt width (m): sets the scale")
    ap.add_argument("--hfov", type=float, default=65.0, help="fallback horizontal field of view (deg)")
    ap.add_argument("--fmin", type=float, default=0.4, help="accept self-calibrated f within [fmin, fmax] x image width")
    ap.add_argument("--fmax", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cap = cv2.VideoCapture(str(a.video)); W, Hh = int(cap.get(3)), int(cap.get(4)); cap.release()
    q = np.array([[float(v) for v in p.split(",")] for p in a.quad])
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)            # (u along belt, v across)
    H0 = cv2.getPerspectiveTransform(unit.astype(np.float32), q.astype(np.float32)).astype(float)
    c = (W / 2, Hh / 2)
    f = focal_from_rectangle(H0, c)
    f_src = "rectangle constraint"
    if f is None or not (a.fmin * W <= f <= a.fmax * W):
        f, f_src = W / 2 / np.tan(np.radians(a.hfov) / 2), f"fallback hfov {a.hfov} deg (self-calibration gave {f})"
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    Ki = np.linalg.inv(K)
    aspect = np.linalg.norm(Ki @ H0[:, 0]) / np.linalg.norm(Ki @ H0[:, 1])   # length / width of the rectangle
    L = aspect * a.width
    # belt coordinates: X from -L/2 (upstream end of the quad) to +L/2, Y from -W/2 to +W/2
    S = np.array([[1 / L, 0, 0.5], [0, 1 / a.width, 0.5], [0, 0, 1.0]])
    H = H0 @ S
    R, C = pose_from_homography(H, K)
    out = {
        "H_belt_to_image": H.tolist(), "K": K.tolist(), "R_world_to_cam": R.tolist(),
        "camera_centre_m": C.tolist(), "camera_height_m": float(C[2]), "camera_foot_xy_m": C[:2].tolist(),
        "belt": {"width_m": a.width, "y_centre_m": 0.0, "x_range_m": [round(-L / 2, 3), round(L / 2, 3)]},
        "image_size": [W, Hh], "source": str(a.video), "method": "belt quad, no markers",
        "quad_px": q.tolist(), "quad_length_m": round(L, 3), "focal_px": round(f, 1), "focal_source": f_src,
        "hfov_deg": round(float(np.degrees(2 * np.arctan(W / 2 / f))), 1),
        "scale_note": f"distances and speeds are in metres only if the belt is really {a.width} m wide",
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("quad_length_m", "focal_px", "focal_source", "hfov_deg",
                                          "camera_height_m", "camera_foot_xy_m")}, indent=1))


if __name__ == "__main__":
    main()
