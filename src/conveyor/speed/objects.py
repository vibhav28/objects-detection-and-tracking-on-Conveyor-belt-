"""Carton speed along the belt, from tracked masks, corrected for box-height parallax.

The calibration maps image pixels onto the belt surface (Z = 0). A point on a carton's TOP face is
higher than that, so it maps too far from the camera's foot point and appears to move faster by
Hc / (Hc - h): +23% for a 30 cm box under a 1.6 m camera.

The fix needs no box height. Seen from above, the one side face a camera can see is the face pointing
back towards the camera's foot point, and that face's bottom edge touches the belt. Mapped onto the belt,
it is the mask point nearest the foot point along the belt, and it moves at the carton's true speed.
So the reference point is the mask's belt-plane X extreme on the camera side:
    carton downstream of the foot point (all X > foot + margin) -> min X
    carton upstream of it            (all X < foot - margin) -> max X
    carton straddling the foot point                          -> no sample (both visible edges are top edges)
Masks cut by the image border give no sample either.

Speed = slope of a straight-line fit of reference X against time over the last `window_s`, using only
samples from the same side (the reference edge jumps by the carton length when it crosses the foot point).

Side-face check. The fix only works if the detector's mask includes that camera-facing side face, and
for short boxes it often doesn't (the face is a thin strip). Then the "near edge" is a top edge too, and
the reading would be the full parallax error. The mask's FAR edge is always a top edge, and every top
point moves at k = Hc / (Hc - h) times the carton speed. So:
    side face in the mask  -> far edge is k times faster than the near edge (k - 1 >= ~0.07 for h >= 10 cm)
    side face missing      -> both edges move at the same speed
Given the shortest carton on the line (`min_carton_height_m`), a reading whose far/near speed ratio is
below 1 + (k_min - 1) / 2 is rejected as "side face not in mask" instead of being reported wrong.

Hidden side face (Phase 5). When cartons touch, the neighbour on the camera side hides this carton's
camera-facing side face, and the near mask edge is a top edge (or the occlusion line) again. The side-face
check misses partial cases. `reference_points` handles all of a frame's masks together and gives no sample
when another carton's mask, on the belt plane, reaches within `gap_m` of this carton's near edge from the
camera side, overlapping it across the belt. That is what a hidden side face looks like from the camera.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from conveyor.speed.calibrate import to_belt


@dataclass
class RefPoint:
    x: float | None            # belt-plane X of the reference (near, camera-side) edge (m), None if no sample
    side: int                  # +1 downstream of the camera foot, -1 upstream, 0 none
    reason: str = "ok"
    far: float | None = None   # belt-plane X of the opposite (far) mask edge: always a top-face edge


def reference_x(poly_uv: np.ndarray, H: np.ndarray, foot_x: float, size: tuple[int, int],
                margin_m: float = 0.02, border_px: float = 2.0) -> RefPoint:
    if poly_uv is None or len(poly_uv) < 3:
        return RefPoint(None, 0, "no mask")
    W, Hh = size
    u, v = poly_uv[:, 0], poly_uv[:, 1]
    if u.min() <= border_px or v.min() <= border_px or u.max() >= W - 1 - border_px or v.max() >= Hh - 1 - border_px:
        return RefPoint(None, 0, "cut by image border")
    X = to_belt(H, poly_uv)[:, 0]
    if X.min() > foot_x + margin_m:
        return RefPoint(float(X.min()), +1, far=float(X.max()))
    if X.max() < foot_x - margin_m:
        return RefPoint(float(X.max()), -1, far=float(X.min()))
    return RefPoint(None, 0, "straddles camera foot point")


def belt_extent(poly_uv: np.ndarray, H: np.ndarray) -> tuple[float, float, float, float] | None:
    """(x_min, x_max, y_min, y_max) of a mask mapped onto the belt plane, or None for an empty mask."""
    if poly_uv is None or len(poly_uv) < 3:
        return None
    xy = to_belt(H, poly_uv)
    return float(xy[:, 0].min()), float(xy[:, 0].max()), float(xy[:, 1].min()), float(xy[:, 1].max())


def near_side_hidden(ref: RefPoint, own: tuple, others: list, gap_m: float) -> bool:
    """True if another mask covers, or comes within gap_m of, this carton's near edge from the camera side."""
    for o in others:
        if o is None or o[3] <= own[2] or o[2] >= own[3]:          # no overlap across the belt
            continue
        if ref.side > 0 and o[0] < ref.x and o[1] >= ref.x - gap_m:
            return True
        if ref.side < 0 and o[1] > ref.x and o[0] <= ref.x + gap_m:
            return True
    return False


def reference_points(polys: list, H: np.ndarray, foot_x: float, size: tuple[int, int], margin_m: float = 0.02,
                     gap_m: float | None = 0.02) -> list[RefPoint]:
    """reference_x for every mask of one frame, with the hidden-side-face check against the others
    (gap_m None turns that check off)."""
    refs = [reference_x(p, H, foot_x, size, margin_m) for p in polys]
    if gap_m is None:
        return refs
    ext = [belt_extent(p, H) for p in polys]
    for k, r in enumerate(refs):
        if r.x is not None and near_side_hidden(r, ext[k], ext[:k] + ext[k + 1:], gap_m):
            refs[k] = RefPoint(None, 0, "side face hidden by a neighbour")
    return refs


def fit_slope(t: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Least-squares slope (m/s) and RMS residual (m)."""
    A = np.c_[t - t.mean(), np.ones_like(t)]
    (b, a), *_ = np.linalg.lstsq(A, x, rcond=None)
    res = x - (A @ [b, a])
    return float(b), float(np.sqrt(np.mean(res ** 2)))


@dataclass
class SpeedReading:
    speed_mps: float | None
    status: str                # ok | no reading: <why>
    n: int = 0
    span_s: float = 0.0
    rms_mm: float | None = None


class CartonSpeed:
    """Per-track speed over a sliding window. Feed every frame; read `reading(track_id, frame)`.
    The fill check expects `min_fill` of window_s * fps samples, so a stream that drops more than half
    its frames gives no carton readings rather than readings from too few samples.

    camera_height_m and min_carton_height_m switch on the side-face check (see module notes);
    leave min_carton_height_m None to turn it off.
    """

    def __init__(self, fps: float, window_s: float = 1.0, min_span_s: float = 0.5, min_fill: float = 0.5,
                 max_rms_mm: float = 4.0, camera_height_m: float | None = None,
                 min_carton_height_m: float | None = None):
        self.fps, self.win = fps, window_s
        self.min_span, self.min_fill, self.max_rms = min_span_s, min_fill, max_rms_mm / 1000
        self.min_ratio = None
        if camera_height_m and min_carton_height_m:
            k_min = camera_height_m / (camera_height_m - min_carton_height_m)
            self.min_ratio = 1 + (k_min - 1) / 2
        self.hist: dict[int, deque] = defaultdict(deque)

    def update(self, frame: int, track_id: int, ref: RefPoint, t: float | None = None) -> None:
        """t: the frame's time in seconds. Give it when frames can be skipped (a live stream);
        without it the time is frame / fps."""
        ts = frame / self.fps if t is None else t
        h = self.hist[track_id]
        if ref.x is not None:
            h.append((ts, ref.x, ref.side, ref.far))
        while h and h[0][0] < ts - self.win:
            h.popleft()

    def reading(self, track_id: int, frame: int, t: float | None = None) -> SpeedReading:
        ts = frame / self.fps if t is None else t
        h = [s for s in self.hist.get(track_id, ()) if s[0] >= ts - self.win]
        if not h:
            return SpeedReading(None, "no reading: no samples")
        side = h[-1][2]
        h = [s for s in h if s[2] == side]                       # same reference edge only
        t = np.array([s[0] for s in h]); x = np.array([s[1] for s in h])
        span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        if span < self.min_span or len(t) < self.min_fill * self.win * self.fps:
            return SpeedReading(None, "no reading: too few samples", len(t), span)
        v, rms = fit_slope(t, x)
        if rms > self.max_rms:
            return SpeedReading(None, "no reading: noisy fit", len(t), span, rms * 1000)
        if self.min_ratio is not None and h[0][3] is not None:
            vf, _ = fit_slope(t, np.array([s[3] for s in h]))
            if abs(v) > 0.02 and vf / v < self.min_ratio:      # (near standstill the ratio means nothing)
                return SpeedReading(None, "no reading: side face not in mask", len(t), span, rms * 1000)
        return SpeedReading(v, "ok", len(t), span, rms * 1000)
