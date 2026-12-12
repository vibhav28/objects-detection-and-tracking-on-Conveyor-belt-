"""Quality checks for a recorded belt clip, run before any labelling.

The checks target the Task 7 risks that start at the camera: dropped frames / variable frame rate
(break speed maths), low frame rate (breaks tracking overlap), motion blur and exposure.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import cv2
import numpy as np

# thresholds are starting points; every flag reports the measured value so they can be tuned
MIN_FPS = 15.0
MIN_SECONDS = 20.0
GAP_FACTOR = 1.5          # a frame interval > 1.5x the median counts as a dropped-frame gap
VFR_CV = 0.05             # spread of frame intervals (std/median) above this = variable frame rate
BLUR_LAPVAR = 50.0        # median Laplacian variance below this = probably blurred (check by eye)
DARK, BRIGHT = 40.0, 215.0


@dataclass
class TimestampStats:
    n: int
    median_dt_ms: float
    cv: float
    gaps: int
    max_gap_ms: float
    monotonic: bool


def analyse_timestamps(ts_ms: list[float] | np.ndarray) -> TimestampStats:
    """Frame-interval statistics from per-frame timestamps (ms)."""
    ts = np.asarray(ts_ms, dtype=float)
    if ts.size < 3:
        raise ValueError("need at least 3 timestamps")
    dt = np.diff(ts)
    med = float(np.median(dt))
    if med <= 0:
        raise ValueError("timestamps do not advance")
    return TimestampStats(n=int(ts.size), median_dt_ms=round(med, 3), cv=round(float(np.std(dt) / med), 4),
                          gaps=int(np.sum(dt > GAP_FACTOR * med)), max_gap_ms=round(float(dt.max()), 3),
                          monotonic=bool(np.all(dt > 0)))


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian on a 640-px-wide copy (higher = sharper)."""
    h, w = gray.shape
    if w > 640:
        gray = cv2.resize(gray, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class ClipReport:
    file: str
    width: int
    height: int
    fps_nominal: float
    frames_read: int
    seconds: float
    timestamps: dict
    sharpness_median: float
    brightness_median: float
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check_clip(path: str | Path, sample_every: int = 5) -> ClipReport:
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path} (codec not supported by this OpenCV build?)")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ts, sharp, bright, i = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        if i % sample_every == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp.append(sharpness(g)); bright.append(float(g.mean()))
        i += 1
    cap.release()
    if i < 3:
        raise IOError(f"{path}: only {i} frames could be read")
    st = analyse_timestamps(ts)
    seconds = (ts[-1] - ts[0]) / 1000 + st.median_dt_ms / 1000
    rep = ClipReport(str(path), w, h, round(fps, 3), i, round(seconds, 2), asdict(st),
                     round(float(np.median(sharp)), 1), round(float(np.median(bright)), 1))
    eff_fps = 1000 / st.median_dt_ms
    if eff_fps < MIN_FPS - 0.5: rep.flags.append(f"low_fps: {eff_fps:.1f} < {MIN_FPS}")
    if seconds < MIN_SECONDS: rep.flags.append(f"short: {seconds:.1f} s < {MIN_SECONDS}")
    if not st.monotonic: rep.flags.append("timestamps_not_increasing")
    if st.cv > VFR_CV: rep.flags.append(f"variable_frame_rate: interval spread {st.cv:.3f} > {VFR_CV} (use real timestamps, never frame count / fps)")
    if st.gaps: rep.flags.append(f"dropped_frame_gaps: {st.gaps} (longest {st.max_gap_ms:.0f} ms)")
    if rep.sharpness_median < BLUR_LAPVAR: rep.flags.append(f"possibly_blurred: sharpness {rep.sharpness_median} < {BLUR_LAPVAR} (check by eye)")
    if rep.brightness_median < DARK: rep.flags.append(f"dark: {rep.brightness_median}")
    if rep.brightness_median > BRIGHT: rep.flags.append(f"overexposed: {rep.brightness_median}")
    return rep
