"""Pick frames for labelling: one every `every_s` seconds, skipping near-duplicates.

A stopped or empty belt produces hundreds of identical frames; labelling those wastes time and
over-weights one scene. Frames are named <clip_id>_f<index>.jpg so the clip is always recoverable
(needed for the clip-level split).
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np


def thumb(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def is_new(t: np.ndarray, kept: list[np.ndarray], min_diff: float) -> bool:
    """True if the thumbnail differs from every recently kept one by > min_diff grey levels (mean abs)."""
    return all(float(np.mean(np.abs(t - k))) > min_diff for k in kept[-5:])


def sample_frames(video: str | Path, out_dir: str | Path, clip_id: str,
                  every_s: float = 0.5, min_diff: float = 4.0, limit: int | None = None) -> list[Path]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    kept_thumbs: list[np.ndarray] = []; written: list[Path] = []
    next_t, idx = 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0     # real timestamp, not idx / fps
        if t + 1e-6 >= next_t:
            next_t = t + every_s
            th = thumb(frame)
            if is_new(th, kept_thumbs, min_diff):
                p = out / f"{clip_id}_f{idx:06d}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                kept_thumbs.append(th); written.append(p)
                if limit and len(written) >= limit:
                    break
        idx += 1
    cap.release()
    return written
