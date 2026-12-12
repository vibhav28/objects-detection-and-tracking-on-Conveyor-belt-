"""Detector + tracker, one frame at a time, with the tracker built from a YAML file.

Ultralytics' `model.track()` hides the tracker. Building it ourselves lets the same code:
  * run live (detect each frame, then track), and
  * replay cached detections through any tracker, so trackers are compared on identical input
    and the tracker's own time per frame can be measured.

`track_buffer` in the YAML is in frames, which depends on the video. The config gives it in seconds
(`track_buffer_s`) and it's converted here with the clip's real FPS.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import yaml

DET_COLS = 6  # x1 y1 x2 y2 conf cls


def tracker_args(spec: dict, root: Path, fps: float, track_buffer_s: float | None) -> SimpleNamespace:
    """spec = {base: path or 'ultralytics:<name>.yaml', **overrides}."""
    spec = dict(spec)
    base = spec.pop("base")
    if base.startswith("ultralytics:"):
        import ultralytics
        path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / base.split(":", 1)[1]
    else:
        path = root / base
    args = yaml.safe_load(path.read_text())
    args.update(spec)
    if track_buffer_s is not None:
        args["track_buffer"] = max(1, int(round(track_buffer_s * fps)))
    args["base_file"] = str(path)
    return SimpleNamespace(**args)


def make_tracker(args: SimpleNamespace):
    from ultralytics.trackers.track import TRACKER_MAP
    if args.tracker_type not in TRACKER_MAP:
        raise ValueError(f"unknown tracker_type {args.tracker_type!r}")
    if getattr(args, "with_reid", False):
        raise ValueError("ReID is off by design (identical cartons); set with_reid: False")
    return TRACKER_MAP[args.tracker_type](args=args)


def as_boxes(det: np.ndarray, shape: tuple[int, int]):
    from ultralytics.engine.results import Boxes
    return Boxes(np.asarray(det, np.float32).reshape(-1, DET_COLS), shape)


def pick_device(device: str) -> str:
    """'auto' -> 'cuda' if an NVIDIA GPU is there, else 'mps' (Apple GPU), else 'cpu'. Anything else as given."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    def __init__(self, weights: str, imgsz: int, conf: float, device: str, classes: list[int] | None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = pick_device(device)
        self.kw = dict(imgsz=imgsz, conf=conf, device=self.device, classes=classes, verbose=False)

    def __call__(self, frame: np.ndarray):
        """Returns (det (N,6) array, ultralytics Results) for one BGR frame."""
        r = self.model.predict(frame, **self.kw)[0]
        return r.boxes.data.cpu().numpy()[:, :DET_COLS], r


def cache_detections(video: Path, det: Detector, out: Path, masks: bool = False) -> Path:
    """Run the detector on every frame and save all boxes to one .npz (frame index column first).

    With masks=True the mask outlines (image pixels, one polygon per box, same order) are saved too.
    """
    cap = cv2.VideoCapture(str(video)); rows = []; polys = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d, r = det(f)
        rows.append(np.c_[np.full(len(d), i), d]); i += 1
        if masks:
            xy = r.masks.xy if r.masks is not None else []
            polys.extend(np.asarray(p, np.float32) for p in xy)
            polys.extend(np.zeros((0, 2), np.float32) for _ in range(len(d) - len(xy)))
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if masks:
        extra["polys"] = np.empty(len(polys), object); extra["polys"][:] = polys
    np.savez_compressed(out, det=np.concatenate(rows) if rows else np.zeros((0, DET_COLS + 1)), n_frames=i, **extra)
    return out


def load_cache(path: Path, masks: bool = False):
    """Per-frame detections (list of (N,6) arrays) and the frame count; with masks=True also the
    per-frame lists of mask polygons, in the same order as the boxes."""
    z = np.load(path, allow_pickle=masks)          # our own cache files only
    d, n = z["det"], int(z["n_frames"])
    sel = [np.flatnonzero(d[:, 0] == i) for i in range(n)]
    per = [d[s_, 1:] for s_ in sel]
    if not masks:
        return per, n
    if "polys" not in z.files:
        raise ValueError(f"{path} has no masks; rebuild it with masks=True")
    P = z["polys"]
    return per, n, [[P[j] for j in s_] for s_ in sel]


def replay(video: Path, dets: list[np.ndarray], tracker, conf_min: float, need_frames: bool, shape: tuple[int, int]):
    """Feed cached detections through `tracker`, frame by frame. shape = (h, w) of the video.

    Yields (frame_index, tracks (M,8) [x1 y1 x2 y2 id score cls idx], tracker_seconds).
    Frames are decoded only if the tracker needs them (camera-motion compensation).
    """
    cap = cv2.VideoCapture(str(video)) if need_frames else None
    for i, d in enumerate(dets):
        img = None
        if cap is not None:
            ok, img = cap.read()
            if not ok:
                break
        boxes = as_boxes(d[d[:, 4] >= conf_min], shape)
        t0 = time.perf_counter()
        tr = tracker.update(boxes, img)
        dt = time.perf_counter() - t0
        tr = np.asarray(tr, float)
        yield i, (tr.reshape(-1, 8) if tr.size else np.zeros((0, 8))), dt
    if cap is not None:
        cap.release()
