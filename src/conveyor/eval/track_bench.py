"""Score one tracker configuration on one synthetic clip (shared by tools/eval_tracking.py and tools/tune_tracker.py)."""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

from conveyor.eval.mot import Frame, evaluate, score_counts
from conveyor.track.counter import LineCounter, box_points
from conveyor.track.detect_track import Detector, cache_detections, load_cache, make_tracker, replay


class Clip:
    def __init__(self, clip_dir: Path, min_visible_frac: float):
        self.dir = clip_dir; self.id = clip_dir.name
        self.gt = json.loads((clip_dir / "gt.json").read_text())
        self.fps = self.gt["fps"]; self.shape = (self.gt["size"][1], self.gt["size"][0])
        self.should_count = {c["id"] for c in self.gt["crossings"]}
        self.boxes = defaultdict(list)
        for r in csv.DictReader(open(clip_dir / "objects.csv")):
            self.boxes[int(r["frame"])].append((int(r["id"]), [float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")],
                                                float(r["visible_frac"]) < min_visible_frac))

    def count_line(self):
        """Image end points of the ground-truth count line, and a point downstream of it."""
        H = np.array(self.gt["H_belt_to_image"]); x = self.gt["count_line_x_m"]; hw = self.gt["belt"]["width_m"] / 2
        proj = lambda X, Y: tuple((H @ [X, Y, 1])[:2] / (H @ [X, Y, 1])[2])
        return proj(x, -hw), proj(x, hw), proj(x + 0.3, 0.0)

    def gt_frame(self, i: int, ids, boxes) -> Frame:
        g = self.boxes.get(i, [])
        return Frame(np.array([x[0] for x in g], int), np.array([x[1] for x in g], float).reshape(-1, 4),
                     np.array([x[2] for x in g], bool), ids, boxes)


def cached_dets(clip: Clip, cache_dir: Path, det_cfg: dict, detector_holder: dict, recache=False):
    path = cache_dir / f"{clip.id}.npz"
    if recache or not path.exists():
        if "det" not in detector_holder:
            detector_holder["det"] = Detector(det_cfg["weights"], det_cfg["imgsz"], det_cfg["conf"], det_cfg["device"], det_cfg["classes"])
        cache_detections(clip.dir / "video.mp4", detector_holder["det"], path)
    return load_cache(path)[0]


def run(clip: Clip, dets, targs, counter_cfg: dict, det_conf: float, iou: float, trackeval: bool = False) -> dict:
    tracker = make_tracker(targs)
    need_img = getattr(targs, "gmc_method", "none") not in (None, "none")
    p1, p2, fwd = clip.count_line()
    counter = LineCounter(p1, p2, fwd, counter_cfg["dead_band_px"])
    frames, t_trk = [], []
    for i, tr, dt in replay(clip.dir / "video.mp4", dets, tracker, det_conf, need_img, clip.shape):
        t_trk.append(dt)
        ids = tr[:, 4].astype(int); boxes = tr[:, :4]
        counter.update(i, ids, box_points(boxes, counter_cfg["point"]))
        frames.append(clip.gt_frame(i, ids, boxes))
    m = evaluate(frames, iou)
    te = {}
    if trackeval:                       # official metrics on the same frames, as a cross-check
        from conveyor.eval.trackeval_bridge import trackeval_scores
        te = {f"te_{k}": v for k, v in trackeval_scores(frames, iou).items()}
    cnt = score_counts([(e.frame, e.track_id) for e in counter.events], m.pop("track_to_gt"), clip.should_count)
    r4 = lambda v: round(v, 4) if isinstance(v, float) else v
    return {"clip": clip.id, "frames": len(frames), "track_buffer": targs.track_buffer,
            **{k: r4(v) for k, v in m.items()},
            **{f"count_{k}": r4(v) for k, v in cnt.items() if k != "events"},
            **{k: r4(v) for k, v in te.items()},
            "tracker_ms": round(1000 * float(np.mean(t_trk)), 3), "count_events": cnt["events"]}
