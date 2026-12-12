"""Score tracks with the official TrackEval metrics (HOTA, CLEAR, Identity), fed in memory.

TrackEval (github.com/JonathonLuiten/TrackEval, commit 12c8791, MIT) is used to cross-check
conveyor.eval.mot. Ignore regions are removed first with the same rule (drop_ignored), so both see
identical input. TrackEval still uses np.float / np.int, which NumPy 2 removed; the aliases are
restored before import. No TrackEval source is modified.
"""
from __future__ import annotations
import numpy as np

for _a, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _a):
        setattr(np, _a, _t)

from trackeval.metrics import CLEAR, HOTA, Identity   # noqa: E402

from conveyor.eval.mot import Frame, box_iou, drop_ignored   # noqa: E402


def to_trackeval(frames: list[Frame], thr: float = 0.5) -> dict:
    frames = [drop_ignored(f, thr) for f in frames]
    gmap = {g: k for k, g in enumerate(sorted({int(x) for f in frames for x in f.gt_ids}))}
    pmap = {p: k for k, p in enumerate(sorted({int(x) for f in frames for x in f.pr_ids}))}
    gt_ids = [np.array([gmap[int(x)] for x in f.gt_ids], int) for f in frames]
    tr_ids = [np.array([pmap[int(x)] for x in f.pr_ids], int) for f in frames]
    sim = [box_iou(f.gt_boxes, f.pr_boxes) for f in frames]
    return {"num_timesteps": len(frames), "num_gt_ids": len(gmap), "num_tracker_ids": len(pmap),
            "num_gt_dets": int(sum(len(g) for g in gt_ids)), "num_tracker_dets": int(sum(len(t) for t in tr_ids)),
            "gt_ids": gt_ids, "tracker_ids": tr_ids, "similarity_scores": sim}


def trackeval_scores(frames: list[Frame], thr: float = 0.5) -> dict:
    data = to_trackeval(frames, thr)
    cfg = {"PRINT_CONFIG": False, "THRESHOLD": thr}
    h = HOTA().eval_sequence(data)
    c = CLEAR(cfg).eval_sequence(data)
    i = Identity(cfg).eval_sequence(data)
    return {"HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])), "AssA": float(np.mean(h["AssA"])),
            "MOTA": float(c["MOTA"]), "IDSW": int(c["IDSW"]), "CLR_FN": int(c["CLR_FN"]), "CLR_FP": int(c["CLR_FP"]),
            "IDF1": float(i["IDF1"]), "IDTP": int(i["IDTP"])}
