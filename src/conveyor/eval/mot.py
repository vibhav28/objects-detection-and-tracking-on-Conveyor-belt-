"""Tracking metrics: CLEAR-MOT (MOTA, ID switches) and IDF1, plus counting errors per ground-truth carton.

Definitions follow the papers TrackEval implements:
  * CLEAR-MOT (Bernardin & Stiefelhagen 2008): per frame, keep last frame's GT->track match if IoU still
    >= thr, then match the rest with the Hungarian method. IDSW = a GT whose matched track ID differs from
    the last one it had. MOTA = 1 - (FN + FP + IDSW) / GT.
  * IDF1 (Ristani et al. 2016): one global GT-ID <-> track-ID mapping that maximises IDTP, the number of
    frames where the mapped pair overlaps with IoU >= thr. IDF1 = 2 IDTP / (GT boxes + predicted boxes).

Ignore regions, as in MOT17: GT boxes flagged `ignore` (here, cartons mostly outside the frame) are not
scored. A prediction matched to one is dropped, so it is neither a hit nor a false positive.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass

import lap
import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def hungarian_max(score: np.ndarray, min_score: float) -> list[tuple[int, int]]:
    """One-to-one pairs maximising total score, keeping only pairs with score >= min_score."""
    if score.size == 0:
        return []
    cost = np.where(score >= min_score, -score, 0.0)
    if not (score >= min_score).any():
        return []
    _, x, _ = lap.lapjv(cost, extend_cost=True)
    return [(i, j) for i, j in enumerate(x) if j >= 0 and score[i, j] >= min_score]


@dataclass
class Frame:
    gt_ids: np.ndarray            # (G,)
    gt_boxes: np.ndarray          # (G,4) xyxy
    gt_ignore: np.ndarray         # (G,) bool
    pr_ids: np.ndarray            # (P,)
    pr_boxes: np.ndarray          # (P,4)


def drop_ignored(f: Frame, thr: float) -> Frame:
    """Remove ignore GT, and every prediction that the Hungarian match pairs with an ignore GT."""
    keep_pr = np.ones(len(f.pr_ids), bool)
    if f.gt_ignore.any() and len(f.pr_ids):
        for i, j in hungarian_max(box_iou(f.gt_boxes, f.pr_boxes), thr):
            if f.gt_ignore[i]:
                keep_pr[j] = False
    g = ~f.gt_ignore
    return Frame(f.gt_ids[g], f.gt_boxes[g], f.gt_ignore[g], f.pr_ids[keep_pr], f.pr_boxes[keep_pr])


def evaluate(frames: list[Frame], thr: float = 0.5) -> dict:
    n_gt = n_pr = tp = fp = fn = idsw = 0
    last_match: dict = {}          # gt id -> track id it was last matched to
    prev_pair: dict = {}           # gt id -> track id matched in the previous frame
    co = defaultdict(int)          # (gt id, track id) -> frames with IoU >= thr
    gt_len = defaultdict(int); pr_len = defaultdict(int)
    for f in frames:
        f = drop_ignored(f, thr)
        G, P = len(f.gt_ids), len(f.pr_ids)
        n_gt += G; n_pr += P
        for g in f.gt_ids.tolist(): gt_len[g] += 1
        for p in f.pr_ids.tolist(): pr_len[p] += 1
        iou = box_iou(f.gt_boxes, f.pr_boxes)
        for i, j in zip(*np.nonzero(iou >= thr)):
            co[(f.gt_ids[i].item(), f.pr_ids[j].item())] += 1
        # CLEAR: keep last frame's matches if still valid, then Hungarian on the rest
        pairs = []; used_g, used_p = set(), set()
        pid_index = {p: j for j, p in enumerate(f.pr_ids.tolist())}
        for i, g in enumerate(f.gt_ids.tolist()):
            p = prev_pair.get(g)
            j = pid_index.get(p)
            if j is not None and j not in used_p and iou[i, j] >= thr:
                pairs.append((i, j)); used_g.add(i); used_p.add(j)
        rest_g = [i for i in range(G) if i not in used_g]; rest_p = [j for j in range(P) if j not in used_p]
        if rest_g and rest_p:
            sub = iou[np.ix_(rest_g, rest_p)]
            pairs += [(rest_g[a], rest_p[b]) for a, b in hungarian_max(sub, thr)]
        prev_pair = {}
        for i, j in pairs:
            g, p = f.gt_ids[i].item(), f.pr_ids[j].item()
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p; prev_pair[g] = p
        tp += len(pairs); fn += G - len(pairs); fp += P - len(pairs)
    # IDF1: global one-to-one ID mapping maximising co-occurrence
    gids = sorted(gt_len); pids = sorted(pr_len)
    gi = {g: k for k, g in enumerate(gids)}; pi = {p: k for k, p in enumerate(pids)}
    M = np.zeros((len(gids), len(pids)))
    for (g, p), c in co.items():
        M[gi[g], pi[p]] = c
    idtp = int(sum(M[i, j] for i, j in hungarian_max(M, 1)))
    return {
        "gt_boxes": n_gt, "pred_boxes": n_pr, "tp": tp, "fp": fp, "fn": fn, "idsw": idsw,
        "mota": 1 - (fn + fp + idsw) / n_gt if n_gt else None,
        "idtp": idtp, "idfp": n_pr - idtp, "idfn": n_gt - idtp,
        "idf1": 2 * idtp / (n_gt + n_pr) if n_gt + n_pr else None,
        "idp": idtp / n_pr if n_pr else None, "idr": idtp / n_gt if n_gt else None,
        "gt_ids": len(gids), "pred_ids": len(pids),
        "track_to_gt": majority_map(co),
    }


def majority_map(co: dict) -> dict:
    """Each track ID -> the GT ID it overlapped (IoU >= thr) in the most frames."""
    best: dict = {}
    for (g, p), c in co.items():
        if p not in best or c > best[p][1]:
            best[p] = (g, c)
    return {p: g for p, (g, _) in best.items()}


def score_counts(events: list[tuple[int, int]], track_to_gt: dict, should_count: set) -> dict:
    """events = [(frame, track_id)]; should_count = GT ids that really cross the line during the clip.

    correct: first count of a carton that crosses. double: a carton counted again.
    false: a count that maps to no carton, or to one that doesn't cross. missed: crossers never counted.
    """
    seen = set(); correct = double = false = 0; detail = []
    for fr, tid in events:
        g = track_to_gt.get(tid)
        if g is None or g not in should_count:
            false += 1; kind = "false"
        elif g in seen:
            double += 1; kind = "double"
        else:
            seen.add(g); correct += 1; kind = "correct"
        detail.append({"frame": fr, "track": tid, "gt": g, "kind": kind})
    n = len(should_count)
    return {"expected": n, "counted": len(events), "correct": correct, "double": double, "false": false,
            "missed": len(should_count - seen),
            "count_error": abs(len(events) - n) / n if n else None, "events": detail}
