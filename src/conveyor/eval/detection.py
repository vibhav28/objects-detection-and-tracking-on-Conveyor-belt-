"""Detector metrics that Ultralytics' val does not give: recall on TOUCHING cartons and merge errors.

A pair of ground-truth cartons is "touching" when their masks, each grown by `touch_px`, overlap.
A carton is found when a prediction of the same class matches it one-to-one with IoU >= iou_thr
(greedy by confidence, the same rule as COCO). A "merge" is one prediction that covers two cartons of a
touching pair (intersection-over-GT-area >= merge_ioa for both): exactly the failure that breaks counting.
"""
from __future__ import annotations
import cv2
import numpy as np


def polygons_to_masks(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    """Normalised polygons (each (K,2) in [0,1]) -> bool masks (N,h,w)."""
    out = np.zeros((len(polys), h, w), np.uint8)
    for i, p in enumerate(polys):
        cv2.fillPoly(out[i], [np.round(np.asarray(p) * [w, h]).astype(np.int32)], 1)
    return out.astype(bool)


def touching_pairs(masks: np.ndarray, touch_px: int) -> list[tuple[int, int]]:
    if len(masks) < 2:
        return []
    k = np.ones((2 * touch_px + 1, 2 * touch_px + 1), np.uint8)
    grown = np.stack([cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in masks])
    return [(i, j) for i in range(len(masks)) for j in range(i + 1, len(masks)) if (grown[i] & grown[j]).any()]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mask IoU between bool masks a (N,h,w) and b (M,h,w)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    A = a.reshape(len(a), -1).astype(np.float32); B = b.reshape(len(b), -1).astype(np.float32)
    inter = A @ B.T
    return inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter + 1e-9)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def greedy_match(iou: np.ndarray, conf: np.ndarray, iou_thr: float) -> np.ndarray:
    """For each GT row, the index of its matched prediction column, or -1. Predictions taken by confidence."""
    gt_match = np.full(iou.shape[0], -1)
    for p in np.argsort(-np.asarray(conf), kind="stable"):
        if iou.shape[0] == 0:
            break
        cand = np.where(gt_match == -1, iou[:, p], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            gt_match[g] = p
    return gt_match


def ioa_gt(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Fraction of each GT mask covered by each prediction: (N,M)."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)))
    G = gt.reshape(len(gt), -1).astype(np.float32); P = pred.reshape(len(pred), -1).astype(np.float32)
    return (G @ P.T) / (G.sum(1)[:, None] + 1e-9)


def merges(pairs: list[tuple[int, int]], cover: np.ndarray, merge_ioa: float) -> int:
    """Touching pairs that a single prediction covers (both members >= merge_ioa)."""
    if cover.size == 0:
        return 0
    return sum(1 for i, j in pairs if ((cover[i] >= merge_ioa) & (cover[j] >= merge_ioa)).any())


def touching_stats(gt_masks: np.ndarray, pred_masks: np.ndarray, pred_conf: np.ndarray,
                   touch_px: int, iou_thr: float, merge_ioa: float) -> dict:
    """Per-image counts: all GT, found GT, touching GT, found touching GT, pairs, pairs fully found, merges."""
    pairs = touching_pairs(gt_masks, touch_px)
    m = greedy_match(iou_matrix(gt_masks, pred_masks), pred_conf, iou_thr)
    touch = sorted({i for p in pairs for i in p})
    return {"gt": len(gt_masks), "found": int((m >= 0).sum()),
            "touch_gt": len(touch), "touch_found": int(sum(m[i] >= 0 for i in touch)),
            "pairs": len(pairs), "pairs_found": int(sum(m[i] >= 0 and m[j] >= 0 for i, j in pairs)),
            "merges": merges(pairs, ioa_gt(gt_masks, pred_masks), merge_ioa)}


def box_ioa_gt(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Fraction of each GT box (N,4 xyxy) covered by each predicted box (M,4)."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)))
    g, p = np.asarray(gt, float)[:, None], np.asarray(pred, float)[None]
    iw = np.clip(np.minimum(g[..., 2], p[..., 2]) - np.maximum(g[..., 0], p[..., 0]), 0, None)
    ih = np.clip(np.minimum(g[..., 3], p[..., 3]) - np.maximum(g[..., 1], p[..., 1]), 0, None)
    return iw * ih / ((g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1]) + 1e-9)
