import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.eval.detection import (polygons_to_masks, touching_pairs, iou_matrix, box_iou_matrix,
                                     greedy_match, merges, ioa_gt, touching_stats)


def rect(h, w, x1, y1, x2, y2):
    m = np.zeros((h, w), bool); m[y1:y2, x1:x2] = True; return m


def test_polygons_to_masks_area():
    m = polygons_to_masks([np.array([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]])], 100, 100)
    assert m.shape == (1, 100, 100) and abs(m.sum() - 41 * 41) < 100


def test_touching_pairs_by_gap():
    a, b, c = rect(50, 100, 0, 0, 20, 20), rect(50, 100, 21, 0, 40, 20), rect(50, 100, 70, 0, 90, 20)
    assert touching_pairs(np.stack([a, b, c]), 2) == [(0, 1)]           # 1 px gap = touching, 30 px = not
    assert touching_pairs(np.stack([a, c]), 2) == []


def test_iou_matrices():
    a = np.stack([rect(10, 10, 0, 0, 4, 4)]); b = np.stack([rect(10, 10, 2, 0, 6, 4), rect(10, 10, 0, 0, 4, 4)])
    assert np.allclose(iou_matrix(a, b), [[8 / 24, 1.0]])
    assert np.allclose(box_iou_matrix([[0, 0, 4, 4]], [[2, 0, 6, 4], [0, 0, 4, 4]]), [[8 / 24, 1.0]])


def test_greedy_match_one_to_one_by_confidence():
    iou = np.array([[0.9, 0.6], [0.0, 0.55]])
    assert greedy_match(iou, np.array([0.5, 0.9]), 0.5).tolist() == [1, -1]   # high-conf pred takes GT 0 first
    assert greedy_match(iou, np.array([0.9, 0.5]), 0.5).tolist() == [0, 1]
    assert greedy_match(np.zeros((0, 2)), np.array([0.9, 0.5]), 0.5).tolist() == []


def test_merge_detected_when_one_prediction_covers_a_pair():
    a, b = rect(40, 80, 0, 0, 20, 20), rect(40, 80, 20, 0, 40, 20)
    merged = rect(40, 80, 0, 0, 40, 20)
    s = touching_stats(np.stack([a, b]), np.stack([merged]), np.array([0.9]), 2, 0.5, 0.5)
    assert s["pairs"] == 1 and s["merges"] == 1 and s["touch_found"] == 1  # IoU(merged, a) = 0.5 -> one match only
    s = touching_stats(np.stack([a, b]), np.stack([a, b]), np.array([0.9, 0.8]), 2, 0.5, 0.5)
    assert s == {"gt": 2, "found": 2, "touch_gt": 2, "touch_found": 2, "pairs": 1, "pairs_found": 1, "merges": 0}


def test_empty_predictions():
    a, b = rect(40, 80, 0, 0, 20, 20), rect(40, 80, 20, 0, 40, 20)
    s = touching_stats(np.stack([a, b]), np.zeros((0, 40, 80), bool), np.zeros(0), 2, 0.5, 0.5)
    assert s["found"] == 0 and s["merges"] == 0 and s["pairs"] == 1
    assert merges([(0, 1)], ioa_gt(np.stack([a, b]), np.zeros((0, 40, 80), bool)), 0.5) == 0


def test_box_ioa_gt():
    from conveyor.eval.detection import box_ioa_gt
    assert np.allclose(box_ioa_gt([[0, 0, 10, 10], [10, 0, 20, 10]], [[0, 0, 20, 10]]), [[1.0], [1.0]])
    assert np.allclose(box_ioa_gt([[0, 0, 10, 10]], [[5, 0, 20, 10]]), [[0.5]])
