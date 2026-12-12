import numpy as np
import pytest

from conveyor.eval.mot import Frame, box_iou, evaluate, score_counts
from conveyor.track.counter import LineCounter, box_points


def vline(x=100.0, db=5.0):
    return LineCounter((x, 0), (x, 200), forward=(x + 50, 100), dead_band_px=db)


# ---------- line counter ----------

def test_counts_once_when_crossing():
    c = vline()
    for f, x in enumerate([60, 80, 99, 101, 120, 150]):
        c.update(f, [7], [[x, 50]])
    assert c.count == 1 and c.events[0].frame == 4 and c.events[0].track_id == 7


def test_jitter_inside_dead_band_never_counts_twice():
    c = vline(db=5)
    xs = [80, 97, 103, 98, 104, 99, 106, 98, 107, 120]   # wobbles across the line
    for f, x in enumerate(xs):
        c.update(f, [1], [[x, 50]])
    assert c.count == 1


def test_backwards_motion_after_count_does_not_recount():
    c = vline()
    for f, x in enumerate([50, 150, 50, 150]):
        c.update(f, [1], [[x, 50]])
    assert c.count == 1


def test_new_id_after_line_is_not_counted():
    """An ID switch after the carton has crossed must not create a second count."""
    c = vline()
    for f, x in enumerate([50, 90, 120]):
        c.update(f, [1], [[x, 50]])
    for f, x in enumerate([130, 160], start=3):
        c.update(f, [2], [[x, 50]])          # same carton, new ID, already past the line
    assert c.count == 1


def test_id_switch_before_line_counts_once():
    c = vline()
    c.update(0, [1], [[40, 50]])
    c.update(1, [2], [[60, 50]])             # ID 1 lost, carton gets ID 2 before the line
    c.update(2, [2], [[140, 50]])
    assert c.count == 1 and c.events[0].track_id == 2


def test_direction_comes_from_forward_point():
    c = LineCounter((100, 0), (100, 200), forward=(0, 100), dead_band_px=5)   # belt moves left
    for f, x in enumerate([150, 120, 80, 50]):
        c.update(f, [1], [[x, 50]])
    assert c.count == 1
    c2 = vline()
    for f, x in enumerate([150, 120, 80, 50]):
        c2.update(f, [1], [[x, 50]])
    assert c2.count == 0


def test_slanted_line_and_two_tracks():
    c = LineCounter((0, 0), (200, 200), forward=(200, 0), dead_band_px=3)   # forward = upper right
    c.update(0, [1, 2], [[20, 80], [50, 150]])
    c.update(1, [1, 2], [[80, 20], [150, 50]])
    assert c.count == 2


def test_points_beside_the_segment_are_ignored():
    c = vline()                                   # segment from y=0 to y=200
    for f, x in enumerate([50, 150]):
        c.update(f, [1, 2], [[x, 100], [x, 400]])  # track 2 passes below the segment's end
    assert c.count == 1 and c.events[0].track_id == 1
    m = LineCounter((100, 0), (100, 200), forward=(150, 100), dead_band_px=5, margin_px=250)
    for f, x in enumerate([50, 150]):
        m.update(f, [2], [[x, 400]])                # inside the margin
    assert m.count == 1


def test_bad_line_rejected():
    with pytest.raises(ValueError):
        LineCounter((1, 1), (1, 1), forward=(5, 5))
    with pytest.raises(ValueError):
        LineCounter((0, 0), (10, 0), forward=(5, 0))


def test_box_points():
    b = np.array([[0, 0, 10, 20]])
    assert box_points(b).tolist() == [[5, 10]] and box_points(b, "bottom").tolist() == [[5, 20]]


# ---------- MOT metrics ----------

def F(gids, gboxes, pids, pboxes, ign=None):
    g = np.array(gids); return Frame(g, np.array(gboxes, float).reshape(-1, 4),
                                     np.zeros(len(g), bool) if ign is None else np.array(ign),
                                     np.array(pids), np.array(pboxes, float).reshape(-1, 4))


A = [0, 0, 10, 10]; B = [50, 0, 60, 10]


def test_perfect_tracking():
    r = evaluate([F([1, 2], [A, B], [7, 8], [A, B]) for _ in range(5)])
    assert r["mota"] == 1 and r["idf1"] == 1 and r["idsw"] == 0 and r["track_to_gt"] == {7: 1, 8: 2}


def test_one_id_switch_halfway():
    """10 frames, track ID changes from 7 to 9 after frame 5: 1 IDSW, IDF1 = 2*5/(10+10)."""
    frames = [F([1], [A], [7 if t < 5 else 9], [A]) for t in range(10)]
    r = evaluate(frames)
    assert r["idsw"] == 1 and r["mota"] == pytest.approx(0.9) and r["idf1"] == pytest.approx(0.5)


def test_swap_between_two_cartons():
    """Two tracks exchange cartons after 4 of 8 frames: 2 switches; best mapping keeps half of each."""
    frames = [F([1, 2], [A, B], [7, 8], [A, B]) for _ in range(4)] + [F([1, 2], [A, B], [8, 7], [A, B]) for _ in range(4)]
    r = evaluate(frames)
    assert r["idsw"] == 2 and r["idf1"] == pytest.approx(0.5)


def test_misses_and_false_positives():
    frames = [F([1], [A], [], []), F([1], [A], [7], [A]), F([], [], [8], [B])]
    r = evaluate(frames)
    assert (r["fn"], r["fp"], r["tp"]) == (1, 1, 1)
    assert r["mota"] == pytest.approx(1 - 2 / 2)
    assert r["idf1"] == pytest.approx(2 * 1 / (2 + 2))


def test_gap_then_same_id_is_not_a_switch():
    frames = [F([1], [A], [7], [A]), F([1], [A], [], []), F([1], [A], [7], [A])]
    assert evaluate(frames)["idsw"] == 0


def test_ignore_region_removes_prediction():
    """A box on a half-visible carton (ignore) is neither a hit nor a false positive."""
    r = evaluate([F([1, 2], [A, B], [7, 8], [A, B], ign=[False, True])])
    assert (r["gt_boxes"], r["pred_boxes"], r["fp"], r["idf1"]) == (1, 1, 0, 1)


def test_low_iou_is_not_a_match():
    shifted = [6, 0, 16, 10]          # IoU = 4*10 / (200-40) = 0.25
    assert box_iou([A], [shifted])[0, 0] == pytest.approx(0.25)
    r = evaluate([F([1], [A], [7], [shifted])])
    assert r["tp"] == 0 and r["fp"] == 1 and r["fn"] == 1


def test_score_counts():
    t2g = {7: 1, 8: 2, 9: 1, 10: 5}
    ev = [(3, 7), (5, 8), (9, 9), (11, 10)]
    r = score_counts(ev, t2g, should_count={1, 2, 3})
    assert (r["correct"], r["double"], r["false"], r["missed"]) == (2, 1, 1, 1)
    assert r["count_error"] == pytest.approx(1 / 3)


def test_matches_official_trackeval():
    """conveyor.eval.mot must agree with TrackEval (commit 12c8791) on a mixed case."""
    pytest.importorskip("trackeval")
    from conveyor.eval.trackeval_bridge import trackeval_scores
    C = [100, 0, 110, 10]
    frames = ([F([1, 2], [A, B], [7, 8], [A, B]) for _ in range(4)]
              + [F([1, 2, 3], [A, B, C], [8, 7], [A, B], ign=[False, False, True]) for _ in range(3)]
              + [F([1], [A], [9, 5], [A, C]), F([1, 2], [A, B], [], [])])
    mine, te = evaluate(frames), trackeval_scores(frames)
    assert mine["idf1"] == pytest.approx(te["IDF1"]) and mine["mota"] == pytest.approx(te["MOTA"])
    assert mine["idsw"] == te["IDSW"]
