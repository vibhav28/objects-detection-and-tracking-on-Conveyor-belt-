import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyor.data.build_dataset import (assign_blocks, split_frames, min_cross_split_distance, balanced_split,
                                         coco_polygon_to_yolo, check_label_file)

COUNTS = {"train": 14, "val": 3, "test": 3}


def test_assign_blocks_counts_and_determinism():
    a = assign_blocks(20, COUNTS, seed=42)
    assert len(a) == 20 and a.count("val") == 3 and a.count("test") == 3 and a.count("train") == 14
    assert a == assign_blocks(20, COUNTS, seed=42)
    assert a != assign_blocks(20, COUNTS, seed=7)


def test_assign_blocks_scales_and_keeps_val_test():
    a = assign_blocks(5, COUNTS, seed=0)
    assert a.count("val") >= 1 and a.count("test") >= 1 and a.count("train") >= 1


def test_split_never_puts_neighbours_in_different_splits():
    frames = list(range(589))
    assign, blocks = split_frames(frames, 30, COUNTS, gap=5, seed=42)
    assert min_cross_split_distance(assign) > 5
    # every kept frame is in the split of its block
    for f, s in assign.items():
        assert blocks[f // 30] == s


def test_gap_drops_only_lower_priority_side():
    # blocks of 10: train | test  -> train frames 5..9 dropped, test frames all kept
    frames = list(range(20))
    import conveyor.data.build_dataset as bd
    orig = bd.assign_blocks
    bd.assign_blocks = lambda n, c, s: ["train", "test"]
    try:
        assign, _ = split_frames(frames, 10, COUNTS, gap=5, seed=0)
    finally:
        bd.assign_blocks = orig
    assert [f for f in frames if f not in assign] == [5, 6, 7, 8, 9]
    assert all(assign[f] == "test" for f in range(10, 20))


def test_split_handles_sparse_indices():
    frames = [0, 3, 50, 51, 200, 588]
    assign, _ = split_frames(frames, 30, COUNTS, gap=5, seed=1)
    assert set(assign) <= set(frames)


def test_coco_polygon_largest_part_normalised():
    small = [0, 0, 10, 0, 10, 10]
    big = [0, 0, 100, 0, 100, 50, 0, 50]
    out = coco_polygon_to_yolo([small, big], w=200, h=100)
    assert out == [0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5]


def test_coco_polygon_rejects_rle_and_degenerate():
    assert coco_polygon_to_yolo({"counts": "abc", "size": [10, 10]}, 10, 10) is None
    assert coco_polygon_to_yolo([[1, 2, 3, 4]], 10, 10) is None


def test_coco_polygon_clips_to_unit_range():
    out = coco_polygon_to_yolo([[-5, -5, 120, 0, 120, 120]], 100, 100)
    assert min(out) >= 0.0 and max(out) <= 1.0


def test_check_label_file(tmp_path):
    good = tmp_path / "g.txt"; good.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n\n")
    assert check_label_file(good, 3) == []
    bad = tmp_path / "b.txt"
    bad.write_text("5 0.1 0.1 0.2 0.1 0.2 0.2\n0 0.1 0.2 0.3 0.4\n1 0.1 0.1 1.2 0.1 0.2 0.2\n")
    errs = check_label_file(bad, 3)
    assert len(errs) == 3


def test_balanced_split_gives_val_test_their_share_of_objects():
    frames = list(range(600))
    # objects packed into a few stretches of the video, like the real data
    weights = {f: (5 if (f // 30) in (2, 3, 4, 13, 14, 15) else 0) for f in frames}
    a1, _, info = balanced_split(frames, weights, 30, COUNTS, gap=5, seed=42, tries=500)
    a2, _, _ = balanced_split(frames, weights, 30, COUNTS, gap=5, seed=42, tries=500)
    assert a1 == a2                                    # deterministic
    for s in ("val", "test"):
        assert info["object_share"][s] > 0.05          # never starved of objects
    assert min_cross_split_distance(a1) > 5
