"""Tests for Phase 1 data tools, on inputs where the right answer is known."""
import csv
from pathlib import Path
import cv2, numpy as np, pytest
from conveyor.data.clip_qc import analyse_timestamps, check_clip, sharpness
from conveyor.data.sample_frames import sample_frames
from conveyor.data.register import COLUMNS, validate, frames_by_split


def write_clip(path, n=60, fps=15, size=(320, 240), static_after=None):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (size[1], size[0] + 400, 3), dtype=np.uint8)
    for t in range(n):
        x = 6 * (t if static_after is None else min(t, static_after))
        vw.write(np.ascontiguousarray(base[:, x:x + size[0]]))
    vw.release()


# --- timestamps -------------------------------------------------------------
def test_steady_timestamps():
    s = analyse_timestamps(np.arange(30) * 66.667)
    assert s.gaps == 0 and s.cv < 0.01 and s.monotonic and abs(s.median_dt_ms - 66.667) < 0.01

def test_dropped_frames_detected():
    ts = list(np.arange(30) * 66.667); del ts[10:13]          # 3 frames lost -> one 4-interval gap
    s = analyse_timestamps(ts)
    assert s.gaps == 1 and abs(s.max_gap_ms - 4 * 66.667) < 0.1

def test_variable_frame_rate_detected():
    dt = np.tile([30.0, 40.0], 20); s = analyse_timestamps(np.concatenate([[0], np.cumsum(dt)]))
    assert s.cv > 0.05

def test_non_increasing_timestamps():
    assert not analyse_timestamps([0, 66, 66, 132, 198]).monotonic

def test_too_few_timestamps():
    with pytest.raises(ValueError): analyse_timestamps([0, 1])


# --- sharpness ---------------------------------------------------------------
def test_blur_lowers_sharpness():
    img = np.random.default_rng(0).integers(0, 255, (480, 640), dtype=np.uint8)
    assert sharpness(cv2.GaussianBlur(img, (0, 0), 3)) < sharpness(img) / 10


# --- whole clip --------------------------------------------------------------
def test_check_clip_flags_short_clip(tmp_path):
    p = tmp_path / "c.mp4"; write_clip(p, n=60, fps=15)
    r = check_clip(p)
    assert r.frames_read == 60 and abs(r.seconds - 4.0) < 0.1
    assert any(f.startswith("short") for f in r.flags)
    assert not any(f.startswith(("low_fps", "variable_frame_rate", "dropped")) for f in r.flags)

def test_check_clip_flags_low_fps(tmp_path):
    p = tmp_path / "c.mp4"; write_clip(p, n=30, fps=8)
    assert any(f.startswith("low_fps") for f in check_clip(p).flags)

def test_check_clip_missing_file(tmp_path):
    with pytest.raises(IOError): check_clip(tmp_path / "nope.mp4")


# --- frame sampling ------------------------------------------------------------
def test_sampling_rate_and_names(tmp_path):
    p = tmp_path / "c.mp4"; write_clip(p, n=60, fps=15)              # 4 s moving
    got = sample_frames(p, tmp_path / "f", "c01", every_s=0.5)
    assert len(got) == 8 and all(g.name.startswith("c01_f") for g in got)

def test_sampling_skips_static_frames(tmp_path):
    p = tmp_path / "c.mp4"; write_clip(p, n=150, fps=15, static_after=15)   # moves 1 s, then still 9 s
    got = sample_frames(p, tmp_path / "f", "c02", every_s=0.5)
    assert len(got) <= 4, len(got)                                  # ~2-3 moving + 1 static, not 20


# --- register ------------------------------------------------------------------
def row(**kw):
    r = {c: "" for c in COLUMNS}
    r.update(clip_id="c1", file="x.mp4", setup="treadmill", split="train", belt_speed_mps="0.5",
             hand_count_a="10", hand_count_b="10", touching="no", lighting="even", texture="textured", box_heights_cm="20")
    r.update(kw); return r

def test_valid_register():
    rows = [row(), row(clip_id="t1", split="test", touching="yes", texture="plain", box_heights_cm="20,35")]
    assert validate(rows) == []

@pytest.mark.parametrize("bad, msg", [
    (dict(hand_count_b="11"), "disagree"),
    (dict(hand_count_b=""), "two hand counts"),
    (dict(belt_speed_mps=""), "belt speed"),
    (dict(setup="public"), "public clips"),
    (dict(split="holdout"), "split must be"),
])
def test_register_errors(bad, msg):
    assert any(msg in e for e in validate([row(**bad)]))

def test_test_split_must_cover_hard_cases():
    errs = validate([row(clip_id="t1", split="test")])
    assert any("touching" in e for e in errs) and any("plain" in e for e in errs) and any("box height" in e for e in errs)

def test_duplicate_clip_ids():
    assert any("duplicate" in e for e in validate([row(), row()]))

def test_frames_grouped_by_clip_not_frame(tmp_path):
    for cid in ("a_x", "b"):
        d = tmp_path / cid; d.mkdir()
        for i in range(3): (d / f"{cid}_f{i:06d}.jpg").touch()
    g = frames_by_split([row(clip_id="a_x"), row(clip_id="b", split="test")], tmp_path)
    assert len(g["train"]) == 3 and len(g["test"]) == 3          # clip id containing "_" still parsed

def test_unregistered_frame_rejected(tmp_path):
    (tmp_path / "zz_f000001.jpg").touch()
    with pytest.raises(ValueError): frames_by_split([row()], tmp_path)

def test_template_has_all_columns():
    hdr = next(csv.reader(open(Path(__file__).resolve().parents[1] / "config" / "clips_template.csv")))
    assert hdr == COLUMNS
