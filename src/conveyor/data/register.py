"""The clip register (data/clips.csv) and the clip-level train/val/test split.

Every clip is one row with its ground truth. Splits are assigned per clip, never per frame, so
near-identical neighbouring frames can't leak from training into testing.
"""
from __future__ import annotations
import csv
from pathlib import Path

COLUMNS = ["clip_id", "file", "setup", "split", "belt_speed_mps", "speed_method", "hand_count_a", "hand_count_b",
           "touching", "lighting", "texture", "box_heights_cm", "camera_height_m", "marker_side_mm", "notes"]
SETUPS = {"real", "treadmill", "public", "synthetic"}
SPLITS = {"train", "val", "test", "robustness"}   # robustness = public clips with no ground truth, never scored


def load(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and set(COLUMNS) - set(rows[0]):
        raise ValueError(f"missing columns: {sorted(set(COLUMNS) - set(rows[0]))}")
    return rows


def validate(rows: list[dict]) -> list[str]:
    """Problems that would make Phase 2-4 numbers untrustworthy. Empty list = OK."""
    errs, seen = [], set()
    for r in rows:
        cid = r["clip_id"]
        if not cid: errs.append("row with empty clip_id"); continue
        if cid in seen: errs.append(f"{cid}: duplicate clip_id")
        seen.add(cid)
        if r["setup"] not in SETUPS: errs.append(f"{cid}: setup must be one of {sorted(SETUPS)}")
        if r["split"] not in SPLITS: errs.append(f"{cid}: split must be one of {sorted(SPLITS)}")
        if r["split"] in {"train", "val", "test"}:
            if r["setup"] == "public": errs.append(f"{cid}: public clips have no ground truth; use split=robustness")
            a, b = r["hand_count_a"].strip(), r["hand_count_b"].strip()
            if not a or not b: errs.append(f"{cid}: needs two hand counts")
            elif a != b: errs.append(f"{cid}: hand counts disagree ({a} vs {b}); recount")
            if not r["belt_speed_mps"].strip(): errs.append(f"{cid}: belt speed ground truth missing")
    test = [r for r in rows if r["split"] == "test"]
    if test:
        if not any(r["touching"] == "yes" for r in test): errs.append("test split has no touching-carton clip")
        if not any(r["texture"] == "plain" for r in test): errs.append("test split has no plain-belt clip (needed for the NO READING check)")
        if len({r["box_heights_cm"] for r in test}) < 2 and not any("," in r["box_heights_cm"] for r in test):
            errs.append("test split uses one box height only (parallax check needs two)")
    return errs


def frames_by_split(rows: list[dict], frames_dir: str | Path) -> dict[str, list[Path]]:
    """Group extracted frames (<clip_id>_f*.jpg) by their clip's split."""
    split_of = {r["clip_id"]: r["split"] for r in rows}
    out: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for p in sorted(Path(frames_dir).rglob("*_f*.jpg")):
        cid = p.stem.rsplit("_f", 1)[0]
        if cid not in split_of:
            raise ValueError(f"frame {p.name} belongs to unregistered clip {cid}")
        out[split_of[cid]].append(p)
    return out
