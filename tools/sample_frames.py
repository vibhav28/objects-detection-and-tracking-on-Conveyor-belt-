"""Extract frames to label from every registered clip with a train/val/test split.

Usage: .venv/bin/python tools/sample_frames.py [--register data/clips.csv] [--every 0.5] [--min-diff 4]
Frames go to data/frames/<clip_id>/<clip_id>_f<index>.jpg (upload these to CVAT).
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.data.register import load
from conveyor.data.sample_frames import sample_frames

ap = argparse.ArgumentParser()
ap.add_argument("--register", default=str(ROOT / "data" / "clips.csv"))
ap.add_argument("--every", type=float, default=0.5); ap.add_argument("--min-diff", type=float, default=4.0)
a = ap.parse_args()
total = 0
for r in load(a.register):
    if r["split"] not in {"train", "val", "test"}: continue
    got = sample_frames(ROOT / r["file"], ROOT / "data" / "frames" / r["clip_id"], r["clip_id"], a.every, a.min_diff)
    total += len(got); print(f"{r['clip_id']}: {len(got)} frames")
print("total", total)
