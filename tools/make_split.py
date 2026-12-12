"""Validate the clip register and write clip-level split lists.

Usage: .venv/bin/python tools/make_split.py [--register data/clips.csv]
Writes data/splits/{train,val,test}.txt (one frame path per line). Refuses to write if the register has problems.
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.data.register import load, validate, frames_by_split

ap = argparse.ArgumentParser(); ap.add_argument("--register", default=str(ROOT / "data" / "clips.csv")); a = ap.parse_args()
rows = load(a.register); errs = validate(rows)
if errs:
    print("Register problems (fix before splitting):"); [print(" -", e) for e in errs]; sys.exit(1)
groups = frames_by_split(rows, ROOT / "data" / "frames")
d = ROOT / "data" / "splits"; d.mkdir(parents=True, exist_ok=True)
for s in ("train", "val", "test"):
    (d / f"{s}.txt").write_text("".join(f"{p}\n" for p in groups[s])); print(s, len(groups[s]), "frames")
