"""Grid-search tracker settings on the TUNING clips (never the test clips), then print the best.

Ranking: fewest counting mistakes (double + false + missed, summed over clips), then highest mean IDF1.
Counting is what the factory cares about; IDF1 breaks ties.

    .venv/bin/python tools/tune_tracker.py
"""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conveyor.eval.track_bench import Clip, cached_dets, run   # noqa: E402
from conveyor.track.detect_track import tracker_args          # noqa: E402

cfg = yaml.safe_load((ROOT / "config/tracking.yaml").read_text())
T, E = cfg["tune"], cfg["eval"]
det_cfg = {**cfg["detector"], "weights": str(ROOT / cfg["detector"]["weights"])}
holder: dict = {}
clips = [Clip(ROOT / T["data_root"] / c, E["min_visible_frac"]) for c in T["clips"]]
dets = {c.id: cached_dets(c, ROOT / E["out_dir"] / "dets_tune", det_cfg, holder) for c in clips}

keys = list(T["grid"]); rows = []
for vals in itertools.product(*(T["grid"][k] for k in keys)):
    p = dict(zip(keys, vals))
    if p["new_track_thresh"] < p["track_high_thresh"]:
        continue                       # a new track needs at least a first-stage detection
    buf = p.pop("track_buffer_s")
    spec = {**cfg["trackers"][T["tracker"]], **p}
    per = []
    for c in clips:
        r = run(c, dets[c.id], tracker_args(spec, ROOT, c.fps, buf), cfg["counter"], cfg["detector"]["conf"], E["iou"])
        per.append(r)
    mistakes = sum(r["count_double"] + r["count_false"] + r["count_missed"] for r in per)
    row = {**p, "track_buffer_s": buf, "mistakes": mistakes,
           "double": sum(r["count_double"] for r in per), "false": sum(r["count_false"] for r in per),
           "missed": sum(r["count_missed"] for r in per),
           "mean_idf1": round(float(np.mean([r["idf1"] for r in per])), 4),
           "min_idf1": round(float(min(r["idf1"] for r in per)), 4),
           "idsw": sum(r["idsw"] for r in per)}
    rows.append(row)
    print(row, flush=True)

rows.sort(key=lambda r: (r["mistakes"], -r["mean_idf1"]))
out = ROOT / E["out_dir"] / "tune_results.json"
out.write_text(json.dumps(rows, indent=1))
print("\nbest 5:"); [print(r) for r in rows[:5]]
print("baseline (library defaults, 1.5 s):", [r for r in rows if r["track_high_thresh"] == 0.25 and r["new_track_thresh"] == 0.25
                                               and r["match_thresh"] == 0.8 and r["track_buffer_s"] == 1.5])
print("wrote", out)
