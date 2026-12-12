"""Phase 3 benchmark: every tracker in config/tracking.yaml on every synthetic TEST clip.

1. Detections are computed once per clip and cached (runs/phase3/dets/<clip>.npz), so every tracker
   sees identical input and only the tracker differs.
2. Each tracker replays the cache; the line counter runs on its tracks.
3. Scored against the clip's exact ground truth: IDF1, MOTA, ID switches, and counts
   (correct / double / false / missed) per carton.

    .venv/bin/python tools/eval_tracking.py                       # all trackers, all test clips
    .venv/bin/python tools/eval_tracking.py --tracker botsort_tuned --out tuned
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conveyor.eval.track_bench import Clip, cached_dets, run   # noqa: E402
from conveyor.track.detect_track import tracker_args          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/tracking.yaml")
ap.add_argument("--tracker", action="append")
ap.add_argument("--clip", action="append")
ap.add_argument("--out", default=None, help="result file tag (default: all, or partial when filtered)")
ap.add_argument("--tune-clips", action="store_true", help="score the tuning clips instead of the test clips")
ap.add_argument("--recache", action="store_true", help="recompute cached detections")
a = ap.parse_args()
cfg = yaml.safe_load((ROOT / a.config).read_text())
E = cfg["eval"]; out_dir = ROOT / E["out_dir"]
det_cfg = {**cfg["detector"], "weights": str(ROOT / cfg["detector"]["weights"])}
holder: dict = {}
results = []
T = cfg["tune"]
data_root, clip_list, cache_dir = ((T["data_root"], T["clips"], out_dir / "dets_tune") if a.tune_clips
                                   else (E["data_root"], E["clips"], out_dir / "dets"))
for cid in a.clip or clip_list:
    clip = Clip(ROOT / data_root / cid, E["min_visible_frac"])
    dets = cached_dets(clip, cache_dir, det_cfg, holder, a.recache)
    for name in a.tracker or list(cfg["trackers"]):
        targs = tracker_args(cfg["trackers"][name], ROOT, clip.fps, cfg["track_buffer_s"])
        row = {"tracker": name, **run(clip, dets, targs, cfg["counter"], cfg["detector"]["conf"], E["iou"],
                                      trackeval=E.get("trackeval", False))}
        results.append(row)
        print(f"[{cid}] {name:14s} IDF1 {row['idf1']:.3f}  MOTA {row['mota']:.3f}  IDSW {row['idsw']:3d}  "
              f"count {row['count_counted']}/{row['count_expected']} (double {row['count_double']}, "
              f"false {row['count_false']}, missed {row['count_missed']})  {row['tracker_ms']:.2f} ms"
              + (f"  | TrackEval IDF1 {row['te_IDF1']:.3f} MOTA {row['te_MOTA']:.3f} IDSW {row['te_IDSW']} HOTA {row['te_HOTA']:.3f}"
                 if "te_IDF1" in row else ""), flush=True)

tag = a.out or ("all" if not (a.tracker or a.clip) else "partial")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"tracking_{tag}.json").write_text(json.dumps(results, indent=1))
with open(out_dir / f"tracking_{tag}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, [k for k in results[0] if k != "count_events"], extrasaction="ignore")
    wr.writeheader(); wr.writerows(results)
print("wrote", out_dir / f"tracking_{tag}.json")
