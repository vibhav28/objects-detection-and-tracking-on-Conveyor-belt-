"""Generate the synthetic belt clips in config/synthetic.yaml and register them.

Usage: .venv/bin/python tools/make_synthetic.py [--config config/synthetic.yaml] [--only s01_slow_spaced,...]
Writes <out_dir>/<clip_id>/{video.mp4, gt.json, frames.csv, objects.csv} and <out_dir>/clips.csv
(the same columns as data/clips.csv; setup = synthetic, split = the config's `split` (default test),
counts and speeds exact). `calibration` (one clip) and `calibrations` (a list) are optional.
"""
import argparse, csv, sys, time
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.synth.belt_video import generate_clip, merge
from conveyor.data.register import COLUMNS, load, validate

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "config" / "synthetic.yaml")); ap.add_argument("--only", default="")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); out = ROOT / cfg["out_dir"]; out.mkdir(parents=True, exist_ok=True)
only = set(filter(None, a.only.split(",")))

jobs = [(cid, merge(cfg["defaults"], over or {})) for cid, over in cfg["clips"].items()]
cal_ids = set()
for cal in ([cfg["calibration"]] if cfg.get("calibration") else []) + cfg.get("calibrations", []):
    cal = dict(cal); cid = cal.pop("clip_id"); cal_ids.add(cid)
    jobs.append((cid, merge(cfg["defaults"], cal)))

rows = []
for k, (cid, scfg) in enumerate(jobs):
    if only and cid not in only:
        continue
    t0 = time.time(); gt = generate_clip(cid, scfg, out, seed=cfg["seed"] + k)
    print(f"{cid}: {gt['n_frames']} frames, count {gt['expected_count']}, mean belt {gt['mean_belt_speed_mps']} m/s "
          f"({time.time() - t0:.0f} s)")
    if cid in cal_ids:
        continue
    heights = sorted({int(round(c['h'] * 100)) for c in gt["cartons"]})
    touching = any(sum(1 for c in gt["cartons"] if c["group"] == g) > 1 for g in {c["group"] for c in gt["cartons"]})
    varying = len({v for _, v in scfg["speed_profile"]}) > 1
    rows.append({
        "clip_id": cid, "file": str((out / cid / "video.mp4").relative_to(ROOT)), "setup": "synthetic", "split": cfg.get("split", "test"),
        "belt_speed_mps": gt["mean_belt_speed_mps"], "speed_method": "synthetic_exact",
        "hand_count_a": gt["expected_count"], "hand_count_b": gt["expected_count"],
        "touching": "yes" if touching else "no",
        "lighting": "light change" if len({g for _, g in scfg["light"]["gain"]}) > 1 else "even",
        "texture": "plain" if scfg["belt"]["texture"] == "plain" else "textured",
        "box_heights_cm": ",".join(map(str, heights)), "camera_height_m": scfg["camera"]["height_m"],
        "marker_side_mm": scfg["belt"]["marker_side_mm"] if scfg["belt"].get("edge_markers") else "",
        "notes": ("speed varies over time, see frames.csv; " if varying else "")
                 + (f"cartons slip (x{scfg['objects']['slip']}); " if scfg["objects"]["slip"] != 1 else "")
                 + (f"camera tilt {scfg['camera']['tilt_deg']} deg" if scfg["camera"]["tilt_deg"] else ""),
    })

if rows and not only:
    reg = out / "clips.csv"
    with open(reg, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    errs = validate(load(reg))
    print("register:", "OK" if not errs else errs)
    sys.exit(1 if errs else 0)
