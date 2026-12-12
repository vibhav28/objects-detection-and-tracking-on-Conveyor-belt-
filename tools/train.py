"""Fine-tune the detectors listed in config/train.yaml.

Usage:
  .venv/bin/python tools/train.py --run y26_full            # one run
  .venv/bin/python tools/train.py --all                     # every run, one after another
  .venv/bin/python tools/train.py --run y26_full --smoke    # 1 epoch on 5% of the data, to time it
Each run writes <project>/<run>/ (weights/best.pt, results.csv) plus run_info.json with the config hash.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "config" / "train.yaml"))
ap.add_argument("--run", action="append", default=[]); ap.add_argument("--all", action="store_true")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

raw = Path(a.config).read_bytes(); cfg = yaml.safe_load(raw)
cfg_hash = hashlib.sha256(raw).hexdigest()[:12]
names = list(cfg["runs"]) if a.all else a.run
if not names:
    sys.exit("give --run NAME or --all")

from ultralytics import YOLO, __version__ as ul_version
for name in names:
    spec = dict(cfg["runs"][name]); model_key, data_key = spec.pop("model"), spec.pop("data")
    args = {**cfg["train"], **spec}
    run_name = name
    if a.smoke:
        args.update(epochs=1, fraction=0.05, patience=0); run_name = f"{name}_smoke"
    t0 = time.time()
    model = YOLO(str(ROOT / cfg["models"][model_key]))
    model.train(data=str(ROOT / cfg["datasets"][data_key]), project=str(ROOT / cfg["project"]), name=run_name,
                exist_ok=True, **args)
    out = ROOT / cfg["project"] / run_name
    info = {"run": run_name, "model": cfg["models"][model_key], "data": cfg["datasets"][data_key],
            "train_args": args, "config_sha256_12": cfg_hash, "ultralytics": ul_version,
            "wall_minutes": round((time.time() - t0) / 60, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(f"[{name}] done in {info['wall_minutes']} min -> {out / 'weights' / 'best.pt'}", flush=True)
