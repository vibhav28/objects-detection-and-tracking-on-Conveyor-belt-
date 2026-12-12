"""Build the YOLO-seg training dataset described in config/dataset.yaml.

Usage: .venv/bin/python tools/build_dataset.py [--config config/dataset.yaml]
Writes <out_dir>/{images,labels}/{train,val,test}, data.yaml, manifest.csv, build_report.json.
Exits non-zero if verification finds problems.
"""
import argparse, json, sys
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.data.build_dataset import build

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(ROOT / "config" / "dataset.yaml")); a = ap.parse_args()
report = build(yaml.safe_load(open(a.config)), ROOT)
print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2))
if report["errors"]:
    print(f"{len(report['errors'])} problems:"); [print(" -", e) for e in report["errors"][:20]]; sys.exit(1)
print("verify: OK")
