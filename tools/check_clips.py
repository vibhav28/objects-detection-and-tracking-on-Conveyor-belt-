"""Run quality checks on recorded clips before labelling.

Usage: .venv/bin/python tools/check_clips.py data/raw/*.mp4
Writes reports/clip_qc/<clip>.json and prints one line per clip. Exit code 1 if any clip has flags.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from conveyor.data.clip_qc import check_clip

out = Path(__file__).resolve().parents[1] / "reports" / "clip_qc"; out.mkdir(parents=True, exist_ok=True)
flagged = 0
for f in sys.argv[1:]:
    try:
        r = check_clip(f)
    except IOError as e:
        print(f"ERROR  {f}: {e}"); flagged += 1; continue
    (out / f"{Path(f).stem}.json").write_text(json.dumps(r.to_dict(), indent=1))
    eff = 1000 / r.timestamps["median_dt_ms"]
    print(f"{'FLAG ' if r.flags else 'OK   '} {Path(f).name}: {r.width}x{r.height} {eff:.1f} fps {r.seconds:.0f} s "
          f"sharp {r.sharpness_median} bright {r.brightness_median}" + ("".join(f"\n        - {x}" for x in r.flags)))
    flagged += bool(r.flags)
sys.exit(1 if flagged else 0)
