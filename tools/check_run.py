"""Score a stored worker run against a synthetic clip's ground truth.

    .venv/bin/python tools/check_run.py --db runs/live/conveyor.db --run RUN_ID --gt data/synthetic_long/l01_ten_minutes

Reads only the database (what the dashboard shows) and the clip's gt.json / frames.csv / objects.csv.
- Count: stored items against the true line crossings. Each item is matched one-to-one to the nearest
  true crossing within 1 s; unmatched items are false counts, unmatched crossings are misses.
- Carton speed: each matched item's stored speed against its carton's mean true speed while it was tracked.
- Belt speed: each stored (smoothed) reading against the mean true speed over the second before it.
  "Steady" rows/cartons exclude times when the true speed changed by more than 1% inside the window,
  where a 1 s average can't match an instantaneous value.
Writes <db dir>/exports/<run>/check.json.
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor import storage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True); ap.add_argument("--run", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--tol", type=float, default=0.05); ap.add_argument("--stop-below", type=float, default=0.05)
ap.add_argument("--stop-abs", type=float, default=0.01)
a = ap.parse_args()
db = Path(a.db); gt_dir = Path(a.gt)
con = storage.connect(db, readonly=True)
gt = json.loads((gt_dir / "gt.json").read_text()); fps = gt["fps"]
items = storage.items(con, a.run); belt = storage.belt_rows(con, a.run); summ = storage.summary(con, a.run)

# ---- count ----
cross = sorted(gt["crossings"], key=lambda c: c["t"])
free = list(range(len(cross))); match = {}
for it in sorted(items, key=lambda r: r["crossed_at_s"]):
    best = min(free, key=lambda j: abs(cross[j]["t"] - it["crossed_at_s"]), default=None)
    if best is not None and abs(cross[best]["t"] - it["crossed_at_s"]) <= 1.0:
        match[it["track_id"]] = cross[best]["id"]; free.remove(best)

# ---- carton speed ----
true_v = defaultdict(dict)
for r in csv.DictReader(open(gt_dir / "objects.csv")):
    true_v[int(r["id"])][int(r["frame"])] = float(r["speed_mps"])
rel = lambda est, ref: abs(est - ref) / ref if ref >= a.stop_below else (0.0 if abs(est - ref) <= a.stop_abs else np.inf)
cart = []
for it in items:
    g = match.get(it["track_id"])
    if g is None or it["speed_mps"] is None:
        continue
    f0, f1 = int(round(it["first_seen_s"] * fps)), int(round(it["last_seen_s"] * fps))
    vs = [v for f, v in true_v[g].items() if f0 <= f <= f1]
    if not vs:
        continue
    ref = float(np.mean(vs))
    cart.append({"track": it["track_id"], "gt_id": g, "est": it["speed_mps"], "true": ref,
                 "err": rel(it["speed_mps"], ref), "steady": (max(vs) - min(vs)) <= 0.01 * max(vs)})

# ---- belt speed ----
gtb = np.array([float(r["belt_speed_interval_mps"]) for r in csv.DictReader(open(gt_dir / "frames.csv"))])
bel = []
for r in belt:
    f = r["frame"]
    if f < 1:
        continue
    w = gtb[max(0, f - int(fps)):f]
    bel.append({"t": r["t_s"], "est": r["speed_mps"], "true": float(w.mean()), "status": r["status"],
                "steady": (w.max() - w.min()) <= 0.01 * max(w.max(), 1e-9) or w.max() < a.stop_below})
ok = [b for b in bel if b["est"] is not None]
berr = lambda rows: np.array([rel(b["est"], b["true"]) for b in rows])
zeros = sum(1 for b in ok if abs(b["est"]) < 0.02 and b["true"] >= 0.1)


def share(e):
    return round(float(np.mean(e <= a.tol)), 4) if len(e) else None


def med(e):
    return round(float(np.median(e[np.isfinite(e)])), 4) if len(e) and np.isfinite(e).any() else None


ce = np.array([c["err"] for c in cart]); cs = np.array([c["err"] for c in cart if c["steady"]])
be, bs = berr(ok), berr([b for b in ok if b["steady"]])
res = {
    "run": a.run, "summary": summ,
    "count": {"true": gt["expected_count"], "stored": len(items), "matched": len(match),
              "missed": gt["expected_count"] - len(match), "false": len(items) - len(match),
              "error_pct": round(100 * (len(items) - gt["expected_count"]) / gt["expected_count"], 2)},
    "carton_speed": {"matched_with_speed": len(cart), "matched": len(match), "median_err": med(ce),
                     "within_tol": share(ce), "steady_n": int(len(cs)), "steady_median_err": med(cs),
                     "steady_within_tol": share(cs), "worst": sorted(cart, key=lambda c: -c["err"])[:5]},
    "belt_speed": {"rows": len(bel), "with_reading": len(ok), "median_err": med(be), "within_tol": share(be),
                   "steady_rows": int(len(bs)), "steady_within_tol": share(bs),
                   "zero_while_moving": zeros, "status_counts": {s: sum(1 for b in bel if b["status"] == s)
                                                                   for s in sorted({b["status"] for b in bel})}},
}
out = db.parent / "exports" / a.run / "check.json"
storage.atomic_write(out, json.dumps(res, indent=1, default=float).encode())
print(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent=1, default=float))
