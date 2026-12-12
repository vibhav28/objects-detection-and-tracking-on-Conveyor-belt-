"""Score a live run (worker reading tools/sim_camera.py) against the looped clip's ground truth.

    .venv/bin/python tools/check_live.py --db runs/stream/conveyor.db --run RUN_ID \
        --gt data/synthetic_long/l01_ten_minutes --camera-log runs/stream/camera.jsonl

Lining up the clocks: the camera's log has the wall-clock time of every encoder start (the first one and
each restart). The worker's worker.json has the wall-clock time of its stream time 0 (t0_wall). A stored
time t happened at wall t0_wall + t, which is camera time c = wall - encoder_start - L, and video time
c mod clip length (the camera loops the clip). L (encoder + network delay) isn't known, so it is fitted
per encoder start: the value in [-1, 3] s that matches the most stored crossings to true ones.

Coverage: the worker only sees what it processed. Processed frames (exports/<run>/frames.csv) closer than
1 s form covered stretches. True crossings inside them are what the worker could count; the ones in the
gaps (outages, reconnects) are reported apart as missed during outages.

Then the same rules as tools/check_run.py: a stored item matches the nearest true crossing within 1 s
(one-to-one); carton speed vs the carton's mean true speed while tracked; belt speed vs the true mean over
the second before; "steady" excludes windows where the true speed changed by more than 1%.
"""
from __future__ import annotations
import argparse, bisect, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor import storage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True); ap.add_argument("--run", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--camera-log", required=True)
ap.add_argument("--tol", type=float, default=0.05); ap.add_argument("--stop-below", type=float, default=0.05)
ap.add_argument("--stop-abs", type=float, default=0.01); ap.add_argument("--gap", type=float, default=1.0)
a = ap.parse_args()

db = Path(a.db); gt_dir = Path(a.gt); exp = db.parent / "exports" / a.run
con = storage.connect(db, readonly=True)
gt = json.loads((gt_dir / "gt.json").read_text()); fps = gt["fps"]; clip_s = gt["n_frames"] / fps
worker = json.loads((exp / "worker.json").read_text()); t0w = worker["t0_wall"]
cam = [json.loads(line) for line in open(a.camera_log)]
starts = [e["wall"] for e in cam if e["event"] == "encoder_start"]
items = storage.items(con, a.run); belt = storage.belt_rows(con, a.run)
timeline = [(float(r["t_s"]), int(r["segment"])) for r in csv.DictReader(open(exp / "frames.csv"))]


def epoch_of(wall):
    k = bisect.bisect_right(starts, wall) - 1
    return max(k, 0)


def video_t(t, L):
    """Stored stream time -> (encoder epoch, camera seconds since that encoder start, video seconds)."""
    w = t0w + t; k = epoch_of(w); c = w - starts[k] - L[k]
    return k, c, c % clip_s


# ---- covered stretches of stream time ----
cover = []
for t, _ in timeline:
    if cover and t - cover[-1][1] <= a.gap:
        cover[-1][1] = t
    else:
        cover.append([t, t])
covered_s = sum(b - a_ for a_, b in cover)

# ---- true crossings in camera time, per epoch (the clip repeats) ----
cross = sorted(gt["crossings"], key=lambda c: c["t"])
t_end = timeline[-1][0]


def true_crossings(L):
    """Every true crossing between stream time 0 and the end, as (stream t, gt id)."""
    out = []
    for k, s0 in enumerate(starts):
        lo = max(0.0, s0 + L[k] - t0w)                                  # epoch start in stream time
        hi = (starts[k + 1] + L[k + 1] - t0w) if k + 1 < len(starts) else t_end
        hi = min(hi, t_end)
        if hi <= lo:
            continue
        c_lo = lo + t0w - s0 - L[k]; loop = int(c_lo // clip_s)
        while True:
            base = s0 + L[k] - t0w + loop * clip_s                       # stream t of this loop's video time 0
            if base > hi:
                break
            out += [(base + c["t"], c["id"]) for c in cross if lo <= base + c["t"] < hi]
            loop += 1
    return sorted(out)


def match(items, tc):
    """Each stored item to the nearest unused true crossing within 1 s, in time order."""
    times = [x[0] for x in tc]; used = set(); m = {}
    for it in sorted(items, key=lambda r: r["crossed_at_s"]):
        t = it["crossed_at_s"]
        cand = [j for j in range(bisect.bisect_left(times, t - 1.0), bisect.bisect_right(times, t + 1.0))
                if j not in used]
        if cand:
            j = min(cand, key=lambda j: abs(times[j] - t))
            m[it["track_id"]] = j; used.add(j)
    return m


# fit L per epoch: crossings matched, using items whose wall time falls in that epoch
L = [0.0] * len(starts)
for k in range(len(starts)):
    its = [it for it in items if epoch_of(t0w + it["crossed_at_s"]) == k]
    if not its:
        continue
    best = None
    for Lk in np.arange(-1.0, 3.0, 0.02):
        L[k] = float(Lk)
        n = len(match(its, true_crossings(L)))
        if best is None or n > best[0]:
            best = (n, float(Lk))
    L[k] = best[1]
tc = true_crossings(L)
m = match(items, tc)


def inside(t):
    j = bisect.bisect_right([c[0] for c in cover], t) - 1
    return j >= 0 and cover[j][0] <= t <= cover[j][1]


observable = [j for j, (t, _) in enumerate(tc) if inside(t)]
matched_obs = [j for j in m.values() if j in set(observable)]

# ---- carton speed ----
true_v = defaultdict(dict)
for r in csv.DictReader(open(gt_dir / "objects.csv")):
    true_v[int(r["id"])][int(r["frame"])] = float(r["speed_mps"])
rel = lambda est, ref: abs(est - ref) / ref if ref >= a.stop_below else (0.0 if abs(est - ref) <= a.stop_abs else np.inf)
cart = []
for it in items:
    j = m.get(it["track_id"])
    if j is None or it["speed_mps"] is None:
        continue
    g = tc[j][1]
    _, _, v0 = video_t(it["first_seen_s"], L); _, _, v1 = video_t(it["last_seen_s"], L)
    if v1 < v0:                                   # tracked across the clip's loop point: skip
        continue
    f0, f1 = int(round(v0 * fps)), int(round(v1 * fps))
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
    _, _, v = video_t(r["t_s"], L)
    f = int(round(v * fps))
    if f < fps:
        continue
    w = gtb[f - int(fps):f]
    bel.append({"t": r["t_s"], "est": r["speed_mps"], "true": float(w.mean()), "status": r["status"],
                "steady": (w.max() - w.min()) <= 0.01 * max(w.max(), 1e-9) or w.max() < a.stop_below})
ok = [b for b in bel if b["est"] is not None]
berr = lambda rows: np.array([rel(b["est"], b["true"]) for b in rows])
zeros = sum(1 for b in ok if abs(b["est"]) < 0.02 and b["true"] >= 0.1)
share = lambda e: round(float(np.mean(e <= a.tol)), 4) if len(e) else None
med = lambda e: round(float(np.median(e[np.isfinite(e)])), 4) if len(e) and np.isfinite(e).any() else None

ce = np.array([c["err"] for c in cart]); cs = np.array([c["err"] for c in cart if c["steady"]])
be, bs = berr(ok), berr([b for b in ok if b["steady"]])
gaps = [(round(b0[1], 2), round(b1[0], 2)) for b0, b1 in zip(cover, cover[1:])]
res = {
    "run": a.run, "latency_fit_s": [round(x, 2) for x in L], "stream_s": round(t_end, 1),
    "covered_s": round(covered_s, 1), "gaps_s": gaps,
    "count": {"true_in_stream": len(tc), "true_observable": len(observable),
              "true_during_gaps": len(tc) - len(observable), "stored": len(items), "matched": len(m),
              "matched_observable": len(matched_obs), "missed_observable": len(observable) - len(matched_obs),
              "false": len(items) - len(m),
              "recall_observable": round(len(matched_obs) / len(observable), 4) if observable else None,
              "error_pct_observable": round(100 * (len(items) - len(observable)) / len(observable), 2)
              if observable else None},
    "carton_speed": {"matched_with_speed": len(cart), "median_err": med(ce), "within_tol": share(ce),
                     "steady_n": int(len(cs)), "steady_median_err": med(cs), "steady_within_tol": share(cs)},
    "belt_speed": {"rows": len(bel), "with_reading": len(ok), "median_err": med(be), "within_tol": share(be),
                   "steady_rows": int(len(bs)), "steady_within_tol": share(bs), "zero_while_moving": zeros,
                   "status_counts": {s: sum(1 for b in bel if b["status"] == s) for s in sorted({b["status"] for b in bel})}},
}
out = exp / "check_live.json"
storage.atomic_write(out, json.dumps(res, indent=1, default=float).encode())
print(json.dumps(res, indent=1, default=float))
