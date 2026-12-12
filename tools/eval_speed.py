"""Phase 4: carton and belt speed on the synthetic test clips, against exact ground truth.

    .venv/bin/python tools/eval_speed.py [--clip s05_speed_changes]

Per clip: detector (all classes, masks; cached) -> tuned BoT-SORT on Box detections -> carton speed
(parallax-corrected, and the naive mask-centroid version for comparison) and belt speed (LK + phase).
Writes runs/phase4/speed_<clip>.csv (per-frame readings) and runs/phase4/speed_summary.json.
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.eval.mot import evaluate                                   # noqa: E402
from conveyor.eval.track_bench import Clip                               # noqa: E402
from conveyor.speed.belt import BeltConfig, BeltRectifier, BeltSpeed     # noqa: E402
from conveyor.speed.calibrate import load as load_calib, to_belt         # noqa: E402
from conveyor.speed.objects import CartonSpeed, RefPoint, reference_points, reference_x    # noqa: E402
from conveyor.track.detect_track import (Detector, as_boxes, cache_detections, load_cache,  # noqa: E402
                                         make_tracker, tracker_args)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/speed.yaml"); ap.add_argument("--clip", action="append")
a = ap.parse_args()
cfg = yaml.safe_load((ROOT / a.config).read_text())
tcfg = yaml.safe_load((ROOT / cfg["tracking_config"]).read_text())
out_dir = ROOT / cfg["out_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
bcfg = BeltConfig(**cfg["belt"])
holder = {}


def dets_for(clip: Clip):
    path = out_dir / "dets" / f"{clip.id}.npz"
    if not path.exists():
        if "d" not in holder:
            dc = tcfg["detector"]
            holder["d"] = Detector(str(ROOT / dc["weights"]), dc["imgsz"], dc["conf"], dc["device"], None)  # all classes
        cache_detections(clip.dir / "video.mp4", holder["d"], path, masks=True)
    return load_cache(path, masks=True)


def gt_series(clip: Clip):
    car = defaultdict(dict)
    for r in csv.DictReader(open(clip.dir / "objects.csv")):
        car[int(r["id"])][int(r["frame"])] = float(r["speed_mps"])
    belt = [float(r["belt_speed_interval_mps"]) for r in csv.DictReader(open(clip.dir / "frames.csv"))]
    return car, np.array(belt)


def rel_err(est, gt, abs_tol):
    """Error as a fraction of the true speed; near standstill use |error| <= abs_tol instead."""
    return (est - gt) / gt if abs(gt) >= cfg["stop_below_mps"] else (0.0 if abs(est - gt) <= abs_tol else np.inf)


summary = {}
for cid in a.clip or cfg["clips"]:
    clip = Clip(ROOT / "data" / "synthetic" / cid, 0.5)
    cal = load_calib(ROOT / cfg["calibration"][cid])
    H, foot_x = cal["H"], cal["camera_foot_xy_m"][0]
    dets, n, polys = dets_for(clip)
    gt_car, gt_belt = gt_series(clip)
    targs = tracker_args(tcfg["trackers"][cfg["tracker"]], ROOT, clip.fps, tcfg["track_buffer_s"])
    tracker = make_tracker(targs)
    fixed = CartonSpeed(clip.fps, **cfg["carton"], camera_height_m=cal["camera_height_m"])
    plain = {k: v for k, v in cfg["carton"].items() if k != "min_carton_height_m"}
    nocheck = CartonSpeed(clip.fps, **plain)               # parallax fix without the side-face check
    naive = CartonSpeed(clip.fps, **plain)
    p4 = CartonSpeed(clip.fps, **cfg["carton"], camera_height_m=cal["camera_height_m"])   # Phase 4: no hidden-side check
    rect = BeltRectifier(H, (clip.shape[1], clip.shape[0]), cal["belt"]["width_m"], cal["belt"]["y_centre_m"], bcfg)
    belt = BeltSpeed(rect, clip.fps, bcfg)
    cap = cv2.VideoCapture(str(clip.dir / "video.mp4"))
    frames, rows, belt_rows = [], [], []
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        d = dets[i]; box = np.flatnonzero(d[:, 5] == tcfg["detector"]["classes"][0])
        tr = np.asarray(tracker.update(as_boxes(d[box], clip.shape), None), float).reshape(-1, 8)
        frames.append(clip.gt_frame(i, tr[:, 4].astype(int), tr[:, :4]))
        refs = reference_points([polys[i][j] for j in box], H, foot_x, (clip.shape[1], clip.shape[0]),
                                cfg["foot_margin_m"], cfg.get("occlusion_gap_m"))
        for r in tr:
            tid, poly = int(r[4]), polys[i][box[int(r[7])]]
            ref = refs[int(r[7])]
            fixed.update(i, tid, ref); nocheck.update(i, tid, ref)
            p4.update(i, tid, reference_x(poly, H, foot_x, (clip.shape[1], clip.shape[0]), cfg["foot_margin_m"]))
            if len(poly) >= 3:                                    # naive: mask centroid mapped to Z = 0
                M = cv2.moments(poly.astype(np.float32))
                if M["m00"] > 0 and reference_x(poly, H, foot_x, (clip.shape[1], clip.shape[0]), -1e9).reason != "cut by image border":
                    naive.update(i, tid, RefPoint(float(to_belt(H, [[M["m10"] / M["m00"], M["m01"] / M["m00"]]])[0, 0]), 1))
            f, nv, nc, f4 = fixed.reading(tid, i), naive.reading(tid, i), nocheck.reading(tid, i), p4.reading(tid, i)
            rows.append({"frame": i, "track": tid, "speed": f.speed_mps, "status": f.status, "rms_mm": f.rms_mm,
                         "naive": nv.speed_mps, "nocheck": nc.speed_mps, "p4": f4.speed_mps})
        b = belt.step(i, img, polys[i])
        belt_rows.append({"frame": i, "gt_pair": gt_belt[i - 1] if i else None,
                          "gt_now": float(gt_belt[i - 1]) if i else None,
                          "gt_window": float(np.median([gt_belt[int(round(tt * clip.fps)) - 1] for tt in b["used_t"]]))
                                       if i and b.get("used_t") else None,
                          **{k: b.get(k) for k in ("raw", "raw_status", "lk", "phase", "speed", "status")}})
    cap.release()
    t2g = evaluate(frames, 0.5)["track_to_gt"]

    # ---- carton speed vs ground truth (mean true speed over the same 1 s window) ----
    W = int(round(cfg["carton"]["window_s"] * clip.fps))
    err_f, err_n, err_c, err_4, cover_ok, cover_all, n4 = [], [], [], [], 0, 0, 0
    for r in rows:
        g = t2g.get(r["track"])
        if g is None or r["frame"] not in gt_car[g]:
            continue
        gw = [gt_car[g][k] for k in range(r["frame"] - W, r["frame"] + 1) if k in gt_car[g]]
        gt_v = float(np.mean(gw)); r["gt"] = gt_v; r["gt_id"] = g
        cover_all += 1
        if r["speed"] is not None:
            cover_ok += 1; err_f.append(rel_err(r["speed"], gt_v, cfg["stop_abs_tol_mps"]))
        if r["naive"] is not None:
            err_n.append(rel_err(r["naive"], gt_v, cfg["stop_abs_tol_mps"]))
        if r["p4"] is not None:
            err_4.append(rel_err(r["p4"], gt_v, cfg["stop_abs_tol_mps"]))
        if r["nocheck"] is not None:
            err_c.append(rel_err(r["nocheck"], gt_v, cfg["stop_abs_tol_mps"]))
    ef, en, ec = np.abs(np.array(err_f)), np.abs(np.array(err_n)), np.abs(np.array(err_c))
    # per-carton (track) speed: median of its ok readings vs its mean true speed
    per_track = defaultdict(list)
    for r in rows:
        if r["speed"] is not None and "gt" in r:
            per_track[r["track"]].append((r["speed"], r["gt"]))
    tr_err = [abs(np.median([s for s, _ in v]) - np.mean([g for _, g in v])) / np.mean([g for _, g in v])
              for v in per_track.values() if np.mean([g for _, g in v]) >= cfg["stop_below_mps"]]

    # ---- belt speed ----
    br = belt_rows[1:]
    raw_ok = [r for r in br if r["raw"] is not None]
    sm_ok = [r for r in br if r["speed"] is not None]
    be_raw = np.abs([rel_err(r["raw"], r["gt_pair"], cfg["stop_abs_tol_mps"]) for r in raw_ok]) if raw_ok else np.array([])
    be_sm = np.abs([rel_err(r["speed"], r["gt_window"], cfg["stop_abs_tol_mps"]) for r in sm_ok]) if sm_ok else np.array([])
    pct = lambda x, q: float(np.percentile(x, q)) if len(x) else None
    within = lambda x: float(np.mean(x <= cfg["gate_rel"])) if len(x) else None
    s = {
        "carton_readings": cover_all, "carton_ok_fraction": cover_ok / cover_all if cover_all else None,
        "carton_median_abs_err": pct(ef, 50), "carton_p95_abs_err": pct(ef, 95), "carton_within_5pct": within(ef),
        "carton_naive_median_abs_err": pct(en, 50), "carton_naive_within_5pct": within(en),
        "carton_p4_ok_fraction": len(err_4) / cover_all if cover_all else None,
        "carton_p4_within_5pct": within(np.abs(np.array(err_4))),
        "carton_nocheck_ok_fraction": len(ec) / cover_all if cover_all else None,
        "carton_nocheck_median_abs_err": pct(ec, 50), "carton_nocheck_within_5pct": within(ec),
        "carton_status_counts": {k: sum(1 for r in rows if "gt" in r and r["status"] == k) for k in sorted({r["status"] for r in rows if "gt" in r})},
        "carton_tracks": len(tr_err), "carton_track_median_abs_err": pct(np.array(tr_err), 50),
        "carton_track_max_abs_err": float(max(tr_err)) if tr_err else None,
        "belt_frames": len(br), "belt_raw_ok_fraction": len(raw_ok) / len(br),
        "belt_raw_median_abs_err": pct(be_raw, 50), "belt_raw_within_5pct": within(be_raw),
        "belt_ok_fraction": len(sm_ok) / len(br),
        "belt_median_abs_err": pct(be_sm, 50), "belt_p95_abs_err": pct(be_sm, 95), "belt_within_5pct": within(be_sm),
        "belt_status_counts": {k: sum(1 for r in br if r["raw_status"].split(":")[0] + ":" + r["raw_status"].split(":")[1].split(";")[0] == k)
                               for k in sorted({r["raw_status"].split(":")[0] + ":" + r["raw_status"].split(":")[1].split(";")[0] for r in br})},
        "belt_zero_readings_while_moving": sum(1 for r in sm_ok if abs(r["speed"]) < 0.02 and r["gt_now"] >= 0.1),
        "belt_smoothed_vs_instant_within_5pct": within(np.abs([rel_err(r["speed"], r["gt_now"], cfg["stop_abs_tol_mps"]) for r in sm_ok])) if sm_ok else None,
    }
    summary[cid] = s
    with open(out_dir / f"speed_{cid}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["frame", "track", "gt_id", "gt", "speed", "nocheck", "naive", "status", "rms_mm"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    with open(out_dir / f"belt_{cid}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(belt_rows[0].keys())); w.writeheader(); w.writerows(belt_rows)
    f3 = lambda v: "—" if v is None else f"{v:.3f}"
    print(f"[{cid}] carton ok {f3(s['carton_ok_fraction'])} med|err| {f3(s['carton_median_abs_err'])} "
          f"≤5% {f3(s['carton_within_5pct'])} (phase 4: ok {f3(s['carton_p4_ok_fraction'])} ≤5% {f3(s['carton_p4_within_5pct'])}; no check: ok {f3(s['carton_nocheck_ok_fraction'])} ≤5% {f3(s['carton_nocheck_within_5pct'])}; naive med {f3(s['carton_naive_median_abs_err'])}) | "
          f"belt ok {f3(s['belt_ok_fraction'])} med|err| {f3(s['belt_median_abs_err'])} ≤5% {f3(s['belt_within_5pct'])} "
          f"raw≤5% {f3(s['belt_raw_within_5pct'])} zeros-while-moving {s['belt_zero_readings_while_moving']}", flush=True)

prev = json.loads((out_dir / "speed_summary.json").read_text()) if (out_dir / "speed_summary.json").exists() and a.clip else {}
(out_dir / "speed_summary.json").write_text(json.dumps({**prev, **summary}, indent=1, default=float))
