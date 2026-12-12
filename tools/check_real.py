"""Score worker runs on the real Pexels clips against the hand ground truth (data/real_gt/ground_truth.json).

    .venv/bin/python tools/check_real.py --db runs/real/conveyor.db --prefix real_

Counts: each counted item is matched one-to-one to the nearest hand crossing within --tol seconds.
Speeds: hand marks are mapped to the belt plane with the same calibration the worker used, so the
comparison does not depend on the (unknown) true scale. It does depend on the calibration being
close to metric along the belt; the spread between hand marks on one clip shows how far off it is.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor import storage                       # noqa: E402
from conveyor.speed.calibrate import load, to_belt  # noqa: E402


def match(sys_t: list[float], gt_t: list[float], tol: float) -> list[tuple[int, int]]:
    pairs = sorted((abs(s - g), i, j) for i, s in enumerate(sys_t) for j, g in enumerate(gt_t) if abs(s - g) <= tol)
    used_i, used_j, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); out.append((i, j))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="runs/real/conveyor.db"); ap.add_argument("--prefix", default="real_")
    ap.add_argument("--gt", default="data/real_gt/ground_truth.json"); ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    gt = json.loads((ROOT / a.gt).read_text())
    con = storage.connect(ROOT / a.db, readonly=True)
    report, tot = {}, {"gt": 0, "counted": 0, "matched": 0}
    for cid, g in gt["clips"].items():
        run = a.prefix + cid
        items = storage.items(con, run)
        sys_t = [r["crossed_at_s"] for r in items]
        gt_t = [o["cross_s"] for o in g["objects"]]
        m = match(sys_t, gt_t, a.tol)
        missed = [g["objects"][j]["what"] for j in range(len(gt_t)) if j not in {j for _, j in m}]
        H = load(ROOT / g["calibration"])["H"]
        fps = 25.0 if "25fps" in g["video"] else 30000 / 1001
        hand = {}
        for mk in g["speed_marks"]:
            A, B = to_belt(H, [mk["px_a"], mk["px_b"]])
            hand[mk["what"]] = float(np.hypot(*(B - A)) / ((mk["frame_b"] - mk["frame_a"]) / fps))
        cartons = []
        for i, j in m:
            what = g["objects"][j]["what"]
            sp = items[i]["speed_mps"]
            h = next((v for k, v in hand.items() if k.split()[0] in what and k.split()[-1] in what), None)
            cartons.append({"object": what, "system_mps": sp, "hand_mps": h,
                            "error_pct": None if sp is None or h is None else round(100 * (sp - h) / h, 1)})
        belt = [r["speed_mps"] for r in storage.belt_rows(con, run) if r["status"] == "ok" and r["speed_mps"] is not None]
        nb = len(storage.belt_rows(con, run))
        hand_mean = float(np.mean(list(hand.values()))) if hand else None
        bm = float(np.median(belt)) if belt else None
        report[cid] = {
            "count": {"hand": len(gt_t), "system": len(sys_t), "matched": len(m), "false": len(sys_t) - len(m), "missed": missed},
            "cartons": cartons,
            "hand_speeds_mps": {k: round(v, 3) for k, v in hand.items()},
            "hand_spread_pct": None if len(hand) < 2 else round(100 * (max(hand.values()) - min(hand.values())) / hand_mean, 1),
            "belt": {"reading_fraction": round(len(belt) / nb, 3) if nb else 0.0,
                     "median_mps": None if bm is None else round(bm, 3),
                     "cv": None if not belt else round(float(np.std(belt) / np.mean(belt)), 3),
                     "vs_hand_mean_pct": None if bm is None or hand_mean is None else round(100 * (bm - hand_mean) / hand_mean, 1),
                     "carton_over_belt": [None if c["system_mps"] is None or bm is None else round(c["system_mps"] / bm, 3) for c in cartons]},
        }
        tot["gt"] += len(gt_t); tot["counted"] += len(sys_t); tot["matched"] += len(m)
    report["total"] = tot
    s = json.dumps(report, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s)


if __name__ == "__main__":
    main()
