"""Calibrate a camera view from a clip of the stopped belt with ArUco markers on it.

    .venv/bin/python tools/calibrate.py VIDEO --layout config/calib/layout_synth.yaml --out config/calib/top.json
    (add --gt path/to/gt.json to compare with a synthetic clip's exact camera)
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from conveyor.speed.calibrate import calibrate, to_belt, to_image   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--layout", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=30); ap.add_argument("--gt", default=None)
a = ap.parse_args()
cap = cv2.VideoCapture(a.video); frames = []
while len(frames) < a.frames:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
size = (frames[0].shape[1], frames[0].shape[0])
res = calibrate(frames, yaml.safe_load(open(a.layout)), size)
res["source"] = a.video; res["frames"] = len(frames)
if a.gt:                                    # synthetic: how far is the calibration from the truth?
    gt = json.loads(open(a.gt).read())
    Hg = np.array(gt["H_belt_to_image"])
    bw = res["belt"].get("width_m", 0.6) / 2
    grid = np.array([[x, y] for x in np.linspace(-1.0, 1.0, 21) for y in np.linspace(-bw, bw, 5)])
    uv = to_image(Hg, grid)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    err = np.linalg.norm(to_belt(np.array(res["H_belt_to_image"]), uv[inside]) - grid[inside], axis=1)
    res["vs_ground_truth"] = {
        "belt_point_error_mm_max": float(err.max() * 1000), "belt_point_error_mm_median": float(np.median(err) * 1000),
        "camera_centre_error_mm": float(np.linalg.norm(np.array(res["camera_centre_m"]) - np.array(gt["camera"]["C"])) * 1000),
        "true_camera_centre_m": gt["camera"]["C"]}
Path(a.out).write_text(json.dumps(res, indent=1))
show = {k: res[k] for k in ("markers_used", "reprojection_rms_px", "camera_height_m", "camera_foot_xy_m", "measured_marker_side_mm")}
print(json.dumps({**show, **({"vs_ground_truth": res["vs_ground_truth"]} if a.gt else {})}, indent=1))
