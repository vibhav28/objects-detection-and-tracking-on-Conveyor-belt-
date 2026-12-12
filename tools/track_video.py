"""Run detector + tracker + line counter on any video: annotated MP4, counts CSV and FPS.

    .venv/bin/python tools/track_video.py VIDEO --line 960,0,960,1080 --forward right
    .venv/bin/python tools/track_video.py VIDEO --line x1,y1,x2,y2 --forward 1500,500 --tracker botsort_tuned

--line is in the video's own pixels. --forward is the side cartons move towards: left/right/up/down,
or any pixel x,y on that side. Outputs go to runs/phase3/videos/<name>/ (video.mp4, counts.csv, tracks.csv,
summary.json). FPS covers the whole loop (decode, detect, track, count), without the drawing and writing.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conveyor.track.counter import LineCounter, box_points                  # noqa: E402
from conveyor.track.detect_track import Detector, as_boxes, make_tracker, tracker_args  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--line", required=True, help="x1,y1,x2,y2 in video pixels")
ap.add_argument("--forward", required=True, help="left|right|up|down or x,y")
ap.add_argument("--tracker", default="botsort_tuned")
ap.add_argument("--config", default="config/tracking.yaml")
ap.add_argument("--name", default=None)
ap.add_argument("--max-frames", type=int, default=0)
a = ap.parse_args()

cfg = yaml.safe_load((ROOT / a.config).read_text())
video = Path(a.video)
cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
x1, y1, x2, y2 = map(float, a.line.split(","))
mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
fw = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
forward = tuple(mid + 100 * np.array(fw[a.forward])) if a.forward in fw else tuple(map(float, a.forward.split(",")))
counter = LineCounter((x1, y1), (x2, y2), forward, cfg["counter"]["dead_band_px"])

dc = cfg["detector"]
det = Detector(str(ROOT / dc["weights"]), dc["imgsz"], dc["conf"], dc["device"], dc["classes"])
targs = tracker_args(cfg["trackers"][a.tracker], ROOT, fps, cfg["track_buffer_s"])
tracker = make_tracker(targs)
need_img = getattr(targs, "gmc_method", "none") not in (None, "none")

out = ROOT / "runs" / "phase3" / "videos" / (a.name or video.stem)
out.mkdir(parents=True, exist_ok=True)
vw = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
tracks_f = open(out / "tracks.csv", "w", newline=""); tw = csv.writer(tracks_f)
tw.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "score"])
colors = {}
loop_s, i = 0.0, 0
while True:
    t0 = time.perf_counter()
    ok, frame = cap.read()
    if not ok or (a.max_frames and i >= a.max_frames):
        break
    d, _ = det(frame)

    tr = np.asarray(tracker.update(as_boxes(d, (H, W)), frame if need_img else None), float).reshape(-1, 8)
    ids = tr[:, 4].astype(int)
    new = counter.update(i, ids, box_points(tr[:, :4], cfg["counter"]["point"]))
    loop_s += time.perf_counter() - t0
    for r in tr:
        tw.writerow([i, int(r[4]), *(round(v, 1) for v in r[:4]), round(r[5], 3)])
    # drawing (not timed)
    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
    for r in tr:
        tid = int(r[4]); c = colors.setdefault(tid, tuple(int(v) for v in np.random.default_rng(tid).integers(60, 255, 3)))
        cv2.rectangle(frame, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), c, 3)
        cv2.putText(frame, f"#{tid} {r[5]:.2f}", (int(r[0]) + 4, int(r[1]) + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
        if counter.state.get(tid) == 2:
            cv2.putText(frame, "counted", (int(r[0]) + 4, int(r[3]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.rectangle(frame, (0, 0), (360, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"count {counter.count}", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    vw.write(frame); i += 1
cap.release(); vw.release(); tracks_f.close()

with open(out / "counts.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "time_s", "track_id", "x", "y"])
    for e in counter.events:
        w.writerow([e.frame, round(e.frame / fps, 3), e.track_id, round(e.point[0], 1), round(e.point[1], 1)])
summary = {"video": str(video), "frames": i, "fps_video": fps, "count": counter.count, "tracker": a.tracker,
           "tracker_args": {k: v for k, v in vars(targs).items() if k != "device"},
           "line": [x1, y1, x2, y2], "forward": list(forward), "pipeline_fps": round(i / loop_s, 1) if loop_s else None}
(out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: summary[k] for k in ("frames", "count", "pipeline_fps")}), "->", out)
