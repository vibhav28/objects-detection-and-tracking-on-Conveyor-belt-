"""Phase 0: end-to-end tracking FPS (decode + YOLO-seg + BoT-SORT) on a generated 1280x720 clip, 3 repeats."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, ultralytics
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[1]
img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
img = cv2.resize(img, (540, 720)); clip = ROOT / "runs" / "bench_720p.mp4"; clip.parent.mkdir(exist_ok=True)
vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 720))
for t in range(150):
    f = np.full((720, 1280, 3), 60, np.uint8); x = 4 * t; f[:, x:x + 540] = img[:, :min(540, 1280 - x)]; vw.write(f)
vw.release()
out = {}
for w in ["yolo26s-seg", "yolo11s-seg"]:
    for dev in ["mps", "cpu"]:
        runs = []
        for rep in range(3):
            m = YOLO(str(ROOT / "models" / f"{w}.pt")); n = 0; t0 = None
            for i, r in enumerate(m.track(str(clip), tracker=str(ROOT / "config/botsort.yaml"), device=dev, imgsz=640, stream=True, verbose=False, persist=True)):
                if i == 10: t0 = time.perf_counter()          # skip warm-up frames
                if i >= 10: n += 1
            runs.append(round(n / (time.perf_counter() - t0), 1))
        out[f"{w}_{dev}"] = {"fps_runs": runs, "fps_median": float(np.median(runs))}
        print(w, dev, runs, flush=True)
(ROOT / "reports" / "phase0_track_fps.json").write_text(json.dumps({"clip": "generated 1280x720, 150 frames, imgsz 640, BoT-SORT config/botsort.yaml", "results": out}, indent=1))
