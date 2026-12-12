"""Phase 0 smoke test: does the Task 5 stack run on this machine?

Checks: versions, PyTorch MPS, YOLO26s-seg + YOLO11s-seg inference (MPS and CPU, timed),
BoT-SORT tracking with our config on a short generated clip, OpenCV belt-speed calls, Streamlit import.
Writes reports/phase0_smoke.json. Exit code 1 if any check fails.
"""
import json, os, platform, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
results, failed = {"checks": {}}, []

def check(name):
    def wrap(fn):
        t0 = time.perf_counter()
        try:
            out = fn(); status = "pass"
        except Exception as e:                      # record, keep going
            out = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}; status = "fail"; failed.append(name)
        results["checks"][name] = {"status": status, "seconds": round(time.perf_counter() - t0, 2), **(out or {})}
        print(f"[{status.upper()}] {name}: {json.dumps(out, default=str)[:300]}", flush=True)
        return fn
    return wrap

import numpy as np, cv2, torch, ultralytics, streamlit
from ultralytics import YOLO
SAMPLE = str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg")

@check("versions")
def _():
    return {"python": platform.python_version(), "machine": platform.machine(), "macos": platform.mac_ver()[0],
            "ultralytics": ultralytics.__version__, "torch": torch.__version__, "opencv": cv2.__version__,
            "numpy": np.__version__, "streamlit": streamlit.__version__}

@check("torch_mps")
def _():
    assert torch.backends.mps.is_available(), "MPS not available"
    a = torch.randn(1024, 1024, device="mps"); b = (a @ a).sum().item()
    return {"available": True, "matmul_ok": bool(np.isfinite(b))}

def bench(weights, device, n=50, warm=10):
    m = YOLO(weights)
    img = cv2.imread(SAMPLE)
    for _ in range(warm): m.predict(img, device=device, imgsz=640, verbose=False)
    times, sp = [], []
    for _ in range(n):
        t0 = time.perf_counter(); r = m.predict(img, device=device, imgsz=640, verbose=False)[0]; times.append(time.perf_counter() - t0)
        sp.append(r.speed)
    ms = 1000 * float(np.median(times))
    return {"weights": weights, "device": device, "end_to_end_ms_median": round(ms, 1), "fps": round(1000 / ms, 1),
            "inference_ms_median": round(float(np.median([s["inference"] for s in sp])), 1),
            "detections": len(r.boxes), "has_masks": r.masks is not None,
            "classes": sorted({r.names[int(c)] for c in r.boxes.cls})}

for w in ["models/yolo26s-seg.pt", "models/yolo11s-seg.pt"]:
    for d in ["mps", "cpu"]:
        check(f"predict_{Path(w).stem}_{d}")(lambda w=w, d=d: bench(w, d))

@check("track_botsort_generated_clip")
def _():
    img = cv2.imread(SAMPLE); h, w = img.shape[:2]
    canvas_w = w + 300; path = ROOT / "runs" / "smoke_clip.mp4"; path.parent.mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (canvas_w, h))
    for t in range(45):                                     # image slides right 6 px/frame, like a belt
        f = np.full((h, canvas_w, 3), 60, np.uint8); x = 6 * t; f[:, x:x + w] = img; vw.write(f)
    vw.release()
    m = YOLO("models/yolo26s-seg.pt"); ids_per_frame = []
    for r in m.track(str(path), tracker="config/botsort.yaml", persist=True, device="mps", stream=True, verbose=False):
        ids_per_frame.append(sorted(int(i) for i in r.boxes.id) if r.boxes.id is not None else [])
    all_ids = sorted({i for f in ids_per_frame for i in f})
    first = set(ids_per_frame[5]); last = set(ids_per_frame[-1])
    return {"frames": len(ids_per_frame), "unique_ids": len(all_ids), "ids_frame5": sorted(first), "ids_last": sorted(last),
            "ids_kept_frame5_to_last": len(first & last)}

@check("opencv_belt_speed_calls")
def _():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.normal(128, 40, (200, 640)).astype(np.float32), (0, 0), 1.5)
    b = cv2.warpAffine(a, np.float32([[1, 0, 7.3], [0, 1, 0]]), (640, 200))
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((640, 200), cv2.CV_32F))
    a8, b8 = np.clip(a, 0, 255).astype(np.uint8), np.clip(b, 0, 255).astype(np.uint8)
    p0 = cv2.goodFeaturesToTrack(a8, 100, 0.01, 7); p1, st, _ = cv2.calcOpticalFlowPyrLK(a8, b8, p0, None)
    lk = float(np.median((p1 - p0)[st.ravel() == 1][:, 0, 0]))
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 200)
    marker = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _ = det.detectMarkers(marker)
    # OpenCV 5.1 returns ids with shape (N,); 4.x returned (N, 1). ravel() handles both.
    ids_flat = [] if ids is None else np.asarray(ids).ravel().tolist()
    assert abs(dx - 7.3) < 0.2 and abs(lk - 7.3) < 0.2 and ids_flat == [7], (dx, lk, ids_flat)
    return {"true_shift_px": 7.3, "phase_dx": round(dx, 3), "phase_response": round(resp, 3), "lk_dx": round(lk, 3),
            "aruco_ids": ids_flat, "aruco_ids_raw_shape": list(np.asarray(ids).shape)}

results["summary"] = {"passed": len(results["checks"]) - len(failed), "failed": failed}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "phase0_smoke.json").write_text(json.dumps(results, indent=1, default=str))
print("SUMMARY", results["summary"])
sys.exit(1 if failed else 0)
