# Phase 0: environment smoke test

**Result: PASS (8/8 checks).** Run on 10 Dec 2026, Apple M4, macOS 27.2.1.

Exit test from the roadmap: *"Smoke test passes and records FPS. If MPS or OpenCV 5 fails: fall back and write down why."* Both MPS and OpenCV 5.1 worked, so no fallback was needed.

## Environment

| Item | Version |
|---|---|
| Python | 3.12.16 (`.venv`, from Homebrew) |
| ultralytics | 8.4.231 |
| torch / torchvision | 2.15.0 / 0.29.2 (MPS available and used) |
| opencv-python | 5.1.0.95 |
| numpy | 2.5.5 |
| streamlit | 1.68.0 |

The full pin list is in `requirements.lock` (`pip freeze`). The install log is `reports/phase0_install.log`.

## Checks (`scripts/smoke_test.py` → `reports/phase0_smoke.json`)

| Check | Result |
|---|---|
| Versions import | pass |
| PyTorch MPS: 1024×1024 matmul on the GPU | pass |
| YOLO26s-seg predict, MPS and CPU | pass: 5 detections with masks on the sample image |
| YOLO11s-seg predict, MPS and CPU | pass: same 5 detections |
| BoT-SORT with `config/botsort.yaml` (GMC off) on a generated sliding clip | pass: 45 frames, 5 IDs, all 5 kept from frame 5 to the end |
| OpenCV belt-speed calls (LK, phase correlation, ArUco) | pass: true shift 7.3 px → LK 7.30, phase 7.45 (response 0.88); ArUco id 7 found |

## Speed (`scripts/bench_track.py` → `reports/phase0_track_fps.json`)

End to end: video decode + segmentation + BoT-SORT, on a generated 1280×720 clip, imgsz 640, frames 11–150, 3 repeats each.

| Model | M4 GPU (MPS) | CPU |
|---|---|---|
| YOLO26s-seg | **43.4 FPS** (42.6, 43.4, 43.4) | 19.9 FPS |
| YOLO11s-seg | **45.4 FPS** (45.8, 45.4, 45.4) | 20.9 FPS |

That's about 3× our 15 FPS budget on MPS, so the M4-speed risk is retired for now. The per-call "inference ms" that Ultralytics reports on MPS (about 3 ms) is not reliable, because MPS runs asynchronously. Use the end-to-end numbers.

## Findings to carry forward

1. **OpenCV 5.1 changed an ArUco return shape.** `detectMarkers` returns `ids` with shape `(N,)`, where 4.x returned `(N, 1)`. The first smoke-test run failed on this, inside my own test code. Fix: always use `np.asarray(ids).ravel()`. The belt-speed module must do the same.
2. **Phase correlation was 2% off (7.45 vs 7.3 px)** in this quick check. The shifted test image has a black strip at one edge, and that biases the result. The Task 4 experiment, which had no such strip, was within 0.5%. Phase 4 should pad or crop edges before correlating.
3. **YOLO11s-seg is about 5% faster than YOLO26s-seg** on the M4. Both are far above budget, so accuracy decides (Phase 2).
4. The plain COCO models find people and a bus, not cartons. A fine-tune is still required (Phase 2).

## Not tested in this phase

- Training on MPS: Phase 2.
- CoreML export: not needed at this speed.
- RTSP: Phase 6.
- Streamlit was imported only; no app has been run yet (Phase 5).

## For you to decide

Ultralytics' `sync` setting is `True`, which sends anonymous usage analytics to Ultralytics. I left it unchanged because it's your global setting. To turn it off: `.venv/bin/yolo settings sync=False`.

## Files added

`requirements.txt`, `requirements.lock`, `.gitignore`, `config/botsort.yaml`, `scripts/smoke_test.py`, `scripts/bench_track.py`, `reports/`.
Weights from Ultralytics' official GitHub release are in `models/` (git-ignored); test clips are in `runs/` (git-ignored). The project is **not yet a git repository**.
