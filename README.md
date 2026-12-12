# Conveyor belt monitoring

A real-time system that watches a conveyor belt through a camera and reports three numbers live:

1. **How many objects have passed** a line across the belt.
2. **The speed of each object**, in m/s.
3. **The speed of the belt itself**, measured from the belt surface, so slipping cartons don't fool it.

**Demo video (2 min):** [reports/demo.mp4](reports/demo.mp4)

It runs on a video file or a live camera stream (RTSP, HTTP or TCP), and saves every result to SQLite and CSV. A browser dashboard shows them as they come in.

## Results

Measured against exact ground truth on simulated belt videos, and against hand counts on three real clips. Every number, failures included, is in [reports/evaluation.md](reports/evaluation.md).

| | Simulated test clips | Live stream, 30 min | Real clips (3) |
|---|---|---|---|
| Count | within 5% on all 8 clips; 399 of 390 on a 10-minute clip | 99.5% of visible cartons | 9 of 21, no false counts |
| Carton speed within ±5% | 96% of cartons that get a speed | 98.8% | one carton checked: −17.5% |
| Belt speed within ±5% | 100% of readings; plain belt gives NO READING, never 0 | 99.97% | −6% vs hand marks |

What these say, and what they don't:
- **Simulated clips:** these cover touching cartons, uneven spacing, speed ramps, a full stop, a light drop, slipping cartons, a plain belt and a tilted camera.
- **Carton speed coverage:** about half of the counted cartons get no speed. The system leaves a speed out rather than guess.
- **Real footage:** the detector struggles on video unlike its training data. Retraining on frames from the real camera is the fix most likely to help, but it hasn't been tried.
- **No physical belt was filmed** for this project, and the live test used a simulated camera.

## Setup

Python 3.12 is required. Tested on macOS (Apple M4); the code picks CUDA, Apple GPU or CPU on its own.

```bash
git clone <this repository> conveyor-monitoring && cd conveyor-monitoring
```

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e .
```

```bash
.venv/bin/python tools/make_synthetic.py --only s05_speed_changes,s08_tilted_two_heights
```

The last command renders two 30-second test clips with their ground truth into `data/synthetic/`. It takes about 30 s and gives the same frames every time.

## Reproduce one result

Run the system on the clip where the belt speeds up, slows and stops for 3 s, then score it:

```bash
.venv/bin/python -m conveyor.run --source data/synthetic/s05_speed_changes/video.mp4 --calibration config/calib/synth_top.json --pace fast --run-id s05
```

```bash
.venv/bin/python tools/check_run.py --db runs/live/conveyor.db --run s05 --gt data/synthetic/s05_speed_changes
```

Expected output, identical on the Apple GPU and on CPU (about 27 s and 51 s on an M4):

| Measure | Expected |
|---|---|
| Count | 16 of 16, 0 missed, 0 false |
| Carton speed, steady cartons within ±5% | 100% |
| Belt speed, steady readings within ±5% | 100% |
| Belt speed, all 59 readings within ±5% | 88.1% (lag right after the speed changes) |

To watch it, start the dashboard and open http://localhost:8501:

```bash
.venv/bin/streamlit run app/dashboard.py
```

Run the tests:

```bash
.venv/bin/python -m pytest
```

## Using it on your own belt

1. **Calibrate the camera.** Speeds need to know how pixels map to metres on the belt.
   - With markers: print `print/aruco_markers_A4.pdf`, lay the sheet on the stopped belt, take one frame and run `tools/calibrate.py`.
   - Without markers: `tools/calibrate_quad.py` takes four belt corners and the belt width. Its speeds are only as good as that width.
2. **Set the source** in a copy of `config/default.yaml`: a file path, or a camera URL like `rtsp://user:pass@camera/stream`. Set `calibration` to the file from step 1, and set the count line's position on the belt.
3. **Run the worker** with that config, and the dashboard:
   ```bash
   .venv/bin/python -m conveyor.run --config config/live.yaml
   ```
4. **Try the live path without a camera:** `tools/sim_camera.py` streams a clip in a loop like a camera, and can fake a pulled cable or a restart. See [reports/phase6.md](reports/phase6.md).

The camera should look down at the belt at an angle (about 25° from vertical worked best), not edge-on. A belt with some texture gives the best belt speed. On a plain belt the system says NO READING instead of guessing.

## How it works

```
camera / file ─► reader thread ─► detect (YOLO26s-seg) ─► track (BoT-SORT) ─► count at a line
                 (newest frame,      │                                   └─► carton speed: fit position
                  reconnects,        │                                       over 1 s on the belt plane
                  timestamps)        └─► mask cartons out ─► belt speed: optical flow + phase
                                                             correlation on a top-down belt view
                                     ─► SQLite + CSV ─► Streamlit dashboard
```

- **Detector:** YOLO26s-seg, fine-tuned on real conveyor frames and carton photos. Masks matter: they hide cartons from the belt-speed measurement.
- **Tracker:** BoT-SORT with tuned thresholds. It won a comparison of five trackers on identical detections.
- **Counting:** each track is counted once when its base crosses the line, with a dead-band against jitter.
- **Carton speed:** a carton's top sits above the belt and looks too fast from above. The system measures the edge where the carton meets the belt, so it needs no box heights. A reading is shown only after a second of clean, consistent samples.
- **Belt speed:** two independent methods with confidence checks, which must agree when both answer. Too little texture means NO READING, never 0.
- **Live streams:** a reader thread always hands over the newest frame, so results stay current. The frames it skips are counted. Speeds use each frame's own timestamp. After a lost connection it reconnects with back-off and restarts tracking.

The reasoning behind each choice is in the teaching pages under `docs/`:
- [datasets](docs/task1-datasets.html)
- [models](docs/task2-models.html)
- [trackers](docs/task3-trackers.html)
- [belt speed](docs/task4-belt-speed.html)
- [stack](docs/task5-stack.html)
- [roadmap](docs/task6-roadmap.html)
- [risks](docs/task7-risks.html)
- [live stream](docs/phase6-live-stream.html)
- [the report and the fresh-clone check](docs/phase7-report.html)

## Repository layout

| Path | What's there |
|---|---|
| `src/conveyor/` | the system: `source.py` (file / stream input), `track/` (detector, tracker, counter), `speed/` (calibration, carton and belt speed), `storage.py`, `run.py` (the worker), `synth/` (the simulated-belt renderer), `eval/` (scoring) |
| `app/dashboard.py` | the live dashboard (only reads the database) |
| `config/` | every threshold and setting, one YAML per concern; `calib/` holds camera calibrations |
| `tools/` | command-line tools: generate clips, calibrate, train, evaluate, score runs, simulated camera |
| `tests/` | 123 tests (five need the s08 clip from Setup and skip without it) |
| `reports/` | `evaluation.md` first; then one report per phase (`phase0.md`–`phase7.md`) and `real_footage.md` |
| `docs/` | teaching pages, one per design task |
| `models/` | the fine-tuned detector weights |
| `data/real_gt/` | hand-made ground truth for the three real clips (the videos come from Pexels: IDs 5370836, 5903898, 10472351) |

## Licences

- **Code in this repository:** written for this assignment.
- **Ultralytics YOLO:** AGPL-3.0.
- **The detector weights:** trained partly on OSCD, which is CC BY-NC-SA 4.0 (non-commercial). For commercial use, retrain without OSCD (`config/train.yaml`).
- **The boxes-on-conveyor training frames:** MIT.
- **The Pexels clips:** used under the Pexels licence and not included here.
