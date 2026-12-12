# Evaluation

This page collects every exit-test number from the project, including the ones that failed. Each phase has a full report in `reports/phaseN.md`. Numbers here are copied from those reports and the JSON files they cite.

**In one paragraph.** On simulated belt videos with exact ground truth:
- **Count:** within 5% on every test clip, and 99.5% of cartons counted over a 10-minute run.
- **Belt speed:** within ±5% on every reading from a textured belt. A plain belt gives "NO READING" instead of a false 0.
- **Carton speed:** within ±5% on 96% of cartons, but only about half of the counted cartons get a speed at all.
- **Live stream:** the same results held over 30 minutes of a simulated camera with four outages.

On three real conveyor clips, the system counted only 9 of 21 objects, though with no false counts. Their belt speed came within 6% of a hand measurement. The weak point is the detector on footage unlike its training data.

## How it was tested

There was no physical conveyor to film. Accuracy is measured on two kinds of footage:

1. **Simulated belt videos** (`tools/make_synthetic.py`). A renderer draws a textured belt, cartons of two heights, motion blur, sensor noise and lighting changes, from a camera at a known position. Every carton's position and speed and the belt's speed are known exactly, frame by frame. There are 8 test clips of 30 s, each built for one condition from the brief, plus a 10-minute clip. Clips used to tune thresholds (`data/synthetic_tune`) are separate from the test clips.
2. **Three real clips** (Pexels, free licence) with ground truth I made by hand. Counts were checked in two independent passes; speeds come from hand-marked carton corners. These show how the system does on real video, but they are short (45 s, 21 objects), and their camera calibration had to be estimated.

The detector was fine-tuned on real conveyor frames and real carton photos (OSCD). It never saw a frame of the simulated test clips.

## Exit tests, phase by phase

| Phase | Exit test (from `docs/task6-roadmap.html`) | Result | Verdict |
|---|---|---|---|
| 0 Environment | Smoke test passes and records FPS | 8/8 checks. YOLO26s-seg tracking at 43.4 FPS on an Apple M4. | Pass |
| 1 Data | Test clips never used in training; each clip has a hand count (two counters agree) and measured belt speed | Enforced by `tools/make_split.py`. Simulated clips have exact counts and speeds. No real clips were filmed, so the hand-count part applies only to the 3 Pexels clips added later. | Pass, on simulated clips |
| 2 Detector | Mask mAP50 ≥ 0.85 on test frames; recall ≥ 0.95 on touching pairs | mAP50 **0.990** on 78 real test frames. Touching recall **0.79** on simulated clips (4 of 4 on real test frames, too few to mean much). | **Half: touching recall fails** |
| 3 Tracking + count | IDF1 ≥ 0.90 and count error ≤ 5% on every test clip; 0 double counts on touching clips | Count error ≤ 5% on **8 of 8** clips; **0** double counts. IDF1 ≥ 0.90 on only **5 of 8** (0.828, 0.873, 0.899 on the touching and slip clips). | **Partial: IDF1 fails on 3 clips** |
| 4 Speeds | Belt and carton speed within ±5% when status is ok; plain belt gives NO READING, never 0 | Belt: **100%** within ±5% on all 7 textured clips; plain belt NO READING on all 899 frames. Carton: **99.8%** with the tilted camera; **89–100%** looking straight down. | Pass for belt and for carton speed with the tilted camera. Straight down, carton speed is below 95% on 3 of 7 clips (89.1–94.4%) |
| 5 Storage + dashboard | 10-minute clip runs with no crash; dashboard updates about once a second and its totals match the database | Two 10-minute runs, no crash, 1.0 s refresh, dashboard = database = CSV = worker count. | Pass |
| 6 Live stream | 30-minute stream with auto-reconnect after a pulled network; FPS logged | 30 minutes, 4 injected faults, 2 reconnects, no crash, FPS logged per frame. Simulated camera only. | Pass, on a simulated camera |
| 7 Report | A fresh clone plus the README reproduces the numbers on one test clip | See "Reproducing a result" below and `reports/phase7.md`. | See Phase 7 report |

## The three numbers the brief asks for

### 1. How many objects have passed

| Footage | Counted / true | Missed | False | Error |
|---|---|---|---|---|
| 8 simulated test clips, 30 s each | 1 mistake in total (s04: 37 of 38) | 1 | 0 | ≤ 5% on every clip |
| Simulated 10-minute clip | 399 / 390 | 2 | 11 | +2.3% |
| Same clip streamed live for 30 min (what the camera delivered) | 1,250 stored; 1,220 of 1,226 visible crossings matched | 6 | 29 | recall 99.5% |
| 3 real Pexels clips | 9 / 21 | 12 | 0 | −57% |

- **Tuning set, touching cartons:** the detector misses some touching cartons. The tuning clips, which the counter wasn't scored on, show 8 of 94 touching cartons missed (8.5%). That's a more honest rate for touching cartons than the 1 mistake above.
- **False counts on the 10-minute clip:** the detector sometimes finds half a carton as a separate box (seen in Phase 3), and that half gets counted too.
- **Real clips:** the detector scores real moving parcels at 0.11–0.33 confidence, below the 0.35 the tracker needs to start a track. Lowering the tracker's thresholds to 0.25 didn't change a single count. Plain cartons are found; plastic-wrapped and flat parcels mostly aren't.

### 2. The speed of each object

The tracker follows each carton; its speed is the slope of a straight-line fit to its position over the last second, on the belt plane. A carton's top sits above the belt, which makes it look faster than it is (+10 to +23% here). The system measures the edge where the carton meets the belt instead, so no box heights are needed. It gives no reading when that edge isn't visible.

| Footage | Cartons with a speed | Within ±5% | Median error |
|---|---|---|---|
| Simulated test clips, per reading (status ok) | 17–36% of carton-frames | 89–100% (99.8% tilted camera) | 0.6–1.8% |
| Simulated 10-minute clip, per carton | 199 of 388 counted | 95.8% (steady speed) | 0.34% |
| Live 30-minute stream, per carton | 673 of 1,221 matched | 98.8% (steady speed) | 0.27% |
| Real clip 5903898, one carton vs hand marks | — | −17.5% | — |

- **Coverage is the weak point:** about half of the counted cartons never get a trusted speed. A reading needs a full second of clean samples and a visible camera-facing side. Cartons that are touching, directly under the camera, or poorly masked are left without a speed rather than given a wrong one.
- **"Steady speed":** excludes cartons whose true speed changed by more than 1% while tracked, because a one-second average can't match a value that is moving.
- **Real clips:** carton speeds came out 6–13% below belt speed. They should be equal on a belt without slip. The likely cause is the guessed camera pose on clips without calibration markers; that isn't confirmed.

### 3. The speed of the belt

Measured from the belt surface only, with cartons masked out: optical flow (Lucas-Kanade) and phase correlation on a top-down view of the belt. Both have confidence checks, and they must agree when both answer. When the belt has too little texture, the answer is NO READING, never 0.

| Footage | Readings with a value | Within ±5% | Notes |
|---|---|---|---|
| 7 textured simulated clips | 100% of frames | 100% (median error 0.10–0.15%) | includes ramps 0–0.8 m/s and a 3 s stop |
| Plain (untextured) simulated belt | 0% | — | NO READING on all 899 frames |
| Simulated 10-minute clip | — | 100% of 1,165 steady readings | 0 false zeros |
| Live 30-minute stream | 3,513 of 3,519 | 99.97% of 3,407 steady readings | 2 flagged zeros, both just after the belt really stopped (scoring artifact) |
| Real clip 5903898 | 66% of frames | −6.2% vs hand mean | hand marks themselves spread 10% |
| Real clip 10472351 | 72% | — | no hand speed (no clear marks) |
| Real clip 5370836 | 0% | — | dark, plain belt seen edge-on: NO READING throughout |

- **Lag after a restart:** the displayed value is a 1-second median, so after the belt restarts it shows about 0 for 0.43 s (s05). Against the instantaneous true speed, 83% of s05's displayed values are within ±5%.
- **Slip:** on the slip clip (s06) the belt reads 0.60 m/s and the cartons 0.51 m/s, matching the truth. This is why belt and carton speed are measured separately.

## The conditions the brief names

| Condition | Test clip | What happened |
|---|---|---|
| Objects touching | s03, s04; tuning clips | Count 16/16 and 37/38 with no double counts. Weakest case overall: detector recall 0.79, IDF1 below 0.90, fewer cartons get a speed, 8.5% missed on the tuning set. |
| Uneven spacing | all clips (random gaps 0.35–0.9 m, plus touching groups of 2–3); 10-minute clip | Built into every clip rather than tested alone, so there is no separate number for it. The counting results above include it. |
| Belt slowing or stopping | s05 (ramps and a 3 s stop); 10-minute clip | Belt speed within ±5% throughout; reads 0 while stopped; 0.43 s lag after the restart. Counts exact. |
| Changing light | s04 (light drop), 10-minute clip | Count and belt speed unaffected on s04. Not tested on real footage with flicker or shadows. |
| Cartons slipping on the belt | s06 | Carton and belt speeds differ correctly. IDF1 0.899 (just under the gate). |
| Plain belt with no texture | s07 | NO READING for belt speed, never 0. Counting and carton speed unaffected. |
| Camera angle | s08 (tilted 25°) | Best carton speeds (99.8% within ±5%). Recommended mount. |
| Live stream dropouts | Phase 6 | Silent cable pull, short blip, closed connection, camera restart: reconnected each time, results kept. |

## Speed of the system

| Measure | Value |
|---|---|
| Full pipeline on a file (detect, track, count, both speeds, storage), Apple M4 GPU | 27.9 frames/s (Phase 5); 33.9 frames/s on the 30 s test clip |
| Same, CPU only | 17.7 frames/s on the 30 s test clip |
| Live stream, 30 fps camera | 25.4 frames/s processed (median per minute), 14.1% of frames skipped |
| Delay from frame arrival to its result | median 0.054 s, max 0.53 s |

On a live camera the worker skips frames it has no time for, instead of falling behind. Speeds use each frame's own timestamp, so skipping doesn't distort them. On the 30-minute run, accuracy with 14% skipped was the same as on a file.

## What these tests don't show

- **No physical set-up was filmed.** The brief asks to recreate a belt. Simulated clips replaced it, plus three real clips from the internet. A phone video of anything moving on a surface would be the next test, and the system would run on it unchanged once a calibration is made.
- **Real-footage accuracy is weak and lightly tested:** 21 objects, 45 seconds. The fix most likely to help is fine-tuning the detector on a few hundred labelled frames from the actual camera. It hasn't been tried.
- **No real camera.** The live test used a simulated camera on the same machine. RTSP cameras, network loss that damages frames, and UDP streams are untested.
- **Absolute speeds on the real clips are in "assumed m/s"**, because their belt width (0.8 m) is a guess. Only percentages between the system and hand marks are meaningful there.
- **The simulated renderer is mine.** It models what I thought matters (texture, blur, noise, light, parallax, slip) and leaves out what I didn't think of. `gt.json` in each clip lists the effects not modelled.

## Reproducing a result

The README has the commands. On the 30 s test clip with ramps and a stop (s05), the expected output of `tools/check_run.py` is below. The Apple GPU and the CPU give identical numbers.

| Measure | Expected |
|---|---|
| Count | 16 of 16, 0 missed, 0 false |
| Carton speed, steady cartons within ±5% | 100% (8 cartons) |
| Carton speed, all 16 with a speed, within ±5% | 62.5% (the rest were measured while the belt ramped) |
| Belt speed, steady rows within ±5% | 100% (48 rows) |
| Belt speed, all 59 rows within ±5% | 88.1% |
| Belt "zero while moving" | 1 (0.5 s after the belt stops; the true speed at that moment is 0) |
