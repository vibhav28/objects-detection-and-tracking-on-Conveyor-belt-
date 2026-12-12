# Phase 3: tracking and counting

**Status: two of the three exit-test parts pass on the test clips. Count error is ≤ 5% on all 8 clips, and there are 0 double counts on the touching clips. IDF1 ≥ 0.90 holds on only 5 of 8 clips. The cause is the detector: it misses some touching cartons entirely. The tracker can't create a box that was never detected. The separate tuning clips show a more realistic error rate on touching cartons: 8 of 94 cartons missed (8.5%). Read the counting result with that in mind.**

Exit test from the roadmap: *"IDF1 ≥ 0.90 and count error ≤ 5% on every test clip. 0 double counts on the touching-carton clip."*

## What was built

| Item | File | Tested by |
|---|---|---|
| Line counter: segment, direction, dead-band, counts each ID once | `src/conveyor/track/counter.py` | 10 unit tests |
| Detector + tracker, frame by frame, tracker built from YAML; detection cache and replay | `src/conveyor/track/detect_track.py` | live and replay give the same count on s04 (37) |
| Tracking metrics: MOTA, ID switches, IDF1, ignore regions, count scoring per carton | `src/conveyor/eval/mot.py` | 8 unit tests with hand-worked answers, plus 1 against TrackEval |
| TrackEval bridge (HOTA, CLEAR, Identity) | `src/conveyor/eval/trackeval_bridge.py` | identical IDF1/MOTA/IDSW on all 48 runs |
| Per-clip scoring shared by benchmark and tuner | `src/conveyor/eval/track_bench.py` | — |
| Benchmark: every tracker × every test clip | `tools/eval_tracking.py`, `config/tracking.yaml` | — |
| Tracker tuning on separate clips | `tools/tune_tracker.py`, `config/synthetic_tune.yaml` | — |
| Run on any video: annotated MP4, counts CSV, FPS | `tools/track_video.py` | run on 1 synthetic + 4 Pexels clips |

Tests: `.venv/bin/python -m pytest` → **74 passed**.

### How counting works

A carton is counted when its box centre has been seen at least 10 px **before** the line and is later seen at least 10 px **past** it. Each track ID counts once. Points beside the line segment are ignored. This setup prevents most double counts by design:
- Jitter across the line can't count twice, because of the 10 px dead-band.
- An ID switch **after** the line can't count twice, because the new ID was never seen before the line.
- An ID switch **before** the line still counts once, because the old ID never reached the far side.

The price: a carton that is first detected only after it has crossed is never counted. That's a deliberate trade, because a missed count is easier to spot and audit than a phantom one.

### How it was scored

- **Test clips:** the 8 synthetic clips from Phase 1, with exact per-frame IDs and boxes (20,927 scored boxes, 154 cartons crossing the line). They are only scored, never tuned on.
- **Detector:** the Phase 2 pick (`y26_oscd`), conf 0.1, Box class only. Detections are computed once per clip and cached, so every tracker sees identical input.
- **Matching:** IoU ≥ 0.5. Cartons less than half in the frame are ignore regions: a box on one is neither a hit nor a false positive (the MOT17 rule).
- **IDF1 and MOTA:** defined as in the original papers (Ristani 2016; Bernardin & Stiefelhagen 2008), in my own code. **Cross-checked with the official TrackEval** (github.com/JonathonLuiten/TrackEval, commit 12c8791, MIT), fed the same frames in memory: IDF1, MOTA and ID-switch counts are **identical on all 48 tracker × clip runs**. A unit test keeps them in step. TrackEval also gives HOTA (below).

## Results on the test clips

### IDF1 (gate ≥ 0.90)

| Clip | BoT-SORT | BoT-SORT + GMC | ByteTrack | OC-SORT | FastTracker | **BoT-SORT tuned** |
|---|---|---|---|---|---|---|
| s01 slow, spaced | 0.966 | 0.966 | 0.953 | 0.944 | 0.953 | **0.978** |
| s02 fast, spaced | 0.952 | 0.951 | 0.915 | 0.901 | 0.922 | **0.954** |
| s03 slow, touching | **0.838** | 0.832 | 0.779 | 0.784 | 0.779 | 0.828 ❌ |
| s04 fast, touching, light drop | 0.855 | 0.853 | 0.825 | 0.796 | 0.823 | **0.873** ❌ |
| s05 speed changes + stop | 0.958 | 0.956 | 0.942 | 0.936 | 0.941 | **0.978** |
| s06 cartons slip | 0.889 | 0.889 | 0.860 | 0.843 | 0.861 | **0.899** ❌ |
| s07 plain belt | 0.961 | 0.961 | 0.944 | 0.927 | 0.944 | **0.970** |
| s08 tilted, two heights | 0.917 | 0.914 | 0.881 | 0.869 | 0.893 | **0.934** |
| **Mean** | 0.917 | 0.915 | 0.887 | 0.875 | 0.889 | **0.927** |

### Counts (counted / true; then double, false, missed)

| Clip | BoT-SORT | BoT-SORT + GMC | ByteTrack | OC-SORT | FastTracker | **BoT-SORT tuned** |
|---|---|---|---|---|---|---|
| s03 slow, touching | 17/16 · 1 0 0 | 18/16 · 1 1 0 | 16/16 · 0 0 0 | 17/16 · 0 1 0 | 15/16 · 0 1 2 | **16/16 · 0 0 0** |
| s04 fast, touching | 40/38 · 1 3 2 | 41/38 · 1 4 2 | 41/38 · 0 4 1 | 40/38 · 1 2 1 | 38/38 · 1 1 2 | **37/38 · 0 0 1** |
| Other 6 clips | all exact | all exact | all exact | all exact | all exact | **all exact** |
| Counting mistakes, all clips | 7 | 9 | 5 | 5 | 7 | **1** |
| Clips with count error ≤ 5% | 6 / 8 | 6 / 8 | 7 / 8 | 6 / 8 | 7 / 8 | **8 / 8** |

FastTracker's 38/38 on s04 looks perfect but isn't: one double count, one false count and two misses cancel out. That's why every count is matched to a real carton instead of only comparing totals.

### HOTA (TrackEval), mean over the 8 test clips

| BoT-SORT | BoT-SORT + GMC | ByteTrack | OC-SORT | FastTracker | **BoT-SORT tuned** |
|---|---|---|---|---|---|
| 0.827 | 0.827 | 0.755 | 0.736 | 0.756 | **0.832** |

HOTA ranks the trackers in the same order as IDF1. Per clip, it's in `te_HOTA` in `runs/phase3/tracking_all.json`.

### Tracker time per frame (tracker only, M4)

0.15–0.26 ms for every tracker except BoT-SORT with GMC, which takes **2.4 ms**. The whole live loop (decode, detect, track, count) runs at **31 FPS** on the test clips and 31–34 FPS on the 1080p Pexels clips, against a 15 FPS budget.

## The choice: BoT-SORT, tuned

- **BoT-SORT had the best IDF1 on every clip** at library defaults. Tuned, it is best on 7 of 8. On s03 it trails untuned BoT-SORT by 0.010.
- **Tuning removed 6 of the 7 counting mistakes** and cut ID switches from 72 to 19.
- **The tuned settings:** `track_high_thresh 0.35`, `new_track_thresh 0.35`, `match_thresh 0.9`, track buffer 1.5 s. Everything else is the library default, with ReID and GMC off.

**How it was tuned without peeking.** `tools/tune_tracker.py` tried 108 combinations of the four settings above. It ran them on **four separate tuning clips**, rendered with a new seed (1001) and new speeds, lighting and tilt, 94 cartons in all. They're registered as `val` and never scored as test clips. The ranking was fewest counting mistakes first, then highest mean IDF1. The winning settings were then run once on the test clips.

**Why it helps.** Raising the thresholds from 0.25 to 0.35 stops the low-confidence half-carton boxes (next section) from starting tracks of their own.

**Camera-motion compensation (GMC):** Task 3 predicted it would do nothing useful here, or hurt. Measured: no better on any clip, slightly worse on both touching clips (one more false count on s03, one more on s04), and 14 times slower. It stays off.

## What actually limits the result

I looked at every wrong count and every ID switch on the spaced clip (images in `runs/phase3/diag_*.jpg`).

1. **Half-carton boxes cause the double and false counts.** On touching clips the detector sometimes splits one carton in two at the tape line, giving two boxes at confidence 0.16–0.29 that both get tracked and counted. At library defaults the same fault also creates duplicate tracks on single cartons. Most of untuned BoT-SORT's 14 "ID switches" on the easy s01 clip are the scorer alternating between two tracks on one carton. Raising the thresholds to 0.35 suppresses most of these boxes.
2. **Undetected cartons cause the misses, and the low IDF1.** On the tuning clips, 6 of the 8 missed cartons had **no tracked box at all** as they crossed the line. The other 2 were first tracked only after crossing, which the counter rightly refuses to count. On the touching test clips, ID precision is 0.92–0.96 with only 1–2 ID switches, but ID recall is just 0.75–0.80. The tracks that exist are correct; whole stretches of some cartons are simply missing. This is Phase 2's touching-recall gap (0.79) showing up again in tracking.
3. **s06 (slip)** misses 0.90 by 0.001. It has 27 track IDs for 19 cartons, so some cartons are tracked in pieces. I haven't found out why slipping cartons fragment more often, and I won't guess.

## Tuning clips: the less flattering numbers

Same code and settings, on the 4 tuning clips (`runs/phase3/tracking_tune_clips.json`):

| Clip | IDF1 | Counted / true | Double | False | Missed |
|---|---|---|---|---|---|
| t01 touching, 0.5 m/s | 0.739 | 27 / 31 | 0 | 0 | 4 |
| t02 touching, dim | 0.848 | 28 / 31 | 0 | 0 | 3 |
| t03 spaced, 15° tilt | 0.888 | 12 / 12 | 0 | 0 | 0 |
| t04 touching, stop and restart | 0.779 | 19 / 20 | 0 | 0 | 1 |

On these clips the count is short by 8 of 94 cartons (8.5%), and by up to 13% on one clip. That's worse than on the test clips. The settings held up: there are **no** double or false counts on either set. But on touching cartons the misses vary a lot from clip to clip. The test clips' near-perfect counts shouldn't be read as "about 1 miss in 154" for touching cartons in general.

## Real footage (Pexels, no ground truth)

The full pipeline ran on all four clips (`runs/phase3/videos/<clip>/video.mp4`). These clips are oblique, cluttered and mostly not cartons, and there's no hand count, so they show only that the code runs on real 1080p video at 31–34 FPS. They say nothing about counting accuracy. What I saw:
- Many real parcels are detected, and some are missed (for example the white box in 5370836).
- A stack of boxes standing beside the belt in 5370836 is detected too. That's why the count line is now a segment drawn across the belt only.

## Not done

- **A count on real footage.** It needs a hand-counted real clip (`docs/phase1-shooting-guide.md`).
- **DeepOC-SORT and TrackTrack**, both shipped with Ultralytics, weren't run. Both are built around appearance ReID, which can't tell identical cartons apart. TrackTrack also hooks into Ultralytics' own prediction loop, so it doesn't fit the replay benchmark.

## Options

1. **Accept and move to Phase 4 (speeds), with the limit stated.** Counting is the factory metric, and it has no double or false counts on either clip set. Misses on touching cartons, 0–13% per clip, are the known weakness, and they trace back to the detector.
2. **Improve the detector first** (the Phase 2 options again: the full OSCD set on a cloud GPU, or real touching-carton footage). This is the only change that raises both IDF1 and the touching count.
**Update:** you chose option 1 plus the TrackEval cross-check. TrackEval is installed and matches my metric code exactly (see "How it was scored"). Installed with your approval: TrackEval at commit 12c8791 (GitHub zip, about 261 KB, `--no-deps`), and scipy 1.18.1 (20.5 MB wheel), which TrackEval needs. The PyPI package `trackeval` was not used, because it's published from an unofficial fork. TrackEval still uses `np.float`/`np.int`, which NumPy 2 removed; `trackeval_bridge.py` restores those aliases before importing it, so TrackEval's code is unchanged. The speed work in Phase 4 doesn't depend on the touching-carton misses. Detector work fits best once real footage exists.

## Files

| Item | Path |
|---|---|
| Config | `config/tracking.yaml`, `config/botsort.yaml`, `config/synthetic_tune.yaml` |
| Results, test clips | `runs/phase3/tracking_all.json` / `.csv`, `runs/phase3/eval_tracking.log` |
| Results, tuning clips | `runs/phase3/tracking_tune_clips.json`, `runs/phase3/tune_results.json` (all 108 settings) |
| Annotated videos | `runs/phase3/videos/` |
| Tuning clips | `data/synthetic_tune/` (registered as split `val`) |
