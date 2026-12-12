# Real footage check

The brief asks for a working set-up on a real moving surface. I couldn't film one, so this check runs the finished system (Phase 5 worker, unchanged models and settings) on three real conveyor clips from Pexels and scores it against ground truth I made by hand. It answers a narrower question than the synthetic evaluation: does the pipeline still hold up on real video, from cameras it was never set up for?

Short answer: the plumbing holds up and nothing is invented, but the detector misses a lot. On real parcels the system counted 9 of 21 objects with no false counts. Belt speed came out within about 6% of the hand value on the one clip where both could be measured.

## Clips

All three are free under the Pexels licence and were already on disk (`data/raw/pexels/`). Nothing new was downloaded.

| Clip | Length | Camera | What moves |
|---|---|---|---|
| 5370836 | 17 s, 1920x1080, 30 fps | fixed, almost at belt height, looking across the belt | cartons and soft bags; a static stack of cartons stands beside the belt |
| 5903898 | 20 s, 1920x1080, 30 fps | nearly fixed (drifts up to ~30 px), low and oblique | wrapped parcels and cartons, several touching |
| 10472351 | 8 s, 1280x720, 25 fps | fixed, low telephoto view down the belt, shallow focus | parcels riding in blue trays toward the camera |

None of these is a CCTV mount looking down on the belt. All three are much lower and more side-on than the views the system was built and tested for, so this is a hard test.

## Ground truth

Stored in `data/real_gt/ground_truth.json`, made before any scoring.

- **Count.** An object counts if its base crosses the system's count line during the clip. I counted twice by different methods. Pass 1 used a time-slice image of the pixels along the count line, where each crossing object shows up as one block. Pass 2 used contact sheets of frames every 0.33–1 s with the line drawn. The two passes agreed on every clip. Objects already past the line at the first frame, or still on it at the last, are listed as unclear and left out. Trays in 10472351 are carriers and aren't counted.
- **Speed.** On 5370836 and 5903898 I marked the downstream base corner of three cartons each in two frames 1.5–4 s apart, read off zoomed, gridded frames (about ±4 px). I then mapped the marks to the belt plane with the same calibration the worker uses. 10472351 has no hand speeds: its belt-level points (tray bottoms) are blurred or hidden, and marking tray rims or parcel tops, which sit above the belt, would inflate the speed.

## Calibration without markers

These clips have no markers, so `tools/calibrate_quad.py` builds a calibration from four belt corners picked by hand. Two things can't be recovered from the footage:

- **Scale.** The belt's real width is unknown, so I assumed 0.8 m. Every speed here is in "assumed m/s", right up to one unknown factor per clip. The hand marks go through the same calibration, so the percentage comparisons don't depend on that factor.
- **Focal length.** In principle it follows from the rectangle being rectangular. These cameras have almost no roll, though, so the cross-belt direction is parallel to the image rows. Its vanishing point is then at infinity and the constraint gives no answer. The tool detects this and falls back to an assumed 65° field of view. `tests/test_real.py` checks both cases: a turned rectangle recovers f to within 4%, and an unturned one is correctly rejected.

The resulting calibrations are rough. On 5903898 the three hand speeds differ by 10%, which shows how far from metric the mapping is along the belt. On 5370836 the camera is nearly level with the belt, so the four-corner fit is badly conditioned: it puts the visible stretch at 17 assumed metres. Even so, its three hand speeds agree to within 3%.

## Results

The worker ran with `config/real_pexels.yaml`: the same detector, tracker (`botsort_tuned`), speed settings and storage as the synthetic gate. The one difference is the counter block in `config/tracking_oblique.yaml`, which counts on the box's base point rather than its centre and lets a point sit 10% of the line length past the belt edge. The existing config already recommended the base point for oblique cameras. These two settings didn't change any count; the first run with the synthetic counter settings gave the same numbers. Scoring is done by `tools/check_real.py`, and its output is `runs/real/check_real.json`.

### Count

| Clip | Hand | System | Matched | False | Missed |
|---|---|---|---|---|---|
| 5370836 | 6 | 0 | 0 | 0 | all six |
| 5903898 | 9 | 6 | 6 | 0 | parcel hidden behind another carton; blue parcel; black parcel with white end |
| 10472351 | 6 | 3 | 3 | 0 | black parcel beside the large carton; two flat cartons in trays |
| **Total** | **21** | **9** | **9** | **0** | 12 |

![5903898: hand crossings (green) and system counts (red)](figures/real_slit_5903898.jpg)

The figure is a time-slice image along the count line. Each parcel appears once as it crosses, with hand crossings and system counts marked underneath. The same figures for the other two clips are `figures/real_slit_5370836.jpg` and `figures/real_slit_10472351.jpg`.

Every count the system made was a real crossing, and none was double-counted. All the errors are misses, and they come from the detector:

- **5370836.** The detector scores the moving parcels at 0.11–0.33, below the tracker's 0.35 threshold for starting a track. No track forms, so nothing is counted. It does score the static carton stack beside the belt highly, but those never cross the line, so they cause no false counts. The belt is also seen almost edge-on, so the count line is only 70 px long.
- **5903898.** Plain cartons are found at 0.7–0.9 confidence and counted. Black and blue plastic-wrapped parcels score lower; two of the four were missed. The parcel hidden behind the DURU carton is never visible enough to detect.
- **10472351.** Flat cartons lying inside trays show only a thin edge and are mostly missed.

A sensitivity run with the library-default BoT-SORT thresholds (0.25 instead of 0.35, `config/real_pexels_botsort.yaml`, runs `realdef_*`) gave exactly the same counts. The tracker setting isn't the limit; detection is.

### Belt speed

| Clip | Readings | System median | Steadiness (CV) | Hand mean | Difference |
|---|---|---|---|---|---|
| 5370836 | 0% | no reading | – | 1.39 assumed m/s | – |
| 5903898 | 66% | 0.510 assumed m/s | 9.5% | 0.544 assumed m/s | −6.2% |
| 10472351 | 72% | 0.094 assumed m/s | 6.0% | not measured | – |

On 5370836 the belt is dark, plain and seen almost edge-on. The belt-speed stage rejected every frame for lack of texture and reported NO READING throughout instead of a guess. That's the intended behaviour: no reading is better than a wrong one. On 5903898 the readings vary by about 10% over the clip, more than on the synthetic clips. The camera drift and the rough calibration are the likely causes, and I didn't separate them.

### Carton speed

Only four counted cartons got a speed reading; most real tracks were too short or too gappy to pass the reading checks. The one carton with both a reading and a hand mark is the plain cardboard carton in 5903898: the system gave 0.444 against 0.538 by hand, 17.5% low.

All four readings are 6–13% below their clip's belt speed (carton ÷ belt = 0.87 and 0.89 on 5903898, 0.88 and 0.94 on 10472351). On a belt with no slip they should match. On the synthetic clips they matched to within 1%, so this gap is new with real footage. The likely cause is the parallax correction. It uses the camera pose from the calibration, and here the pose rests on a guessed field of view. That's a likely explanation I haven't checked: it would take real footage with a proper marker calibration to separate it from other causes.

## What this shows and what it doesn't

**Shown on real video**
- The whole pipeline runs end to end: detector, tracker, counter, belt speed, carton speed, SQLite, CSV export.
- It made no false counts across 21 objects and three cameras, including a static carton stack next to the belt.
- When it can't measure, it says so instead of reporting a number: no belt reading on an untextured, edge-on belt.
- Belt speed agreed with hand marks to within about 6% on the one clip where both could be measured.

**Not shown**
- Count accuracy on real parcels is low (9 of 21). The detector was never trained on this kind of footage. It finds plain cartons in good view and misses wrapped parcels, flat parcels in trays and grazing views.
- Absolute speed accuracy. The scale is assumed, and the calibrations are rough. The synthetic evaluation, where the true calibration is known, is still the only measure of absolute speed error.
- 45 seconds of footage and 21 objects is too little for firm percentages; treat these numbers as a sanity check.

**What a real installation would need**
- A camera mounted above the belt at the 20–30° tilt described in `docs/phase1-shooting-guide.md`.
- A marker calibration (three markers, about a minute), which gives a metric scale and the true camera pose.
- A few hundred labelled frames from that camera to fine-tune the detector. That is the step most likely to lift the count from 9 of 21, but I haven't run it, so it's untested here.

## Files

| File | What it is |
|---|---|
| `tools/calibrate_quad.py` | calibration from four belt corners, with the vanishing-point check |
| `config/calib/pexels_*.json` | the three calibrations and the corners they came from |
| `config/tracking_oblique.yaml` | counter on the base point, 10% edge margin; everything else as `tracking.yaml` |
| `config/real_pexels.yaml`, `config/real_pexels_botsort.yaml` | worker configs for the main and sensitivity runs |
| `src/conveyor/run.py` | reads the optional `counter.margin_frac` (default 0, so synthetic runs are unchanged) |
| `data/real_gt/ground_truth.json` | hand counts, crossing times and speed marks |
| `tools/check_real.py` | scores a run against the hand ground truth |
| `tests/test_real.py` | 5 tests: focal length from a turned rectangle, rejection of the unturned case, end-to-end four-corner calibration, one-to-one matching, counter margin |
| `runs/real/` | database, exports, `check_real.json` |
| `reports/figures/real_slit_*.jpg` | the time-slice figures |

Full test suite: 108 passed.

To reproduce one clip:

```bash
.venv/bin/python -m conveyor.run --config config/real_pexels.yaml --source data/raw/pexels/5903898-hd_1920_1080_30fps.mp4 --calibration config/calib/pexels_5903898.json --pace fast --run-id real_5903898
```

```bash
.venv/bin/python tools/check_real.py --db runs/real/conveyor.db --prefix real_
```
