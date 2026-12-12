# Phase 4: carton speed and belt speed

**Status: belt speed passes its exit test, and carton speed passes it only with the tilted camera.**
- **Belt speed:** on all 7 textured clips, 100% of readings are within ±5% of ground truth (median error 0.1–0.15%). The plain belt gives NO READING on every frame, never 0.
- **Carton speed, tilted camera (s08):** 99.8% of readings within ±5%.
- **Carton speed, straight-down camera:** 89–100% within ±5%. The rest are short boxes whose detector masks cut off part of the camera-facing side, which my parallax fix relies on.

Exit test from the roadmap: *"Belt and carton speed within ±5% of ground truth when status is ok. The plain-belt clip gives NO READING, never a false 0."*

## What was built

| Item | File | Tested by |
|---|---|---|
| Calibration from ArUco markers on a stopped belt: homography plus camera position | `src/conveyor/speed/calibrate.py`, `tools/calibrate.py` | 3 unit tests; checked against exact cameras (below) |
| Carton speed: tracked masks → belt plane → windowed slope, parallax fix, side-face check | `src/conveyor/speed/objects.py` | 5 unit tests |
| Belt speed: top-down belt map, cartons masked, Lucas-Kanade + phase correlation, gated, fused, smoothed | `src/conveyor/speed/belt.py` | 6 unit tests |
| Evaluation on the 8 test clips | `tools/eval_speed.py`, `config/speed.yaml` | — |
| Calibration clips (belt stopped, three 150 mm markers) | `config/synthetic_calib.yaml` → `data/synthetic_calib/` | — |

Tests: `.venv/bin/python -m pytest` → **88 passed**.

### Calibration

You lay three 150 mm markers on the belt centre line, 45 cm apart, and measure their centres with a tape. The tool averages 30 frames of the stopped belt and fits the homography from all 12 corners. With the lens field of view it also recovers where the camera is.

| Camera | Reprojection RMS | Belt-point error over ±1 m (median / max) | Camera position error |
|---|---|---|---|
| Straight down, 1.6 m | 0.21 px | 2.0 / 5.0 mm | 9.9 mm |
| Tilted 25° | 0.23 px | 1.6 / 3.6 mm | 8.6 mm |

Measured marker sides came out at 149.4–150.0 mm. The synthetic markers are drawn rounded to texture pixels, so about 1 mm of that is the drawing, not the fit.

## Belt speed

Each frame is warped to a top-down belt map (2 mm per pixel). Every detector mask is grown by 25 px (5 cm) and blanked. Two methods each give a reading, and only readings that pass their confidence check are used:

- **Lucas-Kanade** tracks up to 300 belt corners forward and backward. It's trusted only if at least 20 points agree (median absolute deviation ≤ 0.2 px). Corners are picked with an **absolute** strength threshold, so a plain belt yields none instead of its strongest noise.
- **Phase correlation** runs on a strip along a belt edge. It's used only if the strip is nearly carton-free **and has real texture after band-pass filtering**, and it's trusted only if its peak response is ≥ 0.3.

If both pass and agree, the LK value is used. If they disagree, there's no reading. The displayed value is the median of the last 1 s of accepted readings, NO READING once nothing has been accepted for 2 s.

| Clip | True belt speed | Frames with a reading | Median error | Within ±5% |
|---|---|---|---|---|
| s01 slow, spaced | 0.30 | 100% | 0.15% | 100% |
| s02 fast, spaced | 0.80 | 100% | 0.10% | 100% |
| s03 slow, touching | 0.30 | 100% | 0.14% | 100% |
| s04 fast, touching, light drop | 0.80 | 100% | 0.11% | 100% |
| s05 ramps + 3 s stop | 0–0.80 | 100% | 0.15% | 100% |
| s06 cartons slip | 0.60 | 100% | 0.11% | 100% |
| **s07 plain belt** | 0.50 | **0% (NO READING on all 899 frames)** | — | — |
| s08 tilted 25° | 0.50 | 100% | 0.11% | 100% |

The "within ±5%" column compares the displayed value with the true speed over the same readings it was built from. Each raw frame-to-frame reading was also within ±5% on every clip.

**A bug caught by the plain-belt clip.** The first version read **about 0 m/s for 90% of s07** while the belt ran at 0.5 m/s, the exact failure Task 4 warned about:
- Lucas-Kanade refused correctly: too few corners.
- Phase correlation locked onto the strip's static shading (vignetting, which doesn't move with the belt) and reported a confident zero shift.

Real cameras have the same static shading, so this wasn't a quirk of the renderer. **Fix:** the strips are now band-pass filtered, so smooth shading drops out, and phase correlation needs a minimum texture level. A plain strip measures 0.3–3.4, a strip with edge markers 25–29, and the threshold is 8. A unit test now covers this case.

**Lag after a restart (s05):** the 1 s median keeps showing about 0 for **13 frames (0.43 s)** after the belt starts moving again (frames 607–619, true speed 0.11–0.31 m/s). Against the instantaneous true speed, 83% of s05's displayed values are within ±5%, against 100% on the steady clips. A shorter window would respond faster but be noisier. I left it at Task 4's 1 s.

On s06, the belt reads 0.60 m/s while the cartons read 0.51 m/s (their true speed). The gap shows the slip, which is why the two speeds are measured independently.

## Carton speed

### The parallax problem and the fix

The calibration maps pixels onto the belt surface. A carton's top is higher than that, so its pixels map too far from the camera and appear to move faster, by Hc/(Hc−h): **+10% for a 15 cm box and +23% for a 30 cm box** under a 1.6 m camera. The naive version, which maps the mask centroid, shows exactly this: median error 6–11% on every clip, and 4–38% of readings within ±5%.

**The fix needs no box heights.** The one side face a camera sees is the one facing back towards the point on the belt directly below the camera. That face's bottom edge sits on the belt, so it maps correctly and moves at the true speed. So:
- The reference point is the mask's edge nearest that point, measured along the belt.
- When a carton is directly under the camera there is no such side face, so it gives no sample.
- Speed is the slope of a straight-line fit over the last 1 s, using only the same edge.

**The fix's weakness is the detector's masks.** It only works if the mask includes that side face:
- Tall boxes: a wide strip, usually included.
- Short boxes: a thin strip that the detector's masks often leave out, entirely (`runs/phase4/diag_gt10.jpg` shows a 30 cm box with only its top masked) or in part.
- Without the side face, the reading carries the full parallax error.

**The side-face check catches most of these.** The mask's far edge is always a top edge, so it moves k = Hc/(Hc−h) times faster than the base edge when the side face is present, but at the same speed when it's missing. Given the shortest carton on the line (10 cm in the config), readings whose two edges move at nearly the same speed are rejected as "side face not in mask".

### Results (readings with status ok)

| Clip | Readings ok | Median error | **Within ±5%** | Without the side-face check | Naive (no parallax fix) |
|---|---|---|---|---|---|
| s01 slow, spaced | 30% | 1.5% | **92.1%** | 82.6% | 23.1% |
| s02 fast, spaced | 28% | 0.7% | **100%** | 100% | 20.0% |
| s03 slow, touching | 17% | 1.8% | **89.1%** | 47.4% | 3.8% |
| s04 fast, touching | 17% | 0.7% | **100%** | 51.9% | 10.0% |
| s05 ramps + stop | 36% | 0.8% | **95.4%** | 94.6% | 37.7% |
| s06 cartons slip | 18% | 1.3% | **94.4%** | 92.8% | 13.6% |
| s07 plain belt | 19% | 1.7% | **96.7%** | 93.2% | 16.5% |
| **s08 tilted 25°** | 33% | **0.6%** | **99.8%** | 99.0% | 7.7% |

"Readings ok" is the share of all carton-frames that got a reading. The rest were rejected: the carton was directly under the camera or cut by the frame edge, there were too few samples in the window, the fit was noisy (residual > 4 mm), or the side face was missing.

**Per carton** (median of its readings, against its true mean speed), over the 154 cartons that cross the count line:
- 125 got at least one reading.
- Median error 1.1%.
- 11 were off by more than 5%: 4 on s05, where one number per carton can't follow its speed changes, and 7 short boxes on the straight-down clips.
- On s08 (tilted) the worst carton is off by 1.2%.

### Why the tilted camera does so much better

At 25° the camera-facing side of every carton is large and well inside the mask, and the point under the camera is outside most of the view. So the fix almost always has a real base edge to track. Looking straight down, the side faces are thin strips that grow from nothing at the centre of the image.

## Limits (read before trusting the numbers)

- **All of this is synthetic.** The roadmap asks for a check against ArUco and stopwatch timings on real footage. That needs a real clip of the belt (see the shooting guide). The renderer is flat, has no lens distortion and no rolling shutter, and the cartons never tip or rotate.
- **Carton speed is often unavailable:** 17–36% of carton-frames have a reading, and 29 of 154 crossing cartons got none. For the dashboard that's acceptable, since a missing number is honest, but it isn't a speed for every carton.
- **The side-face check needs the shortest carton height** on the line. If much flatter items appear (envelopes, polybags), set it lower, and the check gets weaker.
- **Calibration** used the lens field of view (75°) for the camera's intrinsics. A real camera needs a one-time checkerboard calibration or the phone's published field of view.
- The thresholds (4 mm fit residual, 0.2 px LK spread, phase response 0.3, texture 8) were set from these clips. 6 mm and 8 mm residual limits were tried; they added 2–7 points of coverage but cost accuracy (s03 dropped from 89% to 82–84% within ±5%), so 4 mm stays.

## Options

1. **Mount the camera tilted, about 20–30° along the belt (recommended).** On s08 that gives 99.8% of readings within ±5% and a 1.2% worst carton. This is a setup choice, not code, and I'd add it to the shooting guide.
2. **Use known carton heights** (fixed product sizes, or a height sensor). Then the top face can be corrected exactly, even straight down, without needing the side face.
3. **Better masks.** Train on labels whose masks include the visible side faces. That's slow, and it pairs with the detector work from Phase 2 and Phase 3.

My recommendation is **1**, and to move on to Phase 5 (storage and dashboard), which uses these speeds as they are. The dashboard will show carton speed only for readings marked ok.

## Files

| Item | Path |
|---|---|
| Config | `config/speed.yaml`, `config/calib/layout_synth.yaml`, `config/calib/synth_top.json`, `config/calib/synth_tilt25.json` |
| Per-frame readings | `runs/phase4/speed_<clip>.csv` (cartons: fixed, no-check, naive), `runs/phase4/belt_<clip>.csv` |
| Summary | `runs/phase4/speed_summary.json`, `runs/phase4/eval_speed.log` |
| Calibration clips | `data/synthetic_calib/` |

## Addendum (Phase 5)

Phase 5's 10-minute clip found a gap in the carton-speed method: in touching groups, the neighbour on the camera side hides a carton's camera-facing side face, and those readings came out too fast. A new check (`occlusion_gap_m` in `config/speed.yaml`) now skips such samples. Re-running this report's eight clips with it changed nothing for the worse. The touching clip s03 went from 89.1% to 90.1% within ±5%, and s08 now gives readings on 42% of carton-frames instead of 33%. The numbers above are the original Phase 4 results. See `reports/phase5.md` for the new ones.
