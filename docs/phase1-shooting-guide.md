# Phase 1 shooting guide

This is what to film, how to film it, and what to measure while you're there. Everything else (checks, frame picking, splits) is scripted.

## Kit

- **Belt:** a real conveyor you have permission to film, or a treadmill. A treadmill is fine: its speed is adjustable and it's easy to repeat runs.
- **Cartons:** 6–10 cardboard boxes in **two heights**, about 15–20 cm and 30–35 cm. Write the heights down. The second height is for the parallax test (Task 7).
- **Camera:** a phone on a **rigid** stand or tripod clamped above the belt. Never handheld. Mount it as high as is practical (1.5 m or more) and **tilt it 20–30° along the belt**, so it looks down at the belt from one end, not straight down. Keep the belt's long axis horizontal in the frame.
  - *Why the tilt (Phase 4):* carton speed is measured from the bottom edge of the box side that faces the camera. A tilted camera sees that side face clearly. Looking straight down, short boxes show only a thin strip of side, the detector often leaves it out of the mask, and those readings are lost or rejected. On synthetic footage, 99.8% of carton readings were within ±5% at 25° tilt, against 89–100% straight down.
- **Markers:** print `print/aruco_markers_A4.pdf` at **100% scale** ("fit to page" off).
  - Check the 100 mm ruler on each page with a real ruler. If it's off, reprint.
  - Measure the black square of the big marker (id 20) and write down the real size.
- **Tape:** masking or white tape for stripes on the belt edge, plus two tape lines across the side frame (not the belt) exactly **1.00 m apart**. These are the stopwatch gates.
- **Stopwatch:** the phone's or a second phone's.

## Camera settings (phone)

| Setting | Value | Why |
|---|---|---|
| Resolution / rate | 1080p at 30 fps (or 60) | More frames means more overlap for the tracker |
| Exposure | **Locked**, shutter 1/500 s or faster if the app allows | Stops motion blur (Task 7) |
| Focus | Locked on the belt | Stops focus hunting |
| Format | "Most compatible" (H.264) on iPhone | OpenCV reads H.264 reliably; HEVC is untested here |
| Stabilisation | Off if possible | It warps the image and breaks the calibration |

Phones sometimes record a variable frame rate. `check_clips.py` detects this, and the pipeline always uses real timestamps anyway.

## Before the first clip: calibration clip (camera position A)

1. Stop the belt. Lay three markers flat on the belt's centre line, 45 cm apart, with the middle one in the middle of the view (`config/calib/layout_synth.yaml` shows the layout; copy it and put in your real positions).
2. Measure each marker's centre position along the belt with a tape, and the black square's real side length.
3. Record 5 seconds with the belt stopped. Name it `calib_A.mp4`.
4. Measure the camera lens height above the belt surface. The calibration estimates it too, and the two should agree within a few centimetres; if they don't, check the marker positions.
5. **Don't move the camera after this.** If it moves, record a new calibration clip (`calib_B`, and so on).

## The 8 clips (30–60 s each)

| clip_id | Belt speed | Cartons | Light | Belt surface | Split |
|---|---|---|---|---|---|
| c01_slow_spaced | slow | spaced, mixed heights | even | textured or taped | train |
| c02_fast_spaced | fast | spaced | even | textured or taped | train |
| c03_slow_touching | slow | **touching pairs and rows** | even | textured or taped | train |
| c04_fast_touching | fast | touching | one light switched off mid-clip | textured or taped | val |
| c05_slow_mixed | slow | spaced and touching | even | taped | train |
| t01_touching | medium | touching, **both heights** | even | taped | **test** |
| t02_light_change | medium | spaced and touching | light change | taped | **test** |
| t03_plain | medium | spaced | even | **plain: tape covered or removed** | **test** |

For "slow" and "fast", use two treadmill settings, for example about 0.3 and 0.8 m/s. Write down the treadmill's displayed speed, but don't trust it: we measure the real speed ourselves.

ArUco markers (ids 0–11) go along the belt edge about 30 cm apart, in every clip except t03.

## Ground truth to record for every clip

1. **Belt speed:** time a belt marker between the two tape gates 1.00 m apart, three times; take the median. The script also measures it from the ArUco markers, and the two must agree within 3%.
2. **Hand count:** two people (or you, twice from the video) count the cartons that cross the middle of the view. Both counts must match.
3. **Carton speed:** for at least 10 passes, time one marked carton between the gates.
4. Write everything into `data/clips.csv`. Copy `config/clips_template.csv` and delete the example row.

## After filming

```bash
cd conveyor-monitoring
.venv/bin/python tools/check_clips.py data/raw/*.mp4     # fix or reshoot anything flagged
.venv/bin/python tools/sample_frames.py                  # frames to label, into data/frames/
.venv/bin/python tools/make_split.py                     # refuses if the register has problems
```

Then labelling in CVAT:
- polygon masks, one class `item`, on the sampled frames;
- track IDs on t01–t03 (and one train clip), exported in MOT format.
