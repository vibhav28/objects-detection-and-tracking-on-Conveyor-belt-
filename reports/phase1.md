# Phase 1: data (in progress)

**Status: exit test met for the synthetic clips and the training dataset is built. Real footage is still optional; without it, accuracy claims rest on synthetic clips plus one public test video.**

Exit test from the roadmap: *"Test clips are never used in training. Each clip has a hand count (two counters agree) and measured belt speed."* `tools/make_split.py` now enforces both rules, but there are no clips yet.

## Done

| Item | File | Verified by |
|---|---|---|
| Printable ArUco sheets (12 × 50 mm, 1 × 150 mm, 100 mm print-scale ruler) | `print/aruco_markers_A4.pdf`, `tools/make_markers.py` | All 13 markers detected from the generated pages at 49.95 / 149.94 mm |
| Clip quality checker | `src/conveyor/data/clip_qc.py`, `tools/check_clips.py` | Unit tests + run on the Phase 0 clips |
| Frame sampler (every 0.5 s, skips near-duplicates) | `src/conveyor/data/sample_frames.py`, `tools/sample_frames.py` | Unit tests |
| Clip register + clip-level split, with validation | `src/conveyor/data/register.py`, `tools/make_split.py`, `config/clips_template.csv` | Unit tests |
| Shooting guide | `docs/phase1-shooting-guide.md` | — |
| Package setup | `pyproject.toml` (installed in `.venv` with `pip install -e .`) | — |

Tests: `.venv/bin/python -m pytest` → **48 passed** (22 clip tools, 10 dataset builder, 16 synthetic generator).

## What the checks catch

- **Clip QC** flags:
  - effective FPS below 15;
  - clips shorter than 20 s;
  - variable frame rate;
  - dropped-frame gaps;
  - timestamps that don't increase;
  - probable blur;
  - dark or overexposed footage.

  Every flag reports the measured value, so the thresholds can be tuned.
- **The register validator** refuses to split if:
  - hand counts disagree or are missing;
  - belt-speed ground truth is missing;
  - a public clip (no ground truth) is put into train/val/test;
  - the test split lacks a touching-carton clip, a plain-belt clip, or two box heights.

## Bugs found and fixed while building

1. **A cut-line border made the detector measure 58 mm for a 50 mm marker.** It found the printed rectangle instead of the marker's edge, which would have scaled every speed by about 16%. Fixed by using short corner ticks well away from the marker. Re-verified: 49.95 mm.
2. **A 15.0 fps clip was flagged as below 15.0 fps** because of floating-point rounding. Fixed with a 0.5 fps tolerance.

## Not done / not tested

- No real footage has been recorded or checked.
- An iPhone HEVC `.mov` file hasn't been tested with OpenCV 5.1 (the guide recommends H.264).
- The CVAT setup isn't decided: the hosted app.cvat.ai needs an account you'd create; self-hosting needs Docker.

## Training dataset (`data/datasets/conveyor_v1`)

Built by `tools/build_dataset.py` from `config/dataset.yaml`. The code is in `src/conveyor/data/build_dataset.py` and the tests in `tests/test_build_dataset.py`. One command rebuilds it identically.

### Sources

| Source | Licence | Use | What we took |
|---|---|---|---|
| boxes-on-conv v1 (Roboflow, `boxes-jdugd`), YOLOv8 segmentation export | MIT | train / val / **test** | 564 unique frames from one overhead video; classes Box, Hand, Person |
| OSCD, part of the Stacked Carton Dataset (`OSCD.zip`, Google Drive link in the SCD repo) | **CC BY-NC-SA 4.0** | train only | 2,500 of 7,401 train images; 47,227 carton polygons as Box |
| Pexels clips 5903898, 4156510, 5370836, 10472351 | Pexels licence | demo / robustness only, never scored | 4 videos in `data/raw/pexels` |

### Split

| Split | Images | Box | Hand | Person |
|---|---|---|---|---|
| train | 3,492 (992 boxes-on-conv + 2,500 OSCD) | 49,139 (1,911 boxes-on-conv) | 1,102 | 1,111 |
| val | 85 | 148 | 91 | 79 |
| test | 78 | 147 | 122 | 117 |

- **The split is by time, not random.** Roboflow's own split was random: val and test frames sat between train frames from the same video, which leaks. We cut the video into 20 blocks of 30 frames and gave whole blocks to train, val or test. At every boundary between splits we dropped 5 frames from the lower-priority side (45 frames in total). The closest frames in two different splits are now 6 apart.
- **The blocks are chosen so boxes are shared fairly.** Boxes are very unevenly spread through the video: some blocks have about 120, others 0–9. A plain random choice gave the test split far too few boxes. The builder now tries 2,000 seeded block assignments and keeps the one where val and test each get about 15% of the frames *and* about 15% of the Box instances. The result: frames 69/16/15%, boxes 70/15/15%. Block map: `V--V--T---------T-VT`.
- **Val and test are boxes-on-conv only.** The verifier fails the build if an OSCD image appears there.

### Checks that passed

- Every image has a label file and every label file has an image.
- Every label line is a polygon (at least 3 points), with a valid class and coordinates in [0,1].
- Six random samples were drawn with their polygons; the masks line up with the boxes, hands and people.

> **Correction (Phase 2):** the class counts in this table were first reported too low (for example, test Box 117 instead of 147). Roboflow's label files have no final newline, and the shell command used to count them glued the last line of each file onto the next file's first line. The counts above are from a per-file count. The split and its 15% balance were computed correctly, per file, from the start.

### Known limits (read before trusting the numbers)

1. **Most val/test images are augmented copies.** Roboflow kept no clean original for frames it had put in its own train set: each such frame only exists as 3 augmented versions (flip, ±15° rotation, shear, ±25% brightness). For those frames we used the copy with the least rotation border. Only 13 of the 163 val/test images are true originals, and `manifest.csv` marks which ones. The labels are still correct, but test images are a bit more distorted than real camera frames.
2. **The images are stretched to 640×640.** Roboflow did this in pre-processing. Real video will be letterboxed, so box shapes differ a little between training and use.
3. **The test set is small:** 147 boxes from one video and one camera, with only **2 touching pairs**. It gives a sanity number, not a general accuracy claim. Real accuracy claims will come from our own and synthetic clips.
4. **OSCD dominates the boxes in train: 96% of Box instances.** Some OSCD images are shelves of retail packs rather than shipping cartons. Phase 2 should train with and without OSCD and keep whichever scores higher on the boxes-on-conv test set.
5. **OSCD is licensed non-commercial.** A model trained with it is fine for this assignment. If the company wants to use the model in production, retrain without OSCD.
6. Hand and Person are labelled only in boxes-on-conv. In OSCD images, any people are unlabelled, so they count as background.

## Synthetic belt videos (`data/synthetic`)

Built by `tools/make_synthetic.py` from `config/synthetic.yaml`. The code is in `src/conveyor/synth/` (`geometry.py`, `belt_video.py`) and the tests in `tests/test_synthetic.py`. These clips are the only data where belt speed, carton speeds and the count are known exactly, so they are how we prove speed accuracy in Phases 3–4. They are evaluation clips only, never used for training.

Each clip is 30 s, 1280×720, 30 fps, H.264, and has these files:
- `gt.json`: camera, belt-to-image homography, expected count with crossing frames, and every carton's size;
- `frames.csv`: belt speed per frame;
- `objects.csv`: per carton per frame, its position, speed, height, image box, and footprint/top-face pixel.

They're registered in `data/synthetic/clips.csv`, which passes the same validator as real clips.

| Clip | Mirrors | What it tests | Count |
|---|---|---|---|
| s01_slow_spaced | c01 | baseline, 0.30 m/s | 9 |
| s02_fast_spaced | c02 | 0.80 m/s, motion blur | 26 |
| s03_slow_touching | c03 | touching pairs and rows | 16 |
| s04_fast_touching_light | c04 / t02 | touching at 0.80 m/s; light drops to 55% at 14.5 s | 38 |
| s05_speed_changes | — | 0.3 → 0.8 m/s ramp, 3 s full stop, restart at 0.5 | 16 |
| s06_slip | — | cartons move at 0.85× belt speed, so object speed ≠ belt speed | 17 |
| s07_plain_belt | t03 | featureless belt: belt speed must be NO READING | 16 |
| s08_tilted_two_heights | t01 | camera tilted 25°, cartons 15 and 30 cm tall (parallax) | 16 |
| calib_synth | calib_A | belt stopped, 150 mm marker id 20 | — |

The count is the number of cartons whose footprint centre crosses the line X = 0 during the clip. Cartons already past the line at the start, or not yet at it at the end, are not counted.

### Proof that the pixels match the ground truth

- **Geometry:** the camera projection and the belt homography agree exactly for the top-down camera, a 25° tilt along the belt and a 20° tilt across it. A carton top at height h moves Hc/(Hc−h) times faster in pixels than the belt (unit tests).
- **Cartons:** a drawn carton changes pixels only inside its projected 3D box, and fills more than 95% of its top face (unit tests, both camera angles).
- **Calibration marker:** OpenCV detects it at 149.3 mm (top-down) and 149.4 mm (tilted), against a true 150 mm.
- **Belt speed from the final compressed videos:** plain Lucas-Kanade on the belt with cartons masked out, measured every 15th frame:

| Clip | Median error | Worst |
|---|---|---|
| s01 (0.30 m/s) | 1.3 mm/s | 2 mm/s |
| s02 (0.80 m/s) | 0.6 mm/s | 3 mm/s |
| s05 (varying, incl. stop) | 0.8 mm/s; standstill reads 0.000 | 3 mm/s |
| s08 (tilted, 0.50 m/s) | 1.1 mm/s | 5 mm/s |
| **s07 plain belt** | **353 mm/s (70%)** | 499 mm/s |

The s07 row is the intended trap. On a featureless belt, plain optical flow returns confident-looking garbage. Phase 3's belt-speed module must detect this and report NO READING instead.

### Bugs found while building

1. **Texture aliasing: +3% speed bias, and the 150 mm marker measured 145.8 mm.** The belt texture was drawn at 700 px/m and shrunk to about 260 px/m without smoothing, so the pattern shimmered as it moved. Fixed by rendering the texture at the camera's finest resolution on the belt. Error now under 1.3% on clean frames.
2. **A crash when drawing cartons** (wrong number type passed to the perspective warp). It wasn't caught because no test drew a carton. Added the carton-pixel test.
3. **A failed render was reported as success** because piping the output through `grep` hid the exit code. Re-ran with `pipefail`.
4. **The plain-belt test was wrong at first.** OpenCV's corner threshold is relative to the strongest corner in the image, so noise alone gave "features". The test now uses absolute corner strength.

### Known limits

- Real cameras add lens distortion, rolling shutter, belt sag and cartons that tip or turn. None of these are modelled. A real clip is still the only test of those.
- Cartons are clean rendered boxes. The detector will find them much more easily than real cartons, so detection and count accuracy on these clips is an upper bound. Speed accuracy, which depends on geometry, is the part these clips prove.
- Side walls are flat-shaded, there are no shadows from cartons, and no hands or people.
