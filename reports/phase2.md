# Phase 2: detector fine-tune

**Status: half of the exit test is met. The chosen model is YOLO26s-seg trained with 1,000 OSCD images added (`y26_oscd`). It reaches 0.990 Box mask mAP50 on the real test frames, against a 0.85 target. Touching-carton recall is 0.79 on the synthetic clips, against a 0.95 target. On the real test frames it is 4 of 4, but four cartons are too few to prove anything. This phase is not closed until you decide how to handle the touching-recall gap (options at the end).**

Exit test from the roadmap: *"Winner has mask mAP50 ≥ 0.85 on test clips and recall ≥ 0.95 on touching pairs. Both models' numbers are reported."*

## What was run

Four fine-tunes, all on the Apple M4 (MPS), 640 px, AdamW chosen by Ultralytics (lr 0.00143), seed 0, deterministic mode.

| Run | Model | Training images | Epochs | Batch | Wall time |
|---|---|---|---|---|---|
| `y26_boc` | YOLO26s-seg | 992 (conveyor video only) | 30 | 8 | 120 min |
| `y11_boc` | YOLO11s-seg | 992 | 30 | 8 | 94 min |
| `y26_oscd` | YOLO26s-seg | 1,992 (+1,000 OSCD cartons) | 20 | 4 | 159 min |
| `y11_oscd` | YOLO11s-seg | 1,992 | 20 | 4 | 109 min |

The plan was to give OSCD only to the stage 1 winner. Stage 1 had no clear winner, so both models got the OSCD run (your decision). Settings are in `config/train.yaml`, and each run writes `run_info.json` with the config hash and Ultralytics version (8.4.231).

Validation used the 85-image val split. Every number below comes from the **test** split (78 images that were never used to train or choose checkpoints) or from the synthetic clips.

## Results

Produced by `tools/eval_detector.py`. Raw output: `reports/phase2_eval_<run>.json`.

### Real test frames (78 images, 147 cartons)

| | y26_boc | y11_boc | **y26_oscd** | y11_oscd |
|---|---|---|---|---|
| Box mask mAP50 (gate ≥ 0.85) | 0.990 | 0.985 | **0.990** | 0.990 |
| Box mask mAP50-95 | 0.696 | 0.710 | 0.693 | 0.683 |
| Box box mAP50-95 | 0.764 | 0.761 | 0.767 | 0.770 |
| Box recall at conf 0.25 | 0.980 | 0.986 | 0.993 | 1.000 |
| Touching cartons found (of 4) | 3 | 4 | 4 | 4 |
| Merged touching pairs (of 2) | 0 | 0 | 0 | 0 |
| All-class mask mAP50 (Box, Hand, Person) | 0.721 | 0.718 | 0.684 | 0.700 |

All four clear the mAP target by a wide margin, so this table can't separate them. The test frames come from the same 20-second video as the training frames (in separate time blocks with gaps between them), so these numbers measure that belt, not belts in general.

### Synthetic clips (rendered, exact ground truth)

Every 10th frame of clips s01, s02, s03, s04 and s08. A carton counts only if at least 98% of it is in view. Matching uses box IoU ≥ 0.5.

| | y26_boc | y11_boc | **y26_oscd** | y11_oscd |
|---|---|---|---|---|
| Carton recall (1,176 cartons) | 0.61 | 0.68 | **0.92** | 0.80 |
| **Touching recall (415 cartons, gate ≥ 0.95)** | 0.33 | 0.47 | **0.79** | 0.48 |
| Merged pairs (of 202) | 2 | 4 | 4 | 7 |
| Box false positives | 482 | 1,027 | 449 | 318 |

y26_oscd, per touching clip: s03 (slow) 153 of 206, s04 (fast, light drop) 176 of 209.

### Speed (tracking end to end, BoT-SORT, M4)

| | y26_boc | y11_boc | y26_oscd | y11_oscd |
|---|---|---|---|---|
| FPS, run 1 / run 2 | 40.8 / 41.1 | 40.5 / 40.2 | 41.2 / 39.5 | 40.5 / 39.3 |

All four run at about 40 FPS, well above the 15 FPS budget, so speed doesn't decide anything here. Source: `reports/phase2_fps_controlled.json`.

## Why y26_oscd

- **Adding OSCD made the biggest difference.** For YOLO26s it raised synthetic recall from 0.61 to 0.92 and touching recall from 0.33 to 0.79. Real test scores didn't drop.
- **YOLO26s used the extra data much better than YOLO11s.** With the same data, YOLO11s reached 0.48 touching recall against 0.79. YOLO11s made fewer false positives (318 against 449), but it missed far more cartons. For counting, a missed carton is worse than an extra box the tracker can drop, so recall decides.
- This agrees with the model plan (YOLO26s primary, YOLO11s baseline), but the choice was made on these numbers, not on that plan.

## What was learned about the synthetic misses

Before trusting the low synthetic numbers, I checked whether the matching code was at fault. I drew predictions over frames from s01 and s03 (`runs/phase2/diag/`) and measured how each miss overlapped the predictions, using the stage 1 YOLO26s model:

- **The misses were real.** In s03, 54 of 62 missed cartons had no prediction overlapping them at all, so the model simply didn't see them. The matching code isn't hiding detections.
- **Some false positives are half-cartons.** The model draws a box over part of a carton, often split at the tape line, with IoU 0.3–0.5. These count as one miss and one false positive.
- **Dark blobs on the rendered floor were labelled "Person"** (120 times in s01 alone). This class isn't part of the carton counts, but it shows how different the renders look from the one real video the model was trained on.

Stage 1 had seen one belt, one camera and one lighting setup. OSCD added varied real cartons, and that is what closed most of the gap.

## Problems hit and how they were handled

1. **Batch 16 ran out of memory (stage 1).** Swap reached 5–11 GB and training slowed to 16–25 s per step. Restarting at batch 8 brought it to 1.9 s per step. Ultralytics accumulates gradients up to an effective batch of 64 (`nbs`), so each weight update stays the same size.
2. **Batch 8 ran out of memory with OSCD (stage 2).** OSCD images hold up to 60 masks each. In the first epoch, GPU use grew to 11.7 GB and speed fell from 1.5 to 4.9 s per step. I stopped it and restarted at batch 4, which ran at 1.1 s per step and 6.6 GB. The aborted log is kept as `runs/phase2/stage2_batch8_aborted.log`.
3. **The first FPS numbers were wrong.** Measured right after each training run, stage 1 read 23.6 and 22.4 FPS, and stage 2 read 38.5 and 39.3. No code changed between them, so I re-measured all four back to back, twice, after training had finished: every model gave about 40 FPS. The early numbers were taken while the Mac was still swapping. The FPS fields inside the per-run JSON files are out of date. Use `phase2_fps_controlled.json`.
4. **Training plots were turned off** (`plots: false`). Ultralytics downloads a font (Arial.ttf) the first time it draws plots, and I don't download anything without your approval. The epoch-by-epoch numbers are still in each run's `results.csv`.

## Known limits (read before trusting the numbers)

- **The OSCD comparison isn't perfectly controlled.** Stage 2 differs from stage 1 in three ways at once: more data, 20 epochs instead of 30, and batch 4 instead of 8. Epoch counts differ, but stage 2 made about 33% more optimiser steps than stage 1 (20 × 1,992 against 30 × 992 images). The effective batch is the same, but batch-norm statistics are computed over 4 images instead of 8. The size of the gain (touching recall 0.33 → 0.79) is far larger than these differences would plausibly explain. Still, the report doesn't claim the gain comes from OSCD alone.
- **There's only one real video.** All real train, val and test frames come from one 20-second clip (`IMG_6486`). The 0.99 mAP says the model works on that belt and nothing more.
- **Only 4 real touching cartons.** The touching-recall target therefore has to be judged on the synthetic clips, which have 415. That is a hard stand-in: the renders look simpler than real footage, and the floor blobs are an artefact of the renderer.
- **Hand and Person got worse.** All-class mAP fell (0.721 → 0.684) because OSCD adds only cartons. The project only counts cartons, but hand and person detections would be needed for any safety feature later.
- **One seed per run.** The val split is small (85 images, 148 boxes), so checkpoint choice and val mAP can move by a few points between seeds. The test-set gaps between models on real frames (≤ 0.01) are within that noise. The synthetic gaps (0.79 against 0.48) are not.

## Not done

- Training on the full OSCD set (2,500 images, 3,492 total). At batch 4 that would take about 4.5 h per model on the M4. `config/train.yaml` keeps it as `full` for a cloud GPU.
- Testing on the four Pexels videos. They have no labels, so they can only be checked by eye. That comes in Phase 3 with tracking.

## Options for the touching-recall gap (your call)

1. **Accept and move to Phase 3, with the gap stated.** Real touching cartons: 4 of 4. Synthetic: 0.79. Phase 3's tracker can recover some missed frames, because a carton missed in one frame is often found in the next, and its count-error target (≤ 5%) is what actually matters. Cost: none now.
2. **Train with the full OSCD set on a free cloud GPU.** More varied cartons is what helped most. Cost: setting up Colab or Kaggle and uploading about 250 MB of data. A few hours.
3. **Add synthetic training clips.** Render new clips with different seeds, belts and lighting (never the test clips) and add frames to training. This would likely raise the synthetic score, but partly by teaching the model my renderer, so it would no longer be a fair test.
4. **Record real touching cartons.** This is the real fix for both the data and the evaluation (`docs/phase1-shooting-guide.md`). Cost: a belt or treadmill, some boxes and a phone. About a day including labelling.

My recommendation is **1, then 4 if a belt is available**. Option 3 would make the test score look better without proving the model works on real footage.

## Files

| Item | File |
|---|---|
| Training config and runner | `config/train.yaml`, `tools/train.py` |
| Evaluation config and runner | `config/eval.yaml`, `tools/eval_detector.py` |
| Matching, touching pairs, merges | `src/conveyor/eval/detection.py` (7 tests in `tests/test_eval_detection.py`) |
| Weights (git-ignored) | `runs/phase2/<run>/weights/best.pt` |
| Logs | `runs/phase2/stage1.log`, `stage2.log`, `stage2_batch8_aborted.log`, `eval_stage1.log`, `eval_stage2.log` |
| Results | `reports/phase2_eval_<run>.json`, `reports/phase2_fps_controlled.json` |

Tests: `.venv/bin/python -m pytest` → **55 passed**.
