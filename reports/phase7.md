# Phase 7: README, evaluation and demo

**Status: exit test passed, with one step not run.**
- A clean clone, following the README, reproduced the test-clip numbers exactly.
- All 123 tests passed in that clone.
- **Not run:** installing the packages into a brand-new environment. That would download several hundred MB from PyPI. The clone used the project's existing environment, and I checked that `requirements.lock` matches it exactly.

Exit test from the roadmap: *"A fresh clone + README reproduces the numbers on one test clip."*

## What was made

| Item | File |
|---|---|
| README: what it does, results, setup in 4 commands, one reproducible result with expected numbers, how to use it on a real belt | `README.md` |
| Evaluation: every exit-test number from Phases 0–6 and the real clips, failures included | `reports/evaluation.md` |
| Demo video, 2:07, built from the system's own output | `reports/demo.mp4` (9.8 MB), script `config/demo.yaml`, builder `tools/make_demo.py` |
| Dashboard screenshots for the demo (headless Chrome, empty temporary profile) | `tools/snap_dashboard.py` |
| Annotated video output from the worker (`--save-video`, `--video-from`) | `src/conveyor/run.py`, tested in `tests/test_worker.py` |
| What a clone contains | `.gitignore` |
| Teaching page | `docs/phase7-report.html` |

## The fresh-clone test

The project folder isn't a git repository, and you asked me not to make it one. So I copied the project into the scratch folder, made a throwaway repository there that respects `.gitignore`, and cloned that.

**The clone:** 136 files, 31 MB. The weights are 23 MB of that, the demo video 10 MB. Then, inside the clone:

1. `tools/make_synthetic.py --only s05_speed_changes,s08_tilted_two_heights` rendered the two test clips in 25 s. They are pixel-identical to the originals: I compared all 900 decoded frames of s05, and its ground-truth files match.
2. The worker and `tools/check_run.py` on s05 gave exactly the expected numbers in the README:

| Measure | Expected (README) | Clone |
|---|---|---|
| Count | 16 of 16, 0 missed, 0 false | 16 of 16, 0 missed, 0 false |
| Carton speed, steady, within ±5% | 100% | 100% |
| Carton speed, all, within ±5% | 62.5% | 62.5% |
| Belt speed, steady, within ±5% | 100% | 100% |
| Belt speed, all 59 rows, within ±5% | 88.1% | 88.1% |

3. `pytest`: **123 passed**.

**Different machines.** The same clip run on the Apple GPU and on the CPU gives identical numbers (27 s against 51 s). A reviewer without an Apple GPU should see the same table.

## Fixes the clone test forced

The first attempt failed in four ways that a reviewer would have hit:

1. **Weights lived in `runs/`**, which isn't part of a clone. Copied to `models/conveyor-y26s-seg-oscd.pt` (same SHA-1) and pointed the configs at it.
2. **`device: mps` was hard-coded**, which fails on Linux and Windows. It's now `device: auto`: CUDA, then Apple GPU, then CPU.
3. **Four tests called `.venv/bin/python` by path.** They now use the Python that runs the tests. Tests that need the s08 clip skip with a message saying how to make it.
4. **`requirements.lock` was missing `scipy` and `trackeval`**, added in Phase 3. Without them, the test that cross-checks my tracking metrics against the official TrackEval would quietly skip. The lock now matches the environment line for line.

## Other fixes found while making the demo

- **The dashboard never noticed a new database.** If it was opened before the worker created the database, it said "No results yet" for good. It now checks every 2 s and loads the run once the database appears. Checked with a live run, and the dashboard tests still pass.
- **Wording for live streams.** The status line says "Stream time" and "behind real time" for a camera, and "s of stream processed" when the run ends.

## The demo video

`reports/demo.mp4`, 2 min 7 s, 1280×720, no sound, captions on screen.

**What it shows**
- **Five simulated conditions:** touching cartons with a light drop, a slow-down and stop, slipping cartons, a plain belt, and the tilted camera.
- **Three dashboard screenshots:** live, cable pulled, reconnected.
- **The real clip 5903898.**
- **Cards** for the results and next steps.

**How it was made**
- Every frame of footage is the worker's own annotated output (`--save-video`), not a mock-up.
- The demo runs counted exactly what the captions say: 37 of 38 on s04, all 16 or 17 on the other simulated clips, 6 on the real clip.
- It has no narration. If a voice-over is wanted, the captions are the script.

## What this doesn't show

- **Installing from scratch.** `pip install -r requirements.lock` in a new environment hasn't been run, because it downloads from PyPI. The lock matches the working environment exactly, so it should work on macOS. On Linux, torch's default wheels differ; I haven't tested that.
- **Python versions.** The README asks for Python 3.12. Other versions aren't tested (`pyproject.toml` allows only 3.12).
- **Windows.** Untested. The demo tools use macOS paths (the Helvetica font, the Chrome app), but they aren't needed to run or check the system.
## Licences in the repository

These are stated in the README:
- **Detector weights:** trained partly on OSCD, which is CC BY-NC-SA 4.0. If the repository is public, the weights carry that non-commercial condition. For commercial use, retrain without OSCD.
- **Ultralytics:** AGPL-3.0.
- **Pexels clips:** not included.

## Reproduce

The README's Setup and "Reproduce one result" sections are the commands. The demo:

```bash
.venv/bin/python tools/make_demo.py --spec config/demo.yaml --out reports/demo.mp4
```

It needs the annotated clips in `runs/demo/`. The commands that make them are at the top of `config/demo.yaml`.
