# Phase 5: storage and live dashboard

**Status: exit test passed.**
- A 10-minute clip ran end to end twice with no crash.
- The dashboard refreshed every 1.0 s.
- Its numbers equal the database, the CSV exports and the worker's own count.

The long run also exposed a carton-speed problem with touching cartons, which I fixed. Carton speeds within ±5% went from 83% to 96% on that clip. Details below.

Exit test from the roadmap: *"A 10-minute clip runs end to end with no crash. The dashboard updates about once a second and its totals match the database."*

## What was built

Two programs, one database. The worker does all the vision work and is the only writer. The dashboard only reads.

| Item | File | Tested by |
|---|---|---|
| Storage: SQLite in WAL mode, CSV exports, files swapped in whole | `src/conveyor/storage.py` | 9 tests |
| Worker: video → detect → track → count + carton speed + belt speed → storage | `src/conveyor/run.py`, `config/default.yaml` | 3 tests on a real clip: finish, Ctrl-C, crash |
| Dashboard: latest frame, count, both speeds, history charts, CSV downloads | `app/dashboard.py` | 3 headless tests (Streamlit's `AppTest`); live check in a browser |
| Run checker against ground truth | `tools/check_run.py` | used on the exit-test runs |
| 10-minute test clip | `config/synthetic_long.yaml` → `data/synthetic_long/l01_ten_minutes/` | — |
| Hidden-side check for carton speed (new, see below) | `src/conveyor/speed/objects.py` | Phase 4 clips re-run |

Tests: `.venv/bin/python -m pytest` → **103 passed**.

How to run it:

```bash
.venv/bin/python -m conveyor.run --config config/default.yaml
```

```bash
.venv/bin/streamlit run app/dashboard.py
```

### Storage

`runs/live/conveyor.db` has four tables:

| Table | Holds |
|---|---|
| `runs` | One row per run: source, status (`running`, `finished`, `stopped` or `crashed`, with the error text), model, tracker, calibration, and the full settings with their hash |
| `items` | One row per counted carton: when it crossed, how long it was tracked, its speed and how many readings that speed is the median of |
| `belt_speed` | A row every 0.5 s: the smoothed speed, status (`ok`, `holding` or `no_reading`), the raw LK and phase readings, and why a method gave nothing |
| `progress` | One row per run, rewritten every second: the worker's heartbeat, video time, count, processing rate and lag |

Design decisions:
- **No reading is stored as NULL, never 0.** It stays an empty cell in the CSV, and the dashboard shows NO READING or a grey gap in the chart. A test checks this all the way through.
- **Carton speed can arrive after the crossing.** A carton is often counted before it has a full second of clean readings, so its row is updated as readings come in. The stored speed is the median of all the carton's ok readings.
- **WAL mode** lets the dashboard read while the worker writes. A test holds a write transaction open and checks that a reader still gets the last committed state, without waiting.
- **Files are swapped in whole:** the latest frame (`frames/<run>.jpg`) and the exports (`exports/<run>/items.csv`, `belt_speed.csv`, `summary.json`) are written to a temp file and renamed into place, so a reader never sees half a file.
- **Read-only access:** the dashboard uses `PRAGMA query_only`, not a read-only URI. A read-only URI fails once the worker has exited and its WAL files are gone, and a test covers that case.

### Worker

Per frame:
1. The detector runs on all classes, and their masks are blanked out of the belt image.
2. BoT-SORT (tuned) tracks the Box detections.
3. The line counter counts them. The line is set in belt metres in the config and turned into image pixels with the calibration.
4. Each track gets a carton-speed sample.
5. Belt speed is measured.

Writes:
- SQLite is committed and the heartbeat updated once a second.
- The latest frame is replaced twice a second.
- The CSV exports are rewritten every 10 s.

Shutdown:
- Ctrl-C or SIGTERM finishes the run cleanly with status `stopped`.
- An exception is recorded as `crashed` with its message, and the process exits non-zero. Both are tested.

`pace: realtime` plays a file at its own frame rate, like a camera. `pace: fast` runs as fast as it can.

### Dashboard

A Streamlit fragment re-reads the database every second. The video loop never runs inside Streamlit: Streamlit re-runs its script from the top on every interaction, which would restart a video.

The page shows:
- The run's status line: heartbeat age, video time, processing rate and lag. If a running worker stops writing for more than 5 s, it says the worker may have been killed.
- Four numbers: cartons counted, belt speed, last carton speed and mean carton speed.
- The latest annotated frame and a table of the latest cartons.
- Charts of belt speed (no-reading gaps shaded, never drawn as 0), carton speeds and the count over time.
- Download buttons for the CSVs.

By default it follows the newest run. Switching that off gives a run picker.

## Exit test: 10-minute clip

The clip is a new synthetic clip, `l01_ten_minutes` (18,000 frames), with a 25° tilted camera as recommended in Phase 4. It mixes what the short clips test one at a time:
- belt speeds of 0.3, 0.8, 0.5 and 0.3 m/s, with ramps between them;
- a 20 s stop and restart;
- spaced cartons, and touching groups of 2–3 (40% of groups);
- two carton heights;
- a 60 s light drop.

It was rendered for this test and never used for training or tuning.

Both runs used `pace: realtime`, with the dashboard open in a browser the whole time.

| Check | Run 1 (`gate_l01`) | Run 2 (`gate_l01_b`, final code) |
|---|---|---|
| Frames processed / crashes | 18,000 / none | 18,000 / none |
| Wall time for 600 s of video | 679 s | 649 s |
| Processing rate | 26.7 frames/s | 27.9 frames/s |
| Peak memory (worker) | 745 MB | 746 MB |
| Count: worker = database = dashboard = CSV | 399 = 399 = 399 = 399 | 399 = 399 = 399 = 399 |
| `summary.json` equals SQL on the stored rows | yes | yes |

**The dashboard refreshes every second.** I recorded every change of the status line in the browser:
- The median gap was 999.7 ms, and 80% of gaps fell between 999.5 and 1000.6 ms.
- When the browser pane was hidden, the browser slowed the page's timers. The server side kept pace: the heartbeat was never more than about 1 s old.
- When the worker began the second run, the dashboard switched to it without a reload.

### Accuracy on the 10-minute clip (from `tools/check_run.py`)

| | Run 1 | Run 2 (final) |
|---|---|---|
| Count (true 390) | 399 (+2.3%): 2 missed, 11 false | same |
| Belt speed within ±5% (steady readings) | 100% of 1,165 | 100% of 1,165 |
| Belt speed zero while moving | 0 | 0 |
| Carton speed within ±5% (steady cartons) | **83.1%** of 219 | **95.8%** of 191 |
| Carton speed median error | 0.47% | 0.34% |
| Counted cartons with a speed | 219 of 388 | 191 of 388 |

"Steady" means the true speed varied by less than 1% while the carton was tracked. During a ramp, one number per carton can't match a speed that keeps changing. The belt status was `ok` on every sample: this belt is textured, and the plain-belt case is covered by s07 in Phase 4.

## What the long run found: hidden side faces

Run 1's carton speeds were much worse than Phase 4's tilted clip (83% against 99.8% within ±5%). Breaking them down showed why:

| Cartons in run 1 | Within ±5% |
|---|---|
| Travelling alone | 99% (130) |
| In a touching group of 2 | 63% (35) |
| In a touching group of 3 | 57% (54) |

Every miss read too fast, which is the parallax error coming back. When cartons touch, the neighbour on the camera side hides this carton's camera-facing side face. The near edge of the mask is then a top edge, or the line where the neighbour cuts it off, not the base edge. Phase 4's side-face check catches the full case but not the partial ones. The short Phase 4 clips had too few touching cartons under a tilted camera to show this.

**The fix** (`reference_points` in `objects.py`): a carton gives no sample when another carton's mask, mapped onto the belt, reaches within 2 cm of its near edge from the camera side and overlaps it across the belt. That is what a hidden side face looks like from the camera.

**Order of checking, because the fix came from the test clip:**
1. I set the 2 cm gap in advance and didn't tune it.
2. I re-ran all eight Phase 4 clips first. Nothing got worse, and the touching straight-down clip s03 improved from 89.1% to 90.1% within ±5% (table below).
3. Only then did I re-run the 10-minute clip.

The 95.8% on the 10-minute clip is still measured on the clip that prompted the fix, so treat it as optimistic until it holds up on another clip.

| Phase 4 clip | Carton readings ok: before → after | Within ±5%: before → after |
|---|---|---|
| s01 slow, spaced | 30.5% → 30.4% | 92.1% → 92.1% |
| s02 fast, spaced | 28.0% → 29.5% | 100% → 100% |
| s03 slow, touching | 17.1% → 17.6% | 89.1% → 90.1% |
| s04 fast, touching | 16.8% → 16.8% | 100% → 100% |
| s05 speed changes | 36.0% → 32.8% | 95.4% → 96.5% |
| s06 slip | 17.8% → 20.0% | 94.4% → 95.0% |
| s07 plain belt | 18.9% → 19.2% | 96.7% → 96.8% |
| s08 tilted | 32.7% → 42.4% | 99.8% → 99.9% |

Coverage went up on most clips, although the check removes samples. Removing contaminated samples makes the remaining fits cleaner, so fewer of them fail the noise gate. The "before" column reproduces the Phase 4 report's numbers exactly.

**Why a carton has no speed.** About half of counted cartons get no speed (191 of 388). Most are in touching groups, where the side face is hidden for most of the trip. That's the trade-off: a missing value is honest, a 20% error isn't.

## Limits

- **The worker is slightly slower than the video:** 27.9 frames/s against 30. At real-time pace it fell about 49 s behind over 10 minutes. It processes every frame and doesn't drop any, because accuracy comes first. The detector takes about 24 ms of the 36 ms per frame. Phase 6 (live camera) needs a policy for this: drop frames when behind, or use a lighter input size. The dashboard shows the lag, so it isn't hidden.
- **The count is still +2.3%.** The 11 false counts are the half-carton boxes from Phase 3, a detector problem, and are within Phase 3's ±5% limit.
- **Time is frame / fps.** That's exact for files. A live stream needs the camera's own timestamps (Phase 6).
- **The 10-minute clip is synthetic,** like everything so far. Real footage is still the open item from Phase 1.
- **The dashboard has been tested in one browser at a time.** Several viewers would each run the same queries once a second, which is fine for SQLite at this size (the 10-minute run's database is 0.3 MB plus a 4 MB WAL file) but wasn't measured.

## Also changed in this phase

- `docs/phase1-shooting-guide.md`: mount the camera tilted 20–30° along the belt (the Phase 4 decision), and calibrate with three markers, as `tools/calibrate.py` now does.
- `config/speed.yaml`: `occlusion_gap_m: 0.02` (the hidden-side check). `tools/eval_speed.py` now reports Phase 4's method alongside it.
- `.claude/launch.json`: a `dashboard` entry for opening it in the app's browser pane.

## Files

| Item | Path |
|---|---|
| Worker logs (with `/usr/bin/time`) | `runs/phase5/gate_l01.log`, `runs/phase5/gate_l01_b.log` |
| Accuracy checks | `runs/phase5/check_gate_l01.json`, `runs/phase5/check_gate_l01_b.json` |
| Database, frames and exports | `runs/live/` |
| Phase 4 clips re-run with the hidden-side check | `runs/phase4/eval_speed_p5.log`, `runs/phase4/speed_summary.json` |
