# Phase 6: live camera stream

**Status: exit test passed on a simulated camera.**
- A 30-minute stream ran end to end with no crash.
- It reconnected on its own after a silent cable pull and after a closed connection. It also rode through a short blip and a camera restart.
- Frames per second are logged per frame and every second.

On what the worker could see, it counted 99.5% of the cartons. Carton and belt speeds were as accurate as on the file run.

Not tested: a real IP camera or a phone. Every test used `tools/sim_camera.py`, which streams the 10-minute synthetic clip over TCP. See "What this doesn't show".

Exit test from the roadmap: *"A 30-minute stream (an IP-camera app on a phone works) runs with auto-reconnect after a pulled network, and FPS is logged."*

## What was built

| Item | File | Tested by |
|---|---|---|
| Video sources: file, or live stream with a reader thread, frame policy, reconnect and timestamps | `src/conveyor/source.py` | 10 unit tests with a fake camera |
| Speeds use each frame's real time instead of frame / fps | `src/conveyor/speed/objects.py`, `belt.py` | 3 tests with skipped frames and a gap |
| Worker: live sources, tracking restart after a gap, heartbeat while the stream is down, model warm-up before connecting | `src/conveyor/run.py`, `config/live.yaml` | 1 end-to-end test against the simulated camera; the 30-minute run |
| Storage: stream health in `progress`, new `stream_events` table, older databases upgraded in place | `src/conveyor/storage.py` | 1 test on a pre-Phase-6 database |
| Dashboard: stream panel (status, frames in / processed, dropped, delay) and the event log | `app/dashboard.py` | checked live in a browser during the 30-minute run |
| Simulated IP camera with fault injection | `tools/sim_camera.py` | used by the tests and the run |
| Scorer for live runs against the looped clip's ground truth | `tools/check_live.py` | used on the 30-minute run |
| Teaching page | `docs/phase6-live-stream.html` | — |

Tests: `.venv/bin/python -m pytest` gives **123 passed** (108 before this phase).

How to run it against the simulated camera:

```bash
.venv/bin/python tools/sim_camera.py data/synthetic_long/l01_ten_minutes/video.mp4 --port 8554
```

```bash
.venv/bin/python -m conveyor.run --config config/live.yaml
```

```bash
CONVEYOR_DB=runs/stream/conveyor.db .venv/bin/streamlit run app/dashboard.py
```

For a real camera, set `source.path` in `config/live.yaml` to its URL (`rtsp://...`, `http://...`), and give it a calibration made from that camera's view.

## How the live path works

**A reader thread.** A separate thread pulls frames off the network as fast as the camera sends them. Without it, frames pile up inside FFmpeg while the worker is busy, and the results drift further and further behind the belt.

**Frame policy.** This was the open decision from Phase 5. I chose **drop to the newest frame** (`policy: latest`) as the default:
- **Newest frame:** the worker always takes the newest frame. Frames it was too busy for are dropped and counted.
- **Every frame:** the other option (`policy: all`) queues every frame. Phase 5 showed the worker at about 28 frames/s against a 30 frames/s camera, so on a camera that queue never empties: over 10 minutes the delay grew to 49 s.
- **Why dropping is safe:** dropping keeps the results current. Because of the timestamps below, a skipped frame doesn't distort any speed.

**Timestamps.** Once frames can be skipped, frame / fps is wrong.
- **Within one connection:** each frame takes its time from the stream's own clock (FFmpeg's presentation time), which doesn't jitter with the network.
- **After a reconnect:** a new connection starts from the arrival time, because the camera's clock usually restarts with the connection.
- **If the clock misbehaves:** if the stream's clock goes backwards or drifts more than 2 s from arrival time, the reader falls back to arrival time and counts it.
- **Speeds:** carton speed fits position against these times. Belt speed divides the measured shift by the real time between the two frames compared. Frames more than 3.5 frame periods apart aren't compared at all, because the motion could exceed the masking margin.

**Losing and finding the camera.**
- **Detecting a loss:** a pulled cable sends nothing and closes nothing, so the only signal is silence. No frame for 5 s (`read_timeout_s`) counts as a lost stream.
- **Retrying:** the thread retries after 0.5 s, then 1, 2 and 4 s, then every 4 s. Once a connection delivers frames, the next loss starts again from 0.5 s.
- **Restarting tracking:** after any gap over 1 s, tracking restarts, because the cartons have moved unseen. Track ids carry on from the highest so far, so none is reused within a run.
- **While it's down:** the worker keeps writing its heartbeat, the dashboard says in words that cartons passing now are missed, and belt speed shows NO READING (never the last value).

**Warm-up.** A short trial run found that the detector's first call takes about 1.4 s. With a live stream that meant 40 frames dropped and a needless tracking reset. The worker now loads and warms up the model before it connects.

## The 30-minute test

**Set-up**
- The simulated camera looped the 10-minute clip (390 crossings per loop) for 32.5 minutes.
- The worker ran with `config/live.yaml` until its stream clock reached 1,800 s.
- The dashboard was open in a browser on the same machine the whole time.

**Faults injected**

| Camera time | Fault | What the worker did |
|---|---|---|
| 300 s | Cable pulled for 20 s (silent: no data, connection left open) | Noticed after 5.0 s (the timeout). Retried 0.5, 1, 2, 4, 8 s. Back 1.3 s after the camera was. |
| 720 s | 3 s blip on the same connection | No reconnect needed. Saw a 2.95 s gap and restarted tracking. |
| 1080 s | Connection closed for 10 s | Noticed at once. Back **6.2 s** after the camera was, because the next retry was 8 s away. The retry cap is now 4 s (see below). |
| 1440 s | Camera restarted (encoder killed and started; its clock restarts) | Same connection. Largest gap between processed frames 0.2 s. The reader fell back to arrival time when the clock jumped back. No tracking reset needed. |

**Health over the run** (from `exports/gate_live30/worker.json` and `frames.csv`)

| Measure | Value |
|---|---|
| Status | finished, no crash |
| Frames received / processed / dropped | 52,819 / 45,382 / 7,436 (14.1%) |
| Processing rate | 26.1 frames/s overall; per minute median 25.4, best 28.0 |
| Delay, frame arrival → its results | median 0.054 s, 99th percentile 0.079 s, max 0.53 s |
| Reconnects / tracking restarts / clock fallbacks | 2 / 4 / 4 |
| Stream time not seen (outages) | 39.9 s of 1,800 s |

The processing rate is lower than the 27.9 frames/s of the Phase 5 file run. Two things share this one machine with the worker: the dashboard, which redraws its charts every second, and the camera's own H.264 encoder. In a short check, opening the dashboard took the worker from about 27 to about 22 frames/s. On a real installation the camera does its own encoding, and the dashboard can be on another machine.

**Accuracy** (from `tools/check_live.py`)

How the scorer lines up the clocks:
- **Mapping stream time to video time:** the camera's log gives the wall-clock time of each encoder start, and the worker records the wall-clock time of its stream time 0. Together they map every stored time to a time in the clip.
- **The unknown delay:** the encoder and network delay isn't known, so it is fitted once per encoder start: 0.84 s, then 0.22 s after the restart.
- **Outages:** crossings that fell inside the outages are reported separately, because no camera system can count what it never received.

| | 30-min live run | Phase 5 file run (10 min) |
|---|---|---|
| True crossings in the stream | 1,250 | 390 |
| …of which during outages (unseeable) | 24 | — |
| Counted, of the 1,226 it could see | 1,220 (**99.5%**), 6 missed | 388 of 390 (99.5%), 2 missed |
| False counts | 29 (about 9.7 per 390) | 11 |
| Carton speed within ±5%, steady cartons | **98.8%** of 642 (median error 0.27%) | 95.8% of 191 (0.34%) |
| Counted cartons with a speed | 673 of 1,221 (55%) | 199 of 388 (51%) |
| Belt speed within ±5%, steady readings | **99.97%** of 3,407 | 100% of 1,165 |
| Belt readings with a value | 3,513 of 3,519 | — |

Dropping 14% of frames didn't cost accuracy. Carton speed came out slightly better than on the file run. I think that's the larger sample (642 against 191 steady cartons) rather than a real gain, and I haven't looked into it further.

The scorer flags 2 belt readings as "zero while moving". Both come 0.2 s after the clip's belt really stops (at video time 242.0 s). The belt was stopped; the scorer compares against the average over the previous second, which still includes the slowdown. The steady-reading figures exclude these windows. They aren't false zeros, but the raw count is reported as it is.

## Changes after the test

- **Retry cap 10 s → 4 s** (`config/live.yaml`). The 6.2 s recovery after the closed connection was all back-off: the camera was there, and the worker was waiting out an 8 s retry. A 4 s cap bounds that wait at 4 s and is still harmless to a camera that's down. The capping logic is unit-tested; the 4 s value hasn't been through a 30-minute run.
- **Dashboard wording.** The status line says "Stream time" instead of "Video time" for a camera. Dropped frames show as a percentage, with the counts in the tooltip, so the figure isn't cut off in a narrow window.

## File runs are unchanged

The worker now gets its time from the source for files too, so I re-ran the Phase 5 exit clip (`runs/phase6/regress.db`):
- The scorer's totals match the Phase 5 run: 399 counted, 2 missed, 11 false, 199 cartons with a speed, belt 100% within ±5%, no false zeros. (I compared these totals, not the rows one by one.)
- Carton speed within ±5% is 95.79% against 95.81%: one carton's speed changed in the fourth decimal now that time is a timestamp instead of frame / fps.

## What this doesn't show

- **No real camera.** The camera is simulated: ffmpeg encodes the clip as H.264 in MPEG-TS, and a small server sends it over TCP on the same machine. A real RTSP camera adds its own buffering, its own frame-rate wobble, and network loss that corrupts frames instead of stopping them. The reader handles RTSP URLs through the same FFmpeg backend, but that path hasn't been run against a camera. The roadmap's suggestion of a phone IP-camera app is still the cheapest real test.
- **The simulated camera films the synthetic clip**, so the accuracy numbers say nothing new about real footage. That is still `reports/real_footage.md`: 9 of 21 counted.
- **One run, one machine.** The faults were scheduled, not random.
- **UDP streams aren't tested:** losing packets mid-frame gives damaged frames, which TCP never produces here.
- **A carton crossing during an outage is missed, not estimated.** The count is complete only for the covered time. The stored events say exactly which stretches were missed.
- **`policy: all` is unit-tested but wasn't used in a long run.** The numbers above are for `latest`.

## Files

- `src/conveyor/source.py`, `src/conveyor/run.py`, `src/conveyor/storage.py`, `src/conveyor/speed/{objects,belt}.py`, `app/dashboard.py`
- `config/live.yaml`
- `tools/sim_camera.py`, `tools/check_live.py`
- `tests/test_source.py` (15 tests); `tests/test_worker.py` (crash test updated for the new time argument)
- `runs/stream/conveyor.db`, `runs/stream/camera.jsonl` (fault timeline), `runs/stream/exports/gate_live30/` (`worker.json`, `frames.csv`, `check_live.json`, CSV exports)
- `runs/phase6/regress.db`, `runs/phase6/exports/regress_file/check.json` (file regression)
- `docs/phase6-live-stream.html`

Reproduce the test (the worker stops when its stream clock reaches 1,800 s):

```bash
.venv/bin/python tools/sim_camera.py data/synthetic_long/l01_ten_minutes/video.mp4 --port 8554 --cut 300:20 --cut 720:3 --drop 1080:10 --restart 1440 --duration 1950 --log runs/stream/camera.jsonl
```

```bash
.venv/bin/python -m conveyor.run --config config/live.yaml --run-id gate_live30 --max-seconds 1800
```

```bash
.venv/bin/python tools/check_live.py --db runs/stream/conveyor.db --run gate_live30 --gt data/synthetic_long/l01_ten_minutes --camera-log runs/stream/camera.jsonl
```
