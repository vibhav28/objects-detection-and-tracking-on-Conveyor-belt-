"""The worker: video -> detect -> track -> count + carton speed + belt speed -> SQLite / CSV / latest frame.

    .venv/bin/python -m conveyor.run --config config/default.yaml
    .venv/bin/python -m conveyor.run --source path/to/video.mp4 --calibration config/calib/x.json --pace fast
    .venv/bin/python -m conveyor.run --config config/live.yaml        # a camera: rtsp://, http://, tcp://...

It is the only writer. The dashboard (app/dashboard.py) reads what this writes:
- runs/live/conveyor.db   tables runs, items, belt_speed, progress (see conveyor.storage)
- runs/live/frames/<run_id>.jpg   annotated frame, replaced about twice a second
- runs/live/exports/<run_id>/     items.csv, belt_speed.csv, summary.json (refreshed every few seconds)

Ctrl-C (or SIGTERM) stops cleanly: pending rows are written and the run is marked "stopped".
Time is the source's own clock (conveyor.source): frame / fps for a file, the stream's timestamps for a
camera. A camera that drops out is reconnected by the reader thread; while it's down the worker keeps
writing its heartbeat with the stream status, and after it comes back tracking starts afresh (track ids
continue upwards, so they never repeat within a run).
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from conveyor import storage
from conveyor.source import is_stream, open_source
from conveyor.speed.belt import BeltConfig, BeltRectifier, BeltSpeed
from conveyor.speed.calibrate import load as load_calib
from conveyor.speed.objects import CartonSpeed, reference_points
from conveyor.track.counter import LineCounter, box_points
from conveyor.track.detect_track import Detector, as_boxes, make_tracker, tracker_args

ROOT = Path(__file__).resolve().parents[2]


def rel(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


@dataclass
class TrackStats:
    first: float                                       # seconds
    last: float
    frames: int = 0
    conf_sum: float = 0.0
    speeds: list = field(default_factory=list)     # ok readings, m/s
    dirty: bool = False


def count_line_px(H: np.ndarray, x_m: float, half_width_m: float, direction: int):
    """The count line across the belt at X = x_m, in image pixels, plus a point on its downstream side."""
    def proj(X, Y):
        p = H @ [X, Y, 1.0]
        return (float(p[0] / p[2]), float(p[1] / p[2]))
    return proj(x_m, -half_width_m), proj(x_m, half_width_m), proj(x_m + 0.3 * direction, 0.0)


def load_config(path: Path, over: argparse.Namespace) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if over.source:
        cfg["source"]["path"] = over.source
    if over.calibration:
        cfg["calibration"] = over.calibration
    if over.pace:
        cfg["source"]["pace"] = over.pace
    if getattr(over, "policy", None):
        cfg["source"].setdefault("stream", {})["policy"] = over.policy
    if over.db:
        cfg["storage"]["db"] = over.db
    cfg["_tracking"] = yaml.safe_load(rel(cfg["tracking_config"]).read_text())
    cfg["_speed"] = yaml.safe_load(rel(cfg["speed_config"]).read_text())
    return cfg


def draw(frame, tr, ids_speed, counted, line, count, belt):
    (x1, y1), (x2, y2) = line[0], line[1]
    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
    for r in tr:
        tid = int(r[4]); c = (0, 200, 0) if tid in counted else (255, 160, 0)
        cv2.rectangle(frame, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), c, 3)
        v = ids_speed.get(tid)
        label = f"#{tid}" + (f" {v:.2f} m/s" if v is not None else "")
        cv2.putText(frame, label, (int(r[0]) + 4, int(r[1]) + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    bs = "NO READING" if belt["speed"] is None else f"{belt['speed']:.2f} m/s"
    cv2.rectangle(frame, (0, 0), (560, 56), (0, 0, 0), -1)
    cv2.putText(frame, f"count {count}   belt {bs}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return frame


def run(cfg: dict, run_id: str | None = None, max_seconds: float | None = None, log=print,
        save_video: str | None = None, start_s: float = 0.0) -> dict:
    tc, sc, st = cfg["_tracking"], cfg["_speed"], cfg["storage"]
    scfg = cfg["source"]
    live = is_stream(scfg["path"])
    src = scfg["path"] if live else str(rel(scfg["path"]))
    events: deque = deque()                               # filled by the reader thread, written by this one
    def on_event(kind, info):
        events.append((time.time(), kind, info))
        log(f"stream: {kind} {info}")
    stream_cfg = dict(scfg.get("stream") or {})
    gap_reset_s = float(stream_cfg.pop("gap_reset_s", 1.0))
    if live and scfg.get("fps"):
        stream_cfg["fps"] = scfg["fps"]
    cal = load_calib(rel(cfg["calibration"]))
    dc = tc["detector"]; box_cls = dc["classes"][0]
    det = Detector(str(rel(dc["weights"])), dc["imgsz"], dc["conf"], dc["device"], None)   # all classes: masks block the belt
    det(np.zeros((cal["image_size"][1], cal["image_size"][0], 3), np.uint8))   # warm up now: the first call is slow,
                                                                               # and a live stream won't wait for it
    source = open_source(src, scfg.get("pace", "fast"), stream_cfg, on_event)
    fps = float(scfg.get("fps") or source.fps)
    W, Hh = source.size
    if tuple(cal["image_size"]) != (W, Hh):
        source.close()
        raise ValueError(f"calibration is for {cal['image_size']}, video is {W}x{Hh}")
    H, foot_x = cal["H"], cal["camera_foot_xy_m"][0]
    cl = cfg["count_line"]
    p1, p2, fwd = count_line_px(H, cl["x_m"], cal["belt"]["width_m"] / 2, cl["direction"])
    margin = tc["counter"].get("margin_frac", 0.0) * float(np.hypot(*(np.subtract(p2, p1))))
    counter = LineCounter(p1, p2, fwd, tc["counter"]["dead_band_px"], margin)   # margin: past the belt edges

    targs = tracker_args(tc["trackers"][cfg["tracker"]], ROOT, fps, tc["track_buffer_s"])
    tracker = make_tracker(targs)
    need_img = getattr(targs, "gmc_method", "none") not in (None, "none")
    carton = CartonSpeed(fps, **sc["carton"], camera_height_m=cal["camera_height_m"])
    bcfg = BeltConfig(**sc["belt"])
    belt = BeltSpeed(BeltRectifier(H, (W, Hh), cal["belt"]["width_m"], cal["belt"]["y_centre_m"], bcfg), fps, bcfg)

    if live:
        name = scfg.get("name") or "stream"
    else:
        sp = Path(src); name = sp.parent.name if sp.stem == "video" else sp.stem   # data/x/<clip>/video.mp4 -> <clip>
    run_id = run_id or time.strftime("%Y-%m-%dT%H-%M-%S_") + name
    db = rel(st["dir"]) / st["db"]           # an absolute --db path wins over storage.dir
    out = db.parent                          # frames/ and exports/ sit next to the database
    store = storage.Store(db, out / "exports")
    public_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")} | {"tracking": tc, "speed": sc}
    store.start_run(run_id, src, public_cfg, model=dc["weights"], tracker=cfg["tracker"],
                    calibration=str(cfg["calibration"]), fps_video=fps)
    frame_path = out / "frames" / f"{run_id}.jpg"
    exp_dir = out / "exports" / run_id; exp_dir.mkdir(parents=True, exist_ok=True)
    timeline = open(exp_dir / "frames.csv", "w")         # one line per processed frame: for checking timing
    timeline.write("i,seq,segment,t_s,delay_s\n")
    policy = stream_cfg.get("policy", "latest") if live else "every frame"
    log(f"run {run_id}: {src} at {fps:.1f} fps, {'live, ' + policy if live else 'pace ' + scfg.get('pace', 'fast')}"
        f", db {db}")

    writer = None
    if save_video:                                         # every processed frame, annotated, for demos
        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Hh))

    stop = {"flag": False}
    def on_signal(sig, _):
        stop["flag"] = True
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}

    stats: dict[int, TrackStats] = {}
    busy = deque(maxlen=int(fps * 3))                     # per-frame processing seconds, for fps_proc
    busy_total = 0.0                                      # all processing time, without waiting
    t0 = time.perf_counter(); last_flush = last_frame = last_export = t0
    i, status, err = 0, "finished", None
    b = {"speed": None, "status": "NO READING"}
    t = 0.0; seq = seq_done = 0; prev = None; id_off = max_id = 0; next_belt_t = 0.0; delay = None; resets = 0

    def heartbeat(now, final=False):
        ss = source.stats()
        origin = getattr(source, "t_origin", None) if live else getattr(source, "t0", None)
        lag = None if final or origin is None else round(max(0.0, time.monotonic() - origin - t), 2)
        store.progress({"run_id": run_id, "updated_at": time.time(), "t_s": round(t, 3), "frame": max(seq_done - 1, 0),
                        "count": counter.count, "fps_proc": round(len(busy) / sum(busy), 1) if busy else None,
                        "lag_s": lag, "belt_speed_mps": b["speed"], "belt_status": b["status"],
                        "stream_status": "stopped" if final and live else ss["status"],
                        "frames_received": ss["received"], "frames_dropped": ss["dropped"],
                        "reconnects": ss["reconnects"], "fps_in": ss["fps_in"],
                        "delay_s": None if delay is None else round(delay, 3)})

    def drain_events():
        while events:
            wall, kind, info = events.popleft()
            store.event({"run_id": run_id, "wall": wall, "t_s": round(t, 3), "event": kind, "detail": info})

    try:
        while not stop["flag"]:
            if max_seconds is not None and seq and t + 1.0 / fps >= max_seconds - 1e-9:
                break
            f = source.read(timeout=0.5)
            if f is None:
                if not live:
                    break                                      # end of the file
                now = time.perf_counter()                      # stream down: the reader is reconnecting
                if now - last_flush >= st["flush_s"]:
                    drain_events(); heartbeat(now); store.commit(); last_flush = now
                continue
            tb = time.perf_counter()
            frame, t, seq = f.image, f.t_s, f.seq
            if prev is not None and (f.segment != prev[1] or t - prev[0] > gap_reset_s):
                # Objects moved unseen: start tracking afresh. Ids continue upwards so none repeats.
                tracker = make_tracker(targs); id_off = max_id; resets += 1
                events.append((time.time(), "tracking_reset", {"gap_s": round(t - prev[0], 2),
                                                                "segment": f.segment, "id_offset": id_off}))
            prev = (t, f.segment)
            d, r = det(frame)
            polys = [np.asarray(p, np.float32) for p in (r.masks.xy if r.masks is not None else [])]
            polys += [np.zeros((0, 2), np.float32)] * (len(d) - len(polys))
            box = np.flatnonzero(d[:, 5] == box_cls)
            tr = np.asarray(tracker.update(as_boxes(d[box], (Hh, W)), frame if need_img else None), float).reshape(-1, 8)
            tr[:, 4] += id_off
            ids = tr[:, 4].astype(int)
            if len(ids):
                max_id = max(max_id, int(ids.max()))
            new = counter.update(seq - 1, ids, box_points(tr[:, :4], tc["counter"]["point"]))
            refs = reference_points([polys[j] for j in box], H, foot_x, (W, Hh), sc["foot_margin_m"],
                                    sc.get("occlusion_gap_m"))
            ids_speed = {}
            for row in tr:
                tid = int(row[4])
                s = stats.get(tid) or stats.setdefault(tid, TrackStats(t, t))
                s.last = t; s.frames += 1; s.conf_sum += float(row[5])
                carton.update(i, tid, refs[int(row[7])], t=t)
                rd = carton.reading(tid, i, t=t)
                if rd.speed_mps is not None:
                    s.speeds.append(rd.speed_mps); s.dirty = True; ids_speed[tid] = rd.speed_mps
            for e in new:
                stats[e.track_id].dirty = True
                stats[e.track_id].crossed = (e.frame, t)
            b = belt.step(i, frame, polys, t=t)
            if t + 0.5 / fps >= next_belt_t:
                store.belt({"run_id": run_id, "t_s": round(t, 3), "frame": seq - 1, "speed_mps": b["speed"],
                            "status": {"ok": "ok", "ok (holding)": "holding"}.get(b["status"], "no_reading"),
                            "raw_mps": b["raw"], "lk_mps": b["lk"], "phase_mps": b["phase"],
                            "detail": None if b["raw"] is not None else b["raw_status"]})
                while next_belt_t <= t + 0.5 / fps:
                    next_belt_t += st["belt_log_s"]
            busy.append(time.perf_counter() - tb); busy_total += busy[-1]
            delay = time.monotonic() - f.arrived
            timeline.write(f"{i},{seq},{f.segment},{t:.4f},{delay:.4f}\n")
            seq_done = seq                                    # source frames up to this one are finished

            if writer is not None and t >= start_s:
                writer.write(draw(frame.copy(), tr, ids_speed, {t_ for t_, v in counter.state.items() if v == 2},
                                  (p1, p2), counter.count, b))
            now = time.perf_counter()
            if now - last_frame >= st["frame_every_s"]:
                img = draw(frame, tr, ids_speed, {t_ for t_, v in counter.state.items() if v == 2}, (p1, p2),
                           counter.count, b)
                okj, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, st["jpeg_quality"]])
                if okj:
                    storage.atomic_write(frame_path, buf.tobytes())
                last_frame = now
            if now - last_flush >= st["flush_s"]:
                _queue(store, run_id, stats, t, carton)
                drain_events(); heartbeat(now)
                store.commit(); timeline.flush(); last_flush = now
                if now - last_export >= st["export_s"]:
                    store.export(run_id); last_export = now
            i += 1
        if stop["flag"]:
            status = "stopped"
    except Exception as ex:                                   # record the crash, then re-raise it
        status, err = "crashed", "".join(traceback.format_exception_only(type(ex), ex)).strip()
        raise
    finally:
        for s_, h in old.items():
            signal.signal(s_, h)
        source.close()
        timeline.close()
        if writer is not None:
            writer.release()
        _queue(store, run_id, stats, t, carton, final=True)
        drain_events()
        wall = time.perf_counter() - t0
        heartbeat(time.perf_counter(), final=True)
        store.end_run(run_id, status, seq_done, err)
        exp = store.export(run_id)
        summ = storage.summary(store.con, run_id)
        ss = source.stats()
        worker = {"run_id": run_id, "status": status, "frames": i, "video_s": round(seq_done / fps, 2),
                  "wall_s": round(wall, 1), "count_in_memory": counter.count,
                  "pipeline_fps": round(i / busy_total, 1) if busy_total else None,
                  "source": "stream" if live else "file", "frames_received": ss["received"],
                  "frames_dropped": ss["dropped"], "reconnects": ss["reconnects"], "tracking_resets": resets,
                  "clock_fallbacks": ss["clock_fallbacks"], "stream_t_s": round(t, 2),
                  "t0_wall": getattr(source, "t_origin_wall", None),
                  "error": err}
        storage.atomic_write(exp / "worker.json", json.dumps(worker, indent=1).encode())
        store.close()
        log(f"run {run_id}: {status}, {i} frames, count {counter.count} -> {exp}")
    return {**summ, **worker}


def _queue(store, run_id, stats, t, carton, final=False):
    """Queue item rows for counted cartons whose numbers changed; forget old uncounted tracks."""
    for tid in list(stats):
        s = stats[tid]
        crossed = getattr(s, "crossed", None)
        if crossed and (s.dirty or final):
            v = np.array(s.speeds)
            med = float(np.median(v)) if len(v) else None
            store.item({"run_id": run_id, "track_id": tid, "crossed_frame": crossed[0],
                        "crossed_at_s": round(crossed[1], 3), "first_seen_s": round(s.first, 3),
                        "last_seen_s": round(s.last, 3), "frames_seen": s.frames,
                        "conf_mean": round(s.conf_sum / s.frames, 4) if s.frames else None,
                        "speed_mps": round(med, 4) if med is not None else None, "speed_readings": len(v),
                        "speed_spread_mps": round(float(np.median(np.abs(v - med))), 4) if len(v) else None})
            s.dirty = False
        if t - s.last > 10:                                   # gone for 10 s: it won't come back
            del stats[tid]
            carton.hist.pop(tid, None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--source"); ap.add_argument("--calibration"); ap.add_argument("--db")
    ap.add_argument("--pace", choices=["realtime", "fast"])
    ap.add_argument("--policy", choices=["latest", "all"], help="live streams: drop to the newest frame, or queue")
    ap.add_argument("--run-id"); ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--save-video", help="write every processed frame, annotated, to this .mp4")
    ap.add_argument("--video-from", type=float, default=0.0, help="start --save-video at this time (s)")
    a = ap.parse_args(argv)
    cfg = load_config(rel(a.config), a)
    res = run(cfg, a.run_id, a.max_seconds, save_video=a.save_video, start_s=a.video_from)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
