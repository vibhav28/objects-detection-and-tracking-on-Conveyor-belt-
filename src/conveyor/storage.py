"""Results storage: one SQLite file (WAL mode) plus CSV exports.

The worker (conveyor.run) is the only writer. The dashboard only reads. WAL mode lets it read while
the worker writes: a reader sees the last committed state and never blocks the writer.

Rules:
- Speeds are in m/s. Pixels never reach storage.
- No reading is NULL with a status, never 0. A 0 would say "stopped".
- Carton speed is filled in as the carton's readings arrive, so it can appear after the crossing.
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,      -- e.g. 2026-12-11T14-05-12_l01_ten_minutes
    source       TEXT NOT NULL,         -- file path or camera name
    status       TEXT NOT NULL,         -- running | finished | stopped | crashed
    error        TEXT,                  -- set when status = crashed
    started_at   TEXT NOT NULL,         -- wall clock, ISO 8601
    ended_at     TEXT,
    model        TEXT,
    tracker      TEXT,
    calibration  TEXT,                  -- calibration file used
    config_hash  TEXT,                  -- sha1 of config_json
    config_json  TEXT,                  -- every setting that produced this run
    fps_video    REAL,
    frames_done  INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS items (          -- one row per counted carton
    run_id          TEXT NOT NULL,
    track_id        INTEGER NOT NULL,
    crossed_at_s    REAL NOT NULL,          -- video seconds from run start
    crossed_frame   INTEGER NOT NULL,
    first_seen_s    REAL,
    last_seen_s     REAL,
    frames_seen     INTEGER,
    conf_mean       REAL,
    speed_mps       REAL,                   -- median of the carton's ok readings; NULL if none
    speed_readings  INTEGER DEFAULT 0,      -- how many ok readings that median is over
    speed_spread_mps REAL,                  -- median absolute deviation of those readings
    PRIMARY KEY (run_id, track_id)
);
CREATE TABLE IF NOT EXISTS belt_speed (     -- a row every belt_log_s seconds
    run_id      TEXT NOT NULL,
    t_s         REAL NOT NULL,
    frame       INTEGER NOT NULL,
    speed_mps   REAL,                       -- smoothed (1 s median); NULL when status = no_reading
    status      TEXT NOT NULL,              -- ok | holding | no_reading
    raw_mps     REAL,                       -- this frame pair's fused reading, NULL if none
    lk_mps      REAL,
    phase_mps   REAL,
    detail      TEXT                        -- why a method gave no reading
);
CREATE INDEX IF NOT EXISTS belt_run_t ON belt_speed (run_id, t_s);
CREATE TABLE IF NOT EXISTS progress (       -- one row per run, rewritten about once a second
    run_id       TEXT PRIMARY KEY,
    updated_at   REAL NOT NULL,             -- wall clock, unix seconds: the worker's heartbeat
    t_s          REAL NOT NULL,             -- video time reached
    frame        INTEGER NOT NULL,
    count        INTEGER NOT NULL,
    fps_proc     REAL,                      -- frames processed per second, last few seconds
    lag_s        REAL,                      -- how far processing is behind the video's own clock
    belt_speed_mps REAL,
    belt_status  TEXT,
    stream_status TEXT,                     -- file | live | connecting | reconnecting | stopped
    frames_received INTEGER,                -- from the source, dropped ones included
    frames_dropped  INTEGER,                -- received but never processed (live: the worker was busy)
    reconnects   INTEGER,
    fps_in       REAL,                      -- frames arriving per second (live streams)
    delay_s      REAL                       -- frame arrival -> its results computed, last frame
);
CREATE TABLE IF NOT EXISTS stream_events (  -- connects, losses, tracking resets (live streams)
    run_id   TEXT NOT NULL,
    wall     REAL NOT NULL,                 -- unix seconds
    t_s      REAL,                          -- stream time reached when it happened
    event    TEXT NOT NULL,
    detail   TEXT                           -- JSON
);
"""

# Columns added after a database may already exist: (table, column, type). connect() adds the missing ones.
ADDED_COLS = [("progress", "stream_status", "TEXT"), ("progress", "frames_received", "INTEGER"),
              ("progress", "frames_dropped", "INTEGER"), ("progress", "reconnects", "INTEGER"),
              ("progress", "fps_in", "REAL"), ("progress", "delay_s", "REAL")]
EVENT_COLS = ["run_id", "wall", "t_s", "event", "detail"]

ITEM_COLS = ["run_id", "track_id", "crossed_at_s", "crossed_frame", "first_seen_s", "last_seen_s", "frames_seen",
             "conf_mean", "speed_mps", "speed_readings", "speed_spread_mps"]
BELT_COLS = ["run_id", "t_s", "frame", "speed_mps", "status", "raw_mps", "lk_mps", "phase_mps", "detail"]


def connect(path: str | Path, readonly: bool = False) -> sqlite3.Connection:
    """Open the database. Readers pass readonly=True: they can't write by mistake, and they still see WAL
    updates. (A `mode=ro` URI fails once the worker has closed and the WAL files are gone, so it isn't used.)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 10000")
    if readonly:
        con.execute("PRAGMA query_only = 1")
    else:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")      # safe with WAL; a power cut loses at most the last commit
        con.executescript(SCHEMA)
        for table, col, typ in ADDED_COLS:              # databases made before Phase 6
            have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        con.commit()
    return con


def atomic_write(path: Path, data: bytes) -> None:
    """Write to a temp file and rename it over the old one, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class Store:
    """Writer side. Calls queue rows in memory; commit() writes them in one transaction."""

    def __init__(self, db_path: str | Path, export_dir: str | Path):
        self.con = connect(db_path)
        self.export_dir = Path(export_dir)
        self._belt: list[tuple] = []
        self._events: list[tuple] = []
        self._items: dict[tuple, dict] = {}

    # ---- runs ----
    def start_run(self, run_id: str, source: str, config: dict, *, model: str, tracker: str,
                  calibration: str, fps_video: float) -> None:
        import hashlib
        cj = json.dumps(config, sort_keys=True, default=str)
        self.con.execute(
            "INSERT INTO runs (run_id, source, status, started_at, model, tracker, calibration, config_hash, config_json,"
            " fps_video) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, source, "running", time.strftime("%Y-%m-%dT%H:%M:%S"), model, tracker, calibration,
             hashlib.sha1(cj.encode()).hexdigest()[:12], cj, fps_video))
        self.con.commit()

    def end_run(self, run_id: str, status: str, frames_done: int, error: str | None = None) -> None:
        self.commit()
        self.con.execute("UPDATE runs SET status=?, ended_at=?, frames_done=?, error=? WHERE run_id=?",
                         (status, time.strftime("%Y-%m-%dT%H:%M:%S"), frames_done, error, run_id))
        self.con.commit()

    # ---- queued writes ----
    def item(self, row: dict) -> None:
        """Insert or update a counted carton (the latest values win)."""
        self._items[(row["run_id"], row["track_id"])] = row

    def event(self, row: dict) -> None:
        self._events.append(tuple(json.dumps(row[c], default=str) if c == "detail" and row.get(c) is not None
                                  else row.get(c) for c in EVENT_COLS))

    def belt(self, row: dict) -> None:
        self._belt.append(tuple(row.get(c) for c in BELT_COLS))

    def progress(self, row: dict) -> None:
        self._progress = row

    def commit(self) -> None:
        cur = self.con.cursor()
        if self._items:
            cur.executemany(
                f"INSERT INTO items ({','.join(ITEM_COLS)}) VALUES ({','.join('?' * len(ITEM_COLS))}) "
                "ON CONFLICT (run_id, track_id) DO UPDATE SET "
                + ", ".join(f"{c}=excluded.{c}" for c in ITEM_COLS[2:]),
                [tuple(r.get(c) for c in ITEM_COLS) for r in self._items.values()])
        if self._belt:
            cur.executemany(f"INSERT INTO belt_speed ({','.join(BELT_COLS)}) VALUES ({','.join('?' * len(BELT_COLS))})",
                            self._belt)
        if self._events:
            cur.executemany(f"INSERT INTO stream_events ({','.join(EVENT_COLS)}) VALUES (?,?,?,?,?)", self._events)
        p = getattr(self, "_progress", None)
        if p:
            cols = list(p)
            cur.execute(f"INSERT OR REPLACE INTO progress ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [p[c] for c in cols])
            cur.execute("UPDATE runs SET frames_done=? WHERE run_id=?", (p["frame"] + 1, p["run_id"]))
        self.con.commit()
        self._items.clear(); self._belt.clear(); self._events.clear(); self._progress = None

    # ---- exports ----
    def export(self, run_id: str) -> Path:
        """Write exports/<run_id>/{items.csv, belt_speed.csv, summary.json} from the database."""
        out = self.export_dir / run_id
        export_run(self.con, run_id, out)
        return out

    def close(self) -> None:
        self.con.close()


# ---------- reads (shared by the worker's export and the dashboard) ----------

def runs(con: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in con.execute(
        "SELECT run_id, source, status, started_at, ended_at, frames_done, fps_video, error FROM runs "
        "ORDER BY started_at DESC, run_id DESC")]


def items(con, run_id: str) -> list[dict]:
    return [dict(r) for r in con.execute(
        f"SELECT {','.join(ITEM_COLS)} FROM items WHERE run_id=? ORDER BY crossed_at_s, track_id", (run_id,))]


def belt_rows(con, run_id: str) -> list[dict]:
    return [dict(r) for r in con.execute(
        f"SELECT {','.join(BELT_COLS)} FROM belt_speed WHERE run_id=? ORDER BY t_s", (run_id,))]


def stream_events(con, run_id: str) -> list[dict]:
    try:
        return [dict(r) for r in con.execute(
            f"SELECT {','.join(EVENT_COLS)} FROM stream_events WHERE run_id=? ORDER BY wall", (run_id,))]
    except sqlite3.OperationalError:          # a database from before Phase 6, opened read-only
        return []


def progress(con, run_id: str) -> dict | None:
    r = con.execute("SELECT * FROM progress WHERE run_id=?", (run_id,)).fetchone()
    return dict(r) if r else None


def summary(con, run_id: str) -> dict:
    """Totals for one run, computed by SQL straight from the stored rows."""
    q = lambda sql: con.execute(sql, (run_id,)).fetchone()
    count, with_speed, mean_speed = q(
        "SELECT COUNT(*), COUNT(speed_mps), AVG(speed_mps) FROM items WHERE run_id=?")
    belt_n, belt_ok, belt_mean = q(
        "SELECT COUNT(*), COUNT(speed_mps), AVG(speed_mps) FROM belt_speed WHERE run_id=?")
    run = con.execute("SELECT status, frames_done, fps_video FROM runs WHERE run_id=?", (run_id,)).fetchone()
    return {
        "run_id": run_id, "status": run["status"] if run else None,
        "frames_done": run["frames_done"] if run else None,
        "video_s": round(run["frames_done"] / run["fps_video"], 2) if run and run["fps_video"] else None,
        "count": count, "cartons_with_speed": with_speed,
        "mean_carton_speed_mps": round(mean_speed, 4) if mean_speed is not None else None,
        "belt_rows": belt_n,
        "belt_reading_fraction": round(belt_ok / belt_n, 4) if belt_n else None,
        "mean_belt_speed_mps": round(belt_mean, 4) if belt_mean is not None else None,
    }


def to_csv(rows: list[dict], cols: list[str]) -> bytes:
    """CSV text; NULL becomes an empty cell (not 0)."""
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r[k]) for k in cols})
    return buf.getvalue().encode()


def export_run(con, run_id: str, out: Path) -> None:
    atomic_write(out / "items.csv", to_csv(items(con, run_id), ITEM_COLS))
    atomic_write(out / "belt_speed.csv", to_csv(belt_rows(con, run_id), BELT_COLS))
    atomic_write(out / "summary.json", json.dumps(summary(con, run_id), indent=1).encode())
