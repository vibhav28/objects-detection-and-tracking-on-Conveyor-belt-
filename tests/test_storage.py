import csv
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conveyor import storage

ROOT = Path(__file__).resolve().parents[1]


def _store(tmp_path):
    s = storage.Store(tmp_path / "c.db", tmp_path / "exports")
    s.start_run("r1", "video.mp4", {"a": 1}, model="m.pt", tracker="botsort", calibration="cal.json", fps_video=30)
    return s


def _item(tid, t, v, n=5):
    return {"run_id": "r1", "track_id": tid, "crossed_frame": int(t * 30), "crossed_at_s": t, "first_seen_s": t - 2,
            "last_seen_s": t + 1, "frames_seen": 90, "conf_mean": 0.8, "speed_mps": v, "speed_readings": n,
            "speed_spread_mps": 0.002 if v is not None else None}


def test_wal_mode_and_schema(tmp_path):
    s = _store(tmp_path)
    assert s.con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = {r[0] for r in s.con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "items", "belt_speed", "progress"} <= tables


def test_item_upsert_keeps_one_row_and_latest_speed(tmp_path):
    s = _store(tmp_path)
    s.item(_item(7, 10.0, None, 0)); s.commit()
    s.item(_item(7, 10.0, 0.51, 3)); s.commit()                 # speed arrives after the crossing
    rows = storage.items(s.con, "r1")
    assert len(rows) == 1 and rows[0]["speed_mps"] == 0.51 and rows[0]["speed_readings"] == 3


def test_no_reading_is_null_not_zero_in_db_and_csv(tmp_path):
    s = _store(tmp_path)
    s.belt({"run_id": "r1", "t_s": 0.5, "frame": 15, "speed_mps": None, "status": "no_reading", "detail": "plain"})
    s.belt({"run_id": "r1", "t_s": 1.0, "frame": 30, "speed_mps": 0.0, "status": "ok", "raw_mps": 0.0})
    s.commit()
    rows = storage.belt_rows(s.con, "r1")
    assert rows[0]["speed_mps"] is None and rows[1]["speed_mps"] == 0.0
    out = s.export("r1")
    got = list(csv.DictReader((out / "belt_speed.csv").read_text().splitlines()))
    assert got[0]["speed_mps"] == "" and got[1]["speed_mps"] == "0.0"


def test_summary_and_exports_match_rows(tmp_path):
    s = _store(tmp_path)
    for k, (t, v) in enumerate([(1.0, 0.50), (2.0, None), (3.0, 0.52)]):
        s.item(_item(k, t, v))
    for k in range(4):
        s.belt({"run_id": "r1", "t_s": k * 0.5, "frame": k * 15, "speed_mps": None if k == 0 else 0.5, "status": "ok"})
    s.progress({"run_id": "r1", "updated_at": time.time(), "t_s": 2.0, "frame": 59, "count": 3})
    s.commit()
    summ = storage.summary(s.con, "r1")
    assert summ["count"] == 3 and summ["cartons_with_speed"] == 2
    assert summ["mean_carton_speed_mps"] == pytest.approx(0.51)
    assert summ["belt_reading_fraction"] == pytest.approx(0.75) and summ["frames_done"] == 60
    out = s.export("r1")
    assert len(list(csv.DictReader((out / "items.csv").read_text().splitlines()))) == 3
    assert json.loads((out / "summary.json").read_text()) == summ


def test_end_run_records_status_and_error(tmp_path):
    s = _store(tmp_path)
    s.end_run("r1", "crashed", 12, "ValueError: boom")
    r = storage.runs(s.con)[0]
    assert r["status"] == "crashed" and r["error"] == "ValueError: boom" and r["frames_done"] == 12


def test_reader_sees_commits_and_cannot_write(tmp_path):
    s = _store(tmp_path)
    ro = storage.connect(tmp_path / "c.db", readonly=True)
    assert storage.summary(ro, "r1")["count"] == 0
    s.item(_item(1, 1.0, 0.5)); s.commit()
    assert storage.summary(ro, "r1")["count"] == 1
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("DELETE FROM items")


def test_reader_is_not_blocked_by_open_write_transaction(tmp_path):
    """WAL: while the writer holds an uncommitted transaction, a reader still gets the last committed state."""
    s = _store(tmp_path)
    s.item(_item(1, 1.0, 0.5)); s.commit()
    s.con.execute("BEGIN IMMEDIATE")
    s.con.execute("INSERT INTO items (run_id, track_id, crossed_at_s, crossed_frame) VALUES ('r1', 99, 5, 150)")
    ro = storage.connect(tmp_path / "c.db", readonly=True)
    t = time.perf_counter()
    assert storage.summary(ro, "r1")["count"] == 1
    assert time.perf_counter() - t < 1.0
    s.con.commit()
    assert storage.summary(ro, "r1")["count"] == 2


def test_reader_works_after_writer_closed(tmp_path):
    """After the worker exits (WAL files checkpointed away), the dashboard can still open the file."""
    s = _store(tmp_path); s.item(_item(1, 1.0, 0.5)); s.commit(); s.close()
    ro = storage.connect(tmp_path / "c.db", readonly=True)
    assert storage.summary(ro, "r1")["count"] == 1


def test_atomic_write_replaces_whole_file(tmp_path):
    p = tmp_path / "f.jpg"
    storage.atomic_write(p, b"a" * 100); storage.atomic_write(p, b"b" * 10)
    assert p.read_bytes() == b"b" * 10 and not (tmp_path / "f.jpg.tmp").exists()


# ---------------- dashboard (headless, streamlit.testing) ----------------

def _dashboard(db: Path):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    os.environ["CONVEYOR_DB"] = str(db)
    try:
        return st_testing.AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    finally:
        os.environ.pop("CONVEYOR_DB", None)


def test_dashboard_numbers_equal_database(tmp_path):
    s = _store(tmp_path)
    for k, (t, v) in enumerate([(1.0, 0.50), (2.0, None), (3.0, 0.52)]):
        s.item(_item(k, t, v))
    s.belt({"run_id": "r1", "t_s": 0.5, "frame": 15, "speed_mps": 0.5, "status": "ok"})
    s.progress({"run_id": "r1", "updated_at": time.time(), "t_s": 3.0, "frame": 90, "count": 3,
                "belt_speed_mps": 0.497, "belt_status": "ok", "fps_proc": 30.0, "lag_s": 0.0})
    s.commit()
    at = _dashboard(tmp_path / "c.db")
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Cartons counted"] == str(storage.summary(s.con, "r1")["count"]) == "3"
    assert m["Belt speed (m/s)"] == "0.497" and m["Mean carton (m/s)"] == "0.510"
    assert m["Last carton (m/s)"] == "0.520"
    assert any("running" in x.value for x in at.success)


def test_dashboard_shows_no_reading_and_dead_worker(tmp_path):
    s = _store(tmp_path)
    s.progress({"run_id": "r1", "updated_at": time.time() - 60, "t_s": 3.0, "frame": 90, "count": 0,
                "belt_speed_mps": None, "belt_status": "NO READING"})
    s.commit()
    at = _dashboard(tmp_path / "c.db")
    m = {x.label: x.value for x in at.metric}
    assert m["Belt speed (m/s)"] == "NO READING"
    assert any("hasn't written" in x.value for x in at.error)


def test_dashboard_without_database(tmp_path):
    at = _dashboard(tmp_path / "missing.db")
    assert not at.exception and any("No results yet" in x.value for x in at.info)
