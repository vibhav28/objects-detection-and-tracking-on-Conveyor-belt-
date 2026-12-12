"""Live dashboard. It only reads what the worker (python -m conveyor.run) writes.

    .venv/bin/streamlit run app/dashboard.py
    CONVEYOR_DB=runs/live/other.db .venv/bin/streamlit run app/dashboard.py

The video loop never runs here: Streamlit re-runs this script top to bottom on every interaction, which
would restart a video. The live part is one fragment that re-reads SQLite about once a second.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conveyor import storage  # noqa: E402

STALE_S = 5.0          # a running worker that hasn't written for this long is reported as not responding


def db_path() -> Path:
    env = os.environ.get("CONVEYOR_DB")
    if env:
        return Path(env) if Path(env).is_absolute() else ROOT / env
    st_cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())["storage"]
    return ROOT / st_cfg["dir"] / st_cfg["db"]


@st.cache_resource
def connection(path: str):
    return storage.connect(path, readonly=True)


def fmt_speed(v) -> str:
    """Metric value in m/s (the unit is in each label, so narrow screens don't cut the number off)."""
    return "—" if v is None or pd.isna(v) else f"{v:.3f}"


def belt_chart(df: pd.DataFrame) -> alt.Chart:
    """Belt speed over time. Gaps where there was no reading stay gaps, shaded grey, never drawn as 0."""
    df = df.copy()
    df["segment"] = df["speed_mps"].isna().cumsum()          # a new line piece after every gap
    ok = df.dropna(subset=["speed_mps"])
    line = alt.Chart(ok).mark_line().encode(
        x=alt.X("t_s:Q", title="video time (s)"), y=alt.Y("speed_mps:Q", title="belt speed (m/s)"),
        detail="segment:N", color=alt.value("#1f77b4"),
        tooltip=["t_s", alt.Tooltip("speed_mps", format=".3f"), "status"])
    gaps = df[df["speed_mps"].isna()]
    if gaps.empty:
        return line
    half = (df["t_s"].diff().median() or 0.5) / 2
    gaps = gaps.assign(t0=gaps["t_s"] - half, t1=gaps["t_s"] + half)
    shade = alt.Chart(gaps).mark_rect(opacity=0.25, color="#999").encode(
        x="t0:Q", x2="t1:Q", tooltip=[alt.Tooltip("t_s", title="no reading at"), "detail"])
    return shade + line


def carton_chart(items: pd.DataFrame) -> alt.Chart:
    d = items.dropna(subset=["speed_mps"])
    return alt.Chart(d).mark_circle(size=60).encode(
        x=alt.X("crossed_at_s:Q", title="crossed the line at (s)"),
        y=alt.Y("speed_mps:Q", title="carton speed (m/s)", scale=alt.Scale(zero=False)),
        tooltip=["track_id", "crossed_at_s", alt.Tooltip("speed_mps", format=".3f"), "speed_readings"])


def count_chart(items: pd.DataFrame) -> alt.Chart:
    d = items.sort_values("crossed_at_s").assign(count=lambda x: range(1, len(x) + 1))
    return alt.Chart(d).mark_line(interpolate="step-after").encode(
        x=alt.X("crossed_at_s:Q", title="video time (s)"), y=alt.Y("count:Q", title="cartons counted"))


st.set_page_config(page_title="Conveyor monitor", layout="wide")
st.title("Conveyor monitor")
path = db_path()
if not path.exists():
    st.info(f"No results yet. Start the worker: `python -m conveyor.run --config config/default.yaml` "
            f"(it writes {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}). "
            "This page checks again every 2 seconds.")

    @st.fragment(run_every=2.0)
    def wait_for_db():                 # the worker may create the database at any moment
        if path.exists():
            st.rerun(scope="app")
    wait_for_db()
    st.stop()
con = connection(str(path))

with st.sidebar:
    st.header("Run")
    follow = st.toggle("Follow the newest run", value=True,
                       help="Switch to a new run as soon as the worker starts one.")
    st.caption(f"Database: `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}`")


@st.fragment(run_every=1.0)
def live():
    all_runs = storage.runs(con)
    if not all_runs:
        st.info("The database has no runs yet.")
        return
    ids = [r["run_id"] for r in all_runs]
    if follow or st.session_state.get("run_pick") not in ids:
        st.session_state["run_pick"] = ids[0]
    if follow:
        run_id = ids[0]
    else:
        status = {x["run_id"]: x["status"] for x in all_runs}
        run_id = st.selectbox("Run", ids, key="run_pick", format_func=lambda r: f"{r}  ({status[r]})")
    run = next(r for r in all_runs if r["run_id"] == run_id)
    prog = storage.progress(con, run_id)
    summ = storage.summary(con, run_id)
    items = pd.DataFrame(storage.items(con, run_id), columns=storage.ITEM_COLS)
    belt = pd.DataFrame(storage.belt_rows(con, run_id), columns=storage.BELT_COLS)

    # ---- status line ----
    age = time.time() - prog["updated_at"] if prog else None
    if run["status"] == "running" and (age is None or age > STALE_S):
        st.error(f"**{run_id}**: marked running, but the worker hasn't written for "
                 f"{'ever' if age is None else f'{age:.0f} s'}. It may have been killed.")
    elif run["status"] == "running" and prog.get("stream_status") in ("reconnecting", "connecting"):
        st.warning(f"**{run_id}**: camera stream lost, reconnecting (reconnects so far: "
                   f"{prog.get('reconnects') or 0}). Nothing is counted until it's back: cartons passing now are missed.")
    elif run["status"] == "running":
        st.success(f"**{run_id}**: running. Last update {age:.1f} s ago. "
                   f"{'Stream' if prog.get('stream_status') not in (None, 'file') else 'Video'} time {prog['t_s']:.0f} s, processing {prog['fps_proc'] or 0:.1f} frames/s"
                   + (f", {prog['lag_s']:.1f} s behind {'real time' if prog.get('stream_status') not in (None, 'file') else 'the video'}"
                      if prog.get("lag_s") else "") + ".")
    elif run["status"] == "crashed":
        st.error(f"**{run_id}**: crashed. {run['error']}")
    else:
        kind = "stream" if prog and prog.get("stream_status") not in (None, "file") else "video"
        st.info(f"**{run_id}**: {run['status']}. {summ['video_s']} s of {kind} processed.")

    # ---- live stream health (cameras only) ----
    if prog and prog.get("stream_status") not in (None, "file"):
        recv, drop = prog.get("frames_received") or 0, prog.get("frames_dropped") or 0
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Stream", prog["stream_status"], help="live, reconnecting, or stopped at the end of the run.")
        s2.metric("Frames in / processed per s", f"{prog.get('fps_in') or 0:.1f} / {prog.get('fps_proc') or 0:.1f}")
        s3.metric("Dropped frames", f"{100 * drop / recv:.1f}%" if recv else "0%",
                  help=f"{drop} of {recv} received frames were skipped because the worker was still busy with an older frame. "
                       "Speeds use each frame's real time, so a skipped frame doesn't distort them.")
        s4.metric("Delay (s)", "—" if prog.get("delay_s") is None else f"{prog['delay_s']:.2f}",
                  help="From a frame arriving to its results being computed. Reconnects so far: "
                       f"{prog.get('reconnects') or 0}.")
        ev = storage.stream_events(con, run_id)
        if ev:
            with st.expander(f"Stream events ({len(ev)})"):
                st.dataframe(pd.DataFrame([{"time": time.strftime("%H:%M:%S", time.localtime(e["wall"])),
                                            "stream t (s)": e["t_s"], "event": e["event"], "detail": e["detail"]}
                                           for e in ev[-50:]][::-1]), hide_index=True)

    # ---- headline numbers (all from SQL on the stored rows) ----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cartons counted", summ["count"])
    if prog and prog["belt_speed_mps"] is not None:
        c2.metric("Belt speed (m/s)", fmt_speed(prog["belt_speed_mps"]),
                  help="Median of the last second's readings from the belt surface itself.")
    else:
        c2.metric("Belt speed (m/s)", "NO READING", help="Not enough belt texture to measure. This is not 0.")
    last = items.dropna(subset=["speed_mps"]).tail(1)
    c3.metric("Last carton (m/s)", fmt_speed(last["speed_mps"].iloc[0]) if len(last) else "—",
              help="The most recently counted carton that has a speed reading.")
    c4.metric("Mean carton (m/s)", fmt_speed(summ["mean_carton_speed_mps"]),
              help=f"{summ['cartons_with_speed']} of {summ['count']} counted cartons have a speed reading.")

    # ---- latest frame and recent cartons ----
    left, right = st.columns([3, 2])
    frame = path.parent / "frames" / f"{run_id}.jpg"
    if frame.exists():
        left.image(frame.read_bytes(), caption="Latest frame (green: counted)", width="stretch")
    else:
        left.caption("No frame saved for this run.")
    right.subheader("Latest cartons")
    recent = items.sort_values("crossed_at_s", ascending=False).head(12)
    right.dataframe(recent[["track_id", "crossed_at_s", "speed_mps", "speed_readings"]], hide_index=True,
                    column_config={"track_id": "track", "crossed_at_s": st.column_config.NumberColumn("crossed (s)", format="%.1f"),
                                   "speed_mps": st.column_config.NumberColumn("speed (m/s)", format="%.3f"),
                                   "speed_readings": "readings"})
    right.caption(f"{summ['count'] - summ['cartons_with_speed']} counted cartons have no speed reading "
                  "(the carton was never measured reliably; see Phase 4).")

    # ---- history ----
    a, b = st.columns(2)
    if not belt.empty:
        a.subheader("Belt speed")
        a.altair_chart(belt_chart(belt), width="stretch")
        a.caption(f"Reading on {100 * (summ['belt_reading_fraction'] or 0):.0f}% of samples. Grey: no reading.")
    if not items.empty:
        b.subheader("Carton speeds")
        b.altair_chart(carton_chart(items), width="stretch")
        b.subheader("Count over time")
        b.altair_chart(count_chart(items), width="stretch")

    # ---- downloads ----
    d1, d2, d3 = st.columns(3)
    d1.download_button("items.csv", storage.to_csv(storage.items(con, run_id), storage.ITEM_COLS),
                       f"{run_id}_items.csv", "text/csv", key="dl_items", on_click="ignore")
    d2.download_button("belt_speed.csv", storage.to_csv(storage.belt_rows(con, run_id), storage.BELT_COLS),
                       f"{run_id}_belt_speed.csv", "text/csv", key="dl_belt", on_click="ignore")
    d3.download_button("summary.json", json.dumps(summ, indent=1), f"{run_id}_summary.json", "application/json",
                       key="dl_summary", on_click="ignore")
    st.session_state["_shown"] = {"run_id": run_id, "count": summ["count"], "rendered_at": time.time()}


live()
