import json
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).parent / "data" / "cluster_summary.parquet"
STEP_SECONDS = 0.8


@st.cache_data
def load():
    d = pd.read_parquet(DATA)
    d["polygon"] = d["polygon"].map(json.loads)
    return d

def render():
    st.header("Persistent hotspots")
    d = load()

    quarters = sorted(d["quarter"].unique())
    ss = st.session_state
    ss.setdefault("playing", False)
    ss.setdefault("quarter_sel", quarters[0])

    # run_every is fixed when the fragment is created, so build it here
    # from the current playing state (the app reruns when play is toggled)
    st.fragment(_body, run_every=STEP_SECONDS if ss.playing else None)(d, quarters)


def _body(d, quarters):
    ss = st.session_state

    # Advance one quarter per timer tick, before the slider is created
    if ss.playing:
        i = quarters.index(ss.quarter_sel)
        if i < len(quarters) - 1:
            ss.quarter_sel = quarters[i + 1]
        else:
            ss.playing = False
            st.rerun()          # full rerun so the timer turns off

    c_play, c_slider = st.columns([1, 6])
    if c_play.button("⏸ Pause" if ss.playing else "▶ Play", use_container_width=True):
        if not ss.playing and ss.quarter_sel == quarters[-1]:
            ss.quarter_sel = quarters[0]      # replay from the start
        ss.playing = not ss.playing
        st.rerun()              # full rerun so run_every updates
    q = c_slider.select_slider("Quarter", options=quarters, key="quarter_sel")


    cur = d[d["quarter"] == q]

    polys = pdk.Layer(
        "PolygonLayer", cur,
        get_polygon="polygon",
        get_fill_color=[220, 60, 40, 70],
        get_line_color=[220, 60, 40, 200],
        line_width_min_pixels=2,
        pickable=True,
    )
    centers = pdk.Layer(
        "ScatterplotLayer", cur,
        get_position=["lon", "lat"],
        get_radius=120,
        get_fill_color=[20, 20, 20, 220],
        pickable=True,
    )

    # Fixed view so every quarter is framed identically
    view_state = pdk.ViewState(latitude=32.78, longitude=-96.80, zoom=10)

    st.pydeck_chart(
        pdk.Deck(
            layers=[polys, centers],
            initial_view_state=view_state,
            map_style="light",
            tooltip={"text": "Incidents: {n}"},
        )
    )

    st.dataframe(cur[["label2", "n", "lat", "lon"]], hide_index=True)