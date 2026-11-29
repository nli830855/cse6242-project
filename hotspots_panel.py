"""Hotspots over time: its own section at the bottom of the dashboard, with a quarter-by-quarter player.

Quarterly DBSCAN clusters are precomputed citywide by cluster.py, so only the date window
applies (category filters don't). The focus area is outlined; hotspots touching it are
emphasized and the rest faded.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import analytics as an
import charts
import maps
import ui
from data import Context

PERSISTENCE = "All quarters (persistence)"


def _table(cur: pd.DataFrame) -> None:
    st.dataframe(
        cur[["label2", "n", "lat", "lon"]].sort_values("n", ascending=False)
        .rename(columns={"label2": "Hotspot", "n": "Incidents", "lat": "Centroid lat", "lon": "Centroid lon"}),
        hide_index=True, width="stretch", height=300,
    )


def render(ctx: Context, clusters: pd.DataFrame) -> None:
    st.subheader("Hotspots over time")
    st.caption("DBSCAN density clusters of all incidents, one run per quarter (category filters don't apply to "
               "these precomputed clusters). Press Play to watch hotspots form, move and fade.")
    if clusters.empty:
        st.info("No hotspot quarters in this date window (clusters cover 2014Q3 - 2026Q2).")
        return
    if ctx.area:
        clusters = clusters.assign(touches=an.hotspots_touching(clusters, ctx.area_col, ctx.area))
    quarters = sorted(clusters["quarter"].unique())
    lat, lon, zoom = maps.area_view(ctx.area_col, ctx.area)
    outlines = maps.boundary_layers(ctx.area_col, ctx.area)

    # Timeline first: it frames what the player shows
    ui.plot(charts.hotspot_chart(an.hotspot_timeline(ctx.f), height=280))
    if ctx.area:
        hit = clusters.loc[clusters["touches"], "quarter"].nunique()
        st.caption(f"{ctx.area_label} touched a hotspot in {hit} of {len(quarters)} quarters in this window.")

    persistence = st.toggle("Persistence view (stack every quarter in the window)", key="hot_persist")
    if persistence:
        map_col, table_col = st.columns([3, 2])
        with map_col:
            maps.show([*outlines, *maps.hotspot_layers(clusters, persistence=True)], lat, lon, zoom=zoom, height=480)
            st.caption("Darker violet = an area was a hotspot in more quarters.")
        with table_col:
            st.markdown("**Hotspots per quarter**")
            table = clusters.groupby("quarter").agg(Hotspots=("label2", "nunique"), Incidents=("n", "sum"))
            st.dataframe(table.sort_index(ascending=False).style.format({"Incidents": "{:,}"}),
                         width="stretch", height=440)
        return

    def draw(q: str) -> None:
        cur = clusters[clusters["quarter"] == q]
        if ctx.area:  # fade hotspots that don't touch the focus area
            layers = maps.hotspot_layers(cur[~cur["touches"]], faded=True) + maps.hotspot_layers(cur[cur["touches"]])
            shown = cur[cur["touches"]]
            headline = f"**{q}: {len(cur)} hotspots citywide, {len(shown)} in or touching {ctx.area_label}**"
        else:
            layers, shown, headline = maps.hotspot_layers(cur), cur, f"**{q}: {len(cur)} hotspots**"
        map_col, table_col = st.columns([3, 2])
        with map_col:
            maps.show([*outlines, *layers], lat, lon, zoom=zoom, height=480)
        with table_col:
            st.markdown(headline)
            _table(shown)

    ui.playback("hotspots", quarters, draw, label="Quarter", step_seconds=0.8)
