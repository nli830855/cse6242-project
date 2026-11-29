"""Proximity (Daniel): incidents around an address, as a map overlay + a details panel.

Date, hour and category filters come from the sidebar. The search isn't clipped to the
focus area (an address can sit on a boundary); the focus area is drawn on the map instead.
"""
from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st

import analytics as an
import charts
import ui
from data import Context, get_view, scored
from proximity import filter_by_radius

MAX_RESULT_POINTS = 5000


def search_results(ctx: Context, search) -> pd.DataFrame:
    lat, lon, radius_mi, _ = search
    return filter_by_radius(get_view(ctx.f.unscoped()), lat, lon, radius_mi)


def results_layer(results: pd.DataFrame) -> pdk.Layer | None:
    """Incidents inside the radius; darker blue = more severe, gray = unscored (the circle itself is red)."""
    if results.empty:
        return None
    pts = results if len(results) <= MAX_RESULT_POINTS else results.sample(MAX_RESULT_POINTS, random_state=42)
    sev = pts["severity"]
    data = pd.DataFrame({
        "lat": pts["lat"], "lon": pts["lon"],
        "color": [[int(147 - 12 * s), int(197 - 13 * s), int(253 - 7 * s), 210] if pd.notna(s)
                  else [120, 120, 120, 120] for s in sev],  # light blue (0) -> deep blue (10)
        "tip": ("<b>" + pts["incident_type"].astype(str).str.title() + "</b><br/>"
                + pts["nibrs_category"].astype(str).str.title() + "<br/>"
                + pts["date"].dt.strftime("%Y-%m-%d") + " · " + pts["distance_miles"].round(2).astype(str) + " mi"
                + "<br/>severity " + sev.round(1).astype(str)),
    })
    return pdk.Layer("ScatterplotLayer", data, get_position=["lon", "lat"], get_fill_color="color", get_radius=30,
                     radius_min_pixels=3, radius_max_pixels=7, get_line_color=[255, 255, 255, 160], stroked=True,
                     line_width_min_pixels=1, pickable=True, auto_highlight=True)


def render(ctx: Context, search, results: pd.DataFrame) -> None:
    lat, lon, radius_mi, address = search
    st.subheader(f"Proximity · {radius_mi:g} mi around {address}")
    sev = scored(results)
    city_avg = scored(get_view(ctx.f.unscoped()))["severity"].mean()
    monthly_avg = results.groupby("ym")["severity"].mean()
    c = st.columns(5)
    c[0].metric("Total incidents", f"{len(results):,}")
    c[1].metric("Average distance", f"{results['distance_miles'].mean():.2f} mi" if len(results) else "n/a")
    c[2].metric("Closest incident", f"{results['distance_miles'].min():.2f} mi" if len(results) else "n/a")
    c[3].metric("Avg severity", f"{sev['severity'].mean():.2f}" if len(sev) else "n/a",
                f"{sev['severity'].mean() - city_avg:+.2f} vs city" if len(sev) else None, delta_color="inverse")
    ui.trend_metric(c[4], "Severity trend, 12 mo", an.trend_pct(monthly_avg, 12))
    if results.empty:
        st.info("No incidents matched. Widen the radius or relax the sidebar filters.")
        return

    left, right = st.columns(2)
    breakdown = an.category_breakdown(results, top=None)
    height = min(max(300, 24 * len(breakdown)), 560)
    with left:
        st.markdown("**Crime breakdown**")
        ui.plot(charts.category_count_chart(breakdown, height=height))
    with right:
        st.markdown("**Severity trend and change points around this address**")
        result = an.changepoints_for(results, ctx.f, ctx.penalty, ctx.min_size)
        if result is None:
            st.info("Change points need at least 24 months in the window.")
        else:
            ui.plot(charts.changepoint_chart(result, height=height))
            n = len(result.changepoints)
            st.caption(f"{n} sustained shift{'s' * (n != 1)} (β={ctx.penalty}, min {ctx.min_size} months).")
    ui.trend_boxes(an.trend_table(monthly_avg))
    st.download_button(
        "Download search results (CSV)",
        data=lambda: results.drop(columns=["ym"]).to_csv(index=False).encode("utf-8"),
        file_name="dallas_proximity_results.csv", mime="text/csv", on_click="ignore",
    )
