"""Severity page (Grant). Called from app.py with the already-filtered `view`.

Scoring lives in severity.py; this file only draws the page.
"""
import pandas as pd
import pydeck as pdk
import streamlit as st

from severity import FLAGS, active_flags, add_severity

DALLAS = dict(latitude=32.80, longitude=-96.78)
# low -> high severity (same ramp as app.py)
RAMP = [[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]]


def severity_grid(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Bin to a ~100 m grid, summing severity per cell (keeps the browser payload small)."""
    scale = 10**decimals
    cells = (
        pd.DataFrame({
            "lat": (df["lat"].to_numpy() * scale).round().astype("int32"),
            "lon": (df["lon"].to_numpy() * scale).round().astype("int32"),
            "severity": df["severity"].to_numpy(),
        })
        .groupby(["lat", "lon"])
        .agg(severity=("severity", "sum"), count=("severity", "size"))
        .reset_index()
    )
    cells[["lat", "lon"]] = cells[["lat", "lon"]] / scale
    return cells


def render(view: pd.DataFrame) -> None:
    st.subheader("Crime severity")
    sev = add_severity(view)
    flags = active_flags(view)
    month = sev["date"].dt.strftime("%Y-%m")

    if "nibrs_group" not in view.columns:
        st.info("`nibrs_group` isn't in the data yet, so every incident uses a group weight of 1.")

    c1, c2 = st.columns(2)
    c1.metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}")
    c2.metric("Flags in use", ", ".join(FLAGS[f][0] for f in flags) if flags else "none")

    t1, t2 = st.columns(2)
    hex_radius = t1.slider("Hexagon radius (m)", 100, 1500, 400, step=50)
    mode = t2.radio("Time", ["Whole period", "Month by month"], horizontal=True)
    if mode == "Month by month":
        months = sorted(month.unique())
        pick = st.select_slider("Month", options=months, value=months[-1])
        shown = sev[month == pick]
    else:
        shown = sev

    if shown.empty:
        st.info("No incidents in this month.")
        return

    cells = severity_grid(shown)
    cells["avg_severity"] = cells["severity"] / cells["count"]
    layer = pdk.Layer(
        "HexagonLayer",
        cells,
        get_position=["lon", "lat"],
        get_elevation_weight="count",       # height = number of incidents
        elevation_aggregation="SUM",
        get_color_weight="avg_severity",    # color = average severity
        color_aggregation="MEAN",
        color_domain=[0, 10],               # fixed scale, so months are comparable
        color_range=RAMP,
        radius=hex_radius,
        elevation_scale=4 if hex_radius < 500 else 8,
        elevation_range=[0, 1000],
        extruded=True,
        pickable=True,
        coverage=0.9,
        opacity=0.7,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(**DALLAS, zoom=10, pitch=45),
            tooltip={"text": "{elevationValue} incidents\nAvg severity {colorValue}"},
        ),
        height=620,
    )
    st.markdown(
        "<small>Height = number of incidents in the hexagon. "
        "Color = average severity on a fixed 0-10 scale.</small>",
        unsafe_allow_html=True,
    )

    st.subheader("Monthly severity")
    monthly = sev.groupby(month)["severity"].agg(["size", "mean"])
    monthly.columns = ["Incidents", "Avg severity"]
    left, right = st.columns(2)
    left.line_chart(monthly["Avg severity"], height=260)
    right.line_chart(monthly["Incidents"], height=260)

    if flags:
        st.subheader("Flag rates")
        st.bar_chart(
            sev[flags].mean().mul(100).rename(lambda f: FLAGS[f][0]).rename("% of incidents"),
            horizontal=True,
            height=200,
        )