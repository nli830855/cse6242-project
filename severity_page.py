"""Severity page (Grant). Called from app.py with the already-filtered `view`.

Scoring lives in severity.py; this file only draws the page.

"""
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from severity import FLAGS, active_flags, add_severity

DALLAS = dict(latitude=32.80, longitude=-96.78)
# low -> high severity (same ramp as app.py)
RAMP = [[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]]
MAX_SEVERITY = 10
MAX_HEIGHT_M = 3000  # tallest hexagon

# Flat-earth projection around Dallas; accurate enough at city scale
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(DALLAS["latitude"]))


def hex_bins(df: pd.DataFrame, radius_m: float) -> pd.DataFrame:
    """Assign incidents to a flat-top hex grid; return one row per hexagon."""
    x = (df["lon"].to_numpy() - DALLAS["longitude"]) * M_PER_DEG_LON
    y = (df["lat"].to_numpy() - DALLAS["latitude"]) * M_PER_DEG_LAT

    # fractional axial coordinates, then cube rounding to the nearest hexagon
    q = (2 / 3 * x) / radius_m
    r = (-x / 3 + np.sqrt(3) / 3 * y) / radius_m
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)

    bins = (
        pd.DataFrame({
            "q": rq.astype("int32"),
            "r": rr.astype("int32"),
            "severity": df["severity"].to_numpy(),
        })
        .groupby(["q", "r"])
        .agg(count=("severity", "size"), avg_severity=("severity", "mean"))
        .reset_index()
    )

    # hexagon centers and corners, back to lon/lat
    cx = radius_m * 1.5 * bins["q"].to_numpy()
    cy = radius_m * np.sqrt(3) * (bins["r"].to_numpy() + bins["q"].to_numpy() / 2)
    angles = np.radians(np.arange(6) * 60)
    size = radius_m * 0.9  # small gap between hexagons
    lon = DALLAS["longitude"] + (cx[:, None] + size * np.cos(angles)) / M_PER_DEG_LON
    lat = DALLAS["latitude"] + (cy[:, None] + size * np.sin(angles)) / M_PER_DEG_LAT
    bins["polygon"] = [np.column_stack([lo, la]).tolist() for lo, la in zip(lon, lat)]
    return bins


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

    t1, t2, t3 = st.columns(3)
    hex_radius = t1.slider("Hexagon radius (m)", 100, 1500, 400, step=50)
    min_count = t2.slider("Min incidents per hexagon", 1, 50, 5)
    mode = t3.radio("Time", ["Whole period", "Month by month"], horizontal=True)
    if mode == "Month by month":
        months = sorted(month.unique())
        pick = st.select_slider("Month", options=months, value=months[-1])
        shown = sev[month == pick]
    else:
        shown = sev

    hexes = hex_bins(shown, hex_radius) if not shown.empty else pd.DataFrame()
    if not hexes.empty:
        hexes = hexes[hexes["count"] >= min_count]
    if hexes.empty:
        st.info("No hexagons match. Try a lower minimum or a larger radius.")
        return

    # fixed 0-10 color scale, so months are comparable
    idx = np.clip(np.round(hexes["avg_severity"] / MAX_SEVERITY * (len(RAMP) - 1)), 0, len(RAMP) - 1)
    hexes["color"] = [RAMP[int(i)] + [200] for i in idx]
    hexes["elevation"] = hexes["count"] / hexes["count"].max() * MAX_HEIGHT_M
    hexes["avg_label"] = hexes["avg_severity"].round(2)

    layer = pdk.Layer(
        "PolygonLayer",
        hexes[["polygon", "color", "elevation", "count", "avg_label"]],
        get_polygon="polygon",
        get_fill_color="color",
        get_elevation="elevation",
        extruded=True,
        pickable=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(**DALLAS, zoom=10, pitch=45),
            tooltip={"text": "{count} incidents\nAvg severity {avg_label}"},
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