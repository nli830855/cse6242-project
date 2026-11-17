"""Severity page (Grant). Called from app.py with the already-filtered `view`.

"""
import time

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import altair as alt

from severity import FLAGS, active_flags, add_severity

DALLAS = dict(latitude=32.80, longitude=-96.78)
# low -> high severity (same ramp as app.py)
RAMP = np.array([[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]])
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


def build_deck(hexes: pd.DataFrame, lo: float, hi: float, max_count: int) -> pdk.Deck:
    """Color = average severity, stretched over [lo, hi]. Height = count / max_count."""
    if hi > lo:
        t = ((hexes["avg_severity"] - lo) / (hi - lo)).clip(0, 1).to_numpy()
    else:
        t = np.full(len(hexes), 0.5)
    stops = np.linspace(0, 1, len(RAMP))
    rgb = np.column_stack([np.interp(t, stops, RAMP[:, c]) for c in range(3)]).round().astype(int)
    hexes = hexes.assign(
        color=[list(c) + [200] for c in rgb.tolist()],
        elevation=hexes["count"] / max_count * MAX_HEIGHT_M,
        avg_label=hexes["avg_severity"].round(2),
    )
    layer = pdk.Layer(
        "PolygonLayer",
        hexes[["polygon", "color", "elevation", "count", "avg_label"]],
        get_polygon="polygon",
        get_fill_color="color",
        get_elevation="elevation",
        extruded=True,
        pickable=True,
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(**DALLAS, zoom=10, pitch=45),
        tooltip={"text": "{count} incidents\nAvg severity {avg_label}"},
    )

def monthly_chart(series: pd.Series, y_title: str, value_format: str) -> alt.Chart:
    """Excel-style line chart: category axis, labels on Jan/Apr/Jul/Oct only."""
    data = pd.DataFrame({
        "label": pd.to_datetime(series.index).strftime("%b %Y"),
        "value": series.to_numpy(),
    })
    show_quarters = (
        "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"
    )
    return (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X("label:N", sort=None, title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False,
                    labelOverlap=False)),
            y=alt.Y("value:Q", title=y_title),
            tooltip=[alt.Tooltip("label:N", title="Month"),
                     alt.Tooltip("value:Q", title=y_title, format=value_format)],
        )
        .properties(height=260)
    )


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

    # Color scale runs from the lowest to highest score in the filtered data
    lo, hi = float(sev["severity"].min()), float(sev["severity"].max())

    def bins_for(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        b = hex_bins(df, hex_radius)
        return b[b["count"] >= min_count]

    if mode == "Whole period":
        hexes = bins_for(sev)
        if hexes.empty:
            st.info("No hexagons match. Try a lower minimum or a larger radius.")
        else:
            st.pydeck_chart(build_deck(hexes, lo, hi, hexes["count"].max()), height=620)
    else:
        months = sorted(month.unique())
        frames = {m: bins_for(sev[month == m]) for m in months}
        # one height scale for every month, so taller really means more incidents
        max_count = max((f["count"].max() for f in frames.values() if not f.empty), default=1)

        p1, p2 = st.columns([1, 3])
        play = p1.button("▶ Play")
        speed = p2.select_slider("Seconds per month", [0.25, 0.5, 1.0, 2.0], value=0.5)
        pick = st.select_slider("Month", options=months, value=months[-1])
        frame = st.empty()

        def show(m: str) -> None:
            with frame.container():
                st.markdown(f"#### {pd.Period(m).strftime('%B %Y')}")
                if frames[m].empty:
                    st.info("No hexagons match this month.")
                else:
                    st.pydeck_chart(build_deck(frames[m], lo, hi, max_count), height=620)

        if play:
            for m in months:
                show(m)
                time.sleep(speed)
        else:
            show(pick)

    st.markdown(
        "<small>Height = number of incidents in the hexagon. "
        f"Color = average severity, yellow = {lo:.2f} to dark red = {hi:.2f}.</small>",
        unsafe_allow_html=True,
    )

    monthly = sev.groupby(month)["severity"].agg(["size", "mean"])
    monthly.columns = ["Incidents", "Avg severity"]
    left, right = st.columns(2)
    with left:
        st.subheader("Avg severity by month")
        st.altair_chart(monthly_chart(monthly["Avg severity"], "Avg severity (0-10)", ".2f"), use_container_width=True)
    with right:
        st.subheader("Incidents by month")
        st.altair_chart(monthly_chart(monthly["Incidents"], "Incidents", ",d"), use_container_width=True)

    if flags:
        st.subheader("Flag rates")
        rates = pd.DataFrame({
            "flag": [FLAGS[f][0] for f in flags],
            "pct": sev[flags].mean().to_numpy(),
        })
        base = alt.Chart(rates).encode(
            y=alt.Y("flag:N", sort="-x", title=None),
            x=alt.X("pct:Q", title="% of incidents",
                    axis=alt.Axis(format="%", tickMinStep=0.01)),
        )
        bars = base.mark_bar()
        labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("pct:Q", format=".2%"))
        st.altair_chart((bars + labels).properties(height=200), use_container_width=True)