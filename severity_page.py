"""Severity page (Grant). Called from app.py with the already-filtered `view`.

"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import altair as alt

from severity import FLAGS, FLAG_NAMES, add_severity

DALLAS = dict(latitude=32.80, longitude=-96.78)
# low -> high severity (same ramp as app.py)
RAMP = np.array([[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]])
MAX_HEIGHT_M = 3000  # tallest hexagon
DIVISION_EXCLUDE = {"Unknown"}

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


def color_stops(avgs: pd.Series) -> np.ndarray:
    """Quantile breaks so each ramp color covers about the same number of hexagons."""
    return np.quantile(avgs.to_numpy(), np.linspace(0, 1, len(RAMP)))


def build_deck(hexes: pd.DataFrame, stops: np.ndarray, max_count: int) -> pdk.Deck:
    """Color = average severity against quantile stops. Height = count / max_count."""
    avg = hexes["avg_severity"].to_numpy()
    rgb = np.column_stack([np.interp(avg, stops, RAMP[:, c]) for c in range(3)]).round().astype(int)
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


def legend(stops: np.ndarray) -> None:
    lowest, highest = stops.min(), stops.max()
    st.markdown(
        "<small>Height = number of incidents in the hexagon. "
        f"Color = average severity ranked against other hexagons, yellow = lowest ({lowest:.2f}) "
        f"to dark red = highest ({highest:.2f}). Each color covers about the same number of hexagons.</small>",
        unsafe_allow_html=True,
    )


def division_stats(df: pd.DataFrame, divisions: list[str]) -> pd.DataFrame:
    """Incident count and avg severity per division, in a fixed division order."""
    stats = (
        df[df["division"].isin(divisions)]
        .groupby("division", observed=True)["severity"]
        .agg(count="size", avg="mean")
    )
    stats.index = stats.index.astype(str)
    stats = stats.reindex(divisions)
    stats["count"] = stats["count"].fillna(0)
    return stats


def radar_ranges(all_stats) -> dict[str, tuple[float, float]]:
    """Min/max of each metric across every frame, so shapes are comparable month to month."""
    combined = pd.concat(list(all_stats))
    return {col: (float(combined[col].min()), float(combined[col].max())) for col in ["count", "avg"]}


def scale(s: pd.Series, lo: float, hi: float) -> pd.Series:
    if hi <= lo:
        return pd.Series(0.5, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0, 1).fillna(0)


def build_radar(stats: pd.DataFrame, ranges: dict[str, tuple[float, float]]) -> go.Figure:
    theta = list(stats.index) + [stats.index[0]]
    fig = go.Figure()
    for col, name, fmt in [("count", "Incidents", ",.0f"), ("avg", "Avg severity", ".2f")]:
        r = scale(stats[col], *ranges[col])
        raw = stats[col]
        fig.add_trace(go.Scatterpolar(
            r=list(r) + [r.iloc[0]],
            theta=theta,
            name=name,
            fill="toself",
            customdata=list(raw) + [raw.iloc[0]],
            hovertemplate=f"%{{theta}}<br>{name}: %{{customdata:{fmt}}}<extra></extra>",
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)),
        height=450,
        margin=dict(t=30, b=30, l=60, r=60),
        legend=dict(orientation="h", y=-0.1),
    )
    return fig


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
    flags = FLAG_NAMES
    month = sev["date"].dt.strftime("%Y-%m")
    divisions = sorted(d for d in sev["division"].astype(str).unique() if d not in DIVISION_EXCLUDE)

    c1, c2 = st.columns(2)
    c1.metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}")
    c2.metric("Flags in use", ", ".join(FLAGS[f][0] for f in flags) if flags else "none")

    t1, t2, t3 = st.columns(3)
    hex_radius = t1.slider("Hexagon radius (m)", 100, 1500, 400, step=50)
    min_count = t2.slider("Min incidents per hexagon", 1, 50, 5)
    mode = t3.radio("Time", ["Whole period", "Month by month"], horizontal=True)

    def bins_for(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        b = hex_bins(df, hex_radius)
        return b[b["count"] >= min_count]

    if mode == "Whole period":
        hexes = bins_for(sev)
        stats = division_stats(sev, divisions)
        if hexes.empty:
            st.info("No hexagons match. Try a lower minimum or a larger radius.")
        else:
            stops = color_stops(hexes["avg_severity"])
            st.pydeck_chart(build_deck(hexes, stops, hexes["count"].max()), height=620)
            legend(stops)
        st.markdown("##### Incidents vs severity by division")
        st.plotly_chart(build_radar(stats, radar_ranges([stats])), use_container_width=True, key="radar_all")
    else:
        months = sorted(month.unique())
        frames = {m: bins_for(sev[month == m]) for m in months}
        stats = {m: division_stats(sev[month == m], divisions) for m in months}
        ranges = radar_ranges(stats.values())
        # one height scale and one color scale for every month
        max_count = max((f["count"].max() for f in frames.values() if not f.empty), default=1)
        nonempty = [f["avg_severity"] for f in frames.values() if not f.empty]
        stops = color_stops(pd.concat(nonempty)) if nonempty else None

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
                    st.pydeck_chart(build_deck(frames[m], stops, max_count), height=620)
                st.markdown("##### Incidents vs severity by division")
                st.plotly_chart(build_radar(stats[m], ranges), use_container_width=True, key=f"radar_{m}")

        if play:
            for m in months:
                show(m)
                time.sleep(speed)
        else:
            show(pick)

        if stops is not None:
            legend(stops)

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