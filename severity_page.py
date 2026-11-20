"""Severity page (Grant). Called from app.py with the already-filtered `view`."""

import base64
import io
import time

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from PIL import Image

from severity import FLAGS, FLAG_NAMES, GROUP_WEIGHTS, add_severity

DALLAS = {"latitude": 32.80, "longitude": -96.78}
DIVISION_ORDER = ["NORTH CENTRAL", "NORTHEAST", "CBD", "SOUTHEAST", "SOUTH CENTRAL", "SOUTHWEST", "CENTRAL", "NORTHWEST"]

GROUP_LABELS = {weight: group for group, weight in GROUP_WEIGHTS.items()}
GROUP_COLORS = ["#bd0026", "#fd8d3c", "#fed976"]

RADAR_CELL_M = 100
RADAR_SMOOTH_M = 100
RADAR_FLOOR = 0.01
RADAR_ALPHA = 150
RADAR_RAMP = np.array([
    [0, 236, 0], [0, 200, 0], [0, 144, 0],
    [255, 255, 0], [231, 192, 0], [255, 144, 0],
    [255, 0, 0], [214, 0, 0], [192, 0, 0], [255, 0, 255],
])

M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(DALLAS["latitude"]))


def project(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = (df["lon"].to_numpy() - DALLAS["longitude"]) * M_PER_DEG_LON
    y = (df["lat"].to_numpy() - DALLAS["latitude"]) * M_PER_DEG_LAT
    return x, y


def radar_edges(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x, y = project(df)
    xe = np.arange(x.min(), x.max() + RADAR_CELL_M, RADAR_CELL_M)
    ye = np.arange(y.min(), y.max() + RADAR_CELL_M, RADAR_CELL_M)
    return xe, ye


def radar_bounds(xe: np.ndarray, ye: np.ndarray) -> list:
    return [
        float(DALLAS["longitude"] + xe.min() / M_PER_DEG_LON),
        float(DALLAS["latitude"] + ye.min() / M_PER_DEG_LAT),
        float(DALLAS["longitude"] + xe.max() / M_PER_DEG_LON),
        float(DALLAS["latitude"] + ye.max() / M_PER_DEG_LAT),
    ]


def blur_matrix(n_cells: int) -> np.ndarray:
    i = np.arange(n_cells)
    sigma = RADAR_SMOOTH_M / RADAR_CELL_M
    return np.exp(-0.5 * ((i[:, None] - i[None, :]) / sigma) ** 2)


def radar_density(df: pd.DataFrame, xe, ye, bx, by) -> np.ndarray:
    x, y = project(df)
    h, _, _ = np.histogram2d(y, x, bins=[ye, xe], weights=df["severity"].to_numpy())
    return by @ h @ bx


def radar_stops(grids: list) -> np.ndarray:
    floor = max(g.max() for g in grids) * RADAR_FLOOR
    drawn = np.concatenate([g[g >= floor] for g in grids])
    return np.quantile(drawn, np.linspace(0, 1, len(RADAR_RAMP)))


def radar_image(grid: np.ndarray, stops: np.ndarray) -> str:
    rgb = np.stack([np.interp(grid, stops, RADAR_RAMP[:, c]) for c in range(3)], axis=-1)
    alpha = np.where(grid >= stops.min(), RADAR_ALPHA, 0)
    rgba = np.dstack([rgb, alpha]).round().astype("uint8")
    rgba = np.ascontiguousarray(rgba[::-1])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_radar_map(grid: np.ndarray, stops: np.ndarray, bounds: list) -> pdk.Deck:
    image = pdk.types.String(radar_image(grid, stops))
    layer = pdk.Layer("BitmapLayer", data=None, image=image, bounds=bounds)
    return pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(**DALLAS, zoom=10, pitch=0))


def radar_legend(stops: np.ndarray) -> None:
    per_km2 = stops * 1e6 / (2 * np.pi * RADAR_SMOOTH_M ** 2)
    colors = ", ".join(f"rgb({r},{g},{b})" for r, g, b in RADAR_RAMP)
    labels = "".join(f"<span>{v:,.0f}</span>" if v >= 10 else f"<span>{v:.1f}</span>" for v in per_km2)
    st.markdown(
        f'<div style="height:14px;background:linear-gradient(to right, {colors});opacity:{RADAR_ALPHA / 255:.2f}"></div>'
        f'<div style="display:flex;justify-content:space-between;font-size:0.8em">{labels}</div>'
        f"<small>Severity points per km², blurred over about {RADAR_SMOOTH_M} m. "
        f"Areas below {per_km2.min():,.1f} are not drawn. "
        "Each gap between labels holds about the same number of drawn cells.</small>",
        unsafe_allow_html=True,
    )


def radar_section(grid: np.ndarray, stops: np.ndarray, bounds: list) -> None:
    st.markdown("##### Severity Radar")
    st.pydeck_chart(build_radar_map(grid, stops, bounds), height=620)
    radar_legend(stops)


def division_stats(df: pd.DataFrame, divisions: list) -> pd.DataFrame:
    stats = (
        df[df["division"].isin(divisions)]
        .groupby("division", observed=True)["severity"]
        .agg(count="size", avg="mean")
    )
    stats.index = stats.index.astype(str)
    stats = stats.reindex(divisions)
    stats["count"] = stats["count"].fillna(0)
    return stats


def build_division_radar(stats: pd.DataFrame) -> go.Figure:
    theta = DIVISION_ORDER + DIVISION_ORDER[:1]
    fig = go.Figure()

    for col, name, fmt in [("count", "Incidents", ",.0f"), ("avg", "Avg Severity", ".2f")]:
        raw = stats[col].fillna(0)
        maximum = raw.max()
        scaled = raw / maximum if maximum > 0 else raw

        fig.add_trace(go.Scatterpolar(
            r=scaled.tolist() + [scaled.iloc[0]],
            theta=theta,
            name=name,
            fill="toself",
            customdata=raw.tolist() + [raw.iloc[0]],
            hovertemplate=f"%{{theta}}<br>{name}: %{{customdata:{fmt}}}<extra></extra>",
        ))

    fig.update_layout(
        polar={
            "angularaxis": {
                "categoryorder": "array",
                "categoryarray": DIVISION_ORDER,
                "rotation": 90,
                "direction": "clockwise",
            },
            "radialaxis": {"range": [0, 1], "showticklabels": False},
        },
        height=400,
        margin={"t": 30, "b": 30, "l": 60, "r": 60},
        legend={"orientation": "h", "y": -0.1},
    )
    return fig


def monthly_chart(series: pd.Series, y_title: str, value_format: str) -> alt.Chart:
    data = pd.DataFrame({
        "label": pd.to_datetime(series.index).strftime("%b %Y"),
        "value": series.to_numpy(),
    })
    show_quarters = "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"

    return (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "label:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False, labelOverlap=False),
            ),
            y=alt.Y("value:Q", title=y_title),
            tooltip=[
                alt.Tooltip("label:N", title="Month"),
                alt.Tooltip("value:Q", title=y_title, format=value_format),
            ],
        )
        .properties(height=260)
    )


def group_chart(sev: pd.DataFrame, month: pd.Series) -> alt.Chart:
    data = pd.DataFrame({"month": month, "group": sev["group_weight"].map(GROUP_LABELS)}).dropna()
    counts = data.groupby(["month", "group"]).size().rename("incidents").reset_index()
    counts["label"] = pd.to_datetime(counts["month"]).dt.strftime("%b %Y")
    order = [pd.Period(m).strftime("%b %Y") for m in sorted(counts["month"].unique())]
    show_quarters = "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"

    return (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X(
                "label:N",
                sort=order,
                title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False, labelOverlap=False),
            ),
            y=alt.Y("incidents:Q", stack=True, title="Incidents"),
            color=alt.Color(
                "group:N",
                title="NIBRS Group",
                scale=alt.Scale(domain=list(GROUP_LABELS.values()), range=GROUP_COLORS),
                legend=alt.Legend(orient="top"),
            ),
            order=alt.Order("group:N", sort="ascending"),
            tooltip=[
                alt.Tooltip("label:N", title="Month"),
                alt.Tooltip("group:N", title="Group"),
                alt.Tooltip("incidents:Q", title="Incidents", format=",d"),
            ],
        )
        .properties(height=260)
    )


def flag_chart(sev: pd.DataFrame, month: pd.Series) -> alt.Chart:
    rates = sev.groupby(month)[FLAG_NAMES].mean()
    rates.columns = [FLAGS[f][0] for f in FLAG_NAMES]
    rates.index.name = "month"
    data = rates.reset_index().melt(id_vars="month", var_name="flag", value_name="pct")
    data["label"] = pd.to_datetime(data["month"]).dt.strftime("%b %Y")
    order = [pd.Period(m).strftime("%b %Y") for m in sorted(data["month"].unique())]
    show_quarters = "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"

    return (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "label:N",
                sort=order,
                title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False, labelOverlap=False),
            ),
            y=alt.Y("pct:Q", title="% of Incidents", axis=alt.Axis(format="%")),
            color=alt.Color("flag:N", title=None, legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("label:N", title="Month"),
                alt.Tooltip("flag:N", title="Flag"),
                alt.Tooltip("pct:Q", title="% of Incidents", format=".2%"),
            ],
        )
        .properties(height=400)
    )


def render(view: pd.DataFrame) -> None:
    st.subheader("Crime Severity: Data Available Since Jan 2018")
    sev = add_severity(view)

    if sev.empty:
        st.info("No severity data matches the current filters.")
        return

    flags = FLAG_NAMES
    month = sev["date"].dt.strftime("%Y-%m")
    divisions = DIVISION_ORDER

    c1, c2 = st.columns(2)
    c1.metric("Avg Severity (0-10)", f"{sev['severity'].mean():.2f}")
    c2.metric("Flags in Use", ", ".join(FLAGS[f][0] for f in flags) if flags else "None")

    xe, ye = radar_edges(sev)
    bx = blur_matrix(len(xe) - 1)
    by = blur_matrix(len(ye) - 1)
    bounds = radar_bounds(xe, ye)

    months = sorted(month.unique())
    grids = {m: radar_density(sev[month == m], xe, ye, bx, by) for m in months}
    r_stops = radar_stops(list(grids.values()))

    p1, p2 = st.columns([1, 3])
    play = p1.button("▶ Play")
    speed = p2.select_slider("Seconds per Month", [0.25, 0.5, 1.0, 2.0], value=0.5)
    pick = st.select_slider("Month", options=months, value=months[-1])
    frame = st.empty()

    def show(m: str) -> None:
        with frame.container():
            st.markdown(f"#### {pd.Period(m).strftime('%B %Y')}")
            radar_section(grids[m], r_stops, bounds)

    if play:
        for m in months:
            show(m)
            time.sleep(speed)
    else:
        show(pick)

    monthly = sev.groupby(month)["severity"].agg(["size", "mean"])
    monthly.columns = ["Incidents", "Avg Severity"]

    left, right = st.columns(2)
    with left:
        st.subheader("Avg Severity by Month")
        st.altair_chart(monthly_chart(monthly["Avg Severity"], "Avg Severity (0-10)", ".2f"), width="stretch")
    with right:
        st.subheader("Incidents by Month")
        st.altair_chart(group_chart(sev, month), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Flag Rates by Month")
        st.altair_chart(flag_chart(sev, month), width="stretch")
    with right:
        st.subheader("Incidents vs Severity by Division")
        stats = division_stats(sev, divisions)
        graph_col, table_col = st.columns([2, 1])

        with graph_col:
            st.plotly_chart(build_division_radar(stats), width="stretch")

        with table_col:
            summary = stats.rename(columns={"count": "Incidents", "avg": "Avg Severity"})
            summary.index.name = "Division"
            styled = (
                summary.style
                .format({"Incidents": "{:,.0f}", "Avg Severity": "{:.2f}"})
                .set_properties(**{"text-align": "center"})
                .set_table_styles([
                    {"selector": "th", "props": [("text-align", "center")]},
                    {"selector": "td", "props": [("text-align", "center")]},
                ])
            )
            st.table(styled)