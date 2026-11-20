"""Severity page (Grant). Called from app.py with the already-filtered `view`.

"""
import base64
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import altair as alt
from PIL import Image

from severity import FLAGS, FLAG_NAMES, GROUP_WEIGHTS, add_severity

DALLAS = dict(latitude=32.80, longitude=-96.78)
# low -> high severity (same ramp as app.py)
RAMP = np.array([[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]])
MAX_HEIGHT_M = 3000  # tallest hexagon
DIVISION_EXCLUDE = {"Unknown"}
DIVISION_ORDER = [
    "NORTH CENTRAL",
    "NORTHEAST",
    "CBD",
    "SOUTHEAST",
    "SOUTH CENTRAL",
    "SOUTHWEST",
    "CENTRAL",
    "NORTHWEST",
]


# group_weight -> NIBRS group, built from severity.py so the two never drift apart
GROUP_LABELS = {weight: group for group, weight in GROUP_WEIGHTS.items()}
GROUP_COLORS = ["#bd0026", "#fd8d3c", "#fed976"]

# Weather radar map (150/400/0.01 provided unclear splits, just all red)
RADAR_CELL_M = 100    # grid cell size, increase = bigger groupings
RADAR_SMOOTH_M = 100  # blur radius (gaussian sigma), increase = merging of hotspots
RADAR_FLOOR = 0.01    # cells below this fraction of the peak are transparent, increase = fewer cells drawn
RADAR_ALPHA = 150   #Opacity of the added coloring, increase = hide more of the underlying map
# NWS reflectivity style: green -> yellow -> red -> magenta
RADAR_RAMP = np.array([
    [0, 236, 0], [0, 200, 0], [0, 144, 0],
    [255, 255, 0], [231, 192, 0], [255, 144, 0],
    [255, 0, 0], [214, 0, 0], [192, 0, 0], [255, 0, 255],
])

# Flat-earth projection around Dallas; accurate enough at city scale
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(DALLAS["latitude"]))


def project(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat -> meters east/north of DALLAS."""
    x = (df["lon"].to_numpy() - DALLAS["longitude"]) * M_PER_DEG_LON
    y = (df["lat"].to_numpy() - DALLAS["latitude"]) * M_PER_DEG_LAT
    return x, y

"""
def hex_bins(df: pd.DataFrame, radius_m: float) -> pd.DataFrame:
    #Assign incidents to a flat-top hex grid; return one row per hexagon.
    x, y = project(df)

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
    #Quantile breaks so each ramp color covers about the same number of hexagons.
    return np.quantile(avgs.to_numpy(), np.linspace(0, 1, len(RAMP)))


def build_deck(hexes: pd.DataFrame, stops: np.ndarray, max_count: int) -> pdk.Deck:
    #Color = average severity against quantile stops. Height = count / max_count.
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
"""

def radar_edges(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Cell edges in meters covering every incident in df, shared by all frames."""
    x, y = project(df)
    xe = np.arange(x.min(), x.max() + RADAR_CELL_M, RADAR_CELL_M)
    ye = np.arange(y.min(), y.max() + RADAR_CELL_M, RADAR_CELL_M)
    return xe, ye


def radar_bounds(xe: np.ndarray, ye: np.ndarray) -> list:
    # [west, south, east, north] in lon/lat for the BitmapLayer
    return [
        float(DALLAS["longitude"] + xe.min() / M_PER_DEG_LON),
        float(DALLAS["latitude"] + ye.min() / M_PER_DEG_LAT),
        float(DALLAS["longitude"] + xe.max() / M_PER_DEG_LON),
        float(DALLAS["latitude"] + ye.max() / M_PER_DEG_LAT),
    ]


def blur_matrix(n_cells: int) -> np.ndarray:
    """Gaussian weights between every pair of cells along one axis."""
    i = np.arange(n_cells)
    sigma = RADAR_SMOOTH_M / RADAR_CELL_M
    return np.exp(-0.5 * ((i[:, None] - i[None, :]) / sigma) ** 2)


def radar_density(df: pd.DataFrame, xe, ye, bx, by) -> np.ndarray:
    """Severity summed per cell, then blurred along both axes. Row 0 is the south edge."""
    x, y = project(df)
    h, _, _ = np.histogram2d(y, x, bins=[ye, xe], weights=df["severity"].to_numpy())
    return by @ h @ bx


def radar_stops(grids: list) -> np.ndarray:
    """Quantile breaks over drawn cells in every frame, so a color means the same thing each month."""
    floor = max(g.max() for g in grids) * RADAR_FLOOR
    drawn = np.concatenate([g[g >= floor] for g in grids])
    return np.quantile(drawn, np.linspace(0, 1, len(RADAR_RAMP)))


def radar_image(grid: np.ndarray, stops: np.ndarray) -> str:
    """Grid -> transparent PNG data URI."""
    rgb = np.stack([np.interp(grid, stops, RADAR_RAMP[:, c]) for c in range(3)], axis=-1)
    alpha = np.where(grid >= stops.min(), RADAR_ALPHA, 0)
    rgba = np.dstack([rgb, alpha]).round().astype("uint8")
    rgba = np.ascontiguousarray(rgba[::-1])  # image rows run north to south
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
        f'<div style="height:14px;background:linear-gradient(to right, {colors});'
        f'opacity:{RADAR_ALPHA / 255:.2f}"></div>'
        f'<div style="display:flex;justify-content:space-between;font-size:0.8em">{labels}</div>'
        f"<small>Severity points per km², blurred over about {RADAR_SMOOTH_M} m. "
        f"Areas below {per_km2.min():,.1f} are not drawn. "
        "Each gap between labels holds about the same number of drawn cells.</small>",
        unsafe_allow_html=True,
    )


def radar_section(grid: np.ndarray, stops: np.ndarray, bounds: list) -> None:
    st.markdown("##### Severity radar")
    st.pydeck_chart(build_radar_map(grid, stops, bounds), height=620)
    radar_legend(stops)


def division_stats(df: pd.DataFrame, divisions: list) -> pd.DataFrame:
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


def scale(s: pd.Series, lo: float, hi: float) -> pd.Series:
    if hi <= lo:
        return pd.Series(0.5, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0, 1).fillna(0)


def build_division_radar(stats: pd.DataFrame) -> go.Figure:
    theta = DIVISION_ORDER + DIVISION_ORDER[:1]
    fig = go.Figure()

    for col, name, fmt in [("count", "Incidents", ",.0f"), ("avg", "Avg severity", ".2f")]:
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
        polar=dict(
            angularaxis=dict(
                categoryorder="array",
                categoryarray=DIVISION_ORDER,
                rotation=90,
                direction="clockwise",
            ),
            radialaxis=dict(range=[0, 1], showticklabels=False),
        ),
        height=400,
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


def group_chart(sev: pd.DataFrame, month: pd.Series) -> alt.Chart:
    """Stacked monthly incident counts by NIBRS group. Blank group is left out."""
    data = pd.DataFrame({"month": month, "group": sev["group_weight"].map(GROUP_LABELS)}).dropna()
    counts = data.groupby(["month", "group"]).size().rename("incidents").reset_index()
    counts["label"] = pd.to_datetime(counts["month"]).dt.strftime("%b %Y")
    order = [pd.Period(m).strftime("%b %Y") for m in sorted(counts["month"].unique())]
    show_quarters = (
        "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"
    )
    return (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("label:N", sort=order, title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False,
                    labelOverlap=False)),
            y=alt.Y("incidents:Q", stack=True, title="Incidents"),
            color=alt.Color("group:N", title="NIBRS group",
                scale=alt.Scale(domain=list(GROUP_LABELS.values()), range=GROUP_COLORS),
                legend=alt.Legend(orient="top")),
            order=alt.Order("group:N", sort="ascending"),
            tooltip=[alt.Tooltip("label:N", title="Month"),
                     alt.Tooltip("group:N", title="Group"),
                     alt.Tooltip("incidents:Q", title="Incidents", format=",d")],
        )
        .properties(height=260)
    )

def flag_chart(sev: pd.DataFrame, month: pd.Series) -> alt.Chart:
    """Monthly share of incidents with each flag set, one line per flag."""
    rates = sev.groupby(month)[FLAG_NAMES].mean()
    rates.columns = [FLAGS[f][0] for f in FLAG_NAMES]
    rates.index.name = "month"
    data = rates.reset_index().melt(id_vars="month", var_name="flag", value_name="pct")
    data["label"] = pd.to_datetime(data["month"]).dt.strftime("%b %Y")
    order = [pd.Period(m).strftime("%b %Y") for m in sorted(data["month"].unique())]
    show_quarters = (
        "indexof(['Jan','Apr','Jul','Oct'], slice(datum.label, 0, 3)) >= 0 ? datum.label : ''"
    )
    return (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X("label:N", sort=order, title=None,
                axis=alt.Axis(labelExpr=show_quarters, labelAngle=-45, grid=False,
                    labelOverlap=False)),
            y=alt.Y("pct:Q", title="% of incidents", axis=alt.Axis(format="%")),
            color=alt.Color("flag:N", title=None, legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("label:N", title="Month"),
                     alt.Tooltip("flag:N", title="Flag"),
                     alt.Tooltip("pct:Q", title="% of incidents", format=".2%")],
        )
        .properties(height=400)
    )

def render(view: pd.DataFrame) -> None:
    st.subheader("Crime Severity: Data Available Since Jan 2018")
    sev = add_severity(view)
    flags = FLAG_NAMES
    month = sev["date"].dt.strftime("%Y-%m")
    divisions = DIVISION_ORDER

    c1, c2 = st.columns(2)
    c1.metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}")
    c2.metric("Flags in use", ", ".join(FLAGS[f][0] for f in flags) if flags else "none")

    #t1, t2, t3 = st.columns(3)
    #hex_radius = t1.slider("Hexagon radius (m)", 100, 1500, 400, step=50)
    #min_count = t2.slider("Min incidents per hexagon", 1, 50, 5)

    """
    def bins_for(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        b = hex_bins(df, hex_radius)
        return b[b["count"] >= min_count]
    """

    # one radar grid for every frame
    xe, ye = radar_edges(sev)
    bx, by = blur_matrix(len(xe) - 1), blur_matrix(len(ye) - 1)
    bounds = radar_bounds(xe, ye)

    months = sorted(month.unique())
    #frames = {m: bins_for(sev[month == m]) for m in months}
    grids = {m: radar_density(sev[month == m], xe, ye, bx, by) for m in months}
    r_stops = radar_stops(list(grids.values()))
    # one height scale and one color scale for every month
    #max_count = max((f["count"].max() for f in frames.values() if not f.empty), default=1)
    #nonempty = [f["avg_severity"] for f in frames.values() if not f.empty]
    #stops = color_stops(pd.concat(nonempty)) if nonempty else None

    p1, p2 = st.columns([1, 3])
    play = p1.button("▶ Play")
    speed = p2.select_slider("Seconds per month", [0.25, 0.5, 1.0, 2.0], value=0.5)
    pick = st.select_slider("Month", options=months, value=months[-1])
    frame = st.empty()

    def show(m: str) -> None:
        with frame.container():
            st.markdown(f"#### {pd.Period(m).strftime('%B %Y')}")
            #if frames[m].empty:
            #    st.info("No hexagons match this month.")
            #else:
            #    st.pydeck_chart(build_deck(frames[m], stops, max_count), height=620)
            #    legend(stops)
            radar_section(grids[m], r_stops, bounds)

    if play:
        for m in months:
            show(m)
            time.sleep(speed)
    else:
        show(pick)

    monthly = sev.groupby(month)["severity"].agg(["size", "mean"])
    monthly.columns = ["Incidents", "Avg severity"]
    left, right = st.columns(2)
    with left:
        st.subheader("Avg severity by month")
        st.altair_chart(monthly_chart(monthly["Avg severity"], "Avg severity (0-10)", ".2f"), use_container_width=True)
    with right:
        st.subheader("Incidents by month")
        st.altair_chart(group_chart(sev, month), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Flag rates by month")
        st.altair_chart(flag_chart(sev, month), use_container_width=True)
    with right:
        st.subheader("Incidents vs severity by division")
        stats = division_stats(sev, divisions)
        graph_col, table_col = st.columns([2, 1])
        with graph_col:
            st.plotly_chart(build_division_radar(stats), width="stretch")
        with table_col:
            summary = stats.rename(columns={"count": "Incidents", "avg": "Avg severity"})
            summary["Incidents"] = summary["Incidents"].map(lambda x: f"{x:,.0f}")
            summary["Avg severity"] = summary["Avg severity"].map(lambda x: f"{x:.2f}")
            summary.index.name = "Division"
            styled = summary.style.set_properties(**{"text-align": "center"}).set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
            st.dataframe(styled, hide_index=False, width="stretch", height=400)