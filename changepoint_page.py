"""Change point page (Nacho's trend-detection teammate - changepoints).

Called from app.py with the full incidents dataframe:
    changepoint_page.render(df)

STL (statsmodels) splits a neighborhood's monthly severity trend into
trend/seasonal/residual so a normal summer bump isn't mistaken for a
real shift; PELT (ruptures) then finds where the seasonally-adjusted
level actually moves. See changepoint.py for the math.
"""
import math
import re

import plotly.graph_objects as go
import streamlit as st

import boundaries
from changepoint import MIN_MONTHS, ChangepointResult, detect_changepoints, monthly_severity
from severity import add_severity

DALLAS_LAT = 32.80  # for the locator map's longitude/latitude aspect-ratio correction

AREA_LEVELS = {
    "Division": "division",
    "Sector": "sector",
    "Beat": "beat",
    "Zip code": "zip_code",
    "Council district": "council_district",
}
AREA_EXCLUDE = {"Unknown"}
# Codes with no current GIS boundary (see boundaries.py) AND zero incidents in the
# 2017+ analysis window - checked individually against the underlying rows' own
# lat/lon, confirming each is a mis-typed zip_code/sector/beat attribute on a real
# Dallas incident (correct address, wrong code), not a real area with low volume.
# sector "70"/beat "7": 1 stray record each, likely a typo for 710/710s.
# zip "75014"/"75103"/"75288"/"75379"/"76234": 1-2 records each from 2014-2015,
# pre-dating the analysis window, each geocoded to a real Dallas address that
# doesn't match the ZIP on file.
EXCLUDED_CODES = {
    "sector": {"70"},
    "beat": {"7"},
    "zip_code": {"75014", "75103", "75288", "75379", "76234"},
}
INCREASE_COLOR = "#d6202e"  # worse = red
DECREASE_COLOR = "#1a9850"  # better = green


def area_options(df, area_col: str) -> list[tuple[str, str]]:
    """(raw value, display label) pairs for the area selectbox.

    Sector/beat are bare zone IDs with no meaning on their own, so each is
    labeled with its parent division. Council district has a long tail of
    malformed codes (plain digits, 3-digit codes) mixed in with the real
    "D1".."D14" values - those aren't real districts, so they're dropped
    rather than shown as confusing extra options. All three are sorted
    numerically instead of as strings, so D2 doesn't sort after D10. Zip
    code has a similar small tail of bad geocodes (stray out-of-state ZIPs,
    "0") - dropped by keeping only 5-digit codes in the 75xxx/76xxx range
    that Dallas actually uses.
    """
    raw = df[area_col].astype(str)

    if area_col == "council_district":
        valid = sorted({v for v in raw.unique() if re.fullmatch(r"D\d+", v)}, key=lambda v: int(v[1:]))
        return [(v, f"District {v[1:]}") for v in valid]

    if area_col in ("sector", "beat"):
        division_of = df.groupby(area_col, observed=True)["division"].agg(lambda s: s.value_counts().index[0])
        label = "Sector" if area_col == "sector" else "Beat"
        excluded = EXCLUDED_CODES[area_col]
        codes = sorted(
            (v for v in raw.unique() if v.isdigit() and v not in excluded and division_of.get(v, "Unknown") != "Unknown"),
            key=int,
        )
        return [(v, f"{label} {v} — {division_of[v]}") for v in codes]

    if area_col == "zip_code":
        excluded = EXCLUDED_CODES["zip_code"]
        return [(v, v) for v in sorted(v for v in raw.unique() if re.fullmatch(r"7[56]\d{3}", v) and v not in excluded)]

    return [(v, v) for v in sorted(v for v in raw.unique() if v not in AREA_EXCLUDE)]


def _ring_traces(rings: list[list[list[float]]], color: str, fill: str, width: float) -> list[go.Scatter]:
    traces = []
    for ring in rings:
        lons, lats = zip(*ring)
        traces.append(go.Scatter(
            x=lons, y=lats, mode="lines", line=dict(color=color, width=width),
            fill="toself", fillcolor=fill, hoverinfo="skip", showlegend=False,
        ))
    return traces


def build_location_map(area_col: str, area_code: str) -> go.Figure | None:
    """Small vector locator map: the selected area highlighted against the rest of Dallas.

    Pure outline geometry (see boundaries.py), no map tiles - nothing here needs
    network access at render time. Returns None where there's no boundary source
    (zip codes) or the selection matches no cached polygon.
    """
    highlight = boundaries.rings_for(area_col, area_code)
    if not highlight:
        return None

    fig = go.Figure()
    for trace in _ring_traces(boundaries.background_rings(area_col), "#9aa0a6", "rgba(150,150,150,0.12)", 0.5):
        fig.add_trace(trace)
    for trace in _ring_traces(highlight, "#1f77b4", "rgba(31,119,180,0.6)", 1.5):
        fig.add_trace(trace)

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1 / math.cos(math.radians(DALLAS_LAT)))
    fig.update_layout(
        height=200, margin=dict(t=0, b=0, l=0, r=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_chart(result: ChangepointResult) -> go.Figure:
    s = result.series
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s.index, y=s["observed"], name="Monthly avg severity",
        mode="lines", line=dict(color="#9aa0a6", width=1),
        hovertemplate="%{x|%b %Y}<br>Observed: %{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=s.index, y=s["trend"] + s["resid"], name="Seasonally adjusted",
        mode="lines", line=dict(color="#1f77b4", width=2.5),
        hovertemplate="%{x|%b %Y}<br>Seasonally adjusted: %{y:.2f}<extra></extra>",
    ))

    for _, cp in result.changepoints.iterrows():
        color = INCREASE_COLOR if cp["direction"] == "increase" else DECREASE_COLOR
        fig.add_vline(x=cp["month"], line=dict(color=color, width=2, dash="dash"))
        fig.add_annotation(
            x=cp["month"], y=1, yref="paper", showarrow=False, yanchor="bottom",
            text=f"{cp['month']:%b %Y}", font=dict(color=color, size=11),
        )

    fig.update_layout(
        height=440,
        margin=dict(t=50, b=10, l=10, r=10),
        legend=dict(orientation="h", y=-0.15),
        yaxis_title="Avg severity (0-10)",
        hovermode="x unified",
    )
    return fig


def changepoint_table(result: ChangepointResult) -> None:
    if result.changepoints.empty:
        st.info("No change points detected at the current sensitivity.")
        return
    shown = result.changepoints.copy()
    shown["month"] = shown["month"].dt.strftime("%B %Y")
    shown["direction"] = shown["direction"].str.capitalize()
    for col in ["before_avg", "after_avg", "delta"]:
        shown[col] = shown[col].round(2)
    shown.columns = ["Month", "Direction", "Avg before", "Avg after", "Change"]
    st.dataframe(shown, hide_index=True, use_container_width=True)


def render(df) -> None:
    st.subheader("Crime trend change points")
    st.caption(
        "STL decomposition separates each neighborhood's monthly severity trend from its "
        "seasonal rhythm; PELT then flags months where the underlying level sustainably "
        "shifted, rather than a normal seasonal swing or a one-month blip."
    )

    col_pick, col_map = st.columns([3, 2])
    with col_pick:
        level_label = st.selectbox("Area level", list(AREA_LEVELS))
        area_col = AREA_LEVELS[level_label]
        options = area_options(df, area_col)
        if not options:
            st.warning(f"No {level_label.lower()} values available in this data.")
            return
        area, _ = st.selectbox(level_label, options, format_func=lambda pair: pair[1])
        if area_col == "council_district":
            member = boundaries.COUNCIL_MEMBER.get(area[1:] if area.startswith("D") else area)
            if member:
                st.caption(f"Represented by {member}")
    with col_map:
        loc_fig = build_location_map(area_col, area)
        if loc_fig is not None:
            st.plotly_chart(loc_fig, use_container_width=True, config={"staticPlot": True})
        else:
            st.caption("No boundary map available for this level.")

    t1, t2 = st.columns(2)
    penalty = t1.slider(
        "Detection sensitivity (penalty)", 1, 50, 10,
        help="Lower = more change points flagged; higher = only large, clear shifts.",
    )
    min_size = t2.slider(
        "Minimum months between changes", 3, 24, 6,
        help="Shifts shorter than this are treated as noise, not a real change.",
    )

    sev = add_severity(df)
    monthly = monthly_severity(sev, area_col, area)

    try:
        result = detect_changepoints(monthly, penalty=penalty, min_size=min_size)
    except ValueError:
        st.warning(
            f"{level_label} '{area}' doesn't have {MIN_MONTHS} months of data yet, "
            "so a yearly seasonal pattern can't be estimated reliably."
        )
        return

    st.plotly_chart(build_chart(result), use_container_width=True)
    st.markdown(
        "<small><span style='color:#d6202e'>Red dashed line</span> = sustained increase in "
        f"severity. <span style='color:#1a9850'>Green dashed line</span> = sustained decrease. "
        "Gray = raw monthly average; blue = seasonally adjusted (what the detector actually "
        "sees).</small>",
        unsafe_allow_html=True,
    )

    st.subheader("Detected change points")
    changepoint_table(result)
