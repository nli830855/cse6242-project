"""Small UI pieces reused across pages: playback slider, trend boxes, legends, address search."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import requests
import streamlit as st

from analytics import RADAR_ALPHA, RADAR_RAMP, RADAR_SMOOTH_M, trend_status
from config import TREND_STYLES, TREND_THRESHOLD_PCT

# Rough Dallas bounding box for geocoding
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 32.55, 33.06, -97.05, -96.48
RADIUS_STEPS = [x / 4 for x in range(1, 21)]  # 0.25 .. 5 miles


def plot(fig, **kwargs) -> None:
    st.plotly_chart(fig, width="stretch", **kwargs)


# ---------------------------------------------------------------- playback
def playback(key: str, options: Sequence[str], draw: Callable[[str], None], label: str,
             step_seconds: float = 0.7, format_func: Callable = str) -> None:
    """Play/Pause + slider over `options`; `draw(value)` renders the current frame.

    Runs in a fragment on a timer while playing, so only the frame redraws - not the page.
    """
    ss = st.session_state
    playing, selected = f"{key}_playing", f"{key}_sel"
    ss.setdefault(playing, False)
    if ss.get(selected) not in options:
        ss[selected] = options[-1]

    def body():
        if ss[playing]:
            i = options.index(ss[selected])
            if i < len(options) - 1:
                ss[selected] = options[i + 1]
            else:
                ss[playing] = False
                st.rerun()  # full rerun so the timer stops
        c_play, c_slider = st.columns([1, 7], vertical_alignment="bottom")
        if c_play.button("⏸ Pause" if ss[playing] else "▶ Play", key=f"{key}_btn", width="stretch"):
            if not ss[playing] and ss[selected] == options[-1]:
                ss[selected] = options[0]  # replay from the start
            ss[playing] = not ss[playing]
            st.rerun()  # full rerun so run_every picks up the new state
        if len(options) > 1:
            value = c_slider.select_slider(label, options=options, key=selected, format_func=format_func)
        else:
            value = options[0]
        draw(value)

    st.fragment(body, run_every=step_seconds if ss[playing] else None, key=f"{key}_fragment")()


# ---------------------------------------------------------------- severity trend boxes
def trend_box(col, label: str, pct: float | None) -> None:
    box = "border:1px solid rgba(128,128,128,.3);border-radius:8px;padding:10px;text-align:center"
    if pct is None:
        col.markdown(f'<div style="{box}"><div>{label}</div><div style="opacity:.6;padding:16px 0">'
                     "Not enough months</div></div>", unsafe_allow_html=True)
        return
    status = trend_status(pct)
    color, arrow = TREND_STYLES[status]
    col.markdown(
        f'<div style="{box}"><div>{label}</div><div style="font-size:1.6em;color:{color}">{arrow}</div>'
        f'<div style="font-size:1.25em;font-weight:600">{pct:+.1f}% / month</div>'
        f'<div style="color:{color}">{status}</div></div>',
        unsafe_allow_html=True,
    )


def trend_boxes(rows: list[tuple[str, float | None]]) -> None:
    for col, (label, pct) in zip(st.columns(len(rows)), rows):
        trend_box(col, label, pct)
    st.caption(
        "Slope of a straight-line fit to monthly average severity, as a % of that window's average. "
        f"Below -{TREND_THRESHOLD_PCT:.1f}%/month = improving, above +{TREND_THRESHOLD_PCT:.1f}% = worsening."
    )


def trend_metric(col, label: str, pct: float | None) -> None:
    """Compact st.metric version (severity up = bad, so the delta color is inverted)."""
    if pct is None:
        col.metric(label, "n/a")
        return
    col.metric(label, trend_status(pct), f"{pct:+.1f}%/mo", delta_color="inverse")


# ---------------------------------------------------------------- legends
def gradient_legend(colors: list[str], left: str, right: str, note: str = "") -> None:
    st.markdown(
        f'<div style="height:12px;border-radius:3px;background:linear-gradient(to right, {", ".join(colors)})"></div>'
        f'<div style="display:flex;justify-content:space-between;font-size:0.8em"><span>{left}</span>'
        f"<span>{right}</span></div><small>{note}</small>",
        unsafe_allow_html=True,
    )


def radar_legend(stops: np.ndarray, per_month: bool = False) -> None:
    per_km2 = stops * 1e6 / (2 * np.pi * RADAR_SMOOTH_M ** 2)
    colors = ", ".join(f"rgb({r},{g},{b})" for r, g, b in RADAR_RAMP)
    labels = "".join(f"<span>{v:,.0f}</span>" if v >= 10 else f"<span>{v:.1f}</span>" for v in per_km2)
    unit = "Severity points per km² per month" if per_month else "Severity points per km²"
    st.markdown(
        f'<div style="height:12px;border-radius:3px;background:linear-gradient(to right, {colors});'
        f'opacity:{RADAR_ALPHA / 255:.2f}"></div>'
        f'<div style="display:flex;justify-content:space-between;font-size:0.8em">{labels}</div>'
        f"<small>{unit}, blurred over ~{RADAR_SMOOTH_M} m (NWS radar colors). Below {per_km2.min():,.1f} "
        "is not drawn; each gap between labels holds about the same number of drawn cells.</small>",
        unsafe_allow_html=True,
    )


def swatches(color_map: dict, other: bool = False) -> str:
    html = " &nbsp; ".join(f"<span style='color:rgb({r},{g},{b})'>●</span> {name.title()}"
                           for name, (r, g, b) in color_map.items())
    return html + (" &nbsp; <span style='color:rgb(150,150,150)'>●</span> Other" if other else "")


# ---------------------------------------------------------------- address search (shared by Overview + Proximity)
@st.cache_data(show_spinner=False, ttl="1d")
def geocode(address: str) -> tuple[float, float] | None:
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": address, "format": "json", "limit": 1, "bounded": 1,
                "viewbox": f"{LON_MIN},{LAT_MAX},{LON_MAX},{LAT_MIN}"},
        headers={"User-Agent": "DallasCrimeAnalysis/1.0"}, timeout=10,
    )
    response.raise_for_status()
    results = response.json()
    return (float(results[0]["lat"]), float(results[0]["lon"])) if results else None


def address_controls(compact: bool = False) -> tuple[float, float, float, str] | None:
    """Address + radius inputs (shared session keys, so Overview and Proximity stay in sync).

    Returns (lat, lon, radius_mi, address) once an address resolves, else None.
    """
    c1, c2 = st.columns([3, 2] if compact else [2, 1])
    c1.text_input("Dallas address", key="address", placeholder="e.g. 1500 Marilla St, Dallas, TX")
    c2.select_slider("Radius (miles)", RADIUS_STEPS, key="radius_mi")
    address = st.session_state["address"].strip()
    if not address:
        return None
    try:
        location = geocode(address)
    except requests.RequestException:
        st.error("Couldn't reach the geocoding service. Check your connection and try again.")
        return None
    if location is None:
        st.warning("Address not found inside Dallas. Try adding the street type or ZIP code.")
        return None
    return location[0], location[1], st.session_state["radius_mi"], address
