"""Change point details, shown under the map when the Change points overlay is on.

STL + PELT on the focus area's monthly severity (see changepoint.py). Area level and focus
area come from the top banner; penalty β and minimum segment length from the controls that
appear right above the map with this overlay.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import boundaries
import charts
import ui
from changepoint import MIN_MONTHS, detect_changepoints, monthly_mean
from config import DECREASE, INCREASE
from data import Context, get_view, scored

PENALTY_SWEEP = list(range(1, 51))


@st.cache_data(show_spinner=False)
def penalty_sweep(f, min_size: int) -> pd.DataFrame:
    """How many change points PELT finds at each β, for the current scope."""
    series = monthly_mean(scored(get_view(f)), f.start, f.end)
    if len(series) < MIN_MONTHS:
        return pd.DataFrame(columns=["penalty", "changepoints"])
    return pd.DataFrame({
        "penalty": PENALTY_SWEEP,
        "changepoints": [len(detect_changepoints(series, p, min_size).changepoints) for p in PENALTY_SWEEP],
    })


def sweep_chart(sweep: pd.DataFrame, current: int) -> go.Figure:
    fig = go.Figure(go.Scatter(x=sweep["penalty"], y=sweep["changepoints"], mode="lines", line_shape="hv",
                               line=dict(color="#1f77b4", width=2),
                               hovertemplate="β=%{x}: %{y} change points<extra></extra>"))
    fig.add_vline(x=current, line=dict(color="#111827", dash="dash"))
    fig.update_layout(height=260, margin=dict(t=10, b=10, l=10, r=10), xaxis_title="Penalty β",
                      yaxis_title="Change points", hovermode="closest")
    return fig


def changepoint_table(result) -> None:
    if result.changepoints.empty:
        st.info("No change points at the current sensitivity. Try a lower β or a shorter minimum segment.")
        return
    shown = result.changepoints.copy()
    shown["month"] = shown["month"].dt.strftime("%B %Y")
    shown["direction"] = shown["direction"].map({"increase": "▲ Increase", "decrease": "▼ Decrease"})
    shown.columns = ["Month", "Direction", "Avg before", "Avg after", "Change"]
    st.dataframe(shown.style.format({c: "{:.2f}" for c in ["Avg before", "Avg after"]} | {"Change": "{:+.2f}"}),
                 hide_index=True, width="stretch")


def areas_table(ctx: Context, summary: pd.DataFrame) -> None:
    table = summary.assign(
        latest=summary["last_cp_direction"].map({"increase": "▲", "decrease": "▼"}).fillna("")
        + " " + summary["last_cp_month"].dt.strftime("%b %Y").fillna("none"),
    )[["area", "label", "incidents", "avg_severity", "trend_pct", "n_changepoints", "latest", "last_cp_delta"]]
    table = table.sort_values("incidents", ascending=False)
    focus = table["area"] == ctx.area
    styled = (
        table.drop(columns="area")
        .rename(columns={"label": ctx.level_label, "incidents": "Incidents", "avg_severity": "Avg severity",
                         "trend_pct": "12-mo trend %/mo", "n_changepoints": "Change points",
                         "latest": "Latest shift", "last_cp_delta": "Latest change"})
        .style.format({"Incidents": "{:,}", "Avg severity": "{:.2f}", "12-mo trend %/mo": "{:+.1f}",
                       "Latest change": "{:+.2f}"}, na_rep="-")
        .apply(lambda row: ["background-color: rgba(31,119,180,.25)" if focus.loc[row.name] else ""] * len(row),
               axis=1)
    )
    st.dataframe(styled, hide_index=True, width="stretch", height=320)


def render(ctx: Context, summary: pd.DataFrame) -> None:
    f = ctx.f
    st.subheader(f"Change points · {ctx.scope}")
    st.caption(f"STL removes the yearly seasonal pattern from monthly avg severity; PELT then flags months where the "
               f"level sustainably shifted. β = {ctx.penalty}, minimum {ctx.min_size} months between changes "
               "(set right above the map).")
    if ctx.area_col == "council_district" and ctx.area:
        member = boundaries.COUNCIL_MEMBER.get(ctx.area[1:])
        if member:
            st.caption(f"{ctx.area_label} is represented by {member}.")

    result = an.scope_changepoints(f, ctx.penalty, ctx.min_size)
    if result is None:
        st.warning(f"Change points need at least {MIN_MONTHS} months (from 2017 on). Widen the date range.")
        return

    chart_col, sweep_col = st.columns([3, 1.3])
    with chart_col:
        ui.plot(charts.changepoint_chart(result, height=360))
        st.markdown(
            f"<small><span style='color:{INCREASE}'>Red dashed</span> = sustained increase, "
            f"<span style='color:{DECREASE}'>green dashed</span> = sustained decrease. Gray = raw monthly average; "
            "blue = seasonally adjusted (what the detector sees); dotted = segment means.</small>",
            unsafe_allow_html=True,
        )
    with sweep_col:
        st.markdown("**Sensitivity sweep**")
        sweep = penalty_sweep(f, ctx.min_size)
        if len(sweep):
            ui.plot(sweep_chart(sweep, ctx.penalty))
            st.caption("Change points found at each β (dashed = current). Flat stretches = robust detections.")
    changepoint_table(result)

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(f"**All {ctx.level_label.lower()}s at these settings**")
        areas_table(ctx, summary)
        st.caption("Highlighted row = focus area. These drive the map's change point overlay.")
    with right:
        st.markdown(f"**{ctx.level_label}s: volume vs severity**")
        ui.plot(charts.area_scatter(summary, ctx.level_label, ctx.area, height=320))
