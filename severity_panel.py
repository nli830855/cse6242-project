"""Severity details (Grant), shown under the map when the Severity base layer is on.

The radar itself is the map's Severity layer (whole window, or month by month with
"Play over time"); this panel holds the supporting charts.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import charts
import ui
from config import DIVISION_ORDER
from data import Context, get_view, pretty, scored


def division_stats(sev: pd.DataFrame) -> pd.DataFrame:
    stats = sev.groupby("division", observed=True)["severity"].agg(count="size", avg="mean")
    stats.index = stats.index.astype(str)
    stats = stats.reindex(DIVISION_ORDER)
    stats["count"] = stats["count"].fillna(0)
    return stats


def division_radar(stats: pd.DataFrame) -> go.Figure:
    """Incidents and avg severity per division, each scaled to its max, in rough geographic order."""
    theta = DIVISION_ORDER + DIVISION_ORDER[:1]
    fig = go.Figure()
    for col, name, fmt in [("count", "Incidents", ",.0f"), ("avg", "Avg severity", ".2f")]:
        raw = stats[col].fillna(0)
        scaled = raw / raw.max() if raw.max() > 0 else raw
        fig.add_trace(go.Scatterpolar(
            r=scaled.tolist() + [scaled.iloc[0]], theta=theta, name=name, fill="toself",
            customdata=raw.tolist() + [raw.iloc[0]],
            hovertemplate=f"%{{theta}}<br>{name}: %{{customdata:{fmt}}}<extra></extra>",
        ))
    fig.update_layout(
        polar={"angularaxis": {"rotation": 90, "direction": "clockwise"},
               "radialaxis": {"range": [0, 1], "showticklabels": False}},
        height=360, margin={"t": 30, "b": 30, "l": 60, "r": 60}, legend={"orientation": "h", "y": -0.1},
    )
    return fig


def render(ctx: Context) -> None:
    f = ctx.f
    view = get_view(f)
    sev = scored(view)
    st.subheader(f"Severity · {ctx.scope}")
    if sev.empty:
        st.info("No severity scores match the current filters (scores exist from 2018 onward).")
        return
    monthly = an.monthly_stats(f)
    c = st.columns(3)
    c[0].metric("Scored incidents", f"{len(sev):,}")
    c[1].metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}")
    c[2].metric("Group A share", f"{(sev['group_weight'] == 10).mean():.0%}",
                help="NIBRS Group A = the most serious offenses (arson, homicide, assault, ...).")
    ui.trend_boxes(an.trend_table(monthly["avg_severity"]))

    left, right = st.columns(2)
    with left:
        st.markdown("**What drives severity**")
        ui.plot(charts.category_chart(an.category_breakdown(view, top=12), height=380))
        st.caption("Share of all severity points (count × severity) by NIBRS category.")
    with right:
        st.markdown("**Flag rates by month**")
        flag_cols = [c for c in ["Weapon", "Drug Related", "Gang Related", "Hate Crime"] if c in monthly]
        ui.plot(charts.flag_chart(monthly, flag_cols, height=380))

    st.markdown("**Incidents vs severity by division** (all divisions, for comparison)")
    stats = division_stats(scored(get_view(f.unscoped())))
    g, t = st.columns([2, 1])
    with g:
        ui.plot(division_radar(stats))
    with t:
        table = stats.rename(columns={"count": "Incidents", "avg": "Avg severity"})
        table.index = table.index.map(pretty)
        st.dataframe(table.style.format({"Incidents": "{:,.0f}", "Avg severity": "{:.2f}"}), width="stretch")
