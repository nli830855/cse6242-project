"""Plotly chart builders shared across pages (one look, one set of colors)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from changepoint import ChangepointResult
from config import DECREASE, INCREASE, NEUTRAL, SEVERITY_COLOR, VOLUME_COLOR

BASE_LAYOUT = dict(
    margin=dict(t=30, b=10, l=10, r=10),
    legend=dict(orientation="h", y=1.08, x=0, yanchor="bottom"),
    hovermode="x unified",
)


def _mark_changepoints(fig: go.Figure, changepoints: pd.DataFrame | None) -> None:
    if changepoints is None:
        return
    for _, cp in changepoints.iterrows():
        color = INCREASE if cp["direction"] == "increase" else DECREASE
        fig.add_vline(x=cp["month"], line=dict(color=color, width=1.5, dash="dash"))
        fig.add_annotation(
            x=cp["month"], y=1, yref="paper", showarrow=False, yanchor="bottom",
            text=f"{'▲' if cp['direction'] == 'increase' else '▼'} {cp['month']:%b %y}",
            font=dict(color=color, size=10),
        )


def monthly_chart(monthly: pd.DataFrame, changepoints: pd.DataFrame | None = None, height: int = 340) -> go.Figure:
    """Incidents per month (bars) and avg severity (line, right axis), with change point markers."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly.index, y=monthly["incidents"], name="Incidents", marker_color=VOLUME_COLOR, opacity=0.35,
        hovertemplate="%{y:,} incidents<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=monthly.index, y=monthly["avg_severity"], name="Avg severity", yaxis="y2",
        mode="lines+markers", line=dict(color=SEVERITY_COLOR, width=2), marker=dict(size=4),
        hovertemplate="severity %{y:.2f}<extra></extra>",
    ))
    _mark_changepoints(fig, changepoints)
    fig.update_layout(
        **BASE_LAYOUT, height=height,
        yaxis=dict(title="Incidents", title_font_color=VOLUME_COLOR, showgrid=False),
        yaxis2=dict(title="Avg severity (0-10)", title_font_color=SEVERITY_COLOR, overlaying="y", side="right"),
        xaxis=dict(hoverformat="%b %Y"),
    )
    return fig


def changepoint_chart(result: ChangepointResult, height: int = 420) -> go.Figure:
    """Observed vs seasonally adjusted monthly severity, with detected change points."""
    s = result.series
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s.index, y=s["observed"], name="Monthly avg severity", mode="lines",
        line=dict(color=NEUTRAL, width=1), hovertemplate="observed %{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=s.index, y=s["trend"] + s["resid"], name="Seasonally adjusted", mode="lines",
        line=dict(color="#1f77b4", width=2.5), hovertemplate="adjusted %{y:.2f}<extra></extra>",
    ))
    # Segment means as steps, so the size of each shift is visible
    bounds = [s.index[0], *result.changepoints["month"], s.index[-1] + pd.offsets.MonthBegin(1)]
    adjusted = s["trend"] + s["resid"]
    for a, b in zip(bounds[:-1], bounds[1:]):
        level = adjusted[(adjusted.index >= a) & (adjusted.index < b)].mean()
        fig.add_trace(go.Scatter(
            x=[a, b], y=[level, level], mode="lines", line=dict(color="#111827", width=1.5, dash="dot"),
            showlegend=False, hoverinfo="skip",
        ))
    _mark_changepoints(fig, result.changepoints)
    fig.update_layout(**BASE_LAYOUT, height=height, yaxis_title="Avg severity (0-10)", xaxis=dict(hoverformat="%b %Y"))
    return fig


def category_chart(breakdown: pd.DataFrame, height: int = 340) -> go.Figure:
    """Share of all severity points by NIBRS category; bar color = that category's avg severity."""
    data = breakdown.iloc[::-1]
    fig = go.Figure(go.Bar(
        y=data["category"].str.title().str.slice(0, 34), x=data["share_points"], orientation="h",
        marker=dict(color=data["avg_severity"], colorscale="YlOrRd", cmin=0, cmax=10,
                    colorbar=dict(title="Avg<br>sev.", thickness=10)),
        customdata=data[["incidents", "avg_severity"]],
        hovertemplate="%{y}<br>%{x:.1%} of severity points<br>%{customdata[0]:,} incidents, "
                      "avg %{customdata[1]:.2f}<extra></extra>",
    ))
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=height, xaxis=dict(tickformat=".0%"),
                      hovermode="closest")
    return fig


def category_count_chart(breakdown: pd.DataFrame, height: int = 340) -> go.Figure:
    """Incidents by NIBRS category (count), colored by avg severity."""
    data = breakdown.sort_values("incidents")
    fig = go.Figure(go.Bar(
        y=data["category"].str.title().str.slice(0, 34), x=data["incidents"], orientation="h",
        marker=dict(color=data["avg_severity"], colorscale="YlOrRd", cmin=0, cmax=10,
                    colorbar=dict(title="Avg<br>sev.", thickness=10)),
        customdata=data[["avg_severity"]],
        hovertemplate="%{y}<br>%{x:,} incidents, avg severity %{customdata[0]:.2f}<extra></extra>",
    ))
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=height, hovermode="closest")
    return fig


CP_COLORS = {"increase": INCREASE, "decrease": DECREASE, None: NEUTRAL}


def area_scatter(summary: pd.DataFrame, level_label: str, selected: str | None = None, height: int = 340) -> go.Figure:
    """Each area: volume (x) vs avg severity (y), colored by its most recent change point; focus area ringed."""
    data = summary.dropna(subset=["avg_severity"])
    fig = go.Figure()
    for direction, name in [("increase", "Latest shift: up"), ("decrease", "Latest shift: down"), (None, "No shift")]:
        part = data[data["last_cp_direction"].isna()] if direction is None else data[data["last_cp_direction"] == direction]
        if part.empty:
            continue
        since = part["last_cp_month"].dt.strftime("%b %Y").fillna("-")
        fig.add_trace(go.Scatter(
            x=part["per_month"], y=part["avg_severity"], mode="markers", name=name,
            marker=dict(color=CP_COLORS[direction], size=9, opacity=0.8, line=dict(color="white", width=0.5)),
            text=part["label"], customdata=pd.DataFrame({"since": since, "trend": part["trend_pct"].fillna(0)}),
            hovertemplate="<b>%{text}</b><br>%{x:,.0f} incidents / month<br>avg severity %{y:.2f}"
                          "<br>12-mo trend %{customdata[1]:+.1f}%/mo<br>last shift %{customdata[0]}<extra></extra>",
        ))
    focus = data[data["area"] == selected] if selected else data.iloc[0:0]
    if len(focus):
        fig.add_trace(go.Scatter(
            x=focus["per_month"], y=focus["avg_severity"], mode="markers+text", name="Focus area",
            text=focus["label"], textposition="top center", hoverinfo="skip",
            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#111827", width=2.5)),
        ))
    fig.update_layout(
        **{**BASE_LAYOUT, "hovermode": "closest"}, height=height,
        xaxis=dict(title=f"Incidents per month ({level_label.lower()})", type="log" if len(data) > 20 else "linear"),
        yaxis=dict(title="Avg severity (0-10)"),
    )
    return fig


def hotspot_chart(timeline: pd.DataFrame, height: int = 340) -> go.Figure:
    """Number of hotspots per quarter (bars) and share of incidents inside them (line)."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=timeline["quarter_start"], y=timeline["hotspots"], name="Hotspots", marker_color="#7c3aed", opacity=0.45,
        customdata=timeline["quarter"], hovertemplate="%{customdata}: %{y} hotspots<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=timeline["quarter_start"], y=timeline["share"], name="% of incidents in a hotspot", yaxis="y2",
        mode="lines+markers", line=dict(color="#111827", width=2),
        hovertemplate="%{y:.1%} of incidents<extra></extra>",
    ))
    fig.update_layout(
        **BASE_LAYOUT, height=height,
        yaxis=dict(title="Hotspots", showgrid=False),
        yaxis2=dict(title="Share of incidents", overlaying="y", side="right", tickformat=".0%", rangemode="tozero"),
    )
    return fig


def flag_chart(monthly: pd.DataFrame, flag_cols: list[str], height: int = 360) -> go.Figure:
    fig = go.Figure()
    for col in flag_cols:
        fig.add_trace(go.Scatter(x=monthly.index, y=monthly[col], name=col, mode="lines",
                                 hovertemplate=f"{col} %{{y:.1%}}<extra></extra>"))
    fig.update_layout(**BASE_LAYOUT, height=height, yaxis=dict(title="% of scored incidents", tickformat=".0%"),
                      xaxis=dict(hoverformat="%b %Y"))
    return fig
