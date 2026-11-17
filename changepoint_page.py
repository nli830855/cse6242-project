"""Change point page (Nacho's trend-detection teammate - changepoints).

Called from app.py with the full incidents dataframe:
    changepoint_page.render(df)

STL (statsmodels) splits a neighborhood's monthly severity trend into
trend/seasonal/residual so a normal summer bump isn't mistaken for a
real shift; PELT (ruptures) then finds where the seasonally-adjusted
level actually moves. See changepoint.py for the math.
"""
import plotly.graph_objects as go
import streamlit as st

from changepoint import MIN_MONTHS, ChangepointResult, detect_changepoints, monthly_severity
from severity import add_severity

AREA_LEVELS = {
    "Division": "division",
    "Sector": "sector",
    "Beat": "beat",
    "Zip code": "zip_code",
    "Council district": "council_district",
}
AREA_EXCLUDE = {"Unknown"}
INCREASE_COLOR = "#d6202e"  # worse = red
DECREASE_COLOR = "#1a9850"  # better = green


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

    level_label = st.selectbox("Area level", list(AREA_LEVELS))
    area_col = AREA_LEVELS[level_label]
    areas = sorted(a for a in df[area_col].astype(str).unique() if a not in AREA_EXCLUDE)
    if not areas:
        st.warning(f"No {level_label.lower()} values available in this data.")
        return
    area = st.selectbox(level_label, areas)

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
