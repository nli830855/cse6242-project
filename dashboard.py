"""The dashboard: one map with every analysis as a layer, and a details panel for the active overlay.

Base layer (one at a time, or click the selected one again for none):
  Incident density   - 3D hexbin of incident counts (default)
  Individual incidents
Metric overlay (one at a time):
  Severity           - NWS-style severity radar (Grant); "Play over time" steps through monthly frames
  Change points      - area borders colored by each area's latest sustained severity shift (STL + PELT);
                       its β / minimum-segment controls appear right above the map
  Hotspots           - quarterly DBSCAN cluster outlines; "Play over time" animates the map month by month
  Proximity          - search radius around an address (default: center of the focus area) (Daniel)
Area outlines are a separate toggle. The settings row for the chosen overlay sits right above the map.
Below the map: an always-on trend/compare section, the active overlay's panel, and a dedicated
"Hotspots over time" section with its own quarter-by-quarter player.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import analytics as an
import changepoint_panel
import charts
import hotspots_panel
import maps
import proximity_panel
import severity_panel
import ui
from config import DECREASE, DOWNTOWN, INCREASE, NEUTRAL
from data import MIN_SIZE_KEY, PENALTY_KEY, Context, clusters_in, get_view, scored

BASES = ["Incident density", "Individual incidents"]
OVERLAYS = ["Severity", "Change points", "Hotspots", "Proximity"]
CP_COLOR_BY = ["Latest change point", "Severity trend (12 mo)"]
PERSISTENCE = "All quarters (persistence)"
# Bigger, full-width base layer buttons so both labels are readable at a glance
CONTROL_CSS = """<style>
.st-key-base_picker button { min-height: 2.6rem; padding: 0 1.1rem; }
.st-key-base_picker button p { font-size: 1.05rem; font-weight: 600; white-space: nowrap; }
.st-key-overlay_picker button p { font-size: 0.98rem; }
</style>"""


# ---------------------------------------------------------------- change point overlay styling
def _cp_colors(summary: pd.DataFrame, color_by: str) -> list[list[int]]:
    if color_by == "Severity trend (12 mo)":
        return maps.diverging_colors(summary["trend_pct"], cap=3)
    rgb = {"increase": maps.hex_rgb(INCREASE), "decrease": maps.hex_rgb(DECREASE)}
    return [rgb.get(d, maps.hex_rgb(NEUTRAL)) + ([200] if d else [60]) for d in summary["last_cp_direction"]]


def _cp_tips(summary: pd.DataFrame) -> list[str]:
    tips = []
    for r in summary.itertuples():
        trend = f"{r.trend_pct:+.1f}%/mo ({r.trend_status})" if pd.notna(r.trend_pct) else "n/a"
        shift = (f"{'▲ up' if r.last_cp_direction == 'increase' else '▼ down'} {r.last_cp_delta:+.2f} "
                 f"since {r.last_cp_month:%b %Y}") if r.last_cp_direction else "none detected"
        sev = f"{r.avg_severity:.2f}" if pd.notna(r.avg_severity) else "n/a"
        tips.append(f"<b>{r.label}</b><br/>{r.incidents:,} incidents ({r.per_month:,.0f}/mo)<br/>"
                    f"avg severity {sev}<br/>12-mo trend {trend}<br/>latest shift {shift}")
    return tips


# ---------------------------------------------------------------- KPIs
def _kpis(ctx: Context, view: pd.DataFrame, monthly: pd.DataFrame, scope_cp) -> None:
    f = ctx.f
    n_days = max((f.end - f.start).days + 1, 1)
    sev = scored(view)
    city_avg = scored(get_view(f.unscoped()))["severity"].mean()
    c = st.columns(4)
    c[0].metric("Incidents", f"{len(view):,}", f"{len(view) / n_days:,.1f} per day", delta_color="off")
    if ctx.area and len(sev):
        c[1].metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}",
                    f"{sev['severity'].mean() - city_avg:+.2f} vs city", delta_color="inverse")
    else:
        c[1].metric("Avg severity (0-10)", f"{sev['severity'].mean():.2f}" if len(sev) else "n/a",
                    f"{len(sev):,} scored", delta_color="off")
    ui.trend_metric(c[2], "Severity trend, 12 mo", an.trend_pct(monthly["avg_severity"], 12))
    if scope_cp is not None and len(scope_cp.changepoints):
        cp = scope_cp.changepoints.iloc[-1]
        c[3].metric("Latest severity shift", f"{cp['month']:%b %Y}", f"{cp['delta']:+.2f} severity",
                    delta_color="inverse")
    else:
        c[3].metric("Latest severity shift", "None" if scope_cp is not None else "n/a",
                    "window < 24 months" if scope_cp is None else "no sustained change", delta_color="off")


# ---------------------------------------------------------------- overlay settings rows (right above the map)
def _changepoint_controls() -> str:
    c1, c2, c3 = st.columns([2, 2, 2], vertical_alignment="bottom")
    c1.slider("Detection sensitivity (penalty β)", 1, 50, key=PENALTY_KEY,
              help="β in PELT's cost. Lower = more change points flagged; higher = only large, clear shifts.")
    c2.slider("Minimum months between changes", 3, 24, key=MIN_SIZE_KEY,
              help="Minimum segment length. Shifts shorter than this are treated as noise.")
    return c3.radio("Color areas by", CP_COLOR_BY, key="cp_color_by", horizontal=True)


def _severity_controls() -> bool:
    return st.toggle("Play over time", key="animate",
                     help="Step the severity radar month by month (color breaks shared across months).")


def _hotspot_controls(quarters: list[str]) -> tuple[bool, str]:
    c1, c2 = st.columns([1.3, 3], vertical_alignment="bottom")
    animate = c1.toggle("Play over time", key="animate",
                        help="Animate the map month by month; hotspots follow each month's quarter.")
    hot_q = c2.selectbox("Hotspot quarter", [PERSISTENCE, *quarters], index=1 if quarters else 0, key="hot_q",
                         disabled=animate, help="While playing, hotspots follow the month's quarter.")
    return animate, hot_q


def _proximity_search(ctx: Context):
    search = ui.address_controls(compact=True)
    if search is None:  # no (or unresolved) address: search around the focus area so data shows up
        center = maps.area_center(ctx.area_col, ctx.area)
        lat, lon, label = (center[0], center[1], f"the center of {ctx.area_label}") if center else DOWNTOWN
        search = (lat, lon, st.session_state["radius_mi"], label)
        typed = st.session_state["address"].strip()
        st.caption(("Couldn't place that address, so" if typed else "No address entered:")
                   + f" searching around {label}. Type an address to move the circle.")
    return search


# ---------------------------------------------------------------- page
def render(ctx: Context) -> None:
    f = ctx.f
    view = get_view(f)
    st.caption(ctx.describe())
    if view.empty:
        st.warning("No incidents match the current filters. Try **Default settings** in the sidebar.")
        return

    monthly = an.monthly_stats(f)
    scope_cp = an.scope_changepoints(f, ctx.penalty, ctx.min_size)
    summary = an.area_summary(f, ctx.area_col, ctx.penalty, ctx.min_size)
    _kpis(ctx, view, monthly, scope_cp)

    # ------------------------------------------------------------ layer pickers
    st.markdown(CONTROL_CSS, unsafe_allow_html=True)
    c_base, c_over, c_outline, c_set = st.columns([3.4, 4.6, 1.4, 1.2], vertical_alignment="bottom")
    with c_base.container(key="base_picker"):
        base = st.segmented_control("Base layer", BASES, default=BASES[0], key="base", width="stretch",
                                    help="Click the selected option again to hide the base layer.")
    with c_over.container(key="overlay_picker"):
        overlay = st.pills("Metric overlay", OVERLAYS, selection_mode="single", default="Change points",
                           key="overlay", help="One metric at a time. Click it again to clear.")
    outlines = c_outline.toggle("Area outlines", key="outlines", help=f"Borders of every {ctx.level_label.lower()}.")
    with c_set.popover("Base", icon=":material/tune:", width="stretch"):
        st.markdown("**Incident density (hexbin)**")
        hex_m = st.slider("Hexagon radius (m)", 200, 1500, 400, step=50, key="hex_m",
                          help="Smaller hexagons = more detail but a heavier map (200 m ≈ 8k hexagons).")
        extruded = st.toggle("3D", value=True, key="extruded")
        st.markdown("**Individual incidents**")
        point_color = st.selectbox("Color by", ["nibrs_category", "crime_against", "division", "offense_status"],
                                   format_func=lambda c: c.replace("_", " ").title(), key="point_color")
        max_points = st.select_slider("Max points", [5_000, 10_000, 25_000, 50_000], value=25_000, key="max_points")

    # ------------------------------------------------------------ the chosen overlay's settings, right above the map
    animate, hot_q, search, results, cp_color_by = False, PERSISTENCE, None, None, CP_COLOR_BY[0]
    hot = clusters_in(f)
    if overlay == "Severity":
        animate = _severity_controls()
    elif overlay == "Change points":
        cp_color_by = _changepoint_controls()
    elif overlay == "Hotspots":
        animate, hot_q = _hotspot_controls(sorted(hot["quarter"].unique(), reverse=True))
    elif overlay == "Proximity":
        search = _proximity_search(ctx)
        results = proximity_panel.search_results(ctx, search)

    # ------------------------------------------------------------ map
    lat, lon, zoom = maps.area_view(ctx.area_col, ctx.area)
    if search:
        lat, lon = search[0], search[1]
        zoom = maps.zoom_for_radius(search[2]) - 0.5
    under = maps.boundary_layers(ctx.area_col, None, outlines=outlines)
    cp_layer = (maps.changepoint_layer(summary, ctx.area_col, _cp_colors(summary, cp_color_by), _cp_tips(summary))
                if overlay == "Change points" else None)
    focus = maps.boundary_layers(ctx.area_col, ctx.area, outlines=False)
    surface = an.severity_surface(f) if overlay == "Severity" and not animate else None
    radar = an.severity_frames(f) if overlay == "Severity" and animate else None

    frames = density_bins = max_count = None
    if base == "Incident density" and animate:
        frames = an.hex_cells(f, hex_m, by_month=True)
        density_bins = an.count_bins(frames["count"], 6)
        max_count = frames["count"].max()

    def draw(month: str | None) -> None:
        layers, legend = [], ""
        if base == "Incident density":
            cells = frames[frames["month"] == month] if month else an.hex_cells(f, hex_m)
            layers.append(maps.hex_layer(cells, hex_m, extruded, bins=density_bins, max_count=max_count))
            scale = "same scale every month" if month else "ranked"
            legend = (f"Color{' and height' if extruded else ''} = incidents per hexagon ({hex_m} m radius, "
                      f"{scale}), low (yellow) to high (red). Hover a hexagon for its count and avg severity.")
        elif base == "Individual incidents":
            pts = view[view["ym"] == pd.Period(month, "M")] if month else view
            pts = pts if len(pts) <= max_points else pts.sample(max_points, random_state=0)
            if len(pts):
                layer, color_map = maps.points_layer(pts, point_color)
                layers.append(layer)
                legend = (f"Random sample of {len(pts):,} incidents. " if len(pts) == max_points else "") + \
                    ui.swatches(color_map, other=pts[point_color].nunique() > len(color_map))
        if radar and month in radar[0]:
            layers.append(maps.radar_layer(radar[0][month], radar[2]))
        elif surface:
            layers.append(maps.radar_layer(surface[0], surface[2]))
        layers += under
        if cp_layer is not None:
            layers.append(cp_layer)
        quarter = None
        if overlay == "Hotspots":
            if month:
                quarter = str(pd.Period(month, "M").asfreq("Q"))
                layers += maps.hotspot_layers(hot[hot["quarter"] == quarter])
            else:
                layers += maps.hotspot_layers(hot if hot_q == PERSISTENCE else hot[hot["quarter"] == hot_q],
                                              persistence=hot_q == PERSISTENCE)
                quarter = None if hot_q == PERSISTENCE else hot_q
        if search:
            layers.append(proximity_panel.results_layer(results))
            layers += maps.radius_layers(search[0], search[1], search[2])
        layers += focus
        pitch = 45 if base == "Incident density" and extruded else 0
        maps.show(layers, lat, lon, zoom=zoom, pitch=pitch, height=620)
        _legend(ctx, overlay, legend, radar if month else surface, cp_color_by, quarter, per_month=not month)

    if animate:
        months = [str(p) for p in monthly.index.to_period("M")]
        ui.playback("map", months, draw, label="Month", format_func=lambda m: pd.Period(m).strftime("%b %Y"))
    else:
        draw(None)

    # ------------------------------------------------------------ always-on trend + comparison
    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader(f"Volume and severity by month · {ctx.scope}")
        ui.plot(charts.monthly_chart(monthly, scope_cp.changepoints if scope_cp else None))
        st.caption(f"Dashed lines = sustained severity shifts (β={ctx.penalty}, min {ctx.min_size} months; "
                   "adjustable with the Change points overlay).")
    with right:
        st.subheader(f"{ctx.level_label}s: volume vs severity")
        ui.plot(charts.area_scatter(summary, ctx.level_label, ctx.area))
        st.caption("Color = direction of each area's latest sustained shift"
                   + (f"; ringed = {ctx.area_label}." if ctx.area else ". Pick a focus area at the top to ring it."))

    # ------------------------------------------------------------ the active overlay's details
    panel = {
        "Severity": lambda: severity_panel.render(ctx),
        "Change points": lambda: changepoint_panel.render(ctx, summary),
        "Proximity": lambda: proximity_panel.render(ctx, search, results),
    }.get(overlay)
    if panel:
        with st.container(border=True):
            panel()
    elif overlay is None:
        st.caption("Choose a metric overlay above the map to see its details here.")

    # ------------------------------------------------------------ hotspots: always its own time-series section
    st.divider()
    hotspots_panel.render(ctx, hot)


def _legend(ctx, overlay, legend, surface, cp_color_by, quarter, per_month: bool = True) -> None:
    if legend:
        st.markdown(f"<small>{legend}</small>", unsafe_allow_html=True)
    notes = []
    if overlay == "Severity" and surface:
        ui.radar_legend(surface[1], per_month=per_month)
    elif overlay == "Change points":
        if cp_color_by == "Latest change point":
            notes.append(f"<b>Change points</b>: border <span style='color:{INCREASE}'>■ red</span> = latest "
                         f"sustained severity shift was up, <span style='color:{DECREASE}'>■ green</span> = down, "
                         f"gray = none (β={ctx.penalty}, min {ctx.min_size} mo)")
        else:
            notes.append(f"<b>Change points</b>: border = 12-mo severity trend, <span style='color:{DECREASE}'>"
                         f"green</span> improving → <span style='color:{INCREASE}'>red</span> worsening (±3%/mo)")
    elif overlay == "Hotspots":
        notes.append("<span style='color:#7c3aed'>■</span> <b>Hotspots</b>: DBSCAN clusters of all incidents"
                     + (f" ({quarter})" if quarter else " (all quarters stacked)"))
    elif overlay == "Proximity":
        notes.append("<span style='color:#dc1414'>◯</span> <b>Proximity</b>: red circle = search radius; "
                     "dots darker blue = more severe")
    if ctx.area:
        notes.append(f"<b>Bold outline</b> = focus {ctx.level_label.lower()} ({ctx.area_label})")
    if notes:
        st.markdown("<small>" + " · ".join(notes) + "</small>", unsafe_allow_html=True)
