"""Cached computations shared across pages.

Every function here is keyed on a `Filters` snapshot (plus a few scalars), so the
expensive work - per-area change points, severity grids, density cells - runs once per
filter combination no matter which tab asks for it.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy.ndimage import gaussian_filter

from changepoint import COVERAGE_START, MIN_MONTHS, ChangepointResult, detect_changepoints, monthly_mean
from config import (
    CP_MIN_SIZE, CP_PENALTY, DALLAS, M_PER_DEG_LAT, M_PER_DEG_LON,
    TREND_MIN_MONTHS, TREND_THRESHOLD_PCT, TREND_WINDOWS,
)
from data import Filters, area_options, clusters_in, get_view, load, scored
from severity import FLAG_NAMES, FLAGS


# ---------------------------------------------------------------- trends
def trend_pct(monthly: pd.Series, months: int | None) -> float | None:
    """Straight-line slope of a monthly series over the last `months`, as % of that window's mean per month."""
    monthly = monthly.dropna()
    if monthly.empty:
        return None
    idx = pd.PeriodIndex(monthly.index, freq="M")
    if months is not None:
        keep = idx > idx.max() - months
        monthly, idx = monthly[keep], idx[keep]
    if len(monthly) < TREND_MIN_MONTHS or monthly.mean() == 0:
        return None
    slope = np.polyfit(idx.year * 12 + idx.month, monthly.to_numpy(dtype=float), 1)[0]
    return float(slope / monthly.mean() * 100)


def trend_status(pct: float | None) -> str | None:
    if pct is None:
        return None
    if pct <= -TREND_THRESHOLD_PCT:
        return "Improving"
    if pct >= TREND_THRESHOLD_PCT:
        return "Worsening"
    return "Stable"


def trend_table(monthly_avg: pd.Series) -> list[tuple[str, float | None]]:
    return [(label, trend_pct(monthly_avg, months)) for label, months in TREND_WINDOWS]


def changepoints_for(rows: pd.DataFrame, f: Filters, penalty=CP_PENALTY, min_size=CP_MIN_SIZE) -> ChangepointResult | None:
    """STL + PELT on the monthly avg severity of `rows`; None if the window is too short."""
    series = monthly_mean(scored(rows), f.start, f.end)
    if len(series) < MIN_MONTHS:
        return None
    return detect_changepoints(series, penalty=penalty, min_size=min_size)


# ---------------------------------------------------------------- citywide monthly
@st.cache_data(show_spinner=False)
def monthly_stats(f: Filters) -> pd.DataFrame:
    """Per month: incidents, scored incidents, avg severity and flag rates (index = month start)."""
    view = get_view(f)
    sev = scored(view)
    out = pd.DataFrame({
        "incidents": view.groupby("ym").size(),
        "scored": sev.groupby("ym").size(),
        "avg_severity": sev.groupby("ym")["severity"].mean(),
    })
    rates = sev.groupby("ym")[FLAG_NAMES].mean()
    rates.columns = [FLAGS[name][0].replace("_", " ").title() for name in FLAG_NAMES]
    out = out.join(rates)
    out.index = out.index.to_timestamp()
    return out


@st.cache_data(show_spinner=False)
def scope_changepoints(f: Filters, penalty=CP_PENALTY, min_size=CP_MIN_SIZE) -> ChangepointResult | None:
    """Change points for the current scope (focus area, or all of Dallas)."""
    return changepoints_for(get_view(f), f, penalty, min_size)


# ---------------------------------------------------------------- per area
@st.cache_data(show_spinner="Scoring areas...")
def area_summary(f: Filters, area_col: str, penalty=CP_PENALTY, min_size=CP_MIN_SIZE) -> pd.DataFrame:
    """One row per area: volume, avg severity, 12-month severity trend and the latest change point.

    Always compares every area at the level, so the focus area is ignored here.
    """
    f = f.unscoped()
    labels = dict(area_options(f.load_year, area_col))
    view = get_view(f)
    key = view[area_col].astype(str)
    view = view[key.isin(labels)]
    key = key[key.isin(labels)]
    n_months = max(len(pd.period_range(f.start, f.end, freq="M")), 1)

    out = pd.DataFrame({
        "incidents": view.groupby(key).size(),
        "avg_severity": view.groupby(key)["severity"].mean(),
    }).reindex(list(labels))
    out["incidents"] = out["incidents"].fillna(0).astype(int)
    out["per_month"] = out["incidents"] / n_months
    out["label"] = out.index.map(labels)

    sev = scored(view)
    months = pd.period_range(max(pd.Timestamp(f.start), COVERAGE_START), f.end, freq="M")
    matrix = sev.groupby([key.loc[sev.index], sev["ym"]], observed=True)["severity"].mean().unstack()
    matrix = matrix.reindex(index=out.index, columns=months)

    trend, cp_month, cp_dir, cp_delta, n_cps = [], [], [], [], []
    for code, row in matrix.iterrows():
        trend.append(trend_pct(row, 12))
        last = None
        count = 0
        if len(months) >= MIN_MONTHS and row.notna().any():
            series = row.fillna(0.0)
            series.index = months.to_timestamp()
            cps = detect_changepoints(series, penalty=penalty, min_size=min_size).changepoints
            count = len(cps)
            last = cps.iloc[-1] if count else None
        n_cps.append(count)
        cp_month.append(last["month"] if last is not None else pd.NaT)
        cp_dir.append(last["direction"] if last is not None else None)
        cp_delta.append(last["delta"] if last is not None else np.nan)

    out["trend_pct"] = trend
    out["trend_status"] = [trend_status(p) for p in trend]
    out["n_changepoints"] = n_cps
    out["last_cp_month"] = cp_month
    out["last_cp_direction"] = cp_dir
    out["last_cp_delta"] = cp_delta
    out.index.name = "area"
    return out.reset_index()


# ---------------------------------------------------------------- spatial grids
def _project(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = (df["lon"].to_numpy(dtype=float) - DALLAS["longitude"]) * M_PER_DEG_LON
    y = (df["lat"].to_numpy(dtype=float) - DALLAS["latitude"]) * M_PER_DEG_LAT
    return x, y


def _unproject(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return DALLAS["longitude"] + x / M_PER_DEG_LON, DALLAS["latitude"] + y / M_PER_DEG_LAT


SQRT3 = np.sqrt(3.0)


def _hex_bin(x: np.ndarray, y: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Axial (q, r) of the pointy-top hexagon (center-to-vertex `size` m) containing each point."""
    q = (SQRT3 / 3 * x - y / 3) / size
    r = (2 / 3 * y) / size
    # cube rounding: round all three coordinates, then fix the one with the largest rounding error
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_z = ~fix_x & (dz >= dy)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return rx.astype("int32"), rz.astype("int32")


@st.cache_data(show_spinner=False)
def hex_cells(f: Filters, radius_m: int, by_month: bool = False) -> pd.DataFrame:
    """Incidents per hexagon on a fixed grid anchored on downtown (same hexes every month).

    by_month=True adds a "month" column ("YYYY-MM"), one row per (hexagon, month), for playback.
    """
    view = get_view(f)
    x, y = _project(view)
    q, r = _hex_bin(x, y, radius_m)
    cells = pd.DataFrame({"q": q, "r": r, "severity": view["severity"].to_numpy()})
    keys = ["q", "r"]
    if by_month:
        cells["month"] = view["ym"].astype(str).to_numpy()
        keys.append("month")
    out = cells.groupby(keys).agg(count=("severity", "size"), avg_severity=("severity", "mean")).reset_index()
    cx = radius_m * (SQRT3 * out["q"] + SQRT3 / 2 * out["r"])
    cy = radius_m * 1.5 * out["r"]
    out["lon"], out["lat"] = _unproject(cx.to_numpy(), cy.to_numpy())
    return out.drop(columns=["q", "r"])


def count_bins(counts: pd.Series, n: int) -> np.ndarray:
    """Quantile breaks over every frame, so colors mean the same count in every month."""
    return np.unique(np.quantile(counts, np.linspace(0, 1, n + 1)[1:-1]))


# Severity "weather radar": severity points summed into 100 m cells, Gaussian-blurred,
# colored on the NWS reflectivity ramp with quantile breaks.
RADAR_CELL_M = 100
RADAR_SMOOTH_M = 100
RADAR_FLOOR = 0.01  # cells below 1% of the max across all frames stay transparent
RADAR_ALPHA = 150
RADAR_RAMP = np.array([
    [0, 236, 0], [0, 200, 0], [0, 144, 0],
    [255, 255, 0], [231, 192, 0], [255, 144, 0],
    [255, 0, 0], [214, 0, 0], [192, 0, 0], [255, 0, 255],
])


def _blur(h: np.ndarray) -> np.ndarray:
    """Gaussian blur with an unnormalized kernel (peak 1), as the legend's per-km² conversion assumes."""
    sigma = RADAR_SMOOTH_M / RADAR_CELL_M
    return gaussian_filter(h, sigma, mode="constant", truncate=4.0) * (2 * np.pi * sigma ** 2)


def _radar_png(grid: np.ndarray, stops: np.ndarray) -> str:
    rgb = np.stack([np.interp(grid, stops, RADAR_RAMP[:, c]) for c in range(3)], axis=-1)
    alpha = np.where(grid >= stops.min(), RADAR_ALPHA, 0)
    rgba = np.ascontiguousarray(np.dstack([rgb, alpha]).round().astype("uint8")[::-1])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _radar_frames(sev: pd.DataFrame, groups: pd.Series | None, scale: float = 1.0):
    """Blurred severity grids per group (or one grid for everything), sharing one set of color stops."""
    x, y = _project(sev)
    pad = RADAR_CELL_M + 1e-6  # always at least two edges, even for a single point
    xe = np.arange(x.min(), x.max() + pad, RADAR_CELL_M)
    ye = np.arange(y.min(), y.max() + pad, RADAR_CELL_M)
    weights = sev["severity"].to_numpy(dtype=float)

    def grid(mask):
        h, _, _ = np.histogram2d(y[mask], x[mask], bins=[ye, xe], weights=weights[mask])
        return _blur(h.astype("float32")) * scale

    if groups is None:
        grids = {"all": grid(np.ones(len(sev), dtype=bool))}
    else:
        keys = groups.to_numpy()
        grids = {g: grid(keys == g) for g in sorted(groups.unique())}
    floor = max(g.max() for g in grids.values()) * RADAR_FLOOR
    drawn = np.concatenate([g[g >= floor] for g in grids.values()])
    stops = np.quantile(drawn, np.linspace(0, 1, len(RADAR_RAMP)))
    lon0, lat0 = _unproject(xe.min(), ye.min())
    lon1, lat1 = _unproject(xe.max(), ye.max())
    bounds = [float(lon0), float(lat0), float(lon1), float(lat1)]
    return {g: _radar_png(v, stops) for g, v in grids.items()}, stops, bounds


@st.cache_data(show_spinner="Building severity surface...")
def severity_surface(f: Filters):
    """One radar image for the whole window, in severity points per month (so windows compare)."""
    sev = scored(get_view(f))
    if sev.empty:
        return None
    n_months = max(sev["ym"].nunique(), 1)
    images, stops, bounds = _radar_frames(sev, None, scale=1 / n_months)
    return images["all"], stops, bounds


@st.cache_data(show_spinner="Building monthly severity radar...")
def severity_frames(f: Filters):
    """{"YYYY-MM": image}, stops, bounds - one radar frame per month (shared color breaks) for playback."""
    sev = scored(get_view(f))
    if sev.empty:
        return None
    return _radar_frames(sev, sev["ym"].astype(str))


# ---------------------------------------------------------------- hotspots
@st.cache_data(show_spinner=False)
def hotspot_timeline(f: Filters) -> pd.DataFrame:
    """Per quarter: number of DBSCAN hotspots and the share of all incidents that fell inside one.

    Hotspots are precomputed citywide on all incidents, so only the date window applies.
    """
    f = f.unscoped()
    clusters = clusters_in(f)
    if clusters.empty:
        return pd.DataFrame(columns=["quarter", "hotspots", "in_hotspots", "total", "share"])
    df = load(f.load_year)
    totals = df.groupby(df["date"].dt.to_period("Q")).size()
    out = clusters.groupby("period").agg(hotspots=("label2", "nunique"), in_hotspots=("n", "sum"))
    out["total"] = totals.reindex(out.index)
    out["share"] = out["in_hotspots"] / out["total"]
    out = out.dropna(subset=["total"])
    out["quarter"] = out.index.astype(str)
    out["quarter_start"] = out.index.start_time
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- categories
def category_breakdown(view: pd.DataFrame, top: int | None = 12) -> pd.DataFrame:
    """Incidents, avg severity and total severity points per NIBRS category (most points first)."""
    rows = view[~view["nibrs_category"].isin(["Unknown"])]
    out = rows.groupby("nibrs_category", observed=True).agg(
        incidents=("severity", "size"), avg_severity=("severity", "mean"), points=("severity", "sum"),
    )
    out = out[out["incidents"] > 0].sort_values(["points", "incidents"], ascending=False)
    out["share_points"] = out["points"] / out["points"].sum() if out["points"].sum() else 0.0
    out.index = out.index.astype(str)
    out.index.name = "category"
    out = out.reset_index()
    return out.head(top) if top else out


def hotspots_touching(clusters: pd.DataFrame, area_col: str, area: str) -> pd.Series:
    """Boolean per hotspot row: does its outline intersect the focus area?"""
    import boundaries
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    rings = boundaries.area_polygons(area_col).get(str(area), [])
    if not rings or clusters.empty:
        return pd.Series(False, index=clusters.index)
    shape = unary_union([Polygon(r) for r in rings])
    return clusters["polygon"].map(lambda poly: len(poly) >= 3 and shape.intersects(Polygon(poly)))
