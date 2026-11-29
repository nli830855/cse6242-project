"""PyDeck layer builders shared by every map in the app.

Every pickable layer carries a preformatted `tip` column, so one deck-wide tooltip
(`{tip}`) works no matter which layers are stacked together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

import boundaries
from config import DALLAS, HOTSPOT_RGB, OTHER_COLOR, PALETTE, RADIUS_RGB, RAMP

METERS_PER_MILE = 1609.34
TOOLTIP = {"html": "{tip}", "style": {"fontSize": "12px", "padding": "6px 8px"}}


# ---------------------------------------------------------------- colors
def hex_rgb(color: str) -> list[int]:
    color = color.lstrip("#")
    return [int(color[i:i + 2], 16) for i in (0, 2, 4)]


def rank_colors(values: pd.Series, alpha: int = 200) -> list[list[int]]:
    """Map values onto RAMP by rank, so a few extreme cells don't wash out the rest."""
    idx = (values.rank(pct=True).fillna(0) * (len(RAMP) - 1)).round().astype(int)
    return [RAMP[i] + [alpha] for i in idx]


def diverging_colors(values: pd.Series, cap: float, alpha: int = 190) -> list[list[int]]:
    """Green (negative) -> light gray (0) -> red (positive), clipped at +/-cap; NaN = gray."""
    green, mid, red = np.array([26, 152, 80]), np.array([235, 235, 235]), np.array([214, 32, 46])
    out = []
    for v in values:
        if pd.isna(v):
            out.append(OTHER_COLOR + [90])
            continue
        t = float(np.clip(v / cap, -1, 1))
        rgb = mid + (red - mid) * t if t > 0 else mid + (green - mid) * -t
        out.append([int(c) for c in rgb] + [alpha])
    return out


# ---------------------------------------------------------------- layers
def binned_colors(values: pd.Series, bins: np.ndarray, alpha: int = 200) -> list[list[int]]:
    idx = np.clip(np.digitize(values, bins), 0, len(RAMP) - 1)
    return [RAMP[i] + [alpha] for i in idx]


def hex_layer(cells: pd.DataFrame, radius_m: int, extruded: bool, bins: np.ndarray | None = None,
              max_count: float | None = None) -> pdk.Layer:
    """Hexbin density: one pointy-top hexagon per cell, colored by count (rank, or fixed `bins`).

    Height (3D) is count / max_count x 3 km; pass a fixed max_count to keep heights comparable across frames.
    """
    from config import M_PER_DEG_LAT, M_PER_DEG_LON
    angles = np.radians(np.arange(6) * 60 - 30)
    size = radius_m * 0.92  # small gap between hexagons
    dlon, dlat = size * np.cos(angles) / M_PER_DEG_LON, size * np.sin(angles) / M_PER_DEG_LAT
    lon, lat = cells["lon"].to_numpy()[:, None], cells["lat"].to_numpy()[:, None]
    rings = np.stack([lon + dlon, lat + dlat], axis=-1).round(6)
    top = max_count or max(cells["count"].max(), 1)
    data = pd.DataFrame({
        "polygon": [ring.tolist() for ring in rings],
        "fill": rank_colors(cells["count"]) if bins is None else binned_colors(cells["count"], bins),
        "elevation": cells["count"].to_numpy() / top * 3000,
        "tip": [f"<b>{c:,} incidents</b>" + (f"<br/>avg severity {s:.2f}" if pd.notna(s) else "")
                for c, s in zip(cells["count"], cells["avg_severity"])],
    })
    return pdk.Layer(
        "PolygonLayer", data, get_polygon="polygon", get_fill_color="fill", get_elevation="elevation",
        extruded=extruded, stroked=False, pickable=True, auto_highlight=True,
    )


def radar_layer(image: str, bounds: list[float]) -> pdk.Layer:
    return pdk.Layer("BitmapLayer", data=None, image=pdk.types.String(image), bounds=bounds)


def points_layer(points: pd.DataFrame, color_col: str) -> tuple[pdk.Layer, dict]:
    """Incidents as dots colored by the top values of `color_col`. Returns (layer, value -> rgb)."""
    top = points[color_col].astype(str).value_counts().index[: len(PALETTE)].tolist()
    color_map = dict(zip(top, PALETTE))
    group = points[color_col].astype(str)
    data = pd.DataFrame({
        "lat": points["lat"], "lon": points["lon"],
        "color": [color_map.get(v, OTHER_COLOR) + [170] for v in group],
        "tip": (
            "<b>" + points["incident_type"].astype(str).str.title() + "</b><br/>"
            + points["address"].fillna("").astype(str) + "<br/>"
            + points["date"].dt.strftime("%Y-%m-%d") + " " + points["hour"].astype("string").fillna("?") + ":00"
            + "<br/>" + group.str.title()
            + (("<br/>severity " + points["severity"].round(1).astype(str)) if "severity" in points else "")
        ),
    })
    layer = pdk.Layer(
        "ScatterplotLayer", data, get_position=["lon", "lat"], get_fill_color="color",
        get_radius=25, radius_min_pixels=2, radius_max_pixels=8, pickable=True, auto_highlight=True,
    )
    return layer, color_map


def area_layer(summary: pd.DataFrame, area_col: str, colors: list, tips: list[str]) -> pdk.Layer | None:
    """Choropleth: one polygon per area ring, colored per row of `summary` (index-aligned with colors/tips)."""
    polygons = boundaries.area_polygons(area_col)
    rows = []
    for code, color, tip in zip(summary["area"], colors, tips):
        for ring in polygons.get(str(code), []):
            rows.append({"polygon": ring, "fill": color, "tip": tip})
    if not rows:
        return None
    return pdk.Layer(
        "PolygonLayer", rows, get_polygon="polygon", get_fill_color="fill",
        get_line_color=[90, 90, 90, 160], line_width_min_pixels=1, pickable=True, auto_highlight=True,
    )


def changepoint_layer(summary: pd.DataFrame, area_col: str, colors: list, tips: list[str]) -> pdk.Layer | None:
    """Overlay version of the area map: thick colored borders + a faint tint, so a base layer shows through."""
    polygons = boundaries.area_polygons(area_col)
    rows = []
    for code, color, tip in zip(summary["area"], colors, tips):
        for ring in polygons.get(str(code), []):
            rows.append({"polygon": ring, "line": color[:3] + [235 if color[3] > 100 else 90],
                         "fill": color[:3] + [40 if color[3] > 100 else 8], "tip": tip})
    if not rows:
        return None
    return pdk.Layer(
        "PolygonLayer", rows, get_polygon="polygon", get_fill_color="fill", get_line_color="line",
        line_width_min_pixels=3, pickable=True, auto_highlight=True,
    )


def hotspot_layers(clusters: pd.DataFrame, persistence: bool = False, faded: bool = False) -> list[pdk.Layer]:
    """DBSCAN hotspot outlines (+ centroids for a single quarter; stacked faint fills for many).

    faded=True draws them as quiet context (e.g. hotspots outside the focus area).
    """
    if clusters.empty:
        return []
    if faded:
        return [pdk.Layer("PolygonLayer", clusters[["polygon"]], get_polygon="polygon",
                          get_fill_color=HOTSPOT_RGB + [15], get_line_color=HOTSPOT_RGB + [90],
                          line_width_min_pixels=1)]
    data = clusters.assign(tip="<b>Hotspot</b> " + clusters["quarter"] + "<br/>"
                               + clusters["n"].map("{:,}".format) + " incidents in cluster")
    fill_alpha = max(12, int(120 / max(clusters["quarter"].nunique(), 1))) if persistence else 55
    layers = [pdk.Layer(
        "PolygonLayer", data, get_polygon="polygon",
        get_fill_color=HOTSPOT_RGB + [fill_alpha], get_line_color=HOTSPOT_RGB + [60 if persistence else 220],
        line_width_min_pixels=1 if persistence else 2, pickable=not persistence,
    )]
    if not persistence:
        layers.append(pdk.Layer(
            "ScatterplotLayer", data, get_position=["lon", "lat"], get_radius=120,
            get_fill_color=HOTSPOT_RGB + [230], radius_min_pixels=3, pickable=True,
        ))
    return layers


def radius_layers(lat: float, lon: float, radius_mi: float, label: str = "Search center") -> list[pdk.Layer]:
    center = pd.DataFrame([{"lat": lat, "lon": lon, "tip": f"<b>{label}</b><br/>{radius_mi:g} mi radius"}])
    return [
        pdk.Layer(
            "ScatterplotLayer", center, get_position=["lon", "lat"], get_radius=radius_mi * METERS_PER_MILE,
            get_fill_color=RADIUS_RGB + [30], get_line_color=RADIUS_RGB + [255], stroked=True,
            line_width_min_pixels=3, pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer", center, get_position=["lon", "lat"], get_radius=60,
            radius_min_pixels=6, radius_max_pixels=10, get_fill_color=RADIUS_RGB + [255],
            get_line_color=[255, 255, 255, 255], stroked=True, line_width_min_pixels=2, pickable=True,
        ),
    ]


def boundary_layers(area_col: str, selected: str | None = None, outlines: bool = True) -> list[pdk.Layer]:
    """Thin outlines of every area at the level, plus a bold highlight of the focus area."""
    polygons = boundaries.area_polygons(area_col)
    layers = []
    if outlines:
        rows = [{"polygon": r} for rings in polygons.values() for r in rings]
        layers.append(pdk.Layer("PolygonLayer", rows, get_polygon="polygon", filled=False,
                                get_line_color=[70, 70, 70, 110], line_width_min_pixels=1))
    if selected and str(selected) in polygons:
        rows = [{"polygon": r} for r in polygons[str(selected)]]
        layers.append(pdk.Layer("PolygonLayer", rows, get_polygon="polygon", filled=True,
                                get_fill_color=[17, 24, 39, 18], get_line_color=[17, 24, 39, 255],
                                line_width_min_pixels=3))
    return layers


def area_view(area_col: str, code: str | None) -> tuple[float | None, float | None, float]:
    """(lat, lon, zoom) framing one area, or the whole city when code is None / has no polygon."""
    rings = boundaries.area_polygons(area_col).get(str(code), []) if code else []
    if not rings:
        return None, None, 10
    pts = np.array([xy for r in rings for xy in r])
    (lon0, lat0), (lon1, lat1) = pts.min(axis=0), pts.max(axis=0)
    span_m = max((lon1 - lon0) * 93_600, (lat1 - lat0) * 111_320, 500)
    zoom = float(np.clip(np.log2(40_000_000 / span_m) - 1.6, 9.5, 15))
    return float((lat0 + lat1) / 2), float((lon0 + lon1) / 2), zoom


def area_center(area_col: str, code: str | None) -> tuple[float, float, str] | None:
    """A point inside the focus area (centroid, or a guaranteed-interior point for odd shapes)."""
    rings = boundaries.area_polygons(area_col).get(str(code), []) if code else []
    if not rings:
        return None
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    shape = unary_union([Polygon(r) for r in rings])
    point = shape.centroid if shape.contains(shape.centroid) else shape.representative_point()
    return float(point.y), float(point.x), "center"


def zoom_for_radius(radius_mi: float) -> float:
    return float(np.clip(14.2 - np.log2(max(radius_mi, 0.1) / 0.25), 10, 15))


def show(layers: list, lat: float | None = None, lon: float | None = None, zoom: float = 10,
         pitch: float = 0, height: int = 600) -> None:
    view = pdk.ViewState(latitude=lat or DALLAS["latitude"], longitude=lon or DALLAS["longitude"],
                         zoom=zoom, pitch=pitch)
    st.pydeck_chart(pdk.Deck(layers=[l for l in layers if l is not None], initial_view_state=view,
                             tooltip=TOOLTIP), height=height)
