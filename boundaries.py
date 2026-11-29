"""Area boundary polygons for the "where is this" locator map.

Beat/sector/division/council boundaries: City of Dallas public GIS server
(gis.dallascityhall.com/arcgis/rest/services/Crm_public/CrmLayers/MapServer),
layer 14 "Beats" and layer 18 "Councils". Beats carry their parent SECTOR and
DIVISION, so that one file also answers sector- and division-level lookups -
a sector or division's outline is just the union of its beats' outlines,
drawn together.

Zip code boundaries: US Census Bureau TIGERweb (2020 ZCTAs), queried for the
~170 ZIP codes that actually appear in the incident data. A few dozen ZIP
codes in the data (PO-box-only or similarly non-residential codes) have no
corresponding ZCTA polygon - a known gap in the Census ZCTA layer itself, not
a lookup bug - so those fall back to "no boundary available" like any other
unmapped code.

All of the above were fetched once as GeoJSON (WGS84) and cached under
data/boundaries/ so the app never depends on a live external request.
"""
import json
from functools import lru_cache
from pathlib import Path

from shapely.geometry import shape
from shapely.ops import unary_union

BOUNDARIES_DIR = Path(__file__).parent / "data" / "boundaries"


def _load(name: str) -> list[dict]:
    with open(BOUNDARIES_DIR / f"{name}.geojson") as f:
        return json.load(f)["features"]


def _exterior_rings(geometry: dict) -> list[list[list[float]]]:
    """Exterior ring(s) of a Polygon/MultiPolygon, ignoring interior holes (irrelevant at this zoom)."""
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"][0]]
    if geometry["type"] == "MultiPolygon":
        return [part[0] for part in geometry["coordinates"]]
    return []


_BEATS = _load("beats")
_COUNCILS = _load("council_districts")
_ZIPS = _load("zip_codes")

ALL_BEAT_RINGS = [r for f in _BEATS for r in _exterior_rings(f["geometry"])]
ALL_COUNCIL_RINGS = [r for f in _COUNCILS for r in _exterior_rings(f["geometry"])]
ALL_ZIP_RINGS = [r for f in _ZIPS for r in _exterior_rings(f["geometry"])]
COUNCIL_MEMBER = {f["properties"]["DISTRICT"]: f["properties"]["COUNCILPER"] for f in _COUNCILS}


def _rings_where(features: list[dict], field: str, value: str) -> list[list[list[float]]]:
    return [r for f in features if f["properties"][field] == value for r in _exterior_rings(f["geometry"])]


def rings_for(area_col: str, area_code: str) -> list[list[list[float]]]:
    """Outline rings for one area, keyed the same way as the rest of the app (division/sector/beat/council_district)."""
    if area_col == "division":
        return _rings_where(_BEATS, "DIVISION", area_code)
    if area_col == "sector":
        return _rings_where(_BEATS, "SECTOR", area_code)
    if area_col == "beat":
        return _rings_where(_BEATS, "BEAT", area_code)
    if area_col == "council_district":
        return _rings_where(_COUNCILS, "DISTRICT", area_code[1:] if area_code.startswith("D") else area_code)
    if area_col == "zip_code":
        return _rings_where(_ZIPS, "ZCTA5", area_code)
    return []


def background_rings(area_col: str) -> list[list[list[float]]]:
    """The full-city outline to draw faintly behind the highlighted area, for orientation."""
    if area_col == "council_district":
        return ALL_COUNCIL_RINGS
    if area_col == "zip_code":
        return ALL_ZIP_RINGS
    return ALL_BEAT_RINGS


# ~30 m in degrees: invisible at city zoom, cuts the vertex count sent to the browser ~5x
SIMPLIFY_DEG = 0.0003
_FIELD = {"division": "DIVISION", "sector": "SECTOR", "beat": "BEAT"}


def _area_key(area_col: str, props: dict) -> str | None:
    if area_col in _FIELD:
        return props[_FIELD[area_col]]
    if area_col == "council_district":
        return f"D{props['DISTRICT']}"  # incident data uses "D1".."D14"
    if area_col == "zip_code":
        return props["ZCTA5"]
    return None


@lru_cache(maxsize=None)
def area_polygons(area_col: str) -> dict[str, list[list[list[float]]]]:
    """Area code -> simplified exterior rings, dissolved so a division/sector has no internal beat lines.

    Keys match the incident data's codes for that column (council districts are "D<n>").
    """
    features = _COUNCILS if area_col == "council_district" else _ZIPS if area_col == "zip_code" else _BEATS
    groups: dict[str, list] = {}
    for f in features:
        key = _area_key(area_col, f["properties"])
        if key:
            groups.setdefault(key, []).append(shape(f["geometry"]).buffer(0))
    out = {}
    for key, geoms in groups.items():
        merged = unary_union(geoms).buffer(0.0001).buffer(-0.0001).simplify(SIMPLIFY_DEG)
        parts = getattr(merged, "geoms", [merged])
        out[key] = [[list(xy) for xy in p.exterior.coords] for p in parts if not p.is_empty]
    return out
