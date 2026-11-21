"""Dallas Police Incidents - proof-of-concept crime map.

Run:  python prep_data.py   (once, builds data/incidents.parquet)
      streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

DATA = Path("data/incidents.parquet")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# Sidebar label -> column, for the "empty means all" multiselect filters
FILTERS = {
    "Division": "division",
    "Crime against": "crime_against",
    "NIBRS category": "nibrs_category",
    "Location type": "location_type",
    "Victim type": "victim_type",
    "Offense status": "offense_status",
    "Weapon": "weapon",
}
AREA_LEVELS = {
    "Division": "division",
    "Sector": "sector",
    "Beat": "beat",
    "Zip code": "zip_code",
    "Council district": "council_district",
}
COLOR_BY = {
    "Crime against": "crime_against",
    "NIBRS category": "nibrs_category",
    "Division": "division",
    "Offense status": "offense_status",
    "Victim type": "victim_type",
}
# low -> high incident count
RAMP = [[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]]
PALETTE = [
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
    [148, 103, 189], [140, 86, 75], [227, 119, 194], [23, 190, 207],
]
OTHER_COLOR = [150, 150, 150]
DALLAS = dict(latitude=32.80, longitude=-96.78)

st.set_page_config(page_title="Dallas Crime Map", page_icon="🗺️", layout="wide")


@st.cache_data(show_spinner="Loading incidents...")
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA)


def options(df: pd.DataFrame, col: str) -> list[str]:
    """Category values ordered by frequency."""
    return df[col].value_counts().index.tolist()


def grid_counts(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Bin points to a ~100 m grid so the browser gets weighted cells, not raw rows."""
    scale = 10**decimals
    cells = (
        pd.DataFrame({
            "lat": (df["lat"] * scale).round().astype("int32"),
            "lon": (df["lon"] * scale).round().astype("int32"),
        })
        .value_counts()
        .rename("count")
        .reset_index()
    )
    cells[["lat", "lon"]] = cells[["lat", "lon"]] / scale
    return cells


def ramp_colors(values: pd.Series) -> list[list[int]]:
    """Map values onto RAMP by rank, so a few extreme areas don't wash out the rest."""
    idx = (values.rank(pct=True) * (len(RAMP) - 1)).round().astype(int)
    return [RAMP[i] + [210] for i in idx]


if not DATA.exists():
    st.error(f"`{DATA}` not found. Run `python prep_data.py` first.")
    st.stop()

df = load_data()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Map")
    view_mode = st.radio(
        "View", ["Hexbin (3D density)", "Heatmap", "Area totals", "Individual incidents"]
    )
    if view_mode == "Hexbin (3D density)":
        hex_radius = st.slider("Hexagon radius (m)", 100, 1500, 400, step=50)
    elif view_mode == "Area totals":
        area_label = st.selectbox("Aggregate by", list(AREA_LEVELS))
    elif view_mode == "Individual incidents":
        color_label = st.selectbox("Color by", list(COLOR_BY))
        max_points = st.select_slider(
            "Max points drawn", [5_000, 10_000, 25_000, 50_000, 100_000], value=25_000
        )

    st.header("Filters")
    year_min, year_max = 2014, int(df["year"].max())
    years = st.slider("Year of occurrence", year_min, year_max, (year_max - 2, year_max))
    hours = st.slider("Hour of day", 0, 23, (0, 23))
    days = st.multiselect("Day of week", DAYS, placeholder="All days")
    selected = {
        col: st.multiselect(label, options(df, col), placeholder="All")
        for label, col in FILTERS.items()
    }
    incident_search = st.text_input("Incident type contains", placeholder="e.g. BURGLARY")

# ---------------------------------------------------------------- filtering
mask = df["year"].between(*years) & df["hour"].between(*hours)
if days:
    mask &= df["day_of_week"].isin(days)
for col, values in selected.items():
    if values:
        mask &= df[col].isin(values)
if incident_search:
    types = df["incident_type"].cat.categories
    matching = types[types.str.contains(incident_search, case=False, regex=False)]
    mask &= df["incident_type"].isin(matching)
view = df[mask]

st.title("Dallas Police Incidents")
st.caption(
    f"{years[0]}-{years[1]} · source: Dallas OpenData police incidents export "
    "· locations are geocoded addresses"
)
if view.empty:
    st.warning("No incidents match the current filters.")
    st.stop()

# ---------------------------------------------------------------- severity page (Grant)
page = st.radio("Page", ["Incident map", "Severity", "Proximity", "Change points", "Hotspots"], horizontal=True, label_visibility="collapsed")
if page == "Severity":
    import severity_page
    severity_page.render(view)
    st.stop()
#---------------------------------------------------------------- proximity page (Daniel)
if page == "Proximity":
    import proximity_page
    proximity_page.render(df)
    st.stop()
# ---------------------------------------------------------------- change point page
if page == "Change points":
    import changepoint_page
    changepoint_page.render(df)
    st.stop()
    # ---------------------------------------------------------------- clusters page
if page == "Hotspots":
    import clusters_page
    clusters_page.render()
    st.stop()
# ---------------------------------------------------------------- headline numbers
n_days = max((view["date"].max() - view["date"].min()).days + 1, 1)
top_category = view["nibrs_category"].value_counts()
top_category = top_category[~top_category.index.isin(["Unknown", "MISCELLANEOUS"])]
beats = view["beat"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Incidents", f"{len(view):,}")
c2.metric("Per day", f"{len(view) / n_days:,.1f}")
c3.metric("Top category", top_category.index[0].title() if len(top_category) else "n/a")
c4.metric("Busiest beat", f"{beats.index[0]} ({beats.iloc[0]:,})")

# ---------------------------------------------------------------- map
view_state = pdk.ViewState(**DALLAS, zoom=10, pitch=0)
legend = None

if view_mode == "Hexbin (3D density)":
    view_state.pitch = 45
    layer = pdk.Layer(
        "HexagonLayer",
        grid_counts(view),
        get_position=["lon", "lat"],
        get_elevation_weight="count",
        get_color_weight="count",
        radius=hex_radius,
        elevation_scale=4 if hex_radius < 500 else 8,
        elevation_range=[0, 1000],
        color_range=RAMP,
        extruded=True,
        pickable=True,
        coverage=0.9,
        opacity=0.7,
    )
    tooltip = {"text": "{elevationValue} incidents"}
    legend = "Height and color = number of incidents in the hexagon."

elif view_mode == "Heatmap":
    layer = pdk.Layer(
        "HeatmapLayer",
        grid_counts(view),
        get_position=["lon", "lat"],
        get_weight="count",
        radius_pixels=35,
        color_range=RAMP,
        opacity=0.8,
    )
    tooltip = None
    legend = "Brighter red = higher concentration of incidents (relative to the current view)."

elif view_mode == "Area totals":
    area_col = AREA_LEVELS[area_label]
    areas = (
        view[view[area_col] != "Unknown"]
        .groupby(area_col, observed=True)
        .agg(count=("lat", "size"), lat=("lat", "median"), lon=("lon", "median"))
        .reset_index()
        .rename(columns={area_col: "area"})
    )
    areas["area"] = areas["area"].astype(str)
    areas["share"] = (areas["count"] / areas["count"].sum() * 100).round(1)
    areas["count_label"] = areas["count"].map("{:,}".format)
    areas["color"] = ramp_colors(areas["count"])
    # Bubble area proportional to count; biggest bubble sized to the typical area spacing
    max_radius = {"division": 4000, "council_district": 3000, "sector": 1800,
                  "zip_code": 1800, "beat": 800}[area_col]
    areas["radius"] = np.sqrt(areas["count"] / areas["count"].max()) * max_radius
    layer = pdk.Layer(
        "ScatterplotLayer",
        areas,
        get_position=["lon", "lat"],
        get_radius="radius",
        get_fill_color="color",
        get_line_color=[80, 80, 80],
        stroked=True,
        line_width_min_pixels=1,
        radius_min_pixels=3,
        pickable=True,
    )
    tooltip = {"text": f"{area_label} {{area}}\n{{count_label}} incidents ({{share}}%)"}
    legend = (
        f"One bubble per {area_label.lower()}, placed at the median incident location. "
        "Size and color = incident count."
    )

else:  # Individual incidents
    color_col = COLOR_BY[color_label]
    points = view if len(view) <= max_points else view.sample(max_points, random_state=0)
    points = points[["lat", "lon", "incident_type", "address", "date", "hour", color_col]].copy()
    top = points[color_col].value_counts().index[: len(PALETTE)].tolist()
    color_map = dict(zip(top, PALETTE))
    points["color"] = [color_map.get(v, OTHER_COLOR) for v in points[color_col]]
    points["group"] = points[color_col].astype(str)
    points["incident_type"] = points["incident_type"].astype(str)
    points["when"] = points["date"].dt.strftime("%Y-%m-%d") + " " + points["hour"].astype(str) + ":00"
    points = points.drop(columns=["date", "hour", color_col])
    layer = pdk.Layer(
        "ScatterplotLayer",
        points,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=25,
        radius_min_pixels=2,
        radius_max_pixels=8,
        opacity=0.6,
        pickable=True,
    )
    tooltip = {"text": "{incident_type}\n{address}\n{when}\n{group}"}
    swatches = " &nbsp; ".join(
        f"<span style='color:rgb({r},{g},{b})'>●</span> {name.title()}"
        for name, (r, g, b) in color_map.items()
    )
    if points["group"].nunique() > len(top):
        swatches += " &nbsp; <span style='color:rgb(150,150,150)'>●</span> Other"
    shown = f"Showing a random sample of {len(points):,} of {len(view):,} incidents. " \
        if len(view) > max_points else ""
    legend = shown + swatches

st.pydeck_chart(
    pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip), height=620
)
if legend:
    st.markdown(f"<small>{legend}</small>", unsafe_allow_html=True)

# ---------------------------------------------------------------- supporting charts
left, mid, right = st.columns(3)
with left:
    st.subheader("Monthly trend")
    monthly = view.groupby(view["date"].dt.to_period("M")).size()
    monthly.index = monthly.index.to_timestamp()
    st.line_chart(monthly, y_label="Incidents", height=280)
with mid:
    st.subheader("By hour of day")
    st.bar_chart(view["hour"].value_counts().sort_index(), x_label="Hour", y_label="Incidents", height=280)
with right:
    st.subheader("Top incident types")
    top_types = view["incident_type"].value_counts().head(10).rename("Incidents")
    top_types.index = top_types.index.astype(str).str.title().str.slice(0, 32)
    st.bar_chart(top_types, horizontal=True, height=280, sort=False)
