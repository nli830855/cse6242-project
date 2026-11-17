
"""Proximity Analysis page.

Called from app.py with the full incidents dataframe.
Uses PyDeck to display Dallas and select a nearby search location.
"""

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import altair as alt

from proximity import (
    search_nearby,
    get_crime_summary,
    get_temporal_summary,
)


# Match the Dallas center used by severity_page.py
DALLAS = dict(latitude=32.80, longitude=-96.78)

DEFAULT_RADIUS = 1.0
MAX_MAP_INCIDENTS = 2000

# Dallas map bounds for selectable search locations
LAT_MIN = 32.55
LAT_MAX = 33.06
LON_MIN = -97.05
LON_MAX = -96.48

M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(
    np.radians(DALLAS["latitude"])
)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def get_filter_options(df: pd.DataFrame, column: str) -> list:
    """Return sorted, non-null filter options."""

    if column not in df.columns:
        return []

    return sorted(
        df[column].dropna().astype(str).unique().tolist()
    )


def make_location_grid(spacing_m=500):
    """Create selectable candidate search locations across Dallas.

    PyDeck selection selects rendered objects rather than arbitrary
    map coordinates. These points provide selectable locations.
    """

    lat_step = spacing_m / M_PER_DEG_LAT
    lon_step = spacing_m / M_PER_DEG_LON

    latitudes = np.arange(
        LAT_MIN,
        LAT_MAX,
        lat_step,
    )

    longitudes = np.arange(
        LON_MIN,
        LON_MAX,
        lon_step,
    )

    lon_grid, lat_grid = np.meshgrid(
        longitudes,
        latitudes,
    )

    grid = pd.DataFrame({
        "lat": lat_grid.ravel(),
        "lon": lon_grid.ravel(),
    })

    return grid


@st.cache_data
def get_cached_location_grid(spacing_m=500):
    """Cache the Dallas location grid."""

    return make_location_grid(spacing_m)


def build_deck(
    search_lat=None,
    search_lon=None,
    radius=DEFAULT_RADIUS,
    results=None,
    picker=False,
):
    """Build a PyDeck map centered on Dallas."""

    layers = []

    # -----------------------------------------------------
    # Selectable search-location points
    # -----------------------------------------------------

    if picker:

        location_grid = get_cached_location_grid(500)

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=location_grid,
                id="location_picker",
                get_position="[lon, lat]",
                get_radius=45,
                radius_min_pixels=3,
                radius_max_pixels=5,
                get_fill_color=[37, 99, 235, 110],
                get_line_color=[37, 99, 235, 180],
                line_width_min_pixels=1,
                stroked=True,
                filled=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    # -----------------------------------------------------
    # Search radius
    # -----------------------------------------------------

    if search_lat is not None and search_lon is not None:

        radius_data = pd.DataFrame({
            "lat": [search_lat],
            "lon": [search_lon],
        })

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=radius_data,
                get_position="[lon, lat]",
                get_radius=radius * 1609.344,
                radius_units="meters",
                radius_min_pixels=5,
                radius_max_pixels=1000,
                get_fill_color=[59, 130, 246, 35],
                get_line_color=[37, 99, 235, 180],
                line_width_min_pixels=2,
                stroked=True,
                filled=True,
                pickable=False,
            )
        )

        # Selected search center
        center_data = pd.DataFrame({
            "lat": [search_lat],
            "lon": [search_lon],
        })

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=center_data,
                get_position="[lon, lat]",
                get_radius=90,
                radius_min_pixels=7,
                radius_max_pixels=12,
                get_fill_color=[37, 99, 235, 255],
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2,
                stroked=True,
                filled=True,
                pickable=False,
            )
        )

    # -----------------------------------------------------
    # Incident markers
    # -----------------------------------------------------

    if results is not None and not results.empty:

        map_results = results.head(MAX_MAP_INCIDENTS).copy()

        map_results = map_results.dropna(
            subset=["lat", "lon"]
        )

        if not map_results.empty:

            tooltip_fields = [
                column
                for column in [
                    "incident_type",
                    "date",
                    "distance_miles",
                    "address",
                ]
                if column in map_results.columns
            ]

            tooltip = {
                "html": """
                    <b>Incident:</b> {incident_type}<br/>
                    <b>Date:</b> {date}<br/>
                    <b>Distance:</b> {distance_miles} miles<br/>
                    <b>Address:</b> {address}
                """,
                "style": {
                    "backgroundColor": "white",
                    "color": "black",
                },
            }

            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=map_results,
                    get_position="[lon, lat]",
                    get_radius=35,
                    radius_min_pixels=3,
                    radius_max_pixels=7,
                    get_fill_color=[220, 38, 38, 210],
                    get_line_color=[255, 255, 255, 180],
                    line_width_min_pixels=1,
                    stroked=True,
                    filled=True,
                    pickable=True,
                )
            )

    # -----------------------------------------------------
    # Map configuration
    # -----------------------------------------------------

    view_state = pdk.ViewState(
        latitude=DALLAS["latitude"],
        longitude=DALLAS["longitude"],
        zoom=10,
        pitch=0,
        bearing=0,
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="light",
        tooltip={
            "text": "Select a blue point to choose your search location."
        },
    )

    return deck


def get_selected_map_location(selection):
    """Safely extract the selected location from PyDeck."""

    if not selection:
        return None

    objects = selection.get("selection", {}).get(
        "objects", {}
    )

    selected_objects = objects.get(
        "location_picker", []
    )

    if not selected_objects:
        return None

    selected = selected_objects[0]

    try:
        return (
            float(selected["lat"]),
            float(selected["lon"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


# ---------------------------------------------------------
# Main page
# ---------------------------------------------------------

def render(df: pd.DataFrame) -> None:

    st.subheader("Crime proximity analysis")

    st.caption(
        "Select a location on the Dallas map using one of the "
        "blue points. Then choose your search radius, date range, "
        "and time range."
    )

    # -----------------------------------------------------
    # Prepare data
    # -----------------------------------------------------

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["date", "lat", "lon"]
    )

    if df.empty:
        st.warning(
            "No incidents with valid dates and coordinates."
        )
        return

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    default_start = max(
        min_date,
        max_date - pd.Timedelta(days=30),
    )

    # -----------------------------------------------------
    # Initialize session state
    # -----------------------------------------------------

    if "proximity_location" not in st.session_state:
        st.session_state["proximity_location"] = None

    if "proximity_results" not in st.session_state:
        st.session_state["proximity_results"] = None

    if "proximity_radius" not in st.session_state:
        st.session_state["proximity_radius"] = DEFAULT_RADIUS

    # -----------------------------------------------------
    # Search location map
    # -----------------------------------------------------

    selected_location = st.session_state[
        "proximity_location"
    ]

    if selected_location is not None:
        search_lat, search_lon = selected_location
    else:
        search_lat, search_lon = None, None

    previous_results = st.session_state[
        "proximity_results"
    ]

    picker_deck = build_deck(
        search_lat=search_lat,
        search_lon=search_lon,
        radius=st.session_state["proximity_radius"],
        results=previous_results,
        picker=True,
    )

    map_selection = st.pydeck_chart(
        picker_deck,
        height=620,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-object",
        key="proximity_location_map",
    )

    # Save selected location
    new_location = get_selected_map_location(
        map_selection
    )

    if (
        new_location is not None
        and new_location != st.session_state["proximity_location"]
    ):

        st.session_state["proximity_location"] = new_location

        # Clear old results when the location changes
        st.session_state["proximity_results"] = None

        st.rerun()

    selected_location = st.session_state[
        "proximity_location"
    ]

    if selected_location is not None:

        search_lat, search_lon = selected_location

        st.success(
            f"Search location selected: "
            f"{search_lat:.5f}, {search_lon:.5f}"
        )

    else:

        st.info(
            "Select one of the blue points on the map "
            "to choose your search location."
        )

    # -----------------------------------------------------
    # Search controls
    # -----------------------------------------------------

    st.markdown("### Search parameters")

    c1, c2 = st.columns(2)

    radius = c1.slider(
        "Search radius (miles)",
        min_value=0.25,
        max_value=5.0,
        value=float(
            st.session_state["proximity_radius"]
        ),
        step=0.25,
    )

    st.session_state["proximity_radius"] = radius

    date_range = st.date_input(
        "Incident date range",
        value=(default_start, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    hour_range = st.slider(
        "Time of day",
        min_value=0,
        max_value=23,
        value=(0, 23),
        format="%d:00",
    )

    st.caption(
        f"Selected time: {hour_range[0]:02d}:00 – "
        f"{hour_range[1]:02d}:59"
    )

    # -----------------------------------------------------
    # Crime filters
    # -----------------------------------------------------

    st.markdown("### Crime filters")

    f1, f2 = st.columns(2)

    incident_options = get_filter_options(
        df,
        "incident_type",
    )

    against_options = get_filter_options(
        df,
        "crime_against",
    )

    crime_types = f1.multiselect(
        "Incident type",
        incident_options,
    )

    crime_against = f2.multiselect(
        "Crime against",
        against_options,
    )

    # NIBRS category is intentionally NOT included here.
    # It is applied separately to the search results below.

    # -----------------------------------------------------
    # Execute search
    # -----------------------------------------------------

    if st.button(
        "Search Nearby",
        type="primary",
        use_container_width=True,
    ):

        if selected_location is None:

            st.warning(
                "Select a location on the map first."
            )

        elif (
            not isinstance(date_range, (tuple, list))
            or len(date_range) != 2
        ):

            st.warning(
                "Select both a start date and an end date."
            )

        else:

            search_lat, search_lon = selected_location

            with st.spinner(
                "Searching nearby incidents..."
            ):

                results = search_nearby(
                    df=df,
                    search_lat=search_lat,
                    search_lon=search_lon,
                    radius=radius,
                    start_date=date_range[0],
                    end_date=date_range[1],
                    crime_types=crime_types or None,
                    nibrs_categories=None,
                    crime_against=crime_against or None,
                    start_hour=hour_range[0],
                    end_hour=hour_range[1],
                )

                st.session_state[
                    "proximity_results"
                ] = results

            st.rerun()

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    results = st.session_state[
        "proximity_results"
    ]

    if results is None:
        return

    st.divider()

    st.markdown("### Search results")

    if results.empty:

        st.info(
            "No incidents found within the selected radius "
            "and date/time range. Try increasing the radius "
            "or expanding the date range."
        )

        return

    # -----------------------------------------------------
    # Additional NIBRS category filter
    # -----------------------------------------------------

    st.markdown("#### Additional crime filter")

    st.caption(
        "Filter the search results by NIBRS category. "
        "Changing this filter does not rerun the proximity search."
    )

    nibrs_options = get_filter_options(
        results,
        "nibrs_category",
    )

    selected_nibrs = st.multiselect(
        "NIBRS category",
        options=nibrs_options,
        default=[],
        key="proximity_bottom_nibrs_filter",
    )

    # Keep the original search results in session state.
    # Only filter a separate copy for display.
    display_results = results.copy()

    if selected_nibrs:

        display_results = display_results[
            display_results["nibrs_category"]
            .astype(str)
            .isin(selected_nibrs)
        ].copy()

    st.caption(
        f"Displaying {len(display_results):,} of "
        f"{len(results):,} matching incidents."
    )

    if display_results.empty:

        st.info(
            "No incidents match the selected NIBRS categories. "
            "Choose another category or clear the filter."
        )

        return

    # -----------------------------------------------------
    # Summary metrics
    # -----------------------------------------------------

    total = len(display_results)

    avg_distance = (
        display_results["distance_miles"].mean()
        if "distance_miles" in display_results.columns
        else 0
    )

    closest_distance = (
        display_results["distance_miles"].min()
        if "distance_miles" in display_results.columns
        else 0
    )

    days = max(
        1,
        (
            pd.to_datetime(date_range[1])
            - pd.to_datetime(date_range[0])
        ).days + 1,
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Incidents found",
        f"{total:,}",
    )

    m2.metric(
        "Average distance",
        f"{avg_distance:.2f} mi",
    )

    m3.metric(
        "Closest incident",
        f"{closest_distance:.2f} mi",
    )

    m4.metric(
        "Incidents per day",
        f"{total / days:.1f}",
    )

    # -----------------------------------------------------
    # Results map
    # -----------------------------------------------------

    st.markdown("### Incident map")

    results_map = build_deck(
        search_lat=selected_location[0],
        search_lon=selected_location[1],
        radius=radius,
        results=display_results,
        picker=False,
    )

    st.pydeck_chart(
        results_map,
        height=620,
        use_container_width=True,
        key="proximity_results_map",
    )

    if len(display_results) > MAX_MAP_INCIDENTS:

        st.caption(
            f"Map displays the first {MAX_MAP_INCIDENTS:,} "
            "incidents to maintain performance. "
            "All matching incidents remain available in the table "
            "and CSV download."
        )

    # -----------------------------------------------------
    # Crime breakdown
    # -----------------------------------------------------

    st.markdown("### Crime breakdown")

    crime_summary = get_crime_summary(
        display_results
    )

    if not crime_summary.empty:

        crime_chart = (
            alt.Chart(crime_summary)
            .mark_bar()
            .encode(
                x=alt.X(
                    "count:Q",
                    title="Incidents",
                ),
                y=alt.Y(
                    "incident_type:N",
                    sort="-x",
                    title=None,
                ),
                tooltip=[
                    "incident_type",
                    "count",
                ],
            )
            .properties(height=300)
        )

        st.altair_chart(
            crime_chart,
            use_container_width=True,
        )

    # -----------------------------------------------------
    # Temporal analysis
    # -----------------------------------------------------

    st.markdown("### Temporal analysis")

    temporal = get_temporal_summary(
        display_results
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Incidents by hour")

        if not temporal["by_hour"].empty:

            st.bar_chart(
                temporal["by_hour"].set_index("hour")
            )

    with right:

        st.markdown("#### Incidents by day")

        if not temporal["by_day"].empty:

            st.bar_chart(
                temporal["by_day"].set_index("day_of_week")
            )

    st.markdown("#### Incidents over time")

    if not temporal["by_date"].empty:

        st.line_chart(
            temporal["by_date"].set_index("date")
        )

    # -----------------------------------------------------
    # Incident table and download
    # -----------------------------------------------------

    st.markdown("### Incident details")

    display_columns = [
        "incident_id",
        "incident_type",
        "nibrs_category",
        "crime_against",
        "date",
        "hour",
        "distance_miles",
        "address",
        "beat",
        "division",
        "weapon",
        "offense_status",
    ]

    display_columns = [
        column
        for column in display_columns
        if column in display_results.columns
    ]

    st.dataframe(
        display_results[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    csv = display_results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download incident results (CSV)",
        data=csv,
        file_name="proximity_incidents.csv",
        mime="text/csv",
    )
