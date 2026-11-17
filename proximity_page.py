
"""
Proximity page.

Called from app.py with the full incidents dataframe:
    proximity_page.render(df)

Displays individual incident locations (not hexagonal aggregation) on a
Dallas map styled to match the Severity page's basemap and camera angle.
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


# ---------------------------------------------------------------------
# MAP SETTINGS — MATCH THE SEVERITY PAGE
# ---------------------------------------------------------------------

DALLAS = dict(latitude=32.80, longitude=-96.78)

LAT_MIN = 32.55
LAT_MAX = 33.06
LON_MIN = -97.05
LON_MAX = -96.48

M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(DALLAS["latitude"]))

DEFAULT_RADIUS = 1.0
MAX_MAP_INCIDENTS = 2000


# ---------------------------------------------------------------------
# LOCATION GRID
# ---------------------------------------------------------------------

@st.cache_data
def get_location_grid(spacing_m=500):
    """
    Generate selectable candidate locations across Dallas.
    The user selects a blue point to choose the search center.
    """

    lat_step = spacing_m / M_PER_DEG_LAT
    lon_step = spacing_m / M_PER_DEG_LON

    latitudes = np.arange(LAT_MIN, LAT_MAX, lat_step)
    longitudes = np.arange(LON_MIN, LON_MAX, lon_step)

    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)

    grid = pd.DataFrame({
        "latitude": lat_grid.ravel(),
        "longitude": lon_grid.ravel(),
    })

    return grid


# ---------------------------------------------------------------------
# FILTER HELPERS
# ---------------------------------------------------------------------

def get_filter_options(df, column):
    """Return sorted, non-null filter options."""

    if column not in df.columns:
        return []

    return sorted(
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def get_selected_map_location(selection):
    """
    Extract the selected candidate location from Streamlit's
    PyDeck selection response.
    """

    try:
        selected = selection["selection"]["objects"]["location_picker"]

        if selected:
            point = selected[0]

            return {
                "latitude": float(point["latitude"]),
                "longitude": float(point["longitude"]),
            }

    except (KeyError, TypeError, IndexError, ValueError):
        pass

    return None


# ---------------------------------------------------------------------
# MAP BUILDER
# ---------------------------------------------------------------------

def build_deck(
    search_lat=None,
    search_lon=None,
    radius=DEFAULT_RADIUS,
    results=None,
    picker=False,
):
    """
    Build the Proximity map.

    Unlike the Severity page, this map intentionally displays individual
    incident points instead of aggregated hexagons.

    The basemap, Dallas center, zoom, and pitch match Severity.
    """

    layers = []

    # -------------------------------------------------------------
    # Selectable location grid
    # -------------------------------------------------------------

    if picker:
        grid = get_location_grid()

        picker_layer = pdk.Layer(
            "ScatterplotLayer",
            data=grid,
            id="location_picker",
            get_position=["longitude", "latitude"],
            get_radius=45,
            radius_units="meters",
            get_fill_color=[40, 120, 220, 100],
            get_line_color=[20, 80, 180, 180],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
            auto_highlight=True,
        )

        layers.append(picker_layer)

    # -------------------------------------------------------------
    # Search radius
    # -------------------------------------------------------------

    if search_lat is not None and search_lon is not None:

        radius_data = pd.DataFrame({
            "latitude": [search_lat],
            "longitude": [search_lon],
        })

        radius_layer = pdk.Layer(
            "ScatterplotLayer",
            data=radius_data,
            get_position=["longitude", "latitude"],
            get_radius=radius * 1609.344,
            radius_units="meters",
            get_fill_color=[40, 120, 220, 25],
            get_line_color=[40, 120, 220, 180],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=False,
        )

        layers.append(radius_layer)

        # ---------------------------------------------------------
        # Search center marker
        # ---------------------------------------------------------

        center_data = pd.DataFrame({
            "latitude": [search_lat],
            "longitude": [search_lon],
        })

        center_layer = pdk.Layer(
            "ScatterplotLayer",
            data=center_data,
            get_position=["longitude", "latitude"],
            get_radius=100,
            radius_units="meters",
            get_fill_color=[0, 80, 220, 255],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=True,
        )

        layers.append(center_layer)

    # -------------------------------------------------------------
    # Individual incident points
    # -------------------------------------------------------------

    if results is not None and not results.empty:

        map_results = results.dropna(
            subset=["lat", "lon"]
        ).copy()

        # Limit displayed points for map performance.
        if len(map_results) > MAX_MAP_INCIDENTS:
            map_results = map_results.sample(
                MAX_MAP_INCIDENTS,
                random_state=42,
            )

        incident_layer = pdk.Layer(
            "ScatterplotLayer",
            data=map_results,
            get_position=["lon", "lat"],
            get_radius=35,
            radius_units="meters",
            get_fill_color=[220, 40, 40, 190],
            get_line_color=[120, 0, 0, 220],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
            auto_highlight=True,
        )

        layers.append(incident_layer)

    # -------------------------------------------------------------
    # View state — same as Severity page
    # -------------------------------------------------------------

    view_state = pdk.ViewState(
        latitude=DALLAS["latitude"],
        longitude=DALLAS["longitude"],
        zoom=10,
        pitch=45,
        bearing=0,
    )

    # Intentionally omit map_style so PyDeck uses the same default
    # basemap behavior as the Severity page.
    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip={
            "text": "Latitude: {lat}\nLongitude: {lon}"
        },
    )


# ---------------------------------------------------------------------
# CHART HELPERS
# ---------------------------------------------------------------------

def display_crime_breakdown(results):
    """Display a breakdown of incidents by crime type."""

    if results.empty:
        st.info("No crime breakdown available.")
        return

    crime_summary = get_crime_summary(results)

    if crime_summary is None or crime_summary.empty:
        st.info("No crime breakdown available.")
        return

    chart = (
        alt.Chart(crime_summary)
        .mark_bar()
        .encode(
            x=alt.X(
                "count:Q",
                title="Number of Incidents",
            ),
            y=alt.Y(
                "incident_type:N",
                sort="-x",
                title="Incident Type",
            ),
            tooltip=[
                alt.Tooltip("incident_type:N", title="Incident"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(
            height=min(450, max(200, len(crime_summary) * 25)),
        )
    )

    st.altair_chart(chart, use_container_width=True)


def display_temporal_charts(results):
    """Display hourly, daily, and date-based incident trends."""

    if results.empty:
        return

    temporal = get_temporal_summary(results)

    if not temporal:
        st.info("No temporal information available.")
        return

    col1, col2 = st.columns(2)

    with col1:
        by_hour = temporal.get("by_hour")

        if by_hour is not None and not by_hour.empty:
            st.markdown("#### Incidents by Hour")

            hour_chart = (
                alt.Chart(by_hour)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "hour:O",
                        title="Hour of Day",
                    ),
                    y=alt.Y(
                        "count:Q",
                        title="Incidents",
                    ),
                    tooltip=["hour", "count"],
                )
                .properties(height=280)
            )

            st.altair_chart(
                hour_chart,
                use_container_width=True,
            )

    with col2:
        by_day = temporal.get("by_day")

        if by_day is not None and not by_day.empty:
            st.markdown("#### Incidents by Day")

            day_chart = (
                alt.Chart(by_day)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "day:O",
                        title="Day of Week",
                        sort=[
                            "Monday",
                            "Tuesday",
                            "Wednesday",
                            "Thursday",
                            "Friday",
                            "Saturday",
                            "Sunday",
                        ],
                    ),
                    y=alt.Y(
                        "count:Q",
                        title="Incidents",
                    ),
                    tooltip=["day", "count"],
                )
                .properties(height=280)
            )

            st.altair_chart(
                day_chart,
                use_container_width=True,
            )

    by_date = temporal.get("by_date")

    if by_date is not None and not by_date.empty:
        st.markdown("#### Incidents Over Time")

        date_chart = (
            alt.Chart(by_date)
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "date:T",
                    title="Date",
                ),
                y=alt.Y(
                    "count:Q",
                    title="Incidents",
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("count:Q", title="Incidents"),
                ],
            )
            .properties(height=300)
        )

        st.altair_chart(
            date_chart,
            use_container_width=True,
        )


# ---------------------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------------------

def render(df):

    st.title("Crime Proximity Analysis")

    st.markdown(
        """
        Select a location on the Dallas map, choose a search radius,
        and identify reported incidents within that area.
        """
    )

    # -------------------------------------------------------------
    # Prepare dataframe
    # -------------------------------------------------------------

    df = df.copy()

    required_columns = ["date", "lat", "lon"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )
        return

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df["lat"] = pd.to_numeric(
        df["lat"],
        errors="coerce",
    )

    df["lon"] = pd.to_numeric(
        df["lon"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["date", "lat", "lon"]
    )

    if df.empty:
        st.warning("No incidents with valid dates and coordinates.")
        return

    # -------------------------------------------------------------
    # Session state
    # -------------------------------------------------------------

    if "proximity_location" not in st.session_state:
        st.session_state["proximity_location"] = None

    if "proximity_results" not in st.session_state:
        st.session_state["proximity_results"] = None

    if "proximity_radius" not in st.session_state:
        st.session_state["proximity_radius"] = DEFAULT_RADIUS

    if "proximity_search_settings" not in st.session_state:
        st.session_state["proximity_search_settings"] = None

    # -------------------------------------------------------------
    # Location selection map
    # -------------------------------------------------------------

    st.subheader("1. Select Search Location")

    st.caption(
        "Select one of the blue points on the map to choose "
        "the center of your proximity search."
    )

    picker_deck = build_deck(
        picker=True,
    )

    selection = st.pydeck_chart(
        picker_deck,
        height=620,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-object",
        key="proximity_location_map",
    )

    selected_location = get_selected_map_location(selection)

    if selected_location is not None:
        st.session_state["proximity_location"] = selected_location
        st.session_state["proximity_results"] = None
        st.session_state["proximity_search_settings"] = None

    location = st.session_state["proximity_location"]

    if location is not None:
        st.success(
            "Search location selected: "
            f"{location['latitude']:.5f}, "
            f"{location['longitude']:.5f}"
        )
    else:
        st.info(
            "Choose a blue point on the map to set your search location."
        )

    # -------------------------------------------------------------
    # Search parameters
    # -------------------------------------------------------------

    st.divider()
    st.subheader("2. Configure Search")

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    default_start = max(
        min_date,
        max_date - pd.Timedelta(days=30),
    )

    date_range = st.date_input(
        "Date range",
        value=(default_start, max_date),
        min_value=min_date,
        max_value=max_date,
        key="proximity_date_range",
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = date_range[0] if isinstance(date_range, (tuple, list)) else date_range
        end_date = start_date

    col1, col2 = st.columns(2)

    with col1:
        radius = st.slider(
            "Search radius (miles)",
            min_value=0.25,
            max_value=5.0,
            value=float(st.session_state["proximity_radius"]),
            step=0.25,
            key="proximity_radius_slider",
        )

    with col2:
        start_hour, end_hour = st.slider(
            "Time of day",
            min_value=0,
            max_value=23,
            value=(0, 23),
            key="proximity_time_range",
        )

    # -------------------------------------------------------------
    # Crime filter — NIBRS ONLY
    # -------------------------------------------------------------

    st.markdown("#### Crime Filters")

    nibrs_options = get_filter_options(
        df,
        "nibrs_category",
    )

    nibrs_categories = st.multiselect(
        "NIBRS category",
        options=nibrs_options,
        key="proximity_nibrs_filter",
        help="Select one or more NIBRS categories to include.",
    )

    # -------------------------------------------------------------
    # Run search
    # -------------------------------------------------------------

    if st.button(
        "Search Nearby Incidents",
        type="primary",
        use_container_width=True,
        disabled=location is None,
    ):

        with st.spinner("Searching for nearby incidents..."):

            results = search_nearby(
                df=df,
                search_lat=location["latitude"],
                search_lon=location["longitude"],
                radius=radius,
                start_date=start_date,
                end_date=end_date,
                crime_types=None,
                nibrs_categories=nibrs_categories or None,
                crime_against=None,
                start_hour=start_hour,
                end_hour=end_hour,
            )

            st.session_state["proximity_results"] = results

            st.session_state["proximity_radius"] = radius

            st.session_state["proximity_search_settings"] = {
                "start_date": start_date,
                "end_date": end_date,
                "start_hour": start_hour,
                "end_hour": end_hour,
                "radius": radius,
                "nibrs_categories": nibrs_categories,
                "latitude": location["latitude"],
                "longitude": location["longitude"],
            }

    # -------------------------------------------------------------
    # Results
    # -------------------------------------------------------------

    results = st.session_state["proximity_results"]

    if results is None:
        return

    settings = st.session_state["proximity_search_settings"]

    if settings is None:
        return

    st.divider()
    st.subheader("3. Search Results")

    if results.empty:
        st.warning(
            "No incidents found within the selected radius "
            "and search criteria."
        )
        return

    # -------------------------------------------------------------
    # Summary metrics
    # -------------------------------------------------------------

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Total Incidents",
            f"{len(results):,}",
        )

    with metric2:
        st.metric(
            "Search Radius",
            f"{settings['radius']:.2f} miles",
        )

    with metric3:
        st.metric(
            "NIBRS Categories",
            len(settings["nibrs_categories"])
            if settings["nibrs_categories"]
            else "All",
        )

    st.caption(
        f"Search period: {settings['start_date']} to "
        f"{settings['end_date']} | "
        f"Hours: {settings['start_hour']:02d}:00–"
        f"{settings['end_hour']:02d}:59"
    )

    # -------------------------------------------------------------
    # Results map
    # -------------------------------------------------------------

    st.markdown("#### Incidents Within Search Radius")

    st.caption(
        "Red markers represent individual incidents. "
        "The blue circle represents your selected search radius."
    )

    results_deck = build_deck(
        search_lat=settings["latitude"],
        search_lon=settings["longitude"],
        radius=settings["radius"],
        results=results,
        picker=False,
    )

    st.pydeck_chart(
        results_deck,
        height=620,
        use_container_width=True,
    )

    if len(results) > MAX_MAP_INCIDENTS:
        st.caption(
            f"Showing a sample of {MAX_MAP_INCIDENTS:,} incidents "
            f"on the map for performance. All {len(results):,} "
            "incidents are included in the results and download."
        )

    # -------------------------------------------------------------
    # Crime breakdown
    # -------------------------------------------------------------

    st.divider()
    st.subheader("4. Crime Breakdown")

    display_crime_breakdown(results)

    # -------------------------------------------------------------
    # Temporal analysis
    # -------------------------------------------------------------

    st.divider()
    st.subheader("5. Temporal Analysis")

    display_temporal_charts(results)

    # -------------------------------------------------------------
    # Incident table
    # -------------------------------------------------------------

    st.divider()
    st.subheader("6. Incident Details")

    preferred_columns = [
        "incident_id",
        "date",
        "hour",
        "incident_type",
        "nibrs_category",
        "nibrs_crime",
        "address",
        "beat",
        "division",
        "lat",
        "lon",
    ]

    display_columns = [
        column
        for column in preferred_columns
        if column in results.columns
    ]

    st.dataframe(
        results[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    # -------------------------------------------------------------
    # Download results
    # -------------------------------------------------------------

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Search Results (CSV)",
        data=csv,
        file_name="proximity_search_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
