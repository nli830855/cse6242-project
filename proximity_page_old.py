
"""
Proximity page.

Called from app.py with the full incidents dataframe:
    proximity_page.render(df)

Displays individual incident locations on a Dallas map.
Uses Streamlit, PyDeck, Pandas, and NumPy only.
"""

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from proximity import (
    search_nearby,
    get_crime_summary,
    get_temporal_summary,
)


# ---------------------------------------------------------------------
# MAP SETTINGS
# ---------------------------------------------------------------------

DALLAS = dict(latitude=32.80, longitude=-96.78)

LAT_MIN = 32.55
LAT_MAX = 33.06
LON_MIN = -97.05
LON_MAX = -96.48

DEFAULT_RADIUS = 1.0
MAX_MAP_INCIDENTS = 2000
MAX_SELECTABLE_POINTS = 5000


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


# ---------------------------------------------------------------------
# MAP BUILDER
# ---------------------------------------------------------------------

def build_deck(
    search_lat=None,
    search_lon=None,
    radius=1.0,
    results=None,
    candidates=None,
):
    """
    Build the Proximity map using the same Dallas view as Severity.

    Layers:
    - Blue transparent circle: search radius
    - Red points: individual incidents
    - Blue point: selected search location
    - Candidate points: selectable locations on the preview map
    """

    layers = []

    # --------------------------------------------------
    # 1. Search radius
    # --------------------------------------------------

    if search_lat is not None and search_lon is not None:

        radius_layer = pdk.Layer(
            "ScatterplotLayer",
            data=pd.DataFrame([{
                "lat": search_lat,
                "lon": search_lon,
                "radius_m": radius * 1609.34,
            }]),
            get_position="[lon, lat]",
            get_radius="radius_m",
            radius_units="meters",
            get_fill_color=[30, 100, 255, 45],
            get_line_color=[30, 100, 255, 180],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=False,
        )

        layers.append(radius_layer)

    # --------------------------------------------------
    # 2. Individual incident points
    # --------------------------------------------------

    if results is not None and not results.empty:

        incident_points = results.dropna(
            subset=["lat", "lon"]
        ).copy()

        if len(incident_points) > MAX_MAP_INCIDENTS:

            incident_points = incident_points.sample(
                MAX_MAP_INCIDENTS,
                random_state=42,
            )

        incident_layer = pdk.Layer(
            "ScatterplotLayer",
            data=incident_points,
            get_position="[lon, lat]",
            get_radius=65,
            radius_units="meters",
            get_fill_color=[220, 50, 50, 190],
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
        )

        layers.append(incident_layer)

    # --------------------------------------------------
    # 3. Selectable candidate locations (preview map)
    # --------------------------------------------------

    if candidates is not None and not candidates.empty:

        candidate_points = candidates.dropna(
            subset=["lat", "lon"]
        ).copy()

        if len(candidate_points) > MAX_SELECTABLE_POINTS:

            candidate_points = candidate_points.sample(
                MAX_SELECTABLE_POINTS,
                random_state=42,
            )

        candidate_layer = pdk.Layer(
            "ScatterplotLayer",
            id="search_candidates",
            data=candidate_points,
            get_position="[lon, lat]",
            get_radius=45,
            radius_units="meters",
            get_fill_color=[255, 255, 255, 170],
            get_line_color=[30, 100, 255, 220],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
            auto_highlight=True,
        )

        layers.append(candidate_layer)

    # --------------------------------------------------
    # 4. Selected search location
    # --------------------------------------------------

    if search_lat is not None and search_lon is not None:

        search_marker = pdk.Layer(
            "ScatterplotLayer",
            data=pd.DataFrame([{
                "lat": search_lat,
                "lon": search_lon,
            }]),
            get_position="[lon, lat]",
            get_radius=110,
            radius_units="meters",
            get_fill_color=[0, 100, 255, 255],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=3,
            stroked=True,
            filled=True,
            pickable=True,
        )

        layers.append(search_marker)

    # --------------------------------------------------
    # 5. Dallas map styling (matching Severity)
    # --------------------------------------------------

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            **DALLAS,
            zoom=10,
            pitch=45,
        ),
        tooltip={
            "text": "Latitude: {lat}\nLongitude: {lon}"
        },
    )


# ---------------------------------------------------------------------
# MAP SELECTION HANDLER
# ---------------------------------------------------------------------

def update_location_from_map(map_event):
    """
    Update the selected search location when an incident point
    is clicked on the map.
    """

    try:

        selection = map_event.selection
        objects = selection.get("objects", {})
        selected_points = objects.get("search_candidates", [])

        if not selected_points:
            return

        selected = selected_points[0]

        latitude = float(selected["lat"])
        longitude = float(selected["lon"])

        if (
            LAT_MIN <= latitude <= LAT_MAX
            and LON_MIN <= longitude <= LON_MAX
        ):

            st.session_state["proximity_latitude"] = latitude
            st.session_state["proximity_longitude"] = longitude

            # Update slider values before those widgets are created.
            st.session_state["proximity_latitude_slider"] = latitude
            st.session_state["proximity_longitude_slider"] = longitude

    except (AttributeError, KeyError, TypeError, ValueError):
        pass


# ---------------------------------------------------------------------
# CHART HELPERS
# ---------------------------------------------------------------------

def display_crime_breakdown(results):
    """Display a breakdown of incidents by incident type."""

    if results.empty:
        st.info("No crime breakdown available.")
        return

    crime_summary = get_crime_summary(results)

    if crime_summary is None or crime_summary.empty:
        st.info("No crime breakdown available.")
        return

    crime_summary = crime_summary.sort_values(
        "count",
        ascending=True,
    )

    st.bar_chart(
        crime_summary.set_index("incident_type")[["count"]],
        horizontal=True,
        use_container_width=True,
    )


def display_temporal_charts(results):
    """Display hourly, daily, and date-based incident trends."""

    if results.empty:
        return

    temporal = get_temporal_summary(results)

    if not temporal:
        st.info("No temporal information available.")
        return

    col1, col2 = st.columns(2)

    # -------------------------------------------------------------
    # Incidents by hour
    # -------------------------------------------------------------

    with col1:

        by_hour = temporal.get("by_hour")

        if by_hour is not None and not by_hour.empty:

            st.markdown("#### Incidents by Hour")

            hour_data = by_hour.copy()

            hour_data["hour"] = pd.to_numeric(
                hour_data["hour"],
                errors="coerce",
            )

            hour_data = hour_data.dropna(
                subset=["hour"]
            ).sort_values("hour")

            st.bar_chart(
                hour_data.set_index("hour")[["count"]],
                use_container_width=True,
            )

    # -------------------------------------------------------------
    # Incidents by day
    # -------------------------------------------------------------

    with col2:

        by_day = temporal.get("by_day")

        if by_day is not None and not by_day.empty:

            st.markdown("#### Incidents by Day")

            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]

            day_data = by_day.copy()

            if "day" in day_data.columns:

                day_data["day"] = pd.Categorical(
                    day_data["day"],
                    categories=day_order,
                    ordered=True,
                )

                day_data = day_data.sort_values("day")

                st.bar_chart(
                    day_data.set_index("day")[["count"]],
                    use_container_width=True,
                )

    # -------------------------------------------------------------
    # Incidents over time
    # -------------------------------------------------------------

    by_date = temporal.get("by_date")

    if by_date is not None and not by_date.empty:

        st.markdown("#### Incidents Over Time")

        date_data = by_date.copy()

        date_data["date"] = pd.to_datetime(
            date_data["date"],
            errors="coerce",
        )

        date_data = date_data.dropna(
            subset=["date"]
        ).sort_values("date")

        st.line_chart(
            date_data.set_index("date")[["count"]],
            use_container_width=True,
        )


# ---------------------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------------------

def render(df):

    st.title("Crime Proximity Analysis")

    st.markdown(
        """
        Select a location on the Dallas map, configure your search,
        and identify reported incidents within your selected radius.
        """
    )

    # -------------------------------------------------------------
    # Prepare dataframe
    # -------------------------------------------------------------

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

    df = df.copy()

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

    df = df[
        df["lat"].between(LAT_MIN, LAT_MAX)
        & df["lon"].between(LON_MIN, LON_MAX)
    ]

    if df.empty:

        st.warning(
            "No incidents with valid Dallas coordinates and dates."
        )

        return

    # -------------------------------------------------------------
    # Session state
    # -------------------------------------------------------------

    defaults = {
        "proximity_latitude": DALLAS["latitude"],
        "proximity_longitude": DALLAS["longitude"],
        "proximity_radius": DEFAULT_RADIUS,
        "proximity_results": None,
        "proximity_search_settings": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value

    # -------------------------------------------------------------
    # 1. SELECT SEARCH LOCATION — MAP FIRST
    # -------------------------------------------------------------

    st.subheader("1. Select Search Location")

    st.caption(
        "Click an incident point on the map to select that location. "
        "The blue marker shows your search center and the blue circle "
        "shows your search radius."
    )

    # Use the latest slider values if they already exist.
    preview_lat = st.session_state.get(
        "proximity_latitude_slider",
        st.session_state["proximity_latitude"],
    )

    preview_lon = st.session_state.get(
        "proximity_longitude_slider",
        st.session_state["proximity_longitude"],
    )

    preview_radius = st.session_state.get(
        "proximity_radius_slider",
        st.session_state["proximity_radius"],
    )

    preview_deck = build_deck(
        search_lat=preview_lat,
        search_lon=preview_lon,
        radius=preview_radius,
        candidates=df,
    )

    map_event = st.pydeck_chart(
        preview_deck,
        height=540,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-object",
        key="proximity_location_map",
    )

    # Read selected map point and update session state.
    update_location_from_map(map_event)

    # -------------------------------------------------------------
    # Coordinate controls as a fallback
    # -------------------------------------------------------------

    st.markdown("#### Selected Location")

    location_col1, location_col2 = st.columns(2)

    with location_col1:

        search_lat = st.slider(
            "Latitude",
            min_value=LAT_MIN,
            max_value=LAT_MAX,
            value=float(
                st.session_state.get(
                    "proximity_latitude_slider",
                    st.session_state["proximity_latitude"],
                )
            ),
            step=0.001,
            format="%.3f",
            key="proximity_latitude_slider",
        )

    with location_col2:

        search_lon = st.slider(
            "Longitude",
            min_value=LON_MIN,
            max_value=LON_MAX,
            value=float(
                st.session_state.get(
                    "proximity_longitude_slider",
                    st.session_state["proximity_longitude"],
                )
            ),
            step=0.001,
            format="%.3f",
            key="proximity_longitude_slider",
        )

    st.session_state["proximity_latitude"] = search_lat
    st.session_state["proximity_longitude"] = search_lon

    st.caption(
        f"Selected coordinates: {search_lat:.5f}, {search_lon:.5f}"
    )

    # -------------------------------------------------------------
    # 2. CONFIGURE SEARCH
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

    elif isinstance(date_range, (tuple, list)):

        start_date = date_range[0]
        end_date = date_range[0]

    else:

        start_date = date_range
        end_date = date_range

    col1, col2 = st.columns(2)

    with col1:

        radius = st.slider(
            "Search radius (miles)",
            min_value=0.25,
            max_value=5.0,
            value=float(
                st.session_state.get(
                    "proximity_radius_slider",
                    st.session_state["proximity_radius"],
                )
            ),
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

    st.session_state["proximity_radius"] = radius

    # -------------------------------------------------------------
    # 3. CRIME FILTERS — NIBRS ONLY
    # -------------------------------------------------------------

    st.divider()
    st.subheader("3. Crime Filters")

    nibrs_options = get_filter_options(
        df,
        "nibrs_category",
    )

    if not nibrs_options:

        st.warning(
            "No NIBRS categories were found in the dataset."
        )

    nibrs_categories = st.multiselect(
        "NIBRS category",
        options=nibrs_options,
        key="proximity_nibrs_filter",
        help=(
            "Select one or more NIBRS categories to include. "
            "Leave blank to include all categories."
        ),
    )

    # -------------------------------------------------------------
    # SEARCH BUTTON
    # -------------------------------------------------------------

    st.divider()

    if st.button(
        "Search Nearby Incidents",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner("Searching for nearby incidents..."):

            results = search_nearby(
                df=df,
                search_lat=search_lat,
                search_lon=search_lon,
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

            st.session_state["proximity_search_settings"] = {
                "start_date": start_date,
                "end_date": end_date,
                "start_hour": start_hour,
                "end_hour": end_hour,
                "radius": radius,
                "nibrs_categories": nibrs_categories,
                "latitude": search_lat,
                "longitude": search_lon,
            }

    # -------------------------------------------------------------
    # 4. SEARCH RESULTS
    # -------------------------------------------------------------

    results = st.session_state["proximity_results"]

    if results is None:
        return

    settings = st.session_state["proximity_search_settings"]

    if settings is None:
        return

    st.divider()
    st.subheader("4. Search Results")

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
        "The blue marker is your selected search location, "
        "and the blue circle represents the search radius."
    )

    results_deck = build_deck(
        search_lat=settings["latitude"],
        search_lon=settings["longitude"],
        radius=settings["radius"],
        results=results,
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
    st.subheader("5. Crime Breakdown")

    display_crime_breakdown(results)

    # -------------------------------------------------------------
    # Temporal analysis
    # -------------------------------------------------------------

    st.divider()
    st.subheader("6. Temporal Analysis")

    display_temporal_charts(results)

    # -------------------------------------------------------------
    # Incident table
    # -------------------------------------------------------------

    st.divider()
    st.subheader("7. Incident Details")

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
