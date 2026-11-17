
# proximity_page.py

import streamlit as st
import pandas as pd
import pydeck as pdk

from datetime import timedelta

from proximity import (
    search_nearby,
    get_crime_summary,
    get_temporal_summary,
)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def get_filter_options(df, column):
    """Get available filter options from a DataFrame column."""

    if column not in df.columns:
        return []

    return sorted(
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def format_distance(distance):
    """Format distance for display."""

    if distance is None:
        return "N/A"

    return f"{distance:.2f} mi"


# ---------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------

def display_proximity_map(
    results,
    search_lat,
    search_lon,
    radius,
):
    """Display search location, radius, and nearby incidents."""

    layers = []

    # Search radius circle
    radius_data = pd.DataFrame({
        "lat": [search_lat],
        "lon": [search_lon],
    })

    radius_layer = pdk.Layer(
        "ScatterplotLayer",
        data=radius_data,
        get_position="[lon, lat]",
        get_radius=radius * 1609.344,
        radius_units="meters",
        get_fill_color=[40, 120, 255, 35],
        get_line_color=[40, 120, 255, 220],
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=False,
    )

    layers.append(radius_layer)

    # Search center marker
    center_layer = pdk.Layer(
        "ScatterplotLayer",
        data=radius_data,
        get_position="[lon, lat]",
        get_radius=65,
        radius_units="meters",
        get_fill_color=[0, 90, 255, 255],
        get_line_color=[255, 255, 255, 255],
        line_width_min_pixels=2,
        pickable=True,
    )

    layers.append(center_layer)

    # Nearby incidents
    if not results.empty:

        incident_layer = pdk.Layer(
            "ScatterplotLayer",
            data=results,
            get_position="[lon, lat]",
            get_radius=30,
            radius_units="meters",
            get_fill_color=[220, 50, 50, 190],
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1,
            pickable=True,
            auto_highlight=True,
        )

        layers.append(incident_layer)

    # Map view
    view_state = pdk.ViewState(
        latitude=search_lat,
        longitude=search_lon,
        zoom=13,
        pitch=0,
        bearing=0,
    )

    tooltip = {
        "html": """
        <b>Incident:</b> {incident_type}<br/>
        <b>Date:</b> {date}<br/>
        <b>Hour:</b> {hour}:00<br/>
        <b>Distance:</b> {distance_miles} miles<br/>
        <b>Address:</b> {address}
        """,
        "style": {
            "backgroundColor": "steelblue",
            "color": "white",
        },
    }

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="light",
        tooltip=tooltip,
    )

    st.pydeck_chart(
        deck,
        use_container_width=True,
    )


# ---------------------------------------------------------------------
# Main proximity page
# ---------------------------------------------------------------------

def render(df):
    """Render the Proximity Analysis page."""

    st.title("Proximity Analysis")

    st.write(
        "Explore recorded Dallas police incidents around a "
        "selected location. Adjust the search radius, date range, "
        "time of day, and crime classifications."
    )

    if df.empty:
        st.warning("No incident data is available.")
        return

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce",
        )

    df = df.dropna(subset=["date", "lat", "lon"])

    if df.empty:
        st.warning("No incidents with valid dates and coordinates.")
        return

    # Available dataset date range
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    default_start = max(
        min_date,
        max_date - timedelta(days=30),
    )

    # Available filter choices
    incident_options = get_filter_options(
        df, "incident_type"
    )

    category_options = get_filter_options(
        df, "nibrs_category"
    )

    crime_against_options = get_filter_options(
        df, "crime_against"
    )

    # -------------------------------------------------------------
    # Search controls
    # -------------------------------------------------------------

    st.subheader("Search Parameters")

    with st.form("proximity_search_form"):

        st.markdown("#### Search Location")

        location_col1, location_col2 = st.columns(2)

        with location_col1:
            search_lat = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=32.7767,
                step=0.0001,
                format="%.6f",
                help="Enter the latitude of your search location.",
            )

        with location_col2:
            search_lon = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=-96.7970,
                step=0.0001,
                format="%.6f",
                help="Enter the longitude of your search location.",
            )

        st.caption(
            "The default coordinates are an example location "
            "in downtown Dallas."
        )

        st.divider()

        st.markdown("#### Geographic Range")

        radius = st.slider(
            "Search Radius (miles)",
            min_value=0.25,
            max_value=5.0,
            value=1.0,
            step=0.25,
        )

        st.divider()

        st.markdown("#### Date and Time")

        date_range = st.date_input(
            "Incident Date Range",
            value=(default_start, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        time_col1, time_col2 = st.columns(2)

        with time_col1:
            start_hour = st.slider(
                "Starting Hour",
                min_value=0,
                max_value=23,
                value=0,
                help="0 = midnight",
            )

        with time_col2:
            end_hour = st.slider(
                "Ending Hour",
                min_value=0,
                max_value=23,
                value=23,
                help="23 = 11 PM",
            )

        st.divider()

        st.markdown("#### Crime Filters")

        incident_types = st.multiselect(
            "Incident Type",
            options=incident_options,
            help="Leave blank to include all incident types.",
        )

        nibrs_categories = st.multiselect(
            "NIBRS Crime Category",
            options=category_options,
            help="Leave blank to include all NIBRS categories.",
        )

        crime_against = st.multiselect(
            "Crime Against",
            options=crime_against_options,
            help="Leave blank to include all crime classifications.",
        )

        submitted = st.form_submit_button(
            "Search Nearby Incidents",
            type="primary",
            use_container_width=True,
        )

    # -------------------------------------------------------------
    # Execute search
    # -------------------------------------------------------------

    if submitted:

        if len(date_range) != 2:
            st.error("Please select both a start date and end date.")

        elif date_range[0] > date_range[1]:
            st.error("Start date cannot be after end date.")

        elif start_hour > end_hour:
            st.error("Starting hour cannot be after ending hour.")

        else:

            with st.spinner("Searching nearby incidents..."):

                try:

                    results = search_nearby(
                        df=df,
                        search_lat=search_lat,
                        search_lon=search_lon,
                        radius=radius,
                        start_date=date_range[0],
                        end_date=date_range[1],
                        crime_types=incident_types or None,
                        nibrs_categories=nibrs_categories or None,
                        crime_against=crime_against or None,
                        start_hour=start_hour,
                        end_hour=end_hour,
                    )

                    # Save results so they remain visible
                    # when Streamlit reruns.
                    st.session_state["proximity_results"] = results

                    st.session_state["proximity_location"] = (
                        search_lat,
                        search_lon,
                    )

                    st.session_state["proximity_radius"] = radius

                    st.session_state["proximity_dates"] = date_range

                    st.session_state["proximity_hours"] = (
                        start_hour,
                        end_hour,
                    )

                except Exception as error:
                    st.error(f"Search failed: {error}")
                    return

    # -------------------------------------------------------------
    # Display results
    # -------------------------------------------------------------

    if "proximity_results" not in st.session_state:

        st.info(
            "Enter a search location and parameters above, "
            "then select Search Nearby Incidents."
        )

        return

    results = st.session_state["proximity_results"]

    search_lat, search_lon = st.session_state[
        "proximity_location"
    ]

    radius = st.session_state["proximity_radius"]

    date_range = st.session_state["proximity_dates"]

    start_hour, end_hour = st.session_state["proximity_hours"]

    st.divider()

    st.subheader("Search Results")

    st.caption(
        f"Search radius: {radius:.2f} miles | "
        f"Dates: {date_range[0]} to {date_range[1]} | "
        f"Hours: {start_hour}:00 to {end_hour}:00"
    )

    # -------------------------------------------------------------
    # Summary metrics
    # -------------------------------------------------------------

    total_incidents = len(results)

    if results.empty:

        st.warning(
            "No recorded incidents matched your search parameters."
        )

        display_proximity_map(
            results,
            search_lat,
            search_lon,
            radius,
        )

        return

    average_distance = results["distance_miles"].mean()

    closest_distance = results["distance_miles"].min()

    farthest_distance = results["distance_miles"].max()

    days_covered = results["date"].dt.normalize().nunique()

    incidents_per_day = (
        total_incidents / days_covered
        if days_covered
        else 0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Total Incidents",
        f"{total_incidents:,}",
    )

    metric2.metric(
        "Average Distance",
        format_distance(average_distance),
    )

    metric3.metric(
        "Closest Incident",
        format_distance(closest_distance),
    )

    metric4.metric(
        "Incidents / Day",
        f"{incidents_per_day:.1f}",
    )

    # -------------------------------------------------------------
    # Map
    # -------------------------------------------------------------

    st.subheader("Incident Map")

    st.caption(
        "Blue marker = selected location | "
        "Blue circle = search radius | "
        "Red markers = recorded incidents"
    )

    display_proximity_map(
        results,
        search_lat,
        search_lon,
        radius,
    )

    # -------------------------------------------------------------
    # Crime summaries
    # -------------------------------------------------------------

    st.divider()

    st.subheader("Crime Breakdown")

    crime_summary = get_crime_summary(results)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("**Most Common Incident Types**")

        st.bar_chart(
            crime_summary.set_index("incident_type"),
            horizontal=True,
        )

    with chart_col2:

        st.markdown("**NIBRS Crime Categories**")

        category_summary = (
            results["nibrs_category"]
            .astype(str)
            .value_counts()
            .rename_axis("nibrs_category")
            .reset_index(name="count")
        )

        st.bar_chart(
            category_summary.set_index("nibrs_category"),
            horizontal=True,
        )

    # -------------------------------------------------------------
    # Temporal summaries
    # -------------------------------------------------------------

    st.divider()

    st.subheader("Temporal Analysis")

    temporal = get_temporal_summary(results)

    temporal_col1, temporal_col2 = st.columns(2)

    with temporal_col1:

        st.markdown("**Incidents by Hour**")

        st.bar_chart(
            temporal["by_hour"].set_index("hour"),
        )

    with temporal_col2:

        st.markdown("**Incidents by Day of Week**")

        st.bar_chart(
            temporal["by_day"].set_index("day_of_week"),
            horizontal=True,
        )

    st.markdown("**Incidents Over Time**")

    st.line_chart(
        temporal["by_date"].set_index("date"),
    )

    # -------------------------------------------------------------
    # Incident table
    # -------------------------------------------------------------

    st.divider()

    st.subheader("Nearby Incident Records")

    st.caption(
        "Incidents are sorted by distance from the selected location."
    )

    display_columns = [
        "incident_id",
        "date",
        "hour",
        "incident_type",
        "nibrs_category",
        "crime_against",
        "address",
        "division",
        "beat",
        "distance_miles",
        "lat",
        "lon",
    ]

    # Only display columns available in the dataset
    display_columns = [
        column for column in display_columns
        if column in results.columns
    ]

    display_results = results[display_columns].copy()

    if "distance_miles" in display_results.columns:
        display_results["distance_miles"] = (
            display_results["distance_miles"].round(3)
        )

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
    )

    # -------------------------------------------------------------
    # CSV download
    # -------------------------------------------------------------

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Incident Results (CSV)",
        data=csv,
        file_name="dallas_proximity_incidents.csv",
        mime="text/csv",
        use_container_width=True,
    )
