
"""Proximity Analysis page.

Called from app.py with the full incidents dataframe.
Users click the Dallas map to select a search location.
"""

import folium
import pandas as pd
import streamlit as st
import altair as alt

from streamlit_folium import st_folium

from proximity import (
    search_nearby,
    get_crime_summary,
    get_temporal_summary,
)


# Match the Dallas center used by severity_page.py
DALLAS = dict(latitude=32.80, longitude=-96.78)
DEFAULT_RADIUS = 1.0


def get_filter_options(df: pd.DataFrame, column: str) -> list:
    """Return sorted, non-null filter options."""
    if column not in df.columns:
        return []

    return sorted(
        df[column].dropna().astype(str).unique().tolist()
    )


def build_map(
    search_lat=None,
    search_lon=None,
    radius=DEFAULT_RADIUS,
    results=None,
):
    """Build the clickable Dallas map with search radius and incident markers."""

    m = folium.Map(
        location=[DALLAS["latitude"], DALLAS["longitude"]],
        zoom_start=10,
        tiles="CartoDB positron",
        control_scale=True,
    )

    # Selected search location and radius
    if search_lat is not None and search_lon is not None:

        folium.Circle(
            location=[search_lat, search_lon],
            radius=radius * 1609.344,
            color="#2563eb",
            weight=2,
            fill=True,
            fill_color="#3b82f6",
            fill_opacity=0.15,
            tooltip=f"Search radius: {radius:.2f} miles",
        ).add_to(m)

        folium.Marker(
            location=[search_lat, search_lon],
            tooltip="Selected search location",
            popup="Search center",
            icon=folium.Icon(
                color="blue",
                icon="crosshairs",
                prefix="fa",
            ),
        ).add_to(m)

    # Matching incident markers
    if results is not None and not results.empty:

        # Limit displayed markers to keep the map responsive.
        map_results = results.head(2000)

        for _, incident in map_results.iterrows():

            popup_parts = []

            if "incident_type" in incident:
                popup_parts.append(
                    f"Incident: {incident['incident_type']}"
                )

            if "date" in incident:
                popup_parts.append(
                    f"Date: {incident['date']}"
                )

            if "distance_miles" in incident:
                popup_parts.append(
                    f"Distance: {incident['distance_miles']:.2f} miles"
                )

            if "address" in incident:
                popup_parts.append(
                    f"Address: {incident['address']}"
                )

            folium.CircleMarker(
                location=[incident["lat"], incident["lon"]],
                radius=4,
                color="#dc2626",
                fill=True,
                fill_color="#ef4444",
                fill_opacity=0.8,
                tooltip=" | ".join(popup_parts),
            ).add_to(m)

    return m


def render(df: pd.DataFrame) -> None:

    st.subheader("Crime proximity analysis")

    st.caption(
        "Click anywhere on the Dallas map to select a search location. "
        "Then choose your radius, date range, and time range."
    )

    # ---------------------------------------------------------
    # Prepare data
    # ---------------------------------------------------------

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date", "lat", "lon"])

    if df.empty:
        st.warning("No incidents with valid dates and coordinates.")
        return

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    default_start = max(
        min_date,
        max_date - pd.Timedelta(days=30),
    )

    # ---------------------------------------------------------
    # Search location map
    # ---------------------------------------------------------

    if "proximity_location" not in st.session_state:
        st.session_state["proximity_location"] = None

    if "proximity_results" not in st.session_state:
        st.session_state["proximity_results"] = None

    if "proximity_radius" not in st.session_state:
        st.session_state["proximity_radius"] = DEFAULT_RADIUS

    selected_location = st.session_state["proximity_location"]

    if selected_location is not None:
        search_lat, search_lon = selected_location
    else:
        search_lat, search_lon = None, None

    # Show the previous results on the map until a new search is run.
    previous_results = st.session_state["proximity_results"]

    map_object = build_map(
        search_lat=search_lat,
        search_lon=search_lon,
        radius=st.session_state["proximity_radius"],
        results=previous_results,
    )

    map_output = st_folium(
        map_object,
        width=None,
        height=620,
        returned_objects=["last_clicked"],
        key="proximity_dallas_map",
    )

    # Save the coordinates from the user's map click.
    clicked = map_output.get("last_clicked")

    if clicked is not None:
        new_location = (
            clicked["lat"],
            clicked["lng"],
        )

        if new_location != st.session_state["proximity_location"]:
            st.session_state["proximity_location"] = new_location
            st.session_state["proximity_results"] = None
            st.rerun()

    selected_location = st.session_state["proximity_location"]

    if selected_location is not None:
        search_lat, search_lon = selected_location

        st.success(
            f"Search location selected: "
            f"{search_lat:.5f}, {search_lon:.5f}"
        )
    else:
        st.info("Click the map to drop your search point.")

    # ---------------------------------------------------------
    # Search controls
    # ---------------------------------------------------------

    st.markdown("### Search parameters")

    c1, c2 = st.columns(2)

    radius = c1.slider(
        "Search radius (miles)",
        min_value=0.25,
        max_value=5.0,
        value=float(st.session_state["proximity_radius"]),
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

    st.markdown("### Crime filters")

    f1, f2, f3 = st.columns(3)

    incident_options = get_filter_options(df, "incident_type")
    nibrs_options = get_filter_options(df, "nibrs_category")
    against_options = get_filter_options(df, "crime_against")

    crime_types = f1.multiselect(
        "Incident type",
        incident_options,
    )

    nibrs_categories = f2.multiselect(
        "NIBRS category",
        nibrs_options,
    )

    crime_against = f3.multiselect(
        "Crime against",
        against_options,
    )

    # ---------------------------------------------------------
    # Execute search
    # ---------------------------------------------------------

    if st.button(
        "Search Nearby",
        type="primary",
        use_container_width=True,
    ):

        if selected_location is None:
            st.warning("Click the map to select a search location.")

        elif not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
            st.warning("Select both a start date and an end date.")

        else:
            search_lat, search_lon = selected_location

            with st.spinner("Searching nearby incidents..."):

                results = search_nearby(
                    df=df,
                    search_lat=search_lat,
                    search_lon=search_lon,
                    radius=radius,
                    start_date=date_range[0],
                    end_date=date_range[1],
                    crime_types=crime_types or None,
                    nibrs_categories=nibrs_categories or None,
                    crime_against=crime_against or None,
                    start_hour=hour_range[0],
                    end_hour=hour_range[1],
                )

                st.session_state["proximity_results"] = results

            st.rerun()

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------

    results = st.session_state["proximity_results"]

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

    # Summary metrics
    total = len(results)

    avg_distance = (
        results["distance_miles"].mean()
        if "distance_miles" in results.columns
        else 0
    )

    closest_distance = (
        results["distance_miles"].min()
        if "distance_miles" in results.columns
        else 0
    )

    days = max(
        1,
        (pd.to_datetime(date_range[1]) -
         pd.to_datetime(date_range[0])).days + 1,
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Incidents found", f"{total:,}")
    m2.metric("Average distance", f"{avg_distance:.2f} mi")
    m3.metric("Closest incident", f"{closest_distance:.2f} mi")
    m4.metric("Incidents per day", f"{total / days:.1f}")

    # ---------------------------------------------------------
    # Results map
    # ---------------------------------------------------------

    st.markdown("### Incident map")

    results_map = build_map(
        search_lat=selected_location[0],
        search_lon=selected_location[1],
        radius=radius,
        results=results,
    )

    st_folium(
        results_map,
        width=None,
        height=620,
        returned_objects=[],
        key="proximity_results_map",
    )

    # ---------------------------------------------------------
    # Crime breakdown
    # ---------------------------------------------------------

    st.markdown("### Crime breakdown")

    crime_summary = get_crime_summary(results)

    if not crime_summary.empty:

        crime_chart = (
            alt.Chart(crime_summary)
            .mark_bar()
            .encode(
                x=alt.X("count:Q", title="Incidents"),
                y=alt.Y(
                    "incident_type:N",
                    sort="-x",
                    title=None,
                ),
                tooltip=["incident_type", "count"],
            )
            .properties(height=300)
        )

        st.altair_chart(
            crime_chart,
            use_container_width=True,
        )

    # ---------------------------------------------------------
    # Temporal analysis
    # ---------------------------------------------------------

    st.markdown("### Temporal analysis")

    temporal = get_temporal_summary(results)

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

    # ---------------------------------------------------------
    # Incident table and download
    # ---------------------------------------------------------

    st.markdown("### Incident details")

    display_columns = [
        "incident_id",
        "incident_type",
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
        c for c in display_columns
        if c in results.columns
    ]

    st.dataframe(
        results[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download incident results (CSV)",
        data=csv,
        file_name="proximity_incidents.csv",
        mime="text/csv",
    )
