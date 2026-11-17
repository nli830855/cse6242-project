
"""
Proximity page.

Called from app.py with the full incidents dataframe:
    proximity_page.render(df)

Uses standard Streamlit + PyDeck.
No HTML, JavaScript, Folium, or Altair.
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from proximity import search_nearby


# ------------------------------------------------------------------
# DALLAS MAP SETTINGS
# ------------------------------------------------------------------

DALLAS = {
    "latitude": 32.80,
    "longitude": -96.78,
}

LAT_MIN = 32.55
LAT_MAX = 33.06
LON_MIN = -97.05
LON_MAX = -96.48

DEFAULT_RADIUS = 1.0

MAX_MAP_INCIDENTS = 2000
MAX_RESULT_POINTS = 5000


# ------------------------------------------------------------------
# DATA PREPARATION
# ------------------------------------------------------------------

def prepare_dallas_data(df):
    """Keep valid incident coordinates within the Dallas map bounds."""

    required = {"lat", "lon"}

    if not required.issubset(df.columns):
        st.error("The incidents dataframe must contain lat and lon columns.")
        return pd.DataFrame()

    data = df.copy()

    data["lat"] = pd.to_numeric(data["lat"], errors="coerce")
    data["lon"] = pd.to_numeric(data["lon"], errors="coerce")

    data = data.dropna(subset=["lat", "lon"])

    data = data[
        data["lat"].between(LAT_MIN, LAT_MAX)
        & data["lon"].between(LON_MIN, LON_MAX)
    ]

    return data


def map_sample(data, limit):
    """Limit the number of points rendered on the map."""

    if len(data) > limit:
        return data.sample(n=limit, random_state=42)

    return data


# ------------------------------------------------------------------
# MAP
# ------------------------------------------------------------------

def render_map(data, search_lat, search_lon, radius, height=620):
    """Render Dallas incidents, search radius, and selected location."""

    layers = []

    # Search radius
    radius_data = pd.DataFrame([{
        "lat": search_lat,
        "lon": search_lon,
    }])

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=radius_data,
            get_position="[lon, lat]",
            get_radius=radius * 1609.34,
            radius_units="meters",
            radius_min_pixels=2,
            radius_max_pixels=1000,
            get_fill_color=[220, 38, 38, 35],
            get_line_color=[220, 38, 38, 190],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=False,
        )
    )

    # Background Dallas incidents
    if not data.empty:
        background = map_sample(data, MAX_MAP_INCIDENTS)

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=background,
                get_position="[lon, lat]",
                get_radius=12,
                radius_min_pixels=2,
                radius_max_pixels=4,
                get_fill_color=[100, 116, 139, 100],
                pickable=True,
                auto_highlight=True,
            )
        )

    # Selected search center
    center_data = pd.DataFrame([{
        "lat": search_lat,
        "lon": search_lon,
        "label": "Search Center",
    }])

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=center_data,
            get_position="[lon, lat]",
            get_radius=85,
            radius_min_pixels=7,
            radius_max_pixels=12,
            get_fill_color=[37, 99, 235, 255],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            stroked=True,
            pickable=True,
        )
    )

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
            "text": "{label}\n{incident_type}\n{nibrs_category}"
        },
    )

    st.pydeck_chart(
        deck,
        use_container_width=True,
        height=height,
    )


def render_results_map(results, search_lat, search_lon, radius):
    """Render incidents returned by the proximity search."""

    layers = []

    # Search radius
    radius_data = pd.DataFrame([{
        "lat": search_lat,
        "lon": search_lon,
    }])

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=radius_data,
            get_position="[lon, lat]",
            get_radius=radius * 1609.34,
            radius_units="meters",
            radius_min_pixels=2,
            radius_max_pixels=1000,
            get_fill_color=[220, 38, 38, 35],
            get_line_color=[220, 38, 38, 190],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=False,
        )
    )

    if not results.empty:
        points = map_sample(results, MAX_RESULT_POINTS)

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=points,
                get_position="[lon, lat]",
                get_radius=30,
                radius_min_pixels=3,
                radius_max_pixels=7,
                get_fill_color=[220, 38, 38, 210],
                get_line_color=[255, 255, 255, 180],
                line_width_min_pixels=1,
                stroked=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    center_data = pd.DataFrame([{
        "lat": search_lat,
        "lon": search_lon,
        "label": "Search Center",
    }])

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=center_data,
            get_position="[lon, lat]",
            get_radius=85,
            radius_min_pixels=7,
            radius_max_pixels=12,
            get_fill_color=[37, 99, 235, 255],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            stroked=True,
            pickable=True,
        )
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=search_lat,
            longitude=search_lon,
            zoom=13,
            pitch=0,
            bearing=0,
        ),
        map_style="light",
        tooltip={
            "text": (
                "Incident: {incident_type}\n"
                "NIBRS: {nibrs_category}\n"
                "Distance: {distance_miles} miles"
            )
        },
    )

    st.pydeck_chart(
        deck,
        use_container_width=True,
        height=620,
    )


# ------------------------------------------------------------------
# MAIN PAGE
# ------------------------------------------------------------------

def render(df):

    st.title("Crime Proximity Analysis")

    st.caption(
        "Select a location in Dallas, choose a search radius, "
        "and identify reported incidents within that area."
    )

    data = prepare_dallas_data(df)

    if data.empty:
        st.warning("No incidents with valid coordinates were found in Dallas.")
        return

    # --------------------------------------------------------------
    # 1. SEARCH LOCATION
    # --------------------------------------------------------------

    st.subheader("1. Select Search Location")

    col1, col2, col3 = st.columns(3)

    with col1:
        search_lat = st.number_input(
            "Latitude",
            min_value=LAT_MIN,
            max_value=LAT_MAX,
            value=DALLAS["latitude"],
            step=0.001,
            format="%.5f",
        )

    with col2:
        search_lon = st.number_input(
            "Longitude",
            min_value=LON_MIN,
            max_value=LON_MAX,
            value=DALLAS["longitude"],
            step=0.001,
            format="%.5f",
        )

    with col3:
        radius = st.slider(
            "Search Radius (miles)",
            min_value=0.25,
            max_value=5.0,
            value=DEFAULT_RADIUS,
            step=0.25,
        )

    st.caption(
        f"Search center: {search_lat:.5f}, {search_lon:.5f} "
        f"| Radius: {radius:.2f} miles"
    )

    # --------------------------------------------------------------
    # 2. DALLAS MAP
    # --------------------------------------------------------------

    st.subheader("2. Dallas Incident Map")

    render_map(
        data=data,
        search_lat=search_lat,
        search_lon=search_lon,
        radius=radius,
    )

    st.caption(
        "Blue marker = search location | "
        "Red circle = search radius | "
        "Gray points = Dallas incidents"
    )

    # --------------------------------------------------------------
    # 3. FILTERS
    # --------------------------------------------------------------

    st.subheader("3. Filter Search Results")

    if "date" not in data.columns:
        st.error("The incidents dataframe must contain a date column.")
        return

    dates = pd.to_datetime(data["date"], errors="coerce").dropna()

    if dates.empty:
        st.error("No valid incident dates were found.")
        return

    min_date = dates.min().date()
    max_date = dates.max().date()

    date_col, time_col = st.columns(2)

    with date_col:
        selected_dates = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    with time_col:
        selected_hours = st.slider(
            "Time of Day",
            min_value=0,
            max_value=23,
            value=(0, 23),
            format="%d:00",
        )

    if not isinstance(selected_dates, (tuple, list)):
        start_date = selected_dates
        end_date = selected_dates
    elif len(selected_dates) == 1:
        start_date = selected_dates[0]
        end_date = selected_dates[0]
    else:
        start_date, end_date = selected_dates

    # NIBRS category filter only
    if "nibrs_category" in data.columns:
        nibrs_options = sorted(
            data["nibrs_category"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    else:
        nibrs_options = []

    selected_nibrs = st.multiselect(
        "NIBRS Crime Category",
        options=nibrs_options,
        default=[],
        help="Leave blank to include all NIBRS categories.",
    )

    # --------------------------------------------------------------
    # 4. SEARCH
    # --------------------------------------------------------------

    results = search_nearby(
        df=data,
        search_lat=search_lat,
        search_lon=search_lon,
        radius=radius,
        start_date=start_date,
        end_date=end_date,
        crime_types=None,
        nibrs_categories=selected_nibrs or None,
        crime_against=None,
        start_hour=selected_hours[0],
        end_hour=selected_hours[1],
    )

    if results is None:
        results = pd.DataFrame()

    # --------------------------------------------------------------
    # 5. SUMMARY METRICS
    # --------------------------------------------------------------

    st.divider()
    st.subheader("4. Search Results")

    total = len(results)

    if total > 0:
        avg_distance = results["distance_miles"].mean()
        closest_distance = results["distance_miles"].min()
    else:
        avg_distance = 0
        closest_distance = 0

    m1, m2, m3 = st.columns(3)

    m1.metric("Total Incidents", f"{total:,}")
    m2.metric("Average Distance", f"{avg_distance:.2f} mi")
    m3.metric("Closest Incident", f"{closest_distance:.2f} mi")

    # --------------------------------------------------------------
    # 6. RESULTS MAP
    # --------------------------------------------------------------

    st.subheader("5. Incidents Within Search Radius")

    if results.empty:
        st.info("No incidents matched the selected search criteria.")
    else:
        render_results_map(
            results=results,
            search_lat=search_lat,
            search_lon=search_lon,
            radius=radius,
        )

    # --------------------------------------------------------------
    # 7. CRIME BREAKDOWN
    # --------------------------------------------------------------

    if not results.empty:

        st.subheader("6. Crime Breakdown")

        if "nibrs_category" in results.columns:
            crime_counts = (
                results["nibrs_category"]
                .fillna("Unknown")
                .value_counts()
                .rename_axis("NIBRS Category")
                .reset_index(name="Incidents")
            )

            st.bar_chart(
                crime_counts.set_index("NIBRS Category")
            )

        # ----------------------------------------------------------
        # 8. TEMPORAL BREAKDOWN
        # ----------------------------------------------------------

        st.subheader("7. Temporal Breakdown")

        if "hour" in results.columns:
            hourly = results.copy()
            hourly["hour"] = pd.to_numeric(
                hourly["hour"], errors="coerce"
            )

            hourly = (
                hourly.dropna(subset=["hour"])
                .groupby("hour")
                .size()
                .reindex(range(24), fill_value=0)
            )

            st.caption("Incidents by Hour of Day")
            st.bar_chart(hourly)

        if "date" in results.columns:
            daily = results.copy()
            daily["date"] = pd.to_datetime(
                daily["date"], errors="coerce"
            )

            daily = (
                daily.dropna(subset=["date"])
                .groupby(daily["date"].dt.date)
                .size()
                .sort_index()
            )

            st.caption("Incidents by Date")
            st.line_chart(daily)

        # ----------------------------------------------------------
        # 9. INCIDENT TABLE
        # ----------------------------------------------------------

        st.subheader("8. Incident Details")

        preferred_columns = [
            "incident_id",
            "date",
            "hour",
            "incident_type",
            "nibrs_category",
            "nibrs_crime",
            "crime_against",
            "address",
            "distance_miles",
            "lat",
            "lon",
        ]

        display_columns = [
            column
            for column in preferred_columns
            if column in results.columns
        ]

        display_results = results[display_columns].copy()

        if "distance_miles" in display_results.columns:
            display_results["distance_miles"] = (
                display_results["distance_miles"].round(2)
            )

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------------
        # 10. CSV DOWNLOAD
        # ----------------------------------------------------------

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Search Results CSV",
            data=csv,
            file_name="dallas_proximity_results.csv",
            mime="text/csv",
        )
