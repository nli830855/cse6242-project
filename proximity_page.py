
"""
Proximity page.

Called from app.py with the full incidents dataframe:
    proximity_page.render(df)

Uses standard Streamlit + PyDeck.
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from proximity import search_nearby

import requests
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

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["lat"] = pd.to_numeric(data["lat"], errors="coerce")
    data["lon"] = pd.to_numeric(data["lon"], errors="coerce")

    # Keep incidents from January 1, 2024 onward
    data = data[data["date"] >= "2024-01-01"]

    data = data.dropna(subset=["lat", "lon", "date"])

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


#_-----------------------------------------------------------------
# Geocoding Functions
#  ------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def geocode_address(address):
    """Convert a street address into latitude and longitude."""

    url = "https://nominatim.openstreetmap.org/search"

    params = {
        "q": address,
        "format": "json",
        "limit": 1,
        "viewbox": f"{LON_MIN},{LAT_MAX},{LON_MAX},{LAT_MIN}",
        "bounded": 1
    }

    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": "DallasCrimeAnalysis/1.0"},
        timeout=10
    )

    response.raise_for_status()
    results = response.json()

    if not results:
        return None

    return float(results[0]["lat"]), float(results[0]["lon"])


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
    # 1. FILTERS
    # --------------------------------------------------------------

    st.subheader("1. Filter Search Results")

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
        selected_minutes = st.slider(
            "Time of Day (00:00–23:59)",
            min_value=0,
            max_value=1439,
            value=(0, 1439),
        )

        start_time = f"{selected_minutes[0] // 60:02d}:{selected_minutes[0] % 60:02d}"
        end_time = f"{selected_minutes[1] // 60:02d}:{selected_minutes[1] % 60:02d}"

        st.caption(f"Selected: {start_time} – {end_time}")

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
    # 2. SEARCH LOCATION
    # --------------------------------------------------------------

    st.subheader("2. Select Search Location")

    col1, col2 = st.columns([2, 1])

    with col1:
        address = st.text_input(
            "Enter Dallas Address",
            placeholder="e.g. 1500 Marilla St, Dallas, TX"
        )

    with col2:
        radius = st.slider(
            "Search Radius (miles)",
            min_value=0.25,
            max_value=5.0,
            value=DEFAULT_RADIUS,
            step=0.25
        )

    # Default search location
    search_lat = DALLAS["latitude"]
    search_lon = DALLAS["longitude"]

    if address:
        try:
            location = geocode_address(address)

            if location is None:
                st.warning("Address not found. Please try another address.")
            else:
                search_lat, search_lon = location

                st.success(
                    f"Location found: {search_lat:.5f}, {search_lon:.5f}"
                )

        except requests.RequestException:
            st.error("Unable to retrieve address. Please try again.")

    st.caption(
        f"Search center: {search_lat:.5f}, {search_lon:.5f} "
        f"| Radius: {radius:.2f} miles"
    )

    # --------------------------------------------------------------
    # 3. RESULTS MAP
    # --------------------------------------------------------------

    # Run the proximity search before displaying results.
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

    st.subheader("3. Incidents Within Search Radius")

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
    # 4. SEARCH
    # --------------------------------------------------------------

    # Search is performed above so results are available for the map.

    # --------------------------------------------------------------
    # 4. SUMMARY METRICS
    # --------------------------------------------------------------

    st.divider()
    st.subheader("4. Search Results")

    total = len(results)

    if total > 0 and "distance_miles" in results.columns:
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
    # 5. CRIME BREAKDOWN
    # --------------------------------------------------------------

    if not results.empty:

        st.subheader("5. Crime Breakdown")

        if "nibrs_category" in results.columns:
            crime_counts = (
                results["nibrs_category"]
                .fillna("Unknown")
                .value_counts()
                .rename_axis("NIBRS Category")
                .reset_index(name="Incidents")
                .sort_values("Incidents", ascending=False)
            )

            chart = (
                alt.Chart(crime_counts)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Incidents:Q",
                        title="Number of Incidents"
                    ),
                    y=alt.Y(
                        "NIBRS Category:N",
                        sort="-x",
                        title="NIBRS Category"
                    ),
                    tooltip=["NIBRS Category", "Incidents"]
                )
                .properties(height=600)
            )

            st.altair_chart(chart, use_container_width=True)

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



    # --------------------------------------------------------------
    # 6. SEVERITY TREND
    # --------------------------------------------------------------

    if not results.empty:
        render_severity_trend(results)


# ------------------------------------------------------------------
# SEVERITY TREND
# ------------------------------------------------------------------

import altair as alt
import numpy as np

from severity import add_severity

# (label, months back from the latest month; None = whole period)
TREND_WINDOWS = [("Last 6 months", 6), ("Last 12 months", 12), ("Full period", None)]
TREND_THRESHOLD_PCT = 0.5  # %/month; anything inside +/- this is Stable
TREND_MIN_MONTHS = 3
TREND_STYLES = {
    "Improving": ("#16a34a", "▼"),
    "Stable": ("#ca8a04", "▶"),
    "Worsening": ("#dc2626", "▲"),
}


def monthly_severity(results):
    sev = add_severity(results)
    return sev.groupby(sev["date"].dt.to_period("M"))["severity"].mean()


def trend_pct(monthly, months):
    """Straight-line slope of monthly avg severity, as % of the window average per month."""
    if months is not None:
        monthly = monthly[monthly.index > monthly.index.max() - months]
    if len(monthly) < TREND_MIN_MONTHS:
        return None
    x = monthly.index.year * 12 + monthly.index.month
    slope = np.polyfit(x, monthly.to_numpy(), 1)[0]
    return slope / monthly.mean() * 100


def trend_status(pct):
    if pct <= -TREND_THRESHOLD_PCT:
        return "Improving"
    if pct >= TREND_THRESHOLD_PCT:
        return "Worsening"
    return "Stable"


def trend_box(col, label, pct):
    box = "border:1px solid #e5e7eb;border-radius:8px;padding:12px;text-align:center"
    if pct is None:
        col.markdown(
            f'<div style="{box}"><div>{label}</div>'
            f'<div style="color:#6b7280;padding:18px 0">Not enough months</div></div>',
            unsafe_allow_html=True,
        )
        return
    status = trend_status(pct)
    color, arrow = TREND_STYLES[status]
    col.markdown(
        f'<div style="{box}"><div>{label}</div>'
        f'<div style="font-size:2em;color:{color}">{arrow}</div>'
        f'<div style="font-size:1.4em;font-weight:600">{pct:+.1f}% / month</div>'
        f'<div style="color:{color}">{status}</div></div>',
        unsafe_allow_html=True,
    )


def render_severity_trend(results):
    st.subheader("6. Severity Trend")
    monthly = monthly_severity(results)

    chart_data = pd.DataFrame({
        "month": monthly.index.to_timestamp(),
        "avg_severity": monthly.to_numpy(),
    })
    chart = (
        alt.Chart(chart_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y")),
            y=alt.Y("avg_severity:Q", title="Avg severity (0-10)"),
            tooltip=[
                alt.Tooltip("month:T", title="Month", format="%b %Y"),
                alt.Tooltip("avg_severity:Q", title="Avg severity", format=".2f"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)

    cols = st.columns(len(TREND_WINDOWS))
    for col, (label, months) in zip(cols, TREND_WINDOWS):
        trend_box(col, label, trend_pct(monthly, months))

    st.caption(
        "Slope of a straight-line fit to monthly average severity, as a % of that window's average. "
        f"Below -{TREND_THRESHOLD_PCT:.1f}% per month = improving, above +{TREND_THRESHOLD_PCT:.1f}% = worsening."
    )
