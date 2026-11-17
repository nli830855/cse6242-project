
# proximity.py

import numpy as np
import pandas as pd

# haversine() - Calculate distance between two coordinates
# filter_by_date() - Filter incidents by date range
# filter_by_crime() - Filter incidents by crime category
# filter_by_radius() - Identify incidents within a specified distance
# search_nearby() - Combine filters into one proximity search
# get_crime_summary() - Calculate incident statistics
# get_temporal_summary() - Analyze incidents by day and hour


def haversine(lat1, lon1, lat2, lon2):
    """Calculate geographic distance in miles."""

    earth_radius = 3958.8

    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 2 * earth_radius * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )


def filter_by_date(df, start_date, end_date):
    """Filter incidents by an inclusive date range."""

    start_date = pd.Timestamp(start_date).normalize()
    end_date = pd.Timestamp(end_date).normalize()

    return df[
        (df["date"] >= start_date)
        & (df["date"] < end_date + pd.Timedelta(days=1))
    ].copy()


def filter_by_crime(
    df,
    crime_types=None,
    nibrs_categories=None,
    crime_against=None
):
    """Filter incidents by selected crime classifications."""

    results = df.copy()

    if crime_types:
        results = results[
            results["incident_type"].isin(crime_types)
        ]

    if nibrs_categories:
        results = results[
            results["nibrs_category"].isin(nibrs_categories)
        ]

    if crime_against:
        results = results[
            results["crime_against"].isin(crime_against)
        ]

    return results.copy()


def filter_by_radius(
    df,
    search_lat,
    search_lon,
    radius
):
    """Identify incidents within a specified radius in miles."""

    results = df.copy()

    if results.empty:
        results["distance_miles"] = pd.Series(dtype="float64")
        return results

    # Geographic bounding box to reduce distance calculations
    lat_delta = radius / 69.0

    cos_lat = max(
        abs(np.cos(np.radians(search_lat))),
        0.01
    )

    lon_delta = radius / (69.0 * cos_lat)

    results = results[
        results["lat"].between(
            search_lat - lat_delta,
            search_lat + lat_delta
        )
        & results["lon"].between(
            search_lon - lon_delta,
            search_lon + lon_delta
        )
    ].copy()

    if results.empty:
        results["distance_miles"] = pd.Series(dtype="float64")
        return results

    # Calculate exact geographic distance
    results["distance_miles"] = haversine(
        search_lat,
        search_lon,
        results["lat"].to_numpy(),
        results["lon"].to_numpy()
    )

    # Keep incidents within selected radius
    results = results[
        results["distance_miles"] <= radius
    ].copy()

    return results.sort_values(
        "distance_miles"
    ).reset_index(drop=True)


def search_nearby(
    df,
    search_lat,
    search_lon,
    radius,
    start_date,
    end_date,
    crime_types=None,
    nibrs_categories=None,
    crime_against=None,
    start_hour=0,
    end_hour=23
):
    """Combine date, crime, time, and radius filters."""

    if radius <= 0:
        raise ValueError("Radius must be greater than zero.")

    if not -90 <= search_lat <= 90:
        raise ValueError("Invalid latitude.")

    if not -180 <= search_lon <= 180:
        raise ValueError("Invalid longitude.")

    if not 0 <= start_hour <= 23 or not 0 <= end_hour <= 23:
        raise ValueError("Hours must be between 0 and 23.")

    if start_hour > end_hour:
        raise ValueError("Start hour cannot exceed end hour.")

    # Filter by date
    results = filter_by_date(
        df,
        start_date,
        end_date
    )

    # Filter by hour
    results = results[
        results["hour"].between(start_hour, end_hour)
    ].copy()

    # Filter by crime classification
    results = filter_by_crime(
        results,
        crime_types=crime_types,
        nibrs_categories=nibrs_categories,
        crime_against=crime_against
    )

    # Filter by geographic radius
    results = filter_by_radius(
        results,
        search_lat,
        search_lon,
        radius
    )

    return results


def get_crime_summary(results):
    """Summarize incidents by crime type."""

    if results.empty:
        return pd.DataFrame(
            columns=["incident_type", "count"]
        )

    return (
        results["incident_type"]
        .value_counts()
        .rename_axis("incident_type")
        .reset_index(name="count")
    )


def get_temporal_summary(results):
    """Summarize incidents by day of week and hour."""

    if results.empty:
        return {
            "by_hour": pd.DataFrame(
                columns=["hour", "count"]
            ),
            "by_day": pd.DataFrame(
                columns=["day_of_week", "count"]
            ),
            "by_date": pd.DataFrame(
                columns=["date", "count"]
            )
        }

    by_hour = (
        results["hour"]
        .value_counts()
        .sort_index()
        .rename_axis("hour")
        .reset_index(name="count")
    )

    by_day = (
        results["day_of_week"]
        .value_counts()
        .rename_axis("day_of_week")
        .reset_index(name="count")
    )

    by_date = (
        results.groupby(
            results["date"].dt.normalize()
        )
        .size()
        .rename("count")
        .reset_index()
    )

    return {
        "by_hour": by_hour,
        "by_day": by_day,
        "by_date": by_date
    }
