"""One-off preprocessing: slim the raw 1.6 GB Dallas police incidents CSV down to a
small parquet file with only the columns the Streamlit app needs.

Usage:  python prep_data.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/Police_Incidents_20261005.csv")
OUT = Path("data/incidents.parquet")

# raw column name -> clean name
COLUMNS = {
    "Incident Number w/year": "incident_id",
    "Type of Incident": "incident_type",
    "Type  Location": "location_type",
    "Incident Address": "address",
    "Beat": "beat",
    "Division": "division",
    "Sector": "sector",
    "Council District": "council_district",
    "Date1 of Occurrence": "date",
    "Time1 of Occurrence": "time",
    "Victim Type": "victim_type",
    "Offense Status": "offense_status",
    "Weapon Used": "weapon",
    "NIBRS Crime": "nibrs_crime",
    "NIBRS Crime Category": "nibrs_category",
    "NIBRS Crime Against": "crime_against",
    "Zip Code": "zip_code",
    "Location1": "location",
}
CATEGORICAL = [
    "incident_type", "location_type", "beat", "division", "sector", "council_district",
    "victim_type", "offense_status", "weapon", "nibrs_crime", "nibrs_category",
    "crime_against", "zip_code",
]
# Rough Dallas bounding box, drops geocoding junk
LAT_RANGE, LON_RANGE = (32.5, 33.1), (-97.1, -96.4)


def clean(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.rename(columns=COLUMNS)
    # Location1 ends with "(lat, lon)"
    coords = chunk["location"].str.extract(r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)\s*$")
    chunk["lat"] = pd.to_numeric(coords[0], errors="coerce").astype("float32")
    chunk["lon"] = pd.to_numeric(coords[1], errors="coerce").astype("float32")
    chunk = chunk.drop(columns="location")
    chunk = chunk[chunk["lat"].between(*LAT_RANGE) & chunk["lon"].between(*LON_RANGE)].copy()

    chunk["date"] = pd.to_datetime(chunk["date"].str[:10], errors="coerce")
    chunk["hour"] = pd.to_numeric(chunk["time"].str[:2], errors="coerce").astype("Int8")
    chunk = chunk.drop(columns="time")
    chunk["division"] = chunk["division"].str.upper().str.strip()
    return chunk


def main() -> None:
    parts, raw_rows = [], 0
    reader = pd.read_csv(RAW, usecols=list(COLUMNS), dtype=str, chunksize=250_000)
    for i, chunk in enumerate(reader):
        raw_rows += len(chunk)
        parts.append(clean(chunk))
        print(f"chunk {i}: {raw_rows:,} rows read")

    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["date"])
    df["year"] = df["date"].dt.year.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    df["day_of_week"] = df["date"].dt.day_name()
    for col in CATEGORICAL + ["day_of_week"]:
        df[col] = df[col].fillna("Unknown").astype("category")

    df.to_parquet(OUT, index=False)
    print(f"kept {len(df):,} of {raw_rows:,} rows -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
