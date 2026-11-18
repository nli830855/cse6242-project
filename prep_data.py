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
    "NIBRS Group": "nibrs_group",
    "Hate Crime": "hate_crime",
    "Gang Related Offense": "gang_related",
    "Drug Related Istevencident": "drug_related",  # sic: the raw header has this typo
    "Zip Code": "zip_code",
    "Location1": "location",
}
CATEGORICAL = [
    "incident_type", "location_type", "beat", "division", "sector", "council_district",
    "victim_type", "offense_status", "weapon", "nibrs_crime", "nibrs_category",
    "crime_against", "nibrs_group", "zip_code",
]
# Raw codes -> True/False. Anything else (blank, UNK, Unknown, stray codes) becomes <NA>.
# Gang Related Offense switched from "Yes" to "G" in 2018. "J" is undocumented, so it is left as <NA>.
INDICATORS = {
    "hate_crime": {"Yes": True, "No": False},
    "gang_related": {"Yes": True, "G": True, "No": False},
    "drug_related": {"Yes": True, "No": False},
}
# Rough Dallas bounding box, drops geocoding junk
LAT_RANGE, LON_RANGE = (32.5, 33.1), (-97.1, -96.4)

# A handful of records (all 2014-2015, pre-dating any real analysis window) have a
# zip_code that doesn't match their own lat/lon: the point falls squarely inside a
# different ZCTA polygon than the value on file (verified against Census TIGERweb
# ZCTA boundaries - see data/boundaries/zip_codes.geojson / boundaries.py), e.g.
# "4124 Oaklawn Ave" tagged 75014 (not a real ZIP) when it's actually in 75219.
ZIP_FIXES = {
    "178669-2014": "75202",  # 1205 Patterson St: was 75103 (a real ZIP, but for Canton, TX)
    "207882-2014": "75219",  # 4124 Oaklawn Ave: was 75014 (not a real ZIP)
    "205000-2014": "75228",  # 3029 Crest Ridge Dr: was 75288 (not a real ZIP)
    "801897-2022": "75252",  # 5995 Summerside Dr: was 75379 (not a real ZIP)
    "177113-2014": "75206",  # 3000 N Henderson Ave: was 76234 (a real ZIP, but for Sanger, TX)
}
# Same story for sector/beat: "4600 Samuell Blvd" was tagged sector 70/beat 7, which
# aren't codes Dallas PD uses (real sectors run 110-870). Unlike the ZIPs above, the
# point doesn't land inside any current beat polygon either (it's right at the edge
# of Dallas PD's own jurisdiction), so there's no confident replacement - just mark
# unknown rather than invent one.
SECTOR_BEAT_UNKNOWN = {"289934-2014"}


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
    for col, mapping in INDICATORS.items():
        chunk[col] = chunk[col].str.strip().map(mapping).astype("boolean")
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

    zip_mask = df["incident_id"].isin(ZIP_FIXES)
    df.loc[zip_mask, "zip_code"] = df.loc[zip_mask, "incident_id"].map(ZIP_FIXES)
    df.loc[df["incident_id"].isin(SECTOR_BEAT_UNKNOWN), ["sector", "beat"]] = "Unknown"

    df["year"] = df["date"].dt.year.astype("int16")
    df["month"] = df["date"].dt.month.astype("int8")
    df["day_of_week"] = df["date"].dt.day_name()
    for col in CATEGORICAL + ["day_of_week"]:
        df[col] = df[col].fillna("Unknown").astype("category")

    df.to_parquet(OUT, index=False)
    print(f"kept {len(df):,} of {raw_rows:,} rows -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
