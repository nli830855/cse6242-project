"""Per-incident severity score.

    Severity = (BASE + weighted flags + crime against adder) x group weight / normalizer

Group weight: A = 10, B = 3, C = 1, blank = 0.
Flags: weapon, hate crime, gang related, drug related (0 or 1 each, times FLAG_WEIGHTS).
Crime against: Person = 10, Society = 3, Property = 1, Person/Property/Society = 1,
Miscellaneous = 0, blank = 0.
Normalizer scales the highest possible score to 10.
Incidents in EXCLUDED_CATEGORIES or before MIN_DATE are dropped before scoring.
"""
import numpy as np
import pandas as pd

BASE = 2
MAX_SCORE = 25
GROUP_WEIGHTS = {"A": 10, "B": 3, "C": 1}
CRIME_AGAINST_ADDERS = {
    "PERSON": 10,
    "SOCIETY": 3,
    "PROPERTY": 3,
    "PERSON, PROPERTY, OR SOCIETY": 1,
    "MISCELLANEOUS": 0,
}

# prep_data.py writes blanks as "Unknown"
BLANK_VALUES = {"", "UNKNOWN", "NAN"}

# nibrs_category values left out of severity entirely. Case-insensitive.
EXCLUDED_CATEGORIES = {"Miscellaneous"}

# NIBRS fields are effectively empty before 2018
MIN_DATE = pd.Timestamp("2018-01-01")

# flag -> (column, values that score 0). Blank always scores 0. Case-insensitive.
# hate_crime / gang_related / drug_related are True/False/<NA> from prep_data.py:
# True scores 1, False and <NA> score 0.
FLAGS = {
    "weapon_flag": ("weapon", {"None (Mutually Exclusive)", "Unknown"}),
    "hate_crime_flag": ("hate_crime", set()),
    "gang_flag": ("gang_related", set()),
    "drug_flag": ("drug_related", set()),
}

# points each flag adds to the score when set
FLAG_WEIGHTS = {
    "weapon_flag": 10,
    "hate_crime_flag": 3,
    "gang_flag": 1,
    "drug_flag": 3,
}

FLAG_NAMES = list(FLAGS)
REQUIRED_COLUMNS = [
    "nibrs_group", "nibrs_category", "crime_against", "date",
    *(col for col, _ in FLAGS.values()),
]

# Highest possible raw score -> MAX_SCORE
NORMALIZER = (
    (BASE + sum(FLAG_WEIGHTS.values()) + max(CRIME_AGAINST_ADDERS.values()))
    * max(GROUP_WEIGHTS.values())
    / MAX_SCORE
)


def _lookup(col: pd.Series, rule) -> np.ndarray:
    # Score each category once, then map back to rows by code
    codes = col.cat.codes.to_numpy()
    if (codes < 0).any():
        raise ValueError(f"{col.name} has NaN values; rerun prep_data.py")
    table = np.array([rule(str(c).strip().upper()) for c in col.cat.categories], dtype="float32")
    return table[codes]


def _flag(col: pd.Series, zero_values: set[str]) -> np.ndarray:
    if pd.api.types.is_bool_dtype(col):
        return col.fillna(False).to_numpy(dtype="float32")
    zeros = BLANK_VALUES | {v.strip().upper() for v in zero_values}
    return _lookup(col, lambda value: 0.0 if value in zeros else 1.0)


def _group_weight(value: str) -> float:
    if value in BLANK_VALUES:
        return 0.0
    if value not in GROUP_WEIGHTS:
        raise ValueError(f"Unexpected nibrs_group value: {value!r}")
    return GROUP_WEIGHTS[value]


def _crime_against_adder(value: str) -> float:
    if value in BLANK_VALUES:
        return 0.0
    if value not in CRIME_AGAINST_ADDERS:
        raise ValueError(f"Unexpected crime_against value: {value!r}")
    return CRIME_AGAINST_ADDERS[value]


def add_severity(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"incidents.parquet is missing {missing}; rerun prep_data.py")

    excluded = {c.strip().upper() for c in EXCLUDED_CATEGORIES}
    df = df[~df["nibrs_category"].astype(str).str.strip().str.upper().isin(excluded)]
    df = df[df["date"] >= MIN_DATE]

    flags = {name: _flag(df[col], zeros) for name, (col, zeros) in FLAGS.items()}
    flag_sum = np.sum([flags[name] * FLAG_WEIGHTS[name] for name in FLAGS], axis=0)
    against = _lookup(df["crime_against"], _crime_against_adder)
    group = _lookup(df["nibrs_group"], _group_weight)
    severity = (BASE + flag_sum + against) * group / NORMALIZER

    return df.assign(
        **{name: values.astype("int8") for name, values in flags.items()},
        crime_against_adder=against.astype("int8"),
        group_weight=group.astype("int8"),
        severity=severity.astype("float32"),
    )