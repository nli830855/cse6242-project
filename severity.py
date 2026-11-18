"""Per-incident severity score.

    Severity = (5 + sum of flags) x group weight / 2.7

Group weight: A = 3, B = 2, C = 1, blank = 0.
Flags: weapon, hate crime, gang related, drug related (0 or 1 each).
Max score is (5 + 4) x 3 / 2.7 = 10.
Incidents in EXCLUDED_CATEGORIES are dropped before scoring.
"""
import numpy as np
import pandas as pd

BASE = 5
NORMALIZER = 2.7
GROUP_WEIGHTS = {"A": 3, "B": 2, "C": 1}

# prep_data.py writes blanks as "Unknown"
BLANK_VALUES = {"", "UNKNOWN", "NAN"}

# nibrs_category values left out of severity entirely. Case-insensitive.
EXCLUDED_CATEGORIES = {"MISCELLANEOUS"}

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

FLAG_NAMES = list(FLAGS)
REQUIRED_COLUMNS = ["nibrs_group", "nibrs_category", *(col for col, _ in FLAGS.values())]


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


def add_severity(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"incidents.parquet is missing {missing}; rerun prep_data.py")

    excluded = {c.strip().upper() for c in EXCLUDED_CATEGORIES}
    df = df[~df["nibrs_category"].astype(str).str.strip().str.upper().isin(excluded)]
    df = df[df["date"] >= MIN_DATE]

    flags = {name: _flag(df[col], zeros) for name, (col, zeros) in FLAGS.items()}
    flag_sum = np.sum(list(flags.values()), axis=0)
    group = _lookup(df["nibrs_group"], _group_weight)
    severity = (BASE + flag_sum) * group / NORMALIZER

    return df.assign(
        **{name: values.astype("int8") for name, values in flags.items()},
        group_weight=group.astype("int8"),
        severity=severity.astype("float32"),
    )