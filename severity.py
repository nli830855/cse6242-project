"""Per-incident severity score.

    Severity = (5 + sum of incident flags) x group weight / 2.7

Group weight: NIBRS Group A = 3, Group B = 2, Group C / no NIBRS group = 1.
Each incident flag is 0 or 1. With all four flags, the max score is (5 + 4) x 3 / 2.7 = 10.
"""
import numpy as np
import pandas as pd

BASE = 5
NORMALIZER = 2.7
GROUP_WEIGHTS = {"A": 3, "B": 2, "C": 1}
BLANK_GROUP_WEIGHT = 0
MISSING_COLUMN_WEIGHT = 1  # used only until nibrs_group is added in prep_data.py

# prep_data.py fills empty cells with "Unknown", so treat that as blank too
BLANK_VALUES = {"", "UNKNOWN", "NAN"}

# flag name -> (column in incidents.parquet, values that count as 0 for this flag)
# A flag is only used when its column exists, so adding a column in prep_data.py turns it on.
# Use set() for a flag with no zero values; {} would be an empty dict, not a set.
FLAGS = {
    "weapon_flag": ("weapon", {"None (Mutually Exclusive)", "Unknown"}),
    "hate_crime_flag": ("hate_crime", set()),
    "gang_flag": ("gang_related", set()),
    "drug_flag": ("drug_related", set()),
}


def _lookup(col: pd.Series, rule) -> np.ndarray:
    """Score each category once, then broadcast to rows via category codes (fast)."""
    table = np.array([rule(str(c).strip().upper()) for c in col.cat.categories], dtype="float32")
    return table[col.cat.codes.to_numpy()]


def _flag(col: pd.Series, zero_values: set[str]):
    """0/1 per row. True/False indicator columns: True = 1, False or <NA> (unknown) = 0."""
    if pd.api.types.is_bool_dtype(col):
        return col.fillna(False).to_numpy(dtype="float32")
    return _lookup(col, _flag_rule(zero_values))


def _flag_rule(zero_values: set[str]):
    """1 if the cell has a value, 0 if it's blank or listed in zero_values."""
    zeros = BLANK_VALUES | {v.upper() for v in zero_values}
    return lambda value: 0.0 if value in zeros else 1.0


def _group_weight(value: str) -> float:
    if value in BLANK_VALUES:
        return BLANK_GROUP_WEIGHT
    letter = value.replace("GROUP", "").strip()[:1]
    return GROUP_WEIGHTS.get(letter, BLANK_GROUP_WEIGHT)


def active_flags(df: pd.DataFrame) -> list[str]:
    return [name for name, (col, _) in FLAGS.items() if col in df.columns]


def add_severity(df: pd.DataFrame) -> pd.DataFrame:
    flags = {
        name: _flag(df[col], zeros)
        for name, (col, zeros) in FLAGS.items()
        if col in df.columns
    }
    flag_sum = np.sum(list(flags.values()), axis=0) if flags else np.zeros(len(df), dtype="float32")

    if "nibrs_group" in df.columns:
        group = _lookup(df["nibrs_group"], _group_weight)
    else:
        group = np.full(len(df), MISSING_COLUMN_WEIGHT, dtype="float32")

    severity = (BASE + flag_sum) * group / NORMALIZER
    return df.assign(
        **{name: values.astype("int8") for name, values in flags.items()},
        group_weight=group.astype("int8"),
        severity=severity.astype("float32"),
    )