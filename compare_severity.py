from pathlib import Path

import numpy as np
import pandas as pd

from severity import add_severity

DATA = Path("data/incidents.parquet")
OLD_BASE = 5
OLD_NORMALIZER = 2.7
OLD_GROUP_WEIGHTS = {"A": 3, "B": 2, "C": 1}

OLD_WEAPON_ZERO_VALUES = {"", "UNKNOWN", "NAN", "NONE (MUTUALLY EXCLUSIVE)"}
FLAG_COLUMNS = ["weapon_flag", "hate_crime_flag", "gang_flag", "drug_flag"]


def category_lookup(col: pd.Series, mapping: dict[str, float]) -> np.ndarray:
    values = col.astype("string").fillna("").str.strip().str.upper()
    unexpected = sorted(set(values.unique()) - set(mapping))

    if unexpected:
        raise ValueError(f"Unexpected values in {col.name}: {unexpected}")

    return values.map(mapping).to_numpy(dtype="float32")


def old_weapon_flag(col: pd.Series) -> np.ndarray:
    values = col.astype("string").fillna("").str.strip().str.upper()
    return (~values.isin(OLD_WEAPON_ZERO_VALUES)).to_numpy(dtype="int8")


def old_boolean_flag(col: pd.Series) -> np.ndarray:
    if not pd.api.types.is_bool_dtype(col):
        raise TypeError(f"{col.name} must be boolean, got {col.dtype}")

    return col.fillna(False).to_numpy(dtype="int8")


def add_old_severity(df: pd.DataFrame) -> pd.DataFrame:
    group = category_lookup(
        df["nibrs_group"],
        {
            "A": OLD_GROUP_WEIGHTS["A"],
            "B": OLD_GROUP_WEIGHTS["B"],
            "C": OLD_GROUP_WEIGHTS["C"],
            "": 0,
            "UNKNOWN": 0,
            "NAN": 0,
        },
    )

    flags = (
        old_weapon_flag(df["weapon"])
        + old_boolean_flag(df["hate_crime"])
        + old_boolean_flag(df["gang_related"])
        + old_boolean_flag(df["drug_related"])
    )

    severity = (OLD_BASE + flags) * group / OLD_NORMALIZER
    return df.assign(old_severity=severity.astype("float32"))


def summarize(series: pd.Series) -> dict[str, float]:
    q10, q25, median, q75, q90 = series.quantile([0.10, 0.25, 0.50, 0.75, 0.90])

    return {
        "Mean": series.mean(),
        "Std Dev": series.std(),
        "CV": series.std() / series.mean() if series.mean() else np.nan,
        "P10": q10,
        "P25": q25,
        "Median": median,
        "P75": q75,
        "P90": q90,
        "IQR": q75 - q25,
        "P90-P10": q90 - q10,
        "Minimum": series.min(),
        "Maximum": series.max(),
    }


def comparison_table(old: pd.Series, current: pd.Series) -> pd.DataFrame:
    result = pd.DataFrame({
        "Initial Formula": summarize(old),
        "Current Formula": summarize(current),
    })

    denominator = result["Initial Formula"].replace(0, np.nan)
    result["Change"] = result["Current Formula"] - result["Initial Formula"]
    result["Change %"] = result["Change"] / denominator * 100

    return result


def main() -> None:
    raw = pd.read_parquet(DATA)

    current = add_severity(raw).copy()
    initial = add_old_severity(current)

    if not initial.index.equals(current.index):
        raise ValueError("Initial and current scores are not aligned to the same incidents")

    comparison = comparison_table(initial["old_severity"], current["severity"])

    monthly = pd.DataFrame({
        "month": current["date"].dt.to_period("M"),
        "Initial Formula": initial["old_severity"],
        "Current Formula": current["severity"],
    }).groupby("month").mean()

    monthly_comparison = comparison_table(
        monthly["Initial Formula"],
        monthly["Current Formula"],
    )

    print("\nINCIDENT-LEVEL SCORE COMPARISON")
    print(comparison.to_string(
        formatters={
            "Initial Formula": "{:.3f}".format,
            "Current Formula": "{:.3f}".format,
            "Change": "{:+.3f}".format,
            "Change %": "{:+.1f}%".format,
        }
    ))

    print("\nMONTHLY AVERAGE COMPARISON")
    print(monthly_comparison.to_string(
        formatters={
            "Initial Formula": "{:.3f}".format,
            "Current Formula": "{:.3f}".format,
            "Change": "{:+.3f}".format,
            "Change %": "{:+.1f}%".format,
        }
    ))

    print("\nDISPERSION SUMMARY")
    print(
        f"Incident standard deviation: "
        f"{comparison.loc['Std Dev', 'Initial Formula']:.3f} -> "
        f"{comparison.loc['Std Dev', 'Current Formula']:.3f} "
        f"({comparison.loc['Std Dev', 'Change %']:+.1f}%)"
    )
    print(
        f"Incident coefficient of variation: "
        f"{comparison.loc['CV', 'Initial Formula']:.3f} -> "
        f"{comparison.loc['CV', 'Current Formula']:.3f} "
        f"({comparison.loc['CV', 'Change %']:+.1f}%)"
    )
    print(
        f"Incident P90-P10 spread: "
        f"{comparison.loc['P90-P10', 'Initial Formula']:.3f} -> "
        f"{comparison.loc['P90-P10', 'Current Formula']:.3f} "
        f"({comparison.loc['P90-P10', 'Change %']:+.1f}%)"
    )
    print(
        f"Monthly-average standard deviation: "
        f"{monthly_comparison.loc['Std Dev', 'Initial Formula']:.3f} -> "
        f"{monthly_comparison.loc['Std Dev', 'Current Formula']:.3f} "
        f"({monthly_comparison.loc['Std Dev', 'Change %']:+.1f}%)"
    )


if __name__ == "__main__":
    main()