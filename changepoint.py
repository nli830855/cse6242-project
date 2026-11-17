"""Change point detection on an area's monthly severity trend.

    1. Aggregate incidents to one weighted-average severity score per
       area per calendar month (same `severity` column as severity.py).
    2. STL decomposition (statsmodels) splits that monthly series into
       trend + seasonal + residual, so a normal seasonal swing isn't
       mistaken for a real change.
    3. PELT (ruptures), with a mean-shift cost, finds the points where
       the seasonally-adjusted series' average level actually shifts,
       penalizing extra change points so it doesn't just split on noise.
    4. Each change point is labeled "increase" or "decrease" by
       comparing the segment average before it to the one after.

A month with zero incidents in the area gets severity 0 (nothing
happened, not missing data) so the series stays evenly spaced, which
both STL and PELT require.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from ruptures import Pelt
from statsmodels.tsa.seasonal import STL

SEASONAL_PERIOD = 12  # months per year
MIN_MONTHS = 2 * SEASONAL_PERIOD  # STL needs at least two full cycles
# The README's "complete from June 2014" refers to geocoding/date coverage, not
# NIBRS classification: nibrs_group is blank for ~99.9% of records before 2017-01
# (Dallas PD apparently didn't start recording it until then) and ~0% blank from
# 2017-01 onward. A blank nibrs_group scores severity 0 in severity.py, so any
# month before 2017 reads as "almost no severity" regardless of actual incident
# volume - that's a data artifact, not a real trend. Clip to where severity is
# actually meaningful.
COVERAGE_START = pd.Timestamp("2017-01-01")


@dataclass
class ChangepointResult:
    series: pd.DataFrame  # index=month (Timestamp), columns: observed, trend, seasonal, resid
    changepoints: pd.DataFrame  # columns: month, direction, before_avg, after_avg, delta


def monthly_severity(sev: pd.DataFrame, area_col: str, area: str) -> pd.Series:
    """Mean severity per calendar month for one area, zero-filled where no incidents occurred."""
    rows = sev[sev[area_col].astype(str) == str(area)]
    rows = rows[rows["date"] >= COVERAGE_START]
    monthly = rows.groupby(rows["date"].dt.to_period("M"))["severity"].mean()

    full_range = pd.period_range(COVERAGE_START.to_period("M"), sev["date"].max().to_period("M"), freq="M")
    monthly = monthly.reindex(full_range, fill_value=0.0)
    monthly.index = monthly.index.to_timestamp()
    monthly.name = "severity"
    return monthly


def detect_changepoints(monthly: pd.Series, penalty: float, min_size: int) -> ChangepointResult:
    """Run STL + PELT on one area's monthly severity series.

    penalty: beta in the PELT cost; higher = fewer, more conservative change points.
    min_size: minimum months between change points, so a 1-2 month blip can't count.
    """
    if len(monthly) < MIN_MONTHS:
        raise ValueError(
            f"Need at least {MIN_MONTHS} months of data to decompose a yearly season; "
            f"this area only has {len(monthly)}."
        )

    stl = STL(monthly, period=SEASONAL_PERIOD, robust=True).fit()
    adjusted = stl.trend + stl.resid  # seasonally adjusted = observed minus the seasonal component

    algo = Pelt(model="l2", min_size=min_size, jump=1).fit(adjusted.to_numpy().reshape(-1, 1))
    # ruptures' breakpoints mark the END of each segment (exclusive), last one == len(series)
    breakpoints = [b for b in algo.predict(pen=penalty) if b < len(adjusted)]

    bounds = [0, *breakpoints, len(adjusted)]
    segment_means = [adjusted.iloc[a:b].mean() for a, b in zip(bounds[:-1], bounds[1:])]

    rows = []
    for i, cp in enumerate(breakpoints):
        before, after = segment_means[i], segment_means[i + 1]
        rows.append({
            "month": monthly.index[cp],
            "direction": "increase" if after > before else "decrease",
            "before_avg": before,
            "after_avg": after,
            "delta": after - before,
        })
    changepoints = pd.DataFrame(rows, columns=["month", "direction", "before_avg", "after_avg", "delta"])

    series = pd.DataFrame({
        "observed": monthly,
        "trend": stl.trend,
        "seasonal": stl.seasonal,
        "resid": stl.resid,
    })
    return ChangepointResult(series=series, changepoints=changepoints)
