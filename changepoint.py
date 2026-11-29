"""Change point detection on an area's monthly severity trend.

    1. Aggregate incidents to one weighted-average severity score per
       area per calendar month (same `severity` column as severity.py).
    2. STL decomposition (statsmodels) splits that monthly series into
       trend + seasonal + residual, so a normal seasonal swing isn't
       mistaken for a real change.
    3. PELT (ruptures), with a mean-shift cost, finds the points where
       the seasonally-adjusted series' average level actually shifts,
       penalizing extra change points so it doesn't just split on noise.
       The series is first divided by a robust noise estimate, so the
       penalty is in units of noise variance (comparable across areas).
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


def monthly_mean(rows: pd.DataFrame, start, end, col: str = "severity") -> pd.Series:
    """Mean of `col` per calendar month between start and end, zero-filled where no incidents occurred.

    Months before COVERAGE_START are dropped (severity isn't meaningful there).
    """
    first = max(pd.Timestamp(start), COVERAGE_START).to_period("M")
    last = pd.Timestamp(end).to_period("M")
    monthly = rows.groupby(rows["date"].dt.to_period("M"))[col].mean()
    monthly = monthly.reindex(pd.period_range(first, last, freq="M"), fill_value=0.0).fillna(0.0)
    monthly.index = monthly.index.to_timestamp()
    monthly.name = col
    return monthly


def monthly_severity(sev: pd.DataFrame, area_col: str, area: str, start=None, end=None) -> pd.Series:
    """Mean severity per calendar month for one area, zero-filled where no incidents occurred."""
    rows = sev[sev[area_col].astype(str) == str(area)]
    return monthly_mean(rows, start if start is not None else COVERAGE_START,
                        end if end is not None else sev["date"].max())


def noise_scale(values: np.ndarray) -> float:
    """Robust std of the month-to-month noise: MAD of first differences / (0.6745 * sqrt 2)."""
    diffs = np.diff(values)
    sigma = np.median(np.abs(diffs - np.median(diffs))) / 0.6745 / np.sqrt(2)
    if not np.isfinite(sigma) or sigma <= 1e-9:
        sigma = np.std(values)
    return float(sigma) if sigma > 1e-9 else 1.0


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

    # PELT's l2 cost is in squared units of the series, so a raw penalty means very different things for a
    # citywide series (std ~0.1) and a single beat (std ~0.4). Standardize by a robust noise estimate first
    # (MAD of month-to-month differences, which a level shift barely moves) so beta is in units of noise
    # variance and the same slider value behaves comparably for every area.
    z = adjusted.to_numpy() / noise_scale(adjusted.to_numpy())
    algo = Pelt(model="l2", min_size=min_size, jump=1).fit(z.reshape(-1, 1))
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
