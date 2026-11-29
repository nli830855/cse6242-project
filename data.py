"""Single source of incident data and the global sidebar filters every page shares.

Loading is scoped to the selected window: only rows from the start year onward are
read from parquet (default: 2022+), severity is scored once at load time, and the
result is held with `st.cache_resource` (shared, not copied on every rerun - treat
the returned frames as read-only).
"""
from __future__ import annotations

import re
from datetime import date
from typing import NamedTuple

import pandas as pd
import streamlit as st

from config import (
    AREA_LEVELS, CLUSTERS_PATH, CP_MIN_SIZE, CP_PENALTY, DAYS, DEFAULT_START, EARLIEST_START, INCIDENTS_PATH,
)
from severity import add_severity

# Sidebar label -> column for the "empty means all" multiselects.
MAIN_FILTERS = {"Division": "division", "NIBRS category": "nibrs_category", "Crime against": "crime_against"}
MORE_FILTERS = {
    "Location type": "location_type",
    "Victim type": "victim_type",
    "Offense status": "offense_status",
    "Weapon": "weapon",
}
SCORE_COLUMNS = ["severity", "weapon_flag", "hate_crime_flag", "gang_flag", "drug_flag", "group_weight"]


class Filters(NamedTuple):
    """Hashable snapshot of the sidebar, used as the cache key for everything downstream."""
    start: date
    end: date
    hours: tuple[int, int] = (0, 23)
    days: tuple[str, ...] = ()
    columns: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (column, selected values), non-empty only
    incident_search: str = ""
    area: tuple[str, str] | None = None  # (area column, code): the global focus area, None = all of Dallas

    @property
    def load_year(self) -> int:
        return self.start.year

    def unscoped(self) -> "Filters":
        """Same filters without the focus area - for comparing areas against each other."""
        return self._replace(area=None)

    @property
    def n_custom(self) -> int:
        """How many data filters differ from the defaults (for the sidebar badge)."""
        return (
            (self.start != DEFAULT_START) + (self.end != data_extent()[1])
            + (self.hours != (0, 23)) + bool(self.days) + len(self.columns) + bool(self.incident_search)
        )

    def describe(self) -> str:
        parts = [f"{self.start:%b %d, %Y} - {self.end:%b %d, %Y}"]
        if self.hours != (0, 23):
            parts.append(f"{self.hours[0]}:00-{self.hours[1]}:59")
        if self.days:
            parts.append(", ".join(d[:3] for d in self.days))
        for col, values in self.columns:
            parts.append(f"{col.replace('_', ' ')}: {', '.join(v.title() for v in values[:3])}"
                         + (f" +{len(values) - 3}" if len(values) > 3 else ""))
        if self.incident_search:
            parts.append(f'type contains "{self.incident_search}"')
        return " · ".join(parts)


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def data_extent() -> tuple[date, date]:
    """(earliest selectable, latest incident date), from the date column alone."""
    dates = pd.read_parquet(INCIDENTS_PATH, columns=["date"])["date"]
    return EARLIEST_START, dates.max().date()


@st.cache_resource(show_spinner="Loading incidents...", max_entries=2)
def load(start_year: int) -> pd.DataFrame:
    """Incidents from Jan 1 of `start_year` onward, with severity columns (NaN where unscored)."""
    df = pd.read_parquet(INCIDENTS_PATH, filters=[("date", ">=", pd.Timestamp(start_year, 1, 1))])
    scored = add_severity(df)
    df = df.join(scored[SCORE_COLUMNS])
    df["ym"] = df["date"].dt.to_period("M")  # calendar month, used by every monthly chart
    return df


@st.cache_resource(show_spinner=False, max_entries=4)
def get_view(f: Filters) -> pd.DataFrame:
    """Rows matching the sidebar filters. Shared object - do not mutate."""
    df = load(f.load_year)
    mask = df["date"].between(pd.Timestamp(f.start), pd.Timestamp(f.end) + pd.Timedelta(hours=23, minutes=59))
    if f.hours != (0, 23):
        mask &= df["hour"].between(*f.hours).fillna(False)
    if f.days:
        mask &= df["day_of_week"].isin(f.days)
    for col, values in f.columns:
        mask &= df[col].isin(values)
    if f.area:
        mask &= df[f.area[0]] == f.area[1]
    if f.incident_search:
        types = df["incident_type"].cat.categories
        mask &= df["incident_type"].isin(types[types.str.contains(f.incident_search, case=False, regex=False)])
    return df if mask.all() else df[mask]


def scored(view: pd.DataFrame) -> pd.DataFrame:
    """Rows that carry a severity score (2018+, NIBRS group present, not Miscellaneous)."""
    return view[view["severity"].notna()]


@st.cache_data(show_spinner=False)
def options(start_year: int, col: str) -> list[str]:
    """Category values present in the loaded window, most frequent first."""
    counts = load(start_year)[col].value_counts()
    return counts[counts > 0].index.astype(str).tolist()


def pretty(name) -> str:
    """Title-case a code for display, keeping acronyms like CBD."""
    name = str(name)
    return name if name in {"CBD"} else name.title()


@st.cache_data(show_spinner=False)
def area_options(start_year: int, area_col: str) -> list[tuple[str, str]]:
    """(code, display label) pairs for an area level, with malformed codes dropped.

    Sector/beat are bare IDs, so they're labeled with their parent division. Council
    district has stray malformed codes beyond D1..D14, and zip code a tail of bad
    geocodes - both are dropped. Numeric codes sort numerically (D2 before D10).
    """
    df = load(start_year)
    raw = df[area_col].astype(str)
    if area_col == "council_district":
        valid = sorted({v for v in raw.unique() if re.fullmatch(r"D\d{1,2}", v) and 1 <= int(v[1:]) <= 14},
                       key=lambda v: int(v[1:]))
        return [(v, f"District {v[1:]}") for v in valid]
    if area_col in ("sector", "beat"):
        division_of = df.groupby(area_col, observed=True)["division"].agg(lambda s: s.value_counts().index[0])
        label = area_col.title()
        codes = sorted((v for v in raw.unique() if v.isdigit() and division_of.get(v, "Unknown") != "Unknown"), key=int)
        return [(v, f"{label} {v} — {pretty(division_of[v])}") for v in codes]
    if area_col == "zip_code":
        return [(v, v) for v in sorted(v for v in raw.unique() if re.fullmatch(r"7[56]\d{3}", v))]
    return [(v, pretty(v)) for v in sorted(v for v in raw.unique() if v != "Unknown")]


@st.cache_data(show_spinner=False)
def area_counts(f: Filters, area_col: str) -> list[tuple[str, str, int]]:
    """(code, label, incidents in the current filters) for every area at a level, most incidents first."""
    f = f.unscoped()
    labels = area_options(f.load_year, area_col)
    counts = get_view(f)[area_col].astype(str).value_counts()
    rows = [(code, label, int(counts.get(code, 0))) for code, label in labels]
    return sorted(rows, key=lambda r: -r[2])


@st.cache_data(show_spinner=False)
def load_clusters() -> pd.DataFrame:
    import json
    d = pd.read_parquet(CLUSTERS_PATH)
    d["polygon"] = d["polygon"].map(json.loads)
    d["period"] = pd.PeriodIndex(d["quarter"], freq="Q")
    return d


def clusters_in(f: Filters) -> pd.DataFrame:
    d = load_clusters()
    in_window = (d["period"].dt.end_time >= pd.Timestamp(f.start)) & (d["period"].dt.start_time <= pd.Timestamp(f.end))
    return d[in_window]


# ---------------------------------------------------------------- sidebar
MIN_AREA_SAMPLE = 50  # areas with fewer visible incidents are flagged "limited sample"
ALL_AREAS = "__all__"


class Context(NamedTuple):
    """Everything a page needs from the sidebar: data filters + the global area and change point settings."""
    f: Filters
    level_label: str
    area_col: str
    area: str | None  # focus area code, None = all of Dallas
    area_label: str
    area_n: int
    penalty: int
    min_size: int

    @property
    def scope(self) -> str:
        return self.area_label if self.area else "All of Dallas"

    def describe(self) -> str:
        return f"{self.scope} · {self.f.describe()}"


# Widget keys in st.session_state. Defaults are applied by init_state / reset_filters.
DATE_KEY, HOURS_KEY, DAYS_KEY, SEARCH_KEY = "f_dates", "f_hours", "f_days", "f_search"
LEVEL_KEY, AREA_KEY, PENALTY_KEY, MIN_SIZE_KEY = "area_level", "area_code", "cp_penalty", "cp_min_size"
COL_KEYS = {col: f"f_{col}" for col in {**MAIN_FILTERS, **MORE_FILTERS}.values()}
# Choices whose widgets are only drawn some of the time (e.g. the change point sliders only show with the
# Change points overlay). Streamlit drops state of unrendered widgets, so these are re-kept every run.
SHARED_KEYS = ["address", "radius_mi", PENALTY_KEY, MIN_SIZE_KEY]


def _defaults() -> dict:
    return {
        DATE_KEY: (DEFAULT_START, data_extent()[1]),
        HOURS_KEY: (0, 23),
        DAYS_KEY: [],
        SEARCH_KEY: "",
        **{key: [] for key in COL_KEYS.values()},
        LEVEL_KEY: "Division",
        AREA_KEY: ALL_AREAS,
        PENALTY_KEY: CP_PENALTY,
        MIN_SIZE_KEY: CP_MIN_SIZE,
    }


def init_state() -> None:
    ss = st.session_state
    for key, value in _defaults().items():
        ss.setdefault(key, value)
    ss.setdefault("address", "")
    ss.setdefault("radius_mi", 1.0)
    for key in SHARED_KEYS:  # re-assigning marks them as kept across pages
        ss[key] = ss[key]


def reset_filters() -> None:
    for key, value in _defaults().items():
        st.session_state[key] = value


def _reset_area() -> None:
    st.session_state[AREA_KEY] = ALL_AREAS


def _date_range() -> tuple[date, date]:
    lo, hi = data_extent()
    picked = st.session_state[DATE_KEY]
    picked = picked if isinstance(picked, (tuple, list)) else (picked,)
    start = picked[0] if picked else DEFAULT_START
    end = picked[1] if len(picked) > 1 else hi  # mid-selection: only the start is chosen yet
    return max(start, lo), min(end, hi)


def _multiselect(label: str, col: str, start_year: int) -> None:
    key = COL_KEYS[col]
    opts = options(start_year, col)
    st.session_state[key] = [v for v in st.session_state[key] if v in opts]  # drop values outside the window
    st.multiselect(label, opts, key=key, placeholder="All", format_func=lambda v: v.title())


def _area_picker(f: Filters) -> tuple[str, str, str | None, str, int]:
    """Area level + focus area. Areas are ordered by incidents visible under the current filters."""
    ss = st.session_state
    c_level, c_area, c_note = st.columns([1.2, 2.4, 3], vertical_alignment="bottom")
    level_label = c_level.selectbox("Area level", list(AREA_LEVELS), key=LEVEL_KEY, on_change=_reset_area)
    area_col = AREA_LEVELS[level_label]
    rows = area_counts(f, area_col)
    info = {code: (label, n) for code, label, n in rows}
    total = sum(n for _, _, n in rows)
    ample = [code for code, _, n in rows if n >= MIN_AREA_SAMPLE]
    limited = [code for code, _, n in rows if n < MIN_AREA_SAMPLE]  # kept, but sorted last and flagged
    choices = [ALL_AREAS, *ample, *limited]
    if ss[AREA_KEY] not in choices:
        ss[AREA_KEY] = ALL_AREAS

    def fmt(code: str) -> str:
        if code == ALL_AREAS:
            return f"All of Dallas · {total:,}"
        label, n = info[code]
        return f"{label} · {n:,}" if n >= MIN_AREA_SAMPLE else f"░ {label} · {n} — limited sample"

    code = c_area.selectbox(f"Focus {level_label.lower()}", choices, key=AREA_KEY, format_func=fmt,
                            help=f"Sorted by incidents under the current filters. Under {MIN_AREA_SAMPLE} = "
                                 "limited sample.")
    if code == ALL_AREAS:
        label, n = "All of Dallas", total
    else:
        label, n = info[code]
    c_note.markdown(
        f"Showing **{label}** · **{n:,}** incidents  \n"
        f"<small>Every map, metric and chart below follows this selection. Maps outline each "
        f"{level_label.lower()} and draw the focus area in bold; area comparisons use all "
        f"{level_label.lower()}s.</small>",
        unsafe_allow_html=True,
    )
    if code != ALL_AREAS and n < MIN_AREA_SAMPLE:
        st.warning(f"Limited sample: only {n} incidents in {label} under these filters. "
                   "Trends and change points will be noisy.", icon=":material/warning:")
    return level_label, area_col, (None if code == ALL_AREAS else code), label, n


def controls() -> Context:
    """Draw the page title + area banner (top of the page) and the filter sidebar; return the Context."""
    init_state()
    lo, hi = data_extent()
    ss = st.session_state
    st.title("Dallas Police Incidents")
    banner = st.container(border=True)  # filled after the sidebar, since it needs the filters
    with st.sidebar:
        st.header("Data & filters")
        st.date_input("Date range", key=DATE_KEY, min_value=lo, max_value=hi, format="MM/DD/YYYY",
                      help="Only this window is loaded. Default is Jan 2022 onward; "
                           "severity scores exist from 2018, change points need 24+ months.")
        start, end = _date_range()
        st.slider("Hour of day", 0, 23, key=HOURS_KEY, format="%d:00")
        st.multiselect("Day of week", DAYS, key=DAYS_KEY, placeholder="All days")
        for label, col in MAIN_FILTERS.items():
            _multiselect(label, col, start.year)
        with st.expander("More filters"):
            for label, col in MORE_FILTERS.items():
                _multiselect(label, col, start.year)
            st.text_input("Incident type contains", key=SEARCH_KEY, placeholder="e.g. BURGLARY")
        f = Filters(
            start=start, end=end, hours=tuple(ss[HOURS_KEY]), days=tuple(ss[DAYS_KEY]),
            columns=tuple((col, tuple(ss[key])) for col, key in COL_KEYS.items() if ss[key]),
            incident_search=ss[SEARCH_KEY].strip(),
        )

    with banner:
        st.markdown("##### :material/location_on: Area focus — drives the whole dashboard")
        level_label, area_col, area, area_label, area_n = _area_picker(f)
    if area:
        f = f._replace(area=(area_col, area))

    with st.sidebar:
        st.divider()
        custom = (f.n_custom + (level_label != "Division") + bool(area)
                  + (ss[PENALTY_KEY] != CP_PENALTY) + (ss[MIN_SIZE_KEY] != CP_MIN_SIZE))
        st.button("Default settings", on_click=reset_filters, width="stretch",
                  type="primary" if custom else "secondary", disabled=not custom,
                  help="All incidents from Jan 2022 onward, all of Dallas by division, β=10, 6-month minimum.")
        st.caption(f"{custom} setting{'s' * (custom != 1)} changed from default" if custom
                   else "Using default settings: all incidents since Jan 2022.")
    return Context(f, level_label, area_col, area, area_label, area_n, ss[PENALTY_KEY], ss[MIN_SIZE_KEY])
