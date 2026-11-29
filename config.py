"""Constants shared by every page, so the tabs agree on names, colors and defaults."""
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent
INCIDENTS_PATH = ROOT / "data" / "incidents.parquet"
CLUSTERS_PATH = ROOT / "data" / "cluster_summary.parquet"

# Default data window: everything from 2022 onward. Users can widen it in the sidebar.
DEFAULT_START = date(2022, 1, 1)
EARLIEST_START = date(2014, 6, 1)  # coverage is complete from June 2014 (see README)
SEVERITY_START = date(2018, 1, 1)  # NIBRS fields are effectively empty before 2018

DALLAS = {"latitude": 32.80, "longitude": -96.78}
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(DALLAS["latitude"]))

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
AREA_LEVELS = {
    "Division": "division",
    "Sector": "sector",
    "Beat": "beat",
    "Zip code": "zip_code",
    "Council district": "council_district",
}
DIVISION_ORDER = [  # roughly clockwise from north, for the radar chart
    "NORTH CENTRAL", "NORTHEAST", "CBD", "SOUTHEAST",
    "SOUTH CENTRAL", "SOUTHWEST", "CENTRAL", "NORTHWEST",
]

# Change point detection defaults (STL + PELT)
CP_PENALTY = 10
CP_MIN_SIZE = 6

# Severity trend: straight-line slope of the monthly average, as % of the window mean
TREND_WINDOWS = [("Last 6 months", 6), ("Last 12 months", 12), ("Full window", None)]
TREND_THRESHOLD_PCT = 0.5
TREND_MIN_MONTHS = 3

# ---------------------------------------------------------------- colors
INCREASE = "#d6202e"  # worse
DECREASE = "#1a9850"  # better
NEUTRAL = "#9aa0a6"
TREND_STYLES = {  # status -> (color, arrow)
    "Improving": (DECREASE, "▼"),
    "Stable": ("#ca8a04", "▶"),
    "Worsening": (INCREASE, "▲"),
}
VOLUME_COLOR = "#2563eb"
SEVERITY_COLOR = "#dc2626"

# low -> high, used for incident density and area totals
RAMP = [[255, 255, 178], [254, 217, 118], [254, 178, 76], [253, 141, 60], [240, 59, 32], [189, 0, 38]]
PALETTE = [
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
    [148, 103, 189], [140, 86, 75], [227, 119, 194], [23, 190, 207],
]
OTHER_COLOR = [150, 150, 150]
HOTSPOT_RGB = [124, 58, 237]  # violet, so it doesn't clash with the red/green/yellow layers
RADIUS_RGB = [220, 20, 20]  # proximity search circle: red so it stands out
DOWNTOWN = (32.7767, -96.7970, "downtown Dallas")  # default proximity center for "All of Dallas"
