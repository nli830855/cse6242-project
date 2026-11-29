# Dallas Crime Map

An interactive, single-page Streamlit dashboard of Dallas Police Department incidents.
One map shows every analysis as a layer: a base layer (Incident density hexbin - the
default - or Individual incidents) plus one metric overlay at a time (Severity, Change
points, Hotspots or Proximity). The chosen overlay's settings appear right above the map
(e.g. change point sensitivity, or "Play over time" for hotspots), and its details panel
appears below. The area banner at the top (area level / focus area) drives every map,
metric and chart; the sidebar holds the data window (default: 2022 onward) and filters.
"Default settings" resets everything.

Code layout: `app.py` -> `data.py` (loading, filters, sidebar) -> `dashboard.py` (map,
layers, panels) -> `*_panel.py` (details per layer), sharing `analytics.py` (cached
computations) and `maps.py` / `charts.py` / `ui.py` (visuals). Core methods: `severity.py`,
`changepoint.py`, `proximity.py`, `cluster.py`.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/nli830855/cse6242-project.git
cd cse6242-project

# Option A: conda
conda create -n cse6242 python=3.10
conda activate cse6242

# Option B: venv
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## Data

The app reads `data/incidents.parquet`, which is included in the repo,
so you don't need to download anything to run it.

`data/incidents.parquet` is a cleaned version of the City of Dallas
[Police Incidents](https://www.dallasopendata.com/) dataset, downloaded on 2026-10-04.
It contains about 1.5 million incidents. Coverage is complete from June 2014
through 2026-10-04. A few older records come from incidents that happened
before 2014 but were reported later.

The raw CSV (about 1.6 GB) is not in the repo. To rebuild the parquet file:

1. Download the Police Incidents CSV from Dallas Open Data.
2. Save it as `data/Police_Incidents_20261005.csv`, or change `RAW` in `prep_data.py` to match your filename.
3. Run `python prep_data.py`.
