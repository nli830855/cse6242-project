# Dallas Crime Map

An interactive Streamlit dashboard of Dallas Police Department incidents.
You can filter incidents by division, crime type, location type, time and more,
and view them as points on a map or summarized by area.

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
