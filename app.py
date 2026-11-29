"""Dallas Police Incidents dashboard.

Run:  streamlit run app.py
(data/incidents.parquet is built once by prep_data.py; hotspots by cluster.py)

One page: the area banner at the top (area level / focus area) and the sidebar (data
window, filters, change point settings) feed one map where severity, change points, hotspots and proximity are all
layers, with a details panel for each active layer. See dashboard.py.
"""
import streamlit as st

import dashboard
from config import INCIDENTS_PATH
from data import controls

st.set_page_config(page_title="Dallas Crime Map", page_icon="🗺️", layout="wide")

if not INCIDENTS_PATH.exists():
    st.error(f"`{INCIDENTS_PATH}` not found. Run `python prep_data.py` first.")
    st.stop()

dashboard.render(controls())
