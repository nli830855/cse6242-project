DALLAS CRIME MAP - README
=========================

DESCRIPTION
-----------
Dallas Crime Map is an interactive, single-page Streamlit dashboard for exploring
about 1.5 million Dallas Police Department incidents (June 2014 - Oct 2026, from
the City of Dallas Open Data "Police Incidents" dataset). A cleaned copy of the
data (data/incidents.parquet) ships with the package, so nothing has to be
downloaded to run it. A hosted copy of the dashboard is live at
https://cse6242-project-main.streamlit.app

One map shows every analysis as a layer: a base layer (incident density hexbin,
or individual incidents) plus one metric overlay at a time:
  - Severity:      a per-incident severity score (0-10) built from offense group,
                   weapon / hate / gang / drug flags and crime-against type.
  - Change points: detects when an area's monthly severity level shifted, using
                   STL seasonal decomposition followed by PELT change point
                   detection, labeled as increases or decreases.
  - Hotspots:      quarterly DBSCAN density clusters, with "Play over time".
  - Proximity:     incidents within a chosen radius of a point, with crime and
                   day/hour summaries.

The area banner at the top (area level: beats, council districts, or zip codes,
plus a focus area) drives every map, metric and chart. The sidebar holds the data
window (default: 2022 onward) and category filters. Each overlay's settings
appear just above the map and its details panel appears below. "Default
settings" resets everything.


INSTALLATION
------------
Requires Python 3.10 or newer and git.

  git clone https://github.com/nli830855/cse6242-project.git
  cd cse6242-project
  python3 -m venv .venv
  source .venv/bin/activate        (Windows: .venv\Scripts\activate)
  pip install -r requirements.txt


EXECUTION
---------
No install needed: open the hosted dashboard at
https://cse6242-project-main.streamlit.app

To run it locally instead, from the project folder with the environment activated:

  streamlit run app.py

The dashboard opens in your browser at http://localhost:8501. To try it out:
  1. Pick an area level and focus area in the banner at the top.
  2. Switch the metric overlay between Severity, Change points, Hotspots and
     Proximity; adjust its settings above the map (e.g. change point
     sensitivity, or "Play over time" for hotspots).
  3. Narrow the date window or crime categories in the sidebar and watch the
     map and detail panels update.



DEMO VIDEO
----------
https://youtu.be/oXZX7SAOiZQ
