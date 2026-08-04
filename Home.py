"""
Home.py — MLB Spray & Hit-Probability Dashboard (entry point)
================================================================
Run with:  streamlit run Home.py

Uses Streamlit's explicit st.navigation()/st.Page() API (1.36+) instead of
the older "magic pages/ folder" auto-discovery, and a deliberately FLAT
layout (every page file sits next to Home.py, only `common/` is a
subfolder) to minimize ways this can break when uploaded to GitHub. Two
earlier structures both broke on Streamlit Community Cloud:
  1. pages/1_🗺️_...py (emoji filenames) → KeyError on url_pathname,
     because the emoji got encoded differently between the local
     filesystem and the Cloud/Git checkout.
  2. app_pages/*.py (nested folder) → ModuleNotFoundError, because the
     folder nesting got flattened somewhere in the upload and a
     hardcoded "two levels up" sys.path assumption in each page broke.
This version has no nested page folder and no emoji in any filename, and
each page's sys.path fix-up (see spray_zone_analytics.py etc.) searches
upward for `common/` instead of assuming a fixed folder depth — so it
keeps working even if a future upload flattens or nests things again.
"""
import streamlit as st

st.set_page_config(
    page_title="MLB Analytics Dashboard",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

home_page = st.Page(
    "landing.py", title="Home", icon="⚾", default=True,
)
spray_page = st.Page(
    "spray_zone_analytics.py", title="Spray & Zone Analytics", icon="🗺️",
)
hitprob_page = st.Page(
    "hit_probability_model.py", title="Hit Probability Model", icon="🎯",
)
team_page = st.Page(
    "team_view.py", title="Team View", icon="🏟️",
)

pg = st.navigation([home_page, spray_page, hitprob_page, team_page])
pg.run()

