"""Streamlit BI dashboard — entry point and page navigation.

Run:  streamlit run dashboard/app.py      (or: docker compose up -d dashboard)
Each page lives in dashboard/views/ (not pages/: see docs/ARCHITECTURE.md); shared
code in dashboard/core/.
See docs/ARCHITECTURE.md for the pages and the data each one needs.
"""
import streamlit as st
from core.data import load_all
from core.ui import page_style, sidebar_filters

st.set_page_config(page_title="Rain and traffic · Bangkok CCTV",
                   page_icon=":material/rainy:", layout="wide")

nav = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/rain_impact.py", title="Rain impact", icon=":material/rainy:"),
    st.Page("views/explorer.py", title="Image explorer", icon=":material/photo_library:"),
])

page_style()
data = load_all()
sidebar_filters(data["features"], data["cameras"])
nav.run()
