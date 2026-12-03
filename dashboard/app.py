"""Streamlit BI dashboard — entry point and page navigation.

Run:  streamlit run dashboard/app.py      (or: docker compose up -d dashboard)
Each page lives in dashboard/pages/; shared code in dashboard/core/.
See dashboard/README.md for who owns which page and the data each one needs.
"""
import streamlit as st
from core.data import load_all
from core.ui import sidebar_filters

st.set_page_config(page_title="ฝนตกแล้วรถติดจริงไหม? · Bangkok CCTV", page_icon="🌧️",
                   layout="wide")

data = load_all()
sidebar_filters(data["features"], data["cameras"])

nav = st.navigation({
    "Story": [
        st.Page("pages/overview.py", title="Overview", icon="🏠", default=True),
        st.Page("pages/rain_vs_traffic.py", title="Rain vs Traffic", icon="🌧️"),
        st.Page("pages/sensitivity_map.py", title="Rain Sensitivity Map", icon="🗺️"),
    ],
    "Context": [
        st.Page("pages/traffic_patterns.py", title="Traffic Patterns", icon="🚗"),
        st.Page("pages/flood_hotspots.py", title="Flood Hotspots", icon="🌊"),
    ],
})
nav.run()
