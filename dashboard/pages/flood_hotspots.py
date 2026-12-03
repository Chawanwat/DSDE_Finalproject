"""Flood Hotspots: are cameras near flood complaints (Traffy Fondue) more rain-sensitive?"""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.data import load_all
from core.ui import BKK_CENTER, mock_banner

data = load_all()
st.title("🌊 Flood Hotspots")
st.caption("Traffy Fondue flood complaints, 25–31 Aug 2026, against camera rain sensitivity. "
           "A camera is 'near flood' if a complaint is within 500 m.")
mock_banner(data, ["flood", "sensitivity"])

sens, flood = data["sensitivity"], data["flood"]

fig = go.Figure()
fig.add_trace(go.Scattermap(
    lat=flood["latitude"], lon=flood["longitude"], mode="markers", name="Flood report",
    marker=dict(size=7, color="#e53e3e", opacity=0.6), text=flood["description"]))
for near, color, label in [(True, "#2b6cb0", "Camera near flood"),
                           (False, "#a0aec0", "Other camera")]:
    s = sens[sens["near_flood"] == near]
    fig.add_trace(go.Scattermap(
        lat=s["latitude"], lon=s["longitude"], mode="markers", name=label,
        marker=dict(size=11, color=color),
        text=s["location_en"] + "<br>Δ " + s["sensitivity_pct"].map("{:+.1f}%".format)))
fig.update_layout(map=dict(style="carto-positron", center=BKK_CENTER, zoom=10.3), height=520,
                  margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02))
st.plotly_chart(fig, width="stretch")

c1, c2, c3 = st.columns(3)
c1.metric("Flood reports", f"{len(flood):,}")
c2.metric("Cameras near flood", int(sens["near_flood"].sum()))
gap = (sens.loc[sens["near_flood"], "sensitivity_pct"].mean()
       - sens.loc[~sens["near_flood"], "sensitivity_pct"].mean())
c3.metric("Sensitivity gap (near − other)", f"{gap:+.1f} pp")

box = sens.assign(group=sens["near_flood"].map({True: "Near flood", False: "Other"}))
fig = px.box(box, x="group", y="sensitivity_pct", points="all", color="group",
             color_discrete_map={"Near flood": "#2b6cb0", "Other": "#a0aec0"},
             hover_name="location_en",
             labels={"sensitivity_pct": "Δ vehicles in rain (%)", "group": ""},
             title="Rain sensitivity: cameras near flood reports vs others")
fig.update_layout(showlegend=False, height=380)
st.plotly_chart(fig, width="stretch")
