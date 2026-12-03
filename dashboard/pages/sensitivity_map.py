"""Rain Sensitivity Map: which cameras get busier (or emptier) when it rains."""
import plotly.express as px
import streamlit as st
from core.data import load_all
from core.ui import BKK_CENTER, mock_banner

data = load_all()
st.title("🗺️ Rain Sensitivity Map")
st.caption("Δ vehicles while raining vs the same camera, hour and day type when dry. "
           "Red = more vehicles in rain, blue = fewer.")
mock_banner(data, ["sensitivity"])

sens = data["sensitivity"].copy()
c1, c2 = st.columns([1, 1])
only_sig = c1.toggle("Only significant (p < 0.05)", value=False)
min_n = c2.slider("Min. rainy images per camera", 0, int(sens["n_rain"].max()), 10)
view = sens[sens["n_rain"] >= min_n]
if only_sig:
    view = view[view["p_value"] < 0.05]

lim = max(abs(sens["sensitivity_pct"]).quantile(0.95), 1)
fig = px.scatter_map(
    view, lat="latitude", lon="longitude", color="sensitivity_pct", size="n_rain",
    size_max=18, color_continuous_scale="RdBu_r", range_color=(-lim, lim),
    hover_name="location_en",
    hover_data={"camera_id": True, "sensitivity_pct": ":+.1f", "p_value": ":.3f",
                "n_rain": True, "latitude": False, "longitude": False},
    center=BKK_CENTER, zoom=10.3, height=560, map_style="carto-positron")
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                  coloraxis_colorbar=dict(title="Δ %", ticksuffix="%"))
st.plotly_chart(fig, width="stretch")
st.caption(f"{len(view)} of {len(sens)} cameras shown")

cfg = {"sensitivity_pct": st.column_config.NumberColumn("Δ vehicles in rain", format="%+.1f%%"),
       "p_value": st.column_config.NumberColumn(format="%.3f")}
cols = ["camera_id", "location_en", "sensitivity_pct", "p_value", "n_rain", "near_flood"]
left, right = st.columns(2)
left.subheader("Busier in rain")
left.dataframe(view.nlargest(10, "sensitivity_pct")[cols], hide_index=True,
               width="stretch", column_config=cfg)
right.subheader("Emptier in rain")
right.dataframe(view.nsmallest(10, "sensitivity_pct")[cols], hide_index=True,
                width="stretch", column_config=cfg)
