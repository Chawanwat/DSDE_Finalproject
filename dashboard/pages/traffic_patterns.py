"""Traffic Patterns: normal traffic by day and hour, and vehicle mix (context for rain)."""
import plotly.express as px
import streamlit as st
from core.data import load_all
from core.ui import apply_filters, mock_banner

from bkk_cctv.schemas import VEHICLE_COLS

data = load_all()
st.title("🚗 Traffic Patterns")
st.caption("Normal rhythm of the city — the baseline that rain effects are measured against.")
mock_banner(data, ["features"])

df = apply_filters(data["features"])
df = df.assign(day=df["captured_at"].dt.strftime("%a %d %b"))

heat = df.pivot_table(index="day", columns="hour", values="total", aggfunc="mean")
heat = heat.loc[sorted(heat.index, key=lambda s: s.split()[1])]
fig = px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                labels=dict(x="Hour of day", y="", color="Vehicles / image"),
                title="Average vehicles per image · day × hour")
fig.update_layout(height=360)
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    wk = df.assign(day_type=df["is_weekend"].map({True: "Weekend", False: "Weekday"}))
    prof = wk.groupby(["hour", "day_type"], as_index=False)["total"].mean()
    fig = px.line(prof, x="hour", y="total", color="day_type", markers=True,
                  labels={"total": "Vehicles / image", "hour": "Hour", "day_type": ""},
                  title="Weekday vs weekend")
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")
with right:
    mix = df.groupby("hour")[VEHICLE_COLS].mean().reset_index().melt(
        id_vars="hour", var_name="vehicle", value_name="count")
    fig = px.bar(mix, x="hour", y="count", color="vehicle",
                 labels={"count": "Vehicles / image", "hour": "Hour", "vehicle": ""},
                 title="Vehicle mix by hour")
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")
