"""Rain vs Traffic: traffic before / during / after rain, per camera or all."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.data import load_all
from core.ui import PHASE_COLORS, PHASE_ORDER, apply_filters, mock_banner, vs_baseline
from plotly.subplots import make_subplots

data = load_all()
st.title("🌧️ Rain vs Traffic")
st.caption("Does the number of vehicles change before, during and after rain?")
mock_banner(data, ["features"])

df = apply_filters(data["features"])

# Vehicles vs the camera's dry baseline at the same hour and day type
df = df.assign(relative=vs_baseline(df))

left, right = st.columns(2)
with left:
    by_phase = (df.groupby("rain_phase", as_index=False)["relative"].mean()
                  .assign(pct=lambda d: (d["relative"] - 1) * 100))
    fig = px.bar(by_phase, x="rain_phase", y="pct", color="rain_phase",
                 category_orders={"rain_phase": PHASE_ORDER}, color_discrete_map=PHASE_COLORS,
                 labels={"pct": "% vs dry baseline", "rain_phase": ""},
                 title="Traffic by rain phase")
    fig.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig, width="stretch")
with right:
    by_hour = df.groupby(["hour", "is_raining"], as_index=False)["total"].mean()
    by_hour["weather"] = by_hour["is_raining"].map({True: "Raining", False: "Not raining"})
    fig = px.line(by_hour, x="hour", y="total", color="weather", markers=True,
                  color_discrete_map={"Raining": "#2b6cb0", "Not raining": "#d69e2e"},
                  labels={"total": "Vehicles / image", "hour": "Hour of day"},
                  title="Hourly profile: raining vs not")
    fig.update_layout(height=360, legend_title_text="")
    st.plotly_chart(fig, width="stretch")

st.subheader("One camera, one day")
names = data["cameras"].set_index("camera_id")["location_en"].to_dict()
default_cam = data["sensitivity"].sort_values("sensitivity_pct").iloc[-1]["camera_id"]
cams = sorted(df["camera_id"].unique(), key=int)
c1, c2 = st.columns([2, 1])
cam = c1.selectbox("Camera", cams, index=cams.index(default_cam) if default_cam in cams else 0,
                   format_func=lambda c: f"{c} · {names.get(c, '')}")
days = sorted(df["captured_at"].dt.date.unique())
day = c2.selectbox("Day", days, index=len(days) - 1)

one = df[(df["camera_id"] == cam) & (df["captured_at"].dt.date == day)].sort_values("captured_at")
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=one["captured_at"], y=one["rain_mm"], name="Rain (mm/h)",
            marker_color="#63b3ed", opacity=0.5, secondary_y=True)
for col, color in [("car", "#c05621"), ("motorcycle", "#2f855a"), ("total", "#1a202c")]:
    fig.add_trace(go.Scatter(x=one["captured_at"], y=one[col], name=col,
                             line=dict(color=color, width=2 if col == "total" else 1)),
                  secondary_y=False)
fig.update_layout(height=380, legend=dict(orientation="h", y=1.12), margin=dict(t=40))
fig.update_yaxes(title_text="Vehicles", secondary_y=False)
fig.update_yaxes(title_text="Rain (mm/h)", secondary_y=True)
st.plotly_chart(fig, width="stretch")
