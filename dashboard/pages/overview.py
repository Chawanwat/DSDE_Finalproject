"""Overview: headline numbers and the whole week of rain vs traffic."""
import pandas as pd
import streamlit as st
from core.data import load_all
from core.ui import apply_filters, mock_banner, vs_baseline
from plotly.subplots import make_subplots

data = load_all()
st.title("🌧️ ฝนตกแล้วรถติดจริงไหม?")
st.caption("100 BMA CCTV cameras · 25–31 Aug 2026 · 06:00–21:00 · one frame / camera / ~10 min")
mock_banner(data, ["features", "sensitivity"])

df = apply_filters(data["features"])
sens = data["sensitivity"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Images analysed", f"{len(df):,}")
c2.metric("Cameras", df["camera_id"].nunique())
c3.metric("Rainy hours", df.loc[df["is_raining"], "captured_at"].dt.floor("h").nunique())
# Compared with the same camera, hour and day type when dry (not a raw average:
# rain falls mostly in the quieter afternoon, which would hide the effect)
effect = (vs_baseline(df)[df["is_raining"]].mean() - 1) * 100
c4.metric("Traffic while raining", f"{effect:+.1f}%", "vs dry baseline",
          delta_color="off", help="Same camera, same hour, same weekday/weekend, dry hours")

# Week timeline: mean vehicles per image (line) over hourly rain (bars)
hourly = (df.assign(ts=df["captured_at"].dt.floor("h"))
            .groupby("ts").agg(vehicles=("total", "mean"), rain_mm=("rain_mm", "first")))
# Reindex to every hour so the line breaks over the night (no images 21:00-06:00)
hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h"))
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=hourly.index, y=hourly["rain_mm"], name="Rain (mm/h)",
            marker_color="#63b3ed", opacity=0.6, secondary_y=True)
fig.add_scatter(x=hourly.index, y=hourly["vehicles"], name="Vehicles / image",
                line=dict(color="#c05621", width=1.5), secondary_y=False)
fig.update_layout(title="Rain and traffic over the week", height=380,
                  legend=dict(orientation="h", y=1.1), margin=dict(t=60, b=10))
fig.update_yaxes(title_text="Vehicles / image", secondary_y=False)
fig.update_yaxes(title_text="Rain (mm/h)", secondary_y=True, autorange="reversed")
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Most rain-sensitive cameras")
    top = sens.sort_values("sensitivity_pct", ascending=False).head(5)
    st.dataframe(top[["camera_id", "location_en", "sensitivity_pct", "p_value"]],
                 hide_index=True, width="stretch",
                 column_config={
                     "location_en": st.column_config.TextColumn("Location", width="medium"),
                     "sensitivity_pct": st.column_config.NumberColumn(
                         "Δ vehicles in rain", format="%+.1f%%"),
                     "p_value": st.column_config.NumberColumn(format="%.3f")})
with right:
    st.subheader("Data sources")
    st.dataframe(pd.DataFrame(
        [{"table": t, "status": "✅ real" if s == "real" else "🧪 mock"}
         for t, s in data["source"].items()]), hide_index=True, width="stretch")
