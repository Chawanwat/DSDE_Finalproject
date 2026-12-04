"""Overview: headline numbers, the week of rain vs traffic and the normal day x hour rhythm."""
import pandas as pd
import plotly.express as px
import streamlit as st
from core.data import load_all
from core.images import image_results
from core.ui import (
    ACCENT_LIGHT,
    INK,
    apply_filters,
    chart,
    empty_state,
    filter_summary,
    mock_banner,
    page_header,
    point_hour,
    selected_points,
    vs_baseline,
)
from plotly.subplots import make_subplots

from bkk_cctv.schemas import VEHICLE_COLS

data = load_all()
MIN_RAIN_IMAGES = 10  # same default as the Rain impact slider
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
HOURS = "06:00–21:00" if MOCK else "06:00–19:00 (analysis hours)"  # real: in_analysis rows
page_header("Does rain make Bangkok traffic worse?",
            f"100 BMA CCTV cameras · 25–31 Aug 2026 · {HOURS} · one frame per camera "
            "every ~10 min · times are Asia/Bangkok")
mock_banner(data, ["features", "sensitivity"])

feat = data["features"]
feat = feat.assign(relative=vs_baseline(feat))  # baseline from all data, then filter
df = apply_filters(feat)
names = data["cameras"].set_index("camera_id")["location_en"].to_dict()
if df.empty:
    empty_state("No images match the sidebar filters. Select at least one day type and rain phase.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Images analysed", f"{len(df):,}")
c2.metric("Cameras", df["camera_id"].nunique())
c3.metric("Rainy hours", df.loc[df["is_raining"], "captured_at"].dt.floor("h").nunique())
# Compared with the same camera, hour and day type when dry (not a raw average:
# rain falls mostly in the quieter afternoon, which would hide the effect)
effect = (df.loc[df["is_raining"], "relative"].mean() - 1) * 100
c4.metric("Traffic while raining", "–" if pd.isna(effect) else f"{effect:+.1f}%",
          "vs dry baseline", delta_color="off",
          help="Same camera, same hour, same weekday/weekend, dry hours")
st.caption(f"Filters: {filter_summary()}")

# ---- Week timeline (click a point or bar to see that hour's images) ------------
st.subheader("Rain and traffic over the week")
hourly = (df.assign(ts=df["captured_at"].dt.floor("h").dt.tz_localize(None))
            .groupby("ts").agg(vehicles=("total", "mean"), rain_mm=("rain_mm", "mean")))
# Every hour, so the line breaks over the night (no images 21:00-06:00)
hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h"))
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=hourly.index, y=hourly["rain_mm"], name="Rain (mm/h, mean of cameras)",
            marker_color=ACCENT_LIGHT, secondary_y=True)
fig.add_scatter(x=hourly.index, y=hourly["vehicles"], name="Vehicles / image",
                mode="lines+markers", marker=dict(size=4), line=dict(color=INK, width=1.5),
                secondary_y=False)
fig.update_layout(height=360, margin=dict(t=30), hovermode="closest")
fig.update_yaxes(title_text="Vehicles / image", secondary_y=False)
fig.update_yaxes(title_text="Rain (mm/h)", secondary_y=True, autorange="reversed",
                 showgrid=False, tickformat=".0f")
event = chart(fig, key="ov_week", selectable=True)
st.caption("Click a point or bar to see the images captured in that hour.")

pts = selected_points(event)
if pts:
    hour = point_hour(pts[0])
    imgs = apply_filters(data["images"])
    imgs = imgs[imgs["is_usable"] & imgs["captured_at"].dt.floor("h").eq(hour)]
    with st.container(border=True):
        st.markdown(f"**Images from {hour:%a %d %b, %H:00–%H:59}** · {len(imgs):,} usable images")
        image_results(imgs, data["images"], names, key="ov_imgs", mock=MOCK)

# ---- Normal rhythm --------------------------------------------------------------
st.subheader("Normal rhythm of the city")
day = df["captured_at"].dt.strftime("%a %d %b")
heat = df.assign(day=day).pivot_table(index="day", columns="hour", values="total",
                                      aggfunc="mean")
heat = heat.loc[sorted(heat.index, key=lambda s: s.split()[1])]
fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                labels=dict(x="Hour of day", y="", color="Vehicles / image"),
                title="Vehicles per image · day × hour")
fig.update_layout(height=330)
chart(fig)

left, right = st.columns(2)
with left:
    wk = df.assign(day_type=df["is_weekend"].map({True: "Weekend", False: "Weekday"}))
    prof = wk.groupby(["hour", "day_type"], as_index=False)["total"].mean()
    fig = px.line(prof, x="hour", y="total", color="day_type", markers=True,
                  labels={"total": "Vehicles / image", "hour": "Hour", "day_type": ""},
                  title="Weekday vs weekend")
    fig.update_layout(height=320)
    chart(fig)
with right:
    mix = df.groupby("hour")[VEHICLE_COLS].mean().reset_index().melt(
        id_vars="hour", var_name="vehicle", value_name="count")
    fig = px.bar(mix, x="hour", y="count", color="vehicle",
                 labels={"count": "Vehicles / image", "hour": "Hour", "vehicle": ""},
                 title="Vehicle mix by hour")
    fig.update_layout(height=320)
    chart(fig)

left, right = st.columns(2)
with left:
    st.subheader("Most rain-sensitive cameras")
    st.caption(f"Cameras with ≥ {MIN_RAIN_IMAGES} rainy images (Rain impact default); "
               "sidebar filters do not apply.")
    sens = data["sensitivity"]
    top = (sens[sens["n_rain"] >= MIN_RAIN_IMAGES].dropna(subset=["sensitivity_pct"])
           .sort_values("sensitivity_pct", ascending=False).head(5))
    st.dataframe(top[["camera_id", "location_en", "sensitivity_pct", "p_value"]],
                 hide_index=True, width="stretch",
                 column_config={
                     "camera_id": "Camera",
                     "location_en": st.column_config.TextColumn("Location", width="medium"),
                     "sensitivity_pct": st.column_config.NumberColumn(
                         "Δ vehicles in rain", format="%+.1f%%"),
                     "p_value": st.column_config.NumberColumn("p-value", format="%.3f")})
with right:
    st.subheader("Data sources")
    st.dataframe(pd.DataFrame([{"Table": t, "Source": s} for t, s in data["source"].items()]),
                 hide_index=True, width="stretch")
