"""Overview: headline numbers, the week of rain vs traffic and the normal day x hour rhythm."""
import pandas as pd
import plotly.express as px
import streamlit as st
from core.data import load_all, load_rain_effect
from core.images import image_results
from core.ui import (
    ACCENT,
    ACCENT_LIGHT,
    BEFORE_NOTE,
    INK,
    MUTED,
    apply_filters,
    before_excludes_zero,
    chart,
    empty_state,
    filter_summary,
    mock_banner,
    page_header,
    point_hour,
    rain_effect_figure,
    selected_points,
)
from plotly.subplots import make_subplots

from bkk_cctv.schemas import VEHICLE_COLS

data = load_all()
MIN_RAIN_HOURS = 3  # rainy camera-hours; same default as the Rain impact slider
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
HOURS = "06:00–21:00" if MOCK else "06:00–19:00 (analysis hours)"  # real: in_analysis rows
page_header("Does rain make Bangkok traffic worse?",
            f"100 BMA CCTV cameras · 25–31 Aug 2026 · {HOURS} · one frame per camera "
            "every ~10 min · times are Asia/Bangkok")
mock_banner(data, ["features", "sensitivity"])

feat = data["features"]
df = apply_filters(feat)
names = data["cameras"].set_index("camera_id")["location_short"].to_dict()
if df.empty:
    empty_state("No images match the sidebar filters. Select at least one day type and rain phase.")
    st.stop()

# ---- The answer first: pooled model estimate (all cameras, whole week) -----------
fx = load_rain_effect()
during = None if fx is None else fx.set_index("phase").loc["during"]
with st.container(border=True):
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        if during is None or pd.isna(during["pct"]):
            st.markdown("**The rain model could not be fitted on this data.**")
        else:
            has_ci = pd.notna(during["p_value"]) and pd.notna(during["ci_low"])
            clear = has_ci and during["p_value"] < 0.05
            verdict = ("the model estimates " + ("fewer" if during["pct"] < 0 else "more")
                       + " vehicles per image in rain hours (see limits below)"
                       if clear else "this week's data cannot tell")
            st.markdown(f"#### Short answer: {verdict}")
            def pct(v: float) -> str:
                return f"{v:+.1f}%".replace("-", "−")

            st.markdown(
                f"In hours with rain, vehicles per image changed by **{pct(during['pct'])}** "
                "compared with dry hours "
                + (f"(95% CI {pct(during['ci_low'])} to {pct(during['ci_high'])}, "
                   f"p = {during['p_value']:.3f}). " if has_ci
                   else "(too little rain data to give an interval). ")
                + ("" if clear or not has_ci else "The interval includes 0, so one week of "
                   "data cannot tell this apart from no change. ")
                + "Each camera is compared with itself at the same hour; the usual "
                "weekday/weekend pattern and each day's overall level are removed.")
            n_cells = during.get("n_cells")
            areas = int(n_cells) if pd.notna(n_cells) else 9
            st.caption("Vehicles per image measures how full the road looks, not speed. "
                       f"7 days, 100 cameras, about {areas} distinct rain areas: descriptive, "
                       "not causal. Sidebar filters do not change this estimate.")
            st.caption("Rain comes from a ~10 km weather grid: in a check of rainy-labelled "
                       "frames only about 1 in 4 showed a wet road, so a real effect would "
                       "look smaller here than it is."
                       + ("" if clear else " This week's data cannot rule it out."))
            if before_excludes_zero(fx):
                st.caption(BEFORE_NOTE)
    with right:
        if fx is not None and fx["pct"].notna().any():
            est = rain_effect_figure(fx)
            chart(est)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Images analysed", f"{len(df):,}")
c2.metric("Cameras", df["camera_id"].nunique())
c3.metric("Hours with rain somewhere",
          df.loc[df["is_raining"], "captured_at"].dt.floor("h").nunique(),
          help="Clock hours in which at least one camera had ≥ 0.5 mm of rain.")
c4.metric("Images taken in rain", f"{df['is_raining'].mean():.0%}",
          help="Share of the analysed images whose camera-hour had ≥ 0.5 mm of rain "
               "(Open-Meteo, ~10 km grid: rain in the area, not at the lens).")
st.caption(f"Filters: {filter_summary()}")

# ---- Week timeline (click a point or bar to see that hour's images) ------------
st.subheader("Rain and traffic over the week")
st.caption("Top: average vehicles per image across cameras, hour by hour. Bottom: average "
           "rain. Blue bands mark hours where rain reached 0.5 mm on average. Weekdays "
           "repeat the same shape (morning rise, evening peak); the weekend (29–30 Aug) is "
           "lower and has no commute peaks.")
hourly = (df.assign(ts=df["captured_at"].dt.floor("h").dt.tz_localize(None))
            .groupby("ts").agg(vehicles=("total", "mean"), rain_mm=("rain_mm", "mean")))
# Every hour, so the line breaks over the night (no images 21:00-06:00)
hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h"))
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                    vertical_spacing=0.05)
fig.add_scatter(x=hourly.index, y=hourly["vehicles"], name="Vehicles / image",
                mode="lines+markers", marker=dict(size=4), line=dict(color=INK, width=2),
                row=1, col=1)
fig.add_bar(x=hourly.index, y=hourly["rain_mm"], name="Rain (mm/h, mean of cameras)",
            marker_color=ACCENT, row=2, col=1)
for ts in hourly.index[hourly["rain_mm"] >= 0.5]:
    fig.add_vrect(x0=ts - pd.Timedelta(minutes=30), x1=ts + pd.Timedelta(minutes=30),
                  fillcolor=ACCENT_LIGHT, opacity=0.25, line_width=0, layer="below")
fig.update_layout(height=420, margin=dict(t=30), hovermode="closest",
                  legend=dict(orientation="h", y=1.08))
fig.update_yaxes(title_text="Vehicles / image", row=1, col=1)
fig.update_yaxes(title_text="Rain (mm/h)", rangemode="tozero", showgrid=False, row=2, col=1)
fig.update_xaxes(tickformat="%a %d", dtick=24 * 3600 * 1000, row=2, col=1)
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
st.caption("How busy the cameras are by day and hour, rain or not. Darker = more vehicles "
           "per image. This daily pattern is much larger than any rain effect, which is why "
           "rain hours must be compared with the same hour of the same camera.")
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
                  title="Weekday vs weekend",
                  color_discrete_map={"Weekday": INK, "Weekend": ACCENT})
    fig.update_layout(height=320)
    chart(fig)
    st.caption("Weekdays have a morning and an evening peak; the weekend starts later "
               "and stays lower.")
with right:
    mix = df.groupby("hour")[VEHICLE_COLS].mean().reset_index().melt(
        id_vars="hour", var_name="vehicle", value_name="count")
    fig = px.bar(mix, x="hour", y="count", color="vehicle",
                 labels={"count": "Vehicles / image", "hour": "Hour", "vehicle": ""},
                 title="Vehicle mix by hour",
                 color_discrete_map={"car": ACCENT, "motorcycle": ACCENT_LIGHT,
                                     "bus": MUTED, "truck": INK})
    fig.update_layout(height=320)
    chart(fig)
    st.caption("What YOLO counted: mostly cars, then motorcycles; buses and trucks are a "
               "small share at every hour.")

left, right = st.columns(2)
with left:
    st.subheader("Highest per-camera estimates (exploratory)")
    st.caption(f"Cameras with ≥ {MIN_RAIN_HOURS} rainy camera-hours (Rain impact default); "
               "sidebar filters do not apply.")
    sens = data["sensitivity"]
    if "q_value" not in sens:
        sens = sens.assign(q_value=float("nan"))
    top = (sens[sens["n_rain"] >= MIN_RAIN_HOURS].dropna(subset=["sensitivity_pct"])
           .sort_values("sensitivity_pct", ascending=False).head(5))
    top = top.assign(location_en=top["camera_id"].map(names).fillna(top["location_en"]))
    st.dataframe(top[["camera_id", "location_en", "sensitivity_pct", "p_value", "q_value"]],
                 hide_index=True, width="stretch",
                 column_config={
                     "camera_id": "Camera",
                     "location_en": st.column_config.TextColumn("Location", width="medium"),
                     "sensitivity_pct": st.column_config.NumberColumn(
                         "Δ vehicles in rain", format="%+.1f%%"),
                     "p_value": st.column_config.NumberColumn("p-value", format="%.3f"),
                     "q_value": st.column_config.NumberColumn(
                         "q-value (FDR)", format="%.3f",
                         help="Benjamini–Hochberg adjusted p-value across cameras")})
    n_est = int(sens["sensitivity_pct"].notna().sum())
    if sens["q_value"].notna().any():
        st.caption(f"{int(sens['q_value'].lt(0.05).sum())} of {n_est} cameras clearly "
                   f"different from 0 after correcting for testing {n_est} cameras "
                   "(q < 0.05).")
with right:
    st.subheader("Data sources")
    st.caption("real = pipeline output; provisional = computed live; mock = placeholders.")
    st.dataframe(pd.DataFrame([{"Table": t, "Source": s} for t, s in data["source"].items()]),
                 hide_index=True, width="stretch")
