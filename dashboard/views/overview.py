"""Overview: headline numbers, the week of rain vs traffic and the normal day x hour rhythm."""
import pandas as pd
import plotly.express as px
import streamlit as st
from core import answer
from core.data import RAIN_SPINNER, load_all, load_rain_models
from core.images import image_results
from core.ui import (
    ACCENT,
    ACCENT_LIGHT,
    INK,
    MUTED,
    apply_filters,
    chart,
    class_effect_figure,
    empty_state,
    filter_summary,
    label,
    mock_banner,
    page_header,
    point_hour,
    rain_effect_figure,
    section,
    selected_points,
)
from plotly.subplots import make_subplots

from bkk_cctv.schemas import RAIN_THRESHOLD_MM, VEHICLE_COLS

data = load_all()
MIN_RAIN_HOURS = 3  # rainy camera-hours; same default as the Rain impact slider
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
HOURS = "06:00–21:00" if MOCK else "06:00–19:00 (analysis hours)"  # real: in_analysis rows
_days = data["features"]["captured_at"]
page_header("Are there more vehicles on Bangkok roads when it rains?",
            f"{data['features']['camera_id'].nunique()} BMA CCTV cameras · "
            f"{_days.min():%d}–{_days.max():%d %b %Y} · {HOURS} · one frame per camera "
            "every ~10 min · times are Asia/Bangkok")
mock_banner(data, ["features", "sensitivity"])

feat = data["features"]
df = apply_filters(feat)
names = data["cameras"].set_index("camera_id")["location_short"].to_dict()
if df.empty:
    empty_state("No images match the sidebar filters. Select at least one day type and rain phase.")
    st.stop()

# ---- The answer first: pooled model estimate (all cameras, whole week) -----------
# Every sentence with a direction or significance comes from core.answer (computed);
# inference = SEs clustered by date. Method details and the placebo: Rain impact page.
with st.spinner(RAIN_SPINNER):
    models = load_rain_models()
fx, by_class = models["total"], models["by_class"]
during = answer.phase_row(fx, "during")
rain = data["rain"]
storms = answer.storms(feat)
with st.container(border=True):
    if during is None:
        st.markdown("**The rain model could not be fitted on this data.**")
    else:
        left, right = st.columns([5, 4], gap="large", vertical_alignment="center")
        with left:
            st.subheader(answer.verdict(during))
            tiles = answer.tiles(during, by_class)
            for col, (name, value, note) in zip(st.columns(len(tiles) or 1), tiles, strict=False):
                col.metric(name, value, note, delta_color="off", delta_arrow="off")
            st.markdown(answer.headline_sentence(during, rain))
            if line := answer.worse_sentence(by_class, during):
                st.markdown(line)
            if line := answer.scope_sentence(storms):
                st.markdown(line)
        with right:
            label("Change vs dry hours",
                  "Model estimate per rain phase with its 95% CI (each day = one group). "
                  "A bar that crosses 0 = no clear change.",
                  answer.CAVEAT,
                  answer.limits_line(storms, rain) + " Sidebar filters do not apply.",
                  answer.GRID_NOTE + ("" if answer.is_clear(during) else " This week's data "
                                      "cannot rule it out.") if rain["source"] == "grid" else None)
            if fx is not None and fx["pct"].notna().any():
                chart(rain_effect_figure(fx, height=260))
        with st.expander("By vehicle class and same-hour comparison"):
            left, right = st.columns([5, 4], gap="large", vertical_alignment="center")
            with left:
                if line := answer.class_sentence(by_class, during):
                    st.markdown(line)
                if line := answer.within_hour_sentence(
                        answer.phase_row(models["date_hour"], "during"), during, storms):
                    st.markdown(line)
            with right:
                if by_class is not None and by_class["pct"].notna().any():
                    label("During rain, by vehicle class")
                    chart(class_effect_figure(by_class))

st.space("small")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Images analysed", f"{len(df):,}")
c2.metric("Cameras", df["camera_id"].nunique())
c3.metric("Hours with rain somewhere",
          df.loc[df["is_raining"], "captured_at"].dt.floor("h").nunique(),
          help="Clock hours in which at least one camera had ≥ 0.5 mm of rain.")
c4.metric("Images taken in rain", f"{df['is_raining'].mean():.0%}",
          help="Share of the analysed images whose camera-hour had ≥ 0.5 mm of rain. "
               + answer.rain_source_line(rain))
st.caption(f"Filters: {filter_summary()}")

# ---- Week timeline (click a point or bar to see that hour's images) ------------
hourly = (df.assign(ts=df["captured_at"].dt.floor("h").dt.tz_localize(None))
            .groupby("ts").agg(vehicles=("total", "mean"), rain_mm=("rain_mm", "mean")))
n_bands = int((hourly["rain_mm"] >= RAIN_THRESHOLD_MM).sum())
n_any = df.loc[df["is_raining"], "captured_at"].dt.floor("h").nunique()
days_txt = answer.daytype_sentence(df)
bands = (f"Blue bands mark the {n_bands} hours where that average reached 0.5 mm"
         + (f" (fewer than the {n_any} 'hours with rain somewhere' above, which also count "
            "hours when only a few cameras had rain). " if n_any > n_bands else ". ")
         if n_bands else "No hour has an average of 0.5 mm or more. ")
section("Rain and traffic over the week",
        "Top: average vehicles per image across cameras, hour by hour. Bottom: rain "
        f"averaged over the cameras. {bands}".rstrip(),
        "Click a point or bar to see the images captured in that hour.")
# Every hour, so the line breaks over the night (no images 21:00-06:00)
hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h"))
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                    vertical_spacing=0.05)
fig.add_scatter(x=hourly.index, y=hourly["vehicles"], name="Vehicles / image",
                mode="lines+markers", marker=dict(size=4), line=dict(color=INK, width=2),
                row=1, col=1)
fig.add_bar(x=hourly.index, y=hourly["rain_mm"], name="Rain (mm/h, mean of cameras)",
            marker_color=ACCENT, row=2, col=1)
for ts in hourly.index[hourly["rain_mm"] >= RAIN_THRESHOLD_MM]:
    fig.add_vrect(x0=ts - pd.Timedelta(minutes=30), x1=ts + pd.Timedelta(minutes=30),
                  fillcolor=ACCENT_LIGHT, opacity=0.25, line_width=0, layer="below")
fig.update_layout(height=420, margin=dict(t=30), hovermode="closest",
                  legend=dict(orientation="h", y=1.08))
fig.update_yaxes(title_text="Vehicles / image", row=1, col=1)
fig.update_yaxes(title_text="Rain (mm/h)", rangemode="tozero", showgrid=False, row=2, col=1)
fig.update_xaxes(tickformat="%a %d", dtick=24 * 3600 * 1000, row=2, col=1)
event = chart(fig, key="ov_week", selectable=True)

pts = selected_points(event)
if pts:
    hour = point_hour(pts[0])
    imgs = apply_filters(data["images"])
    imgs = imgs[imgs["is_usable"] & imgs["captured_at"].dt.floor("h").eq(hour)]
    with st.container(border=True):
        st.markdown(f"**Images from {hour:%a %d %b, %H:00–%H:59}** · {len(imgs):,} usable images")
        image_results(imgs, data["images"], names, key="ov_imgs", mock=MOCK)

# ---- Normal rhythm --------------------------------------------------------------
section("Normal rhythm of the city",
        "How busy the cameras are by day and hour, rain or not. Darker = more vehicles "
        "per image. This daily pattern is much larger than any rain effect, which is why "
        "rain hours must be compared with the same hour of the same camera.")
tab_heat, tab_days, tab_mix = st.tabs(["Day × hour", "Weekday vs weekend", "Vehicle mix"])
with tab_heat:
    day = df["captured_at"].dt.strftime("%a %d %b")
    heat = df.assign(day=day).pivot_table(index="day", columns="hour", values="total",
                                          aggfunc="mean")
    heat = heat.loc[sorted(heat.index, key=lambda s: s.split()[1])]
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="Hour of day", y="", color="Vehicles / image"))
    fig.update_layout(height=320, margin=dict(t=20))
    chart(fig)
with tab_days:
    wk = df.assign(day_type=df["is_weekend"].map({True: "Weekend", False: "Weekday"}))
    prof = wk.groupby(["hour", "day_type"], as_index=False)["total"].mean()
    fig = px.line(prof, x="hour", y="total", color="day_type", markers=True,
                  labels={"total": "Vehicles / image", "hour": "Hour of day", "day_type": ""},
                  color_discrete_map={"Weekday": INK, "Weekend": ACCENT})
    fig.update_layout(height=320, margin=dict(t=40))
    chart(fig)
    if days_txt:
        st.caption(days_txt)
with tab_mix:
    mix = df.groupby("hour")[VEHICLE_COLS].mean().reset_index().melt(
        id_vars="hour", var_name="vehicle", value_name="count")
    fig = px.bar(mix, x="hour", y="count", color="vehicle",
                 labels={"count": "Vehicles / image", "hour": "Hour of day", "vehicle": ""},
                 color_discrete_map={"car": ACCENT, "motorcycle": ACCENT_LIGHT,
                                     "bus": MUTED, "truck": INK})
    fig.update_layout(height=320, margin=dict(t=40))
    chart(fig)
    if mix := answer.mix_sentence(df, VEHICLE_COLS):
        st.caption(mix)

section("Largest per-camera changes (exploratory)",
        f"Cameras with ≥ {MIN_RAIN_HOURS} rainy camera-hours (Rain impact default), "
        "clearest first (lowest q-value, then largest change); sidebar filters do not "
        "apply.")
sens = data["sensitivity"]
pool = sens[sens["n_rain"] >= MIN_RAIN_HOURS].dropna(subset=["sensitivity_pct"])
top = (pool.assign(_abs=pool["sensitivity_pct"].abs())
           .sort_values(["q_value", "_abs"], ascending=[True, False], na_position="last")
           .head(5))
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
st.caption(answer.cameras_clear_line(sens, signs=True))

st.space("medium")
with st.expander("Data sources"):
    st.caption("real = pipeline output; provisional = computed live; mock = placeholders. "
               "rain: gauge = BMA rain gauges (preferred), grid = Open-Meteo ~10 km grid.")
    detail = {**data["detail"], "rain": answer.rain_source_line(rain).removeprefix("Rain: ")}
    st.dataframe(pd.DataFrame([{"Table": t, "Source": s, "Detail": detail.get(t, "")}
                               for t, s in data["source"].items()]),
                 hide_index=True, width="stretch")
