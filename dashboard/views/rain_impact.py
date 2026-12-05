"""Rain impact: rain phases, traffic vs normal (hour by hour) and rain sensitivity.

One section is drawn per run (picked with the switch at the top, kept in ?section=):
  phases   - traffic by rain phase, hourly profile, one camera / one day
  traffic  - animated dark map: each camera's road coloured by vehicles vs normal
  map      - rain sensitivity by district (hex tiles + zones) or by camera
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core import districts
from core.data import load_all, load_rain_effect, load_roads
from core.images import image_results
from core.maps import (
    SENS_LEVELS,
    SENS_NONE,
    TRAFFIC_LEVELS,
    TRAFFIC_NONE,
    hourly_map,
    level_code,
    point_traces,
    road_traces,
)
from core.ui import (
    ACCENT,
    ACCENT_LIGHT,
    BEFORE_NOTE,
    INK,
    MAP_PAD,
    MUTED,
    TZ,
    apply_filters,
    before_excludes_zero,
    chart,
    empty_state,
    filter_summary,
    map_layout,
    mock_banner,
    page_header,
    point_hour,
    rain_effect_figure,
    selected_points,
    url_write,
    vs_baseline,
)
from plotly.subplots import make_subplots

data = load_all()
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
names = data["cameras"].set_index("camera_id")["location_short"].to_dict()
images = data["images"]
feat = data["features"]
feat = feat.assign(relative=vs_baseline(feat))  # baseline from all data, then filter
df = apply_filters(feat)

SENS_COLS = {
    "camera_id": "Camera",
    "location_en": st.column_config.TextColumn("Location", width="medium"),
    "district_en": "District",
    "sensitivity_pct": st.column_config.NumberColumn("Δ vehicles in rain", format="%+.1f%%"),
    "p_value": st.column_config.NumberColumn("p-value", format="%.3f"),
    "q_value": st.column_config.NumberColumn("q-value (FDR)", format="%.3f"),
    "n_rain": "Rainy camera-hours",
}


# ---- Shared helpers ----------------------------------------------------------------
def clicked(event) -> list | None:
    """customdata of the clicked point as a list ([] / None when nothing usable)."""
    if not (pts := selected_points(event)):
        return None
    cd = pts[0].get("customdata")
    if cd is None:
        return None
    return list(cd) if isinstance(cd, (list, tuple)) else [cd]


def hour_images(cam: str, hour: pd.Timestamp, key: str) -> None:
    """Every image (all quality states) of one camera in one hour, in a bordered panel."""
    sel = images[images["camera_id"].eq(cam) & images["captured_at"].dt.floor("h").eq(hour)]
    with st.container(border=True):
        st.markdown(f"**{cam} · {names.get(cam, '')}** · {hour:%a %d %b, %H:00–%H:59} "
                    f"· {len(sel)} image(s), all quality states")
        image_results(sel, images, names, key=key, mock=MOCK)


def usable_images(cams) -> pd.DataFrame:
    """Usable images of the given cameras, sidebar filters applied."""
    sel = apply_filters(images)
    return sel[sel["camera_id"].isin(cams) & sel["is_usable"]]


# ---- Rain phases ---------------------------------------------------------------------
def phases_section() -> None:
    st.caption(f"Filters: {filter_summary()}")
    if df.empty:
        empty_state("No images match the sidebar filters.")
        return
    left, right = st.columns(2)
    with left:
        fx = load_rain_effect()
        if fx is None or fx["pct"].isna().all():
            empty_state("The rain model could not be fitted on this data.")
        else:
            chart(rain_effect_figure(fx, height=340))
            st.caption("Same estimate as the Overview: each camera compared with itself at "
                       "the same hour, weekday/weekend pattern and day level removed. Bars "
                       "crossing 0 = this week's data cannot tell it apart from no change. "
                       "All cameras, whole week: sidebar filters do not apply to this chart.")
            if before_excludes_zero(fx):
                st.caption(BEFORE_NOTE)
    with right:
        by_hour = df.groupby(["hour", "is_raining"], as_index=False)["total"].mean()
        by_hour["weather"] = by_hour["is_raining"].map({True: "Raining", False: "Not raining"})
        fig = px.line(by_hour, x="hour", y="total", color="weather", markers=True,
                      color_discrete_map={"Raining": ACCENT, "Not raining": MUTED},
                      labels={"total": "Vehicles / image", "hour": "Hour of day", "weather": ""},
                      title="Hourly profile: raining vs not")
        fig.update_layout(height=340)
        chart(fig)
        st.caption("Raw averages by hour (sidebar filters apply). Not adjusted for which "
                   "days it rained, so read it as a description, not as the rain effect.")
    one_camera_day()


def one_camera_day() -> None:
    st.subheader("One camera, one day")
    ranked = data["sensitivity"].dropna(subset=["sensitivity_pct"])
    default_cam = (ranked.nlargest(1, "sensitivity_pct")["camera_id"].iat[0]
                   if len(ranked) else None)
    cams = sorted(df["camera_id"].unique(), key=int)
    c1, c2 = st.columns([2, 1])
    cam = c1.selectbox("Camera", cams, index=cams.index(default_cam) if default_cam in cams else 0,
                       format_func=lambda c: f"{c} · {names.get(c, '')}", key="ri_cam")
    days = sorted(df.loc[df["camera_id"].eq(cam), "captured_at"].dt.date.unique())
    day = c2.selectbox("Day", days, index=len(days) - 1, key="ri_day",
                       format_func=lambda d: d.strftime("%a %d %b"))

    one = df[df["camera_id"].eq(cam) & df["captured_at"].dt.date.eq(day)]
    if one.empty:
        empty_state("No images of this camera on that day match the sidebar filters.")
        return
    half = pd.Timedelta(minutes=30)  # hourly values are drawn at the middle of their hour
    hourly = (one.assign(h=one["captured_at"].dt.tz_localize(None).dt.floor("h"))
                 .groupby("h").agg(total=("total", "mean"), rain=("rain_mm", "first"),
                                   wet=("is_raining", "first")))
    # this camera's usual level: dry-weather mean of the same hour and day type, whole week
    same = feat[feat["camera_id"].eq(cam) & feat["rain_phase"].eq("dry")
                & feat["is_weekend"].eq(bool(one["is_weekend"].iat[0]))]
    usual = same.groupby("hour")["total"].mean().reindex(hourly.index.hour)

    wet = hourly[hourly["wet"]]
    if wet.empty:
        st.markdown("**No rain at this camera on this day** (no hour with ≥ 0.5 mm).")
    else:
        dry = hourly[~hourly["wet"]]
        dry_txt = f" vs **{dry['total'].mean():.1f}** in the other hours" if len(dry) else ""
        st.markdown(
            f"**Rain in {len(wet)} hour(s)**, heaviest {wet['rain'].max():.1f} mm/h at "
            f"{wet['rain'].idxmax():%H:00}. Vehicles per image: **{wet['total'].mean():.1f}** "
            f"in the rainy hours{dry_txt} (one camera, one day: an example, not the result).")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=one["captured_at"].dt.tz_localize(None), y=one["total"], name="Each image",
        mode="markers", marker=dict(size=5, color=MUTED, opacity=0.35)), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=hourly.index + half, y=usual.to_numpy(), name="Usual for this hour (dry)",
        mode="lines", line=dict(color=MUTED, width=2, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=hourly.index + half, y=hourly["total"], name="Hourly average",
        mode="lines+markers", marker=dict(size=7), line=dict(color=INK, width=3)),
        row=1, col=1)
    fig.add_bar(x=hourly.index + half, y=hourly["rain"], name="Rain (mm/h)",
                marker_color=ACCENT, width=3600 * 1000 * 0.9, row=2, col=1)
    for h in wet.index:  # light blue band over the rainy hours, on both panels
        fig.add_vrect(x0=h, x1=h + 2 * half, fillcolor=ACCENT_LIGHT, opacity=0.25,
                      line_width=0, layer="below")
    fig.update_layout(height=440, margin=dict(t=30), hovermode="closest",
                      legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(title_text="Vehicles / image", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="Rain (mm/h)", rangemode="tozero", showgrid=False,
                     row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M", row=2, col=1)
    event = chart(fig, key=f"ri_day_{cam}_{day}", selectable=True)
    st.caption("Blue bands = hours with rain (≥ 0.5 mm). Black line above the dashed line = "
               "busier than this camera's usual dry level for that hour. Click a point to see "
               "the images from that hour.")
    if pts := selected_points(event):
        if (hour := point_hour(pts[0])) is not None:
            hour_images(cam, hour, key="ri_day_imgs")


# ---- Traffic vs normal (map A) -------------------------------------------------------
def traffic_section() -> None:
    st.caption("Each camera's vehicles in one hour compared with its normal: the dry-weather "
               "average of the same camera, hour and day type. Press Play or drag the slider "
               f"to move through the day. Sidebar filters apply ({filter_summary()}); cameras "
               "filtered out are drawn dim.")
    dates = sorted(feat["captured_at"].dt.date.unique())
    city_rain = (feat.assign(date=feat["captured_at"].dt.date)
                     .groupby(["date", "hour"])["rain_mm"].mean())
    if st.session_state.get("tv_day") not in dates:  # start on the rainiest day
        st.session_state["tv_day"] = city_rain.groupby(level=0).sum().idxmax()
    day = st.segmented_control("Day", dates, format_func=lambda d: d.strftime("%a %d %b"),
                               key="tv_day", required=True)

    rain_day = city_rain.loc[day]
    hours = [int(h) for h in rain_day.index]
    agg = (df[df["captured_at"].dt.date.eq(day)]
           .groupby(["camera_id", "hour"])
           .agg(rel=("relative", "mean"), total=("total", "mean")))
    cams = data["cameras"][data["cameras"]["camera_id"].isin(feat["camera_id"].unique())]
    cams = cams[["camera_id", "location_en", "latitude", "longitude"]].reset_index(drop=True)
    roads = load_roads()

    def traces_at(h: int) -> list:
        g = cams.join(agg.xs(h, level="hour") if h in agg.index.get_level_values("hour")
                      else agg.iloc[0:0].droplevel("hour"), on="camera_id")
        code = level_code(g["rel"], TRAFFIC_LEVELS)
        head = "<b>" + g["camera_id"] + "</b> · " + g["location_en"].str[:50] + f"<br>{h:02d}:00 · "
        text = np.where(g["rel"].isna(), head + "no data / filtered out",
                        head + ((g["rel"] - 1) * 100).map("{:+.0f}% vs normal".format)
                        + "<br>" + g["total"].map("{:.1f} vehicles / image".format))
        custom = np.column_stack([g["camera_id"], np.full(len(g), h)])
        if roads is not None:  # the road piece each camera watches, coloured
            return road_traces(roads, g, code, text, custom)
        return point_traces(g, code, TRAFFIC_LEVELS, TRAFFIC_NONE, text, customdata=custom)

    def title_at(h: int) -> str:
        mm = rain_day.get(h, 0.0)
        return f"<b>{h:02d}:00</b> · " + (f"raining {mm:.1f} mm/h" if mm >= 0.5 else "dry")

    start = int(rain_day.idxmax()) if rain_day.max() >= 0.5 else hours[0]
    fig = hourly_map(traces_at, title_at, hours, start, cams["latitude"], cams["longitude"],
                     pad=MAP_PAD)
    event = chart(fig, key=f"tv_map_{day}", selectable=True, is_map=True, zoomable=True)
    st.caption("Solid line: the ~600 m of road a camera sees. Faint line: the same road up to "
               "where the next camera takes over (max 1.2 km; nearest-camera estimate). Roads "
               "far from any camera are not coloured. Colours are vehicle counts vs normal, "
               "not speed. Scroll or use + / − to zoom; click a camera (white dot) to see its "
               "images from that hour.")

    rb = px.bar(x=[f"{h:02d}:00" for h in hours], y=rain_day.to_numpy(),
                labels={"x": "", "y": "mm/h"}, title="City-wide rain this day")
    rb.update_traces(marker_color=ACCENT_LIGHT, hovertemplate="%{x}: %{y:.1f} mm/h<extra></extra>")
    rb.update_layout(height=200, margin=dict(t=40, b=10))
    chart(rb)

    cd = clicked(event)
    if cd and len(cd) == 2 and str(cd[0]) in names:
        hour = pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=int(float(cd[1])))
        hour_images(str(cd[0]), hour, key="tv_imgs")


# ---- Rain sensitivity (map B) --------------------------------------------------------
MAP_VIEWS = {"districts": ":material/hexagon: By district",
             "cameras": ":material/location_on: By camera"}


def sensitivity_section() -> None:
    cameras = data["cameras"]
    sens = data["sensitivity"].merge(cameras[["camera_id", "district", "district_en", "zone"]],
                                     on="camera_id", how="left")
    if "q_value" not in sens:  # older file: significance falls back to the raw p-value
        sens = sens.assign(q_value=np.nan)
    if st.session_state.get("ri_mapview") not in MAP_VIEWS:
        st.session_state["ri_mapview"] = "districts"
    c1, c2 = st.columns([3, 2])  # wide enough for "By camera" at 900 px
    with c1:
        mode = st.segmented_control("View", list(MAP_VIEWS), format_func=MAP_VIEWS.get,
                                    key="ri_mapview", required=True, persist_state="session")
    n_max = int(sens["n_rain"].max()) if len(sens) else 0
    if n_max > 0:  # default 3 (the model minimum), never above the data (sparse real rain)
        min_n = c2.slider("Min. rainy camera-hours per camera", 0, n_max, min(3, n_max),
                          key="ri_min_n")
    else:
        min_n = 0
        c2.caption("No camera has rainy camera-hours yet.")
    st.caption("One value per camera over the whole week: the sidebar filters do not apply here.")
    view = sens[sens["n_rain"] >= min_n]
    if view.empty:
        empty_state("No camera has that many rainy camera-hours. Lower the minimum.")
        return

    if mode == "districts":
        district_view(view, cameras)
    else:
        camera_view(view)

    cols = list(SENS_COLS)
    if not _any_significant(view):
        st.caption("None is significant after correction; this ranking is compatible "
                   "with noise." if view["q_value"].notna().any() else
                   "None has p < 0.05; this ranking is compatible with noise.")
    left, right = st.columns(2)
    left.markdown("**Highest estimates**")
    left.dataframe(view.nlargest(10, "sensitivity_pct")[cols], hide_index=True,
                   width="stretch", column_config=SENS_COLS)
    right.markdown("**Lowest estimates**")
    right.dataframe(view.nsmallest(10, "sensitivity_pct")[cols], hide_index=True,
                    width="stretch", column_config=SENS_COLS)


def _any_significant(view: pd.DataFrame) -> bool:
    """Any camera below 0.05 on q (or on p when the file has no q_value)."""
    use_q = view["q_value"].notna().any()
    return bool(((view["q_value"] if use_q else view["p_value"]) < 0.05).any())


def district_view(view: pd.DataFrame, cameras: pd.DataFrame) -> None:
    summary = districts.summarise(view, cameras)
    event = chart(districts.hex_map(summary, INK), key="ri_hex", selectable=True)
    n_col = int(summary["mean_pct"].notna().sum())
    st.caption(f"Each hexagon is one of Bangkok's 50 districts, placed roughly where it is "
               f"(not to scale). Colour = mean rain sensitivity of its cameras; "
               f"{n_col} districts have at least {districts.MIN_CAMERAS} cameras. "
               "Cameras are assigned to the nearest district centre (approximate). "
               "Click a district to see its cameras. District means are not tested"
               + ("." if _any_significant(view)
                  else "; no camera is significant on its own."))

    info = districts.TABLE.set_index("district")
    cd = clicked(event)
    if cd and isinstance(cd[0], str) and cd[0] in info.index:
        code = cd[0]
        in_d = view[view["district"].eq(code)].sort_values("sensitivity_pct", ascending=False)
        with st.container(border=True):
            st.markdown(f"**{info.at[code, 'name_en']} · {info.at[code, 'name_th']}** "
                        f"· {info.at[code, 'zone']} · {len(in_d)} camera(s)")
            if in_d.empty:
                st.caption("No camera in this district passes the minimum.")
            else:
                cols = [c for c in SENS_COLS if c != "district_en"]
                st.dataframe(in_d[cols], hide_index=True, width="stretch",
                             column_config=SENS_COLS)
                image_results(usable_images(in_d["camera_id"]), images, names,
                              key="ri_hex_imgs", group_by_camera=True, mock=MOCK)

    st.markdown("**By zone**")
    st.caption(f"Zones group districts, so most have enough cameras for a test: one-sample "
               f"t-test of the camera means against 0 (p-value only with ≥ {districts.MIN_CAMERAS} "
               "cameras; cameras share rain areas, so this p-value is optimistic).")
    st.dataframe(districts.zone_table(view, cameras), hide_index=True, width="stretch",
                 column_config={
                     "zone": "Zone", "n_cams": "Cameras",
                     "mean_pct": st.column_config.NumberColumn("Mean Δ in rain",
                                                               format="%+.1f%%"),
                     "share_up": st.column_config.ProgressColumn(
                         "Cameras with estimate > 0", format="%.0f%%", min_value=0,
                         max_value=100),
                     "p_value": st.column_config.NumberColumn("p-value (mean ≠ 0)",
                                                              format="%.3f")})


def camera_view(view: pd.DataFrame) -> None:
    use_q = view["q_value"].notna().any()
    sig = (view["q_value"] if use_q else view["p_value"]) < 0.05
    code = level_code(view["sensitivity_pct"].where(sig), SENS_LEVELS)
    text = ("<b>" + view["camera_id"] + "</b> · " + view["location_en"].str[:50]
            + "<br>" + view["district_en"] + "<br>Δ "
            + view["sensitivity_pct"].map("{:+.1f}%".format) + " in rain · p = "
            + view["p_value"].map("{:.3f}".format) + " · q = "
            + view["q_value"].map("{:.3f}".format) + " · "
            + view["n_rain"].astype(str) + " rainy camera-hours")
    fig = go.Figure(point_traces(view, code, SENS_LEVELS, SENS_NONE, text))
    map_layout(fig, view["latitude"], view["longitude"], height=560)
    event = chart(fig, key="ri_map", selectable=True, is_map=True)
    n_est = int(view["sensitivity_pct"].notna().sum())
    if use_q:
        st.caption(f"{int(sig.sum())} of {n_est} cameras clearly different from 0 after "
                   f"correcting for testing {n_est} cameras (q < 0.05), "
                   "coloured; the rest are small grey dots. Exploratory per-camera estimates "
                   "(hour, weekday/weekend and date adjusted). Click a camera to see its images.")
    else:
        st.caption(f"{int(sig.sum())} of {n_est} cameras with p < 0.05 (no FDR correction "
                   "available), coloured; the rest are small grey dots. Click a camera to "
                   "see its images.")

    cd = clicked(event)
    if cd and str(cd[0]) in names:
        cam = str(cd[0])
        sel = usable_images([cam])
        with st.container(border=True):
            st.markdown(f"**{cam} · {names.get(cam, '')}** · {len(sel):,} usable images "
                        f"({filter_summary()}; use the sidebar Rain phase filter to narrow down)")
            image_results(sel, images, names, key="ri_map_imgs", mock=MOCK)


# ---- Page ----------------------------------------------------------------------------
# Section switch instead of st.tabs: only the chosen section is drawn, so a map is
# never laid out inside a hidden tab (its auto-fit would use the wrong width).
SECTIONS = {"phases": (":material/water_drop: Rain phases", phases_section),
            "traffic": (":material/traffic: Traffic vs normal", traffic_section),
            "map": (":material/hexagon: Rain sensitivity", sensitivity_section)}


def _section_to_url() -> None:
    # In the change callback (before the rerun), so the address bar is never one click behind
    url_write("section", st.session_state["section"], "phases")


page_header("Rain impact",
            "Rain hours compared with dry hours of the same camera, hour and day type "
            "(rain falls mostly around midday and the afternoon, so a plain average mixes "
            "rain with time of day).")
mock_banner(data, ["features", "sensitivity"])
if st.session_state.get("section") not in SECTIONS:
    st.session_state["section"] = (st.query_params.get("section")
                                   if st.query_params.get("section") in SECTIONS else "phases")
section = st.segmented_control("Section", list(SECTIONS),
                               format_func=lambda s: SECTIONS[s][0], key="section",
                               required=True, label_visibility="collapsed",
                               persist_state="session", on_change=_section_to_url)
url_write("section", section, "phases")  # also after deep links / page switches
SECTIONS[section][1]()
