"""Rain impact: traffic before / during / after rain, sensitivity map and flood hotspots."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.data import load_all
from core.images import image_results
from core.ui import (
    ACCENT,
    ACCENT_LIGHT,
    FLOOD,
    INK,
    MAP_PAD,
    MUTED,
    PHASE_COLORS,
    PHASE_LABELS,
    PHASE_ORDER,
    apply_filters,
    chart,
    empty_state,
    filter_summary,
    map_layout,
    mock_banner,
    page_header,
    point_hour,
    selected_points,
    url_write,
    vs_baseline,
)
from plotly.subplots import make_subplots

data = load_all()
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
page_header("Rain impact",
            "Vehicles compared with the same camera, hour and day type when dry "
            "(rain mostly falls in the quieter afternoon, so a plain average would hide it).")
mock_banner(data, ["features", "sensitivity", "flood"])

names = data["cameras"].set_index("camera_id")["location_en"].to_dict()
feat = data["features"]
feat = feat.assign(relative=vs_baseline(feat))  # baseline from all data, then filter
df = apply_filters(feat)
images = data["images"]

# Section switch instead of st.tabs: only the chosen section is drawn, so a map is
# never laid out inside a hidden tab (its auto-fit would use the wrong width).
SECTIONS = {"phases": ":material/water_drop: Rain phases",
            "map": ":material/map: Sensitivity map",
            "flood": ":material/flood: Flood hotspots"}
if st.session_state.get("section") not in SECTIONS:
    st.session_state["section"] = (st.query_params.get("section")
                                   if st.query_params.get("section") in SECTIONS else "phases")


def _section_to_url() -> None:
    # In the change callback (before the rerun), so the address bar is never one click behind
    url_write("section", st.session_state["section"], "phases")


section = st.segmented_control("Section", list(SECTIONS), format_func=SECTIONS.get,
                               key="section", required=True, label_visibility="collapsed",
                               persist_state="session", on_change=_section_to_url)
url_write("section", section, "phases")  # also after deep links / page switches

# ---- Rain phases ----------------------------------------------------------------
if section == "phases":
    st.caption(f"Filters: {filter_summary()}")
    if df.empty:
        empty_state("No images match the sidebar filters.")
    else:
        left, right = st.columns(2)
        with left:
            by_phase = (df.groupby("rain_phase", as_index=False)["relative"].mean()
                          .assign(pct=lambda d: (d["relative"] - 1) * 100,
                                  label=lambda d: d["rain_phase"].map(PHASE_LABELS)))
            fig = px.bar(by_phase, x="label", y="pct", color="rain_phase",
                         category_orders={"label": [PHASE_LABELS[p] for p in PHASE_ORDER]},
                         color_discrete_map=PHASE_COLORS,
                         labels={"pct": "% vs dry baseline", "label": ""},
                         title="Traffic by rain phase")
            fig.update_traces(texttemplate="%{y:+.1f}%", textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, height=340)
            chart(fig)
        with right:
            by_hour = df.groupby(["hour", "is_raining"], as_index=False)["total"].mean()
            by_hour["weather"] = by_hour["is_raining"].map({True: "Raining",
                                                            False: "Not raining"})
            fig = px.line(by_hour, x="hour", y="total", color="weather", markers=True,
                          color_discrete_map={"Raining": ACCENT, "Not raining": MUTED},
                          labels={"total": "Vehicles / image", "hour": "Hour of day",
                                  "weather": ""},
                          title="Hourly profile: raining vs not")
            fig.update_layout(height=340)
            chart(fig)

        st.subheader("One camera, one day")
        default_cam = data["sensitivity"].sort_values("sensitivity_pct").iloc[-1]["camera_id"]
        cams = sorted(df["camera_id"].unique(), key=int)
        c1, c2 = st.columns([2, 1])
        cam = c1.selectbox("Camera", cams,
                           index=cams.index(default_cam) if default_cam in cams else 0,
                           format_func=lambda c: f"{c} · {names.get(c, '')}", key="ri_cam")
        days = sorted(df.loc[df["camera_id"].eq(cam), "captured_at"].dt.date.unique())
        day = c2.selectbox("Day", days, index=len(days) - 1, key="ri_day",
                           format_func=lambda d: d.strftime("%a %d %b"))

        one = df[df["camera_id"].eq(cam) & df["captured_at"].dt.date.eq(day)]
        x = one["captured_at"].dt.tz_localize(None)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=x, y=one["rain_mm"], name="Rain (mm/h)", marker_color=ACCENT_LIGHT,
                    secondary_y=True)
        for col, color, width in [("car", ACCENT, 1), ("motorcycle", MUTED, 1),
                                  ("total", INK, 2)]:
            fig.add_trace(go.Scatter(x=x, y=one[col], name=col, mode="lines+markers",
                                     marker=dict(size=4), line=dict(color=color, width=width)),
                          secondary_y=False)
        fig.update_layout(height=360, margin=dict(t=30), hovermode="closest")
        fig.update_yaxes(title_text="Vehicles", secondary_y=False)
        fig.update_yaxes(title_text="Rain (mm/h)", secondary_y=True, showgrid=False,
                         tickformat=".0f")
        event = chart(fig, key=f"ri_day_{cam}_{day}", selectable=True)
        st.caption("Click a point to see this camera's images from that hour.")
        if pts := selected_points(event):
            hour = point_hour(pts[0])
            sel = images[images["camera_id"].eq(cam)
                         & images["captured_at"].dt.floor("h").eq(hour)]
            with st.container(border=True):
                st.markdown(f"**{cam} · {names.get(cam, '')}** · "
                            f"{hour:%a %d %b, %H:00–%H:59} · {len(sel)} image(s), "
                            "all quality states")
                image_results(sel, images, names, key="ri_day_imgs", mock=MOCK)

# ---- Sensitivity map ------------------------------------------------------------
if section == "map":
    sens = data["sensitivity"].copy()
    c1, c2 = st.columns(2)
    only_sig = c1.toggle("Only significant (p < 0.05)", value=False, key="ri_sig")
    min_n = c2.slider("Min. rainy images per camera", 0, int(sens["n_rain"].max()), 10,
                      key="ri_min_n")
    view = sens[sens["n_rain"] >= min_n]
    if only_sig:
        view = view[view["p_value"] < 0.05]
    if view.empty:
        empty_state("No camera passes these thresholds. Lower the minimum or switch off "
                    "'Only significant'.")
    else:
        lim = max(abs(sens["sensitivity_pct"]).quantile(0.95), 1)
        fig = px.scatter_map(
            view, lat="latitude", lon="longitude", color="sensitivity_pct", size="n_rain",
            size_max=16, color_continuous_scale="RdBu_r", range_color=(-lim, lim),
            hover_name="location_en", custom_data=["camera_id"],
            hover_data={"camera_id": True, "sensitivity_pct": ":+.1f", "p_value": ":.3f",
                        "n_rain": True, "latitude": False, "longitude": False},
            labels={"sensitivity_pct": "Δ %", "camera_id": "Camera", "n_rain": "Rainy images",
                    "p_value": "p-value"})
        map_layout(fig, view["latitude"], view["longitude"], height=540)
        fig.update_layout(coloraxis_colorbar=dict(title="Δ %", ticksuffix="%"))
        event = chart(fig, key="ri_map", selectable=True, is_map=True)
        st.caption(f"{len(view)} of {len(sens)} cameras shown · red = more vehicles in rain, "
                   "blue = fewer · click a camera to see its images")

        if pts := selected_points(event):
            cd = pts[0].get("customdata")
            cam = str(cd[0] if isinstance(cd, (list, tuple)) else cd) if cd is not None else None
            if cam in names:
                sel = apply_filters(images)
                sel = sel[sel["camera_id"].eq(cam) & sel["is_usable"]]
                with st.container(border=True):
                    st.markdown(f"**{cam} · {names.get(cam, '')}** · {len(sel):,} usable images "
                                f"({filter_summary()}; use the sidebar Rain phase filter to "
                                "narrow down)")
                    image_results(sel, images, names, key="ri_map_imgs", mock=MOCK)

        cfg = {"camera_id": "Camera",
               "location_en": st.column_config.TextColumn("Location", width="medium"),
               "sensitivity_pct": st.column_config.NumberColumn("Δ vehicles in rain",
                                                                format="%+.1f%%"),
               "p_value": st.column_config.NumberColumn("p-value", format="%.3f"),
               "n_rain": "Rainy images", "near_flood": "Near flood"}
        cols = ["camera_id", "location_en", "sensitivity_pct", "p_value", "n_rain", "near_flood"]
        left, right = st.columns(2)
        left.markdown("**Busier in rain**")
        left.dataframe(view.nlargest(10, "sensitivity_pct")[cols], hide_index=True,
                       width="stretch", column_config=cfg)
        right.markdown("**Emptier in rain**")
        right.dataframe(view.nsmallest(10, "sensitivity_pct")[cols], hide_index=True,
                        width="stretch", column_config=cfg)

# ---- Flood hotspots ---------------------------------------------------------------
if section == "flood":
    sens, flood = data["sensitivity"], data["flood"]
    # Real Traffy data may hold mis-geocoded points far from Bangkok: keep reports
    # within the camera area ± MAP_PAD so one outlier cannot zoom the map out
    in_area = (flood["latitude"].between(sens["latitude"].min() - MAP_PAD,
                                         sens["latitude"].max() + MAP_PAD)
               & flood["longitude"].between(sens["longitude"].min() - MAP_PAD,
                                            sens["longitude"].max() + MAP_PAD))
    n_out = int((~in_area).sum())
    flood = flood[in_area]
    st.caption("Traffy Fondue flood complaints, 25–31 Aug 2026. A camera is 'near flood' "
               "if a complaint is within 500 m."
               + (f" {n_out} report(s) outside the camera area are not shown." if n_out else ""))
    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lat=flood["latitude"], lon=flood["longitude"], mode="markers", name="Flood report",
        marker=dict(size=7, color=FLOOD, opacity=0.55), text=flood["description"],
        hoverinfo="text"))
    for near, color, label in [(True, ACCENT, "Camera near flood"),
                               (False, "#9aa5b1", "Other camera")]:
        s = sens[sens["near_flood"] == near]
        fig.add_trace(go.Scattermap(
            lat=s["latitude"], lon=s["longitude"], mode="markers", name=label,
            marker=dict(size=10, color=color), hoverinfo="text",
            text=s["camera_id"] + " · " + s["location_en"] + "<br>Δ "
            + s["sensitivity_pct"].map("{:+.1f}%".format)))
    # The view fits every point drawn (reports + cameras); panning is limited to the
    # camera area ± 0.35°, and reports outside that area are not drawn (see above)
    map_layout(fig, sens["latitude"], sens["longitude"], height=500)
    chart(fig, is_map=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Flood reports", f"{len(flood):,}")
    c2.metric("Cameras near flood", int(sens["near_flood"].sum()))
    gap = (sens.loc[sens["near_flood"], "sensitivity_pct"].mean()
           - sens.loc[~sens["near_flood"], "sensitivity_pct"].mean())
    c3.metric("Sensitivity gap (near − other)", f"{gap:+.1f} pp")

    box = sens.assign(group=sens["near_flood"].map({True: "Near flood", False: "Other"}))
    fig = px.box(box, x="group", y="sensitivity_pct", points="all", color="group",
                 color_discrete_map={"Near flood": ACCENT, "Other": "#9aa5b1"},
                 hover_name="location_en",
                 labels={"sensitivity_pct": "Δ vehicles in rain (%)", "group": ""},
                 title="Rain sensitivity: cameras near flood reports vs others")
    fig.update_layout(showlegend=False, height=360)
    chart(fig)
