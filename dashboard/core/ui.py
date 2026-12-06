"""UI pieces every page shares: theme, chart helpers, mock banner and the status filters.

Filters are a *filter model derived from the data* (day type, rain phase, image
quality). Their selection is mirrored into the URL query string, so it survives
a page refresh and can be shared as a link.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from bkk_cctv.schemas import TZ

# ---- Look and feel (one accent colour, neutral greys) ------------------------
ACCENT = "#2563eb"          # same as primaryColor in .streamlit/config.toml
ACCENT_LIGHT = "#93c5fd"
INK = "#1f2933"
MUTED = "#64748b"
GRID = "#eef0f3"
MAP_PAD = 0.35              # degrees around the cameras: how far the maps can pan

PHASE_ORDER = ["before", "during", "after", "dry"]
PHASE_LABELS = {"before": "Before rain", "during": "During rain",
                "after": "After rain", "dry": "Dry"}
PHASE_COLORS = {"before": "#94a3b8", "during": ACCENT, "after": ACCENT_LIGHT, "dry": "#d6dae0"}
DAY_TYPES = ["weekday", "weekend", "holiday"]
DAY_LABELS = {"weekday": "Weekday", "weekend": "Weekend", "holiday": "Holiday"}
QUALITY_LABELS = {"usable": "Usable", "blurry": "Blurry", "frozen": "Frozen / duplicate",
                  "dark": "Too dark", "unreadable": "Unreadable"}

pio.templates["bkk"] = go.layout.Template(layout=dict(
    font=dict(family="Source Sans, Source Sans Pro, sans-serif", size=13, color=INK),
    # Title pinned to the very top, legend just above the plot: they never overlap
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left", xref="paper",
               y=0.985, yanchor="top", yref="container"),
    colorway=[ACCENT, MUTED, ACCENT_LIGHT, "#cbd5e1", "#1e3a8a"],
    paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks=""),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks=""),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
    margin=dict(l=10, r=10, t=80, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12),
    coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0)),
))
pio.templates.default = "plotly_white+bkk"

# Map: never let the mouse wheel zoom the map (it hijacked page scrolling and
# zoomed out to Nakhon Nayok / Chon Buri), and drop the busy modebar.
MAP_CONFIG = {"scrollZoom": False, "displayModeBar": False}
# Zoomable maps: wheel + zoom buttons, but map.bounds (map_layout / maps.hourly_map) keeps the view
# inside the camera area ± MAP_PAD, so it can no longer drift off to other provinces
MAP_ZOOM_CONFIG = {"scrollZoom": True, "displayModeBar": True, "displaylogo": False,
                   "modeBarButtonsToRemove": ["toImage"]}
CHART_CONFIG = {"displayModeBar": False}  # minimal: no toolbar over the charts

# Readable line length on wide screens, more air between blocks, quieter chrome.
# Only layout / spacing: colours and fonts stay in .streamlit/config.toml.
_PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1180px; padding-top: 4.5rem;
                                      padding-bottom: 4rem;}
[data-testid="stMainBlockContainer"] h1 {letter-spacing: -0.01em;}
[data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3
    {padding-top: 0.2rem; padding-bottom: 0.2rem;}
[data-testid="stMetricLabel"] p {color: #64748b; font-size: 0.82rem;}
[data-testid="stMetricDelta"] {color: #64748b; font-size: 0.8rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p
    {color: #64748b; opacity: 1;}
[data-testid="stPopover"] button[kind="tertiary"]
    {color: #94a3b8; padding: 0 0.15rem; min-height: 1.6rem;}
[data-testid="stPopover"] button[kind="tertiary"]:hover {color: #2563eb;}
[data-testid="stExpander"] details {border-color: #eef0f3;}
[data-testid="stDataFrame"] {border-radius: 0.5rem;}
</style>
"""


def page_style() -> None:
    """Shared page layout (called once per run in app.py)."""
    st.html(_PAGE_CSS)


def chart(fig, key: str | None = None, selectable: bool = False, is_map: bool = False,
          zoomable: bool = False):
    """st.plotly_chart with the shared template (Streamlit's own theme off).

    selectable=True: a click on a point/bar reruns the page and returns the
    selection event (kept in session state under ``key``).
    """
    config = (MAP_ZOOM_CONFIG if zoomable else MAP_CONFIG) if is_map else CHART_CONFIG
    kw = dict(width="stretch", theme=None, key=key, config=config)
    if selectable:
        kw.update(on_select="rerun", selection_mode="points")
    return st.plotly_chart(fig, **kw)


def selected_points(event) -> list[dict]:
    """Points of a plotly_chart selection event ([] when nothing is selected)."""
    try:
        return list(event.selection.points)
    except AttributeError:
        return []


def point_hour(point: dict) -> pd.Timestamp | None:
    """Hour (Asia/Bangkok) of a clicked point on a time axis.

    Charts plot tz-naive Bangkok wall time, so the x value is read back as such.
    """
    try:
        ts = pd.Timestamp(point["x"])
    except (KeyError, ValueError, TypeError):
        return None
    ts = ts.tz_localize(TZ) if ts.tz is None else ts.tz_convert(TZ)
    return ts.floor("h")


def map_layout(fig, lat: pd.Series, lon: pd.Series, height: int) -> None:
    """Shared map look: light basemap, view fitted to the points, panning limited to Bangkok.

    The fit is done in the browser (map.fitbounds="locations"), so it uses the real
    chart width: a narrow window with the sidebar open and a wide screen both frame
    the cameras. Any center/zoom (e.g. set by plotly.express) is removed, because
    it would switch the auto-fit off.
    """
    pad = MAP_PAD
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0),
        map=dict(style="carto-positron", fitbounds="locations",
                 bounds=dict(west=lon.min() - pad, east=lon.max() + pad,
                             south=lat.min() - pad, north=lat.max() + pad)),
        legend=dict(orientation="h", y=1, yanchor="bottom", x=0))
    fig.layout.map.center = None
    fig.layout.map.zoom = None


# ---- Page furniture ------------------------------------------------------------
def info(*texts: str | None) -> None:
    """Explanations live behind a small (i) button instead of grey text on the page."""
    texts = [t for t in texts if t]
    if texts:
        with st.popover("", icon=":material/info:", type="tertiary"):
            for t in texts:
                st.markdown(t)


def _heading(kind, title: str, texts) -> None:
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        kind(title, width="content")
        info(*texts)


def page_header(title: str, *texts: str | None) -> None:
    _heading(st.title, title, texts)


def section(title: str, *texts: str | None) -> None:
    """Subheader with its explanation behind an (i) button; air above it."""
    st.space("medium")
    _heading(st.subheader, title, texts)


def label(title: str, *texts: str | None) -> None:
    """Small bold label above a chart / table, explanation behind an (i) button."""
    _heading(lambda t, width: st.markdown(f"**{t}**", width=width), title, texts)


def mock_banner(data: dict, tables: list[str]) -> None:
    """Small but clearly visible note when any table this page uses is mock data."""
    mocked = [t for t in tables if data["source"][t] == "mock"]
    if mocked:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.badge("Mock data", icon=":material/science:", color="orange")
            st.caption(f"{', '.join(mocked)}: random placeholders (camera ids, times and "
                       "locations are real). Do not use these numbers in slides.")
    if "sensitivity" in tables and data["source"]["sensitivity"] == "provisional":
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.badge("Provisional", icon=":material/hourglass_top:", color="blue")
            st.caption("sensitivity: computed live with the Task 4 function because "
                       "camera_sensitivity.parquet is missing, lacks the contract columns, "
                       "or was built from a different rain source; re-run notebook 04.")


def empty_state(message: str) -> None:
    st.info(message, icon=":material/filter_alt_off:")


# ---- Status filters (pills, kept in the URL) --------------------------------------
# Streamlit's own bind="query-params" ignores values set from callbacks (All / None)
# and is lost on a page switch, so the URL is synced here: read once per session
# (refresh / shared link), written back on every run.
_NONE = "none"  # URL value for "nothing selected" (?phase=none)


def url_list(key: str, options: list[str]) -> list[str] | None:
    """Valid values of a repeated query parameter, [] for ?key=none, None if absent/invalid."""
    vals = st.query_params.get_all(key)
    if not vals:
        return None
    if vals == [_NONE]:
        return []
    ok = [v for v in options if v in vals]  # unknown values are ignored
    return ok or None


def url_write(key: str, value: list[str] | str | None, default) -> None:
    """Mirror a filter value into the URL (removed when it equals the default)."""
    if value == default or (isinstance(value, list) and set(value) == set(default or [])
                            and len(value) == len(default or [])):
        st.query_params.pop(key, None)
    elif isinstance(value, list):
        st.query_params[key] = [str(v) for v in value] or _NONE
    else:
        st.query_params[key] = str(value)


def init_state(key: str, options: list[str], default: list[str]) -> None:
    """First run of a session: take the selection from the URL, else the default."""
    if key not in st.session_state:
        from_url = url_list(key, options)
        st.session_state[key] = default if from_url is None else from_url


def _set(key: str, value: list) -> None:
    st.session_state[key] = value


def status_pills(label: str, options: list[str], labels: dict, key: str,
                 container=st) -> list[str]:
    """Multi-select pills (selected = filled accent) + All / None actions, synced to ?key=."""
    init_state(key, options, list(options))
    with container.container(gap="small"):
        st.pills(label, options, selection_mode="multi", format_func=lambda o: labels.get(o, o),
                 key=key, width="stretch")
        with st.container(horizontal=True, gap="small"):
            st.button("All", key=f"{key}_all", type="tertiary", icon=":material/done_all:",
                      on_click=_set, args=(key, list(options)))
            st.button("None", key=f"{key}_none", type="tertiary", icon=":material/close:",
                      on_click=_set, args=(key, []))
    sel = list(st.session_state.get(key) or [])
    url_write(key, sel, list(options))
    return sel


def sidebar_filters(features: pd.DataFrame, cameras: pd.DataFrame) -> None:
    """Global filters, drawn once in app.py (every run) and shared by every page."""
    sb = st.sidebar
    sb.subheader("Filters")
    names = cameras.set_index("camera_id")["location_short"].to_dict()
    cams = sorted(features["camera_id"].unique(), key=int)
    init_state("cam", cams, [])
    sb.multiselect("Cameras", cams, format_func=lambda c: f"{c} · {names.get(c, '')[:40]}",
                   key="cam", placeholder="All cameras")
    url_write("cam", list(st.session_state.get("cam") or []), [])
    status_pills("Day type", DAY_TYPES, DAY_LABELS, key="day", container=sb)
    if "is_holiday" not in features or not features["is_holiday"].any():
        sb.caption("No public holiday falls in this week's data, so Holiday matches no images.")
    status_pills("Rain phase", PHASE_ORDER, PHASE_LABELS, key="phase", container=sb)


def active_filters() -> dict:
    """Current global filter selection (from session state / URL)."""
    return {"cam": st.session_state.get("cam") or [],
            "day": st.session_state.get("day", DAY_TYPES),
            "phase": st.session_state.get("phase", PHASE_ORDER)}


def day_type(df: pd.DataFrame) -> pd.Series:
    """weekday / weekend / holiday per row; a public holiday (is_holiday) wins over the weekday."""
    kind = df["is_weekend"].map({True: "weekend", False: "weekday"})
    if "is_holiday" in df:
        kind = kind.mask(df["is_holiday"].fillna(False).astype(bool), "holiday")
    return kind


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the sidebar filters (vectorised). Works on features and on the image index."""
    f = active_filters()
    mask = pd.Series(True, index=df.index)
    if f["cam"]:
        mask &= df["camera_id"].isin(f["cam"])
    if set(f["day"]) != set(DAY_TYPES):
        mask &= day_type(df).isin(f["day"])
    if set(f["phase"]) != set(PHASE_ORDER):
        mask &= df["rain_phase"].isin(f["phase"])
    return df[mask]


def filter_summary() -> str:
    f = active_filters()
    parts = [f"{len(f['cam'])} camera(s)" if f["cam"] else "all cameras",
             " + ".join(DAY_LABELS[d] for d in f["day"]) or "no day type",
             ", ".join(PHASE_LABELS[p] for p in f["phase"]) or "no rain phase"]
    return " · ".join(parts)


def _estimate_figure(x: pd.Series, est: pd.DataFrame, colors: list, size: int, height: int,
                     y_title: str):
    """Markers with 95% CI bars and a +x.x% label, 0 line; one point per row of est."""
    fig = go.Figure(go.Scatter(
        x=x, y=est["pct"], mode="markers+text",
        text=est["pct"].map("{:+.1f}%".format), textposition="middle right",
        marker=dict(size=size, color=colors),
        error_y=dict(type="data", symmetric=False, array=est["ci_high"] - est["pct"],
                     arrayminus=est["pct"] - est["ci_low"], color=MUTED, thickness=2),
        hovertemplate="%{x}: %{y:+.1f}%<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    fig.update_layout(height=height, margin=dict(t=10, b=10), showlegend=False)
    fig.update_yaxes(title_text=y_title, ticksuffix="%")
    fig.update_xaxes(range=[-0.5, len(est) - 0.3])  # room for the last value label
    return fig


def rain_effect_figure(fx: pd.DataFrame, height: int = 230):
    """Model estimate per rain phase (data.load_rain_models()["total"]), 95% CI bars."""
    return _estimate_figure(fx["phase"].map(PHASE_LABELS), fx,
                            [PHASE_COLORS[p] for p in fx["phase"]], 11, height,
                            "Change in vehicles / image")


CLASS_FIG_LABELS = {"total": "All vehicles", "car": "Cars", "motorcycle": "Motorcycle class",
                    "bus": "Buses", "truck": "Trucks", "occupancy": "Road cover"}


def class_effect_figure(by_class: pd.DataFrame, height: int = 250):
    """'During rain' estimate per outcome (data.load_rain_models()["by_class"]), 95% CI bars.

    Filled accent = clear (p < 0.05), light = not clear; 'All vehicles' in ink.
    """
    bc = by_class.dropna(subset=["pct"])
    clear = bc["p_value"].lt(0.05) & bc["ci_low"].notna()
    colors = [INK if o == "total" else (ACCENT if c else ACCENT_LIGHT)
              for o, c in zip(bc["outcome"], clear, strict=True)]
    return _estimate_figure(bc["outcome"].map(CLASS_FIG_LABELS), bc, colors, 10, height,
                            "Change vs dry hours")


def vs_baseline(df: pd.DataFrame) -> pd.Series:
    """Vehicles as a ratio of the camera's dry baseline at the same hour and day type.

    Removes rush-hour and weekend effects, so rain is compared like for like
    (rain falls mostly in the afternoon, so a plain average mixes rain with
    time of day).

    When a camera has no dry image at that hour for that day type (e.g. it rained on both
    weekend afternoons), the baseline is its dry level at that hour on the other day type,
    scaled by the camera's own weekend / weekday ratio over the hours where it has both
    (city-wide ratio if it has none). Without this the whole map is "no data" in a storm.
    """
    keys = ["camera_id", "hour"]
    dry = df[df["rain_phase"].eq("dry")]
    base = dry.groupby([*keys, "is_weekend"])["total"].mean().unstack("is_weekend")
    base = base.reindex(columns=[False, True])
    both = base.dropna()
    sums = both.groupby("camera_id").sum()
    cam_ratio = sums[True] / sums[False].where(sums[False] > 0)
    city = both[True].sum() / both[False].sum() if both[False].sum() > 0 else np.nan
    ratio = cam_ratio.reindex(base.index.get_level_values("camera_id")).fillna(city).to_numpy()
    filled = base.copy()
    filled[True] = base[True].fillna(base[False] * ratio)
    filled[False] = base[False].fillna(base[True] / np.where(ratio > 0, ratio, np.nan))
    lookup = filled.stack(future_stack=True).rename("_base")
    lookup.index = lookup.index.set_names([*keys, "is_weekend"])
    b = df.join(lookup, on=[*keys, "is_weekend"])["_base"]
    return df["total"] / b.where(b > 0)
