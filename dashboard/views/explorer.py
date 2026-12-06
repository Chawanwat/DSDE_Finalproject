"""Image explorer: find CCTV frames by capture date / time, camera and status."""
import datetime as dt

import pandas as pd
import streamlit as st
from core.data import QUALITY_STATUS, load_all
from core.images import image_results
from core.ui import (
    DAY_LABELS,
    PHASE_LABELS,
    QUALITY_LABELS,
    active_filters,
    apply_filters,
    init_state,
    mock_banner,
    page_header,
    url_write,
)

data = load_all()
MOCK = data["source"]["features"] == "mock"  # counts / rain in the viewer
page_header("Image explorer",
            "Search the CCTV frames by capture time (taken from the file name, Asia/Bangkok). "
            "Cameras, day type and rain phase come from the sidebar filters; "
            "'Clear search' does not reset them.")
mock_banner(data, ["features"])

images = data["images"]
names = data["cameras"].set_index("camera_id")["location_short"].to_dict()
D0, D1 = images["day"].min().date(), images["day"].max().date()
# Default time window = the data's own capture-time range (about 06:00–21:01)
T0 = dt.time(*divmod(int(images["tod"].min()), 60))
T1 = dt.time(*divmod(int(images["tod"].max()), 60))
counts = images["status"].value_counts()
statuses = [s for s in QUALITY_STATUS if counts.get(s, 0) > 0]
DEFAULTS = {"x_dates": (D0, D1), "x_t0": T0, "x_t1": T1, "x_q": statuses}


def _clear() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def _url_date(key: str, fallback: dt.date) -> dt.date:
    try:
        d = dt.date.fromisoformat(st.query_params.get(key, ""))
        return min(max(d, D0), D1)
    except ValueError:
        return fallback


def _url_time(key: str, fallback: dt.time) -> dt.time:
    try:
        return dt.time.fromisoformat(st.query_params.get(key, ""))
    except ValueError:
        return fallback


# First visit in this session: start from the URL (refresh / shared link)
if "x_dates" not in st.session_state:
    st.session_state["x_dates"] = (_url_date("from", D0), _url_date("to", D1))
st.session_state.setdefault("x_t0", _url_time("t0", T0))
st.session_state.setdefault("x_t1", _url_time("t1", T1))
init_state("x_q", statuses, statuses)

# One Search button; the filters open when it is pressed (widgets inside a popover stay
# mounted, so the search survives closing it)
with st.popover("Search", icon=":material/search:", type="primary"):
    with st.form("x_search", border=False):
        st.date_input("Capture date or range", min_value=D0, max_value=D1, key="x_dates",
                      format="DD/MM/YYYY", persist_state="session",
                      help="Pick one day, or a start and an end day")
        c2, c3 = st.columns(2)
        c2.time_input("From (capture time)", key="x_t0", step=600, persist_state="session")
        c3.time_input("To (capture time)", key="x_t1", step=600, persist_state="session")
        st.pills("Image quality", statuses, selection_mode="multi",
                 format_func=lambda s: f"{QUALITY_LABELS[s]} ({counts[s]:,})", key="x_q",
                 persist_state="session")
        with st.container(horizontal=True):
            st.form_submit_button("Apply", type="primary", icon=":material/check:")
            st.form_submit_button("Clear search", icon=":material/restart_alt:",
                                  on_click=_clear,
                                  help="Resets date, time and image quality. The sidebar "
                                       "filters (cameras, day type, rain phase) stay as they "
                                       "are.")

# ---- Filter (vectorised over the whole image index) ------------------------------
dates = st.session_state.get("x_dates", DEFAULTS["x_dates"])
dates = dates if isinstance(dates, (list, tuple)) else (dates,)
d_from = dates[0] if len(dates) > 0 and dates[0] else D0
d_to = dates[1] if len(dates) > 1 and dates[1] else d_from
t_from = st.session_state.get("x_t0") or T0
t_to = st.session_state.get("x_t1") or T1
quality = st.session_state.get("x_q", statuses) or []

# Mirror the search into the URL so a refresh keeps it
url_write("from", d_from.isoformat(), D0.isoformat())
url_write("to", d_to.isoformat(), D1.isoformat())
url_write("t0", t_from.strftime("%H:%M"), T0.strftime("%H:%M"))
url_write("t1", t_to.strftime("%H:%M"), T1.strftime("%H:%M"))
url_write("x_q", list(quality), statuses)

if d_from > d_to:
    st.warning("The start date is after the end date. Pick the range again or use "
               "'Clear search'.", icon=":material/calendar_today:")
    st.stop()
if t_from > t_to:
    st.warning("'From' time is after 'To' time. Swap them to search.", icon=":material/schedule:")
    st.stop()

res = apply_filters(images)
m_from, m_to = t_from.hour * 60 + t_from.minute, t_to.hour * 60 + t_to.minute
res = res[res["day"].between(pd.Timestamp(d_from), pd.Timestamp(d_to))
          & res["tod"].between(m_from, m_to)
          & res["status"].isin(quality)]

# ---- Active filters + count ------------------------------------------------------
f = active_filters()
day_txt = f"{d_from:%d %b}" if d_from == d_to else f"{d_from:%d %b} – {d_to:%d %b}"
with st.container(horizontal=True, gap="small"):
    st.badge(day_txt, icon=":material/calendar_today:", color="gray")
    st.badge(f"{t_from:%H:%M}–{t_to:%H:%M}", icon=":material/schedule:", color="gray")
    st.badge(", ".join(QUALITY_LABELS[q] for q in quality) or "no quality status",
             icon=":material/verified:", color="gray")
    # Sidebar filters: one badge per group, so nothing is cut off on a narrow window
    st.badge(f"{len(f['cam'])} camera(s)" if f["cam"] else "All cameras",
             icon=":material/videocam:", color="gray")
    st.badge(" + ".join(DAY_LABELS[d] for d in f["day"]) or "No day type",
             icon=":material/event:", color="gray")
    st.badge(", ".join(PHASE_LABELS[p] for p in f["phase"]) or "No rain phase",
             icon=":material/rainy:", color="gray")
if not f["day"] or not f["phase"] or not quality:
    st.caption("A status group has nothing selected, so nothing can match. Use 'All' to reset it.")

st.markdown(f"**{len(res):,} images** from {res['camera_id'].nunique()} camera(s), "
            "grouped by camera, oldest first")
image_results(res, images, names, key="x_res", group_by_camera=True, mock=MOCK)
