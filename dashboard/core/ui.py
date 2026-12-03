"""UI pieces every page shares: mock-data banner and the sidebar filters."""
import pandas as pd
import streamlit as st

PHASE_ORDER = ["before", "during", "after", "dry"]
PHASE_COLORS = {"before": "#9aa5b1", "during": "#2b6cb0", "after": "#63b3ed", "dry": "#d69e2e"}
BKK_CENTER = {"lat": 13.76, "lon": 100.54}


def mock_banner(data: dict, tables: list[str]) -> None:
    """Warn when any table this page uses is mock data."""
    mocked = [t for t in tables if data["source"][t] == "mock"]
    if mocked:
        st.warning(
            f"**MOCK DATA** — {', '.join(mocked)} are random placeholders "
            "(camera ids, times and locations are real). Do not use these numbers "
            "in slides.", icon="🧪")


def sidebar_filters(features: pd.DataFrame, cameras: pd.DataFrame) -> None:
    """Draw the global filters once (called from app.py, shared by all pages)."""
    st.sidebar.header("Filters")
    names = cameras.set_index("camera_id")["location_en"].to_dict()
    st.sidebar.multiselect(
        "Cameras (empty = all)", sorted(features["camera_id"].unique(), key=int),
        format_func=lambda c: f"{c} · {names.get(c, '')[:40]}", key="f_cameras")
    st.sidebar.radio("Days", ["All", "Weekday", "Weekend"], horizontal=True, key="f_days")


def vs_baseline(df: pd.DataFrame) -> pd.Series:
    """Vehicles as a ratio of the camera's dry baseline at the same hour and day type.

    Removes rush-hour and weekend effects, so rain is compared like for like
    (rain mostly falls in the afternoon, when traffic is lower anyway).
    """
    keys = ["camera_id", "hour", "is_weekend"]
    base = df[df["rain_phase"].eq("dry")].groupby(keys)["total"].mean().rename("_base")
    b = df.join(base, on=keys)["_base"]
    return df["total"] / b.where(b > 0)


def apply_filters(features: pd.DataFrame) -> pd.DataFrame:
    df = features
    if cams := st.session_state.get("f_cameras"):
        df = df[df["camera_id"].isin(cams)]
    days = st.session_state.get("f_days", "All")
    if days != "All":
        df = df[df["is_weekend"] == (days == "Weekend")]
    return df
