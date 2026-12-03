"""Load the dashboard's tables: the real file when it exists, mock data otherwise.

| Table              | Real file                                   | Made by                  |
|--------------------|---------------------------------------------|--------------------------|
| features           | data/processed/traffic_features.parquet     | analysis/build_features  |
| sensitivity        | data/processed/camera_sensitivity.parquet   | analysis notebook        |
| flood              | data/external/flood_reports.parquet         | scrape/source3 (Traffy)  |
| cameras            | data/reference/cctv_info.csv                | given (always real)      |

A real file is used only if it has every column of its contract in
bkk_cctv.schemas; otherwise the page shows mock data and says so.
"""
import pandas as pd
import streamlit as st

from bkk_cctv.config import load_config
from bkk_cctv.schemas import CAMERA_SENSITIVITY, DASHBOARD_FEATURES, FLOOD_REPORTS
from core import mock


def _paths() -> dict:
    p = load_config()["paths"]
    return {
        "features": p["processed"] / "traffic_features.parquet",
        "sensitivity": p["processed"] / "camera_sensitivity.parquet",
        "flood": p["external"] / "flood_reports.parquet",
        "cameras": p["reference"] / "cctv_info.csv",
        "quality": p["interim"] / "quality.parquet",
    }


def _real(path, required: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df if all(c in df.columns for c in required) else None


@st.cache_data(show_spinner="Loading cameras…")
def load_cameras() -> pd.DataFrame:
    cams = pd.read_csv(_paths()["cameras"])
    cams["camera_id"] = cams["camera_id"].astype(str)
    # 1 camera has no English name and 4 say "connect BMAcctv": use the Thai name
    bad = cams["location_en"].isna() | cams["location_en"].eq("connect BMAcctv")
    cams.loc[bad, "location_en"] = cams.loc[bad, "location"]
    return cams


@st.cache_data(show_spinner="Loading data…")
def load_all() -> dict:
    """Return {"features", "sensitivity", "flood", "cameras", "source"}.

    source maps each table name to "real" or "mock".
    """
    p = _paths()
    cams = load_cameras()
    source = {}

    features = _real(p["features"], DASHBOARD_FEATURES)
    source["features"] = "real" if features is not None else "mock"
    if features is None:
        features = mock.mock_features(pd.read_parquet(p["quality"]), cams)
    features["camera_id"] = features["camera_id"].astype(str)

    flood = _real(p["flood"], FLOOD_REPORTS)
    source["flood"] = "real" if flood is not None else "mock"
    if flood is None:
        flood = mock.mock_flood_reports(cams, features)

    sens = _real(p["sensitivity"], CAMERA_SENSITIVITY)
    source["sensitivity"] = "real" if sens is not None else "mock"
    if sens is None:
        sens = mock.camera_sensitivity(features, cams, flood)
    sens["camera_id"] = sens["camera_id"].astype(str)

    return {"features": features, "sensitivity": sens, "flood": flood,
            "cameras": cams, "source": source}
