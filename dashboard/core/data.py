"""Load the dashboard's tables: the real file when it exists, mock data otherwise.

| Table              | Real file                                   | Made by                  |
|--------------------|---------------------------------------------|--------------------------|
| features           | data/processed/traffic_features.parquet     | analysis/build_features  |
| sensitivity        | data/processed/camera_sensitivity.parquet   | analysis (task 4)        |
| cameras            | data/reference/cctv_info.csv                | given (always real)      |
| images             | data/interim/quality.parquet (+ features)   | clean/quality_checks     |

A real file is used only if it has every column of its contract in
bkk_cctv.schemas; otherwise the page shows mock data and says so.

Rows: when the features table has `in_analysis` (prep flags from analysis/data_prep,
attached by build_features), every chart and the sensitivity use only those rows
(no night 19:00-21:01 frames, no camera-hours with < 4 usable images), the same rows
task 4 analyses. The Image explorer still lists every image.
"""
import numpy as np
import pandas as pd
import streamlit as st

from bkk_cctv.analysis.rain_sensitivity import camera_sensitivity, rain_effect_fe
from bkk_cctv.config import load_config
from bkk_cctv.schemas import CAMERA_SENSITIVITY, DASHBOARD_FEATURES, VEHICLE_COLS
from core import mock
from core.districts import assign_districts
from core.names import short_name

# Image quality status shown in the Image explorer, derived from the quality flags
# (first matching rule wins). A filter model only: nothing here is user-editable.
QUALITY_STATUS = ["usable", "frozen", "blurry", "dark", "unreadable"]


def _paths() -> dict:
    p = load_config()["paths"]
    return {
        "features": p["processed"] / "traffic_features.parquet",
        "sensitivity": p["processed"] / "camera_sensitivity.parquet",
        "cameras": p["reference"] / "cctv_info.csv",
        "quality": p["interim"] / "quality.parquet",
        "roads": p["reference"] / "camera_roads.csv",
    }


def _real(path, required: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df if all(c in df.columns for c in required) else None


@st.cache_data(show_spinner="Loading cameras…")
def load_cameras() -> pd.DataFrame:
    cams = pd.read_csv(_paths()["cameras"])
    # ip_address holds internal camera IPs: drop it so no page can ever show it
    cams = cams.drop(columns=["ip_address"], errors="ignore")
    cams["camera_id"] = cams["camera_id"].astype(str)
    # 1 camera has no English name and 4 say "connect BMAcctv": use the Thai name
    bad = cams["location_en"].isna() | cams["location_en"].eq("connect BMAcctv")
    cams.loc[bad, "location_en"] = cams.loc[bad, "location"]
    cams["location_short"] = cams["location_en"].map(short_name)  # place only, for pickers
    return assign_districts(cams)  # + district / district_en / zone (nearest centre)


@st.cache_data(show_spinner="Loading roads…")
def load_roads() -> pd.DataFrame | None:
    """Road piece each camera watches (scrape/osm_roads.py); None if not built yet."""
    path = _paths()["roads"]
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"camera_id": str})


@st.cache_data(show_spinner="Loading data…")
def load_all() -> dict:
    """Return {"features", "sensitivity", "cameras", "images", "source"}.

    source maps each table name to "real", "mock", or for sensitivity "provisional"
    (computed here from real features while task 4's file does not exist yet).
    features holds the analysis rows only (in_analysis) when that flag exists.
    """
    p = _paths()
    cams = load_cameras()
    source = {}
    quality = pd.read_parquet(p["quality"]) if p["quality"].exists() else None

    features = _real(p["features"], DASHBOARD_FEATURES)
    source["features"] = "real" if features is not None else "mock"
    if features is None:
        if quality is None:  # mock rows are built from the real image list
            st.error("No data yet: need data/interim/quality.parquet (mock mode) or "
                     "data/processed/traffic_features.parquet. See SETUP.md.")
            st.stop()
        features = mock.mock_features(quality, cams)
    features["camera_id"] = features["camera_id"].astype(str)
    all_rows = features
    if "in_analysis" in features:
        features = features[features["in_analysis"].astype(bool)].reset_index(drop=True)

    sens = _real(p["sensitivity"], CAMERA_SENSITIVITY)
    if sens is not None:
        source["sensitivity"] = "real"
    else:
        source["sensitivity"] = "provisional" if source["features"] == "real" else "mock"
        # mock features have no in_analysis column (all rows count); real features pass as is,
        # so a real file without in_analysis raises in camera_sensitivity
        if source["features"] == "mock":
            features = features.assign(in_analysis=True)
        try:
            sens = camera_sensitivity(features, cams)
        except ValueError:  # e.g. no dry camera-hours: every camera without an estimate
            sens = camera_sensitivity(features.iloc[:0], cams)
    sens["camera_id"] = sens["camera_id"].astype(str)

    return {"features": features, "sensitivity": sens, "cameras": cams,
            "images": build_images(quality, all_rows), "source": source}


@st.cache_data(show_spinner="Fitting the rain model…")
def load_rain_effect() -> pd.DataFrame | None:
    """Pooled model estimate per rain phase (rain_effect_fe: before / during / after vs dry).

    All cameras, whole week: sidebar filters do not apply. None when it cannot be fitted.
    """
    d = load_all()
    features = d["features"]
    if d["source"]["features"] == "mock":  # mock rows carry no prep flags
        features = features.assign(in_analysis=True)
    try:
        return rain_effect_fe(features)
    except (ValueError, KeyError, np.linalg.LinAlgError):
        return None


def build_images(quality: pd.DataFrame | None, features: pd.DataFrame) -> pd.DataFrame:
    """One row per image (all quality states), indexed by path, for the Image explorer.

    Vehicle counts come from features (usable images only; NaN otherwise). Rain
    is looked up per camera and hour (city-wide hour as fallback), so unusable
    frames still get a rain phase.
    All vectorised: ~61k rows.
    """
    flag_cols = ["readable", "too_dark", "too_blurry", "is_duplicate", "is_usable"]
    if quality is None:  # no quality table: every featured image counts as usable
        img = features[["path", "camera_id", "captured_at"]].copy()
        for c in flag_cols:
            img[c] = c in ("readable", "is_usable")
    else:
        img = quality[["path", "camera_id", "captured_at", *flag_cols]].copy()
    img["camera_id"] = img["camera_id"].astype(str)

    counts = features[["path", *VEHICLE_COLS, "total"]].drop_duplicates("path")
    img = img.merge(counts, on="path", how="left")

    # Rain: the camera's own value for that hour; if the camera has no usable frame
    # in that hour, fall back to the city-wide value for the hour (median mm, most
    # common phase), then to the nearest hour. So every frame has a rain phase.
    f = features.assign(_h=features["captured_at"].dt.floor("h"))
    rain = f.groupby(["camera_id", "_h"])[["rain_mm", "rain_phase"]].first()
    city = pd.DataFrame({
        "rain_mm": f.groupby("_h")["rain_mm"].median(),
        "rain_phase": f.groupby("_h")["rain_phase"].agg(lambda s: s.mode().iat[0]),
    }).sort_index()
    img["_h"] = img["captured_at"].dt.floor("h")
    img = img.join(rain, on=["camera_id", "_h"])
    missing = img["rain_phase"].isna()
    if missing.any() and len(city):
        near = city.index.get_indexer(img.loc[missing, "_h"], method="nearest")
        img.loc[missing, "rain_mm"] = city["rain_mm"].to_numpy()[near]
        img.loc[missing, "rain_phase"] = city["rain_phase"].to_numpy()[near]
    img = img.drop(columns="_h")

    img["is_weekend"] = img["captured_at"].dt.day_of_week >= 5
    img["status"] = np.select(
        [img["is_usable"], img["is_duplicate"], img["too_blurry"], img["too_dark"],
         ~img["readable"]],
        QUALITY_STATUS, default="unreadable")  # conditions in QUALITY_STATUS order
    # Precomputed for fast date / time-of-day search (capture time, Asia/Bangkok)
    local = img["captured_at"].dt.tz_localize(None)
    img["day"] = local.dt.normalize()
    img["tod"] = local.dt.hour * 60 + local.dt.minute
    img["_cam"] = pd.to_numeric(img["camera_id"], errors="coerce")
    img = img.sort_values(["_cam", "camera_id", "captured_at"]).drop(columns="_cam")
    img.index = pd.Index(img["path"].to_numpy(), name=None)  # look-up by path
    return img
