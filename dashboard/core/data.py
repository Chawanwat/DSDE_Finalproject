"""Load the dashboard's tables: the real file when it exists, mock data otherwise.

| Table              | Real file                                   | Made by                  |
|--------------------|---------------------------------------------|--------------------------|
| features           | data/processed/traffic_features_gauge.parquet | build_features --rain gauge |
|                    | else data/processed/traffic_features.parquet | build_features (grid)    |
| sensitivity        | data/processed/camera_sensitivity.parquet   | analysis (task 4)        |
| cameras            | data/reference/cctv_info.csv                | given (always real)      |
| images             | data/interim/quality.parquet (+ features)   | clean/quality_checks     |

A real file is used only if it has every column of its contract in
bkk_cctv.schemas; otherwise the page shows mock data and says so.

Rain source: the features file built with BMA rain gauges (traffic_features_gauge.parquet,
rain from the camera's nearest gauge) is preferred; without it the Open-Meteo ~10 km grid
version (traffic_features.parquet) is used. data["rain"]["source"] (also
data["source"]["rain"]) says which: "gauge" | "grid" | "mock".

Rows: when the features table has `in_analysis` (prep flags from analysis/data_prep,
attached by build_features), every chart and the sensitivity use only those rows
(no night 19:00-21:01 frames, no camera-hours with < 4 usable images), the same rows
task 4 analyses. The Image explorer still lists every image.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor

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
        "features_gauge": p["processed"] / "traffic_features_gauge.parquet",  # preferred
        "features": p["processed"] / "traffic_features.parquet",               # grid rain
        "weather_gauge": p["external"] / "weather_gauge.parquet",  # gauge distance only
        "sensitivity": p["processed"] / "camera_sensitivity.parquet",
        "cameras": p["reference"] / "cctv_info.csv",
        "quality": p["interim"] / "quality.parquet",
        "roads": p["reference"] / "camera_roads.csv",
    }


def _real(path, required: list[str]) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    df = pd.read_parquet(path)
    return df if all(c in df.columns for c in required) else None


def _one_blas_thread():
    """Limit BLAS to 1 thread while fitting: in the dashboard container (no
    OPENBLAS_NUM_THREADS) a multi-threaded BLAS made one rain_effect_fe fit take ~25 s
    instead of ~6 s. threadpoolctl is in requirements.txt; without it nothing changes."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1)


def _gauge_distance(path, camera_ids) -> dict:
    """Median / max camera→gauge distance (km) and number of gauges, from weather_gauge."""
    if path is None or not path.exists():
        return {}
    try:
        w = pd.read_parquet(path, columns=["camera_id", "station_id", "station_km"])
    except (KeyError, ValueError, OSError):
        return {}
    w = w[w["camera_id"].astype(str).isin(set(camera_ids))]
    km = w.groupby(w["camera_id"].astype(str))["station_km"].median().dropna()
    if km.empty:
        return {}
    return {"median_km": float(km.median()), "max_km": float(km.max()),
            "n_gauges": int(w["station_id"].nunique())}


def rainy_camera_hours(features: pd.DataFrame) -> pd.Series:
    """Distinct 'during' camera × clock hours per camera (the n_rain of camera_sensitivity)."""
    wet = features[features["rain_phase"].eq("during")]
    hours = wet["captured_at"].dt.floor("h")
    return (wet.assign(_h=hours).drop_duplicates(["camera_id", "_h"])
               .groupby(wet["camera_id"].astype(str)).size())


def _same_rain(sens: pd.DataFrame, features: pd.DataFrame) -> bool:
    """True when the file's n_rain equals the rainy camera-hours of the features in use.

    A camera_sensitivity.parquet built from the other rain source (grid vs gauge) or from
    an older features table fails this, so the page computes it live instead.
    """
    live = rainy_camera_hours(features)
    filed = sens.set_index(sens["camera_id"].astype(str))["n_rain"]
    both = pd.concat([live.rename("live"), filed.rename("file")], axis=1).fillna(0)
    return bool((both["live"] == both["file"]).all())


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
    """Return {"features", "sensitivity", "cameras", "images", "source", "rain"}.

    source maps each table name to "real", "mock", or for sensitivity "provisional"
    (computed here from real features when task 4's file is missing, lacks the contract
    columns, or was built from a different rain source: its n_rain differs from the rainy
    camera-hours of the features in use), and
    source["rain"] to "gauge" | "grid" | "mock". rain = {"source", "file", and for gauge
    rain "median_km", "max_km", "n_gauges"}.
    features holds the analysis rows only (in_analysis) when that flag exists.
    """
    p = _paths()
    cams = load_cameras()
    source = {}
    quality = pd.read_parquet(p["quality"]) if p["quality"].exists() else None

    features, rain = None, {"source": "mock", "file": None}
    for key, rain_src in (("features_gauge", "gauge"), ("features", "grid")):
        features = _real(p.get(key), DASHBOARD_FEATURES)
        if features is not None:
            rain = {"source": rain_src, "file": p[key].name}
            break
    source["features"] = "real" if features is not None else "mock"
    source["rain"] = rain["source"]
    if features is None:
        if quality is None:  # mock rows are built from the real image list
            st.error("No data yet: need data/interim/quality.parquet (mock mode) or "
                     "data/processed/traffic_features_gauge.parquet (or "
                     "traffic_features.parquet). See README.md.")
            st.stop()
        features = mock.mock_features(quality, cams)
    features["camera_id"] = features["camera_id"].astype(str)
    all_rows = features
    if "in_analysis" in features:
        features = features[features["in_analysis"].astype(bool)].reset_index(drop=True)

    sens = _real(p["sensitivity"], CAMERA_SENSITIVITY)
    path = p["sensitivity"]
    if sens is not None and not _same_rain(sens, features):
        sens = None  # built from another rain source / older table: pages would disagree
        why = f"{path.name} ignored: built from a different rain source (n_rain differs)"
    elif sens is None:
        why = (f"{path.name} lacks the contract columns" if path.exists()
               else f"{path.name} not found")
    if sens is not None:
        source["sensitivity"] = "real"
        detail_sens = path.name
    else:
        detail_sens = ("computed live; " if source["features"] == "real" else "") + why
        source["sensitivity"] = "provisional" if source["features"] == "real" else "mock"
        # mock features have no in_analysis column (all rows count); real features pass as is,
        # so a real file without in_analysis raises in camera_sensitivity
        if source["features"] == "mock":
            features = features.assign(in_analysis=True)
        try:
            with _one_blas_thread():
                sens = camera_sensitivity(features, cams)
        except Exception:  # noqa: BLE001 - e.g. no dry camera-hours: no camera estimates
            sens = camera_sensitivity(features.iloc[:0], cams)
    sens["camera_id"] = sens["camera_id"].astype(str)
    if rain["source"] == "gauge":
        rain.update(_gauge_distance(p.get("weather_gauge"), features["camera_id"].unique()))

    detail = {"features": rain["file"] or "mock rows", "sensitivity": detail_sens}
    return {"features": features, "sensitivity": sens, "cameras": cams,
            "images": build_images(quality, all_rows), "source": source, "rain": rain,
            "detail": detail}


# Outcomes refitted with the same model for the by-vehicle-type answer (column -> scale).
# occupancy is a share (0-1): x100 so log1p works on percentage points, as in notebook 04.
CLASS_OUTCOMES = {"car": 1, "motorcycle": 1, "bus": 1, "truck": 1, "occupancy": 100}
RAIN_SPINNER = "Fitting the rain model (first visit only, about half a minute)…"
MAX_WORKERS = 3  # each dense fit holds ~0.5-1 GB; 7 at once peaked at 4-6 GB


def _fit(features: pd.DataFrame, cluster: str, time_fe: str = "date") -> pd.DataFrame | None:
    """rain_effect_fe, or None on any failure (the pages show "could not be fitted")."""
    try:
        return rain_effect_fe(features, cluster=cluster, time_fe=time_fe)
    except Exception:  # noqa: BLE001 - any failure of one fit must not break the page
        return None


@st.cache_data(show_spinner=False)  # pages wrap the call in one st.spinner(RAIN_SPINNER)
def load_rain_models() -> dict:
    """Every rain_effect_fe fit the pages use, computed once (cached), 3 at a time.

    total     : vehicles per image per phase (before / during / after vs dry), SEs clustered
                by date (t with clusters - 1 df): the headline inference
    cell      : the same with SEs clustered by rain cell x date (optimistic; Rain impact only)
    date_hour : time_fe="date_hour" (cameras compared within the same date and hour), by date
    by_class  : 'during' row per outcome ("total" + CLASS_OUTCOMES), clustered by date:
                outcome, pct, ci_low, ci_high, p_value, n_clusters; None if nothing fitted
    Each value may be None when that fit fails. All cameras, whole week: sidebar filters
    do not apply.
    """
    d = load_all()
    features = d["features"]
    if d["source"]["features"] == "mock":  # mock rows carry no prep flags
        features = features.assign(in_analysis=True)
    jobs = {"total": (features, "date", "date"), "cell": (features, "cell_date", "date"),
            "date_hour": (features, "date", "date_hour")}
    for col, scale in CLASS_OUTCOMES.items():
        if col in features:
            jobs[col] = (features.assign(total=features[col] * scale), "date", "date")
    with _one_blas_thread(), ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(jobs))) as pool:
        fits = dict(zip(jobs, pool.map(lambda job: _fit(*job), jobs.values()), strict=True))
    rows = []
    for outcome in ["total", *CLASS_OUTCOMES]:
        fx = fits.get(outcome)
        if fx is not None and "during" in set(fx["phase"]):
            r = fx.set_index("phase").loc["during"]
            rows.append({"outcome": outcome, **{k: r[k] for k in
                                                ("pct", "ci_low", "ci_high", "p_value",
                                                 "n_clusters")}})
    return {"total": fits["total"], "cell": fits["cell"], "date_hour": fits["date_hour"],
            "by_class": pd.DataFrame(rows) if rows else None}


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
    # Holiday flag from the features table (calendar date, Asia/Bangkok), for the Day type filter
    day = img["captured_at"].dt.tz_localize(None).dt.normalize()
    holidays = []
    if "is_holiday" in features:
        hol = features.loc[features["is_holiday"].fillna(False).astype(bool), "captured_at"]
        holidays = hol.dt.tz_localize(None).dt.normalize().unique()
    img["is_holiday"] = day.isin(holidays)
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
