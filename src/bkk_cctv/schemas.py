"""Column contracts for every table passed between pipeline stages.

Each stage should call `check_columns` before writing its output so a broken
stage fails loudly instead of silently corrupting the next one.
See docs/data_dictionary.md for column meanings.
"""
import pandas as pd

MANIFEST = ["camera_id", "captured_at", "path"]
QUALITY = MANIFEST + ["readable", "brightness", "blur_var", "phash",
                      "too_dark", "too_blurry", "is_duplicate", "is_usable"]
VEHICLE_COLS = ["car", "motorcycle", "bus", "truck"]
# occupancy: share (0–1) of the image covered by vehicle boxes (congestion proxy)
DETECTIONS = ["path", "camera_id", "captured_at", *VEHICLE_COLS, "total", "occupancy"]
FEATURES = DETECTIONS + ["hour", "weekday"]

# data/interim/prep_flags.parquet (analysis/data_prep.py): one row per usable image,
# same paths as detections. slot = captured_at floored to 10 min. All flags are bool;
# only is_night and hour_complete decide in_analysis (= not is_night and hour_complete).
PREP_FLAG_COLS = ["is_night", "is_dusk", "hour_complete", "camera_low_quality",
                  "count_outlier", "in_analysis"]
PREP_FLAGS = ["path", "camera_id", "captured_at", "slot", *PREP_FLAG_COLS]

# ---- External sources (scrape/, task 2) -------------------------------------
# data/external/weather.parquet: one row per camera per hour (Open-Meteo archive)
# time = START of the hour, tz-aware Asia/Bangkok, so it joins on captured_at.dt.floor("h").
# rain_mm = mm of rain in that hour (Open-Meteo end-of-hour sum shifted -1 h); temperature_c
# and cloud_cover_pct = instantaneous values at `time` (not shifted).
WEATHER = ["camera_id", "time", "rain_mm", "temperature_c", "cloud_cover_pct"]
# data/external/holidays.parquet: one row per Thai public holiday (may be empty).
# date = calendar date, naive midnight (the one non-tz-aware column; see data_dictionary.md)
HOLIDAYS = ["date", "name"]

# ---- Tables the dashboard reads (target contracts) -------------------------
# The dashboard falls back to mock data until a real file with these columns
# exists. When build_features / the analysis notebook produce them, keep the
# names identical so the dashboard picks them up with no code change.
#
# data/processed/traffic_features.parquet: FEATURES + weather join
# rain_phase: "before" (≤2 h before rain) / "during" / "after" (≤2 h after) / "dry"
DASHBOARD_FEATURES = FEATURES + ["is_weekend", "rain_mm", "is_raining", "rain_phase"]
# data/processed/camera_sensitivity.parquet: one row per camera
# sensitivity_pct: % change in mean vehicles per image in a camera-hour, rain vs dry, same camera
# (after removing the citywide hour×weekend shape; hour + date fixed effects, HC3);
# n_rain/n_dry are camera-hours; q_value = BH-adjusted p
CAMERA_SENSITIVITY = ["camera_id", "location_en", "latitude", "longitude",
                      "n_rain", "n_dry", "sensitivity_pct", "p_value", "q_value"]


def check_columns(df: pd.DataFrame, required: list[str], table: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
