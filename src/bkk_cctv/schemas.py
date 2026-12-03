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
DETECTIONS = ["path", "camera_id", "captured_at", *VEHICLE_COLS, "total"]
FEATURES = DETECTIONS + ["hour", "weekday"]
# data/reference/cctv_info.csv (columns the project relies on)
CAMERAS = ["camera_id", "location_en", "latitude", "longitude"]

# ---- Tables the dashboard reads (target contracts) -------------------------
# The dashboard falls back to mock data until a real file with these columns
# exists. When build_features / the analysis notebook produce them, keep the
# names identical so the dashboard picks them up with no code change.
#
# data/processed/traffic_features.parquet: FEATURES + weather join
# rain_phase: "before" (≤2 h before rain) / "during" / "after" (≤2 h after) / "dry"
DASHBOARD_FEATURES = FEATURES + ["is_weekend", "rain_mm", "is_raining", "rain_phase"]
# data/processed/camera_sensitivity.parquet: one row per camera
# sensitivity_pct: % change in vehicles vs the camera's own dry baseline
# (same camera, hour, weekday/weekend) while it rains
CAMERA_SENSITIVITY = ["camera_id", "location_en", "latitude", "longitude",
                      "n_rain", "n_dry", "sensitivity_pct", "p_value", "near_flood"]
# data/external/flood_reports.parquet: Traffy Fondue flood complaints
FLOOD_REPORTS = ["report_id", "reported_at", "latitude", "longitude", "description"]


def check_columns(df: pd.DataFrame, required: list[str], table: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
