import importlib
from pathlib import Path

import pandas as pd
import pytest


def test_dashboard_fallback_uses_shared_camera_sensitivity(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "dashboard"))
    dashboard_data = importlib.import_module("core.data")

    features_path = Path("traffic_features.parquet")
    paths = {
        "features": features_path,
        "sensitivity": Path("camera_sensitivity.parquet"),
        "quality": Path("quality.parquet"),
        "cameras": Path("cctv_info.csv"),
        "roads": Path("camera_roads.csv"),
    }
    features = pd.DataFrame({
        "path": ["dry.jpg", "rain.jpg"],
        "camera_id": ["1", "1"],
        "captured_at": pd.to_datetime(
            ["2026-08-28 08:00", "2026-08-28 08:00"], utc=True
        ).tz_convert("Asia/Bangkok"),
        "car": [10, 12],
        "motorcycle": [0, 0],
        "bus": [0, 0],
        "truck": [0, 0],
        "total": [10, 12],
        "occupancy": [0.1, 0.12],
        "hour": [8, 8],
        "weekday": ["Friday", "Friday"],
        "is_weekend": [False, False],
        "rain_mm": [0.0, 1.0],
        "is_raining": [False, True],
        "rain_phase": ["dry", "during"],
    })
    cameras = pd.DataFrame({
        "camera_id": ["1"],
        "location_en": ["Camera 1"],
        "latitude": [13.7],
        "longitude": [100.5],
    })

    def read_real(path, _required):
        return features.copy() if path == features_path else None

    monkeypatch.setattr(dashboard_data, "_paths", lambda: paths)
    monkeypatch.setattr(dashboard_data, "load_cameras", lambda: cameras.copy())
    monkeypatch.setattr(dashboard_data, "_real", read_real)

    dashboard_data.load_all.clear()
    try:
        result = dashboard_data.load_all()
    finally:
        dashboard_data.load_all.clear()

    assert result["source"]["sensitivity"] == "provisional"
    assert result["sensitivity"].loc[0, "sensitivity_pct"] == pytest.approx(20.0)
