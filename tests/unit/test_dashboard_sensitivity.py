import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_with(monkeypatch, features):
    """Run the dashboard's load_all with `features` as the only real file (no sensitivity)."""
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
    cameras = pd.DataFrame({"camera_id": ["1"], "location_en": ["Camera 1"],
                            "latitude": [13.7], "longitude": [100.5]})
    monkeypatch.setattr(dashboard_data, "_paths", lambda: paths)
    monkeypatch.setattr(dashboard_data, "load_cameras", lambda: cameras.copy())
    monkeypatch.setattr(dashboard_data, "_real",
                        lambda path, _req: features.copy() if path == features_path else None)
    dashboard_data.load_all.clear()
    try:
        return dashboard_data.load_all()
    finally:
        dashboard_data.load_all.clear()


def _feature_rows(days, seed=0):
    """One camera, 2 images per hour; days maps date -> (rainy hours, hourly level fn)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day, (rainy, level_of) in days.items():
        for hour in range(6, 18):
            raining = hour in rainy
            level = level_of(hour) * (1.2 if raining else 1.0)
            for minute in (0, 30):
                ts = pd.Timestamp(f"{day} {hour:02}:{minute:02}", tz="Asia/Bangkok")
                total = int(round(level * np.exp(rng.normal(0, 0.01))))
                rows.append({
                    "path": f"img_{len(rows)}.jpg", "camera_id": "1", "captured_at": ts,
                    "car": total, "motorcycle": 0, "bus": 0, "truck": 0, "total": total,
                    "occupancy": 0.1, "hour": hour, "weekday": ts.day_name(),
                    "is_weekend": ts.day_of_week >= 5, "rain_mm": 1.0 if raining else 0.0,
                    "is_raining": raining, "rain_phase": "during" if raining else "dry",
                    "in_analysis": True,
                })
    return pd.DataFrame(rows)


def test_dashboard_fallback_removes_weekend_shape(monkeypatch):
    # weekdays have commute peaks, the weekend is flat; Saturday rain falls on peak hours,
    # so without the hour×weekend offset the +20 % would read as about 0 %
    def weekday(hour):
        return (100 + 5 * hour) * {7: 1.6, 8: 1.7, 16: 1.6, 17: 1.5}.get(hour, 1.0)

    def weekend(hour):
        return 0.7 * (100 + 5 * hour)

    features = _feature_rows({
        "2026-08-27": ({10, 12, 14}, weekday), "2026-08-28": ({9, 13}, weekday),
        "2026-08-29": ({7, 8, 9, 16, 17}, weekend), "2026-08-30": (set(), weekend),
    })
    sens = _load_with(monkeypatch, features)["sensitivity"]

    assert sens.loc[0, "n_rain"] == 10
    assert sens.loc[0, "sensitivity_pct"] == pytest.approx(20.0, abs=2)


def test_dashboard_fallback_survives_a_failing_rain_model(monkeypatch):
    # no dry camera-hours: camera_sensitivity raises ValueError, the page gets NaN rows
    features = _feature_rows({"2026-08-25": (set(range(6, 18)), lambda h: 100.0),
                              "2026-08-26": (set(range(6, 18)), lambda h: 100.0)})
    sens = _load_with(monkeypatch, features)["sensitivity"]

    assert len(sens) == 1
    assert np.isnan(sens.loc[0, "sensitivity_pct"])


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
    # one camera, 3 days x 12 hours, 2 images per hour; rain (+20 %) on 3 hours a day
    rng = np.random.default_rng(0)
    rows = []
    rain_hours = {"2026-08-25": {8, 12, 15}, "2026-08-26": {9, 13, 16},
                  "2026-08-27": {10, 12, 14}}
    for day, rainy in rain_hours.items():
        for hour in range(6, 18):
            raining = hour in rainy
            level = (100 + 5 * hour) * (1.2 if raining else 1.0)
            for minute in (0, 30):
                ts = pd.Timestamp(f"{day} {hour:02}:{minute:02}", tz="Asia/Bangkok")
                total = int(round(level * np.exp(rng.normal(0, 0.01))))
                rows.append({
                    "path": f"img_{len(rows)}.jpg", "camera_id": "1", "captured_at": ts,
                    "car": total, "motorcycle": 0, "bus": 0, "truck": 0, "total": total,
                    "occupancy": 0.1, "hour": hour, "weekday": ts.day_name(),
                    "is_weekend": False, "rain_mm": 1.0 if raining else 0.0,
                    "is_raining": raining, "rain_phase": "during" if raining else "dry",
                    "in_analysis": True,
                })
    features = pd.DataFrame(rows)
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
    sens = result["sensitivity"]
    assert len(sens) == 1
    assert sens.loc[0, "n_rain"] == 9 and sens.loc[0, "n_dry"] == 27
    assert sens.loc[0, "sensitivity_pct"] == pytest.approx(20.0, abs=2)
    assert 0 <= sens.loc[0, "q_value"] <= 1
