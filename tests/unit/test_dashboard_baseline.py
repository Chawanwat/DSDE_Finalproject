"""vs_baseline: the dry reference of the Traffic-vs-normal map, with its fallback."""
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

DASH = Path(__file__).resolve().parents[2] / "dashboard"


@pytest.fixture(scope="module")
def ui():
    pytest.importorskip("streamlit")
    sys.path.insert(0, str(DASH))
    try:
        yield importlib.import_module("core.ui")
    finally:
        sys.path.remove(str(DASH))


def _rows(cam, hour, weekend, phase, total):
    return {"camera_id": cam, "hour": hour, "is_weekend": weekend, "rain_phase": phase,
            "total": total}


def test_same_day_type_baseline_is_used_when_it_exists(ui):
    df = pd.DataFrame([_rows("a", 8, False, "dry", 10.0), _rows("a", 8, False, "during", 5.0)])
    assert ui.vs_baseline(df).tolist() == [1.0, 0.5]


def test_weekend_hour_without_dry_images_uses_scaled_weekday_level(ui):
    # hour 8: both day types dry (weekend = half of weekday); hour 14: weekend only in rain
    df = pd.DataFrame([
        _rows("a", 8, False, "dry", 10.0), _rows("a", 8, True, "dry", 5.0),
        _rows("a", 14, False, "dry", 20.0), _rows("a", 14, True, "during", 8.0),
    ])
    rel = ui.vs_baseline(df)
    assert rel.iloc[3] == pytest.approx(8.0 / (20.0 * 0.5))  # baseline 20 × 0.5 = 10
    assert rel.iloc[:3].tolist() == [1.0, 1.0, 1.0]


def test_no_dry_image_at_all_stays_missing(ui):
    df = pd.DataFrame([_rows("a", 14, True, "during", 8.0)])
    assert ui.vs_baseline(df).isna().all()
