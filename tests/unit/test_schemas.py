import pandas as pd
import pytest

from bkk_cctv.schemas import MANIFEST, check_columns


def test_check_columns_passes():
    check_columns(pd.DataFrame(columns=MANIFEST), MANIFEST, "manifest")


def test_check_columns_reports_missing():
    with pytest.raises(ValueError, match="path"):
        check_columns(pd.DataFrame(columns=["camera_id", "captured_at"]), MANIFEST, "manifest")


def test_contracts_have_unique_columns():
    from bkk_cctv import schemas

    for name in ["MANIFEST", "QUALITY", "DETECTIONS", "FEATURES", "DASHBOARD_FEATURES",
                 "CAMERA_SENSITIVITY", "WEATHER", "HOLIDAYS"]:
        cols = getattr(schemas, name)
        assert len(cols) == len(set(cols)), name
    assert "camera_id" in schemas.WEATHER and "rain_mm" in schemas.WEATHER


def test_empty_holidays_table_passes():
    from bkk_cctv.schemas import HOLIDAYS

    check_columns(pd.DataFrame(columns=HOLIDAYS), HOLIDAYS, "holidays")
