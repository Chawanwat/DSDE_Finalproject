import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bkk_cctv.analysis.build_features import (
    OUTPUT,
    _phase,
    add_prep_flags,
    hourly_rain,
    join_features,
)
from bkk_cctv.schemas import (
    DASHBOARD_FEATURES,
    HOLIDAYS,
    PREP_FLAG_COLS,
    RAIN_THRESHOLD_MM,
    TZ,
)


def _weather(rain_by_hour: dict, cam="11", start="2026-08-25 00:00", hours=48):
    """Hourly weather for one camera; rain_by_hour maps 'YYYY-MM-DD HH:00' -> mm."""
    time = pd.date_range(start, periods=hours, freq="h", tz=TZ)
    rain = [rain_by_hour.get(t.strftime("%Y-%m-%d %H:%M"), 0.0) for t in time]
    return pd.DataFrame({"camera_id": cam, "time": time, "rain_mm": rain,
                         "temperature_c": 30.0, "cloud_cover_pct": 50.0})


def _detections(times, cam="11"):
    ts = pd.to_datetime(times).tz_localize(TZ)
    return pd.DataFrame({"path": [f"img_{i}.jpg" for i in range(len(ts))], "camera_id": cam,
                         "captured_at": ts, "car": 10, "motorcycle": 5, "bus": 1, "truck": 0,
                         "total": 16, "occupancy": 0.2})


NO_HOLIDAYS = pd.DataFrame({"date": pd.Series([], dtype="datetime64[ns]"),
                            "name": pd.Series([], dtype=str)})


def _flags(out, **cols):
    """prep_flags for the rows of `out`; unspecified flags are False."""
    f = pd.DataFrame({"path": out["path"], "camera_id": out["camera_id"],
                      "captured_at": out["captured_at"], "slot": out["captured_at"]})
    for c in PREP_FLAG_COLS:
        f[c] = cols.get(c, [False] * len(out))
    return f


def _by_hour(wx, fmt="%H"):
    return wx.set_index(wx["_hour"].dt.strftime(fmt))


def test_rain_phase_around_one_shower():
    wx = hourly_rain(_weather({"2026-08-25 15:00": 4.2}))
    phase = _by_hour(wx)["rain_phase"].iloc[:24]
    assert phase["12"] == "dry"
    assert phase["13"] == "before" and phase["14"] == "before"
    assert phase["15"] == "during"
    assert phase["16"] == "after" and phase["17"] == "after"
    assert phase["18"] == "dry"


def test_drizzle_below_threshold_is_dry():
    wx = hourly_rain(_weather({"2026-08-25 15:00": 0.2}))
    assert set(wx["rain_phase"]) == {"dry"}
    assert not wx["is_raining"].any()


def test_after_wins_between_two_showers():
    wx = hourly_rain(_weather({"2026-08-25 15:00": 3.0, "2026-08-25 18:00": 3.0}))
    by_hour = _by_hour(wx, "%d %H")["rain_phase"]
    assert by_hour["25 16"] == "after"  # 1 h after one shower, 2 h before the next
    assert by_hour["25 17"] == "after"


def test_night_rain_does_not_mark_next_morning():
    # rain at 22:00, no images overnight: the 06:05 frame next day must be dry
    det = _detections(["2026-08-25 20:55", "2026-08-25 23:30", "2026-08-26 06:05"])
    wx = _weather({"2026-08-25 22:00": 5.0})
    out = join_features(det, wx, NO_HOLIDAYS)
    assert out["rain_phase"].tolist() == ["before", "after", "dry"]


def test_join_takes_rain_of_the_capture_hour():
    det = _detections(["2026-08-25 15:05", "2026-08-25 15:59", "2026-08-25 16:00"])
    out = join_features(det, _weather({"2026-08-25 15:00": 4.2}), NO_HOLIDAYS)
    assert out["rain_mm"].tolist() == [4.2, 4.2, 0.0]
    assert out["is_raining"].tolist() == [True, True, False]
    assert out["rain_phase"].tolist() == ["during", "during", "after"]


def test_output_columns_and_calendar_flags():
    det = _detections(["2026-08-28 09:00", "2026-08-29 09:00"])  # Fri, Sat
    hol = pd.DataFrame({"date": pd.to_datetime(["2026-08-28"]), "name": ["Test day"]})
    out = join_features(det, _weather({}, start="2026-08-28 00:00"), hol)
    assert list(out.columns) == OUTPUT
    assert set(DASHBOARD_FEATURES) <= set(out.columns)
    assert out["weekday"].tolist() == ["Friday", "Saturday"]
    assert out["is_weekend"].tolist() == [False, True]
    assert out["is_holiday"].tolist() == [True, False]
    assert out["hour"].tolist() == [9, 9]
    assert out["occupancy"].tolist() == [0.2, 0.2]


def test_empty_holidays_means_no_holiday():
    out = join_features(_detections(["2026-08-25 09:00"]), _weather({}), NO_HOLIDAYS)
    assert not out["is_holiday"].any()


def test_cameras_get_their_own_rain():
    det = pd.concat([_detections(["2026-08-25 15:10"], cam="11"),
                     _detections(["2026-08-25 15:10"], cam="12")])
    wx = pd.concat([_weather({"2026-08-25 15:00": 6.0}, cam="11"), _weather({}, cam="12")])
    out = join_features(det, wx, NO_HOLIDAYS).set_index("camera_id")
    assert out.loc["11", "rain_phase"] == "during"
    assert out.loc["12", "rain_phase"] == "dry"


def test_naive_or_utc_weather_time_is_rejected():
    det = _detections(["2026-08-25 15:05"])
    naive = _weather({}).assign(time=lambda d: d["time"].dt.tz_localize(None))
    with pytest.raises(ValueError, match="tz-aware"):
        join_features(det, naive, NO_HOLIDAYS)
    utc = _weather({}).assign(time=lambda d: d["time"].dt.tz_convert("UTC"))
    with pytest.raises(ValueError, match="tz-aware"):
        join_features(det, utc, NO_HOLIDAYS)


def test_image_without_weather_counts_as_dry():
    det = _detections(["2026-08-25 15:05", "2026-08-30 10:00"])  # weather covers 25-26 Aug
    out = join_features(det, _weather({"2026-08-25 15:00": 2.0}), NO_HOLIDAYS,
                        max_missing_share=1.0)
    assert out["rain_mm"].tolist() == [2.0, 0.0]
    assert out["is_raining"].tolist() == [True, False]
    assert out["rain_phase"].tolist() == ["during", "dry"]


def test_missing_weather_hour_does_not_stretch_phases():
    wx = _weather({"2026-08-25 15:00": 3.0})
    wx = wx[wx["time"].dt.hour != 17]  # 17:00 row missing
    phase = _by_hour(hourly_rain(wx))["rain_phase"].iloc[:24]
    assert phase["16"] == "after" and phase["17"] == "after" and phase["18"] == "dry"


def test_previous_rain_sums():
    wx = hourly_rain(_weather({"2026-08-25 13:00": 1.0, "2026-08-25 14:00": 2.0,
                               "2026-08-25 15:00": 4.0}))
    row = _by_hour(wx).loc["16"].iloc[0]
    assert row["rain_prev_1h_mm"] == pytest.approx(4.0)
    assert row["rain_prev_3h_mm"] == pytest.approx(7.0)
    # the current hour is never included: at 15:00 (4 mm) only 13-14 h count
    row = _by_hour(wx).loc["15"].iloc[0]
    assert row["rain_prev_1h_mm"] == pytest.approx(2.0)
    assert row["rain_prev_3h_mm"] == pytest.approx(3.0)


def test_done_check_invariants():
    det = _detections(pd.date_range("2026-08-25 06:00", "2026-08-26 21:00", freq="10min")
                      .strftime("%Y-%m-%d %H:%M"))
    wx = _weather({"2026-08-25 15:00": 4.2, "2026-08-25 16:00": 0.3, "2026-08-26 13:00": 9.0})
    out = join_features(det, wx, pd.DataFrame(columns=HOLIDAYS))
    assert len(out) == len(det) and out["path"].is_unique
    assert out["camera_id"].map(type).eq(str).all()
    assert str(out["captured_at"].dt.tz) == "Asia/Bangkok"
    assert set(out["rain_phase"]) == {"before", "during", "after", "dry"}
    assert (out["is_raining"] == out["rain_phase"].eq("during")).all()
    assert (out["is_raining"] == (out["rain_mm"] >= 0.5)).all()


def test_prep_flags_attach_by_path_and_keep_rows():
    out = join_features(_detections(["2026-08-25 09:00", "2026-08-25 19:30"]), _weather({}),
                        NO_HOLIDAYS)
    flags = _flags(out, is_night=[False, True], in_analysis=[True, False])
    f = add_prep_flags(out, flags)
    assert len(f) == len(out)
    assert f["is_night"].tolist() == [False, True]
    assert f["in_analysis"].tolist() == [True, False]
    assert "slot" not in f and f["camera_id"].tolist() == out["camera_id"].tolist()


def test_weather_join_failure_raises():
    det = _detections(["2026-08-25 15:05", "2026-08-25 16:05"])
    with pytest.raises(ValueError, match="weather join failed"):   # id format differs
        join_features(det, _weather({}, cam="011"), NO_HOLIDAYS)
    with pytest.raises(ValueError, match="weather join failed"):   # wrong week
        join_features(det, _weather({}, start="2026-09-01 00:00"), NO_HOLIDAYS)


def test_camera_without_any_weather_raises():
    det = pd.concat([_detections(["2026-08-25 15:05"] * 200),
                     _detections(["2026-08-25 15:05"], cam="12")], ignore_index=True)
    det["path"] = [f"img_{i}.jpg" for i in range(len(det))]
    with pytest.raises(ValueError, match=r"none at all: \['12'\]"):
        join_features(det, _weather({}), NO_HOLIDAYS)


def test_stale_prep_flags_raise():
    out = join_features(_detections(["2026-08-25 09:00", "2026-08-25 10:00"]), _weather({}),
                        NO_HOLIDAYS)
    with pytest.raises(ValueError, match="prep_flags does not match"):
        add_prep_flags(out, _flags(out).iloc[:1])


def test_tz_aware_holiday_date_is_rejected():
    hol = pd.DataFrame({"date": pd.to_datetime(["2026-08-25"]).tz_localize(TZ), "name": ["x"]})
    with pytest.raises(ValueError, match="naive"):
        join_features(_detections(["2026-08-25 09:00"]), _weather({}), hol)


def test_dashboard_mock_labels_phases_with_the_pipeline_rule():
    dash = Path(__file__).resolve().parents[2] / "dashboard"
    sys.path.insert(0, str(dash))
    try:
        mock = importlib.import_module("core.mock")
    finally:
        sys.path.remove(str(dash))
    rng = np.random.default_rng(0)
    hours = pd.date_range("2026-08-25", periods=168, freq="h", tz=TZ)
    rain = pd.Series(np.where(rng.random(168) < 0.15, rng.gamma(2.0, 2.0, 168), 0.0), index=hours)
    expected = _phase(rain >= RAIN_THRESHOLD_MM)
    assert set(expected) == {"dry", "before", "during", "after"}
    pd.testing.assert_series_equal(mock.rain_phase(rain), expected, check_names=False)

