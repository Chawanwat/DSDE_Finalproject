"""weather.parse on a fake Open-Meteo response (no network)."""
import pandas as pd
import pytest

from bkk_cctv.schemas import WEATHER
from bkk_cctv.scrape import weather


def _fake(n_cameras: int = 2):
    cams = pd.DataFrame({"camera_id": [str(100 + i) for i in range(n_cameras)],
                         "latitude": 13.7, "longitude": 100.5})
    # Open-Meteo with timezone=Asia/Bangkok: 25 Aug 00:00 … 1 Sep 23:00, local stamps
    stamps = pd.date_range("2026-08-25", "2026-09-01 23:00", freq="h")
    n = len(stamps)
    raw = [{"hourly": {"time": stamps.strftime("%Y-%m-%dT%H:%M").tolist(),
                       "precipitation": [float(k + 1000 * c) for k in range(n)],
                       "temperature_2m": [float(k) for k in range(n)],
                       "cloud_cover": [50] * n}}
           for c in range(n_cameras)]
    return cams, raw


def test_contract_and_coverage():
    cams, raw = _fake()
    df = weather.parse(cams, raw)
    assert list(df.columns) == WEATHER
    assert len(df) == 2 * 168 and not df.duplicated(["camera_id", "time"]).any()
    assert df["camera_id"].map(type).eq(str).all()
    assert str(df["time"].dt.tz) == "Asia/Bangkok"
    assert df["time"].min() == pd.Timestamp("2026-08-25 00:00", tz="Asia/Bangkok")
    assert df["time"].max() == pd.Timestamp("2026-08-31 23:00", tz="Asia/Bangkok")
    assert (df["time"] == df["time"].dt.floor("h")).all()


def test_only_rain_is_shifted_back_one_hour():
    cams, raw = _fake()
    df = weather.parse(cams, raw).set_index(["camera_id", "time"])
    t = pd.Timestamp("2026-08-25 15:00", tz="Asia/Bangkok")  # stamp index 15
    assert df.loc[("100", t), "rain_mm"] == 16.0          # value stamped 16:00
    assert df.loc[("100", t), "temperature_c"] == 15.0    # value stamped 15:00
    assert df.loc[("101", t), "rain_mm"] == 1016.0        # never borrowed from another camera
    last = pd.Timestamp("2026-08-31 23:00", tz="Asia/Bangkok")
    assert df.loc[("100", last), "rain_mm"] == 168.0      # stamped 1 Sep 00:00


def test_short_response_fails_loudly():
    cams, raw = _fake(1)
    for k in raw[0]["hourly"]:
        raw[0]["hourly"][k] = raw[0]["hourly"][k][:168]  # end_date not one day late
    with pytest.raises(ValueError, match="rain_mm"):
        weather.parse(cams, raw)


def test_missing_temperature_fails_loudly():
    cams, raw = _fake(1)
    raw[0]["hourly"]["temperature_2m"][30] = None
    with pytest.raises(ValueError, match="temperature_c: 1"):
        weather.parse(cams, raw)


@pytest.mark.parametrize("status, retry", [(429, True), (500, True), (503, True),
                                           (400, False), (404, False)])
def test_only_rate_limits_and_server_errors_are_retried(status, retry):
    assert weather.is_retryable(status) is retry


def test_response_in_another_timezone_fails_loudly():
    cams, raw = _fake(1)
    raw[0]["utc_offset_seconds"] = 0  # e.g. timezone parameter ignored -> GMT
    with pytest.raises(ValueError, match="expected Asia/Bangkok"):
        weather.parse(cams, raw)
