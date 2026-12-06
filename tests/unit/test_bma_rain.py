"""bma_rain parsers, hourly aggregation and gauge matching on hand-made data (no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from bkk_cctv.analysis.build_features import OUTPUT, RAIN_SOURCES, join_features
from bkk_cctv.schemas import RAIN_GAUGES, RAIN_STATIONS, WEATHER, WEATHER_GAUGE
from bkk_cctv.scrape import bma_rain

TZ = "Asia/Bangkok"


def _station(rain_id, lat, lon, name):
    """One `datawater` entry, same fields as the real page (trimmed)."""
    return {"rain_id": rain_id, "rain_oldid": str(rain_id), "district_id": 1,
            "district_name": "x", "district_name_en": "Sathon", "rain_code": f"RF.T.{rain_id:02}",
            "ftp_code": str(rain_id), "rain_name": "x", "rain_name_en": name,
            "rain_shortname": "x", "rain_shortname_en": name, "latitude": lat,
            "longitude": lon, "rain_min": 0.0, "rain_max": 30.0, "rnum": 0,
            "station_lastupdate": {"rain_id": rain_id, "site_timestamp": "2026-12-05T21:25:00",
                                   "rf5min": 0.0, "s_status": 1}}


def _reading(rain_id, stamp, rf5min):
    """One `rainhistoryList` entry, same fields as the real page (trimmed)."""
    return {"rain_id": rain_id, "rain_code": "RF.STN.01", "rain_name_en": "Sathon",
            "dateStart": None, "dateStop": None, "rf5min": rf5min, "site_timestamp": stamp,
            "district_id": None, "name": "x", "rf15min": 0.0, "rf1hr": 0.0, "data_x": None}


STATIONS = [_station(5, 13.70821, 100.52641, "Sathon District Office"),
            _station(95, 13.73159, 100.56745, "Benjasiri Park ]; (tricky name)"),
            _station(7, 0, 0, "No coordinates yet")]
READINGS = [_reading(5, "2026-08-28T18:10:00", 0.0), _reading(5, "2026-08-28T18:15:00", 1.0),
            _reading(5, "2026-08-28T18:20:00", None)]


def _page(stations=STATIONS, readings=READINGS) -> str:
    """Same layout as the real RainHistory answer: datawater in the navbar script,
    stationData (no coordinates) and rainhistoryList inside functions."""
    return f"""<html><script>
        const stationNameData = {{"stationName":""}};
    </script><script>
            var urlwater = 'https://weather.bangkok.go.th/water/StationDetail'
    var datawater = {json.dumps(stations, ensure_ascii=False)};
    datawater.forEach(obj => {{ let option = document.createElement("option"); }});
    </script>
    <script type="text/javascript">
        var stationData = [{{"rain_id":5,"rain_code":"RF.STN.01","latitude":null}}];
        var selectedStation = "5";
        function updateRainSummaryTable(data) {{
             const rainhistoryList = {json.dumps(readings)};
            if (!rainhistoryList) return;
            rainhistoryList.forEach(item => {{ const x = [1, 2]; }});
        }}
    </script></html>"""


# ---- parsers -----------------------------------------------------------------

def test_parse_stations():
    st = bma_rain.parse_stations(_page())
    assert list(st.columns) == RAIN_STATIONS
    assert st["station_id"].tolist() == ["5", "95", "7"]
    assert st.loc[1, "name_en"] == "Benjasiri Park ]; (tricky name)"  # `];` does not cut it
    assert st.loc[0, "latitude"] == pytest.approx(13.70821)
    assert st.loc[2, ["latitude", "longitude"]].isna().all()          # 0, 0 = missing


def test_parse_history():
    h = bma_rain.parse_history(_page())
    assert list(h.columns) == RAIN_GAUGES
    assert h["station_id"].tolist() == ["5", "5", "5"]
    assert str(h["time"].dt.tz) == TZ
    assert h["time"].iloc[1] == pd.Timestamp("2026-08-28 18:15", tz=TZ)  # wall clock kept
    assert h["rain_5min_mm"].iloc[1] == 1.0 and np.isnan(h["rain_5min_mm"].iloc[2])


def test_empty_history_and_missing_list():
    h = bma_rain.parse_history(_page(readings=[]))
    assert list(h.columns) == RAIN_GAUGES and h.empty
    with pytest.raises(ValueError, match="not found"):
        bma_rain.parse_history("<html>no data</html>")


def test_stamp_with_offset_is_converted_not_relabelled():
    rows = [_reading(5, "2026-08-28T11:15:00+00:00", 1.0)]
    h = bma_rain.parse_history(_page(readings=rows))
    assert h["time"].iloc[0] == pd.Timestamp("2026-08-28 18:15", tz=TZ)


# ---- request windows ---------------------------------------------------------

def test_windows_cover_the_week_without_gaps_or_overlaps():
    w = bma_rain.windows()
    days = [d for a, b in w for d in pd.date_range(a, b)]
    assert days == list(pd.date_range("2026-08-25", "2026-08-31"))
    for a, b in w:
        start, end = bma_rain.request_range(a, b)
        # the site answers start ... end - 5 min (end exclusive in practice)
        n_rows = int((end - start) / pd.Timedelta(minutes=5))
        assert n_rows == ((b - a).days + 1) * 288 <= 864 < bma_rain.ROW_CAP


def test_requests_ask_back_to_back_ranges():
    # what is ASKED: each request ends where the next starts, the last at 1 Sep 00:00. The
    # answer stops at 23:55, so 1 Sep 00:00 itself never arrives (31 Aug 23:00 has 11 readings)
    ranges = [bma_rain.request_range(a, b) for a, b in bma_rain.windows()]
    assert ranges[0][0] == pd.Timestamp("2026-08-25 00:00")
    assert all(e == s for (_, e), (s, _) in zip(ranges, ranges[1:], strict=False))
    assert ranges[-1][1] == pd.Timestamp("2026-09-01 00:00")


# ---- hourly aggregation ------------------------------------------------------

def _gauges(station, start, end, rain=None, freq="5min"):
    """5-minute readings for one gauge, stamps start..end; rain maps stamp -> mm (else 0)."""
    t = pd.date_range(start, end, freq=freq, tz=TZ)
    rain = rain or {}
    v = [rain.get(s.strftime("%Y-%m-%d %H:%M"), 0.0) for s in t]
    return pd.DataFrame({"station_id": station, "time": t, "rain_5min_mm": v})


def _hour(hourly, station, hour):
    row = hourly[(hourly["station_id"] == station)
                 & (hourly["time"] == pd.Timestamp(hour, tz=TZ))]
    assert len(row) == 1
    return row.iloc[0]


def test_reading_stamped_on_the_hour_closes_the_previous_hour():
    g = _gauges("5", "2026-08-28 14:00", "2026-08-28 16:00",
                {"2026-08-28 14:00": 9.0, "2026-08-28 15:00": 2.0, "2026-08-28 15:05": 4.0})
    h = bma_rain.hourly_gauge_rain(g)
    assert _hour(h, "5", "2026-08-28 14:00")["rain_mm"] == 2.0   # 14:05 ... 15:00
    assert _hour(h, "5", "2026-08-28 14:00")["n_readings"] == 12
    assert _hour(h, "5", "2026-08-28 15:00")["rain_mm"] == 4.0   # 15:05 ... 16:00
    assert np.isnan(_hour(h, "5", "2026-08-28 13:00")["rain_mm"])  # only the 14:00 stamp


def test_minimum_readings_rule():
    g = _gauges("5", "2026-08-28 14:05", "2026-08-28 15:00", {"2026-08-28 14:30": 1.0})
    keep9 = g.iloc[:9]
    assert _hour(bma_rain.hourly_gauge_rain(keep9), "5", "2026-08-28 14:00")["rain_mm"] == 1.0
    keep8 = g.iloc[:8]
    row = _hour(bma_rain.hourly_gauge_rain(keep8), "5", "2026-08-28 14:00")
    assert np.isnan(row["rain_mm"]) and row["n_readings"] == 8


def test_bad_readings_are_not_valid_and_duplicates_count_once():
    g = _gauges("5", "2026-08-28 14:05", "2026-08-28 15:00", {"2026-08-28 14:30": 1.0})
    g.loc[0, "rain_5min_mm"] = np.nan    # 14:05 missing
    g.loc[1, "rain_5min_mm"] = -1.0      # 14:10 negative
    g.loc[2, "rain_5min_mm"] = 999.0     # 14:15 impossible
    dup = g.iloc[[5, 5]]                 # 14:30 sent twice
    fixed = g.iloc[[0]].assign(rain_5min_mm=0.5)   # 14:05 again, now with a value
    row = _hour(bma_rain.hourly_gauge_rain(pd.concat([g, dup, fixed])), "5", "2026-08-28 14:00")
    assert row["n_readings"] == 10       # 12 - negative - impossible
    assert row["rain_mm"] == pytest.approx(1.5)


def test_empty_gauges():
    h = bma_rain.hourly_gauge_rain(bma_rain._empty_gauges())
    assert h.empty and {"station_id", "time", "rain_mm", "n_readings"} <= set(h.columns)


# ---- cache -------------------------------------------------------------------

def test_load_cache_reads_and_dedupes_overlapping_windows(tmp_path):
    st = bma_rain.parse_stations(_page())
    bma_rain._write_json_gz(tmp_path / "stations.json.gz", st.to_dict(orient="records"))
    a = [{"rain_id": 5, "site_timestamp": "2026-08-27T23:55:00", "rf5min": 0.0},
         {"rain_id": 5, "site_timestamp": "2026-08-28T00:00:00", "rf5min": 0.5}]
    b = [{"rain_id": 5, "site_timestamp": "2026-08-28T00:00:00", "rf5min": 0.5},
         {"rain_id": 5, "site_timestamp": "2026-08-28T00:05:00", "rf5min": None}]
    bma_rain._write_json_gz(tmp_path / "5_20260825.json.gz", a)
    bma_rain._write_json_gz(tmp_path / "5_20260828.json.gz", b)
    bma_rain._write_json_gz(tmp_path / "95_20260825.json.gz", [])
    stations, gauges = bma_rain.load_cache(tmp_path)
    assert stations["station_id"].tolist() == ["5", "95", "7"]
    assert list(gauges.columns) == RAIN_GAUGES and len(gauges) == 3
    assert not gauges.duplicated(["station_id", "time"]).any()
    assert str(gauges["time"].dt.tz) == TZ


def test_truncated_cache_file_fails_loudly(tmp_path):
    st = bma_rain.parse_stations(_page())
    bma_rain._write_json_gz(tmp_path / "stations.json.gz", st.to_dict(orient="records"))
    (tmp_path / "5_20260825.json.gz").write_bytes(b"\x1f\x8b\x08\x00broken")
    with pytest.raises(ValueError, match="delete it"):
        bma_rain.load_cache(tmp_path)


# ---- gauge matching ----------------------------------------------------------

# station 1 at the camera A, station 2 ~2.2 km east of it, station 3 far north-east
GEO_STATIONS = pd.DataFrame({"station_id": ["1", "2", "3"], "code": None, "name_en": None,
                             "district_en": None, "latitude": [13.70, 13.70, 13.80],
                             "longitude": [100.501, 100.52, 100.60]})
CAMS = pd.DataFrame({"camera_id": [11, 12], "latitude": [13.70, 13.79],
                     "longitude": [100.50, 100.59]})
WEEK = ("2026-08-25 00:00", "2026-09-01 00:00")


def test_nearest_station_with_known_geometry():
    pairs = bma_rain.nearest_station(CAMS, GEO_STATIONS, {"1", "2", "3"})
    assert pairs["camera_id"].tolist() == ["11", "12"]
    assert pairs["station_id"].tolist() == ["1", "3"]
    assert pairs["station_km"].iloc[0] == pytest.approx(0.108, abs=0.005)


def test_nearest_station_skips_unusable_gauges():
    pairs = bma_rain.nearest_station(CAMS, GEO_STATIONS, {"2", "3"})
    assert pairs["station_id"].tolist() == ["2", "3"]
    assert pairs["station_km"].iloc[0] == pytest.approx(2.16, abs=0.02)
    with pytest.raises(ValueError, match="no usable gauge"):
        bma_rain.nearest_station(CAMS, GEO_STATIONS, set())


def test_camera_without_coordinates_fails_loudly():
    cams = CAMS.assign(latitude=[13.70, np.nan])
    with pytest.raises(ValueError, match="without coordinates"):
        bma_rain.nearest_station(cams, GEO_STATIONS, {"1"})


def test_wanted_stations_nearest_first_then_fallbacks():
    assert bma_rain.wanted_stations(CAMS, GEO_STATIONS, k=1) == ["1", "3"]
    assert bma_rain.wanted_stations(CAMS, GEO_STATIONS, k=2) == ["1", "3", "2"]


def _week_gauges():
    return pd.concat([
        _gauges("1", *WEEK, {"2026-08-27 15:30": 3.0}),
        _gauges("2", *WEEK, {"2026-08-27 15:30": 7.0}),
        _gauges("3", *WEEK, {"2026-08-27 16:00": 5.0}),
    ], ignore_index=True)


def test_gauge_weather_contract_and_coverage():
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, _week_gauges())
    assert list(wx.columns) == WEATHER_GAUGE and list(wx.columns[:5]) == WEATHER
    assert len(wx) == 2 * 168 and not wx.duplicated(["camera_id", "time"]).any()
    assert wx["camera_id"].map(type).eq(str).all()
    assert str(wx["time"].dt.tz) == TZ
    assert wx["time"].min() == pd.Timestamp("2026-08-25 00:00", tz=TZ)
    assert wx["time"].max() == pd.Timestamp("2026-08-31 23:00", tz=TZ)
    assert wx["rain_mm"].notna().all() and (wx["rain_mm"] >= 0).all()
    assert wx[["temperature_c", "cloud_cover_pct"]].isna().all().all()
    by = wx.set_index(["camera_id", "time"])
    t15 = pd.Timestamp("2026-08-27 15:00", tz=TZ)
    assert by.loc[("11", t15), "rain_mm"] == 3.0 and by.loc[("11", t15), "station_id"] == "1"
    assert by.loc[("12", t15), "rain_mm"] == 5.0   # stamp 16:00 closes 15:00-16:00


def test_gauge_weather_falls_back_when_nearest_gauge_has_low_coverage():
    g = _week_gauges()
    g = g[~((g["station_id"] == "1") & (g["time"] >= pd.Timestamp("2026-08-28", tz=TZ)))]
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, g)
    cam11 = wx[wx["camera_id"] == "11"]
    assert set(cam11["station_id"]) == {"2"}       # gauge 1 measured only 3 of 7 days
    assert cam11["station_km"].iloc[0] == pytest.approx(2.16, abs=0.02)
    t15 = pd.Timestamp("2026-08-27 15:00", tz=TZ)
    assert cam11.set_index("time").loc[t15, "rain_mm"] == 7.0


def test_unmeasured_hour_of_the_chosen_gauge_is_nan():
    g = _week_gauges()
    gap = ((g["station_id"] == "3") & (g["time"] > pd.Timestamp("2026-08-26 10:00", tz=TZ))
           & (g["time"] <= pd.Timestamp("2026-08-26 11:00", tz=TZ)))
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, g[~gap])
    cam12 = wx[wx["camera_id"] == "12"].set_index("time")
    assert np.isnan(cam12.loc[pd.Timestamp("2026-08-26 10:00", tz=TZ), "rain_mm"])
    assert cam12["rain_mm"].isna().sum() == 1


def test_grid_temperature_and_cloud_are_copied():
    hours = pd.date_range("2026-08-25", "2026-08-31 23:00", freq="h", tz=TZ).as_unit("us")
    grid = pd.concat([pd.DataFrame({"camera_id": c, "time": hours, "rain_mm": 99.0,
                                    "temperature_c": 30.0 + k, "cloud_cover_pct": 50.0})
                      for k, c in enumerate(["11", "12"])])
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, _week_gauges(), grid)
    assert (wx.loc[wx["camera_id"] == "12", "temperature_c"] == 31.0).all()
    assert (wx["rain_mm"] < 99).all()              # rain never from the grid


def test_gauge_weather_goes_through_join_features():
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, _week_gauges())
    ts = pd.to_datetime(["2026-08-27 15:10", "2026-08-27 16:10"]).tz_localize(TZ)
    det = pd.DataFrame({"path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
                        "camera_id": ["11", "11", "12", "12"], "captured_at": [*ts, *ts],
                        "car": 1, "motorcycle": 1, "bus": 0, "truck": 0, "total": 2,
                        "occupancy": 0.1})
    hol = pd.DataFrame({"date": pd.Series([], dtype="datetime64[ns]"),
                        "name": pd.Series([], dtype=str)})
    out = join_features(det, wx, hol)
    assert list(out.columns) == OUTPUT
    assert out["rain_mm"].tolist() == [3.0, 0.0, 5.0, 0.0]
    assert out["rain_phase"].tolist() == ["during", "after", "during", "after"]


def test_hours_outside_the_week_do_not_count_toward_coverage():
    # gauge 1 measured only 25-27 Aug plus 4 days BEFORE the week: inside the week that is
    # 3 of 7 days (< 90 %), so camera 11 must fall back to gauge 2
    g = _week_gauges()
    g = g[~((g["station_id"] == "1") & (g["time"] >= pd.Timestamp("2026-08-28", tz=TZ)))]
    before = _gauges("1", "2026-08-21 00:00", "2026-08-24 23:55")
    wx = bma_rain.gauge_weather(CAMS, GEO_STATIONS, pd.concat([g, before]))
    assert set(wx.loc[wx["camera_id"] == "11", "station_id"]) == {"2"}


# silent gauges: 4 gauges around camera 11; gauge 1 at the camera
SILENT_ST = pd.DataFrame({"station_id": ["1", "2", "3", "4"], "code": None, "name_en": None,
                          "district_en": None, "latitude": [13.70, 13.70, 13.71, 13.69],
                          "longitude": [100.501, 100.52, 100.50, 100.50]})


def _silent_week(rain_2_3_4):
    """Gauge 1 reads 0.0 all week; gauges 2-4 get rain_2_3_4 mm each on 27 Aug."""
    stamps = {f"2026-08-27 15:{m:02}": rain_2_3_4 / 4 for m in (5, 10, 15, 20)}
    return pd.concat([_gauges("1", *WEEK)]
                     + [_gauges(s, *WEEK, stamps) for s in ["2", "3", "4"]], ignore_index=True)


def test_silent_gauge_next_to_wet_neighbours_is_dropped():
    wx = bma_rain.gauge_weather(CAMS.iloc[[0]], SILENT_ST, _silent_week(20.0))
    assert set(wx["station_id"]) != {"1"}
    assert wx["rain_mm"].sum() == pytest.approx(20.0)
    hourly = bma_rain.hourly_gauge_rain(_silent_week(20.0))
    silent = bma_rain.silent_gauges(SILENT_ST, hourly, {"1", "2", "3", "4"})
    assert silent == {"1": pytest.approx(20.0)}


def test_dry_gauge_in_a_dry_week_stays_usable():
    wx = bma_rain.gauge_weather(CAMS.iloc[[0]], SILENT_ST, _silent_week(2.0))
    assert set(wx["station_id"]) == {"1"}                 # neighbours ~0 too: plausible
    assert (wx["rain_mm"] == 0).all()


def test_zero_gauge_without_measured_neighbours_stays_usable():
    g = _silent_week(20.0)
    g = g[g["station_id"] == "1"]                         # neighbours have no data at all
    wx = bma_rain.gauge_weather(CAMS.iloc[[0]], SILENT_ST, g)
    assert set(wx["station_id"]) == {"1"}
    # neighbours below the coverage rule do not count as "with data" either
    low = _silent_week(20.0)
    low = low[(low["station_id"] == "1") | (low["time"] < pd.Timestamp("2026-08-26", tz=TZ))]
    assert bma_rain.silent_gauges(SILENT_ST, bma_rain.hourly_gauge_rain(low), {"1"}) == {}


def test_rain_sources():
    assert RAIN_SOURCES["grid"] == ("weather.parquet", "traffic_features.parquet")
    assert RAIN_SOURCES["gauge"] == ("weather_gauge.parquet", "traffic_features_gauge.parquet")
