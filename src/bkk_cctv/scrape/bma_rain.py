"""Rain measured by the BMA rain gauges (Bangkok Drainage and Sewerage Department).

Source: https://weather.bangkok.go.th/rain/RainHistory (a search form, no API). About 130
gauges across Bangkok report every 5 minutes. This is rain measured on the ground near the
camera, unlike Open-Meteo (scrape/weather.py), which is a ~10 km model grid.

Outputs (data/external/, gitignored; contracts in bkk_cctv/schemas.py):
  rain_stations.parquet   RAIN_STATIONS: one row per gauge: station_id, code, name_en,
                          district_en, latitude, longitude
  rain_gauges.parquet     RAIN_GAUGES: one row per gauge per 5 minutes: station_id, time,
                          rain_5min_mm
  weather_gauge.parquet   WEATHER_GAUGE: WEATHER contract (camera x hour) built from the
                          nearest usable gauge, plus station_id and station_km; drop-in for
                          weather.parquet (build_features --rain gauge)

`time` in rain_gauges is the site's own stamp, local wall-clock time (tz Asia/Bangkok; the
site's "last update" stamps match the Bangkok clock). The value is the rain collected in the
5 minutes ENDING at the stamp (the site's rf15min / rf1hr are trailing sums that include the
reading at their own stamp), so the clock hour 14:00-15:00 is the sum of the stamps
14:05 ... 15:00.

The form answers with at most 1,000 rows, so each gauge is asked in windows of up to 3 days.
The request runs from 00:00 of the first day to 00:00 of the day after the last, but in
practice the site treats the end as EXCLUSIVE: an answer holds 00:00 ... 23:55 (864 rows for 3
days, 288 for one; the real cache ends at 31 Aug 23:55 for every gauge). The 00:00 stamp that
closes a window's last hour (23:00-24:00) comes from the next window, so only the week's last
hour (31 Aug 23:00) has 11 readings (still >= MIN_READINGS_PER_HOUR); if a next window were
missing, that window's 23:55-24:00 reading would be lost too. The site needs about 30 s per answer,
so only the gauges that can be used are asked: the NEAREST_K nearest to each camera (about
45 of the 127). Raw answers are cached in data/external/bma_rain_raw/, so a re-run asks the
site only for what is missing. One request at a time per process, with a pause: be polite.

Run:  python -m bkk_cctv.scrape.bma_rain            (fetch + build all three files)
      python -m bkk_cctv.scrape.bma_rain --no-fetch (rebuild from the cache only)
      python -m bkk_cctv.scrape.bma_rain --stations 1,2,5 --fetch-only  (part of the list)
"""
import argparse
import gzip
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_cctv.config import load_config
from bkk_cctv.log import get_logger
from bkk_cctv.schemas import (
    DATA_FIRST_DAY,
    DATA_LAST_DAY,
    RAIN_GAUGES,
    RAIN_STATIONS,
    TZ,
    WEATHER_GAUGE,
    check_columns,
)

log = get_logger("scrape")

URL = "https://weather.bangkok.go.th/rain/RainHistory"
FIRST_DAY = pd.Timestamp(DATA_FIRST_DAY)
LAST_DAY = pd.Timestamp(DATA_LAST_DAY)
WINDOW_DAYS = 3          # 3 days x 288 readings = 864 rows, under 1,000 (end is exclusive)
ROW_CAP = 1000           # the site's answer never has more rows than this
PAUSE_S = 1.0
RETRIES = 3
MIN_READINGS_PER_HOUR = 9   # an hour with fewer valid 5-minute readings is "not measured"
MAX_RAIN_5MIN_MM = 30.0     # above = sensor error (the site's own rain_max for every gauge)
NEAREST_K = 2               # gauges fetched per camera: the nearest and one fallback
MIN_COVERAGE = 0.90         # a gauge must have measured this share of the week's hours
# Silent gauge: the site reports 0.0, not "missing", for a gauge that does not tip, so the
# coverage rule cannot see it. A gauge whose week total is <= SILENT_MAX_WEEK_MM while the
# median week total of its SILENT_NEIGHBOURS nearest measured gauges is > SILENT_NEIGHBOUR_MM
# is not usable (real week: gauges 8 and 111 read 0.0 all week, neighbours 23.5-59 mm).
SILENT_MAX_WEEK_MM = 0.5    # at most one 0.5 mm bucket tip in the whole week
SILENT_NEIGHBOURS = 3
SILENT_NEIGHBOUR_MM = 10.0
USER_AGENT = "Mozilla/5.0 (university course project; one request per second)"


def _embedded_json(html: str, name: str) -> list[dict]:
    """The page keeps its data in `const <name> = [...];` inside a script tag.

    The array is read with a real JSON decoder from the `[` on, so a `];` inside a string
    value (or nested arrays) cannot cut it short."""
    m = re.search(rf"\b(?:const|var|let)\s+{re.escape(name)}\s*=\s*(?=\[)", html)
    if not m:
        raise ValueError(f"BMA rain page: `{name}` not found (page layout changed?)")
    try:
        value, _ = json.JSONDecoder().raw_decode(html, m.end())
    except json.JSONDecodeError as e:
        raise ValueError(f"BMA rain page: `{name}` is not valid JSON ({e})") from e
    return value


def _local_times(stamps) -> pd.Series:
    """Site stamps (ISO, no offset = Bangkok wall clock) -> tz-aware Asia/Bangkok, ns."""
    t = pd.Series(pd.to_datetime(list(stamps), format="ISO8601"))
    t = t.dt.tz_convert(TZ) if t.dt.tz is not None else t.dt.tz_localize(TZ)
    return t.dt.as_unit("ns")


def _empty_gauges() -> pd.DataFrame:
    return pd.DataFrame({"station_id": pd.Series(dtype=str),
                         "time": pd.Series(dtype=f"datetime64[ns, {TZ}]"),
                         "rain_5min_mm": pd.Series(dtype=float)})


def _readings(rows: list[dict]) -> pd.DataFrame:
    """Raw reading dicts (rain_id, site_timestamp, rf5min) -> RAIN_GAUGES frame."""
    rows = [r for r in rows if r.get("site_timestamp")]
    if not rows:
        return _empty_gauges()
    return pd.DataFrame({
        "station_id": pd.Series([str(r["rain_id"]) for r in rows], dtype=str),
        "time": _local_times(r["site_timestamp"] for r in rows),
        "rain_5min_mm": pd.to_numeric(pd.Series([r.get("rf5min") for r in rows]),
                                      errors="coerce").astype(float),
    })[RAIN_GAUGES]


def parse_stations(html: str) -> pd.DataFrame:
    """Gauge list with coordinates from any RainHistory page.

    The page has two lists: `datawater` (gauges on the map, with coordinates) and
    `stationData` (the search drop-down, no coordinates). Only gauges with coordinates can be
    matched to a camera, so the list comes from `datawater`. A 0 coordinate is missing.
    """
    rows = _embedded_json(html, "datawater")
    df = pd.DataFrame({
        "station_id": pd.Series([str(r["rain_id"]) for r in rows], dtype=str),
        "code": [r.get("rain_code") for r in rows],
        "name_en": [r.get("rain_name_en") for r in rows],
        "district_en": [r.get("district_name_en") for r in rows],
        "latitude": pd.to_numeric(pd.Series([r.get("latitude") for r in rows]),
                                  errors="coerce").astype(float),
        "longitude": pd.to_numeric(pd.Series([r.get("longitude") for r in rows]),
                                   errors="coerce").astype(float),
    })
    df[["latitude", "longitude"]] = df[["latitude", "longitude"]].replace(0.0, np.nan)
    return df.drop_duplicates("station_id").reset_index(drop=True)[RAIN_STATIONS]


def parse_history(html: str) -> pd.DataFrame:
    """5-minute readings of one answer page -> RAIN_GAUGES (empty frame if no rows)."""
    return _readings(_embedded_json(html, "rainhistoryList"))


def windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first day, last day) pairs that cover FIRST_DAY..LAST_DAY, WINDOW_DAYS each."""
    out, day = [], FIRST_DAY
    while day <= LAST_DAY:
        end = min(day + pd.Timedelta(days=WINDOW_DAYS - 1), LAST_DAY)
        out.append((day, end))
        day = end + pd.Timedelta(days=1)
    return out


def request_range(first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """What the request asks for the days first..last: 00:00 of `first` to 00:00 after `last`.
    The site answers up to 23:55 of `last` only (end exclusive in practice); the 00:00 stamp
    closing `last` 23:00-24:00 comes from the next window's answer."""
    return first.normalize(), last.normalize() + pd.Timedelta(days=1)


def _post(station_id: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """One answer page for stamps start..end (both included, naive Bangkok wall clock)."""
    import requests  # here, not at the top: tests run the parsers without requests

    form = {
        "rain_station": station_id, "rain_field_selected": "0", "rain_data": "0",
        "txtFilter": "0.0",
        "datePick_start": start.strftime("%d/%m/%Y"), "StationTime_start": start.strftime("%H:%M"),
        "datePick_end": end.strftime("%d/%m/%Y"), "StationTime_end": end.strftime("%H:%M"),
    }
    problem = ""
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.post(URL, data=form, timeout=90, headers={"User-Agent": USER_AGENT})
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = str(e)
        else:
            if r.ok:
                r.encoding = "utf-8"
                return r.text
            problem = f"HTTP {r.status_code}"
            if r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"BMA rain site rejected the request ({problem})")
        log.warning("BMA rain request failed (%s), try %d/%d", problem, attempt, RETRIES)
        time.sleep(5 * attempt)
    raise RuntimeError(f"BMA rain site failed after {RETRIES} tries ({problem})")


def _write_json_gz(path: Path, obj) -> None:
    """Write gzip JSON atomically: a killed run never leaves a truncated cache file
    (which would otherwise count as "already fetched")."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _read_json_gz(path: Path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, EOFError, json.JSONDecodeError) as e:
        raise ValueError(f"BMA rain cache file {path} is unreadable ({e}): delete it and "
                         "re-run the fetch") from e


def _stations_from_records(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records, columns=RAIN_STATIONS)
    df["station_id"] = df["station_id"].astype(str)
    df[["latitude", "longitude"]] = df[["latitude", "longitude"]].astype(float)
    return df


def load_stations(raw_dir: Path, fetch_if_missing: bool = True) -> pd.DataFrame:
    """Gauge list (RAIN_STATIONS) from raw_dir/stations.json.gz; asks the site once if the
    file is missing and fetch_if_missing (the list is on every answer page)."""
    path = raw_dir / "stations.json.gz"
    if path.exists():
        return _stations_from_records(_read_json_gz(path))
    if not fetch_if_missing:
        raise FileNotFoundError(f"{path} not found: run python -m bkk_cctv.scrape.bma_rain "
                                "without --no-fetch first")
    raw_dir.mkdir(parents=True, exist_ok=True)
    first, _ = windows()[0]
    stations = parse_stations(_post("0", first, first))  # "all stations", one stamp: list only
    _write_json_gz(path, stations.to_dict(orient="records"))
    time.sleep(PAUSE_S)
    return stations


def fetch(raw_dir: Path, station_ids: list[str]) -> None:
    """Fill the raw cache: one gzip file per gauge and window (<station>_<YYYYMMDD>.json.gz,
    the window's first day). Files already there are not asked again."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    todo = [(s, a, b) for s in station_ids for a, b in windows()
            if not (raw_dir / f"{s}_{a:%Y%m%d}.json.gz").exists()]
    log.info(f"BMA rain: {len(station_ids)} gauges, {len(todo)} request(s) to make")
    for i, (sid, a, b) in enumerate(todo, 1):
        rows = _embedded_json(_post(sid, *request_range(a, b)), "rainhistoryList")
        keep = [{"rain_id": r.get("rain_id"), "site_timestamp": r.get("site_timestamp"),
                 "rf5min": r.get("rf5min")} for r in rows]
        other = {str(r["rain_id"]) for r in keep} - {sid}
        if other:
            log.warning(f"BMA rain: asked gauge {sid}, the answer has rows of {sorted(other)} "
                        "(kept; rows are attributed by their own rain_id)")
        if len(keep) >= ROW_CAP:
            log.warning(f"BMA rain: gauge {sid} {a:%d %b}: {len(keep)} rows = the site's cap, "
                        "the window may be cut short (lower WINDOW_DAYS)")
        if not keep:
            log.info(f"BMA rain: gauge {sid} {a:%d %b}-{b:%d %b}: no readings")
        _write_json_gz(raw_dir / f"{sid}_{a:%Y%m%d}.json.gz", keep)
        if i % 25 == 0:
            log.info(f"BMA rain: {i}/{len(todo)} requests done")
        time.sleep(PAUSE_S)


def _dedupe(gauges: pd.DataFrame) -> pd.DataFrame:
    """One reading per (station_id, time); a valid value wins over a missing one."""
    g = gauges.assign(_missing=gauges["rain_5min_mm"].isna())
    g = g.sort_values(["station_id", "time", "_missing"], kind="stable")
    dup = g.duplicated(["station_id", "time"], keep=False)
    conflict = g[dup & ~g["_missing"]].groupby(["station_id", "time"])["rain_5min_mm"].nunique()
    if (conflict > 1).any():
        log.warning(f"BMA rain: {int((conflict > 1).sum())} stamp(s) with two different "
                    "readings; the first one is kept")
    return (g.drop_duplicates(["station_id", "time"]).drop(columns="_missing")
            .reset_index(drop=True))


def load_cache(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(stations, gauges) from the raw cache: RAIN_STATIONS, RAIN_GAUGES (deduplicated)."""
    stations = load_stations(raw_dir, fetch_if_missing=False)
    parts = [_readings(_read_json_gz(path)) for path in sorted(raw_dir.glob("*_2026*.json.gz"))]
    parts = [p for p in parts if len(p)]
    gauges = pd.concat(parts, ignore_index=True) if parts else _empty_gauges()
    gauges = _dedupe(gauges).sort_values(["station_id", "time"]).reset_index(drop=True)
    check_columns(stations, RAIN_STATIONS, "rain_stations")
    check_columns(gauges, RAIN_GAUGES, "rain_gauges")
    return stations[RAIN_STATIONS], gauges[RAIN_GAUGES]


def hourly_gauge_rain(gauges: pd.DataFrame) -> pd.DataFrame:
    """station_id x hour: rain_mm (sum of the 5-minute values) and n_readings.

    A reading stamped t covers (t - 5 min, t], so it belongs to the hour (H, H + 1 h] that
    contains t: 14:05 ... 15:00 -> 14:00. Missing, negative and > MAX_RAIN_5MIN_MM readings
    are not valid; duplicated stamps count once. rain_mm is NaN when the hour has fewer than
    MIN_READINGS_PER_HOUR valid readings. Hours with no valid reading have no row.
    """
    g = _dedupe(gauges)
    g = g[g["rain_5min_mm"].between(0, MAX_RAIN_5MIN_MM)]
    hour = g["time"].dt.ceil("h") - pd.Timedelta(hours=1)
    out = (g.assign(time=hour).groupby(["station_id", "time"])["rain_5min_mm"]
           .agg(rain_mm="sum", n_readings="count").reset_index())
    out["rain_mm"] = out["rain_mm"].astype(float)
    out.loc[out["n_readings"] < MIN_READINGS_PER_HOUR, "rain_mm"] = np.nan
    return out


def _km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (haversine); arrays broadcast."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _distances(cameras: pd.DataFrame, st: pd.DataFrame) -> np.ndarray:
    """cameras x stations distance matrix in km; a camera without coordinates raises (argmin
    over NaN would silently give it the first gauge of the list)."""
    bad = cameras.loc[cameras[["latitude", "longitude"]].isna().any(axis=1), "camera_id"]
    if len(bad):
        raise ValueError(f"BMA rain: camera(s) without coordinates: {bad.tolist()[:10]}")
    return _km(cameras["latitude"].to_numpy(float)[:, None],
               cameras["longitude"].to_numpy(float)[:, None],
               st["latitude"].to_numpy(float)[None, :], st["longitude"].to_numpy(float)[None, :])


def nearest_station(cameras: pd.DataFrame, stations: pd.DataFrame,
                    usable: set[str]) -> pd.DataFrame:
    """camera_id -> station_id, station_km of the nearest gauge in `usable` (so a camera whose
    nearest gauge is not usable gets the next nearest usable one)."""
    st = stations[stations["station_id"].isin(usable)].dropna(subset=["latitude", "longitude"])
    if st.empty:
        raise ValueError("BMA rain: no usable gauge (coverage too low or no coordinates)")
    d = _distances(cameras, st)
    j = d.argmin(axis=1)
    return pd.DataFrame({"camera_id": cameras["camera_id"].astype(str).to_numpy(),
                         "station_id": st["station_id"].astype(str).to_numpy()[j],
                         "station_km": d[np.arange(len(cameras)), j]})


def wanted_stations(cameras: pd.DataFrame, stations: pd.DataFrame,
                    k: int = NEAREST_K) -> list[str]:
    """Gauges worth fetching: the k nearest to each camera; every camera's nearest first,
    then the second nearest, ... (no duplicates)."""
    st = stations.dropna(subset=["latitude", "longitude"])
    order = _distances(cameras, st).argsort(axis=1, kind="stable")[:, :k]
    ids = st["station_id"].astype(str).to_numpy()
    out: list[str] = []
    for rank in range(order.shape[1]):
        for j in order[:, rank]:
            if ids[j] not in out:
                out.append(str(ids[j]))
    return out


def silent_gauges(stations: pd.DataFrame, hourly: pd.DataFrame,
                  measured: set[str]) -> dict[str, float]:
    """Gauges among `measured` that read (almost) nothing while their neighbours got rain.

    `hourly` = hourly_gauge_rain rows of the data week. Returns {station_id: median week total
    of its SILENT_NEIGHBOURS nearest other measured gauges} for every gauge with week total
    <= SILENT_MAX_WEEK_MM whose neighbour median is > SILENT_NEIGHBOUR_MM. A gauge with no
    measured neighbour (or no coordinates) is never flagged."""
    total = hourly[hourly["station_id"].isin(measured)].groupby("station_id")["rain_mm"].sum()
    st = (stations[stations["station_id"].isin(total.index)]
          .dropna(subset=["latitude", "longitude"]).set_index("station_id"))
    out: dict[str, float] = {}
    for sid in total.index[total <= SILENT_MAX_WEEK_MM]:
        if sid not in st.index:
            continue
        others = st.drop(index=sid)
        if others.empty:
            continue
        d = _km(st.at[sid, "latitude"], st.at[sid, "longitude"],
                others["latitude"].to_numpy(float), others["longitude"].to_numpy(float))
        near = others.index[np.argsort(d, kind="stable")[:SILENT_NEIGHBOURS]]
        median = float(total[near].median())
        if median > SILENT_NEIGHBOUR_MM:
            out[str(sid)] = median
    return out


def gauge_weather(cameras: pd.DataFrame, stations: pd.DataFrame, gauges: pd.DataFrame,
                  grid_weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """WEATHER_GAUGE table (camera x hour, 25-31 Aug) with rain from each camera's nearest
    usable gauge.

    A gauge is usable if it measured at least MIN_COVERAGE of the week's hours and is not
    silent (silent_gauges); a camera whose nearest gauge is not usable gets the next nearest
    usable one (for the whole week: one camera = one gauge). An hour the chosen gauge did not
    measure has rain_mm NaN (build_features counts it as 0 mm and warns). temperature_c and
    cloud_cover_pct are copied from the Open-Meteo table when given (not rain), else NaN.
    """
    hours = pd.date_range(FIRST_DAY, LAST_DAY + pd.Timedelta(hours=23), freq="h",
                          tz=TZ).as_unit("ns")
    hourly = hourly_gauge_rain(gauges)
    hourly = hourly[hourly["time"].isin(hours)]
    coverage = hourly.dropna(subset=["rain_mm"]).groupby("station_id").size() / len(hours)
    measured = set(coverage[coverage >= MIN_COVERAGE].index)
    low = sorted(set(hourly["station_id"]) - measured)
    if low:
        log.warning(f"BMA rain: {len(low)} gauge(s) below {MIN_COVERAGE:.0%} coverage, not "
                    f"used: {low[:15]}")
    silent = silent_gauges(stations, hourly, measured)
    for sid, median in sorted(silent.items()):
        log.warning(f"BMA rain: gauge {sid} not used (silent): week total <= "
                    f"{SILENT_MAX_WEEK_MM} mm while its {SILENT_NEIGHBOURS} nearest measured "
                    f"gauges have a median of {median:.1f} mm")
    usable = measured - set(silent)
    pairs = nearest_station(cameras, stations, usable)
    closest = nearest_station(cameras, stations, set(stations["station_id"]))
    moved = pd.DataFrame({"camera_id": pairs["camera_id"], "nearest": closest["station_id"],
                          "used": pairs["station_id"], "km": pairs["station_km"]})
    moved = moved[moved["nearest"] != moved["used"]]
    if len(moved):
        why = moved["nearest"].map(lambda s: "silent" if s in silent
                                   else "low coverage" if s in low else "not fetched")
        dropped = moved[why != "not fetched"]
        log.info(f"BMA rain: {len(moved)} camera(s) use a fallback gauge (nearest gauge: "
                 f"{why.value_counts().to_dict()}); max distance "
                 f"{pairs['station_km'].max():.2f} km")
        for r in dropped.itertuples():
            log.info(f"BMA rain: camera {r.camera_id}: gauge {r.nearest} not usable -> "
                     f"gauge {r.used} at {r.km:.2f} km")
    out = pairs.merge(pd.DataFrame({"time": hours}), how="cross").merge(
        hourly[["station_id", "time", "rain_mm"]], on=["station_id", "time"], how="left",
        validate="many_to_one")
    extra = ["temperature_c", "cloud_cover_pct"]
    if grid_weather is not None:
        gw = grid_weather[["camera_id", "time", *extra]].copy()
        gw["camera_id"] = gw["camera_id"].astype(str)
        gw["time"] = gw["time"].dt.tz_convert(TZ).dt.as_unit("ns")
        out = out.merge(gw, on=["camera_id", "time"], how="left", validate="one_to_one")
    else:
        out[extra] = np.nan
    out = out[WEATHER_GAUGE]
    check_columns(out, WEATHER_GAUGE, "weather_gauge")
    return out.sort_values(["camera_id", "time"]).reset_index(drop=True)


def _cameras(p: dict) -> pd.DataFrame:
    cams = pd.read_csv(p["reference"] / "cctv_info.csv",
                       usecols=["camera_id", "latitude", "longitude"])  # never ip_address
    cams["camera_id"] = cams["camera_id"].astype(str)
    return cams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true", help="rebuild from the raw cache only")
    ap.add_argument("--fetch-only", action="store_true", help="fill the cache, build nothing")
    ap.add_argument("--stations", help="comma-separated station ids (default: the "
                    f"{NEAREST_K} nearest gauges of every camera)")
    args = ap.parse_args()
    p = load_config()["paths"]
    raw_dir = p["external"] / "bma_rain_raw"
    cams = _cameras(p)
    if not args.no_fetch:
        if args.stations:
            ids = [s.strip() for s in args.stations.split(",") if s.strip()]
        else:
            ids = wanted_stations(cams, load_stations(raw_dir))
        fetch(raw_dir, ids)
    if args.fetch_only:
        return
    stations, gauges = load_cache(raw_dir)
    stations.to_parquet(p["external"] / "rain_stations.parquet", index=False)
    gauges.to_parquet(p["external"] / "rain_gauges.parquet", index=False)
    log.info(f"rain_gauges: {len(gauges):,} readings from {gauges['station_id'].nunique()} "
             f"gauges, {gauges['time'].min()} to {gauges['time'].max()}")

    grid_path = p["external"] / "weather.parquet"
    grid_weather = pd.read_parquet(grid_path) if grid_path.exists() else None
    wx = gauge_weather(cams, stations, gauges, grid_weather)
    wx.to_parquet(p["external"] / "weather_gauge.parquet", index=False)
    log.info(f"weather_gauge: {len(wx):,} rows, {wx['station_id'].nunique()} gauges used, "
             f"median distance {wx.groupby('camera_id')['station_km'].first().median():.2f} km, "
             f"{int(wx['rain_mm'].isna().sum())} unmeasured camera-hours")


if __name__ == "__main__":
    main()
