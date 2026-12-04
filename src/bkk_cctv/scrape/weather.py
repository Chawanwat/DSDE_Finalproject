"""Hourly weather per camera from the Open-Meteo historical archive (no API key).

Output: data/external/weather.parquet, contract WEATHER (see scrape/README.md):
one row per camera per hour, 2026-08-25 00:00 to 2026-08-31 23:00 (100 × 168 rows).

`time` is the START of the hour (tz Asia/Bangkok), so build_features joins it on
captured_at.dt.floor("h"). Open-Meteo stamps `precipitation` at the END of the hour
it covers (value at 16:00 = rain 15:00–16:00), so rain is shifted back 1 h;
temperature and cloud cover are instantaneous at the stamp and are not shifted.

Open-Meteo is a ~10 km grid: many cameras share one cell, so this is rain "in the
area", not at the camera. Data: Open-Meteo.com, CC BY 4.0.

Run:  python -m bkk_cctv.scrape.weather
"""
import time

import pandas as pd

from bkk_cctv.config import load_config
from bkk_cctv.log import get_logger
from bkk_cctv.schemas import WEATHER, check_columns

log = get_logger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TZ = "Asia/Bangkok"
FIRST_HOUR = pd.Timestamp("2026-08-25 00:00", tz=TZ)
LAST_HOUR = pd.Timestamp("2026-08-31 23:00", tz=TZ)
HOURLY = ["precipitation", "temperature_2m", "cloud_cover"]
CHUNK = 50      # locations per request (keeps the URL short)
RETRIES = 3


def load_cameras() -> pd.DataFrame:
    """camera_id (str), latitude, longitude. ip_address is never read."""
    path = load_config()["paths"]["reference"] / "cctv_info.csv"
    cams = pd.read_csv(path, usecols=["camera_id", "latitude", "longitude"])
    cams["camera_id"] = cams["camera_id"].astype(str)
    return cams.reset_index(drop=True)


def is_retryable(status: int) -> bool:
    """Only rate limits and server errors are worth retrying; other 4xx is our request."""
    return status == 429 or status >= 500


def _get(params: dict) -> list[dict]:
    import requests  # here, not at the top: CI runs the parsers without requests

    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=60)
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = str(e)
        else:
            if r.ok:
                data = r.json()
                return data if isinstance(data, list) else [data]  # one location -> a dict
            try:  # Open-Meteo explains errors as {"error": true, "reason": "..."}
                reason = r.json().get("reason", r.text)
            except ValueError:
                reason = r.text[:200]
            problem = f"HTTP {r.status_code}: {reason}"
            if not is_retryable(r.status_code):
                raise RuntimeError(f"Open-Meteo rejected the request ({problem})")
        if attempt == RETRIES:
            raise RuntimeError(f"Open-Meteo failed after {RETRIES} tries ({problem})")
        log.warning("Open-Meteo request failed (%s), retry %d/%d", problem, attempt, RETRIES)
        time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def fetch_raw(cameras: pd.DataFrame) -> list[dict]:
    """One Open-Meteo response per camera, in the same order as `cameras`.

    end_date is one day past LAST_HOUR: rain for 31 Aug 23:00 is stamped 1 Sep 00:00.
    """
    end = (LAST_HOUR + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out = []
    for i in range(0, len(cameras), CHUNK):
        part = cameras.iloc[i : i + CHUNK]
        out += _get({
            "latitude": ",".join(f"{v:.5f}" for v in part["latitude"]),
            "longitude": ",".join(f"{v:.5f}" for v in part["longitude"]),
            "start_date": FIRST_HOUR.strftime("%Y-%m-%d"),
            "end_date": end,
            "hourly": ",".join(HOURLY),
            "timezone": TZ,
        })
    if len(out) != len(cameras):
        raise ValueError(f"Open-Meteo returned {len(out)} locations for {len(cameras)} cameras")
    return out


def parse(cameras: pd.DataFrame, raw: list[dict]) -> pd.DataFrame:
    """Open-Meteo responses (same order as cameras) -> WEATHER table."""
    frames = []
    for cam_id, resp in zip(cameras["camera_id"], raw, strict=True):
        # Open-Meteo echoes the zone it used; anything but +07:00 would shift every hour
        offset = resp.get("utc_offset_seconds", 7 * 3600)
        if offset != 7 * 3600:
            raise ValueError(f"weather: camera {cam_id} answered in UTC{offset / 3600:+g} h, "
                             f"expected {TZ} (+7 h)")
        h = resp["hourly"]
        frames.append(pd.DataFrame({
            "camera_id": str(cam_id),
            # Asked with timezone=Asia/Bangkok, so stamps are local wall-clock time
            "time": pd.to_datetime(h["time"]).tz_localize(TZ),
            "precipitation": h["precipitation"],
            "temperature_c": h["temperature_2m"],
            "cloud_cover_pct": h["cloud_cover"],
        }))
    df = pd.concat(frames, ignore_index=True).sort_values(["camera_id", "time"])
    # End-of-hour sum -> rain during the hour starting at `time` (this column only)
    df["rain_mm"] = df.groupby("camera_id")["precipitation"].shift(-1)
    df = df[df["time"].between(FIRST_HOUR, LAST_HOUR)].drop(columns="precipitation")
    df[["rain_mm", "temperature_c", "cloud_cover_pct"]] = (
        df[["rain_mm", "temperature_c", "cloud_cover_pct"]].astype(float))
    df = df[WEATHER].reset_index(drop=True)
    validate(df, n_cameras=cameras["camera_id"].nunique())
    return df


def validate(df: pd.DataFrame, n_cameras: int) -> None:
    check_columns(df, WEATHER, "weather")
    n_hours = int((LAST_HOUR - FIRST_HOUR) / pd.Timedelta(hours=1)) + 1
    if df.duplicated(["camera_id", "time"]).any():
        raise ValueError("weather: duplicate (camera_id, time)")
    if len(df) != n_cameras * n_hours:
        raise ValueError(f"weather: {len(df)} rows, expected {n_cameras} × {n_hours}")
    values = ["rain_mm", "temperature_c", "cloud_cover_pct"]
    missing = df[values].isna().sum()
    if missing.any():
        detail = ", ".join(f"{c}: {n}" for c, n in missing[missing > 0].items())
        raise ValueError(
            f"weather: missing values from Open-Meteo ({detail}). If only the last hour "
            "of rain_mm is missing, end_date was not one day past the data week.")
    if (df["rain_mm"] < 0).any():
        raise ValueError("weather: negative rain_mm")


def fetch() -> pd.DataFrame:
    cams = load_cameras()
    df = parse(cams, fetch_raw(cams))
    cells = df.groupby("camera_id")["rain_mm"].sum().round(1).nunique()
    log.info("weather: %d rows, %d cameras, ~%d distinct rain series, %.1f mm max/hour",
             len(df), df["camera_id"].nunique(), cells, df["rain_mm"].max())
    return df


def save(df: pd.DataFrame) -> None:
    cfg = load_config()
    path = cfg["paths"]["external"] / "weather.parquet"
    df.to_parquet(path, index=False)
    log.info("saved %s", path)


if __name__ == "__main__":
    save(fetch())
