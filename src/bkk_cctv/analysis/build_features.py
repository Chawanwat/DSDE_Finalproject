"""Join detections with weather and holidays into the analysis-ready table (task 3).

Reads  data/processed/detections.parquet   (DETECTIONS: one row per usable image)
       data/external/weather.parquet       (WEATHER: one row per camera x hour)
       data/external/holidays.parquet      (HOLIDAYS: one row per public holiday, may be empty)
Writes data/processed/traffic_features.parquet
       (DASHBOARD_FEATURES + optional extras, same rows and paths as detections)

Added columns (spec: docs/data_dictionary.md):
  hour, weekday       local time of capture (captured_at is tz-aware Asia/Bangkok)
  is_weekend          Saturday or Sunday
  rain_mm             rain in the camera's area in that clock hour; 0.0 if no weather row
  is_raining          rain_mm >= RAIN_THRESHOLD_MM
  rain_phase          during if raining; else after if rain in the previous PHASE_WINDOW_H
                      hours; else before if rain in the next PHASE_WINDOW_H hours; else dry.
                      Worked out on each camera's full hourly weather series, not on the
                      images: there are no images 21:00-06:00, so rain at 22:00 must not
                      make the next 06:00 frame "after".
  extras (optional)   is_holiday, temperature_c, cloud_cover_pct,
                      rain_prev_1h_mm, rain_prev_3h_mm (rain summed over the previous 1 / 3 h)
  prep flags          when data/interim/prep_flags.parquet exists (analysis/data_prep.py):
                      is_night, is_dusk, hour_complete, camera_low_quality, count_outlier,
                      in_analysis. All rows are kept; task 4 filters on in_analysis.

Run:  python -m bkk_cctv.analysis.build_features               (Open-Meteo rain, default)
      python -m bkk_cctv.analysis.build_features --rain gauge  (BMA rain gauges: reads
      weather_gauge.parquet, writes traffic_features_gauge.parquet)
"""
import pandas as pd

from bkk_cctv.config import load_config
from bkk_cctv.log import get_logger
from bkk_cctv.schemas import (
    DASHBOARD_FEATURES,
    DETECTIONS,
    HOLIDAYS,
    PHASE_WINDOW_H,
    PREP_FLAGS,
    RAIN_THRESHOLD_MM,
    TZ,
    WEATHER,
    check_columns,
)

log = get_logger("pipeline")

# A few images without a weather row are filled as 0 mm / dry. More than this share
# (or a camera with no weather at all) means the join failed (wrong week, id format,
# camera missing from cctv_info): raise instead of filling the dry baseline with them.
MAX_MISSING_WEATHER = 0.01

EXTRAS = ["is_holiday", "temperature_c", "cloud_cover_pct", "rain_prev_1h_mm", "rain_prev_3h_mm"]
OUTPUT = DASHBOARD_FEATURES + EXTRAS
_HOURLY = ["rain_mm", "is_raining", "rain_phase", "temperature_c", "cloud_cover_pct",
           "rain_prev_1h_mm", "rain_prev_3h_mm"]


def _require_local_tz(s: pd.Series, table: str) -> None:
    tz = getattr(s.dt, "tz", None)
    if tz is None or str(tz) != TZ:
        raise ValueError(f"{table}.{s.name} must be tz-aware {TZ} (got tz={tz}); "
                         "a UTC or naive time would shift every rain value by hours")


def _phase(wet: pd.Series) -> pd.Series:
    """before / during / after / dry for one camera's contiguous hourly series."""
    w = wet.astype(float)
    behind = w.rolling(PHASE_WINDOW_H, min_periods=1).max().shift(1).fillna(0).astype(bool)
    ahead = (w[::-1].rolling(PHASE_WINDOW_H, min_periods=1).max().shift(1)[::-1]
             .fillna(0).astype(bool))
    phase = pd.Series("dry", index=wet.index)
    phase[ahead] = "before"
    phase[behind] = "after"   # after wins over before (between two showers)
    phase[wet] = "during"
    return phase


def hourly_rain(weather: pd.DataFrame) -> pd.DataFrame:
    """One row per camera x hour with every hourly column of the output.

    Each camera's series is put back on a gap-free hourly grid first, so rolling
    windows are in hours; a missing hour counts as 0.0 mm (same rule as a missing
    weather row in join_features).
    """
    parts, gaps = [], {}
    for cam, g in weather.sort_values(["camera_id", "time"]).groupby("camera_id", sort=False):
        g = g.set_index("time").asfreq("h")
        # a missing row or a NaN rain_mm (e.g. an hour the rain gauge did not measure)
        n_gap = int(g["rain_mm"].isna().sum())
        if n_gap:
            gaps[cam] = n_gap
        rain = g["rain_mm"].fillna(0.0)
        wet = rain >= RAIN_THRESHOLD_MM
        parts.append(pd.DataFrame({
            "camera_id": cam, "_hour": g.index, "rain_mm": rain.to_numpy(),
            "is_raining": wet.to_numpy(), "rain_phase": _phase(wet).to_numpy(),
            "temperature_c": g["temperature_c"].to_numpy(),
            "cloud_cover_pct": g["cloud_cover_pct"].to_numpy(),
            "rain_prev_1h_mm": rain.shift(1).to_numpy(),
            "rain_prev_3h_mm": rain.rolling(3, min_periods=1).sum().shift(1).to_numpy(),
        }))
    if gaps:
        worst = sorted(gaps.items(), key=lambda kv: -kv[1])[:5]
        log.warning(f"weather: {sum(gaps.values())} missing or unmeasured camera-hour(s) in "
                    f"{len(gaps)} camera(s), counted as 0 mm; most: {worst}")
    if not parts:
        return pd.DataFrame(columns=["camera_id", "_hour", *_HOURLY])
    return pd.concat(parts, ignore_index=True)


def add_prep_flags(features: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Attach data_prep's bool flags by path (1:1), keeping every feature row.

    The flags must cover exactly the feature paths: a stale prep_flags (older than
    detections) would leave NaN in the bool columns, and `df[df.in_analysis]` fails.
    `slot` is dropped (it is captured_at floored to 10 min, derivable)."""
    check_columns(flags, PREP_FLAGS, "prep_flags")
    cols = [c for c in flags.columns if c not in ("camera_id", "captured_at", "slot")]
    out = features.merge(flags[cols], on="path", how="left", validate="1:1")
    added = [c for c in cols if c != "path"]
    n_missing = int(out[added].isna().any(axis=1).sum()) if added else 0
    n_extra = int((~flags["path"].isin(features["path"])).sum())
    if n_missing or n_extra:
        raise ValueError(f"prep_flags does not match detections ({n_missing} image(s) without "
                         f"flags, {n_extra} flag row(s) for unknown images): re-run "
                         "python -m bkk_cctv.analysis.data_prep")
    out[added] = out[added].astype(bool)
    return out


def join_features(detections: pd.DataFrame, weather: pd.DataFrame,
                  holidays: pd.DataFrame,
                  max_missing_share: float = MAX_MISSING_WEATHER) -> pd.DataFrame:
    """Pure join: detections + hourly weather + holidays -> OUTPUT columns, one row per image.

    Raises if more than `max_missing_share` of the images, or every image of a camera,
    has no weather row (see MAX_MISSING_WEATHER)."""
    check_columns(detections, DETECTIONS, "detections")
    check_columns(weather, WEATHER, "weather")
    check_columns(holidays, HOLIDAYS, "holidays")
    _require_local_tz(detections["captured_at"], "detections")
    _require_local_tz(weather["time"], "weather")

    det = detections.copy()
    wx = weather.copy()
    det["camera_id"] = det["camera_id"].astype(str)
    wx["camera_id"] = wx["camera_id"].astype(str)
    if wx.duplicated(["camera_id", "time"]).any():
        raise ValueError("weather: (camera_id, time) must be unique")

    local = det["captured_at"]
    det["hour"] = local.dt.hour
    det["weekday"] = local.dt.day_name()
    det["is_weekend"] = local.dt.day_of_week >= 5
    # holidays.date is a naive calendar date (contract), so compare naive local dates
    if isinstance(holidays["date"].dtype, pd.DatetimeTZDtype):
        raise ValueError("holidays.date must be a naive calendar date (contract HOLIDAYS)")
    day = local.dt.tz_localize(None).dt.normalize()
    det["is_holiday"] = day.isin(pd.to_datetime(holidays["date"]).dt.normalize())

    det["_hour"] = local.dt.floor("h")
    df = det.merge(hourly_rain(wx), on=["camera_id", "_hour"], how="left",
                   validate="many_to_one")
    missing = df["rain_phase"].isna()
    share = float(missing.mean()) if len(df) else 0.0
    no_wx = sorted(set(df.loc[missing, "camera_id"]) - set(df.loc[~missing, "camera_id"]))
    if share > max_missing_share or no_wx:
        raise ValueError(f"weather join failed: {int(missing.sum()):,} of {len(df):,} images "
                         f"({share:.1%}) have no weather row; cameras with none at all: "
                         f"{no_wx[:10]}. Check weather.parquet covers the data week and the "
                         "same camera ids as detections.")
    if missing.any():
        sample = df.loc[missing, ["camera_id", "_hour"]].drop_duplicates().head(5)
        log.warning(f"{int(missing.sum())} image(s) have no weather for their camera and hour "
                    f"(counted as 0 mm, dry), e.g.\n{sample.to_string(index=False)}")
        df.loc[missing, "rain_mm"] = 0.0
        df.loc[missing, "is_raining"] = False
        df.loc[missing, "rain_phase"] = "dry"
    df["is_raining"] = df["is_raining"].astype(bool)

    out = df[OUTPUT].reset_index(drop=True)
    check_columns(out, DASHBOARD_FEATURES, "traffic_features")
    return out


# rain source -> (weather table in data/external, output table in data/processed)
RAIN_SOURCES = {
    "grid": ("weather.parquet", "traffic_features.parquet"),               # Open-Meteo ~10 km
    "gauge": ("weather_gauge.parquet", "traffic_features_gauge.parquet"),  # BMA rain gauges
}


def build_features(rain: str = "grid") -> pd.DataFrame:
    """Build the features table. rain="grid" (default) uses Open-Meteo (scrape/weather.py);
    rain="gauge" uses the nearest BMA rain gauge (scrape/bma_rain.py) and writes
    traffic_features_gauge.parquet, same columns, so both rain sources can be compared."""
    weather_name, out_name = RAIN_SOURCES[rain]
    cfg = load_config()
    p = cfg["paths"]
    detections = pd.read_parquet(p["processed"] / "detections.parquet")
    weather = pd.read_parquet(p["external"] / weather_name)
    holidays_path = p["external"] / "holidays.parquet"
    if holidays_path.exists():
        holidays = pd.read_parquet(holidays_path)
    else:
        log.warning("holidays.parquet not found: is_holiday is False for every image "
                    "(run scrape.holidays to check the week)")
        holidays = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                                 "name": pd.Series(dtype="object")})

    df = join_features(detections, weather, holidays)
    flags_path = p["interim"] / "prep_flags.parquet"
    if flags_path.exists():
        df = add_prep_flags(df, pd.read_parquet(flags_path))
        log.info(f"in_analysis: {int(df['in_analysis'].sum()):,} images")
    else:
        log.warning(f"{flags_path.name} not found: run analysis.data_prep to add the "
                    "is_night / in_analysis flags")
    df.to_parquet(p["processed"] / out_name, index=False)
    log.info(f"{out_name}: {len(df):,} rows, {df['camera_id'].nunique()} cameras, "
             f"phases {df['rain_phase'].value_counts().to_dict()}, "
             f"{int(df['is_holiday'].sum())} holiday rows")
    return df


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(description="Build the analysis-ready features table")
    _ap.add_argument("--rain", choices=sorted(RAIN_SOURCES), default="grid",
                     help="rain source: grid = Open-Meteo, gauge = BMA rain gauges")
    build_features(_ap.parse_args().rain)
