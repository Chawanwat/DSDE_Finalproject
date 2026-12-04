"""Mock data for the dashboard, built on the real dataset skeleton.

Real: camera ids, capture times and usable-image flags (data/interim/quality.parquet),
camera names and coordinates (data/reference/cctv_info.csv).
Random (seeded): vehicle counts, coverage (occupancy) and hourly rain.

Every table here has exactly the columns of the real contract in
bkk_cctv.schemas, so replacing a mock table with the real file needs no
dashboard change. Delete this module once all real tables exist.
"""
import numpy as np
import pandas as pd

from bkk_cctv.schemas import (
    CAMERA_SENSITIVITY,
    DASHBOARD_FEATURES,
    VEHICLE_COLS,
)

SEED = 42
RAIN_THRESHOLD_MM = 0.5  # an hour with at least this much rain counts as raining
PHASE_WINDOW_H = 2       # "before" / "after" = within this many hours of rain


def mock_rain(start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator) -> pd.Series:
    """Hourly city-wide rain (mm): afternoon storms, heavier from 27 Aug."""
    hours = pd.date_range(start.floor("D"), end.ceil("D"), freq="h", inclusive="left")
    rain = pd.Series(0.0, index=hours, name="rain_mm")
    for day in pd.date_range(start.floor("D"), end.floor("D"), freq="D"):
        heavy = day.day >= 27
        n_events = rng.integers(1, 3) if heavy else int(rng.random() < 0.6)
        for _ in range(n_events):
            t0 = day + pd.Timedelta(hours=int(rng.integers(12, 19)))
            dur = int(rng.integers(1, 4))
            mm = rng.gamma(2.0, 4.0 if heavy else 1.5, size=dur)
            idx = pd.date_range(t0, periods=dur, freq="h").intersection(rain.index)
            rain.loc[idx] += mm[: len(idx)]
    return rain.round(1)


def rain_phase(rain: pd.Series) -> pd.Series:
    """Label each hour before / during / after / dry relative to rain hours."""
    wet = rain >= RAIN_THRESHOLD_MM
    w = PHASE_WINDOW_H
    # rain in the next w hours / the previous w hours
    rain_ahead = wet[::-1].rolling(w, min_periods=1).max().shift(1)[::-1].fillna(0).astype(bool)
    rain_behind = wet.rolling(w, min_periods=1).max().shift(1).fillna(0).astype(bool)
    phase = pd.Series("dry", index=rain.index)
    phase[rain_ahead] = "before"
    phase[rain_behind] = "after"
    phase[wet] = "during"
    return phase


def mock_features(quality: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = quality.loc[quality["is_usable"], ["path", "camera_id", "captured_at"]].copy()

    rain = mock_rain(df["captured_at"].min(), df["captured_at"].max(), rng)
    phase = rain_phase(rain)
    hour_ts = df["captured_at"].dt.floor("h")
    df["rain_mm"] = hour_ts.map(rain).fillna(0.0).to_numpy()
    df["rain_phase"] = hour_ts.map(phase).fillna("dry").to_numpy()
    df["is_raining"] = df["rain_phase"].eq("during")
    df["hour"] = df["captured_at"].dt.hour
    df["weekday"] = df["captured_at"].dt.day_name()
    df["is_weekend"] = df["captured_at"].dt.dayofweek >= 5

    # Per-camera traffic level and (hidden) rain sensitivity
    cam_ids = cameras["camera_id"].to_numpy()
    base = pd.Series(rng.lognormal(2.7, 0.5, len(cam_ids)), index=cam_ids)
    sens = pd.Series(np.clip(rng.normal(0.12, 0.15, len(cam_ids)), -0.25, 0.6), index=cam_ids)

    h = df["hour"].to_numpy()
    rush = 1 + 0.6 * np.exp(-((h - 8) ** 2) / 2) + 0.7 * np.exp(-((h - 18) ** 2) / 3)
    weekend = np.where(df["is_weekend"], 0.8, 1.0)
    s = df["camera_id"].map(sens).to_numpy()
    rain_effect = 1 + s * np.select(
        [df["rain_phase"].eq("during"), df["rain_phase"].eq("after")], [1.0, 0.5], 0.0
    )
    lam = df["camera_id"].map(base).to_numpy() * rush * weekend * rain_effect
    total = rng.poisson(lam)
    split = rng.multinomial(total, [0.55, 0.35, 0.04, 0.06])
    for i, col in enumerate(VEHICLE_COLS):
        df[col] = split[:, i]
    df["total"] = total
    # Coverage grows with the count but saturates (boxes overlap when traffic is packed);
    # per-camera view size makes the same count cover more or less of the picture
    view = df["camera_id"].map(pd.Series(rng.uniform(0.6, 1.4, len(cam_ids)), index=cam_ids))
    occ = 0.55 * (1 - np.exp(-total / (35 * view.to_numpy())))
    df["occupancy"] = np.clip(occ * rng.normal(1, 0.12, len(df)), 0, 1).round(4)
    return df[DASHBOARD_FEATURES].reset_index(drop=True)


def camera_sensitivity(features: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    """Rain sensitivity per camera vs its own dry baseline.

    A first version of the real analysis: baseline = mean vehicles for the same
    camera, hour and weekday/weekend in dry hours; score = mean % above baseline
    while raining, with a Welch t-test (rain vs dry ratios).
    """
    from scipy import stats

    keys = ["camera_id", "hour", "is_weekend"]
    dry = features[features["rain_phase"].eq("dry")]
    baseline = dry.groupby(keys)["total"].mean().rename("baseline")
    df = features.join(baseline, on=keys)
    df = df[df["baseline"] > 0]
    df["ratio"] = df["total"] / df["baseline"]

    rows = []
    for cam, g in df.groupby("camera_id"):
        r_rain = g.loc[g["rain_phase"].eq("during"), "ratio"]
        r_dry = g.loc[g["rain_phase"].eq("dry"), "ratio"]
        p = stats.ttest_ind(r_rain, r_dry, equal_var=False).pvalue if len(r_rain) > 2 else np.nan
        rows.append({"camera_id": cam, "n_rain": len(r_rain), "n_dry": len(r_dry),
                     "sensitivity_pct": (r_rain.mean() - r_dry.mean()) * 100, "p_value": p})
    out = cameras[["camera_id", "location_en", "latitude", "longitude"]].merge(
        pd.DataFrame(rows), on="camera_id", how="inner")
    return out[CAMERA_SENSITIVITY]
