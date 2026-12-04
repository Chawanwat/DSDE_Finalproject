"""Congestion level per image from vehicle coverage (occupancy).

Occupancy depends a lot on the camera (zoom, angle, how much road is in view),
so each frame is compared with its own camera's busy level: the 95th percentile
of that camera's occupancy over the whole week.

    congestion = occupancy / camera p95 occupancy     (≈ 0 empty … ≥ 1 as packed as it gets)
    level      = free  (< 0.35) / busy (< 0.70) / jammed (≥ 0.70)

This is a proxy, not a speed: a full but moving road also scores high. Check the
thresholds against a sample of images before using the levels in slides.
"""
import numpy as np
import pandas as pd

LEVELS = ["free", "busy", "jammed"]
BUSY_AT = 0.35
JAMMED_AT = 0.70
PEAK_QUANTILE = 0.95


def add_congestion(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with `congestion` (float) and `congestion_level` (free/busy/jammed)."""
    peak = df.groupby("camera_id")["occupancy"].transform(lambda s: s.quantile(PEAK_QUANTILE))
    out = df.copy()
    out["congestion"] = (df["occupancy"] / peak.where(peak > 0)).fillna(0.0)
    out["congestion_level"] = np.select(
        [out["congestion"] >= JAMMED_AT, out["congestion"] >= BUSY_AT],
        ["jammed", "busy"], default="free")
    return out
