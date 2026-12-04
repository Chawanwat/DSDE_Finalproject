# Task 3 — build_features · Task 4 — Rain sensitivity analysis

Column contracts: `DASHBOARD_FEATURES`, `CAMERA_SENSITIVITY` in `bkk_cctv/schemas.py`
(single source of truth) and [`docs/data_dictionary.md`](../../../docs/data_dictionary.md).
Task split: `project.md` §7. Rules for every table: `camera_id` is **str**, timestamps are
**tz-aware Asia/Bangkok**. The dashboard picks up a real file only if it has every contract column.

## Task 3 — build_features (`build_features.py`)

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Task 1 | `data/processed/detections.parquet` | `DETECTIONS`, 1 row per usable image |
| | Task 2 | `data/external/weather.parquet`, `holidays.parquet` | `WEATHER`, `HOLIDAYS` |
| | given | `data/reference/cctv_info.csv` | camera_id (cast to str), latitude, longitude |
| **Hands over** | Tasks 4, 5 | `data/processed/traffic_features.parquet` | `DASHBOARD_FEATURES`, 1 row per usable image |

Until tasks 1–2 deliver, test with a small hand-made DataFrame that has the
`DETECTIONS` + `WEATHER` columns (`tests/unit/test_features.py`).

### Output: `traffic_features.parquet` (`DASHBOARD_FEATURES`)
Key: `path` unique; same rows and `path` values as `detections.parquet`.

| Column | dtype | Unit / allowed values | Example |
|---|---|---|---|
| path, camera_id, captured_at | str, str, datetime64 tz Asia/Bangkok | copied from detections | `"1028"`, `2026-08-27 15:12:40+07:00` |
| car, motorcycle, bus, truck, total | int | ≥ 0 | `7`, `4`, `0`, `1`, `12` |
| occupancy | float | 0–1 | `0.183` |
| hour | int | 0–23, `captured_at.dt.hour` | `15` |
| weekday | str | Monday … Sunday, `captured_at.dt.day_name()` | `"Thursday"` |
| is_weekend | bool | Saturday / Sunday | `False` |
| rain_mm | float | mm in that hour: weather row with `camera_id` equal and `time == captured_at.dt.floor("h")`; 0.0 if missing | `3.2` |
| is_raining | bool | `rain_mm >= 0.5` | `True` |
| rain_phase | str | `during` if raining; else `after` if the camera had rain in the previous 2 h; else `before` if rain in the next 2 h; else `dry` (per camera, on the hourly weather series) | `"during"` |

Extra columns (e.g. `is_holiday`, `temperature_c`, `congestion`) are allowed; the dashboard ignores them.
`is_holiday`: `holidays.date` is a naive calendar date (the one exception to the tz rule), so a
merge with tz-aware `captured_at` raises `ValueError`. Use:
```python
f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(holidays["date"])
```
Reference implementation of the rain-phase rule: `dashboard/core/mock.py::rain_phase` (city-wide there, per camera here).

## Task 4 — Rain sensitivity (`rain_sensitivity.py` + `notebooks/`)

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Task 3 (until then: `dashboard/core/mock.py::mock_features`, same columns) | `traffic_features.parquet` | `DASHBOARD_FEATURES` |
| **Hands over** | Task 5 (dashboard) | `data/processed/camera_sensitivity.parquet` | `CAMERA_SENSITIVITY`, 1 row per camera |
| | Task 6 (slides) | `reports/figures/*.png` | see [`reports/README.md`](../../../reports/README.md) |

Start from `dashboard/core/mock.py::camera_sensitivity` (a working first version): move it here,
add Benjamini–Hochberg FDR, before/during/after comparisons and congestion.

Mock input until task 3 delivers (same columns as the real file):
```python
import sys
import pandas as pd
from bkk_cctv.config import ROOT, load_config
sys.path.insert(0, str(ROOT / "dashboard"))   # core/ is in dashboard/, not in src/
from core import mock

p = load_config()["paths"]
quality = pd.read_parquet(p["interim"] / "quality.parquet")
cameras = pd.read_csv(p["reference"] / "cctv_info.csv").drop(columns=["ip_address"])
cameras["camera_id"] = cameras["camera_id"].astype(str)  # int ids fail ("lam value too large")
features = mock.mock_features(quality, cameras)          # DASHBOARD_FEATURES, 60,168 rows
sens = mock.camera_sensitivity(features, cameras)        # CAMERA_SENSITIVITY, 100 rows
```
Works from any folder (Jupyter at `localhost:8888`, or `docker compose run --rm --no-deps app python`).
The numbers are random: never put them in slides.

### Output: `camera_sensitivity.parquet` (`CAMERA_SENSITIVITY`)
Key: `camera_id` unique.

| Column | dtype | Unit / allowed values | Example |
|---|---|---|---|
| camera_id | str | | `"1028"` |
| location_en, latitude, longitude | str, float, float | from `cctv_info.csv` | `"Red Bridge Intersection"`, `13.793`, `100.530` |
| n_rain, n_dry | int | images with `rain_phase` `during` / `dry` | `58`, `402` |
| sensitivity_pct | float | % change vs the camera's dry baseline (same camera, hour, weekday/weekend); +10 = 10 % more vehicles in rain | `12.4` |
| p_value | float | 0–1, Welch t-test rain vs dry ratios; NaN if `n_rain` ≤ 2 | `0.013` |

### Congestion (`congestion.py`)
`add_congestion(df)` needs `camera_id` and `occupancy`; it returns a copy with
`congestion` (occupancy ÷ the camera's 95th-percentile occupancy, ≈ 0 … ≥ 1) and
`congestion_level` (`free` < 0.35 ≤ `busy` < 0.70 ≤ `jammed`). It is a proxy (a full
but moving road also scores high): check the thresholds on sample images before using them in slides.

```python
from bkk_cctv.analysis.congestion import add_congestion
feat = add_congestion(pd.read_parquet("data/processed/traffic_features.parquet"))
```

## Done check
```python
import pandas as pd
from bkk_cctv.schemas import CAMERA_SENSITIVITY, DASHBOARD_FEATURES, check_columns

f = pd.read_parquet("data/processed/traffic_features.parquet")
check_columns(f, DASHBOARD_FEATURES, "traffic_features")
assert f["path"].is_unique and f["camera_id"].map(type).eq(str).all()
assert str(f["captured_at"].dt.tz) == "Asia/Bangkok"
assert set(f["rain_phase"]) <= {"before", "during", "after", "dry"}
assert (f["is_raining"] == f["rain_phase"].eq("during")).all()

s = pd.read_parquet("data/processed/camera_sensitivity.parquet")
check_columns(s, CAMERA_SENSITIVITY, "camera_sensitivity")
assert s["camera_id"].is_unique and s["camera_id"].map(type).eq(str).all()
```
Then `docker compose restart dashboard`: the Overview "Data sources" table must say `real`.
