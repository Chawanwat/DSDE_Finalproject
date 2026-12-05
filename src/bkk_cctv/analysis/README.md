# Task 3 — build_features · Task 4 — Rain sensitivity analysis

Column contracts: `DASHBOARD_FEATURES`, `CAMERA_SENSITIVITY` in `bkk_cctv/schemas.py`
(single source of truth) and [`docs/data_dictionary.md`](../../../docs/data_dictionary.md).
Task split: `project.md` §7. Rules for every table: `camera_id` is **str**, timestamps are
**tz-aware Asia/Bangkok**. The dashboard picks up a real file only if it has every contract column
(names only; dtype / tz are not checked, so run the done check below first).

## Data prep (`data_prep.py`) — run after detection

```bash
docker compose run --rm --no-deps detect python -m bkk_cctv.analysis.data_prep   # ~10 s
```

| | File | Content |
|---|---|---|
| **Reads** | `data/interim/quality.parquet`, `data/processed/detections.parquet` | |
| **Writes** | `data/interim/prep_flags.parquet` | 1 row per usable image (60,168; same `path` values as detections): `path, camera_id, captured_at, slot` (10-min floor) + bool flags below |
| | `reports/data_prep/coverage_by_camera.csv`, `camera_hour_coverage.csv`, `short_camera_days.csv`, `summary.md` | coverage, gaps, frozen camera-days, funnel, caveats |
| | `reports/figures/03_data_funnel.png`, `04_coverage_heatmap.png`, `05_hourly_profile.png` (+ `.csv`) | slide figures |

| Flag | Rule | Effect |
|---|---|---|
| `is_night` | hour ≥ 19 or < 6 (team decision) | excluded |
| `hour_complete` | ≥ 4 usable images in the camera-hour (6 expected) | excluded if False |
| `in_analysis` | `not is_night and hour_complete` (51,398 images) | **filter on this** |
| `is_dusk` | 18:30–18:59, light falls and counts drop | flag only (sensitivity check) |
| `camera_low_quality` | camera < 90 % usable images (5 cameras, frozen feeds) | flag only |
| `count_outlier` | per-camera robust z of `total` > 8 (6 images, real rush-hour scenes) | flag only |

`build_features` attaches the flags by `path` (`add_prep_flags`) and raises if `prep_flags.parquet`
is stale (paths differ from detections: re-run `data_prep` after every detection run). It keeps all
60,168 rows in `traffic_features.parquet`; task 4 and the dashboard filter on `in_analysis`:
```python
f = pd.read_parquet(p["processed"] / "traffic_features.parquet")
analysis = f[f["in_analysis"]]
``` Note: no images exist 21:01–06:00, and on 27 Aug 06:00–08:59 almost
no usable images (all cameras; 102 usable of ~1,800 expected).

## Task 3 — build_features (`build_features.py`)

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Task 1 | `data/processed/detections.parquet` | `DETECTIONS`, 1 row per usable image |
| | Task 2 | `data/external/weather.parquet`, `holidays.parquet` | `WEATHER`, `HOLIDAYS` |
| | given | `data/reference/cctv_info.csv` | camera_id (cast to str), latitude, longitude |
| **Hands over** | Tasks 4, 5 | `data/processed/traffic_features.parquet` | `DASHBOARD_FEATURES`, 1 row per usable image |

Tests: `tests/unit/test_features.py` (hand-made `DETECTIONS` + `WEATHER` frames, no network).
The output is checked against `DASHBOARD_FEATURES`. A failed weather join (more than 1 % of images,
or a whole camera, without a weather row) and stale prep flags raise instead of writing a
misleading table.

### Output: `traffic_features.parquet` (`DASHBOARD_FEATURES`)
Key: `path` unique; same rows and `path` values as `detections.parquet` (60,168 rows).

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

Optional extra columns are allowed and ignored by the dashboard; use the names listed in
`docs/data_dictionary.md` (`congestion`, `congestion_level`, `temperature_c`, `cloud_cover_pct`,
`is_holiday`, `latitude`, `longitude`, `rain_prev_1h_mm`, `rain_prev_3h_mm`).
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

`bkk_cctv.analysis.rain_sensitivity.camera_sensitivity` is the shared implementation used by
the notebook and the dashboard fallback. `dashboard/core/mock.py` only generates mock features.

`bkk_cctv.analysis.rain_sensitivity.camera_sensitivity(features, cameras)` returns one row per
camera with the existing `CAMERA_SENSITIVITY` columns plus `q_value`. It matches dry baselines by
camera × hour × weekday/weekend, filters to `in_analysis` when that flag is present, and retains
cameras without a usable baseline with zero counts and NaN estimates. `add_baseline_ratio` and
`rain_phase_summary` provide the shared matched-baseline calculation for notebook summaries.
`cluster_bootstrap_mean_intervals` provides two-way camera/day bootstrap intervals for grouped
means or contrasts. Welch p-values are NaN when there are fewer than three rainy or fewer than two
dry observations.

The Task 4 notebook exports camera/day bootstrap intervals alongside the phase, hourly, and
camera summaries. The data cover one week, so intervals are descriptive and should not be
presented as causal or citywide inference.

Mock input until task 3 delivers (same columns as the real file):
```python
import sys
import pandas as pd
from bkk_cctv.analysis.rain_sensitivity import camera_sensitivity
from bkk_cctv.config import ROOT, load_config
sys.path.insert(0, str(ROOT / "dashboard"))   # core/ is in dashboard/, not in src/
from core import mock

p = load_config()["paths"]
quality = pd.read_parquet(p["interim"] / "quality.parquet")
cameras = pd.read_csv(p["reference"] / "cctv_info.csv").drop(columns=["ip_address"])
cameras["camera_id"] = cameras["camera_id"].astype(str)  # int ids fail ("lam value too large")
bad = cameras["location_en"].isna() | cameras["location_en"].eq("connect BMAcctv")
cameras.loc[bad, "location_en"] = cameras.loc[bad, "location"]  # same fallback as dashboard/core/data.py
features = mock.mock_features(quality, cameras)          # DASHBOARD_FEATURES, 60,168 rows
sens = camera_sensitivity(features, cameras)             # CAMERA_SENSITIVITY, 100 rows
```
Works from any folder (Jupyter at `localhost:8888`, or `docker compose run --rm --no-deps app python`).
The numbers are random: never put them in slides.

### Output: `camera_sensitivity.parquet` (`CAMERA_SENSITIVITY`)
Key: `camera_id` unique; exactly 100 rows, one per camera, **including** cameras with no rainy image
(`n_rain = 0`, `sensitivity_pct` and `p_value` NaN). Build it with a left merge from all 100 cameras.
``camera_sensitivity` retains all cameras with a left merge. Rows without a usable dry baseline
have zero counts and NaN estimates.

| Column | dtype | Unit / allowed values | Example |
|---|---|---|---|
| camera_id | str | | `"1028"` |
| location_en, latitude, longitude | str, float, float | from `cctv_info.csv`; `location_en` cleaned as in the snippet above (NaN / `connect BMAcctv` → Thai `location`), never NaN | `"Red Bridge Intersection"`, `13.793`, `100.530` |
| n_rain, n_dry | int | images with `rain_phase` `during` / `dry` that have a dry baseline; 0 if none | `58`, `402` |
| sensitivity_pct | float | % change vs the camera's dry baseline (same camera, hour, weekday/weekend); +10 = 10 % more vehicles in rain; NaN if `n_rain == 0` | `12.4` |
| p_value | float | 0–1, Welch t-test rain vs dry ratios; NaN if `n_rain` ≤ 2 | `0.013` |
| *(optional)* q_value | float | 0–1, Benjamini–Hochberg FDR of `p_value` over all cameras (used by the slides; the dashboard still uses `p_value`) | `0.041` |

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
d = pd.read_parquet("data/processed/detections.parquet")
assert len(f) == len(d) and set(f["path"]) == set(d["path"])
assert f["path"].is_unique and f["camera_id"].map(type).eq(str).all()
assert str(f["captured_at"].dt.tz) == "Asia/Bangkok"
assert set(f["rain_phase"]) <= {"before", "during", "after", "dry"}
assert (f["is_raining"] == f["rain_phase"].eq("during")).all()
assert (f["is_raining"] == (f["rain_mm"] >= 0.5)).all()

s = pd.read_parquet("data/processed/camera_sensitivity.parquet")
check_columns(s, CAMERA_SENSITIVITY, "camera_sensitivity")
assert s["camera_id"].is_unique and s["camera_id"].map(type).eq(str).all() and len(s) == 100
assert s["location_en"].notna().all() and not s["location_en"].eq("connect BMAcctv").any()
```
Then `docker compose restart dashboard`: the Overview "Data sources" table must say `real`.
