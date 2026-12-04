# Data Dictionary

Every table passed between pipeline stages. Column lists are enforced in code by
`src/bkk_cctv/schemas.py` — update both together.

## Task 0 — Schema contract (owner: one person, `project.md` §7)

| | |
|---|---|
| **Receives** | the column needs of tasks 1–5 (their READMEs) |
| **Hands over** | `src/bkk_cctv/schemas.py` + this file, committed before anyone branches; then locked (one editor, announce any new column) |
| **Done check** | `ruff check src dashboard tests && pytest -q` pass; every table below has a constant in `schemas.py` |

Contract constants: `MANIFEST`, `QUALITY`, `DETECTIONS` (task 1), `WEATHER`, `HOLIDAYS` (task 2),
`FEATURES` / `DASHBOARD_FEATURES` (task 3), `CAMERA_SENSITIVITY` (task 4).
Every stage checks its output before writing it:

```python
from bkk_cctv.schemas import DETECTIONS, check_columns
check_columns(df, DETECTIONS, "detections")   # ValueError listing the missing columns
```

| Task | README (inputs, outputs, examples, done check) |
|---|---|
| 1 YOLO detection | [`src/bkk_cctv/detect/README.md`](../src/bkk_cctv/detect/README.md) |
| 2 Weather + holidays | [`src/bkk_cctv/scrape/README.md`](../src/bkk_cctv/scrape/README.md) |
| 3 build_features, 4 rain sensitivity | [`src/bkk_cctv/analysis/README.md`](../src/bkk_cctv/analysis/README.md), [`notebooks/README.md`](../notebooks/README.md) |
| 5 Dashboard on real data | [`dashboard/README.md`](../dashboard/README.md) |
| 6 Presentation | [`reports/README.md`](../reports/README.md) |

| Table | File | Produced by | Grain |
|---|---|---|---|
| manifest | `data/interim/manifest.parquet` | `ingest/build_manifest.py` | 1 row per raw image |
| quality | `data/interim/quality.parquet` | `clean/quality_checks.py` | 1 row per raw image |
| detections | `data/processed/detections.parquet` | `detect/vehicle_detection.py` | 1 row per usable image |
| traffic_features | `data/processed/traffic_features.parquet` | `analysis/build_features.py` | 1 row per usable image |
| camera_sensitivity | `data/processed/camera_sensitivity.parquet` | `analysis/rain_sensitivity.py` (task 4) | 1 row per camera |
| cameras | `data/reference/cctv_info.csv` | dataset Drive folder (`ingest/download_images.py`) | 1 row per camera |
| camera_roads | `data/reference/camera_roads.csv` | `scrape/osm_roads.py` | 1 row per point along a camera's road |
| weather | `data/external/weather.parquet` | `scrape/weather.py` | 1 row per camera per hour |
| holidays | `data/external/holidays.parquet` | `scrape/holidays.py` | 1 row per public holiday |

Rules for every table: `camera_id` is a **str** (cast the csv int before joining);
timestamps are **tz-aware Asia/Bangkok** (never UTC, never naive).
One exception: `holidays.date` is a calendar date (naive midnight), not a timestamp; join it with
`captured_at.dt.tz_localize(None).dt.normalize()` (see the holidays section).
Per-stage contracts with examples and "done" checks: the README of each task folder
(listed in `project.md` §7).

## manifest
| Column | Type | Meaning |
|---|---|---|
| camera_id | str | Camera identifier (folder name and first `_` token of the filename) |
| captured_at | datetime, tz-aware Asia/Bangkok | Parsed from the `<YYYYMMDD>_<HHMMSS>` suffix of the filename |
| path | str | Image path relative to the project root (absolute only if `RAW_IMAGES_DIR` is outside it). Use `bkk_cctv.config.resolve()` to open it |

## quality = manifest +
| Column | Type | Meaning |
|---|---|---|
| readable | bool | OpenCV could decode the file |
| brightness | float | Mean grayscale value (0–255) |
| blur_var | float | Variance of Laplacian; low = blurry |
| phash | str | Perceptual hash (kept for reference; not used for duplicates) |
| thumb | str | 16×16 grayscale thumbnail as hex, used for frozen-frame detection |
| too_dark, too_blurry, is_duplicate | bool | Individual quality flags (thresholds in `config/config.yaml`) |
| is_usable | bool | Passed every check; only these go to detection |

## detections
| Column | Type | Meaning |
|---|---|---|
| path, camera_id, captured_at | | Carried over from quality |
| car, motorcycle, bus, truck | int | YOLO detections per class (0 if none) |
| total | int | Sum of vehicle classes |
| occupancy | float | Share (0–1) of the image covered by vehicle boxes (union, overlaps counted once). Congestion proxy: frames are ~10 min apart, so speed cannot be measured. See `detect/occupancy.py` |

## traffic_features = detections +
| Column | Type | Meaning |
|---|---|---|
| hour | int | 0–23 |
| weekday | str | Monday … Sunday |
| is_weekend | bool | Saturday or Sunday |
| rain_mm | float | mm of rain in the hour of `captured_at` (from weather, the camera's grid cell) |
| is_raining | bool | `rain_mm >= 0.5` (same as `rain_phase == "during"`) |
| rain_phase | str | `before` (rain within the next 2 h) / `during` / `after` (rain within the previous 2 h) / `dry`; `during` wins over `after` wins over `before` |
| *(planned)* congestion, congestion_level | float, str | occupancy ÷ the camera's 95th-percentile occupancy; free / busy / jammed. `analysis/congestion.py` |
| *(planned)* lat, lon, weather, is_holiday … | | Joined from `cctv_info.csv` and `data/external/` |

Columns up to `rain_phase` = `DASHBOARD_FEATURES` (what the dashboard needs).

## camera_sensitivity
| Column | Type | Meaning |
|---|---|---|
| camera_id, location_en, latitude, longitude | str, str, float, float | From `cctv_info.csv` |
| n_rain, n_dry | int | Images with `rain_phase == "during"` / `"dry"` used in the test |
| sensitivity_pct | float | % change in vehicles while raining vs the camera's dry baseline (same camera, hour, weekday/weekend); +10 = 10 % more |
| p_value | float | Welch t-test, rain vs dry ratios; NaN if `n_rain` ≤ 2 |

## weather (contract `WEATHER`)
| Column | Type | Meaning |
|---|---|---|
| camera_id | str | One row per camera per hour, 25–31 Aug 2026 |
| time | datetime, tz-aware Asia/Bangkok | **Start** of the hour. Joins on `captured_at.dt.floor("h")` |
| rain_mm | float, mm | Rain during the hour starting at `time` (Open-Meteo `precipitation` is a sum stamped at the **end** of the hour: take the value stamped `time + 1 h`) |
| temperature_c | float, °C | Air temperature at 2 m at `time` (instantaneous: Open-Meteo value stamped `time`, no shift) |
| cloud_cover_pct | float, 0–100 | Total cloud cover at `time` (instantaneous, no shift) |

## holidays (contract `HOLIDAYS`)
| Column | Type | Meaning |
|---|---|---|
| date | date (`datetime64` at midnight, **no tz**: the one exception to the tz-aware rule) | Local Bangkok date of the holiday |
| name | str | Holiday name (English if available) |

May be empty for 25–31 Aug (no public holiday expected); keep the file and columns anyway.
`date` is naive, so merging it with tz-aware `captured_at` raises `ValueError`. Use:
```python
f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(holidays["date"])
```
(`tz_localize(None)` keeps the Bangkok wall-clock time; it works on an empty holidays table too.)

## camera_roads (`camera_roads.csv`)
| Column | Type | Meaning |
|---|---|---|
| camera_id | str | Camera |
| part, seq | int | Line piece number per camera, point order within it |
| latitude, longitude | float | WGS84, one point every ~20 m |
| core | bool | True = within 300 m of the camera (what it sees); False = "nearest camera" extension |
| road, highway, snap_m | str, str, float | OSM road name, OSM class, camera-to-road distance (m) |

## cameras (`cctv_info.csv`)
| Column | Type | Meaning |
|---|---|---|
| camera_id | int in csv (cast to str before joining) | Matches manifest `camera_id` |
| location, location_detail | str | Thai name / direction |
| location_en, location_detail_en | str | English name / direction |
| latitude, longitude | float | WGS84 |
| ip_address | str | Camera IP (internal BMA network) |
| image_count | int | Images in the dataset for this camera |
