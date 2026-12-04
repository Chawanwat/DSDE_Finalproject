# Data Dictionary

Every table passed between pipeline stages. Column lists of the pipeline tables are enforced in code by
`src/bkk_cctv/schemas.py` — update both together. The two reference csvs (`cameras`, `camera_roads`)
have no constant there; their columns are listed only here.

## Task 0 — Schema contract (owner: one person, `project.md` §7)

| | |
|---|---|
| **Receives** | the column needs of tasks 1–5 (their READMEs) |
| **Hands over** | `src/bkk_cctv/schemas.py` + this file, committed before anyone branches; then locked (one editor, announce any new column) |
| **Done check** | `ruff check src dashboard tests && pytest -q` pass; every **pipeline** table below has a constant in `schemas.py` (the two reference csvs, `cameras` and `camera_roads`, have none) |

Contract constants: `MANIFEST`, `QUALITY`, `DETECTIONS`, `PREP_FLAGS` (task 1), `WEATHER`, `HOLIDAYS`
(task 2), `FEATURES` / `DASHBOARD_FEATURES` (task 3), `CAMERA_SENSITIVITY` (task 4).
Each pipeline stage must check its output before writing it. `build_manifest`, `quality_checks`,
`vehicle_detection`, `data_prep`, `weather`, `holidays` and `build_features` (`DASHBOARD_FEATURES`) do;
`osm_roads` writes a reference csv with no check; `rain_sensitivity.py` does not exist yet. Pattern:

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

| Table | File | Produced by | Grain (one row =) | Key (unique) | Rows |
|---|---|---|---|---|---|
| manifest | `data/interim/manifest.parquet` | `ingest/build_manifest.py` | raw image | `path` | 61,319 |
| quality | `data/interim/quality.parquet` | `clean/quality_checks.py` | raw image | `path` | 61,319 (60,168 `is_usable`) |
| detection parts | `data/interim/detections_parts/<camera_id>.parquet` (+ `<camera_id>.json`: model, conf, iou, imgsz, classes, rider_proxy, git_commit, machine, n_images) | `detect/vehicle_detection.py` (task 1) | usable image of one camera (`DETECTIONS` columns) | `path` | one file per camera, 100 files |
| detections | `data/processed/detections.parquet` (+ `detections.json`: settings, commits, machines, counts) | `vehicle_detection.py --merge` (task 1) | usable image | `path` | 60,168 |
| prep_flags | `data/interim/prep_flags.parquet` | `analysis/data_prep.py` (task 1) | usable image (`PREP_FLAGS`: path, camera_id, captured_at, slot + 6 bool flags, see the analysis README) | `path` | 60,168 (same paths as detections; 51,398 `in_analysis`) |
| traffic_features | `data/processed/traffic_features.parquet` | `analysis/build_features.py` (task 3) | usable image | `path` | 60,168 (same rows as detections) |
| camera_sensitivity | `data/processed/camera_sensitivity.parquet` | `analysis/rain_sensitivity.py` (task 4) | camera | `camera_id` | 100 |
| cameras | `data/reference/cctv_info.csv` | dataset Drive folder (`ingest/download_images.py`) | camera | `camera_id` | 100 |
| camera_roads | `data/reference/camera_roads.csv` | `scrape/osm_roads.py` | point along a camera's road | (`camera_id`, `part`, `seq`) | 8,255 for 100 cameras (changes if `osm_roads` is re-run) |
| weather | `data/external/weather.parquet` | `scrape/weather.py` (task 2) | camera × hour | (`camera_id`, `time`) | 16,800 (100 × 168 h) |
| holidays | `data/external/holidays.parquet` | `scrape/holidays.py` (task 2) | public holiday in 2026-08-25 … 31 | `date` | 0 or more (probably 0: no holiday that week) |

Joins: images ↔ counts on `path` (detections, traffic_features and quality must use byte-identical
`path` values); weather on (`camera_id`, `captured_at.dt.floor("h")` = `time`); cameras on `camera_id`.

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
| thumb | str | 16×16 grayscale thumbnail as hex, used for frozen-frame detection. Extra column: in the file but **not** in the `QUALITY` contract (nothing downstream needs it) |
| too_dark, too_blurry, is_duplicate | bool | Individual quality flags (thresholds in `config/config.yaml`) |
| is_usable | bool | Passed every check; only these go to detection |

## detections
| Column | Type | Meaning |
|---|---|---|
| path, camera_id, captured_at | | Carried over from quality |
| car, motorcycle, bus, truck | int | YOLO detections per class (0 if none). `motorcycle` also counts lone riders (a `person` box overlapping no vehicle box, `detect.rider_proxy`); persons are never counted otherwise |
| total | int | Sum of vehicle classes |
| occupancy | float | Share (0–1) of the image covered by vehicle boxes, lone-rider boxes included (union, overlaps counted once). Congestion proxy: frames are ~10 min apart, so speed cannot be measured. See `detect/occupancy.py` |

## traffic_features = detections +
| Column | Type | Meaning |
|---|---|---|
| hour | int | 0–23 |
| weekday | str | Monday … Sunday |
| is_weekend | bool | Saturday or Sunday |
| rain_mm | float | mm of rain in the hour of `captured_at` (weather row with the same `camera_id` and `time == captured_at.dt.floor("h")`); 0.0 if there is no weather row. `build_features` raises if more than 1 % of the images (or every image of a camera) has no weather row: that is a failed join, not dry weather |
| is_raining | bool | `rain_mm >= 0.5` (same as `rain_phase == "during"`) |
| rain_phase | str | `before` (rain within the next 2 h) / `during` / `after` (rain within the previous 2 h) / `dry`; `during` wins over `after` wins over `before` |

Columns up to `rain_phase` = `DASHBOARD_FEATURES` (required: what the dashboard needs).
Optional extra columns (allowed, the dashboard ignores them; use exactly these names):

| Column | Type | Meaning |
|---|---|---|
| congestion, congestion_level | float, str | occupancy ÷ the camera's 95th-percentile occupancy; `free` / `busy` / `jammed` (`analysis/congestion.py::add_congestion`) |
| temperature_c, cloud_cover_pct | float | from weather, same join as `rain_mm` |
| is_holiday | bool | `captured_at` falls on a `holidays.date` (one-liner in the holidays section) |
| latitude, longitude | float | from `cctv_info.csv` |
| rain_prev_1h_mm, rain_prev_3h_mm | float, mm | rain summed over the previous 1 h / 3 h, current hour excluded (same camera, hourly weather series; `project.md` §6 item 2). NaN in each camera's first hour |
| is_night, is_dusk, hour_complete, camera_low_quality, count_outlier, in_analysis | bool | the `PREP_FLAGS` flags from `prep_flags.parquet`, attached by `path` when that file exists (`slot` is not copied). `build_features` raises if the flags do not cover exactly the detections paths (re-run `data_prep`). The dashboard and task 4 use only `in_analysis` rows |

`temperature_c` and `cloud_cover_pct` are NaN where an image has no weather row.

## camera_sensitivity
| Column | Type | Meaning |
|---|---|---|
| camera_id, latitude, longitude | str, float, float | From `cctv_info.csv` |
| location_en | str | From `cctv_info.csv`, **cleaned like the dashboard** (`dashboard/core/data.py::load_cameras`): where it is NaN (1 camera) or `connect BMAcctv` (4 cameras), use the Thai `location`. Never NaN |
| n_rain, n_dry | int | Images with `rain_phase == "during"` / `"dry"` used in the test (only images whose camera × hour × weekday/weekend group has a dry baseline > 0); 0 if none |
| sensitivity_pct | float | % change in vehicles while raining vs the camera's dry baseline (same camera, hour, weekday/weekend); +10 = 10 % more; NaN if `n_rain == 0` (or no dry baseline) |
| p_value | float | Welch t-test, rain vs dry ratios; NaN if `n_rain` ≤ 2 |
| *(optional)* q_value | float | Benjamini–Hochberg FDR-adjusted `p_value` over all cameras (task 4). Not in the contract yet; the dashboard still marks significance with `p_value < 0.05` |

Rows: exactly **100, one per camera**, including cameras with no rainy image (`n_rain = 0`,
`sensitivity_pct` and `p_value` NaN). Build it with a **left** merge from all 100 cameras.
The reference `dashboard/core/mock.py::camera_sensitivity` drops images without a dry baseline > 0
and uses an **inner** merge, so a camera with no usable baseline would disappear (with the mock
data all 100 cameras survive); switch it to a left merge when moving it to `analysis/`.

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

Rows: only holidays from 2026-08-25 to 2026-08-31 (the data week). Probably empty (no public holiday
expected that week); keep the file and columns anyway.
`date` is naive, so merging it with tz-aware `captured_at` raises `ValueError`. Use:
```python
f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(holidays["date"])
```
(`tz_localize(None)` keeps the Bangkok wall-clock time; it works on an empty holidays table too.)

## camera_roads (`camera_roads.csv`)
| Column | Type | Meaning |
|---|---|---|
| camera_id | str (digits in the csv: read with `dtype={"camera_id": str}`) | Camera |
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
| ip_address | str | Camera IP (internal BMA network). Never read, copy or show it (the dashboard drops it on load) |
| image_count | int | Images in the dataset for this camera |
