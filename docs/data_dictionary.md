# Data dictionary

Every table passed between pipeline stages. Column lists of the pipeline tables are enforced in
code by `src/bkk_cctv/schemas.py`: update both in the same commit. The two reference csvs
(`cameras`, `camera_roads`) have no constant there; their columns are listed only here. How each
table is made: [ARCHITECTURE.md](ARCHITECTURE.md#4-stages). Methods: [METHODS.md](METHODS.md).

Contract constants: `MANIFEST`, `QUALITY`, `DETECTIONS`, `PREP_FLAGS`, `WEATHER`, `HOLIDAYS`,
`RAIN_STATIONS`, `RAIN_GAUGES`, `WEATHER_GAUGE`, `FEATURES` / `DASHBOARD_FEATURES`,
`CAMERA_SENSITIVITY`. A stage checks its output before writing it (stages that do:
[ARCHITECTURE.md §1](ARCHITECTURE.md#1-overview-and-design-decisions)):

```python
from bkk_cctv.schemas import DETECTIONS, check_columns
check_columns(df, DETECTIONS, "detections")   # ValueError listing the missing columns
```

| Table | File | Produced by | Grain (one row =) | Key (unique) | Rows |
|---|---|---|---|---|---|
| manifest | `data/interim/manifest.parquet` | `ingest/build_manifest.py` | raw image | `path` | 61,319 |
| quality | `data/interim/quality.parquet` | `clean/quality_checks.py` | raw image | `path` | 61,319 (60,168 `is_usable`) |
| detection parts | `data/interim/detections_parts/<camera_id>.parquet` (+ `<camera_id>.json`: model, conf, iou, imgsz, classes, rider_proxy, git_commit, machine, n_images) | `detect/vehicle_detection.py` | usable image of one camera (`DETECTIONS` columns) | `path` | one file per camera, 100 files |
| detections | `data/processed/detections.parquet` (+ `detections.json`: settings, commits, machines, counts) | `vehicle_detection.py --merge` | usable image | `path` | 60,168 |
| prep_flags | `data/interim/prep_flags.parquet` | `analysis/data_prep.py` | usable image | `path` | 60,168 (same paths as detections; 51,398 `in_analysis`) |
| traffic_features | `data/processed/traffic_features.parquet` | `analysis/build_features.py` | usable image | `path` | 60,168 (same rows as detections) |
| traffic_features_gauge | `data/processed/traffic_features_gauge.parquet` | `analysis/build_features.py --rain gauge` | usable image | `path` | 60,168 (same rows and columns as traffic_features) |
| camera_sensitivity | `data/processed/camera_sensitivity.parquet` | notebook 04 via `analysis/rain_sensitivity.py` | camera | `camera_id` | 100 |
| weather | `data/external/weather.parquet` | `scrape/weather.py` | camera × hour | (`camera_id`, `time`) | 16,800 (100 × 168 h) |
| holidays | `data/external/holidays.parquet` | `scrape/holidays.py` | public holiday in 2026-08-25 … 31 | `date` | 0 (no holiday that week) |
| rain_stations | `data/external/rain_stations.parquet` | `scrape/bma_rain.py` | BMA rain gauge | `station_id` | ~127 (all gauges on the site's map) |
| rain_gauges | `data/external/rain_gauges.parquet` (raw cache: `data/external/bma_rain_raw/`) | `scrape/bma_rain.py` | gauge × 5-minute stamp | (`station_id`, `time`) | 92,736 (46 gauges × 2,016 readings) |
| weather_gauge | `data/external/weather_gauge.parquet` | `scrape/bma_rain.py` | camera × hour | (`camera_id`, `time`) | 16,800 (100 × 168 h) |
| cameras | `data/reference/cctv_info.csv` | dataset Drive folder (`ingest/download_images.py`) | camera | `camera_id` | 100 |
| camera_roads | `data/reference/camera_roads.csv` | `scrape/osm_roads.py` | point along a camera's road | (`camera_id`, `part`, `seq`) | 8,255 for 100 cameras (changes if `osm_roads` is re-run) |

**Joins:** images ↔ counts on `path` (detections, traffic_features and quality must use
byte-identical `path` values); weather on (`camera_id`, `captured_at.dt.floor("h")` = `time`);
cameras on `camera_id`.

**Rules for every table:** `camera_id` is a **str** (cast the csv int before joining); timestamps
are **tz-aware Asia/Bangkok** (never UTC, never naive). One exception: `holidays.date` is a
calendar date (naive midnight); see the holidays section.

## manifest
| Column | Type | Meaning |
|---|---|---|
| camera_id | str | Camera identifier (folder name and first `_` token of the file name) |
| captured_at | datetime, tz-aware Asia/Bangkok | Parsed from the `<YYYYMMDD>_<HHMMSS>` suffix of the file name |
| path | str | Image path relative to the project root, e.g. `data/raw/images/cctv_images/1028/1028_<name>_20260825_061012.jpg` (absolute only if `RAW_IMAGES_DIR` is outside the project). Open it with `bkk_cctv.config.resolve()` |

## quality = manifest +
| Column | Type | Meaning |
|---|---|---|
| readable | bool | OpenCV could decode the file |
| brightness | float | Mean grayscale value (0–255) |
| blur_var | float | Variance of Laplacian; low = blurry |
| phash | str | Perceptual hash (kept for reference; not used for duplicates) |
| thumb | str | 16×16 grayscale thumbnail as hex, used for frozen-frame detection. Extra column: in the file but **not** in the `QUALITY` contract |
| too_dark, too_blurry, is_duplicate | bool | Individual quality flags (thresholds in `config/config.yaml`) |
| is_usable | bool | Passed every check; only these go to detection |

## detections
| Column | Type | Meaning |
|---|---|---|
| path, camera_id, captured_at | str, str, datetime tz Asia/Bangkok | Copied from quality (keep `path` byte-identical, `camera_id` str, the tz) |
| car, motorcycle, bus, truck | int | YOLO detections per class (0 if none). `motorcycle` also counts lone riders (a `person` box overlapping no vehicle box, the rider proxy); persons are never counted otherwise |
| total | int | car + motorcycle + bus + truck |
| occupancy | float | Share (0–1) of the image covered by the union of vehicle boxes, lone-rider boxes included (overlaps counted once, exact area: `detect/occupancy.py::box_occupancy`). Congestion proxy; frames are ~10 min apart, so speed cannot be measured |

## prep_flags
`path, camera_id, captured_at`, `slot` (10-minute floor of `captured_at`) and six bool flags:
`is_night`, `is_dusk`, `hour_complete`, `camera_low_quality`, `count_outlier`, `in_analysis`.
Rules: [ARCHITECTURE.md §4.5](ARCHITECTURE.md#45-data-prep-and-features).

## traffic_features = detections +
| Column | Type | Meaning |
|---|---|---|
| hour | int | 0–23, `captured_at.dt.hour` |
| weekday | str | Monday … Sunday, `captured_at.dt.day_name()` |
| is_weekend | bool | Saturday or Sunday |
| rain_mm | float | mm of rain in the hour of `captured_at` (weather row with the same `camera_id` and `time == captured_at.dt.floor("h")`); 0.0 if there is no weather row. `build_features` raises if more than 1% of the images (or every image of a camera) has no weather row: that is a failed join, not dry weather |
| is_raining | bool | `rain_mm >= 0.5` (same as `rain_phase == "during"`) |
| rain_phase | str | per camera, on the hourly weather series: `during` if raining; else `after` if rain in the previous 2 h; else `before` if rain in the next 2 h; else `dry` (`during` wins over `after` wins over `before`) |

Columns up to `rain_phase` = `DASHBOARD_FEATURES` (required: what the dashboard needs).
Optional extra columns (allowed, the dashboard ignores them; use exactly these names):

| Column | Type | Meaning |
|---|---|---|
| congestion, congestion_level | float, str | occupancy ÷ the camera's 95th-percentile occupancy; `free` < 0.35 ≤ `busy` < 0.70 ≤ `jammed` (`analysis/congestion.py::add_congestion`; not stored in the files, added in notebook 04) |
| temperature_c, cloud_cover_pct | float | From weather, same join as `rain_mm`; NaN where an image has no weather row |
| is_holiday | bool | `captured_at` falls on a `holidays.date` |
| latitude, longitude | float | From `cctv_info.csv` (allowed; not in the current files) |
| rain_prev_1h_mm, rain_prev_3h_mm | float, mm | Rain summed over the previous 1 h / 3 h, current hour excluded (same camera, hourly weather series). NaN in each camera's first hour |
| is_night, is_dusk, hour_complete, camera_low_quality, count_outlier, in_analysis | bool | The `PREP_FLAGS` flags, attached by `path` when `prep_flags.parquet` exists (`slot` is not copied). The dashboard and the analysis use only `in_analysis` rows |

## traffic_features_gauge
Same columns, rows and rules as `traffic_features`, built from `weather_gauge.parquet` instead of
`weather.parquet`: `rain_mm`, `is_raining`, `rain_phase`, `rain_prev_*` follow the gauge. The main
rain source of the analysis and the dashboard; `traffic_features` (grid) is a comparison.

## camera_sensitivity
Built by notebook 04 from `traffic_features_gauge.parquet` with
`rain_sensitivity.camera_sensitivity` (also the dashboard's live fallback); needs `in_analysis`
(raises if missing). Exactly **100 rows, one per camera**, left-merged from all cameras, so
cameras without enough hours have `n_rain` / `n_dry` possibly 0 and `sensitivity_pct`, `p_value`,
`q_value` NaN. Gitignored. Method: [METHODS.md §8](METHODS.md#8-per-camera-sensitivity-exploratory).

| Column | Type | Meaning |
|---|---|---|
| camera_id | str | e.g. `"1028"` |
| latitude, longitude | float | From `cctv_info.csv` |
| location_en | str | From `cctv_info.csv`, **cleaned like the dashboard** (`dashboard/core/data.py::load_cameras`): where it is NaN (1 camera) or `connect BMAcctv` (4 cameras), the Thai `location` is used. Never NaN |
| n_rain, n_dry | int | **Camera-hours** (not images) of this camera with `rain_phase == "during"` / `"dry"`, from `in_analysis` rows only; 0 if none |
| sensitivity_pct | float | % change in mean vehicles per image in a camera-hour during rain vs dry for this camera, after the citywide hour × weekend shape, hour-of-day and date effects: `(exp(b) − 1) × 100` (+10 = 10% more). NaN if `n_rain < 3`, `n_dry < 3`, or rank-deficient |
| p_value | float | 0–1, t-test of `b` with HC3 SE; NaN when `sensitivity_pct` is NaN |
| q_value | float | 0–1, Benjamini–Hochberg FDR-adjusted `p_value` over the cameras that have one. `q_value < 0.05` marks a camera significant (the dashboard colours these) |
| *(extra)* ci_low, ci_high | float | 95% CI of `sensitivity_pct` (HC3 SE, transformed like the estimate). Not in the contract |

## weather (contract `WEATHER`)
| Column | Type | Meaning |
|---|---|---|
| camera_id | str | One row per camera per hour, 2026-08-25 00:00 … 2026-08-31 23:00 |
| time | datetime, tz-aware Asia/Bangkok | **Start** of the hour. Joins on `captured_at.dt.floor("h")` |
| rain_mm | float, mm, ≥ 0 | Rain during the hour starting at `time` (Open-Meteo `precipitation` is stamped at the **end** of the hour: the value stamped `time + 1 h`) |
| temperature_c | float, °C | Air temperature at 2 m at `time` (instantaneous, no shift) |
| cloud_cover_pct | float, 0–100 | Total cloud cover at `time` (instantaneous, no shift) |

## rain_stations (contract `RAIN_STATIONS`)
BMA Drainage and Sewerage Department rain gauges, from the `datawater` list of the
`weather.bangkok.go.th/rain/RainHistory` page.

| Column | Type | Meaning |
|---|---|---|
| station_id | str | The site's `rain_id` (e.g. `"5"`); joins rain_gauges and weather_gauge |
| code | str | Gauge code, e.g. `RF.STN.01` |
| name_en, district_en | str | Gauge name and district (English) |
| latitude, longitude | float | WGS84; NaN if the site gives none (or 0) |

## rain_gauges (contract `RAIN_GAUGES`)
Only the 2 nearest gauges of each camera are in the file.

| Column | Type | Meaning |
|---|---|---|
| station_id | str | Gauge (rain_stations) |
| time | datetime, tz-aware Asia/Bangkok | The site's stamp (Bangkok wall clock), **end** of the 5 minutes. Every 5 min, 25 Aug 00:00 … 31 Aug 23:55 (the site never returns the closing 1 Sep 00:00 stamp, so the hour 31 Aug 23:00 has 11 readings) |
| rain_5min_mm | float, mm | Rain in the 5 minutes ending at `time` (the site's `rf5min`); NaN = no reading. Steps of **0.5 mm**. A gauge that does not tip reads 0.0, not NaN. Raw values are kept: negative or > 30 mm values are dropped only when hours are built |

## weather_gauge (contract `WEATHER_GAUGE` = `WEATHER` + 2)
Same grain, key and coverage as `weather`, so it is a drop-in for `weather.parquet`
(`build_features --rain gauge`). Only the rain comes from the gauge. Rules:
[METHODS.md §1](METHODS.md#1-rain-sources).

| Column | Type | Meaning |
|---|---|---|
| camera_id, time | str, datetime tz Asia/Bangkok | As in `weather`: `time` = **start** of the hour |
| rain_mm | float, mm | Sum of the gauge's 5-minute readings stamped `time + 5 min` … `time + 1 h`. **NaN** = fewer than 9 of the 12 readings that hour; `build_features` counts it as 0 mm and warns (0 such camera-hours in the real week) |
| temperature_c, cloud_cover_pct | float | Copied from `weather.parquet` for the same camera and hour; NaN if that file is absent |
| station_id | str | The gauge used: the nearest **usable** one (else the next nearest usable); one gauge per camera for the whole week; 33 gauges used |
| station_km | float, km | Great-circle distance camera → gauge (median 0.86 km, max 2.86 km) |

## holidays (contract `HOLIDAYS`)
| Column | Type | Meaning |
|---|---|---|
| date | `datetime64[ns]` at midnight, **no tz** (the one exception to the tz rule) | Local Bangkok date of the holiday |
| name | str | Holiday name (English if available) |

Rows: only holidays from 2026-08-25 to 2026-08-31 (the data week). Empty in the real week; the
file and columns exist anyway. `date` is naive, so merging it with tz-aware `captured_at` raises
`ValueError`, and a tz-aware `date` would make `isin` silently return all False. Use:
```python
f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(holidays["date"])
```
(`tz_localize(None)` keeps the Bangkok wall-clock time; it works on an empty table too.)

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
| location_en, location_detail_en | str | English name / direction (`location_en` NaN for 1 camera, `connect BMAcctv` for 4) |
| latitude, longitude | float | WGS84 |
| ip_address | str | Camera IP (internal BMA network). Never read, copy or show it (the dashboard drops it on load) |
| image_count | int | Images in the dataset for this camera |
