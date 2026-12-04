# Task 1 — YOLO detection

Count vehicles on every usable image and measure how much of the picture they cover.
Column contracts: `bkk_cctv/schemas.py` (single source of truth) and
[`docs/data_dictionary.md`](../../../docs/data_dictionary.md). Task split: `project.md` §7.

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Component 1 (already done) | `data/interim/quality.parquet` | `QUALITY`, 1 row per raw image (61,319) |
| **Hands over** | Task 3 (build_features) | `data/processed/detections.parquet` | `DETECTIONS`, 1 row per **usable** image (60,168) |

Run: `python -m bkk_cctv.detect.vehicle_detection` (settings in `config/config.yaml` → `detect:`).
On Colab: save a checkpoint per camera so a disconnect can resume; share the parquet in the team Drive.

## Input: `quality.parquet`
Use only rows with `is_usable == True`. Open images with `bkk_cctv.config.resolve(path)`.

| Column | dtype | Values | Example |
|---|---|---|---|
| path | str | relative to the project root | `data/raw/images/cctv_images/1028/1028_<name>_20260825_061012.jpg` |
| camera_id | str | 100 cameras | `"1028"` |
| captured_at | datetime64, tz Asia/Bangkok | 25–31 Aug 2026, 06:00–21:01 | `2026-08-25 06:10:12+07:00` |
| is_usable | bool | | `True` |

## Output: `detections.parquet` (`DETECTIONS`)
Key: `path` is unique (one row per usable image). Keep `path` byte-identical to
`quality.parquet`: the dashboard joins images and counts on it.

| Column | dtype | Unit / allowed values | Example |
|---|---|---|---|
| path | str | copied from input | `data/raw/images/cctv_images/1028/1028_<name>_20260825_061012.jpg` |
| camera_id | str | copied (never int) | `"1028"` |
| captured_at | datetime64, tz Asia/Bangkok | copied (keep the tz) | `2026-08-25 06:10:12+07:00` |
| car, motorcycle, bus, truck | int | ≥ 0, 0 if none | `7`, `4`, `0`, `1` |
| total | int | car + motorcycle + bus + truck | `12` |
| occupancy | float | 0–1, share of the image covered by the union of vehicle boxes, exact area (`occupancy.box_occupancy`) | `0.183` |

## Done check
```python
import pandas as pd
from bkk_cctv.schemas import DETECTIONS, VEHICLE_COLS, check_columns

df = pd.read_parquet("data/processed/detections.parquet")
check_columns(df, DETECTIONS, "detections")
q = pd.read_parquet("data/interim/quality.parquet")
assert df["path"].is_unique and set(df["path"]) == set(q.loc[q["is_usable"], "path"])
assert df["camera_id"].map(type).eq(str).all()
assert str(df["captured_at"].dt.tz) == "Asia/Bangkok"
assert (df["total"] == df[VEHICLE_COLS].sum(axis=1)).all()
assert df["occupancy"].between(0, 1).all()
```
