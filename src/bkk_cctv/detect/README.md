# Task 1 — YOLO detection

Count vehicles on every usable image and measure how much of the picture they cover.
Column contracts: `bkk_cctv/schemas.py` (single source of truth) and
[`docs/data_dictionary.md`](../../../docs/data_dictionary.md). Task split: `project.md` §7.

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Component 1 (already done) | `data/interim/quality.parquet` | `QUALITY`, 1 row per raw image (61,319) |
| **Hands over** | Task 3 (build_features) | `data/processed/detections.parquet` | `DETECTIONS`, 1 row per **usable** image (60,168) |

Settings: `config/config.yaml` → `detect:` (model `yolo26s.pt`, imgsz 640, conf 0.15, iou 0.7,
COCO classes person / car / motorcycle / bus / truck, `rider_proxy: true`). Measured speed:
**0.10 s/image** in a short benchmark on a Mac M4 in Docker (CPU); the full run of all 60,168
images (2026-12-04) averaged **0.114 s/image ≈ 1.9 h** on one machine (a fanless laptop slows down
when hot).

### Model choice and accuracy (2026-12-04)
Scored on 30 sampled frames (12 day, 10 rush hour, 8 night, 21 cameras) whose on-road
motorcycles were counted by eye (162; parked bikes not counted). Count-level: TP = min(pred, true)
per image, FP = extra, FN = missing. Day + rush hour (22 frames, 135 motorcycles):

| config | motorcycle recall | precision |
|---|---|---|
| yolov8n 640, conf 0.25 (first run) | 0.04 | 0.86 |
| yolo26s 640, conf 0.10, no rider proxy | 0.59 | 0.85 |
| **yolo26s 640, conf 0.15, iou 0.7 + rider proxy (used)** | **0.83** | **0.79** |
| yolo26m 640, conf 0.15 + rider proxy | 0.83 | 0.83 (3× slower) |

65+ configs tried (yolov8 / yolo11 / yolo26, s–l, imgsz 640–1280, conf 0.10–0.25; larger imgsz
made things worse on these 352×288 frames). **Rider proxy:** the rider is often detected as
`person` while the bike is not, so a person box that overlaps no vehicle box (and is not in the
top 15% of the frame) counts as one motorcycle. **Limits:** night frames (19:00–06:00, ~14% of
images) are unreliable (recall ≈ 0.19) and the team leaves them out of the analysis; false
positives come mostly from pedestrians on the sidewalk and person + bike boxes of one rider
counted twice, and a rider plus a pillion passenger on an undetected bike counted as 2 bikes (pedestrians drop in rain, so check rain effects on cars too). The answer key was
counted by one person on low-res frames: treat the numbers as approximate. Files:
`.tmp_agent/model_eval/` (not in git).

## Run it (one machine or several)
The work is split **by camera**. Each finished camera is saved right away as
`data/interim/detections_parts/<camera_id>.parquet` + `<camera_id>.json` (model, conf, iou, imgsz,
classes, rider_proxy, git commit, machine, time). Running the same command again **skips finished cameras** (resume after
a crash or a closed laptop). A camera is redone only if its settings or image count changed.

| Command (prefix `HOST_NAME=$(hostname) docker compose run --rm detect`, or run it in your Python env) | Does |
|---|---|
| `python -m bkk_cctv.detect.vehicle_detection --limit 300` | speed test on 300 sample images, writes nothing |
| `python -m bkk_cctv.detect.vehicle_detection` | all cameras on this machine, then merge |
| `python -m bkk_cctv.detect.vehicle_detection --shard 2/3` | only this machine's share (every 3rd camera starting at the 2nd), no merge |
| `python -m bkk_cctv.detect.vehicle_detection --merge` | check all parts and write `data/processed/detections.parquet` + `detections.json` |

### Splitting the run across teammates' machines
1. **Same code and settings everywhere:** everyone checks out the **same commit** (`git pull`) and
   does not edit `config.yaml → detect:`. The merge refuses parts made with a different
   model / conf / iou / imgsz / classes / rider_proxy, and warns if the commits differ.
2. **Setup on each machine:** Docker Desktop (`docker compose build`) *or* Python 3.12 +
   `pip install -r requirements.txt`. Use the `detect` service (it has the 2 GB shared memory torch
   needs; `HOST_NAME=$(hostname)` puts your machine's name in the parts' `.json`, the container's own
   hostname is random). The weights `models/yolo26s.pt` are not in git; if missing, ultralytics
   downloads them into `models/` on the first run.
   **Windows:** clone inside WSL2 and run Docker from there (a bind mount from `C:\` reads 60k images
   very slowly); with a venv, activate it with `.venv\Scripts\activate`.
3. **Same input:** download the images with `python -m bkk_cctv.ingest.download_images` (1.6 GB,
   into `data/raw/images/`; do **not** set `RAW_IMAGES_DIR`: images outside the project folder are not
   mounted into Docker, and `quality.parquet` stores paths relative to the project root, e.g. `data/raw/images/...`) and put the team's `quality.parquet` from Drive in `data/interim/` (do not rebuild your own).
4. **Run your share:** with 3 machines, person 1 runs `--shard 1/3`, person 2 `--shard 2/3`, person 3
   `--shard 3/3` (each ≈ 33 cameras, ≈ 40 min at the speed above). Interrupted? Run the same command again.
5. **Collect:** everyone uploads their `data/interim/detections_parts/` files into **one** team Drive
   folder `detections_parts/` (file names are camera ids, so nobody overwrites anyone).
6. **Merge (one person):** download all parts into `data/interim/detections_parts/`, run `--merge`,
   then the done check below, then upload `detections.parquet` + `detections.json` to the team Drive
   for task 3.

A GPU makes it much faster: the Docker image has a CPU-only torch, so with an NVIDIA GPU run outside
Docker (Python env with CUDA torch; optional `detect.device` in `config.yaml`, e.g. `0` or `mps`, not a
merge setting) or on Colab with the same `--shard` option: **Colab steps in `SETUP.md` §C** (the parts
folder must live on Drive, Colab's disk is wiped on disconnect).
Do not run the full Prefect pipeline after this: it rebuilds `quality.parquet` first, so the team's
copy (and the usable set the parts were made from) can change before it re-merges.

## Input: `quality.parquet`
Use only rows with `is_usable == True`. Open images with `bkk_cctv.config.resolve(path)`.
Columns used below; the file also has the other `QUALITY` flags and an extra `thumb` column.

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
