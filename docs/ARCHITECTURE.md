# Architecture

| | |
|---|---|
| Project | Bangkok CCTV Image Analysis (DSDE-CEDT 2110403, 2026/1) |
| Type | Data engineering + computer vision + data science |
| Stack | Python 3.11–3.12 · pandas / Parquet · OpenCV · YOLO (ultralytics) · Prefect · Docker Compose · requests · statsmodels · Streamlit / Plotly |
| Team | Small team (≤ 6 students) |

Setup and run order: [README.md](../README.md). Methods, results and wording:
[METHODS.md](METHODS.md). Columns: [data_dictionary.md](data_dictionary.md). Team status:
[project.md](../project.md).

## 1. Overview and design decisions

The project is a **batch data pipeline** feeding an **analytical dashboard**:

```
 Google Drive (61,319 CCTV images, 100 cameras)       Web sources / APIs
            │                                               │
   ingest ──► clean ──► detect ──────────┐           scrape (required task)
 (manifest)  (quality)  (vehicle counts)  ▼                 │
                                     analysis ◄─────────────┘
                              (prep flags, traffic_features)
                                          │
                          ┌───────────────┴───────────────┐
                     dashboard (BI)               notebooks / reports
                     Component 3                  Component 2 & 4
```

1. **Stage per module, file-based handoff.** Each stage reads one table from `data/` and writes
   the next one as Parquet. Stages share no in-memory state, so team members can work on
   different stages in parallel, re-run one stage, or debug it in a notebook from its input file.
2. **Installable package (`src/` layout).** All logic lives in `src/bkk_cctv/`, installed with
   `pip install -e .`. Pipeline, dashboard, notebooks and tests all import it the same way
   (`from bkk_cctv... import ...`), with no `sys.path` hacks; the `src/` layer also stops tests
   from importing uninstalled code.
3. **Thin orchestration.** `pipeline/flow.py` (Prefect) only wires the stage functions together.
   This covers the "workflow management / end-to-end" bonus in Component 1 without tying stage
   code to Prefect: every stage still runs on its own with `python -m`.
4. **Config and secrets out of code.** Thresholds and paths go in `config/config.yaml`
   (committed). Machine-specific paths go in `.env` (not committed; `.env.example` is the
   template).
5. **Data contracts.** `schemas.py` lists the required columns of every pipeline table (not the
   two reference csvs). Stages check their output before writing, so a broken upstream stage
   fails at once instead of silently corrupting the dashboard: `build_manifest`,
   `quality_checks`, `vehicle_detection`, `data_prep`, `weather`, `holidays`, `bma_rain`,
   `build_features` (`DASHBOARD_FEATURES`) and `rain_sensitivity.camera_sensitivity`
   (`CAMERA_SENSITIVITY`). The check covers column names only, not dtypes or tz. `osm_roads`
   writes a reference csv with no check.
6. **Reproducible environment with Docker Compose.** One image (`Dockerfile`) holds every Python
   dependency; `docker-compose.yml` runs the dashboard, Jupyter, detection and the pipeline from
   it. The project folder is mounted into the containers, so the file handoff in `data/` works
   the same inside and outside Docker.

Deliberately **not** included: no web backend, no Kubernetes, no microservices, no message
broker (the pipeline is batch). The grading rewards a working end-to-end workflow and insights,
not deployment infrastructure.

## 2. Folder layout

```
DSDE_Finalproject/
├── README.md                    setup, run order, troubleshooting
├── project.md                   team status (Thai)
├── pyproject.toml               package metadata + pytest / ruff config
├── requirements.txt             all dependencies (ends with -e .)
├── .env.example                 template for local overrides
├── Dockerfile, docker-compose.yml, .dockerignore, .gitignore, LICENSE
├── .github/workflows/ci.yml     lint + unit tests on every push / PR
├── .github/requirements-ci.*    what CI installs: the list (.in) and its hash-locked versions (.txt)
├── .streamlit/config.toml       dashboard theme and error settings
├── config/config.yaml           paths, quality thresholds, YOLO settings, Drive ids
├── data/                        NOT in git except reference/*.csv and .gitkeep
│   ├── raw/images/              original CCTV images, never modified
│   ├── interim/                 manifest, quality, prep_flags (.parquet), detections_parts/
│   ├── processed/               detections, traffic_features(_gauge), camera_sensitivity
│   ├── external/                weather(_gauge), rain_stations, rain_gauges, holidays,
│   │                            bma_rain_raw/ (cache), osm_roads.json
│   └── reference/               cctv_info.csv, camera_roads.csv (in git)
├── src/bkk_cctv/                the installable package
│   ├── config.py                loads config.yaml + .env, resolves paths
│   ├── schemas.py               column contracts, check_columns()
│   ├── log.py                   shared logger (console + logs/)
│   ├── ingest/                  download_images.py, build_manifest.py
│   ├── clean/                   quality_checks.py
│   ├── detect/                  vehicle_detection.py, occupancy.py, count_eval.py
│   ├── scrape/                  weather.py, holidays.py, bma_rain.py, osm_roads.py
│   ├── analysis/                data_prep.py, build_features.py, rain_sensitivity.py,
│   │                            congestion.py
│   └── pipeline/                flow.py (Prefect)
├── dashboard/                   Streamlit app (section 4.7)
├── notebooks/                   04_rain_sensitivity.ipynb
├── reports/
│   ├── figures/                 slide figures (PNG + CSV)
│   ├── data_prep/               coverage tables + summary.md (written by data_prep)
│   ├── yolo_eval/               answer key, second count, scores
│   └── slides/                  final presentation PDF
├── docs/                        ARCHITECTURE.md, METHODS.md, data_dictionary.md
├── tests/unit/                  fast tests, one file per module (tests build tiny inputs in
│                                code)
├── models/                      YOLO weights, not in git
└── logs/                        runtime logs, not in git
```

## 3. Conventions

### Folders

| Folder | Stores | Does not store |
|---|---|---|
| `config/` | non-secret settings shared by the team; read only through `bkk_cctv.config.load_config()` | keys, Python code, per-machine values (→ `.env`) |
| `data/raw/` | images exactly as downloaded | anything edited, resized or filtered |
| `data/interim/` | intermediate tables (manifest, quality, prep flags, YOLO parts) | final analysis tables |
| `data/processed/` | analysis-ready tables for dashboard and notebooks | raw images |
| `data/external/` | output of `scrape/` | hand-edited files |
| `data/reference/` | small lookups, **in git** (section 4.10) | anything large |
| `src/bkk_cctv/` | all reusable logic: anything used by more than one script, notebook or the dashboard | notebooks, charts, data, one-off code, Streamlit UI |
| `dashboard/` | UI code: layout, filters, charts, maps | data processing (add new columns in `analysis/`) |
| `notebooks/` | EDA, experiments, the analysis notebook | logic the pipeline or dashboard depends on |
| `reports/` | deliverables from the analysis | intermediate data, scratch plots |
| `tests/` | fast tests with no network, GPU or full dataset; mirrors `src/` (`clean/quality_checks.py` → `tests/unit/test_quality.py`) | the real dataset, slow tests |
| `models/`, `logs/` | weights (`*.pt`); runtime logs from `get_logger` (created automatically) | – (both ignored by git) |

Data moves one way: raw → interim → processed. Everything in `raw/`, `interim/`, `processed/`
and `external/` can be rebuilt by running code; a file that cannot be rebuilt belongs in
`reference/` or must be documented. CI (`.github/workflows/ci.yml`) runs `ruff` and `pytest`
with a light install that skips torch / YOLO (it installs the test needs, including scipy,
statsmodels, streamlit and plotly; list in `.github/requirements-ci.in`, locked with hashes in
`requirements-ci.txt`), so detection code is not exercised by CI.

There is no `scripts/` (every stage already runs as `python -m bkk_cctv.<stage>.<module>`), no
`outputs/` (generated data goes to `data/`, deliverables to `reports/`) and no `deployment/`
(the dashboard runs locally; Streamlit Community Cloud needs no extra files).

**Dependency rule:** stages depend only on `config`, `schemas` and `log`. They never import each
other; they communicate only through files in `data/`. Only `pipeline/` imports several stages.

### Naming

| Item | Convention | Examples |
|---|---|---|
| Folders | lowercase `snake_case`, plural only for collections | `data/external/`, `tests/unit/` |
| Python modules | `snake_case`, verb or noun for the job | `build_manifest.py`, `vehicle_detection.py` |
| Stage entry functions | `run_<stage>()` / `build_<table>()` | `run_quality_checks()`, `build_features()` |
| Scraper modules | `<source>.py`; `weather` and `holidays` expose `fetch()` and `save()`, `bma_rain` and `osm_roads` expose `fetch()` and `main()` | `weather.py` |
| Classes / constants | `PascalCase` / `UPPER_SNAKE` | `MANIFEST`, `IMAGE_EXTS` |
| Env variables | `UPPER_SNAKE` | `RAW_IMAGES_DIR`, `HOST_NAME` |
| Tests | `test_<module>.py`, `test_<behaviour>()` | `test_quality.py` |
| Notebooks | `NN_<topic>.ipynb` (initials optional) | `04_rain_sensitivity.ipynb` |
| Data tables | `<table>.parquet`, named after the schema | `traffic_features.parquet` |
| External data | `<source>.parquet`, same name as the scraper | `weather.parquet` |
| Reference data | `<entity>.csv` | `cctv_info.csv` |
| Figures | `<NN>_<topic>.png` (section 4.9) | `10_rain_vs_baseline.png` |
| Docs | `UPPERCASE.md` for top-level guides, `snake_case.md` for others | `METHODS.md`, `data_dictionary.md` |
| Logs | `<logger_name>.log` | `pipeline.log` |
| Git branches | `<type>/<short-topic>` | `feat/weather-scraper` |

`.env` variables read by the code: `RAW_IMAGES_DIR` (overrides `paths.raw_images`, e.g. an
external drive) and `HOST_NAME` (machine name in detection parts). No source needs an API key.

### Rules

- **Raw data is read-only.** Never overwrite files in `data/raw/`; cleaning produces flags, not
  deleted images.
- **No hard-coded paths or thresholds.** Use `load_config()`; a literal `"data/..."` string in a
  module is a bug.
- **No secrets in git.** Never commit `.env`, `data/` (except `data/reference/`), `models/`,
  `.venv/` (all in `.gitignore`); add each new variable to `.env.example` with an empty value.
- **One stage, one output file.** If a stage starts writing two unrelated tables, split it.
- **Stages talk only through files.** Do not import `clean` from `detect`; read `quality.parquet`.
- **Notebooks are disposable; `src/` is not.** Never import from a notebook.
- **The dashboard writes nothing.** It reads the tables that `analysis/` wrote and fits the pooled
  rain model once per session (8 fits, cached with `@st.cache_data`).
- **Stages are idempotent.** Re-running a stage overwrites its output.
- **Dependencies grouped.** Add libraries to the matching section of `requirements.txt` with a
  comment; `pyproject.toml` does not duplicate them.
- **Logger for progress, warnings and errors** in `src/`, so runs leave a trace in `logs/`;
  `print` only for a CLI's own result (detection progress and merge summary, the `count_eval`
  table, the `osm_roads` summary).
- **Schema change:** update `src/bkk_cctv/schemas.py` and `docs/data_dictionary.md` in the same
  commit.

### Workflow

1. Pick a stage and create a branch: `git switch -c feat/<topic>`.
2. Explore in a notebook with real input files from `data/`.
3. Move working code into `src/bkk_cctv/<stage>/`: one entry function and a `__main__` block.
4. If the output table changes, update `schemas.py` and `docs/data_dictionary.md` together.
5. Add a unit test with a tiny input where practical.
6. Before pushing: `ruff check src tests dashboard && pytest`.
7. Open a PR; CI must pass and one teammate reviews before merging to `main`.

**Sharing data.** Processed tables are not in git. Detection runs once (split by camera across
machines if needed, section 4.3); one person merges the parts, then uploads
`data/processed/*.parquet`, `data/interim/quality.parquet` and `data/external/*.parquet` to a
shared Drive folder. Others download them into the same paths. All tables store paths relative to
the project root, so files move freely between Colab, Docker and a local install.

**Suggested ownership (6 members).**

| Area | Folders |
|---|---|
| Ingest + cleaning | `ingest/`, `clean/`, `config/` |
| Vehicle detection | `detect/`, `models/` |
| Scraping (2 people) | `scrape/`, `data/external/`, `data/reference/` |
| Analysis + insights | `analysis/`, `notebooks/`, `reports/figures/` |
| Dashboard + pipeline | `dashboard/`, `pipeline/`, `.github/` |

## 4. Stages

Module → output at a glance:

| Module | Job | Input → output |
|---|---|---|
| `ingest/` | download images; build the manifest from file names | Drive → `raw/` → `interim/manifest.parquet` |
| `clean/` | flag unreadable, dark, blurry and frozen frames | manifest → `interim/quality.parquet` |
| `detect/` | YOLO vehicle counts and occupancy on usable images | quality → `processed/detections.parquet` |
| `scrape/` | one module per external source | web → `external/*.parquet`, `reference/camera_roads.csv` |
| `analysis/` | prep flags, features, rain sensitivity, congestion | detections + external → `processed/traffic_features(_gauge).parquet` → `processed/camera_sensitivity.parquet` |
| `pipeline/` | Prefect flow calling the stages in order | – |

### 4.1 Ingest

- `python -m bkk_cctv.ingest.download_images [--force] [--keep-zip]`: downloads `cctv_images.zip`
  (~1.6 GB) and `cctv_info.csv` from the Drive folder in `config.yaml → drive:` with gdown,
  extracts into `paths.raw_images`, and writes `.extract_complete` only after a full extraction
  (a re-run then skips). It deletes only a zip it downloaded in that run, so a zip you put there
  by hand is kept (`--keep-zip` keeps a downloaded one too).
- `python -m bkk_cctv.ingest.build_manifest`: reads the time from the trailing
  `_<YYYYMMDD>_<HHMMSS>` of the file name as Asia/Bangkok; unparseable files are dropped with a
  warning (`tests/unit/test_manifest.py`). A new naming scheme would break `captured_at`.

### 4.2 Clean

`python -m bkk_cctv.clean.quality_checks` → `quality.parquet` (61,319 rows). Thresholds in
`config.yaml → clean:`: `min_brightness: 20`, `min_blur_var: 50`, `dup_max_pixel_diff: 1.0`,
`workers` (null = all CPUs; runs in a process pool, heavy imports inside functions so CI can import
the module). Real run: 39 s; usable 60,168 · blurry 546 · frozen 624 · dark 0.

- **Frozen frames.** Fixed cameras give pHash distance 0–2 between real frames 10 minutes apart,
  so a pHash rule would drop ~10% of good frames (mostly frames with few vehicles, which would
  bias the mean upwards). The check compares the mean grey-level difference of a 16 × 16
  thumbnail with the previous frame instead: 624 frames (1%) flagged, clustered in a few cameras
  such as 150, 938 and 939. `phash` is kept for reference only.
- Two JPEGs are truncated ("Premature end of JPEG file"); they still decode (the lower part may be
  grey) and do not stop the pipeline.
- No image is dark (the data covers 06:00–21:01 only), so `min_brightness` is untested.

### 4.3 Detect

Receives `quality.parquet` (61,319 rows), uses rows with `is_usable` (open images with
`bkk_cctv.config.resolve(path)`), writes `detections.parquet`: one row per usable image (60,168),
`path` byte-identical to `quality.parquet` (the dashboard joins images and counts on it).
Settings, model choice and accuracy: [METHODS.md §10](METHODS.md#10-vehicle-detection-settings-and-accuracy).

Speed: 0.10 s/image in a short benchmark on a Mac M4 in Docker (CPU); the full run of all 60,168
images (2026-12-04) averaged **0.114 s/image ≈ 1.9 h** on one machine (a fanless laptop slows
down when hot).

**Parts and resume.** The work is split by camera. Each finished camera is saved at once as
`data/interim/detections_parts/<camera_id>.parquet` + `<camera_id>.json` (model, conf, iou,
imgsz, classes, rider_proxy, git commit, machine, time, n_images). Running the same command again
skips finished cameras; a camera is redone only if its settings or image count changed.

| Command (prefix `HOST_NAME=$(hostname) docker compose run --rm detect`, or run it in your Python env) | Does |
|---|---|
| `python -m bkk_cctv.detect.vehicle_detection --limit 300` | speed test on 300 sample images, writes nothing |
| `python -m bkk_cctv.detect.vehicle_detection` | all cameras on this machine, then merge |
| `python -m bkk_cctv.detect.vehicle_detection --shard 2/3` | this machine's share (every 3rd camera from the 2nd), no merge |
| `python -m bkk_cctv.detect.vehicle_detection --merge` | check all parts, write `data/processed/detections.parquet` + `detections.json` (settings, commits, machines, counts) |
| `python -m bkk_cctv.detect.count_eval` | score the production counts against `reports/yolo_eval/answer_key.csv` → `scores.csv` |

**Splitting the run across machines.**
1. Everyone checks out the **same commit** and does not edit `config.yaml → detect:`. The merge
   refuses parts made with a different model / conf / iou / imgsz / classes / rider_proxy and
   warns if the commits differ.
2. Each machine: Docker (`docker compose build`) or Python 3.12 + `pip install -r requirements.txt`.
   Use the `detect` service: it has the 2 GB shared memory torch needs, and `HOST_NAME=$(hostname)`
   puts your machine's name in the parts' `.json` (the container's own hostname is random). The
   weights `models/yolo26s.pt` are not in git; ultralytics downloads them into `models/` on the
   first run. **Windows:** clone inside WSL2 and run Docker from there (a bind mount from `C:\`
   reads 60k images very slowly); a venv is activated with `.venv\Scripts\activate`.
3. Same input: download the images with `download_images` into `data/raw/images/` (do **not** set
   `RAW_IMAGES_DIR`: images outside the project folder are not mounted into Docker, and
   `quality.parquet` stores paths relative to the project root) and put the **team's**
   `quality.parquet` from Drive in `data/interim/` (do not rebuild your own, or `--merge` refuses).
4. With 3 machines, person 1 runs `--shard 1/3`, person 2 `--shard 2/3`, person 3 `--shard 3/3`
   (each ≈ 33 cameras, ≈ 40 min). Interrupted? Run the same command again.
5. Everyone uploads their `detections_parts/` files into one team Drive folder (file names are
   camera ids, so nobody overwrites anyone).
6. One person downloads all parts into `data/interim/detections_parts/`, runs `--merge`, then the
   done check below, then uploads `detections.parquet` + `detections.json`.

Do not run the full Prefect pipeline after the merge: it rebuilds `quality.parquet` first, so the
usable set the parts were made from can change before it re-merges.

**GPU.** The Docker image has a CPU-only torch. With an NVIDIA GPU run outside Docker (Python env
with CUDA torch; optional `detect.device` in `config.yaml`, e.g. `0` or `mps`, not a merge
setting), or on Colab as one more `--shard` machine:
1. Runtime → GPU; mount Drive: `from google.colab import drive; drive.mount('/content/drive')`.
2. Clone, install, download:
   ```bash
   git clone https://github.com/Chawanwat/DSDE_Finalproject.git && cd DSDE_Finalproject
   pip install ultralytics pandas pyarrow pyyaml python-dotenv gdown && pip install -e . --no-deps
   python -m bkk_cctv.ingest.download_images
   ```
3. Use the team's `quality.parquet` and keep the parts folder on Drive (Colab's disk is wiped on
   disconnect):
   ```bash
   mkdir -p data/interim /content/drive/MyDrive/<team>/detections_parts
   cp /content/drive/MyDrive/<team>/quality.parquet data/interim/
   ln -s /content/drive/MyDrive/<team>/detections_parts data/interim/detections_parts
   ```
4. Speed test with `--limit 100`, then `--shard i/n`. After a disconnect redo steps 1–3 and run the
   same command; it resumes from the unfinished camera.
5. Hand over the **parts** on Drive (not a `detections.parquet`); the merger follows step 6 above.

Done check:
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

### 4.4 Scrape (required task: additional data)

The course needs 3 simple sources (requests / APIs) or 1 interactive source. All inputs: camera
`latitude` / `longitude` from `cctv_info.csv` (`camera_id` cast to str). Never read or copy its
`ip_address` column.

| Module | Source | Output |
|---|---|---|
| `weather.py` | Open-Meteo archive `archive-api.open-meteo.com/v1/archive` (no key; many lat/lon in one call) | `data/external/weather.parquet`, 16,800 rows (100 cameras × 168 h) |
| `holidays.py` | Google Calendar "Holidays in Thailand" iCal (Nager.Date has no Thai data: HTTP 204) | `data/external/holidays.parquet`, 0 rows |
| `bma_rain.py` | BMA Drainage and Sewerage Department rain gauges, `https://weather.bangkok.go.th/rain/RainHistory` | `rain_stations.parquet`, `rain_gauges.parquet`, `weather_gauge.parquet` in `data/external/` |
| `osm_roads.py` | OpenStreetMap, Overpass `overpass-api.de/api/interpreter` (no key) | `data/reference/camera_roads.csv` + raw `data/external/osm_roads.json` |

**Weather.** Ask Open-Meteo for `timezone=Asia/Bangkok` (or convert from UTC), then
`tz_localize("Asia/Bangkok")`; `time` is the hour start because `build_features` joins on
`captured_at.dt.floor("h") == time`. The shift is per column: `precipitation` is a sum stamped at
the **end** of the hour (value at 16:00 = rain 15:00–16:00), so only this column is shifted back
1 h per camera (`df.groupby("camera_id")["precipitation"].shift(-1)`, rows sorted by camera,
time); rain at 31 Aug 23:00 is stamped 1 Sep 00:00, so the request ends `end_date=2026-09-01` and
rows after 31 Aug 23:00 are dropped after shifting. `temperature_2m` and `cloud_cover` are
instantaneous: no shift.

**Holidays.** The feed has 256 Thai public holidays 2021–2031; only those from 2026-08-25 to
2026-08-31 are kept. None fall in that week, so the file is empty (0 rows) but always has both
columns (`date` naive `datetime64[ns]`). Observances (e.g. "Mother's Day" events marked
"Observance") are not holidays. With no holiday, the analysis uses `is_weekend` only.

**BMA rain gauges.** The source is a search form (no API, no key). The answer page is HTML with
the data embedded as JavaScript literals: `var datawater = [...]` (gauge list with `rain_id`,
`rain_code`, `rain_name_en`, `district_name_en`, `latitude`, `longitude`; on every page) and
`const rainhistoryList = [...]` (the readings: `rain_id`, `site_timestamp`, `rf5min`), read with
`json.JSONDecoder().raw_decode`, not a regex cut.

- One POST per gauge per window of up to 3 days (the site answers at most 1,000 rows): 3 windows
  per gauge for 25–31 Aug. The request asks from 00:00 of the first day to 00:00 after the last,
  but the site treats the end as exclusive: an answer holds 00:00 … 23:55 (864 rows per 3-day
  window, 288 for 31 Aug). The 00:00 stamp that closes a window's last hour comes from the next
  window, so only the week's last hour (31 Aug 23:00) has 11 readings (still ≥ 9); if a next
  window were missing, that window's 23:55–24:00 reading would be lost too.
- Only the 2 nearest gauges of each camera are fetched: 46 gauges, 138 requests, 2,016 readings
  each. The site needs ~30 s per answer; one request at a time, 1 s pause, 3 retries on 429 / 5xx.
- Raw answers (only `rain_id`, `site_timestamp`, `rf5min`) are cached atomically as
  `data/external/bma_rain_raw/<station_id>_<first day>.json.gz` (+ `stations.json.gz`), so a
  re-run asks only for what is missing and `--no-fetch` rebuilds offline.
- Hourly rules (hour sums, silent-gauge rule, gauge per camera, odd gauges):
  [METHODS.md §1](METHODS.md#1-rain-sources).

```bash
docker compose run --rm --no-deps detect python -m bkk_cctv.scrape.bma_rain              # fetch + build
docker compose run --rm --no-deps detect python -m bkk_cctv.scrape.bma_rain --no-fetch   # rebuild from cache
docker compose run --rm --no-deps detect python -m bkk_cctv.scrape.bma_rain --stations 1,2,5 --fetch-only
```
`--stations` with `--fetch-only` lets several processes share the station list; they write to the
same cache. Then build with `--no-fetch`.

**OSM roads.** Main roads (trunk / primary / secondary / tertiary) around each camera → the road
piece each camera watches, for the coloured road lines on the dashboard's Traffic vs normal map;
100 of 100 cameras. `python -m bkk_cctv.scrape.osm_roads --offline` rebuilds the csv from the saved
`osm_roads.json`. The csv is committed because rebuilding it needs the Overpass download.

Tests (no network): `test_weather.py`, `test_holidays.py`, `test_bma_rain.py` (hand-made page),
`test_osm_roads.py`.

Done check (weather + holidays):
```python
import pandas as pd
from bkk_cctv.schemas import HOLIDAYS, WEATHER, check_columns

w = pd.read_parquet("data/external/weather.parquet")
check_columns(w, WEATHER, "weather")
assert w["camera_id"].map(type).eq(str).all() and w["camera_id"].nunique() == 100
assert str(w["time"].dt.tz) == "Asia/Bangkok" and (w["time"] == w["time"].dt.floor("h")).all()
assert not w.duplicated(["camera_id", "time"]).any() and (w["rain_mm"] >= 0).all()
# coverage: 100 cameras x 168 hours, 2026-08-25 00:00 ... 2026-08-31 23:00 (a missing hour becomes "dry")
assert len(w) == 16_800
assert w["time"].min() == pd.Timestamp("2026-08-25 00:00", tz="Asia/Bangkok")
assert w["time"].max() == pd.Timestamp("2026-08-31 23:00", tz="Asia/Bangkok")
assert w.groupby("camera_id")["time"].nunique().eq(168).all()

h = pd.read_parquet("data/external/holidays.parquet")
check_columns(h, HOLIDAYS, "holidays")   # passes on an empty table too
assert h["date"].dt.tz is None                          # naive calendar date
assert (h["date"] == h["date"].dt.normalize()).all()    # midnight
assert h["date"].between("2026-08-25", "2026-08-31").all() and h["date"].is_unique
```

### 4.5 Data prep and features

**`python -m bkk_cctv.analysis.data_prep`** (~10 s; run after every detection run) reads
`quality.parquet` + `detections.parquet` and writes `data/interim/prep_flags.parquet` (one row
per usable image, 60,168, same `path` values as detections: `path, camera_id, captured_at, slot`
(10-min floor) + the flags below), `reports/data_prep/coverage_by_camera.csv`,
`camera_hour_coverage.csv`, `short_camera_days.csv`, `summary.md` (coverage, gaps, frozen
camera-days, funnel, caveats) and figures `03_data_funnel`, `04_coverage_heatmap`,
`05_hourly_profile` (+ `.csv`).

| Flag | Rule | Effect |
|---|---|---|
| `is_night` | hour ≥ 19 or < 6 (team decision; detection is unreliable at night) | excluded |
| `hour_complete` | ≥ 4 usable images in the camera-hour (6 expected) | excluded if False |
| `in_analysis` | `not is_night and hour_complete` (51,398 images) | **filter on this** |
| `is_dusk` | 18:30–18:59, light falls and counts drop | flag only (sensitivity check) |
| `camera_low_quality` | camera < 90% usable images (5 cameras, frozen feeds) | flag only |
| `count_outlier` | per-camera robust z of `total` > 8 (6 images, real rush-hour scenes) | flag only |

**`python -m bkk_cctv.analysis.build_features [--rain grid|gauge]`** joins detections + camera
coordinates + hourly rain + holidays + prep flags (by `path`, `add_prep_flags`) and keeps all
60,168 rows; the analysis and the dashboard filter on `in_analysis`.

| `--rain` | Weather table read (`data/external/`) | Output (`data/processed/`) | Rain from |
|---|---|---|---|
| `grid` (default) | `weather.parquet` | `traffic_features.parquet` | Open-Meteo ~10 km grid |
| `gauge` | `weather_gauge.parquet` | `traffic_features_gauge.parquet` | nearest usable BMA gauge (run `bma_rain` first) |

- Same code, rules, columns and rows for both (`build_features(rain=...)`, mapping
  `RAIN_SOURCES`), so the two tables can be compared row by row on `path`.
- It raises instead of writing a misleading table when the weather join fails (more than 1% of
  images, or a whole camera, without a weather row) or when `prep_flags.parquet` is stale (its
  paths differ from detections: re-run `data_prep`).
- Warnings, not errors: a gauge hour that was not measured counts as 0 mm (one warning listing the
  cameras); a missing `holidays.parquet` sets `is_holiday` False everywhere; a missing
  `prep_flags.parquet` leaves the flags out.
- Reference implementation of the rain-phase rule: `dashboard/core/mock.py::rain_phase`
  (city-wide there, per camera here).
- Tests: `tests/unit/test_features.py` (hand-made `DETECTIONS` + `WEATHER` frames, no network).

Done check:
```python
import pandas as pd
from bkk_cctv.schemas import DASHBOARD_FEATURES, check_columns

f = pd.read_parquet("data/processed/traffic_features.parquet")
check_columns(f, DASHBOARD_FEATURES, "traffic_features")
d = pd.read_parquet("data/processed/detections.parquet")
assert len(f) == len(d) and set(f["path"]) == set(d["path"])
assert f["path"].is_unique and f["camera_id"].map(type).eq(str).all()
assert str(f["captured_at"].dt.tz) == "Asia/Bangkok"
assert set(f["rain_phase"]) <= {"before", "during", "after", "dry"}
assert (f["is_raining"] == f["rain_phase"].eq("during")).all()
assert (f["is_raining"] == (f["rain_mm"] >= 0.5)).all()

gauge = pd.read_parquet("data/processed/traffic_features_gauge.parquet")  # main rain source
check_columns(gauge, DASHBOARD_FEATURES, "traffic_features_gauge")
assert len(gauge) == len(f) and set(gauge["path"]) == set(f["path"])
assert set(gauge["rain_phase"]) <= {"before", "during", "after", "dry"}
assert (gauge["is_raining"] == (gauge["rain_mm"] >= 0.5)).all()
```
Then `docker compose restart dashboard`: the Overview "Data sources" table must say `real`.

**Rain sensitivity and congestion** (`rain_sensitivity.py`, `congestion.py`): methods in
[METHODS.md](METHODS.md); `add_congestion(df)` needs `camera_id` and `occupancy` and returns a
copy with `congestion` and `congestion_level`:
```python
from bkk_cctv.analysis.congestion import add_congestion
feat = add_congestion(pd.read_parquet("data/processed/traffic_features_gauge.parquet"))
```

### 4.6 Pipeline flow

`python -m bkk_cctv.pipeline.flow` (or `docker compose --profile pipeline up pipeline`, which first
runs the `dataset` service) runs: ingest → clean → detect → data_prep → external data →
`build_features` (grid). External sources are downloaded only when their file is missing:
`weather.parquet` (network), `holidays.parquet` (network), `camera_roads.csv` (rebuilt offline
from `osm_roads.json` if missing). It builds **only the grid table**; the gauge steps run after it
(order in [README.md](../README.md#run-the-pipeline)). Detection resumes per camera; image-level
increments are not supported.

### 4.7 Dashboard

Streamlit app, 3 pages, at http://localhost:8501. Code edits: `docker compose restart dashboard`
(modules in `core/` are cached by the running server). Theme and error settings:
`.streamlit/config.toml` (one accent colour `#2563eb`).

**What it reads.**

| `data[...]` | Real file | Produced by | Contract |
|---|---|---|---|
| `features` | `data/processed/traffic_features_gauge.parquet`, else `traffic_features.parquet`, else mock | `build_features` (`--rain gauge` for the first) | `DASHBOARD_FEATURES`, 1 row per usable image |
| `sensitivity` | `data/processed/camera_sensitivity.parquet` | notebook 04 (`rain_sensitivity.camera_sensitivity`) | `CAMERA_SENSITIVITY`, 1 row per camera |
| roads (`load_roads()`) | `data/reference/camera_roads.csv` | `osm_roads.py` | uses camera_id, part, seq, latitude, longitude, core; no schemas constant, no column check: loaded if the file exists |
| `cameras` | `data/reference/cctv_info.csv` | given | always real; `ip_address` dropped on load, never shown |
| `images` | `data/interim/quality.parquet` (+ counts / rain from `features`) | `quality_checks` | `QUALITY` |
| gauge distance | `data/external/weather_gauge.parquet` | `bma_rain.py` | only `station_km` / `station_id`, for the "median km from the camera" line |

- **Mock → real switch.** Each table is loaded from its real file only if the file exists **and**
  has every column of its contract (`core/data.py::_real`, names only: no dtype, tz or `path`
  check); otherwise that table stays mock. Known code issue (not fixed): a features file with
  naive `captured_at` is loaded as real and then crashes every page (`build_images` joins naive
  and tz-aware hours → `ValueError`); an int `camera_id` is silently cast to str. So producers run
  their done check (sections 4.3, 4.5, 4.8) before anyone restarts the dashboard.
- **Rain source.** `load_all()` records the features choice in `data["rain"]["source"]` (also
  `data["source"]["rain"]`): `gauge` | `grid` | `mock`. The (i) buttons of the Overview answer
  chart and the Rain impact title show it as a "Rain: …" line (gauge: median camera → gauge
  distance and number of gauges, left out if `weather_gauge.parquet` is missing); the "Data
  sources" table lists it as the `rain` row. In grid mode the same texts say it is the fallback
  ("gauge file not found; this is the older grid estimate"), and the note about the 10 km grid
  ("only about 1 in 4 … wet road") is shown only then. To compare, move the gauge file aside and
  restart the dashboard.
- **Sensitivity file.** If `camera_sensitivity.parquet` is missing, fails its contract check, or
  was built from a different rain source (its `n_rain` differs from the rainy camera-hours of the
  features in use: distinct camera × clock hours with `rain_phase == "during"` in the
  `in_analysis` rows), the dashboard ignores it and computes sensitivity live with
  `rain_sensitivity.camera_sensitivity` (features must have `in_analysis`), marked
  "Provisional"; the Data sources table says why. Per-camera significance uses `q_value < 0.05`.
- **Rain model.** `core/data.py::load_rain_models()` runs `rain_effect_fe` 8 times, once per
  server (cached; one spinner "Fitting the rain model…"): total vehicles per image clustered by
  **date** (the headline), the same clustered by rain cell × date (mentioned once on Rain impact
  as optimistic), `time_fe="date_hour"` (the Overview's second sentence), and "during" with the
  outcome swapped to car / motorcycle class / bus / truck / occupancy × 100 (all by date). Fits run
  3 at a time with BLAS limited to 1 thread (`threadpoolctl`, plus `OPENBLAS_NUM_THREADS=1` on the
  dashboard service; a multi-threaded BLAS made one fit 4× slower). Measured on the real week
  (Docker, bare-mode script): ~20 s on a cold start, peak ~2.2 GB RSS (a full AppTest run of every
  page: first page ~21–25 s, peak ~2.4 GB; 7 fits in parallel peaked at 4–6 GB, hence 3 workers).
  A failed fit returns None and the page says the model could not be fitted. The model uses all
  cameras and the whole week (sidebar filters do not apply); same numbers as notebook 04 /
  figure 10.
- **Answer sentences.** Every sentence that states a direction or significance is built in
  `core/answer.py` from the model tables (p < 0.05 with a usable CI = "clear"); nothing is
  hard-coded. Overview answer box: verdict, three numbers (`answer.tiles`: all vehicles,
  motorcycle class, cars), the headline sentence and the "fewer vehicles counted does not mean
  traffic is better" paragraph (`answer.worse_sentence`, only for a clear drop); the class line,
  the date × hour comparison and the class chart are folded under "By vehicle class and same-hour
  comparison"; caveat, limits and rain source are behind the chart's (i) button. The method
  sentence ("each camera is compared with itself…"), the cell × date interval and the before-rain
  check ("Check passed" when its CI includes 0, a warning otherwise) are behind the (i) button on
  Rain impact → Rain phases; the per-phase result lines stay visible there.

**Pages.**

| Page | URL | What it shows |
|---|---|---|
| Overview | `/` | answer box, 4 KPIs, week timeline rain vs traffic (**click a point → that hour's images**), "Normal rhythm of the city" in three tabs (day × hour heatmap, weekday vs weekend, vehicle mix), largest per-camera changes (exploratory), data sources (folded, bottom) |
| Rain impact | `/rain_impact` | sections (switch at the top, kept in `?section=`): *Rain phases* (model estimate per phase vs dry, raw hourly profile raining vs not, one camera one day; **click → that camera's images for the hour**), *Traffic vs normal* (hour-by-hour map of coloured OSM road pieces, time slider with full clock times, zoom; **click a camera → its images**), *Rain sensitivity* (hexagon district map or camera map, zone table, highest / lowest tables; **click → images**) |
| Image explorer | `/explorer` | one **Search** button opens the panel: capture date / range, start–end time (default = the data's 06:00–21:01), image quality, with *Apply* and *Clear search* (resets those three only); grey badges show the active search; results grouped by camera, 24 per page; lists every image, not only `in_analysis` |

Clicking any thumbnail opens the **image viewer** dialog: full frame, camera, capture time
(Asia/Bangkok), vehicle counts, rain, rain phase, quality flags, previous / next; close with X or
Esc. With mock features it shows a "Mock counts / rain" badge.

**Filters.** Sidebar, shared by every page: **Cameras**, **Day type** (Weekday / Weekend /
Holiday; no holiday in the real week, so Holiday matches nothing) and **Rain phase** (Before /
During / After rain / Dry) as pills with *All* / *None*. The explorer adds **Image quality**
(Usable / Frozen-duplicate / Blurry / Too dark / Unreadable). All are derived from the data;
nothing is user-editable. Selections are mirrored into the URL (e.g.
`/explorer?day=weekend&phase=during&cam=11`), so a refresh or a shared link keeps them.

**Layout rules.**
- Content centred, at most 1180 px wide (`core.ui.page_style()`, called once in `app.py`; spacing
  and the (i) button look are set there, colours and fonts in `.streamlit/config.toml`).
- No grey explanation text on the page: explanations go behind an (i) button next to their title:
  `page_header(title, *texts)`, `section(title, *texts)`, `label(title, *texts)` (small bold label
  above a chart or table); bare `info(*texts)` only when there is no title. One text = one
  paragraph of the popover.
- Stays visible: results (answer sentences, "During rain: −9.8% …", "6 of 100 cameras …"), state
  ("Filters: …", explorer badges), the Mock / Provisional banners, empty-state messages.
- Charts: no title inside the figure (use `label`), no toolbar (`CHART_CONFIG`); secondary detail
  in `st.expander` or `st.tabs` (plain charts only).
- Camera names: always the short place name (`cameras["location_short"]`, e.g. "Rama 4 Rd", from
  `core/names.py`) in pickers, tables, map hovers and the viewer.

**Code layout.**
```
dashboard/
├── app.py            st.navigation (3 pages) + sidebar filters
├── core/
│   ├── data.py       load_all(): real file if valid, mock otherwise; image index; rain models
│   ├── answer.py     answer sentences computed from the model tables (no Streamlit)
│   ├── names.py      short camera names (location_short)
│   ├── mock.py       mock data generator
│   ├── ui.py         page style, plotly template, chart(), (i) headings, map fit, banner,
│   │                 filters + URL sync, vs_baseline()
│   ├── maps.py       colour levels, camera dots, coloured road lines, hourly map with slider
│   ├── districts.py  50 Bangkok districts: nearest-centre assignment, hex tile map, zone t-test
│   └── images.py     safe image paths, cached thumbnails, paged grid, viewer dialog
└── views/            one file per page: overview.py, rain_impact.py, explorer.py
                      (not "pages/": that name makes Streamlit auto-list the files and skip
                      app.py on deep links)
```

Every page starts the same way:
```python
from core.data import load_all
from core.ui import apply_filters, mock_banner, page_header

data = load_all()          # dict: features, sensitivity, cameras, images, source, rain, detail
page_header("Title", "explanation, shown behind the (i) button")
mock_banner(data, ["features"])        # small "Mock data" badge if that table is mock
df = apply_filters(data["features"])   # sidebar camera / day type / rain phase
```
Charts: `label("Short title", "how to read it")` above, then `core.ui.chart(fig)` (shared
template, Streamlit theme off, no toolbar). Clickable chart: `event = chart(fig, key="...",
selectable=True)` then `selected_points(event)`; show images with
`core.images.image_results(rows, data["images"], names, key="...")`. Maps:
`core.ui.map_layout(fig, lat, lon, height)` fits the view to the points and
`chart(fig, is_map=True)` disables scroll-zoom (`zoomable=True` turns on wheel + zoom buttons;
`map.bounds` keeps the view on Bangkok). The fit runs in the browser
(`map.fitbounds="locations"`), so never draw a map inside `st.tabs` (hidden tab = wrong width).
**Add a page:** create `views/<name>.py` with that header and add
`st.Page("views/<name>.py", title=..., icon=":material/<icon>:")` in `app.py` (Material Symbols
names from https://fonts.google.com/icons, no emoji).

**Mock data.** Real: camera ids, capture times, usable flags (`quality.parquet`), names and
coordinates (`cctv_info.csv`). Random (fixed seed): vehicle counts, occupancy, hourly rain, with a
built-in rain effect. Every mock page shows an orange "Mock data" badge; **never put numbers from
mock pages in slides.** On mock data the answer box shows the model fitted to the random counts;
if the model cannot be fitted it says "The rain model could not be fitted on this data."

**Baseline on the maps (`ui.vs_baseline()`).** Rain hours are compared with dry hours of the same
camera, hour and day type, because rain falls mostly in the afternoon (the Rain impact header gives
the hours, computed from the data) and a plain raining-vs-not average mixes rain with time of day.
If a camera has no dry image at that hour for that day type (with gauge rain it rained on both
weekend afternoons), the baseline is its dry level at that hour on the other day type, scaled by
the camera's own weekend / weekday ratio; without this the Traffic vs normal map showed every road
as "no data" on a storm afternoon. Those hours are a rougher reference than the model.

**Done check.** After `docker compose restart dashboard`: Overview → "Data sources" shows `real`
for features and sensitivity, no page shows the orange "Mock data" badge, and a click on a map /
timeline point opens images whose counts match the viewer.

### 4.8 Notebooks

`notebooks/04_rain_sensitivity.ipynb` is the analysis (methods and results:
[METHODS.md](METHODS.md)). New notebooks: `NN_<topic>.ipynb`; move reusable code into
`src/`. Notebook 04 is committed with its outputs: METHODS.md quotes them.

| | File | Notes |
|---|---|---|
| Reads | `data/processed/traffic_features_gauge.parquet` | main; the notebook stops with build instructions if it is missing |
| | `data/processed/traffic_features.parquet` | grid rain, comparison only |
| | `data/external/weather_gauge.parquet` | camera → gauge distance (`station_km`) |
| | `data/reference/cctv_info.csv` | names / coordinates (`camera_id` → str; never show `ip_address`) |
| Writes | `data/processed/camera_sensitivity.parquet` | `CAMERA_SENSITIVITY`, 1 row per camera (gitignored) |
| | `reports/figures/10`–`16` (PNG + CSV) | section 4.9 |

Run it headless, top to bottom from a clean kernel (~3 min on a laptop CPU), then restart the
dashboard; command in [README.md](../README.md#run-the-pipeline). Sections: load inputs; two rain
sources (grid vs gauge cross-tab); main table (both clusterings, the date × hour spec, grid); the
same model per vehicle class; rain events and robustness; hourly profile; per camera; congestion
shares; "Numbers used in the conclusion" (prints the model numbers and says which cells print the
counts); conclusion. The visual-check counts in the conclusion (96 frames judged wet / dry, 60
frames counted by eye) come from a manual check outside the notebook.

`USE_MOCK = True` is only for development without the feature tables; the notebook then saves no
figures or Parquet. Mock input (same columns as the real files; numbers are random, never in
slides):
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
features = mock.mock_features(quality, cameras).assign(in_analysis=True)  # mock has no flag
sens = camera_sensitivity(features, cameras)             # CAMERA_SENSITIVITY, 100 rows
```
Works from any folder (Jupyter at `localhost:8888`, or `docker compose run --rm --no-deps app python`).

Done check (`camera_sensitivity.parquet`):
```python
import pandas as pd
from bkk_cctv.schemas import CAMERA_SENSITIVITY, check_columns

s = pd.read_parquet("data/processed/camera_sensitivity.parquet")
check_columns(s, CAMERA_SENSITIVITY, "camera_sensitivity")
assert s["camera_id"].is_unique and s["camera_id"].map(type).eq(str).all() and len(s) == 100
assert s["p_value"].dropna().between(0, 1).all() and s["q_value"].dropna().between(0, 1).all()
assert s["location_en"].notna().all() and not s["location_en"].eq("connect BMAcctv").any()
```

### 4.9 Reports and figures

`reports/figures/` holds one figure per file, `<NN>_<topic>.png` (lower case, `_`, number = slide
order group): **PNG, 1920 px wide** (16:9 slides; height as needed), white background, the
dashboard's accent `#2563eb`, English titles and axis labels with units, and next to each chart a
`.csv` of the plotted numbers (so it can be redrawn). Slide wording follows
[METHODS.md §7](METHODS.md#7-wording-standard-agreed-reading-v2).

| File | From | Shows |
|---|---|---|
| `01_architecture.png`, `02_data_overview.png` | presentation (not made yet) | pipeline diagram; camera map and image counts |
| `03_data_funnel.png` | `data_prep` | raw → analysis set |
| `04_coverage_heatmap.png` | `data_prep` | usable images per camera-hour |
| `05_hourly_profile.png` | `data_prep` | vehicles and brightness by time of day (not figure 11) |
| `10_rain_vs_baseline.png` | notebook 04 | headline: pooled FE % change before / during / after vs dry, 95% CI clustered by date (t(6)); footnote computed from the data: "before" placebo (2 hours before rain), the optimistic cell × date interval, the date × hour estimate; CSV also has the cell × date CI |
| `11_hourly_profile.png` | notebook 04 | descriptive, unadjusted mean vehicles per image in a camera-hour by hour (06–18), dry vs during, camera-hours per point; "during" hours with < 30 camera-hours as open markers without a line |
| `12_sensitivity_distribution.png` | notebook 04 | exploratory stacked histogram of per-camera `sensitivity_pct`, legend `q < 0.05 (n=k)` |
| `13_camera_sensitivity_bar.png` + `13_top_cameras.csv` | notebook 04 | 10 highest / lowest per-camera estimates with HC3 95% CI; only q < 0.05 coloured |
| `14_congestion_by_phase.png` | notebook 04 | 100% stacked bars of free / busy / jammed image shares per rain phase (unmatched, descriptive); footnote with the level definition |
| `15_rain_source_comparison.png` | notebook 04 | same model with grid vs gauge rain, before / during / after, date-clustered CIs; footnote with the share of grid-"during" images the gauges confirm; CSV = the notebook's main table |
| `16_effect_by_vehicle_class.png` | notebook 04 | "during" estimate (date-clustered) for total, car, motorcycle class (incl. lone people counted as riders), bus, truck, occupancy (× 100) |
| `20_dashboard_overview.png`, `21_dashboard_traffic_vs_normal.png`, `22_dashboard_rain_sensitivity.png`, `23_dashboard_image_viewer.png`, `24_dashboard_rain_phases.png` | dashboard | screenshots taken 2026-12-06 on real data, gauge rain |

Figures 10–16 use gauge rain (33 gauges, 33 rain cells) except the grid series of 15; every CI is
date-clustered unless stated.

**Dashboard screenshots:** 1920 × 1080 PNG, sidebar open (current set: browser window 1600 × 900
at scale 1.2, so the 1180-px content column fills the frame), taken after
`docker compose restart dashboard`; check that **no "Mock data" badge** is visible. Never show
`ip_address` or anything from `.env`.

Other report files: `reports/data_prep/` (section 4.5), `reports/yolo_eval/` (`answer_key.csv`,
`recount_second_counter.csv`, `scores.csv`; [METHODS.md §10](METHODS.md#10-vehicle-detection-settings-and-accuracy)),
`reports/slides/<team>_slides.pdf` (PDF 16:9; video ≤ 15 min, YouTube unlisted).

Done check: every slide figure is a 1920-px-wide PNG
(`python -c "from PIL import Image; import glob; print({f: Image.open(f).width for f in glob.glob('reports/figures/*.png')})"`);
no screenshot shows the "Mock data" badge; slides PDF exported, video uploaded, links in
`README.md`.

### 4.10 Reference data

Small lookups that rarely change, committed in `data/reference/`:

- `cctv_info.csv`: downloaded with the images by `download_images`; one row per camera
  (100). `camera_id` is an int here: cast it to str before joining. Columns:
  [data_dictionary.md](data_dictionary.md#cameras-cctv_infocsv).
- `camera_roads.csv`: made by `osm_roads` (section 4.4); one row per point along the road a
  camera watches, key (`camera_id`, `part`, `seq`); read `camera_id` as str. Columns:
  [data_dictionary.md](data_dictionary.md#camera_roads-camera_roadscsv).

## 5. Architecture review

**Strengths.** Clear mapping to the grading components (DE, DS, BI, insights, scraping), which
also makes the component diagram for the video easy to draw. Parallel work with few merge
conflicts: each member owns a folder. Every stage can be re-run and tested on its own; schema
checks catch breakage early. Light enough to finish before the deadline, with no infrastructure to
maintain.

| Weakness | Impact | Mitigation |
|---|---|---|
| Processed data is not versioned | teammates may analyse different pipeline versions | share Parquet via one Drive folder; note the commit hash in the folder name; DVC only if this becomes painful |
| YOLO over 61k images is slow on laptops | detection is the bottleneck | ~1.9 h on a Mac M4 CPU; per-camera parts (resume), `--shard` across machines, `--merge` (section 4.3) |
| Full re-run on every pipeline execution | wasted time when only new images arrive | detection resumes per camera; image-level increments are not supported; do not run the full pipeline after the merge |
| File-name parsing relies on `…_<YYYYMMDD>_<HHMMSS>.jpg` | a new naming scheme breaks `captured_at` | unparseable files dropped with a warning; unit test |
| CI skips the heavy stages | detection code is not exercised by CI | acceptable for a course project; test detection by hand on a small sample (`--limit`) |
| Prefect adds a dependency | one more tool | stage functions do not depend on it; the flow could be a plain script |

**Future scalability.**
- New data source: add `scrape/<source>.py` + `data/external/<source>.parquet` + a join in
  `analysis/build_features.py`; no other folder changes.
- New model (e.g. congestion classifier, forecasting): add `analysis/<model_name>.py`; weights in
  `models/`.
- Live / scheduled data: Prefect can schedule `pipeline/flow.py`; make ingest and detection
  incremental first.
- Larger data: Parquet files can be queried out of memory by a query engine (none is installed)
  without changing the folder structure.
- Public dashboard: Streamlit Community Cloud reads `requirements.txt` directly; add
  `deployment/` only for a Docker-based host.
