# Bangkok CCTV Image Analysis

DSDE-CEDT 2110403 final project (2026/1). Turns 61,319 BMA traffic-camera
images from 100 cameras (25–31 Aug 2026, about one frame per camera every 10 minutes) into
structured traffic data, adds scraped rain,
holiday and road data, and presents the results in a dashboard.

**Topic: does rain really make Bangkok traffic worse?** YOLO vehicle counts are compared before /
during / after rain, with rain measured by the nearest BMA rain gauge (the Open-Meteo grid is kept
as a comparison), and per camera to find the most rain-sensitive cameras.

## The answer

- Not visible in vehicle counts: in rain hours cameras count fewer vehicles, not more, and road
  cover does not clearly change. Whether speeds drop cannot be measured from still images.
- In the hours when the nearest rain gauge recorded rain, cameras counted about 10% fewer vehicles
  per image than at the same clock hours on other days (95% CI about −17 to −3; the rain came in
  three storm afternoons, Sat 29, Sun 30 and Mon 31 Aug).
- Comparing cameras with each other in the same hour gives no clear difference (−2%, CI −6 to +1):
  during the storms nearly every camera was wet, so there is almost no dry camera to compare
  with. The drop is a storm-hours-versus-other-days comparison.

Details, by-class results and the wording rules: [docs/METHODS.md](docs/METHODS.md).

## Documents

| Document | What is in it |
|---|---|
| [README.md](README.md) | setup, run order, dashboard, tests, troubleshooting, limitations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design, folder layout, conventions, how each stage, the dashboard, the notebook and the figures work |
| [docs/METHODS.md](docs/METHODS.md) | rain sources, model, results, robustness, wording standard, YOLO accuracy, limitations |
| [docs/data_dictionary.md](docs/data_dictionary.md) | every table and column |
| [Video (YouTube)](https://youtu.be/75lKcLkEmmE) | 15-minute presentation with demo |
| [Slides (Canva)](https://canva.link/lmzrrrwpj7zk7qs) | presentation slides |
| [Project Drive folder](https://drive.google.com/drive/folders/1UGIKXkDi1fDjrPiLFT1Yqvqf-luKhw-4) | slides PDF, source code zip, processed data (zip in 5 parts) |

## Setup with Docker (recommended)

Needs Git and Docker Desktop (running before any command); ~8 GB free disk (image ~4.2 GB +
dataset ~3 GB). Tested on a Mac with Apple
Silicon (arm64); Docker on Windows / Linux works the same. One image holds Python 3.12 and
everything in `requirements.txt` (pandas, YOLO with a CPU-only torch, OpenCV, Prefect,
statsmodels, Streamlit, Jupyter).

```bash
git clone https://github.com/Chawanwat/DSDE_Finalproject.git
cd DSDE_Finalproject
cp .env.example .env                       # optional overrides (RAW_IMAGES_DIR); never commit .env
docker compose build                       # first time ~3 min on a fast connection
docker compose up -d                       # dashboard + Jupyter
docker compose --profile data up dataset   # download + extract the dataset (once)
docker compose run --rm app pytest         # all tests must pass
```

| Service | Address |
|---|---|
| Dashboard (Streamlit) | http://localhost:8501 |
| JupyterLab (no token; published on 127.0.0.1 only) | http://localhost:8888 |

- **Dataset.** The `dataset` service downloads `cctv_images.zip` (~1.6 GB) from the course Google
  Drive, extracts it into `data/raw/images/` and puts `cctv_info.csv` in `data/reference/`. Expect
  **61,319 images, 100 cameras**. It is safe to re-run: it skips when
  `data/raw/images/.extract_complete` exists. The dataset is not baked into the image; containers
  read it through the mount.
- **gdown quota error** ("Too many users have viewed or downloaded this file"): download the zip
  by hand from the [Drive folder](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni),
  put it at `data/raw/cctv_images.zip` and run the same command again; it extracts without
  downloading and does not delete your zip.
- The project folder is mounted at `/app`, so code edits and `data/` are shared with your machine.
  Rebuild only when `requirements.txt` or the `Dockerfile` changes.
- Other commands: `docker compose run --rm app bash` (shell with every dependency),
  `docker compose logs -f dashboard`, `docker compose down` (stop).
- Docker on macOS cannot use the GPU, so YOLO runs on CPU (≈1.9 h for all images on a Mac M4). The
  run can be split across machines or Colab: [ARCHITECTURE.md §4.3](docs/ARCHITECTURE.md#43-detect).

## Setup without Docker

Python 3.11 or 3.12 (not 3.13+: torch / ultralytics do not support it yet); ~5 GB disk.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # also installs src/bkk_cctv in editable mode (-e .)
cp .env.example .env                # optional overrides
python -m bkk_cctv.ingest.download_images
```

Light install without torch / OpenCV, for scraper or test work:
```bash
pip install pandas pyarrow pyyaml python-dotenv requests shapely scipy statsmodels streamlit plotly \
  pytest ruff && pip install -e . --no-deps
```
(The same list as CI, `.github/requirements-ci.in`: everything the test suite imports. CI installs
the locked versions in `.github/requirements-ci.txt`.)

## Use the processed data (skip the pipeline)

The tables in `data/` are not in git, so a fresh clone opens the dashboard on "No data yet". To
see the real results without re-running detection (~1.9 h on CPU), download the five parts
`DSDE_Finalproject_data.zip.part-aa` … `part-ae` (~27 MB in total) from the
[project Drive folder](https://drive.google.com/drive/folders/1UGIKXkDi1fDjrPiLFT1Yqvqf-luKhw-4) into the project root, join them and extract. It fills these
paths:

```
data/interim/quality.parquet
data/processed/        detections.parquet, detections.json, traffic_features.parquet,
                       traffic_features_gauge.parquet, camera_sensitivity.parquet
data/external/         weather.parquet, weather_gauge.parquet, rain_gauges.parquet,
                       rain_stations.parquet, holidays.parquet, osm_roads.json, bma_rain_raw/
```

```bash
# run inside DSDE_Finalproject/ (Windows: copy /b DSDE_Finalproject_data.zip.part-a* DSDE_Finalproject_data.zip)
cat DSDE_Finalproject_data.zip.part-a* > DSDE_Finalproject_data.zip
unzip DSDE_Finalproject_data.zip
```

Then restart the dashboard:

```bash
docker compose restart dashboard   # or: streamlit run dashboard/app.py
```

Every page should show real data with no orange "Mock data" badge. The Image explorer and the
image viewer also need the images themselves:
`docker compose --profile data up dataset` (Setup above).

## Run the pipeline

Each stage runs on its own with `python -m bkk_cctv.<stage>.<module>` (in Docker prefix
`docker compose run --rm app`; for detection use the `detect` service, which has the 2 GB shared
memory torch needs). No API keys are needed: Open-Meteo, the Google holiday calendar,
the BMA rain-gauge site and OpenStreetMap (Overpass) are public. Steps marked "network" need
internet.

```bash
python -m bkk_cctv.ingest.download_images              # once (or the dataset service)
python -m bkk_cctv.ingest.build_manifest
python -m bkk_cctv.clean.quality_checks
python -m bkk_cctv.detect.vehicle_detection            # slow on CPU, resumes per camera; first run: network (weights)
python -m bkk_cctv.analysis.data_prep                  # after every detection run
python -m bkk_cctv.scrape.weather                      # network (Open-Meteo)
python -m bkk_cctv.scrape.holidays                     # network (Google Calendar iCal)
python -m bkk_cctv.analysis.build_features             # grid table
python -m bkk_cctv.scrape.bma_rain                     # network, BMA rain gauges (see below)
python -m bkk_cctv.analysis.build_features --rain gauge
docker compose run --rm --no-deps -e OPENBLAS_NUM_THREADS=1 detect \
  jupyter nbconvert --to notebook --execute --inplace notebooks/04_rain_sensitivity.ipynb
docker compose restart dashboard
```

Order matters:
1. **Holidays before any `build_features`.** Without `data/external/holidays.parquet`,
   `build_features` only logs a warning and sets `is_holiday` False for every image (the file has
   0 holidays in 25–31 Aug 2026, so the result is the same).
2. **Gauge rain after the grid table.** The rain analysis (notebook 04) and the dashboard use the
   gauge table. `bma_rain` needs `data/external/weather.parquet` first (temperature / cloud
   cover). Instead of fetching you can reuse an existing copy of `data/external/bma_rain_raw/` and run
   `python -m bkk_cctv.scrape.bma_rain --no-fetch`.
3. `--rain gauge` writes only `traffic_features_gauge.parquet`; it never overwrites
   `traffic_features.parquet` (the grid table). Only `build_features` without `--rain`, or
   `pipeline.flow`, rewrites the grid file.
4. Notebook 04 (top to bottom, ~3 min) writes `camera_sensitivity.parquet` and
   `reports/figures/10`–`16`; then restart the dashboard.

**All at once with Prefect:** `docker compose --profile pipeline up pipeline` (or
`python -m bkk_cctv.pipeline.flow`) runs manifest → quality → detection → data_prep → weather /
holidays → `build_features`. It builds **only the grid table**; after it run `scrape.bma_rain`,
`build_features --rain gauge`, notebook 04 and the dashboard restart (the last four lines of the
block above). The results in this repository were produced by running the stages one by one,
not by this flow (the CPU detection step is slow); do not run it after a
split detection run ([ARCHITECTURE.md §4.3](docs/ARCHITECTURE.md#43-detect)).

| Stage | Time (Mac M-series, CPU) | Output |
|---|---|---|
| build_manifest | ~5 s | `data/interim/manifest.parquet` |
| quality_checks | ~40 s (parallel) | `data/interim/quality.parquet` |
| vehicle_detection | 0.114 s/image ≈ 1.9 h for all | `data/processed/detections.parquet` |
| data_prep | ~10 s | `data/interim/prep_flags.parquet`, `reports/data_prep/`, figures 03–05 |
| build_features | seconds | `data/processed/traffic_features.parquet` |
| scrape.bma_rain | about 1 hour with an empty cache (138 requests, one at a time, 12–35 s each); ~25 min with 3 processes (`--stations … --fetch-only`, then `--no-fetch`); seconds from the cache | `data/external/rain_stations.parquet`, `rain_gauges.parquet`, `weather_gauge.parquet` |
| build_features --rain gauge | same code as build_features | `data/processed/traffic_features_gauge.parquet` |
| notebook 04 | ~3 min | `data/processed/camera_sensitivity.parquet`, figures 10–16 |

## Dashboard

```bash
docker compose up -d dashboard      # http://localhost:8501
streamlit run dashboard/app.py      # without Docker
```
Three pages (Overview, Rain impact, Image explorer). It uses `traffic_features_gauge.parquet` when
it exists (else `traffic_features.parquet`, else mock data), on `in_analysis` rows only. Mock
data is built from the real image list, so before `build_manifest` and `quality_checks` have run
(no `data/interim/quality.parquet`) every page shows "No data yet". After
code edits or new data: `docker compose restart dashboard`. The first page load fits the rain
model (~20 s). Pages, data loading and layout rules:
[ARCHITECTURE.md §4.7](docs/ARCHITECTURE.md#47-dashboard).

## Tests

```bash
ruff check src tests dashboard && pytest      # or: docker compose run --rm app pytest
```
Unit tests need no network, GPU or images. CI runs the same two commands on every push and pull
request (light install, no torch / YOLO).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop is not running |
| `port is already allocated` (8501 / 8888) | another service or a second checkout of this project uses the port: `docker compose down` in the other folder, or stop the program using it |
| gdown: `Too many users have viewed or downloaded this file` | download the zip by hand (see Setup) |
| `ModuleNotFoundError: bkk_cctv` | `pip install -e .` not run, or `.venv` not activated |
| pip cannot install torch / ultralytics | Python 3.13+: use 3.12 |
| `Premature end of JPEG file` during quality checks | normal: 2 truncated files in the dataset; they still decode and do not stop the pipeline |
| a container does not see a new package after editing `requirements.txt` | `docker compose build` again |
| `Permission denied` when a container writes to `data/`, `logs/` or `models/` (Linux host whose user id is not 1000) | the image runs as user `app` (uid 1000), not root: add `--user 0` to `docker compose run`, or `sudo chown -R 1000 data logs models` |
| the dashboard shows an orange "Mock data" badge or "Provisional" | a real file is missing or fails its column check; see the "Data sources" table at the bottom of Overview |

## Repository map

```
config/config.yaml   paths, quality thresholds, YOLO settings
data/                raw → interim → processed, external/ (not in git); reference/ (in git)
src/bkk_cctv/        ingest/ clean/ detect/ pipeline/  Component 1: data engineering
                     scrape/                           required task: additional data
                     analysis/                         data prep + features (Component 1),
                                                       rain model (Component 2: data science)
dashboard/           Component 3: BI dashboard (Streamlit)
notebooks/           04_rain_sensitivity.ipynb, Component 4: insights
reports/             figures, YOLO accuracy, data-prep report, slides
docs/                ARCHITECTURE.md, METHODS.md, data_dictionary.md
tests/               unit tests
```

## Limitations

- **One week only.** 7 days (25–31 Aug 2026), 100 cameras, daylight hours 06:00–18:59.
- **Few rain events.** Almost all gauge rain fell in three storm afternoons (Sat 29, Sun 30,
  Mon 31 Aug), so the estimate is descriptive for this week and these cameras, not a general or
  causal claim; without Mon 31 Aug it is fragile. Numbers:
  [METHODS.md §4–5, §11](docs/METHODS.md#11-limitations).
- **Speed is not measured.** Vehicles per image and the share of road covered come from still
  images; whether traffic moves more slowly in rain cannot be read from them.
- **Counts are approximate.** YOLO under-counts dense queues and is unreliable at night (night is
  excluded).

## Data credits

CCTV images: Bangkok Metropolitan Administration (course dataset). Rain gauges: BMA Drainage and
Sewerage Department (weather.bangkok.go.th). Weather: Open-Meteo (CC BY 4.0). Roads: OpenStreetMap
contributors (ODbL). Holidays: Google Calendar "Holidays in Thailand".
