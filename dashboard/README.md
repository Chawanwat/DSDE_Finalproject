# Task 5 — Dashboard on real data (Component 3: BI)

Streamlit app, 3 pages. Runs on mock data (needs `data/interim/quality.parquet`) until the
pipeline writes the real files, then switches on its own (see "Data" below). With real
features, charts and the sensitivity use only `in_analysis` rows (no night or incomplete camera-hours); the Image explorer lists every
image. Task 4's `camera_sensitivity.parquet` is gitignored and produced by running notebook 04
(`notebooks/04_rain_sensitivity.ipynb`). If the file is missing (or fails its contract check),
the dashboard computes sensitivity live with
`bkk_cctv.analysis.rain_sensitivity.camera_sensitivity` from the real features (which must
have `in_analysis`), marked
"Provisional", while mock features remain marked as mock data. Per-camera significance uses
`q_value < 0.05` (Benjamini–Hochberg) when the column exists, else `p_value < 0.05`.
Task split: `project.md` §7. Column contracts: `bkk_cctv/schemas.py` and
[`docs/data_dictionary.md`](../docs/data_dictionary.md).

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Task 3 | `data/processed/traffic_features.parquet` | `DASHBOARD_FEATURES`, 1 row per usable image |
| | Task 4 | `data/processed/camera_sensitivity.parquet` | `CAMERA_SENSITIVITY`, 1 row per camera |
| | done (Component 1, `osm_roads`) | `data/interim/quality.parquet`, `data/reference/camera_roads.csv`, `cctv_info.csv` | `QUALITY`, road points, cameras |
| **Hands over** | Task 6 | `reports/figures/2x_dashboard_*.png` | PNG 1920 px wide, see [`reports/README.md`](../reports/README.md) |

**Mock → real switch rule:** each table is loaded from its real file only if the file
exists **and** has every column of its contract; otherwise that table stays mock.
The switch checks column **names only** (`core/data.py::_real`). It does not check dtypes, tz or
`path` values. Known code issue (not fixed yet): a `traffic_features` file with naive `captured_at`
is loaded as `real` and then crashes every page (`build_images` joins naive and tz-aware hours →
`ValueError`); an int `camera_id` is silently cast to str. So the producers must run their README
done check first (`src/bkk_cctv/analysis/README.md` for tasks 3 / 4: `camera_id` str, tz
Asia/Bangkok, `path` equal to `detections.parquet`, which equals the usable rows of
`quality.parquet`, the images ↔ counts join) before anyone restarts the dashboard.

**Done check:** after `docker compose restart dashboard`, Overview → "Data sources" shows
`real` for features and sensitivity, no page shows the orange "Mock data" badge, and a
click on a map / timeline point opens images whose counts match the viewer.

```bash
docker compose up -d dashboard          # http://localhost:8501
# or without Docker:
streamlit run dashboard/app.py
```

Code edits: run `docker compose restart dashboard` (modules in `core/` are cached by
the running server). Theme and error settings: `.streamlit/config.toml` (project root).

## Pages

| Page | URL | What it shows |
|---|---|---|
| Overview | `/` | Answer box (pooled model estimate for rain hours with 95% CI and limits), KPIs, week timeline rain vs traffic (**click a point → that hour's images**), day × hour heatmap, weekday vs weekend, vehicle mix, highest per-camera estimates (exploratory), data sources |
| Rain impact | `/rain_impact` | Sections (switch at the top, kept in `?section=`): *Rain phases* (model estimate per phase before / during / after vs dry, raw hourly profile raining vs not, one camera one day — **click a point → that camera's images for the hour**), *Traffic vs normal* (hour-by-hour map of coloured road pieces from OpenStreetMap, Play / slider, zoom; **click a camera → its images for that hour**), *Rain sensitivity* (hexagon district map or camera map, zone table; **click → images**) |
| Image explorer | `/explorer` | Search frames by capture date / range, start–end capture time (default = the data's 06:00–21:01) and image quality; *Clear search* resets those three only (sidebar filters stay); results grouped by camera, 24 per page |

Clicking any thumbnail opens the **image viewer** (dialog): full frame, camera, capture
time (Asia/Bangkok), vehicle counts, rain, rain phase, quality flags, previous / next; close with
the X or Esc. While features are mock it shows a "Mock counts / rain" badge.

## Filters (status model)

Sidebar, shared by every page: **Cameras**, **Day type** (Weekday / Weekend) and
**Rain phase** (Before / During / After rain / Dry) as pills with *All* / *None*.
The explorer adds **Image quality** (Usable / Frozen-duplicate / Blurry, from
`quality.parquet`). These are filters derived from the data — nothing is user-editable.
Selections are mirrored into the URL (e.g. `/explorer?day=weekend&phase=during&cam=11`),
so a refresh or a shared link keeps them.

## Folder structure

```
dashboard/
├── app.py            entry point: st.navigation (3 pages) + sidebar filters
├── core/             shared code, used by every page
│   ├── data.py       load_all(): real file if it exists, mock otherwise; image index
│   ├── mock.py       mock data generator (delete when all tables are real)
│   ├── ui.py         theme + plotly template, chart(), map fit, banner, filters + URL sync
│   ├── maps.py       colour levels, camera dots, coloured road lines, animated hourly map
│   ├── districts.py  50 Bangkok districts: nearest-centre assignment, hex tile map, zone t-test
│   └── images.py     safe image paths, cached thumbnails, paged grid, viewer dialog
└── views/            one file per page (not "pages/": that name makes Streamlit
    ├── overview.py   auto-list the files and skip app.py on deep links)
    ├── rain_impact.py
    └── explorer.py
```

Every page starts the same way:

```python
from core.data import load_all
from core.ui import apply_filters, mock_banner, page_header

data = load_all()          # dict: features, sensitivity, cameras, images, source
page_header("Title", "one-line caption")
mock_banner(data, ["features"])        # small "Mock data" badge if that table is mock
df = apply_filters(data["features"])   # sidebar camera / day type / rain phase
```

Charts: use `core.ui.chart(fig)` (shared template, Streamlit theme off). For a clickable
chart: `event = chart(fig, key="...", selectable=True)` then `selected_points(event)`;
show images with `core.images.image_results(rows, data["images"], names, key="...")`.
Maps: `core.ui.map_layout(fig, lat, lon, height)` fits the view to the points and
`chart(fig, is_map=True)` disables scroll-zoom (`zoomable=True` turns on wheel + zoom buttons; `map.bounds` still keeps the view on Bangkok). The fit runs in the browser
(`map.fitbounds="locations"`), so never draw a map inside `st.tabs` (hidden tab = wrong width).

**Add a page:** create `views/<name>.py` with that header, then add one line
`st.Page("views/<name>.py", title=..., icon=":material/<icon>:")` in `app.py`.
Icons: Material Symbols names from https://fonts.google.com/icons (no emoji).

## Data: what each page needs and who produces it

| Table (`data[...]`) | Real file | Produced by | Columns (contract in `bkk_cctv/schemas.py`) |
|---|---|---|---|
| `features` | `data/processed/traffic_features.parquet` | `analysis/build_features.py` | `DASHBOARD_FEATURES` |
| `sensitivity` | `data/processed/camera_sensitivity.parquet` | `analysis/rain_sensitivity.py` + notebook (task 4) | `CAMERA_SENSITIVITY` |
| roads (`load_roads()`) | `data/reference/camera_roads.csv` | `scrape/osm_roads.py` | (uses) camera_id, part, seq, latitude, longitude, core; the file also has road, highway, snap_m (full list: data_dictionary → camera_roads; no schemas constant, no column check: loaded if the file exists) |
| `cameras` | `data/reference/cctv_info.csv` | given | always real |
| `images` | `data/interim/quality.parquet` (+ counts/rain from `features`) | `clean/quality_checks.py` | `QUALITY` |

A real file is used **only if it has every column of its contract** (names only, see the
switch rule above); otherwise the page keeps using mock data, and the Overview "Data sources" table shows which is which.
`cctv_info.csv`'s `ip_address` column is dropped on load and must never be shown.
So: when you write `build_features` / the notebook, produce exactly
these column names and the dashboard updates with no code change.

Key columns:
- `rain_phase`: `before` (≤ 2 h before rain) · `during` (hour with ≥ 0.5 mm) · `after` (≤ 2 h after) · `dry`
- `sensitivity_pct`: exploratory % change in mean vehicles per image in a camera-hour during
  rain vs dry for the
  **same camera**, adjusted for hour, the citywide weekday/weekend hourly pattern and date (per-camera
  regression on camera-hours, HC3 SE);
  `n_rain` / `n_dry` count camera-hours; `q_value` is the FDR-adjusted p-value. It is calculated
  by the shared `bkk_cctv.analysis.rain_sensitivity.camera_sensitivity` function; `core/mock.py`
  only creates mock feature rows.
- Overview answer box and the *Rain phases* model chart: the pooled fixed-effects estimate
  (camera×hour + hour×weekend + date) from `core.data.load_rain_effect` →
  `rain_effect_fe`, all cameras and the whole week (sidebar filters do not apply); same numbers
  as notebook 04 / `reports/figures/10_rain_vs_baseline.png`. A note on the "before rain" value
  appears only when its CI excludes 0 (it cannot be a rain effect).

## Mock data

Real: camera ids, capture times, usable-image flags (`data/interim/quality.parquet`),
names and coordinates (`cctv_info.csv`).
Random (fixed seed): vehicle counts, coverage (occupancy), hourly rain.
**Never put numbers from mock pages in slides**; every mock page shows an orange "Mock data" badge.
On mock data the Overview answer box shows the model fitted to the random counts (the mock
has a built-in rain effect), so its estimate is not a result. If the model cannot be fitted on
some data, the box says "The rain model could not be fitted on this data."

> Why compare with a baseline and not a plain average? Rain hours are compared with dry
> hours of the same camera, hour and day type: rain falls mostly around midday and the
> afternoon, so a plain "raining vs not raining" average mixes rain with time of day. `ui.vs_baseline()` handles this.
