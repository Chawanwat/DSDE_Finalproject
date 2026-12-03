# Dashboard (Component 3: BI)

Streamlit app, 5 pages. **Runs now on mock data**, and switches to real data
on its own once the pipeline writes the real files (see "Data" below).

```bash
docker compose up -d dashboard          # http://localhost:8501
# or without Docker:
streamlit run dashboard/app.py
```

Code edits show up on browser refresh (the folder is mounted), no rebuild needed.

## Folder structure

```
dashboard/
├── app.py                  entry point: page menu + sidebar filters (shared by all pages)
├── core/                   shared code, used by every page
│   ├── data.py             load_all(): real file if it exists, mock otherwise
│   ├── mock.py             mock data generator (delete when all tables are real)
│   └── ui.py               mock banner, filters, vs_baseline(), colours, map centre
└── pages/                  one file per page: add / edit pages here
    ├── overview.py         KPIs + week timeline rain vs traffic
    ├── rain_vs_traffic.py  before / during / after rain, one camera one day
    ├── sensitivity_map.py  rain sensitivity score per camera on a map
    ├── traffic_patterns.py heatmap day × hour, weekday vs weekend, vehicle mix
    └── flood_hotspots.py   Traffy flood reports vs camera sensitivity
```

Every page starts the same way:

```python
from core.data import load_all
from core.ui import apply_filters, mock_banner

data = load_all()                      # dict: features, sensitivity, flood, cameras, source
mock_banner(data, ["features"])        # yellow MOCK DATA warning if that table is mock
df = apply_filters(data["features"])   # sidebar camera / weekday filters
```

**Add a page:** create `pages/<name>.py` with that header, then add one line
`st.Page("pages/<name>.py", title=..., icon=...)` in `app.py`.

## Data: what each page needs and who produces it

| Table (`data[...]`) | Real file | Produced by | Columns (contract in `bkk_cctv/schemas.py`) |
|---|---|---|---|
| `features` | `data/processed/traffic_features.parquet` | `analysis/build_features.py` | `DASHBOARD_FEATURES` |
| `sensitivity` | `data/processed/camera_sensitivity.parquet` | analysis notebook | `CAMERA_SENSITIVITY` |
| `flood` | `data/external/flood_reports.parquet` | `scrape/source3.py` (Traffy) | `FLOOD_REPORTS` |
| `cameras` | `data/reference/cctv_info.csv` | given | always real |

A real file is used **only if it has every column of its contract**; otherwise
the page keeps using mock data, and the Overview "Data sources" table shows which is which.
So: when you write `build_features` / the notebook / `source3`, produce exactly
these column names and the dashboard updates with no code change.

Key columns:
- `rain_phase`: `before` (≤ 2 h before rain) · `during` (hour with ≥ 0.5 mm) · `after` (≤ 2 h after) · `dry`
- `sensitivity_pct`: % change in vehicles while raining vs the **same camera, hour and
  weekday/weekend when dry**. `core/mock.py::camera_sensitivity` is a working first
  version of this calculation; move it to `src/bkk_cctv/analysis/` for the real analysis.

## Mock data

Real: camera ids, capture times, usable-image flags (`data/interim/quality.parquet`),
names and coordinates (`cctv_info.csv`).
Random (fixed seed): vehicle counts, hourly rain, flood reports.
**Never put numbers from mock pages in slides**; every mock page shows a yellow warning.

> Why compare with a baseline and not a plain average? Rain mostly falls in the
> afternoon, when traffic is lower anyway. A plain "raining vs not raining"
> average mixes up the rain effect with the time of day (on the mock data it
> shows −0.1% when the built-in effect is +11%). `ui.vs_baseline()` handles this.
