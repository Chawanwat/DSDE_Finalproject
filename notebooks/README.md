# Task 4 — Rain sensitivity analysis (notebooks)

Exploration notebooks. Name them `NN_<initials>_<topic>.ipynb`
(e.g. `01_tt_eda_images.ipynb`). Move reusable code into `src/` (the rain sensitivity
calculation goes to `src/bkk_cctv/analysis/rain_sensitivity.py`, see
[`src/bkk_cctv/analysis/README.md`](../src/bkk_cctv/analysis/README.md) for the table contracts).
Task split: `project.md` §7. Column meanings: [`docs/data_dictionary.md`](../docs/data_dictionary.md).

| | From / to | File | Format |
|---|---|---|---|
| **Reads** | Task 3 (until then `dashboard/core/mock.py::mock_features(quality, cameras)`, same columns) | `data/processed/traffic_features.parquet` | `DASHBOARD_FEATURES`, 1 row per usable image |
| | given | `data/reference/cctv_info.csv` | camera names / coordinates (`camera_id` → str; never show `ip_address`) |
| **Writes** | Task 5 (dashboard) | `data/processed/camera_sensitivity.parquet` | `CAMERA_SENSITIVITY`, 1 row per camera |
| | Task 6 (slides) | `reports/figures/<NN>_<topic>.png` + `.csv` of the plotted numbers | PNG 1920 px wide, see [`reports/README.md`](../reports/README.md) |

Mock input until task 3 delivers `traffic_features.parquet` (same columns):
```python
import sys
import pandas as pd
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
sens = mock.camera_sensitivity(features, cameras)        # CAMERA_SENSITIVITY, 100 rows
```
Works from any folder (Jupyter at `localhost:8888`, or `docker compose run --rm --no-deps app python`).
The numbers are random: never put them in slides.

Figures the slides expect from this task (file names in `reports/figures/`):

| File | Shows |
|---|---|
| `10_rain_vs_baseline.png` | Traffic by rain phase (before / during / after / dry) as % vs the dry baseline |
| `11_hourly_profile.png` | Vehicles per image by hour, raining vs not |
| `12_sensitivity_distribution.png` | Histogram of `sensitivity_pct` over cameras, significant ones (FDR < 0.05) highlighted |
| `13_top_cameras.csv` | Top 10 busier / emptier in rain (`camera_id`, `location_en`, `sensitivity_pct`, `p_value`, `q_value`) |
| `14_congestion_by_phase.png` | Share of `free` / `busy` / `jammed` frames per rain phase (`analysis/congestion.py`) |

Rules: compare against the baseline (same camera, hour, weekday/weekend when dry), never a
plain rain-vs-dry average (rain falls mostly in the quieter afternoon). Run the notebook top to
bottom from a clean kernel before handing over; clear large outputs before committing.

## Done check
```python
import pandas as pd
from bkk_cctv.schemas import CAMERA_SENSITIVITY, check_columns

s = pd.read_parquet("data/processed/camera_sensitivity.parquet")
check_columns(s, CAMERA_SENSITIVITY, "camera_sensitivity")
assert s["camera_id"].is_unique and s["camera_id"].map(type).eq(str).all() and len(s) == 100
assert s["p_value"].dropna().between(0, 1).all()
assert s["location_en"].notna().all() and not s["location_en"].eq("connect BMAcctv").any()
```
One row per camera, all 100, including cameras with `n_rain = 0` (`sensitivity_pct` / `p_value` NaN);
see the analysis README for why the reference code needs a left merge. `location_en` uses the dashboard's
fallback (Thai `location` where it is NaN or `connect BMAcctv`), as in the mock snippet above.
