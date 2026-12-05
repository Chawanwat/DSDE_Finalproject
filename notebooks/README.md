# Task 4 — Rain sensitivity analysis (notebooks)

Exploration notebooks. Name them `NN_<initials>_<topic>.ipynb`
(e.g. `01_tt_eda_images.ipynb`). Move reusable code into `src/` (the rain sensitivity
calculation goes to `src/bkk_cctv/analysis/rain_sensitivity.py`, see
[`src/bkk_cctv/analysis/README.md`](../src/bkk_cctv/analysis/README.md) for the table contracts).
Task split: `project.md` §7. Column meanings: [`docs/data_dictionary.md`](../docs/data_dictionary.md).

Task 4's analysis is in `04_rain_sensitivity.ipynb`; use real `traffic_features.parquet` for
deliverables. Set `USE_MOCK = True` only to explore before Task 3 has generated the real table;
the notebook deliberately does not save mock-derived slide figures or Parquet output.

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
from bkk_cctv.analysis.rain_sensitivity import camera_sensitivity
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
The numbers are random: never put them in slides.

Method (details in [`src/bkk_cctv/analysis/README.md`](../src/bkk_cctv/analysis/README.md)):
in-analysis images → camera-hours → pooled OLS `log1p(y) ~ rain phase + camera×hour + hour×weekend + date`,
SE clustered by rain cell × date (`rain_effect_fe`). Per-camera estimates (`camera_sensitivity`)
are exploratory and judged by the BH `q_value`. The notebook ends with a Conclusion cell
(numbers from the run).

Figures written to `reports/figures/` (PNG + CSV of the plotted numbers):

| File | Shows |
|---|---|
| `10_rain_vs_baseline.png` | Pooled fixed-effects % change for before / during / after rain vs dry, points with 95% CI (cell×date clusters); CSV also has the date-clustered CI |
| `11_hourly_profile.png` | Descriptive, unadjusted mean vehicles per image in a camera-hour, by hour (06–18), dry vs during, with camera-hours per point |
| `12_sensitivity_distribution.png` | Exploratory histogram of per-camera `sensitivity_pct`, legend `q < 0.05 (n=k)` |
| `13_camera_sensitivity_bar.png` + `13_top_cameras.csv` | 10 highest / lowest per-camera estimates with HC3 95% CI; only q < 0.05 coloured; footnote when none survive FDR |
| `14_congestion_by_phase.png` + `.csv` | 100% stacked bars of `free` / `busy` / `jammed` image shares per rain phase (unmatched, descriptive; `analysis/congestion.py`) |

Rules: never quote a plain rain-vs-dry average as the effect (rain falls mostly around midday
and the afternoon, and on particular days); use the fixed-effects estimate. Run the notebook top to
bottom from a clean kernel before handing over; clear large outputs before committing.
One week, 7 days, ~9 rain cells: results describe this week, not a causal or citywide effect.

## Done check
```python
import pandas as pd
from bkk_cctv.schemas import CAMERA_SENSITIVITY, check_columns

s = pd.read_parquet("data/processed/camera_sensitivity.parquet")
check_columns(s, CAMERA_SENSITIVITY, "camera_sensitivity")
assert s["camera_id"].is_unique and s["camera_id"].map(type).eq(str).all() and len(s) == 100
assert s["p_value"].dropna().between(0, 1).all() and s["q_value"].dropna().between(0, 1).all()
assert s["location_en"].notna().all() and not s["location_en"].eq("connect BMAcctv").any()
```
One row per camera, all 100, including cameras with fewer than 3 rainy camera-hours (`sensitivity_pct` / `p_value` / `q_value` NaN). `location_en` uses the dashboard's
fallback (Thai `location` where it is NaN or `connect BMAcctv`), as in the mock snippet above.
