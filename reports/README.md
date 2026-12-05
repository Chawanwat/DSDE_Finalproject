# Task 6 — Presentation

Slides, architecture diagram, 15-minute video script, Drive folder, Discord post, final README.
Task split: `project.md` §7.

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | Task 4 (analysis) | `reports/figures/1x_*.png`, `reports/figures/13_top_cameras.csv` | see [`notebooks/README.md`](../notebooks/README.md) |
| | Task 5 (dashboard) | `reports/figures/2x_dashboard_*.png` | screenshots of the dashboard on **real** data (mock screenshots only as placeholders) |
| | all | `docs/ARCHITECTURE.md`, `project.md` | pipeline description |
| **Hands over** | course submission | `reports/slides/<team>_slides.pdf`, video link (YouTube, unlisted) | PDF 16:9; video ≤ 15 min |

## `reports/figures/` — what goes in it

File name: `<NN>_<topic>.png` (lower case, `_`, number = slide order group). One figure per file.
Format: **PNG, 1920 px wide** (16:9 slides; height as needed), white background, the
dashboard's colours (accent `#2563eb`), titles and axis labels in English with units.
Next to each chart, a `.csv` with the plotted numbers (so a figure can be redrawn).

| NN | From | Files |
|---|---|---|
| 0x | task 6 | `01_architecture.png` (pipeline diagram), `02_data_overview.png` (cameras map, image counts) |
| 0x | task 1 (`analysis/data_prep`) | `03_data_funnel.png` (raw → analysis set), `04_coverage_heatmap.png` (usable images per camera-hour), `05_hourly_profile.png` (vehicles and brightness by time of day; not task 4's `11_hourly_profile`) |
| 1x | task 4 | `10_rain_vs_baseline.png` (pooled fixed-effects % change before / during / after rain, 95% CI; camera×hour + hour×weekend + date FE; headline; footnote: "before" is a placebo-type check), `11_hourly_profile.png` (descriptive unadjusted mean vehicles per image in a camera-hour, by hour, dry vs during), `12_sensitivity_distribution.png` (exploratory per-camera histogram, q<0.05 highlighted), `13_camera_sensitivity_bar.png` (top / bottom 10 cameras with 95% CI), `13_top_cameras.csv`, `14_congestion_by_phase.png` (100% stacked bars, unmatched, descriptive), `14_congestion_by_phase.csv`; each PNG has a `.csv` of the plotted numbers |
| 2x | task 5 | `20_dashboard_overview.png`, `21_dashboard_traffic_vs_normal.png`, `22_dashboard_rain_sensitivity.png`, `23_dashboard_image_viewer.png` |

Dashboard screenshots: browser window 1920 × 1080, sidebar open, after
`docker compose restart dashboard`; check that **no "Mock data" badge** is visible
(real data) — numbers from mock pages must never go in the slides. Never show
`ip_address` or any secret from `.env`.

Credits on the data slide: CCTV images (BMA, course dataset), Open-Meteo (CC BY 4.0),
OpenStreetMap contributors (ODbL), holiday calendar source.

## Done check
- every slide figure exists in `reports/figures/` as a 1920-px-wide PNG
  (`python -c "from PIL import Image; import glob; print({f: Image.open(f).width for f in glob.glob('reports/figures/*.png')})"`);
- no screenshot shows the "Mock data" badge;
- `reports/slides/*.pdf` exported, video ≤ 15 min uploaded (unlisted), links in the final README.
