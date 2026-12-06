# Methods and results

How rain is measured, the model, the results, how to word them, how accurate the vehicle counts
are, and the limits. Column definitions: [data_dictionary.md](data_dictionary.md). How to run
each step: [README.md](../README.md#run-the-pipeline) and [ARCHITECTURE.md](ARCHITECTURE.md).
Every number here is printed by notebook 04 (`notebooks/04_rain_sensitivity.ipynb`) or stored in
`reports/figures/*.csv` / `reports/yolo_eval/scores.csv`, unless it says otherwise.

## 1. Rain sources

Two rain sources give every image a rain phase. Both feature tables have the same images,
columns and rules; only `rain_mm` and `rain_phase` differ.

| Source | Table | Role |
|---|---|---|
| BMA Drainage and Sewerage Department rain gauge nearest to the camera (`scrape/bma_rain.py`) | `traffic_features_gauge.parquet` | **main** source: notebook 04, figures 10–16, `camera_sensitivity.parquet`, the dashboard |
| Open-Meteo archive, ~10 km model grid (`scrape/weather.py`) | `traffic_features.parquet` | comparison only (figure 15) |

**Why the gauge is the main source.** The 100 cameras fall in only 9 grid cells, so grid rain is
rain "in the area", not at the camera; say so on any slide that shows it. A visual check found a
dry road in most of the grid's "rainy" frames. On the same 51,398 in-analysis images the grid
calls 37% "during" rain (18,927) and the gauges 11% (5,502). Of the grid-"during" images the
gauges also say "during" for 20% (3,722) and "dry" for 58% (10,965). Mislabelled dry hours dilute
the grid estimate towards 0. Grid daily mean rain was 2.4–21.1 mm (heaviest 29 Aug).

**The gauges.** The site lists ~127 gauges with coordinates; each reports every 5 minutes. Only
the 2 nearest gauges of each camera are fetched (46 gauges). Rules that build the hourly
`weather_gauge.parquet`:

- **Hour.** A reading stamped t is the rain of (t − 5 min, t], so the hour 14:00–15:00 (`time`
  14:00) sums the stamps 14:05 … 15:00. The site's own rf15min / rf1hr trailing sums agree.
- **Time zone.** `site_timestamp` has no offset and is Bangkok wall-clock time (the site's "last
  update" matches the Bangkok clock); it is localised to Asia/Bangkok, never shifted.
- **Valid reading.** Not null and 0 ≤ value ≤ 30 mm (30 = the site's `rain_max`); a duplicated
  stamp counts once. An hour with fewer than 9 of 12 valid readings has `rain_mm` NaN.
- **Usable gauge.** Measured ≥ 90% of the 168 hours **and not silent**. Silent = week total
  ≤ 0.5 mm (at most one bucket tip) while the median week total of its 3 nearest measured (fetched, ≥ 90%) gauges is
  > 10 mm (`SILENT_*` constants in `bma_rain.py`). The site reports 0.0, not "missing", for a gauge
  that does not tip, so the coverage rule cannot catch it. Real week: gauges **8** and **111** read
  0.0 in all 2,016 readings while their neighbours (0.5–2.1 km away) got 23.5–59 mm; both are
  dropped, and no other gauge trips the rule. A zero gauge whose neighbours are also dry, or that
  has no measured neighbour, stays usable.
- **Gauge per camera.** The nearest usable gauge, else the next nearest usable one; one gauge per
  camera for the whole week. Real week: 3 cameras fall back, 1060: 8 → 3 (0.96 km), 239: 8 → 94
  (1.14 km), 595: 111 → 33 (1.18 km). **33 gauges used; camera → gauge 0.04–2.86 km, median
  0.86 km**; no unmeasured camera-hour.
- `temperature_c` and `cloud_cover_pct` are copied from `weather.parquet` (Open-Meteo).

**"During" = at least 0.5 mm at the gauge in the clock hour = one bucket tip.** Every non-zero
5-minute reading is a multiple of 0.5 mm (723 of the 1,113 non-zero readings are exactly 0.5), so
drizzle below one tip reads 0. 40% of the in-analysis "during" camera-hours (373 of 923) are
exactly 0.5 mm; 57% are below 2 mm.

**Gauge limits.** A point gauge sees a ~1 km neighbourhood at best: a gauge 1 km away can still
miss a small storm cell, and several cameras share a gauge. An hour a gauge did not measure
becomes 0 mm (dry) in `build_features`, with a warning; there is no per-hour fallback to a second
gauge. The page format is not a public API and may change (the parser then raises
`... not found`). Three odd gauges are kept (no rule drops them; read results for their cameras
with care):

| Gauge | Cameras | Why it looks odd |
|---|---|---|
| 93 | 139, 141 | never above 0.5 mm per 5 min; 21 wet hours, plausible week total (39.5 mm), but hourly correlation only 0.14–0.16 with its 3 nearest gauges (3–5 km away): timing doubtful |
| 9 | 1063, 1362, 230, 233, 332, 363, 630 | 11.5 mm vs 29.5–32 mm at its neighbours, timing matches (r 0.95–0.99): likely under-reads |
| 79 | 1804 | 11.0 mm vs 29.5 mm at its nearest gauge 105 (r 0.91) |

## 2. Analysis set

Only rows with `in_analysis == True`: 06:00–18:59, camera-hours with ≥ 4 usable images; the 5
low-quality cameras and the 6 count outliers are flagged but kept (flag rules:
[ARCHITECTURE.md](ARCHITECTURE.md#45-data-prep-and-features)). 51,398 images. By gauge phase:
dry 38,747 / before 4,316 / during 5,502 / after 2,833.

Unit of analysis: one **camera-hour** (`camera_hour_table`): one row per camera × date × clock
hour, outcome `y` = mean vehicles per image (mean `total` over its usable images), with
`n_images`, `rain_phase`, `cell` and `is_weekend`. Camera-hours with a null `rain_phase` or null
`y` are dropped. 8,720 camera-hours.

`rain_cells`: cameras whose hourly `rain_mm` agrees on every shared hour, with at least one shared
hour > 0 mm, form one rain cell; they do not see independent rain. Real week: 33 cells with gauge
rain (cameras sharing one of the 33 gauges), 9 with the grid.

## 3. Model: `rain_effect_fe`

`rain_effect_fe(features, cluster="cell_date", time_fe="date")` in
`src/bkk_cctv/analysis/rain_sensitivity.py`, shared by notebook 04 and the dashboard.

**Default spec (`time_fe="date"`).** OLS on camera-hours:
`log1p(y) ~ C(rain_phase, Treatment('dry')) + C(camera×hour) + C(date) + wk_h07 + … + wk_h18`.

- `C(camera×hour)` is one factor over the observed camera × hour pairs, so a camera never seen at
  some hour does not make the design rank-deficient (all-zero columns are dropped too). It compares
  a camera with itself at the same time of day.
- `wk_hHH` = 1 on weekend camera-hours of hour HH (`weekend_hour_dummies`): weekends get their own
  hourly shape. A dummy is kept only if it is linearly independent of the camera×hour + date
  effects (rain phases are left out of this check). This drops hours not seen on both a weekend
  and a weekday date for the same camera, and the first hour as reference (the full set adds up
  to the weekend days, already in the date effects); weekend dates with disjoint hours each lose
  their own first hour. The terms are added only when the data has both weekend and weekday
  camera-hours.
- `C(date)` absorbs each day's overall level.

So a rain hour is compared with the **same camera's same clock hour on other days**, not with
other cameras at the same moment. Why the weekend term: weekend mornings are far quieter (dry mean
vehicles per image at 07:00: 7.1 weekend vs 12.2 weekday), date effects only shift a whole day,
and most gauge rain fell on the weekend (690 of the 923 "during" camera-hours are on Sat 29 / Sun
30 Aug). Without the term the model compares weekend rain hours with mostly weekday dry hours, and
its "before" placebo is far from 0 (+10.9%, section 5).

**Robustness spec (`time_fe="date_hour"`).**
`log1p(y) ~ phase + C(camera×hour) + C(date×hour)`: each camera-hour is compared only with other
cameras in the same date and clock hour. The `wk_h` terms are not added (absorbed); the first date
of each hour is the reference level of `C(date×hour)`. The phase is identified only where cameras
differ in phase within a date-hour; if every camera has the same phase in every date-hour the rank
check raises `ValueError`.

**Inference.** Cluster-robust SE by rain cell × date (`cluster="cell_date"`, the default
argument) or by date (`cluster="date"`), with statsmodels' small-sample factor
G/(G−1) × (N−1)/(N−K), and CIs and p-values from a t distribution with G − 1 degrees of freedom
(G = number of clusters, output column `df`; 7 date clusters → t(6), critical value 2.447
instead of 1.96). **The headline uses `cluster="date"`.** The rain came in a few city-wide storms,
so cell × date clusters are not independent and their intervals are too narrow (optimistic).

**Output** (not saved as a file): one row per phase `before` / `during` / `after` with `pct` =
(exp(b) − 1) × 100 (% change vs dry camera-hours), `ci_low`, `ci_high`, `p_value`, `n_cells`
(rain cells with any camera-hour in **that** phase), and `n_clusters`, `n_camera_hours`, `df`
(= `n_clusters` − 1), which are **model totals over all phases, dry included, repeated on every
row**, not per-phase counts.

**When it cannot answer.** `ValueError` when the design is saturated (e.g. a single date),
rank-deficient (e.g. rain only at a few weekend hours of the only weekend date, so a phase cannot
be told apart from the weekend shape), has fewer than 2 clusters, or has no dry camera-hours. When
a phase's clustered SE is ~0 or the phase occurs in fewer than 2 clusters, its `pct` is kept but
`ci_low`, `ci_high` and `p_value` are NaN. Every function uses only `in_analysis` rows and raises
`ValueError` if that column is missing.

## 4. Results (gauge rain, real week)

**Main table** (% change in vehicles per image vs dry camera-hours, 95% CI; 8,720 camera-hours,
33 rain cells; `reports/figures/15_rain_source_comparison.csv`):

| Spec | before | during | after |
|---|---|---|---|
| **Headline:** default FE, cluster = date (7 clusters, t(6)) | +0.2 [−1.8, +2.3], p = 0.79 | **−9.8 [−16.5, −2.6], p = 0.017** | −6.2 [−15.5, +4.2], p = 0.19 |
| Default FE, cluster = cell × date (231 clusters, t(230); optimistic) | +0.2 [−2.5, +3.1] | −9.8 [−13.2, −6.3], p < 0.001 | −6.2 [−10.8, −1.3], p = 0.013 |
| `time_fe="date_hour"`, cluster = date | +1.0 [−1.6, +3.6] | −2.3 [−5.9, +1.4], p = 0.18 | +0.7 [−5.6, +7.4] |
| Grid rain, default FE, cluster = date (9 cells) | +3.0 [−3.0, +9.3] | −0.5 [−8.9, +8.5], p = 0.88 | +0.6 [−6.5, +8.2] |
| Grid rain, cluster = cell × date (63 clusters, t(62)) | +3.0 [+0.1, +6.0] | −0.5 [−4.7, +3.8] | +0.6 [−3.0, +4.2] |

Earlier grid-rain run of the date×hour spec (not in the current notebook): during −1.53%
[−4.59, +1.64] (cell × date) and [−7.57, +4.91] (date).

**By vehicle class** ("during", outcome swapped, cluster = date;
`reports/figures/16_effect_by_vehicle_class.csv`):

| Outcome | during |
|---|---|
| All vehicles (total) | −9.8 [−16.5, −2.6], p = 0.017 |
| Cars | −4.6 [−9.5, +0.5], p = 0.07 |
| Motorcycle class (incl. lone people counted as riders) | −17.2 [−26.3, −6.9], p = 0.008 |
| Buses | −0.2 [−3.1, +2.8], p = 0.86 |
| Trucks | −5.3 [−10.2, −0.2], p = 0.045 |
| Occupancy × 100 (share of the image covered) | +0.1 [−6.1, +6.6], p = 0.98; with `time_fe="date_hour"` +4.6 [−0.2, +9.6], p = 0.056 |

**Rain events** (gauge "during" camera-hours in the analysed hours):

| Date | Clock hours | Camera-hours | Cameras | Share exactly 0.5 mm |
|---|---|---|---|---|
| Tue 25 Aug | 15, 16 | 18 | 17 | 0.06 |
| Fri 28 Aug | 18 | 10 | 10 | 0.80 |
| Sat 29 Aug | 6, 9, 10, 12–18 | 398 | 99 | 0.29 |
| Sun 30 Aug | 6, 9, 10, 14–18 | 292 | 100 | 0.27 |
| Mon 31 Aug | 9, 10, 12, 14–18 | 205 | 96 | 0.83 |

923 "during" camera-hours on five dates; 895 of them (97%) fall on Sat 29, Sun 30 and Mon 31 Aug,
and 875 of those 895 at 12:00–18:59. By clock hour: 6: 5, 9: 4, 10: 11, 12: 7, 13: 84, 14: 140,
15: 198, 16: 199, 17: 188, 18: 87. During the storms nearly every camera was wet (99, 100 and 96
of 100 cameras).

## 5. Robustness

"During" estimate, cluster = date unless stated (notebook 04, robustness table):

| Check | during | "before" in the same fit |
|---|---|---|
| Headline | −9.8 [−16.5, −2.6], p = 0.017 | +0.2 (p = 0.79) |
| `date_hour`: motorcycle class | −4.5 [−12.5, +4.3], p = 0.25 | +2.7 (p = 0.41) |
| `date_hour`: occupancy | +4.6 [−0.2, +9.6], p = 0.056 | +2.4 (p = 0.15) |
| without Tue 25 Aug | −11.2 [−16.6, −5.4] | −0.4 |
| without Fri 28 Aug | −9.1 [−14.6, −3.2] | +0.3 |
| without Sat 29 Aug | −11.0 [−18.5, −2.9] | +0.6 |
| without Sun 30 Aug | −10.8 [−19.5, −1.2] | +0.2 |
| without Mon 31 Aug (6 clusters) | **−4.3 [−8.2, −0.4], p = 0.038** | **+1.9 (p = 0.033)** |
| "during" ≥ 1 mm only | −10.7 [−17.4, −3.5] | +0.4 |
| "during" ≥ 2 mm only | −11.6 [−16.9, −6.0] | −0.0 |
| Old spec without hour×weekend (cell × date SE, normal approximation) | −4.0 [−7.1, −0.8] | +10.9 (p < 0.001) |

Without Mon 31 Aug the estimate shrinks and its "before" placebo is not clean, so treat that fit
as fragile. The old spec's "before" of +10.9% shows the hour×weekend term is needed.

Reviewer checks run **before the two dead gauges were removed** (not recomputed): wild cluster
bootstrap by date p ≈ 0.06; permuting which date gets which rain pattern p ≈ 0.01 (≈ 0.06 within
weekday / weekend); a placebo on truly dry camera-hours whose same clock hour is rainy the next day
(mostly Fri 28 Aug afternoon) gave +3.9% [+0.7, +7.2] under cell × date clustering, which shows why
cell × date is too optimistic.

## 6. What the result does not show

It does not show that traffic is lighter or faster, and it does not show jams: vehicles per image
is not speed. Two explanations cannot be separated with these data: fewer two-wheelers and
pedestrians in rain, or the detector missing some vehicles in rain.

**Visual check** (manual, one person, outside the notebook): 44 of 48 frames with ≥ 2 mm/h at the
gauge show a wet road (0 of 24 matched dry frames, 1 unclear; 1 of 24 grid-only-rain frames, 4
unclear), so the gauge labels match the frames at ≥ 2 mm/h; lighter rain (0.5–2 mm/h, more than
half of the "during" camera-hours) was not checked. In 30 matched rain/dry pairs counted by eye,
the motorcycle class fell about as much by eye (−67%) as in the detector (−63%); four-wheel
vehicles were unchanged by eye (+1.5%) while the detector's car + truck count was about 12% lower
(car class alone about 4% lower; intervals include no difference). One person; 96 frames for
wet/dry, 60 frames for counts; 25 of the 30 rain frames are weekend and all 30 dry frames are
weekdays. This leans to really fewer two-wheelers / pedestrians; a small detection loss cannot be
ruled out.

## 7. Wording standard ("Agreed reading v2")

Binding for every page, slide and document.

- **Headline:** "In the hours when the nearest rain gauge recorded rain, cameras counted about 10%
  fewer vehicles per image than at the same clock hours on other days (95% CI about −17 to −3; the
  rain came in three storm afternoons, Sat 29, Sun 30 and Mon 31 Aug)."
- **Second sentence, always next to it:** "Comparing cameras with each other in the same hour gives
  no clear difference (−2%, CI −6 to +1): during the storms nearly every camera was wet, so there
  is almost no dry camera to compare with. The drop is a storm-hours-versus-other-days comparison."
- **Classes:** "The drop is largest in the motorcycle class (about −17%, CI −26 to −7), which also
  counts people detected without a vehicle (the detector's rider proxy), so part of it can be fewer
  pedestrians. Cars −5% (CI includes 0), trucks −5%, buses unchanged. The share of the image
  covered by vehicles shows no clear change."
- **Answer to the question:** "Not visible in vehicle counts: in rain hours cameras count fewer
  vehicles, not more, and road cover does not clearly change. Whether speeds drop cannot be
  measured from still images."
- **Never write:** "rain reduces traffic"; "traffic is lighter / better in rain"; "15% fewer
  motorcycles" or "17% fewer motorcycles"; "p < 0.001" for the headline.
- Never quote a plain rain-vs-dry average as the effect (rain fell mostly 13–18 h and on three
  storm afternoons); use the fixed-effects estimate.
- Say "does not clearly change" for any interval that includes 0. "Clear" = p < 0.05 with a usable
  CI from the date-clustered fit.
- The grid result is a comparison, never the answer.

## 8. Per-camera sensitivity (exploratory)

`camera_sensitivity(features, cameras)` → `camera_sensitivity.parquet` (columns:
[data_dictionary.md](data_dictionary.md#camera_sensitivity)). Per camera, on its `dry` and
`during` camera-hours only (`before` / `after` not used):

1. The citywide hour × weekend shape is estimated by the pooled model (all cameras, all phases)
   and subtracted from `log1p(y)` as an offset: one camera has too few camera-hours for 12 extra
   terms (median ~75 dry + during camera-hours with gauge rain, of which 6–14 rainy, median 8;
   ~55 with grid rain). Most rain camera-hours fall on a weekend (grid rain: Sat 29 Aug had 828
   `during` camera-hours and 3 dry), and weekend hours have no commute peak, so a model with one
   hourly profile would read the quieter weekend shape as a rain effect.
2. OLS `log_y_adj ~ is_during + C(hour) + C(date)` with HC3 (heteroskedasticity-robust) SE.
   `sensitivity_pct` = (exp(b) − 1) × 100. NaN when fewer than 3 rainy or 3 dry camera-hours, or
   when the regression is rank-deficient.
3. `q_value` = Benjamini–Hochberg FDR over the cameras with a p-value. Read significance only from
   `q_value < 0.05`.

Caveats: the offset is treated as known; HC3 at this sample size is conservative (about 2.5% false
positives at the 0.05 level in a null simulation on the grid-rain design, ~21 parameters on ~55
rows, 600 camera fits), so few significant cameras partly reflects low power; the estimates share
the offset's error, so they are positively correlated and `q_value` is indicative only.
`camera_sensitivity` raises `ValueError` on no dry camera-hours and when the weekend shape is
confounded with a rain phase; the dashboard then shows no per-camera estimates.

**Results (gauge rain):** 100 of 100 cameras have an estimate; 19 have p < 0.05 and 6 have
q < 0.05, all 6 negative; estimates range from −37.8% to +26.0% (median −10.7%). With grid rain it
was 100, 0 and 0. Single-camera values are noisy; the headline is the pooled estimate, not this
table.

## 9. Congestion levels (descriptive)

`analysis/congestion.py::add_congestion`: `congestion` = occupancy ÷ this camera's
95th-percentile occupancy (in-analysis images); level `free` < 0.35 ≤ `busy` < 0.70 ≤ `jammed`.
The thresholds are not validated, and it is a proxy (a full but moving road also scores high):
check the thresholds on sample images before using them in slides. Not speed.

Figure 14 (image shares by gauge phase, unmatched): jammed 22% during rain vs 20% in dry hours
(free / busy / jammed: dry 46.8 / 33.0 / 20.3%, during 45.7 / 32.1 / 22.1%). Unmatched: rain fell
mostly 13–18 h, which is busier anyway; occupancy does not differ once camera, hour and date are
held fixed (section 4).

## 10. Vehicle detection: settings and accuracy

**Settings** (`config/config.yaml` → `detect:`): model `yolo26s.pt`, imgsz 640, conf 0.15, iou 0.7
(passing iou makes YOLO26 run classic NMS), COCO classes person / car / motorcycle / bus / truck
(ids 0, 2, 3, 5, 7), `rider_proxy: true`, batch 32.

**Rider proxy.** On these 352 × 288 frames the rider is often detected as `person` while the bike
is not, so a person box that overlaps no vehicle box (and is not in the top 15% of the frame)
counts as one motorcycle. Persons are never counted otherwise.

**Model choice (2026-12-04).** Scored on 30 sampled frames (12 day, 10 rush hour, 8 night, 19
cameras) whose on-road motorcycles were counted by eye (162; parked bikes not counted).
Count-level scores: per image TP = min(pred, true), FP = extra, FN = missing; recall = ΣTP / Σtrue,
precision = ΣTP / Σpred. Day + rush hour (22 frames, 135 motorcycles):

| Config | Motorcycle recall | Precision |
|---|---|---|
| yolov8n 640, conf 0.25 (first run) | 0.04 | 0.86 |
| yolo26s 640, conf 0.10, no rider proxy | 0.59 | 0.85 |
| **yolo26s 640, conf 0.15, iou 0.7 + rider proxy (used)** | **0.83** | **0.79** |
| yolo26m 640, conf 0.15 + rider proxy | 0.83 | 0.83 (3× slower) |

65+ configs were tried (yolov8 / yolo11 / yolo26, s–l, imgsz 640–1280, conf 0.10–0.25); larger
imgsz made things worse on these frames. Files: `.tmp_agent/model_eval/` (not in git).

**Accuracy for all four classes (production run, 2026-12-06).** Same 30 frames, scored against the
production `detections.parquet` (no new YOLO run; all 30 paths are there) with
`python -m bkk_cctv.detect.count_eval` → `reports/yolo_eval/scores.csv`. mae = mean absolute count
error per image; bias = Σpred / Σtrue (< 1 = YOLO counts fewer than the key).

| Frames | Class | True | Pred | Recall | Precision | mae | Bias |
|---|---|---|---|---|---|---|---|
| day + rush (22) | car | 213 | 157 | 0.69 | 0.93 | 3.55 | 0.74 |
| | motorcycle | 135 | 141 | 0.83 | 0.79 | 2.36 | 1.04 |
| | bus | 6 | 6 | (6 of 6) | (6 of 6) | 0.00 | – |
| | truck | 1 | 15 | (0 of 1) | (0 of 15) | 0.73 | – |
| | car + truck | 214 | 172 | 0.73 | 0.91 | 3.36 | 0.80 |
| | total | 355 | 319 | 0.80 | 0.89 | 4.91 | 0.90 |
| day + rush, frames the key marked ok (11) | car | 65 | 64 | 0.88 | 0.89 | 1.36 | 0.98 |
| | car + truck | 66 | 70 | 0.94 | 0.89 | 1.09 | 1.06 |
| night (8) | car | 62 | 47 | 0.63 | 0.83 | 3.88 | 0.76 |
| | motorcycle | 27 | 10 | 0.19 | 0.50 | 3.38 | 0.37 |
| | bus / truck | 1 / 0 | 0 / 0 | (0 of 1) / – | – | | |
| | total | 90 | 57 | 0.51 | 0.81 | 6.88 | 0.63 |

**How the answer keys were made.** Motorcycles were counted by a person (2026-12-04). Cars, buses
and trucks were counted **by an AI assistant by eye** (2026-12-06), before it looked at any YOLO
output, and are **not verified by a person yet** (the task owner should spot-check them). Car =
cars, pickups, vans, SUVs, taxis; bus = buses and minibuses larger than a van; truck = trucks /
lorries. Vehicles parked off the carriageway and lines of cars parked at the kerb are not counted
(YOLO does count them; this is the main source of difference between the two by-eye counts);
tuk-tuks are not counted. Small far vehicles were often estimated: 17 of 30 frames are marked
`gt_conf_4w = low` (dense, dark, rain or a hazy far end). Key: `reports/yolo_eval/answer_key.csv`
(`counted_by` column). One counter, low-resolution frames: treat all numbers as approximate.

**Reading.** The headline is car recall 0.69 / precision 0.93 on all 22 day + rush frames (bias
0.74): YOLO misses many small far cars in dense, rainy or hazy frames, so dense frames are
under-counted. On the 8–11 easier frames car recall is roughly 0.8–0.9 (0.88 by this key, 0.81 by
an independent recount of the same 11 frames; the "ok" frames were chosen by the same counter, and
4 of the 11 are rush-hour frames). Bus and truck counts are too small for a percentage or a ratio
to mean much: YOLO's bus count equals the key in every day + rush frame, and the key has 1 truck.
YOLO's 15 "trucks" where the key has 1 are probably pickups or vans (COCO's `truck` class includes
pickups; the key counts them as cars), which is why car + truck scores better than car alone. The
motorcycle score reproduces 0.83 / 0.79.

**Agreement between the two counts.** A second AI assistant recounted cars, buses and trucks on the
22 day + rush frames by eye, blind to the key and to YOLO
(`reports/yolo_eval/recount_second_counter.csv`, not verified by a person). Cars: 213 (key) vs 224
(recount); the per-frame counts differ in 13 of 22 frames, sum of absolute differences 25. The
largest differences (e02 24 vs 29, e04 11 vs 15, e27 9 vs 13) are frames where the key left out
cars parked at the kerb or behind an island. Buses 6 vs 5 (1 frame differs), trucks 1 vs 4 (3
frames differ). YOLO car scores against each count (22 frames): recall 0.69 / precision 0.93
(key), 0.67 / 0.95 (recount); on the 8 frames both counters marked ok: 0.88 / 0.93 (key),
0.85 / 0.91 (recount). Numbers from `.tmp_agent/t6/agreement.py` (not in git).

**Detection limits.** Night frames (19:00–06:00, ~14% of images) are unreliable (motorcycle recall
≈ 0.19) and are left out of the analysis (`is_night`). False positives come mostly from pedestrians
on the sidewalk, person + bike boxes of one rider counted twice, and a rider plus a pillion
passenger on an undetected bike counted as 2 bikes. Pedestrians drop in rain, so check rain effects
on cars too. YOLO under-counts dense queues.

## 11. Limitations

1. One week (25–31 Aug 2026, 100 cameras, daylight hours 06:00–18:59); effectively three storm
   afternoons (Sat 29, Sun 30, Mon 31 Aug), little rain in weekday rush hours.
2. "During" starts at one bucket tip (0.5 mm in the hour); 40% of the "during" camera-hours are
   exactly 0.5 mm.
3. The result needs the hour × weekend term and the assumption that the rain effect is the same on
   all days. Without Mon 31 Aug the estimate is −4.3% and that fit's "before" placebo is +1.9%
   (p = 0.03), so it is fragile.
4. The gauge is 0.04–2.86 km from the camera, so still not rain at the lens; rain is hourly. Three
   odd gauges are kept (93, 9, 79; section 1).
5. "After rain" (−6%) is not clear with date clustering.
6. YOLO under-counts dense queues (section 10), and vehicles per image measures how full the frame
   looks, not speed or delay.
7. With 100 per-camera tests, read significance only from `q_value`.

Descriptive for this week and these 100 cameras; not causal and not citywide. Future work:
[README.md](../README.md#limitations-and-future-work).
