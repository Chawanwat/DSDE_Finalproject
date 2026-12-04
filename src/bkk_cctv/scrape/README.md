# Task 2 — Weather + Holidays scrapers (additional data sources)

The course needs **3 simple sources** (requests / APIs) **or 1 interactive source** (Playwright).
One module per source; each exposes `fetch() -> pandas.DataFrame` and saves to `data/external/`.
Column contracts: `WEATHER`, `HOLIDAYS` in `bkk_cctv/schemas.py` (single source of truth) and
[`docs/data_dictionary.md`](../../../docs/data_dictionary.md). Task split: `project.md` §7.

| Module | Source | Output | Status |
|---|---|---|---|
| `weather.py` | Open-Meteo archive `archive-api.open-meteo.com/v1/archive` (no key; many lat/lon in one call) | `data/external/weather.parquet` | done (16,800 rows) |
| `holidays.py` | Google Calendar "Holidays in Thailand" iCal (Nager.Date has no Thai data: HTTP 204) | `data/external/holidays.parquet` | done (0 rows: no holiday 25–31 Aug) |
| `osm_roads.py` | OpenStreetMap main roads (Overpass API) → the road piece each camera watches | `data/reference/camera_roads.csv` | done |

| | From / to | File | Format |
|---|---|---|---|
| **Receives** | given | `data/reference/cctv_info.csv` | `camera_id` (int in the csv → cast to str), `latitude`, `longitude` (WGS84) |
| **Hands over** | Task 3 (build_features) | `weather.parquet`, `holidays.parquet` | `WEATHER`, `HOLIDAYS` (below) |

Never read or copy `cctv_info.csv`'s `ip_address` column.

## `weather.parquet` (`WEATHER`)
One row = one camera × one hour. Key: (`camera_id`, `time`) unique.
Coverage: all 100 cameras × every hour from 2026-08-25 00:00 to 2026-08-31 23:00 (168 h) = 16,800 rows.

| Column | dtype | Unit / allowed values | Example |
|---|---|---|---|
| camera_id | str | as in `cctv_info.csv` | `"1028"` |
| time | datetime64, tz Asia/Bangkok | **start** of the hour (rain_mm covers that hour; temperature / cloud are at that moment) | `2026-08-27 15:00:00+07:00` |
| rain_mm | float | mm of rain in that hour (Open-Meteo `precipitation`), ≥ 0 | `3.2` |
| temperature_c | float | °C at 2 m | `29.4` |
| cloud_cover_pct | float | 0–100 | `87.0` |

Timezone: ask Open-Meteo for `timezone=Asia/Bangkok` (or convert from UTC), then
`tz_localize("Asia/Bangkok")`. Task 3 joins on `captured_at.dt.floor("h") == time`, so `time` is the
hour start. The shift is **per column**:
- `precipitation` is a sum stamped at the **end** of the hour (value at 16:00 = rain 15:00–16:00):
  shift only this column back 1 h, e.g. `df["rain_mm"] = df.groupby("camera_id")["precipitation"].shift(-1)`
  (rows sorted by camera, time). Rain at 31 Aug 23:00 is stamped 1 Sep 00:00, so request
  `end_date=2026-09-01` and drop the rows after 31 Aug 23:00 after shifting.
- `temperature_2m` and `cloud_cover` are instantaneous values at the stamp: **no shift**.

Open-Meteo is a ~10 km grid, so many cameras share one cell: call it rain "in the area", not at the camera.

## `holidays.parquet` (`HOLIDAYS`)
One row = one Thai public holiday **from 2026-08-25 to 2026-08-31** (the data week only; drop the
rest of the calendar). Key: `date` unique. No holiday is expected in that week, so the table is
probably **empty** (0 rows): still write the file with both columns (`date` as `datetime64[ns]`).

| Column | dtype | Unit / allowed values | Example (format only: 12 Aug is outside the week, so it is dropped) |
|---|---|---|---|
| date | datetime64 (midnight, no tz) | local Bangkok date, 2026-08-25 … 2026-08-31 | `2026-08-12` |
| name | str | holiday name, English if available | `"Mother's Day"` |

`date` is a calendar date, so it is the **one exception** to the tz-aware rule: write it naive
(`pd.to_datetime(dates)`, no `tz_localize`). Task 3 joins it like this (merging naive with tz-aware
raises; worse, a tz-aware `date` makes this `isin` silently return all False, so the done check asserts naive):
```python
f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(holidays["date"])
```

## Done check
```python
import pandas as pd
from bkk_cctv.schemas import HOLIDAYS, WEATHER, check_columns

w = pd.read_parquet("data/external/weather.parquet")
check_columns(w, WEATHER, "weather")
assert w["camera_id"].map(type).eq(str).all() and w["camera_id"].nunique() == 100
assert str(w["time"].dt.tz) == "Asia/Bangkok" and (w["time"] == w["time"].dt.floor("h")).all()
assert not w.duplicated(["camera_id", "time"]).any() and (w["rain_mm"] >= 0).all()
# coverage: 100 cameras x 168 hours, 2026-08-25 00:00 ... 2026-08-31 23:00 (a missing hour becomes "dry" in task 3)
assert len(w) == 16_800
assert w["time"].min() == pd.Timestamp("2026-08-25 00:00", tz="Asia/Bangkok")
assert w["time"].max() == pd.Timestamp("2026-08-31 23:00", tz="Asia/Bangkok")
assert w.groupby("camera_id")["time"].nunique().eq(168).all()

h = pd.read_parquet("data/external/holidays.parquet")
check_columns(h, HOLIDAYS, "holidays")   # passes on an empty table too
assert h["date"].dt.tz is None                          # naive calendar date (also fails if not datetime64)
assert (h["date"] == h["date"].dt.normalize()).all()    # midnight
assert h["date"].between("2026-08-25", "2026-08-31").all() and h["date"].is_unique
```
