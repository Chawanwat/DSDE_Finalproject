# Additional data sources (required task)

Need **3 simple sources** (requests / APIs) **or 1 interactive source** (Playwright).
One module per source. Each exposes `fetch() -> pandas.DataFrame` and saves to
`data/external/<source>.parquet`.

| Module | Source | Status |
|---|---|---|
| `weather.py` | Hourly weather (rain affects traffic) | stub |
| `holidays.py` | Thai public holidays | stub |
| `osm_roads.py` | OpenStreetMap main roads (Overpass API) → the road piece each camera watches, `data/reference/camera_roads.csv` | done |
