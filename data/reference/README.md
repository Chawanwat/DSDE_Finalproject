Static lookup tables that rarely change and are small enough to commit.

- `cctv_info.csv`: downloaded together with the images by
  `python -m bkk_cctv.ingest.download_images`. One row per camera, with columns
  `camera_id, location, location_detail, location_en, location_detail_en,
  latitude, longitude, ip_address, image_count`.
  `camera_id` is an int here; cast it to str before joining with other tables.
- `camera_roads.csv`: made by `python -m bkk_cctv.scrape.osm_roads` from OpenStreetMap
  (committed because rebuilding needs the Overpass download). One row per point along the
  road a camera watches; key (`camera_id`, `part`, `seq`). Read `camera_id` as str.
  Columns: `docs/data_dictionary.md` → camera_roads.
