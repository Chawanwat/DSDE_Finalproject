# Project — Bangkok CCTV: ฝนตกแล้วรถติดจริงไหม?

2110403 DSDE-CEDT (2026/1) · Final project 15% · **ส่ง อา. 6 ธ.ค. 2026** (MyCourseVille)
อัปเดตล่าสุด: 2026-12-04

## 1. โจทย์และหัวข้อ
- โจทย์: แปลงภาพ CCTV ของ กทม. (100 กล้อง) → structured data → วิเคราะห์ → BI dashboard → insights
- ต้องมีครบ 4 ส่วน: Data Engineering · Data Science · BI Dashboard · Insights
- Required task: scrape/API ≥ 3 แหล่ง (หรือ 1 แหล่งถ้าต้องใช้ Playwright/Selenium)
- **หัวข้อที่เลือก: "ฝนตกแล้วรถติดจริงไหม"**
  - วัดความหนาแน่นรถ (YOLO) ก่อน/ระหว่าง/หลังฝน และหาว่ากล้องไหน "อ่อนไหวต่อฝน" ที่สุด
  - จุดยากที่อาจารย์เตือน (ถนนเปียกสะท้อนแสง) → ใช้เป็น feature: train classifier เล็กๆ แยกถนนเปียก/แห้ง
  - Dashboard: timeline ฝนซ้อนความหนาแน่นรถ, rain sensitivity score รายกล้องบนแผนที่, กล้องใกล้จุดน้ำท่วมซ้ำซาก

## 2. ข้อเท็จจริงของ dataset (ตรวจจากไฟล์จริงแล้ว)
| | |
|---|---|
| จำนวนภาพ | 61,319 ภาพ, 100 กล้อง (ไม่ใช่ ~62k ตามที่ประมาณไว้) |
| ช่วงเวลา | 25–31 ส.ค. 2026 (7 วัน), ประมาณ 06:00–21:00 เท่านั้น — **ไม่มีภาพกลางคืน** |
| ความถี่ | ทุก ~10 นาทีต่อกล้อง (median 10.0 นาที, มีช่องว่างยาวสุด ~12 ชม.) |
| วันที่ภาพน้อยผิดปกติ | 27 ส.ค. (7,438 ภาพ เทียบกับ ~9,000 วันอื่น) |
| โครงสร้างไฟล์ | `cctv_images/<camera_id>/<camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg` |
| เวลาในชื่อไฟล์ | เวลาท้องถิ่น Asia/Bangkok |
| ฝน (Open-Meteo) | ฝนตกทุกวัน, 27–31 ส.ค. ตกหนักกว่า 25–26 ส.ค. ชัดเจน → มี contrast พอให้วิเคราะห์ |
| วันหยุดในช่วงนี้ | ไม่มีวันหยุดราชการ (มีแค่ weekday vs weekend: 29–30 ส.ค. เป็นเสาร์–อาทิตย์) |

## 3. Pipeline / สถาปัตยกรรม
ดูรายละเอียดใน `docs/ARCHITECTURE.md` — แต่ละ stage อ่าน/เขียน Parquet ใน `data/`, ต่อกันด้วย Prefect

```
download → manifest → quality → YOLO detect → features ← scrape (weather, holidays)
                                                  ↓          osm_roads → camera_roads.csv
                                                  ↓
                                         dashboard (Streamlit)
```

| Stage | ไฟล์ | สถานะ |
|---|---|---|
| Download | `ingest/download_images.py` | ✅ ใช้ได้กับ Drive จริง (ดาวน์โหลด+แตกไฟล์สำเร็จ) |
| Manifest | `ingest/build_manifest.py` | ✅ แก้ parser ให้ตรงชื่อไฟล์จริง + tz Asia/Bangkok แล้ว |
| Quality | `clean/quality_checks.py` | ✅ รันกับภาพจริงครบ 61k แล้ว (39 วินาที, parallel): usable 60,168 · blurry 546 · frozen 624 · dark 0 |
| Detection | `detect/vehicle_detection.py` | ✅ รันครบแล้ว 2026-12-04: `detections.parquet` 60,168 แถว 100 กล้อง, yolo26s + rider proxy (recall มอไซค์กลางวัน 0.83 จาก 0.04 ของ yolov8n), รันจริง 0.114 วิ/ภาพ (Mac M4 CPU) → ~1.9 ชม.; checkpoint รายกล้อง, `--shard`/`--merge` แบ่งเครื่องได้ (ดู `src/bkk_cctv/detect/README.md`) |
| Data prep | `analysis/data_prep.py` | ✅ `data/interim/prep_flags.parquet` (flag กลางคืน / ชั่วโมงภาพไม่ครบ / dusk / กล้องค้าง / outlier) → `in_analysis` 51,398 ภาพ + `reports/data_prep/summary.md` + รูป `reports/figures/03–05` |
| Features | `analysis/build_features.py` | ✅ (PR #2) join ผลตรวจจับ + ฝนรายชั่วโมง (`rain_phase`) + วันหยุด + prep flags → `traffic_features.parquet` (ต้องมี weather/holidays parquet ก่อน); error ถ้า join ฝนพังหรือ prep_flags เก่า |
| Weather | `scrape/weather.py` | ✅ Open-Meteo archive → `data/external/weather.parquet` 16,800 แถว (100 กล้อง × 168 ชม.) ตกอยู่ใน grid ~9 ช่อง; ฝนเฉลี่ยต่อวัน 2.4–21.1 mm (หนักสุด 29 ส.ค.) |
| Holidays | `scrape/holidays.py` | ✅ Google Calendar iCal (256 วันหยุดราชการ 2021–2031) → `holidays.parquet` 0 แถว: ไม่มีวันหยุดใน 25–31 ส.ค. |
| Source 3 | `scrape/osm_roads.py` | ✅ OpenStreetMap (Overpass) → ถนนที่แต่ละกล้องมอง `data/reference/camera_roads.csv` (100/100 กล้อง) |
| Dashboard | `dashboard/` (ดู `dashboard/README.md`) | ✅ 3 หน้า (Overview, Rain impact, Image explorer) รันบนข้อมูลจริง (`traffic_features`, `camera_sensitivity`) · ใช้ mock เฉพาะตอนไม่มีไฟล์ตาม schema |
| Kafka | `stream/kafka_io.py` | ✅ smoke test ผ่านใน Docker · ⚪ ยังไม่ได้ตัดสินใจว่าจะใช้ทำอะไร |

## 4. ผลการ check code และการแก้ bug (2026-11-24)
**ตรวจแล้ว:** `pytest` 11 passed (ทั้งบน host และใน Docker) · `ruff check` clean · `docker compose build` สำเร็จ (arm64) · Kafka smoke test ผ่าน

| # | Bug | สถานะ |
|---|---|---|
| 1 | parser อ่านชื่อไฟล์จริงไม่ได้ → `captured_at` เป็น NaT ทั้งหมด และไม่มี timezone | ✅ แก้แล้ว: อ่านเวลาจาก `_YYYYMMDD_HHMMSS` ตัวท้าย เป็น Asia/Bangkok, ตัดแถวที่ parse ไม่ได้พร้อม warning + unit test |
| 2 | **frozen-frame check ผิด**: กล้องตั้งนิ่ง เฟรมจริงห่างกัน 10 นาทีมี pHash distance 0–2 บ่อยมาก → ถ้าใช้ distance ≤ 2 จะทิ้งเฟรมดีไป ~10% (ส่วนใหญ่เป็นเฟรมรถน้อย ทำให้ค่าเฉลี่ยรถสูงเกินจริง) | ✅ แก้แล้ว: เทียบ mean pixel diff ของ thumbnail 16×16 กับเฟรมก่อนหน้า (`dup_max_pixel_diff: 1.0`) → flag 624 เฟรม (1%) กระจุกในบางกล้อง เช่น 150, 938, 939 |
| 3 | quality checks รันทีละภาพ (ช้า) และ import OpenCV ตอนโหลด module (CI import ไม่ได้) | ✅ แก้แล้ว: ProcessPoolExecutor (`clean.workers`), import หนักย้ายเข้าในฟังก์ชัน |
| 4 | `schemas.CAMERAS` ไม่ตรงกับ `cctv_info.csv` และเอกสารอ้าง `cameras.csv` ที่ไม่มีอยู่ | ✅ แก้แล้ว (schemas, data_dictionary, ARCHITECTURE, reference README) |
| 5 | `download_images` ลบ zip ที่ผู้ใช้ดาวน์โหลดเอง (workaround gdown quota) | ✅ แก้แล้ว: ลบเฉพาะ zip ที่ดาวน์โหลดในรอบนั้น |
| 6 | `st.plotly_chart(width="stretch")` แต่ requirements ระบุ Streamlit `>=1.35` | ✅ แก้แล้ว: `streamlit>=1.50` |
| 7 | `container_name` ตายตัวใน docker-compose → รันสองโฟลเดอร์ (main + worktree) พร้อมกันไม่ได้ | ✅ แก้แล้ว: ลบ `container_name` ออก (port 9092/8501/8888/8080 ยังชนกันถ้ารันพร้อมกัน) |
| 8 | โค้ดใน handoff (`to_rel`, `.extract_complete` ฯลฯ) ยังไม่ได้ commit ใน main | ✅ commit ใน main แล้ว (`b38ea19`; bug fixes #1–#7 อยู่ใน `afddd0b`) |

ข้อสังเกตที่ยังไม่ได้แก้ (ไม่ใช่ bug ของโค้ด):
- มี JPEG 2 ไฟล์ที่ถูกตัดท้าย ("Premature end of JPEG file") — ยังอ่านได้แต่ภาพส่วนล่างอาจเป็นสีเทา
- ไม่มีภาพมืดเลย (ข้อมูลมีแค่ 06–21 น.) → threshold `min_brightness` ยังไม่ได้ทดสอบจริง

## 5. แหล่งข้อมูลภายนอก (Required task)
| # | แหล่ง | วิธี | Output |
|---|---|---|---|
| 1 | Open-Meteo Historical | `archive-api.open-meteo.com/v1/archive` (ไม่ต้องใช้ key) — ทดสอบแล้วใช้ได้, ส่ง lat/lon หลายจุดในครั้งเดียวได้ | ✅ `data/external/weather.parquet` ฝน/อุณหภูมิ/เมฆ รายชั่วโมงต่อกล้อง |
| 2 | Google Calendar "Holidays in Thailand" | iCal feed (Nager.Date ไม่มีข้อมูลไทย: HTTP 204) | ✅ `data/external/holidays.parquet` (0 แถวในช่วงข้อมูล) |
| 3 | OpenStreetMap (Overpass API) | `overpass-api.de/api/interpreter` (ไม่ต้องใช้ key) — ถนน trunk/primary/secondary/tertiary รอบกล้อง | ✅ `data/reference/camera_roads.csv` (ใช้วาดเส้นถนนสีในแผนที่ Traffic vs normal) |

หมายเหตุ (ถ้าจะกลับมาใช้ Traffy ในอนาคต): `publicapi.traffy.in.th/share/teamchadchart/search` filter ตามวันที่ใช้ได้ (25–31 ส.ค. มี 7,329 เรื่อง) แต่ filter ตามประเภทไม่ได้ → ต้องกรองจาก `description` (คำว่า "น้ำท่วม" ~2.5%)

## 6. แผนการวิเคราะห์ (Data Science)
1. Join: detections + กล้อง (lat/lon) + ฝนรายชั่วโมง (floor `captured_at` เป็นชั่วโมง) + weekday/weekend
2. Features ฝน: `rain_mm` ชั่วโมงนั้น, ฝนสะสม 1/3 ชม.ก่อนหน้า, `is_raining`, ช่วง before/during/after
3. Baseline ต่อกล้อง × ชั่วโมง × weekday เพื่อตัดผลของ rush hour ออก → วัด % เปลี่ยนแปลงเมื่อฝนตก
4. **Rain sensitivity score** รายกล้อง = ผลต่างความหนาแน่นรถ (ฝน − ไม่ฝน) เทียบ baseline, ทดสอบ significance
5. (Optional) Wet-road classifier จากภาพ — ใช้ label จากฝนจริงเป็น weak label
6. (ตัดออก 2026-12-04) Traffy Fondue / flood hotspots — ใช้ OpenStreetMap เป็นแหล่งที่ 3 แทน; ใส่เป็น "งานต่อในอนาคต" ในสไลด์

## 7. แบ่งงาน (2026-12-04, ส่ง 6 ธ.ค.)

**ก่อนแจกงาน (งาน 0):** commit งานที่ค้างอยู่ทั้งหมดก่อน (occupancy, dashboard, OSM roads, การลบ flood) ทุกคนจะได้แยก branch จากโค้ดเวอร์ชันเดียวกัน และสัญญาคอลัมน์ `WEATHER` / `HOLIDAYS` (ร่างใส่ใน `schemas.py` แล้ว 2026-12-04 ตรวจ/ปรับให้เสร็จในครั้งเดียว) หลังจากนั้นล็อก `schemas.py` + `docs/data_dictionary.md` ให้แก้ได้คนเดียว ถ้าใครต้องเพิ่มคอลัมน์ให้แจ้งก่อน

| # | งาน | ใช้ข้อมูลอะไร (มีแล้ววันนี้) | ต้องได้ output อะไร | ไฟล์ที่แก้ (ไม่ซ้ำคนอื่น) |
|---|---|---|---|---|
| 1 | **YOLO detection** ✅ เสร็จ 2026-12-04: รันทั้งชุด 60,168 ภาพ (yolo26s, Mac M4 CPU ~1.9 ชม.) มี checkpoint รายกล้อง (รันซ้ำ = ทำต่อ) และแบ่งเครื่องได้ด้วย `--shard i/n` แล้วรวมด้วย `--merge` วิธีอยู่ใน `src/bkk_cctv/detect/README.md` | `data/interim/quality.parquet` | `data/processed/detections.parquet` ตาม `DETECTIONS` (รวม `occupancy`) | `src/bkk_cctv/detect/` |
| 2 | **Weather + Holidays scrapers**: ฝนรายชั่วโมงจาก Open-Meteo archive ตามพิกัดกล้อง 100 ตัว ช่วง 25–31 ส.ค. + วันหยุดจาก Google Calendar iCal (Nager ไม่มีข้อมูลไทย) เก็บเฉพาะวันหยุดในช่วง 25–31 ส.ค. (น่าจะได้ 0 แถว) | `cctv_info.csv` (lat/lon) | `data/external/weather.parquet` ตาม `WEATHER`, `data/external/holidays.parquet` ตาม `HOLIDAYS` | `scrape/weather.py`, `scrape/holidays.py` |
| 3 | **build_features**: join ผลตรวจจับ + กล้อง + ฝน + วันหยุด แล้วคำนวณ `is_weekend`, `is_raining`, `rain_phase` เขียน unit test ด้วยข้อมูลปลอมชุดเล็กตามชื่อคอลัมน์ที่ตกลงกัน | ข้อมูลทดสอบที่สร้างเองตาม `DETECTIONS` + `WEATHER` | `data/processed/traffic_features.parquet` ตาม `DASHBOARD_FEATURES` | `analysis/build_features.py`, `tests/unit/test_features.py` (ต้องสร้างใหม่) |
| 4 | **Rain sensitivity analysis**: ย้าย `camera_sensitivity` จาก `dashboard/core/mock.py` ไปเป็นโมดูลจริง แล้วทำ notebook: โมเดล fixed effects ระดับ camera-hour `log1p(y) ~ rain phase + camera×hour + hour×weekend + date` (SE cluster ตาม rain cell × date) แยกก่อน/ระหว่าง/หลังฝน, ค่ารายกล้อง (exploratory, HC3 + FDR Benjamini–Hochberg), congestion จาก occupancy (ใช้ `congestion.py` ที่มีอยู่แล้ว) | `mock.mock_features()` (คอลัมน์เดียวกับของจริง) | `data/processed/camera_sensitivity.parquet` ตาม `CAMERA_SENSITIVITY` + กราฟใน `reports/figures/` | `analysis/rain_sensitivity.py`, `notebooks/`, `tests/unit/test_rain_sensitivity.py` |
| 5 | **Dashboard ต่อข้อมูลจริง**: พอไฟล์จากงาน 1/3/4 ออกมา ตรวจว่าทุกหน้าโหลดของจริง (ไม่มี badge "Mock data") แผนที่ถนนสี/hex เขตถูกต้อง แล้วเก็บภาพหน้าจอให้สไลด์ | dashboard ตอนนี้ (mock) + `camera_roads.csv` (มีแล้ว) | dashboard ที่ใช้ข้อมูลจริง + ภาพหน้าจอใน `reports/figures/` | `dashboard/` |
| 6 | **Presentation**: สไลด์, architecture diagram, สคริปต์และวิดีโอ 15 นาที, โฟลเดอร์ Drive, โพสต์ Discord, README สุดท้าย | dashboard (ภาพหน้าจอใช้ mock วางไว้ก่อน แล้วเปลี่ยนเป็นของจริงจากงาน 5) + `docs/ARCHITECTURE.md` | สไลด์ PDF + วิดีโอ | `reports/`, `README.md`, `docs/ARCHITECTURE.md` |

README ของแต่ละงาน (รับอะไร / ส่งอะไร / format / วิธีเช็คว่าเสร็จ): งาน 0 → `docs/data_dictionary.md` · งาน 1 → `src/bkk_cctv/detect/README.md` · งาน 2 → `src/bkk_cctv/scrape/README.md` · งาน 3 → `src/bkk_cctv/analysis/README.md` · งาน 4 → `src/bkk_cctv/analysis/README.md` + `notebooks/README.md` · งาน 5 → `dashboard/README.md` · งาน 6 → `reports/README.md`

ลำดับที่ต้องรอกัน: 1 + 2 → 3 → 4 → 5 → 6 แต่ทุกงานเริ่มได้ทันทีด้วยข้อมูลปลอม/mock ที่คอลัมน์ตรงกับ `schemas.py`

หมายเหตุ:
- ฝนจาก Open-Meteo เป็น grid ช่องละประมาณ 10 km กล้อง 100 ตัวจึงตกอยู่ในไม่กี่ช่อง ในสไลด์ให้บอกว่าเป็นฝน "ระดับพื้นที่" ไม่ใช่ค่าตรงจุดกล้อง
- `holidays.parquet` เก็บเฉพาะวันหยุดช่วง 25–31 ส.ค. คาดว่าไม่มีวันหยุดราชการ ถ้าไม่มีจริงไฟล์จะว่าง (0 แถว แต่มีคอลัมน์ครบ) ให้ใช้ `is_weekend` อย่างเดียวและเขียนเหตุผลไว้ (ยังนับเป็นแหล่งข้อมูลภายนอกได้)
- Traffy / flood hotspots ตัดออกแล้ว (ดู §6 ข้อ 6) ไม่ต้องทำ `source3.py`

## 8. TODO (เรียงตามความสำคัญ)
- [x] Commit โค้ดที่ค้างอยู่ + bug fixes (`b38ea19`, `afddd0b`)

- [x] `build_features.py`: join กล้อง + weather + holidays, แก้ `schemas.py` + `data_dictionary.md` พร้อมกัน
- [x] `osm_roads.py`: OpenStreetMap roads (แหล่งที่ 3, แทน Traffy)
- [x] Notebook วิเคราะห์ rain sensitivity
- [x] Dashboard mock (2026-12-03, ปรับ 2026-12-04): timeline ฝน vs รถ, heatmap, Traffic vs normal (เส้นถนนสี), Rain sensitivity (hex เขต / กล้อง); ตัด flood hotspots ออก
- [x] Dashboard: ต่อข้อมูลจริง (ต้องมี `traffic_features`, `camera_sensitivity` ตาม `schemas.py`)
- [ ] ภาพหน้าจอ dashboard สำหรับสไลด์ `reports/figures/2x_dashboard_*.png` (ยังไม่มีไฟล์; วิธีถ่ายดู `reports/README.md`)
- [ ] ตัดสินใจเรื่อง Kafka (replay stream หรือเก็บไว้เป็น infra)
- [ ] Deliverables: architecture diagram, slides PDF, วิดีโอ 15 นาที (YouTube unlisted), Drive folder (anyone-with-link), โพสต์ Discord `#project-showroom`

## 9. คำสั่งที่ใช้บ่อย
```bash
cp .env.example .env
docker compose build && docker compose up -d          # Kafka, Kafka UI :8080, dashboard :8501, Jupyter :8888
docker compose --profile data up dataset              # ดาวน์โหลด + แตก dataset
docker compose run --rm app pytest
python -m bkk_cctv.ingest.build_manifest
python -m bkk_cctv.clean.quality_checks               # ~40 วินาทีสำหรับ 61k ภาพ
python -m bkk_cctv.detect.vehicle_detection           # ~1.9 ชม. (Mac M4 CPU)
python -m bkk_cctv.analysis.data_prep                 # หลัง detection ทุกครั้ง
python -m bkk_cctv.scrape.weather && python -m bkk_cctv.scrape.holidays   # ต้องใช้เน็ต
python -m bkk_cctv.analysis.build_features
docker compose --profile pipeline up pipeline
```
