# Project — Bangkok CCTV: ฝนตกแล้วรถติดจริงไหม?

2110403 DSDE-CEDT (2026/1) · Final project 15% · **ส่ง อา. 6 ธ.ค. 2026** (MyCourseVille)
อัปเดตล่าสุด: 2026-12-06

เอกสารอื่น: วิธีติดตั้ง/รัน → [README.md](README.md) · โครงสร้างและแต่ละ stage →
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · วิธีวิเคราะห์ ผล และกติกาการเขียนผล →
[docs/METHODS.md](docs/METHODS.md) · ตารางและคอลัมน์ → [docs/data_dictionary.md](docs/data_dictionary.md)

## 1. โจทย์และหัวข้อ
- โจทย์: แปลงภาพ CCTV ของ กทม. (100 กล้อง) → structured data → วิเคราะห์ → BI dashboard → insights
- ต้องมีครบ 4 ส่วน: Data Engineering · Data Science · BI Dashboard · Insights
- Required task: scrape/API ≥ 3 แหล่ง (หรือ 1 แหล่งถ้าต้องใช้ Playwright/Selenium)
- **หัวข้อที่เลือก: "ฝนตกแล้วรถติดจริงไหม"**: วัดจำนวนรถ (YOLO) ก่อน/ระหว่าง/หลังฝน และหาว่ากล้องไหน
  "อ่อนไหวต่อฝน" ที่สุด · Dashboard: timeline ฝนซ้อนจำนวนรถ, rain sensitivity รายกล้องบนแผนที่

## 2. ข้อเท็จจริงของ dataset (ตรวจจากไฟล์จริงแล้ว)
| | |
|---|---|
| จำนวนภาพ | 61,319 ภาพ, 100 กล้อง (ไม่ใช่ ~62k ตามที่ประมาณไว้) |
| ช่วงเวลา | 25–31 ส.ค. 2026 (7 วัน), 06:00–21:01 เท่านั้น: **ไม่มีภาพกลางคืน** |
| ความถี่ | ทุก ~10 นาทีต่อกล้อง (median 10.0 นาที, มีช่องว่างยาวสุด ~12 ชม.) |
| วันที่ภาพน้อยผิดปกติ | 27 ส.ค. (7,438 ภาพ เทียบกับ ~9,000 วันอื่น); 06:00–08:59 ของวันนั้นแทบไม่มีภาพที่ใช้ได้ (102 จาก ~1,800 ที่ควรมี, ทุกกล้อง) |
| โครงสร้างไฟล์ | `cctv_images/<camera_id>/<camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg` |
| เวลาในชื่อไฟล์ | เวลาท้องถิ่น Asia/Bangkok |
| ฝน (Open-Meteo grid) | ฝนตกทุกวัน, 27–31 ส.ค. ตกหนักกว่า 25–26 ส.ค. ชัดเจน |
| ฝน (มาตรวัดฝน กทม.) | ชั่วโมงฝน 97% อยู่ในพายุ 3 บ่าย: ส. 29, อา. 30, จ. 31 ส.ค. (ตัวเลขใน METHODS §4) |
| วันหยุดในช่วงนี้ | ไม่มีวันหยุดราชการ (มีแค่ weekday vs weekend: 29–30 ส.ค. เป็นเสาร์–อาทิตย์) |

## 3. สถานะงาน
| # | งาน | สถานะ | รายละเอียด |
|---|---|---|---|
| 0 | Schema contract (`schemas.py` + `docs/data_dictionary.md`) | ✅ | data_dictionary |
| – | Download, manifest, quality checks | ✅ รันครบ 61k ภาพ: usable 60,168 | ARCHITECTURE §4.1–4.2 |
| 1 | YOLO detection | ✅ 2026-12-04: `detections.parquet` 60,168 แถว, yolo26s + rider proxy, ~1.9 ชม. (Mac M4 CPU); ความแม่นยำ: มอไซค์ recall 0.83, รถยนต์ recall 0.69 / precision 0.93 (คำตอบรถสี่ล้อนับโดย AI ยังไม่มีคนตรวจ) | ARCHITECTURE §4.3, METHODS §10 |
| 1 | Data prep (`analysis/data_prep.py`) | ✅ `in_analysis` 51,398 ภาพ, รูป 03–05 | ARCHITECTURE §4.5 |
| 2 | Scrapers: weather (Open-Meteo), holidays (Google Calendar), osm_roads (OpenStreetMap), bma_rain (มาตรวัดฝน กทม., ใช้ 33 มาตร ห่างกล้อง median 0.86 km) | ✅ | ARCHITECTURE §4.4, METHODS §1 |
| 3 | build_features (ตาราง grid + `--rain gauge`) | ✅ | ARCHITECTURE §4.5 |
| 4 | Rain analysis (notebook 04) | ✅ ฝนจากมาตรวัด, CI แบบ cluster ตามวัน (t(6)); `camera_sensitivity.parquet` + รูป 10–16 | METHODS |
| 5 | Dashboard บนข้อมูลจริง | ✅ 3 หน้า, ภาพหน้าจอ `reports/figures/20`–`24` (2026-12-06, 1920×1080) | ARCHITECTURE §4.7 |
| 6 | Presentation | ⬜ ดู §6 | ARCHITECTURE §4.9 |

**ผลโดยย่อ (ใช้ถ้อยคำตาม METHODS §7):** ในชั่วโมงที่มาตรวัดฝนใกล้กล้องวัดฝนได้ กล้องนับรถต่อภาพได้น้อยกว่า
ชั่วโมงเดียวกันของวันอื่นประมาณ 10% (95% CI ประมาณ −17 ถึง −3; ฝนมาเป็นพายุ 3 บ่าย) · ถ้าเทียบกล้องกับกล้อง
ในชั่วโมงเดียวกัน ไม่เห็นความต่างชัด (−2%, CI −6 ถึง +1) เพราะตอนพายุแทบทุกกล้องเปียก · ลดมากสุดในคลาส
มอไซค์ (~−17%) ซึ่งนับคนที่ไม่มีรถด้วย (rider proxy) · จำนวนรถต่อภาพไม่ใช่ความเร็ว: **ห้ามสรุปว่า "ฝนทำให้รถ
น้อยลง/โล่งขึ้น"**

## 4. แหล่งข้อมูลภายนอก (Required task)
| # | แหล่ง | วิธี | Output |
|---|---|---|---|
| 1 | Open-Meteo Historical | `archive-api.open-meteo.com/v1/archive` (ไม่ต้องใช้ key) ส่ง lat/lon หลายจุดในครั้งเดียวได้ | `data/external/weather.parquet` ฝน/อุณหภูมิ/เมฆ รายชั่วโมงต่อกล้อง |
| 2 | Google Calendar "Holidays in Thailand" | iCal feed (Nager.Date ไม่มีข้อมูลไทย: HTTP 204) | `data/external/holidays.parquet` (0 แถวในช่วงข้อมูล) |
| 3 | OpenStreetMap (Overpass API) | `overpass-api.de/api/interpreter` (ไม่ต้องใช้ key) ถนน trunk/primary/secondary/tertiary รอบกล้อง | `data/reference/camera_roads.csv` (เส้นถนนสีในแผนที่ Traffic vs normal) |
| 4 | มาตรวัดฝน กทม. (สำนักการระบายน้ำ) | ฟอร์มค้นหา `weather.bangkok.go.th/rain/RainHistory` (ไม่มี API/key) | `data/external/weather_gauge.parquet` (ฝนหลักของการวิเคราะห์) |

## 5. การตัดสินใจที่ยังมีผล
- **ฝนหลัก = มาตรวัดฝน กทม. ที่ใกล้กล้องที่สุด** (2026-12-05, หลัง review); Open-Meteo grid (~10 km,
  กล้อง 100 ตัวตกอยู่ใน 9 ช่อง) เก็บไว้เทียบเท่านั้น และในสไลด์ต้องเรียกว่าฝน "ระดับพื้นที่" (เหตุผล: METHODS §1)
- **Headline ใช้ SE cluster ตามวัน** (7 clusters, t(6)); cluster แบบ cell×date แสดงเทียบเท่านั้น (มองโลกในแง่ดีเกินไป)
- **ตัดภาพกลางคืนออก** (`is_night`: ชม. ≥ 19 หรือ < 6) เพราะ detector นับกลางคืนไม่น่าเชื่อถือ
- **วันหยุด:** `holidays.parquet` มี 0 แถว (`is_holiday` = False ทุกแถว) จึงใช้ `is_weekend` อย่างเดียว
  (ยังนับเป็นแหล่งข้อมูลภายนอก); ต้องมีไฟล์นี้ก่อนรัน `build_features`
- **Traffy Fondue / flood hotspots ตัดออก** (2026-12-04) ใช้ OpenStreetMap เป็นแหล่งที่ 3 แทน ไม่ต้องทำ
  `source3.py` · หมายเหตุถ้าจะกลับมาใช้: `publicapi.traffy.in.th/share/teamchadchart/search`
  filter ตามวันที่ได้ (25–31 ส.ค. มี 7,329 เรื่อง) แต่ filter ตามประเภทไม่ได้ ต้องกรองจาก `description`
  (คำว่า "น้ำท่วม" ~2.5%)
- **Wet-road classifier (ไอเดียจากคำเตือนของอาจารย์เรื่องถนนเปียกสะท้อนแสง) ไม่ได้ทำ**; ใช้การตรวจภาพด้วยตาแทน
  (ถนนเปียก 44/48 ภาพที่ฝน ≥ 2 mm/h, METHODS §6)
- **Kafka ตัดออก 2026-12-06:** pipeline เป็น batch ผ่านไฟล์ Parquet + Prefect ไม่มีส่วนไหนใช้
- `schemas.py` + `docs/data_dictionary.md` แก้ได้คนเดียว ถ้าใครต้องเพิ่มคอลัมน์ให้แจ้งก่อน และแก้สองไฟล์ใน commit เดียวกัน

## 6. TODO / Deliverables
- [x] Architecture diagram (`reports/figures/01_architecture.png`, สร้างจาก `01_architecture.py`, 2026-12-06)
- [ ] `02_data_overview.png` (แผนที่กล้องและจำนวนภาพ)
- [ ] Slides PDF (`reports/slides/<team>_slides.pdf`, 16:9) ใช้ถ้อยคำตาม METHODS §7
- [ ] วิดีโอ 15 นาที (YouTube unlisted)
- [ ] Drive folder (anyone-with-link) และโพสต์ Discord `#project-showroom`
- [ ] ใส่ลิงก์สไลด์/วิดีโอใน README
- [ ] (ควรทำ) ให้คนตรวจคำตอบรถสี่ล้อใน `reports/yolo_eval/answer_key.csv` ที่ AI นับ (METHODS §10)
