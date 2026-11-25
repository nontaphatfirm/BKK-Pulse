# BKK-Pulse — End-to-End Team Pipeline Guide, Product Insights & AI Brainstorming Prompt

> **Purpose:** Reference & planning note (independent from active CV code) documenting:
> 1. Every step the team built from **Step 0 (Clean Data)** through **Step 6 (BI Dashboard)**
> 2. Official definitions of the **4 canonical vehicle classes + PCU**
> 3. **6 Core Insights** already planned vs **5 High-Impact Additional Insights**
> 4. Ready-to-copy **Brainstorming Prompt** for external AI ideation

---

## 1. End-to-End Steps ที่ทีมทำทั้งหมด (ตั้งแต่ขั้น 0 Clean Data → ขั้น 6 Dashboard)

| ขั้นตอน | โมดูล & ผู้รับผิดชอบ | สิ่งที่ทำจริงในโค้ด | ผลลัพธ์ (Canonical Output) | สถานะ |
| :---: | :--- | :--- | :--- | :---: |
| **Step 0** | **`00_data_cleaning_and_qa`**<br/>*(ทั้งทีม 6 คน แบ่งตรวจ 6 Batches)* | 1. ตรวจภาพดิบ **61,319 รูป** (100 กล้อง) ผ่าน **5 ด่านอัตโนมัติ** (`white_error` 504, `no_signal_error` Rainbow 33, `corrupt_color` เทา/เขียว 19, `frozen` ภาพค้าง `MAD==0` 553) + **Peer QA Manual Audit** (`manual_excluded` 181) → เหลือ **60,029 ภาพดี (97.90%)**<br/>2. เปลี่ยนชื่อไฟล์เป็น ASCII มาตรฐาน `<cam_id>_<YYYYMMDD_HHMMSS>.jpg` (แก้ปัญหา OpenCV อ่านพาธภาษาไทยไม่ได้ และดึงเวลาจากชื่อไฟล์แทน OSD ปี 1970)<br/>3. ซ่อม `cctv_info.csv` ที่ชื่ออังกฤษสลับแถว/ตัดคำ 28 ตัวอักษร + เติม `district`, `corridor` (7 สาย), `pair_id`, `pair_type` (6 คู่สะพานลอยสวนทาง), `direction` (`24 Inbound / 18 Outbound / 58 None`) | `Dataset_Clean_V1/cctv_info_cleaned.parquet` (100 แถว)<br/>`Dataset_Clean_V1/image_quality_manifest.parquet` (61,319 แถว + ค่าแสง `brightness_mean`, `contrast_std`, `glare_ratio`, `mad_from_prev`) | **Locked `V2.1`** |
| **Step 1** | **`01_scraping_apis`**<br/>*(ปลื้ม, กร + นิว support)* | ดึงข้อมูลจาก **3 Public APIs**:<br/>1. **Open-Meteo Archive Weather:** น้ำฝน, อุณหภูมิ, ความชื้น, ลม รายชั่วโมง (25–31 ส.ค. 2026)<br/>2. **OSM Overpass (Single-BBox Query กันโดน 429):** นับ POI รัศมี 500m (`transit`, `school`, `mall`, `hospital`) + 150m dedupe<br/>3. **Open-Meteo Air Quality:** `PM2.5`, `NO2`, `CO` รายชั่วโมงระดับเมือง | `data/weather_air_poi.parquet` (`16,800 × 14`) | **Complete** |
| **Step 2** | **`02_scraping_traffy_playwright`**<br/>*(ปลื้ม, กร + นิว support)* | ใช้ **Playwright** จับหน้า Interactive Dashboard + **GeoJSON/PostgREST Backfill** เก็บเรื่องร้องเรียน Traffy Fondue ย้อนหลัง 6 เดือน (70,886 เรื่องที่ match กับกล้องใกล้สุด `<= 1 km`) แยกหมวด `flood` / `traffic` / `other` แบบ Zero Future Leakage (trailing 7-day as-of) + baseline 6 เดือน | `data/external_weather_poi.parquet` (`16,800 × 17`)<br/>`data/traffy_camera_counts.parquet` (`100 × 7`)<br/>`data/traffy_provenance.json` | **Complete** |
| **Step 3** | **`03_cv_yolo_pipeline`**<br/>*(เฟิร์ม + นิว support V3.5+)* | 1. สร้าง **Median Background กลางวัน/กลางคืน** (200 ภาพ)<br/>2. สร้าง **Road ROI** ด้วย SAM 2.1 + ตรวจแก้ด้วยมือครบ 100/100 กล้อง (`data/camera_rois.json`)<br/>3. รัน **Multi-Expert YOLO Ensemble** (Day/Night routing + OSD filter + Static/Parked filter + ROI ground-contact filter) → แปลงเป็น 4 คลาส, `pcu_score`, `road_occupancy_ratio`, `foreground_ratio`<br/>*(ฝั่ง Lean V3.5+ พัฒนาต่อยอดใน `v34_suite/` เพื่อเพิ่มความแม่นยำรถบรรทุก/มอเตอร์ไซค์/แทรกเลน และแยก `curbside_parked_events`)* | `data/vehicle_counts.parquet` (`60,029 × 13`)<br/>`data/vehicle_counts_sample.parquet` (`2,929 × 13`)<br/>`data/median_backgrounds/` (200 ภาพ)<br/>`data/camera_rois.json` (100 ROIs) | **Complete (`main`) / Lean V3.5+ Ready** |
| **Step 4** | **`04_ds_traffic_analytics`**<br/>*(สอง + นิว support)* | 1. คำนวณ **Adaptive Low-Light/Glare Composite Density** (`0.7/0.3` กลางวัน, `0.4/0.6` กลางคืน/ฝน) → **Per-Camera P95 Congestion Index (0–100)**<br/>2. **Corridor Shockwave** & **Tidal Flow** (6 คู่สะพานลอย `|tidal_imbalance| > 0.40` → Reversible Lane)<br/>3. **CV Rain & Wet-Road Detection** จากภาพกล้องตรงๆ (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score`) + เวลาฟื้นตัว (`tau_recovery_min`)<br/>4. **K-Means (`k=4`) + 2D PCA** จัดกลุ่ม 4 บุคลิกถนน | `data/analytics_traffic_metrics.parquet`<br/>`data/footbridge_tidal_flow.parquet`<br/>`data/rain_resilience_ranking.parquet`<br/>`data/camera_clusters_pca.parquet` | **Active** |
| **Step 5** | **`05_ds_ml_forecasting`**<br/>*(สอง, เฟิร์ม + นิว support)* | เทรน **LightGBM Regressor** ทำนาย `congestion_index` ล่วงหน้า 30 นาที (`t + 30m`) แบบ Gap-Safe (ไม่ข้ามคืน 21:00–06:00 และไม่ข้าม Blackout 27 ส.ค. 06:00–08:50), แบ่ง Train Days 1–5 / Test Days 6–7, เทียบ Naive Persistence Baseline, แปลงเป็น Alert Tiers (`Gridlock Warning >= 75`), คำนวณ **SHAP**, และบันทึกโมเดลสำหรับ **What-If Simulator** | `data/ml_forecast_predictions.parquet`<br/>`data/ml_model_metrics.json`<br/>`data/ml_shap_importance.parquet`<br/>`models/lgbm_congestion_forecaster.txt` | **Active** |
| **Step 6** | **`06_bi_dashboard`**<br/>*(โม่ + นิว support)* | สร้าง **4-Tab Streamlit Interactive Command Center**:<br/>- **Tab 1:** Live Map + 30-Min Early Warning + Camera Inspector<br/>- **Tab 2:** Corridor Shockwave + Tidal Flow (Export `.csv`) + 4 Clusters<br/>- **Tab 3:** Rain/Wet-Road Vulnerability + What-If Simulator + SHAP + Air Quality<br/>- **Tab 4:** BMA CCTV Network Health Audit + Maintenance Tickets (Export `.csv`) | Streamlit App (`06_bi_dashboard/src/`) | **Active** |

---

## 2. นิยามของยานพาหนะทั้ง 4 คลาส (`DATA_CONTRACT.md`)

| คลาส | นิยาม | คลาสดิบที่ยุบรวม | น้ำหนัก PCU |
| :--- | :--- | :--- | :---: |
| **`0: car_count`** | รถยนต์โดยสาร 4 ล้อ และรถ 3 ล้อ (Dynamic) | `car`, `sedan`, `hatchback`, `suv`, `muv`, `van`, `taxi`, `tempo`, `auto-rickshaw`, `tricycle`, `awning-tricycle`, `three-wheeler` | `1.0` |
| **`1: motorcycle_count`** | รถจักรยานยนต์ 2 ล้อ (Dynamic) | `motorcycle`, `motorbike`, `motor`, `two-wheeler` *(ตัด `bicycle` ออก)* | `0.33` |
| **`2: bus_count`** | รถโดยสารประจำทาง / รถตู้โดยสารสาธารณะ | `bus`, `mini-bus` | `2.5` |
| **`3: truck_count`** | รถบรรทุกเชิงพาณิชย์ / รถขนส่งสินค้า | `truck`, `pickup`, `lcv`, `mini-truck`, `van-truck` *(downgrade เก๋ง/SUV ที่ทายผิดกลับเป็น `car`)* | `2.5` |

- `pcu_score = 1.0 * car + 0.33 * motorcycle + 2.5 * bus + 2.5 * truck`
- `road_occupancy_ratio = bbox_total_area / road_roi_area`

---

## 3. เป้าหมาย 6 Core Insights ที่เพื่อนวางแผนไว้ใน Product

1. **Live Congestion Map & 30-Min Early Warning (Tab 1):** แผนที่ 100 แยกบนมาตรฐาน `P95 Congestion Index (0–100)` + แจ้งเตือนล่วงหน้า 30 นาที (`Gridlock Warning >= 75`)
2. **Corridor Shockwave Propagation (Tab 2):** Space-Time Heatmap ไล่ตามสายถนนหลักเพื่อดูคลื่นรถติดที่ลามถอยหลัง
3. **Tidal Flow & Reversible Lane Policy (Tab 2):** เทียบคู่กล้องสะพานลอย 6 คู่ (`FB_01–FB_06`) หาช่วงเวลา `|tidal_imbalance| > 0.40` → Export ตารางเปิดเลนสวนทาง (`.csv`)
4. **CV Rain / Wet-Road Resilience & Recovery Ranking (Tab 3):** จับฝนตก/ถนนเปียกจากภาพกล้องตรงๆ + จัดอันดับ **Top 10 แยกเปราะบางที่ฟื้นตัวช้าสุด (`tau_recovery_min`)** คู่กับ Traffy Flood + **What-If Simulator**
5. **Urban Road Archetypes & Air Quality Context (Tab 2 & 3):** K-Means 4 บุคลิกถนน (Central Motorcycle / All-Day Heavy / Weekday Evening Outbound / Outer Freight & Weekend) + เทียบ `bus + truck` กับ `NO2 / PM2.5` รายชั่วโมง
6. **BMA CCTV Network Health Audit (Tab 4):** รายงานกล้องเสีย/ค้าง/วง `IP Subnet`/Blackout 27 ส.ค. + Export ตั๋วซ่อมบำรุง (`.csv`)

---

## 4. ข้อเสนอ 5 High-Impact Additional Insights (ต่อยอดจากข้อมูลที่มีอยู่แล้ว)

1. **Illegal Curbside Parking → Bottleneck Audit:** ใช้ `curbside_parked_events.parquet` (รถจอดแช่ริมทาง `>= 20 นาที`) จาก V3.5+ วัดว่าเมื่อมีรถจอดแช่ `congestion_index` พุ่งขึ้นกี่จุด เทียบ Traffy หมวด `ผิดกฎจราจร` → แผนที่จุดกวดขัน/ล็อกล้อเร่งด่วน
2. **Bangkok Truck-Ban Window Compliance Audit:** ตรวจจับแยกที่ `truck_count` โผล่สูงผิดปกติในชั่วโมงห้ามรถบรรทุกเข้ากรุง (`06:00–09:00` และ `16:00–20:00`) เทียบกับนอกชั่วโมงห้ามวิ่ง
3. **Rain-Induced Modal Shift:** วิเคราะห์ว่าเมื่อ `visual_rain_flag` หรือ `wet_road_flag` เป็นจริง สัดส่วน `motorcycle_share` ร่วงลงกี่ % สวนทางกับ `road_occupancy_ratio` และ `PCU` ที่พุ่งสูงขึ้น
4. **Traffy Fondue "Blind Spot" Matrix (`2×2` Silent Bottlenecks):** พล็อต *จำนวนเรื่องร้องเรียน Traffy* (แกน X) เทียบ *เวลาฟื้นตัวหลังฝนตก `tau_recovery_min`* (แกน Y) เพื่อหาจุดรถติด/น้ำขังเงียบที่ประชาชนยังไม่แจ้ง
5. **School-Zone vs Mall-Zone Temporal Signature:** แยกโปรไฟล์ Weekday vs Weekend ของกล้องใกล้โรงเรียน vs ใกล้ห้าง เพื่อออกตารางจัดกำลังตำรวจจราจร/เทศกิจตามกะเวลา

---

## 5. Prompt สำเร็จรูปสำหรับส่งให้ AI อีกตัวช่วยระดมสมอง Insight

```markdown
คุณคือ Lead Urban Mobility Data Scientist และ Product Strategist ที่เชี่ยวชาญด้าน Smart City, Traffic Engineering (กรุงเทพมหานคร) และการออกแบบ Executive BI Dashboard ให้ได้คะแนนเต็มในโปรเจกต์ Data Science & Data Engineering

เรากำลังทำ Product ชื่อ **"BKK-Pulse"** (ระบบวิเคราะห์พลวัตการจราจร ความเปราะบางต่อสภาพอากาศ และสุขภาพเครือข่ายกล้อง CCTV กทม.) เพื่อนำเสนอต่อผู้บริหาร กทม. และคณะกรรมการวิชา Data Science (2110403 DSDE จุฬาฯ)

### ข้อมูลจริงทั้งหมดที่เรามีพร้อมใช้ (Schema ที่ล็อกแล้ว)
1. **CCTV Vehicle Counts (`60,029` แถว, 100 กล้อง, 7 วัน: 25–31 ส.ค. 2026, เวลา 06:00–21:00 ทุก ~10 นาที)**
   - คอลัมน์: `cam_id`, `timestamp`, `car_count` (รวมรถเก๋ง/กระบะ/แท็กซี่/ตุ๊กตุ๊ก 3 ล้อ), `motorcycle_count`, `bus_count`, `truck_count` (รถบรรทุกพาณิชย์), `total_vehicle_count`, `pcu_score` (`1.0*car + 0.33*moto + 2.5*bus + 2.5*truck`), `bbox_total_area`, `road_roi_area`, `road_occupancy_ratio`, `foreground_ratio`, `filtered_static_boxes`
   - ข้อมูลเสริมจาก CV V3.5+: `curbside_parked_events` (เหตุการณ์รถจอดแช่ริมทาง >= 20 นาที)
2. **Camera Metadata & Quality Manifest (`100` กล้อง, `61,319` เฟรมดิบ)**
   - พิกัด `lat/lon`, `district`, `corridor` (7 สายถนนหลัก), `pair_id` + `pair_type` (มี 6 คู่กล้องสะพานลอยหันสวนทางกัน Inbound vs Outbound), `direction` (24 Inbound, 18 Outbound, 58 Multi-directional), `ip_subnet`
   - ค่าแสง/ภาพรายเฟรม: `brightness_mean`, `contrast_std`, `glare_ratio`, `mad_from_prev`, และสถานะภาพเสีย (`white_error`, `no_signal_error`, `corrupt_color`, `frozen`, `manual_excluded`)
3. **External Urban Context (`16,800` แถว รายชั่วโมง)**
   - Weather & Air Quality (Open-Meteo): `rain_mm`, `temp_c`, `humidity_pct`, `wind_speed_kmh`, `pm25`, `no2`, `co` *(ข้อจำกัด: กริดหยาบ ~10 กม. ใช้ดูบริบทระดับเมือง/ภูมิภาค)*
   - 500m OSM POIs: `nearby_transit_count` (BTS/MRT/ป้ายรถเมล์), `nearby_school_count`, `nearby_mall_count`, `nearby_hospital_count`
   - BMA Traffy Fondue (ดึงจริงผ่าน Playwright + GeoJSON 70,886 เรื่อง): `traffy_complaint_count`, `traffy_flood_count`, `traffy_traffic_count` (ทั้งแบบ trailing 7-day และ baseline 6 เดือน)
4. **Derived Analytics & ML (วางแผนไว้แล้ว)**
   - `congestion_index` (0–100 ต่อกล้องแบบ P95 Adaptive Day/Night), `visual_rain_flag`, `wet_road_flag`, `rain_severity_score`, `tidal_imbalance`, `tau_recovery_min` (เวลาฟื้นตัวหลังฝนตก), K-Means 4 Clusters + PCA, และ LightGBM พยากรณ์รถติดล่วงหน้า 30 นาที (`t+30m`) + SHAP + What-If Simulator

### ข้อจำกัดจริงของข้อมูลที่ห้ามหลงทำ Insight ผิดหลักสถิติ
- ข้อมูลมีระยะเวลา 7 วัน (`25–31 ส.ค. 2026`, `06:00–21:00` ไม่มีข้อมูลช่วงดึก 21:00–06:00)
- มีเหตุระบบกลางล่มพร้อมกันทั้ง 100 กล้องเช้าวันพฤหัส 27 ส.ค. `06:00–08:50`
- `rain_mm`, `pm25`, `no2` จาก Open-Meteo มีความละเอียดเชิงพื้นที่หยาบ (ไม่ควรเทียบความต่างระหว่าง 2 แยกที่อยู่ใกล้กันด้วยค่า API อย่างเดียว แต่เทียบแนวโน้มตามเวลาหรือใช้คู่กับ `visual_rain_flag`/`wet_road_flag` จากภาพ CCTV ได้)

### สิ่งที่ทีมวางแผนทำไปแล้ว (ไม่ต้องเสนอซ้ำ)
- แผนที่ Congestion Index + แจ้งเตือนรถติดล่วงหน้า 30 นาที
- Corridor Shockwave Heatmap + ตารางเวลาเปิด Reversible Lane (6 คู่สะพานลอย)
- Top 10 แยกเปราะบางต่อฝน/ฟื้นตัวช้า + What-If Simulator
- K-Means 4 บุคลิกถนน + Heavy Vehicle vs NO2/PM2.5
- CCTV Network Health Audit + ตั๋วซ่อมบำรุง

### โจทย์ให้คุณช่วยคิด
1. เสนอ **5–7 Product Insights / Policy Recommendations ใหม่ที่ "คม แตกต่าง และสร้างอิมแพกต์สูงต่อผู้บริหาร กทม."** โดยดึงประโยชน์สูงสุดจาก **ความละเอียดรายประเภทยานพาหนะ (`car / motorcycle / bus / truck`) + `curbside_parked` + POI + Traffy + สภาพอากาศ** ที่ทีมยังไม่ได้ทำ
2. สำหรับแต่ละ Insight ให้ระบุให้ชัดเจน:
   - **คำถามทางธุรกิจ/นโยบาย (Policy Question)**
   - **สูตร/ตัวแปรและวิธีการพิสูจน์ทางสถิติหรือ ML** (ใช้เฉพาะคอลัมน์ที่มีจริงด้านบน และไม่ละเมิดข้อจำกัดข้อมูล)
   - **หน้าตา Visualization ที่เล่าเรื่องจบใน 10 วินาทีบน Streamlit**
   - **Actionable Decision (กทม. เอาไปสั่งการอะไรต่อได้จริง)**
3. ช่วยจัดอันดับ **Top 3 Quick-Win Insights** ที่ใช้เวลาทำโค้ดน้อยที่สุด (< 1 วัน) แต่สร้าง "Wow Factor" ตอนพรีเซนต์ 15 นาทีได้สูงที่สุด
```
