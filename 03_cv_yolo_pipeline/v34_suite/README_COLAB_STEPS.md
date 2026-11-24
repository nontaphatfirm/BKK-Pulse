# BKK-Pulse V3.4 Master Suite (`bkk_pulse_v3_colab_suite`)

ชุดสคริปต์สำหรับอัปเกรดและตรวจสอบความแม่นยำการนับรถ CCTV กรุงเทพฯ ครบทั้ง **`60,029` ภาพ (`100` กล้อง)** ตาม `DATA_CONTRACT.md` (รองรับทั้ง **Modal A100-40GB** และ **Google Colab**):

1. **Track A Stage 1 (`colab_fast_verify_60k.py`):**
   - **5 Orthogonal Experts:** `YOLO26-X`, `VisDrone-YOLO11-X`, `UVH-26-MV-YOLO11-X`, `BDD100k-YOLO26-M`, `RT-DETR-L`
   - **Shared LetterBox Tensor** (แชร์ Tensor เดียวข้าม 4 YOLO ลดงาน CPU ~4 เท่า) + **OOM Auto-Backoff** + **Vectorized Exact-p90 HiT Focus** (`--tiles 3`, รองรับทั้ง `352x288` และ `348x261`) + **LAGS Night View** (`--night-lags-view`) + **Multi-Process Cleanlab ObjectLab** (`spawn`)
2. **ProbEn Calibration & 4-Gate Parked Separation (`postprocess_v3_proben_sahi.py` + `physics_night_light_and_morphology.py` + `postprocess_v3_contract.py`):**
   - **Cal-DETR + SAHI-IOS + NWD + Bayesian ProbEn** + **Perspective Depth Law** (แก้กระบะเป็น `truck` และมอเตอร์ไซค์เป็น `car`) + **Week Static Trap** + **4-Gate ZNCC Curbside Parked Separation** (`curbside_parked_events.parquet`)
   - ปิด `enable_physics_rescue=False` / `allow_unanchored_silhouette=False` เพื่อไม่ให้เกิด Night Ghost Spike (`17h -> 21h` ลดลงแบบ Monotonic)
   - ส่งออก `teacher_active_boxes_60029.parquet` (`--save-active-boxes`) และสร้าง `vehicle_counts_v3.parquet` (`60,029 × 13`, `0` nulls, `road_occupancy_ratio <= 1.0`)
3. **Track B Distillation (`colab_train_distill_student.py`):**
   - Fast-Path จาก `--teacher-active-boxes` สร้างชุดฝึก ~**`6,000` ภาพ** (`60 frames/cam`, Day/18h/Night balanced)
   - เทรน Student (`yolo26m.pt` ที่ **`imgsz=512`**, `35 epochs`, `cache="ram"` เมื่อ RAM พอ) + รัน **`--infer-tiles 2`** (`full + far_mid + night_lags`) แล้วส่งเข้ารวมกับ 5 Teachers ใน Joint ProbEn
4. **Track A Stage 2 (`colab_vlm_judge_disputed.py`):**
   - **Qwen2.5-VL-7B** (`vLLM` หรือ `transformers` fallback) ประเมินเทียบ **50/50 Interleaved** (`DISPUTED_TOP` + `STRATIFIED_100CAM`, `500` เฟรมในรอบจริง / `8` เฟรมใน Canary)
5. **เปรียบเทียบผลด้วยภาพบนเว็บ (`compare_friend_vs_v34_web.py`):**
   - เปิดดูภาพซ้าย-ขวา **Friend Baseline vs BKK-Pulse V3.4 + VLM** ที่ `http://127.0.0.1:8788/`

---

## วิธีรันที่แนะนำ: Modal A100-40GB (`modal_run_v34.py`)
```powershell
uv tool install modal
modal setup
modal volume create bkk-pulse-v34-vol
modal volume put bkk-pulse-v34-vol ..\bkk_pulse_colab.zip /inputs/bkk_pulse_colab.zip
modal volume put bkk-pulse-v34-vol ..\bkk_pulse_v3_colab_suite.zip /inputs/bkk_pulse_v3_colab_suite.zip
modal volume put bkk-pulse-v34-vol ..\BKK_Pulse_Colab_Outputs\vehicle_counts.parquet /inputs/vehicle_counts.parquet

# 1) ซ้อม Canary 2 กล้อง (~4 นาที)
modal run --detach modal_run_v34.py --dry-run

# 2) รันจริงครบ 100 กล้อง (60,029 ภาพ) แล้วดึงผลกลับเครื่อง
modal run --detach modal_run_v34.py
modal volume get bkk-pulse-v34-vol /outputs ..\..\modal_v34_outputs
```

## วิธีรันบน Google Colab (`BKK_Pulse_V3_Master_Colab.ipynb`)
1. อัปโหลด `bkk_pulse_v3_colab_suite.zip` และ `BKK_Pulse_V3_Master_Colab.ipynb` ไว้ใน `MyDrive/BKK-Pulse/Colab/V3/`
2. เปิด Notebook บน Colab → เลือก **A100** (หรือ **T4** เมื่อเปิด `DRY_RUN_2CAMS = True` ใน Cell 2) → กด **Run all**

## เปิดเว็บเทียบภาพ ของเพื่อน vs ของคุณ
```powershell
python compare_friend_vs_v34_web.py --out-dir ..\..\modal_v34_canary --port 8788
```
เปิดเบราว์เซอร์ไปที่ `http://127.0.0.1:8788/`
