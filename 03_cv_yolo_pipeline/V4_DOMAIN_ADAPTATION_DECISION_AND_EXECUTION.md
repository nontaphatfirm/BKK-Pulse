# BKK-Pulse V4.0 — Domain Adaptation: Decision, Technical Specification, and Status

**ปรับปรุง:** 26 พฤศจิกายน 2026
**Branch:** `feat/03-cv-yolo-support`
**สถานะ ณ วันนี้:** เตรียมข้อมูลและเครื่องมือ CPU แล้ว; ยังไม่มี annotation ที่มนุษย์ตรวจรับ, V4 checkpoint, held-out score หรือผล inference ครบ 100 กล้อง

> เอกสารนี้เรียบเรียงจากประวัติที่ผู้ใช้แนบและตรวจเทียบกับไฟล์/ผลที่มีใน workspace แยก “ข้อกำหนดของ V4”, “ผลที่วัดซ้ำได้” และ “ตัวเลขที่ยังเป็นประมาณการ” เพื่อไม่ให้ข้อเสนอเดิมกลายเป็นผลทดลองโดยไม่ตั้งใจ

## 1. คำตัดสินและเหตุผลที่เปลี่ยนเป็น V4

**ทิศทางที่ควรทำคือเก็บ V3.6 เป็น zero-shot fallback แล้วสร้าง V4 แบบ domain-adapted ควบคู่กัน** แทนการยึดผล zero-shot เป็นรุ่นส่งมอบสุดท้าย เหตุผลคือ V3.6 แก้การตรวจรถในภาพกรุงเทพฯ ได้หลายจุด แต่ fine-tuning เป็นวิธีทดสอบสมมติฐานอีกข้อโดยตรง: การสอนโมเดลด้วยภาพและกรอบรถจากกล้อง/สภาพแสงของงานนี้จะช่วยลดความคลาดเคลื่อนของ domain ได้หรือไม่

ภาพ CCTV ความละเอียดประมาณ `352×288`, มุมกล้องสูง, รถจักรยานยนต์หนาแน่น, ไฟหน้า/ไฟท้าย, ฝน และแสงสะท้อน มีลักษณะต่างจากชุดข้อมูล COCO/VisDrone ทั่วไป การเพิ่ม expert หรือ tile ใน V3.6 อาจช่วย recall แต่เพิ่ม inference cost และยังไม่ทำให้ semantics ของกรอบรถจากแต่ละโมเดลตรงกัน การ fine-tune โดยใช้ label convention เดียวกันจึงเป็นแนวทางใหม่ที่มีเหตุผล **เมื่อ** label ถูกตรวจโดยคนและผลประเมินแยกกล้องยืนยันประโยชน์

V4 ไม่ถือว่าดีกว่าเพียงเพราะเป็นรุ่นใหม่: ให้เลือก V4 ก็ต่อเมื่อชนะ V3.6 และ Friend บน validation ที่กำหนดล่วงหน้า และยืนยันบน held-out cameras ที่ไม่ใช้เทรนหรือเลือก checkpoint ถ้าไม่ชนะ ให้ใช้ V3.6 เป็น fallback ต่อไป

### เหตุผลหลัก

1. **ลด domain mismatch:** ใช้เฟรมจากกล้อง CCTV ของงานนี้เป็นข้อมูลฝึก แทนการหวังให้โมเดลทั่วไปถ่ายโอนความรู้ได้ครบ โดยเฉพาะภาพกลางคืนและฝน
2. **ทำกรอบรถให้มีนิยามเดียวกัน:** กำหนด `car`, `motorcycle`, `bus`, `truck` แบบเดียวในทั้ง COCO และ YOLO labels; audit กรอบ `rider + motorcycle` และกล่องซ้อนก่อนสร้างชุดฝึก
3. **ใช้ข้อมูลเดิมให้คุ้ม:** mining เฟรมผิดปกติจาก counts และภาพที่มีอยู่ ลดการสุ่มตรวจแบบไม่เจาะจง; การคัดเลือกเป็นเพียงการหา candidate ไม่ใช่ ground truth
4. **คุม data leakage:** แบ่งตามกล้องก่อนเลือกเฟรม ให้ภาพจากกล้องเดียวกันอยู่ split เดียว เพื่อไม่ให้ฉากหลัง/มุมเดิมปรากฏทั้ง train และ test
5. **ควบคุมต้นทุนและความเสี่ยง:** ทดสอบบน canary และชุดเล็กก่อน, แยก cost ที่วัดจริงจาก extrapolation, รัน 100 กล้องหลังผ่าน data/quality gates เท่านั้น

## 2. สถานะหลักฐาน: อะไรยืนยันแล้วและอะไรยังไม่ยืนยัน

| ประเด็น | หลักฐานปัจจุบัน | สถานะ |
|---|---|---|
| V3.6 canary | กู้ raw detections 1,567,124 แถว, fused boxes 73,769 กล่อง, 4,728 เฟรมมีผล จาก Modal volume `outputs_v36_canary8` | วัด/กู้คืนแล้ว |
| Same-class duplicate audit | `IoS > 0.65`: 3,236 คู่ก่อน CPU replay, 721 หลัง; 2,311 กล่องถูกลบ; focused synthetic geometry checks ผ่าน | ผล replay ที่วัดได้; ไม่ใช่ MAE |
| Visual examples | `canary_nms_before_after.jpg`, `cam126_before_after.jpg`; ตัวอย่างที่แสดง: 38→37, 22→21, 18→16 | ตรวจเฉพาะภาพตัวอย่าง; ยังไม่ใช่ crowd-regression audit ทั้งชุด |
| VLM 48-frame report | 39 consistent, 9 inconsistent; VLM-vs-V3.6 MAE 8.436 บน matched frames | VLM ไม่ใช่ human truth |
| VLM agreement หลัง NMS | MAE 8.436→8.026 บน 39 internally consistent rows; all 48: 10.542→10.292 | proxy วัด agreement เท่านั้น |
| Plan B filtering | ตัด RF-DETR จาก 4 subtiles ได้ 341,844 แถว; raw boxes เหลือ 1,225,280 | นับ raw boxes ได้; ยังไม่ replay fusion/วัด accuracy หรือ cost saving |
| Runtime/cost | Canary timing extrapolate 60,029 ภาพเป็น 120.73 GPU minutes และ `$3.92` ที่ `$1.95/hour` | projection ของ Plan A จาก throughput; ไม่ใช่ measured full run |
| Clean images | selected 964 paths ตรงกับสมาชิกใน `Dataset_Clean_V2_Final/cctv_images.zip` ครบ 964; ตัด ZIP ภาพที่มี Friend overlay ออกจาก training source | provenance ตรวจแล้ว |
| V4 labels/checkpoint | ไม่มี `triage_decisions.json`, ไม่มี human-reviewed export, ไม่มี V4 checkpoint | ยังไม่เริ่ม training |
| 100-camera output | ไม่มี output/contract report ของ V4 ทั้ง 60,029 เฟรม | ยังไม่รัน |

ตัวเลขจากประวัติ เช่น `Blind_NZ MAE 6.50 vs Friend 5.85`, gap `+0.67/+0.88`, Truck MAE `.25 vs .40`, rain counts `20:30=11`, `21:00=4`, เวลา 36.5 นาที/ต้นทุน `$3.78`, และการลดคู่เหลือ 86/745 **ยังไม่มี artifact ที่ตรวจซ้ำได้ตรงกับตัวเลขเหล่านั้นในชุดปัจจุบัน** จึงใช้เป็นสมมติฐาน/เป้าหมายเท่านั้น ห้ามใส่เป็นผลสำเร็จของ V4

## 3. สถาปัตยกรรม V4 และลำดับการทำงาน

### 3.1 เก็บ V3.6 เป็น baseline และ fallback

- Baseline สำหรับเปรียบเทียบ: Friend (`origin/main`), V3.6 zero-shot, V4 adapted 2-model และ V4 adapted 3-model
- ห้ามเขียนทับผล V3.6; ทุกผลต้องเก็บ code/config hash, model weights, inference plan, postprocess version และ source image manifest
- ใช้ V3.6 NMS replay ปัจจุบันเป็น audit artifact; ยังไม่ใช่การแก้/commit postprocessor ใน V3.6 checkout

### 3.2 CPU post-processing ที่ต้องกำหนดก่อน pseudo-labeling

เรียงกล่องตาม `(p_fused DESC, n_models DESC)` แล้วจัดการ same-class เท่านั้น คำนวณ `IoS = intersection_area / min(area_a, area_b)`, `x_IoS = horizontal_intersection / min(width_a,width_b)`, และ `foot_norm = hypot(cx_a-cx_b, y2_a-y2_b) / max(min(diag_a,diag_b),1e-6)`.

**Motorcycle (2W):** suppress กล่องลำดับรองเมื่อข้อใดข้อหนึ่งเป็นจริง:

- `(IoS ≥ 0.68 AND x_IoS ≥ 0.65 AND |y2_a-y2_b| ≤ 0.25 × max(h_a,h_b))`, หรือ
- `(IoS ≥ 0.78 AND foot_norm ≤ 0.38)`, หรือ
- `IoS ≥ 0.85`.

Foot-point ที่ใช้คือจุดกึ่งกลางขอบล่าง `(cx,y2)` ช่วยตรวจกรอบรถที่สูงไม่เท่ากันจาก schema ต่างกัน แต่เงื่อนไข IoS สูงแบบเดี่ยวอาจลบสกูตเตอร์ที่จอดชิดกัน จึงต้องตรวจภาพ crowd (`dev_01_cam26_0715`) และไม่อาศัยตัวอย่าง duplicate อย่างเดียว

**4W (`car/bus/truck`):** suppress เมื่อ `(IoS ≥ 0.75 AND smaller_area < 0.55 × larger_area) OR IoS ≥ 0.84`. ห้าม suppress ข้ามคลาส

**Rider ∪ Bike pre-cluster alignment:** เฉพาะ candidate motorcycle จาก COCO-schema models (`yolo26x`, `RF-DETR-L`, `bdd100k`) เมื่อ `rider_aux` มี `ios_with_4w < 0.65`, อยู่เหนือรถโดยตรง, `x_IoS ≥ 0.45`, `r.y1 < m.y1` และ `m.y1 - 0.25*h_m ≤ r.y2 ≤ m.y2 + 0.15*h_m` จึงสร้าง union candidate ก่อน clustering. เก็บ source boxes และ source model เพื่อ audit; ห้ามทำให้ `rider` ถูกนับเป็น vehicle แยกอีกคัน และกำหนด label convention rider+bike ให้ตรงกันก่อน train.

**ROI และ training labels:**

- Border-aware inference exception ที่เสนอ: กล่องแตะขอบ (`x1≤.01W`, `x2≥.99W` หรือ `y2≥.99H`), ไม่บวม (`b_area≤1.50*e_area`), `n_m≥2`, `p_fused≥.55` ให้ผ่อน ROI เมื่อ `roi_frac≥.18`.
- `--include-outside-roi` เป็นโหมด export training labels จาก ROI-Tight crop ที่เก็บรถจริงใน crop แม้อยู่ด้านนอก inference polygon; inference production ยังคงใช้ ROI gate. ต้องตรวจ partial/truncated vehicles และห้ามสลับ semantics โดยไม่บันทึก config.
- ก่อน train ให้รัน geometry/unit cases: nested vertical motorcycle duplicate, same object at multiple scales, adjacent scooters, 4W nested boxes, different classes, border-truncated vehicle และ empty/zero-box frames.

### 3.3 Mining, split และ provenance

แบ่ง **กล้องก่อนเลือกภาพ** แบบ 75 train / 10 validation / 15 held-out test (camera-disjoint):

- Test ต้องรวมกล้องที่กำหนดไว้ 10 ตัว: `26, 136, 1815, 599, 432, 411, 595, 500, 395, 126` และสุ่มเพิ่มอีก 5 จากกล้องที่เหลือด้วย seed ที่บันทึกใน `camera_split.json`.
- Validation 10 กล้องสุ่มจากกล้องที่ไม่อยู่ test; ใช้ early stopping และเลือก checkpoint เท่านั้น.
- Train คือ 75 กล้องที่เหลือ.

ชุดตัวอย่างเป้าหมาย 964 เฟรม: train day-clean 720, train night-hard 120 (ไม่เกิน 3 ต่อกล้อง), validation 100, gold-eval 24 จาก held-out cameras. เฟรม 24 ภาพนี้เป็นตัวอย่าง human-eval ที่กระจายหลายกล้อง ไม่ใช่หลักฐานเพียงพอสำหรับสรุป accuracy ของทั้ง 15 กล้อง; ห้ามใช้เลือกโมเดล/threshold. Audit สัญญาณของ Friend (`fg_ratio - 1.2*occupancy`, temporal drop >50%, rain/glare/dark, OSD) ใช้จัดลำดับการตรวจเท่านั้น เพราะ counts/FG อาจผิด.

Source of truth คือ clean JPEG ใน `Dataset_Clean_V2_Final/cctv_images.zip`. `image_zips/cam_*.zip` เป็นภาพ review ที่มี Friend overlays และห้ามใช้เป็น training image. Manifest `selected_frames.parquet/.csv` จับ 964 เฟรมกับ clean member paths ครบ. เก็บ hash/source/member/dimensions/camera/timestamp/split/reason ไว้กับ export.

### 3.4 Labeling, VLM rescue, coordinate sanity

- V3.6 detections/VLM output เป็น **proposals/pseudo-labels**, ไม่ใช่ ground truth. Human review ต้อง accept/reject/แก้กรอบ โดยเน้น 120 hard-night frames และประเมิน 24 gold-eval frames แยกจาก train.
- VLM rescue ที่เสนอใช้ Qwen3-VL-8B-Instruct เฉพาะ night-hard/validation-night/test-eval ที่กำหนด (ตัวเลขเดิม 120+40+24=184); ใช้ภาพ LAB-deglare ที่ไม่มีเส้น ROI เป็น input เพื่อไม่ชี้นำตำแหน่ง. ก่อน merge ให้ตรวจ 2 ภาพอย่างน้อย ทั้งแกน `[x1,y1,x2,y2]`, scale (`0..1000` หรือ pixels), clip, ภาพ overlay และ class mapping.
- Merge VLM candidate เมื่อไม่ซ้อน V3.6 (`IoU<.30` และ `IoS<.55`), มี plausible perspective size/aspect (`.18*e_area≤area≤2.5*e_area` สำหรับ 4W) และ `roi_frac≥.20`; บันทึก `src=vlm_rescue` แยกจาก `src=v36`. เงื่อนไขเหล่านี้เป็นตัวกรอง proposal ไม่รับประกันว่า VLM ถูก.
- Judge guard: dim นอก ROI เป็น 25% ก่อนวาดเส้นเขียว; ถ้า `vlm_total==0` แต่ `min(friend_total,v36_total)≥5` ให้ `vlm_unreliable=True`. VLM agreement ไม่ใช้แทน human truth.

### 3.5 Synthetic night/rain — ขอบเขตและการตรวจ

แปลงเฉพาะ train-day (และ validation-day สำหรับ validation augmentation ที่แยกชัด; ห้ามนำ val เข้า train) โดยไม่เปลี่ยนพิกัดกล่อง: nonlinear darkening, Bangkok sodium/LED color shift, headlight/taillight bloom ตามขอบกล่อง, wet-road vertical reflection, directional rain, bloom/fog, sensor/JPEG noise ที่ความละเอียดจริง. เป้าหมายเดิม `gamma 0.32–0.58`; ตัว implementation ปัจจุบัน `day_to_night_rain_aug.py` ใช้ gamma `0.32–0.58`, warm sodium/LED cast, highlight bloom, atmospheric wash, box-guided headlight/taillight points, vertical reflection smear, directional rain streaks และ sensor noise โดยใช้ Pillow/NumPy และไม่เปลี่ยน geometry. ยังไม่มี LAB deglare หรือการเทียบ realism กับ night ground truth จึงเป็น augmentation prototype ที่ต้องผ่าน visual/data validation ก่อนใช้ train.

`synthetic_rain_preview.jpg` เป็น montage 6 คู่ภาพ clean/synthetic พร้อม V3.6 pseudo boxes เพื่อเช็ก alignment (ไม่ใช่ GT); ยังไม่ผ่าน realism review. มี `build_synthetic_train.py` สำหรับสร้าง 450 ภาพ train-only หลัง export ผ่าน human-review gate พร้อมคัดเฉพาะ day-clean จาก 75 train cameras, คัดภาพไม่ซ้ำ, คงพิกัด/คลาสเดิม และบันทึก seed/hash/provenance แยก.

### 3.6 Triage, export และ training

Triage UI ที่ `triage_app.py` ทำงานบน `127.0.0.1`; ค่าเริ่มต้นแสดง 244 frames (`train_night_hard` 120 + validation 100 + held-out test 24), `--rapid-only` แสดง 144 hard/test frames และ `--all-frames` แสดงทั้ง 964; รองรับวาดกรอบ, class keys `1..4`, accept (`Space`/`A`), reject (`Backspace`), ลบด้วยคลิกขวา, undo (`Z`), ไปข้อเสนอ V3.6 (`P`), ดู original/synthetic preview (`D`) และ export JSON. Server พยายามบันทึก decisions ลง `triage_decisions.json` แบบ atomic ทุกครั้งที่ save; ถ้า runtime อนุญาตให้เขียนไฟล์จะ persist ฝั่ง server, ถ้าไม่อนุญาต browser จะเก็บ localStorage และ Export จะรวม state จาก browser กับ server. หลังใช้งานให้ตรวจ JSON ที่ดาวน์โหลดก่อนนำไป export. สถานะ decision ที่ไม่มีคน review ต้องเป็น pending และห้ามตีความการ accept frame ว่าเป็น human verification หากยังไม่ตรวจกล่องทั้งหมด.

`export_labels.py` สร้าง split-safe COCO และ YOLO labels, เติม camera ID ในชื่อไฟล์เพื่อป้องกัน collision (พบชื่อเดิมซ้ำ 1 คู่ใน manifest 964 แถว), ปฏิเสธ decision index/class/กรอบที่ผิด, และบันทึก `v4_dataset_manifest.json` พร้อม camera coverage/ความพร้อมก่อน train: `0 car, 1 motorcycle, 2 bus, 3 truck` ใน YOLO; COCO category IDs `1..4`. Test camera labels ถูก export ไป test split เท่านั้น. ตรวจจำนวนภาพ/กล่อง, class IDs, bounds, duplicate filenames, missing images และ camera intersections ก่อน upload.

Trainer `modal_train_v4.py` เป็น scaffold ที่มี preflight กล้อง 75/10/15, COCO mapping, image/box existence/bounds checks; CLI `--help` เคย parse ผ่าน แต่ยังไม่มี training run. เป้าหมายที่เสนอ:

- `BKK-RF-DETR-L`: RF-DETR Large, COCO export, resolution 672 (หรือ 704 หลัง memory probe), ~18 epochs, `lr=1e-4`, `lr_encoder=1e-5`, early stopping บน validation.
- `BKK-UVH26-YOLO11x`: UVH-26-MV-YOLOv11-X initialization, 4-class head, 30 epochs, `imgsz=640`, `lr0=5e-4`, `freeze=10`, `mosaic=.3`, `mixup=0`, `fliplr=.5`, `hsv_v=.35`.

ค่าดังกล่าวเป็น initial hyperparameters ไม่ใช่ค่าที่พิสูจน์ว่าเหมาะที่สุด. ตรวจ class head/weight compatibility, resume behavior, validation metric และ Modal image/package versions ก่อน train. Train RF-DETR และ YOLO แยก run/log; save best checkpoint + data/config/code hashes.

### 3.7 Showdown และการเลือกโมเดล

เปรียบเทียบ Friend 24h, V3.6 zero-shot, V4 adapted 2-model, V4 adapted 3-model บน image/timestamp/ROI เดียวกัน. รายงาน count MAE day/night/rain, class MAE แยก motorcycle/truck, precision/recall/mAP เมื่อมี human boxes, 18:00 foreground smoothness, failures, confidence intervals, latency/GPU seconds และ billed cost.

- Validation cameras ใช้เลือก checkpoint/threshold/2-model vs 3-model.
- Held-out test cameras ใช้ยืนยันตัวเลือกที่ถูก freeze แล้ว; ห้ามปรับโมเดลตามผล test แล้วอ้าง test เดิมเป็น unbiased.
- `gold_eval_24` ต้องมี human-verified boxes ก่อนรายงาน detection accuracy. Count agreement กับ Friend หรือ VLM เป็นคนละ metric.
- รายงาน paired frames และ bootstrap confidence interval; ระบุวันที่, frame exclusions, class definition, zero-count handling และ NZ filtering ให้ครบ.

### 3.8 Plan A/B และ deploy

- **Plan A:** RF-DETR-L ทุก tile ตาม config V3.6 ที่บันทึก, YOLO experts คงเดิม.
- **Plan B:** RF-DETR-L เฉพาะ `full` และ `night_deglare`; ตัด `far_mid`, `far_mid_deglare`, `lower_left_deglare`, `lower_right_deglare`; YOLO experts คง tiles เดิม.
- ต้อง replay fusion/postprocess จาก raw detections แยก A/B; การกรองหลัง fusion ไม่เท่ากับการไม่มี detections ก่อน fusion.
- แบ่ง worker 3–4 GPU เป็นเพียงแผน deployment จนกว่าจะวัดจริง. บันทึก GPU model, GPU seconds, wall time, memory, retries, concurrency และ billed Modal usage. แยก L40S/L4; อย่าอ้างต้นทุนจากจำนวน raw boxes.
- เมื่อเลือก winner แล้ว รัน 100 กล้อง/60,029 เฟรมแบบ resumable/sharded; รวม shards และตรวจ data contract: row count, unique keys, nulls, occupancy math and DATA_CONTRACT-compatible bounds (observed occupancy may exceed 1.0), timestamp/camera schema, class counts, crop/ROI behavior, temporal smoothness และ missing frames. Publish ผลให้ downstream หลัง validator ผ่านและบันทึก manifest.

## 4. แผนงานจากสถานะปัจจุบันจนจบ V4

1. **ปิด implementation CPU/UI:** ยืนยัน NMS rules ด้วย geometry+cameras, ทำงาน save/export durable, แสดง source ของกล่อง, ทำ synthetic preview ให้ตรงขอบเขตที่อ้าง.
2. **Human labeling:** เปิด triage; ตรวจ train-night proposals และแก้/ลบ/เติมกรอบ. ตรวจ gold-eval แยกต่างหาก. บันทึก JSON export.
3. **Preflight dataset:** export COCO/YOLO; ตรวจ 75/10/15, counts, category, bounds, filename collision และ provenance; สร้าง immutable manifest/hash.
4. **VLM rescue เฉพาะจำเป็น:** ตรวจ coordinate sanity ก่อน merge; human review ทุก proposal ที่นำเข้า.
5. **Train candidates:** ฝึก 2 experts บน Modal หลัง preflight ผ่าน; เก็บ checkpoints/logs.
6. **Validation showdown:** เลือก candidates จาก validation เท่านั้น; รัน ablations และวัด cost จริง.
7. **Frozen held-out evaluation:** ประเมินบน test cameras ที่ไม่ใช้ tune; สรุป confidence intervals และภาพตัวอย่าง.
8. **100-camera production run:** รัน winner แบบ parallel/resumable; validator ทุก shard และทั้ง output; สร้าง `vehicle_counts.parquet`, model/config/data manifest และรายงานส่งทีม.

## 5. สิ่งที่ยังต้องทำโดยผู้ใช้/ข้อจำกัดจริง

การตรวจวัตถุและกรอบในภาพต้องอาศัยการตัดสินใจของคน ไม่มีสิทธิ์อนุมานว่า 964 ภาพถูก label แล้วจากการสร้าง proposal. ตอนนี้ยังไม่มี `triage_decisions.json`; จึงยัง export labels ที่น่าเชื่อถือหรือเริ่ม training อย่างรับผิดชอบไม่ได้. ผู้ใช้สามารถเปิด UI แล้วตรวจ/ส่งออก annotations; หลังได้ไฟล์นั้น งาน preflight, training, showdown และ deploy จึงดำเนินต่อได้.

ยังไม่มีหลักฐานว่า package/weights ใช้ได้กับ remote trainer จนกว่าจะ run. เวลารวม `$2.60–$3.10`, train 25–30 นาที, deploy 15–20 นาที และ cost `$1.30–$1.80` เป็น estimates จากข้อความแนบ ไม่ใช่ quote/measurement ปัจจุบัน. ต้องรายงาน billed Modal usage จริง.

## 6. ไฟล์และ artifacts

- Decision/spec นี้: `03_cv_yolo_pipeline/V4_DOMAIN_ADAPTATION_DECISION_AND_EXECUTION.md`
- Dataset mining/split: `03_cv_yolo_pipeline/v4_active_learning/mine_v4_dataset.py`, `camera_split.json`, `selected_frames.parquet/.csv`
- Clean-image review: `triage_app.py`, `v36_proposals.json`, `triage_decisions.json` (จะเกิดหลัง human review)
- Export/train: `export_labels.py`, `modal_train_v4.py`
- Augmentation: `day_to_night_rain_aug.py`, `synthetic_rain_preview.jpg`
- V3.6 evidence: `recovered_v36_raw.parquet`, `recovered_v36_fused_boxes.parquet`, `recovered_v36_timing.json`, `recovered_v36_vlm_report.json`, `v36_cpu_nms_audit.json`, `v36_vlm_nms_consistency.json`, `canary_nms_before_after.jpg`
- Failure mining summary: `v4_active_learning/FRIEND_60K_FAILURE_AUDIT.md`

## 7. คำแนะนำสำหรับการตัดสินใจ

ทำ V4 ให้ครบในฐานะ domain-adaptation experiment ที่วัดผลได้ โดยรักษา V3.6 เป็น fallback. **ขั้นที่ทำต่อได้ทันทีคือเปิด triage และเก็บ human-reviewed decisions**; ห้ามอ้างว่า V4 ชนะ, ไม่ overfit, ถูกกว่า หรือพร้อมส่ง จนกว่า held-out evaluation และ 100-camera contract checks จะผ่าน. หลังได้ labels แล้วให้ทำขั้นตอนที่เหลือต่อเนื่องจนได้ checkpoint, scorecard, billed cost และ parquet ที่ตรวจ schema แล้ว.

## 8. V4 proposal inference completed on Modal (2026-11-26)

The V3.6 teacher pipeline was run on the exact 964 clean selected images, sharded across 100 cameras. Before inference, the sample generator was corrected to remove a duplicate timestamp that had been selected once as `day_clean_stratified` and again as `night_hard_failure_signal`; the regenerated manifest has 964 distinct `(cam_id,timestamp)` keys. The clean-image bundle contains 964 unique ZIP members. SHA-256 for both the manifest and bundle match the Modal run record, and the remote runner verified each extracted image against the bundle's per-image SHA-256 map.

Measured result from `v4_autolabel_timing.json`:

- Hardware: `NVIDIA L40S`; pipeline elapsed `351.16 s`, including setup, extraction, inference, and CPU proposal fusion; the camera inference loop itself logged `184.1 s`.
- Models: V3.6 YOLO26x, VisDrone YOLO11x, UVH-26 YOLO11x, BDD100K YOLO26m, and RF-DETR-L.
- Input: 964 frames from 100 cameras; 231,253 raw detections.
- Proposal fusion: class-wise/model-wise WBF from raw boxes yielded 35,540 review proposals across 962 frames. On the rapid-triage subset (120 hard-train + 24 held-out frames; the held-out subset is 12 daytime and 12 nighttime across all 15 test cameras), 144/144 frames have proposals (5,006 candidate boxes).
- These are **review proposals**, not the production ProbEn output, human labels, or accuracy scores. The two frames without proposal boxes must still be reviewed as possible empty frames or detector misses.
- Billed Modal cost was not exposed by the run output; do not substitute the old L40S hourly estimate for a billed amount.

The artifacts are `v4_active_learning/v4_proposals.json`, `v4_active_learning/v4_autolabel_timing.json`, and `v4_active_learning/selected_964_clean_images.zip`. The latest recorded manifest SHA-256 is `ee7302f409c9b07fbace4fb36cd4a212a9f7b6b82ac41a61da3364f8f67c58e1`; the bundle SHA-256 is `96261e15d00d452cad3d5693024c6ae122438d0cfe6e5af26f49b6d621cd30a6`. Both match the local files. The local triage server at `http://127.0.0.1:8790/` now loads `v4_proposals.json` and displays 244 review frames by default; `--rapid-only` selects 144 hard/test frames. Review the box proposals in each frame and correct or reject them; frame acceptance alone does not make these proposals ground truth.

The sampler now includes cam 26 at 20:30 and 21:00 and cam 136 at 18:36, plus blind cam 126 daytime and cam 1815 nighttime. An audit found the first test sample was accidentally all daytime; the test sampler is now fixed and verified at 12 day / 12 night across all 15 held-out cameras. The default 244-frame review is the human-label requirement; the 144-frame rapid review is a first-pass subset, not a complete training export: V4 training preflight requires human-reviewed coverage across all 75 train, 10 validation, and 15 held-out cameras. The 720 day-clean and 100 validation examples still need reviewed labels or a separately generated and audited teacher-label set before training can start. Held-out labels remain test-only.

## 9. Current review gate and reproducible auto-label record (2026-11-26)

The usable review queue is 244 frames by default: all 120 hard-night training candidates, all 100 validation candidates, and 24 balanced held-out examples (12 day/12 night across 15 cameras). `--rapid-only` shows 120 hard-night plus 24 held-out frames for a first pass, while `--all-frames` shows all 964. Training must not begin until validation and test have human-reviewed decisions; held-out images remain test-only. Train-day frames may use explicitly tagged `v36_teacher_pseudo` proposals when not manually reviewed. The exporter records source provenance, and the Modal preflight rejects teacher-labeled validation/test rows.

The latest valid L40S teacher inference completed on the regenerated, deduplicated manifest: 964 clean images, 231,253 raw detections, 35,540 WBF review proposals on 962 frames, and 351.16 seconds end-to-end pipeline time (184.1 seconds in the inference loop). On the 144 rapid subset, all frames had proposals (5,006 total boxes); the three anchored rain/night frames had 108 proposals. Modal billing was not returned, so no actual dollar cost is claimed. Proposals are not labels or accuracy evidence. Manifest and input-archive SHA-256 values are recorded in `v4_autolabel_timing.json` and checked against the local files.

The local UI implementation was repaired so its default filter is syntactically valid, and synthetic previews look up boxes by original manifest index even when the list is filtered. All current V4 Python files parse successfully. The restarted UI returned exactly 244 frames (120 hard-night, 100 validation, 24 held-out), every review frame had proposals, and both clean and synthetic image routes returned HTTP 200. The server uses browser localStorage as a backup if the host refuses filesystem writes; export JSON before closing the browser.
## 10. Prepared evaluation and production gates

Two offline tools now make the post-training decision auditable:

- `score_v4_candidates.py` accepts exact-frame predictions for Friend, V3.6 and V4 candidate systems. It calculates class/total count MAE, day/night and optional hourly weather-rain subset scores, box AP50/AP50:95 against human-reviewed COCO, camera-clustered bootstrap intervals, and Friend count MAE on the same frames. The 24-frame set remains exploratory, not enough for a city-wide performance claim.
- `validate_v4_contract.py` checks the 60,029 rows and exact frame keys against the valid image manifest, 13 canonical columns and dtypes, unique keys, finite/null/negative checks, class totals, PCU, occupancy math, image-area bounds and the 15% camera ROI floor. It reports evening counts/foreground means by hour.

The validator was run against the existing canonical `data/vehicle_counts.parquet`: PASS at 60,029 rows/100 cameras, exact keys, no nulls/negative counts/ROI-floor failures, and exact derived counts. It reports 10 rows with occupancy above 1.0, max 1.2703. This is valid under the repository's `DATA_CONTRACT.md` and current production baseline; that contract explicitly notes tall boxes can extend outside the ROI polygon. Therefore the draft V4 gate `max occupancy <= 1.0` must not be used without changing the shared contract and downstream expectations.

The two L40S training functions now submit via Modal `.spawn()` before waiting, so the independent RF-DETR and YOLO runs overlap rather than serialize; outputs are written to separate model directories. Modal's current function invocation guidance documents `.spawn()` as asynchronous; its volume documentation supports distinct-file concurrent writes and warns against same-file collisions. Training itself remains gated on the returned human labels.

The RF-DETR trainer explicitly passes `run_test=False`. Although the export carries a test directory for later scoring, no test metrics are computed during training or used for checkpoint selection; the held-out score is run only after model/threshold freeze. The current RF-DETR API exposes this flag and defaults it to false, but pinning the value makes the split boundary explicit.
## 11. Visual review artifacts and coordinate sanity (2026-11-26)

Three clean-source camera examples were rendered with the current fused V3.6 boxes after CPU replay of the same-class nested containment rules:

| Review image | Frame | V3.6 boxes before→after | Friend count | Interpretation |
|---|---:|---:|---:|---|
| `v4_active_learning/v4_review_renders/dev_01_cam26_0715.jpg` | cam 26, 2026-08-26 07:15:43 | 44→42 | 36 | Dense daytime scooter/vehicle scene; only 2 boxes removed in this example. |
| `v4_active_learning/v4_review_renders/dev_03_cam136_1836.jpg` | cam 136, 2026-08-25 18:36:12 | 22→21 | 24 | Evening example; 1 nested box removed. |
| `v4_active_learning/v4_review_renders/blind_cam126_day.jpg` | cam 126, 2026-08-25 10:30:00 | 18→16 | 14 | Blind daytime example; 2 boxes removed. |

These are targeted visual examples, not a full crowd-regression audit or accuracy score. Friend counts are reference output values, not manually verified truth.

The first Qwen3-VL coordinate-sanity pass used the cam 26 rainy-night anchor and cam 126 daytime blind frame. On the rainy frame, the returned 0..1000 coordinate order converted to 352×288 pixels and rendered in the expected image locations, confirming the scale/order plumbing. The first response included visible duplicate candidates. The initial 1024-token cap truncated the dense cam 126 response; it is invalid, not a zero count. The run was corrected to 4096 tokens and a robust JSON decoder; the second overlay showed many small/overlapping horizon candidates. This is direct evidence that Qwen outputs must remain dashed review proposals and must not be merged as trusted labels. The first 184-frame inference attempt completed and produced 184 visual overlays, but its final raw JSON write was missing, so the full structured responses were not retained. A recovery rerun was instrumented to checkpoint every five frames; it was stopped after 10/184 frames when observed throughput reached roughly 40–60 seconds/frame, to avoid allowing an unbounded duplicate GPU run. The recovered partial file is `v4_active_learning/v4_vlm_rescue_raw_partial_10of184.json`; it is not a full-set result. No billed dollar amount is claimed.

## 12. Current human-review handoff and recovered Qwen visuals (2026-11-26)

The 244-frame local triage service is running at `http://127.0.0.1:8790/`: 120 hard-night training candidates, 100 validation candidates, and 24 held-out examples. There are currently zero saved human decisions. The UI loads V3.6 boxes as editable proposals. Press `V` to toggle the Qwen overlay for frames where one exists (184/244 queue frames); the overlay is a rendered visual aid and not structured box data. Press `Space` or `A` to accept the visible/editable boxes and advance to the next undecided frame, `Backspace` to reject/clear and advance, right-click to remove a box, drag to add a box after selecting class `1`–`4`, and `Z` to undo. The progress counter and restart position follow saved decisions. The `V` key toggles the Qwen overlay; its raster boxes are visual aids, not editable structured detections. `D` toggles the synthetic preview. Save is automatic on accept/reject, with Export JSON available as a backup.

The 184 overlays from the completed first inference are preserved in `v4_active_learning/vlm_rescue_overlays/`. The exact raw structured response from that run was lost. The retry has a durable per-frame JSON checkpoint and was stopped at 10/184; this partial checkpoint must not be treated as complete coverage. Modal billing is unknown and should be checked in the Modal dashboard before another long GPU run. No V4 fine-tuning, held-out showdown, or 100-camera production deployment has started. The next dependency is user review and export of `triage_decisions.json`; after that, continue with dataset preflight and a cost-bounded VLM strategy.

## 13. Pre-review codebase audit & P0/P1/P2 remediation (2026-11-26)

Before human triage started, a full read-only codebase audit (`audit_export/V4_FULL_CODEBASE_AUDIT.md`) identified critical blockers in the raw proposal set, Triage UI, VLM merge schema, and downstream Modal/ProbEn scripts. All blockers have now been resolved:

- **Clean proposals (`filter_v4_proposals.py`):** Filtered `v4_proposals.json` (35,540 raw WBF boxes) into `v4_proposals_clean.json` (9,449 boxes across 948/964 frames, mean `9.80/frame`; `same_class_ios_gt_065` reduced from 15,086 to 35; `truck` share reduced from 17.0% to 7.38%; Cam 395 `348x261` clean at 11 boxes). Raw `v4_proposals.json` is retained unchanged for provenance.
- **Manifest CSV & VLM merge fixes:** Regenerated `selected_frames.csv` with clean LF line endings (exact 965 lines, 0 blank lines; recorded `manifest_csv_clean_sha256` in `v4_autolabel_timing.json`), and fixed `merge_vlm_rescue_v4.py` to support the `"results"` schema from `modal_vlm_rescue_v4.py` without `cv2` dependency.
- **Hardened Triage UI & Exporter:** Fixed `triage_app.py` (`D` now runs Pillow/NumPy adaptive deglare without crashing; `S` toggles synthetic night/rain; `V` toggles Qwen overlay; `R` toggles ROI; `A` strips `vlm_rescue` boxes; `undo` resets per frame; tiny `<3px` clicks are ignored and coordinates clamped; hover+`1..4` reclassifies; split filter + zoom + explicit persistence warning added) and `export_labels.py` (added COCO `supercategory`, portable ZIP fallback, `bkk_v4.yaml` + `dataset.yaml`, and enforced clean teacher-pseudo filtering).
- **Step 1 & 2/3-model ProbEn integration:** Added `align_rider_bike_boxes`, `box_in_roi_v4`, `prune_v4_footpoint_nms`, and `--profile v4_adapted` (removing zero-shot `Cal-DETR` penalty and solo `FAM_RTDETR` ban) to `v34_suite/postprocess_v3_proben_sahi.py`.
- **Modal runners & automated tests:** Hardened `modal_train_v4.py` (`libgl1`/`libglib2.0-0`, `VOL.reload()`, `/tmp/dataset.modal.yaml`), added `modal_eval_v4_showdown.py` and `modal_run_v4_100cams.py`, and verified the full CPU pipeline via `test_v4_pipeline.py`.
