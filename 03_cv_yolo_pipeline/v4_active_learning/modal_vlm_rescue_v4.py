"""Qwen3-VL V4 rescue proposals; output is review-only, never ground truth."""
from __future__ import annotations
import csv, io, json, re, time, zipfile
from pathlib import Path
import modal

APP = modal.App("bkk-pulse-v4-vlm-rescue")
VOLUME = modal.Volume.from_name("bkk-pulse-v34-vol")
MOUNT = "/vol"
IMAGE = (modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libglib2.0-0")
         .uv_pip_install("torch", "torchvision", "transformers>=5.0.0", "accelerate", "pillow", "opencv-python-headless")
         .env({"HF_HOME": "/vol/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"}))
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
CLASSES = {"car": 0, "motorcycle": 1, "bus": 2, "truck": 3}
PROMPT = '''Detect visible road vehicles in this fixed CCTV image. Return ONLY strict JSON, no markdown:
{"boxes":[{"class":"car|motorcycle|bus|truck","bbox_1000_xyxy":[x1,y1,x2,y2]}]}
Coordinates must be integers 0..1000 normalized to full image width/height, ordered [left,top,right,bottom]. Include each distinct visible vehicle once, including small/distant and vehicles mainly visible by headlights in rain. Exclude people, road markings, signs, and reflections without vehicles. If none, return {"boxes":[]}.
'''

def _deglare(image):
    import cv2, numpy as np
    from PIL import Image
    lab=cv2.cvtColor(np.asarray(image.convert("RGB")),cv2.COLOR_RGB2LAB)
    l,a,b=cv2.split(lab); l=cv2.createCLAHE(clipLimit=2.2,tileGridSize=(8,8)).apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2RGB))

def _parse(text,width,height):
    decoder=json.JSONDecoder(); payload=None
    for start,char in enumerate(text):
        if char!='{': continue
        try: payload,_=decoder.raw_decode(text[start:]); break
        except json.JSONDecodeError: continue
    if payload is None: return [],"json_invalid"
    boxes=[]
    for item in payload.get("boxes",[]):
        cls=str(item.get("class","")).strip().lower(); c=item.get("bbox_1000_xyxy")
        if cls not in CLASSES or not isinstance(c,list) or len(c)!=4: continue
        try: x1,y1,x2,y2=map(float,c)
        except (TypeError,ValueError): continue
        if not all(0<=v<=1000 for v in (x1,y1,x2,y2)) or x2<=x1 or y2<=y1: continue
        boxes.append({"x1":round(x1*width/1000,2),"y1":round(y1*height/1000,2),"x2":round(x2*width/1000,2),"y2":round(y2*height/1000,2),"cls":CLASSES[cls],"class":cls,"source":"vlm_rescue_candidate"})
    return boxes,"ok"
@APP.function(image=IMAGE,gpu="L40S",cpu=8,memory=32768,timeout=21600,volumes={MOUNT:VOLUME})
def infer_rescue(limit:int=184):
    import torch
    from PIL import Image,ImageDraw
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    started=time.perf_counter(); VOLUME.reload(); inp=Path(MOUNT)/"inputs/v4"; outdir=Path(MOUNT)/"outputs_v4_vlm_rescue"; outdir.mkdir(parents=True,exist_ok=True)
    with (inp/"selected_frames.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    if len(rows)!=964: raise ValueError(f"Expected 964 frames, got {len(rows)}")
    for manifest_index,row in enumerate(rows): row["manifest_index"]=str(manifest_index)
    by={(int(r["cam_id"]),r["timestamp"]):r for r in rows}; sanity=[]
    key=(26,"2026-08-25 20:30:42")
    if key not in by: raise ValueError(f"Missing rainy sanity frame {key}")
    sanity.append(by[key]); blind=[r for r in rows if int(r["cam_id"])==126 and r["split"]=="test" and int(r["hour"])<18]
    if not blind: raise ValueError("Missing blind cam 126 daytime frame")
    sanity.append(blind[0])
    eligible=[r for r in rows if r["sampling_reason"]=="night_hard_failure_signal" or r["split"]=="test" or (r["split"]=="validation" and int(r["hour"])>=18)]
    ordered=sanity+[r for r in eligible if r["clean_filename"] not in {x["clean_filename"] for x in sanity}]
    if len(ordered)!=184: raise ValueError(f"Expected 184 rescue frames, got {len(ordered)}")
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID,dtype="auto",device_map="auto"); processor=AutoProcessor.from_pretrained(MODEL_ID)
    results=[]; result_path=outdir/"v4_vlm_rescue_raw.json"
    with zipfile.ZipFile(inp/"selected_964_clean_images.zip") as z:
        for ix,row in enumerate(ordered[:limit] if limit>0 else ordered):
            image=_deglare(Image.open(io.BytesIO(z.read(row["image_zip_member"]))).convert("RGB")); w,h=image.size
            msg=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":PROMPT}]}]
            inputs=processor.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
            with torch.inference_mode(): generated=model.generate(**inputs,max_new_tokens=4096,do_sample=False)
            raw=processor.decode(generated[0][inputs["input_ids"].shape[-1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            boxes,status=_parse(raw,w,h); r={"manifest_index":int(row["manifest_index"]),"cam_id":int(row["cam_id"]),"timestamp":row["timestamp"],"split":row["split"],"sampling_reason":row["sampling_reason"],"image":row["clean_filename"],"width":w,"height":h,"model":MODEL_ID,"input_view":"LAB luminance CLAHE, no ROI overlay","parse_status":status,"raw_response":raw,"boxes":boxes,"semantics":"unverified proposals only; never ground truth"}; results.append(r)
            overlay=image.copy(); draw=ImageDraw.Draw(overlay); names={v:k for k,v in CLASSES.items()}
            for b in boxes: draw.rectangle((b["x1"],b["y1"],b["x2"],b["y2"]),outline=(255,0,255),width=2); draw.text((b["x1"],max(0,b["y1"]-12)),names[b["cls"]],fill=(255,0,255))
            stamp=row["timestamp"].replace(":","").replace(" ","_"); overlay.save(outdir/f"sanity_{ix+1}_cam{row['cam_id']}_{stamp}.jpg",quality=95)
            # Persist actual responses so interrupted Modal jobs can recover safely.
            temp_path=result_path.with_suffix(".json.tmp")
            expected=len(ordered[:limit] if limit>0 else ordered)
            temp_path.write_text(json.dumps({"model":MODEL_ID,"frames_completed":len(results),"expected_frames":expected,"seconds":round(time.perf_counter()-started,2),"results":results},ensure_ascii=False,indent=2),encoding="utf-8")
            temp_path.replace(result_path)
            if (ix+1)%5==0 or ix+1==expected: VOLUME.commit()
            print(json.dumps({"frame":ix+1,"of":len(ordered[:limit] if limit>0 else ordered),"cam_id":r["cam_id"],"timestamp":r["timestamp"],"parse_status":status,"candidate_boxes":len(boxes)},ensure_ascii=False),flush=True)
    return {"frames_completed":len(results),"expected_frames":len(ordered[:limit] if limit>0 else ordered),"seconds":round(time.perf_counter()-started,2),"result_path":str(result_path)}

@APP.local_entrypoint()
def main(limit:int=184):
    print(infer_rescue.remote(limit=limit))
