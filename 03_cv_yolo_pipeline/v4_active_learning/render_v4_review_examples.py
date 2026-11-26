"""Render fixed V3.6 canary examples for manual V4 review, with CPU NMS replay."""
from __future__ import annotations
import sys,zipfile
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from cpu_canary_replay import prune

EXAMPLES=[(26,'2026-08-26 07:15:43','dev_01_cam26_0715'),(136,'2026-08-25 18:36:12','dev_03_cam136_1836'),(126,'2026-08-25 10:30:00','blind_cam126_day')]

def main():
    root=HERE.parents[1]
    boxes=pd.read_parquet(HERE/'recovered_v36_fused_boxes.parquet')
    boxes['timestamp']=pd.to_datetime(boxes['ts_int'],unit='us')
    manifest=pd.read_parquet(root/'Dataset_Clean_V1'/'image_quality_manifest.parquet')
    manifest['timestamp']=pd.to_datetime(manifest.timestamp)
    counts=pd.read_parquet(root/'data'/'vehicle_counts.parquet');counts['timestamp']=pd.to_datetime(counts.timestamp)
    source_zip=Path(r'C:\Users\prani\Documents\01_University\Project\BKK-Pulse\_drive_analysis\BKK-Pulse_Drive\Dataset_Clean_V2_Final\cctv_images.zip')
    out=Path(r'C:\\Users\\prani\\AppData\\Local\\Temp\\bkk_pulse_v4_review_renders')
    colors={0:(255,55,55),1:(50,235,90),2:(60,150,255),3:(255,175,30)};names={0:'car',1:'motorcycle',2:'bus',3:'truck'}
    with zipfile.ZipFile(source_zip) as archive:
      for cam,stamp,label in EXAMPLES:
        ts=pd.Timestamp(stamp);m=manifest[(manifest.cam_id.astype(int)==cam)&(manifest.timestamp==ts)]
        if m.empty:raise ValueError(f'Clean image missing from quality manifest: {cam} {ts}')
        member=str(m.iloc[0].clean_rel_path)
        image=Image.open(archive.open(member)).convert('RGB')
        g=boxes[(boxes.cam_id.astype(int)==cam)&(boxes.timestamp==ts)]
        before=[{'cls':int(r.cls_id),'xyxy':(float(r.x1),float(r.y1),float(r.x2),float(r.y2)),'p':float(r.p_fused)} for r in g.itertuples()]
        kept,removed=prune(before)
        draw=ImageDraw.Draw(image)
        for b in kept:
            x1,y1,x2,y2=b['xyxy'];draw.rectangle((x1,y1,x2,y2),outline=colors[b['cls']],width=2);draw.text((x1,max(0,y1-11)),names[b['cls']],fill=colors[b['cls']])
        row=counts[(counts.cam_id.astype(int)==cam)&(counts.timestamp==ts)]
        friend_total=int(row.total_vehicle_count.iloc[0]) if len(row) else None
        draw.rectangle((0,0, image.width,22),fill=(0,0,0));draw.text((4,4),f'{label} | V3.6 CPU-NMS {len(before)} -> {len(kept)} | Friend count={friend_total}',fill='white')
        image.save(out/f'{label}.jpg',quality=95)
        print(f'{label}: member={member} boxes={len(before)}->{len(kept)} removed={removed} friend={friend_total}')
if __name__=='__main__':main()
