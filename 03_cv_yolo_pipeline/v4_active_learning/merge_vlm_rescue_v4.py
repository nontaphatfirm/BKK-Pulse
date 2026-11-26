"""Merge Qwen VLM proposals into the human review queue; never labels or GT."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import cv2,numpy as np,pandas as pd


def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ab=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(aa+ab-inter,1e-9),inter/max(min(aa,ab),1e-9)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('selected_frames.csv')); p.add_argument('--raw',type=Path,required=True); p.add_argument('--proposals',type=Path,default=Path(__file__).with_name('v4_proposals.json')); p.add_argument('--rois',type=Path,default=Path(__file__).parents[1]/'v34_suite'/'camera_rois_fixed.json'); p.add_argument('--friend-parquet',type=Path,default=Path(__file__).parents[2]/'data'/'vehicle_counts.parquet'); p.add_argument('--out',type=Path,default=Path(__file__).with_name('v4_proposals_with_vlm.json')); a=p.parse_args()
    rows=list(csv.DictReader(a.manifest.open(encoding='utf-8-sig',newline=''))); raw=json.loads(a.raw.read_text(encoding='utf-8')); merged=json.loads(a.proposals.read_text(encoding='utf-8')); rois=json.loads(a.rois.read_text(encoding='utf-8'))['cameras']; friend=pd.read_parquet(a.friend_parquet); friend['timestamp']=pd.to_datetime(friend.timestamp); friend_map={(int(r.cam_id),pd.Timestamp(r.timestamp)):int(r.total_vehicle_count) for r in friend.itertuples()}
    totals={'vlm_frames':len(raw['frames']),'parsed_frames':0,'raw_boxes':0,'roi_rejected':0,'overlap_rejected':0,'vlm_duplicate_rejected':0,'kept_candidates':0,'malformed_frames':0}
    frame_audit={}
    for frame in raw['frames']:
        ix=int(frame['manifest_index']); w,h=int(frame['width']),int(frame['height']); text=frame.get('raw_response','')
        try: payload=json.JSONDecoder().raw_decode(text.lstrip())[0]; boxes=payload['boxes']
        except (ValueError,KeyError,TypeError): totals['malformed_frames']+=1; continue
        totals['parsed_frames']+=1; totals['raw_boxes']+=len(boxes); seen_vlm=[]
        cam=int(frame['cam_id']); frame_ts=pd.Timestamp(frame['timestamp']); friend_total=friend_map.get((cam,frame_ts)); v36_total=len(merged.get(str(ix),[]))
        frame_audit[str(ix)]={'cam_id':cam,'timestamp':str(frame_ts),'vlm_total':len(boxes),'friend_total':friend_total,'v36_total':v36_total,'vlm_unreliable':bool(len(boxes)==0 and friend_total is not None and min(friend_total,v36_total)>=5)}
        boxes=sorted(boxes,key=lambda b:(float(b['bbox_1000_xyxy'][2])-float(b['bbox_1000_xyxy'][0]))*(float(b['bbox_1000_xyxy'][3])-float(b['bbox_1000_xyxy'][1])),reverse=True)
        cam_rois=rois[str(frame['cam_id'])]['polygons_norm']; mask=np.zeros((h,w),np.uint8)
        for poly in cam_rois:
            pts=np.array([[round(float(x)*w),round(float(y)*h)] for x,y in poly],np.int32)
            cv2.fillPoly(mask,[pts],1)
        for box in boxes:
            cls=box['class']; x1,y1,x2,y2=map(float,box['bbox_1000_xyxy']); coords=[x1*w/1000,y1*h/1000,x2*w/1000,y2*h/1000]
            xa,ya,xb,yb=[int(round(v)) for v in coords]; xa=max(0,min(w,xa)); xb=max(0,min(w,xb)); ya=max(0,min(h,ya)); yb=max(0,min(h,yb))
            if xb<=xa or yb<=ya: continue
            roi_frac=float(mask[ya:yb,xa:xb].mean()) if mask[ya:yb,xa:xb].size else 0
            if roi_frac<.20: totals['roi_rejected']+=1; continue
            overlaps=False
            for existing in merged.get(str(ix),[]):
                _,ios=iou(coords,[existing['x1'],existing['y1'],existing['x2'],existing['y2']])
                ov,_=iou(coords,[existing['x1'],existing['y1'],existing['x2'],existing['y2']])
                if ov>=.30 or ios>=.55: overlaps=True; break
            if overlaps: totals['overlap_rejected']+=1; continue
            duplicate=False
            for old_cls,old_coords in seen_vlm:
                ov,ios=iou(coords,old_coords)
                if cls==old_cls and (ov>=.55 or ios>=.75): duplicate=True; break
            if duplicate: totals['vlm_duplicate_rejected']+=1; continue
            seen_vlm.append((cls,coords))
            merged.setdefault(str(ix),[]).append({'x1':round(coords[0],2),'y1':round(coords[1],2),'x2':round(coords[2],2),'y2':round(coords[3],2),'cls':{'car':0,'motorcycle':1,'bus':2,'truck':3}[cls],'p':0.0,'source':'vlm_rescue_candidate','support_models':[],'roi_frac':round(roi_frac,3),'needs_human_review':True})
            totals['kept_candidates']+=1
    a.out.write_text(json.dumps(merged,ensure_ascii=False,indent=2),encoding='utf-8')
    frame_audit_path=a.out.with_name('v4_vlm_frame_audit.json'); frame_audit_path.write_text(json.dumps(frame_audit,ensure_ascii=False,indent=2),encoding='utf-8')
    totals['vlm_unreliable_zero_frames']=sum(bool(v['vlm_unreliable']) for v in frame_audit.values())
    report={'filter_summary':totals,'semantics':'VLM and V3.6 boxes are review proposals only; no automatic GT labels','filter_rules':'keep Qwen box only when ROI fraction >=0.20 and IoU<0.30 and IoS<0.55 against every V3.6 proposal on frame','frame_audit_file':str(frame_audit_path),'unimplemented_constraint':'Perspective expected-area bounds are not enforced because no camera-calibrated expected-area prior is available; human review is mandatory'}
    a.out.with_name('v4_vlm_merge_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
