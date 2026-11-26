"""CPU replay of the V4 motorcycle/4W containment rules on fused V3.6 canary boxes."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np,pandas as pd

def ios(a,b):
 x=max(0.,min(a[2],b[2])-max(a[0],b[0]));y=max(0.,min(a[3],b[3])-max(a[1],b[1]));inter=x*y
 return inter/max(1e-9,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
def prune(boxes):
 boxes=sorted(boxes,key=lambda z:(z['p'],z.get('n_models',1)),reverse=True);keep=[];removed=0
 for b in boxes:
  drop=False
  for a in keep:
   if a['cls']!=b['cls']:continue
   ov=ios(a['xyxy'],b['xyxy']);ax1,ay1,ax2,ay2=a['xyxy'];bx1,by1,bx2,by2=b['xyxy'];wa=max(1.,ax2-ax1);ha=max(1.,ay2-ay1);wb=max(1.,bx2-bx1);hb=max(1.,by2-by1);xa=(ax1+ax2)/2;xb=(bx1+bx2)/2;da=math.hypot(wa,ha);db=math.hypot(wb,hb);xios=max(0.,min(ax2,bx2)-max(ax1,bx1))/max(1.,min(wa,wb));foot=math.hypot(xa-xb,ay2-by2)/max(1e-6,min(da,db));aligned=abs(ay2-by2)<=.25*max(ha,hb)
   if b['cls']==1:
    duplicate=(ov>=.68 and xios>=.65 and aligned) or (ov>=.78 and foot<=.38) or ov>=.85
   else:
    aa=wa*ha;ab=wb*hb;duplicate=(ov>=.75 and min(aa,ab)<.55*max(aa,ab)) or ov>=.84
   if duplicate:drop=True;break
  if drop:removed+=1
  else:keep.append(b)
 return keep,removed

def main():
 p=argparse.ArgumentParser();p.add_argument('--boxes',type=Path,default=Path(__file__).with_name('recovered_v36_raw.parquet'));p.add_argument('--fused',type=Path,default=Path(__file__).with_name('v36_teacher_boxes.parquet'));a=p.parse_args()
 # Unit-like geometry checks: nested vertical moto removed; adjacent scooters remain.
 dup=[{'cls':1,'xyxy':(20,10,50,60),'p':.9},{'cls':1,'xyxy':(23,30,48,60),'p':.7}];adj=[{'cls':1,'xyxy':(20,10,40,60),'p':.9},{'cls':1,'xyxy':(40,10,60,60),'p':.8}]
 assert len(prune(dup)[0])==1;assert len(prune(adj)[0])==2
 d=pd.read_parquet(a.fused);d['timestamp']=pd.to_datetime(pd.to_datetime(d.ts_int,unit='us')); summaries=[];pairs=0;afterpairs=0;rm=0;before=len(d);after=0
 for key,g in d.groupby(['cam_id','ts_int'],sort=False):
  boxes=[{'cls':int(r.cls_id),'xyxy':(float(r.x1),float(r.y1),float(r.x2),float(r.y2)),'p':float(r.p_fused)} for r in g.itertuples()]
  for i,x in enumerate(boxes):
   for y in boxes[i+1:]:
    if x['cls']==y['cls'] and ios(x['xyxy'],y['xyxy'])>.65:pairs+=1
  kept,n=prune(boxes);rm+=n;after+=len(kept)
  for i,x in enumerate(kept):
   for y in kept[i+1:]:
    if x['cls']==y['cls'] and ios(x['xyxy'],y['xyxy'])>.65:afterpairs+=1
  summaries.append({'cam_id':int(key[0]),'timestamp':str(key[1]),'before':len(boxes),'after':len(kept),'removed':n})
 print(json.dumps({'source_rows':before,'frames':len(summaries),'pairs_ios_gt_065_before':pairs,'pairs_ios_gt_065_after':afterpairs,'removed_by_rule':rm,'remaining_boxes':after,'self_check':'pass','cam_ids':sorted(d.cam_id.unique().tolist())},indent=2))
if __name__=='__main__':main()
