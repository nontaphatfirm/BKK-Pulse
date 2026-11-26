"""Local human box-label triage UI for the V4 selected frame manifest."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

HTML = r'''<!doctype html><meta charset="utf-8"><title>BKK-Pulse V4 Label Triage</title>
<style>
body{margin:0;background:#111;color:#eee;font:14px system-ui;overflow-x:auto}
header,footer{padding:8px 12px;background:#1e2024;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#warn{display:none;background:#8b1e1e;color:#fff;padding:6px 12px;font-weight:600;text-align:center}
#stage{display:flex;justify-content:center;align-items:center;min-height:74vh;padding:8px;overflow:auto}
canvas{display:block;cursor:crosshair;image-rendering:pixelated;border:1px solid #333}
button,select{padding:6px 10px;background:#2b2f36;color:#eee;border:1px solid #444;border-radius:4px;cursor:pointer}
button:hover{background:#3a404a}
#status{margin-left:auto;font-family:monospace}
.pill{padding:2px 6px;border-radius:4px;background:#2d333b;font-size:12px}
</style>
<div id="warn"></div>
<header>
  <button id="prev">← Prev</button>
  <button id="next">Next →</button>
  <button id="nextProp">Next proposal (P)</button>
  <select id="splitFilter" title="Filter queue">
    <option value="all">All (queue)</option>
    <option value="test">Held-out test (24)</option>
    <option value="validation">Validation (100)</option>
    <option value="night_hard_failure_signal">Train night/hard (120)</option>
    <option value="pending">Pending only</option>
  </select>
  <span id="meta"></span>
  <span id="progress" class="pill"></span>
  <span id="viewBadge" class="pill">View: Clean</span>
  <span id="status"></span>
</header>
<div id="stage"><canvas id="c"></canvas></div>
<footer>
  <span><b>1</b> car · <b>2</b> moto · <b>3</b> bus · <b>4</b> truck (hover+1-4 reclassifies) · Drag box · Right-click delete · <b>Z</b> undo · <b>Space</b> accept all · <b>A</b> accept V3.6-only · <b>Backspace</b> reject · <b>D</b> deglare · <b>V</b> Qwen · <b>S</b> synthetic · <b>R</b> ROI · <b>+/-</b> zoom</span>
  <button id="zoomOut">-</button><button id="zoomReset">100%</button><button id="zoomIn">+</button>
  <button id="save">Save</button>
  <button id="export">Export JSON</button>
</footer>
<script>
let allItems=[],items=[],i=0,img=new Image(),boxes=[],undo=[],drag=null,dragCur=null,cls=0,decision='pending',view=0,showRoi=true,hoverIdx=-1,zoom=2,isSaving=false;
const c=document.querySelector('#c'),ctx=c.getContext('2d'),warnEl=document.querySelector('#warn');
const CLS_NAMES=['car','motorcycle','bus','truck'];
const CLS_COLS=['#ff4444','#44ff44','#44aaff','#ffaa22'];
const VIEW_NAMES={0:'Clean',1:'LAB Deglare (D)',2:'Qwen Overlay (V)',3:'Synthetic Rain (S)'};

function showWarn(msg){if(!msg){warnEl.style.display='none';warnEl.textContent='';}else{warnEl.style.display='block';warnEl.textContent=msg;}}
function lsGet(k){try{return JSON.parse(localStorage.getItem('v4triage:'+k)||'null');}catch{return null;}}
function lsSet(k,v){try{localStorage.setItem('v4triage:'+k,JSON.stringify(v));return true;}catch{showWarn('Browser localStorage full; click Export JSON to save!');return false;}}
function savedDecision(x){return lsGet(x.frame_index)?.decision||x.decision_status||'pending';}
function updateProgress(){const done=allItems.filter(x=>savedDecision(x)!=='pending').length;document.querySelector('#progress').textContent=`reviewed ${done}/${allItems.length}`;}
function nextPending(from){for(let n=1;n<=items.length;n++){const j=(from+n)%items.length;if(savedDecision(items[j])==='pending')return j;}return from;}
function applyFilter(){
  const f=document.querySelector('#splitFilter').value;
  if(f==='all')items=allItems.slice();
  else if(f==='pending')items=allItems.filter(x=>savedDecision(x)==='pending');
  else if(f==='night_hard_failure_signal')items=allItems.filter(x=>x.sampling_reason==='night_hard_failure_signal');
  else items=allItems.filter(x=>x.split===f);
  if(!items.length)items=allItems.slice();
  const first=items.findIndex(x=>savedDecision(x)==='pending');
  i=first>=0?first:0;
  load();
}
async function loadList(){
  allItems=await (await fetch('/api/list')).json();
  updateProgress();
  applyFilter();
}
function applyZoom(){if(c.width&&c.height){c.style.width=(c.width*zoom)+'px';c.style.height=(c.height*zoom)+'px';}}
async function load(){
  if(!items.length)return;
  if(i<0)i=0;if(i>=items.length)i=items.length-1;
  undo=[];drag=null;dragCur=null;hoverIdx=-1;
  const x=items[i],key=x.frame_index;
  document.querySelector('#meta').textContent=`${i+1}/${items.length} cam ${x.cam_id} ${x.timestamp} ${x.split} · ${x.sampling_reason}${x.vlm_unreliable?` · VLM zero untrusted`:``}`;
  document.querySelector('#viewBadge').textContent='View: '+(VIEW_NAMES[view]||'Clean')+(view===2&&!x.has_vlm_overlay?' (no Qwen overlay)':'');
  img.src=`/image/${x.list_pos}?v=${view}`;
  const d=lsGet(key)||await fetch('/api/decision/'+key).then(r=>r.json());
  boxes=(d.boxes||x.proposal_boxes||[]).map(b=>({...b}));
  decision=d.decision||'pending';
  updateProgress();
  draw();
}
img.onload=()=>{c.width=img.naturalWidth;c.height=img.naturalHeight;applyZoom();draw();};
function canvasPt(e){
  const r=c.getBoundingClientRect();
  return{
    x:Math.max(0,Math.min(c.width,(e.clientX-r.left)*c.width/Math.max(1,r.width))),
    y:Math.max(0,Math.min(c.height,(e.clientY-r.top)*c.height/Math.max(1,r.height)))
  };
}
function draw(){
  if(!c.width||!c.height)return;
  ctx.drawImage(img,0,0);
  const x=items[i];
  if(showRoi&&x&&x.roi_polygons&&view!==2){
    ctx.save();ctx.strokeStyle='rgba(0,255,130,0.45)';ctx.lineWidth=1;
    x.roi_polygons.forEach(poly=>{
      if(!poly.length)return;
      ctx.beginPath();
      poly.forEach((pt,idx)=>{const px=pt[0]*c.width,py=pt[1]*c.height;if(idx===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);});
      ctx.closePath();ctx.stroke();
    });
    ctx.restore();
  }
  boxes.forEach((b,n)=>{
    const isVlm=String(b.source||'').startsWith('vlm');
    const col=isVlm?'#d46bff':(CLS_COLS[b.cls]||'#fff');
    ctx.strokeStyle=col;
    ctx.lineWidth=(n===hoverIdx)?3:1.5;
    ctx.setLineDash(isVlm?[5,3]:[]);
    ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);
    ctx.setLineDash([]);
    ctx.fillStyle=col;
    ctx.font='10px monospace';
    ctx.fillText((isVlm?'VLM ':'')+(CLS_NAMES[b.cls]||'?'),b.x1,Math.max(9,b.y1-2));
  });
  if(drag&&dragCur){
    ctx.save();ctx.strokeStyle=CLS_COLS[cls]||'#fff';ctx.lineWidth=1.5;ctx.setLineDash([4,2]);
    ctx.strokeRect(Math.min(drag.x,dragCur.x),Math.min(drag.y,dragCur.y),Math.abs(dragCur.x-drag.x),Math.abs(dragCur.y-drag.y));
    ctx.restore();
  }
  let hovInfo='';
  if(hoverIdx>=0&&boxes[hoverIdx]){
    const hb=boxes[hoverIdx];
    hovInfo=` | hover: ${CLS_NAMES[hb.cls]} p=${hb.p??1} m=${(hb.support_models||[]).length} (${hb.source||'manual'})`;
  }
  document.querySelector('#status').textContent=`${decision} · ${boxes.length} boxes · draw=${CLS_NAMES[cls]}${hovInfo}`;
}
c.onmousemove=e=>{
  const pt=canvasPt(e);
  if(drag){dragCur=pt;draw();return;}
  let best=-1,bestArea=1e18;
  boxes.forEach((b,n)=>{
    if(pt.x>=b.x1&&pt.x<=b.x2&&pt.y>=b.y1&&pt.y<=b.y2){
      const a=(b.x2-b.x1)*(b.y2-b.y1);
      if(a<bestArea){bestArea=a;best=n;}
    }
  });
  if(best!==hoverIdx){hoverIdx=best;draw();}
};
c.onmouseleave=()=>{if(hoverIdx!==-1){hoverIdx=-1;draw();}};
c.oncontextmenu=e=>{
  e.preventDefault();
  const pt=canvasPt(e);
  let best=-1,bestArea=1e18;
  boxes.forEach((b,n)=>{
    if(pt.x>=b.x1&&pt.x<=b.x2&&pt.y>=b.y1&&pt.y<=b.y2){
      const a=(b.x2-b.x1)*(b.y2-b.y1);
      if(a<bestArea){bestArea=a;best=n;}
    }
  });
  if(best>=0){undo.push(JSON.stringify(boxes));boxes.splice(best,1);hoverIdx=-1;draw();}
};
c.onmousedown=e=>{if(e.button!==0)return;drag=canvasPt(e);dragCur=drag;};
c.onmouseup=e=>{
  if(!drag)return;
  const pt=canvasPt(e);
  const x1=Math.max(0,Math.min(pt.x,drag.x)),y1=Math.max(0,Math.min(pt.y,drag.y));
  const x2=Math.min(c.width,Math.max(pt.x,drag.x)),y2=Math.min(c.height,Math.max(pt.y,drag.y));
  drag=null;dragCur=null;
  if((x2-x1)<3||(y2-y1)<3){draw();return;}
  undo.push(JSON.stringify(boxes));
  boxes.push({x1:Number(x1.toFixed(2)),y1:Number(y1.toFixed(2)),x2:Number(x2.toFixed(2)),y2:Number(y2.toFixed(2)),cls,source:'manual',p:1.0,support_models:[]});
  draw();
};
async function save(advance=false){
  if(isSaving||!items.length)return;
  isSaving=true;
  try{
    const x=items[i],key=x.frame_index;
    const cleanBoxes=boxes.filter(b=>(b.x2-b.x1)>=2&&(b.y2-b.y1)>=2);
    boxes=cleanBoxes;
    const d={boxes:cleanBoxes,decision};
    lsSet(key,d);
    document.querySelector('#status').textContent='saving '+(i+1)+'/'+items.length;
    const resp=await fetch('/api/decision/'+key,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
    if(!resp.ok){showWarn('Server save failed (HTTP '+resp.status+'); click Export JSON before closing!');return;}
    const res=await resp.json();
    if(!res.persisted)showWarn('Server disk save unavailable (persisted=false); click Export JSON before closing!');
    else showWarn('');
    x.decision_status=decision;
    updateProgress();
    if(advance){
      const j=nextPending(i);
      if(j!==i){i=j;await load();return;}
    }
    draw();
  }catch(err){
    showWarn('Save error ('+err+'); click Export JSON before closing!');
  }finally{isSaving=false;}
}
document.querySelector('#splitFilter').onchange=applyFilter;
document.querySelector('#prev').onclick=()=>{i--;load();};
document.querySelector('#next').onclick=()=>{i++;load();};
document.querySelector('#nextProp').onclick=()=>{for(let n=1;n<=items.length;n++){const j=(i+n)%items.length;if(items[j].proposal_boxes?.length){i=j;break;}}load();};
document.querySelector('#zoomIn').onclick=()=>{zoom=Math.min(4,zoom+0.5);applyZoom();};
document.querySelector('#zoomOut').onclick=()=>{zoom=Math.max(1,zoom-0.5);applyZoom();};
document.querySelector('#zoomReset').onclick=()=>{zoom=2;applyZoom();};
document.querySelector('#save').onclick=()=>save(false);
document.querySelector('#export').onclick=exportAll;
async function exportAll(){
  let d=await fetch('/api/decisions').then(r=>r.json());
  try{
    for(let k=0;k<localStorage.length;k++){
      const key=localStorage.key(k);
      if(key&&key.startsWith('v4triage:'))d[key.split(':')[1]]=JSON.parse(localStorage.getItem(key));
    }
  }catch{}
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));
  a.download='triage_decisions.json';a.click();URL.revokeObjectURL(a.href);
}
window.onkeydown=e=>{
  if(e.target&&['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
  if(['1','2','3','4'].includes(e.key)){
    cls=Number(e.key)-1;
    if(hoverIdx>=0&&boxes[hoverIdx]){undo.push(JSON.stringify(boxes));boxes[hoverIdx]={...boxes[hoverIdx],cls,source:'manual'};}
    draw();return;
  }
  const k=e.key.toLowerCase();
  if(k==='p'){for(let n=1;n<=items.length;n++){const j=(i+n)%items.length;if(items[j].proposal_boxes?.length){i=j;break;}}load();}
  else if(e.key==='ArrowRight'){i++;load();}
  else if(e.key==='ArrowLeft'){i--;load();}
  else if(e.key===' '){e.preventDefault();decision='accept';save(true);}
  else if(k==='a'){e.preventDefault();undo.push(JSON.stringify(boxes));boxes=boxes.filter(b=>!String(b.source||'').startsWith('vlm'));decision='accept';save(true);}
  else if(e.key==='Backspace'){e.preventDefault();undo.push(JSON.stringify(boxes));decision='reject';boxes=[];save(true);}
  else if(k==='d'){view=(view===1?0:1);load();}
  else if(k==='v'){view=(view===2?0:2);load();}
  else if(k==='s'){view=(view===3?0:3);load();}
  else if(k==='r'){showRoi=!showRoi;draw();}
  else if(e.key==='='||e.key==='+'){zoom=Math.min(4,zoom+0.5);applyZoom();}
  else if(e.key==='-'){zoom=Math.max(1,zoom-0.5);applyZoom();}
  else if(e.key==='0'){zoom=2;applyZoom();}
  else if(k==='z'&&undo.length){boxes=JSON.parse(undo.pop());hoverIdx=-1;draw();}
};
loadList();
</script>'''


def _deglare_pil(im: Image.Image) -> Image.Image:
    """Pure-NumPy/Pillow luminance adaptive glare suppression and shadow recovery."""
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    y = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    local_mean = np.asarray(
        Image.fromarray(np.clip(y, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(8.0)),
        dtype=np.float32,
    )
    over = np.maximum(0.0, y - 180.0)
    y_sup = y - 0.55 * over
    shadow_boost = np.clip((165.0 - y) / 110.0, 0.0, 1.0)
    detail = y - local_mean
    y_target = np.clip(y_sup + shadow_boost * (28.0 + 0.85 * detail), 0.0, 255.0)
    scale = y_target / np.maximum(y, 1.0)
    out = np.clip(rgb * scale[:, :, None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def _sanitize_boxes(boxes: list[dict], width: int, height: int) -> list[dict]:
    cleaned: list[dict] = []
    for b in boxes:
        if not isinstance(b, dict):
            continue
        try:
            cls = int(b["cls"])
            x1 = max(0.0, min(float(width), float(b["x1"])))
            y1 = max(0.0, min(float(height), float(b["y1"])))
            x2 = max(0.0, min(float(width), float(b["x2"])))
            y2 = max(0.0, min(float(height), float(b["y2"])))
        except (KeyError, TypeError, ValueError):
            continue
        if cls not in (0, 1, 2, 3) or x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        item = dict(b)
        item.update({"cls": cls, "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2)})
        cleaned.append(item)
    return cleaned


def _read_image_bytes(row: dict, fallback_zip: Path | None) -> bytes:
    zip_path = Path(str(row.get("image_zip_path", "")))
    if not zip_path.is_file() and fallback_zip is not None and fallback_zip.is_file():
        zip_path = fallback_zip
    with ZipFile(zip_path) as z:
        return z.read(row["image_zip_member"])


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        path = u.path
        if path == "/":
            return self.send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/health":
            return self.send_bytes(
                json.dumps(
                    {
                        "ok": True,
                        "frames": len(self.server.rows),
                        "decisions": len(self.server.decisions),
                        "vlm_overlays": len(self.server.vlm_overlays),
                        "proposals_file": str(self.server.proposals_path),
                    }
                ).encode("utf-8"),
                "application/json",
            )
        if path == "/api/list":
            rows = []
            for pos, r in enumerate(self.server.rows):
                m_idx = int(r["manifest_index"])
                cam_roi = self.server.rois.get(str(r["cam_id"]), {}).get("polygons_norm", [])
                rows.append(
                    dict(
                        r,
                        list_pos=pos,
                        frame_index=m_idx,
                        decision_status=self.server.decisions.get(str(m_idx), {}).get("decision", "pending"),
                        proposal_boxes=self.server.proposals.get(str(m_idx), []),
                        has_vlm_overlay=m_idx in self.server.vlm_overlays,
                        roi_polygons=cam_roi,
                        **self.server.vlm_audit.get(str(m_idx), {}),
                    )
                )
            return self.send_bytes(json.dumps(rows).encode("utf-8"), "application/json")
        if path.startswith("/api/decision/"):
            ix = int(path.rsplit("/", 1)[1])
            d = self.server.decisions.get(str(ix), {})
            return self.send_bytes(json.dumps(d).encode("utf-8"), "application/json")
        if path == "/api/decisions":
            return self.send_bytes(json.dumps(self.server.decisions, ensure_ascii=False).encode("utf-8"), "application/json")
        if path.startswith("/image/"):
            try:
                ix = int(path.rsplit("/", 1)[1])
                r = self.server.rows[ix]
                data = _read_image_bytes(r, self.server.images_zip)
                view_mode = parse_qs(u.query).get("v", ["0"])[0]
                if view_mode == "2":
                    overlay_path = self.server.vlm_overlays.get(int(r["manifest_index"]))
                    if overlay_path and overlay_path.exists():
                        data = overlay_path.read_bytes()
                elif view_mode == "1":
                    with Image.open(io.BytesIO(data)) as im:
                        deglared = _deglare_pil(im)
                        out = io.BytesIO()
                        deglared.save(out, format="JPEG", quality=92)
                        data = out.getvalue()
                elif view_mode == "3":
                    sys.path.insert(0, str(Path(__file__).parent))
                    from day_to_night_rain_aug import augment

                    with Image.open(io.BytesIO(data)) as im:
                        manifest_index = int(r["manifest_index"])
                        aug_im = augment(im, self.server.proposals.get(str(manifest_index), []), seed=20261126 + manifest_index)
                        out = io.BytesIO()
                        aug_im.save(out, format="JPEG", quality=90)
                        data = out.getvalue()
                return self.send_bytes(data, "image/jpeg")
            except Exception as exc:
                return self.send_bytes(json.dumps({"error": str(exc)}).encode("utf-8"), "application/json", status=500)
        self.send_error(404)

    def do_POST(self) -> None:
        ix = self.path.rsplit("/", 1)[1]
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            ix_int = int(ix)
            ix = str(ix_int)
        except ValueError:
            return self.send_error(400, "Invalid frame index")
        if (
            not isinstance(payload, dict)
            or payload.get("decision") not in ("accept", "reject", "pending")
            or not isinstance(payload.get("boxes", []), list)
        ):
            return self.send_error(400, "Invalid decision payload")

        dims = self.server.dims_by_index.get(ix_int, (352, 288))
        payload["boxes"] = _sanitize_boxes(payload.get("boxes", []), dims[0], dims[1])
        self.server.decisions[ix] = payload
        persisted = False
        try:
            self.server.out.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=self.server.out.name + ".", suffix=".tmp", dir=str(self.server.out.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self.server.decisions, f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.server.out)
                persisted = True
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        except OSError:
            pass
        self.send_bytes(json.dumps({"ok": True, "persisted": persisted}).encode("utf-8"), "application/json")

    def log_message(self, *args) -> None:
        pass


def build_server(args: argparse.Namespace) -> HTTPServer:
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [dict(r, manifest_index=i) for i, r in enumerate(all_rows) if r.get("image_exists", "").lower() == "true"]
    if not args.all_frames:
        reasons = (
            ("night_hard_failure_signal", "heldout_test_stratified")
            if args.rapid_only
            else ("night_hard_failure_signal", "validation_stratified", "heldout_test_stratified")
        )
        rows = [r for r in rows if r.get("sampling_reason") in reasons]
    if not rows:
        raise SystemExit("No selected frames with available images; rerun mine_v4_dataset.py with --image-zip-dir.")
    for r in rows:
        r["cam_id"] = int(r["cam_id"])

    proposals_path = args.proposals
    if not proposals_path.exists():
        fallback_p = Path(__file__).with_name("v4_proposals.json")
        if fallback_p.exists():
            proposals_path = fallback_p

    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    srv.rows = rows
    srv.out = args.out
    srv.images_zip = args.images_zip
    srv.proposals_path = proposals_path
    srv.decisions = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    srv.proposals = json.loads(proposals_path.read_text(encoding="utf-8")) if proposals_path.exists() else {}
    srv.vlm_audit = json.loads(args.vlm_audit.read_text(encoding="utf-8")) if args.vlm_audit.exists() else {}
    srv.rois = json.loads(args.rois.read_text(encoding="utf-8")).get("cameras", {}) if args.rois.exists() else {}
    srv.dims_by_index = {int(r["manifest_index"]): (int(float(r["width"])), int(float(r["height"]))) for r in rows}
    srv.vlm_overlays = {}
    if args.vlm_overlays_dir and args.vlm_overlays_dir.exists():
        by_key = {(int(r["cam_id"]), r["timestamp"]): int(r["manifest_index"]) for r in rows}
        for path in args.vlm_overlays_dir.glob("sanity_*_cam*_*.jpg"):
            m = re.fullmatch(r"sanity_\d+_cam(\d+)_(\d{4}-\d{2}-\d{2})_(\d{6})\.jpg", path.name)
            if m:
                stamp = f"{m.group(2)} {m.group(3)[:2]}:{m.group(3)[2:4]}:{m.group(3)[4:6]}"
                ix = by_key.get((int(m.group(1)), stamp))
                if ix is not None:
                    srv.vlm_overlays[ix] = path
    for row in rows:
        row["proposal_boxes"] = srv.proposals.get(str(row["manifest_index"]), [])
    return srv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    default_props = base / "v4_proposals_clean.json"
    if not default_props.exists():
        default_props = base / "v4_proposals.json"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=base / "selected_frames.csv")
    p.add_argument("--out", type=Path, default=base / "triage_decisions.json")
    p.add_argument("--proposals", type=Path, default=default_props)
    p.add_argument("--images-zip", type=Path, default=base / "selected_964_clean_images.zip")
    p.add_argument("--rois", type=Path, default=base.parent / "v34_suite" / "camera_rois_fixed.json")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--vlm-audit", type=Path, default=base / "v4_vlm_frame_audit.json")
    p.add_argument("--vlm-overlays-dir", type=Path, default=base / "vlm_rescue_overlays")
    p.add_argument("--all-frames", action="store_true", help="Review all 964 selected frames")
    p.add_argument("--rapid-only", action="store_true", help="Review only 120 hard-night + 24 held-out frames, skipping validation")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    srv = build_server(args)
    print(
        f"Triage ready: http://127.0.0.1:{args.port}/ ({len(srv.rows)} frames; "
        f"proposals={srv.proposals_path.name}, overlays={len(srv.vlm_overlays)}, "
        f"all-frames={args.all_frames}, rapid-only={args.rapid_only})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
