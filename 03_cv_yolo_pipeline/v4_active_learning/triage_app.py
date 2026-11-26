"""Local human box-label triage UI for the V4 selected frame manifest."""
from __future__ import annotations
import argparse,csv,json,io,os,tempfile,sys
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from zipfile import ZipFile

HTML=r'''<!doctype html><meta charset="utf-8"><title>BKK-Pulse V4 Label Triage</title>
<style>body{margin:0;background:#111;color:#eee;font:15px system-ui}header,footer{padding:10px;background:#222;display:flex;gap:12px;align-items:center}canvas{max-width:96vw;max-height:78vh;display:block;margin:auto;cursor:crosshair}button{padding:8px}#status{margin-left:auto}.box{color:#8f8}</style>
<header><button id="prev">← Prev</button><button id="next">Next →</button><button id="nextProp">Next V3.6 proposal (P)</button><span id="meta"></span><span id="progress"></span><span id="status"></span></header><canvas id="c"></canvas><footer><span>Drag box; keys 1 car 2 motorcycle 3 bus 4 truck · Space/A accept & next · Backspace reject & next · right-click delete · Z undo · D original/synthetic · V Qwen overlay</span><button id="save">Save</button><button id="export">Export JSON</button></footer>
<script>
let i=0,items=[],img=new Image(),boxes=[],undo=[],drag=null,cls=0,decision='pending',view=0;const c=document.querySelector('#c'),ctx=c.getContext('2d');
function savedDecision(x){return JSON.parse(localStorage.getItem('v4triage:'+x.frame_index)||'null')?.decision||x.decision_status||'pending'}function updateProgress(){const done=items.filter(x=>savedDecision(x)!=='pending').length;document.querySelector('#progress').textContent=`reviewed ${done}/${items.length}`}function nextPending(from){for(let n=1;n<=items.length;n++){const j=(from+n)%items.length;if(savedDecision(items[j])==='pending')return j}return from}async function loadList(){items=await (await fetch('/api/list')).json();updateProgress();const first=items.findIndex(x=>savedDecision(x)==='pending');if(first>=0)i=first;else i=Math.max(0,items.length-1);load()}
async function load(){if(i<0)i=0;if(i>=items.length)i=items.length-1;let x=items[i],key=x.frame_index;document.querySelector('#meta').textContent=`${i+1}/${items.length} cam ${x.cam_id} ${x.timestamp} ${x.split} · ${x.sampling_reason}${x.vlm_unreliable?` · VLM zero untrusted (Friend ${x.friend_total} / V3.6 ${x.v36_total})`:``}`;img.src=`/image/${i}?v=${view}`;let d=JSON.parse(localStorage.getItem('v4triage:'+key)||'null')||await fetch('/api/decision/'+key).then(r=>r.json());boxes=d.boxes||x.proposal_boxes||[];decision=d.decision||'pending';updateProgress();draw()}
img.onload=()=>{c.width=img.naturalWidth;c.height=img.naturalHeight;draw()};function draw(){ctx.drawImage(img,0,0);boxes.forEach((b,n)=>{const isVlm=String(b.source||'').startsWith('vlm');ctx.strokeStyle=isVlm?'#d46bff':(['#ff4444','#44ff44','#44aaff','#ffaa22'][b.cls]||'#fff');ctx.lineWidth=2;ctx.setLineDash(isVlm?[5,3]:[]);ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);ctx.setLineDash([]);ctx.fillStyle=ctx.strokeStyle;ctx.fillText((isVlm?'VLM ':'')+(['car','motorcycle','bus','truck'][b.cls]||'?'),b.x1,b.y1-3)});document.querySelector('#status').textContent=decision+' · '+boxes.length+' boxes'}
c.oncontextmenu=e=>{e.preventDefault();const r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,y=(e.clientY-r.top)*c.height/r.height;let n=boxes.findIndex(b=>x>=b.x1&&x<=b.x2&&y>=b.y1&&y<=b.y2);if(n>=0){undo.push(JSON.stringify(boxes));boxes.splice(n,1);draw()}};
c.onmousedown=e=>{if(e.button!==0)return;const r=c.getBoundingClientRect();drag={x:(e.clientX-r.left)*c.width/r.width,y:(e.clientY-r.top)*c.height/r.height}};c.onmouseup=e=>{if(!drag)return;const r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,y=(e.clientY-r.top)*c.height/r.height;undo.push(JSON.stringify(boxes));boxes.push({x1:Math.min(x,drag.x),y1:Math.min(y,drag.y),x2:Math.max(x,drag.x),y2:Math.max(y,drag.y),cls});drag=null;draw()};
async function save(advance=false){const d={boxes,decision},key=items[i].frame_index;localStorage.setItem('v4triage:'+key,JSON.stringify(d));document.querySelector('#status').textContent='saving '+(i+1)+'/'+items.length;await fetch('/api/decision/'+key,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});items[i].decision_status=decision;updateProgress();if(advance){const j=nextPending(i);if(j!==i){i=j;await load();return}}draw()}
document.querySelector('#prev').onclick=()=>{i--;load()};document.querySelector('#next').onclick=()=>{i++;load()};document.querySelector('#nextProp').onclick=()=>{do{ i=(i+1)%items.length }while(!items[i].proposal_boxes?.length);load()};document.querySelector('#save').onclick=save;document.querySelector('#export').onclick=exportAll;
async function exportAll(){let d=await fetch('/api/decisions').then(r=>r.json());for(let k=0;k<localStorage.length;k++){let key=localStorage.key(k);if(key.startsWith('v4triage:'))d[key.split(':')[1]]=JSON.parse(localStorage.getItem(key))}let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.download='triage_decisions.json';a.click();URL.revokeObjectURL(a.href)}
window.onkeydown=e=>{if(['1','2','3','4'].includes(e.key)){cls=Number(e.key)-1;return}if(e.key.toLowerCase()==='p'){do{i=(i+1)%items.length}while(!items[i].proposal_boxes?.length);load()}else if(e.key==='ArrowRight'){i++;load()}else if(e.key==='ArrowLeft'){i--;load()}else if(e.key===' '||e.key==='a'){e.preventDefault();decision='accept';save(true)}else if(e.key==='Backspace'){e.preventDefault();decision='reject';boxes=[];save(true)}else if(e.key.toLowerCase()==='d'){view=view===1?0:1;load()}else if(e.key.toLowerCase()==='v'){view=view===2?0:2;load()}else if(e.key.toLowerCase()==='z'&&undo.length){boxes=JSON.parse(undo.pop());draw()}};loadList();
</script>'''

class Handler(BaseHTTPRequestHandler):
    def send_bytes(self,data,ctype): self.send_response(200);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        u=urlparse(self.path); path=u.path
        if path=='/': return self.send_bytes(HTML.encode(),'text/html; charset=utf-8')
        if path=='/api/list':
            rows=[dict(r,frame_index=r['manifest_index'],decision_status=self.server.decisions.get(str(r['manifest_index']),{}).get('decision','pending'),proposal_boxes=self.server.proposals.get(str(r['manifest_index']),[]),**self.server.vlm_audit.get(str(r['manifest_index']),{})) for r in self.server.rows]
            return self.send_bytes(json.dumps(rows).encode(),'application/json')
        if path.startswith('/api/decision/'):
            ix=int(path.rsplit('/',1)[1]);d=self.server.decisions.get(str(ix),{});return self.send_bytes(json.dumps(d).encode(),'application/json')
        if path=='/api/decisions': return self.send_bytes(json.dumps(self.server.decisions,ensure_ascii=False).encode(),'application/json')
        if path.startswith('/image/'):
            ix=int(path.rsplit('/',1)[1]);r=self.server.rows[ix]
            with ZipFile(r['image_zip_path']) as z: data=z.read(r['image_zip_member'])
            view=parse_qs(u.query).get('v',['0'])[0]
            if view=='2':
                overlay_path=self.server.vlm_overlays.get(int(r['manifest_index']))
                if overlay_path and overlay_path.exists(): data=overlay_path.read_bytes()
            elif view=='1':
                from PIL import Image
                sys.path.insert(0,str(Path(__file__).parent))
                from day_to_night_rain_aug import augment
                with Image.open(io.BytesIO(data)) as im:
                    # Image URL index is the position in the filtered review list; proposal keys use the original manifest row index.
                    manifest_index=int(r['manifest_index'])
                    view=augment(im,self.server.proposals.get(str(manifest_index),[]),seed=20261126+manifest_index)
                    out=io.BytesIO();view.save(out,format='JPEG',quality=90);data=out.getvalue()
            return self.send_bytes(data,'image/jpeg')
        self.send_error(404)
    def do_POST(self):
        ix=self.path.rsplit('/',1)[1]; payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try: ix=str(int(ix))
        except ValueError: return self.send_error(400,'Invalid frame index')
        if not isinstance(payload,dict) or payload.get('decision') not in ('accept','reject','pending') or not isinstance(payload.get('boxes',[]),list):
            return self.send_error(400,'Invalid decision payload')
        self.server.decisions[ix]=payload
        persisted=False
        try:
            self.server.out.parent.mkdir(parents=True,exist_ok=True)
            fd,tmp=tempfile.mkstemp(prefix=self.server.out.name+'.',suffix='.tmp',dir=str(self.server.out.parent))
            try:
                with os.fdopen(fd,'w',encoding='utf-8') as f:
                    json.dump(self.server.decisions,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
                os.replace(tmp,self.server.out);persisted=True
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        except OSError:
            # Some managed runtimes disallow child-process file writes; the browser keeps a localStorage copy.
            pass
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(json.dumps({'ok':True,'persisted':persisted}).encode())
    def log_message(self,*args): pass

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('selected_frames.csv'));p.add_argument('--out',type=Path,default=Path(__file__).with_name('triage_decisions.json'));p.add_argument('--proposals',type=Path,default=Path(__file__).with_name('v4_proposals.json'));p.add_argument('--port',type=int,default=8790);p.add_argument('--vlm-audit',type=Path,default=Path(__file__).with_name('v4_vlm_frame_audit.json'));p.add_argument('--vlm-overlays-dir',type=Path,default=None);p.add_argument('--all-frames',action='store_true',help='Review all 964 selected frames');p.add_argument('--rapid-only',action='store_true',help='Review only 120 hard-night + 24 held-out frames, skipping validation');a=p.parse_args()
    with a.manifest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    rows=[dict(r,manifest_index=i) for i,r in enumerate(rows) if r.get('image_exists','').lower()=='true']
    if not a.all_frames:
        reasons=('night_hard_failure_signal','heldout_test_stratified') if a.rapid_only else ('night_hard_failure_signal','validation_stratified','heldout_test_stratified')
        rows=[r for r in rows if r.get('sampling_reason') in reasons]
    if not rows: raise SystemExit('No selected frames with available images; rerun mine_v4_dataset.py with --image-zip-dir.')
    for r in rows:r['cam_id']=int(r['cam_id'])
    srv=HTTPServer(('127.0.0.1',a.port),Handler);srv.rows=rows;srv.out=a.out;srv.decisions=json.loads(a.out.read_text()) if a.out.exists() else {};srv.proposals=json.loads(a.proposals.read_text(encoding='utf-8')) if a.proposals.exists() else {};srv.vlm_audit=json.loads(a.vlm_audit.read_text(encoding='utf-8')) if a.vlm_audit.exists() else {};srv.vlm_overlays={}
    if a.vlm_overlays_dir and a.vlm_overlays_dir.exists():
        by_key={(int(r['cam_id']),r['timestamp']):int(r['manifest_index']) for r in rows}
        import re
        for path in a.vlm_overlays_dir.glob('sanity_*_cam*_*.jpg'):
            m=re.fullmatch(r'sanity_\d+_cam(\d+)_(\d{4}-\d{2}-\d{2})_(\d{6})\.jpg',path.name)
            if m:
                stamp=f'{m.group(2)} {m.group(3)[:2]}:{m.group(3)[2:4]}:{m.group(3)[4:6]}'
                ix=by_key.get((int(m.group(1)),stamp))
                if ix is not None:srv.vlm_overlays[ix]=path
    for row in rows: row['proposal_boxes']=srv.proposals.get(str(row['manifest_index']),[])
    print(f'Triage ready: http://127.0.0.1:{a.port}/ ({len(rows)} frames; all-frames={a.all_frames}, rapid-only={a.rapid_only})');srv.serve_forever()
if __name__=='__main__':main()
