r"""BKK-Pulse V3.4 Side-by-Side Comparison Web App (Friend Baseline vs Your V3.4 + Qwen2.5-VL).

Runs a lightweight local HTTP server (no extra frameworks required) showing:
  - Left:  Original CCTV frame + Friend baseline counts & detected issue flags
  - Right: Same CCTV frame + V3.4 Road ROI polygon + ProbEn active bounding boxes + V3.4 counts + Delta + VLM Judge
Supports both Modal Canary (2 cams) and Modal/Colab Full (100 cams, 60,029 frames).

Usage:
  python compare_friend_vs_v34_web.py --out-dir ..\..\modal_v34_canary --port 8788
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

import numpy as np
import pandas as pd

from postprocess_v3_contract import CANONICAL_CLASSES, load_rois


ID_TO_CLS = {i: c for i, c in enumerate(CANONICAL_CLASSES)}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BKK-Pulse — Friend vs Lean V3.5+ Visual Comparison</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --panel2: #1a233d; --border: #2a375e;
    --text: #e6ecf8; --muted: #93a3c7; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --purple: #a855f7;
    --car: #38bdf8; --moto: #facc15; --bus: #e879f9; --truck: #fb923c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  header {
    background: linear-gradient(90deg, #0f172a, #172554);
    border-bottom: 1px solid var(--border); padding: 14px 22px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: .2px; }
  header .sub { font-size: 12px; color: var(--muted); }
  .kpi-bar {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; padding: 12px 22px; background: #0e1427; border-bottom: 1px solid var(--border);
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kpi .val { font-size: 16px; font-weight: 700; margin-top: 2px; }
  .kpi .delta { font-size: 12px; color: var(--accent); margin-top: 2px; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 12px 22px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  select, button, input[type="number"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1d4ed8; border-color: #3b82f6; font-weight: 600; }
  .toggle-group { display: flex; gap: 10px; align-items: center; font-size: 13px; margin-left: auto; }
  .toggle-group label { display: flex; align-items: center; gap: 5px; cursor: pointer; color: var(--muted); }
  .nav-info { font-size: 13px; font-weight: 600; min-width: 110px; text-align: center; }
  .frame-meta {
    padding: 10px 22px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    background: #0d1324; border-bottom: 1px solid var(--border); font-size: 13px;
  }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
  }
  .b-miss { background: rgba(239,68,68,.18); color: #fca5a5; border: 1px solid rgba(239,68,68,.5); }
  .b-truck { background: rgba(251,146,60,.18); color: #fdba74; border: 1px solid rgba(251,146,60,.5); }
  .b-over { background: rgba(245,158,11,.18); color: #fde047; border: 1px solid rgba(245,158,11,.5); }
  .b-vlm { background: rgba(168,85,247,.22); color: #d8b4fe; border: 1px solid rgba(168,85,247,.6); }
  .b-ok { background: rgba(34,197,94,.18); color: #86efac; border: 1px solid rgba(34,197,94,.5); }
  .grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 16px 22px;
    max-width: 1560px; margin: 0 auto;
  }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .card-head {
    padding: 11px 15px; background: var(--panel2); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }
  .card-head h2 { margin: 0; font-size: 15px; }
  .canvas-wrap {
    position: relative; background: #050811; display: flex; justify-content: center; align-items: center;
    min-height: 360px; padding: 8px;
  }
  canvas { max-width: 100%; height: auto; border-radius: 6px; image-rendering: auto; }
  .stats-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; padding: 12px 14px;
    border-top: 1px solid var(--border);
  }
  .stat-box {
    background: #0e1528; border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center;
  }
  .stat-box .k { font-size: 11px; color: var(--muted); }
  .stat-box .v { font-size: 20px; font-weight: 800; margin-top: 2px; }
  .stat-box .d { font-size: 11px; margin-top: 2px; font-weight: 600; }
  .d-pos { color: var(--green); } .d-neg { color: var(--amber); } .d-zero { color: var(--muted); }
  .legend {
    display: flex; flex-wrap: wrap; gap: 12px; padding: 8px 15px 12px; font-size: 12px; color: var(--muted);
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: middle; }
  .vlm-bar {
    margin: 0 22px 18px; padding: 12px 16px; border-radius: 10px;
    background: rgba(168,85,247,.12); border: 1px solid rgba(168,85,247,.45);
    display: none; font-size: 13px;
  }
  .hint { text-align: center; font-size: 12px; color: var(--muted); padding: 0 0 18px; }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="pageTitle">BKK-Pulse Lean V3.5+ — เทียบภาพผลลัพธ์ ของเพื่อน vs ของคุณ (Modal A100)</h1>
    <div class="sub" id="datasetInfo">กำลังโหลดข้อมูล...</div>
  </div>
  <div class="sub">คีย์ลัด: <b>← / →</b> เปลี่ยนภาพ • <b>B</b> เปิด/ปิดกรอบรถ • <b>R</b> เปิด/ปิดเส้นถนน ROI</div>
</header>

<div class="kpi-bar" id="kpiBar"></div>

<div class="controls">
  <select id="filterMode">
    <option value="disputed">เรียงตามจุดที่ต่างกันมากสุด (Disputed)</option>
    <option value="truck_swap">แก้กระบะเป็นรถบรรทุก (Truck Swap)</option>
    <option value="missing">ของเพื่อนตกหล่นเยอะ (Missing Vehicles)</option>
    <option value="vlm">เฟรมที่มี VLM Judge ตรวจแล้ว</option>
    <option value="night">กลางคืน (19:00–21:59)</option>
    <option value="twilight">ช่วงพลบค่ำ 18:00 (Twilight)</option>
    <option value="all">ทั้งหมด (เรียงตามเวลา)</option>
  </select>
  <select id="camSelect"><option value="all">ทุกกล้อง</option></select>
  <button id="prevBtn">◀ ก่อนหน้า</button>
  <span class="nav-info" id="navInfo">0 / 0</span>
  <button id="nextBtn" class="primary">ถัดไป ▶</button>
  <div class="toggle-group">
    <label><input type="checkbox" id="chkBoxes" checked /> กรอบรถ V3.5+</label>
    <label><input type="checkbox" id="chkLabels" checked /> ชื่อคลาส+Conf</label>
    <label><input type="checkbox" id="chkRoi" checked /> ขอบถนน ROI</label>
  </div>
</div>

<div class="frame-meta" id="frameMeta"></div>

<div class="grid">
  <div class="card">
    <div class="card-head">
      <h2>ฝั่งซ้าย: ของเพื่อน (Friend Baseline)</h2>
      <span class="sub" id="leftSub">กำลังโหลด...</span>
    </div>
    <div class="canvas-wrap"><canvas id="cvLeft"></canvas></div>
    <div class="stats-grid" id="statsLeft"></div>
    <div class="legend">
      <span><i class="dot" style="background:#94a3b8"></i> ภาพกรอบจริงจากของเพื่อน (all_annotated_frames.zip)</span>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2 id="rightTitle">ฝั่งขวา: ของคุณ (BKK-Pulse Lean V3.5+ — 5 Experts + ProbEn + Containment)</h2>
      <span class="sub" id="rightSub"></span>
    </div>
    <div class="canvas-wrap"><canvas id="cvRight"></canvas></div>
    <div class="stats-grid" id="statsRight"></div>
    <div class="legend">
      <span><i class="dot" style="background:var(--car)"></i> Car</span>
      <span><i class="dot" style="background:var(--moto)"></i> Motorcycle</span>
      <span><i class="dot" style="background:var(--bus)"></i> Bus</span>
      <span><i class="dot" style="background:var(--truck)"></i> Truck</span>
      <span><i class="dot" style="background:#22c55e"></i> Fixed Road ROI</span>
    </div>
  </div>
</div>

<div class="vlm-bar" id="vlmBar"></div>
<div class="hint">หมายเหตุ: กรอบสีฝั่งขวาคือ ProbEn Active Boxes (หลัง Cal-DETR + NWD/IoS + Containment Pruning + Two-Timescale Static + Self-Calibrated Truck Sanity)</div>

<script>
const CLS_COLORS = { car: '#38bdf8', motorcycle: '#facc15', bus: '#e879f9', truck: '#fb923c' };
let items = [];
let idx = 0;
let curData = null;
let curImg = null;
let curFriendImg = null;

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function fmtDelta(v) {
  if (v > 0) return `<span class="d d-pos">+${v}</span>`;
  if (v < 0) return `<span class="d d-neg">${v}</span>`;
  return `<span class="d d-zero">0</span>`;
}

function renderSummary(s) {
  const pv = s.pipeline_version || 'V3.5+';
  const verTag = pv.includes('3.5') ? 'Lean V3.5+' : 'V3.4';
  document.title = `BKK-Pulse ${verTag} — Friend vs ${verTag} Visual Comparison`;
  document.getElementById('pageTitle').textContent = `BKK-Pulse ${verTag} — เทียบภาพผลลัพธ์ ของเพื่อน vs ของคุณ (${s.out_dir_name || ''})`;
  document.getElementById('rightTitle').textContent = `ฝั่งขวา: ของคุณ (BKK-Pulse ${verTag} — ${pv})`;
  document.getElementById('datasetInfo').textContent =
    `Pipeline: ${pv} • Dataset: ${s.rows.toLocaleString()} เฟรม (${s.n_cams} กล้อง) • VLM ตรวจแล้ว ${s.n_vlm} เฟรม • 18:00 FG: ${s.hour_18_fg_old} → ${s.hour_18_fg_v3}`;
  const t = s.totals;
  const truckPct = t.truck_count.old > 0 ? (((t.truck_count.v3 - t.truck_count.old) / t.truck_count.old) * 100).toFixed(1) : '0.0';
  document.getElementById('kpiBar').innerHTML = `
    <div class="kpi"><div class="lbl">Total Vehicles</div><div class="val">${t.total_vehicle_count.old.toLocaleString()} → ${t.total_vehicle_count.v3.toLocaleString()}</div><div class="delta">Δ ${(t.total_vehicle_count.v3 - t.total_vehicle_count.old >= 0 ? '+' : '') + (t.total_vehicle_count.v3 - t.total_vehicle_count.old).toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">Cars (รวมกระบะ)</div><div class="val">${t.car_count.old.toLocaleString()} → ${t.car_count.v3.toLocaleString()}</div><div class="delta">Δ +${(t.car_count.v3 - t.car_count.old).toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">Motorcycles</div><div class="val">${t.motorcycle_count.old.toLocaleString()} → ${t.motorcycle_count.v3.toLocaleString()}</div><div class="delta">Δ ${(t.motorcycle_count.v3 - t.motorcycle_count.old >= 0 ? '+' : '') + (t.motorcycle_count.v3 - t.motorcycle_count.old).toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">Trucks (แก้กระบะผิด)</div><div class="val">${t.truck_count.old.toLocaleString()} → ${t.truck_count.v3.toLocaleString()}</div><div class="delta">${truckPct}%</div></div>
    <div class="kpi"><div class="lbl">Buses</div><div class="val">${t.bus_count.old.toLocaleString()} → ${t.bus_count.v3.toLocaleString()}</div><div class="delta">Δ ${(t.bus_count.v3 - t.bus_count.old).toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">Missing by Friend</div><div class="val">${s.friend_missing_vehicle_frames.toLocaleString()} เฟรม</div><div class="delta">Issues รวม ${s.verified_issues_count.toLocaleString()}</div></div>
  `;
  const camSel = document.getElementById('camSelect');
  camSel.innerHTML = '<option value="all">ทุกกล้อง (' + s.cams.length + ')</option>' +
    s.cams.map(c => `<option value="${c}">กล้อง ${c}</option>`).join('');
}

async function loadList() {
  const mode = document.getElementById('filterMode').value;
  const cam = document.getElementById('camSelect').value;
  const data = await fetchJSON(`/api/frames?mode=${encodeURIComponent(mode)}&cam=${encodeURIComponent(cam)}&limit=500`);
  items = data.items;
  idx = 0;
  if (items.length === 0) {
    document.getElementById('navInfo').textContent = '0 / 0';
    document.getElementById('frameMeta').innerHTML = '<span>ไม่พบเฟรมในเงื่อนไขนี้</span>';
    return;
  }
  await showFrame(0);
}

function drawCanvas(canvas, img, roiPts, boxes, drawBoxes, drawLabels, drawRoi) {
  const scale = 2;
  canvas.width = img.naturalWidth * scale;
  canvas.height = img.naturalHeight * scale;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  if (drawRoi && roiPts && roiPts.length >= 3) {
    ctx.save();
    ctx.beginPath();
    roiPts.forEach(([x, y], i) => {
      const px = x * canvas.width, py = y * canvas.height;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.strokeStyle = 'rgba(34,197,94,0.9)';
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.fillStyle = 'rgba(34,197,94,0.08)';
    ctx.fill();
    ctx.restore();
  }

  if (drawBoxes && boxes && boxes.length) {
    ctx.save();
    ctx.font = 'bold 12px Segoe UI, sans-serif';
    for (const b of boxes) {
      const col = CLS_COLORS[b.cls] || '#ffffff';
      const x1 = b.x1 * scale, y1 = b.y1 * scale, w = (b.x2 - b.x1) * scale, h = (b.y2 - b.y1) * scale;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(x1, y1, w, h);
      if (drawLabels) {
        const tag = `${b.cls === 'motorcycle' ? 'moto' : b.cls} ${Math.round(b.conf * 100)}%`;
        const tw = ctx.measureText(tag).width + 6;
        const ty = Math.max(15, y1 - 3);
        ctx.fillStyle = 'rgba(11,16,32,0.82)';
        ctx.fillRect(x1, ty - 13, tw, 15);
        ctx.fillStyle = col;
        ctx.fillText(tag, x1 + 3, ty - 1);
      }
    }
    ctx.restore();
  }
}

function redraw() {
  if (!curData || !curImg) return;
  const showBoxes = document.getElementById('chkBoxes').checked;
  const showLabels = document.getElementById('chkLabels').checked;
  const showRoi = document.getElementById('chkRoi').checked;
  const leftImg = curFriendImg || curImg;
  drawCanvas(document.getElementById('cvLeft'), leftImg, curData.roi, [], false, false, !curFriendImg && showRoi);
  drawCanvas(document.getElementById('cvRight'), curImg, curData.roi, curData.boxes, showBoxes, showLabels, showRoi);
}

async function showFrame(newIdx) {
  if (!items.length) return;
  idx = (newIdx + items.length) % items.length;
  document.getElementById('navInfo').textContent = `${idx + 1} / ${items.length}`;
  const it = items[idx];
  curData = await fetchJSON(`/api/frame?cam_id=${it.cam_id}&ts=${encodeURIComponent(it.timestamp)}`);

  const badges = [];
  if (curData.missing_vehicle_flag) badges.push('<span class="badge b-miss">FRIEND MISSING VEHICLES</span>');
  if (curData.truck_swap_flag) badges.push('<span class="badge b-truck">TRUCK SWAP (กระบะเป็นรถบรรทุก)</span>');
  if (curData.overcount_flag) badges.push('<span class="badge b-over">FRIEND OVERCOUNT</span>');
  if (curData.vlm) badges.push(`<span class="badge b-vlm">QWEN2.5-VL JUDGED (${curData.vlm.stratum || ''})</span>`);
  if (!badges.length) badges.push('<span class="badge b-ok">CONSISTENT</span>');

  document.getElementById('frameMeta').innerHTML = `
    <b>กล้อง ${curData.cam_id}</b> • <span>${curData.timestamp}</span> •
    <span>Dispute Score: <b>${curData.dispute_score}</b></span> •
    <span>Cleanlab Q: <b>${curData.cleanlab_quality_score}</b></span> •
    <span>FG: ${curData.friend.fg.toFixed(3)} → <b>${curData.v3.fg.toFixed(3)}</b></span>
    ${badges.join(' ')}
  `;
  document.getElementById('rightSub').textContent = `Active BBoxes: ${curData.boxes.length} กรอบ`;

  const f = curData.friend, v = curData.v3;
  document.getElementById('statsLeft').innerHTML = `
    <div class="stat-box"><div class="k">Car</div><div class="v" style="color:var(--car)">${f.car}</div></div>
    <div class="stat-box"><div class="k">Moto</div><div class="v" style="color:var(--moto)">${f.moto}</div></div>
    <div class="stat-box"><div class="k">Bus</div><div class="v" style="color:var(--bus)">${f.bus}</div></div>
    <div class="stat-box"><div class="k">Truck</div><div class="v" style="color:var(--truck)">${f.truck}</div></div>
    <div class="stat-box"><div class="k">TOTAL</div><div class="v">${f.total}</div></div>
  `;
  document.getElementById('statsRight').innerHTML = `
    <div class="stat-box"><div class="k">Car</div><div class="v" style="color:var(--car)">${v.car}</div>${fmtDelta(v.car - f.car)}</div>
    <div class="stat-box"><div class="k">Moto</div><div class="v" style="color:var(--moto)">${v.moto}</div>${fmtDelta(v.moto - f.moto)}</div>
    <div class="stat-box"><div class="k">Bus</div><div class="v" style="color:var(--bus)">${v.bus}</div>${fmtDelta(v.bus - f.bus)}</div>
    <div class="stat-box"><div class="k">Truck</div><div class="v" style="color:var(--truck)">${v.truck}</div>${fmtDelta(v.truck - f.truck)}</div>
    <div class="stat-box"><div class="k">TOTAL</div><div class="v">${v.total}</div>${fmtDelta(v.total - f.total)}</div>
  `;

  const vlmEl = document.getElementById('vlmBar');
  if (curData.vlm) {
    const q = curData.vlm;
    vlmEl.style.display = 'block';
    vlmEl.innerHTML = `<b>Qwen2.5-VL-7B Judge (กรรมการอิสระ):</b>
      Car=<b>${q.car}</b>, Moto=<b>${q.moto}</b>, Bus=<b>${q.bus}</b>, Truck=<b>${q.truck}</b>,
      <b>TOTAL=${q.total}</b> (Far=${q.far_n}, Mid=${q.mid_n}, Near=${q.near_n})
      ${q.notes ? ' • <i>' + q.notes + '</i>' : ''}`;
  } else {
    vlmEl.style.display = 'none';
  }

  document.getElementById('leftSub').textContent = curData.has_friend_annotated ? 'ภาพมีกรอบจริงจาก all_annotated_frames.zip' : 'ไม่พบภาพมีกรอบ (แสดงภาพต้นฉบับ)';
  curFriendImg = null;
  const img = new Image();
  img.onload = () => { curImg = img; redraw(); };
  img.src = `/api/image?cam_id=${it.cam_id}&ts=${encodeURIComponent(it.timestamp)}`;
  const fImg = new Image();
  fImg.onload = () => { curFriendImg = fImg; redraw(); };
  fImg.src = `/api/friend_image?cam_id=${it.cam_id}&ts=${encodeURIComponent(it.timestamp)}`;
}

document.getElementById('filterMode').onchange = loadList;
document.getElementById('camSelect').onchange = loadList;
document.getElementById('prevBtn').onclick = () => showFrame(idx - 1);
document.getElementById('nextBtn').onclick = () => showFrame(idx + 1);
document.getElementById('chkBoxes').onchange = redraw;
document.getElementById('chkLabels').onchange = redraw;
document.getElementById('chkRoi').onchange = redraw;
window.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowRight') showFrame(idx + 1);
  else if (e.key === 'ArrowLeft') showFrame(idx - 1);
  else if (e.key.toLowerCase() === 'b') { const c = document.getElementById('chkBoxes'); c.checked = !c.checked; redraw(); }
  else if (e.key.toLowerCase() === 'r') { const c = document.getElementById('chkRoi'); c.checked = !c.checked; redraw(); }
});

(async () => {
  const s = await fetchJSON('/api/summary');
  renderSummary(s);
  await loadList();
})();
</script>
</body>
</html>
"""


class CompareDataStore:
    def __init__(self, out_dir: Path, data_zip: Path | None, images_dir: Path | None, rois_path: Path, friend_zip: Path | None = None) -> None:
        self.rois = load_rois(rois_path)
        self.images_dir = images_dir
        self.data_zip = data_zip
        self._zip_lock = threading.Lock()
        self._zf: ZipFile | None = ZipFile(data_zip, "r") if (data_zip and data_zip.is_file()) else None
        self._zip_index: dict[str, str] = {}
        if self._zf is not None:
            for name in self._zf.namelist():
                if name.lower().endswith(".jpg"):
                    self._zip_index[Path(name).name] = name

        self._fzip_lock = threading.Lock()
        self._fzf: ZipFile | None = ZipFile(friend_zip, "r") if (friend_zip and friend_zip.is_file()) else None
        self._fzip_index: dict[str, str] = {}
        if self._fzf is not None:
            for name in self._fzf.namelist():
                if name.lower().endswith(".jpg"):
                    self._fzip_index[Path(name).name] = name

        diff_pq = out_dir / "full_60029_verification_diff.parquet"
        if not diff_pq.exists():
            diff_pq = out_dir / "track_a_verify_60k" / "full_60029_verification_diff.parquet"
        v3_pq = out_dir / "vehicle_counts_v3.parquet"
        act_pq = out_dir / "teacher_active_boxes_60029.parquet"
        if not act_pq.exists():
            act_pq = out_dir / "track_a_verify_60k" / "teacher_active_boxes_60029.parquet"
        vlm_pq = out_dir / "vlm_audit_results.parquet"
        if not vlm_pq.exists():
            vlm_pq = out_dir / "track_a_vlm_judge" / "vlm_audit_results.parquet"
        sum_json = out_dir / "v3_summary_report.json"

        diff_df = pd.read_parquet(diff_pq)
        diff_df["timestamp"] = pd.to_datetime(diff_df["timestamp"]).astype("datetime64[us]")
        v3_df = pd.read_parquet(v3_pq)
        v3_df["timestamp"] = pd.to_datetime(v3_df["timestamp"]).astype("datetime64[us]")

        m = diff_df.merge(
            v3_df[["cam_id", "timestamp", "foreground_ratio", "road_occupancy_ratio", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count"]],
            on=["cam_id", "timestamp"],
            suffixes=("_fr", "_v3"),
            how="inner",
        )
        m["hour"] = m["timestamp"].dt.hour
        m["ts_str"] = m["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        m["ts_int"] = m["timestamp"].astype("int64")

        self.vlm_map: dict[tuple[int, str], dict[str, Any]] = {}
        if vlm_pq.exists():
            vlm_df = pd.read_parquet(vlm_pq)
            vlm_df["timestamp"] = pd.to_datetime(vlm_df["timestamp"]).astype("datetime64[us]")
            vlm_df["ts_str"] = vlm_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
            for r in vlm_df.itertuples(index=False):
                self.vlm_map[(int(r.cam_id), str(r.ts_str))] = {
                    "car": int(r.vlm_car) if pd.notna(getattr(r, "vlm_car", np.nan)) else 0,
                    "moto": int(r.vlm_motorcycle) if pd.notna(getattr(r, "vlm_motorcycle", np.nan)) else 0,
                    "bus": int(r.vlm_bus) if pd.notna(getattr(r, "vlm_bus", np.nan)) else 0,
                    "truck": int(r.vlm_truck) if pd.notna(getattr(r, "vlm_truck", np.nan)) else 0,
                    "total": int(r.vlm_total) if pd.notna(getattr(r, "vlm_total", np.nan)) else 0,
                    "far_n": int(getattr(r, "vlm_far_n", 0) or 0),
                    "mid_n": int(getattr(r, "vlm_mid_n", 0) or 0),
                    "near_n": int(getattr(r, "vlm_near_n", 0) or 0),
                    "stratum": str(getattr(r, "vlm_stratum", "")),
                    "notes": str(getattr(r, "vlm_notes", "")),
                }

        m["has_vlm"] = [(int(c), s) in self.vlm_map for c, s in zip(m["cam_id"], m["ts_str"])]
        self.df = m
        self.row_map = {(int(r.cam_id), str(r.ts_str)): r for r in m.itertuples(index=False)}

        self.boxes_map: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        if act_pq.exists():
            act_df = pd.read_parquet(act_pq)
            for r in act_df.itertuples(index=False):
                self.boxes_map[(int(r.cam_id), int(r.ts_int))].append(
                    {
                        "cls": ID_TO_CLS.get(int(r.cls_id), "car"),
                        "x1": round(float(r.x1), 1),
                        "y1": round(float(r.y1), 1),
                        "x2": round(float(r.x2), 1),
                        "y2": round(float(r.y2), 1),
                        "conf": round(float(r.p_fused), 3),
                    }
                )

        if sum_json.exists():
            self.summary = json.loads(sum_json.read_text(encoding="utf-8"))
        else:
            self.summary = {"rows": len(m), "hour_18_fg_old": 0, "hour_18_fg_v3": 0, "totals": {}, "friend_missing_vehicle_frames": 0, "verified_issues_count": 0}
        self.summary["cams"] = sorted(int(c) for c in m["cam_id"].unique())
        self.summary["n_cams"] = len(self.summary["cams"])
        self.summary["n_vlm"] = len(self.vlm_map)
        self.summary["out_dir_name"] = out_dir.name

    def read_image_bytes(self, cam_id: int, ts_str: str) -> bytes | None:
        ts_clean = ts_str.replace("-", "").replace(":", "").replace(" ", "_")
        fn = f"{cam_id}_{ts_clean}.jpg"
        if self.images_dir and self.images_dir.is_dir():
            for p in (self.images_dir / str(cam_id) / fn, self.images_dir / fn):
                if p.is_file():
                    return p.read_bytes()
        if self._zf is not None and fn in self._zip_index:
            with self._zip_lock:
                return self._zf.read(self._zip_index[fn])
        return None

    def has_friend_image(self, cam_id: int, ts_str: str) -> bool:
        fn = f"{cam_id}_{ts_str.replace('-', '').replace(':', '').replace(' ', '_')}.jpg"
        return fn in self._fzip_index

    def read_friend_image_bytes(self, cam_id: int, ts_str: str) -> bytes | None:
        fn = f"{cam_id}_{ts_str.replace('-', '').replace(':', '').replace(' ', '_')}.jpg"
        if self._fzf is not None and fn in self._fzip_index:
            with self._fzip_lock:
                return self._fzf.read(self._fzip_index[fn])
        return self.read_image_bytes(cam_id, ts_str)


def make_handler(store: CompareDataStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/summary":
                self._send_json(store.summary)
                return

            if parsed.path == "/api/frames":
                mode = qs.get("mode", ["disputed"])[0]
                cam = qs.get("cam", ["all"])[0]
                limit = int(qs.get("limit", ["500"])[0])
                sub = store.df
                if cam != "all":
                    sub = sub[sub["cam_id"] == int(cam)]
                if mode == "truck_swap":
                    sub = sub[sub["truck_swap_flag"].astype(bool)].sort_values("diff_truck", ascending=False)
                elif mode == "missing":
                    sub = sub[sub["missing_vehicle_flag"].astype(bool)].sort_values("diff_total", ascending=False)
                elif mode == "vlm":
                    sub = sub[sub["has_vlm"]].sort_values("dispute_score", ascending=False)
                elif mode == "night":
                    sub = sub[sub["hour"] >= 19].sort_values("dispute_score", ascending=False)
                elif mode == "twilight":
                    sub = sub[sub["hour"] == 18].sort_values("dispute_score", ascending=False)
                elif mode == "all":
                    sub = sub.sort_values(["cam_id", "timestamp"])
                else:
                    sub = sub.sort_values("dispute_score", ascending=False)
                items = [{"cam_id": int(r.cam_id), "timestamp": str(r.ts_str)} for r in sub.head(limit).itertuples(index=False)]
                self._send_json({"items": items, "total": int(len(sub))})
                return

            if parsed.path == "/api/frame":
                cid = int(qs["cam_id"][0])
                ts_str = qs["ts"][0]
                row = store.row_map.get((cid, ts_str))
                if row is None:
                    self._send_json({"error": "not found"}, 404)
                    return
                roi_info = store.rois.get(cid, {})
                roi_pts = roi_info.get("roi_polygon_norm", [])
                boxes = store.boxes_map.get((cid, int(row.ts_int)), [])
                payload = {
                    "cam_id": cid,
                    "timestamp": ts_str,
                    "dispute_score": round(float(getattr(row, "dispute_score", 0.0)), 2),
                    "cleanlab_quality_score": round(float(getattr(row, "cleanlab_quality_score", 1.0)), 3),
                    "missing_vehicle_flag": bool(getattr(row, "missing_vehicle_flag", False)),
                    "truck_swap_flag": bool(getattr(row, "truck_swap_flag", False)),
                    "overcount_flag": bool(getattr(row, "overcount_flag", False)),
                    "friend": {
                        "car": int(getattr(row, "car_count_fr", 0)),
                        "moto": int(getattr(row, "motorcycle_count_fr", 0)),
                        "bus": int(getattr(row, "bus_count_fr", 0)),
                        "truck": int(getattr(row, "truck_count_fr", 0)),
                        "total": int(getattr(row, "total_vehicle_count_fr", 0)),
                        "fg": float(getattr(row, "foreground_ratio_fr", 0.0)),
                    },
                    "v3": {
                        "car": int(getattr(row, "car_count_v3", 0)),
                        "moto": int(getattr(row, "motorcycle_count_v3", 0)),
                        "bus": int(getattr(row, "bus_count_v3", 0)),
                        "truck": int(getattr(row, "truck_count_v3", 0)),
                        "total": int(getattr(row, "total_vehicle_count_v3", 0)),
                        "fg": float(getattr(row, "foreground_ratio_v3", 0.0)),
                    },
                    "vlm": store.vlm_map.get((cid, ts_str)),
                    "has_friend_annotated": store.has_friend_image(cid, ts_str),
                    "roi": roi_pts,
                    "boxes": boxes,
                }
                self._send_json(payload)
                return

            if parsed.path in ("/api/image", "/api/friend_image"):
                cid = int(qs["cam_id"][0])
                ts_str = qs["ts"][0]
                img_bytes = store.read_friend_image_bytes(cid, ts_str) if parsed.path == "/api/friend_image" else store.read_image_bytes(cid, ts_str)
                if img_bytes is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
                return

            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> None:
    base = Path(__file__).resolve().parent
    colab_drive = base.parent
    p = argparse.ArgumentParser(description="Friend vs BKK-Pulse V3.4 Visual Comparison Web UI")
    p.add_argument("--out-dir", type=Path, default=colab_drive.parent / "modal_v34_canary")
    p.add_argument("--data-zip", type=Path, default=colab_drive / "bkk_pulse_colab.zip")
    p.add_argument("--friend-annotated-zip", type=Path, default=colab_drive / "BKK_Pulse_Colab_Outputs" / "all_annotated_frames_cam11_to_1815.zip")
    p.add_argument("--images-dir", type=Path, default=None)
    p.add_argument("--rois", type=Path, default=base / "camera_rois_fixed.json")
    p.add_argument("--port", type=int, default=8788)
    args = p.parse_args()

    print(f"[INIT] Loading V3.4 comparison data from {args.out_dir} ...", flush=True)
    store = CompareDataStore(args.out_dir, args.data_zip, args.images_dir, args.rois, friend_zip=args.friend_annotated_zip)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    print(f"[READY] Open http://127.0.0.1:{args.port}/ ({len(store.df):,} frames, {len(store.boxes_map):,} bbox frames, {len(store._fzip_index):,} friend annotated, {len(store.vlm_map)} VLM frames)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
