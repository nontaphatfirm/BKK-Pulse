"""
Ultra-Fast Video-Editor-Style Range Labeler for Rain & Wet-Road Detection.

Instead of labeling 1 isolated image at a time, scrub through an entire camera-day
(06:00-21:00, ~90 frames) using A/D (or Spacebar auto-play) and paint [Start -> End]
time ranges for Wet Road (2) and Active Rain (3). Press Enter to mark a dry day done
in 1 second (90 frames labeled instantly!).

Queue order is interleaved across all 7 corridors x all 7 days so even stopping after
50-100 camera-days (~4,500-9,000 labeled frames) yields a balanced Bangkok-wide dataset
covering every hour, every dry sunset, and every morning/afternoon/night storm—or you
can keep going through all 700 camera-days.

Output:
  -> `04_ds_traffic_analytics/rain_label_tool/range_label_tool.html`
  Exported labels should be saved to:
  -> `04_ds_traffic_analytics/rain_label_tool/range_labels.json`
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAIN_DIR = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_ROOT / "Dataset_Clean_V1"
META_PATH = CLEAN_DIR / "cctv_info_cleaned.parquet"
MANIFEST_PATH = CLEAN_DIR / "image_quality_manifest.parquet"
EXT_PATH = PROJECT_ROOT / "data" / "external_weather_poi.parquet"
HTML_OUT = RAIN_DIR / "range_label_tool.html"


def _interleave_cameras_across_corridors(meta_df: pd.DataFrame) -> list[int]:
    """Order cameras round-robin across corridors & latitude so early batches cover all of Bangkok."""
    buckets: list[list[int]] = []
    for _, grp in meta_df.sort_values(["corridor", "lat", "cam_id"]).groupby("corridor", sort=True):
        # Spread evenly within each corridor (stride sampling)
        cids = grp["cam_id"].astype(int).tolist()
        buckets.append(cids)

    ordered: list[int] = []
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                ordered.append(b[i])
    return ordered


def build_range_labeler_html(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    out_path: Path,
) -> tuple[int, int]:
    valid_man = (
        manifest_df[manifest_df["is_valid"]][["cam_id", "date", "timestamp", "hour", "clean_rel_path"]]
        .sort_values(["cam_id", "date", "timestamp"])
        .reset_index(drop=True)
    )
    meta_map = {
        int(r.cam_id): {
            "location": str(r.location_en),
            "corridor": str(r.corridor),
            "district": str(r.district),
        }
        for r in meta_df.itertuples()
    }

    # Pre-lookup hourly Open-Meteo rain_mm per (cam_id, date, hour) for optional hint [M]
    ext_tmp = ext_df[["cam_id", "timestamp", "rain_mm"]].copy()
    ext_tmp["date"] = ext_tmp["timestamp"].dt.strftime("%Y-%m-%d")
    ext_tmp["hour"] = ext_tmp["timestamp"].dt.hour
    rain_lookup = {
        (int(r.cam_id), str(r.date), int(r.hour)): round(float(r.rain_mm), 2)
        for r in ext_tmp.itertuples(index=False)
    }

    # Build camera-day entries grouped by (cam_id, date)
    grouped: dict[tuple[int, str], list[list[object]]] = {}
    for (cid, dt), grp in valid_man.groupby(["cam_id", "date"], sort=False):
        cid_int = int(cid)
        dt_str = str(dt)
        frames = []
        for r in grp.itertuples(index=False):
            ts = pd.Timestamp(r.timestamp)
            frames.append(
                [
                    ts.isoformat(),
                    ts.strftime("%H:%M"),
                    str(r.clean_rel_path),
                    int(r.hour),
                    rain_lookup.get((cid_int, dt_str, int(r.hour)), 0.0),
                ]
            )
        grouped[(cid_int, dt_str)] = frames

    cam_order = _interleave_cameras_across_corridors(meta_df)
    dates = sorted(valid_man["date"].unique().tolist())

    # Queue: camera-by-camera (all 7 days of Cam A, then all 7 days of Cam B, ...)
    # Because seeing the same camera across 7 consecutive days makes dry vs wet asphalt INSTANT!
    cam_days = []
    for cid in cam_order:
        m = meta_map[cid]
        for dt in dates:
            frames = grouped.get((cid, dt))
            if not frames:
                continue
            cam_days.append(
                {
                    "key": f"{cid}_{dt}",
                    "cam_id": cid,
                    "date": dt,
                    "location": m["location"],
                    "corridor": m["corridor"],
                    "bg_day": f"../../data/median_backgrounds/{cid}_bg.jpg",
                    "bg_night": f"../../data/median_backgrounds/{cid}_bg_night.jpg",
                    "frames": frames,  # [ts_iso, "HH:MM", clean_rel_path, hour, rain_mm]
                }
            )

    total_frames = sum(len(cd["frames"]) for cd in cam_days)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>BKK-Pulse Fast Range Rain & Wet-Road Labeler ({len(cam_days)} Camera-Days)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: system-ui, -apple-system, sans-serif;
    background: #121418; color: #e8ecf1; display: flex; flex-direction: column; min-height: 100vh;
    user-select: none;
  }}
  header {{
    background: #1b1f27; border-bottom: 1px solid #2d3340;
    padding: 9px 18px; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
  }}
  .title {{ font-weight: 700; font-size: 15px; }}
  .prog-wrap {{ flex: 1; max-width: 340px; min-width: 180px; }}
  .prog-bg {{ background: #2a303b; height: 9px; border-radius: 5px; overflow: hidden; }}
  .prog-fill {{ background: #3cb44b; height: 100%; width: 0%; transition: width 0.15s; }}
  .btn-util {{
    background: #272d38; color: #dce2ec; border: 1px solid #3c4452; border-radius: 6px;
    padding: 6px 10px; font-size: 12px; cursor: pointer;
  }}
  .btn-util:hover {{ background: #343c4b; }}
  .btn-export {{ background: #1f6f43; border-color: #2ea043; color: #fff; font-weight: 700; }}
  select.jump-sel {{
    background: #222731; color: #e8ecf1; border: 1px solid #3c4452; border-radius: 6px;
    padding: 5px 8px; font-size: 12px; max-width: 240px;
  }}

  main {{
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 12px 18px; gap: 11px;
  }}
  .meta-bar {{
    font-size: 13.5px; color: #cfd6e0; display: flex; gap: 16px; flex-wrap: wrap; justify-content: center;
    background: #1b1f27; padding: 7px 16px; border-radius: 8px; border: 1px solid #2d3340;
  }}
  .status-pill {{
    padding: 5px 14px; border-radius: 99px; font-size: 13px; font-weight: 700;
    background: #252b36; color: #cfd6e0; border: 1px solid #3b4455;
  }}
  .status-pill.marking-wet {{ background: #163a59; color: #8fd1ff; border-color: #2980b9; }}
  .status-pill.marking-rain {{ background: #541d22; color: #ff9ea6; border-color: #e74c3c; }}
  .status-pill.marking-dry {{ background: #1e4629; color: #9be8a8; border-color: #3cb44b; }}
  .status-pill.done-day {{ background: #1d3f26; color: #9be8a8; border-color: #2ea043; }}

  .stage {{
    display: flex; gap: 16px; justify-content: center; align-items: center; flex-wrap: wrap;
  }}
  .img-card {{
    background: #1b1f27; border: 3px solid #2d3340; border-radius: 10px; padding: 8px; text-align: center;
  }}
  .img-card.state-dry {{ border-color: #4a5568; }}
  .img-card.state-wet {{ border-color: #3498db; }}
  .img-card.state-rain {{ border-color: #e74c3c; }}
  .img-card.main img {{ width: 560px; height: auto; max-width: 92vw; border-radius: 6px; display: block; }}
  .img-card.side img {{ width: 320px; height: auto; opacity: 0.90; border-radius: 6px; display: block; }}
  .img-caption {{ font-size: 12px; color: #9aa4b2; margin-top: 5px; }}

  /* Visual Timeline Bar */
  .timeline-box {{
    width: 100%; max-width: 980px; background: #1b1f27; border: 1px solid #2d3340;
    border-radius: 8px; padding: 10px 14px;
  }}
  .timeline-header {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #9aa4b2; margin-bottom: 6px;
  }}
  .timeline-cells {{
    display: flex; width: 100%; height: 34px; gap: 1px; cursor: pointer;
    background: #101216; padding: 2px; border-radius: 5px;
  }}
  .tcell {{
    flex: 1; height: 100%; border-radius: 2px; position: relative; transition: transform 0.04s;
  }}
  .tcell.st-dry {{ background: #363d4a; }}
  .tcell.st-wet {{ background: #2980b9; }}
  .tcell.st-rain {{ background: #e74c3c; }}
  .tcell.cur {{ outline: 2px solid #ffffff; z-index: 3; transform: scaleY(1.16); }}
  .tcell.in-mark {{ outline: 2px solid #f1c40f; z-index: 2; }}
  .rain-bars {{
    display: flex; width: 100%; height: 16px; gap: 1px; margin-top: 3px; align-items: flex-end;
  }}
  .rbar {{ flex: 1; background: rgba(52, 152, 219, 0.55); border-radius: 1px 1px 0 0; }}
  .timeline-ticks {{
    display: flex; justify-content: space-between; font-size: 11px; color: #7f8a9a; margin-top: 4px;
  }}

  .btn-row {{ display: flex; gap: 9px; flex-wrap: wrap; justify-content: center; }}
  button.act-btn {{
    border: none; border-radius: 8px; padding: 9px 14px; font-size: 13px; font-weight: 700;
    cursor: pointer; color: #fff; display: flex; align-items: center; gap: 6px;
  }}
  button.act-btn:hover {{ filter: brightness(1.12); }}
  .kbd {{
    background: rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.25);
    border-radius: 4px; padding: 1px 5px; font-family: monospace; font-size: 11.5px;
  }}
  .b-dry {{ background: #4a5568; }}
  .b-wet {{ background: #2471a3; }}
  .b-rain {{ background: #c0392b; }}
  .b-play {{ background: #6c3483; }}
  .b-done {{ background: #238636; }}
  .b-clear {{ background: #566573; }}

  .help-bar {{
    font-size: 12px; color: #8c96a6; text-align: center; max-width: 980px; line-height: 1.55;
  }}
</style>
</head>
<body>
<header>
  <div class="title">BKK-Pulse Range Labeler</div>
  <div class="prog-wrap">
    <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:3px;">
      <span id="prog-days">0 / {len(cam_days)} days done</span>
      <span id="prog-frames">0 frames labeled</span>
    </div>
    <div class="prog-bg"><div class="prog-fill" id="prog-fill"></div></div>
  </div>
  <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
    <select id="sel-jump" class="jump-sel" title="Jump to any camera-day"></select>
    <button class="btn-util" id="btn-next-todo">Next Unfinished [N]</button>
    <button class="btn-util" id="btn-ref">Ref BG [B]</button>
    <button class="btn-util" id="btn-api">API Bar [M]</button>
    <button class="btn-util btn-export" id="btn-export">Export JSON [X]</button>
    <input type="file" id="file-import" accept=".json" style="display:none;">
    <button class="btn-util" id="btn-import">Load JSON</button>
  </div>
</header>

<main>
  <div class="meta-bar" id="meta-bar"></div>
  <div class="status-pill" id="status-pill">Ready — scrub with A/D or Space, press 2 (Wet) or 3 (Rain) to mark Start & End</div>

  <div class="stage">
    <div class="img-card main state-dry" id="main-card">
      <img id="main-img" src="" alt="CCTV Frame">
      <div class="img-caption" id="main-cap">Frame</div>
    </div>
    <div class="img-card side" id="ref-card">
      <img id="ref-img" src="" alt="Typical Median BG">
      <div class="img-caption" id="ref-cap">Typical Median BG — [B] to toggle</div>
    </div>
  </div>

  <div class="timeline-box">
    <div class="timeline-header">
      <span id="tl-left">Day Timeline (click any frame to jump)</span>
      <span id="tl-summary">Dry: 0 | Wet: 0 | Rain: 0</span>
    </div>
    <div class="timeline-cells" id="tl-cells"></div>
    <div class="rain-bars" id="rain-bars" style="display:none;"></div>
    <div class="timeline-ticks" id="tl-ticks"></div>
  </div>

  <div class="btn-row">
    <button class="act-btn b-play" id="btn-play"><span class="kbd">Space</span> Play / Pause</button>
    <button class="act-btn b-wet" id="btn-mark-wet"><span class="kbd">2</span> Start / End Wet Range</button>
    <button class="act-btn b-rain" id="btn-mark-rain"><span class="kbd">3</span> Start / End Rain Range</button>
    <button class="act-btn b-dry" id="btn-mark-dry"><span class="kbd">1</span> Erase / Dry Range</button>
    <button class="act-btn b-clear" id="btn-clear"><span class="kbd">C</span> Clear Day</button>
    <button class="act-btn b-done" id="btn-done"><span class="kbd">Enter</span> Mark Day Done & Next &rarr;</button>
  </div>

  <div class="help-bar">
    <strong>Scrub:</strong> <code>A</code> (-10m) &nbsp;|&nbsp; <code>D</code> (+10m) &nbsp;|&nbsp; <code>Q / E</code> (-50m / +50m) &nbsp;|&nbsp; <code>Space</code> Play/Pause (10 fps)<br>
    <strong>Paint Ranges:</strong> Press <code>2</code> (Wet), <code>3</code> (Active Rain), or <code>1</code> (Dry erase) at <strong>Start</strong>, scrub to <strong>End</strong>, press the same key again to fill! (<code>Shift+1/2/3</code> stamps 1 frame; <code>Esc</code> cancels open mark)<br>
    <strong>Navigate Days:</strong> <code>Enter</code> marks day Done (if unpainted = 100% Dry!) & advances &nbsp;|&nbsp; <code>&larr; / &rarr;</code> prev/next day &nbsp;|&nbsp; <code>N</code> next unfinished &nbsp;|&nbsp; <code>X</code> export <code>range_labels.json</code>
  </div>
</main>

<script>
const CAM_DAYS = {json.dumps(cam_days)};
const STORAGE_KEY = 'bkk_pulse_range_labels_v1';

// savedState[dayKey] = {{ done: bool, states: ['dry'|'wet'|'rain', ...] }}
let savedState = {{}};
try {{
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) savedState = JSON.parse(raw);
}} catch (e) {{}}

let dayIdx = 0;
let frameIdx = 0;
let markStart = null;   // {{ pos: int, label: 'dry'|'wet'|'rain' }}
let showRef = true;
let showApiBar = false;
let playTimer = null;

// Populate jump dropdown
const selJump = document.getElementById('sel-jump');
CAM_DAYS.forEach((cd, i) => {{
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `${{i + 1}}. cam ${{cd.cam_id}} | ${{cd.date}} (${{cd.corridor.slice(0, 14)}})`;
  selJump.appendChild(opt);
}});

// Start at first unfinished camera-day
const firstTodo = CAM_DAYS.findIndex(cd => !(savedState[cd.key] && savedState[cd.key].done));
if (firstTodo >= 0) dayIdx = firstTodo;

function saveLocal() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(savedState)); }} catch (e) {{}}
}}

function getDayStates(cd) {{
  const entry = savedState[cd.key];
  if (entry && Array.isArray(entry.states) && entry.states.length === cd.frames.length) {{
    return entry.states;
  }}
  return new Array(cd.frames.length).fill('dry');
}}

function setDayStates(cd, states, doneFlag) {{
  const prevDone = savedState[cd.key] ? !!savedState[cd.key].done : false;
  savedState[cd.key] = {{
    done: doneFlag !== undefined ? doneFlag : prevDone,
    states: states,
  }};
  saveLocal();
}}

function stopPlay() {{
  if (playTimer !== null) {{
    clearInterval(playTimer);
    playTimer = null;
  }}
}}

function togglePlay() {{
  if (playTimer !== null) {{
    stopPlay();
    renderStatus();
    return;
  }}
  playTimer = setInterval(() => {{
    const cd = CAM_DAYS[dayIdx];
    if (frameIdx < cd.frames.length - 1) {{
      frameIdx++;
      renderFrameOnly();
    }} else {{
      stopPlay();
      renderStatus();
    }}
  }}, 110);
  renderStatus();
}}

function preloadDay(cd, center) {{
  for (let d = -6; d <= 12; d++) {{
    const p = center + d;
    if (p >= 0 && p < cd.frames.length) {{
      const im = new Image();
      im.src = '../../Dataset_Clean_V1/' + cd.frames[p][2];
    }}
  }}
}}

function goToDay(newIdx) {{
  stopPlay();
  markStart = null;
  dayIdx = Math.max(0, Math.min(CAM_DAYS.length - 1, newIdx));
  frameIdx = 0;
  selJump.value = String(dayIdx);
  renderAll();
}}

function applyRangeKey(label, singleFrame) {{
  const cd = CAM_DAYS[dayIdx];
  const states = getDayStates(cd).slice();

  if (singleFrame) {{
    states[frameIdx] = label;
    setDayStates(cd, states);
    markStart = null;
    renderAll();
    return;
  }}

  if (markStart === null || markStart.label !== label) {{
    markStart = {{ pos: frameIdx, label: label }};
    renderAll();
  }} else {{
    const lo = Math.min(markStart.pos, frameIdx);
    const hi = Math.max(markStart.pos, frameIdx);
    for (let i = lo; i <= hi; i++) states[i] = label;
    setDayStates(cd, states);
    markStart = null;
    renderAll();
  }}
}}

function markDoneAndNext() {{
  stopPlay();
  const cd = CAM_DAYS[dayIdx];
  const states = getDayStates(cd).slice();
  setDayStates(cd, states, true);
  markStart = null;
  if (dayIdx < CAM_DAYS.length - 1) goToDay(dayIdx + 1);
  else renderAll();
}}

function renderStatus() {{
  const cd = CAM_DAYS[dayIdx];
  const pill = document.getElementById('status-pill');
  const isDone = savedState[cd.key] && savedState[cd.key].done;
  if (markStart !== null) {{
    const sHm = cd.frames[markStart.pos][1];
    const lblText = markStart.label === 'wet' ? 'WET ROAD' : (markStart.label === 'rain' ? 'ACTIVE RAIN' : 'DRY ERASE');
    pill.className = 'status-pill marking-' + markStart.label;
    pill.textContent = `🟡 MARKING ${{lblText}} starting at ${{sHm}} — scrub to END and press [${{markStart.label === 'wet' ? '2' : (markStart.label === 'rain' ? '3' : '1')}}] again (Esc to cancel)`;
  }} else if (playTimer !== null) {{
    pill.className = 'status-pill';
    pill.textContent = '▶ Playing day time-lapse — press Space to pause';
  }} else if (isDone) {{
    pill.className = 'status-pill done-day';
    pill.textContent = '✅ Day marked DONE — press → / Enter to continue, or edit ranges anytime';
  }} else {{
    pill.className = 'status-pill';
    pill.textContent = 'Scrub with A/D or Space • Press 2 (Wet) or 3 (Rain) twice to paint a range • Press Enter when day is done';
  }}
}}

function renderFrameOnly() {{
  const cd = CAM_DAYS[dayIdx];
  const states = getDayStates(cd);
  const f = cd.frames[frameIdx];
  const st = states[frameIdx];

  document.getElementById('main-img').src = '../../Dataset_Clean_V1/' + f[2];
  const isNight = f[3] >= 18;
  document.getElementById('ref-img').src = isNight ? cd.bg_night : cd.bg_day;
  document.getElementById('ref-cap').textContent = `Typical ${{isNight ? 'Night' : 'Day'}} Median BG — [B] to toggle`;
  document.getElementById('ref-card').style.display = showRef ? 'block' : 'none';

  const card = document.getElementById('main-card');
  card.className = 'img-card main state-' + st;
  const stNice = st === 'wet' ? 'WET ROAD' : (st === 'rain' ? 'ACTIVE RAIN' : 'DRY');
  let cap = `Time: <strong>${{f[1]}}</strong> (Frame ${{frameIdx + 1}}/${{cd.frames.length}}) &nbsp;|&nbsp; State: <strong>${{stNice}}</strong>`;
  if (showApiBar) cap += ` &nbsp;|&nbsp; <span style="color:#8fd1ff;">API: ${{f[4]}} mm</span>`;
  document.getElementById('main-cap').innerHTML = cap;

  // Update active cursor on timeline cells without rebuilding DOM
  const cells = document.getElementById('tl-cells').children;
  for (let i = 0; i < cells.length; i++) {{
    cells[i].classList.toggle('cur', i === frameIdx);
  }}
  preloadDay(cd, frameIdx);
}}

function renderAll() {{
  const cd = CAM_DAYS[dayIdx];
  const states = getDayStates(cd);
  if (frameIdx >= cd.frames.length) frameIdx = cd.frames.length - 1;

  // Header progress
  let doneDays = 0;
  let doneFrames = 0;
  CAM_DAYS.forEach(item => {{
    const en = savedState[item.key];
    if (en && en.done) {{
      doneDays++;
      doneFrames += item.frames.length;
    }}
  }});
  document.getElementById('prog-days').textContent = `${{doneDays}} / ${{CAM_DAYS.length}} days done (Day #${{dayIdx + 1}})`;
  document.getElementById('prog-frames').textContent = `${{doneFrames.toLocaleString()}} frames labeled`;
  document.getElementById('prog-fill').style.width = `${{(doneDays / CAM_DAYS.length) * 100}}%`;

  // Meta bar
  document.getElementById('meta-bar').innerHTML =
    `<span><strong>cam_id:</strong> ${{cd.cam_id}}</span>` +
    `<span><strong>Date:</strong> ${{cd.date}}</span>` +
    `<span><strong>Corridor:</strong> ${{cd.corridor}}</span>` +
    `<span><strong>Location:</strong> ${{cd.location}}</span>`;

  // Timeline cells
  const tlCells = document.getElementById('tl-cells');
  tlCells.innerHTML = '';
  let cDry = 0, cWet = 0, cRain = 0;
  cd.frames.forEach((f, i) => {{
    const st = states[i];
    if (st === 'wet') cWet++;
    else if (st === 'rain') cRain++;
    else cDry++;
    const div = document.createElement('div');
    div.className = `tcell st-${{st}}${{i === frameIdx ? ' cur' : ''}}${{markStart && markStart.pos === i ? ' in-mark' : ''}}`;
    div.title = `${{f[1]}} (${{st}})`;
    div.addEventListener('click', () => {{
      stopPlay();
      frameIdx = i;
      renderFrameOnly();
    }});
    tlCells.appendChild(div);
  }});
  document.getElementById('tl-summary').textContent = `Dry: ${{cDry}} | Wet: ${{cWet}} | Rain: ${{cRain}}`;

  // Optional API rain sparkline bar
  const rBars = document.getElementById('rain-bars');
  rBars.style.display = showApiBar ? 'flex' : 'none';
  if (showApiBar) {{
    rBars.innerHTML = '';
    const maxR = Math.max(1.0, ...cd.frames.map(f => f[4]));
    cd.frames.forEach(f => {{
      const b = document.createElement('div');
      b.className = 'rbar';
      b.style.height = Math.round((f[4] / maxR) * 100) + '%';
      b.title = `${{f[1]}}: ${{f[4]}} mm`;
      rBars.appendChild(b);
    }});
  }}

  // Ticks
  const ticks = document.getElementById('tl-ticks');
  const n = cd.frames.length;
  const tickIdxs = [0, Math.floor(n*0.25), Math.floor(n*0.5), Math.floor(n*0.75), n - 1];
  ticks.innerHTML = tickIdxs.map(i => `<span>${{cd.frames[i][1]}}</span>`).join('');

  selJump.value = String(dayIdx);
  renderStatus();
  renderFrameOnly();
}}

function exportJson() {{
  const out = [];
  CAM_DAYS.forEach(cd => {{
    const en = savedState[cd.key];
    if (!en || !en.done) return;
    const states = en.states;
    // Compress contiguous non-dry runs into clean [start_ts, end_ts, label] ranges
    const ranges = [];
    let i = 0;
    while (i < states.length) {{
      const st = states[i];
      if (st === 'dry') {{ i++; continue; }}
      let j = i;
      while (j + 1 < states.length && states[j + 1] === st) j++;
      ranges.push({{
        start_ts: cd.frames[i][0],
        end_ts: cd.frames[j][0],
        label: st,
      }});
      i = j + 1;
    }}
    out.push({{
      cam_id: cd.cam_id,
      date: cd.date,
      n_frames: cd.frames.length,
      ranges: ranges,
    }});
  }});
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: 'application/json' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'range_labels.json';
  a.click();
  URL.revokeObjectURL(url);
}}

// UI wiring
selJump.addEventListener('change', () => goToDay(parseInt(selJump.value, 10)));
document.getElementById('btn-play').addEventListener('click', togglePlay);
document.getElementById('btn-mark-wet').addEventListener('click', () => applyRangeKey('wet', false));
document.getElementById('btn-mark-rain').addEventListener('click', () => applyRangeKey('rain', false));
document.getElementById('btn-mark-dry').addEventListener('click', () => applyRangeKey('dry', false));
document.getElementById('btn-clear').addEventListener('click', () => {{
  const cd = CAM_DAYS[dayIdx];
  setDayStates(cd, new Array(cd.frames.length).fill('dry'), false);
  markStart = null;
  renderAll();
}});
document.getElementById('btn-done').addEventListener('click', markDoneAndNext);
document.getElementById('btn-ref').addEventListener('click', () => {{ showRef = !showRef; renderFrameOnly(); }});
document.getElementById('btn-api').addEventListener('click', () => {{ showApiBar = !showApiBar; renderAll(); }});
document.getElementById('btn-export').addEventListener('click', exportJson);
document.getElementById('btn-next-todo').addEventListener('click', () => {{
  const nxt = CAM_DAYS.findIndex((cd, i) => i > dayIdx && !(savedState[cd.key] && savedState[cd.key].done));
  const fb = CAM_DAYS.findIndex(cd => !(savedState[cd.key] && savedState[cd.key].done));
  if (nxt >= 0) goToDay(nxt);
  else if (fb >= 0) goToDay(fb);
}});
document.getElementById('btn-import').addEventListener('click', () => document.getElementById('file-import').click());
document.getElementById('file-import').addEventListener('change', (ev) => {{
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const arr = JSON.parse(reader.result);
      const dayMap = new Map(CAM_DAYS.map(cd => [cd.key, cd]));
      arr.forEach(item => {{
        const key = `${{item.cam_id}}_${{item.date}}`;
        const cd = dayMap.get(key);
        if (!cd) return;
        const states = new Array(cd.frames.length).fill('dry');
        (item.ranges || []).forEach(rg => {{
          cd.frames.forEach((f, idx) => {{
            if (f[0] >= rg.start_ts && f[0] <= rg.end_ts) states[idx] = rg.label;
          }});
        }});
        savedState[key] = {{ done: true, states: states }};
      }});
      saveLocal();
      renderAll();
    }} catch (e) {{ alert('Invalid range_labels.json'); }}
  }};
  reader.readAsText(file);
}});

// Keyboard controls
document.addEventListener('keydown', (e) => {{
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  const cd = CAM_DAYS[dayIdx];

  if (k === 'a') {{
    e.preventDefault(); stopPlay();
    frameIdx = Math.max(0, frameIdx - 1);
    renderFrameOnly();
  }} else if (k === 'd') {{
    e.preventDefault(); stopPlay();
    frameIdx = Math.min(cd.frames.length - 1, frameIdx + 1);
    renderFrameOnly();
  }} else if (k === 'q') {{
    e.preventDefault(); stopPlay();
    frameIdx = Math.max(0, frameIdx - 5);
    renderFrameOnly();
  }} else if (k === 'e') {{
    e.preventDefault(); stopPlay();
    frameIdx = Math.min(cd.frames.length - 1, frameIdx + 5);
    renderFrameOnly();
  }} else if (e.key === ' ') {{
    e.preventDefault();
    togglePlay();
  }} else if (e.code === 'Digit1' || k === '1') {{
    e.preventDefault(); applyRangeKey('dry', e.shiftKey);
  }} else if (e.code === 'Digit2' || k === '2') {{
    e.preventDefault(); applyRangeKey('wet', e.shiftKey);
  }} else if (e.code === 'Digit3' || k === '3') {{
    e.preventDefault(); applyRangeKey('rain', e.shiftKey);
  }} else if (e.key === 'Escape') {{
    markStart = null; renderAll();
  }} else if (e.key === 'Enter') {{
    e.preventDefault(); markDoneAndNext();
  }} else if (e.key === 'ArrowLeft') {{
    e.preventDefault(); goToDay(dayIdx - 1);
  }} else if (e.key === 'ArrowRight') {{
    e.preventDefault(); goToDay(dayIdx + 1);
  }} else if (k === 'c') {{
    setDayStates(cd, new Array(cd.frames.length).fill('dry'), false);
    markStart = null; renderAll();
  }} else if (k === 'b') {{
    showRef = !showRef; renderFrameOnly();
  }} else if (k === 'm') {{
    showApiBar = !showApiBar; renderAll();
  }} else if (k === 'n') {{
    const nxt = CAM_DAYS.findIndex((item, i) => i > dayIdx && !(savedState[item.key] && savedState[item.key].done));
    const fb = CAM_DAYS.findIndex(item => !(savedState[item.key] && savedState[item.key].done));
    if (nxt >= 0) goToDay(nxt);
    else if (fb >= 0) goToDay(fb);
  }} else if (k === 'x') {{
    exportJson();
  }}
}});

renderAll();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return len(cam_days), total_frames


def main() -> int:
    meta_df = pd.read_parquet(META_PATH)
    manifest_df = pd.read_parquet(MANIFEST_PATH)
    ext_df = pd.read_parquet(EXT_PATH)

    RAIN_DIR.mkdir(parents=True, exist_ok=True)
    n_days, n_frames = build_range_labeler_html(meta_df, manifest_df, ext_df, HTML_OUT)
    print(f"[Range Labeler] Built {n_days} camera-days ({n_frames:,} total frames)")
    print(f"[Range Labeler] Wrote {HTML_OUT.relative_to(PROJECT_ROOT)} ({HTML_OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
