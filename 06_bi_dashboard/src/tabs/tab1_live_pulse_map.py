"""Traffic pages: observed 7-day CCTV explorer (+ held-out 30-min AI check) and trip planner."""

from __future__ import annotations

import datetime
import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    load_corridor_geometry,
    load_traffy_complaints,
    resolve_frame_image_path,
    resolve_median_bg_path,
)
from i18n import force_choice, get_lang, pick, road_name, status_label, tr
from routing_engine import (
    ci_to_traffic_color,
    compute_corridor_summary,
    compute_scope_hourly_profile,
    predict_city_future_date,
)
from ui_helpers import (
    ci_badge,
    ci_legend,
    compute_cam_pcu_p99_scale,
    format_forward_30m_breakdown,
    load_display_frame_image,
    page_header,
    render_frame_telemetry_header,
    roll_attrs,
)
from weather_service import get_day_hourly_weather

ADVISOR_DAY_PRESETS: dict[str, tuple[datetime.date, bool]] = {
    "weekday": (datetime.date(2026, 12, 14), False),
    "saturday": (datetime.date(2026, 12, 19), False),
    "sunday_holiday": (datetime.date(2026, 12, 20), True),
}

ADVISOR_RAIN_LEVELS: dict[str, float] = {
    "light": 5.0,
    "heavy": 15.0,
    "storm": 30.0,
}


def _ci_marker_size(ci: float) -> int:
    if ci >= 75.0:
        return 19
    if ci >= 65.0:
        return 16
    if ci >= 40.0:
        return 13
    return 10


def _attach_refined_corridor(meta_df: pd.DataFrame, corridor_order_df: pd.DataFrame) -> pd.DataFrame:
    out = meta_df.copy()
    if not corridor_order_df.empty and {"cam_id", "corridor"}.issubset(corridor_order_df.columns):
        cmap = corridor_order_df.set_index("cam_id")["corridor"].to_dict()
        out["corridor"] = out["cam_id"].astype(int).map(cmap).fillna(out["corridor"])
    return out


def _build_corridor_keys(meta_df: pd.DataFrame, all_first: bool = True) -> tuple[list[str], dict[str, int]]:
    counts = meta_df.groupby("corridor")["cam_id"].count().sort_values(ascending=False)
    keys: list[str] = []
    cam_counts: dict[str, int] = {"ALL": int(len(meta_df))}
    if all_first:
        keys.append("ALL")
    for cor, cnt in counts.items():
        c_str = str(cor)
        keys.append(c_str)
        cam_counts[c_str] = int(cnt)
    if not all_first:
        keys.append("ALL")
    return keys, cam_counts


def _format_corridor_option(cor_key: str, cam_counts: dict[str, int]) -> str:
    if cor_key == "ALL":
        return tr(f"All Bangkok ({cam_counts.get('ALL', 100)})", f"ทั่ว กทม. ({cam_counts.get('ALL', 100)})")
    return f"{road_name(cor_key)} ({cam_counts.get(cor_key, 0)})"


_TRAFFY_TYPE_EN: dict[str, str] = {
    "ถนน": "Road",
    "ผิดกฎจราจร": "Traffic violation",
    "ไฟฟ้า": "Street lights / power",
    "ความสะอาด": "Cleanliness",
    "ทางเท้า": "Sidewalk",
    "อื่นๆ": "Other",
    "เสียง": "Noise",
    "อาคารสถานที่ชำรุด": "Damaged building",
    "หาบเร่แผงลอย": "Street vendors",
    "ต้นไม้": "Trees",
    "ฝุ่นควัน&กลิ่น&PM2.5": "Dust / smoke / PM2.5",
    "น้ำท่วม": "Flooding",
    "เสนอแนะ": "Suggestion",
    "จุดเสี่ยง": "Hazard spot",
    "สายสื่อสาร": "Cables",
    "อุปกรณ์ชำรุด": "Broken equipment",
    "สัตว์": "Animals",
    "คนเร่ร่อน": "Homeless",
    "ท่อระบายน้ำ": "Drainage",
    "ป้าย": "Signs",
    "ประปา": "Water supply",
    "ควันดำ": "Black smoke",
    "ขอใช้บริการ": "Service request",
    "ขอความช่วยเหลือ": "Help request",
    "บริจาค/ช่วยเหลือ": "Donation / aid",
    "คุ้มครองผู้บริโภค": "Consumer protection",
    "ภัยออนไลน์": "Online scam",
    "ยาเสพติด": "Drugs",
    "ทุจริต": "Corruption",
    "ขึ้นทะเบียน&สำรวจ": "Registration / survey",
    "PM2.5": "PM2.5",
    "การเดินทาง": "Transport",
    "สะพาน": "Bridge",
    "คลอง": "Canal",
    "ร้องเรียนเจ้าหน้าที่": "Staff complaint",
    "ความปลอดภัย": "Safety",
    "แสงสว่าง": "Lighting",
    "กีดขวาง": "Obstruction",
    "ห้องน้ำ": "Toilets",
    "สอบถาม": "Inquiry",
}

_TRAFFY_STATUS_EN: dict[str, str] = {
    "ส่งต่อ(ใหม่)": "Forwarded",
    "กำลังดำเนินการ": "In progress",
    "เสร็จสิ้น": "Resolved",
    "รอรับเรื่อง": "Waiting",
    "รับเรื่อง": "Accepted",
    "ไม่เกี่ยวข้อง / ยกเลิก": "Cancelled",
    "ของบประมาณ": "Budget request",
    "ขั้นตอนทางกฎหมาย": "Legal process",
    "จัดทำนโยบาย": "Policy",
    "ศึกษาปัญหา": "Under study",
    "จัดซื้อจัดจ้าง": "Procurement",
}


def _first_type(raw: Any) -> str:
    return str(raw).split(",")[0].strip() if raw is not None and str(raw).strip() else "อื่นๆ"


def _traffy_nearby(lat: float, lon: float, complaints: pd.DataFrame, radius_m: float = 1000.0) -> pd.DataFrame:
    """Complaints within `radius_m` of a point, newest first, with Haversine distance."""
    if complaints.empty:
        return complaints
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(complaints["lat"].to_numpy()), np.radians(complaints["lon"].to_numpy())
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    dist = 6_371_000.0 * 2 * np.arcsin(np.sqrt(a))
    out = complaints.assign(distance_m=dist)
    return out[out["distance_m"] <= radius_m].sort_values("timestamp", ascending=False)


def _on_map_click() -> None:
    """Map point click → select that camera in the side panel (clears the camera filter)."""
    state = st.session_state.get("t1_map")
    try:
        points = state["selection"]["points"]
    except (KeyError, TypeError):
        points = getattr(getattr(state, "selection", None), "points", []) or []
    if not points:
        return
    cid = points[0].get("customdata")
    if isinstance(cid, (list, tuple)):
        cid = cid[0] if cid else None
    if cid is None:
        return
    if isinstance(cid, str) and not cid.isdigit():
        # A Traffy report pin: open its details instead of switching camera.
        st.session_state["t1_traffy_open"] = cid
        return
    force_choice("t1_obs_cam", int(cid))
    force_choice("t1_cam_filter", "all")


_TH_DAYS = ("จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา.")
_TH_MONTHS = ("ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.")


def _fmt_day(d: Any) -> str:
    ts = pd.Timestamp(d)
    if get_lang() == "th":
        return f"{_TH_DAYS[ts.dayofweek]} {ts.day} {_TH_MONTHS[ts.month - 1]}"
    return ts.strftime("%a %d %b")


def _section_title(title: str, sub: str, roll: str | None = None) -> None:
    st.markdown(f"<div class='bkk-sec'>{title}<small{roll_attrs(roll, f'· {sub}')}>· {sub}</small></div>", unsafe_allow_html=True)


_TRAFFY_RADIUS_M = 1000.0


def _ring(lat: float, lon: float, radius_m: float, n: int = 72) -> tuple[list[float], list[float]]:
    """Lat/lon outline of a circle (for the Traffy count radius around the selected camera)."""
    t = np.linspace(0.0, 2 * np.pi, n + 1)
    dlat = radius_m / 110_570.0 * np.sin(t)
    dlon = radius_m / (111_320.0 * np.cos(np.radians(lat))) * np.cos(t)
    return (lat + dlat).tolist(), (lon + dlon).tolist()


def _pin_shapes(
    lats: pd.Series, lons: pd.Series, shape: str, size_px: float, zoom: float
) -> tuple[list[float | None], list[float | None]]:
    """Lat/lon outlines (None-separated) of a small square or triangle around each point, for a filled Scattermap.

    Map markers can only be coloured as circles, so the Traffy pins are drawn as polygons sized to `size_px`
    screen pixels at the map's starting zoom (they grow with the map when the user zooms in).
    """
    m_per_px = 78_271.517 / 2**zoom  # MapLibre 512-px tiles, at the equator
    if shape == "triangle":
        unit = [(0.0, 0.62), (0.56, -0.38), (-0.56, -0.38), (0.0, 0.62)]  # points up, centred on the pin
    else:
        unit = [(-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)]
    out_lat: list[float | None] = []
    out_lon: list[float | None] = []
    for lat, lon in zip(lats.astype(float), lons.astype(float)):
        cos = float(np.cos(np.radians(lat)))
        side_m = size_px * m_per_px * cos  # ground metres per pixel shrink with cos(lat)
        for dx, dy in unit:
            out_lat.append(lat + dy * side_m / 110_570.0)
            out_lon.append(lon + dx * side_m / (111_320.0 * cos))
        out_lat.append(None)
        out_lon.append(None)
    return out_lat, out_lon


def _dist_to_nearest_m(points: pd.DataFrame, cams: pd.DataFrame) -> np.ndarray:
    """Haversine distance (m) from each point to its nearest camera."""
    if points.empty or cams.empty:
        return np.full(len(points), np.inf)
    p_lat = np.radians(points["lat"].to_numpy(float))[:, None]
    p_lon = np.radians(points["lon"].to_numpy(float))[:, None]
    c_lat = np.radians(cams["lat"].to_numpy(float))[None, :]
    c_lon = np.radians(cams["lon"].to_numpy(float))[None, :]
    a = np.sin((c_lat - p_lat) / 2) ** 2 + np.cos(p_lat) * np.cos(c_lat) * np.sin((c_lon - p_lon) / 2) ** 2
    return (6_371_000.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).min(axis=1)


def _traffy_on_day(complaints: pd.DataFrame, day: str) -> pd.DataFrame:
    """Reports filed on the given calendar day (Bangkok local time, as stored)."""
    if complaints.empty:
        return complaints
    d0 = pd.Timestamp(day)
    return complaints[(complaints["timestamp"] >= d0) & (complaints["timestamp"] < d0 + pd.Timedelta(days=1))]


def _render_traffy_section(cam_id: int, lat: float, lon: float, day: str) -> None:
    """Citizen reports within 1 km of the camera, filed on the selected day."""
    _section_title("Traffy Fondue", tr(f"within 1 km · Cam {cam_id}", f"รัศมี 1 กม. · Cam {cam_id}"), roll="lv-tf-sec")
    st.caption(tr(f"Reports filed on {_fmt_day(day)}", f"เรื่องที่แจ้งในวัน{_fmt_day(day)}"))
    complaints, source = load_traffy_complaints()
    day_df = _traffy_on_day(complaints, day)
    covered = not day_df.empty or (
        not complaints.empty and complaints["timestamp"].min() <= pd.Timestamp(day) <= complaints["timestamp"].max()
    )
    wide = _traffy_nearby(lat, lon, day_df, radius_m=5000.0) if not day_df.empty else day_df
    near = wide[wide["distance_m"] <= _TRAFFY_RADIUS_M] if not wide.empty else wide
    if covered:
        tot = len(near)
        fl = int((near["problem_type"] == "flood").sum()) if tot else 0
        rd = int((near["problem_type"] == "traffic").sum()) if tot else 0

        def sub(n: int, kind: str) -> str:
            # None inside 1 km: say how far the nearest one is, so a pin just outside the ring on the map adds up.
            if n == 0 and not wide.empty:
                outside = wide[wide["problem_type"] == kind]
                if not outside.empty:
                    km = float(outside["distance_m"].min()) / 1000.0
                    return tr(f"nearest {km:.1f} km away", f"ใกล้สุดห่าง {km:.1f} กม.")
            return tr(f"{n / tot:.0%} of reports", f"{n / tot:.0%} ของทั้งหมด") if tot else ""

        _stat_tiles([
            (tr("All reports", "เรื่องแจ้งทั้งหมด"), f"{tot}", tr("citizen reports", "เรื่องจากประชาชน"), ""),
            (tr("Rain & flooding", "ฝน / น้ำท่วม"), f"{fl}", sub(fl, "flood"), "#8EB8CC"),
            (tr("Road & traffic", "ถนน / จราจร"), f"{rd}", sub(rd, "traffic"), "#E3A06F"),
        ], size="lg", roll="lv-tf")
    else:
        _stat_tiles([(tr("All reports", "เรื่องแจ้งทั้งหมด"), "—", tr("no data for this day", "ไม่มีข้อมูลวันนี้"), "")], size="lg", roll="lv-tf")
    with st.expander(tr(f"Report list · {len(near)}", f"รายการเรื่องแจ้ง · {len(near)}")):
        if near.empty:
            st.caption(
                tr("No reports within 1 km on this day.", "ไม่มีเรื่องแจ้งในรัศมี 1 กม. ในวันนี้") if covered
                else tr("Report data does not cover this day.", "ข้อมูลเรื่องแจ้งไม่ครอบคลุมวันนี้")
            )
        else:
            _traffy_table(near)


def _traffy_table(near: pd.DataFrame) -> None:
    """Reports as a scrollable list of cards: the full description wraps instead of being cut off in a table cell."""
    items = []
    for r in near.itertuples():
        pt = str(r.problem_type)
        clr = _TRAFFY_PIN.get(pt, _TRAFFY_PIN["other"])
        desc = " ".join(str(r.description or "").split())
        items.append(
            f"<div class='bkk-rep'><div class='bkk-rep-top'>"
            f"<span class='bkk-rep-dot {_TRAFFY_SHAPE.get(pt, '')}' style='background:{clr}'></span>"
            f"<b>{html.escape(_traffy_type_label(r.type_raw))}</b>"
            f"<span class='bkk-rep-meta'>{pd.Timestamp(r.timestamp):%H:%M} · {html.escape(_traffy_status_label(r.status))}"
            f" · {r.distance_m:,.0f} m</span></div>"
            + (f"<div class='bkk-rep-desc'>{html.escape(desc)}</div>" if desc else "")
            + "</div>"
        )
    st.markdown(f"<div class='bkk-replist'>{''.join(items)}</div>", unsafe_allow_html=True)


# ── Rain layer: a weather-radar style haze over the areas where the cameras see rain at the selected time ──
# Each working camera gives a rain score (0 = dry … ~90 = downpour, from Task 04's rain detector). Scores are
# smoothed over ~2.5 km (so rain between neighbouring wet cameras reads as one rain cell, and dry cameras pull the
# surface back to dry), every raining camera keeps at least a ~1 km cell of its own, and low-frequency noise breaks
# the edges up like radar returns. Below the "wet" threshold the surface is fully transparent.
_RAIN_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (18.0, (176, 222, 250)),
    (45.0, (110, 178, 240)),
    (70.0, (52, 120, 222)),
    (85.0, (28, 66, 178)),
)
_RAIN_FLOOR = 16.0  # below this the pixel is dry → transparent
_RAIN_MAX_ALPHA = 0.6


def _rain_rgba(score: np.ndarray) -> np.ndarray:
    xs = np.array([s[0] for s in _RAIN_STOPS])
    rgb = np.stack([np.interp(score, xs, [s[1][i] for s in _RAIN_STOPS]) for i in range(3)], axis=-1)
    alpha = np.clip((score - _RAIN_FLOOR) / 30.0, 0.0, 1.0) ** 0.8 * _RAIN_MAX_ALPHA
    return np.concatenate([rgb, alpha[..., None] * 255.0], axis=-1).astype(np.uint8)


def _radar_noise(h: int, w: int, seed: int) -> np.ndarray:
    """Smooth value noise in about [-1, 1] (three octaves), for organic rain-cell edges."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    for cells, amp in ((5, 1.0), (11, 0.5), (23, 0.25)):
        g = rng.random((cells, max(2, int(cells * w / h) + 1)))
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += amp * (np.asarray(im, dtype=float) / 255.0 - 0.5)
    return out / 0.875


def _cam_rain_score(rows: pd.DataFrame) -> np.ndarray:
    """Rain score per camera: the detector's severity where it flags rain / a wet road, else 0 (dry)."""
    sev = pd.to_numeric(rows.get("rain_severity_score"), errors="coerce").fillna(0.0).to_numpy()
    rain = rows["is_rain"].to_numpy(bool)
    wet = rows["is_wet_only"].to_numpy(bool)
    return np.where(rain, np.maximum(sev, 70.0), np.where(wet, np.clip(sev, 22.0, 45.0), 0.0))


@st.cache_data(show_spinner=False, max_entries=64)
def _rain_overlay(points: tuple[tuple[float, float, float], ...], seed: int = 0) -> tuple[str, list[list[float]]] | None:
    """PNG data URI + corner coordinates for the rain haze from `(lat, lon, score)` per working camera."""
    import base64
    import io

    from PIL import Image, ImageFilter

    pts = np.array(points, dtype=float)
    if pts.size == 0 or pts[:, 2].max() < _RAIN_FLOOR:
        return None
    lat, lon, val = pts[:, 0], pts[:, 1], pts[:, 2]
    pad = 0.08
    lat0, lat1 = float(lat.min()) - pad, float(lat.max()) + pad
    lon0, lon1 = float(lon.min()) - pad, float(lon.max()) + pad
    coslat = np.cos(np.radians(0.5 * (lat0 + lat1)))
    w = 420
    h = max(2, int(round(w * (lat1 - lat0) / ((lon1 - lon0) * coslat))))
    glon, glat = np.meshgrid(np.linspace(lon0, lon1, w), np.linspace(lat1, lat0, h))
    dx = (glon[..., None] - lon) * 111.32 * coslat
    dy = (glat[..., None] - lat) * 110.57
    d2 = dx * dx + dy * dy  # km²
    k = np.exp(-d2 / (2 * 2.4**2))  # ~2.5 km smoothing: one cell over neighbouring wet cameras
    den = k.sum(axis=-1)
    field = (k * val).sum(axis=-1) / np.maximum(den, 1e-9)
    field *= 1.0 - np.exp(-den / 0.35)  # fade out where no camera can vouch for the weather
    own = (val * np.exp(-d2 / (2 * 0.9**2))).max(axis=-1)  # an isolated shower keeps its own ~1 km cell
    field = np.maximum(field, 0.85 * own)
    field *= 1.0 + 0.45 * _radar_noise(h, w, seed)
    img = Image.fromarray(_rain_rgba(field), "RGBA").filter(ImageFilter.GaussianBlur(4))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return uri, [[lon0, lat1], [lon1, lat1], [lon1, lat0], [lon0, lat0]]


def _rain_legend(n_rain: int, n_wet: int) -> str:
    max_txt = tr(f"{n_rain} raining · {n_wet} wet", f"ฝนตก {n_rain} · ถนนเปียก {n_wet}")
    stops = ", ".join(f"rgb{s[1]} {i / (len(_RAIN_STOPS) - 1) * 100:.0f}%" for i, s in enumerate(_RAIN_STOPS))
    return (
        "<div class='bkk-rainbar'><span class='bkk-rainbar-lbl'>"
        + html.escape(tr("Rain seen by cameras", "ฝนที่กล้องเห็น"))
        + f"</span><div class='bkk-rainbar-track'><div class='bkk-rainbar-grad' style='background:linear-gradient(90deg,{stops})'></div>"
        f"<div class='bkk-rainbar-ticks'><span>{html.escape(tr('light', 'เบา'))}</span><span>{html.escape(tr('heavy', 'หนัก'))}</span></div></div>"
        f"<span class='bkk-rainbar-max'{roll_attrs('lv-rain', max_txt)}>{html.escape(max_txt)}</span></div>"
    )


# ── Traffy layer: the day's citizen reports as small, quiet pins under the cameras ──
# Rain / flood pins in cyan (reads against both the dark map and the blue rain surface), road pins in soft pink.
_TRAFFY_PIN = {"flood": "#62D8E8", "traffic": "#E3A3C4", "other": "#A6A6AE"}
# ...and in shape too: rain / flood as squares, road & traffic as triangles (CSS classes in app.py).
_TRAFFY_SHAPE = {"flood": "sq", "traffic": "tri"}


def _traffy_type_label(raw: Any) -> str:
    t = _first_type(raw)
    return t if get_lang() == "th" else _TRAFFY_TYPE_EN.get(t, t)


def _traffy_status_label(raw: Any) -> str:
    s = str(raw or "")
    return s if get_lang() == "th" else _TRAFFY_STATUS_EN.get(s, s)


def _traffy_hover(r: Any) -> str:
    desc = " ".join(str(r.description or "").split())
    desc = html.escape(desc[:70] + ("…" if len(desc) > 70 else ""))
    return (
        f"<b>{html.escape(_traffy_type_label(r.type_raw))}</b> · {pd.Timestamp(r.timestamp):%H:%M}<br>"
        f"<span style='font-size:11px'>{html.escape(_traffy_status_label(r.status))}"
        + (f"<br>{desc}" if desc else "")
        + "</span>"
    )


@st.dialog("Traffy Fondue", width="large")
def _traffy_dialog(ticket_id: str) -> None:
    complaints, _ = load_traffy_complaints()
    hit = complaints[complaints["ticket_id"] == ticket_id]
    if hit.empty:
        st.caption(tr("Report not found.", "ไม่พบเรื่องแจ้ง"))
        return
    r = hit.iloc[0]
    ts = pd.Timestamp(r["timestamp"])
    types = [t.strip() for t in str(r["type_raw"] or "").split(",") if t.strip()] or ["อื่นๆ"]
    type_txt = ", ".join(t if get_lang() == "th" else _TRAFFY_TYPE_EN.get(t, t) for t in types)
    st.markdown(
        f"<div class='bkk-cam-title'>{html.escape(type_txt)}</div>"
        f"<div class='bkk-cam-sub'>{html.escape(str(ticket_id))} &nbsp;·&nbsp; {_fmt_day(ts)} {ts:%H:%M}</div>",
        unsafe_allow_html=True,
    )
    bucket = {"flood": tr("Rain & flooding", "ฝน / น้ำท่วม"), "traffic": tr("Road & traffic", "ถนน / จราจร")}.get(
        str(r["problem_type"]), tr("Other", "อื่นๆ")
    )
    _stat_tiles([
        (tr("Status", "สถานะ"), html.escape(_traffy_status_label(r["status"])) or "—", "", ""),
        (tr("Group", "กลุ่มปัญหา"), html.escape(bucket), "", _TRAFFY_PIN.get(str(r["problem_type"]), "")),
        (tr("Location", "พิกัด"), f"<span style='font-size:1rem'>{r['lat']:.5f}, {r['lon']:.5f}</span>", "", ""),
    ])
    addr = str(r.get("address") or "").strip()
    if addr:
        st.caption(f"📍 {addr}")
    desc = str(r["description"] or "").strip()
    st.markdown(f"**{tr('Details', 'รายละเอียด')}**")
    st.write(desc if desc else tr("No description.", "ไม่มีรายละเอียด"))
    photos = [
        (u, cap) for u, cap in ((r.get("photo_url"), tr("Reported", "ภาพตอนแจ้ง")), (r.get("after_photo"), tr("After", "ภาพหลังแก้ไข")))
        if isinstance(u, str) and u.startswith("http")
    ]
    if photos:
        for col, (u, cap) in zip(st.columns(len(photos)), photos):
            col.image(u, caption=cap, width="stretch")
    note = str(r.get("note") or "").strip()
    if note:
        with st.expander(tr("Agency reply", "คำตอบจากหน่วยงาน")):
            st.write(note)


def _map_layer_legend(show_traffy: bool, n_traffy: int) -> str:
    if not show_traffy:
        return ""
    lbl = tr(f"Traffy reports · {n_traffy}", f"เรื่องแจ้ง Traffy · {n_traffy}")
    chips = "".join(
        f"<span class='bkk-pinkey'><i class='{_TRAFFY_SHAPE[k]}' style='background:{_TRAFFY_PIN[k]}'></i>{html.escape(lbl)}</span>"
        for k, lbl in (("flood", tr("Rain & flooding", "ฝน / น้ำท่วม")), ("traffic", tr("Road & traffic", "ถนน / จราจร")))
    )
    return (
        f"<div class='bkk-rainbar'><span class='bkk-rainbar-lbl'{roll_attrs('lv-tf-n', lbl)}>{html.escape(lbl)}</span>{chips}</div>"
    )


def _layer_switch(label: str, icon: str, key: str) -> bool:
    """On/off switch whose state survives a language change (the widget key is per language)."""
    store: dict[str, Any] = st.session_state.setdefault("_layer_on", {})
    on = st.toggle(f"{icon} {label}", value=bool(store.get(key, False)), key=f"{key}_{get_lang()}")
    store[key] = on
    return on


_TONE_COLOR = {"good": "#8FBC94", "warn": "#E6C77F", "heavy": "#E3A06F", "bad": "#D9786F", "rain": "#8EB8CC", "fault": "#B7A1D6"}


def _kpi(col: Any, tone: str, icon: str, label: str, value: Any, sub: str, roll: str | None = None) -> None:
    """KPI card; with `roll` (a key unique on the page) the value and sub-line slide up / down when they change."""
    c = _TONE_COLOR[tone]
    col.markdown(
        f"<div class='bkk-kpi' style='--tone:{c}'>"
        f"<div class='bkk-kpi-top'><span class='bkk-kpi-ico'>{icon}</span><span>{html.escape(label)}</span></div>"
        f"<div class='bkk-kpi-val'{roll_attrs(roll, value)}>{html.escape(str(value))}</div>"
        f"<div class='bkk-kpi-sub'{roll_attrs(roll and roll + ':sub', sub)}>{html.escape(sub)}</div></div>",
        unsafe_allow_html=True,
    )


def _stat_tiles(items: list[tuple], size: str = "", roll: str | None = None) -> None:
    """Row of equal tiles: (label, value, sub, colour[, hover explanation]). `size="lg"` for the AI / Traffy cards.

    The colour tints the value for normal tiles and the sub-line for large ones. With `roll` (a key prefix unique
    on the page), values and sub-lines slide up / down when they change.
    """
    cells = []
    for i, item in enumerate(items):
        key = roll and f"{roll}-{i}"
        lbl, val, sub, clr = item[:4]
        tip = item[4] if len(item) > 4 else ""
        val_style = f"color:{clr}" if clr and size != "lg" else ""
        sub_style = f"color:{clr};opacity:1" if clr and size == "lg" else ""
        tip_attr = f" data-tip='{html.escape(tip, quote=True)}'" if tip else ""
        mark = " <span class='bkk-i'>ⓘ</span>" if tip else ""
        cells.append(
            f"<div class='bkk-stat'{tip_attr}><div class='bkk-stat-lbl'>{html.escape(lbl)}{mark}</div>"
            f"<div class='bkk-stat-val' style='{val_style}'{roll_attrs(key, val)}>{val}</div>"
            f"<div class='bkk-stat-sub' style='{sub_style}'{roll_attrs(key and key + ':sub', sub) if sub else ''}>{html.escape(sub) or '&nbsp;'}</div></div>"
        )
    st.markdown(f"<div class='bkk-stats {('bkk-stats-' + size) if size else ''}'>{''.join(cells)}</div>", unsafe_allow_html=True)


def _tier(ci: float) -> str:
    return ci_badge(ci).split(" ", 1)[1]


def _tone_for(ci: float) -> str:
    return "bad" if ci >= 75 else ("heavy" if ci >= 65 else ("warn" if ci >= 40 else "good"))




def _render_observed_7day_explorer(
    meta_scoped: pd.DataFrame,
    manifest_df: pd.DataFrame,
    df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
    cam_name_en: dict[int, str],
    cam_name_th: dict[int, str],
    flood_map: dict[int, float],
    ext_df: pd.DataFrame,
) -> None:
    corridor_order_df = t4.get("corridor_camera_order", pd.DataFrame())
    preds_df: pd.DataFrame = t5.get("predictions", pd.DataFrame())

    cor_keys, cor_counts = _build_corridor_keys(meta_scoped, all_first=True)
    avail_dates = sorted(manifest_df["date"].astype(str).unique().tolist())
    default_date_idx = len(avail_dates) - 1 if avail_dates else 0
    test_dates = ("2026-08-30", "2026-08-31")

    # ── Toolbar (sticky: follows the page while scrolling, see `.st-key-t1-toolbar` in app.py) ──
    toolbar = st.container(key="t1-toolbar")
    c_dt, c_tm, c_cor, c_opt = toolbar.columns([1.0, 1.7, 1.25, 0.55], vertical_alignment="bottom")
    sel_date = pick(
        c_dt.selectbox,
        tr("Date", "วันที่"),
        avail_dates,
        index=default_date_idx,
        format_func=_fmt_day,
        key="t1_obs_date",
    )
    man_day = manifest_df[manifest_df["date"].astype(str) == sel_date].copy()
    man_day["time_slot"] = pd.to_datetime(man_day["timestamp"]).dt.floor("10min")
    slots = sorted(man_day["time_slot"].unique().tolist())
    slot_labels = [pd.Timestamp(s).strftime("%H:%M") for s in slots]
    def_slot_idx = slot_labels.index("17:30") if "17:30" in slot_labels else len(slot_labels) // 2
    sel_slot_lbl = c_tm.select_slider(tr("Time", "เวลา"), options=slot_labels, value=slot_labels[def_slot_idx], key="t1_obs_slot")
    sel_slot = pd.Timestamp(slots[slot_labels.index(sel_slot_lbl)])
    cor_opt_labels = {k: _format_corridor_option(k, cor_counts) for k in cor_keys}
    corridor_key = pick(
        c_cor.selectbox,
        tr("Area", "พื้นที่"),
        cor_keys,
        index=0,
        format_func=lambda k: cor_opt_labels.get(k, str(k)),
        key="t1_obs_corridor",
    )
    with c_opt.popover(tr("Map", "แผนที่"), icon=":material/tune:", width="stretch"):
        show_faulty = st.toggle(tr("Show faulty cameras", "แสดงกล้องเสีย"), value=True, key="t1_obs_show_faulty")
        map_style = pick(
            st.selectbox,
            tr("Basemap", "แผนที่ฐาน"),
            ["carto-darkmatter", "open-street-map"],
            index=0,
            format_func=lambda m: tr("Light map", "แผนที่สว่าง") if m == "open-street-map" else tr("Dark map", "แผนที่มืด"),
            key="t1_obs_mapstyle",
        )

    # ── Snapshot at the selected slot ─────────────────────────────────────────
    scope_meta = meta_scoped if corridor_key == "ALL" else meta_scoped[meta_scoped["corridor"] == corridor_key]

    man_win = man_day[(man_day["timestamp"] - sel_slot).abs() <= pd.Timedelta(minutes=6)].copy()
    man_win["_dt"] = (man_win["timestamp"] - sel_slot).abs()
    man_snap = man_win.sort_values("_dt").drop_duplicates("cam_id")

    val_day = df[df["date"].astype(str) == sel_date].copy()
    val_win = val_day[(val_day["timestamp"] - sel_slot).abs() <= pd.Timedelta(minutes=6)].copy()
    val_win["_dt"] = (val_win["timestamp"] - sel_slot).abs()
    val_snap = val_win.sort_values("_dt").drop_duplicates("cam_id")

    snap_df = (
        scope_meta[["cam_id", "location_en", "location_th", "district", "corridor", "lat", "lon"]]
        .merge(
            man_snap[["cam_id", "timestamp", "status", "clean_filename", "clean_rel_path", "brightness_mean", "contrast_std", "glare_ratio"]],
            on="cam_id",
            how="left",
            suffixes=("", "_man"),
        )
        .merge(
            val_snap[
                [
                    "cam_id", "congestion_index", "congestion_index_smooth", "pcu_score", "pcu_norm", "composite_density",
                    "road_occupancy_ratio", "foreground_ratio", "total_vehicle_count", "car_count", "motorcycle_count",
                    "bus_count", "truck_count", "filtered_static_boxes", "low_visibility_flag", "visual_rain_flag", "wet_road_flag",
                    "rain_severity_score",
                ]
            ],
            on="cam_id",
            how="left",
        )
    )
    snap_df["status"] = snap_df["status"].fillna("missing")
    snap_df["is_valid_obs"] = (snap_df["status"] == "valid") & snap_df["congestion_index"].notna()
    snap_df["is_rain"] = snap_df["visual_rain_flag"].fillna(False).astype(bool)
    snap_df["is_wet_only"] = (~snap_df["is_rain"]) & snap_df["wet_road_flag"].fillna(False).astype(bool)
    snap_df["issue_label"] = snap_df["status"].map(status_label)

    valid_rows = snap_df[snap_df["is_valid_obs"]]
    faulty_rows = snap_df[~snap_df["is_valid_obs"]]
    rain_rows = valid_rows[valid_rows["is_rain"]]
    wet_only_rows = valid_rows[valid_rows["is_wet_only"]]
    heavy_rows = valid_rows[valid_rows["congestion_index"] >= 65.0]

    # ── KPI cards ─────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    if not valid_rows.empty:
        mean_ci = round(float(valid_rows["congestion_index"].mean()))
        _kpi(k1, _tone_for(mean_ci), "◉", tr("Traffic Score now", "คะแนนรถติดตอนนี้"), f"{mean_ci} / 100", _tier(float(mean_ci)), roll="lv-k0")
    else:
        _kpi(k1, "warn", "◉", tr("Traffic Score now", "คะแนนรถติดตอนนี้"), "—", tr("No camera data", "ไม่มีข้อมูลกล้อง"), roll="lv-k0")
    n_grid = int((valid_rows["congestion_index"] >= 75).sum())
    _kpi(k2, "heavy", "▲", tr("Heavy traffic", "จุดรถติดหนัก"), tr(f"{len(heavy_rows)} spots", f"{len(heavy_rows)} จุด"),
         tr(f"{n_grid} at gridlock", f"ติดวิกฤต {n_grid} จุด"), roll="lv-k1")
    _kpi(k3, "rain", "☂", tr("Raining", "ฝนตก"), tr(f"{len(rain_rows)} spots", f"{len(rain_rows)} จุด"),
         tr(f"+{len(wet_only_rows)} wet road", f"ถนนเปียกอีก {len(wet_only_rows)}") if len(wet_only_rows) else tr("Seen on camera", "เห็นจากกล้อง"), roll="lv-k2")
    top_issue = faulty_rows["issue_label"].value_counts().index[0] if len(faulty_rows) else tr("All working", "ใช้งานได้ทั้งหมด")
    _kpi(k4, "fault", "✕", tr("Cameras offline", "กล้องใช้งานไม่ได้"), f"{len(faulty_rows)}", str(top_issue), roll="lv-k3")

    map_h = 780
    col_map, col_cam = st.columns([1.6, 1.0], gap="medium")

    # ── Camera picker: filter + dropdown in one block (rendered first so the map can highlight it)
    snap_idx = snap_df.set_index("cam_id")
    with col_cam:
        picker = st.container(key="campick")
        panel = st.container(key="campanel")
    with picker:
        cam_filter_map = {
            "all": tr("All", "ทั้งหมด"),
            "heavy": tr("Heavy", "ติดหนัก"),
            "rain": tr("Rain", "ฝนตก"),
            "faulty": tr("Offline", "กล้องเสีย"),
        }
        cam_filter = pick(
            st.segmented_control,
            tr("Filter", "กรอง"),
            ["all", "heavy", "rain", "faulty"],
            index=0,
            format_func=lambda k: cam_filter_map[k],
            key="t1_cam_filter",
            label_visibility="collapsed",
            width="stretch",
        ) or "all"
        cand_df = {"heavy": heavy_rows, "rain": rain_rows, "faulty": faulty_rows}.get(cam_filter, snap_df)
        if cand_df.empty:
            cand_df = snap_df
        cand_sorted = cand_df.sort_values(["is_valid_obs", "congestion_index"], ascending=[False, False], na_position="last")
        cam_options = cand_sorted["cam_id"].astype(int).tolist()

        cam_opt_labels: dict[int, str] = {}
        th = get_lang() == "th"
        for cid in cam_options:
            r = snap_idx.loc[cid]
            loc = str(r["location_th"] if (th and pd.notna(r.get("location_th"))) else r["location_en"])[:40]
            score = f"{round(float(r['congestion_index']))}" if bool(r["is_valid_obs"]) else "⚠️"
            cam_opt_labels[cid] = f"{score} · {loc}"
        sel_cam = pick(
            st.selectbox,
            tr("Camera", "กล้อง"),
            cam_options,
            index=0,
            format_func=lambda cid: cam_opt_labels.get(cid, f"C{cid}"),
            key="t1_obs_cam",
            label_visibility="collapsed",
        )
    sel_row = snap_idx.loc[sel_cam]

    # ── Map: selected camera in focus, everything else dimmed ────────────────
    with col_map:
        ci_legend()
        # `mapfs-*` containers get a fullscreen button (same look as st.image's) from _MAPFS_JS in app.py.
        # Layer buttons float over the map's top-right corner (`.st-key-t1-layers` in app.py).
        map_box = st.container(key="mapfs-live")
        with map_box, st.container(key="t1-layers", width="content", horizontal=True, vertical_alignment="center"):
            # Two independent on/off switches: each one adds a layer, both can be on together.
            show_rain_layer = _layer_switch(tr("Rain", "ฝน"), ":material/rainy:", "t1_layer_rain")
            show_traffy = _layer_switch(tr("Traffy reports", "เรื่องแจ้ง Traffy"), ":material/location_on:", "t1_layer_traffy")
        rain_ov = None
        if show_rain_layer and not valid_rows.empty:
            rain_pts = tuple(zip(valid_rows["lat"].round(5), valid_rows["lon"].round(5), _cam_rain_score(valid_rows).round(1)))
            rain_ov = _rain_overlay(rain_pts, seed=pd.Timestamp(sel_date).dayofyear)
        traffy_day = pd.DataFrame()
        if show_traffy:
            complaints_all, _ = load_traffy_complaints()
            traffy_day = _traffy_on_day(complaints_all, sel_date)
            # Only what matters for traffic: rain / flooding and road & traffic problems.
            traffy_day = traffy_day[traffy_day["problem_type"].isin(["flood", "traffic"])]
            # ...and only reports inside some camera's 1 km circle (the radius the Traffy card counts within).
            traffy_day = traffy_day[_dist_to_nearest_m(traffy_day, snap_df) <= _TRAFFY_RADIUS_M]
            # Rain / flood pins last so the few of them sit on top of the road-problem pins.
            traffy_day = traffy_day.sort_values("problem_type", key=lambda c: c.eq("flood"))
        if corridor_key == "ALL" or snap_df.empty:
            c_lat, c_lon, zoom_lvl = 13.7563, 100.532, 11.3
        else:
            c_lat = float(0.5 * (snap_df["lat"].min() + snap_df["lat"].max()))
            c_lon = float(0.5 * (snap_df["lon"].min() + snap_df["lon"].max()))
            span = max(float(snap_df["lat"].max() - snap_df["lat"].min()), float(snap_df["lon"].max() - snap_df["lon"].min()), 0.015)
            zoom_lvl = float(max(12.0, min(13.5, 13.1 - 12.0 * span)))

        fig_obs = go.Figure()
        # Cameras stay the focus: over the coloured rain surface they are drawn almost opaque.
        DIM = 0.9 if rain_ov else 0.62

        def _fixed(op: float) -> dict[str, Any]:
            # Pin opacity so Plotly's own click-selection styling never overrides our focus/dim look.
            return dict(selected=dict(marker=dict(opacity=op)), unselected=dict(marker=dict(opacity=op)))

        others_valid = valid_rows[valid_rows["cam_id"] != sel_cam]
        others_faulty = faulty_rows[faulty_rows["cam_id"] != sel_cam]
        if not traffy_day.empty:
            # Under the cameras, small and muted: rain / flood as squares, road & traffic as triangles, each with a
            # dark outline so it reads on both basemaps. Map markers can't be coloured in those shapes, so they are
            # drawn as filled polygons (rain / flood last, on top of the more numerous road pins).
            first_shape = True
            for pt, shape, size_px in (("traffic", "triangle", 12.0), ("flood", "square", 9.0)):
                sub = traffy_day[traffy_day["problem_type"] == pt]
                if sub.empty:
                    continue
                s_lat, s_lon = _pin_shapes(sub["lat"], sub["lon"], shape, size_px, zoom_lvl)
                fig_obs.add_trace(
                    go.Scattermap(
                        lat=s_lat, lon=s_lon, mode="lines", fill="toself", fillcolor=_TRAFFY_PIN[pt],
                        line=dict(width=1.5, color="#111113"), opacity=0.85, hoverinfo="skip",
                        # The legend entry (one for the whole layer) sits on the first shape trace.
                        name=tr(f"Traffy ({len(traffy_day)})", f"Traffy ({len(traffy_day)})"),
                        showlegend=first_shape, legendgroup="traffy",
                    )
                )
                first_shape = False
            # Invisible points on the pin centres carry the hover text and the click (customdata = ticket id, a str).
            fig_obs.add_trace(
                go.Scattermap(
                    lat=traffy_day["lat"], lon=traffy_day["lon"], mode="markers",
                    marker=dict(size=12, color=[_TRAFFY_PIN.get(str(t), _TRAFFY_PIN["other"]) for t in traffy_day["problem_type"]], opacity=0.01),
                    customdata=traffy_day["ticket_id"].astype(str).tolist(),
                    text=[_traffy_hover(r) for r in traffy_day.itertuples()], hoverinfo="text",
                    hoverlabel=dict(bgcolor="rgba(44,44,46,0.95)", bordercolor="rgba(255,255,255,0.15)", font=dict(color="#F5F5F7", size=12)),
                    showlegend=False, legendgroup="traffy", **_fixed(0.01),
                )
            )
        if show_traffy:
            # The 1 km circle the Traffy card counts within, so pins inside / outside it read at a glance.
            ring_lat, ring_lon = _ring(float(sel_row["lat"]), float(sel_row["lon"]), _TRAFFY_RADIUS_M)
            fig_obs.add_trace(
                go.Scattermap(
                    lat=ring_lat, lon=ring_lon, mode="lines", line=dict(width=1.5, color="rgba(245,245,247,0.55)"),
                    hoverinfo="skip", showlegend=False, legendgroup="traffy",
                )
            )
        if not others_valid.empty:
            fig_obs.add_trace(
                go.Scattermap(
                    lat=others_valid["lat"], lon=others_valid["lon"], mode="markers",
                    marker=dict(size=[_ci_marker_size(float(v)) + 6 for v in others_valid["congestion_index"]], color="#111113", opacity=0.75),
                    hoverinfo="skip", showlegend=False, legendgroup="cams", **_fixed(0.75),
                )
            )
            v_texts = []
            for r in others_valid.itertuples():
                name = r.location_th if th and pd.notna(r.location_th) else r.location_en
                v_texts.append(
                    f"<b>{name}</b><br>{tr('Traffic Score', 'คะแนนรถติด')} <b>{round(float(r.congestion_index))}</b> · "
                    f"{ci_badge(float(r.congestion_index))}"
                )
            fig_obs.add_trace(
                go.Scattermap(
                    lat=others_valid["lat"], lon=others_valid["lon"], mode="markers",
                    marker=dict(
                        size=[_ci_marker_size(float(v)) + 3 for v in others_valid["congestion_index"]],
                        color=[ci_to_traffic_color(float(v)) for v in others_valid["congestion_index"]],
                        opacity=DIM,
                    ),
                    customdata=others_valid["cam_id"].astype(int).tolist(),
                    text=v_texts, hoverinfo="text",
                    name=tr(f"Cameras ({len(valid_rows)})", f"กล้อง ({len(valid_rows)})"),
                    legendgroup="cams", **_fixed(DIM),
                )
            )
        if show_faulty and not others_faulty.empty:
            fig_obs.add_trace(
                go.Scattermap(
                    lat=others_faulty["lat"], lon=others_faulty["lon"], mode="markers",
                    marker=dict(size=14, color="#B7A1D6", opacity=0.85),
                    customdata=others_faulty["cam_id"].astype(int).tolist(),
                    text=[f"<b>{r.location_en}</b><br>{r.issue_label}" for r in others_faulty.itertuples()],
                    hoverinfo="text",
                    name=tr(f"Offline ({len(faulty_rows)})", f"กล้องเสีย ({len(faulty_rows)})"),
                    legendgroup="faulty", **_fixed(0.85),
                )
            )
        # Focused camera: white halo + full-colour, enlarged marker on top
        sel_valid = bool(sel_row["is_valid_obs"])
        sel_color = ci_to_traffic_color(float(sel_row["congestion_index"])) if sel_valid else "#B7A1D6"
        group = "cams" if sel_valid else "faulty"
        for size, color in ((40, "rgba(255,255,255,0.22)"), (29, "#FFFFFF"), (22, sel_color)):
            fig_obs.add_trace(
                go.Scattermap(
                    lat=[float(sel_row["lat"])], lon=[float(sel_row["lon"])], mode="markers",
                    marker=dict(size=size, color=color, opacity=1.0),
                    customdata=[int(sel_cam)], hoverinfo="skip", showlegend=False, legendgroup=group, **_fixed(1.0),
                )
            )

        map_layers = []
        if rain_ov:
            # Raster under every trace, like a radar sweep behind the camera markers.
            map_layers.append(dict(sourcetype="image", source=rain_ov[0], coordinates=rain_ov[1], below="traces", opacity=1.0))
        fig_obs.update_layout(
            map=dict(style=map_style, center=dict(lat=c_lat, lon=c_lon), zoom=zoom_lvl, layers=map_layers),
            height=map_h - 46 - (34 if (show_rain_layer or show_traffy) else 0),
            margin=dict(l=0, r=0, t=0, b=0),
            clickmode="event+select",
            legend=dict(
                orientation="h", y=0.99, x=0.01, bgcolor="rgba(28,28,30,0.82)", font=dict(color="#ffffff"),
                itemclick="toggleothers", itemdoubleclick="toggle",
            ),
        )
        with map_box:
            st.plotly_chart(
                fig_obs, width="stretch", key="t1_map", on_select=_on_map_click, selection_mode="points",
                config={"displayModeBar": False},
            )
        if show_rain_layer or show_traffy:
            bar = ""
            if show_rain_layer:
                bar = _rain_legend(len(rain_rows), len(wet_only_rows)) if rain_ov else (
                    f"<div class='bkk-rainbar'><span class='bkk-rainbar-lbl'>"
                    f"{html.escape(tr(f'No rain seen by cameras at {sel_slot_lbl}', f'กล้องไม่พบฝนเวลา {sel_slot_lbl} น.'))}</span></div>"
                )
            st.markdown(f"<div class='bkk-maplegends'>{bar}{_map_layer_legend(show_traffy, len(traffy_day))}</div>", unsafe_allow_html=True)
    pending_ticket = st.session_state.pop("t1_traffy_open", None)
    if pending_ticket:
        _traffy_dialog(pending_ticket)

    # ── Camera detail panel ───────────────────────────────────────────────────
    cam_title_name = cam_name_th.get(sel_cam, cam_name_en.get(sel_cam, "")) if th else cam_name_en.get(sel_cam, "")
    with panel:
        ts_txt = str(sel_row.get("timestamp", sel_slot))[11:16] if pd.notna(sel_row.get("timestamp")) else sel_slot_lbl
        cam_sub = f"Cam {sel_cam} \u00a0·\u00a0 {sel_row['district']} \u00a0·\u00a0 {ts_txt}"
        st.markdown(
            f"<div class='bkk-cam-title'{roll_attrs('lv-cam', cam_title_name)}>{html.escape(cam_title_name)}</div>"
            f"<div class='bkk-cam-sub'{roll_attrs('lv-cam:sub', cam_sub)}>{html.escape(cam_sub)}</div>",
            unsafe_allow_html=True,
        )
        if bool(sel_row["is_valid_obs"]):
            ci_now = float(sel_row["congestion_index"])
            wx = tr("Raining", "ฝนตก") if bool(sel_row["is_rain"]) else (tr("Wet road", "ถนนเปียก") if bool(sel_row["is_wet_only"]) else tr("Dry", "แห้ง"))
            wx_icon = "🌧️" if bool(sel_row["is_rain"]) else ("💧" if bool(sel_row["is_wet_only"]) else "☀️")
            veh = int(sel_row["total_vehicle_count"]) if pd.notna(sel_row.get("total_vehicle_count")) else 0
            mix = " ".join(
                f"{ic}{int(sel_row[c])}" for ic, c in (("🚗", "car_count"), ("🏍️", "motorcycle_count"), ("🚌", "bus_count"), ("🚛", "truck_count"))
                if pd.notna(sel_row.get(c)) and int(sel_row[c]) > 0
            )
            _stat_tiles([
                (tr("Traffic Score", "คะแนนรถติด"), f"{ci_now:.0f}", _tier(ci_now), ci_to_traffic_color(ci_now)),
                (tr("Vehicles", "จำนวนรถ"), f"{veh}", mix, ""),
                (tr("Weather", "สภาพอากาศ"), wx_icon, wx, ""),
            ], roll="lv-cam-t")

            with st.container(key="imgwrap"):
                with st.container(key="imgtoggle", width="content"):
                    img_mode = pick(
                        st.segmented_control,
                        tr("View", "ภาพ"),
                        ["raw", "annotated_best"],
                        format_func=lambda m: tr("Detected", "ตรวจจับรถ") if m == "annotated_best" else tr("Original", "ภาพจริง"),
                        key="t1_obs_img_mode",
                        label_visibility="collapsed",
                    )
                p0, _ = resolve_frame_image_path(sel_cam, sel_row.get("clean_filename"), sel_row.get("clean_rel_path"), mode=img_mode)
                if p0 is not None:
                    st.image(load_display_frame_image(p0), width="stretch")
            with st.expander(tr("Frame details", "รายละเอียดภาพ")):
                render_frame_telemetry_header(sel_row, ts_label=str(sel_row.get("timestamp", sel_slot))[11:16], roll="lv-fr")
        else:
            img_mode = "raw"
            _stat_tiles([(tr("Status", "สถานะ"), "⚠️", str(sel_row["issue_label"]), "")], roll="lv-cam-t")
            st.warning(tr(f"Camera offline: {sel_row['issue_label']}", f"กล้องใช้งานไม่ได้: {sel_row['issue_label']}"))
            bg_p = resolve_median_bg_path(sel_cam, is_night=bool(sel_slot.hour >= 18))
            if bg_p is not None:
                st.image(str(bg_p), caption=tr("Empty-road reference", "ภาพถนนว่างอ้างอิง"), width="stretch")

    # ── Below the map: AI forecast and Traffy Fondue as their own cards ───────
    col_ai, col_tf = st.columns(2, gap="medium")
    with col_ai:
        with st.container(border=True, key="sec-ai"):
            _section_title(tr("AI Forecast", "AI พยากรณ์"), tr(f"next 30 min · Cam {sel_cam}", f"30 นาทีข้างหน้า · Cam {sel_cam}"), roll="lv-ai-sec")
            t30_ts = sel_slot + pd.Timedelta(minutes=30)
            st.caption(
                tr(
                    f"Average Traffic Score from {sel_slot + pd.Timedelta(minutes=10):%H:%M} to {t30_ts:%H:%M}",
                    f"คะแนนรถติดเฉลี่ยช่วง {sel_slot + pd.Timedelta(minutes=10):%H:%M}–{t30_ts:%H:%M} น.",
                )
            )
            tip_now = tr(
                "Smoothed Traffic Score: the average of the last 30 minutes. The AI predicts this smoothed value, "
                "so it is the fair starting point — a single frame (shown in the camera card) can jump up and down.",
                "คะแนนรถติดแบบเฉลี่ย 30 นาทีล่าสุด (ทำให้เรียบ) AI ทายค่าเฉลี่ยแบบนี้ จึงใช้เป็นจุดตั้งต้น "
                "ส่วนคะแนนในการ์ดกล้องคือภาพเดี่ยวล่าสุด ซึ่งขึ้นลงได้เร็วกว่า",
            )
            tip_ai = tr(
                "The AI's prediction of the average Traffic Score over the next 30 minutes (+10, +20 and +30 min).",
                "ค่าที่ AI ทายสำหรับคะแนนรถติดเฉลี่ย 30 นาทีข้างหน้า (+10, +20, +30 นาที)",
            )
            tip_act = tr(
                "What really happened: the average Traffic Score of the camera frames at +10, +20 and +30 min.",
                "ค่าที่เกิดขึ้นจริง: คะแนนรถติดเฉลี่ยจากภาพกล้องที่ +10, +20 และ +30 นาที",
            )
            lbl_now = tr("Now · 30-min avg", "ตอนนี้ · เฉลี่ย")
            frame_ci = float(sel_row["congestion_index"]) if bool(sel_row["is_valid_obs"]) else None
            frame_sub = tr(f"latest frame {frame_ci:.0f}", f"ภาพล่าสุด {frame_ci:.0f}") if frame_ci is not None else ""
            shown = False
            p30_img, p30_meta, p30_ts, bd_txt = None, None, "", ""
            if sel_date in test_dates and not preds_df.empty:
                hit_p = preds_df[(preds_df["cam_id"] == sel_cam) & ((preds_df["timestamp"] - sel_slot).abs() <= pd.Timedelta(minutes=6))]
                if not hit_p.empty and bool(sel_row["is_valid_obs"]):
                    pr = hit_p.iloc[0]
                    ai_i, act_i = round(float(pr["y_pred_ensemble"])), round(float(pr["y_true"]))
                    t0_ref = pd.Timestamp(pr["timestamp"])
                    t30_ref = pd.Timestamp(pr["target_timestamp"]) if "target_timestamp" in pr.index and pd.notna(pr["target_timestamp"]) else t30_ts
                    if "congestion_state_t0" in pr.index and pd.notna(pr["congestion_state_t0"]):
                        now_sm = float(pr["congestion_state_t0"])
                    elif pd.notna(sel_row.get("congestion_index_smooth")):
                        now_sm = float(sel_row["congestion_index_smooth"])
                    else:
                        now_sm = float(sel_row["congestion_index"])
                    now_i = round(now_sm)
                    diff_v, trend = ai_i - act_i, ai_i - now_i
                    trend_clr = "#D9786F" if trend > 0 else ("#8FBC94" if trend < 0 else "")
                    if abs(diff_v) <= 6:
                        verdict, v_clr = tr(f"Accurate · off by {abs(diff_v)}", f"แม่นยำ · ต่าง {abs(diff_v)}"), "#8FBC94"
                    elif abs(diff_v) <= 12:
                        verdict, v_clr = tr(f"Close · off by {abs(diff_v)}", f"ใกล้เคียง · ต่าง {abs(diff_v)}"), "#E6C77F"
                    else:
                        verdict, v_clr = tr(f"Off by {abs(diff_v)}", f"คลาดเคลื่อน {abs(diff_v)}"), "#D9786F"
                    _stat_tiles([
                        (lbl_now, f"{now_i}", frame_sub, "", tip_now),
                        (tr("AI predicts", "AI ทาย"), f"{ai_i}", tr(f"{trend:+d} vs now", f"{trend:+d} จากตอนนี้"), trend_clr, tip_ai),
                        (tr("Actual", "เกิดจริง"), f"{act_i}", verdict, v_clr, tip_act),
                    ], size="lg", roll="lv-ai")
                    shown = True
                    man_cam = manifest_df[(manifest_df["cam_id"] == sel_cam) & (manifest_df["date"].astype(str) == sel_date)].sort_values("timestamp")
                    fut_man = man_cam[(man_cam["timestamp"] - t30_ref).abs() <= pd.Timedelta(minutes=6)]
                    if not fut_man.empty:
                        p30_img, _ = resolve_frame_image_path(sel_cam, fut_man.iloc[0].get("clean_filename"), fut_man.iloc[0].get("clean_rel_path"), mode=img_mode)
                        fut_val = val_day[(val_day["cam_id"] == sel_cam) & ((val_day["timestamp"] - t30_ref).abs() <= pd.Timedelta(minutes=6))]
                        p30_meta = fut_man.iloc[0].to_dict()
                        if not fut_val.empty:
                            p30_meta.update({k: v for k, v in fut_val.iloc[0].to_dict().items() if pd.notna(v)})
                        p30_ts = str(fut_man.iloc[0]["timestamp"])[11:16]
                    bd_txt = format_forward_30m_breakdown(sel_cam, t0_ref, df)
            if not shown:
                why = tr("test days only", "เฉพาะวันทดสอบ") if sel_date not in test_dates else tr("no forecast", "ไม่มีผล")
                _stat_tiles([
                    (lbl_now, "—", frame_sub, "", tip_now),
                    (tr("AI predicts", "AI ทาย"), "—", why, "", tip_ai),
                    (tr("Actual", "เกิดจริง"), "—", why, "", tip_act),
                ], size="lg", roll="lv-ai")
            with st.expander(tr(f"Camera 30 min later · {p30_ts}", f"ภาพกล้อง 30 นาทีถัดมา · {p30_ts}") if p30_ts else tr("Camera 30 min later", "ภาพกล้อง 30 นาทีถัดมา")):
                if p30_img is not None:
                    st.image(load_display_frame_image(p30_img), width="stretch")
                    if p30_meta and "congestion_index" in p30_meta:
                        render_frame_telemetry_header(p30_meta, ts_label=p30_ts, roll="lv-fr30")
                    if bd_txt:
                        st.caption(bd_txt)
                else:
                    st.caption(tr("Available on test days (Aug 30–31).", "ดูได้เฉพาะวันทดสอบ (30–31 ส.ค.)"))

    with col_tf:
        with st.container(border=True, key="sec-traffy"):
            _render_traffy_section(int(sel_cam), float(sel_row["lat"]), float(sel_row["lon"]), sel_date)

    # ── Lists ─────────────────────────────────────────────────────────────────
    exp_tbl_lbl = tr(
        f"All cameras at {sel_slot_lbl} · by road, raining, offline",
        f"กล้องทั้งหมดเวลา {sel_slot_lbl} · รายถนน, ฝนตก, กล้องเสีย",
    )
    loc_col = "location_th" if th else "location_en"
    score_col = st.column_config.ProgressColumn(tr("Traffic Score", "คะแนนรถติด"), min_value=0, max_value=100, format="%d")
    with st.expander(exp_tbl_lbl), st.container(key="allcams"):
        if not valid_rows.empty:
            obs_ci_map = valid_rows.set_index("cam_id")["congestion_index"].to_dict()
            cor_board = compute_corridor_summary(scope_meta, obs_ci_map, obs_ci_map, flood_map, corridor_order_df=corridor_order_df)
            if not cor_board.empty:
                _section_title(tr("By road", "รายถนน"), tr(f"{len(cor_board)} roads", f"{len(cor_board)} สาย"))
                board = pd.DataFrame(
                    {
                        tr("Road / area", "ถนน / ย่าน"): cor_board["corridor"].map(road_name),
                        tr("Traffic Score", "คะแนนรถติด"): cor_board["mean_ci"].round().astype(int),
                        tr("Level", "ระดับ"): cor_board["mean_ci"].map(lambda v: ci_badge(float(v))),
                        tr("Gridlock spots", "จุดติดวิกฤต"): cor_board["gridlock_cams"],
                        tr("Worst spot", "จุดที่ติดสุด"): cor_board["top_jam_name"],
                    }
                ).sort_values(tr("Traffic Score", "คะแนนรถติด"), ascending=False)
                st.dataframe(board, width="stretch", hide_index=True, column_config={tr("Traffic Score", "คะแนนรถติด"): score_col})
        c_rain, c_off = st.columns(2, gap="medium")
        with c_rain:
            _section_title(tr("Raining", "ฝนตก"), tr(f"{len(rain_rows)} cameras", f"{len(rain_rows)} กล้อง"))
            if rain_rows.empty:
                st.caption(tr("No rain at this time.", "ไม่มีฝนตกในเวลานี้"))
            else:
                r_disp = pd.DataFrame(
                    {
                        tr("Location", "จุดติดตั้ง"): rain_rows[loc_col].astype(str).str.slice(0, 42),
                        tr("Traffic Score", "คะแนนรถติด"): rain_rows["congestion_index"].round().astype(int),
                        tr("Vehicles", "รถ"): rain_rows["total_vehicle_count"].fillna(0).astype(int),
                    }
                ).sort_values(tr("Traffic Score", "คะแนนรถติด"), ascending=False)
                st.dataframe(r_disp, width="stretch", hide_index=True, height=320, column_config={tr("Traffic Score", "คะแนนรถติด"): score_col})
        with c_off:
            _section_title(tr("Offline", "กล้องเสีย"), tr(f"{len(faulty_rows)} cameras", f"{len(faulty_rows)} กล้อง"))
            if faulty_rows.empty:
                st.caption(tr("All cameras working.", "กล้องใช้งานได้ทั้งหมด"))
            else:
                st.dataframe(
                    pd.DataFrame(
                        {
                            tr("Location", "จุดติดตั้ง"): faulty_rows[loc_col].astype(str).str.slice(0, 42),
                            tr("District", "เขต"): faulty_rows["district"],
                            tr("Problem", "อาการ"): faulty_rows["issue_label"],
                        }
                    ),
                    width="stretch", hide_index=True, height=min(320, 38 + 35 * len(faulty_rows)),
                )


def _render_trip_advisor(
    meta_scoped: pd.DataFrame,
    corridor_order_df: pd.DataFrame,
    cam_name_en: dict[int, str],
    flood_map: dict[int, float],
    future_bundle: tuple[Any, Any, dict[str, Any]],
    t5: dict[str, Any],
) -> None:
    del t5
    fut_booster, fut_p80, fut_schema = future_bundle
    if fut_booster is None or not fut_schema:
        st.error(tr("Planner model not found (`models/lgbm_future_planner.txt`).", "ไม่พบโมเดล (`models/lgbm_future_planner.txt`)"))
        return

    # Roads = only cameras on the road itself (stage 04's `is_corridor_included`), same set as the Rush hours tab.
    # This drops side-street cameras from a road's list and drops areas with no on-road cameras at all
    # (Old Town–Dusit, Thonburi, East Bangkok). Every camera still appears under "All Bangkok".
    if {"cam_id", "is_corridor_included"}.issubset(corridor_order_df.columns):
        on_road_ids = set(
            corridor_order_df.loc[corridor_order_df["is_corridor_included"].astype(bool), "cam_id"].astype(int)
        )
        meta_road = meta_scoped[meta_scoped["cam_id"].astype(int).isin(on_road_ids)]
    else:
        meta_road = meta_scoped
    cor_keys, cor_counts = _build_corridor_keys(meta_road, all_first=True)
    cor_counts["ALL"] = int(len(meta_scoped))
    def_cor_idx = 0  # All Bangkok first and by default: the map opens on the whole network

    day_labels = {
        "weekday": tr("Weekday", "วันทำงาน"),
        "saturday": tr("Saturday", "วันเสาร์"),
        "sunday_holiday": tr("Sunday / holiday", "อาทิตย์ / วันหยุด"),
    }
    rain_labels = {
        "light": tr("Light · 5 mm/h", "ปรอย · 5 mm/h"),
        "heavy": tr("Heavy · 15 mm/h", "หนัก · 15 mm/h"),
        "storm": tr("Storm · 30 mm/h", "พายุ · 30 mm/h"),
    }

    adv_cor_labels = {k: _format_corridor_option(k, cor_counts) for k in cor_keys}
    # Sticky toolbar (`.st-key-t1-adv-toolbar` in app.py). The "AI forecast" line under the filters stays in view
    # while scrolling, so nobody mistakes the planner for live traffic; its ⓘ holds the longer explanation.
    toolbar = st.container(key="t1-adv-toolbar")
    with toolbar:
        c1, c2, c3 = st.columns([1.4, 1.15, 1.15])
        corridor_key = pick(
            c1.selectbox,
            tr("Road", "ถนน"),
            cor_keys,
            index=def_cor_idx,
            format_func=lambda k: adv_cor_labels.get(k, str(k)),
            key="t1_adv_corridor",
        )
        sel_day_key = pick(
            c2.selectbox,
            tr("Day", "วัน"),
            list(ADVISOR_DAY_PRESETS.keys()),
            index=0,
            format_func=lambda k: day_labels[k],
            key="t1_adv_day",
        )
        sel_rain_key = pick(
            c3.selectbox,
            tr("Rain", "ฝน"),
            list(ADVISOR_RAIN_LEVELS.keys()),
            index=1,
            format_func=lambda k: rain_labels[k],
            key="t1_adv_rain",
        )

    cor_cams = meta_scoped["cam_id"].astype(int).tolist() if corridor_key == "ALL" else meta_road.loc[meta_road["corridor"] == corridor_key, "cam_id"].astype(int).tolist()
    rep_date, is_hol = ADVISOR_DAY_PRESETS[sel_day_key]
    sim_rain = ADVISOR_RAIN_LEVELS[sel_rain_key]
    with toolbar:
        _ai_kicker(day_labels[sel_day_key], rep_date, sim_rain, len(cor_cams))

    dry_wx = get_day_hourly_weather(rep_date, pd.DataFrame())
    prof_dry = compute_scope_hourly_profile(
        booster=fut_booster, schema=fut_schema, cam_ids=cor_cams, target_date=rep_date, is_holiday=is_hol,
        hourly_weather=dry_wx, rain_override=0.0, flood_map=flood_map, traffic_surge_pct=0.0, booster_p80=fut_p80,
    )
    prof_rain = compute_scope_hourly_profile(
        booster=fut_booster, schema=fut_schema, cam_ids=cor_cams, target_date=rep_date, is_holiday=is_hol,
        hourly_weather=dry_wx, rain_override=sim_rain, flood_map=flood_map, traffic_surge_pct=0.0, booster_p80=fut_p80,
    )

    if prof_dry.empty or prof_rain.empty:
        st.info(tr("No profile for this corridor.", "ไม่มีข้อมูลเส้นทางนี้"))
        return

    best_row = prof_dry.loc[prof_dry["mean_ci"].idxmin()]
    worst_row = prof_rain.loc[prof_rain["mean_ci"].idxmax()]
    worst_dry_row = prof_dry.loc[prof_dry["mean_ci"].idxmax()]
    peak_hr_str = str(worst_row["time_label"])
    peak_dt = pd.Timestamp(f"{rep_date} {peak_hr_str}:00")

    peak_cams = predict_city_future_date(
        booster=fut_booster, schema=fut_schema, meta_df=meta_scoped, target_dt=peak_dt, is_holiday=is_hol,
        rain_mm=sim_rain, rain_roll3h=sim_rain * 2.0, temp_c=29.0, humidity_pct=82.0, wind_speed_kmh=8.0,
        flood_map=flood_map, traffic_surge_pct=0.0, booster_p80=fut_p80,
    ).loc[cor_cams].copy()
    peak_cams["flood_6m"] = [int(flood_map.get(c, 0)) for c in peak_cams.index]
    top_rain_cam = int(peak_cams["weather_delta"].idxmax())
    top_rain_delta = float(peak_cams.loc[top_rain_cam, "weather_delta"])

    pct_better = (1.0 - float(best_row["mean_ci"]) / max(float(worst_dry_row["mean_ci"]), 1.0)) * 100.0
    d1, d2, d3 = st.columns(3)
    d1.metric(
        tr("Best time to leave", "เวลาออกที่ดีที่สุด"),
        tr(f"{best_row['time_label']}", f"{best_row['time_label']} น."),
        tr(f"Score {round(float(best_row['mean_ci']))} · {pct_better:.0f}% below peak", f"คะแนน {round(float(best_row['mean_ci']))} · ต่ำกว่าพีค {pct_better:.0f}%"),
        delta_color="off",
        delta_arrow="off", border=True
    )
    d2.metric(
        tr("Avoid (in rain)", "ควรเลี่ยง (ฝนตก)"),
        tr(f"{worst_row['time_label']}", f"{worst_row['time_label']} น."),
        tr(f"Score {round(float(worst_row['mean_ci']))} · P80 {round(float(worst_row['mean_p80']))}", f"คะแนน {round(float(worst_row['mean_ci']))} · P80 {round(float(worst_row['mean_p80']))}"),
        delta_color="off",
        delta_arrow="off", border=True
    )
    d3.metric(
        tr("Top rain-risk junction", "แยกเสี่ยงสุดเมื่อฝนตก"),
        f"Cam {top_rain_cam}",
        tr(f"{cam_name_en.get(top_rain_cam, '')[:22]} · {top_rain_delta:+.0f} pts · {int(flood_map.get(top_rain_cam,0))} floods", f"{cam_name_en.get(top_rain_cam, '')[:22]} · {top_rain_delta:+.0f} pts · น้ำท่วม {int(flood_map.get(top_rain_cam,0))}"),
        delta_color="off",
        delta_arrow="off", border=True
    )

    fig_adv = go.Figure()
    fig_adv.add_trace(
        go.Scatter(
            x=prof_dry["time_label"], y=prof_dry["mean_ci"], mode="lines",
            name=tr("Dry", "ไม่มีฝน"), line=dict(color="#8EB8CC", width=3),
            hovertemplate=tr("Time %{x}<br>Dry: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>ถนนแห้ง: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=prof_rain["time_label"], y=prof_rain["mean_ci"], mode="lines",
            name=tr(f"Rain {sim_rain:.0f} mm/h", f"ฝน {sim_rain:.0f} mm/h"), line=dict(color="#E3A06F", width=3),
            hovertemplate=tr("Time %{x}<br>Rain: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>ฝนตก: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=prof_rain["time_label"], y=prof_rain["mean_p80"], mode="lines",
            name=tr("Peak risk (P80)", "ความเสี่ยงพีค (P80)"), line=dict(color="#D9786F", width=1.8, dash="dash"),
            hovertemplate=tr("Time %{x}<br>Peak P80: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>Peak P80: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=[best_row["time_label"]], y=[best_row["mean_ci"]],
            mode="markers+text", text=[tr("Best", "ดีสุด")], textposition="bottom center",
            marker=dict(size=12, color="#8FBC94"), showlegend=False,
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=[worst_row["time_label"]], y=[worst_row["mean_ci"]],
            mode="markers+text", text=[tr("Avoid", "เลี่ยง")], textposition="top center",
            marker=dict(size=12, color="#D9786F"), showlegend=False,
        )
    )
    fig_adv.add_hline(y=75, line_dash="dot", line_color="#D9786F", annotation_text=tr("Gridlock 75", "ติดหนัก 75"))
    fig_adv.update_layout(
        height=340, margin=dict(l=10, r=10, t=20, b=10),
        yaxis_range=[0, 102], yaxis_title=tr("Predicted Traffic Score", "คะแนนรถติดคาดการณ์"), xaxis=dict(tickangle=0, nticks=16),
        legend=dict(orientation="h", y=1.14),
    )
    st.plotly_chart(fig_adv, width="stretch")

    # ── Route map + ranked bottlenecks ─────────────────────────────────────
    best_hr_str = str(best_row["time_label"])
    best_cams = predict_city_future_date(
        booster=fut_booster, schema=fut_schema, meta_df=meta_scoped, target_dt=pd.Timestamp(f"{rep_date} {best_hr_str}:00"),
        is_holiday=is_hol, rain_mm=0.0, rain_roll3h=0.0, temp_c=29.0, humidity_pct=75.0, wind_speed_kmh=8.0,
        flood_map=flood_map, traffic_surge_pct=0.0, booster_p80=fut_p80,
    ).loc[cor_cams].copy()
    # Short labels on the switch; the full time detail goes on the line under the ranking title.
    view_labels = {"peak": tr("Avoid", "ควรเลี่ยง"), "best": tr("Best time", "เวลาดีสุด")}
    when_details = {
        "peak": tr(f"Avoid · {peak_hr_str} in rain", f"ควรเลี่ยง · {peak_hr_str} น. ฝนตก"),
        "best": tr(f"Best time · {best_hr_str}", f"เวลาดีสุด · {best_hr_str} น."),
    }
    map_view = pick(
        st.segmented_control, tr("Show", "แสดง"), ["peak", "best"], index=0,
        format_func=lambda k: view_labels[k], key="t1_adv_mapview", label_visibility="collapsed",
    ) or "peak"
    scores = (peak_cams["pred_ci"] if map_view == "peak" else best_cams["pred_ci"]).astype(float)
    when_lbl = when_details[map_view]
    _render_route_map(corridor_key, cor_cams, meta_scoped, corridor_order_df, scores, peak_cams, cam_name_en, flood_map, when_lbl)


def _ai_kicker(day_lbl: str, rep_date: datetime.date, rain_mm: float, n_cams: int) -> None:
    """'✦ AI forecast · not live traffic ⓘ' line; hovering (or focusing) the ⓘ shows what the numbers are."""
    head = tr("Everything on this page is an AI prediction.", "ข้อมูลทั้งหมดในหน้านี้เป็นค่าที่ AI ทำนาย")
    body = tr(
        f"A model trained on a week of real CCTV traffic predicts the Traffic Score (0–100) hour by hour for a "
        f"typical {day_lbl.lower()} ({rep_date:%d %b}) at {n_cams} cameras, once with dry roads and once with "
        f"{rain_mm:.0f} mm/h of rain. It is a forecast to plan with, not what the cameras see right now; "
        f"for observed traffic open the Live map.",
        f"โมเดลที่เรียนรู้จากภาพกล้อง CCTV จริง 1 สัปดาห์ ทำนายคะแนนรถติด (0–100) รายชั่วโมงของ{day_lbl}ทั่วไป "
        f"({rep_date.day} {_TH_MONTHS[rep_date.month - 1]}) ที่กล้อง {n_cams} ตัว แบบถนนแห้งและแบบฝนตก {rain_mm:.0f} mm/h "
        f"ใช้วางแผนล่วงหน้า ไม่ใช่สิ่งที่กล้องเห็นตอนนี้ ถ้าอยากดูสภาพจริงให้เปิดแท็บแผนที่จราจร",
    )
    tip = html.escape(f"{head}\n{body}", quote=True)
    st.markdown(
        "<div class='bkk-ai-kicker'><span class='bkk-ai-chip'>✦ "
        + html.escape(tr("AI forecast", "AI พยากรณ์"))
        + "</span>"
        + html.escape(tr("Not live traffic: predicted for a typical day you choose", "ไม่ใช่สภาพจราจรสด: เป็นค่าที่ AI คาดการณ์สำหรับวันที่เลือก"))
        + f"<span class='bkk-ai-i' tabindex='0' role='note' aria-label='{tip}' data-tip='{tip}'>ⓘ</span></div>",
        unsafe_allow_html=True,
    )


def _on_road_order(corridor_order_df: pd.DataFrame) -> pd.DataFrame:
    """Cameras on a main road itself (stage 04's `is_corridor_included`), with their road and position
    (`corridor_order`: 1 = city-centre end → N = outer end). Empty if the table lacks those columns."""
    need = {"cam_id", "corridor", "corridor_order", "is_corridor_included", "lat", "lon"}
    if corridor_order_df.empty or not need.issubset(corridor_order_df.columns):
        return pd.DataFrame(columns=sorted(need))
    df = corridor_order_df.drop_duplicates("cam_id")
    return df[df["is_corridor_included"].astype(bool)].sort_values(["corridor", "corridor_order"])


def _road_segments(corridors: list[str], on_road: pd.DataFrame, geometry: dict[str, list[dict]]) -> list[dict]:
    """Line pieces between neighbouring on-road cameras, for the given roads.

    Each piece follows the street (OSRM geometry from data/corridor_road_geometry.json) where one was stored,
    otherwise it is a straight hop. Side-street cameras are never joined, which is what used to make roads zig-zag.
    """
    segs: list[dict] = []
    for cor in corridors:
        cams = on_road[on_road["corridor"] == cor]
        stored = {(int(s["from"]), int(s["to"])): s["coords"] for s in geometry.get(str(cor), [])}
        rows = list(cams.itertuples())
        for a, b in zip(rows, rows[1:]):
            coords = stored.get((int(a.cam_id), int(b.cam_id))) or [[a.lat, a.lon], [b.lat, b.lon]]
            segs.append({"corridor": cor, "from": int(a.cam_id), "to": int(b.cam_id), "coords": coords})
    return segs


def _joined(segs: list[dict]) -> tuple[list[float | None], list[float | None]]:
    """Concatenate pieces into one lat/lon list with None gaps (one Plotly trace for many pieces)."""
    lat: list[float | None] = []
    lon: list[float | None] = []
    for s in segs:
        lat += [c[0] for c in s["coords"]] + [None]
        lon += [c[1] for c in s["coords"]] + [None]
    return lat, lon


def _render_route_map(
    corridor_key: str,
    cor_cams: list[int],
    meta_scoped: pd.DataFrame,
    corridor_order_df: pd.DataFrame,
    scores: pd.Series,
    peak_cams: pd.DataFrame,
    cam_name_en: dict[int, str],
    flood_map: dict[int, float],
    when_lbl: str,
) -> None:
    """Map of the chosen road, or of all main roads, beside a top-5 list.

    One road: its on-road cameras joined along the street, each stretch coloured by the predicted score of the two
    cameras at its ends; the list ranks the road's 5 worst cameras.
    "All Bangkok": every main road in its own earth-tone colour (legend names them), its cameras as dots of the same
    colour, other cameras as grey dots; the list ranks the 5 most jammed roads (average predicted score), and each
    ranked road carries its rank badge on the map.
    """
    th = get_lang() == "th"
    is_all = corridor_key == "ALL"
    on_road = _on_road_order(corridor_order_df)
    pts = meta_scoped[meta_scoped["cam_id"].isin(cor_cams)][["cam_id", "lat", "lon", "location_en", "location_th"]].copy()
    pts["score"] = pts["cam_id"].map(scores).astype(float)
    pts["name"] = [
        (r.location_th if th and pd.notna(r.location_th) else r.location_en) for r in pts.itertuples()
    ]
    roads = sorted(on_road["corridor"].unique().tolist()) if is_all else [corridor_key]
    segs = _road_segments(roads, on_road, load_corridor_geometry())

    col_map, col_list = st.columns([1.6, 1.0], gap="medium")
    with col_map:
        fig = go.Figure()
        if is_all:
            road_rank = _draw_all_roads(fig, roads, segs, on_road, pts)
        else:
            cam_rank = _draw_one_road(fig, segs, pts, flood_map)
        _frame_map(fig, pts)
        with st.container(key="mapfs-trip"):
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="t1_adv_map")
    with col_list:
        def rank_row(i: int, colour: str, name: str, sub: str, score: float) -> str:
            # Each line rolls when the ranking changes (key = its position in the list).
            k = f"tp-r{i}"
            return (
                f"<div class='bkk-rank'><span class='bkk-rank-n' style='background:{colour}'>{i}</span>"
                f"<div class='bkk-rank-body'><div class='bkk-rank-name'{roll_attrs(k + ':name', name)}>{html.escape(name)}</div>"
                f"<div class='bkk-rank-sub'{roll_attrs(k + ':sub', sub)}>{html.escape(sub)}</div></div>"
                f"<span class='bkk-rank-score' style='color:{ci_to_traffic_color(score)}'{roll_attrs(k, f'{score:.0f}')}>{score:.0f}</span></div>"
            )

        if is_all:
            rows = [
                rank_row(i, r.colour, road_name(r.corridor), tr(
                    f"Worst: {r.worst_name} ({r.worst_score:.0f}) · avg of {r.n} cams",
                    f"ติดสุด: {r.worst_name} ({r.worst_score:.0f}) · เฉลี่ย {r.n} กล้อง",
                ), r.avg)
                for i, r in enumerate(road_rank.head(5).itertuples(), start=1)
            ]
            title = tr("Top 5 most jammed roads", "5 ถนนที่ติดที่สุด")
        else:
            rows = []
            for i, rr in enumerate(cam_rank.itertuples(), start=1):
                dry = float(peak_cams.loc[int(rr.cam_id), "pred_dry_ci"]) if int(rr.cam_id) in peak_cams.index else None
                extra = tr(f"dry {dry:.0f}", f"ไม่มีฝน {dry:.0f}") if dry is not None else ""
                n_fl = int(flood_map.get(int(rr.cam_id), 0))
                sub = f"Cam {int(rr.cam_id)} · {extra} · " + tr(f"{n_fl} flood reports", f"แจ้งน้ำท่วม {n_fl}")
                rows.append(rank_row(i, ci_to_traffic_color(rr.score), str(rr.name), sub, float(rr.score)))
            title = tr("Top 5 bottlenecks", "5 จุดที่ติดที่สุด")
        st.markdown(
            "<div class='bkk-ranks'>"
            f"<div class='bkk-sec'>{html.escape(title)}</div>"
            f"<div class='bkk-sec-sub'{roll_attrs('tp-when', when_lbl)}>{html.escape(when_lbl)}</div>"
            + "".join(rows) + "</div>",
            unsafe_allow_html=True,
        )


# Earth-tone / pastel colour per main road (the app's own chart palette), fixed by road. Roads that sit next to
# each other get the most different hues: the three Old Town roads (rose / aqua / lavender), Phahon Yothin (sand)
# beside Rama 5, Ratchadaphisek (sage) beside Phetchaburi (terracotta).
_ROAD_COLOURS: dict[str, str] = {
    "Chakkraphatdiphong Road": "#E3A1B8",  # rose
    "Samsen Road": "#7EC4C1",  # aqua
    "Rama 5 Road": "#B7A1D6",  # lavender
    "Phahon Yothin": "#E0B36A",  # sand
    "Ratchadaphisek": "#8FBC94",  # sage
    "Phetchaburi Road": "#D9786F",  # terracotta
    "Naradhiwas Ratchanakharin Road": "#7FA0C9",  # dusty blue
}
_SPARE_COLOURS = ("#E3A1B8", "#7EC4C1", "#B7A1D6", "#E0B36A", "#8FBC94", "#D9786F", "#7FA0C9")
_CASING = "rgba(14,15,19,0.9)"


def _draw_one_road(fig: go.Figure, segs: list[dict], pts: pd.DataFrame, flood_map: dict[int, float]) -> pd.DataFrame:
    """One road: street line with each stretch in its traffic colour, cameras on top, top 5 numbered.
    Returns the top-5 cameras (for the list)."""
    score_of = pts.set_index("cam_id")["score"].to_dict()
    if segs:
        c_lat, c_lon = _joined(segs)
        fig.add_trace(go.Scattermap(lat=c_lat, lon=c_lon, mode="lines", line=dict(width=10, color=_CASING),
                                    hoverinfo="skip", showlegend=False))
        by_colour: dict[str, list[dict]] = {}
        for s in segs:
            ends = [v for v in (score_of.get(s["from"]), score_of.get(s["to"])) if v is not None and np.isfinite(v)]
            by_colour.setdefault(ci_to_traffic_color(float(np.mean(ends))) if ends else "#6B6F7A", []).append(s)
        for colour, group in by_colour.items():
            g_lat, g_lon = _joined(group)
            fig.add_trace(go.Scattermap(lat=g_lat, lon=g_lon, mode="lines", line=dict(width=6, color=colour),
                                        hoverinfo="skip", showlegend=False))
    top5 = pts.sort_values("score", ascending=False).head(5)
    rank = {int(c): i + 1 for i, c in enumerate(top5["cam_id"])}
    sizes = [_ci_marker_size(v) + (10 if int(c) in rank else 4) for c, v in zip(pts["cam_id"], pts["score"])]
    fig.add_trace(go.Scattermap(
        lat=pts["lat"], lon=pts["lon"], mode="markers",
        marker=dict(size=[s + 5 for s in sizes], color="#111113", opacity=0.8), hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scattermap(
        lat=pts["lat"], lon=pts["lon"], mode="markers+text",
        marker=dict(size=sizes, color=[ci_to_traffic_color(v) for v in pts["score"]], opacity=0.95),
        text=[str(rank.get(int(c), "")) for c in pts["cam_id"]],
        textfont=dict(color="#1C1C1E", size=12),
        customdata=np.stack([
            pts["name"].astype(str),
            pts["score"].round().astype(int),
            [ci_badge(v) for v in pts["score"]],
            [int(flood_map.get(int(c), 0)) for c in pts["cam_id"]],
        ], axis=-1),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>" + tr("Traffic Score", "คะแนนรถติด") + " <b>%{customdata[1]}</b> · %{customdata[2]}<br>"
            + tr("Flood reports (6 mo): ", "แจ้งน้ำท่วม (6 ด.): ") + "%{customdata[3]}<extra></extra>"
        ),
        showlegend=False,
    ))
    return top5


def _draw_all_roads(
    fig: go.Figure, roads: list[str], segs: list[dict], on_road: pd.DataFrame, pts: pd.DataFrame
) -> pd.DataFrame:
    """All main roads, each in its own colour with its cameras as same-coloured dots; other cameras grey.
    Ranks the roads by average predicted score and puts a numbered badge on each of the top 5.
    Returns one row per road (corridor, colour, avg, n, worst_name, worst_score), most jammed first."""
    cam_road = on_road.set_index("cam_id")["corridor"]
    pts = pts.assign(corridor=pts["cam_id"].map(cam_road))
    road_pts, grey_pts = pts[pts["corridor"].notna()], pts[pts["corridor"].isna()]
    colour_of = {cor: _ROAD_COLOURS.get(str(cor), _SPARE_COLOURS[i % len(_SPARE_COLOURS)]) for i, cor in enumerate(roads)}

    # Road ranking: average predicted score of the road's cameras; the worst camera named for context.
    summary = []
    for cor in roads:
        rp = road_pts[road_pts["corridor"] == cor].dropna(subset=["score"])
        if rp.empty:
            continue
        worst = rp.loc[rp["score"].idxmax()]
        summary.append({"corridor": cor, "colour": colour_of[cor], "avg": float(rp["score"].mean()), "n": len(rp),
                        "worst_name": str(worst["name"]), "worst_score": float(worst["score"])})
    road_rank = pd.DataFrame(summary).sort_values("avg", ascending=False).reset_index(drop=True)
    rank_of = {cor: i + 1 for i, cor in enumerate(road_rank["corridor"].head(5))}

    # Off-road cameras first (bottom), as grey dots with a dark ring.
    if not grey_pts.empty:
        fig.add_trace(go.Scattermap(lat=grey_pts["lat"], lon=grey_pts["lon"], mode="markers",
                                    marker=dict(size=12, color=_CASING), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(
            lat=grey_pts["lat"], lon=grey_pts["lon"], mode="markers",
            marker=dict(size=8, color="#8B8F99", opacity=0.9),
            customdata=np.stack([grey_pts["name"].astype(str), grey_pts["score"].round().fillna(0).astype(int)], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>" + tr("Not on a main road", "ไม่ได้อยู่บนถนนสายหลัก")
                + " · " + tr("Traffic Score", "คะแนนรถติด") + " %{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        ))
    if segs:
        c_lat, c_lon = _joined(segs)
        fig.add_trace(go.Scattermap(lat=c_lat, lon=c_lon, mode="lines", line=dict(width=10, color=_CASING),
                                    hoverinfo="skip", showlegend=False))
    n_cams = on_road.groupby("corridor")["cam_id"].count()
    for cor in roads:
        colour, grp = colour_of[cor], str(cor)
        r_lat, r_lon = _joined([s for s in segs if s["corridor"] == cor])
        label = f"{rank_of[cor]}. " if cor in rank_of else ""
        fig.add_trace(go.Scattermap(
            lat=r_lat, lon=r_lon, mode="lines", line=dict(width=6, color=colour),
            name=f"{label}{road_name(cor)} ({int(n_cams.get(cor, 0))})", legendgroup=grp, legendrank=rank_of.get(cor, 99),
            hovertemplate=f"<b>{html.escape(road_name(cor))}</b><extra></extra>",
        ))
        rp = road_pts[road_pts["corridor"] == cor]
        # Camera dots in the road's colour, ringed in dark so they read on top of the line.
        fig.add_trace(go.Scattermap(lat=rp["lat"], lon=rp["lon"], mode="markers", marker=dict(size=15, color=_CASING),
                                    hoverinfo="skip", showlegend=False, legendgroup=grp))
        fig.add_trace(go.Scattermap(
            lat=rp["lat"], lon=rp["lon"], mode="markers", marker=dict(size=10, color=colour),
            customdata=np.stack([rp["name"].astype(str), rp["score"].round().fillna(0).astype(int)], axis=-1),
            hovertemplate=(
                f"<b>%{{customdata[0]}}</b><br>{html.escape(road_name(cor))} · "
                + tr("Traffic Score", "คะแนนรถติด") + " %{customdata[1]}<extra></extra>"
            ),
            showlegend=False, legendgroup=grp,
        ))
    # Rank badge on each top-5 road, at its middle camera.
    for cor, rk in rank_of.items():
        cams = on_road[on_road["corridor"] == cor]
        mid = cams.iloc[len(cams) // 2]
        fig.add_trace(go.Scattermap(lat=[mid["lat"]], lon=[mid["lon"]], mode="markers",
                                    marker=dict(size=31, color=_CASING), hoverinfo="skip", showlegend=False, legendgroup=str(cor)))
        fig.add_trace(go.Scattermap(
            lat=[mid["lat"]], lon=[mid["lon"]], mode="markers+text", text=[str(rk)],
            marker=dict(size=25, color=colour_of[cor]), textfont=dict(color="#1C1C1E", size=13),
            hovertemplate=f"<b>#{rk} {html.escape(road_name(cor))}</b><extra></extra>",
            showlegend=False, legendgroup=str(cor),
        ))
    return road_rank


def _frame_map(fig: go.Figure, pts: pd.DataFrame) -> None:
    """Centre and zoom on every camera shown, dark basemap, road legend top-left."""
    lat_c = float((pts["lat"].max() + pts["lat"].min()) / 2)
    lon_c = float((pts["lon"].max() + pts["lon"].min()) / 2)
    lat_span = max(float(pts["lat"].max() - pts["lat"].min()), 0.004) * 1.4
    lon_span = max(float(pts["lon"].max() - pts["lon"].min()), 0.004) * 1.4
    # MapLibre (512-px tiles): degrees covered by `px` pixels at zoom z = px * 360 / (512 * 2**z)
    fit = min(np.log2(470 * 360 / (512 * lat_span)), np.log2(760 * 360 / (512 * lon_span)))
    fig.update_layout(
        map=dict(style="carto-darkmatter", center=dict(lat=lat_c, lon=lon_c), zoom=float(np.clip(fit, 10.5, 15.0))),
        height=470, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            x=0.01, y=0.99, xanchor="left", yanchor="top", bgcolor="rgba(28,28,30,0.85)",
            bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
            font=dict(color="#F5F5F7", size=12), itemclick="toggle", itemdoubleclick="toggleothers",
        ),
    )


def _prepare(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
) -> dict[str, Any]:

    corridor_order_df = t4.get("corridor_camera_order", pd.DataFrame())
    rain_rank_df = t4.get("rain_resilience_ranking", pd.DataFrame())
    meta_scoped = _attach_refined_corridor(meta_df, corridor_order_df)

    df = (
        analytics_df.merge(
            vc_df[
                [
                    "cam_id",
                    "timestamp",
                    "car_count",
                    "motorcycle_count",
                    "bus_count",
                    "truck_count",
                    "total_vehicle_count",
                    "road_occupancy_ratio",
                    "foreground_ratio",
                    "filtered_static_boxes",
                ]
            ],
            on=["cam_id", "timestamp"],
            how="inner",
        )
        .merge(
            manifest_df[
                [
                    "cam_id",
                    "timestamp",
                    "date",
                    "hour",
                    "clean_filename",
                    "clean_rel_path",
                    "brightness_mean",
                    "contrast_std",
                    "glare_ratio",
                ]
            ],
            on=["cam_id", "timestamp"],
            how="left",
        )
    )
    df["time_slot"] = df["timestamp"].dt.floor("10min")
    pcu_scale_map = compute_cam_pcu_p99_scale(analytics_df)
    df["pcu_norm"] = np.clip(
        df["pcu_score"].astype(float) / df["cam_id"].map(pcu_scale_map).fillna(20.0).clip(lower=1e-6),
        0.0,
        1.0,
    )

    cam_name_en = {int(r.cam_id): str(r.location_en) for r in meta_df.itertuples()}
    cam_name_th = {int(r.cam_id): str(r.location_th) for r in meta_df.itertuples()}

    flood_map: dict[int, float] = {}
    if not rain_rank_df.empty and "traffy_flood_count" in rain_rank_df.columns:
        flood_map = rain_rank_df.set_index("cam_id")["traffy_flood_count"].astype(float).to_dict()
    else:
        traffy_6m_path = Path(__file__).resolve().parents[3] / "data" / "traffy_camera_counts.parquet"
        if traffy_6m_path.is_file():
            t6m = pd.read_parquet(traffy_6m_path, columns=["cam_id", "traffy_flood_count"])
            flood_map = t6m.set_index("cam_id")["traffy_flood_count"].astype(float).to_dict()
        elif not ext_df.empty and "traffy_flood_count" in ext_df.columns:
            flood_map = ext_df.groupby("cam_id")["traffy_flood_count"].max().astype(float).to_dict()

    return {
        "meta_scoped": meta_scoped,
        "corridor_order_df": corridor_order_df,
        "df": df,
        "cam_name_en": cam_name_en,
        "cam_name_th": cam_name_th,
        "flood_map": flood_map,
    }


def _missing_inputs(vc_df: pd.DataFrame, analytics_df: pd.DataFrame) -> bool:
    if vc_df.empty or analytics_df.empty:
        st.warning(tr("Vehicle counts or analytics are missing. Run stages 03–04 first.", "ไม่พบข้อมูลนับรถหรือ analytics · รัน stage 03–04 ก่อน"))
        return True
    return False


def render_live_map(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
) -> None:
    page_header(
        tr("Live map", "แผนที่จราจร"),
        tr(
            "Observed traffic, rain and camera faults across 7 days, with the AI's 30-minute forecast on test days.",
            "รถติด ฝน และกล้องเสียจากข้อมูลจริง 7 วัน พร้อมผลพยากรณ์ AI 30 นาทีในวันทดสอบ",
        ),
    )
    if _missing_inputs(vc_df, analytics_df):
        return
    ctx = _prepare(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4)
    _render_observed_7day_explorer(
        meta_scoped=ctx["meta_scoped"],
        manifest_df=manifest_df,
        df=ctx["df"],
        t4=t4,
        t5=t5,
        cam_name_en=ctx["cam_name_en"],
        cam_name_th=ctx["cam_name_th"],
        flood_map=ctx["flood_map"],
        ext_df=ext_df,
    )


def render_trip_planner(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
    future_bundle: tuple[Any, Any, dict[str, Any]] | None = None,
) -> None:
    page_header(
        tr("Trip planner", "วางแผนเดินทาง"),
        tr(
            "Compare a full day (06:00–21:00) dry vs rainy to choose when to leave and which junctions to watch.",
            "เทียบทั้งวัน (06:00–21:00) ระหว่างฝนไม่ตกกับฝนตก เพื่อเลือกเวลาออกเดินทางและแยกที่ต้องระวัง",
        ),
    )
    if _missing_inputs(vc_df, analytics_df):
        return
    ctx = _prepare(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4)
    _render_trip_advisor(
        meta_scoped=ctx["meta_scoped"],
        corridor_order_df=ctx["corridor_order_df"],
        cam_name_en=ctx["cam_name_en"],
        flood_map=ctx["flood_map"],
        future_bundle=future_bundle or (None, None, {}),
        t5=t5,
    )
