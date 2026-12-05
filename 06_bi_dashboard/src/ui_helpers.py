"""Shared UI helpers for rendering per-frame CCTV telemetry headers above images."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from i18n import tr

FIT_END_DATE = "2026-08-29"

# Earth-tone / pastel chart scales that sit well on the dark background.
DIVERGING_SCALE = [[0.0, "#6F93AE"], [0.5, "#E9E2D4"], [1.0, "#C9665C"]]
SEQUENTIAL_SCALE = [[0.0, "#F0E3C4"], [0.5, "#E3A06F"], [1.0, "#B85C50"]]
PCU_P99_FLOOR = 20.0
_V21_BANNER_HEIGHT = 24


def roll_attrs(key: str | None, value: Any) -> str:
    """`data-roll` attrs: the page script (`_ROLL_JS` in app.py) slides the text up / down when it changes.

    `key` must be stable across reruns and unique on the page. Values holding markup are left alone (the roll
    overlay is plain text and would not match the styled original).
    """
    v = str(value)
    if not key or "<" in v:
        return ""
    return f" data-roll='{html.escape(key, quote=True)}' data-v='{html.escape(v, quote=True)}'"


def load_display_frame_image(path: Path | str) -> Any:
    """Crop the baked-in text banner from annotated frames (V2.0 and V2.1) so they match the raw 11:9 frame."""
    p = Path(path)
    if {"annotated_frames", "annotated_frames_v2_1"} & set(p.parts):
        try:
            with Image.open(p) as im:
                target_h = round(im.width * 9 / 11)
                top = im.height - target_h
                if "annotated_frames_v2_1" in p.parts:
                    top = max(_V21_BANNER_HEIGHT, top)
                return im.crop((0, top, im.width, im.height)).copy() if top > 0 else im.copy()
        except Exception:
            return str(p)
    return str(p)


def compute_cam_pcu_p99_scale(analytics_df: pd.DataFrame) -> dict[int, float]:
    """Match Module 2.1 Train-Days-1-5 capacity-floored P99 normalization scale per camera."""
    if analytics_df is None or analytics_df.empty or "pcu_score" not in analytics_df.columns:
        return {}
    ts = pd.to_datetime(analytics_df["timestamp"])
    fit_mask = (ts.dt.strftime("%Y-%m-%d") <= FIT_END_DATE).to_numpy()
    tmp = pd.DataFrame(
        {
            "cam_id": analytics_df["cam_id"].astype(int).to_numpy(),
            "val": analytics_df["pcu_score"].astype(float).to_numpy(),
        }
    )
    all_q = tmp.groupby("cam_id")["val"].quantile(0.99)
    if bool(np.any(fit_mask)):
        fit_q = tmp.loc[fit_mask].groupby("cam_id")["val"].quantile(0.99)
        scale_map = fit_q.reindex(all_q.index).fillna(all_q).clip(lower=PCU_P99_FLOOR)
    else:
        scale_map = all_q.clip(lower=PCU_P99_FLOOR)
    return {int(k): float(v) for k, v in scale_map.items()}


def _safe_float(row: Mapping[str, Any], key: str) -> float | None:
    val = row.get(key)
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(row: Mapping[str, Any], key: str) -> int | None:
    f = _safe_float(row, key)
    return int(round(f)) if f is not None else None


def _ci_accent_color(ci: float | None) -> str:
    if ci is None:
        return "#94a3b8"
    if ci >= 75.0:
        return "#D9786F"
    if ci >= 65.0:
        return "#E3A06F"
    if ci >= 40.0:
        return "#E6C77F"
    return "#8FBC94"


def ci_badge(ci: float) -> str:
    """Localized congestion tier label with its colour dot."""
    if ci >= 75.0:
        return tr("🔴 Gridlock", "🔴 ติดหนัก")
    if ci >= 65.0:
        return tr("🟠 Heavy", "🟠 หนาแน่น")
    if ci >= 40.0:
        return tr("🟡 Moderate", "🟡 ปานกลาง")
    return tr("🟢 Free flow", "🟢 โล่ง")


def ci_legend() -> None:
    """Congestion-index colour key shown as compact chips."""
    tiers = (
        ("#8FBC94", tr("Free flow", "โล่ง"), "< 40"),
        ("#E6C77F", tr("Moderate", "ปานกลาง"), "40–64"),
        ("#E3A06F", tr("Heavy", "หนาแน่น"), "65–74"),
        ("#D9786F", tr("Gridlock", "ติดหนัก"), "75+"),
    )
    chips = "".join(
        "<span style='display:inline-flex;align-items:center;gap:.4rem;padding:.2rem .7rem;"
        "border:1px solid rgba(128,128,128,.25);border-radius:999px;font-size:.85rem;'>"
        f"<span style='width:.65rem;height:.65rem;border-radius:50%;background:{c};display:inline-block'></span>"
        f"{html.escape(name)} <span style='opacity:.6'>{rng}</span></span>"
        for c, name, rng in tiers
    )
    label = html.escape(tr("Traffic Score", "คะแนนรถติด"))
    st.markdown(
        f"<div style='display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;margin:.1rem 0 1rem'>"
        f"<span style='font-size:.85rem;opacity:.7;margin-right:.25rem'>{label}</span>{chips}</div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "") -> None:
    """Page title, one-line description, then the sub-page switcher for the current tab."""
    st.header(title, anchor=False)
    if subtitle:
        st.markdown(f"<p class='bkk-lede'>{html.escape(subtitle)}</p>", unsafe_allow_html=True)
    subnav = st.session_state.get("_subnav")
    if callable(subnav):
        subnav()


def lookup_frame_metrics(
    cam_id: int,
    target_ts: Any,
    analytics_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    tol_minutes: int = 6,
) -> dict[str, Any]:
    """Assemble combined analytics, YOLO/CV, and optical metrics near `(cam_id, target_ts)`."""
    ts = pd.Timestamp(target_ts)
    tol = pd.Timedelta(minutes=tol_minutes)
    out: dict[str, Any] = {"cam_id": int(cam_id), "timestamp": ts}

    for src in (manifest_df, vc_df, analytics_df):
        if src is None or src.empty:
            continue
        sub = src[(src["cam_id"] == int(cam_id)) & ((src["timestamp"] - ts).abs() <= tol)]
        if sub.empty:
            continue
        idx = (sub["timestamp"] - ts).abs().idxmin()
        rec = sub.loc[idx].to_dict()
        for k, v in rec.items():
            if pd.notna(v):
                out[k] = v
    if "pcu_score" in out and "pcu_norm" not in out:
        scale_map = compute_cam_pcu_p99_scale(analytics_df)
        denom = max(float(scale_map.get(int(cam_id), PCU_P99_FLOOR)), 1e-6)
        out["pcu_norm"] = float(np.clip(float(out["pcu_score"]) / denom, 0.0, 1.0))
    return out


def format_forward_30m_breakdown(
    cam_id: int,
    t0_ts: Any,
    analytics_df: pd.DataFrame,
    tol_minutes: int = 6,
) -> str:
    """Format the 3 future frames `(t+10m, t+20m, t+30m)` that average into `y_true`."""
    if analytics_df is None or analytics_df.empty or t0_ts is None:
        return ""
    t0 = pd.Timestamp(t0_ts)
    sub = analytics_df[
        (analytics_df["cam_id"] == int(cam_id))
        & (analytics_df["timestamp"] > t0)
        & (analytics_df["timestamp"].dt.date == t0.date())
    ]
    if sub.empty:
        return ""

    tol = pd.Timedelta(minutes=tol_minutes)
    picked: list[tuple[str, float]] = []
    for off_m in (10, 20, 30):
        q_ts = t0 + pd.Timedelta(minutes=off_m)
        cand = sub[(sub["timestamp"] - q_ts).abs() <= tol]
        if cand.empty:
            return ""
        idx = (cand["timestamp"] - q_ts).abs().idxmin()
        row = cand.loc[idx]
        ci_v = row.get("congestion_index")
        if pd.isna(ci_v):
            return ""
        picked.append((pd.Timestamp(row["timestamp"]).strftime("%H:%M"), float(ci_v)))

    mean_v = sum(v for _, v in picked) / 3.0
    parts_txt = " · ".join(f"{hm}: `{v:.1f}`" for hm, v in picked)
    return tr(
        f"Actual = mean of {parts_txt} → **`{mean_v:.1f}`**",
        f"ค่าจริง = เฉลี่ย {parts_txt} → **`{mean_v:.1f}`**",
    )


def _tile(label: str, value: str, sub: str, tip: str, color: str = "", roll: str | None = None) -> str:
    style = f"color:{color};" if color else ""
    return (
        f"<div class='bkk-tile' data-tip='{html.escape(tip, quote=True)}'>"
        f"<div class='bkk-tile-lbl'>{html.escape(label)} <span class='bkk-i'>ⓘ</span></div>"
        f"<div class='bkk-tile-val' style='{style}'{roll_attrs(roll, value)}>{value}</div>"
        f"<div class='bkk-tile-sub'{roll_attrs(roll and roll + ':sub', sub)}>{html.escape(sub)}</div></div>"
    )


def render_frame_telemetry_header(
    row: Mapping[str, Any] | pd.Series | None,
    ts_label: str = "",
    badge_text: str = "",
    roll: str | None = None,
) -> None:
    """Four key frame metrics as tiles (hover for an explanation) + a one-line vehicle mix.

    With `roll` (a key prefix unique on the page), the values slide up / down when they change.
    """
    if row is None:
        return
    data: Mapping[str, Any] = row.to_dict() if isinstance(row, pd.Series) else row
    if not data:
        return

    ci = _safe_float(data, "congestion_index")
    pcu_norm = _safe_float(data, "pcu_norm")
    occ = _safe_float(data, "road_occupancy_ratio")
    fg = _safe_float(data, "foreground_ratio")
    tot_veh = _safe_int(data, "total_vehicle_count")

    def tile(i: int, *args: Any) -> str:
        return _tile(*args, roll=roll and f"{roll}-{i}")

    tiles = [
        tile(0,
            tr("Traffic Score", "คะแนนรถติด"),
            f"{ci:.0f}" if ci is not None else "—",
            "0–100",
            tr(
                "Overall congestion for this frame, 0 (empty) to 100 (gridlock). Combines vehicle load, road coverage and road activity.",
                "ระดับรถติดของภาพนี้ 0 (โล่ง) ถึง 100 (ติดหนัก) คำนวณจากปริมาณรถ พื้นที่ที่รถครอบ และการเคลื่อนไหวบนถนน",
            ),
            _ci_accent_color(ci),
        ),
        tile(1,
            tr("Vehicle load", "ปริมาณรถ"),
            f"{pcu_norm * 100:.0f}%" if pcu_norm is not None else "—",
            tr(f"{tot_veh} vehicles", f"{tot_veh} คัน") if tot_veh is not None else "",
            tr(
                "Vehicles weighted by size (bus/truck count more than a motorcycle), compared with this camera's busiest normal level.",
                "จำนวนรถถ่วงตามขนาด (รถเมล์/รถบรรทุกนับมากกว่ามอไซค์) เทียบกับระดับที่หนาแน่นปกติสูงสุดของกล้องนี้",
            ),
        ),
        tile(2,
            tr("Road coverage", "รถเต็มถนน"),
            f"{occ * 100:.0f}%" if occ is not None else "—",
            tr("of road area", "ของพื้นที่ถนน"),
            tr(
                "Share of the road area covered by detected vehicles. Higher means vehicles are packed tightly.",
                "สัดส่วนพื้นที่ถนนที่มีรถจอด/วิ่งอยู่ ยิ่งสูงยิ่งแน่น",
            ),
        ),
        tile(3,
            tr("Road activity", "ความเคลื่อนไหว"),
            f"{fg * 100:.0f}%" if fg is not None else "—",
            tr("vs empty road", "เทียบถนนว่าง"),
            tr(
                "How much of the road differs from the empty-road background image. Catches traffic the detector may miss, e.g. at night or in rain.",
                "ส่วนของถนนที่ต่างจากภาพถนนว่าง ช่วยจับรถที่ตัวตรวจจับอาจพลาด เช่น ตอนกลางคืนหรือฝนตก",
            ),
        ),
    ]

    veh_parts = [
        f"{icon} {v}"
        for icon, v in (
            ("🚗", _safe_int(data, "car_count")),
            ("🏍️", _safe_int(data, "motorcycle_count")),
            ("🚌", _safe_int(data, "bus_count")),
            ("🚛", _safe_int(data, "truck_count")),
        )
        if v is not None
    ]
    head = ""
    if ts_label or badge_text:
        head = (
            "<div class='bkk-frame-head'>"
            f"<span>{html.escape(ts_label)}</span><span>{html.escape(badge_text)}</span></div>"
        )
    veh_txt = " \u00a0 ".join(veh_parts)
    veh_html = f"<div class='bkk-frame-veh'{roll_attrs(roll and roll + '-veh', veh_txt)}>{html.escape(veh_txt)}</div>" if veh_parts else ""
    st.markdown(
        f"<div class='bkk-frame'>{head}<div class='bkk-tiles'>{''.join(tiles)}</div>{veh_html}</div>",
        unsafe_allow_html=True,
    )
