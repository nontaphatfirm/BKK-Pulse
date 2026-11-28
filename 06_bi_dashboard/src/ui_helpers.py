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
PCU_P99_FLOOR = 20.0
_V21_BANNER_HEIGHT = 24


def load_display_frame_image(path: Path | str) -> Any:
    """Crop the baked-in 24px V2.1 metrics bar from `annotated_frames_v2_1` frames."""
    p = Path(path)
    if "annotated_frames_v2_1" in p.parts:
        try:
            with Image.open(p) as im:
                if im.height > _V21_BANNER_HEIGHT:
                    return im.crop((0, _V21_BANNER_HEIGHT, im.width, im.height)).copy()
                return im.copy()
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
        return "#ef4444"
    if ci >= 65.0:
        return "#f97316"
    if ci >= 40.0:
        return "#eab308"
    return "#10b981"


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
        ("#10b981", tr("Free flow", "โล่ง"), "< 40"),
        ("#eab308", tr("Moderate", "ปานกลาง"), "40–64"),
        ("#f97316", tr("Heavy", "หนาแน่น"), "65–74"),
        ("#ef4444", tr("Gridlock", "ติดหนัก"), "75+"),
    )
    chips = "".join(
        "<span style='display:inline-flex;align-items:center;gap:.4rem;padding:.2rem .7rem;"
        "border:1px solid rgba(128,128,128,.25);border-radius:999px;font-size:.85rem;'>"
        f"<span style='width:.65rem;height:.65rem;border-radius:50%;background:{c};display:inline-block'></span>"
        f"{html.escape(name)} <span style='opacity:.6'>{rng}</span></span>"
        for c, name, rng in tiers
    )
    label = html.escape(tr("Congestion index (0–100)", "ดัชนีรถติด (0–100)"))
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


def render_frame_telemetry_header(
    row: Mapping[str, Any] | pd.Series | None,
    ts_label: str = "",
    badge_text: str = "",
) -> None:
    """Render a compact CI / pcu_norm / OCC / FG & optical telemetry card directly above a CCTV image."""
    if row is None:
        return
    data: Mapping[str, Any] = row.to_dict() if isinstance(row, pd.Series) else row
    if not data:
        return

    ci = _safe_float(data, "congestion_index")
    ci_sm = _safe_float(data, "congestion_index_smooth")
    pcu = _safe_float(data, "pcu_score")
    pcu_norm = _safe_float(data, "pcu_norm")
    occ = _safe_float(data, "road_occupancy_ratio")
    fg = _safe_float(data, "foreground_ratio")
    comp = _safe_float(data, "composite_density")

    tot_veh = _safe_int(data, "total_vehicle_count")
    cars = _safe_int(data, "car_count")
    motos = _safe_int(data, "motorcycle_count")
    buses = _safe_int(data, "bus_count")
    trucks = _safe_int(data, "truck_count")
    static_filtered = _safe_int(data, "filtered_static_boxes")

    bright = _safe_float(data, "brightness_mean")
    contrast = _safe_float(data, "contrast_std")
    glare = _safe_float(data, "glare_ratio")

    is_rain = bool(data.get("visual_rain_flag")) if pd.notna(data.get("visual_rain_flag")) else False
    is_wet = bool(data.get("wet_road_flag")) if pd.notna(data.get("wet_road_flag")) else False
    is_lv = bool(data.get("low_visibility_flag")) if pd.notna(data.get("low_visibility_flag")) else False

    ci_clr = _ci_accent_color(ci)
    ci_str = f"{ci:.1f}" if ci is not None else "—"
    ci_sm_str = tr(f"smoothed {ci_sm:.1f}", f"ค่าเรียบ {ci_sm:.1f}") if ci_sm is not None else "—"
    pcu_norm_str = f"{pcu_norm:.2f}" if pcu_norm is not None else "—"
    veh_unit = tr("veh", "คัน")
    pcu_sub_parts: list[str] = []
    if pcu is not None:
        pcu_sub_parts.append(f"PCU {pcu:.1f}")
    if tot_veh is not None:
        pcu_sub_parts.append(f"{tot_veh} {veh_unit}")
    pcu_sub_str = " · ".join(pcu_sub_parts) if pcu_sub_parts else "—"
    occ_str = f"{occ * 100:.1f}%" if occ is not None else "—"
    fg_str = f"{fg * 100:.1f}%" if fg is not None else "—"

    top_bits: list[str] = []
    if ts_label:
        top_bits.append(f"<span>{html.escape(ts_label)}</span>")
    if badge_text:
        top_bits.append(f"<span style='font-weight:600;'>{html.escape(badge_text)}</span>")
    top_bar = (
        "<div style='display:flex;justify-content:space-between;align-items:center;"
        "font-size:0.75rem;opacity:0.86;margin-bottom:6px;'>"
        + "".join(top_bits)
        + "</div>"
        if top_bits
        else ""
    )

    veh_parts: list[str] = []
    if cars is not None:
        veh_parts.append(f"🚗 {cars}")
    if motos is not None:
        veh_parts.append(f"🏍️ {motos}")
    if buses is not None:
        veh_parts.append(f"🚌 {buses}")
    if trucks is not None:
        veh_parts.append(f"🚛 {trucks}")
    if static_filtered is not None and static_filtered > 0:
        veh_parts.append(tr(f"🅿️ {static_filtered} parked removed", f"🅿️ ตัดรถจอด {static_filtered}"))

    wx_desc = (
        tr("🌧️ Rain", "🌧️ ฝนตก")
        if is_rain
        else (tr("💧 Wet Road", "💧 ถนนเปียก") if is_wet else tr("☀️ Dry", "☀️ ถนนแห้ง"))
    )
    vis_mode = tr("Low visibility · FG rescue", "ทัศนวิสัยต่ำ · กู้ FG") if is_lv else tr("Normal visibility", "ทัศนวิสัยปกติ")

    meta_parts: list[str] = [wx_desc, vis_mode]
    if comp is not None:
        meta_parts.insert(0, f"<b>Comp</b> {comp:.2f}")
    opt_bits: list[str] = []
    if bright is not None:
        opt_bits.append(tr(f"Brightness {bright:.0f}", f"สว่าง {bright:.0f}"))
    if contrast is not None:
        opt_bits.append(tr(f"Contrast {contrast:.0f}", f"คมชัด {contrast:.0f}"))
    if glare is not None:
        opt_bits.append(tr(f"Glare {glare * 100:.1f}%", f"แสงจ้า {glare * 100:.1f}%"))
    if opt_bits:
        meta_parts.append(" · ".join(opt_bits))

    veh_html = (
        f"<div style='font-size:0.75rem;margin-top:6px;line-height:1.45;'>{' · '.join(veh_parts)}</div>"
        if veh_parts
        else ""
    )
    meta_html = (
        f"<div style='font-size:0.72rem;opacity:0.85;margin-top:3px;line-height:1.45;'>{' · '.join(meta_parts)}</div>"
    )

    ci_lbl = "CI"
    occ_lbl = tr("Box area", "พื้นที่กรอบรถ")
    fg_lbl = tr("Road foreground", "วัตถุบนถนน")

    card_html = (
        "<div style='border:1px solid rgba(148,163,184,0.32);border-radius:16px;"
        "padding:8px 10px;margin-bottom:6px;background:rgba(148,163,184,0.08);'>"
        f"{top_bar}"
        "<div style='display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;'>"
        "<div style='background:rgba(148,163,184,0.10);border-radius:11px;padding:5px 7px;'>"
        f"<div style='font-size:0.68rem;opacity:0.75;'>{ci_lbl}</div>"
        f"<div style='font-size:1.02rem;font-weight:700;color:{ci_clr};line-height:1.2;'>{ci_str}</div>"
        f"<div style='font-size:0.66rem;opacity:0.75;'>{ci_sm_str}</div>"
        "</div>"
        "<div style='background:rgba(148,163,184,0.10);border-radius:11px;padding:5px 7px;'>"
        "<div style='font-size:0.68rem;opacity:0.75;'>pcu_norm</div>"
        f"<div style='font-size:1.02rem;font-weight:700;line-height:1.2;'>{pcu_norm_str}</div>"
        f"<div style='font-size:0.66rem;opacity:0.75;'>{pcu_sub_str}</div>"
        "</div>"
        "<div style='background:rgba(148,163,184,0.10);border-radius:11px;padding:5px 7px;'>"
        "<div style='font-size:0.68rem;opacity:0.75;'>OCC</div>"
        f"<div style='font-size:1.02rem;font-weight:700;line-height:1.2;'>{occ_str}</div>"
        f"<div style='font-size:0.66rem;opacity:0.75;'>{occ_lbl}</div>"
        "</div>"
        "<div style='background:rgba(148,163,184,0.10);border-radius:11px;padding:5px 7px;'>"
        "<div style='font-size:0.68rem;opacity:0.75;'>FG</div>"
        f"<div style='font-size:1.02rem;font-weight:700;line-height:1.2;'>{fg_str}</div>"
        f"<div style='font-size:0.66rem;opacity:0.75;'>{fg_lbl}</div>"
        "</div>"
        "</div>"
        f"{veh_html}"
        f"{meta_html}"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)
