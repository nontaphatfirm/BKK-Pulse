"""Rain & AI pages: what-if simulator, rain / air-quality risk, and model accuracy."""

from __future__ import annotations

import html
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

from data_loader import (
    rain_effect_by_cam,
    resolve_frame_image_path,
    run_area_what_if,
)
from i18n import district_name, get_lang, pick, pick_many, place_labels, place_title, tr
from ui_helpers import (
    _ci_accent_color,
    format_forward_30m_breakdown,
    load_display_frame_image,
    lookup_frame_metrics,
    page_header,
    render_frame_telemetry_header,
    roll_attrs as _roll,
)

MODEL_DISPLAY_NAMES_EN: dict[str, str] = {
    "ensemble_weighted": "AI Ensemble (Best)",
    "lgbm_tuned": "LightGBM Tuned (What-If)",
    "lgbm_residual": "LightGBM Residual",
    "xgboost_tuned": "XGBoost Tuned",
    "catboost_tuned": "CatBoost Tuned",
    "lgbm_spec_default": "LightGBM Baseline",
    "ridge_spatiotemporal": "Ridge Linear",
    "naive_persistence": "Naive Persistence",
    "historical_average": "Historical Avg (Cam × Time)",
    "naive_raw_snapshot": "Naive Single Frame t0",
}

MODEL_DISPLAY_NAMES_TH: dict[str, str] = {
    "ensemble_weighted": "AI Ensemble (ดีที่สุด)",
    "lgbm_tuned": "LightGBM Tuned (What-If)",
    "lgbm_residual": "LightGBM Residual",
    "xgboost_tuned": "XGBoost Tuned",
    "catboost_tuned": "CatBoost Tuned",
    "lgbm_spec_default": "LightGBM พื้นฐาน",
    "ridge_spatiotemporal": "Ridge Linear",
    "naive_persistence": "Naive (เดาว่าเท่าเดิม)",
    "historical_average": "ค่าเฉลี่ยย้อนหลังแยก×เวลา",
    "naive_raw_snapshot": "Naive ภาพเดี่ยว t0",
}

SHAP_DISPLAY_NAMES_EN: dict[str, str] = {
    "projected_state_t30_ewm": "Expected trend, next 30 min",
    "cam_id_cat": "Which junction",
    "hist_cam_bin_t0": "Usual traffic here at this time",
    "projected_state_t30": "Expected trend (60-min base)",
    "cos_time": "Time of day",
    "sin_time": "Time of day (alt.)",
    "day_of_week": "Day of week",
    "is_weekend": "Weekday or weekend",
    "hist_cam_std": "How much this junction usually swings",
    "hist_cam_expected_delta_30m": "Usual 30-min rise or fall",
    "nbr_idw_congestion_5km_t0": "Traffic within 5 km",
    "minute_of_day": "Minute of day",
    "pcu_t0": "Vehicles in view now",
    "congestion_ewm_60m": "Traffic, last 60 min",
    "cam_ewm60_anomaly": "How unusual the last hour was",
    "hist_city_bin_t30": "Citywide usual traffic in 30 min",
    "foreground_ratio_t0": "Road activity now",
    "nbr_idw_congestion_2km_t0": "Traffic within 2 km",
    "congestion_ewm_30m": "Traffic, last 30 min",
    "rain_mm": "Rainfall (mm/h)",
    "rain_mm_roll3h_sum": "Rain over last 3 h",
    "api_rain_x_flood_prior": "Rain × flood history",
}

SHAP_DISPLAY_NAMES_TH: dict[str, str] = {
    "projected_state_t30_ewm": "แนวโน้มรถติดอีก 30 นาที",
    "cam_id_cat": "แยกไหน",
    "hist_cam_bin_t0": "ปกติแยกนี้ติดแค่ไหนตอนนี้",
    "projected_state_t30": "แนวโน้ม (ฐาน 60 นาที)",
    "cos_time": "ช่วงเวลาของวัน",
    "sin_time": "ช่วงเวลาของวัน (อีกแบบ)",
    "day_of_week": "วันในสัปดาห์",
    "is_weekend": "วันธรรมดาหรือวันหยุด",
    "hist_cam_std": "ปกติแยกนี้ขึ้นลงแรงแค่ไหน",
    "hist_cam_expected_delta_30m": "ปกติ 30 นาทีขึ้นหรือลง",
    "nbr_idw_congestion_5km_t0": "รถติดรอบข้าง 5 กม.",
    "minute_of_day": "นาทีของวัน",
    "pcu_t0": "จำนวนรถในภาพตอนนี้",
    "congestion_ewm_60m": "รถติด 60 นาทีล่าสุด",
    "cam_ewm60_anomaly": "ชั่วโมงที่ผ่านมาผิดปกติแค่ไหน",
    "hist_city_bin_t30": "ทั้งเมืองปกติติดแค่ไหนอีก 30 นาที",
    "foreground_ratio_t0": "ความเคลื่อนไหวบนถนนตอนนี้",
    "nbr_idw_congestion_2km_t0": "รถติดรอบข้าง 2 กม.",
    "congestion_ewm_30m": "รถติด 30 นาทีล่าสุด",
    "rain_mm": "ปริมาณฝน (mm/ชม.)",
    "rain_mm_roll3h_sum": "ฝนสะสม 3 ชม.",
    "api_rain_x_flood_prior": "ฝน × ประวัติน้ำท่วม",
}

# Feature groups from the SHAP table → (EN, TH, colour)
SHAP_GROUPS: dict[str, tuple[str, str, str]] = {
    "Historical Profile & Regime Anomaly": ("Past patterns", "รูปแบบในอดีต", "#E3A06F"),
    "Autoregressive Dynamics": ("Recent traffic", "สภาพรถล่าสุด", "#8EB8CC"),
    "Cyclical & Target Time": ("Time & day", "เวลาและวัน", "#E6C77F"),
    "Spatial Graph & Network Pulse": ("Place & nearby roads", "ทำเลและถนนรอบข้าง", "#8FBC94"),
    "Weather, Optical & CV Rain": ("Weather & rain", "สภาพอากาศและฝน", "#B7A1D6"),
}

# Rain presets in mm/h; "custom" reveals a slider.
RAIN_PRESETS: dict[str, float] = {"light": 5.0, "heavy": 15.0, "storm": 30.0}
DEFAULT_CONTRAST = 48.0
DRY_COLOR = "#8EB8CC"
RAIN_COLOR = "#E3A06F"
TIERS: tuple[tuple[float, float, str], ...] = (
    (0, 40, "#8FBC94"),
    (40, 65, "#E6C77F"),
    (65, 75, "#E3A06F"),
    (75, 100, "#D9786F"),
)


def _tier_name(ci: float) -> str:
    if ci >= 75.0:
        return tr("Gridlock", "ติดหนัก")
    if ci >= 65.0:
        return tr("Heavy", "หนาแน่น")
    if ci >= 40.0:
        return tr("Moderate", "ปานกลาง")
    return tr("Free flow", "โล่ง")


def _tier_names() -> tuple[str, ...]:
    return (tr("Free flow", "โล่ง"), tr("Moderate", "ปานกลาง"), tr("Heavy", "หนาแน่น"), tr("Gridlock", "ติดหนัก"))


def _cards(cards: list[tuple[str, str, str, str, str]], cls: str = "bkk-types-3", roll: str | None = None) -> None:
    """Equal-height cards in one CSS grid: (title, big value, line under value, footnote, colour).
    With `roll`, the big value, line and footnote animate when they change."""
    body = "".join(
        f"<div class='bkk-type' style='--tone:{clr}'>"
        f"<div class='bkk-type-head'><span class='bkk-type-dot'></span>"
        f"<span class='bkk-type-name'>{html.escape(title)}</span></div>"
        f"<div class='bkk-type-big'{_roll(roll and f'{roll}-{i}', big)}>{html.escape(big)}</div>"
        f"<div class='bkk-type-lbl'{_roll(roll and f'{roll}-{i}:lbl', lbl)}>{html.escape(lbl)}</div>"
        f"<div class='bkk-type-foot'{_roll(roll and f'{roll}-{i}:foot', foot)}>{html.escape(foot)}</div></div>"
        for i, (title, big, lbl, foot, clr) in enumerate(cards)
    )
    st.markdown(f"<div class='bkk-types {cls}'>{body}</div>", unsafe_allow_html=True)


def _section(title: str, sub: str = "") -> None:
    sub_html = f"<div class='bkk-sec-sub'>{html.escape(sub)}</div>" if sub else ""
    st.markdown(f"<div class='bkk-sec'>{html.escape(title)}</div>{sub_html}", unsafe_allow_html=True)


def _how(label: str, tip: str) -> None:
    """Small 'ⓘ' chip; hovering shows the method / formula (keeps it out of the way until needed)."""
    st.markdown(
        f"<div class='bkk-how-row'><span class='bkk-how' data-tip='{html.escape(tip, quote=True).replace(chr(10), '&#10;')}'>ⓘ {html.escape(label)}</span></div>",
        unsafe_allow_html=True,
    )


def _cam_labels(meta_df: pd.DataFrame) -> dict[int, str]:
    return place_labels(meta_df)


def _place_heading(meta_df: pd.DataFrame, cam_id: int, label: str, extra: str = "") -> None:
    """The chosen junction's name in large type, with its full name and district underneath."""
    row = meta_df[meta_df["cam_id"] == cam_id]
    parts: list[str] = []
    if not row.empty:
        r = row.iloc[0]
        full = r["location_th"] if get_lang() == "th" and pd.notna(r.get("location_th")) else r["location_en"]
        if place_title(r) != label:  # the full name only adds something when the short one hides detail
            parts.append(str(full))
        parts.append(district_name(r["district"]))
    parts.append(tr(f"Cam {cam_id}", f"กล้อง {cam_id}"))
    if extra:
        parts.append(extra)
    st.markdown(
        f"<div class='bkk-place'><div class='bkk-place-kicker'>{html.escape(tr('Junction', 'แยก'))}</div>"
        f"<div class='bkk-place-name'{_roll('place', label)}>{html.escape(label)}</div>"
        f"<div class='bkk-place-sub'{_roll('place:sub', ' · '.join(parts))}>{html.escape(' · '.join(parts))}</div></div>",
        unsafe_allow_html=True,
    )


def _rain_label(mm: float) -> str:
    return tr("no rain", "ไม่มีฝน") if mm <= 0 else tr(f"{mm:g} mm/h rain", f"ฝน {mm:g} mm/ชม.")


# =========================================================================
# Rain what-if
# =========================================================================
@st.cache_data(show_spinner=False, max_entries=48)
def _area_forecast(_booster: Any, _schema: dict[str, Any], _test_feats: pd.DataFrame, cam_ids: tuple[int, ...],
                   hour: int, rain_mm: float, is_weekend: bool, rain_effects: tuple[tuple[int, float], ...]) -> pd.DataFrame:
    """Dry vs rain forecast for every camera at this hour (each from its usual traffic); the page picks the area."""
    return run_area_what_if(
        _booster, _schema, _test_feats, list(cam_ids), hour, rain_mm,
        contrast_std=DEFAULT_CONTRAST, brightness_mean=105.0 if 6 <= hour <= 17 else 52.0, is_weekend=is_weekend,
        rain_effects=dict(rain_effects),
    )


def _tier_idx(ci: float) -> int:
    return sum(ci >= lo for lo, _, _ in TIERS[1:])


def _area_map(cams: pd.DataFrame) -> go.Figure:
    """All cameras; lasso / box-select the ones under the rain. Depends only on the cameras, so a filter change
    never redraws it and the drawn area survives."""
    names = place_labels(cams)
    fig = go.Figure(go.Scattermap(
        lat=cams["lat"], lon=cams["lon"], mode="markers",
        marker=dict(size=12, color=DRY_COLOR, opacity=0.9),
        selected=dict(marker=dict(size=16, color=RAIN_COLOR, opacity=1.0)),
        unselected=dict(marker=dict(opacity=0.3)),
        customdata=cams["cam_id"].astype(int).tolist(),
        text=[f"<b>{html.escape(names.get(int(c), str(c)))}</b><br>{html.escape(district_name(d))}"
              for c, d in zip(cams["cam_id"], cams["district"])],
        hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        map=dict(style="carto-darkmatter", center=dict(lat=float(cams["lat"].mean()), lon=float(cams["lon"].mean())), zoom=11.2),
        height=560, margin=dict(l=0, r=0, t=0, b=0), dragmode="lasso",
        hoverlabel=dict(bgcolor="rgba(44,44,46,0.95)", bordercolor="rgba(255,255,255,0.15)", font=dict(color="#F5F5F7", size=12)),
    )
    return fig


def _selected_cams(event: Any) -> list[int]:
    try:
        points = event["selection"]["points"]
    except (KeyError, TypeError):
        points = getattr(getattr(event, "selection", None), "points", []) or []
    out: set[int] = set()
    for p in points:
        cid = p.get("customdata")
        if isinstance(cid, (list, tuple)):
            cid = cid[0] if cid else None
        if cid is not None:
            out.add(int(cid))
    return sorted(out)


def _clear_area() -> None:
    st.session_state["t3_area_ver"] = st.session_state.get("t3_area_ver", 0) + 1


def _area_heading(sub: pd.DataFrame, n_total: int, whole_city: bool, extra: str) -> None:
    n = len(sub)
    if whole_city:
        title = tr(f"All {n_total} cameras", f"ทั้ง {n_total} กล้อง")
        kicker = tr("Rain over the whole city", "ฝนตกทั้งเมือง")
    else:
        title = tr(f"{n} camera{'s' if n != 1 else ''}", f"{n} กล้อง")
        kicker = tr("Rain over your area", "ฝนตกในพื้นที่ที่วง")
    counts = sub["district"].value_counts()
    dist = [district_name(d) for d in counts.index[:3]]
    if len(counts) > 3:
        dist.append(tr(f"+{len(counts) - 3} more", f"+อีก {len(counts) - 3} เขต"))
    parts = ([", ".join(dist)] if dist and not whole_city else []) + [extra]
    st.markdown(
        f"<div class='bkk-place bkk-place-wi'><div class='bkk-place-kicker'>{html.escape(kicker)}</div>"
        f"<div class='bkk-place-name'{_roll('wi-area', title)}>{html.escape(title)}</div>"
        f"<div class='bkk-place-sub'{_roll('wi-area:sub', ' · '.join(parts))}>{html.escape(' · '.join(parts))}</div></div>",
        unsafe_allow_html=True,
    )


def _render_whatif(meta_df: pd.DataFrame, t4: dict[str, pd.DataFrame], t5: dict[str, Any],
                   booster_bundle: tuple[Any, dict[str, Any]]) -> None:
    booster, schema = booster_bundle
    if booster is None or not schema:
        st.warning(tr("Model not found (`models/lgbm_congestion_forecaster.txt`).", "ไม่พบโมเดล (`models/lgbm_congestion_forecaster.txt`)"))
        return
    test_feats: pd.DataFrame = t5.get("test_features", pd.DataFrame())
    cams_df = meta_df.dropna(subset=["lat", "lon"]).sort_values("cam_id").reset_index(drop=True)

    rain_lbls = {
        "light": tr("Light · 5", "ปรอย · 5"),
        "heavy": tr("Heavy · 15", "หนัก · 15"),
        "storm": tr("Storm · 30", "พายุ · 30"),
        "custom": tr("Custom", "กำหนดเอง"),
    }
    day_lbls = {"Weekday": tr("Weekday", "วันธรรมดา"), "Weekend": tr("Weekend", "วันหยุด")}

    # Sticky toolbar (`.st-key-wi-filters` in app.py): stays at the top while scrolling.
    # One flex row: the button groups take their natural width, the time slider fills the rest, and the
    # custom-rain slider only takes room when "Custom" is picked (no empty slot otherwise).
    with st.container(key="wi-filters", horizontal=True, gap="medium", vertical_alignment="bottom"):
        daytype = pick(st.segmented_control, tr("Day", "วัน"), ["Weekday", "Weekend"],
                       format_func=lambda d: day_lbls[d], key="t3_sim_daytype", width="content")
        hour = st.slider(tr("Time", "เวลา"), 6, 21, 17, format="%d:00", key="t3_sim_hr", width="stretch")
        preset = pick(st.segmented_control, tr("Rain (mm/h)", "ฝน (mm/ชม.)"), list(rain_lbls), index=1,
                      format_func=lambda k: rain_lbls[k], key="t3_rain_preset", width="content")
        if preset == "custom":
            rain_mm = float(st.slider(tr("Rainfall (mm/h)", "ปริมาณฝน (mm/ชม.)"), 0.5, 35.0, 10.0, 0.5,
                                      format="%.1f", key="t3_sim_rain", width=200))
        else:
            rain_mm = RAIN_PRESETS[preset]

    is_weekend = daytype == "Weekend"
    all_ids = tuple(int(c) for c in cams_df["cam_id"])
    with st.spinner(tr("Forecasting every camera…", "กำลังพยากรณ์ทุกกล้อง…")):
        rain_eff = tuple(sorted(rain_effect_by_cam(t4.get("rain_resilience_ranking", pd.DataFrame())).items()))
        fc = _area_forecast(booster, schema, test_feats, all_ids, int(hour), float(rain_mm), is_weekend, rain_eff)
    fc = fc.merge(cams_df[["cam_id", "district"]], on="cam_id", how="left")

    c_map, c_res = st.columns([1.7, 1.0], gap="large")
    with c_map:
        hint_l, hint_r = st.columns([1, 0.22], vertical_alignment="center")
        hint = tr(
            "Drag on the map to circle where it rains. Switch to a box or pan in the map toolbar; double-click to clear.",
            "ลากบนแผนที่เพื่อวงพื้นที่ที่ฝนตก เปลี่ยนเป็นกล่องหรือเลื่อนแผนที่ได้ที่แถบเครื่องมือมุมขวาบน ดับเบิลคลิกเพื่อล้าง",
        )
        hint_l.markdown(f"<div class='bkk-area-hint'>{html.escape(hint)}</div>", unsafe_allow_html=True)
        hint_r.button(tr("Clear", "ล้าง"), icon=":material/ink_eraser:", on_click=_clear_area, key="t3_area_clear", width="stretch")
        event = st.plotly_chart(
            _area_map(cams_df), width="stretch", key=f"t3_area_map_{st.session_state.get('t3_area_ver', 0)}",
            on_select="rerun", selection_mode=("lasso", "box"),
            config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["toImage"]},
        )

    sel = _selected_cams(event)
    whole_city = not sel
    sub = fc if whole_city else fc[fc["cam_id"].isin(sel)]
    dry, wet = float(sub["dry"].mean()), float(sub["rain"].mean())
    add = float(sub["delta"].mean())
    worst = sub.loc[sub["delta"].idxmax()]
    worse_lvl = int(sum(_tier_idx(w) > _tier_idx(d) for d, w in zip(sub["dry"], sub["rain"])))
    heavy_dry, heavy_wet = int((sub["dry"] >= 65).sum()), int((sub["rain"] >= 65).sum())
    pct = abs(wet - dry) / max(dry, 1) * 100
    if abs(add) < 0.05:
        impact = tr("Barely changes traffic", "แทบไม่ทำให้รถติดเปลี่ยน")
    else:
        impact = tr(f"{pct:.1f}% {'more' if add > 0 else 'less'} traffic", f"รถติด{'เพิ่มขึ้น' if add > 0 else 'ลดลง'} {pct:.1f}%")
    worst_name = place_labels(cams_df[cams_df["cam_id"] == worst["cam_id"]]).get(int(worst["cam_id"]), str(int(worst["cam_id"])))

    with c_res:
        _area_heading(sub, len(cams_df), whole_city, f"{day_lbls[daytype]} {hour:02d}:00 · {_rain_label(rain_mm)}")
        _cards([
            (tr("If it stays dry", "ถ้าฝนไม่ตก"), f"{dry:.0f}", _tier_name(dry),
             tr("Average · next 30 min", "ค่าเฉลี่ย · อีก 30 นาที"), DRY_COLOR),
            (tr("With the rain", "ถ้าฝนตก"), f"{wet:.0f}", _tier_name(wet),
             tr("Average · next 30 min", "ค่าเฉลี่ย · อีก 30 นาที"), _ci_accent_color(wet)),
            (tr("Rain adds", "ผลกระทบของฝน"), f"{add:+.1f}", impact,
             tr(f"Most: {float(worst['delta']):+.1f} · {worst_name}", f"มากสุด {float(worst['delta']):+.1f} · {worst_name}"), RAIN_COLOR),
            (tr("Get worse a level", "แย่ลงหนึ่งระดับขึ้นไป"), f"{worse_lvl}", tr(f"of {len(sub)} cameras", f"จาก {len(sub)} กล้อง"),
             tr(f"Heavy or worse: {heavy_dry} → {heavy_wet}", f"หนาแน่นขึ้นไป: {heavy_dry} → {heavy_wet}"), "#D9786F"),
        ], cls="bkk-types-2", roll="wi")
    _how(
        tr("How it's calculated", "คำนวณยังไง"),
        tr(
            "Each camera starts from its usual Traffic Score at that hour and day type. The AI forecasts the next 30 min "
            "(average of +10, +20 and +30 min) twice: once dry, once with the chosen rain falling on the cameras in your area. "
            "In the rain run, each camera also starts slower by how much rain has slowed it in our footage "
            "(rainy vs dry at the same time of day, ~1 mm/h), grown with rain intensity on a log scale. "
            "Cards show the average over those cameras; 'Rain adds' = with rain − dry, in points on the 0–100 score.",
            "แต่ละกล้องเริ่มจากคะแนนรถติดปกติของชั่วโมงและประเภทวันนั้น AI พยากรณ์ 30 นาทีข้างหน้า (เฉลี่ย +10, +20, +30 นาที) "
            "สองครั้ง คือไม่มีฝน และมีฝนตามที่เลือกตกบนกล้องในพื้นที่ที่วง "
            "ตอนมีฝน แต่ละกล้องจะเริ่มจากรถติดกว่าเดิมตามที่วัดได้จริงจากภาพกล้องตอนฝนตก (เทียบกับไม่มีฝนในช่วงเวลาเดียวกัน ฝนราว 1 mm/ชม.) "
            "และเพิ่มขึ้นตามความแรงของฝนแบบลอการิทึม การ์ดแสดงค่าเฉลี่ยของกล้องเหล่านั้น "
            "'ฝนทำให้เพิ่ม' = มีฝน − ไม่มีฝน หน่วยเป็นคะแนนรถติด 0–100",
        ),
    )


# =========================================================================
# Rain & air risk
# =========================================================================
def _render_risk(meta_df: pd.DataFrame, vc_df: pd.DataFrame, ext_df: pd.DataFrame, t4: dict[str, pd.DataFrame]) -> None:
    rain_rank_df: pd.DataFrame = t4.get("rain_resilience_ranking", pd.DataFrame())
    c_rn, c_aq = st.columns(2, gap="medium")

    top10 = pd.DataFrame()
    with c_rn, st.container(key="card-rain"):
        _section(
            tr("Hit hardest by rain", "จุดที่ฝนตกแล้วแย่ที่สุด"),
            tr("The 10 locations where rain jams traffic most and it takes longest to clear.",
               "10 จุดที่ฝนตกแล้วรถติดเพิ่มมากที่สุด และกว่าจะกลับมาปกติก็นาน"),
        )
        if not rain_rank_df.empty:
            top10 = rain_rank_df.sort_values("resilience_rank").head(10).copy()
            names = place_labels(meta_df)
            top10["label"] = top10["cam_id"].map(lambda c: names.get(int(c))).fillna(top10["location_en"]) + "  "
            d = top10.iloc[::-1]
            fig = go.Figure(go.Bar(
                x=d["vulnerability_score"], y=d["label"], orientation="h",
                marker=dict(color=d["vulnerability_score"], colorscale=[[0, "#E6C77F"], [0.5, "#E3A06F"], [1, "#C9665C"]]),
                text=d["vulnerability_score"].map(lambda v: f"{v:.0f}"), textposition="outside", cliponaxis=False,
                customdata=np.stack([d["district"].map(district_name), d["delta_congestion_rain"], d["tau_recovery_min"], d["traffy_flood_count"]], axis=-1),
                hovertemplate=tr(
                    "<b>%{y}</b> · %{customdata[0]}<br>+%{customdata[1]:.1f} score in rain<br>"
                    "%{customdata[2]:.0f} min to recover<br>%{customdata[3]} flood reports<extra></extra>",
                    "<b>%{y}</b> · %{customdata[0]}<br>ฝนตก ติดเพิ่ม +%{customdata[1]:.1f}<br>"
                    "ฟื้นตัว %{customdata[2]:.0f} นาที<br>แจ้งน้ำท่วม %{customdata[3]} ครั้ง<extra></extra>",
                ),
            ))
            fig.update_layout(
                height=430, margin=dict(l=10, r=30, t=10, b=10),
                xaxis=dict(title=tr("Risk score (higher = worse)", "คะแนนเสี่ยง (ยิ่งสูงยิ่งแย่)"), gridcolor="rgba(255,255,255,.06)"),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig, width="stretch")
        _how(
            tr("How the score works", "คะแนนคิดยังไง"),
            tr(
                "Risk score (0–100) =\n"
                "45% · extra Traffic Score when it rains\n"
                "35% · minutes to get back to normal after rain\n"
                "20% · flood reports in the last 6 months (Traffy Fondue)\n\n"
                "Each part is scaled against all 100 cameras. Higher = worse.",
                "คะแนนเสี่ยง (0–100) =\n"
                "45% · คะแนนรถติดที่เพิ่มขึ้นตอนฝนตก\n"
                "35% · เวลา (นาที) กว่าจะกลับมาปกติหลังฝนหยุด\n"
                "20% · จำนวนแจ้งน้ำท่วมใน 6 เดือน (Traffy Fondue)\n\n"
                "แต่ละส่วนเทียบกับกล้องทั้ง 100 จุด ยิ่งสูงยิ่งแย่",
            ),
        )

    with c_aq, st.container(key="card-air"):
        _section(
            tr("Big vehicles & air pollution", "รถใหญ่กับมลพิษอากาศ"),
            tr("When big vehicles peak, does the air get worse too?",
               "ช่วงที่รถใหญ่เยอะ อากาศแย่ลงตามไปด้วยไหม"),
        )
        if not vc_df.empty and not ext_df.empty:
            vc_aq = vc_df[["cam_id", "timestamp", "bus_count", "truck_count"]].copy()
            vc_aq["hour_ts"] = pd.to_datetime(vc_aq["timestamp"]).dt.floor("h")
            ext_aq = ext_df[["cam_id", "timestamp", "pm25", "no2"]].rename(columns={"timestamp": "hour_ts"})
            merged = vc_aq.merge(ext_aq, on=["cam_id", "hour_ts"], how="inner")
            merged["hour"] = merged["hour_ts"].dt.hour
            merged["heavy"] = merged["bus_count"] + merged["truck_count"]
            aq = merged.groupby("hour", as_index=False)[["heavy", "no2", "pm25"]].mean()
            fig = go.Figure()
            fig.add_trace(go.Bar(x=aq["hour"], y=aq["heavy"], name=tr("Buses + trucks", "รถเมล์ + บรรทุก"), marker_color="#E0B36A", opacity=0.55,
                                 hovertemplate=tr("%{y:.1f} per frame<extra></extra>", "%{y:.1f} คันต่อภาพ<extra></extra>")))
            fig.add_trace(go.Scatter(x=aq["hour"], y=aq["pm25"], name="PM2.5", yaxis="y2", line=dict(color=DRY_COLOR, width=2.6),
                                     hovertemplate="%{y:.1f} µg/m³<extra>PM2.5</extra>"))
            fig.add_trace(go.Scatter(x=aq["hour"], y=aq["no2"], name="NO₂", yaxis="y2", line=dict(color="#D9786F", width=2.6),
                                     hovertemplate="%{y:.1f} µg/m³<extra>NO₂</extra>"))
            fig.update_layout(
                height=430, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                xaxis=dict(tickmode="array", tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)], showgrid=False),
                yaxis=dict(title=tr("Vehicles per frame", "คันต่อภาพ"), gridcolor="rgba(255,255,255,.06)"),
                yaxis2=dict(title="µg/m³", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", y=1.1, x=0),
            )
            st.plotly_chart(fig, width="stretch")
        _how(
            tr("How to read this chart", "อ่านกราฟนี้ยังไง"),
            tr(
                "Bars (left axis) = average buses + trucks seen in one camera frame, by hour.\n"
                "Lines (right axis) = average PM2.5 and NO₂ in µg/m³ at the same cameras and hours.\n\n"
                "If the lines rise with the bars, big vehicles likely add to the pollution.",
                "แท่ง (แกนซ้าย) = จำนวนรถเมล์ + รถบรรทุกเฉลี่ยต่อ 1 ภาพจากกล้อง แยกตามชั่วโมง\n"
                "เส้น (แกนขวา) = ค่า PM2.5 และ NO₂ เฉลี่ย (µg/m³) ที่กล้องและชั่วโมงเดียวกัน\n\n"
                "ถ้าเส้นขึ้นตามแท่ง แปลว่ารถใหญ่น่าจะมีส่วนทำให้มลพิษเพิ่ม",
            ),
        )

    if not top10.empty:
        with st.expander(tr("Top 10 · full numbers", "10 อันดับ · ตัวเลขทั้งหมด")):
            cols = [c for c in ("resilience_rank", "cam_id", "location_en", "district", "vulnerability_score", "delta_congestion_rain", "tau_recovery_min", "traffy_flood_count") if c in top10.columns]
            st.dataframe(
                top10[cols].rename(columns={
                    "resilience_rank": tr("Rank", "อันดับ"),
                    "cam_id": tr("Cam", "กล้อง"),
                    "location_en": tr("Location", "จุด"),
                    "district": tr("District", "เขต"),
                    "vulnerability_score": tr("Risk score", "คะแนนเสี่ยง"),
                    "delta_congestion_rain": tr("Extra jam in rain", "ติดเพิ่มตอนฝน"),
                    "tau_recovery_min": tr("Recovery (min)", "ฟื้นตัว (นาที)"),
                    "traffy_flood_count": tr("Flood reports (6 mo)", "แจ้งน้ำท่วม (6 ด.)"),
                }),
                width="stretch",
                hide_index=True,
            )


# =========================================================================
# Model accuracy
# =========================================================================
def _benchmarks(t5: dict[str, Any], future_bundle: tuple[Any, Any, dict[str, Any]] | None) -> None:
    """Headline accuracy for both models."""
    m = t5.get("metrics", {})
    ens = m.get("test_leaderboard", {}).get("ensemble_weighted", {})
    ew = m.get("early_warning_classification", {})
    ens_ew = ew.get("ensemble_calibrated") or ew.get("ensemble_weighted", {})
    fut_root = (future_bundle or (None, None, {}))[2].get("lodo_cv_metrics", {})
    fut = fut_root.get("lgbm_vs_smooth", {})
    p80 = fut_root.get("p80_empirical_coverage")

    cards: list[tuple[str, str, str, str, str]] = []
    if ens:
        imp = ens.get("mae_improvement_vs_naive_pct")
        cards.append((
            tr("Average miss · next 30 min", "คลาดเฉลี่ย · 30 นาทีข้างหน้า"),
            f"±{ens.get('mae', 0.0):.1f}",
            tr("points on the 0–100 Traffic Score", "คะแนน จากสเกลรถติด 0–100"),
            tr(f"{imp:.0f}% better than guessing “no change”", f"ดีกว่าเดาว่า “เท่าเดิม” {imp:.0f}%") if imp is not None else "MAE",
            "#E3A06F",
        ))
        cards.append((
            tr("Spotting gridlock", "ตรวจจับรถติดหนัก"),
            f"{ens_ew.get('gridlock_75_roc_auc', 0.0):.2f}",
            tr("ROC-AUC for score ≥ 75 · 1.00 = perfect", "ROC-AUC ที่คะแนน ≥ 75 · 1.00 = สมบูรณ์"),
            f"F1 {ens_ew.get('gridlock_75_f1', 0.0):.2f}",
            "#D9786F",
        ))
    if fut:
        cards.append((
            tr("Trip planner fit", "ความแม่นวางแผนเดินทาง"),
            f"{fut.get('r2', 0.0):.2f}",
            tr("R² over 7-day cross-check · 1.00 = perfect", "R² ทดสอบไขว้ 7 วัน · 1.00 = สมบูรณ์"),
            tr(f"80% range holds {p80 * 100:.0f}% of the time", f"ช่วง 80% ครอบคลุมจริง {p80 * 100:.0f}%") if p80 is not None else "LODO CV",
            "#8FBC94",
        ))
    if cards:
        _cards(cards)

    with st.expander(tr("All benchmark numbers", "ตัวเลขทั้งหมด")):
        rows = []
        if ens:
            rows += [
                (tr("30-min forecast", "พยากรณ์ 30 นาที"), "MAE", f"{ens.get('mae', 0.0):.2f}"),
                (tr("30-min forecast", "พยากรณ์ 30 นาที"), "RMSE", f"{ens.get('rmse', 0.0):.2f}"),
                (tr("30-min forecast", "พยากรณ์ 30 นาที"), "R²", f"{ens.get('r2', 0.0):.4f}"),
                (tr("Gridlock alert", "แจ้งเตือนติดหนัก"), "ROC-AUC", f"{ens_ew.get('gridlock_75_roc_auc', 0.0):.4f}"),
                (tr("Gridlock alert", "แจ้งเตือนติดหนัก"), "F1", f"{ens_ew.get('gridlock_75_f1', 0.0):.3f}"),
            ]
        if fut:
            rows += [
                (tr("Trip planner", "วางแผนเดินทาง"), "R²", f"{fut.get('r2', 0.0):.4f}"),
                (tr("Trip planner", "วางแผนเดินทาง"), "MAE", f"{fut.get('mae', 0.0):.2f}"),
            ]
            if p80 is not None:
                rows.append((tr("Trip planner", "วางแผนเดินทาง"), tr("P80 coverage", "ครอบคลุม P80"), f"{p80 * 100:.1f}%"))
        st.dataframe(pd.DataFrame(rows, columns=[tr("Model", "โมเดล"), tr("Metric", "ตัวชี้วัด"), tr("Value", "ค่า")]), width="stretch", hide_index=True)


def _render_accuracy(meta_df, manifest_df, vc_df, analytics_df, t5) -> None:  # noqa: ANN001
    preds_df: pd.DataFrame = t5.get("predictions", pd.DataFrame())
    metrics: dict[str, Any] = t5.get("metrics", {})
    shap_df: pd.DataFrame = t5.get("shap", pd.DataFrame())

    if not preds_df.empty:
        _section(tr("Check one camera", "ดูรายกล้อง"), tr("Forecast vs what really happened, on the 2 test days", "พยากรณ์เทียบของจริง ใน 2 วันทดสอบ"))
        cam_ids = sorted(preds_df["cam_id"].unique().tolist())
        lbls = _cam_labels(meta_df[meta_df["cam_id"].isin(cam_ids)])
        date_lbls = {
            "2026-08-30": tr("Sun 30 Aug", "อา. 30 ส.ค."),
            "2026-08-31": tr("Mon 31 Aug", "จ. 31 ส.ค."),
            "Both Days": tr("Both", "ทั้ง 2 วัน"),
        }
        model_lbls = {
            "y_pred_ensemble": "AI Ensemble",
            "y_pred_lgbm": "LightGBM Tuned",
            "y_pred_lgbm_residual": "LightGBM Residual",
            "y_pred_catboost": "CatBoost",
            "y_pred_xgboost": "XGBoost",
            "y_pred_naive": tr("Guess “no change”", "เดาว่า “เท่าเดิม”"),
        }
        with st.container(key="acc-filters"):
            f1, f2, f3 = st.columns([2.2, 1.3, 1.0], vertical_alignment="bottom")
            with f1:
                sel_cam = pick(st.selectbox, tr("Junction", "แยก"), cam_ids, index=cam_ids.index(1815) if 1815 in cam_ids else 0,
                               format_func=lambda c: lbls.get(int(c), str(c)), key="t3_test_cam")
            with f2:
                sel_date = pick(st.segmented_control, tr("Test day", "วันทดสอบ"), list(date_lbls), index=2,
                                format_func=lambda d: date_lbls[d], key="t3_test_date")
            with f3.popover(tr("Compare models", "เทียบโมเดล"), width="stretch"):
                show_models = pick_many(st.multiselect, tr("Lines on the chart", "เส้นที่แสดงในกราฟ"), list(model_lbls),
                                        default=["y_pred_ensemble", "y_pred_naive"], format_func=lambda k: model_lbls[k], key="t3_models")

        _place_heading(meta_df, int(sel_cam), lbls.get(int(sel_cam), str(sel_cam)),
                       tr("Sun 30 – Mon 31 Aug", "อา. 30 – จ. 31 ส.ค.") if sel_date == "Both Days" else date_lbls[sel_date])
        sub_p = preds_df[preds_df["cam_id"] == sel_cam].copy()
        if sel_date != "Both Days":
            sub_p = sub_p[sub_p["date"].astype(str) == sel_date]
        sub_p = sub_p.sort_values("timestamp").reset_index(drop=True)

        if not sub_p.empty:
            y_t = sub_p["y_true"].to_numpy()
            mae_ens = float(mean_absolute_error(y_t, sub_p["y_pred_ensemble"]))
            mae_nv = float(mean_absolute_error(y_t, sub_p["y_pred_naive"]))
            imp_pct = ((mae_nv - mae_ens) / max(mae_nv, 1e-6)) * 100.0
            r2_ens = float(r2_score(y_t, sub_p["y_pred_ensemble"])) if len(np.unique(y_t)) > 1 else 0.0

            c_chart, c_kpi = st.columns([3.3, 1.0], gap="medium")
            with c_kpi:
                st.metric(tr("Average miss here", "คลาดเฉลี่ยที่กล้องนี้"), f"±{mae_ens:.1f}",
                          tr(f"{imp_pct:+.0f}% vs “no change”", f"{imp_pct:+.0f}% เทียบ “เท่าเดิม”"), border=True)
                st.metric(tr("Fit (R²)", "ความเข้ากัน (R²)"), f"{r2_ens:.2f}",
                          tr(f"{len(sub_p):,} forecasts checked", f"ตรวจ {len(sub_p):,} ครั้ง"),
                          delta_color="off", delta_arrow="off", border=True)
            with c_chart:
                fig = go.Figure()
                fig.add_hrect(y0=75, y1=105, fillcolor="#D9786F", opacity=0.07, line_width=0, layer="below")
                fig.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p["y_true"], name=tr("Actual", "ค่าจริง"), line=dict(color="#F5F5F7", width=2.6)))
                palette = {
                    "y_pred_ensemble": ("AI Ensemble", RAIN_COLOR, "solid"),
                    "y_pred_lgbm": ("LightGBM", "#8FBC94", "solid"),
                    "y_pred_lgbm_residual": ("LGBM Residual", "#B7A1D6", "dot"),
                    "y_pred_catboost": ("CatBoost", "#E6C77F", "dot"),
                    "y_pred_xgboost": ("XGBoost", "#D9A0B8", "dot"),
                    "y_pred_naive": (tr("No change", "เท่าเดิม"), "#94a3b8", "dash"),
                }
                for k in show_models:
                    if k in sub_p.columns:
                        lbl, clr, dsh = palette[k]
                        fig.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p[k], name=lbl, line=dict(color=clr, width=2, dash=dsh)))
                fig.add_annotation(x=1, xref="paper", xanchor="right", y=90, text=tr("Gridlock", "ติดหนัก"), showarrow=False,
                                   font=dict(size=11, color="rgba(245,245,247,.5)"))
                # Hide the overnight hours with no data so the line doesn't bridge them
                hrs = pd.to_datetime(sub_p["target_timestamp"]).dt.hour
                if sub_p["date"].nunique() > 1 and hrs.max() < 23:
                    fig.update_xaxes(rangebreaks=[dict(bounds=[int(hrs.max()) + 1, int(hrs.min())], pattern="hour")])
                fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                                  yaxis=dict(title=tr("Traffic Score", "คะแนนรถติด"), range=[0, 105], gridcolor="rgba(255,255,255,.06)"),
                                  legend=dict(orientation="h", y=1.1, x=0))
                st.plotly_chart(fig, width="stretch")

            with st.expander(tr("See the camera frames · now vs +30 min", "ดูภาพจากกล้อง · ตอนนี้ vs อีก 30 นาที")):
                ts_opts = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in sub_p["timestamp"]]
                mid_i = min(len(ts_opts) - 1, max(0, len(ts_opts) // 2))
                sel_ts_lbl = st.select_slider(tr("Start time", "เวลาเริ่ม"), options=ts_opts, value=ts_opts[mid_i], key="t3_frame_ts")
                sel_row = sub_p.iloc[ts_opts.index(sel_ts_lbl)]

                man_cam = manifest_df[manifest_df["cam_id"] == sel_cam].sort_values("timestamp")
                cols_m = man_cam[["timestamp", "clean_filename", "clean_rel_path"]]
                row_t0 = pd.merge_asof(pd.DataFrame({"timestamp": [pd.Timestamp(sel_row["timestamp"])]}), cols_m, on="timestamp", direction="nearest", tolerance=pd.Timedelta(minutes=6)).iloc[0]
                row_t30 = pd.merge_asof(pd.DataFrame({"timestamp": [pd.Timestamp(sel_row["target_timestamp"])]}), cols_m, on="timestamp", direction="nearest", tolerance=pd.Timedelta(minutes=6)).iloc[0]

                # 1) Verdict: three equal cards (forecast · actual · difference)
                pred_v = float(sel_row["y_pred_ensemble"])
                true_v = float(sel_row["y_true"])
                diff_v = int(round(pred_v)) - int(round(true_v))
                if abs(diff_v) <= 5:
                    verdict, v_clr = tr("Close call", "ทายได้ใกล้เคียง"), "#8FBC94"
                elif abs(diff_v) <= 10:
                    verdict, v_clr = tr("Off a little", "คลาดไปนิดหน่อย"), "#E6C77F"
                else:
                    verdict, v_clr = tr("Missed", "ทายพลาด"), "#D9786F"
                if diff_v != 0:
                    verdict += tr(f" · guessed {'high' if diff_v > 0 else 'low'}", f" · ทาย{'สูง' if diff_v > 0 else 'ต่ำ'}ไป")
                bd_pairs = re.findall(r"(\d{2}:\d{2}): `([\d.]+)`", format_forward_30m_breakdown(sel_cam, sel_row["timestamp"], analytics_df))
                actual_foot = (
                    tr("Mean of ", "เฉลี่ย ") + " · ".join(f"{t} {float(v):.0f}" for t, v in bd_pairs)
                    if bd_pairs else tr("Mean of the next 10, 20, 30 min", "เฉลี่ย 10, 20, 30 นาทีถัดไป")
                )
                _cards([
                    (tr("AI forecast", "AI พยากรณ์"), f"{pred_v:.0f}", _tier_name(pred_v),
                     tr(f"Made at {pd.Timestamp(sel_row['timestamp']):%H:%M} for the next 30 min", f"ทายตอน {pd.Timestamp(sel_row['timestamp']):%H:%M} สำหรับ 30 นาทีถัดไป"),
                     RAIN_COLOR),
                    (tr("What really happened", "ค่าจริง"), f"{true_v:.0f}", _tier_name(true_v), actual_foot, "#F5F5F7"),
                    (tr("Difference", "ส่วนต่าง"), f"{diff_v:+d}", verdict,
                     tr("Forecast − actual, Traffic Score points", "พยากรณ์ − ค่าจริง (คะแนนรถติด)"), v_clr),
                ], roll="acc")

                # 2) The two frames side by side: picture first, numbers underneath
                frames = (
                    (tr("Now", "ตอนนี้"), sel_row["timestamp"], row_t0),
                    (tr("+30 min", "อีก 30 นาที"), sel_row["target_timestamp"], row_t30),
                )
                for fi, (col, (tag, ts, mrow)) in enumerate(zip(st.container(key="accframes").columns(2, gap="medium"), frames)):
                    with col:
                        st.markdown(
                            f"<div class='bkk-frame-tag'><b>{html.escape(tag)}</b>"
                            f"<span{_roll(f'acc-ts{fi}', f'{pd.Timestamp(ts):%a %d %b · %H:%M}')}>{pd.Timestamp(ts):%a %d %b · %H:%M}</span></div>",
                            unsafe_allow_html=True,
                        )
                        img_p, _ = resolve_frame_image_path(sel_cam, mrow.get("clean_filename"), mrow.get("clean_rel_path"))
                        if img_p is not None:
                            st.image(load_display_frame_image(img_p), width="stretch")
                        else:
                            st.info(tr("No camera frame at this time.", "ไม่มีภาพจากกล้องในเวลานี้"))
                        render_frame_telemetry_header(lookup_frame_metrics(sel_cam, ts, analytics_df, vc_df, manifest_df), roll=f"acc-f{fi}")

    if not shap_df.empty:
        _section(tr("What the AI looks at", "AI ดูอะไรในการพยากรณ์"),
                 tr("Top 10 inputs by share of influence on the forecast", "10 ปัจจัยที่มีผลต่อการพยากรณ์มากที่สุด"))
        names = SHAP_DISPLAY_NAMES_TH if get_lang() == "th" else SHAP_DISPLAY_NAMES_EN
        top = shap_df.head(10).iloc[::-1].copy()
        top["label"] = top["feature"].map(lambda f: names.get(str(f), str(f))) + "  "
        fig = go.Figure()
        for grp, (en, th, clr) in SHAP_GROUPS.items():
            g = top[top["feature_group"] == grp]
            if not g.empty:
                fig.add_trace(go.Bar(x=g["pct_importance"], y=g["label"], orientation="h", name=tr(en, th), marker_color=clr,
                                     text=g["pct_importance"].map(lambda v: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%"), textposition="outside", cliponaxis=False,
                                     hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        rest = top[~top["feature_group"].isin(SHAP_GROUPS)]
        if not rest.empty:
            fig.add_trace(go.Bar(x=rest["pct_importance"], y=rest["label"], orientation="h", name=tr("Other", "อื่น ๆ"), marker_color="#94a3b8"))
        fig.update_layout(
            height=380, margin=dict(l=10, r=40, t=10, b=10), barmode="overlay",
            yaxis=dict(categoryorder="array", categoryarray=top["label"].tolist()),
            xaxis=dict(title=tr("Share of influence (%)", "สัดส่วนอิทธิพล (%)"), gridcolor="rgba(255,255,255,.06)"),
            legend=dict(orientation="h", y=-0.2, x=0),
        )
        st.plotly_chart(fig, width="stretch")

    lb = metrics.get("test_leaderboard", {})
    if lb:
        with st.expander(tr("Leaderboard · every model on all 100 cameras", "ตารางคะแนน · ทุกโมเดล ทั้ง 100 กล้อง")):
            model_names = MODEL_DISPLAY_NAMES_TH if get_lang() == "th" else MODEL_DISPLAY_NAMES_EN
            lb_rows = [
                {
                    tr("Model", "โมเดล"): model_names.get(k, k),
                    "MAE": round(float(v["mae"]), 2),
                    "RMSE": round(float(v["rmse"]), 2),
                    "R²": round(float(v["r2"]), 4),
                    tr("Better than naive (%)", "ดีกว่า naive (%)"): round(float(v["mae_improvement_vs_naive_pct"]), 1),
                }
                for k, v in lb.items()
            ]
            st.dataframe(pd.DataFrame(lb_rows).sort_values("RMSE"), width="stretch", hide_index=True)


# =========================================================================
# Page entry points
# =========================================================================
def render_rain_whatif(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle) -> None:  # noqa: ANN001
    page_header(
        tr("Rain what-if", "จำลองพื้นที่ฝนตก"),
        tr("Circle where it rains on the map, pick a time and how hard — see how much worse traffic gets 30 minutes ahead.",
           "วงพื้นที่ที่ฝนตกบนแผนที่ เลือกเวลาและความแรงของฝน แล้วดูว่าอีก 30 นาทีกล้องในพื้นที่นั้นจะติดเพิ่มเท่าไหร่"),
    )
    _render_whatif(meta_df, t4, t5, booster_bundle)


def render_rain_air_risk(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle) -> None:  # noqa: ANN001
    page_header(
        tr("Rain & air risk", "ความเสี่ยงของฝนและฝุ่น"),
        tr("Which locations suffer most when it rains, and when big vehicles push up air pollution.",
           "จุดไหนแย่ที่สุดเมื่อฝนตก และช่วงไหนรถใหญ่ทำให้มลพิษอากาศสูงขึ้น"),
    )
    _render_risk(meta_df, vc_df, ext_df, t4)


def render_model_accuracy(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle, future_bundle=None) -> None:  # noqa: ANN001
    page_header(
        tr("Model accuracy", "ความแม่นยำของโมเดล"),
        tr("Tested on two days the AI never saw (30–31 Aug).", "ทดสอบกับ 2 วันที่ AI ไม่เคยเห็นมาก่อน (30–31 ส.ค.)"),
    )
    _benchmarks(t5, future_bundle)
    _render_accuracy(meta_df, manifest_df, vc_df, analytics_df, t5)
