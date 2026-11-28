"""Traffic pages: observed 7-day CCTV explorer (+ held-out 30-min AI check) and trip planner."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    resolve_frame_image_path,
    resolve_median_bg_path,
)
from i18n import get_lang, pick, status_label, tr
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
    return f"{cor_key} ({cam_counts.get(cor_key, 0)})"


def _render_model_card(t5: dict[str, Any], fut_schema: dict[str, Any]) -> None:
    ens = t5.get("metrics", {}).get("test_leaderboard", {}).get("ensemble_weighted", {})
    ew = t5.get("metrics", {}).get("early_warning_classification", {})
    ens_ew = ew.get("ensemble_calibrated") or ew.get("ensemble_weighted", {})
    roc_auc = ens_ew.get("gridlock_75_roc_auc", 0.0)
    cal_f1 = ens_ew.get("gridlock_75_f1", 0.0)
    n_f1 = int(t5.get("metrics", {}).get("dataset_summary", {}).get("n_features", 0) or 0)
    n_f2 = int(fut_schema.get("lodo_cv_metrics", {}).get("n_features", len(fut_schema.get("feature_columns", []))))
    fut_cv = fut_schema.get("lodo_cv_metrics", {})
    fut_m = fut_cv.get("lgbm_vs_smooth", {})
    fut_base = fut_cv.get("baseline_vs_smooth", {})
    p80_cov = fut_cv.get("p80_empirical_coverage", 0.80)
    peak_cal = fut_cv.get("peak_calibration_wk17", {})

    col_dim = " "
    col_m1 = tr("30-min nowcast", "พยากรณ์ 30 นาที")
    col_m2 = tr("Scenario planner", "จำลองสถานการณ์")

    card_df = pd.DataFrame(
        [
            {
                col_dim: tr("Role", "หน้าที่"),
                col_m1: tr("Live traffic at t0 → mean CI over t+10..t+30", "ข้อมูลรถ ณ t0 → CI เฉลี่ย t+10..t+30"),
                col_m2: tr("Full-day 06:00–21:00 profile by day type and rain", "โปรไฟล์ 06:00–21:00 ตามประเภทวันและฝน"),
            },
            {
                col_dim: tr("Features", "ฟีเจอร์"),
                col_m1: tr(f"{n_f1} real-time (lags, spatial graph, API rain, optical)", f"{n_f1} real-time (lags, spatial graph, ฝน API, optical)"),
                col_m2: tr(f"{n_f2} exogenous (location, calendar, rain, monotone)", f"{n_f2} exogenous (ทำเล, วัน/เวลา, ฝน, monotone)"),
            },
            {
                col_dim: tr("Split", "การแบ่งข้อมูล"),
                col_m1: tr("Chronological: train Aug 25–29 → test Aug 30–31", "ตามเวลา: train 25–29 ส.ค. → test 30–31 ส.ค."),
                col_m2: tr("7-day leave-one-day-out CV (60,029 rows) + holdout", "7-day leave-one-day-out CV (60,029 แถว) + holdout"),
            },
            {
                col_dim: tr("Performance", "ความแม่นยำ"),
                col_m1: (
                    f"R² = {ens.get('r2', 0.0):.4f} · MAE = {ens.get('mae', 0.0):.2f} · "
                    f"ROC-AUC = {roc_auc:.4f} · F1 = {cal_f1:.3f} · +{ens.get('mae_improvement_vs_naive_pct', 0.0):.1f}% vs naive"
                ),
                col_m2: (
                    f"LODO R² = {fut_m.get('r2', 0.0):.4f} · MAE = {fut_m.get('mae', 0.0):.2f} · "
                    f"{tr('baseline', 'baseline')} R² {fut_base.get('r2', 0.0):.4f} · P80 = {p80_cov*100:.1f}% · r17 = {peak_cal.get('wk17_cam_mean_corr', 0.98):.2f}"
                ),
            },
        ]
    )
    st.dataframe(card_df, width="stretch", hide_index=True)


def _render_observed_7day_explorer(
    meta_scoped: pd.DataFrame,
    manifest_df: pd.DataFrame,
    df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
    cam_name_en: dict[int, str],
    cam_name_th: dict[int, str],
    flood_map: dict[int, float],
) -> None:
    corridor_order_df = t4.get("corridor_camera_order", pd.DataFrame())
    preds_df: pd.DataFrame = t5.get("predictions", pd.DataFrame())

    cor_keys, cor_counts = _build_corridor_keys(meta_scoped, all_first=True)
    avail_dates = sorted(manifest_df["date"].astype(str).unique().tolist())
    default_date_idx = len(avail_dates) - 1 if avail_dates else 0
    test_dates = ("2026-08-30", "2026-08-31")

    with st.container(border=True):
        c_dt, c_tm, c_cor = st.columns([1.05, 1.45, 1.35])
        date_labels = {
            d: f"{d} · {tr('test', 'ทดสอบ')}" if d in test_dates else f"{d} · {tr('train', 'เทรน')}"
            for d in avail_dates
        }
        sel_date = pick(
            c_dt.selectbox,
            tr("Date", "วันที่"),
            avail_dates,
            index=default_date_idx,
            format_func=lambda d: date_labels.get(d, str(d)),
            key="t1_obs_date",
        )
        man_day = manifest_df[manifest_df["date"].astype(str) == sel_date].copy()
        man_day["time_slot"] = pd.to_datetime(man_day["timestamp"]).dt.floor("10min")
        slots = sorted(man_day["time_slot"].unique().tolist())
        slot_labels = [pd.Timestamp(s).strftime("%H:%M") for s in slots]
        def_slot_idx = slot_labels.index("17:30") if "17:30" in slot_labels else len(slot_labels) // 2
        sel_slot_lbl = c_tm.select_slider(
            tr("Time", "เวลา"),
            options=slot_labels,
            value=slot_labels[def_slot_idx],
            key="t1_obs_slot",
        )
        sel_slot = pd.Timestamp(slots[slot_labels.index(sel_slot_lbl)])
        cor_opt_labels = {k: _format_corridor_option(k, cor_counts) for k in cor_keys}
        corridor_key = pick(
            c_cor.selectbox,
            tr("Corridor", "ถนน / โซน"),
            cor_keys,
            index=0,
            format_func=lambda k: cor_opt_labels.get(k, str(k)),
            key="t1_obs_corridor",
        )

        with st.popover(tr("Map options", "ตัวเลือกแผนที่"), icon=":material/tune:"):
            show_rain = st.toggle(tr("Show rain", "แสดงจุดฝนตก"), value=True, key="t1_obs_show_rain")
            show_faulty = st.toggle(tr("Show faulty cameras", "แสดงกล้องเสีย"), value=True, key="t1_obs_show_faulty")
            map_style = pick(
            st.selectbox,
            tr("Basemap", "แผนที่ฐาน"),
            ["carto-darkmatter", "open-street-map"],
            index=0,
            format_func=lambda m: tr("Light map", "แผนที่สว่าง") if m == "open-street-map" else tr("Dark map", "แผนที่มืด"),
            key="t1_obs_mapstyle",
        )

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
                    "cam_id",
                    "congestion_index",
                    "congestion_index_smooth",
                    "pcu_score",
                    "pcu_norm",
                    "composite_density",
                    "road_occupancy_ratio",
                    "foreground_ratio",
                    "total_vehicle_count",
                    "car_count",
                    "motorcycle_count",
                    "bus_count",
                    "truck_count",
                    "filtered_static_boxes",
                    "low_visibility_flag",
                    "visual_rain_flag",
                    "wet_road_flag",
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

    k1, k2, k3 = st.columns(3)
    if not valid_rows.empty:
        mean_ci = round(float(valid_rows["congestion_index"].mean()))
        tot_veh = int(valid_rows["total_vehicle_count"].sum())
        k1.metric(
            tr("Traffic now", "รถติดตอนนี้"),
            f"{mean_ci} / 100",
            tr(f"{tot_veh:,} vehicles · {len(valid_rows)} cams", f"{tot_veh:,} คัน · {len(valid_rows)} กล้อง"),
            delta_color="off",
            delta_arrow="off", border=True
        )
    else:
        k1.metric(
            tr("Traffic now", "รถติดตอนนี้"),
            "—",
            tr(f"No valid frames at {sel_slot_lbl}", f"ไม่มีภาพใช้งานได้ช่วง {sel_slot_lbl}"),
            delta_color="off",
            delta_arrow="off", border=True
        )

    k2.metric(
        tr("Raining", "ฝนตก"),
        tr(f"{len(rain_rows)} cams", f"{len(rain_rows)} กล้อง"),
        tr(f"+{len(wet_only_rows)} wet road", f"ถนนเปียก +{len(wet_only_rows)}")
        if len(wet_only_rows) > 0
        else tr("From camera frames", "จากภาพกล้อง"),
        delta_color="off",
        delta_arrow="off", border=True
    )

    if len(faulty_rows) > 0:
        top_issues = faulty_rows["issue_label"].value_counts().head(2).to_dict()
        iss_txt = ", ".join(f"{k} {v}" for k, v in top_issues.items())
        k3.metric(
            tr("Faulty cameras", "กล้องเสีย"),
            tr(f"{len(faulty_rows)} cams", f"{len(faulty_rows)} กล้อง"),
            iss_txt,
            delta_color="off",
            delta_arrow="off", border=True
        )
    else:
        k3.metric(
            tr("Faulty cameras", "กล้องเสีย"),
            "0",
            tr(f"All {len(snap_df)} healthy", f"ปกติครบ {len(snap_df)} กล้อง"),
            delta_color="off",
            delta_arrow="off", border=True
        )

    col_map, col_cam = st.columns([1.45, 1.15])
    with col_map:
        st.caption(tr(f"Observed only · {sel_date} {sel_slot_lbl}", f"ข้อมูลจริงเท่านั้น · {sel_date} {sel_slot_lbl}"))
        fig_obs = go.Figure()
        if show_rain and not rain_rows.empty:
            fig_obs.add_trace(
                go.Scattermap(
                    lat=rain_rows["lat"],
                    lon=rain_rows["lon"],
                    mode="markers",
                    marker=dict(size=24, color="#38bdf8", opacity=0.42),
                    name=tr(f"Rain ({len(rain_rows)})", f"ฝนตก ({len(rain_rows)})"),
                    hoverinfo="skip",
                )
            )
        if not valid_rows.empty:
            v_cols = [ci_to_traffic_color(float(v)) for v in valid_rows["congestion_index"]]
            v_sizes = [_ci_marker_size(float(v)) for v in valid_rows["congestion_index"]]
            v_texts = []
            for r in valid_rows.itertuples():
                wx_str = tr("Rain", "ฝนตก") if r.is_rain else (tr("Wet road", "ถนนเปียก") if r.is_wet_only else tr("Dry", "แห้ง"))
                v_texts.append(
                    f"<b>Cam {int(r.cam_id)}: {r.location_en}</b><br>"
                    + (f"{r.location_th}<br>" if get_lang() == "th" else "")
                    + tr(
                        f"CI <b>{round(float(r.congestion_index))}</b> · {ci_badge(float(r.congestion_index))}<br>"
                        f"{int(r.total_vehicle_count)} vehicles (cars {int(r.car_count)}, moto {int(r.motorcycle_count)})<br>"
                        f"{wx_str}",
                        f"CI <b>{round(float(r.congestion_index))}</b> · {ci_badge(float(r.congestion_index))}<br>"
                        f"{int(r.total_vehicle_count)} คัน (เก๋ง {int(r.car_count)}, มอไซค์ {int(r.motorcycle_count)})<br>"
                        f"{wx_str}",
                    )
                )
            fig_obs.add_trace(
                go.Scattermap(
                    lat=valid_rows["lat"],
                    lon=valid_rows["lon"],
                    mode="markers",
                    marker=dict(size=v_sizes, color=v_cols, opacity=0.92),
                    text=v_texts,
                    hoverinfo="text",
                    name=tr(f"Cameras ({len(valid_rows)})", f"กล้องปกติ ({len(valid_rows)})"),
                )
            )
        if show_faulty and not faulty_rows.empty:
            fig_obs.add_trace(
                go.Scattermap(
                    lat=faulty_rows["lat"],
                    lon=faulty_rows["lon"],
                    mode="markers",
                    marker=dict(size=14, color="#a855f7", opacity=0.92),
                    text=[
                        f"<b>Cam {int(r.cam_id)}: {r.location_en}</b><br>{r.issue_label}"
                        for r in faulty_rows.itertuples()
                    ],
                    hoverinfo="text",
                    name=tr(f"Faulty ({len(faulty_rows)})", f"กล้องเสีย ({len(faulty_rows)})"),
                )
            )

        if corridor_key == "ALL" or snap_df.empty:
            c_lat, c_lon, zoom_lvl = 13.7563, 100.532, 11.3
        else:
            c_lat = float(0.5 * (snap_df["lat"].min() + snap_df["lat"].max()))
            c_lon = float(0.5 * (snap_df["lon"].min() + snap_df["lon"].max()))
            span = max(float(snap_df["lat"].max() - snap_df["lat"].min()), float(snap_df["lon"].max() - snap_df["lon"].min()), 0.015)
            zoom_lvl = float(max(12.0, min(13.5, 13.1 - 12.0 * span)))

        fig_obs.update_layout(
            map=dict(style=map_style, center=dict(lat=c_lat, lon=c_lon), zoom=zoom_lvl),
            height=600,
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(orientation="h", y=0.99, x=0.01, bgcolor="rgba(17,20,24,0.72)", font=dict(color="#ffffff")),
        )
        st.plotly_chart(fig_obs, width="stretch")

    with col_cam:
        cam_filter_map = {
            "all": tr("All", "ทั้งหมด"),
            "heavy": tr("Heavy 65+", "ติดหนัก 65+"),
            "rain": tr("Rain", "ฝนตก"),
            "faulty": tr("Faulty", "กล้องเสีย"),
        }
        cam_filter = pick(
            st.segmented_control,
            tr("Filter", "กรอง"),
            ["all", "heavy", "rain", "faulty"],
            index=0,
            format_func=lambda k: cam_filter_map[k],
            key="t1_cam_filter",
            label_visibility="collapsed",
        ) or "all"
        if cam_filter == "heavy":
            cand_df = valid_rows[valid_rows["congestion_index"] >= 65.0]
        elif cam_filter == "rain":
            cand_df = rain_rows
        elif cam_filter == "faulty":
            cand_df = faulty_rows
        else:
            cand_df = snap_df

        if cand_df.empty:
            st.caption(
                tr(
                    f"No “{cam_filter_map[cam_filter]}” cameras now — showing all.",
                    f"ไม่มีกล้อง “{cam_filter_map[cam_filter]}” ตอนนี้ — แสดงทั้งหมด",
                )
            )
            cand_df = snap_df

        cand_sorted = cand_df.sort_values(["is_valid_obs", "congestion_index"], ascending=[False, False], na_position="last")
        cam_options = cand_sorted["cam_id"].astype(int).tolist()
        snap_idx = snap_df.set_index("cam_id")

        cam_opt_labels: dict[int, str] = {}
        cur_lang = get_lang()
        for cid in cam_options:
            r = snap_idx.loc[cid]
            loc = str(r["location_th"] if (cur_lang == "th" and pd.notna(r.get("location_th"))) else r["location_en"])[:26]
            if bool(r["is_valid_obs"]):
                rain_tag = " 🌧️" if bool(r["is_rain"]) else ""
                cam_opt_labels[cid] = f"C{cid} · CI {round(float(r['congestion_index']))}{rain_tag} · {loc}"
            else:
                cam_opt_labels[cid] = f"C{cid} · ⚠️ {r['issue_label']} · {loc}"

        img_mode_labels = {
            "annotated_best": tr("Boxes", "กรอบรถ"),
            "raw": tr("Raw", "ภาพดิบ"),
        }
        c_sel, c_mode = st.columns([2.1, 1.0], vertical_alignment="bottom")
        sel_cam = pick(
            c_sel.selectbox,
            tr("Camera", "กล้อง"),
            cam_options,
            index=0,
            format_func=lambda cid: cam_opt_labels.get(cid, f"C{cid}"),
            key="t1_obs_cam",
        )
        img_mode = pick(
            c_mode.segmented_control,
            tr("View", "ภาพ"),
            ["annotated_best", "raw"],
            format_func=lambda m: img_mode_labels[m],
            key="t1_obs_img_mode",
            label_visibility="collapsed",
        )
        sel_row = snap_idx.loc[sel_cam]
        cam_title_name = cam_name_th.get(sel_cam, cam_name_en.get(sel_cam, "")) if get_lang() == "th" else cam_name_en.get(sel_cam, "")

        # Card 1: Real Observed Frame
        with st.container(border=True):
            if bool(sel_row["is_valid_obs"]):
                ci_now = float(sel_row["congestion_index"])
                h_l, h_r = st.columns([3, 1], vertical_alignment="center")
                h_l.markdown(f"#### Cam {sel_cam}\n{cam_title_name}")
                h_r.metric("CI", f"{ci_now:.0f}", ci_badge(ci_now), delta_color="off", delta_arrow="off")
                p0, _ = resolve_frame_image_path(sel_cam, sel_row.get("clean_filename"), sel_row.get("clean_rel_path"), mode=img_mode)
                if p0 is not None:
                    st.image(load_display_frame_image(p0), width="stretch")
                with st.expander(tr("Frame details", "รายละเอียดภาพ")):
                    render_frame_telemetry_header(
                        sel_row,
                        ts_label=str(sel_row.get("timestamp", sel_slot))[:16],
                        badge_text=ci_badge(ci_now),
                    )
            else:
                st.markdown(f"#### Cam {sel_cam}\n{cam_title_name}")
                st.warning(tr(f"Camera fault: {sel_row['issue_label']}", f"กล้องเสีย: {sel_row['issue_label']}"))
                bg_p = resolve_median_bg_path(sel_cam, is_night=bool(sel_slot.hour >= 18))
                if bg_p is not None:
                    st.image(str(bg_p), caption=tr("Empty-road reference", "ภาพถนนว่างอ้างอิง"), width="stretch")

        # Card 2: Strictly Separated AI Next-30m Average Box (Held-Out Test Only)
        with st.container(border=True):
            st.markdown(tr("#### AI forecast\nMean CI over the next 30 minutes", "#### AI พยากรณ์\nCI เฉลี่ยใน 30 นาทีข้างหน้า"))
            t30_ts = sel_slot + pd.Timedelta(minutes=30)

            if sel_date not in test_dates:
                st.caption(
                    tr(
                        "Hidden on training days (Aug 25–29) to avoid leakage. Pick Aug 30 or 31 to compare with actuals.",
                        "ซ่อนในวันเทรน (25–29 ส.ค.) เพื่อกัน data leakage · เลือก 30 หรือ 31 ส.ค. เพื่อเทียบกับค่าจริง",
                    )
                )
            else:
                ai_pred_val: float | None = None
                actual_t30_val: float | None = None
                t0_ref = sel_slot
                t30_ref = t30_ts
                state_t0_val: float | None = None
                if not preds_df.empty:
                    hit_p = preds_df[(preds_df["cam_id"] == sel_cam) & ((preds_df["timestamp"] - sel_slot).abs() <= pd.Timedelta(minutes=6))]
                    if not hit_p.empty:
                        pr = hit_p.iloc[0]
                        ai_pred_val = float(pr["y_pred_ensemble"])
                        actual_t30_val = float(pr["y_true"])
                        t0_ref = pd.Timestamp(pr["timestamp"])
                        if "target_timestamp" in pr.index and pd.notna(pr["target_timestamp"]):
                            t30_ref = pd.Timestamp(pr["target_timestamp"])
                        if "congestion_state_t0" in pr.index and pd.notna(pr["congestion_state_t0"]):
                            state_t0_val = float(pr["congestion_state_t0"])

                if ai_pred_val is not None and actual_t30_val is not None and bool(sel_row["is_valid_obs"]):
                    if state_t0_val is not None:
                        now_sm = state_t0_val
                    elif pd.notna(sel_row.get("congestion_index_smooth")):
                        now_sm = float(sel_row["congestion_index_smooth"])
                    else:
                        now_sm = float(sel_row["congestion_index"])
                    ai_i = round(ai_pred_val)
                    now_i = round(now_sm)
                    act_i = round(actual_t30_val)
                    diff_v = ai_i - act_i
                    m1, m2, m3 = st.columns(3)
                    m1.metric(tr("Now · past 30 min", "ตอนนี้ · 30 นาทีที่ผ่านมา"), now_i)
                    m2.metric(
                        tr("AI forecast", "AI พยากรณ์"),
                        ai_i,
                        tr(f"{ai_i - now_i:+d} vs now", f"{ai_i - now_i:+d} จากตอนนี้"),
                        delta_color="inverse",
                    )
                    m3.metric(
                        tr("Actual", "ค่าจริง"),
                        act_i,
                        tr(f"error {diff_v:+d}", f"ต่าง {diff_v:+d}"),
                        delta_color="off",
                        delta_arrow="off",
                    )

                    if abs(diff_v) <= 6:
                        st.success(tr(f"Accurate · off by {abs(diff_v)}", f"แม่นยำ · ต่าง {abs(diff_v)}"))
                    elif abs(diff_v) <= 12:
                        st.info(tr(f"Close · off by {abs(diff_v)}", f"ใกล้เคียง · ต่าง {abs(diff_v)}"))
                    else:
                        st.warning(tr(f"Off by {abs(diff_v)} points", f"คลาดเคลื่อน {abs(diff_v)} คะแนน"))

                    bd_txt = format_forward_30m_breakdown(sel_cam, t0_ref, df)
                    if bd_txt:
                        st.caption(bd_txt)

                    man_cam = manifest_df[(manifest_df["cam_id"] == sel_cam) & (manifest_df["date"].astype(str) == sel_date)].sort_values("timestamp")
                    fut_man = man_cam[(man_cam["timestamp"] - t30_ref).abs() <= pd.Timedelta(minutes=6)]
                    if not fut_man.empty:
                        p30, _ = resolve_frame_image_path(sel_cam, fut_man.iloc[0].get("clean_filename"), fut_man.iloc[0].get("clean_rel_path"), mode=img_mode)
                        if p30 is not None:
                            fut_val = val_day[(val_day["cam_id"] == sel_cam) & ((val_day["timestamp"] - t30_ref).abs() <= pd.Timedelta(minutes=6))]
                            fut_meta = fut_man.iloc[0].to_dict()
                            if not fut_val.empty:
                                for k, v in fut_val.iloc[0].to_dict().items():
                                    if pd.notna(v):
                                        fut_meta[k] = v
                            exp_lbl = tr(
                                f"Frame at +30 min · {str(fut_man.iloc[0]['timestamp'])[11:16]}",
                                f"ภาพที่ +30 นาที · {str(fut_man.iloc[0]['timestamp'])[11:16]}",
                            )
                            with st.expander(exp_lbl):
                                if "congestion_index" in fut_meta:
                                    render_frame_telemetry_header(
                                        fut_meta,
                                        ts_label=f"+30m · {str(fut_man.iloc[0]['timestamp'])[:16]}",
                                        badge_text=ci_badge(float(fut_meta["congestion_index"])),
                                    )
                                st.image(load_display_frame_image(p30), width="stretch")
                                st.caption(
                                    tr(
                                        "Single frame at +30 min. “Actual” averages t+10, t+20 and t+30.",
                                        "ภาพเดี่ยวที่ +30 นาที · “ค่าจริง” เฉลี่ยจาก t+10, t+20 และ t+30",
                                    )
                                )
                else:
                    st.caption(
                        tr(
                            "No forecast here (camera fault at t0 / +30 min, or after 20:30).",
                            "ไม่มีผลพยากรณ์ช่วงนี้ (กล้องเสียที่ t0 / +30 นาที หรือหลัง 20:30)",
                        )
                    )

    exp_tbl_lbl = tr(
        f"Details at {sel_slot_lbl} · {len(faulty_rows)} faulty · {len(rain_rows)} raining · by corridor",
        f"รายละเอียด {sel_slot_lbl} · เสีย {len(faulty_rows)} · ฝนตก {len(rain_rows)} · รายถนน",
    )
    with st.expander(exp_tbl_lbl):
        loc_col = "location_th" if get_lang() == "th" else "location_en"
        t_left, t_right = st.columns(2)
        with t_left:
            st.markdown(tr(f"**Faulty** ({len(faulty_rows)})", f"**กล้องเสีย** ({len(faulty_rows)})"))
            if not faulty_rows.empty:
                st.dataframe(
                    faulty_rows[["cam_id", loc_col, "district", "issue_label"]].rename(
                        columns={
                            "cam_id": tr("Cam", "กล้อง"),
                            loc_col: tr("Intersection", "แยก"),
                            "district": tr("District", "เขต"),
                            "issue_label": tr("Issue", "อาการ"),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption(tr("None", "ไม่มี"))
        with t_right:
            st.markdown(tr(f"**Raining** ({len(rain_rows)})", f"**ฝนตก** ({len(rain_rows)})"))
            if not rain_rows.empty:
                r_disp = rain_rows[["cam_id", loc_col, "congestion_index", "total_vehicle_count"]].sort_values("congestion_index", ascending=False).copy()
                r_disp["congestion_index"] = r_disp["congestion_index"].round().astype(int)
                st.dataframe(
                    r_disp.rename(
                        columns={
                            "cam_id": tr("Cam", "กล้อง"),
                            loc_col: tr("Intersection", "แยก"),
                            "congestion_index": "CI",
                            "total_vehicle_count": tr("Vehicles", "รถ (คัน)"),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption(tr("None", "ไม่มี"))

        if not valid_rows.empty:
            st.markdown(tr("**By corridor**", "**รายถนน**"))
            obs_ci_map = valid_rows.set_index("cam_id")["congestion_index"].to_dict()
            cor_board = compute_corridor_summary(
                scope_meta, obs_ci_map, obs_ci_map, flood_map, corridor_order_df=corridor_order_df
            )
            if not cor_board.empty:
                cor_board["mean_ci_int"] = cor_board["mean_ci"].round().astype(int)
                cor_board["status"] = cor_board["mean_ci"].map(lambda v: ci_badge(float(v)))
                st.dataframe(
                    cor_board[["corridor", "status", "mean_ci_int", "top_jam_name", "gridlock_cams"]].rename(
                        columns={
                            "corridor": tr("Corridor / Zone", "ถนน / โซน"),
                            "status": tr("Status", "สถานะ"),
                            "mean_ci_int": tr("Mean CI", "CI เฉลี่ย"),
                            "top_jam_name": tr("Top Bottleneck", "แยกติดสุด"),
                            "gridlock_cams": tr("Gridlock (75+)", "วิกฤต (75+)"),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )


def _render_trip_advisor(
    meta_scoped: pd.DataFrame,
    corridor_order_df: pd.DataFrame,
    cam_name_en: dict[int, str],
    flood_map: dict[int, float],
    future_bundle: tuple[Any, Any, dict[str, Any]],
    t5: dict[str, Any],
) -> None:
    del corridor_order_df
    fut_booster, fut_p80, fut_schema = future_bundle
    if fut_booster is None or not fut_schema:
        st.error(tr("Planner model not found (`models/lgbm_future_planner.txt`).", "ไม่พบโมเดล (`models/lgbm_future_planner.txt`)"))
        return

    cor_keys, cor_counts = _build_corridor_keys(meta_scoped, all_first=False)
    def_cor_idx = next((i for i, k in enumerate(cor_keys) if "Ratchadaphisek" in k), 0)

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
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.15, 1.15])
        corridor_key = pick(
            c1.selectbox,
            tr("Corridor", "เส้นทาง"),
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

    cor_cams = meta_scoped["cam_id"].astype(int).tolist() if corridor_key == "ALL" else meta_scoped.loc[meta_scoped["corridor"] == corridor_key, "cam_id"].astype(int).tolist()
    rep_date, is_hol = ADVISOR_DAY_PRESETS[sel_day_key]
    sim_rain = ADVISOR_RAIN_LEVELS[sel_rain_key]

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
        tr(f"CI {round(float(best_row['mean_ci']))} · {pct_better:.0f}% below peak", f"CI {round(float(best_row['mean_ci']))} · ต่ำกว่าพีค {pct_better:.0f}%"),
        delta_color="off",
        delta_arrow="off", border=True
    )
    d2.metric(
        tr("Avoid (in rain)", "ควรเลี่ยง (ฝนตก)"),
        tr(f"{worst_row['time_label']}", f"{worst_row['time_label']} น."),
        f"CI {round(float(worst_row['mean_ci']))} · P80 {round(float(worst_row['mean_p80']))}",
        delta_color="off",
        delta_arrow="off", border=True
    )
    d3.metric(
        tr("Top rain-risk junction", "แยกเสี่ยงสุดเมื่อฝนตก"),
        f"Cam {top_rain_cam}",
        tr(f"{cam_name_en.get(top_rain_cam, '')[:22]} · {top_rain_delta:+.0f} CI · {int(flood_map.get(top_rain_cam,0))} floods", f"{cam_name_en.get(top_rain_cam, '')[:22]} · {top_rain_delta:+.0f} CI · น้ำท่วม {int(flood_map.get(top_rain_cam,0))}"),
        delta_color="off",
        delta_arrow="off", border=True
    )

    fig_adv = go.Figure()
    fig_adv.add_trace(
        go.Scatter(
            x=prof_dry["time_label"], y=prof_dry["mean_ci"], mode="lines",
            name=tr("Dry", "ไม่มีฝน"), line=dict(color="#38bdf8", width=3),
            hovertemplate=tr("Time %{x}<br>Dry: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>ถนนแห้ง: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=prof_rain["time_label"], y=prof_rain["mean_ci"], mode="lines",
            name=tr(f"Rain {sim_rain:.0f} mm/h", f"ฝน {sim_rain:.0f} mm/h"), line=dict(color="#f97316", width=3),
            hovertemplate=tr("Time %{x}<br>Rain: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>ฝนตก: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=prof_rain["time_label"], y=prof_rain["mean_p80"], mode="lines",
            name=tr("Peak risk (P80)", "ความเสี่ยงพีค (P80)"), line=dict(color="#ef4444", width=1.8, dash="dash"),
            hovertemplate=tr("Time %{x}<br>Peak P80: %{y:.0f}/100<extra></extra>", "เวลา %{x}<br>Peak P80: %{y:.0f}/100<extra></extra>"),
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=[best_row["time_label"]], y=[best_row["mean_ci"]],
            mode="markers+text", text=[tr("Best", "ดีสุด")], textposition="bottom center",
            marker=dict(size=12, color="#10b981"), showlegend=False,
        )
    )
    fig_adv.add_trace(
        go.Scatter(
            x=[worst_row["time_label"]], y=[worst_row["mean_ci"]],
            mode="markers+text", text=[tr("Avoid", "เลี่ยง")], textposition="top center",
            marker=dict(size=12, color="#ef4444"), showlegend=False,
        )
    )
    fig_adv.add_hline(y=75, line_dash="dot", line_color="#ef4444", annotation_text=tr("Gridlock 75", "ติดหนัก 75"))
    fig_adv.update_layout(
        height=340, margin=dict(l=10, r=10, t=20, b=10),
        yaxis_range=[0, 102], yaxis_title=tr("Predicted CI", "CI คาดการณ์"), xaxis=dict(tickangle=0, nticks=16),
        legend=dict(orientation="h", y=1.14),
    )
    st.plotly_chart(fig_adv, width="stretch")

    top5_p = peak_cams.sort_values("pred_ci", ascending=False).head(5)
    t5_rows = [
        {
            tr("Junction", "แยก"): f"C{int(cid)} · {cam_name_en.get(int(cid), '')[:26]}",
            tr("Dry CI", "CI ไม่มีฝน"): round(float(r.pred_dry_ci)),
            tr("Rain CI", "CI ฝนตก"): round(float(r.pred_ci)),
            tr("Floods (6 mo)", "น้ำท่วม (6 ด.)"): int(r.flood_6m),
        }
        for cid, r in top5_p.iterrows()
    ]
    with st.expander(tr(f"Top 5 bottlenecks at {peak_hr_str}", f"5 แยกที่ติดสุดช่วง {peak_hr_str} น.")):
        st.dataframe(pd.DataFrame(t5_rows), width="stretch", hide_index=True)

    with st.expander(tr("Model card", "ข้อมูลโมเดล")):
        _render_model_card(t5, fut_schema)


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
        tr("Live map", "แผนที่สด"),
        tr(
            "Observed traffic, rain and camera faults across 7 days, with the AI's 30-minute forecast on test days.",
            "รถติด ฝน และกล้องเสียจากข้อมูลจริง 7 วัน พร้อมผลพยากรณ์ AI 30 นาทีในวันทดสอบ",
        ),
    )
    ci_legend()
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
