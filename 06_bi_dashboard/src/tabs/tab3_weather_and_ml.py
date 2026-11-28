"""Rain & AI pages: what-if simulator, rain / air-quality risk, and model accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

from data_loader import (
    resolve_frame_image_path,
    run_what_if_forecast,
)
from i18n import get_lang, pick, pick_many, tr
from ui_helpers import (
    SEQUENTIAL_SCALE,
    ci_badge,
    format_forward_30m_breakdown,
    load_display_frame_image,
    lookup_frame_metrics,
    page_header,
    render_frame_telemetry_header,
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
    "projected_state_t30_ewm": "Projected State (+30m EWM Anchor)",
    "cam_id_cat": "Intersection / Camera ID",
    "hist_cam_bin_t0": "Camera Historical Profile at t0",
    "projected_state_t30": "Projected State (+30m Roll60 Anchor)",
    "cos_time": "Time of Day (cos)",
    "sin_time": "Time of Day (sin)",
    "day_of_week": "Day of Week (Mon–Sun)",
    "hist_cam_std": "Camera Historical Volatility",
    "hist_cam_expected_delta_30m": "Typical 30m Curve Delta",
    "nbr_idw_congestion_5km_t0": "Nearby Traffic (5 km IDW)",
    "minute_of_day": "Minute of Day",
    "pcu_t0": "Observed PCU Count at t0",
    "congestion_ewm_60m": "Trailing 60m EWM Congestion",
    "hist_city_bin_t30": "City Historical Mean at t+30m",
    "foreground_ratio_t0": "Road Foreground Ratio at t0",
    "nbr_idw_congestion_2km_t0": "Nearby Traffic (2 km IDW)",
    "congestion_ewm_30m": "Trailing 30m EWM Congestion",
    "rain_mm": "Hourly API Rain (mm)",
    "rain_mm_roll3h_sum": "Rolling 3h Rain Sum",
    "api_rain_x_flood_prior": "API Rain × 6m Flood History",
}

SHAP_DISPLAY_NAMES_TH: dict[str, str] = {
    "projected_state_t30_ewm": "แนวโน้มรถติดอีก 30 นาที",
    "cam_id_cat": "ทำเล/รหัสแยก",
    "hist_cam_bin_t0": "สถิติเดิมแยกนี้ ณ เวลานี้",
    "projected_state_t30": "แนวโน้มฐาน (+30m Roll60)",
    "cos_time": "ช่วงเวลาของวัน (cos)",
    "sin_time": "ช่วงเวลาของวัน (sin)",
    "day_of_week": "วันในสัปดาห์ (จ.–อา.)",
    "hist_cam_std": "ความแกว่งปกติของแยกนี้",
    "hist_cam_expected_delta_30m": "แนวโน้มขึ้น-ลงปกติใน 30 นาที",
    "nbr_idw_congestion_5km_t0": "รถติดรอบข้างรัศมี 5 กม.",
    "minute_of_day": "นาทีของวัน",
    "pcu_t0": "ปริมาณรถ PCU ปัจจุบัน",
    "congestion_ewm_60m": "รถติดเฉลี่ย 60 นาทีล่าสุด",
    "hist_city_bin_t30": "สภาพรถติดทั้งเมืองตอน t+30m",
    "foreground_ratio_t0": "ความหนาแน่นวัตถุบนถนน",
    "nbr_idw_congestion_2km_t0": "รถติดรอบข้างรัศมี 2 กม.",
    "congestion_ewm_30m": "รถติดเฉลี่ย 30 นาทีล่าสุด",
    "rain_mm": "ปริมาณฝน API รายชั่วโมง",
    "rain_mm_roll3h_sum": "ฝนสะสม 3 ชม.",
    "api_rain_x_flood_prior": "ฝน × ประวัติน้ำท่วมแยก",
}

RAIN_PRESET_VALUES: dict[str, tuple[float, float]] = {
    "dry": (0.0, 48.0),
    "light": (5.0, 48.0),
    "heavy": (15.0, 48.0),
    "storm": (30.0, 48.0),
}


def _render(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
    booster_bundle: tuple[Any, dict[str, Any]],
    view: str,
) -> None:
    preds_df: pd.DataFrame = t5.get("predictions", pd.DataFrame())
    metrics: dict[str, Any] = t5.get("metrics", {})
    shap_df: pd.DataFrame = t5.get("shap", pd.DataFrame())
    test_feats: pd.DataFrame = t5.get("test_features", pd.DataFrame())
    rain_rank_df: pd.DataFrame = t4.get("rain_resilience_ranking", pd.DataFrame())
    booster, schema = booster_bundle

    # =========================================================================
    # SUB-TAB 1: Simple What-If Simulator
    # =========================================================================
    if view == "sim":
        if booster is not None and schema:
            sim_cams = sorted([int(c) for c in meta_df["cam_id"].tolist()])
            sim_lbls = {int(r.cam_id): f"Cam {int(r.cam_id)} — {r.location_en} ({r.district})" for r in meta_df.itertuples()}
            sim_def_idx = sim_cams.index(913) if 913 in sim_cams else 0
            rain_preset_labels = {
                "dry": tr("Dry · 0", "ไม่ตก · 0"),
                "light": tr("Light · 5", "ปรอย · 5"),
                "heavy": tr("Heavy · 15", "หนัก · 15"),
                "storm": tr("Storm · 30", "พายุ · 30"),
            }

            with st.container(border=True):
                sc1, sc2, sc3 = st.columns([2.0, 1.0, 1.0])
                sim_cam = sc1.selectbox(tr("Intersection", "แยก"), sim_cams, index=sim_def_idx, format_func=lambda c: sim_lbls.get(c, str(c)), key="t3_sim_cam")
                sim_hour = sc2.slider(tr("Hour", "ชั่วโมง"), 6, 21, 17, key="t3_sim_hr")
                sim_ci = sc3.slider(tr("Traffic Score now", "คะแนนรถติดตอนนี้"), 0, 100, 48, 2, key="t3_sim_ci")

                rain_preset = pick(
                    st.segmented_control,
                    tr("Rain (mm/h)", "ฝน (mm/h)"),
                    list(RAIN_PRESET_VALUES.keys()),
                    index=2,
                    format_func=lambda k: rain_preset_labels[k],
                    key="t3_rain_preset",
                )
                def_rain, def_con = RAIN_PRESET_VALUES[rain_preset]

                with st.expander(tr("Advanced · day type, exact rain, contrast", "ขั้นสูง · ประเภทวัน, ปริมาณฝน, ความคมชัด")):
                    a1, a2, a3 = st.columns(3)
                    sim_day_labels = {"Weekday": tr("Weekday", "วันทำงาน"), "Weekend": tr("Weekend", "วันหยุด")}
                    sim_daytype = pick(
                        a1.radio,
                        tr("Day", "วัน"),
                        ["Weekday", "Weekend"],
                        format_func=lambda d: sim_day_labels[d],
                        horizontal=True,
                        key="t3_sim_daytype",
                    )
                    use_custom = a2.toggle(tr("Use custom values", "กำหนดค่าเอง"), value=False, key="t3_use_custom")
                    sim_rain_c = a2.slider(tr("Rainfall (mm/hr)", "ปริมาณฝน (mm/hr)"), 0.0, 35.0, def_rain, 0.5, key="t3_sim_rain")
                    sim_con_c = a3.slider(
                        tr("Contrast", "ความคมชัด"),
                        15.0,
                        75.0,
                        def_con,
                        1.0,
                        key="t3_sim_con",
                        help=tr("Lower = darker / rain-obscured image.", "ค่าน้อย = ภาพมืด/มัวจากฝน"),
                    )

            eff_rain = sim_rain_c if use_custom else def_rain
            eff_con = sim_con_c if use_custom else def_con
            sim_bright = 105.0 if 6 <= sim_hour <= 17 else 52.0

            res = run_what_if_forecast(
                booster=booster,
                schema=schema,
                test_feats=test_feats,
                cam_id=sim_cam,
                hour=sim_hour,
                congestion_t0=float(sim_ci),
                rain_mm=eff_rain,
                contrast_std=eff_con,
                brightness_mean=sim_bright,
                is_weekend=(sim_daytype == "Weekend"),
            )
            pred_dry = int(round(res["pred_dry_at_ci"]))
            pred_sim = int(round(res["pred_simulated"]))
            rain_diff = pred_sim - pred_dry

            m1, m2, m3 = st.columns(3)
            m1.metric(tr("Forecast · next 30 min", "พยากรณ์ · 30 นาทีหน้า"), pred_sim, ci_badge(float(pred_sim)), delta_color="off", delta_arrow="off", border=True)
            m2.metric(tr("Without rain", "ถ้าไม่มีฝน"), pred_dry, border=True)
            m3.metric(tr("Rain impact", "ผลจากฝน"), f"{rain_diff:+d}", border=True)

            fig_bar = go.Figure(
                data=[
                    go.Bar(
                        x=[
                            tr("Dry · 0 mm", "ไม่มีฝน · 0 mm"),
                            tr(f"Rain · {eff_rain:.0f} mm/h", f"ฝน · {eff_rain:.0f} mm/h"),
                        ],
                        y=[pred_dry, pred_sim],
                        marker_color=["#8EB8CC", "#E3A06F"],
                        text=[f"{pred_dry}", f"{pred_sim} ({rain_diff:+d})"],
                        textposition="outside",
                        width=0.45,
                    )
                ]
            )
            fig_bar.add_hline(y=75, line_dash="dot", line_color="#D9786F", annotation_text=tr("Gridlock 75", "ติดหนัก 75"))
            fig_bar.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=25, b=10),
                yaxis_range=[0, 110],
                yaxis_title=tr("Predicted Traffic Score", "คะแนนรถติดคาดการณ์"),
            )
            st.plotly_chart(fig_bar, width="stretch")
            st.caption(
                tr(
                    f"Mean of t+10, t+20, t+30 min · same starting state, dry vs {eff_rain:.1f} mm/h",
                    f"เฉลี่ย t+10, t+20, t+30 นาที · สภาพเริ่มต้นเดียวกัน ไม่มีฝน vs {eff_rain:.1f} mm/h",
                )
            )
        else:
            st.warning(tr("Model not found (`models/lgbm_congestion_forecaster.txt`).", "ไม่พบโมเดล (`models/lgbm_congestion_forecaster.txt`)"))

    # =========================================================================
    # SUB-TAB 2: Top 10 Rain-Vulnerable Intersections & Air Quality
    # =========================================================================
    if view == "risk":
        c_rn, c_aq = st.columns([1.05, 1.0])
        with c_rn:
            st.subheader(tr("Top 10 rain-vulnerable junctions", "10 แยกที่แพ้ฝนที่สุด"), anchor=False)
            st.caption(
                tr(
                    "Score = extra traffic in rain + recovery time + 6-month flood reports",
                    "คะแนน = รถติดเพิ่มตอนฝน + เวลาฟื้นตัว + แจ้งน้ำท่วม 6 เดือน",
                )
            )
            if not rain_rank_df.empty:
                top10 = rain_rank_df.sort_values("resilience_rank").head(10).copy()
                top10["label"] = "C" + top10["cam_id"].astype(str) + " · " + top10["location_en"].str.slice(0, 22)
                fig_rn = px.bar(
                    top10.iloc[::-1],
                    x="vulnerability_score",
                    y="label",
                    color="vulnerability_score",
                    color_continuous_scale=SEQUENTIAL_SCALE,
                    orientation="h",
                    hover_data=["district", "delta_congestion_rain", "tau_recovery_min", "traffy_flood_count"],
                    labels={"vulnerability_score": tr("Risk score", "คะแนนเสี่ยง"), "label": ""},
                    height=440,
                )
                fig_rn.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
                st.plotly_chart(fig_rn, width="stretch")

                with st.expander(tr("Full numbers", "ดูตัวเลขทั้งหมด")):
                    cols = [c for c in ("resilience_rank", "cam_id", "location_en", "district", "vulnerability_score", "delta_congestion_rain", "tau_recovery_min", "traffy_flood_count") if c in top10.columns]
                    st.dataframe(
                        top10[cols].rename(
                            columns={
                                "resilience_rank": tr("Rank", "อันดับ"),
                                "cam_id": tr("Cam", "กล้อง"),
                                "location_en": tr("Intersection", "แยก"),
                                "district": tr("District", "เขต"),
                                "vulnerability_score": tr("Risk", "เสี่ยง"),
                                "delta_congestion_rain": tr("Rain +score", "ฝน +คะแนน"),
                                "tau_recovery_min": tr("Recovery (min)", "ฟื้นตัว (นาที)"),
                                "traffy_flood_count": tr("Floods (6 mo)", "น้ำท่วม (6 ด.)"),
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

        with c_aq:
            st.subheader(tr("Heavy vehicles vs PM2.5 & NO₂", "รถใหญ่ vs PM2.5 และ NO₂"), anchor=False)
            st.caption(
                tr(
                    "Bars = buses + trucks per frame · lines = hourly PM2.5 and NO₂",
                    "แท่ง = รถเมล์ + รถบรรทุกต่อภาพ · เส้น = PM2.5 และ NO₂ รายชั่วโมง",
                )
            )
            if not vc_df.empty and not ext_df.empty:
                vc_aq = vc_df[["cam_id", "timestamp", "bus_count", "truck_count"]].copy()
                vc_aq["hour_ts"] = pd.to_datetime(vc_aq["timestamp"]).dt.floor("h")
                ext_aq = ext_df[["cam_id", "timestamp", "pm25", "no2"]].rename(columns={"timestamp": "hour_ts"})
                merged_aq = vc_aq.merge(ext_aq, on=["cam_id", "hour_ts"], how="inner")
                merged_aq["hour"] = merged_aq["hour_ts"].dt.hour
                merged_aq["heavy"] = merged_aq["bus_count"] + merged_aq["truck_count"]
                aq_hr = merged_aq.groupby("hour", as_index=False)[["heavy", "no2", "pm25"]].mean()
                fig_aq = go.Figure()
                fig_aq.add_trace(go.Bar(x=aq_hr["hour"], y=aq_hr["heavy"], name=tr("Bus + truck", "รถเมล์ + บรรทุก"), marker_color="#E0B36A", opacity=0.65))
                fig_aq.add_trace(go.Scatter(x=aq_hr["hour"], y=aq_hr["no2"], name="NO2", yaxis="y2", line=dict(color="#D9786F", width=2.5)))
                fig_aq.add_trace(go.Scatter(x=aq_hr["hour"], y=aq_hr["pm25"], name="PM2.5", yaxis="y2", line=dict(color="#8EB8CC", width=2.5)))
                fig_aq.update_layout(
                    height=440,
                    margin=dict(l=10, r=10, t=15, b=10),
                    xaxis_title=tr("Hour", "ชั่วโมง"),
                    yaxis=dict(title=tr("Per frame", "ต่อภาพ")),
                    yaxis2=dict(title="µg/m³", overlaying="y", side="right"),
                    legend=dict(orientation="h", y=1.15),
                )
                st.plotly_chart(fig_aq, width="stretch")

    # =========================================================================
    # SUB-TAB 3: Held-Out Backtest & Global SHAP Drivers
    # =========================================================================
    if view == "ai":
        if not preds_df.empty:
            cam_ids = sorted(preds_df["cam_id"].unique().tolist())
            cam_lbls = {
                int(r.cam_id): f"Cam {int(r.cam_id)} — {r.location_en} ({r.district})"
                for r in meta_df[meta_df["cam_id"].isin(cam_ids)].itertuples()
            }
            default_idx = cam_ids.index(1815) if 1815 in cam_ids else 0

            test_date_labels = {
                "2026-08-30": tr("Sun Aug 30", "อา. 30 ส.ค."),
                "2026-08-31": tr("Mon Aug 31", "จ. 31 ส.ค."),
                "Both Days": tr("Both days", "ทั้ง 2 วัน"),
            }
            with st.container(border=True):
                f1, f2 = st.columns([2.0, 1.0])
                sel_cam = f1.selectbox(tr("Camera", "กล้อง"), cam_ids, index=default_idx, format_func=lambda c: cam_lbls.get(c, str(c)), key="t3_test_cam")
                sel_date = pick(
                    f2.selectbox,
                    tr("Test day", "วันทดสอบ"),
                    ["2026-08-30", "2026-08-31", "Both Days"],
                    index=2,
                    format_func=lambda d: test_date_labels[d],
                    key="t3_test_date",
                )
                with st.expander(tr("Compare models", "เทียบโมเดล")):
                    model_trace_labels = {
                        "y_pred_ensemble": "AI Ensemble",
                        "y_pred_lgbm": "LightGBM Tuned",
                        "y_pred_lgbm_residual": "LightGBM Residual",
                        "y_pred_catboost": "CatBoost",
                        "y_pred_xgboost": "XGBoost",
                        "y_pred_naive": tr("Naive persistence", "Naive (เท่าเดิม)"),
                    }
                    show_models = pick_many(
                        st.multiselect,
                        tr("Lines", "เส้นที่แสดง"),
                        list(model_trace_labels.keys()),
                        default=["y_pred_ensemble", "y_pred_naive"],
                        format_func=lambda k: model_trace_labels[k],
                        key="t3_models",
                    )

            sub_p = preds_df[preds_df["cam_id"] == sel_cam].copy()
            if sel_date != "Both Days":
                sub_p = sub_p[sub_p["date"].astype(str) == sel_date]
            sub_p = sub_p.sort_values("timestamp").reset_index(drop=True)

            if not sub_p.empty:
                y_t = sub_p["y_true"].to_numpy()
                y_ens = sub_p["y_pred_ensemble"].to_numpy()
                y_nv = sub_p["y_pred_naive"].to_numpy()

                mae_ens = float(mean_absolute_error(y_t, y_ens))
                mae_nv = float(mean_absolute_error(y_t, y_nv))
                imp_pct = ((mae_nv - mae_ens) / max(mae_nv, 1e-6)) * 100.0
                r2_ens = float(r2_score(y_t, y_ens)) if len(np.unique(y_t)) > 1 else 0.0

                m1, m2 = st.columns(2)
                m1.metric(
                    tr("MAE · this camera", "MAE · กล้องนี้"),
                    f"{mae_ens:.1f}",
                    tr(f"{imp_pct:+.1f}% vs naive", f"{imp_pct:+.1f}% เทียบ naive"), border=True
                )
                m2.metric(
                    tr("R² · this camera", "R² · กล้องนี้"),
                    f"{r2_ens:.2f}",
                    tr(f"{len(sub_p):,} slots", f"{len(sub_p):,} ช่วงเวลา"),
                    delta_color="off",
                    delta_arrow="off", border=True
                )

                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p["y_true"], name=tr("Actual", "ค่าจริง"), line=dict(color="#8EB8CC", width=2.8)))
                palette = {
                    "y_pred_ensemble": ("AI Ensemble", "#E3A06F", "solid"),
                    "y_pred_lgbm": ("LightGBM", "#8FBC94", "solid"),
                    "y_pred_lgbm_residual": ("LGBM Residual", "#B7A1D6", "dot"),
                    "y_pred_catboost": ("CatBoost", "#E6C77F", "dot"),
                    "y_pred_xgboost": ("XGBoost", "#D9A0B8", "dot"),
                    "y_pred_naive": (tr("Naive", "Naive"), "#94a3b8", "dash"),
                }
                for col_k in show_models:
                    if col_k in sub_p.columns:
                        lbl, clr, dsh = palette[col_k]
                        fig_fc.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p[col_k], name=lbl, line=dict(color=clr, width=2, dash=dsh)))
                fig_fc.add_hline(y=75, line_dash="dot", line_color="#D9786F")
                fig_fc.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=tr("Traffic Score", "คะแนนรถติด"), yaxis_range=[0, 105], legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig_fc, width="stretch")

                with st.expander(tr("CCTV frames · t0 vs +30 min", "ภาพกล้อง · t0 vs +30 นาที")):
                    ts_opts = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in sub_p["timestamp"]]
                    mid_i = min(len(ts_opts) - 1, max(0, len(ts_opts) // 2))
                    sel_ts_lbl = st.select_slider(tr("Start time (t0)", "เวลาเริ่ม (t0)"), options=ts_opts, value=ts_opts[mid_i], key="t3_frame_ts")
                    sel_row = sub_p.iloc[ts_opts.index(sel_ts_lbl)]

                    man_cam = manifest_df[manifest_df["cam_id"] == sel_cam].sort_values("timestamp")
                    row_t0 = pd.merge_asof(pd.DataFrame({"timestamp": [pd.Timestamp(sel_row["timestamp"])]}), man_cam[["timestamp", "clean_filename", "clean_rel_path"]], on="timestamp", direction="nearest", tolerance=pd.Timedelta(minutes=6)).iloc[0]
                    row_t30 = pd.merge_asof(pd.DataFrame({"timestamp": [pd.Timestamp(sel_row["target_timestamp"])]}), man_cam[["timestamp", "clean_filename", "clean_rel_path"]], on="timestamp", direction="nearest", tolerance=pd.Timedelta(minutes=6)).iloc[0]

                    c_t0, c_pred, c_t30 = st.columns([1.2, 0.8, 1.2])
                    with c_t0:
                        m_t0 = lookup_frame_metrics(sel_cam, sel_row["timestamp"], analytics_df, vc_df, manifest_df)
                        render_frame_telemetry_header(m_t0, ts_label=f"t0 · {str(sel_row['timestamp'])[:16]}")
                        p0, _ = resolve_frame_image_path(sel_cam, row_t0.get("clean_filename"), row_t0.get("clean_rel_path"))
                        if p0 is not None:
                            st.image(load_display_frame_image(p0), width="stretch")
                    with c_pred:
                        st.metric(tr("AI forecast", "AI พยากรณ์"), int(round(sel_row["y_pred_ensemble"])))
                        st.metric(tr("Actual", "ค่าจริง"), int(round(sel_row["y_true"])))
                    with c_t30:
                        m_t30 = lookup_frame_metrics(sel_cam, sel_row["target_timestamp"], analytics_df, vc_df, manifest_df)
                        render_frame_telemetry_header(m_t30, ts_label=f"+30m · {str(sel_row['target_timestamp'])[:16]}")
                        p30, _ = resolve_frame_image_path(sel_cam, row_t30.get("clean_filename"), row_t30.get("clean_rel_path"))
                        if p30 is not None:
                            st.image(load_display_frame_image(p30), width="stretch")
                    bd_txt = format_forward_30m_breakdown(sel_cam, sel_row["timestamp"], analytics_df)
                    if bd_txt:
                        st.caption(bd_txt)

        st.subheader(tr("What drives the forecast", "ปัจจัยที่ AI ใช้ทำนาย"), anchor=False)
        st.caption(tr("Top 10 features by global TreeSHAP share", "10 ฟีเจอร์สำคัญสุดตาม TreeSHAP"))
        if not shap_df.empty:
            shap_names = SHAP_DISPLAY_NAMES_TH if get_lang() == "th" else SHAP_DISPLAY_NAMES_EN
            top_s = shap_df.head(10).iloc[::-1].copy()
            top_s["feature_label"] = top_s["feature"].map(lambda f: shap_names.get(str(f), str(f)))
            fig_sh = px.bar(
                top_s,
                x="pct_importance",
                y="feature_label",
                color="feature_group",
                orientation="h",
                labels={
                    "pct_importance": tr("Share (%)", "สัดส่วน (%)"),
                    "feature_label": "",
                    "feature_group": tr("Group", "กลุ่ม"),
                },
                height=340,
            )
            fig_sh.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_sh, width="stretch")

        with st.expander(tr("Leaderboard · all models, 100 cameras", "ตารางคะแนน · ทุกโมเดล 100 กล้อง")):
            lb = metrics.get("test_leaderboard", {})
            if lb:
                model_names = MODEL_DISPLAY_NAMES_TH if get_lang() == "th" else MODEL_DISPLAY_NAMES_EN
                lb_rows = [
                    {
                        tr("Model", "โมเดล"): model_names.get(k, k),
                        "MAE": round(float(v["mae"]), 2),
                        "RMSE": round(float(v["rmse"]), 2),
                        "R²": round(float(v["r2"]), 4),
                        tr("vs naive (%)", "เทียบ naive (%)"): round(float(v["mae_improvement_vs_naive_pct"]), 1),
                    }
                    for k, v in lb.items()
                ]
                st.dataframe(pd.DataFrame(lb_rows).sort_values("RMSE"), width="stretch", hide_index=True)


def _benchmarks(t5: dict[str, Any], future_bundle: tuple[Any, Any, dict[str, Any]] | None) -> None:
    """Headline accuracy for both models (formerly the sidebar)."""
    m = t5.get("metrics", {})
    ens = m.get("test_leaderboard", {}).get("ensemble_weighted", {})
    ew = m.get("early_warning_classification", {})
    ens_ew = ew.get("ensemble_calibrated") or ew.get("ensemble_weighted", {})
    fut_root = (future_bundle or (None, None, {}))[2].get("lodo_cv_metrics", {})
    fut = fut_root.get("lgbm_vs_smooth", {})
    p80 = fut_root.get("p80_empirical_coverage")
    if ens:
        h1, h2, h3 = st.columns(3)
        h1.metric(tr("Average error (MAE)", "คลาดเคลื่อนเฉลี่ย (MAE)"), f"{ens.get('mae', 0.0):.2f}", tr("score points · next 30 min", "คะแนน · 30 นาทีหน้า"), delta_color="off", delta_arrow="off", border=True)
        h2.metric(tr("Gridlock detection", "ตรวจจับรถติดหนัก"), f"{ens_ew.get('gridlock_75_roc_auc', 0.0):.2f}", "ROC-AUC", delta_color="off", delta_arrow="off", border=True)
        if fut:
            h3.metric(tr("Trip planner fit", "ความแม่น Trip planner"), f"{fut.get('r2', 0.0):.2f}", tr("R² · 7-day CV", "R² · 7-day CV"), delta_color="off", delta_arrow="off", border=True)
    exp = st.expander(tr("All benchmark numbers", "ตัวเลขทั้งหมด"))
    cols = exp.columns(5)
    if ens:
        cols[0].metric(tr("Nowcast R²", "Nowcast R²"), f"{ens.get('r2', 0.0):.4f}", tr("test, next-30 min mean", "test เฉลี่ย 30 นาทีหน้า"), delta_color="off", delta_arrow="off", border=True)
        cols[1].metric(tr("Nowcast MAE", "Nowcast MAE"), f"{ens.get('mae', 0.0):.2f}", border=True)
        cols[2].metric(
            tr("Gridlock ROC-AUC", "ROC-AUC ติดหนัก"),
            f"{ens_ew.get('gridlock_75_roc_auc', 0.0):.4f}",
            f"F1 {ens_ew.get('gridlock_75_f1', 0.0):.3f}",
            delta_color="off",
            delta_arrow="off", border=True
        )
    if fut:
        cols[3].metric(tr("Planner R²", "Planner R²"), f"{fut.get('r2', 0.0):.4f}", tr("7-day LODO CV", "7-day LODO CV"), delta_color="off", delta_arrow="off", border=True)
        cols[4].metric(
            tr("Planner MAE", "Planner MAE"),
            f"{fut.get('mae', 0.0):.2f}",
            tr(f"P80 coverage {p80 * 100:.1f}%", f"ครอบคลุม P80 {p80 * 100:.1f}%") if p80 is not None else None,
            delta_color="off",
            delta_arrow="off", border=True
        )


def render_rain_whatif(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle) -> None:  # noqa: ANN001
    page_header(
        tr("Rain what-if", "จำลองฝน"),
        tr("Pick a junction, hour and rainfall to see the Traffic Score over the next 30 minutes.", "เลือกแยก เวลา และปริมาณฝน เพื่อดูคะแนนรถติดใน 30 นาทีข้างหน้า"),
    )
    _render(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle, "sim")


def render_rain_air_risk(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle) -> None:  # noqa: ANN001
    page_header(
        tr("Rain & air risk", "เสี่ยงฝนและฝุ่น"),
        tr("Junctions that suffer most in rain, and how heavy vehicles track PM2.5 and NO₂.", "แยกที่แพ้ฝนที่สุด และความสัมพันธ์ของรถใหญ่กับ PM2.5 / NO₂"),
    )
    _render(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle, "risk")


def render_model_accuracy(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle, future_bundle=None) -> None:  # noqa: ANN001
    page_header(
        tr("Model accuracy", "ความแม่นยำโมเดล"),
        tr("Forecasts vs actuals on unseen test days (Aug 30–31), plus what drives them.", "ผลพยากรณ์เทียบค่าจริงในวันทดสอบที่โมเดลไม่เคยเห็น (30–31 ส.ค.) และปัจจัยที่ใช้"),
    )
    _benchmarks(t5, future_bundle)
    st.subheader(tr("Check one camera", "ตรวจรายกล้อง"), anchor=False)
    _render(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle, "ai")
