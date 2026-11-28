"""Tab 3: Interactive What-If Simulator, Rain/Air Risk & AI Backtest."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

from data_loader import (
    classify_ci_tier,
    resolve_frame_image_path,
    run_what_if_forecast,
)
from i18n import get_lang, tr
from ui_helpers import (
    format_forward_30m_breakdown,
    load_display_frame_image,
    lookup_frame_metrics,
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


def render_tab3(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    vc_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    t4: dict[str, pd.DataFrame],
    t5: dict[str, Any],
    booster_bundle: tuple[Any, dict[str, Any]],
) -> None:
    preds_df: pd.DataFrame = t5.get("predictions", pd.DataFrame())
    metrics: dict[str, Any] = t5.get("metrics", {})
    shap_df: pd.DataFrame = t5.get("shap", pd.DataFrame())
    test_feats: pd.DataFrame = t5.get("test_features", pd.DataFrame())
    rain_rank_df: pd.DataFrame = t4.get("rain_resilience_ranking", pd.DataFrame())
    booster, schema = booster_bundle

    sub_sim, sub_rain, sub_ai = st.tabs(
        [
            tr("🎛️ Rain What-If Simulator", "🎛️ จำลองฝนเอง (What-If)"),
            tr("🌧️ Rain & PM2.5 Risk", "🌧️ แยกเสี่ยงฝน & ฝุ่น PM2.5"),
            tr("📈 AI Backtest & SHAP", "📈 พิสูจน์ความแม่น AI & SHAP"),
        ]
    )

    # =========================================================================
    # SUB-TAB 1: Simple What-If Simulator
    # =========================================================================
    with sub_sim:
        st.caption(
            tr(
                "Adjust intersection, hour, and rainfall to simulate how **average congestion over the next 30 minutes (`t+10 to t+30`)** changes.",
                "ลองปรับแยก เวลา และสภาพฝน เพื่อดูว่า **ค่าเฉลี่ยรถติดตลอด 30 นาทีข้างหน้า (`t+10` ถึง `t+30`)** จะเพิ่มขึ้นเท่าไร",
            )
        )
        if booster is not None and schema:
            sim_cams = sorted([int(c) for c in meta_df["cam_id"].tolist()])
            sim_lbls = {int(r.cam_id): f"Cam {int(r.cam_id)} — {r.location_en} ({r.district})" for r in meta_df.itertuples()}
            sim_def_idx = sim_cams.index(913) if 913 in sim_cams else 0
            rain_preset_labels = {
                "dry": tr("☀️ Dry (0 mm)", "☀️ ไม่ตก (0 mm)"),
                "light": tr("🌦️ Light (5 mm)", "🌦️ ฝนปรอย (5 mm)"),
                "heavy": tr("🌧️ Heavy (15 mm)", "🌧️ ฝนหนัก (15 mm)"),
                "storm": tr("⛈️ Storm (30 mm)", "⛈️ พายุหนัก (30 mm)"),
            }

            with st.container(border=True):
                sc1, sc2, sc3 = st.columns([2.0, 1.0, 1.0])
                sim_cam = sc1.selectbox(tr("Select Intersection", "เลือกแยก"), sim_cams, index=sim_def_idx, format_func=lambda c: sim_lbls.get(c, str(c)), key="t3_sim_cam")
                sim_hour = sc2.slider(tr("Hour", "ชั่วโมง"), 6, 21, 17, key="t3_sim_hr")
                sim_ci = sc3.slider(tr("Current Congestion (0–100)", "รถติดตอนนี้ (0–100)"), 0, 100, 48, 2, key="t3_sim_ci")

                rain_preset = st.radio(
                    tr("Simulated Rainfall", "สภาพฝนที่อยากจำลอง"),
                    list(RAIN_PRESET_VALUES.keys()),
                    index=2,
                    format_func=lambda k: rain_preset_labels[k],
                    horizontal=True,
                    key="t3_rain_preset",
                )
                def_rain, def_con = RAIN_PRESET_VALUES[rain_preset]

                with st.expander(tr("⚙️ Advanced Overrides (Day Type / Exact Rain / Camera Contrast)", "⚙️ ปรับละเอียดเพิ่มเติม (วันหยุด / ปริมาณฝนเป๊ะๆ / ความชัดภาพกล้อง)")):
                    a1, a2, a3 = st.columns(3)
                    sim_day_labels = {"Weekday": tr("Weekday", "วันทำงาน"), "Weekend": tr("Weekend", "วันหยุด")}
                    sim_daytype = a1.radio(
                        tr("Day Type", "ประเภทวัน"),
                        ["Weekday", "Weekend"],
                        format_func=lambda d: sim_day_labels[d],
                        horizontal=True,
                        key="t3_sim_daytype",
                    )
                    use_custom = a2.checkbox(tr("Override rain & contrast", "กำหนดค่าฝน & ความคมชัดเอง"), value=False, key="t3_use_custom")
                    sim_rain_c = a2.slider(tr("Rainfall (mm/hr)", "ปริมาณฝน (mm/hr)"), 0.0, 35.0, def_rain, 0.5, key="t3_sim_rain")
                    sim_con_c = a3.slider(
                        tr("Image Contrast", "ความคมชัดภาพกล้อง (Contrast)"),
                        15.0,
                        75.0,
                        def_con,
                        1.0,
                        key="t3_sim_con",
                        help=tr("Lower contrast = darker / rain-obscured image.", "ค่าน้อย = ภาพมัว/ฝนตกหนัก"),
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
            tier_lbl, _ = classify_ci_tier(float(pred_sim))

            if pred_sim >= 75:
                st.error(
                    tr(
                        f"🔴 **Next-30m average forecast: Gridlock ({pred_sim} / 100)** — {tier_lbl} (rain impact `{rain_diff:+d}` pts)",
                        f"🔴 **ค่าเฉลี่ย 30 นาทีข้างหน้าคาดว่าติดวิกฤต ({pred_sim} / 100)** — {tier_lbl} (ฝนทำให้เพิ่มขึ้น `{rain_diff:+d}` คะแนน)",
                    )
                )
            elif pred_sim >= 65:
                st.warning(
                    tr(
                        f"🟠 **Next-30m average forecast: Heavy ({pred_sim} / 100)** — {tier_lbl} (rain impact `{rain_diff:+d}` pts)",
                        f"🟠 **ค่าเฉลี่ย 30 นาทีข้างหน้าคาดว่ารถติดหนัก ({pred_sim} / 100)** — {tier_lbl} (ฝนทำให้เพิ่มขึ้น `{rain_diff:+d}` คะแนน)",
                    )
                )
            elif pred_sim >= 40:
                st.info(
                    tr(
                        f"🟡 **Next-30m average forecast: Moderate ({pred_sim} / 100)** — {tier_lbl} (rain impact `{rain_diff:+d}` pts)",
                        f"🟡 **ค่าเฉลี่ย 30 นาทีข้างหน้าจราจรปานกลาง ({pred_sim} / 100)** — {tier_lbl} (ฝนทำให้เพิ่มขึ้น `{rain_diff:+d}` คะแนน)",
                    )
                )
            else:
                st.success(
                    tr(
                        f"🟢 **Next-30m average forecast: Free Flow ({pred_sim} / 100)** — {tier_lbl} (rain impact `{rain_diff:+d}` pts)",
                        f"🟢 **ค่าเฉลี่ย 30 นาทีข้างหน้าคล่องตัว ({pred_sim} / 100)** — {tier_lbl} (ฝนทำให้เพิ่มขึ้น `{rain_diff:+d}` คะแนน)",
                    )
                )

            fig_bar = go.Figure(
                data=[
                    go.Bar(
                        x=[
                            tr("Dry Baseline (0 mm)", "ถ้าฝนไม่ตก (0 mm)"),
                            tr(f"With Rain ({eff_rain:.0f} mm/hr)", f"เมื่อฝนตก ({eff_rain:.0f} mm/hr)"),
                        ],
                        y=[pred_dry, pred_sim],
                        marker_color=["#38bdf8", "#f97316"],
                        text=[f"{pred_dry}", f"{pred_sim} ({rain_diff:+d})"],
                        textposition="outside",
                        width=0.45,
                    )
                ]
            )
            fig_bar.add_hline(y=75, line_dash="dot", line_color="#ef4444", annotation_text=tr("Gridlock >= 75", "เกณฑ์ติดหนัก >= 75"))
            fig_bar.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=25, b=10),
                yaxis_range=[0, 110],
                yaxis_title=tr("Predicted CI (Next-30m Avg)", "คะแนนรถติดคาดการณ์ (เฉลี่ย 30 นาทีหน้า)"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.caption(
                tr(
                    f"ℹ️ This forecast estimates the **average congestion over the next 30 minutes (`t+10m, t+20m, t+30m`)**, comparing Dry (`0 mm`) vs Rain (`{eff_rain:.1f} mm/hr`) from the same starting traffic state.",
                    f"ℹ️ ผลทำนายนี้คือ **ค่าเฉลี่ยรถติดตลอดช่วง 30 นาทีข้างหน้า (`t+10m, t+20m, t+30m`)** เทียบระหว่างกรณีฝนไม่ตก (`0 mm`) กับเมื่อฝนตก (`{eff_rain:.1f} mm/hr`) ที่สภาพกล้องเริ่มต้นเดียวกัน",
                )
            )
        else:
            st.warning(tr("LightGBM model (`models/lgbm_congestion_forecaster.txt`) not found.", "ไม่พบไฟล์โมเดล LightGBM (`models/lgbm_congestion_forecaster.txt`)"))

    # =========================================================================
    # SUB-TAB 2: Top 10 Rain-Vulnerable Intersections & Air Quality
    # =========================================================================
    with sub_rain:
        c_rn, c_aq = st.columns([1.05, 1.0])
        with c_rn:
            st.markdown(tr("**🌧️ Top 10 Rain-Vulnerable Intersections (Verified Rain Ground Truth)**", "**🌧️ 10 แยกที่แพ้ฝนมากที่สุด (อ้างอิงป้ายกำกับฝนจริง)**"))
            st.caption(
                tr(
                    "Composite vulnerability combining rain CI surge, recovery lag time, and 6-month flood complaints.",
                    "วัดจากคะแนนความเสี่ยงรวม (รถติดเพิ่มตอนฝน + เวลาฟื้นตัว + สถิติน้ำท่วม 6 เดือน)",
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
                    color_continuous_scale="OrRd",
                    orientation="h",
                    hover_data=["district", "delta_congestion_rain", "tau_recovery_min", "traffy_flood_count"],
                    labels={"vulnerability_score": tr("Vulnerability Score (0–100)", "คะแนนเสี่ยง (0–100)"), "label": ""},
                    height=370,
                )
                fig_rn.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
                st.plotly_chart(fig_rn, use_container_width=True)

                with st.expander(tr("📋 View Top 10 Rain-Vulnerability Metrics", "📋 ดูตารางตัวเลข Top 10 แยกแพ้ฝน")):
                    cols = [c for c in ("resilience_rank", "cam_id", "location_en", "district", "vulnerability_score", "delta_congestion_rain", "tau_recovery_min", "traffy_flood_count") if c in top10.columns]
                    st.dataframe(
                        top10[cols].rename(
                            columns={
                                "resilience_rank": tr("Rank", "อันดับ"),
                                "cam_id": tr("Cam", "กล้อง"),
                                "location_en": tr("Intersection", "แยก"),
                                "district": tr("District", "เขต"),
                                "vulnerability_score": tr("Risk Score", "คะแนนเสี่ยง"),
                                "delta_congestion_rain": tr("Rain Surge (+CI)", "ติดเพิ่ม (+CI)"),
                                "tau_recovery_min": tr("Recovery (min)", "ฟื้นตัว (นาที)"),
                                "traffy_flood_count": tr("Floods (6m)", "น้ำท่วม 6 ด."),
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

        with c_aq:
            st.markdown(tr("**💨 Heavy Vehicles vs Hourly PM2.5 & NO₂**", "**💨 รถขนาดใหญ่ vs ฝุ่น PM2.5 และ NO2 รายชั่วโมง**"))
            st.caption(
                tr(
                    "Yellow bars = mean Buses + Trucks per frame · Lines = PM2.5 and NO₂ concentrations.",
                    "แท่งเหลือง = จำนวนรถเมล์/รถบรรทุกเฉลี่ย · เส้น = ค่าฝุ่น PM2.5 และก๊าซ NO2",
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
                fig_aq.add_trace(go.Bar(x=aq_hr["hour"], y=aq_hr["heavy"], name=tr("Heavy Vehicles (Bus+Truck)", "รถใหญ่ (Bus+Truck)"), marker_color="#f59e0b", opacity=0.65))
                fig_aq.add_trace(go.Scatter(x=aq_hr["hour"], y=aq_hr["no2"], name="NO2", yaxis="y2", line=dict(color="#ef4444", width=2.5)))
                fig_aq.add_trace(go.Scatter(x=aq_hr["hour"], y=aq_hr["pm25"], name="PM2.5", yaxis="y2", line=dict(color="#38bdf8", width=2.5)))
                fig_aq.update_layout(
                    height=370,
                    margin=dict(l=10, r=10, t=15, b=10),
                    xaxis_title=tr("Hour (06:00–21:00)", "ชั่วโมง (06:00–21:00)"),
                    yaxis=dict(title=tr("Heavy Veh / Frame", "รถใหญ่ / ภาพ")),
                    yaxis2=dict(title="µg/m³", overlaying="y", side="right"),
                    legend=dict(orientation="h", y=1.15),
                )
                st.plotly_chart(fig_aq, use_container_width=True)

    # =========================================================================
    # SUB-TAB 3: Held-Out Backtest & Global SHAP Drivers
    # =========================================================================
    with sub_ai:
        st.caption(
            tr(
                "Evaluate AI forecasts on unseen Held-Out Test days (`Aug 30–31`) predicting the **next-30m average (`t+10..t+30`)**, plus Global TreeSHAP drivers.",
                "ทดสอบความแม่นของ AI กับวันที่ไม่เคยเห็นมาก่อน (`30–31 ส.ค.`) ในการทำนาย **ค่าเฉลี่ย 30 นาทีหน้า (`t+10..t+30`)** และดูปัจจัย SHAP",
            )
        )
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
                "Both Days": tr("Both Days (Aug 30–31)", "ทั้ง 2 วัน (30–31 ส.ค.)"),
            }
            with st.container(border=True):
                f1, f2 = st.columns([2.0, 1.0])
                sel_cam = f1.selectbox(tr("Select Camera for Backtest", "เลือกกล้องที่ต้องการดูกราฟเทียบเฉลย"), cam_ids, index=default_idx, format_func=lambda c: cam_lbls.get(c, str(c)), key="t3_test_cam")
                sel_date = f2.selectbox(
                    tr("Test Date", "วันทดสอบ"),
                    ["2026-08-30", "2026-08-31", "Both Days"],
                    index=2,
                    format_func=lambda d: test_date_labels[d],
                    key="t3_test_date",
                )
                with st.expander(tr("⚙️ Compare Multiple Models", "⚙️ เปรียบเทียบหลายโมเดลบนกราฟ")):
                    model_trace_labels = {
                        "y_pred_ensemble": "AI Ensemble",
                        "y_pred_lgbm": "LightGBM Tuned",
                        "y_pred_lgbm_residual": "LightGBM Residual",
                        "y_pred_catboost": "CatBoost",
                        "y_pred_xgboost": "XGBoost",
                        "y_pred_naive": tr("Naive Persistence", "เดาว่าเท่าเดิม (Naive)"),
                    }
                    show_models = st.multiselect(
                        tr("Visible Model Traces", "เลือกเส้นที่แสดง"),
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
                    tr("Camera MAE", "คลาดเคลื่อนเฉลี่ยกล้องนี้ (MAE)"),
                    tr(f"{mae_ens:.1f} pts", f"{mae_ens:.1f} คะแนน"),
                    tr(f"{imp_pct:+.1f}% vs Naive", f"แม่นกว่าเดาปกติ {imp_pct:+.1f}%"),
                )
                m2.metric(
                    tr("Camera R²", "ค่า R² กล้องนี้"),
                    f"{r2_ens:.2f}",
                    tr(f"Across {len(sub_p):,} slots", f"วัดจาก {len(sub_p):,} ช่วงเวลา"),
                )

                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p["y_true"], name=tr("Ground Truth (Next-30m Avg)", "เฉลยจริง (เฉลี่ย 30 นาทีหน้า)"), line=dict(color="#38bdf8", width=2.8)))
                palette = {
                    "y_pred_ensemble": ("AI Ensemble", "#f97316", "solid"),
                    "y_pred_lgbm": ("LightGBM", "#22c55e", "solid"),
                    "y_pred_lgbm_residual": ("LGBM Residual", "#a855f7", "dot"),
                    "y_pred_catboost": ("CatBoost", "#eab308", "dot"),
                    "y_pred_xgboost": ("XGBoost", "#ec4899", "dot"),
                    "y_pred_naive": (tr("Naive Persistence", "เดาว่าเท่าเดิม (Naive)"), "#94a3b8", "dash"),
                }
                for col_k in show_models:
                    if col_k in sub_p.columns:
                        lbl, clr, dsh = palette[col_k]
                        fig_fc.add_trace(go.Scatter(x=sub_p["target_timestamp"], y=sub_p[col_k], name=lbl, line=dict(color=clr, width=2, dash=dsh)))
                fig_fc.add_hline(y=75, line_dash="dot", line_color="#ef4444")
                fig_fc.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), yaxis_title=tr("Congestion Index (CI)", "คะแนนรถติด"), yaxis_range=[0, 105], legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig_fc, use_container_width=True)

                with st.expander(tr("📷 Inspect t0 vs +30m Real CCTV Frames", "📷 กดดูภาพกล้องจริงเทียบคำทำนายทีละช่วงเวลา")):
                    ts_opts = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in sub_p["timestamp"]]
                    mid_i = min(len(ts_opts) - 1, max(0, len(ts_opts) // 2))
                    sel_ts_lbl = st.select_slider(tr("Origin Time (t0)", "เลือกเวลาตั้งต้น (t0)"), options=ts_opts, value=ts_opts[mid_i], key="t3_frame_ts")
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
                            st.image(load_display_frame_image(p0), use_container_width=True)
                    with c_pred:
                        st.metric(tr("AI Forecast (Next-30m Avg)", "AI ทาย (เฉลี่ย 30 นาทีหน้า)"), f"{int(round(sel_row['y_pred_ensemble']))} / 100")
                        st.metric(tr("Ground Truth (Next-30m Avg)", "เฉลยจริง (เฉลี่ย 30 นาทีหน้า)"), f"{int(round(sel_row['y_true']))} / 100")
                    with c_t30:
                        m_t30 = lookup_frame_metrics(sel_cam, sel_row["target_timestamp"], analytics_df, vc_df, manifest_df)
                        render_frame_telemetry_header(m_t30, ts_label=f"+30m · {str(sel_row['target_timestamp'])[:16]}")
                        p30, _ = resolve_frame_image_path(sel_cam, row_t30.get("clean_filename"), row_t30.get("clean_rel_path"))
                        if p30 is not None:
                            st.image(load_display_frame_image(p30), use_container_width=True)
                    bd_txt = format_forward_30m_breakdown(sel_cam, sel_row["timestamp"], analytics_df)
                    if bd_txt:
                        st.caption(bd_txt)

        st.divider()
        st.markdown(tr("**🧠 Top 10 Global TreeSHAP Drivers**", "**🧠 ปัจจัยสำคัญที่ AI ใช้ทำนายรถติด (Top 10 Global TreeSHAP)**"))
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
                    "pct_importance": tr("Importance Share (%)", "น้ำหนักความสำคัญ (%)"),
                    "feature_label": "",
                    "feature_group": tr("Feature Group", "กลุ่มข้อมูล"),
                },
                height=340,
            )
            fig_sh.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_sh, use_container_width=True)

        with st.expander(tr("🏆 Full Test Leaderboard (All 100 Cameras)", "🏆 ดูตารางคะแนนเปรียบเทียบครบทุกโมเดล (ทั้ง 100 กล้อง)")):
            lb = metrics.get("test_leaderboard", {})
            if lb:
                model_names = MODEL_DISPLAY_NAMES_TH if get_lang() == "th" else MODEL_DISPLAY_NAMES_EN
                lb_rows = [
                    {
                        tr("Model", "โมเดล"): model_names.get(k, k),
                        "MAE": round(float(v["mae"]), 2),
                        "RMSE": round(float(v["rmse"]), 2),
                        "R²": round(float(v["r2"]), 4),
                        tr("vs Naive (%)", "ดีกว่า Naive (%)"): round(float(v["mae_improvement_vs_naive_pct"]), 1),
                    }
                    for k, v in lb.items()
                ]
                st.dataframe(pd.DataFrame(lb_rows).sort_values("RMSE"), use_container_width=True, hide_index=True)
