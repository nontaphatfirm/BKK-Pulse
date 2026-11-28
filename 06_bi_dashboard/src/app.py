"""BKK-Pulse: Interactive Urban Intelligence Command Center (Task 06 Streamlit App)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import (  # noqa: E402
    load_analytics_metrics,
    load_camera_meta,
    load_cleaning_summary,
    load_external_context,
    load_future_planner_model,
    load_future_planner_oof,
    load_lgbm_forecaster,
    load_quality_manifest,
    load_task04_tables,
    load_task05_artifacts,
    load_vehicle_counts,
)
from i18n import tr  # noqa: E402
from tabs.tab1_live_pulse_map import render_tab1  # noqa: E402
from tabs.tab2_corridor_and_tidal import render_tab2  # noqa: E402
from tabs.tab3_weather_and_ml import render_tab3  # noqa: E402
from tabs.tab4_network_health import render_tab4  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="BKK-Pulse — Bangkok Traffic Intelligence",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    meta_df = load_camera_meta()
    manifest_df = load_quality_manifest()
    cleaning_summary = load_cleaning_summary()
    vc_df, is_sample = load_vehicle_counts()
    analytics_df = load_analytics_metrics()
    ext_df = load_external_context()
    t4 = load_task04_tables()
    t5 = load_task05_artifacts()
    booster_bundle = load_lgbm_forecaster()
    future_bundle = load_future_planner_model()
    future_oof_df = load_future_planner_oof()

    ens_r2 = t5.get("metrics", {}).get("test_leaderboard", {}).get("ensemble_weighted", {}).get("r2")
    _, _, fut_schema = future_bundle
    fut_cv_root = fut_schema.get("lodo_cv_metrics", {})
    fut_cv = fut_cv_root.get("lgbm_vs_smooth", {})
    fut_r2 = fut_cv.get("r2")
    fut_mae = fut_cv.get("mae")
    fut_p80_cov = fut_cv_root.get("p80_empirical_coverage")

    # Top-right language switcher rendered before localized header text
    hdr_l, hdr_r = st.columns([5.2, 1.3], vertical_alignment="center")
    with hdr_r:
        st.radio(
            "Language",
            ["en", "th"],
            index=0,
            format_func=lambda code: "🇬🇧 EN" if code == "en" else "🇹🇭 ไทย",
            horizontal=True,
            key="app_lang",
            label_visibility="collapsed",
        )

    scope_txt = (
        tr("5-Camera Sample Mode", "โหมดตัวอย่าง 5 กล้อง")
        if is_sample
        else tr("100 Bangkok CCTV Cameras", "กล้อง CCTV ทั่ว กทม. 100 จุด")
    )

    with hdr_l:
        st.title(tr("🚦 BKK-Pulse — Bangkok Traffic Intelligence", "🚦 BKK-Pulse — เช็ครถติด กทม."))
        st.caption(
            f"{scope_txt} · "
            + tr("Congestion Index (`0–100`): ", "ระดับสีคะแนนรถติด (`0–100`): ")
            + tr("🟢 `< 40` Free Flow &nbsp;·&nbsp; ", "🟢 `< 40` โล่ง &nbsp;·&nbsp; ")
            + tr("🟡 `40–64` Moderate &nbsp;·&nbsp; ", "🟡 `40–64` ปานกลาง &nbsp;·&nbsp; ")
            + tr("🟠 `65–74` Heavy &nbsp;·&nbsp; ", "🟠 `65–74` หนาแน่น &nbsp;·&nbsp; ")
            + tr("🔴 `75+` Gridlock", "🔴 `75+` ติดหนัก")
        )

    with st.sidebar:
        st.header(tr("📖 Dashboard Guide", "📖 คู่มือแต่ละแท็บ"))
        st.markdown(
            tr(
                """
                1. **🗺️ 7-Day Data & AI Forecast:** Explore observed traffic, rain hotspots, camera faults, and live CCTV frames across all 7 days, compare Held-Out AI next-30m average forecasts (`t+10..t+30`), and plan trips.
                2. **🌊 Corridors & Tidal Lanes:** Inspect corridor congestion waves, reversible-lane footbridge candidates, and 4 urban road archetypes.
                3. **🧪 Rain What-If & AI Audit:** Simulate rain shocks (next-30m average), inspect rain/PM2.5 risk, and audit Held-Out backtests + TreeSHAP.
                4. **🛠️ CCTV Network Health:** Monitor camera uptime across 100 intersections and export maintenance dispatch sheets.
                """,
                """
                1. **🗺️ ข้อมูลจริง 7 วัน & พยากรณ์ AI:** ดูความหนาแน่นรถ จุดฝนตก กล้องเสีย และภาพ CCTV จริงตลอด 7 วัน พร้อมเทียบผล AI ทายค่าเฉลี่ย 30 นาทีหน้า (`t+10..t+30`) และตัวช่วยแนะนำเวลาเดินทาง
                2. **🌊 ถนนสายหลัก & เลนสวน:** ดูคลื่นรถติดรายถนน จุดคุ้มค่าเปิดเลนสวน และ 4 สไตล์ถนน
                3. **🧪 จำลองฝน & ความแม่น AI:** ลองปรับฝนเอง (What-If ค่าเฉลี่ย 30 นาทีหน้า) ดูจุดเสี่ยงฝน-ฝุ่น และผลทดสอบ AI
                4. **🛠️ สุขภาพกล้อง CCTV:** เช็คภาพเสีย 100 กล้อง และดาวน์โหลดใบงานซ่อมบำรุง
                """,
            )
        )
        st.divider()
        st.subheader(tr("AI Model Benchmarks (Reference)", "ค่าความแม่นโมเดล AI (สำหรับอ้างอิง)"))
        if ens_r2 is not None:
            ens_mae = t5["metrics"]["test_leaderboard"]["ensemble_weighted"]["mae"]
            ew = t5.get("metrics", {}).get("early_warning_classification", {})
            ens_ew = ew.get("ensemble_calibrated") or ew.get("ensemble_weighted", {})
            roc_auc = ens_ew.get("gridlock_75_roc_auc", 0.0)
            cal_f1 = ens_ew.get("gridlock_75_f1", 0.0)
            st.info(
                tr(
                    f"**Live Nowcast (Next-30m Avg · Primary)**\n"
                    f"- Target: mean of `t+10m, t+20m, t+30m`\n"
                    f"- Test R²: `{ens_r2:.4f}` | MAE: `{ens_mae:.2f}`\n"
                    f"- Gridlock ROC-AUC: `{roc_auc:.4f}` (F1 `{cal_f1:.3f}`)",
                    f"**Live Nowcast (เตือนล่วงหน้า: เฉลี่ย 30 นาทีหน้า · หลัก)**\n"
                    f"- เป้าหมาย: ค่าเฉลี่ย `t+10m, t+20m, t+30m`\n"
                    f"- Test R²: `{ens_r2:.4f}` | MAE: `{ens_mae:.2f}`\n"
                    f"- Gridlock ROC-AUC: `{roc_auc:.4f}` (F1 `{cal_f1:.3f}`)",
                )
            )
        if fut_r2 is not None:
            p80_line = (
                tr(f"\n- Empirical P80 coverage: `{fut_p80_cov*100:.1f}%`", f"\n- ช่วง P80 ครอบคลุมจริง: `{fut_p80_cov*100:.1f}%`")
                if fut_p80_cov is not None
                else ""
            )
            st.success(
                tr(
                    f"**Scenario Planner (Day-Time & Rain)**\n"
                    f"- 7-Day LODO CV R²: `{fut_r2:.4f}` | MAE: `{fut_mae:.2f}`{p80_line}",
                    f"**Scenario Planner (จำลองวัน-เวลา & ฝน)**\n"
                    f"- 7-Day LODO CV R²: `{fut_r2:.4f}` | MAE: `{fut_mae:.2f}`{p80_line}",
                )
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            tr("🗺️ 7-Day Data & AI Forecast", "🗺️ ข้อมูลจริง 7 วัน & พยากรณ์ AI"),
            tr("🌊 Corridors & Tidal Lanes", "🌊 ถนนสายหลัก & เลนสวน"),
            tr("🧪 Rain What-If & AI Audit", "🧪 จำลองฝน & ความแม่น AI"),
            tr("🛠️ CCTV Network Health", "🛠️ สุขภาพกล้อง CCTV"),
        ]
    )

    with tab1:
        render_tab1(
            meta_df,
            manifest_df,
            vc_df,
            analytics_df,
            ext_df,
            t4,
            t5,
            booster_bundle,
            future_bundle=future_bundle,
            future_oof_df=future_oof_df,
        )
    with tab2:
        render_tab2(t4)
    with tab3:
        render_tab3(meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5, booster_bundle)
    with tab4:
        render_tab4(meta_df, manifest_df, cleaning_summary)


if __name__ == "__main__":
    main()
