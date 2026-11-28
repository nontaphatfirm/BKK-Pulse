"""Tab 4: BMA CCTV Network Health & Infrastructure Audit."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from i18n import tr


def _summarize_main_defects(row: pd.Series) -> str:
    parts: list[str] = []
    for col, lbl in (
        ("frozen_image_count", tr("Frozen", "ภาพค้าง")),
        ("white_error_count", tr("White Screen", "จอขาว")),
        ("manual_excluded_count", tr("Blurry / QA Excluded", "ภาพเสีย/มัว")),
        ("no_signal_error_count", tr("No Signal", "ไม่มีสัญญาณ")),
        ("corrupt_color_count", tr("Corrupt Color", "สีเพี้ยน")),
    ):
        val = int(row.get(col, 0) or 0)
        if val > 0:
            parts.append(f"{lbl} ({val})")
    return ", ".join(parts) if parts else tr("Normal", "ปกติ")


def render_tab4(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    cleaning_summary: dict[str, Any],
) -> None:
    st.caption(
        tr(
            "Network health audit across all 100 Bangkok CCTV cameras with prioritized maintenance dispatch.",
            "สรุปผลการตรวจสุขภาพกล้อง CCTV ทั้ง 100 จุด และจัดลำดับกล้องที่ กทม. ควรส่งช่างไปซ่อมบำรุงก่อน",
        )
    )

    total_raw = int(cleaning_summary.get("total_raw_images", len(manifest_df)))
    status_counts = cleaning_summary.get("status_counts", manifest_df["status"].value_counts().to_dict())
    valid_cnt = int(status_counts.get("valid", 0))
    err_cnt = max(0, total_raw - valid_cnt)
    need_repair_cnt = int((meta_df["valid_rate_pct"] < 95.0).sum())

    k1, k2, k3 = st.columns(3)
    k1.metric(
        tr("✅ Valid Frame Uptime", "✅ ภาพใช้งานได้ปกติ"),
        f"{valid_cnt/max(total_raw,1)*100:.1f}%",
        tr(f"{valid_cnt:,} of {total_raw:,} frames", f"{valid_cnt:,} จาก {total_raw:,} ภาพ"),
    )
    k2.metric(
        tr("⚠️ Faulty / Rejected Frames", "⚠️ ภาพเสียทั้งหมด"),
        tr(f"{err_cnt:,} frames", f"{err_cnt:,} ภาพ"),
        tr(f"{err_cnt/max(total_raw,1)*100:.1f}% (frozen / white / no-signal)", f"{err_cnt/max(total_raw,1)*100:.1f}% (ค้าง/จอขาว/สัญญาณขาด)"),
    )
    k3.metric(
        tr("🔧 Priority Repair (<95%)", "🔧 กล้องที่ควรเร่งซ่อม (<95%)"),
        tr(f"{need_repair_cnt} cameras", f"{need_repair_cnt} ตัว"),
        tr("Out of 100 cameras", "จากทั้งหมด 100 กล้อง"),
    )

    st.divider()
    c_time, c_sub = st.columns([1.3, 1.0])
    with c_time:
        st.markdown(tr("**1. 7-Day Hourly Frame Availability**", "**1. ความพร้อมใช้งานของภาพตลอด 7 วัน**"))
        st.caption(
            tr(
                "Green = valid frames · Aug 27 morning gap marks a city-wide BMA ingestion outage.",
                "สีเขียว = ภาพปกติ · ช่องโหว่เช้า `27 ส.ค.` คือช่วงระบบส่วนกลาง กทม. ขัดข้องพร้อมกัน",
            )
        )
        tmp = manifest_df.copy()
        tmp["date_hr"] = tmp["timestamp"].dt.floor("h")
        hr_avail = tmp.groupby(["date_hr", "status"], as_index=False).size().rename(columns={"size": "frames"})
        fig_av = px.bar(
            hr_avail,
            x="date_hr",
            y="frames",
            color="status",
            color_discrete_map={
                "valid": "#10b981",
                "frozen": "#f59e0b",
                "white_error": "#e2e8f0",
                "manual_excluded": "#a855f7",
                "no_signal_error": "#ef4444",
                "corrupt_color": "#ec4899",
            },
            labels={
                "date_hr": tr("Date & Hour", "วัน-เวลา"),
                "frames": tr("Frames", "จำนวนภาพ"),
                "status": tr("Status", "สถานะ"),
            },
            height=330,
        )
        fig_av.add_annotation(
            x="2026-08-27 07:00",
            y=350,
            text=tr("Central Feed Outage", "ระบบส่วนกลางล่ม"),
            showarrow=True,
            arrowhead=2,
        )
        fig_av.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_av, use_container_width=True)

    with c_sub:
        st.markdown(tr("**2. Highest Fault-Rate IP Subnets**", "**2. วงเครือข่าย (IP Subnet) ที่เสียบ่อยสุด**"))
        st.caption(
            tr(
                "Separates isolated camera hardware faults from zone-wide network failures.",
                "ช่วยแยกแยะว่าเสียแค่กล้องตัวเดียว หรือเครือข่ายล่มทั้งโซน",
            )
        )
        sub_err = (
            meta_df.groupby("ip_subnet", as_index=False)[["actual_raw_image_count", "error_image_count"]]
            .sum()
            .assign(error_rate_pct=lambda d: d["error_image_count"] / d["actual_raw_image_count"].clip(lower=1) * 100.0)
            .sort_values("error_rate_pct", ascending=False)
            .head(10)
        )
        fig_sub = px.bar(
            sub_err.iloc[::-1],
            x="error_rate_pct",
            y="ip_subnet",
            orientation="h",
            hover_data=["error_image_count", "actual_raw_image_count"],
            labels={"error_rate_pct": tr("Error Rate (%)", "อัตราภาพเสีย (%)"), "ip_subnet": "IP Subnet"},
            height=330,
            color="error_rate_pct",
            color_continuous_scale="OrRd",
        )
        fig_sub.update_layout(margin=dict(l=10, r=10, t=10, b=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_sub, use_container_width=True)

    st.divider()
    st.markdown(tr("**3. Top 20 Maintenance Priority Cameras**", "**3. กล้องที่ควรส่งช่างซ่อมก่อน (Top 20 Maintenance Priority)**"))
    disp_cols = [
        "cam_id",
        "location_en",
        "location_th",
        "district",
        "ip_subnet",
        "actual_raw_image_count",
        "valid_image_count",
        "error_image_count",
        "frozen_image_count",
        "white_error_count",
        "no_signal_error_count",
        "corrupt_color_count",
    ]
    if "manual_excluded_count" in meta_df.columns:
        disp_cols.append("manual_excluded_count")
    disp_cols.extend(["img_width", "img_height", "valid_rate_pct"])

    ranked = meta_df[disp_cols].sort_values(["error_image_count", "valid_rate_pct"], ascending=[False, True]).reset_index(drop=True)
    ranked["main_defects"] = ranked.apply(_summarize_main_defects, axis=1)

    loc_col = "location_th" if tr("en", "th") == "th" else "location_en"
    slim_disp = ranked.head(20)[["cam_id", loc_col, "district", "valid_rate_pct", "error_image_count", "main_defects"]].rename(
        columns={
            "cam_id": tr("Cam", "กล้อง"),
            loc_col: tr("Location", "จุดติดตั้ง"),
            "district": tr("District", "เขต"),
            "valid_rate_pct": tr("Uptime (%)", "ใช้งานได้ (%)"),
            "error_image_count": tr("Faults (frames)", "ภาพเสีย (ภาพ)"),
            "main_defects": tr("Primary Defects", "อาการหลักที่พบ"),
        }
    )
    st.dataframe(slim_disp, use_container_width=True, hide_index=True)

    st.download_button(
        tr("📥 Download Full Maintenance Dispatch (.csv)", "📥 ดาวน์โหลดใบงานแจ้งซ่อมกล้องฉบับเต็ม (.csv)"),
        data=ranked[ranked["error_image_count"] > 0].to_csv(index=False).encode("utf-8"),
        file_name="bma_cctv_maintenance_dispatch.csv",
        mime="text/csv",
    )
