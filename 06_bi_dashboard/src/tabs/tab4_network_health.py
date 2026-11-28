"""Network page: BMA CCTV health audit and maintenance dispatch."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from i18n import status_label, tr
from ui_helpers import SEQUENTIAL_SCALE, page_header


def _summarize_main_defects(row: pd.Series) -> str:
    parts: list[str] = []
    for col, lbl in (
        ("frozen_image_count", tr("Frozen", "ภาพค้าง")),
        ("white_error_count", tr("White screen", "จอขาว")),
        ("manual_excluded_count", tr("Blurry / QA excluded", "ภาพมัว / คัดออก")),
        ("no_signal_error_count", tr("No signal", "ไม่มีสัญญาณ")),
        ("corrupt_color_count", tr("Corrupt colour", "สีเพี้ยน")),
    ):
        val = int(row.get(col, 0) or 0)
        if val > 0:
            parts.append(f"{lbl} ({val})")
    return ", ".join(parts) if parts else tr("Normal", "ปกติ")


def render_camera_health(
    meta_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    cleaning_summary: dict[str, Any],
) -> None:
    page_header(
        tr("Camera health", "สุขภาพกล้อง"),
        tr("Uptime across all 100 CCTV cameras, and which ones to repair first.", "สถานะกล้อง CCTV ทั้ง 100 จุด และกล้องที่ควรซ่อมก่อน"),
    )

    total_raw = int(cleaning_summary.get("total_raw_images", len(manifest_df)))
    status_counts = cleaning_summary.get("status_counts", manifest_df["status"].value_counts().to_dict())
    valid_cnt = int(status_counts.get("valid", 0))
    err_cnt = max(0, total_raw - valid_cnt)
    need_repair_cnt = int((meta_df["valid_rate_pct"] < 95.0).sum())

    k1, k2, k3 = st.columns(3)
    k1.metric(
        tr("Uptime", "ภาพใช้งานได้"),
        f"{valid_cnt/max(total_raw,1)*100:.1f}%",
        tr(f"{valid_cnt:,} of {total_raw:,} frames", f"{valid_cnt:,} จาก {total_raw:,} ภาพ"),
        delta_color="off",
        delta_arrow="off", border=True
    )
    k2.metric(
        tr("Faulty frames", "ภาพเสีย"),
        f"{err_cnt:,}",
        tr(f"{err_cnt/max(total_raw,1)*100:.1f}% · frozen, white, no signal", f"{err_cnt/max(total_raw,1)*100:.1f}% · ค้าง, จอขาว, ไม่มีสัญญาณ"),
        delta_color="off",
        delta_arrow="off", border=True
    )
    k3.metric(
        tr("Need repair", "ควรซ่อม"),
        tr(f"{need_repair_cnt} cameras", f"{need_repair_cnt} กล้อง"),
        tr("uptime below 95%", "ใช้งานได้ต่ำกว่า 95%"),
        delta_color="off",
        delta_arrow="off", border=True
    )

    c_time, c_sub = st.columns([1.3, 1.0])
    with c_time:
        st.subheader(tr("Hourly availability · 7 days", "ภาพที่ใช้ได้รายชั่วโมง · 7 วัน"), anchor=False)
        st.caption(tr("Green = valid · Aug 27 morning gap = city-wide feed outage", "เขียว = ปกติ · ช่องว่างเช้า 27 ส.ค. = ระบบส่วนกลางล่ม"))
        tmp = manifest_df.copy()
        tmp["date_hr"] = tmp["timestamp"].dt.floor("h")
        hr_avail = tmp.groupby(["date_hr", "status"], as_index=False).size().rename(columns={"size": "frames"})
        status_colors = {
            "valid": "#8FBC94",
            "frozen": "#E0B36A",
            "white_error": "#cbd5e1",
            "manual_excluded": "#B7A1D6",
            "no_signal_error": "#D9786F",
            "corrupt_color": "#D9A0B8",
        }
        hr_avail["status_lbl"] = hr_avail["status"].map(status_label)
        fig_av = px.bar(
            hr_avail,
            x="date_hr",
            y="frames",
            color="status_lbl",
            color_discrete_map={status_label(k): v for k, v in status_colors.items()},
            labels={
                "date_hr": "",
                "frames": tr("Frames", "จำนวนภาพ"),
                "status_lbl": "",
            },
            height=400,
        )
        fig_av.add_annotation(
            x="2026-08-27 07:00",
            y=350,
            text=tr("Feed outage", "ระบบล่ม"),
            showarrow=True,
            arrowhead=2,
        )
        fig_av.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_av, width="stretch")

    with c_sub:
        st.subheader(tr("Worst IP subnets", "IP subnet ที่เสียบ่อยสุด"), anchor=False)
        st.caption(tr("Single-camera faults vs zone-wide network failures", "แยกกล้องเสียตัวเดียว กับเครือข่ายล่มทั้งโซน"))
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
            labels={"error_rate_pct": tr("Error rate (%)", "ภาพเสีย (%)"), "ip_subnet": ""},
            height=400,
            color="error_rate_pct",
            color_continuous_scale=SEQUENTIAL_SCALE,
        )
        fig_sub.update_layout(margin=dict(l=10, r=10, t=10, b=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_sub, width="stretch")

    st.subheader(tr("Repair these first", "ควรซ่อมก่อน"), anchor=False)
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
            "error_image_count": tr("Faulty frames", "ภาพเสีย"),
            "main_defects": tr("Defects", "อาการ"),
        }
    )
    st.dataframe(slim_disp.head(5), width="stretch", hide_index=True)
    with st.expander(tr("Full priority list (top 20)", "รายการทั้งหมด (20 อันดับ)")):
        st.dataframe(slim_disp, width="stretch", hide_index=True)

    st.download_button(
        tr("Download dispatch list (CSV)", "ดาวน์โหลดใบงานซ่อม (CSV)"),
        data=ranked[ranked["error_image_count"] > 0].to_csv(index=False).encode("utf-8"),
        file_name="bma_cctv_maintenance_dispatch.csv",
        mime="text/csv",
        icon=":material/download:",
    )
