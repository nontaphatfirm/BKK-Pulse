"""Network page: BMA CCTV health audit and maintenance dispatch."""

from __future__ import annotations

from typing import Any

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from i18n import DISTRICT_TH, place_labels, status_label, tr
from ui_helpers import page_header

# 18 distinct pastel / earth tones that read on the dark map and match the rest of the app
SUBNET_PALETTE = (
    "#E3A06F", "#8EB8CC", "#8FBC94", "#E6C77F", "#B7A1D6", "#D9786F",
    "#D9A0B8", "#7FC8B8", "#C9B27C", "#9FA8E0", "#E8B4A0", "#A8D08D",
    "#6FA3C7", "#F0D08A", "#C98FB8", "#89C2A0", "#D6A35C", "#B0BEC5",
)
STATUS_COLORS = {
    "valid": "#8FBC94",
    "frozen": "#E0B36A",
    "white_error": "#cbd5e1",
    "manual_excluded": "#B7A1D6",
    "no_signal_error": "#D9786F",
    "corrupt_color": "#D9A0B8",
}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _section(title: str, sub: str = "") -> None:
    sub_html = f"<div class='bkk-sec-sub'>{html.escape(sub)}</div>" if sub else ""
    st.markdown(f"<div class='bkk-sec'>{html.escape(title)}</div>{sub_html}", unsafe_allow_html=True)


def _subnet_table(meta_df: pd.DataFrame) -> pd.DataFrame:
    """One row per subnet: cameras, error rate, colour (biggest subnet gets the first colour)."""
    t = (
        meta_df.groupby("ip_subnet", as_index=False)
        .agg(cams=("cam_id", "count"), frames=("actual_raw_image_count", "sum"), errors=("error_image_count", "sum"))
        .assign(error_rate_pct=lambda d: d["errors"] / d["frames"].clip(lower=1) * 100.0)
        .sort_values(["cams", "ip_subnet"], ascending=[False, True])
        .reset_index(drop=True)
    )
    t["color"] = [SUBNET_PALETTE[i % len(SUBNET_PALETTE)] for i in range(len(t))]
    t["short"] = t["ip_subnet"].str.replace(".x.x", "", regex=False)
    return t


def _subnet_map_section(meta_df: pd.DataFrame) -> None:
    pts = meta_df.dropna(subset=["lat", "lon"]).copy()
    if pts.empty or "ip_subnet" not in pts.columns:
        return
    subs = _subnet_table(pts)
    names = place_labels(pts)
    pts["name"] = pts["cam_id"].map(lambda c: names.get(int(c), str(c)))

    _section(
        tr("Network zones", "โซนเครือข่ายกล้อง"),
        tr("Each colour is one IP subnet. Cameras on the same subnet usually go down together.",
           "แต่ละสีคือ IP subnet หนึ่งกลุ่ม กล้องใน subnet เดียวกันมักล่มพร้อมกัน"),
    )
    c_map, c_bar = st.columns([1.9, 1.0], gap="medium")

    with c_map, st.container(key="mapfs-net"):
        fig = go.Figure()
        # Fog: a soft density glow per subnet, transparent at the edge
        for r in subs.itertuples():
            g = pts[pts["ip_subnet"] == r.ip_subnet]
            fig.add_trace(go.Densitymap(
                lat=g["lat"], lon=g["lon"], z=[1.0] * len(g), radius=50, zmin=0, zmax=1.0,
                colorscale=[[0, _rgba(r.color, 0)], [0.3, _rgba(r.color, 0.3)], [1, _rgba(r.color, 0.62)]],
                showscale=False, hoverinfo="skip", legendgroup=r.ip_subnet, showlegend=False,
            ))
        # Dark casing under every dot so points stay crisp on top of the fog
        fig.add_trace(go.Scattermap(lat=pts["lat"], lon=pts["lon"], mode="markers", marker=dict(size=13, color="#1C1C1E"),
                                    hoverinfo="skip", showlegend=False))
        for r in subs.itertuples():
            g = pts[pts["ip_subnet"] == r.ip_subnet]
            fig.add_trace(go.Scattermap(
                lat=g["lat"], lon=g["lon"], mode="markers", marker=dict(size=9, color=r.color),
                name=f"{r.short} · {r.cams}", legendgroup=r.ip_subnet,
                customdata=list(zip(g["name"], g["cam_id"], g["valid_rate_pct"])),
                hovertemplate=(f"<b>%{{customdata[0]}}</b><br>{r.ip_subnet} · " + tr("Cam", "กล้อง")
                               + " %{customdata[1]}<br>" + tr("Uptime", "ใช้งานได้") + " %{customdata[2]:.1f}%<extra></extra>"),
            ))
        fig.update_layout(
            map=dict(style="carto-darkmatter", center=dict(lat=float(pts["lat"].mean()), lon=float(pts["lon"].mean()) - 0.06), zoom=10.6),
            height=560, margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                title=dict(text=tr("Subnet · cams", "Subnet · กล้อง"), font=dict(size=12, color="rgba(245,245,247,.7)")),
                x=0.01, y=0.99, bgcolor="rgba(28,28,30,0.82)", font=dict(size=11, color="#F5F5F7"), tracegroupgap=0,
                itemclick="toggleothers", itemdoubleclick="toggle",
            ),
        )
        st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})

    with c_bar, st.container(key="card-subnets"):
        st.markdown(
            f"<div class='bkk-sec' style='font-size:1.5rem'>{html.escape(tr('Faulty frames by subnet', 'ภาพเสียแยกตาม subnet'))}</div>"
            f"<div class='bkk-sec-sub'>{html.escape(tr('Higher = that zone fails more often', 'ยิ่งสูง = โซนนั้นเสียบ่อย'))}</div>",
            unsafe_allow_html=True,
        )
        b = subs.sort_values("error_rate_pct")
        bar = go.Figure(go.Bar(
            x=b["error_rate_pct"], y=b["short"] + "  ", orientation="h", marker_color=b["color"],
            text=b["error_rate_pct"].map(lambda v: f"{v:.1f}%"), textposition="outside", cliponaxis=False,
            customdata=list(zip(b["cams"], b["errors"], b["frames"])),
            hovertemplate=tr("%{y}: %{x:.1f}% faulty<br>%{customdata[0]} cams · %{customdata[1]:,} of %{customdata[2]:,} frames<extra></extra>",
                             "%{y}: เสีย %{x:.1f}%<br>%{customdata[0]} กล้อง · %{customdata[1]:,} จาก %{customdata[2]:,} ภาพ<extra></extra>"),
        ))
        bar.update_layout(height=470, margin=dict(l=12, r=40, t=0, b=0), showlegend=False,
                          xaxis=dict(title=tr("Faulty frames (%)", "ภาพเสีย (%)"), gridcolor="rgba(255,255,255,.06)"),
                          yaxis=dict(tickfont=dict(size=12)))
        st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})
    st.caption(tr("Click a subnet in the map legend to show only that zone · double-click to hide one.",
                  "คลิก subnet ในคำอธิบายแผนที่เพื่อดูเฉพาะโซนนั้น · ดับเบิลคลิกเพื่อซ่อน"))


_TH_DAYS = ("จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา.")
_TH_MONTHS = ("ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.")


def _day_label(d: pd.Timestamp) -> str:
    return tr(f"{d:%a %d %b}", f"{_TH_DAYS[d.weekday()]} {d.day} {_TH_MONTHS[d.month - 1]}")


def _availability_section(manifest_df: pd.DataFrame) -> None:
    _section(
        tr("Hourly availability · 7 days", "ภาพที่ใช้ได้รายชั่วโมง · 7 วัน"),
        tr("Frames received each hour from all cameras, by condition · recorded 06:00–21:00 daily, so first and last hours are short.",
           "จำนวนภาพที่ได้รับแต่ละชั่วโมงจากทุกกล้อง แยกตามสภาพภาพ · เก็บทุกวัน 06:00–21:00 ชั่วโมงแรกและสุดท้ายจึงสั้นกว่า"),
    )
    tmp = manifest_df[["timestamp", "status"]].copy()
    tmp["date_hr"] = tmp["timestamp"].dt.floor("h")
    hr = tmp.groupby(["date_hr", "status"], as_index=False).size().rename(columns={"size": "frames"})
    totals = hr.groupby("date_hr")["frames"].sum()

    fig = go.Figure()
    order = ["valid", "frozen", "manual_excluded", "white_error", "no_signal_error", "corrupt_color"]
    for stt in order + [x for x in hr["status"].unique() if x not in order]:
        d = hr[hr["status"] == stt]
        if d.empty:
            continue
        fig.add_trace(go.Bar(
            x=d["date_hr"], y=d["frames"], name=status_label(stt), marker_color=STATUS_COLORS.get(stt, "#94a3b8"),
            marker_line_width=0,
            hovertemplate="%{x|%a %d %b · %H:00}<br>" + status_label(stt) + ": %{y:,}<extra></extra>",
        ))
    # Day separators + day names
    days = pd.to_datetime(sorted(manifest_df["timestamp"].dt.normalize().unique()))
    for d in days[1:]:
        fig.add_vline(x=d + pd.Timedelta(hours=6) - pd.Timedelta(minutes=30), line_color="rgba(245,245,247,.18)", line_width=1)
    # Feed outage: the hour with the fewest frames on 27 Aug
    out_day = totals[totals.index.normalize() == pd.Timestamp("2026-08-27")]
    if not out_day.empty:
        x_out = out_day.idxmin()
        fig.add_annotation(x=x_out, y=float(totals.max()) * 0.97, text=tr("City-wide feed outage", "ระบบส่วนกลางล่ม"),
                           showarrow=True, arrowhead=2, ay=-30, font=dict(size=13, color="#F5F5F7"),
                           bgcolor="rgba(28,28,30,.85)", bordercolor="rgba(217,120,111,.7)", borderpad=4)
    fig.update_layout(
        barmode="stack", bargap=0.08, height=460, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=13), traceorder="normal"),
        yaxis=dict(title=tr("Frames per hour", "ภาพต่อชั่วโมง"), gridcolor="rgba(255,255,255,.06)"),
        xaxis=dict(
            rangebreaks=[dict(bounds=[22, 6], pattern="hour")],
            tickvals=[d + pd.Timedelta(hours=13) for d in days],
            ticktext=[_day_label(d) for d in days], tickfont=dict(size=13), showgrid=False,
        ),
    )
    with st.container(key="card-avail"):
        st.plotly_chart(fig, width="stretch")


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

    _subnet_map_section(meta_df)
    _availability_section(manifest_df)

    _section(tr("Repair these first", "ควรซ่อมก่อน"),
             tr("Cameras with the most faulty frames over the 7 days", "กล้องที่มีภาพเสียมากที่สุดใน 7 วัน"))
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

    short = place_labels(meta_df)
    loc_col = "place"
    ranked[loc_col] = ranked["cam_id"].map(lambda c: short.get(int(c), str(c)))
    slim = ranked.head(20).copy()
    if tr("en", "th") == "th":
        slim["district"] = slim["district"].map(lambda d: DISTRICT_TH.get(str(d), d))
    slim_disp = slim[["cam_id", loc_col, "district", "valid_rate_pct", "error_image_count", "main_defects"]].rename(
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
        data=ranked[ranked["error_image_count"] > 0].drop(columns=["place"]).to_csv(index=False).encode("utf-8"),
        file_name="bma_cctv_maintenance_dispatch.csv",
        mime="text/csv",
        icon=":material/download:",
    )
