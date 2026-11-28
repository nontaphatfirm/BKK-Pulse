"""Tab 2: Corridor Bottlenecks, Macro/Micro Tidal Wave & Urban Road Archetypes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from i18n import tr


def _find_crossover_hours(hours: np.ndarray, diff: np.ndarray) -> list[float]:
    """Return linearly interpolated hours where `Inbound - Outbound` crosses zero."""
    crossings: list[float] = []
    for i in range(len(hours) - 1):
        d0, d1 = float(diff[i]), float(diff[i + 1])
        if (d0 > 0 and d1 <= 0) or (d0 < 0 and d1 >= 0):
            denom = d0 - d1
            frac = d0 / denom if abs(denom) > 1e-9 else 0.5
            crossings.append(float(hours[i] + frac * (hours[i + 1] - hours[i])))
    return crossings


def _fmt_hour_hm(hr_float: float) -> str:
    tot_m = int(round(hr_float * 60))
    return f"{tot_m // 60:02d}:{tot_m % 60:02d}"


def _render_corridor_period_profile(sub_h: pd.DataFrame, piv: pd.DataFrame, order_lbls: list[str]) -> None:
    """Render Morning vs Midday vs Evening spatial profile with zoomed scale and delta mode."""
    period_labels = {
        "morn": tr("🌅 Morning (07:00–09:30)", "🌅 เช้า (07:00–09:30)"),
        "mid": tr("☀️ Midday (11:00–14:30)", "☀️ กลางวัน (11:00–14:30)"),
        "eve": tr("🌆 Evening (16:30–19:30)", "🌆 เย็น (16:30–19:30)"),
    }
    mode_labels = {
        "zoomed_ci": tr("🔍 Zoomed CI Scale", "🔍 สเกลละเอียดตามช่วงข้อมูล (CI)"),
        "delta_midday": tr("📊 Delta vs Midday (Δ)", "📊 เทียบส่วนต่างจากกลางวัน (Δ จากกลางวัน)"),
    }

    hdr_l, hdr_r = st.columns([1.35, 1.45])
    with hdr_l:
        st.markdown(tr("**Corridor Bottleneck Profile: Morning vs Midday vs Evening**", "**โปรไฟล์คอขวดตามแนวถนน: เช้า vs กลางวัน vs เย็น**"))
        st.caption(
            tr(
                "Peaks mark recurring bottlenecks · Vertical grey bars highlight the spread across time periods.",
                "เส้นที่พุ่งสูงตรงแยกไหน = แยกนั้นเป็นคอขวดประจำช่วงเวลานั้น · ขีดเทาแนวตั้ง = ระยะห่างความต่างของช่วงเวลา",
            )
        )
    prof_mode = hdr_r.radio(
        tr("Profile View Mode", "โหมดแสดงผลโปรไฟล์"),
        ["zoomed_ci", "delta_midday"],
        index=0,
        format_func=lambda k: mode_labels[k],
        horizontal=True,
        key="t2_prof_mode",
        label_visibility="collapsed",
    )

    windows = (
        ("morn", 420, 570),
        ("mid", 660, 870),
        ("eve", 990, 1170),
    )
    prof_rows: list[pd.DataFrame] = []
    for p_key, min_lo, min_hi in windows:
        win_df = (
            sub_h[(sub_h["min_day"] >= min_lo) & (sub_h["min_day"] <= min_hi)]
            .groupby("cam_id", as_index=False)["congestion_index"]
            .mean()
        )
        win_df["period_key"] = p_key
        prof_rows.append(win_df)

    prof_all = pd.concat(prof_rows, ignore_index=True)
    cam_lbl_lookup = piv[["cam_id", "cam_lbl", "corridor_order"]].drop_duplicates()
    prof_all = prof_all.merge(cam_lbl_lookup, on="cam_id", how="inner").sort_values("corridor_order")
    if prof_all.empty:
        st.info(tr("No period profile data found for this corridor.", "ไม่พบข้อมูลโปรไฟล์รายช่วงเวลาสำหรับสายนี้"))
        return

    prof_piv = prof_all.pivot(index="cam_lbl", columns="period_key", values="congestion_index").reindex(index=order_lbls)
    present_cols = [c for c in ("morn", "mid", "eve") if c in prof_piv.columns]
    if not present_cols:
        st.info(tr("No period profile data found for this corridor.", "ไม่พบข้อมูลโปรไฟล์รายช่วงเวลาสำหรับสายนี้"))
        return

    spread_series = prof_piv[present_cols].max(axis=1) - prof_piv[present_cols].min(axis=1)
    top_spread_cam = str(spread_series.idxmax()) if spread_series.notna().any() else ""
    top_spread_val = float(spread_series.max()) if spread_series.notna().any() else 0.0

    if prof_mode == "zoomed_ci":
        vals = prof_all["congestion_index"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        vmin = float(np.min(vals)) if len(vals) else 0.0
        vmax = float(np.max(vals)) if len(vals) else 95.0
        y_lo = max(0, int(np.floor((vmin - 4.0) / 5.0) * 5))
        y_hi = min(100, int(np.ceil((vmax + 5.0) / 5.0) * 5))
        if y_hi - y_lo < 20:
            y_hi = min(100, y_lo + 20)
            if y_hi - y_lo < 20:
                y_lo = max(0, y_hi - 20)

        fig_prof = go.Figure()
        seg_x: list[str | None] = []
        seg_y: list[float | None] = []
        for cam_lbl in prof_piv.index:
            row_vals = prof_piv.loc[cam_lbl, present_cols].dropna()
            if len(row_vals) >= 2:
                seg_x.extend([cam_lbl, cam_lbl, None])
                seg_y.extend([float(row_vals.min()), float(row_vals.max()), None])
        if seg_x:
            fig_prof.add_trace(
                go.Scatter(
                    x=seg_x,
                    y=seg_y,
                    mode="lines",
                    line=dict(color="rgba(148,163,184,0.55)", width=3),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        trace_styles = (
            ("morn", "#f59e0b", "solid", 2.8, 8),
            ("mid", "#10b981", "dash", 2.0, 7),
            ("eve", "#ef4444", "solid", 2.8, 8),
        )
        for p_key, col, dash_s, lw, msz in trace_styles:
            if p_key in prof_piv.columns:
                p_lbl = period_labels[p_key]
                fig_prof.add_trace(
                    go.Scatter(
                        x=prof_piv.index.tolist(),
                        y=prof_piv[p_key].tolist(),
                        mode="lines+markers",
                        name=p_lbl,
                        line=dict(color=col, width=lw, dash=dash_s),
                        marker=dict(size=msz),
                        hovertemplate="%{y:.1f} CI<extra>" + p_lbl + "</extra>",
                    )
                )

        if y_hi >= 75 >= y_lo:
            fig_prof.add_hline(y=75, line_dash="dot", line_color="#ef4444", annotation_text=tr("Gridlock 75+", "วิกฤต 75+"))

        fig_prof.update_layout(
            height=440,
            margin=dict(l=10, r=10, t=22, b=10),
            hovermode="x unified",
            xaxis_title=tr("Intersections (Inner City → Outer Suburbs)", "เรียงแยกจากในเมือง → นอกเมือง"),
            xaxis_tickangle=-25,
            yaxis=dict(
                range=[y_lo, y_hi],
                dtick=5,
                showgrid=True,
                gridcolor="rgba(148,163,184,0.25)",
                title=tr("Mean Congestion Index (CI)", "คะแนนรถติดเฉลี่ย (CI)"),
            ),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_prof, use_container_width=True)
        spread_note = (
            tr(
                f" · Largest time-of-day swing: **`{top_spread_cam}`** (`{top_spread_val:.1f} CI` spread)",
                f" · แยกที่ช่วงเช้า–กลางวัน–เย็นต่างกันสุด: **`{top_spread_cam}`** (ห่าง `{top_spread_val:.1f} CI`)",
            )
            if top_spread_cam
            else ""
        )
        st.caption(
            tr(
                f"📏 Auto-zoomed Y-axis to **`{y_lo}–{y_hi} CI`** (5-pt grid) to reveal period separation{spread_note}",
                f"📏 ปรับสเกลแกน Y อัตโนมัติอยู่ที่ **`{y_lo}–{y_hi} CI`** (ขีดละ 5 คะแนน) เพื่อขับเน้นความต่างระหว่างช่วงเวลา{spread_note}",
            )
        )
    else:
        if "mid" not in prof_piv.columns:
            st.info(tr("Midday baseline (11:00–14:30) unavailable for this corridor.", "ไม่มีข้อมูลช่วงกลางวัน (11:00–14:30) สำหรับเทียบส่วนต่างในสายนี้"))
            return
        delta_df = prof_piv.dropna(subset=["mid"]).copy()
        if delta_df.empty:
            st.info(tr("Midday baseline (11:00–14:30) unavailable for this corridor.", "ไม่มีข้อมูลช่วงกลางวัน (11:00–14:30) สำหรับเทียบส่วนต่างในสายนี้"))
            return

        fig_delta = go.Figure()
        bar_vals: list[float] = []
        for p_key, bar_name, col in (
            ("morn", tr("🌅 Morning − Midday", "🌅 เช้า − กลางวัน"), "#f59e0b"),
            ("eve", tr("🌆 Evening − Midday", "🌆 เย็น − กลางวัน"), "#ef4444"),
        ):
            if p_key in delta_df.columns:
                diff_s = delta_df[p_key] - delta_df["mid"]
                bar_vals.extend(diff_s.dropna().tolist())
                fig_delta.add_trace(
                    go.Bar(
                        x=delta_df.index.tolist(),
                        y=diff_s.tolist(),
                        name=bar_name,
                        marker_color=col,
                        hovertemplate="%{y:+.1f} CI<extra>" + bar_name + "</extra>",
                    )
                )

        max_abs = max((abs(v) for v in bar_vals), default=10.0)
        dtick_val = 2 if max_abs <= 15.0 else 5
        fig_delta.add_hline(y=0, line_width=1.4, line_color="#64748b", annotation_text=tr("Midday Baseline (0)", "ฐานกลางวัน (0)"))
        fig_delta.update_layout(
            height=440,
            barmode="group",
            margin=dict(l=10, r=10, t=22, b=10),
            hovermode="x unified",
            xaxis_title=tr("Intersections (Inner City → Outer Suburbs)", "เรียงแยกจากในเมือง → นอกเมือง"),
            xaxis_tickangle=-25,
            yaxis=dict(
                dtick=dtick_val,
                showgrid=True,
                gridcolor="rgba(148,163,184,0.25)",
                title=tr("Delta vs Midday (Δ CI)", "ส่วนต่างจากช่วงกลางวัน (Δ CI)"),
            ),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_delta, use_container_width=True)
        st.caption(
            tr(
                "📊 Comparing **Peak Hour − Midday Baseline (11:00–14:30)** per camera — positive (+) = peak surge, negative (−) = lighter than midday.",
                "📊 เทียบ **ชั่วโมงเร่งด่วน − ฐานกลางวัน (11:00–14:30)** ของแต่ละแยกโดยตรง — ค่าบวก (+) = รถติดพุ่งกว่ากลางวัน · ค่าลบ (−) = โล่งกว่ากลางวัน",
            )
        )


def render_tab2(t4: dict[str, pd.DataFrame]) -> None:
    heatmap_df = t4.get("corridor_spacetime_heatmap", pd.DataFrame())
    corridor_order_df = t4.get("corridor_camera_order", pd.DataFrame())
    macro_df = t4.get("macro_directional_flow", pd.DataFrame())
    fb_df = t4.get("footbridge_tidal_flow", pd.DataFrame())
    clust_df = t4.get("camera_clusters_pca", pd.DataFrame())

    sub1, sub2, sub3 = st.tabs(
        [
            tr("🔥 Corridor Waves & Bottlenecks", "🔥 คลื่นรถติด & คอขวดรายถนน"),
            tr("🔄 Tidal Flow & Reversible Lanes", "🔄 คลื่นเข้า-ออกเมือง & เลนสวน"),
            tr("🧭 4 Urban Road Archetypes", "🧭 ประเภทถนน 4 สไตล์"),
        ]
    )

    # -------------------------------------------------------------------------
    # Sub-Tab 1: Corridor Space-Time Heatmap (30-min smoothed + Surge mode)
    # -------------------------------------------------------------------------
    with sub1:
        if not heatmap_df.empty:
            corridor_counts = (
                heatmap_df.groupby("corridor")["cam_id"]
                .nunique()
                .sort_values(ascending=False)
            )
            corridors = corridor_counts.index.tolist()
            hm_mode_labels = {
                "surge": tr("🌊 Relative Peak Wave (Surge Δ)", "🌊 คลื่นพีคเทียบปกติของแยก (Surge Δ)"),
                "raw_ci": tr("🔥 Observed CI (0–100)", "🔥 คะแนนรถติดจริง (CI 0–100)"),
            }

            corr_opt_labels = {
                c: tr(f"{c} ({int(corridor_counts[c])} cams)", f"{c} ({int(corridor_counts[c])} กล้อง)")
                for c in corridors
            }
            day_opt_labels = {
                "Weekday": tr("Weekday (Mon–Fri)", "วันทำงาน (จ.–ศ.)"),
                "Weekend": tr("Weekend (Sat–Sun)", "วันหยุด (ส.–อา.)"),
            }
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.45, 0.95, 1.4])
                sel_corr = c1.selectbox(
                    tr("Select Major Corridor", "เลือกถนนสายหลัก"),
                    corridors,
                    index=0,
                    format_func=lambda c: corr_opt_labels.get(c, str(c)),
                    key="t2_corr",
                )
                day_type = c2.radio(
                    tr("Day Regime", "ประเภทวัน"),
                    ["Weekday", "Weekend"],
                    format_func=lambda d: day_opt_labels[d],
                    horizontal=True,
                    key="t2_daytype",
                )
                hm_mode = c3.radio(
                    tr("Color Scale Mode", "มุมมองสี"),
                    ["surge", "raw_ci"],
                    index=0,
                    format_func=lambda k: hm_mode_labels[k],
                    horizontal=True,
                    key="t2_hm_mode",
                    help=tr(
                        "Surge Δ subtracts each camera's daily mean so simultaneous corridor waves stand out clearly.",
                        "Surge Δ = หักค่าเฉลี่ยของแต่ละแยกออก เพื่อขับเน้นช่วงเวลาที่รถติดลามพร้อมกันหลายแยกให้เห็นชัด",
                    ),
                )
            is_wknd = day_type == "Weekend"

            sub_h = heatmap_df[(heatmap_df["corridor"] == sel_corr) & (heatmap_df["is_weekend"] == is_wknd)].copy()
            if not sub_h.empty:
                ts_s = pd.to_datetime(sub_h["timestamp_10m"])
                sub_h["min_day"] = (ts_s.dt.hour * 60 + ts_s.dt.minute).astype(int)
                sub_h["slot_min"] = (ts_s.dt.hour * 60 + (ts_s.dt.minute // 30) * 30).astype(int)
                sub_h = sub_h[(sub_h["slot_min"] >= 360) & (sub_h["slot_min"] < 1260)].copy()
                sub_h["time_30m"] = sub_h["slot_min"].map(lambda m: f"{int(m)//60:02d}:{int(m)%60:02d}")
                sub_h["hour"] = ts_s.dt.hour

                if not corridor_order_df.empty and {"cam_id", "cum_dist_km"}.issubset(corridor_order_df.columns):
                    dist_map = corridor_order_df.set_index("cam_id")["cum_dist_km"].to_dict()
                    sub_h["cum_dist_km"] = sub_h["cam_id"].map(dist_map)
                else:
                    sub_h["cum_dist_km"] = np.nan

                def _cam_axis_label(r: pd.Series) -> str:
                    dist_txt = f"{r['cum_dist_km']:.1f}km · " if pd.notna(r["cum_dist_km"]) else ""
                    dir_tag = " [In]" if r["direction"] == "Inbound" else (" [Out]" if r["direction"] == "Outbound" else "")
                    return f"{dist_txt}C{int(r['cam_id'])}{dir_tag} {str(r['location_en'])[:18]}"

                piv = (
                    sub_h.groupby(["corridor_order", "cam_id", "location_en", "direction", "cum_dist_km", "slot_min", "time_30m"], as_index=False, dropna=False)["congestion_index"]
                    .mean()
                    .sort_values(["corridor_order", "slot_min"])
                )
                piv["cam_lbl"] = piv.apply(_cam_axis_label, axis=1)
                order_lbls = piv[["corridor_order", "cam_lbl"]].drop_duplicates().sort_values("corridor_order")["cam_lbl"].tolist()
                time_cols = [f"{m // 60:02d}:{m % 60:02d}" for m in range(360, 1260, 30)]

                mat_ci = piv.pivot(index="cam_lbl", columns="time_30m", values="congestion_index").reindex(index=order_lbls, columns=time_cols)

                arr_ci = mat_ci.to_numpy(dtype=float)
                if np.isfinite(arr_ci).any():
                    r_idx, c_idx = np.unravel_index(int(np.nanargmax(arr_ci)), arr_ci.shape)
                    peak_cam_lbl = order_lbls[r_idx]
                    peak_time_lbl = time_cols[c_idx]
                    peak_val = float(arr_ci[r_idx, c_idx])
                else:
                    peak_cam_lbl, peak_time_lbl, peak_val = order_lbls[0], "17:30", 0.0

                x_lbl = tr("Time (30-min Bins)", "เวลา (ทุก 30 นาที)")
                y_lbl = tr("Camera Position (Inner City → Outer Suburbs)", "ตำแหน่งกล้อง (เรียงจากในเมือง → นอกเมือง)")
                if hm_mode == "surge":
                    mat_plot = mat_ci.sub(mat_ci.mean(axis=1), axis=0)
                    arr_p = mat_plot.to_numpy(dtype=float)
                    zmax_d = max(12.0, float(np.nanmax(np.abs(arr_p))) if np.isfinite(arr_p).any() else 15.0)
                    fig_hm = px.imshow(
                        mat_plot,
                        aspect="auto",
                        color_continuous_scale="RdBu_r",
                        zmin=-zmax_d,
                        zmax=zmax_d,
                        labels=dict(x=x_lbl, y=y_lbl, color=tr("Surge (±CI)", "ต่างจากปกติ (±CI)")),
                        height=390,
                    )
                else:
                    fig_hm = px.imshow(
                        mat_ci,
                        aspect="auto",
                        color_continuous_scale="YlOrRd",
                        zmin=15,
                        zmax=75,
                        labels=dict(x=x_lbl, y=y_lbl, color=tr("Congestion (CI)", "คะแนนรถติด (CI)")),
                        height=390,
                    )

                for t_ref in ("07:00", "09:30", "16:30", "19:30"):
                    if t_ref in time_cols:
                        fig_hm.add_vline(x=time_cols.index(t_ref), line_dash="dot", line_color="rgba(15,23,42,0.45)", line_width=1)

                fig_hm.add_trace(
                    go.Scatter(
                        x=[peak_time_lbl],
                        y=[peak_cam_lbl],
                        mode="markers+text",
                        text=[tr("★ Bottleneck #1", "★ คอขวด #1")],
                        textposition="top center",
                        textfont=dict(color="#111827", size=11),
                        marker=dict(symbol="star", size=14, color="#facc15", line=dict(color="#111827", width=1.2)),
                        showlegend=False,
                        hovertemplate=tr(
                            f"Peak Bottleneck: {peak_cam_lbl}<br>Time {peak_time_lbl} ({peak_val:.0f} CI)<extra></extra>",
                            f"คอขวดหนักสุด: {peak_cam_lbl}<br>เวลา {peak_time_lbl} ({peak_val:.0f} CI)<extra></extra>",
                        ),
                    )
                )
                fig_hm.update_layout(margin=dict(l=10, r=10, t=12, b=10))

                cam_morn = sub_h[(sub_h["min_day"] >= 420) & (sub_h["min_day"] <= 570)]["congestion_index"].mean()
                cam_eve = sub_h[(sub_h["min_day"] >= 990) & (sub_h["min_day"] <= 1170)]["congestion_index"].mean()
                rush_txt = (
                    tr(f"Evening peak heavier than morning ({cam_eve:.0f} vs {cam_morn:.0f} CI)", f"ช่วงเย็นหนักกว่าเช้า ({cam_eve:.0f} vs {cam_morn:.0f} CI)")
                    if cam_eve >= cam_morn
                    else tr(f"Morning peak heavier than evening ({cam_morn:.0f} vs {cam_eve:.0f} CI)", f"ช่วงเช้าหนักกว่าเย็น ({cam_morn:.0f} vs {cam_eve:.0f} CI)")
                )
                st.info(
                    tr(
                        f"💡 **{sel_corr} Summary:** #1 bottleneck is **`{peak_cam_lbl}`** around **{peak_time_lbl}** (`{peak_val:.0f} / 100`) · {rush_txt}",
                        f"💡 **สรุปสาย {sel_corr}:** คอขวดหนักสุดคือ **`{peak_cam_lbl}`** ช่วง **{peak_time_lbl} น.** (`{peak_val:.0f} / 100`) · ภาพรวมสายนี้ {rush_txt}",
                    )
                )
                st.plotly_chart(fig_hm, use_container_width=True)

                _render_corridor_period_profile(sub_h=sub_h, piv=piv, order_lbls=order_lbls)
            else:
                st.info(tr("No heatmap records for this corridor and day type.", "ไม่พบข้อมูลสำหรับถนนและประเภทวันที่เลือก"))
        else:
            st.info(tr("Heatmap table missing. Run Stage 04 first.", "ไม่พบข้อมูล Heatmap (กรุณารัน Task 04 ก่อน)"))

    # -------------------------------------------------------------------------
    # Sub-Tab 2: Macro Tidal Flow (Morning In / Evening Out) & 6 Footbridges
    # -------------------------------------------------------------------------
    with sub2:
        tidal_day_labels = {
            "Weekday": tr("Weekday (Mon–Fri) — Clear Inbound/Outbound Wave", "วันทำงาน (จ.–ศ.) — เห็นคลื่นเข้า-ออกเมืองชัดที่สุด"),
            "Weekend": tr("Weekend (Sat–Sun)", "วันหยุด (ส.–อา.)"),
        }
        tidal_day = st.radio(
            tr("Day Regime (Applies to Bangkok Macro & 6 Footbridges)", "ประเภทวัน (ใช้กับทั้งภาพรวม กทม. และ 6 สะพานลอย)"),
            ["Weekday", "Weekend"],
            format_func=lambda d: tidal_day_labels[d],
            horizontal=True,
            key="t2_tidal_daytype",
        )
        tidal_wknd = tidal_day == "Weekend"

        st.markdown(tr("### 1. City-Wide Tidal Wave: Morning Inbound vs Evening Outbound", "### 1. คลื่นจราจรทั้ง กทม.: เช้าคนเข้าเมือง — เย็นคนกลับบ้าน"))
        if not macro_df.empty:
            sub_m = (
                macro_df[(macro_df["is_weekend"] == tidal_wknd) & (macro_df["direction"].isin(["Inbound", "Outbound"])) & (macro_df["hour"] <= 20)]
                .pivot(index="hour", columns="direction", values="mean_congestion")
                .reset_index()
                .sort_values("hour")
            )
            if not sub_m.empty and {"Inbound", "Outbound"}.issubset(sub_m.columns):
                sub_m["net_in_minus_out"] = sub_m["Inbound"] - sub_m["Outbound"]
                morn_diff = float(sub_m.loc[(sub_m["hour"] >= 6) & (sub_m["hour"] <= 10), "net_in_minus_out"].mean())
                eve_diff = float(sub_m.loc[(sub_m["hour"] >= 17) & (sub_m["hour"] <= 19), "net_in_minus_out"].mean())
                crossings = _find_crossover_hours(sub_m["hour"].to_numpy(dtype=float), sub_m["net_in_minus_out"].to_numpy(dtype=float))
                cross_txt = (
                    tr(
                        f" · 🔄 Direction flips from Inbound to Outbound at **`{_fmt_hour_hm(crossings[0])}`**",
                        f" · 🔄 จุดพลิกทิศจากเข้าเมืองเป็นออกเมืองเวลา **`{_fmt_hour_hm(crossings[0])} น.`**",
                    )
                    if crossings
                    else ""
                )

                if not tidal_wknd:
                    st.info(
                        tr(
                            f"💡 **Clear Weekday Commuter Tide:** Morning `06:00–10:00` **Inbound heavier (`{morn_diff:+.1f} CI`)** · "
                            f"Evening `17:00–19:00` **Outbound heavier (`{-eve_diff:+.1f} CI`)**{cross_txt}",
                            f"💡 **วันทำงานเห็นคลื่น Tidal ชัดเจน:** ช่วงเช้า `06:00–10:00` **ขาเข้าเมืองติดกว่า (`{morn_diff:+.1f} CI`)** · "
                            f"ช่วงเย็น `17:00–19:00` **ขาออกเมืองกลับบ้านติดกว่า (`{-eve_diff:+.1f} CI`)**{cross_txt}",
                        )
                    )
                else:
                    st.caption(
                        tr(
                            f"Weekend pattern: Morning spread `{morn_diff:+.1f} CI` · Evening spread `{-eve_diff:+.1f} CI` (minimal commuter tide compared to weekdays).",
                            f"วันหยุดสุดสัปดาห์: ความต่างเช้า `{morn_diff:+.1f} CI` · เย็น `{-eve_diff:+.1f} CI` (ไม่มีคลื่นคนทำงานเข้า-ออกแรงเท่าวันธรรมดา)",
                        )
                    )

                c_mac1, c_mac2 = st.columns([1.25, 1.0])
                with c_mac1:
                    fig_mac = go.Figure()
                    fig_mac.add_trace(go.Scatter(x=sub_m["hour"], y=sub_m["Inbound"], mode="lines+markers", name=tr("🔴 Inbound (23 cams)", "🔴 ขาเข้าเมือง (23 กล้อง)"), line=dict(color="#ef4444", width=2.8)))
                    fig_mac.add_trace(go.Scatter(x=sub_m["hour"], y=sub_m["Outbound"], mode="lines+markers", name=tr("🔵 Outbound (18 cams)", "🔵 ขาออกเมือง (18 กล้อง)"), line=dict(color="#3b82f6", width=2.8)))
                    for cx in crossings[:2]:
                        fig_mac.add_vline(x=cx, line_dash="dash", line_color="#f59e0b", annotation_text=tr(f"Flip {_fmt_hour_hm(cx)}", f"พลิกทิศ {_fmt_hour_hm(cx)}"))
                    fig_mac.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=15, b=10),
                        xaxis_title=tr("Hour (06:00–20:00)", "ชั่วโมง (06:00–20:00)"),
                        yaxis_title=tr("Mean Congestion Index (CI)", "คะแนนรถติดเฉลี่ย (CI)"),
                        yaxis_range=[10, 60],
                        legend=dict(orientation="h", y=1.15),
                    )
                    st.plotly_chart(fig_mac, use_container_width=True)

                with c_mac2:
                    bar_colors = ["#ef4444" if v >= 0 else "#3b82f6" for v in sub_m["net_in_minus_out"]]
                    fig_div = go.Figure(
                        go.Bar(
                            x=sub_m["hour"],
                            y=sub_m["net_in_minus_out"].round(1),
                            marker_color=bar_colors,
                            text=[f"{v:+.1f}" for v in sub_m["net_in_minus_out"]],
                            textposition="outside",
                            hovertemplate=tr(
                                "Hour %{x}:00<br>Inbound − Outbound: %{y:+.1f} CI<extra></extra>",
                                "เวลา %{x}:00 น.<br>ขาเข้า − ขาออก: %{y:+.1f} CI<extra></extra>",
                            ),
                        )
                    )
                    fig_div.add_hline(y=0, line_color="#64748b", line_width=1.5)
                    fig_div.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=30, b=10),
                        title=dict(
                            text=tr("Red (+) = Inbound Heavier | Blue (−) = Outbound Heavier", "แท่งแดง (บน) = เข้าเมืองหนักกว่า | แท่งน้ำเงิน (ล่าง) = ออกเมืองหนักกว่า"),
                            font=dict(size=12),
                        ),
                        xaxis_title=tr("Hour (06:00–20:00)", "ชั่วโมง (06:00–20:00)"),
                        yaxis_title=tr("Inbound − Outbound (CI)", "ขาเข้า − ขาออก (CI)"),
                        yaxis_range=[-13, 13],
                    )
                    st.plotly_chart(fig_div, use_container_width=True)

        st.divider()
        st.markdown(tr("### 2. Reversible-Lane Candidates (6 Bidirectional Footbridge Pairs)", "### 2. จุดแนะนำเปิดเลนสวน (6 สะพานลอยฝั่งตรงข้าม)"))
        if not fb_df.empty:
            fb_sub_all = fb_df[(fb_df["is_weekend"] == tidal_wknd) & (fb_df["hour"] <= 20)].copy()
            fb_sub_all["net_diff"] = fb_sub_all["congestion_inbound"] - fb_sub_all["congestion_outbound"]

            st.caption(
                tr(
                    "Heatmap guide: **Red cells** = Inbound heavier (open contraflow Inbound) · **Blue cells** = Outbound heavier (open contraflow Outbound).",
                    "วิธีอ่าน Heatmap 6 สะพานลอย: **ช่องสีแดง** = ฝั่งขาเข้าติดหนักกว่า (เปิดเลนสวนให้รถเข้าเมือง) · **ช่องสีน้ำเงิน** = ฝั่งขาออกติดหนักกว่า (เปิดเลนสวนให้รถกลับบ้าน)",
                )
            )
            fb_piv = (
                fb_sub_all.groupby(["pair_id", "hour"], as_index=False)["net_diff"]
                .mean()
                .pivot(index="pair_id", columns="hour", values="net_diff")
            )
            arr_fb = fb_piv.to_numpy(dtype=float)
            fb_zmax = max(20.0, float(np.nanmax(np.abs(arr_fb))) if np.isfinite(arr_fb).any() else 35.0)
            fig_fb_hm = px.imshow(
                fb_piv.round(1),
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-fb_zmax,
                zmax=fb_zmax,
                labels=dict(
                    x=tr("Hour (06:00–20:00)", "ชั่วโมง (06:00–20:00)"),
                    y=tr("Footbridge Pair", "คู่กล้องสะพานลอย"),
                    color=tr("In − Out (CI)", "เข้า − ออก (CI)"),
                ),
                height=260,
            )
            fig_fb_hm.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_fb_hm, use_container_width=True)

            pairs = sorted(fb_df["pair_id"].unique().tolist())
            sel_pair = st.selectbox(
                tr("Inspect Single Footbridge Pair (Hourly Inbound vs Outbound)", "เจาะดูรายสะพานลอย (เปรียบเทียบขาเข้า vs ขาออกรายชั่วโมง)"),
                pairs,
                key="t2_fb_pair",
            )
            fb_pair = fb_sub_all[fb_sub_all["pair_id"] == sel_pair].copy()
            if not fb_pair.empty:
                h_fb = (
                    fb_pair.groupby("hour", as_index=False)[["congestion_inbound", "congestion_outbound", "net_diff"]]
                    .mean()
                    .sort_values("hour")
                )
                rev_slots_pair = int(fb_pair["is_congested_reversible_candidate"].sum())
                max_in_row = h_fb.loc[h_fb["net_diff"].idxmax()]
                max_out_row = h_fb.loc[h_fb["net_diff"].idxmin()]
                st.caption(
                    tr(
                        f"📌 **{sel_pair}:** `{rev_slots_pair}` qualifying 10-min contraflow slots · "
                        f"Peak Inbound advantage at **{int(max_in_row['hour']):02d}:00** (`In−Out {max_in_row['net_diff']:+.1f}`) · "
                        f"Peak Outbound advantage at **{int(max_out_row['hour']):02d}:00** (`In−Out {max_out_row['net_diff']:+.1f}`)",
                        f"📌 **{sel_pair}:** คุ้มค่าเปิดเลนสวน `{rev_slots_pair}` ช่วงเวลา (สล็อต 10 นาที) · "
                        f"ฝั่งเข้าเมืองหนักสุดเวลา **{int(max_in_row['hour']):02d}:00 น.** (`เข้า-ออก {max_in_row['net_diff']:+.1f}`) · "
                        f"ฝั่งออกเมืองหนักสุดเวลา **{int(max_out_row['hour']):02d}:00 น.** (`เข้า-ออก {max_out_row['net_diff']:+.1f}`)",
                    )
                )

                fig_p = go.Figure()
                fig_p.add_trace(go.Scatter(x=h_fb["hour"], y=h_fb["congestion_inbound"], mode="lines+markers", name=tr("🔴 Inbound", "🔴 ขาเข้า (Inbound)"), line=dict(color="#ef4444", width=2.4)))
                fig_p.add_trace(go.Scatter(x=h_fb["hour"], y=h_fb["congestion_outbound"], mode="lines+markers", name=tr("🔵 Outbound", "🔵 ขาออก (Outbound)"), line=dict(color="#3b82f6", width=2.4)))
                fig_p.add_trace(
                    go.Bar(
                        x=h_fb["hour"],
                        y=h_fb["net_diff"],
                        name=tr("Spread (In − Out)", "ส่วนต่าง (เข้า − ออก)"),
                        marker_color=["rgba(239,68,68,0.35)" if v >= 0 else "rgba(59,130,246,0.35)" for v in h_fb["net_diff"]],
                    )
                )
                fig_p.add_hline(y=0, line_color="#64748b", line_width=1)
                fig_p.update_layout(
                    height=280,
                    margin=dict(l=10, r=10, t=15, b=10),
                    xaxis_title=tr("Hour (06:00–20:00)", "ชั่วโมง (06:00–20:00)"),
                    yaxis_title=tr("CI / Spread", "CI / ส่วนต่าง"),
                    legend=dict(orientation="h", y=1.16),
                )
                st.plotly_chart(fig_p, use_container_width=True)

            rev_windows = fb_df[fb_df["is_congested_reversible_candidate"]].copy()
            st.download_button(
                tr(
                    f"📥 Download BMA Reversible-Lane Schedule ({len(rev_windows):,} slots · .csv)",
                    f"📥 ดาวน์โหลดตารางเวลาเปิดเลนสวนสำหรับ กทม. ({len(rev_windows):,} ช่วงเวลา · .csv)",
                ),
                data=rev_windows[["pair_id", "corridor", "location_en", "timestamp", "time_bin", "congestion_inbound", "congestion_outbound", "tidal_imbalance", "recommended_direction"]].to_csv(index=False).encode("utf-8"),
                file_name="bma_reversible_lane_schedule.csv",
                mime="text/csv",
            )
        else:
            st.info(tr("Footbridge tidal dataset missing.", "ไม่พบข้อมูลคู่กล้องสะพานลอย"))

    # -------------------------------------------------------------------------
    # Sub-Tab 3: 4 Urban Road Archetypes (Map + 3D PCA + Signature Heatmap)
    # -------------------------------------------------------------------------
    with sub3:
        st.caption(
            tr(
                "K-Means (`StandardScaler`, `k=4`) groups all 100 cameras by congestion timing and vehicle composition.",
                "K-Means (`StandardScaler`, `k=4`) จัดกลุ่มกล้องทั้ง 100 จุดตามช่วงเวลาที่ติดและประเภทรถ",
            )
        )
        if not clust_df.empty:
            archetype_colors = {
                "Central Motorcycle Intersections": "#06b6d4",
                "All-Day Heavy Traffic": "#ef4444",
                "Weekday Evening Outbound": "#f59e0b",
                "Outer Freight & Weekend Roads": "#8b5cf6",
            }
            grp_counts = clust_df.groupby(["cluster_id", "archetype_label"], as_index=False)["cam_id"].count().sort_values("cluster_id")
            desc_map = {
                0: tr("Highest motorcycle share · Inner-city POI core", "มอเตอร์ไซค์เยอะสุด · ใจกลางเมือง (POI สูงสุด)"),
                1: tr("Persistently congested all day (morning–midday–evening)", "รถติดหนาแน่นเกือบทั้งวัน (เช้า–กลางวัน–เย็น)"),
                2: tr("Lightest on weekends · Sharp weekday evening spikes", "วันหยุดโล่งสุด · ไปติดหนักช่วงเย็นวันทำงาน"),
                3: tr("Highest heavy-vehicle share · Busy on weekends too", "รถใหญ่/รถบรรทุกเยอะ · วันหยุดรถแน่นเท่าวันทำงาน"),
            }
            cols_card = st.columns(4)
            for idx, r in enumerate(grp_counts.itertuples()):
                with cols_card[idx % 4]:
                    with st.container(border=True):
                        st.markdown(f"**{r.archetype_label}**")
                        st.metric(tr("Cameras", "จำนวนกล้อง"), tr(f"{int(r.cam_id)} cams", f"{int(r.cam_id)} จุด"))
                        st.caption(desc_map.get(int(r.cluster_id), ""))

            view_labels = {
                "map": tr("🗺️ Bangkok Map (Default)", "🗺️ แผนที่ กทม. (แนะนำ)"),
                "pca_3d": tr("🔬 3D PCA (Rotatable)", "🔬 3D PCA (หมุนดูได้)"),
                "physical": tr("📊 Physical Axes (Mean CI vs Weekend÷Weekday)", "📊 กราฟมิติจริง (รถติดเฉลี่ย vs วันหยุด÷วันทำงาน)"),
            }
            c_vis, c_sig = st.columns([1.25, 1.0])
            with c_vis:
                clust_view = st.radio(
                    tr("Cluster Visualization", "มุมมองการกระจายกลุ่ม"),
                    ["map", "pca_3d", "physical"],
                    index=0,
                    format_func=lambda k: view_labels[k],
                    horizontal=True,
                    key="t2_clust_view",
                )
                if clust_view == "map":
                    fig_map = go.Figure()
                    for lbl in grp_counts["archetype_label"].tolist():
                        sub_c = clust_df[clust_df["archetype_label"] == lbl]
                        fig_map.add_trace(
                            go.Scattermap(
                                lat=sub_c["lat"],
                                lon=sub_c["lon"],
                                mode="markers",
                                marker=dict(size=12, color=archetype_colors.get(str(lbl), "#38bdf8"), opacity=0.9),
                                name=f"{lbl} ({len(sub_c)})",
                                text=[
                                    f"<b>Cam {int(r.cam_id)}: {r.location_en}</b><br>"
                                    + tr(
                                        f"Archetype: {lbl}<br>"
                                        f"Morning {r.morning_rush_score:.0f} / Evening {r.evening_rush_score:.0f} CI<br>"
                                        f"Moto {r.motorcycle_share*100:.0f}% · Heavy {r.heavy_vehicle_share*100:.0f}%",
                                        f"สไตล์: {lbl}<br>"
                                        f"เช้า {r.morning_rush_score:.0f} / เย็น {r.evening_rush_score:.0f} CI<br>"
                                        f"มอเตอร์ไซค์ {r.motorcycle_share*100:.0f}% · รถใหญ่ {r.heavy_vehicle_share*100:.0f}%",
                                    )
                                    for r in sub_c.itertuples()
                                ],
                                hoverinfo="text",
                            )
                        )
                    fig_map.update_layout(
                        map=dict(style="open-street-map", center=dict(lat=13.7563, lon=100.532), zoom=11.3),
                        height=380,
                        margin=dict(l=0, r=0, t=5, b=0),
                        legend=dict(orientation="h", y=0.99, x=0.01, bgcolor="rgba(17,20,24,0.72)", font=dict(color="#ffffff", size=11)),
                    )
                    st.plotly_chart(fig_map, use_container_width=True)
                elif clust_view == "pca_3d":
                    if "pca_3" in clust_df.columns:
                        fig_3d = px.scatter_3d(
                            clust_df,
                            x="pca_1",
                            y="pca_2",
                            z="pca_3",
                            color="archetype_label",
                            color_discrete_map=archetype_colors,
                            hover_name="location_en",
                            hover_data=["cam_id", "district"],
                            labels={
                                "pca_1": tr("PC1 (Overall Congestion)", "PC1 (ติดรวม)"),
                                "pca_2": tr("PC2 (Freight / Weekend)", "PC2 (รถใหญ่/วันหยุด)"),
                                "pca_3": tr("PC3 (Moto / Evening)", "PC3 (มอเตอร์ไซค์/เย็น)"),
                                "archetype_label": tr("Archetype", "สไตล์ถนน"),
                            },
                            height=380,
                        )
                        fig_3d.update_traces(marker=dict(size=5))
                        fig_3d.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.05))
                        st.plotly_chart(fig_3d, use_container_width=True)
                    else:
                        fig_pca = px.scatter(
                            clust_df,
                            x="pca_1",
                            y="pca_2",
                            color="archetype_label",
                            color_discrete_map=archetype_colors,
                            hover_name="location_en",
                            height=380,
                        )
                        st.plotly_chart(fig_pca, use_container_width=True)
                else:
                    plot_df = clust_df.copy()
                    plot_df["avg_ci"] = plot_df[["morning_rush_score", "midday_score", "evening_rush_score"]].mean(axis=1)
                    plot_df["moto_pct"] = (plot_df["motorcycle_share"] * 100.0).round(1)
                    fig_phys = px.scatter(
                        plot_df,
                        x="avg_ci",
                        y="weekend_weekday_ratio",
                        size="moto_pct",
                        color="archetype_label",
                        color_discrete_map=archetype_colors,
                        hover_name="location_en",
                        hover_data=["cam_id", "district", "moto_pct"],
                        labels={
                            "avg_ci": tr("Mean Daytime Congestion (CI)", "ความติดขัดเฉลี่ยทั้งวัน (CI)"),
                            "weekend_weekday_ratio": tr("Weekend ÷ Weekday CI (1.0× = as busy as weekdays)", "รถวันหยุด ÷ วันทำงาน (1.0× = แน่นเท่าวันธรรมดา)"),
                            "archetype_label": tr("Archetype", "สไตล์ถนน"),
                        },
                        height=380,
                    )
                    fig_phys.add_hline(y=0.80, line_dash="dot", line_color="#94a3b8")
                    fig_phys.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22))
                    st.plotly_chart(fig_phys, use_container_width=True)

            with c_sig:
                st.markdown(tr("**🔥 Cluster Signature Heatmap**", "**🔥 ลายเซ็นจุดเด่นของแต่ละกลุ่ม (Cluster Signature)**"))
                st.caption(
                    tr(
                        "Red = above city average · Blue = below average (`Weekend ÷ Weekday`: 1.0× = busy on weekends too, <0.7× = much quieter on weekends).",
                        "สีแดง = สูงกว่ากลุ่มอื่น · สีน้ำเงิน = ต่ำกว่ากลุ่มอื่น (`รถวันหยุด ÷ วันทำงาน`: 1.0× = ติดพอๆ กับวันทำงาน, <0.7× = วันหยุดโล่งกว่ามาก)",
                    )
                )
                sig_cols = [
                    "morning_rush_score",
                    "midday_score",
                    "evening_rush_score",
                    "weekend_weekday_ratio",
                    "motorcycle_share",
                    "heavy_vehicle_share",
                ]
                sig_labels = [
                    tr("Morning", "ติดเช้า"),
                    tr("Midday", "ติดกลางวัน"),
                    tr("Evening", "ติดเย็น"),
                    tr("Wknd ÷ Wkday", "รถวันหยุด ÷ วันทำงาน"),
                    tr("Moto %", "มอเตอร์ไซค์%"),
                    tr("Heavy %", "รถใหญ่%"),
                ]
                prof = clust_df.groupby(["cluster_id", "archetype_label"], as_index=False)[sig_cols].mean().sort_values("cluster_id")
                vals_mat = prof[sig_cols].to_numpy(dtype=float)
                col_std = np.where(vals_mat.std(axis=0) > 1e-9, vals_mat.std(axis=0), 1.0)
                z_mat = (vals_mat - vals_mat.mean(axis=0)) / col_std

                text_mat = []
                for row_v in vals_mat:
                    text_mat.append([
                        f"{row_v[0]:.0f}",
                        f"{row_v[1]:.0f}",
                        f"{row_v[2]:.0f}",
                        f"{row_v[3]:.2f}×",
                        f"{row_v[4]*100:.0f}%",
                        f"{row_v[5]*100:.1f}%",
                    ])

                y_names = [f"{r.archetype_label} ({int(grp_counts.set_index('archetype_label').loc[r.archetype_label, 'cam_id'])})" for r in prof.itertuples()]
                fig_sig = go.Figure(
                    data=go.Heatmap(
                        z=z_mat,
                        x=sig_labels,
                        y=y_names,
                        text=text_mat,
                        texttemplate="%{text}",
                        colorscale="RdBu_r",
                        zmid=0,
                        showscale=False,
                        hovertemplate="<b>%{y}</b><br>%{x}: %{text}<br>Z-Score: %{z:+.2f}<extra></extra>",
                    )
                )
                fig_sig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_sig, use_container_width=True)

            with st.expander(tr("📋 View Cluster Mean Summary Table", "📋 ดูตารางค่าเฉลี่ยตัวเลขของทั้ง 4 กลุ่ม")):
                summary_tbl = (
                    clust_df.groupby(["cluster_id", "archetype_label"], as_index=False)
                    .agg(
                        n_cams=("cam_id", "count"),
                        morning=("morning_rush_score", "mean"),
                        midday=("midday_score", "mean"),
                        evening=("evening_rush_score", "mean"),
                        wknd_pct=("weekend_weekday_ratio", lambda s: s.mean() * 100.0),
                        moto_pct=("motorcycle_share", lambda s: s.mean() * 100.0),
                        heavy_pct=("heavy_vehicle_share", lambda s: s.mean() * 100.0),
                        avg_pois=("poi_total_count", "mean"),
                    )
                    .round(1)
                    .rename(
                        columns={
                            "cluster_id": "Cluster",
                            "archetype_label": tr("Archetype", "สไตล์ถนน"),
                            "n_cams": tr("Cameras", "จำนวนกล้อง"),
                            "morning": tr("Morning", "เช้า"),
                            "midday": tr("Midday", "กลางวัน"),
                            "evening": tr("Evening", "เย็น"),
                            "wknd_pct": tr("Weekend (% of Weekday)", "วันหยุด (% ของวันทำงาน)"),
                            "moto_pct": tr("Motorcycle (%)", "มอเตอร์ไซค์ (%)"),
                            "heavy_pct": tr("Heavy Veh (%)", "รถใหญ่ (%)"),
                            "avg_pois": "POI 500m",
                        }
                    )
                )
                st.dataframe(summary_tbl, use_container_width=True, hide_index=True)
        else:
            st.info(tr("Road clustering dataset missing. Run Stage 04 first.", "ไม่พบข้อมูลการจัดกลุ่มถนน (กรุณารัน Task 04 ก่อน)"))
