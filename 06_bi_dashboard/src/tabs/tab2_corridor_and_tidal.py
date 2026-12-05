"""Main-road pages: when each road jams, inbound vs outbound flow (reversible lanes), and road types."""

from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from i18n import PAIR_NAMES, get_lang, pair_name, pick, road_name, road_type_name, tr
from ui_helpers import DIVERGING_SCALE, ci_badge, page_header

_GRID = "rgba(148,163,184,0.2)"
PAIR_NAMES_EN = {k: v[0] for k, v in PAIR_NAMES.items()}  # CSV export stays in English
# In & out of town page: blue = into the city, red = out of the city (lines, bars and heatmap alike).
_IN_COL = "#7FA0C9"
_OUT_COL = "#D9786F"
_IN_OUT_SCALE = [[1.0 - pos, col] for pos, col in reversed(DIVERGING_SCALE)]  # +(in − out) → blue


def _slot_end(t: str) -> str:
    """'07:30' -> '08:00' (end of a 30-minute slot)."""
    m = int(t[:2]) * 60 + int(t[3:]) + 30
    return f"{m // 60:02d}:{m % 60:02d}"


def _hour_tick(t: str) -> str:
    return t if get_lang() == "en" else f"{int(t[:2])} น."


def _hour_tick_range(t0: str, t1: str) -> str:
    """'07:00', '09:30' -> '7:00–9:30' (Thai: '7:00–9:30 น.')."""
    rng = f"{int(t0[:2])}:{t0[3:]}–{int(t1[:2])}:{t1[3:]}"
    return rng if get_lang() == "en" else f"{rng} น."


# Words that repeat on almost every camera name (the road is already chosen above), dropped for axis labels.
_SHORT_EN = (
    (r"\s*\(.*?\)", ""),  # any "(detail)"
    (r"^(Footbridge|Pedestrian bridge)\s+(near|in front of|opposite|at)\s+", ""),
    (r"^(In front of|Near|Entrance to|Opposite)\s+", ""),
    (r"\s+on\s+[\w\s.-]+?\s+Road$", ""),
    (r"\s+Road$", " Rd"),
    (r"\bThe\s+", ""),
    (r"\s+Branch\b", ""),
    (r"\s+Roundabout\b", ""),
    (r"\bHospital\b", "Hosp."),
    (r"\bRatchadaphisek\b", "Ratchada"),
    (r"\bNaradhiwas Rajanagarindra\b", "Naradhiwas"),
    (r"\s+Intersection\b", " Jct"),
)
_SHORT_TH = (
    (r"\s*\(.*?\)", ""),
    (r"^สะพานลอย(ใกล้|หน้า|ที่|ตรงข้าม)?\s*", ""),
    (r"^ปากซอย\s*", "ซอย"),
    (r"^(หน้า|ใกล้|ตรงข้าม)\s*", ""),
    (r"\s+ถนน.*$", ""),  # trailing "ถนน…" (road is already chosen above)
    (r"ซอย\s*", "ซ."),
    (r"^วงเวียน", ""),
    (r"โรงพยาบาล", "รพ."),
    (r"โรงเรียน", "รร."),
    (r"รัชดาภิเษก", "รัชดาฯ"),
    (r"นราธิวาสราชนครินทร์", "นราธิวาสฯ"),
)


# Axis labels where a shop/brand name reads poorly: show the road instead (cam_id -> (EN, TH)).
_LABEL_OVERRIDES: dict[int, tuple[str, str]] = {
    135: ("Ratchadaphisek Rd", "ถ.รัชดาภิเษก"),  # "Footbridge in front of Toyota Sure"
}


def _short_place(name: str, max_len: int = 24) -> str:
    """'Footbridge near Soi Ratchadaphisek 3 on Ratchadaphisek Road' -> 'Soi Ratchada 3'."""
    rules = _SHORT_TH if re.search(r"[฀-๿]", name) else _SHORT_EN
    out = name.strip()
    for pat, rep in rules:
        out = re.sub(pat, rep, out).strip()
    out = out or name.strip()
    return out if len(out) <= max_len else out[: max_len - 1].rstrip() + "…"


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


# Same rule as stage 04 (analyze_corridor_and_tidal.py): one side clearly heavier and actually jammed.
_TIDAL_IMBALANCE_MIN = 0.40
_TIDAL_JAM_MIN = 40.0
_LANE_MIN_WINDOW = 30  # minutes — shorter blips aren't worth switching a lane for
_LANE_MAX_GAP = 20  # minutes — one missing 10-min slot doesn't split a window


def _reversible_schedule(fb_sub: pd.DataFrame) -> pd.DataFrame:
    """Time windows when each camera pair should open a reversible lane, on a typical day.

    Averages each 10-minute slot over the days given, flags slots where one direction is clearly heavier
    (|imbalance| > 0.40) and jammed (score >= 40), then merges consecutive same-direction slots into windows.
    Returns pair_id, direction ('in' / 'out'), start_min, end_min, peak (worst score on the heavy side).
    """
    cols = ["pair_id", "direction", "start_min", "end_min", "peak"]
    if fb_sub.empty:
        return pd.DataFrame(columns=cols)
    g = fb_sub.groupby(["pair_id", "time_bin"], as_index=False)[["congestion_inbound", "congestion_outbound"]].mean()
    g["m"] = g["time_bin"].str[:2].astype(int) * 60 + g["time_bin"].str[3:].astype(int)
    g = g[g["m"] < 21 * 60]
    c_in, c_out = g["congestion_inbound"], g["congestion_outbound"]
    imb = (c_in - c_out) / (c_in + c_out + 1e-6)
    jammed = np.maximum(c_in, c_out) >= _TIDAL_JAM_MIN
    g["dir"] = np.where(jammed & (imb > _TIDAL_IMBALANCE_MIN), "in", np.where(jammed & (imb < -_TIDAL_IMBALANCE_MIN), "out", ""))
    g["heavy"] = np.where(g["dir"] == "in", c_in, c_out)

    rows: list[dict] = []
    for pair, s in g[g["dir"] != ""].sort_values("m").groupby("pair_id"):
        cur: dict | None = None
        for r in s.itertuples():
            if cur and r.dir == cur["direction"] and r.m - cur["last"] <= _LANE_MAX_GAP:
                cur["last"], cur["peak"] = r.m, max(cur["peak"], r.heavy)
            else:
                if cur:
                    rows.append(cur)
                cur = {"pair_id": pair, "direction": r.dir, "start_min": r.m, "last": r.m, "peak": r.heavy}
        if cur:
            rows.append(cur)
    out = pd.DataFrame(rows, columns=[*cols, "last"])
    out["end_min"] = out["last"] + 10
    out = out[out["end_min"] - out["start_min"] >= _LANE_MIN_WINDOW]
    return out[cols].sort_values(["pair_id", "start_min"]).reset_index(drop=True)


def _hm(m: int) -> str:
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def _render(t4: dict[str, pd.DataFrame], view: str) -> None:
    heatmap_df = t4.get("corridor_spacetime_heatmap", pd.DataFrame())
    corridor_order_df = t4.get("corridor_camera_order", pd.DataFrame())
    macro_df = t4.get("macro_directional_flow", pd.DataFrame())
    fb_df = t4.get("footbridge_tidal_flow", pd.DataFrame())
    clust_df = t4.get("camera_clusters_pca", pd.DataFrame())

    # -------------------------------------------------------------------------
    # Sub-Tab 1: Corridor Space-Time Heatmap (30-min smoothed + Surge mode)
    # -------------------------------------------------------------------------
    if view == "waves":
        if not heatmap_df.empty:
            corridor_counts = (
                heatmap_df.groupby("corridor")["cam_id"]
                .nunique()
                .sort_values(ascending=False)
            )
            corridors = corridor_counts.index.tolist()
            corr_opt_labels = {c: f"{road_name(c)} · {int(corridor_counts[c])} " + tr("cameras", "กล้อง") for c in corridors}
            day_opt_labels = {
                "Weekday": tr("Weekday", "วันทำงาน"),
                "Weekend": tr("Weekend", "วันหยุด"),
            }
            # Compact filter card: sized to its two controls instead of spanning the page.
            with st.container(
                border=True, horizontal=True, width="content", gap="medium",
                vertical_alignment="bottom", key="t2-filters",
            ):
                # pick() (not a bare selectbox) keeps the choice valid when the language flips:
                # a plain selectbox sends back the old-language label, which matches no option.
                sel_corr = pick(
                    st.selectbox,
                    tr("Road", "ถนน"),
                    corridors,
                    format_func=lambda c: corr_opt_labels.get(c, str(c)),
                    key="t2_corr",
                    width=380,
                )
                day_type = pick(
                    st.segmented_control,
                    tr("Day", "วัน"),
                    ["Weekday", "Weekend"],
                    format_func=lambda d: day_opt_labels[d],
                    key="t2_daytype",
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

                th_names = (
                    corridor_order_df.drop_duplicates("cam_id").set_index("cam_id")["location_th"].to_dict()
                    if get_lang() == "th" and "location_th" in corridor_order_df.columns
                    else {}
                )

                def _full_name(r: pd.Series) -> str:  # row is indexed by cam_id (see below)
                    name = str(th_names.get(int(r.name)) or r["location_en"])
                    return re.sub(r"\s*\(.*?\)\s*$", "", name).strip()  # drop trailing "(...)" detail

                def _cam_detail(r: pd.Series) -> str:
                    return {"Inbound": tr("Inbound (into town)", "ขาเข้าเมือง"), "Outbound": tr("Outbound (out of town)", "ขาออกเมือง")}.get(str(r["direction"]), "")

                piv = (
                    sub_h.groupby(["corridor_order", "cam_id", "location_en", "direction", "cum_dist_km", "slot_min", "time_30m"], as_index=False, dropna=False)["congestion_index"]
                    .mean()
                    .sort_values(["corridor_order", "slot_min"])
                )
                cam_rows = piv.drop_duplicates("cam_id").set_index("cam_id")
                # Axis label = short place name + ↓ inbound / ↑ outbound; camera number and full name go in the hover.
                def _cam_axis_label(r: pd.Series) -> str:
                    arrow = " ↓" if r["direction"] == "Inbound" else (" ↑" if r["direction"] == "Outbound" else "")
                    override = _LABEL_OVERRIDES.get(int(r.name))
                    place = tr(*override) if override else _short_place(_full_name(r))
                    return place + arrow

                cam_rows = cam_rows.sort_values("corridor_order")
                cam_lbl_map = cam_rows.apply(_cam_axis_label, axis=1)
                # Several cameras at one junction can end up with the same label: number them (1), (2), … along the road.
                dup = cam_lbl_map.duplicated(keep=False)
                if dup.any():
                    nth = cam_lbl_map[dup].groupby(cam_lbl_map[dup]).cumcount() + 1
                    cam_lbl_map[dup] = [f"{lbl} ({n})" for lbl, n in zip(cam_lbl_map[dup], nth)]
                piv["cam_lbl"] = piv["cam_id"].map(cam_lbl_map)
                # Camera number + full place name, and direction, per axis label — for hover text in both charts.
                cam_info = {
                    cam_lbl_map[cid]: (f"C{cid} · {_full_name(r)}", _cam_detail(r)) for cid, r in cam_rows.iterrows()
                }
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

                pts = tr("pts", "คะแนน")
                mat_plot = mat_ci.sub(mat_ci.mean(axis=1), axis=0)
                arr_p = mat_plot.to_numpy(dtype=float)
                zmax_d = max(12.0, float(np.nanmax(np.abs(arr_p))) if np.isfinite(arr_p).any() else 15.0)
                fig_hm = px.imshow(
                    mat_plot,
                    aspect="auto",
                    color_continuous_scale=DIVERGING_SCALE,
                    zmin=-zmax_d,
                    zmax=zmax_d,
                )
                cbar = dict(
                    title=dict(text=tr("vs this spot's<br>daily average", "เทียบค่าเฉลี่ย<br>ทั้งวันของจุดนั้น"), side="top"),
                    tickvals=[-zmax_d * 0.8, 0, zmax_d * 0.8],
                    ticktext=[tr("Quieter", "โล่งกว่า"), tr("Usual", "ปกติ"), tr("Busier", "ติดกว่า")],
                )
                cbar.update(thickness=14, len=0.9, outlinewidth=0)

                # Hover per cell: camera + place name, direction, time window, score + tier, vs its own average.
                row_avg = np.nanmean(arr_ci, axis=1)
                custom = np.empty(arr_ci.shape + (5,), dtype=object)
                for i, lbl in enumerate(order_lbls):
                    nm, detail = cam_info.get(lbl, (lbl, ""))
                    for j, t in enumerate(time_cols):
                        v = arr_ci[i, j]
                        ok = np.isfinite(v)
                        custom[i, j] = (
                            nm,
                            detail,
                            f"{t}–{_slot_end(t)}",
                            f"{v:.0f}/100 · {ci_badge(v)}" if ok else tr("no data", "ไม่มีข้อมูล"),
                            f"{v - row_avg[i]:+.0f} {pts}" if ok and np.isfinite(row_avg[i]) else "–",
                        )
                fig_hm.update_traces(
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br><span style='color:#94a3b8'>%{customdata[1]}</span><br>"
                        + tr("Time", "เวลา") + ": %{customdata[2]}<br>"
                        + tr("Traffic score", "คะแนนรถติด") + ": %{customdata[3]}<br>"
                        + tr("vs its daily average", "เทียบค่าเฉลี่ยทั้งวัน") + ": %{customdata[4]}"
                        + "<extra></extra>"
                    ),
                )

                # Rush-hour windows, styled like the page's active segmented-control pill (sand tint + sand outline):
                # a thin sand frame on a soft dark halo (readable on light and dark cells) and a sand-tinted label chip.
                sand = "#D4A574"
                halo_col = "rgba(28,28,30,0.55)"
                for t0, t1, name_txt in (
                    ("07:00", "09:30", tr("Morning rush", "เร่งด่วนเช้า")),
                    ("16:30", "19:30", tr("Evening rush", "เร่งด่วนเย็น")),
                ):
                    if t0 in time_cols and t1 in time_cols:
                        x0, x1 = time_cols.index(t0) - 0.5, time_cols.index(t1) - 0.5
                        for col, width in ((halo_col, 5), (sand, 2)):
                            fig_hm.add_shape(
                                type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=0, y1=1,
                                line=dict(color=col, width=width), fillcolor="rgba(0,0,0,0)", layer="above",
                            )
                        fig_hm.add_annotation(
                            x=(x0 + x1) / 2, y=1, xref="x", yref="paper", yanchor="bottom", yshift=10, showarrow=False,
                            text=(
                                f"<b>{name_txt}</b><br>"
                                f"<span style='font-size:13px;color:rgba(245,245,247,0.78)'>{_hour_tick_range(t0, t1)}</span>"
                            ),
                            font=dict(size=16, color="#E8C9A6"),
                            bgcolor="rgba(212,165,116,0.22)",
                            bordercolor="rgba(212,165,116,0.55)",
                            borderwidth=1,
                            borderpad=7,
                        )

                day_txt = day_opt_labels[day_type].lower() if get_lang() == "en" else day_opt_labels[day_type]
                peak_name = cam_info.get(peak_cam_lbl, (peak_cam_lbl, ""))[0]
                star_hover = tr(
                    "<b>★ Worst jam on this road</b><br>"
                    f"The most congested spot and half-hour on an average {day_txt}.<br><br>"
                    f"Where: {peak_name}<br>"
                    f"When: {peak_time_lbl}–{_slot_end(peak_time_lbl)}<br>"
                    f"Traffic score: {peak_val:.0f}/100 · {ci_badge(peak_val)}<br>"
                    "<span style='color:#94a3b8'>Tip: avoid this spot around this time.</span><extra></extra>",
                    "<b>★ จุดที่ติดหนักที่สุดของถนนนี้</b><br>"
                    f"จุดและช่วงครึ่งชั่วโมงที่รถติดที่สุดใน{day_txt}โดยเฉลี่ย<br><br>"
                    f"ที่ไหน: {peak_name}<br>"
                    f"เมื่อไหร่: {peak_time_lbl}–{_slot_end(peak_time_lbl)} น.<br>"
                    f"คะแนนรถติด: {peak_val:.0f}/100 · {ci_badge(peak_val)}<br>"
                    "<span style='color:#94a3b8'>แนะนำ: เลี่ยงจุดนี้ในช่วงเวลานี้</span><extra></extra>",
                )
                fig_hm.add_trace(
                    go.Scatter(
                        x=[peak_time_lbl],
                        y=[peak_cam_lbl],
                        mode="markers",
                        marker=dict(symbol="star", size=20, color="#E6C77F", line=dict(color="#111827", width=1.5)),
                        name=tr("Worst jam", "ติดหนักสุด"),
                        showlegend=True,
                        hovertemplate=star_hover,
                        hoverlabel=dict(bgcolor="#1C1C1E", bordercolor="#E6C77F", font=dict(color="#F5F5F7", size=13)),
                    )
                )

                hour_ticks = [t for t in time_cols if t.endswith(":00")]
                fig_hm.update_layout(
                    height=max(380, 34 * len(order_lbls) + 150),
                    margin=dict(l=10, r=10, t=72, b=50),
                    coloraxis_colorbar=cbar,
                    xaxis=dict(
                        title=tr("Time of day", "เวลา"),
                        tickmode="array",
                        tickvals=hour_ticks,
                        ticktext=[_hour_tick(t) for t in hour_ticks],
                        tickangle=0,
                        showgrid=False,
                    ),
                    # Pin the range to the rows (top = city centre) so the star doesn't pad it and the rush frames fit exactly.
                    yaxis=dict(
                        title=None, automargin=True, tickfont=dict(size=13),
                        autorange=False, range=[len(order_lbls) - 0.5, -0.5],
                    ),
                    legend=dict(
                        orientation="h", yanchor="top", y=-0.12, x=1, xanchor="right",
                        font=dict(size=12), itemclick=False, itemdoubleclick=False,
                    ),
                    hoverlabel=dict(align="left"),
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_hm, width="stretch")
            else:
                st.info(tr("No data for this road and day.", "ไม่มีข้อมูลของถนนและวันที่เลือก"))
        else:
            st.info(tr("Heatmap table missing — run stage 04 first.", "ไม่พบข้อมูล heatmap · รัน stage 04 ก่อน"))

    # -------------------------------------------------------------------------
    # Sub-Tab 2: Macro Tidal Flow (Morning In / Evening Out) & 6 Footbridges
    # -------------------------------------------------------------------------
    if view == "tidal":
        tidal_day_labels = {
            "Weekday": tr("Weekday", "วันทำงาน"),
            "Weekend": tr("Weekend", "วันหยุด"),
        }
        tidal_day = pick(
            st.segmented_control,
            tr("Day", "วัน"),
            ["Weekday", "Weekend"],
            format_func=lambda d: tidal_day_labels[d],
            key="t2_tidal_daytype",
            label_visibility="collapsed",
        )
        tidal_wknd = tidal_day == "Weekend"

        st.subheader(tr("All Bangkok: into vs out of the city", "ทั้ง กทม.: ขาเข้าเมือง เทียบ ขาออกเมือง"), anchor=False)
        if not macro_df.empty:
            sub_m = (
                macro_df[(macro_df["is_weekend"] == tidal_wknd) & (macro_df["direction"].isin(["Inbound", "Outbound"])) & (macro_df["hour"] <= 20)]
                .pivot(index="hour", columns="direction", values="mean_congestion")
                .reset_index()
                .sort_values("hour")
            )
            if not sub_m.empty and {"Inbound", "Outbound"}.issubset(sub_m.columns):
                sub_m["net_in_minus_out"] = sub_m["Inbound"] - sub_m["Outbound"]
                crossings = _find_crossover_hours(sub_m["hour"].to_numpy(dtype=float), sub_m["net_in_minus_out"].to_numpy(dtype=float))

                c_mac1, c_mac2 = st.columns([1.25, 1.0])
                with c_mac1:
                    fig_mac = go.Figure()
                    fig_mac.add_trace(go.Scatter(x=sub_m["hour"], y=sub_m["Inbound"], mode="lines+markers", name=tr("Into the city (23 cams)", "ขาเข้าเมือง (23 กล้อง)"), line=dict(color=_IN_COL, width=2.8)))
                    fig_mac.add_trace(go.Scatter(x=sub_m["hour"], y=sub_m["Outbound"], mode="lines+markers", name=tr("Out of the city (18 cams)", "ขาออกเมือง (18 กล้อง)"), line=dict(color=_OUT_COL, width=2.8)))
                    for cx in crossings[:2]:
                        fig_mac.add_vline(x=cx, line_dash="dash", line_color="#E0B36A", annotation_text=_fmt_hour_hm(cx))
                    fig_mac.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=15, b=10),
                        xaxis_title=tr("Hour", "ชั่วโมง"),
                        yaxis_title=tr("Avg Traffic Score", "คะแนนรถติดเฉลี่ย"),
                        yaxis_range=[10, 60],
                        legend=dict(orientation="h", y=1.15),
                    )
                    st.plotly_chart(fig_mac, width="stretch")

                with c_mac2:
                    bar_colors = [_IN_COL if v >= 0 else _OUT_COL for v in sub_m["net_in_minus_out"]]
                    fig_div = go.Figure(
                        go.Bar(
                            x=sub_m["hour"],
                            y=sub_m["net_in_minus_out"].round(1),
                            marker_color=bar_colors,
                            text=[f"{v:+.1f}" for v in sub_m["net_in_minus_out"]],
                            textposition="outside",
                            hovertemplate=tr(
                                "%{x}:00<br>Into minus out of city: %{y:+.1f}<extra></extra>",
                                "%{x}:00 น.<br>ขาเข้าลบขาออก: %{y:+.1f}<extra></extra>",
                            ),
                        )
                    )
                    fig_div.add_hline(y=0, line_color="#64748b", line_width=1.5)
                    fig_div.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=30, b=10),
                        title=dict(
                            text=tr("Blue: busier into the city · Red: busier out of the city", "ฟ้า: ขาเข้าเมืองติดกว่า · แดง: ขาออกเมืองติดกว่า"),
                            font=dict(size=12),
                        ),
                        xaxis_title=tr("Hour", "ชั่วโมง"),
                        yaxis_title=tr("Into − out of city", "ขาเข้า − ขาออก"),
                        yaxis_range=[-13, 13],
                    )
                    st.plotly_chart(fig_div, width="stretch")

        st.divider()
        st.subheader(
            tr("When to open a reversible lane", "ควรเปิดเลนสวนช่วงไหน"),
            anchor=False,
            help=tr(
                "A **reversible lane** borrows one lane from the quieter side of the road and gives it to the jammed "
                "side for a set time. In the morning, for example, police cone off an out-of-town lane for traffic "
                "heading into town, then hand it back once the rush is over. It adds road space where it is needed "
                "without building a new road.",
                "**เลนสวน (ช่องทางพิเศษ / reversible lane)** คือการยืมช่องจราจร 1 ช่องจากฝั่งที่รถน้อย "
                "ไปให้ฝั่งที่รถติดใช้ชั่วคราวในช่วงเวลาที่กำหนด เช่น ช่วงเช้าตำรวจตั้งกรวยกั้นเลนขาออกเมือง "
                "ให้รถขาเข้าเมืองวิ่ง แล้วคืนเลนเมื่อหมดช่วงเร่งด่วน ช่วยเพิ่มพื้นที่ถนนให้ฝั่งที่ต้องการโดยไม่ต้องสร้างถนนใหม่",
            ),
        )
        if not fb_df.empty:
            fb_sub_all = fb_df[(fb_df["is_weekend"] == tidal_wknd) & (fb_df["hour"] <= 20)].copy()
            fb_sub_all["net_diff"] = fb_sub_all["congestion_inbound"] - fb_sub_all["congestion_outbound"]

            day_word = tidal_day_labels[tidal_day]
            st.caption(
                tr(
                    f"Typical {day_word.lower()} · colour = which side is more jammed · "
                    "gold frame = open a reversible lane (one side clearly more jammed for 30+ min)",
                    f"{day_word}ทั่วไป · สี = ฝั่งไหนติดกว่า · "
                    "กรอบสีทอง = ช่วงที่ควรเปิดเลนสวน (ฝั่งหนึ่งติดกว่าอีกฝั่งชัดเจนต่อเนื่อง 30 นาทีขึ้นไป)",
                )
            )

            # ── Main chart: every spot × half-hour, into − out; the reversible-lane windows framed on top ──────
            sched = _reversible_schedule(fb_sub_all)
            pair_ids = sorted(fb_df["pair_id"].unique().tolist())
            pair_lbls = [pair_name(p) for p in pair_ids]
            slot_mins = list(range(360, 21 * 60, 30))

            hm = fb_sub_all.assign(
                slot=(fb_sub_all["time_bin"].str[:2].astype(int) * 60 + fb_sub_all["time_bin"].str[3:].astype(int)) // 30 * 30
            )
            hm = hm.groupby(["pair_id", "slot"])[["congestion_inbound", "congestion_outbound", "net_diff"]].mean()
            idx = pd.MultiIndex.from_product([pair_ids, slot_mins], names=["pair_id", "slot"])
            hm = hm.reindex(idx)
            shape = (len(pair_ids), len(slot_mins))
            z = hm["net_diff"].to_numpy(dtype=float).reshape(shape)
            z_in = hm["congestion_inbound"].to_numpy(dtype=float).reshape(shape)
            z_out = hm["congestion_outbound"].to_numpy(dtype=float).reshape(shape)
            zmax = max(20.0, float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 35.0)

            th_suffix = " น." if get_lang() == "th" else ""
            nd = tr("no data", "ไม่มีข้อมูล")
            custom = np.empty(shape + (4,), dtype=object)
            for i, lbl in enumerate(pair_lbls):
                for j, m in enumerate(slot_mins):
                    ok = np.isfinite(z[i, j])
                    custom[i, j] = (
                        lbl,
                        f"{_hm(m)}–{_hm(m + 30)}{th_suffix}",
                        f"{z_in[i, j]:.0f}" if ok else nd,
                        f"{z_out[i, j]:.0f}" if ok else nd,
                    )

            fig_lane = go.Figure(
                go.Heatmap(
                    z=z,
                    x=[m / 60.0 + 0.25 for m in slot_mins],  # cell centres → cells span their half-hour exactly
                    y=pair_lbls,
                    colorscale=_IN_OUT_SCALE,
                    zmin=-zmax,
                    zmax=zmax,
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                        + tr("Into the city", "ขาเข้าเมือง") + ": %{customdata[2]}/100<br>"
                        + tr("Out of the city", "ขาออกเมือง") + ": %{customdata[3]}/100<br>"
                        + tr("Into − out", "เข้า − ออก") + ": %{z:+.0f}<extra></extra>"
                    ),
                    colorbar=dict(
                        title=dict(text=tr("Which side<br>is busier", "ฝั่งไหน<br>ติดกว่า"), side="top"),
                        tickvals=[-zmax * 0.8, 0, zmax * 0.8],
                        ticktext=[tr("Out of town", "ขาออก"), tr("Even", "พอ ๆ กัน"), tr("Into town", "ขาเข้า")],
                        thickness=14, len=0.9, outlinewidth=0,
                    ),
                    showscale=True,
                )
            )

            # Reversible-lane windows: a sand frame on a dark halo, like the rush-hour frames on the Rush hours page
            # (stands out on blue, red and pale cells),
            # with a time chip just inside the frame's top edge; hover the chip for direction and worst jam.
            row_of = {p: i for i, p in enumerate(pair_ids)}
            lane_name = {
                "in": tr("Extra lane into the city", "เพิ่มเลนขาเข้าเมือง"),
                "out": tr("Extra lane out of the city", "เพิ่มเลนขาออกเมือง"),
            }
            for r in sched.itertuples():
                i = row_of.get(r.pair_id)
                if i is None:
                    continue
                x0, x1 = r.start_min / 60.0, r.end_min / 60.0
                for col, width in (("rgba(28,28,30,0.75)", 7), ("#D4A574", 3)):
                    fig_lane.add_shape(
                        type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=i - 0.46, y1=i + 0.46,
                        line=dict(color=col, width=width), fillcolor="rgba(0,0,0,0)", layer="above",
                    )
                arrow = "↓ " if r.direction == "in" else "↑ "
                fig_lane.add_annotation(
                    # Hangs down from the frame's top edge, so it stays inside its own row.
                    x=(x0 + x1) / 2, y=i - 0.46, xref="x", yref="y", yanchor="top", yshift=-3, showarrow=False,
                    text=f"{arrow}{_hm(r.start_min)}–{_hm(r.end_min)}",
                    font=dict(size=11, color="#E8C9A6"),
                    bgcolor="rgba(28,28,30,0.88)", bordercolor="#D4A574", borderwidth=1, borderpad=2,
                    hovertext=(
                        f"<b>{pair_name(r.pair_id)}</b><br>{_hm(r.start_min)}–{_hm(r.end_min)}{th_suffix} · {lane_name[r.direction]}<br>"
                        + tr("Worst jam on the busy side", "ฝั่งที่ติดหนักสุด") + f": {r.peak:.0f}/100"
                    ),
                )
            # Legend key for the frame (the colour bar already explains the cells).
            fig_lane.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=True,
                    marker=dict(symbol="square-open", size=14, color="#D4A574", line=dict(width=3)),
                    name=tr("Open a reversible lane (↓ into town · ↑ out of town)", "ควรเปิดเลนสวน (↓ ขาเข้า · ↑ ขาออก)"),
                )
            )
            fig_lane.update_layout(
                height=64 * len(pair_ids) + 120,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(
                    range=[6, 21], tickmode="array", tickvals=list(range(6, 22)),
                    ticktext=[f"{h:02d}:00" if get_lang() == "en" else f"{h} น." for h in range(6, 22)],
                    showgrid=False, zeroline=False, title=None,
                ),
                yaxis=dict(
                    categoryorder="array", categoryarray=pair_lbls, autorange="reversed",
                    title=None, tickfont=dict(size=13), showgrid=False,
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, itemclick=False, itemdoubleclick=False),
                hoverlabel=dict(align="left"),
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_lane, width="stretch")

            # Download = the framed windows above, for weekdays and weekends.
            dl_parts = []
            for wk, day_lbl in ((False, "Weekday"), (True, "Weekend")):
                part = _reversible_schedule(fb_df[(fb_df["is_weekend"] == wk) & (fb_df["hour"] <= 20)])
                dl_parts.append(part.assign(day=day_lbl))
            dl = pd.concat(dl_parts, ignore_index=True)
            dl = pd.DataFrame(
                {
                    "day": dl["day"],
                    "spot": [PAIR_NAMES_EN.get(p, p) for p in dl["pair_id"]],
                    "pair_id": dl["pair_id"],
                    "open_lane": dl["direction"].map({"in": "into city", "out": "out of city"}),
                    "start": dl["start_min"].map(_hm),
                    "end": dl["end_min"].map(_hm),
                    "worst_jam_score": dl["peak"].round(0),
                }
            )
            st.download_button(
                tr("Download schedule (CSV)", "ดาวน์โหลดตารางเลนสวน (CSV)"),
                data=dl.to_csv(index=False).encode("utf-8"),
                file_name="bma_reversible_lane_schedule.csv",
                mime="text/csv",
                icon=":material/download:",
            )

            # ── Per camera: the two cameras of one spot, hour by hour (kept in a dropdown) ──────────────────
            st.divider()
            st.subheader(tr("Per camera: into vs out of town at each spot", "รายกล้อง: ขาเข้าเทียบขาออกของแต่ละจุด"), anchor=False)
            with st.expander(tr("Open the per-camera chart", "เปิดดูกราฟรายกล้อง")):
                pairs = sorted(fb_df["pair_id"].unique().tolist())
                pair_opt_labels = {p: pair_name(p) for p in pairs}  # fixed per run, like the road picker
                sel_pair = pick(  # pick(): translated labels stay valid when the language flips
                    st.selectbox,
                    tr("Spot", "จุด"),
                    pairs,
                    format_func=lambda p: pair_opt_labels.get(p, str(p)),
                    key="t2_fb_pair",
                )
                fb_pair = fb_sub_all[fb_sub_all["pair_id"] == sel_pair].copy()
                if not fb_pair.empty:
                    h_fb = (
                        fb_pair.groupby("hour", as_index=False)[["congestion_inbound", "congestion_outbound", "net_diff"]]
                        .mean()
                        .sort_values("hour")
                    )
                    cam_in, cam_out = int(fb_pair["cam_id_inbound"].iloc[0]), int(fb_pair["cam_id_outbound"].iloc[0])
                    max_in_row = h_fb.loc[h_fb["net_diff"].idxmax()]
                    max_out_row = h_fb.loc[h_fb["net_diff"].idxmin()]
                    st.caption(
                        tr(
                            f"Camera C{cam_in} (into the city) · camera C{cam_out} (out of the city) · "
                            f"into the city peaks **{int(max_in_row['hour']):02d}:00** · out of the city peaks **{int(max_out_row['hour']):02d}:00**",
                            f"กล้อง C{cam_in} (ขาเข้าเมือง) · กล้อง C{cam_out} (ขาออกเมือง) · "
                            f"ขาเข้าติดสุด **{int(max_in_row['hour']):02d}:00 น.** · ขาออกติดสุด **{int(max_out_row['hour']):02d}:00 น.**",
                        )
                    )

                    fig_p = go.Figure()
                    fig_p.add_trace(go.Scatter(x=h_fb["hour"], y=h_fb["congestion_inbound"], mode="lines+markers", name=tr(f"Into the city (C{cam_in})", f"ขาเข้าเมือง (C{cam_in})"), line=dict(color=_IN_COL, width=2.4)))
                    fig_p.add_trace(go.Scatter(x=h_fb["hour"], y=h_fb["congestion_outbound"], mode="lines+markers", name=tr(f"Out of the city (C{cam_out})", f"ขาออกเมือง (C{cam_out})"), line=dict(color=_OUT_COL, width=2.4)))
                    fig_p.add_trace(
                        go.Bar(
                            x=h_fb["hour"],
                            y=h_fb["net_diff"],
                            name=tr("Difference", "ส่วนต่าง"),
                            marker_color=["rgba(127,160,201,0.4)" if v >= 0 else "rgba(217,120,111,0.4)" for v in h_fb["net_diff"]],
                        )
                    )
                    fig_p.add_hline(y=0, line_color="#64748b", line_width=1)
                    fig_p.update_layout(
                        height=280,
                        margin=dict(l=10, r=10, t=15, b=10),
                        xaxis_title=tr("Hour", "ชั่วโมง"),
                        yaxis_title=tr("Traffic Score", "คะแนนรถติด"),
                        legend=dict(orientation="h", y=1.16),
                    )
                    st.plotly_chart(fig_p, width="stretch")
        else:
            st.info(tr("Reversible-lane data missing.", "ไม่พบข้อมูลช่องทางพิเศษ"))

    # -------------------------------------------------------------------------
    # Sub-Tab 3: 4 Urban Road Archetypes (Map + 3D PCA + Signature Heatmap)
    # -------------------------------------------------------------------------
    if view == "types":
        if not clust_df.empty:
            archetype_colors = {
                road_type_name(k): v
                for k, v in {
                    "Central Motorcycle Intersections": "#8EB8CC",
                    "All-Day Heavy Traffic": "#D9786F",
                    "Weekday Evening Outbound": "#E0B36A",
                    "Outer Freight & Weekend Roads": "#B7A1D6",
                }.items()
            }
            sig_cols = [
                "morning_rush_score",
                "midday_score",
                "evening_rush_score",
                "weekend_weekday_ratio",
                "motorcycle_share",
                "heavy_vehicle_share",
            ]
            # Per-type averages, keyed by the raw (English) type name from the data.
            prof_raw = clust_df.groupby("archetype_label")[sig_cols].mean()
            prof_raw["avg_score"] = prof_raw[["morning_rush_score", "midday_score", "evening_rush_score"]].mean(axis=1)

            # Each card leads with the one number that makes this type different, plus a plain-language label.
            card_text = {
                "Central Motorcycle Intersections": (
                    lambda p: f"{p['motorcycle_share'] * 100:.0f}%",
                    tr("of vehicles are motorbikes — the most of any type", "ของรถเป็นมอเตอร์ไซค์ มากที่สุด"),
                ),
                "All-Day Heavy Traffic": (
                    lambda p: f"{p['avg_score']:.0f}",
                    tr("traffic score all day — the most jammed type", "คะแนนรถติดทั้งวัน ติดหนักที่สุด"),
                ),
                "Weekday Evening Outbound": (
                    lambda p: f"{p['evening_rush_score']:.0f}",
                    tr("evening score — peaks after work, quiet at weekends", "คะแนนช่วงเย็น พีคหลังเลิกงาน วันหยุดโล่ง"),
                ),
                "Outer Freight & Weekend Roads": (
                    lambda p: f"{p['heavy_vehicle_share'] * 100:.0f}%",
                    tr("buses & trucks — the most of any type", "เป็นรถใหญ่ มากที่สุด"),
                ),
            }
            raw_order = (
                clust_df.groupby("archetype_label")["cluster_id"].first().sort_values().index.tolist()
            )
            raw_counts = clust_df.groupby("archetype_label")["cam_id"].count()
            cards_html = ""
            for raw in raw_order:
                p = prof_raw.loc[raw]
                lbl = road_type_name(raw)
                clr = archetype_colors.get(lbl, "#8EB8CC")
                big_fmt, big_lbl = card_text.get(raw, (lambda _p: "", ""))
                foot = tr(
                    f"{int(raw_counts[raw])} cameras · avg score {p['avg_score']:.0f}",
                    f"{int(raw_counts[raw])} กล้อง · คะแนนเฉลี่ย {p['avg_score']:.0f}",
                )
                cards_html += (
                    f"<div class='bkk-type' style='--tone:{clr}'>"
                    f"<div class='bkk-type-head'><span class='bkk-type-dot'></span>"
                    f"<span class='bkk-type-name'>{html.escape(lbl)}</span></div>"
                    f"<div class='bkk-type-big'>{big_fmt(p)}</div>"
                    f"<div class='bkk-type-lbl'>{html.escape(big_lbl)}</div>"
                    f"<div class='bkk-type-foot'>{html.escape(foot)}</div></div>"
                )
            # One grid (not 4 Streamlit columns) so every card is the same height.
            st.markdown(f"<div class='bkk-types'>{cards_html}</div>", unsafe_allow_html=True)

            # Show readable, translated type names everywhere below
            clust_df = clust_df.assign(archetype_label=clust_df["archetype_label"].map(road_type_name))
            grp_counts = clust_df.groupby(["cluster_id", "archetype_label"], as_index=False)["cam_id"].count().sort_values("cluster_id")

            view_labels = {
                "map": tr("Map", "แผนที่"),
                "pca_3d": tr("3D view", "มุมมอง 3 มิติ"),
            }
            c_vis = st.container()
            with c_vis:
                clust_view = pick(
                    st.segmented_control,
                    tr("View", "มุมมอง"),
                    ["map", "pca_3d"],
                    index=0,
                    format_func=lambda k: view_labels[k],
                    key="t2_clust_view",
                    label_visibility="collapsed",
                )
                if clust_view == "map":
                    type_lbls = grp_counts["archetype_label"].tolist()
                    cam_score = clust_df[["morning_rush_score", "midday_score", "evening_rush_score"]].mean(axis=1)
                    # Dot size follows how jammed the camera is (avg score ~20 → small, ~70 → large).
                    # (no leading "_" in these names: itertuples() renames such columns)
                    clust_df = clust_df.assign(
                        score_avg=cam_score, dot_size=(9 + (cam_score - 20.0) / 50.0 * 13).clip(9, 22)
                    )

                    def _hover(sub: pd.DataFrame, lbl: str) -> list[str]:
                        return [
                            f"<b>C{int(r.cam_id)} · {r.location_en}</b><br>"
                            + tr(
                                f"{lbl} · avg score {r.score_avg:.0f}<br>"
                                f"Morning {r.morning_rush_score:.0f} · evening {r.evening_rush_score:.0f}<br>"
                                f"Motorbikes {r.motorcycle_share*100:.0f}% · buses & trucks {r.heavy_vehicle_share*100:.0f}%",
                                f"{lbl} · คะแนนเฉลี่ย {r.score_avg:.0f}<br>"
                                f"เช้า {r.morning_rush_score:.0f} · เย็น {r.evening_rush_score:.0f}<br>"
                                f"มอเตอร์ไซค์ {r.motorcycle_share*100:.0f}% · รถใหญ่ {r.heavy_vehicle_share*100:.0f}%",
                            )
                            for r in sub.itertuples()
                        ]

                    fig_map = go.Figure()
                    for lbl in type_lbls:
                        sub_c = clust_df[clust_df["archetype_label"] == lbl]
                        fig_map.add_trace(
                            go.Scattermap(
                                lat=sub_c["lat"],
                                lon=sub_c["lon"],
                                mode="markers",
                                marker=dict(
                                    size=sub_c["dot_size"],
                                    color=archetype_colors.get(str(lbl), "#8EB8CC"),
                                    opacity=0.9,
                                ),
                                name=f"{lbl} ({len(sub_c)})",
                                text=_hover(sub_c, str(lbl)),
                                hoverinfo="text",
                            )
                        )

                    # Fit the view to the cameras instead of a fixed city-wide zoom (less empty map around them).
                    lat_lo, lat_hi = float(clust_df["lat"].min()), float(clust_df["lat"].max())
                    lon_lo, lon_hi = float(clust_df["lon"].min()), float(clust_df["lon"].max())
                    map_h, map_w = 480, 1150  # px, approx. rendered size
                    zoom_lon = np.log2(map_w * 360.0 / (256.0 * max(lon_hi - lon_lo, 1e-3)))
                    zoom_lat = np.log2(map_h * 360.0 / (256.0 * max(lat_hi - lat_lo, 1e-3) * 1.03))
                    fit_zoom = float(min(zoom_lon, zoom_lat)) - 0.85  # padding so edge cameras aren't clipped
                    fig_map.update_layout(
                        map=dict(
                            style="carto-darkmatter",
                            center=dict(lat=(lat_lo + lat_hi) / 2, lon=(lon_lo + lon_hi) / 2),
                            zoom=fit_zoom,
                        ),
                        height=map_h,
                        margin=dict(l=0, r=0, t=0, b=0),
                        legend=dict(orientation="h", y=0.99, x=0.01, bgcolor="rgba(17,20,24,0.72)", font=dict(color="#ffffff", size=11)),
                    )
                    st.plotly_chart(fig_map, width="stretch")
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
                                "pca_1": tr("Overall traffic", "ความติดโดยรวม"),
                                "pca_2": tr("Trucks & weekends", "รถบรรทุก & วันหยุด"),
                                "pca_3": tr("Motorbikes & evenings", "มอเตอร์ไซค์ & ช่วงเย็น"),
                                "archetype_label": tr("Type", "ประเภท"),
                            },
                            category_orders={"archetype_label": grp_counts["archetype_label"].tolist()},
                            height=480,
                        )
                        fig_3d.update_traces(marker=dict(size=5, line=dict(width=0)))
                        # Highlight each type's cluster: a translucent hull around its core points (the 90% nearest
                        # its centre, so a few outliers don't balloon the shape). No centre labels — the centres sit
                        # close together and the names overlap; the legend names the colours.
                        # Same legendgroup as the points, so clicking a legend entry shows/hides the whole group.
                        for lbl in grp_counts["archetype_label"].tolist():
                            pts = clust_df.loc[clust_df["archetype_label"] == lbl, ["pca_1", "pca_2", "pca_3"]].to_numpy(dtype=float)
                            pts = pts[np.isfinite(pts).all(axis=1)]
                            if len(pts) < 4:
                                continue
                            ctr = pts.mean(axis=0)
                            dist = np.linalg.norm(pts - ctr, axis=1)
                            core = pts[dist <= np.quantile(dist, 0.9)]
                            clr = archetype_colors.get(str(lbl), "#8EB8CC")
                            if len(core) >= 4:
                                fig_3d.add_trace(
                                    go.Mesh3d(
                                        x=core[:, 0], y=core[:, 1], z=core[:, 2], alphahull=0,
                                        color=clr, opacity=0.2, flatshading=True,
                                        lighting=dict(ambient=0.9, diffuse=0.2, specular=0.0),
                                        hoverinfo="skip", showlegend=False, legendgroup=str(lbl),
                                    )
                                )
                        # Dark, low-contrast box instead of Plotly's light default; PCA tick numbers carry no meaning.
                        # Opaque colours: WebGL 3D scenes don't reliably honour alpha in axis backgrounds.
                        axis_style = dict(
                            backgroundcolor="#1A1C22",
                            showbackground=True,
                            gridcolor="#2C2F37",
                            zerolinecolor="#3A3E48",
                            showticklabels=False,
                            showspikes=False,
                            title_font=dict(size=13, color="rgba(245,245,247,0.75)"),
                        )
                        fig_3d.update_layout(
                            scene=dict(xaxis=axis_style, yaxis=axis_style, zaxis=axis_style, bgcolor="rgba(0,0,0,0)"),
                            paper_bgcolor="rgba(0,0,0,0)",
                            margin=dict(l=0, r=0, t=10, b=0),
                            # 2 × 2 legend instead of 3 + 1
                            legend=dict(
                                title=None, orientation="h", yanchor="top", y=0.0, x=0.5, xanchor="center",
                                # 34% per entry → exactly 2 per row at any width
                                entrywidth=0.34, entrywidthmode="fraction", font=dict(size=13),
                            ),
                        )
                        st.plotly_chart(fig_3d, width="stretch")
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
                        st.plotly_chart(fig_pca, width="stretch")

            # ── "What sets each type apart": real numbers side by side, a mini bar per cell, top value in bold ──
            st.markdown(
                f"<div class='bkk-sec-title'>{html.escape(tr('What sets each type apart', 'จุดเด่นของแต่ละประเภท'))}</div>",
                unsafe_allow_html=True,
            )
            st.caption(tr("Bold = emphasize", "ตัวหนา = จุดเด่น"))
            cmp_cols = (
                # column key, header, value -> display text
                ("morning_rush_score", tr("Morning", "เช้า"), lambda v: f"{v:.0f}"),
                ("midday_score", tr("Midday", "กลางวัน"), lambda v: f"{v:.0f}"),
                ("evening_rush_score", tr("Evening", "เย็น"), lambda v: f"{v:.0f}"),
                ("weekend_weekday_ratio", tr("Weekend vs weekday", "วันหยุด เทียบวันทำงาน"), lambda v: f"{v * 100:.0f}%"),
                ("motorcycle_share", tr("Motorbikes", "มอเตอร์ไซค์"), lambda v: f"{v * 100:.0f}%"),
                ("heavy_vehicle_share", tr("Buses & trucks", "รถใหญ่"), lambda v: f"{v * 100:.0f}%"),
            )
            col_max = {c: float(prof_raw[c].max()) for c, _, _ in cmp_cols}
            # Emphasised cells = the highest in each column, plus each type's defining trait even when another
            # type scores higher (e.g. "Evening Outbound" peaks in the evening, though "All-Day Jam" is higher),
            # and its weekend ratio, which matters for being the *lowest* (the quietest weekends of any type).
            extra_emphasis = {("Weekday Evening Outbound", "evening_rush_score"), ("Weekday Evening Outbound", "weekend_weekday_ratio")}
            col_tips = {
                "weekend_weekday_ratio": tr(
                    "Average traffic score on weekends divided by weekdays, at the same cameras. "
                    "100% = just as jammed on weekends. Below 100% = quieter on weekends: "
                    "the lower it is, the more the road is driven by work commutes.",
                    "คะแนนรถติดเฉลี่ยวันหยุด หารด้วยวันทำงาน ของกล้องกลุ่มเดียวกัน · "
                    "100% = วันหยุดติดเท่าวันทำงาน · ต่ำกว่า 100% = วันหยุดโล่งกว่า "
                    "ยิ่งต่ำยิ่งเป็นถนนที่รถติดเพราะคนไปทำงาน",
                ),
            }
            head_grp = (
                "<tr><th></th>"
                f"<th class='grp' colspan='3'>{html.escape(tr('Traffic score (0–100)', 'คะแนนรถติด (0–100)'))}</th>"
                f"<th class='grp'>{html.escape(tr('Weekend', 'วันหยุด'))}</th>"
                f"<th class='grp' colspan='2'>{html.escape(tr('Vehicle mix', 'สัดส่วนรถ'))}</th></tr>"
            )
            def _th(c: str, h: str) -> str:
                tip = col_tips.get(c)
                icon = (
                    f" <span class='bkk-tip' tabindex='0' aria-label='{html.escape(tip, quote=True)}' "
                    f"data-tip='{html.escape(tip, quote=True)}'>i</span>"
                    if tip else ""
                )
                return f"<th>{html.escape(h)}{icon}</th>"

            head = "<tr><th></th>" + "".join(_th(c, h) for c, h, _ in cmp_cols) + "</tr>"
            body = ""
            for raw in raw_order:
                p = prof_raw.loc[raw]
                lbl = road_type_name(raw)
                clr = archetype_colors.get(lbl, "#8EB8CC")
                cells = ""
                for c, _, fmt in cmp_cols:
                    v = float(p[c])
                    top = " top" if np.isclose(v, col_max[c]) or (raw, c) in extra_emphasis else ""
                    pct = 100.0 * v / col_max[c] if col_max[c] > 0 else 0.0
                    cells += (
                        f"<td><div class='v{top}'>{fmt(v)}</div>"
                        f"<div class='bar'><div class='{top.strip()}' style='width:{pct:.0f}%'></div></div></td>"
                    )
                body += f"<tr style='--tone:{clr}'><td class='type'><i></i>{html.escape(lbl)}</td>{cells}</tr>"
            st.markdown(f"<table class='bkk-cmp'><thead>{head_grp}{head}</thead><tbody>{body}</tbody></table>", unsafe_allow_html=True)
        else:
            st.info(tr("Road-type data missing — run stage 04 first.", "ไม่พบข้อมูลประเภทถนน · รัน stage 04 ก่อน"))


def render_corridor_waves(t4: dict[str, pd.DataFrame]) -> None:
    page_header(
        tr("Rush hours", "ช่วงเวลารถติด"),
        tr("When and where each main road jams, from the city centre to the outskirts.", "ถนนสายหลักแต่ละเส้นติดตรงไหน ช่วงเวลาใด ตั้งแต่ใจกลางเมืองถึงรอบนอก"),
    )
    _render(t4, "waves")


def render_tidal_flow(t4: dict[str, pd.DataFrame]) -> None:
    page_header(
        tr("In & out of town", "ขาเข้า–ขาออกเมือง"),
        tr("Mornings jam into the city, evenings out of it — and where a reversible lane would help.", "เช้ารถติดขาเข้าเมือง เย็นติดขาออก และจุดที่ควรเปิดช่องทางพิเศษ (เลนสวน)"),
    )
    _render(t4, "tidal")


def render_road_types(t4: dict[str, pd.DataFrame]) -> None:
    page_header(
        tr("Road types", "ประเภทถนน"),
        tr(
            "All 100 cameras grouped into 4 types by when they jam and which vehicles use them.",
            "แบ่งกล้อง 100 จุดเป็น 4 ประเภท ตามช่วงเวลาที่ติดและประเภทรถที่ใช้ถนน",
        ),
    )
    _render(t4, "types")
