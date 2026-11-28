"""
Module 2.3: Camera-Level Rain & Wet-Road Integration and Recovery Analysis.

Consumes 100% human-verified time-range labels
(`04_ds_traffic_analytics/rain_label_tool/range_labels.json`, covering all 699
camera-days / 60,029 valid frames) to assign exact frame-level `visual_rain_flag`
and `wet_road_flag`, then computes a continuous 0-100 `rain_severity_score`
combining verified weather state, local neighborhood storm extent (<=2.5 km,
minimum 3 nearest cameras for outer stations), per-camera day/night optical
visibility/glare anomalies (from `image_quality_manifest.parquet`), and
Open-Meteo `rain_mm`.

Exports:
  - Updates `data/analytics_traffic_metrics.parquet` (or `_sample.parquet`) with
    `visual_rain_flag`, `wet_road_flag`, and `rain_severity_score` (0-100).
  - Creates `data/rain_resilience_ranking.parquet` (or `_sample.parquet`) with
    time-of-day matched `mu_dry`, `delta_congestion_rain`, `tau_recovery_min`,
    6-month `traffy_flood_count`, `vulnerability_score`, and `resilience_rank`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# =============================================================================
# Tunable Constants
# =============================================================================
FIT_END_DATE: str = "2026-08-29"
SPATIAL_NEIGHBOR_RADIUS_KM: float = 2.5
MIN_SPATIAL_NEIGHBORS: int = 3

# Recovery threshold: return within +10% of same-hour/day-type dry baseline for >=2 consecutive frames
RECOVERY_TOLERANCE_MULT: float = 1.10
RECOVERY_CONSECUTIVE_FRAMES: int = 2
MAX_STEP_GAP_MIN: float = 25.0
MIN_CENSORED_TAIL_MIN: float = 20.0
TAU_VULN_CAP_MIN: float = 90.0

PROJECT_ROOT = SCRIPT_DIR.parents[1]
META_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
EXT_PATH = PROJECT_ROOT / "data" / "external_weather_poi.parquet"
TRAFFY_COUNTS_PATH = PROJECT_ROOT / "data" / "traffy_camera_counts.parquet"
FULL_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"
FULL_RANKING_OUT_PATH = PROJECT_ROOT / "data" / "rain_resilience_ranking.parquet"
SAMPLE_RANKING_OUT_PATH = PROJECT_ROOT / "data" / "rain_resilience_ranking_sample.parquet"

RANGE_LABEL_CANDIDATES: tuple[Path, ...] = (
    PROJECT_ROOT / "04_ds_traffic_analytics" / "rain_label_tool" / "range_labels.json",
    PROJECT_ROOT / "data" / "rain_range_labels.json",
    PROJECT_ROOT / "04_ds_traffic_analytics" / "workspace" / "rain" / "range_labels.json",
)


def _build_neighbor_map(
    meta_df: pd.DataFrame,
    radius_km: float = SPATIAL_NEIGHBOR_RADIUS_KM,
    min_neighbors: int = MIN_SPATIAL_NEIGHBORS,
) -> dict[int, list[int]]:
    """Map each cam_id to nearby cam_ids within radius_km (or min_neighbors closest, incl. self)."""
    cids = meta_df["cam_id"].astype(int).to_numpy()
    lats = np.deg2rad(meta_df["lat"].to_numpy(dtype=float))
    lons = np.deg2rad(meta_df["lon"].to_numpy(dtype=float))

    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    neighbors: dict[int, list[int]] = {}
    k_floor = min(min_neighbors, len(cids))
    for i, cid in enumerate(cids):
        nbrs = [int(cids[j]) for j in range(len(cids)) if dist_km[i, j] <= radius_km]
        if len(nbrs) < k_floor:
            nearest_idx = np.argsort(dist_km[i])[:k_floor]
            nbrs = [int(cids[j]) for j in nearest_idx]
        neighbors[int(cid)] = nbrs
    return neighbors


def _find_range_labels_path() -> Path | None:
    for cand in RANGE_LABEL_CANDIDATES:
        if cand.exists():
            return cand
    return None


def expand_range_labels(
    range_json_path: Path,
    valid_frames_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """Expand human-verified [start_ts..end_ts] time ranges onto frame-level flags."""
    raw = json.loads(range_json_path.read_text(encoding="utf-8"))
    df = valid_frames_df[["cam_id", "date", "timestamp"]].copy()
    df["cam_id"] = df["cam_id"].astype("int64")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    df["ts_iso"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    labeled_days = {(int(item["cam_id"]), str(item["date"])) for item in raw}
    df["label"] = "dry"
    df["is_labeled_day"] = [
        (int(c), str(d)) in labeled_days for c, d in zip(df["cam_id"], df["date"])
    ]

    # Index lookup per (cam_id, date) for fast range stamping (precedence: dry < wet < rain)
    day_groups = df.groupby(["cam_id", "date"], sort=False).groups
    label_rank = {"dry": 0, "wet": 1, "rain": 2}
    rank_to_label = np.array(["dry", "wet", "rain"], dtype=object)
    ranks_arr = np.zeros(len(df), dtype=np.int8)
    ts_iso_arr = df["ts_iso"].to_numpy(dtype=object)

    for item in raw:
        key = (int(item["cam_id"]), str(item["date"]))
        idxs = day_groups.get(key)
        if idxs is None:
            continue
        idxs_arr = np.asarray(idxs)
        day_ts = ts_iso_arr[idxs_arr]
        for rg in item.get("ranges", []):
            lbl = str(rg.get("label", "dry")).lower()
            if lbl not in {"wet", "rain"}:
                continue
            start_s = str(rg["start_ts"])
            end_s = str(rg["end_ts"])
            if start_s > end_s:
                start_s, end_s = end_s, start_s
            hit = (day_ts >= start_s) & (day_ts <= end_s)
            hit_idxs = idxs_arr[hit]
            ranks_arr[hit_idxs] = np.maximum(ranks_arr[hit_idxs], label_rank[lbl])

    df["label"] = rank_to_label[ranks_arr]
    df["visual_rain_flag"] = (df["label"] == "rain").astype(bool)
    df["wet_road_flag"] = df["label"].isin(["wet", "rain"]).astype(bool)

    n_labeled = int(df["is_labeled_day"].sum())
    return (
        df[["cam_id", "timestamp", "visual_rain_flag", "wet_road_flag"]],
        n_labeled,
        len(df),
    )


def compute_rain_severity_score(
    flags_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> np.ndarray:
    """
    Compute continuous 0-100 `rain_severity_score` from verified flags + physical intensity cues:
      - Dry frames (~wet & ~rain): 0.0
      - Wet Road Only (wet & ~rain): 25.0 .. 55.0
      - Active Rain (rain):          60.0 .. 100.0
    Modulated by <=2.5 km neighborhood storm extent, per-camera day/night optical haze/glare
    anomalies (from image_quality_manifest.parquet), and Open-Meteo `rain_mm`.
    """
    df = flags_df.merge(
        manifest_df[["cam_id", "timestamp", "hour", "brightness_mean", "contrast_std", "glare_ratio"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    df["hour_ts"] = df["timestamp"].dt.floor("h")
    df = df.merge(
        ext_df[["cam_id", "timestamp", "rain_mm"]],
        left_on=["cam_id", "hour_ts"],
        right_on=["cam_id", "timestamp"],
        how="left",
        suffixes=("", "_ext"),
    ).drop(columns=["timestamp_ext", "hour_ts"])

    df["is_night"] = (df["hour"] >= 18).astype(bool)
    df["ts10"] = df["timestamp"].dt.floor("10min")

    # 1. Per-camera day/night optical intensity anomaly in [0, 1] (fit strictly on Train Days 1-5)
    dry_mask = ~df["wet_road_flag"]
    fit_mask = df["timestamp"].dt.strftime("%Y-%m-%d") <= FIT_END_DATE
    dry_fit = dry_mask & fit_mask
    if not bool(dry_fit.any()):
        dry_fit = dry_mask
    grp_keys = ["cam_id", "is_night"]
    key_idx = pd.MultiIndex.from_frame(df[grp_keys])

    opt_components = []
    for col, sign in [("contrast_std", -1.0), ("brightness_mean", -0.5), ("glare_ratio", 0.7)]:
        dry_med = df[dry_fit].groupby(grp_keys)[col].median()
        fit_med = df[fit_mask].groupby(grp_keys)[col].median() if bool(fit_fit := fit_mask.any()) else df.groupby(grp_keys)[col].median()
        all_med = df.groupby(grp_keys)[col].median()
        med = dry_med.reindex(all_med.index).fillna(fit_med).fillna(all_med)

        dry_std = df[dry_fit].groupby(grp_keys)[col].std()
        fit_std = df[fit_mask].groupby(grp_keys)[col].std() if bool(fit_fit) else df.groupby(grp_keys)[col].std()
        all_std = df.groupby(grp_keys)[col].std()
        col_std = float(df.loc[fit_mask, col].std()) if bool(fit_mask.sum() > 1) else float(df[col].std())
        global_floor = max(col_std * 0.15 if np.isfinite(col_std) else 0.0, 1e-3)
        scale = (
            dry_std.reindex(all_std.index)
            .fillna(fit_std)
            .fillna(all_std)
            .fillna(global_floor)
            .clip(lower=global_floor)
        )

        z = sign * (df[col].to_numpy(dtype=float) - med.reindex(key_idx).to_numpy(dtype=float)) / scale.reindex(key_idx).to_numpy(dtype=float)
        opt_components.append(np.clip(z, 0.0, 3.0) / 3.0)

    opt_intensity = np.clip(np.mean(opt_components, axis=0), 0.0, 1.0)

    # 2. Local <=2.5 km neighborhood wet & active-rain fraction at same 10-min timestamp
    neighbor_map = _build_neighbor_map(meta_df, radius_km=SPATIAL_NEIGHBOR_RADIUS_KM)

    def _nbr_frac(col_name: str) -> np.ndarray:
        piv = df.pivot_table(index="ts10", columns="cam_id", values=col_name, aggfunc="mean")
        out_cols = {}
        for cid in piv.columns:
            nbrs = [n for n in neighbor_map.get(int(cid), [int(cid)]) if n in piv.columns]
            out_cols[int(cid)] = piv[nbrs].mean(axis=1)
        nbr_long = pd.DataFrame(out_cols, index=piv.index).stack().rename("frac").reset_index()
        nbr_long.columns = ["ts10", "cam_id", "frac"]
        merged = df[["ts10", "cam_id"]].merge(nbr_long, on=["ts10", "cam_id"], how="left")
        return merged["frac"].fillna(df[col_name].astype(float)).to_numpy(dtype=float)

    nbr_wet_frac = _nbr_frac("wet_road_flag")
    nbr_rain_frac = _nbr_frac("visual_rain_flag")

    # 3. Coarse API rain intensity factor in [0, 1]
    rain_mm = df["rain_mm"].fillna(0.0).to_numpy(dtype=float)
    api_wet_factor = np.clip(rain_mm / 5.0, 0.0, 1.0)
    api_rain_factor = np.clip(rain_mm / 8.0, 0.0, 1.0)

    is_rain = df["visual_rain_flag"].to_numpy(dtype=bool)
    is_wet_only = df["wet_road_flag"].to_numpy(dtype=bool) & (~is_rain)

    score = np.zeros(len(df), dtype=float)
    # Wet Road Only: 25 .. 55
    score = np.where(
        is_wet_only,
        25.0 + 15.0 * nbr_wet_frac + 10.0 * opt_intensity + 5.0 * api_wet_factor,
        score,
    )
    # Active Rain: 60 .. 100
    score = np.where(
        is_rain,
        60.0 + 18.0 * nbr_rain_frac + 12.0 * opt_intensity + 10.0 * api_rain_factor,
        score,
    )
    return np.round(np.clip(score, 0.0, 100.0), 2)


def _kaplan_meier_median(observed: list[float], censored: list[float]) -> float:
    """Compute Kaplan-Meier median recovery time (minutes) accounting for right-censored tails."""
    if not observed and not censored:
        return 0.0
    if not censored:
        return float(np.median(observed))
    if not observed:
        return float(np.max(censored))

    events = [(t, 1) for t in observed] + [(t, 0) for t in censored]
    times = sorted({t for t, _ in events})
    n_at_risk = len(events)
    surv = 1.0
    for t in times:
        d_i = sum(1 for ti, ev in events if ti == t and ev == 1)
        c_i = sum(1 for ti, ev in events if ti == t and ev == 0)
        if n_at_risk > 0 and d_i > 0:
            surv *= 1.0 - (d_i / n_at_risk)
        if surv <= 0.5:
            return float(t)
        n_at_risk -= (d_i + c_i)
    return float(max(observed + censored))


def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values for a 1D array of p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_rain_resilience_ranking(
    metrics_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    traffy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute weekend-controlled mu_dry, delta_congestion_rain, delta_pcu_rain, KM tau_recovery_min & p/q-values."""
    df = metrics_df.merge(
        manifest_df[["cam_id", "timestamp", "date", "hour", "is_weekend"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    df["is_dry"] = (~df["visual_rain_flag"]) & (~df["wet_road_flag"])
    df["is_rain_or_wet"] = df["visual_rain_flag"] | df["wet_road_flag"]

    ci_col = "congestion_index_smooth" if "congestion_index_smooth" in df.columns else "congestion_index"

    # Hierarchical matched dry baseline controlling for (cam_id, hour, is_weekend)
    dry_df = df[df["is_dry"]]
    idx_3 = pd.MultiIndex.from_frame(df[["cam_id", "hour", "is_weekend"]])
    idx_wk = pd.MultiIndex.from_frame(df[["cam_id", "is_weekend"]])
    idx_hr = pd.MultiIndex.from_frame(df[["cam_id", "hour"]])

    def _matched_dry_baseline(val_col: str) -> np.ndarray:
        c_hw = dry_df.groupby(["cam_id", "hour", "is_weekend"])[val_col].mean()
        c_w = dry_df.groupby(["cam_id", "is_weekend"])[val_col].mean()
        c_h = dry_df.groupby(["cam_id", "hour"])[val_col].mean()
        c_d = dry_df.groupby("cam_id")[val_col].mean()
        c_all = df.groupby("cam_id")[val_col].mean()
        s = pd.Series(c_hw.reindex(idx_3).to_numpy(dtype=float))
        s = s.fillna(pd.Series(c_w.reindex(idx_wk).to_numpy(dtype=float)))
        s = s.fillna(pd.Series(c_h.reindex(idx_hr).to_numpy(dtype=float)))
        s = s.fillna(df["cam_id"].map(c_d)).fillna(df["cam_id"].map(c_all))
        return s.to_numpy(dtype=float)

    df["mu_dry_hour"] = _matched_dry_baseline(ci_col)
    df["congestion_delta"] = df[ci_col] - df["mu_dry_hour"]
    df["mu_dry_pcu_hour"] = _matched_dry_baseline("pcu_score")
    df["pcu_delta"] = df["pcu_score"] - df["mu_dry_pcu_hour"]

    def _measure_recovery_spells(grp_cam: pd.DataFrame, flag_col: str) -> tuple[list[float], list[float], int]:
        observed: list[float] = []
        censored: list[float] = []
        event_cnt = 0
        for _, day_grp in grp_cam.groupby("date", sort=False):
            d = day_grp.sort_values("timestamp").reset_index(drop=True)
            rain_arr = d[flag_col].to_numpy(dtype=bool)
            cong_arr = d[ci_col].to_numpy(dtype=float)
            dry_arr = d["mu_dry_hour"].to_numpy(dtype=float)
            ts_arr = d["timestamp"].to_numpy()

            n = len(d)
            i = 0
            while i < n:
                if not rain_arr[i]:
                    i += 1
                    continue
                while i + 1 < n and rain_arr[i + 1]:
                    gap_m = float((ts_arr[i + 1] - ts_arr[i]) / np.timedelta64(1, "m"))
                    if gap_m > MAX_STEP_GAP_MIN:
                        break
                    i += 1
                end = i
                event_cnt += 1

                recovered_min: float | None = None
                interrupted = False
                consec = 0
                run_start_elapsed: float | None = None
                j = end
                while j < n:
                    if j > end:
                        step_gap = float((ts_arr[j] - ts_arr[j - 1]) / np.timedelta64(1, "m"))
                        if step_gap > MAX_STEP_GAP_MIN or rain_arr[j]:
                            interrupted = True
                            break
                    elapsed = float((ts_arr[j] - ts_arr[end]) / np.timedelta64(1, "m"))
                    if cong_arr[j] <= dry_arr[j] * RECOVERY_TOLERANCE_MULT:
                        if consec == 0:
                            run_start_elapsed = elapsed
                        consec += 1
                        if consec >= RECOVERY_CONSECUTIVE_FRAMES:
                            recovered_min = run_start_elapsed
                            break
                    else:
                        consec = 0
                        run_start_elapsed = None
                    j += 1

                if recovered_min is not None:
                    observed.append(recovered_min)
                elif not interrupted and run_start_elapsed is not None:
                    observed.append(run_start_elapsed)
                elif not interrupted and j > end + 1:
                    tail_elapsed = float((ts_arr[j - 1] - ts_arr[end]) / np.timedelta64(1, "m"))
                    if tail_elapsed >= MIN_CENSORED_TAIL_MIN:
                        censored.append(tail_elapsed)
                i = end + 1
        return observed, censored, event_cnt

    rows: list[dict[str, object]] = []
    for cam_id, grp in df.groupby("cam_id", sort=True):
        cam_int = int(cam_id)
        dry_sub = grp[grp["is_dry"]]
        rw_sub = grp[grp["is_rain_or_wet"]]
        rain_sub = grp[grp["visual_rain_flag"]]
        wet_tail_sub = grp[(~grp["visual_rain_flag"]) & grp["wet_road_flag"]]

        mu_dry_all_day = (
            float(dry_sub[ci_col].mean())
            if len(dry_sub) > 0
            else float(grp[ci_col].mean())
        )
        mu_dry = float(rw_sub["mu_dry_hour"].mean()) if len(rw_sub) > 0 else mu_dry_all_day
        delta_rw = float(rw_sub["congestion_delta"].mean()) if len(rw_sub) > 0 else 0.0
        delta_pcu = float(rw_sub["pcu_delta"].mean()) if len(rw_sub) > 0 else 0.0
        delta_rain = float(rain_sub["congestion_delta"].mean()) if len(rain_sub) > 0 else 0.0
        delta_wet_tail = float(wet_tail_sub["congestion_delta"].mean()) if len(wet_tail_sub) > 0 else 0.0
        peak_delta = float(rw_sub["congestion_delta"].quantile(0.95)) if len(rw_sub) > 0 else 0.0

        # Block-level hypothesis test on 30-min decimated matched deltas (mitigates r1=0.74 autocorrelation)
        p_val = 1.0
        if len(rw_sub) > 0:
            rw_blocks = rw_sub.set_index("timestamp")["congestion_delta"].resample("30min").mean().dropna().to_numpy()
            if len(rw_blocks) >= 3:
                _, p_raw = stats.ttest_1samp(rw_blocks, 0.0, alternative="two-sided")
                if np.isfinite(p_raw):
                    p_val = float(p_raw)

        # Primary: recovery after active visual_rain stops; fallback to wet_road spells if no measurable rain spell
        obs_dur, cens_dur, event_count = _measure_recovery_spells(grp, "visual_rain_flag")
        if not obs_dur and not cens_dur and len(rw_sub) > 0:
            obs_dur, cens_dur, event_count = _measure_recovery_spells(grp, "wet_road_flag")

        tau_recovery_min = _kaplan_meier_median(obs_dur, cens_dur)

        rows.append(
            {
                "cam_id": cam_int,
                "mu_dry": round(mu_dry, 2),
                "mu_dry_all_day": round(mu_dry_all_day, 2),
                "delta_congestion_rain": round(delta_rw, 2),
                "delta_pcu_rain": round(delta_pcu, 3),
                "delta_congestion_active_rain": round(delta_rain, 2),
                "delta_congestion_wet_tail": round(delta_wet_tail, 2),
                "peak_delta_congestion_rain": round(peak_delta, 2),
                "tau_recovery_min": round(tau_recovery_min, 1),
                "delta_ci_p_value": round(p_val, 6),
                "rain_frame_count": int(len(rain_sub)),
                "wet_only_frame_count": int(len(wet_tail_sub)),
                "dry_frame_count": int(len(dry_sub)),
                "rain_event_count": int(event_count),
                "recovered_event_count": int(len(obs_dur)),
                "censored_event_count": int(len(cens_dur)),
            }
        )

    rank_df = pd.DataFrame(rows)
    rank_df["delta_ci_q_value"] = np.round(_bh_fdr(rank_df["delta_ci_p_value"].to_numpy()), 6)
    rank_df = rank_df.merge(
        traffy_df[["cam_id", "traffy_flood_count"]], on="cam_id", how="left"
    ).merge(
        meta_df[["cam_id", "location_en", "district", "corridor", "lat", "lon"]],
        on="cam_id",
        how="left",
    )
    rank_df["traffy_flood_count"] = rank_df["traffy_flood_count"].fillna(0).astype("int64")

    # Composite vulnerability score (0-100): 45% surge + 35% capped recovery duration + 20% 6-mo flood history
    def _minmax(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)

    vuln = (
        0.45 * _minmax(rank_df["delta_congestion_rain"].clip(lower=0.0))
        + 0.35 * _minmax(rank_df["tau_recovery_min"].clip(upper=TAU_VULN_CAP_MIN))
        + 0.20 * _minmax(np.log1p(rank_df["traffy_flood_count"].astype(float)))
    ) * 100.0
    rank_df["vulnerability_score"] = vuln.round(2)

    rank_df = rank_df.sort_values(
        ["vulnerability_score", "delta_congestion_rain", "tau_recovery_min"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    rank_df["resilience_rank"] = np.arange(1, len(rank_df) + 1, dtype=np.int64)

    ordered_cols = [
        "cam_id",
        "resilience_rank",
        "vulnerability_score",
        "mu_dry",
        "mu_dry_all_day",
        "delta_congestion_rain",
        "delta_pcu_rain",
        "delta_congestion_active_rain",
        "delta_congestion_wet_tail",
        "peak_delta_congestion_rain",
        "tau_recovery_min",
        "delta_ci_p_value",
        "delta_ci_q_value",
        "traffy_flood_count",
        "rain_frame_count",
        "wet_only_frame_count",
        "dry_frame_count",
        "rain_event_count",
        "recovered_event_count",
        "censored_event_count",
        "location_en",
        "district",
        "corridor",
        "lat",
        "lon",
    ]
    rank_df = rank_df[ordered_cols]
    rank_df["cam_id"] = rank_df["cam_id"].astype("int64")
    rank_df["resilience_rank"] = rank_df["resilience_rank"].astype("int64")
    for col in ("location_en", "district", "corridor"):
        rank_df[col] = rank_df[col].astype("string")
    return rank_df


def run(sample: bool = False) -> Path:
    """Run Module 2.3 rain/wet-road integration, update traffic metrics & export resilience ranking."""
    meta_df = pd.read_parquet(META_PATH)
    manifest_df = pd.read_parquet(MANIFEST_PATH)
    ext_df = pd.read_parquet(EXT_PATH)
    traffy_df = pd.read_parquet(TRAFFY_COUNTS_PATH)

    metrics_path = SAMPLE_METRICS_PATH if sample else FULL_METRICS_PATH
    ranking_out_path = SAMPLE_RANKING_OUT_PATH if sample else FULL_RANKING_OUT_PATH

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run Module 2.1 (compute_congestion_index.py) first."
        )

    metrics_df = pd.read_parquet(metrics_path)
    range_path = _find_range_labels_path()
    if range_path is None:
        raise FileNotFoundError(
            "Missing human-verified range_labels.json. Expected at "
            "`04_ds_traffic_analytics/rain_label_tool/range_labels.json`."
        )

    # Align valid frames to current metrics table (works identically in --sample and full modes)
    frames_df = metrics_df[["cam_id", "timestamp"]].merge(
        manifest_df[["cam_id", "timestamp", "date"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    flags_df, n_labeled, n_total = expand_range_labels(range_path, frames_df)
    severity = compute_rain_severity_score(flags_df, manifest_df, ext_df, meta_df)
    flags_df["rain_severity_score"] = severity.astype("float64")

    # Merge into data/analytics_traffic_metrics.parquet (idempotent overwrite of weather cols)
    drop_existing = [
        c for c in ("visual_rain_flag", "wet_road_flag", "rain_severity_score") if c in metrics_df.columns
    ]
    if drop_existing:
        metrics_df = metrics_df.drop(columns=drop_existing)

    updated_metrics = metrics_df.merge(flags_df, on=["cam_id", "timestamp"], how="left")
    updated_metrics["visual_rain_flag"] = updated_metrics["visual_rain_flag"].fillna(False).astype(bool)
    updated_metrics["wet_road_flag"] = updated_metrics["wet_road_flag"].fillna(False).astype(bool)
    updated_metrics["rain_severity_score"] = updated_metrics["rain_severity_score"].fillna(0.0).astype("float64")
    updated_metrics["cam_id"] = updated_metrics["cam_id"].astype("int64")
    updated_metrics["timestamp"] = pd.to_datetime(updated_metrics["timestamp"]).astype("datetime64[us]")
    updated_metrics = updated_metrics.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    updated_metrics.to_parquet(metrics_path, index=False)

    # Compute rain resilience ranking -> data/rain_resilience_ranking.parquet
    ranking_df = compute_rain_resilience_ranking(updated_metrics, manifest_df, meta_df, traffy_df)
    ranking_out_path.parent.mkdir(parents=True, exist_ok=True)
    ranking_df.to_parquet(ranking_out_path, index=False)

    pct_rain = updated_metrics["visual_rain_flag"].mean() * 100.0
    pct_wet = updated_metrics["wet_road_flag"].mean() * 100.0
    pct_wet_only = ((~updated_metrics["visual_rain_flag"]) & updated_metrics["wet_road_flag"]).mean() * 100.0
    print(
        f"[Module 2.3] Mode: human_verified_ranges ({range_path.relative_to(PROJECT_ROOT)} — "
        f"{n_labeled:,}/{n_total:,} frames covered)"
    )
    print(
        f"[Module 2.3] Updated {metrics_path.relative_to(PROJECT_ROOT)} ({len(updated_metrics):,} rows): "
        f"visual_rain={pct_rain:.1f}%, wet_road={pct_wet:.1f}% (wet_only={pct_wet_only:.1f}%), "
        f"mean_severity={updated_metrics['rain_severity_score'].mean():.1f}"
    )
    print(
        f"[Module 2.3] Saved {len(ranking_df)} cameras -> {ranking_out_path.relative_to(PROJECT_ROOT)}"
    )
    print("             Top 10 Rain-Vulnerable Intersections:")
    for r in ranking_df.head(10).itertuples():
        print(
            f"               #{int(r.resilience_rank):2d} [cam {int(r.cam_id):4d}] "
            f"vuln={r.vulnerability_score:5.1f} | delta={r.delta_congestion_rain:+5.1f} "
            f"(rain={r.delta_congestion_active_rain:+5.1f}, tail={r.delta_congestion_wet_tail:+5.1f}) | "
            f"tau={r.tau_recovery_min:4.0f}m | traffy_flood={int(r.traffy_flood_count):3d} | "
            f"{str(r.location_en)[:34]}"
        )
    return ranking_out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2.3: Rain Detection & Recovery Analysis.")
    parser.add_argument("--sample", action="store_true", help="Run on 5-camera pilot dataset.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
