"""
Module 2.2: Corridor Auto-Ordering, Space-Time Heatmaps & Bidirectional Tidal Flow.

Implements:
  - Automatic Inner-to-Outer geographical ordering of cameras along verified linear corridors
    -> `data/corridor_camera_order.parquet`
  - 10-minute Corridor Space-Time Heatmap matrices (06:00-21:00)
    -> `data/corridor_spacetime_heatmap.parquet` (or `_sample.parquet`)
  - Macro directional flow (all Inbound vs. Outbound cameras, weekday vs. weekend)
    -> `data/macro_directional_flow.parquet` (or `_sample.parquet`)
  - Micro 6-footbridge-pair Tidal Imbalance Index & reversible-lane candidate windows
    -> `data/footbridge_tidal_flow.parquet` (or `_sample.parquet`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


# =============================================================================
# Tunable Constants
# =============================================================================
# Siam / Pathum Wan CBD reference anchor for Inner -> Outer corridor orientation
CBD_REF_LAT: float = 13.7466
CBD_REF_LON: float = 100.5347

# Radius (km) for grouping co-located cameras at the same physical junction/footbridge
SITE_CLUSTER_RADIUS_KM: float = 0.12

# Optional manual camera ID sequence overrides per corridor name after visual inspection
MANUAL_CORRIDOR_OVERRIDES: dict[str, list[int]] = {}

# Optional corridor renames after pruning to a single road spine
CORRIDOR_RENAME: dict[str, str] = {
    "Pathum Wan - Phetchaburi - Victory Monument": "Phetchaburi Road",
    "Phahon Yothin - Lat Phrao": "Phahon Yothin",
    "Sathon - Naradhiwas - Rama 3": "Naradhiwas Ratchanakharin Road",
}

# Additional cameras assigned to a corridor (can be reassigned from another zone or shared across roads)
EXTRA_CORRIDOR_CAMS: dict[str, list[int]] = {
    "Phahon Yothin": [277],
}

# New linear corridors split out from broader regional zones (unmentioned cameras stay in their original zone)
SPLIT_CORRIDORS: dict[str, list[int]] = {
    "Rama 5 Road": [546, 1368, 233, 1063, 363, 332, 630, 230, 18, 1028],
    "Samsen Road": [576, 70, 1361, 370, 371, 1362, 556],
    "Chakkraphatdiphong Road": [569, 1039, 1589, 68, 913],
}

# Corridors and individual cameras excluded from 1D shockwave heatmaps
# (kept in corridor_camera_order.parquet with is_corridor_included=False and grayed out on maps)
EXCLUDED_CORRIDORS: set[str] = {
    "East Bangkok (Ramkhamhaeng - On Nut)",
    "Thon Buri - Charoen Nakhon - Borommaratchachonnani",
}
EXCLUDED_CAM_IDS: set[int] = {
    # Thon Buri far-west outliers (entire zone now excluded via EXCLUDED_CORRIDORS)
    529,
    1188,
    572,
    # Pathum Wan - Victory Monument disconnected cameras (keeping Phetchaburi Road: 500, 256, 251, 250; 277 moved to Phahon Yothin)
    542,
    619,
    432,
    239,
    277,
    11,
    82,
    # Phahon Yothin - Lat Phrao off-corridor cameras (Sutthisan, Vibhavadi, Lat Phrao)
    1112,
    141,
    137,
    136,
    # Old Town - Dusit - Rama 5 excluded outliers (411 & 412 share exact Phra Athit coords)
    169,
    150,
    228,
    1060,
    301,
    411,
    412,
    413,
    395,
    414,
    # Sathon - Naradhiwas - Rama 3 off-corridor cameras (keeping Naradhiwas: 603, 604, 196, 206, 75)
    599,
    194,
    88,
    186,
    188,
}

DIRECTION_SORT_ORDER: dict[str, int] = {
    "Inbound": 0,
    "None": 1,
    "Outbound": 2,
}

# Tidal flow constants (GOAL.md Module 2.2)
TIDAL_EPSILON: float = 1e-6
TIDAL_IMBALANCE_THRESHOLD: float = 0.40
CONGESTION_ACTIONABLE_THRESHOLD: float = 40.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
FULL_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"

ORDER_OUT_PATH = PROJECT_ROOT / "data" / "corridor_camera_order.parquet"
FULL_HEATMAP_OUT_PATH = PROJECT_ROOT / "data" / "corridor_spacetime_heatmap.parquet"
SAMPLE_HEATMAP_OUT_PATH = PROJECT_ROOT / "data" / "corridor_spacetime_heatmap_sample.parquet"
FULL_MACRO_OUT_PATH = PROJECT_ROOT / "data" / "macro_directional_flow.parquet"
SAMPLE_MACRO_OUT_PATH = PROJECT_ROOT / "data" / "macro_directional_flow_sample.parquet"
FULL_TIDAL_OUT_PATH = PROJECT_ROOT / "data" / "footbridge_tidal_flow.parquet"
SAMPLE_TIDAL_OUT_PATH = PROJECT_ROOT / "data" / "footbridge_tidal_flow_sample.parquet"


def _to_local_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Project WGS84 lat/lon coordinates into local metric (x, y) km around Bangkok CBD."""
    y_km = (lat - CBD_REF_LAT) * 110.574
    x_km = (lon - CBD_REF_LON) * 111.320 * np.cos(np.deg2rad(CBD_REF_LAT))
    return np.column_stack([x_km, y_km])


def _solve_open_tsp_2opt(pts: np.ndarray) -> list[int]:
    """Find a minimum-length open path visiting all points via multi-start NN + 2-opt."""
    n = len(pts)
    if n <= 2:
        return list(range(n))

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    best_path: list[int] | None = None
    best_len = float("inf")

    for start in range(n):
        unvisited = set(range(n)) - {start}
        path = [start]
        while unvisited:
            last = path[-1]
            nxt = min(unvisited, key=lambda j: dmat[last, j])
            path.append(nxt)
            unvisited.remove(nxt)

        improved = True
        while improved:
            improved = False
            for i in range(n - 2):
                for j in range(i + 2, n):
                    old_cost = dmat[path[i], path[i + 1]] + (
                        dmat[path[j], path[j + 1]] if j + 1 < n else 0.0
                    )
                    new_cost = dmat[path[i], path[j]] + (
                        dmat[path[i + 1], path[j + 1]] if j + 1 < n else 0.0
                    )
                    if new_cost + 1e-9 < old_cost:
                        path[i + 1 : j + 1] = reversed(path[i + 1 : j + 1])
                        improved = True

        total_len = sum(float(dmat[path[k], path[k + 1]]) for k in range(n - 1))
        if total_len < best_len:
            best_len = total_len
            best_path = path

    return best_path if best_path is not None else list(range(n))


def _group_corridor_sites(grp: pd.DataFrame, xy_all: np.ndarray) -> list[list[int]]:
    """Cluster co-located cameras (shared pair_id or within SITE_CLUSTER_RADIUS_KM)."""
    sites: list[list[int]] = []
    for i in range(len(grp)):
        pid = str(grp.loc[i, "pair_id"])
        found_idx: int | None = None
        for sid, members in enumerate(sites):
            if pid != "None" and any(str(grp.loc[m, "pair_id"]) == pid for m in members):
                found_idx = sid
                break
            if any(float(np.linalg.norm(xy_all[i] - xy_all[m])) < SITE_CLUSTER_RADIUS_KM for m in members):
                found_idx = sid
                break
        if found_idx is None:
            sites.append([i])
        else:
            sites[found_idx].append(i)
    return sites


def compute_corridor_order(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Compute geographical Inner-to-Outer ordering for all cameras across corridors."""
    rows: list[dict[str, object]] = []
    extra_assigned_ids: set[int] = {cid for cids in EXTRA_CORRIDOR_CAMS.values() for cid in cids}

    # Apply SPLIT_CORRIDORS (moving specified cameras into their own named road corridor)
    working_meta = meta_df.copy()
    for new_corr, cam_ids in SPLIT_CORRIDORS.items():
        working_meta.loc[working_meta["cam_id"].isin(cam_ids), "corridor"] = new_corr

    for corridor, grp_raw in working_meta.groupby("corridor", sort=True):
        display_corridor = CORRIDOR_RENAME.get(str(corridor), str(corridor))
        grp_all = grp_raw.reset_index(drop=True)

        is_excl_mask = (str(corridor) in EXCLUDED_CORRIDORS) | grp_all["cam_id"].isin(EXCLUDED_CAM_IDS)
        incl_df = grp_all[~is_excl_mask].copy()
        # Only mark as excluded if not reassigned to an active corridor via EXTRA_CORRIDOR_CAMS
        excl_df = grp_all[is_excl_mask & (~grp_all["cam_id"].isin(extra_assigned_ids))].reset_index(drop=True)

        # Append any extra cameras explicitly assigned to this corridor
        extra_ids = EXTRA_CORRIDOR_CAMS.get(display_corridor, [])
        if extra_ids:
            extra_rows = meta_df[meta_df["cam_id"].isin(extra_ids)].copy()
            incl_df = pd.concat([incl_df, extra_rows], ignore_index=True).drop_duplicates(subset=["cam_id"])
        incl_df = incl_df.reset_index(drop=True)

        # 1. Order included cameras along the corridor
        if len(incl_df) > 0:
            xy_all = _to_local_km(
                incl_df["lat"].to_numpy(dtype=float), incl_df["lon"].to_numpy(dtype=float)
            )
            cbd_dists = np.linalg.norm(xy_all, axis=1)

            override_ids = MANUAL_CORRIDOR_OVERRIDES.get(display_corridor) or MANUAL_CORRIDOR_OVERRIDES.get(
                str(corridor)
            )
            if override_ids is not None:
                id_to_idx = {int(cid): idx for idx, cid in enumerate(incl_df["cam_id"])}
                ordered_indices = [id_to_idx[cid] for cid in override_ids if cid in id_to_idx]
                remaining = [i for i in range(len(incl_df)) if i not in set(ordered_indices)]
                ordered_indices.extend(remaining)
                site_group_map = {idx: pos + 1 for pos, idx in enumerate(ordered_indices)}
            else:
                sites = _group_corridor_sites(incl_df, xy_all)
                site_xy = np.array([xy_all[m].mean(axis=0) for m in sites])
                site_cbd = np.linalg.norm(site_xy, axis=1)

                site_order = _solve_open_tsp_2opt(site_xy)
                if float(site_cbd[site_order[0]]) > float(site_cbd[site_order[-1]]):
                    site_order = list(reversed(site_order))

                ordered_indices = []
                site_group_map = {}
                for s_rank, site_id in enumerate(site_order, start=1):
                    members = sorted(
                        sites[site_id],
                        key=lambda idx: (
                            DIRECTION_SORT_ORDER.get(str(incl_df.loc[idx, "direction"]), 1),
                            int(incl_df.loc[idx, "cam_id"]),
                        ),
                    )
                    for m_idx in members:
                        ordered_indices.append(m_idx)
                        site_group_map[m_idx] = s_rank

            cum_dist = 0.0
            prev_xy: np.ndarray | None = None
            for order_pos, idx in enumerate(ordered_indices, start=1):
                cur_xy = xy_all[idx]
                if prev_xy is not None:
                    cum_dist += float(np.linalg.norm(cur_xy - prev_xy))
                prev_xy = cur_xy

                rec = incl_df.loc[idx]
                rows.append(
                    {
                        "cam_id": int(rec["cam_id"]),
                        "corridor": display_corridor,
                        "is_corridor_included": True,
                        "corridor_order": int(order_pos),
                        "site_group": int(site_group_map[idx]),
                        "direction": str(rec["direction"]),
                        "pair_id": str(rec["pair_id"]),
                        "location_en": str(rec["location_en"]),
                        "location_th": str(rec["location_th"]),
                        "district": str(rec["district"]),
                        "lat": float(rec["lat"]),
                        "lon": float(rec["lon"]),
                        "dist_cbd_km": round(float(cbd_dists[idx]), 4),
                        "cum_dist_km": round(cum_dist, 4),
                    }
                )

        # 2. Keep excluded cameras in the table (grayed out in map visualizations)
        if len(excl_df) > 0:
            xy_ex = _to_local_km(
                excl_df["lat"].to_numpy(dtype=float), excl_df["lon"].to_numpy(dtype=float)
            )
            cbd_ex = np.linalg.norm(xy_ex, axis=1)
            for idx in range(len(excl_df)):
                rec = excl_df.loc[idx]
                rows.append(
                    {
                        "cam_id": int(rec["cam_id"]),
                        "corridor": display_corridor,
                        "is_corridor_included": False,
                        "corridor_order": 0,
                        "site_group": 0,
                        "direction": str(rec["direction"]),
                        "pair_id": str(rec["pair_id"]),
                        "location_en": str(rec["location_en"]),
                        "location_th": str(rec["location_th"]),
                        "district": str(rec["district"]),
                        "lat": float(rec["lat"]),
                        "lon": float(rec["lon"]),
                        "dist_cbd_km": round(float(cbd_ex[idx]), 4),
                        "cum_dist_km": np.nan,
                    }
                )

    order_df = pd.DataFrame(rows)
    order_df["cam_id"] = order_df["cam_id"].astype("int64")
    order_df["is_corridor_included"] = order_df["is_corridor_included"].astype(bool)
    order_df["corridor_order"] = order_df["corridor_order"].astype("int64")
    order_df["site_group"] = order_df["site_group"].astype("int64")
    for col in ("corridor", "direction", "pair_id", "location_en", "location_th", "district"):
        order_df[col] = order_df[col].astype("string")
    return order_df.sort_values(
        ["corridor", "is_corridor_included", "corridor_order", "cam_id"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)


def build_corridor_spacetime_heatmap(
    metrics_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    order_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build 10-minute corridor space-time congestion matrix (06:00-21:00) for included cameras."""
    active_order = order_df[order_df["is_corridor_included"]].copy()
    df = (
        metrics_df.merge(
            manifest_df[["cam_id", "timestamp", "date", "is_weekend"]],
            on=["cam_id", "timestamp"],
            how="left",
        )
        .merge(
            active_order[["cam_id", "corridor", "corridor_order", "location_en", "direction"]],
            on="cam_id",
            how="inner",
        )
    )

    df["timestamp_10m"] = pd.to_datetime(df["timestamp"]).dt.floor("10min").astype("datetime64[us]")
    df["time_bin"] = df["timestamp_10m"].dt.strftime("%H:%M")
    df = df[(df["time_bin"] >= "06:00") & (df["time_bin"] <= "21:00")].copy()

    group_cols = [
        "corridor",
        "corridor_order",
        "cam_id",
        "location_en",
        "direction",
        "date",
        "is_weekend",
        "timestamp_10m",
        "time_bin",
    ]
    heatmap_df = (
        df.groupby(group_cols, as_index=False, observed=True)
        .agg(
            congestion_index=("congestion_index", "mean"),
            pcu_score=("pcu_score", "mean"),
            low_visibility_flag=("low_visibility_flag", "any"),
        )
        .sort_values(["corridor", "date", "timestamp_10m", "corridor_order"])
        .reset_index(drop=True)
    )

    heatmap_df["cam_id"] = heatmap_df["cam_id"].astype("int64")
    heatmap_df["corridor_order"] = heatmap_df["corridor_order"].astype("int64")
    heatmap_df["timestamp_10m"] = pd.to_datetime(heatmap_df["timestamp_10m"]).astype("datetime64[us]")
    heatmap_df["low_visibility_flag"] = heatmap_df["low_visibility_flag"].astype(bool)
    for col in ("corridor", "location_en", "direction", "date", "time_bin"):
        heatmap_df[col] = heatmap_df[col].astype("string")
    return heatmap_df


def compute_macro_directional_flow(
    metrics_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare aggregate hourly Inbound vs. Outbound congestion on weekdays vs. weekends."""
    dir_meta = meta_df[meta_df["direction"].isin(["Inbound", "Outbound"])][
        ["cam_id", "direction"]
    ].copy()
    df = (
        metrics_df.merge(dir_meta, on="cam_id", how="inner")
        .merge(
            manifest_df[["cam_id", "timestamp", "hour", "is_weekend"]],
            on=["cam_id", "timestamp"],
            how="left",
        )
    )

    macro_df = (
        df.groupby(["is_weekend", "hour", "direction"], as_index=False, observed=True)
        .agg(
            mean_congestion=("congestion_index", "mean"),
            median_congestion=("congestion_index", "median"),
            mean_pcu=("pcu_score", "mean"),
            camera_count=("cam_id", "nunique"),
            frame_count=("congestion_index", "size"),
        )
        .sort_values(["is_weekend", "hour", "direction"])
        .reset_index(drop=True)
    )

    # Add macro tidal imbalance per (is_weekend, hour)
    piv = macro_df.pivot(index=["is_weekend", "hour"], columns="direction", values="mean_congestion")
    if {"Inbound", "Outbound"}.issubset(piv.columns):
        imb = (piv["Inbound"] - piv["Outbound"]) / (
            piv["Inbound"] + piv["Outbound"] + TIDAL_EPSILON
        )
        imb_df = imb.rename("macro_tidal_imbalance").reset_index()
        macro_df = macro_df.merge(imb_df, on=["is_weekend", "hour"], how="left")
    else:
        macro_df["macro_tidal_imbalance"] = np.nan

    macro_df["is_weekend"] = macro_df["is_weekend"].astype(bool)
    macro_df["hour"] = macro_df["hour"].astype("int64")
    macro_df["direction"] = macro_df["direction"].astype("string")
    macro_df["camera_count"] = macro_df["camera_count"].astype("int64")
    macro_df["frame_count"] = macro_df["frame_count"].astype("int64")
    return macro_df


def compute_footbridge_tidal_flow(
    metrics_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute Tidal Imbalance Index and reversible-lane windows for the 6 footbridge pairs."""
    fb_meta = meta_df[meta_df["pair_type"] == "footbridge_bidirectional"][
        ["cam_id", "pair_id", "direction", "corridor", "location_en"]
    ].copy()

    df = (
        metrics_df.merge(fb_meta, on="cam_id", how="inner")
        .merge(
            manifest_df[["cam_id", "timestamp", "date", "hour", "is_weekend"]],
            on=["cam_id", "timestamp"],
            how="left",
        )
    )
    df["timestamp_10m"] = pd.to_datetime(df["timestamp"]).dt.floor("10min").astype("datetime64[us]")

    in_df = (
        df[df["direction"] == "Inbound"]
        .groupby(["pair_id", "timestamp_10m"], as_index=False)
        .agg(
            cam_id_inbound=("cam_id", "first"),
            congestion_inbound=("congestion_index", "mean"),
            pcu_inbound=("pcu_score", "mean"),
            corridor=("corridor", "first"),
            location_en=("location_en", "first"),
            date=("date", "first"),
            hour=("hour", "first"),
            is_weekend=("is_weekend", "first"),
        )
    )
    out_df = (
        df[df["direction"] == "Outbound"]
        .groupby(["pair_id", "timestamp_10m"], as_index=False)
        .agg(
            cam_id_outbound=("cam_id", "first"),
            congestion_outbound=("congestion_index", "mean"),
            pcu_outbound=("pcu_score", "mean"),
        )
    )

    tidal = in_df.merge(out_df, on=["pair_id", "timestamp_10m"], how="inner")
    tidal = tidal.rename(columns={"timestamp_10m": "timestamp"})

    tidal["tidal_imbalance"] = (
        tidal["congestion_inbound"] - tidal["congestion_outbound"]
    ) / (tidal["congestion_inbound"] + tidal["congestion_outbound"] + TIDAL_EPSILON)
    tidal["pcu_imbalance"] = (
        tidal["pcu_inbound"] - tidal["pcu_outbound"]
    ) / (tidal["pcu_inbound"] + tidal["pcu_outbound"] + TIDAL_EPSILON)
    tidal["time_bin"] = tidal["timestamp"].dt.strftime("%H:%M")

    abs_imb = tidal["tidal_imbalance"].abs()
    max_cong = np.maximum(tidal["congestion_inbound"], tidal["congestion_outbound"])
    tidal["is_reversible_candidate"] = (abs_imb > TIDAL_IMBALANCE_THRESHOLD).astype(bool)
    tidal["is_congested_reversible_candidate"] = (
        (abs_imb > TIDAL_IMBALANCE_THRESHOLD) & (max_cong >= CONGESTION_ACTIONABLE_THRESHOLD)
    ).astype(bool)
    tidal["recommended_direction"] = np.where(
        tidal["is_congested_reversible_candidate"] & (tidal["tidal_imbalance"] > TIDAL_IMBALANCE_THRESHOLD),
        "Borrow Outbound -> Inbound",
        np.where(
            tidal["is_congested_reversible_candidate"] & (tidal["tidal_imbalance"] < -TIDAL_IMBALANCE_THRESHOLD),
            "Borrow Inbound -> Outbound",
            "Balanced",
        ),
    )

    cols = [
        "pair_id",
        "timestamp",
        "congestion_inbound",
        "congestion_outbound",
        "tidal_imbalance",
        "pcu_imbalance",
        "pcu_inbound",
        "pcu_outbound",
        "cam_id_inbound",
        "cam_id_outbound",
        "corridor",
        "location_en",
        "date",
        "hour",
        "time_bin",
        "is_weekend",
        "is_reversible_candidate",
        "is_congested_reversible_candidate",
        "recommended_direction",
    ]
    tidal = tidal[cols].sort_values(["pair_id", "timestamp"]).reset_index(drop=True)
    tidal["timestamp"] = pd.to_datetime(tidal["timestamp"]).astype("datetime64[us]")
    tidal["cam_id_inbound"] = tidal["cam_id_inbound"].astype("int64")
    tidal["cam_id_outbound"] = tidal["cam_id_outbound"].astype("int64")
    tidal["hour"] = tidal["hour"].astype("int64")
    tidal["is_weekend"] = tidal["is_weekend"].astype(bool)
    for col in ("pair_id", "corridor", "location_en", "date", "time_bin", "recommended_direction"):
        tidal[col] = tidal[col].astype("string")
    return tidal


def run(sample: bool = False) -> Path:
    """Compute corridor order, space-time heatmaps, macro directional flow & footbridge tidal flow."""
    meta_df = pd.read_parquet(META_PATH)
    manifest_df = pd.read_parquet(MANIFEST_PATH)

    metrics_path = SAMPLE_METRICS_PATH if sample else FULL_METRICS_PATH
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run Module 2.1 (compute_congestion_index.py) first."
        )
    metrics_df = pd.read_parquet(metrics_path)

    # 1. Corridor Auto-Ordering & Space-Time Heatmaps
    order_df = compute_corridor_order(meta_df)
    ORDER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    order_df.to_parquet(ORDER_OUT_PATH, index=False)

    heatmap_df = build_corridor_spacetime_heatmap(metrics_df, manifest_df, order_df)
    heatmap_out_path = SAMPLE_HEATMAP_OUT_PATH if sample else FULL_HEATMAP_OUT_PATH
    heatmap_df.to_parquet(heatmap_out_path, index=False)

    # 2. Macro Directional Flow (Inbound vs. Outbound)
    macro_df = compute_macro_directional_flow(metrics_df, manifest_df, meta_df)
    macro_out_path = SAMPLE_MACRO_OUT_PATH if sample else FULL_MACRO_OUT_PATH
    macro_df.to_parquet(macro_out_path, index=False)

    # 3. Micro 6-Footbridge Tidal Flow
    tidal_df = compute_footbridge_tidal_flow(metrics_df, manifest_df, meta_df)
    tidal_out_path = SAMPLE_TIDAL_OUT_PATH if sample else FULL_TIDAL_OUT_PATH
    tidal_df.to_parquet(tidal_out_path, index=False)

    active_df = order_df[order_df["is_corridor_included"]]
    excluded_df = order_df[~order_df["is_corridor_included"]]
    print(
        f"[Module 2.2] Saved corridor order ({len(active_df)} active + {len(excluded_df)} excluded = {len(order_df)} cams) "
        f"-> {ORDER_OUT_PATH.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"[Module 2.2] Saved space-time heatmap ({len(heatmap_df):,} rows, "
        f"{heatmap_df['corridor'].nunique()} corridors) -> {heatmap_out_path.relative_to(PROJECT_ROOT)}"
    )

    active_meta = meta_df[meta_df["cam_id"].isin(metrics_df["cam_id"].unique())]
    n_in = int(active_meta[active_meta["direction"] == "Inbound"]["cam_id"].nunique())
    n_out = int(active_meta[active_meta["direction"] == "Outbound"]["cam_id"].nunique())
    print(
        f"[Module 2.2] Saved macro directional flow ({len(macro_df)} hourly buckets; {n_in} Inbound vs {n_out} Outbound) "
        f"-> {macro_out_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"[Module 2.2] Saved footbridge tidal flow ({len(tidal_df):,} rows across {tidal_df['pair_id'].nunique()} pairs) "
        f"-> {tidal_out_path.relative_to(PROJECT_ROOT)}"
    )
    for pid, grp in tidal_df.groupby("pair_id", sort=True):
        cand_pct = grp["is_reversible_candidate"].mean() * 100.0
        cong_pct = grp["is_congested_reversible_candidate"].mean() * 100.0
        print(
            f"             - {pid}: {len(grp):,} paired frames | "
            f"mean_imb={grp['tidal_imbalance'].mean():+.3f} | "
            f"|imb|>0.40: {cand_pct:4.1f}% (congested>=40: {cong_pct:4.1f}%)"
        )
    return tidal_out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2.2: Corridor & Tidal Flow Analysis.")
    parser.add_argument("--sample", action="store_true", help="Run on 5-camera pilot dataset.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
