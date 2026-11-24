"""
Module 2.4: Unsupervised Camera Behavioral Clustering (K-Means + PCA).

Builds the 100 x 6 camera behavioral feature matrix, standardizes with StandardScaler,
fits K-Means (n_clusters=4, random_state=42), evaluates Silhouette Score, projects onto
2D PCA (pca_1, pca_2), cross-tabulates against 500m OSM POIs, and exports:
  -> `data/camera_clusters_pca.parquet` (or `_sample.parquet` in `--sample` mode)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Tunable Constants
# =============================================================================
N_CLUSTERS: int = 4
RANDOM_STATE: int = 42

FEATURE_COLUMNS: tuple[str, ...] = (
    "morning_rush_score",
    "midday_score",
    "evening_rush_score",
    "weekend_weekday_ratio",
    "motorcycle_share",
    "heavy_vehicle_share",
)

# Interpretable urban archetype labels & short descriptions (aligned to cluster centroids)
CLUSTER_ARCHETYPE_LABELS: dict[int, str] = {
    0: "Central Motorcycle Intersections",
    1: "All-Day Heavy Traffic",
    2: "Weekday Evening Outbound",
    3: "Outer Freight & Weekend Roads",
}
CLUSTER_DESCRIPTIONS: dict[int, str] = {
    0: "Central Bangkok motorcycle-heavy roads, high POI density, almost all multi-directional intersections.",
    1: "Heavy traffic all day, mostly at major intersections and inbound approaches.",
    2: "Outbound commuter roads with sharp evening rush spikes, mostly busy on weekdays.",
    3: "Outer Bangkok roads with moderate traffic, highest truck/heavy-vehicle share and active on weekends.",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
EXT_PATH = PROJECT_ROOT / "data" / "external_weather_poi.parquet"
FULL_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
SAMPLE_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts_sample.parquet"
FULL_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"
FULL_OUT_PATH = PROJECT_ROOT / "data" / "camera_clusters_pca.parquet"
SAMPLE_OUT_PATH = PROJECT_ROOT / "data" / "camera_clusters_pca_sample.parquet"


def build_camera_feature_matrix(
    metrics_df: pd.DataFrame,
    veh_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the 6 camera-level behavioral features defined in GOAL.md Module 2.4."""
    df = (
        metrics_df[["cam_id", "timestamp", "congestion_index"]]
        .merge(
            veh_df[
                [
                    "cam_id",
                    "timestamp",
                    "car_count",
                    "motorcycle_count",
                    "bus_count",
                    "truck_count",
                    "total_vehicle_count",
                ]
            ],
            on=["cam_id", "timestamp"],
            how="left",
        )
        .merge(
            manifest_df[["cam_id", "timestamp", "hour", "minute", "is_weekend"]],
            on=["cam_id", "timestamp"],
            how="left",
        )
    )

    wkday = df[~df["is_weekend"]]
    wknd = df[df["is_weekend"]]

    # Time-of-day masks (GOAL.md Module 2.4)
    morning_mask = (wkday["hour"] == 7) | (wkday["hour"] == 8) | ((wkday["hour"] == 9) & (wkday["minute"] <= 30))
    midday_mask = (wkday["hour"] >= 11) & ((wkday["hour"] < 15) | ((wkday["hour"] == 15) & (wkday["minute"] == 0)))
    evening_mask = (
        ((wkday["hour"] == 16) & (wkday["minute"] >= 30))
        | (wkday["hour"] == 17)
        | (wkday["hour"] == 18)
        | ((wkday["hour"] == 19) & (wkday["minute"] <= 30))
    )

    morning_rush = wkday[morning_mask].groupby("cam_id")["congestion_index"].mean().rename("morning_rush_score")
    midday = wkday[midday_mask].groupby("cam_id")["congestion_index"].mean().rename("midday_score")
    evening_rush = wkday[evening_mask].groupby("cam_id")["congestion_index"].mean().rename("evening_rush_score")

    wkday_mean = wkday.groupby("cam_id")["congestion_index"].mean()
    wknd_mean = wknd.groupby("cam_id")["congestion_index"].mean()
    wknd_wkday_ratio = (wknd_mean / wkday_mean.replace(0.0, np.nan)).rename("weekend_weekday_ratio")

    # Vehicle mix shares (only frames with total_vehicle_count > 0)
    valid_veh = df["total_vehicle_count"] > 0
    df["moto_frac"] = np.where(valid_veh, df["motorcycle_count"] / df["total_vehicle_count"], np.nan)
    df["heavy_frac"] = np.where(
        valid_veh, (df["bus_count"] + df["truck_count"]) / df["total_vehicle_count"], np.nan
    )

    moto_share = df.groupby("cam_id")["moto_frac"].mean().rename("motorcycle_share")
    heavy_share = df.groupby("cam_id")["heavy_frac"].mean().rename("heavy_vehicle_share")

    feat_df = pd.concat(
        [morning_rush, midday, evening_rush, wknd_wkday_ratio, moto_share, heavy_share],
        axis=1,
    ).reset_index()

    # Fill any rare missing values with column median
    for col in FEATURE_COLUMNS:
        if feat_df[col].isna().any():
            feat_df[col] = feat_df[col].fillna(feat_df[col].median())

    feat_df["cam_id"] = feat_df["cam_id"].astype("int64")
    return feat_df.sort_values("cam_id").reset_index(drop=True)


def fit_clusters_and_pca(
    feat_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    ext_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float, tuple[float, float]]:
    """Standardize features, fit K-Means + 2D PCA, and join camera metadata & 500m POIs."""
    X = feat_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = min(N_CLUSTERS, len(feat_df))
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
    labels = kmeans.fit_predict(X_scaled)

    sil_overall = float(silhouette_score(X_scaled, labels)) if 1 < k < len(feat_df) else float("nan")
    sil_each = (
        silhouette_samples(X_scaled, labels)
        if 1 < k < len(feat_df)
        else np.full(len(feat_df), np.nan)
    )

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    evr = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))

    poi_cols = [
        "cam_id",
        "nearby_transit_count",
        "nearby_school_count",
        "nearby_mall_count",
        "nearby_hospital_count",
        "poi_total_count",
    ]
    poi_df = ext_df[poi_cols].drop_duplicates(subset=["cam_id"]).copy()

    out = feat_df.copy()
    out["cluster_id"] = labels.astype("int64")
    out["archetype_label"] = out["cluster_id"].map(
        lambda c: CLUSTER_ARCHETYPE_LABELS.get(int(c), f"Cluster {c}")
    )
    out["cluster_description"] = out["cluster_id"].map(
        lambda c: CLUSTER_DESCRIPTIONS.get(int(c), "")
    )
    out["pca_1"] = coords[:, 0].astype(float)
    out["pca_2"] = coords[:, 1].astype(float)
    out["silhouette_score"] = sil_each.astype(float)

    out = (
        out.merge(
            meta_df[["cam_id", "location_en", "district", "corridor", "direction", "lat", "lon"]],
            on="cam_id",
            how="left",
        )
        .merge(poi_df, on="cam_id", how="left")
    )

    ordered_cols = [
        "cam_id",
        "cluster_id",
        "archetype_label",
        "cluster_description",
        "pca_1",
        "pca_2",
        "silhouette_score",
        *FEATURE_COLUMNS,
        "nearby_transit_count",
        "nearby_school_count",
        "nearby_mall_count",
        "nearby_hospital_count",
        "poi_total_count",
        "location_en",
        "district",
        "corridor",
        "direction",
        "lat",
        "lon",
    ]
    out = out[ordered_cols].sort_values("cam_id").reset_index(drop=True)
    out["cam_id"] = out["cam_id"].astype("int64")
    out["cluster_id"] = out["cluster_id"].astype("int64")
    for col in ("archetype_label", "cluster_description", "location_en", "district", "corridor", "direction"):
        out[col] = out[col].astype("string")
    return out, sil_overall, evr


def run(sample: bool = False) -> Path:
    """Run Module 2.4 clustering and save `data/camera_clusters_pca.parquet`."""
    meta_df = pd.read_parquet(META_PATH)
    manifest_df = pd.read_parquet(MANIFEST_PATH)
    ext_df = pd.read_parquet(EXT_PATH)

    veh_path = SAMPLE_VEH_PATH if sample else FULL_VEH_PATH
    metrics_path = SAMPLE_METRICS_PATH if sample else FULL_METRICS_PATH
    out_path = SAMPLE_OUT_PATH if sample else FULL_OUT_PATH

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run Module 2.1 (compute_congestion_index.py) first."
        )

    veh_df = pd.read_parquet(veh_path)
    metrics_df = pd.read_parquet(metrics_path)

    feat_df = build_camera_feature_matrix(metrics_df, veh_df, manifest_df)
    out_df, sil_overall, evr = fit_clusters_and_pca(feat_df, meta_df, ext_df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    print(
        f"[Module 2.4] Saved {len(out_df)} camera clusters (k={out_df['cluster_id'].nunique()}) "
        f"-> {out_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"             Silhouette Score = {sil_overall:.4f} | "
        f"PCA 2D Variance Explained = {(evr[0] + evr[1]) * 100:.1f}% "
        f"(PC1={evr[0] * 100:.1f}%, PC2={evr[1] * 100:.1f}%)"
    )

    summary_cols = [
        *FEATURE_COLUMNS,
        "nearby_school_count",
        "nearby_mall_count",
        "nearby_transit_count",
        "silhouette_score",
    ]
    prof = out_df.groupby("cluster_id")[summary_cols].mean()
    prof.insert(0, "n_cams", out_df.groupby("cluster_id")["cam_id"].count())
    print("\nCluster Profile Means (for archetype naming):")
    print(prof.round(3).to_string())
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2.4: Camera Behavioral Clustering.")
    parser.add_argument("--sample", action="store_true", help="Run on 5-camera pilot dataset.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
