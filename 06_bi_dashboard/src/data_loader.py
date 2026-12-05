"""Cached data loaders, image path resolvers, and live LightGBM What-If engine for BKK-Pulse Task 06."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CLEAN_DIR = PROJECT_ROOT / "Dataset_Clean_V1"
MODELS_DIR = PROJECT_ROOT / "models"
ML_WORKSPACE_DIR = PROJECT_ROOT / "05_ds_ml_forecasting" / "workspace"
ANN_V21_DIR = PROJECT_ROOT / "runs" / "annotated_frames_v2_1"
ANN_V20_DIR = PROJECT_ROOT / "runs" / "annotated_frames"
BG_DIR = DATA_DIR / "median_backgrounds"


def _read_parquet_safe(path: Path) -> pd.DataFrame | None:
    if path.is_file():
        return pd.read_parquet(path)
    return None


@st.cache_data(show_spinner=False)
def load_camera_meta() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN_DIR / "cctv_info_cleaned.parquet")
    df["cam_id"] = df["cam_id"].astype(int)
    return df.sort_values("cam_id").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_quality_manifest() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN_DIR / "image_quality_manifest.parquet")
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_cleaning_summary() -> dict[str, Any]:
    p = CLEAN_DIR / "cleaning_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


@st.cache_data(show_spinner=False)
def load_vehicle_counts() -> tuple[pd.DataFrame, bool]:
    """Load canonical vehicle counts with automatic fallback to 5-camera pilot sample."""
    full_p = DATA_DIR / "vehicle_counts.parquet"
    samp_p = DATA_DIR / "vehicle_counts_sample.parquet"
    if full_p.is_file():
        df = pd.read_parquet(full_p)
        is_sample = False
    elif samp_p.is_file():
        df = pd.read_parquet(samp_p)
        is_sample = True
    else:
        return pd.DataFrame(), True
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df, is_sample


@st.cache_data(show_spinner=False)
def load_analytics_metrics() -> pd.DataFrame:
    full_p = DATA_DIR / "analytics_traffic_metrics.parquet"
    samp_p = DATA_DIR / "analytics_traffic_metrics_sample.parquet"
    df = _read_parquet_safe(full_p)
    if df is None:
        df = _read_parquet_safe(samp_p)
    if df is None:
        return pd.DataFrame()
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_external_context() -> pd.DataFrame:
    df = _read_parquet_safe(DATA_DIR / "external_weather_poi.parquet")
    if df is None:
        return pd.DataFrame()
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_task04_tables() -> dict[str, pd.DataFrame]:
    names = (
        "rain_resilience_ranking",
        "corridor_camera_order",
        "corridor_spacetime_heatmap",
        "macro_directional_flow",
        "footbridge_tidal_flow",
        "camera_clusters_pca",
    )
    out: dict[str, pd.DataFrame] = {}
    for name in names:
        df = _read_parquet_safe(DATA_DIR / f"{name}.parquet")
        if df is None:
            df = _read_parquet_safe(DATA_DIR / f"{name}_sample.parquet")
        out[name] = df if df is not None else pd.DataFrame()
    return out


@st.cache_data(show_spinner=False)
def load_corridor_geometry() -> dict[str, list[dict[str, Any]]]:
    """Road-following line per main road: {corridor: [{from, to, method, coords: [[lat, lon], ...]}, ...]}.

    Built once by build_corridor_geometry.py (OSRM routes between neighbouring on-road cameras).
    Empty dict if the file is missing — the map then joins cameras with straight segments.
    """
    p = DATA_DIR / "corridor_road_geometry.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("corridors", {})


@st.cache_data(show_spinner=False)
def load_task05_artifacts() -> dict[str, Any]:
    preds = _read_parquet_safe(DATA_DIR / "ml_forecast_predictions.parquet")
    if preds is not None:
        preds["cam_id"] = preds["cam_id"].astype(int)
        preds["timestamp"] = pd.to_datetime(preds["timestamp"])
        preds["target_timestamp"] = pd.to_datetime(preds["target_timestamp"])
    else:
        preds = pd.DataFrame()

    shap_df = _read_parquet_safe(DATA_DIR / "ml_shap_importance.parquet")
    metrics_p = DATA_DIR / "ml_model_metrics.json"
    metrics = json.loads(metrics_p.read_text(encoding="utf-8")) if metrics_p.is_file() else {}
    test_feats = _read_parquet_safe(ML_WORKSPACE_DIR / "ml_test_features.parquet")
    if test_feats is not None and "cam_id" in test_feats.columns:
        test_feats["cam_id"] = test_feats["cam_id"].astype(int)
        test_feats["timestamp"] = pd.to_datetime(test_feats["timestamp"])

    return {
        "predictions": preds,
        "shap": shap_df if shap_df is not None else pd.DataFrame(),
        "metrics": metrics,
        "test_features": test_feats if test_feats is not None else pd.DataFrame(),
    }


@st.cache_resource(show_spinner=False)
def load_lgbm_forecaster() -> tuple[lgb.Booster | None, dict[str, Any]]:
    model_p = MODELS_DIR / "lgbm_congestion_forecaster.txt"
    schema_p = MODELS_DIR / "lgbm_feature_schema.json"
    if not (model_p.is_file() and schema_p.is_file()):
        return None, {}
    booster = lgb.Booster(model_file=str(model_p))
    schema = json.loads(schema_p.read_text(encoding="utf-8"))
    return booster, schema


@st.cache_resource(show_spinner=False)
def load_future_planner_model() -> tuple[lgb.Booster | None, lgb.Booster | None, dict[str, Any]]:
    """Load the exogenous-only Future Trip Planner (mean + P80 Peak Risk) models & schema."""
    model_p = MODELS_DIR / "lgbm_future_planner.txt"
    p80_p = MODELS_DIR / "lgbm_future_planner_p80.txt"
    schema_p = MODELS_DIR / "lgbm_future_planner_schema.json"
    if not (model_p.is_file() and schema_p.is_file()):
        return None, None, {}
    booster = lgb.Booster(model_file=str(model_p))
    booster_p80 = lgb.Booster(model_file=str(p80_p)) if p80_p.is_file() else None
    schema = json.loads(schema_p.read_text(encoding="utf-8"))
    return booster, booster_p80, schema


@st.cache_data(show_spinner=False)
def load_future_planner_oof() -> pd.DataFrame:
    """Load strict out-of-day LODO CV predictions for the 7-day archive (zero leakage)."""
    df = _read_parquet_safe(DATA_DIR / "ml_future_planner_oof.parquet")
    if df is None or df.empty:
        return pd.DataFrame()
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_traffy_complaints() -> tuple[pd.DataFrame, str]:
    """Individual geo-tagged Traffy Fondue complaints for the report list and the map layer.

    Prefers the full Task 02 export (`data/traffy_complaints_near_cctv.parquet`, git-ignored), then the
    committed dashboard-week extract (`data/traffy_complaints_dashboard_week.parquet`, 25–31 Aug), then the
    Playwright sample. Returns `(frame, source)` where source is `"full"`, `"week"`, `"sample"` or `""`.
    `problem_type` is `flood` / `traffic` / `other` (Task 02's `category_map.json`).
    """
    cols = [
        "ticket_id", "timestamp", "type_raw", "problem_type", "status", "description", "lat", "lon",
        "address", "photo_url", "after_photo", "note",  # only in the dashboard-week extract (share API)
    ]
    full = _read_parquet_safe(DATA_DIR / "traffy_complaints_near_cctv.parquet")
    week = _read_parquet_safe(DATA_DIR / "traffy_complaints_dashboard_week.parquet")
    if full is not None and not full.empty:
        out, source = full.copy(), "full"
    elif week is not None and not week.empty:
        out, source = week.copy(), "week"
    else:
        sample_p = PROJECT_ROOT / "02_scraping_traffy_playwright" / "artifacts" / "playwright_filtered_complaints.json"
        if not sample_p.is_file():
            return pd.DataFrame(columns=cols), ""
        out, source = pd.DataFrame(json.loads(sample_p.read_text(encoding="utf-8"))), "sample"
    for c in cols:
        if c not in out.columns:
            out[c] = None
    out = out[cols].dropna(subset=["lat", "lon"]).drop_duplicates("ticket_id")
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["lat"] = out["lat"].astype(float)
    out["lon"] = out["lon"].astype(float)
    # The geojson feed cuts descriptions at 255 characters; the week extract restores the full text from the share API
    # where it can. Text still exactly 255 long was cut at the source, so say so instead of ending mid-word.
    desc = out["description"].fillna("").astype(str)
    out["description"] = desc.where(desc.str.len() != 255, desc + " …")
    missing = out["problem_type"].isna()
    if missing.any():
        out.loc[missing, "problem_type"] = out.loc[missing, "type_raw"].map(_traffy_bucket)
    return out.reset_index(drop=True), source


_TRAFFY_CATEGORY_MAP = PROJECT_ROOT / "02_scraping_traffy_playwright" / "src" / "category_map.json"
_TRAFFY_TAGS: dict[str, str] = (
    json.loads(_TRAFFY_CATEGORY_MAP.read_text(encoding="utf-8")).get("tags", {}) if _TRAFFY_CATEGORY_MAP.is_file() else {}
)


def _traffy_bucket(raw_type: Any) -> str:
    """Same rule as Task 02's `classify`: flood beats traffic beats other."""
    buckets = {_TRAFFY_TAGS.get(t.strip(), "other") for t in str(raw_type or "").split(",") if t.strip()}
    return "flood" if "flood" in buckets else ("traffic" if "traffic" in buckets else "other")


def resolve_frame_image_path(
    cam_id: int,
    clean_filename: str | None,
    clean_rel_path: str | None = None,
    mode: str = "annotated_best",
) -> tuple[Path | None, str]:
    """Locate CCTV frame path (`annotated_best`, `annotated_v21`, `annotated_v20`, or `raw`)."""
    cid_str = str(int(cam_id))
    if clean_filename:
        p_v21 = ANN_V21_DIR / cid_str / clean_filename
        p_v20 = ANN_V20_DIR / cid_str / clean_filename
        if mode == "annotated_v21" and p_v21.is_file():
            return p_v21, "V2.1 Annotated"
        if mode == "annotated_v20" and p_v20.is_file():
            return p_v20, "V2.0 Annotated"
        if mode == "annotated_best":
            if p_v21.is_file():
                return p_v21, "V2.1 Annotated"
            if p_v20.is_file():
                return p_v20, "V2.0 Annotated"
    if clean_rel_path:
        p_raw = CLEAN_DIR / clean_rel_path
        if p_raw.is_file():
            return p_raw, "Clean Raw Frame"
    if clean_filename:
        p_raw2 = CLEAN_DIR / cid_str / clean_filename
        if p_raw2.is_file():
            return p_raw2, "Clean Raw Frame"
    return None, "Unavailable"


def resolve_median_bg_path(cam_id: int, is_night: bool = False) -> Path | None:
    suffix = "_bg_night.jpg" if is_night else "_bg.jpg"
    p = BG_DIR / f"{int(cam_id)}{suffix}"
    if p.is_file():
        return p
    fallback = BG_DIR / f"{int(cam_id)}_bg.jpg"
    return fallback if fallback.is_file() else None


def classify_ci_tier(ci: float) -> tuple[str, str]:
    if ci >= 75.0:
        return "Gridlock Warning (>=75)", "#ef4444"
    if ci >= 40.0:
        return "Moderate (40-74)", "#f59e0b"
    return "Free Flow (<40)", "#10b981"


def _build_what_if_row(
    schema: dict[str, Any],
    test_feats: pd.DataFrame,
    cam_id: int,
    hour: int,
) -> pd.Series:
    """Build realistic baseline feature row for `(cam_id, hour)` from held-out features or schema defaults."""
    feat_cols: list[str] = list(schema["feature_columns"])
    cat_cols = set(schema.get("categorical_features", []))
    medians = schema.get("numeric_medians", {})
    static_map = {int(r["cam_id"]): r for r in schema.get("per_camera_static_context", [])}

    row = pd.Series(index=feat_cols, dtype="object")
    for c in feat_cols:
        if c not in cat_cols:
            row[c] = float(medians.get(c, 0.0))

    cam_static = static_map.get(int(cam_id), {})
    for c in feat_cols:
        if c in cam_static:
            row[c] = cam_static[c]

    if not test_feats.empty and "cam_id" in test_feats.columns:
        sub = test_feats[test_feats["cam_id"] == int(cam_id)]
        if not sub.empty and "hour" in sub.columns:
            hr_sub = sub[(sub["hour"] - int(hour)).abs() <= 1]
            use_sub = hr_sub if not hr_sub.empty else sub
            for c in feat_cols:
                if c not in use_sub.columns:
                    continue
                if c in cat_cols:
                    mode_s = use_sub[c].dropna()
                    if not mode_s.empty:
                        row[c] = str(mode_s.iloc[0])
                else:
                    med_val = use_sub[c].median()
                    if pd.notna(med_val):
                        row[c] = float(med_val)

    row["cam_id_cat"] = str(int(cam_id))
    if "district" in feat_cols and (pd.isna(row.get("district")) or not row.get("district")):
        row["district"] = str(cam_static.get("district", "None"))
    return row


def _row_to_model_df(row: pd.Series, schema: dict[str, Any]) -> pd.DataFrame:
    feat_cols: list[str] = list(schema["feature_columns"])
    cat_cols = set(schema.get("categorical_features", []))
    categories_map = schema.get("categories", {})
    df = pd.DataFrame([row[feat_cols].to_dict()])
    for c in feat_cols:
        if c in cat_cols:
            cats = categories_map.get(c, [])
            val = str(df[c].iloc[0])
            if cats:
                val = val if val in cats else ("None" if "None" in cats else cats[0])
                df[c] = pd.Categorical([val], categories=cats)
            else:
                df[c] = df[c].astype("category")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype("float32")
    return df


def _apply_time_and_scenario(
    base_row: pd.Series,
    schema: dict[str, Any],
    hour: int,
    congestion_t0: float,
    rain_mm: float,
    rain_severity: float = 0.0,
    visual_rain: bool = False,
    wet_road: bool = False,
    contrast_std: float = 48.0,
    brightness_mean: float = 115.0,
    is_weekend: bool = False,
) -> pd.Series:
    r = base_row.copy()
    feat_cols = set(schema["feature_columns"])
    static_map = {int(st["cam_id"]): st for st in schema.get("per_camera_static_context", [])}
    cam_id_val = int(float(r.get("cam_id_cat", 0) or 0))
    flood_6m = float(static_map.get(cam_id_val, {}).get("traffy_flood_6m", 0.0) or 0.0)

    # Time & day-type updates (cyclical t0 & t+30m)
    mod = float(int(hour) * 60 + 30)
    t_mod = mod + 30.0
    ang = 2.0 * math.pi * (mod / 1440.0)
    t_ang = 2.0 * math.pi * (t_mod / 1440.0)
    time_updates = {
        "hour": float(hour),
        "is_weekend": 1.0 if is_weekend else 0.0,
        "day_of_week": 6.0 if is_weekend else 2.0,
        "minute_of_day": mod,
        "sin_time": math.sin(ang),
        "cos_time": math.cos(ang),
        "sin_time_2": math.sin(2.0 * ang),
        "cos_time_2": math.cos(2.0 * ang),
        "target_minute_of_day": t_mod,
        "target_hour": float(int(t_mod) // 60),
        "target_sin_time": math.sin(t_ang),
        "target_cos_time": math.cos(t_ang),
        "target_sin_time_2": math.sin(2.0 * t_ang),
        "target_cos_time_2": math.cos(2.0 * t_ang),
    }
    for k, v in time_updates.items():
        if k in feat_cols:
            r[k] = v

    # Coherent congestion shock propagation across causal state features
    base_ci = float(r.get("congestion_t0", 35.0) or 35.0)
    delta_ci = float(congestion_t0) - base_ci
    scale = float(np.clip(float(congestion_t0) / max(base_ci, 5.0), 0.15, 3.0))

    for col, weight in (
        ("congestion_t0", 1.0),
        ("congestion_state_t0", 0.90),
        ("congestion_ewm_30m", 0.85),
        ("congestion_ewm_60m", 0.65),
        ("congestion_roll_mean_60m", 0.65),
        ("congestion_roll_mean_90m", 0.50),
        ("congestion_roll_min_60m", 0.55),
        ("congestion_roll_max_60m", 0.70),
        ("projected_state_t30", 0.60),
        ("projected_state_t30_ewm", 0.60),
    ):
        if col in feat_cols:
            r[col] = float(np.clip(float(r[col]) + weight * delta_ci, 0.0, 100.0))

    if "cam_day_so_far_anomaly" in feat_cols:
        r["cam_day_so_far_anomaly"] = float(r["cam_day_so_far_anomaly"]) + 0.5 * delta_ci
    for dens_col in ("composite_density_t0", "foreground_ratio_t0"):
        if dens_col in feat_cols:
            r[dens_col] = float(np.clip(float(r[dens_col]) * scale, 0.0, 1.0))
    if "pcu_t0" in feat_cols:
        r["pcu_t0"] = float(np.clip(float(r["pcu_t0"]) * scale, 0.0, 120.0))

    # Option A Real-time API weather & optical condition updates
    r_val = max(0.0, float(rain_mm))
    if "rain_mm" in feat_cols:
        r["rain_mm"] = r_val
    if "rain_mm_lag1h" in feat_cols:
        r["rain_mm_lag1h"] = r_val * 0.7
    if "rain_mm_lag2h" in feat_cols:
        r["rain_mm_lag2h"] = r_val * 0.4
    if "rain_mm_roll3h_sum" in feat_cols:
        r["rain_mm_roll3h_sum"] = r_val * 2.0
    if "rain_mm_roll6h_sum" in feat_cols:
        r["rain_mm_roll6h_sum"] = r_val * 2.5
    if "api_rain_x_flood_prior" in feat_cols:
        r["api_rain_x_flood_prior"] = math.log1p(r_val) * math.log1p(flood_6m)
    if "contrast_std" in feat_cols:
        r["contrast_std"] = float(contrast_std)
    if "brightness_mean" in feat_cols:
        r["brightness_mean"] = float(brightness_mean)
    return r


def run_what_if_forecast(
    booster: lgb.Booster,
    schema: dict[str, Any],
    test_feats: pd.DataFrame,
    cam_id: int,
    hour: int,
    congestion_t0: float,
    rain_mm: float,
    rain_severity: float = 0.0,
    visual_rain: bool = False,
    wet_road: bool = False,
    contrast_std: float = 48.0,
    brightness_mean: float = 115.0,
    is_weekend: bool = False,
) -> dict[str, float]:
    """Predict t+30m Congestion Index for Dry Baseline vs Simulated What-If inputs."""
    base_row = _build_what_if_row(schema, test_feats, cam_id=cam_id, hour=hour)
    base_ci = float(base_row.get("congestion_t0", 35.0) or 35.0)

    dry_base_row = _apply_time_and_scenario(
        base_row=base_row,
        schema=schema,
        hour=hour,
        congestion_t0=base_ci,
        rain_mm=0.0,
        contrast_std=48.0,
        brightness_mean=115.0 if 6 <= hour <= 17 else 55.0,
        is_weekend=is_weekend,
    )
    dry_input_row = _apply_time_and_scenario(
        base_row=base_row,
        schema=schema,
        hour=hour,
        congestion_t0=congestion_t0,
        rain_mm=0.0,
        contrast_std=48.0,
        brightness_mean=115.0 if 6 <= hour <= 17 else 55.0,
        is_weekend=is_weekend,
    )
    sim_row = _apply_time_and_scenario(
        base_row=base_row,
        schema=schema,
        hour=hour,
        congestion_t0=congestion_t0,
        rain_mm=rain_mm,
        contrast_std=contrast_std,
        brightness_mean=brightness_mean,
        is_weekend=is_weekend,
    )

    pred_dry_typical = float(np.clip(booster.predict(_row_to_model_df(dry_base_row, schema))[0], 0.0, 100.0))
    pred_dry_at_ci = float(np.clip(booster.predict(_row_to_model_df(dry_input_row, schema))[0], 0.0, 100.0))
    pred_sim = float(np.clip(booster.predict(_row_to_model_df(sim_row, schema))[0], 0.0, 100.0))

    return {
        "typical_ci_at_hour": round(base_ci, 2),
        "pred_dry_typical": round(pred_dry_typical, 2),
        "pred_dry_at_ci": round(pred_dry_at_ci, 2),
        "pred_simulated": round(pred_sim, 2),
        "weather_delta": round(pred_sim - pred_dry_at_ci, 2),
        "total_delta": round(pred_sim - pred_dry_typical, 2),
    }


# Measured rain effect → what-if. The forecaster leans almost entirely on the current traffic state
# (rain columns ≈ 0.3% of its gain; training rain tops out ~14 mm/h), so changing only the rain columns
# moves the forecast < 1 point. In reality rain shows up in the *current* state first, so the what-if raises
# each camera's current Traffic Score by its measured rain effect and lets the model carry it 30 min ahead.
RAIN_EFFECT_REF_MM = 1.0        # typical API rain while cameras see rain (mean 1.04 mm/h) → the measured effect
RAIN_EFFECT_PRIOR_FRAMES = 30.0  # shrink cameras with few rainy frames toward the city-wide effect
RAIN_SHOCK_BOUNDS = (-10.0, 40.0)


def rain_effect_by_cam(rank_df: pd.DataFrame) -> dict[int, float]:
    """Per-camera Traffic Score change while it rains (time-of-day matched vs dry), shrunk toward the city mean."""
    if rank_df is None or rank_df.empty or "cam_id" not in rank_df.columns:
        return {}
    col = "delta_congestion_active_rain" if "delta_congestion_active_rain" in rank_df.columns else "delta_congestion_rain"
    if col not in rank_df.columns:
        return {}
    eff = pd.to_numeric(rank_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    n = (pd.to_numeric(rank_df["rain_frame_count"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
         if "rain_frame_count" in rank_df.columns else np.full(len(eff), RAIN_EFFECT_PRIOR_FRAMES))
    city = float(np.average(eff, weights=n)) if n.sum() > 0 else float(eff.mean())
    shrunk = (n * eff + RAIN_EFFECT_PRIOR_FRAMES * city) / (n + RAIN_EFFECT_PRIOR_FRAMES)
    out = {int(c): round(float(v), 3) for c, v in zip(rank_df["cam_id"], shrunk)}
    out[-1] = round(city, 3)  # fallback for cameras without a measurement
    return out


def rain_state_shock(effect: float, rain_mm: float) -> float:
    """Extra current Traffic Score at `rain_mm` mm/h: the measured effect at ~1 mm/h, grown with log intensity.

    Dips (rain thinning traffic) were only seen in light rain, so they are not extrapolated past it.
    """
    if rain_mm <= 0:
        return 0.0
    g = math.log1p(rain_mm) / math.log1p(RAIN_EFFECT_REF_MM)
    if effect < 0:
        g = min(g, 1.0)
    return float(np.clip(effect * g, *RAIN_SHOCK_BOUNDS))


def run_area_what_if(
    booster: lgb.Booster,
    schema: dict[str, Any],
    test_feats: pd.DataFrame,
    cam_ids: list[int],
    hour: int,
    rain_mm: float,
    contrast_std: float = 48.0,
    brightness_mean: float = 115.0,
    is_weekend: bool = False,
    rain_effects: dict[int, float] | None = None,
) -> pd.DataFrame:
    """t+30m forecast, dry vs rain, for many cameras in one model call.

    Each camera starts from its own usual traffic at that hour (same as `run_what_if_forecast` with
    `congestion_t0 = typical_ci_at_hour`). With `rain_effects` (see `rain_effect_by_cam`), the rain run also
    starts from that traffic plus the camera's measured rain effect. Returns cam_id, typical_ci, dry, rain, delta.
    """
    cam_ids = [int(c) for c in cam_ids]
    if not cam_ids:
        return pd.DataFrame(columns=["cam_id", "typical_ci", "dry", "rain", "delta"])
    effects = rain_effects or {}
    dry_bright = 115.0 if 6 <= hour <= 17 else 55.0
    typical: list[float] = []
    frames: list[pd.DataFrame] = []
    for cid in cam_ids:
        base = _build_what_if_row(schema, test_feats, cam_id=cid, hour=hour)
        ci0 = float(base.get("congestion_t0", 35.0) or 35.0)
        typical.append(ci0)
        shock = rain_state_shock(effects.get(cid, effects.get(-1, 0.0)), rain_mm) if effects else 0.0
        ci_wet = float(np.clip(ci0 + shock, 0.0, 100.0))
        common = dict(base_row=base, schema=schema, hour=hour, is_weekend=is_weekend)
        frames.append(_row_to_model_df(_apply_time_and_scenario(**common, congestion_t0=ci0, rain_mm=0.0, contrast_std=48.0, brightness_mean=dry_bright), schema))
        frames.append(_row_to_model_df(_apply_time_and_scenario(**common, congestion_t0=ci_wet, rain_mm=rain_mm, contrast_std=contrast_std, brightness_mean=brightness_mean), schema))
    X = pd.concat(frames, ignore_index=True)
    # Concatenating one-row frames can drop the category dtype; restore it with the model's categories.
    cats_map = schema.get("categories", {})
    for c in schema.get("categorical_features", []):
        if c in X.columns:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats_map[c]) if cats_map.get(c) else X[c].astype("category")
    pred = np.clip(booster.predict(X), 0.0, 100.0)
    out = pd.DataFrame({"cam_id": cam_ids, "typical_ci": typical, "dry": pred[0::2], "rain": pred[1::2]})
    out["delta"] = out["rain"] - out["dry"]
    return out
