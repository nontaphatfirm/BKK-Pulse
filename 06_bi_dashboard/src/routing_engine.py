"""100-Camera Batched LightGBM City Forecast & Corridor Summary Engine."""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


def ci_to_traffic_color(ci: float) -> str:
    """Map Congestion Index (0-100) to Google-Maps style hex color."""
    if ci >= 75.0:
        return "#D9786F"  # Red: Gridlock
    if ci >= 65.0:
        return "#E3A06F"  # Orange: Heavy
    if ci >= 40.0:
        return "#E6C77F"  # Yellow: Moderate
    return "#8FBC94"      # Green: Free Flow


def ci_to_status_badge(ci: float) -> str:
    if ci >= 75.0:
        return "🔴 Gridlock"
    if ci >= 65.0:
        return "🟠 Heavy"
    if ci >= 40.0:
        return "🟡 Moderate"
    return "🟢 Free Flow"


def _align_df_to_schema(df: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    feat_cols: list[str] = list(schema["feature_columns"])
    cat_cols = set(schema.get("categorical_features", []))
    categories_map = schema.get("categories", {})
    out = df[feat_cols].copy()
    for c in feat_cols:
        if c in cat_cols:
            cats = categories_map.get(c, [])
            vals = out[c].astype(str)
            if cats:
                fallback = "None" if "None" in cats else cats[0]
                vals = vals.where(vals.isin(cats), fallback)
                out[c] = pd.Categorical(vals, categories=cats)
            else:
                out[c] = vals.astype("category")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype("float32")
    return out


def predict_city_100_cams(
    booster: lgb.Booster | None,
    schema: dict[str, Any],
    meta_df: pd.DataFrame,
    snap_df: pd.DataFrame,
    all_slot_df: pd.DataFrame,
    test_feats_df: pd.DataFrame,
    target_ts: pd.Timestamp,
    rain_mm_override: float | None,
    traffic_surge_pct: float = 0.0,
) -> pd.DataFrame:
    """Vectorized 100-camera LightGBM t+30m city forecast under Actual or What-If Weather."""
    cams = sorted(meta_df["cam_id"].astype(int).unique().tolist())
    snap_map = snap_df.set_index("cam_id").to_dict(orient="index") if not snap_df.empty else {}

    if booster is None or not schema:
        rows = [{"cam_id": c, "now_ci": float(snap_map.get(c, {}).get("congestion_index", 35.0)), "pred_dry_ci": float(snap_map.get(c, {}).get("congestion_index", 35.0)), "pred_sim_ci": float(snap_map.get(c, {}).get("congestion_index", 35.0)), "weather_delta": 0.0, "time_delta": 0.0} for c in cams]
        return pd.DataFrame(rows).set_index("cam_id")

    feat_cols: list[str] = list(schema["feature_columns"])
    cat_cols = set(schema.get("categorical_features", []))
    medians = schema.get("numeric_medians", {})
    static_map = {int(r["cam_id"]): r for r in schema.get("per_camera_static_context", [])}

    # Build lookup from test_feats_df nearest to target_ts ONLY on held-out test dates (Aug 30-31)
    # On training archive dates, rely on actual snap_map + static camera profiles (avoid leaking test rows)
    tf_map: dict[int, dict[str, Any]] = {}
    is_test_date = pd.Timestamp(target_ts).strftime("%Y-%m-%d") >= "2026-08-30"
    if is_test_date and not test_feats_df.empty:
        win = test_feats_df[(test_feats_df["timestamp"] - target_ts).abs() <= pd.Timedelta(minutes=15)]
        if win.empty:
            hr = int(target_ts.hour)
            win = test_feats_df[(test_feats_df["hour"] - hr).abs() <= 1]
        if not win.empty:
            win = win.assign(_dt=(win["timestamp"] - target_ts).abs()).sort_values("_dt").drop_duplicates("cam_id")
            tf_map = win.set_index("cam_id").to_dict(orient="index")

    # Fallback observed CI per camera from same day-type if camera had QA error on target_ts
    fallback_ci_map: dict[int, float] = {}
    if not all_slot_df.empty:
        fallback_ci_map = all_slot_df.groupby("cam_id")["congestion_index"].mean().to_dict()

    hr = int(target_ts.hour)
    mod = float(hr * 60 + int(target_ts.minute))
    t_mod = mod + 30.0
    ang = 2.0 * math.pi * (mod / 1440.0)
    t_ang = 2.0 * math.pi * (t_mod / 1440.0)
    dow_val = float(pd.Timestamp(target_ts).dayofweek)
    wknd_val = 1.0 if int(dow_val) >= 5 else 0.0

    base_rows: list[dict[str, Any]] = []
    now_cis: list[float] = []
    surge_mult = 1.0 + float(traffic_surge_pct) / 100.0

    for cid in cams:
        s_row = snap_map.get(cid, {})
        tf_row = tf_map.get(cid, {})
        st_row = static_map.get(cid, {})

        row: dict[str, Any] = {}
        for c in feat_cols:
            if c in tf_row and pd.notna(tf_row[c]):
                row[c] = tf_row[c]
            elif c in st_row and pd.notna(st_row[c]):
                row[c] = st_row[c]
            elif c in cat_cols:
                row[c] = "None"
            else:
                row[c] = float(medians.get(c, 0.0))

        row["cam_id_cat"] = str(cid)
        if "district" in feat_cols:
            row["district"] = str(st_row.get("district", row.get("district", "None")))

        # Anchor on actual observed CI at target_ts if present in snap_map
        raw_now_ci = float(s_row.get("congestion_index", fallback_ci_map.get(cid, row.get("congestion_t0", 35.0))))
        obs_now_ci = float(np.clip(raw_now_ci * surge_mult, 0.0, 100.0))
        now_cis.append(obs_now_ci)

        # Sync real-time snapshot fields when snapshot differs from test feature template
        base_tf_ci = float(row.get("congestion_t0", obs_now_ci) or obs_now_ci)
        d_ci = obs_now_ci - base_tf_ci
        if abs(d_ci) > 0.5:
            scale = float(np.clip(obs_now_ci / max(base_tf_ci, 5.0), 0.15, 3.0))
            for col, w in (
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
                if col in row:
                    row[col] = float(np.clip(float(row[col]) + w * d_ci, 0.0, 100.0))
            if "composite_density_t0" in row and pd.notna(s_row.get("composite_density")):
                row["composite_density_t0"] = float(np.clip(float(s_row["composite_density"]) * surge_mult, 0.0, 1.0))
            elif "composite_density_t0" in row:
                row["composite_density_t0"] = float(np.clip(float(row["composite_density_t0"]) * scale, 0.0, 1.0))
            if "foreground_ratio_t0" in row and pd.notna(s_row.get("foreground_ratio")):
                row["foreground_ratio_t0"] = float(np.clip(float(s_row["foreground_ratio"]) * surge_mult, 0.0, 1.0))
            if "pcu_t0" in row and pd.notna(s_row.get("pcu_score")):
                row["pcu_t0"] = float(np.clip(float(s_row["pcu_score"]) * surge_mult, 0.0, 150.0))

        # Sync cyclical time & day-type features cleanly
        for tk, tv in (
            ("hour", float(hr)),
            ("day_of_week", dow_val),
            ("is_weekend", wknd_val),
            ("minute_of_day", mod),
            ("sin_time", math.sin(ang)),
            ("cos_time", math.cos(ang)),
            ("sin_time_2", math.sin(2.0 * ang)),
            ("cos_time_2", math.cos(2.0 * ang)),
            ("target_minute_of_day", t_mod),
            ("target_hour", float(int(t_mod) // 60)),
            ("target_sin_time", math.sin(t_ang)),
            ("target_cos_time", math.cos(t_ang)),
            ("target_sin_time_2", math.sin(2.0 * t_ang)),
            ("target_cos_time_2", math.cos(2.0 * t_ang)),
        ):
            if tk in row:
                row[tk] = tv

        base_rows.append(row)

    base_df = pd.DataFrame(base_rows)

    # Dry baseline copy (Option A real-time API rain, holding camera optical telemetry constant)
    dry_df = base_df.copy()
    for col, val in (
        ("rain_mm", 0.0),
        ("rain_mm_lag1h", 0.0),
        ("rain_mm_lag2h", 0.0),
        ("rain_mm_roll3h_sum", 0.0),
        ("rain_mm_roll6h_sum", 0.0),
        ("api_rain_x_flood_prior", 0.0),
    ):
        if col in dry_df.columns:
            dry_df[col] = val

    # Simulated copy (either Actual Weather or User Weather Override)
    sim_df = base_df.copy()
    if rain_mm_override is not None:
        r_val = max(0.0, float(rain_mm_override))
        flood_counts = np.array([float(static_map.get(c, {}).get("traffy_flood_6m", 0.0)) for c in cams])

        if "rain_mm" in sim_df.columns:
            sim_df["rain_mm"] = r_val
        if "rain_mm_lag1h" in sim_df.columns:
            sim_df["rain_mm_lag1h"] = r_val * 0.7
        if "rain_mm_lag2h" in sim_df.columns:
            sim_df["rain_mm_lag2h"] = r_val * 0.4
        if "rain_mm_roll3h_sum" in sim_df.columns:
            sim_df["rain_mm_roll3h_sum"] = r_val * 2.0
        if "rain_mm_roll6h_sum" in sim_df.columns:
            sim_df["rain_mm_roll6h_sum"] = r_val * 2.5
        if "api_rain_x_flood_prior" in sim_df.columns:
            sim_df["api_rain_x_flood_prior"] = np.log1p(r_val) * np.log1p(flood_counts)

    X_dry = _align_df_to_schema(dry_df, schema)
    X_sim = _align_df_to_schema(sim_df, schema)
    X_both = pd.concat([X_dry, X_sim], ignore_index=True)
    preds_both = np.clip(booster.predict(X_both), 0.0, 100.0)
    n_c = len(cams)
    pred_dry = preds_both[:n_c]
    pred_sim = preds_both[n_c:]

    out = pd.DataFrame(
        {
            "cam_id": cams,
            "now_ci": np.round(now_cis, 1),
            "pred_dry_ci": np.round(pred_dry, 1),
            "pred_sim_ci": np.round(pred_sim, 1),
            "weather_delta": np.round(pred_sim - pred_dry, 1),
            "time_delta": np.round(pred_sim - np.array(now_cis), 1),
        }
    ).set_index("cam_id")
    return out


def _build_future_feature_rows(
    schema: dict[str, Any],
    cams: list[int],
    target_dt: pd.Timestamp,
    is_holiday: bool,
    rain_mm: float,
    rain_roll3h: float,
    temp_c: float,
    humidity_pct: float,
    wind_speed_kmh: float,
) -> pd.DataFrame:
    """Build exogenous-only feature DataFrame for `(cams, target_dt, weather)`."""
    static_map = {int(r["cam_id"]): r for r in schema.get("per_camera_static_context", [])}
    medians = schema.get("numeric_medians", {})

    ts = pd.Timestamp(target_dt)
    dow = int(ts.dayofweek)
    if is_holiday or dow == 6:
        day_type = 2.0
    elif dow == 5:
        day_type = 1.0
    else:
        day_type = 0.0
    is_weekend = 1.0 if day_type >= 1.0 else 0.0

    hr = int(ts.hour)
    mod = float(hr * 60 + int(ts.minute))
    ang = 2.0 * math.pi * (mod / 1440.0)
    is_m_rush = 1.0 if (day_type == 0.0 and 7 <= hr <= 9) else 0.0
    is_e_rush = 1.0 if (day_type == 0.0 and 16 <= hr <= 19) else 0.0

    r_val = max(0.0, float(rain_mm))
    r3_val = max(r_val, float(rain_roll3h))
    r_log = math.log1p(r_val)

    rows: list[dict[str, Any]] = []
    for cid in cams:
        st_row = static_map.get(int(cid), {})
        flood_cnt = float(st_row.get("traffy_flood_count", medians.get("traffy_flood_count", 0.0)))
        rows.append(
            {
                "cam_id_cat": str(int(cid)),
                "corridor_cat": str(st_row.get("corridor_cat", "None")),
                "district_cat": str(st_row.get("district_cat", "None")),
                "direction_cat": str(st_row.get("direction_cat", "None")),
                "lat": float(st_row.get("lat", medians.get("lat", 13.75))),
                "lon": float(st_row.get("lon", medians.get("lon", 100.53))),
                "dist_cbd_km": float(st_row.get("dist_cbd_km", medians.get("dist_cbd_km", 5.0))),
                "poi_total_count": float(st_row.get("poi_total_count", medians.get("poi_total_count", 0.0))),
                "nearby_transit_count": float(st_row.get("nearby_transit_count", medians.get("nearby_transit_count", 0.0))),
                "nearby_school_count": float(st_row.get("nearby_school_count", medians.get("nearby_school_count", 0.0))),
                "nearby_mall_count": float(st_row.get("nearby_mall_count", medians.get("nearby_mall_count", 0.0))),
                "traffy_flood_count": flood_cnt,
                "traffy_traffic_count": float(st_row.get("traffy_traffic_count", medians.get("traffy_traffic_count", 0.0))),
                "day_type": day_type,
                "is_weekend": is_weekend,
                "hour": float(hr),
                "minute_of_day": mod,
                "sin_time": math.sin(ang),
                "cos_time": math.cos(ang),
                "sin_time_2": math.sin(2.0 * ang),
                "cos_time_2": math.cos(2.0 * ang),
                "sin_time_3": math.sin(3.0 * ang),
                "cos_time_3": math.cos(3.0 * ang),
                "is_morning_rush": is_m_rush,
                "is_evening_rush": is_e_rush,
                "rain_mm": r_val,
                "rain_roll3h": r3_val,
                "rain_log": r_log,
                "rain_x_flood": r_log * math.log1p(flood_cnt),
            }
        )
    return pd.DataFrame(rows)


def _apply_storm_tail_and_surge(
    preds: np.ndarray,
    cams: list[int],
    rain_mm: float,
    train_max_rain_mm: float,
    flood_map: dict[int, float],
    traffic_surge_pct: float,
) -> np.ndarray:
    out = np.asarray(preds, dtype=float).copy()
    excess_rain = max(0.0, float(rain_mm) - float(train_max_rain_mm))
    if excess_rain > 0.0:
        for i, cid in enumerate(cams):
            flood_v = max(0.0, float(flood_map.get(int(cid), 0.0)))
            flood_norm = min(1.0, math.log1p(flood_v) / math.log1p(100.0))
            tail = min(12.0, 0.25 * excess_rain * (1.0 + 0.5 * flood_norm))
            out[i] += tail
    if abs(float(traffic_surge_pct)) > 1e-6:
        out *= 1.0 + float(traffic_surge_pct) / 100.0
    return np.clip(out, 0.0, 100.0)


def predict_city_future_date(
    booster: lgb.Booster | None,
    schema: dict[str, Any],
    meta_df: pd.DataFrame,
    target_dt: pd.Timestamp,
    is_holiday: bool,
    rain_mm: float,
    rain_roll3h: float,
    temp_c: float,
    humidity_pct: float,
    wind_speed_kmh: float,
    flood_map: dict[int, float],
    traffic_surge_pct: float = 0.0,
    booster_p80: lgb.Booster | None = None,
) -> pd.DataFrame:
    """Vectorized 100-camera Expected CI + P80 Peak Risk forecast for any date, time & weather."""
    cams = sorted(meta_df["cam_id"].astype(int).unique().tolist())
    if booster is None or not schema:
        rows = [{"cam_id": c, "pred_ci": 35.0, "pred_dry_ci": 35.0, "pred_p80": 47.0, "weather_delta": 0.0} for c in cams]
        return pd.DataFrame(rows).set_index("cam_id")

    sim_df = _build_future_feature_rows(
        schema, cams, target_dt, is_holiday, rain_mm, rain_roll3h, temp_c, humidity_pct, wind_speed_kmh
    )
    dry_df = _build_future_feature_rows(
        schema, cams, target_dt, is_holiday, 0.0, 0.0, temp_c, humidity_pct, wind_speed_kmh
    )
    X_both = _align_df_to_schema(pd.concat([dry_df, sim_df], ignore_index=True), schema)
    raw_preds = np.clip(booster.predict(X_both), 0.0, 100.0)
    n_c = len(cams)
    train_max_rain = float(schema.get("train_max_rain_mm", 13.9))

    pred_dry = _apply_storm_tail_and_surge(raw_preds[:n_c], cams, 0.0, train_max_rain, flood_map, traffic_surge_pct)
    pred_sim = _apply_storm_tail_and_surge(raw_preds[n_c:], cams, rain_mm, train_max_rain, flood_map, traffic_surge_pct)

    if booster_p80 is not None:
        if schema.get("p80_mode") == "residual_spread_on_dry":
            # P80 outputs non-rain-varying 80th-percentile spread added on top of monotonic mean
            spread_p80 = np.maximum(0.0, booster_p80.predict(X_both.iloc[:n_c]))
            raw_p80 = np.clip(raw_preds[n_c:] + spread_p80, 0.0, 100.0)
        else:
            raw_p80 = np.clip(booster_p80.predict(X_both.iloc[n_c:]), 0.0, 100.0)
        pred_p80 = _apply_storm_tail_and_surge(raw_p80, cams, rain_mm, train_max_rain, flood_map, traffic_surge_pct)
        pred_p80 = np.maximum(pred_p80, pred_sim)
    else:
        pred_p80 = np.clip(pred_sim + 12.0, 0.0, 100.0)

    is_extrapolated = float(rain_mm) > train_max_rain
    return pd.DataFrame(
        {
            "cam_id": cams,
            "pred_ci": np.round(pred_sim, 1),
            "pred_dry_ci": np.round(pred_dry, 1),
            "pred_p80": np.round(pred_p80, 1),
            "weather_delta": np.round(pred_sim - pred_dry, 1),
            "is_storm_extrapolated": is_extrapolated,
        }
    ).set_index("cam_id")


def compute_corridor_summary(
    meta_df: pd.DataFrame,
    ci_map: dict[int, float],
    dry_map: dict[int, float],
    flood_map: dict[int, float],
    now_map: dict[int, float] | None = None,
    corridor_order_df: pd.DataFrame | None = None,
    p80_map: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Summarize active congestion, peak bottleneck, rain shock & flood risk across corridors."""
    src_df = meta_df[["cam_id", "corridor", "location_en"]].copy()
    if corridor_order_df is not None and not corridor_order_df.empty and {"cam_id", "corridor"}.issubset(corridor_order_df.columns):
        cor_lookup = corridor_order_df.set_index("cam_id")["corridor"].to_dict()
        src_df["corridor"] = src_df["cam_id"].astype(int).map(cor_lookup).fillna(src_df["corridor"])

    rows: list[dict[str, Any]] = []
    for corridor_name, grp in src_df.groupby("corridor", dropna=False):
        c_label = str(corridor_name) if pd.notna(corridor_name) else "Other"
        cids = [int(c) for c in grp["cam_id"].tolist()]
        if not cids:
            continue
        cis = [float(ci_map.get(c, 35.0)) for c in cids]
        drys = [float(dry_map.get(c, 35.0)) for c in cids]
        floods = [int(flood_map.get(c, 0)) for c in cids]
        names_en = {int(r.cam_id): str(r.location_en) for r in grp.itertuples()}

        top_cam = max(cids, key=lambda c: float(ci_map.get(c, 35.0)))
        mean_ci = float(np.mean(cis))
        row: dict[str, Any] = {
            "corridor": c_label,
            "n_cams": len(cids),
            "mean_ci": round(mean_ci, 1),
            "max_ci": round(float(np.max(cis)), 1),
            "gridlock_cams": int(sum(1 for v in cis if v >= 75.0)),
            "heavy_plus_cams": int(sum(1 for v in cis if v >= 65.0)),
            "rain_delta": round(float(np.mean([c - d for c, d in zip(cis, drys)])), 1),
            "flood_reports": int(sum(floods)),
            "top_jam_cam": int(top_cam),
            "top_jam_name": names_en.get(int(top_cam), ""),
            "status": ci_to_status_badge(mean_ci),
        }
        if p80_map is not None:
            p80s = [float(p80_map.get(c, ci_map.get(c, 35.0))) for c in cids]
            row["mean_p80"] = round(float(np.mean(p80s)), 1)
        if now_map is not None:
            nows = [float(now_map.get(c, 35.0)) for c in cids]
            row["delta_vs_now"] = round(float(np.mean([c - n for c, n in zip(cis, nows)])), 1)
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["mean_ci", "max_ci"], ascending=[False, False]).reset_index(drop=True)


def compute_scope_hourly_profile(
    booster: lgb.Booster | None,
    schema: dict[str, Any],
    cam_ids: list[int],
    target_date,
    is_holiday: bool,
    hourly_weather: dict[int, dict[str, Any]],
    rain_override: float | None,
    flood_map: dict[int, float],
    traffic_surge_pct: float = 0.0,
    booster_p80: lgb.Booster | None = None,
) -> pd.DataFrame:
    """Scan 31 half-hour slots (06:00-21:00) across scoped `cam_ids` in one LightGBM batch."""
    unique_cams = sorted(set(int(c) for c in cam_ids))
    if booster is None or not schema or not unique_cams:
        return pd.DataFrame()

    base_day = pd.Timestamp(target_date)
    slots_meta: list[tuple[str, float, float]] = []
    batch_dfs: list[pd.DataFrame] = []

    for mod in range(360, 1261, 30):
        hr = mod // 60
        mn = mod % 60
        ts = base_day + pd.Timedelta(minutes=mod)
        wx = hourly_weather.get(hr, {})
        if rain_override is not None:
            r_val = float(rain_override)
            r3_val = float(rain_override) * 2.0
        else:
            r_val = float(wx.get("rain_mm", 0.0))
            r3_val = float(wx.get("rain_roll3h", r_val))
        t_c = float(wx.get("temp_c", 28.0))
        hum = float(wx.get("humidity_pct", 75.0))
        wnd = float(wx.get("wind_speed_kmh", 8.0))

        slots_meta.append((f"{hr:02d}:{mn:02d}", hr + mn / 60.0, r_val))
        batch_dfs.append(
            _build_future_feature_rows(schema, unique_cams, ts, is_holiday, r_val, r3_val, t_c, hum, wnd)
        )

    X_batch = _align_df_to_schema(pd.concat(batch_dfs, ignore_index=True), schema)
    all_preds = np.clip(booster.predict(X_batch), 0.0, 100.0)
    if booster_p80 is not None:
        if schema.get("p80_mode") == "residual_spread_on_dry":
            X_dry_b = X_batch.copy()
            for rcol in ("rain_mm", "rain_roll3h", "rain_log", "rain_x_flood"):
                if rcol in X_dry_b.columns:
                    X_dry_b[rcol] = np.float32(0.0)
            all_p80 = np.clip(all_preds + np.maximum(0.0, booster_p80.predict(X_dry_b)), 0.0, 100.0)
        else:
            all_p80 = np.clip(booster_p80.predict(X_batch), 0.0, 100.0)
    else:
        all_p80 = None
    train_max_rain = float(schema.get("train_max_rain_mm", 13.9))
    n_u = len(unique_cams)

    out_rows: list[dict[str, Any]] = []
    for idx, (lbl, hr_f, r_val) in enumerate(slots_meta):
        sl_preds = _apply_storm_tail_and_surge(
            all_preds[idx * n_u : (idx + 1) * n_u],
            unique_cams,
            r_val,
            train_max_rain,
            flood_map,
            traffic_surge_pct,
        )
        if all_p80 is not None:
            sl_p80 = _apply_storm_tail_and_surge(
                all_p80[idx * n_u : (idx + 1) * n_u],
                unique_cams,
                r_val,
                train_max_rain,
                flood_map,
                traffic_surge_pct,
            )
            sl_p80 = np.maximum(sl_p80, sl_preds)
        else:
            sl_p80 = np.clip(sl_preds + 12.0, 0.0, 100.0)

        mean_ci = float(np.mean(sl_preds))
        out_rows.append(
            {
                "time_label": lbl,
                "hour_float": round(hr_f, 2),
                "mean_ci": round(mean_ci, 1),
                "mean_p80": round(float(np.mean(sl_p80)), 1),
                "p90_ci": round(float(np.percentile(sl_preds, 90)), 1),
                "gridlock_count": int(np.sum(sl_preds >= 75.0)),
                "rain_mm": round(r_val, 2),
                "color": ci_to_traffic_color(mean_ci),
            }
        )
    return pd.DataFrame(out_rows)
