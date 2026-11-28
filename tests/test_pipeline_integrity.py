"""Comprehensive automated regression & integrity test suite for BKK-Pulse (Modules 00-06)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_module00_cleaning_and_accounting():
    meta = pd.read_parquet(PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet")
    summary = json.loads((PROJECT_ROOT / "Dataset_Clean_V1" / "cleaning_summary.json").read_text(encoding="utf-8"))

    assert len(meta) == 100
    assert summary["total_raw_images"] == 61319
    assert summary["total_valid_images"] == 60029
    assert int(meta["valid_image_count"].sum()) == 60029
    assert "manual_excluded_count" in meta.columns

    reconciled = (
        meta["white_error_count"]
        + meta["no_signal_error_count"]
        + meta["corrupt_color_count"]
        + meta["frozen_image_count"]
        + meta["manual_excluded_count"]
    )
    assert (reconciled == meta["error_image_count"]).all()

    for day in summary["daily_breakdown"]:
        err_sum = (
            day["white_error"]
            + day["no_signal_error"]
            + day["corrupt_color"]
            + day["frozen"]
            + day["manual_excluded"]
        )
        assert day["valid"] + err_sum == day["total"]


def test_module01_overpass_dedupe_and_haversine():
    sys.path.insert(0, str(PROJECT_ROOT / "01_scraping_apis" / "src"))
    import fetch_pois_overpass as fpo  # noqa: E402

    # Haversine numerical overshoot safety (antipodal points)
    d = fpo.haversine_m(13.75, 100.53, np.array([-13.75]), np.array([-79.47]))
    assert np.isfinite(d).all()

    # Same-type transit node-node duplicates within 150m must be collapsed
    cands = [
        (13.7500, 100.5300, "transit", "node", "siam station"),
        (13.7501, 100.5301, "transit", "node", "siam station"),
        (13.7600, 100.5300, "transit", "node", "victory monument"),
    ]
    kept = fpo._drop_cross_type_duplicates(cands)
    assert len(kept) == 2

    wap = pd.read_parquet(PROJECT_ROOT / "data" / "weather_air_poi.parquet")
    assert len(wap) == 16800
    assert wap.isna().sum().sum() == 0


def test_module02_traffy_within_radius_and_causality():
    cmap = json.loads(
        (PROJECT_ROOT / "02_scraping_traffy_playwright" / "src" / "category_map.json").read_text(encoding="utf-8")
    )
    for tag in ("น้ำท่วม", "น้ำท่วมขัง", "ท่อระบายน้ำ", "อุทกภัย"):
        assert cmap["tags"].get(tag) == "flood"

    tcam = pd.read_parquet(PROJECT_ROOT / "data" / "traffy_camera_counts.parquet")
    ext = pd.read_parquet(PROJECT_ROOT / "data" / "external_weather_poi.parquet")
    assert len(tcam) == 100
    assert (tcam["traffy_complaint_count"] > 0).all()

    # Identical-coordinate cameras 411 & 412 must receive identical within-radius Traffy counts
    c411 = tcam.set_index("cam_id").loc[411]
    c412 = tcam.set_index("cam_id").loc[412]
    assert int(c411["traffy_complaint_count"]) == int(c412["traffy_complaint_count"]) > 0
    assert int(c411["traffy_flood_count"]) == int(c412["traffy_flood_count"])

    e411 = ext[ext["cam_id"] == 411].sort_values("timestamp")["traffy_complaint_count"].to_numpy()
    e412 = ext[ext["cam_id"] == 412].sort_values("timestamp")["traffy_complaint_count"].to_numpy()
    assert np.array_equal(e411, e412)

    # Trailing window causality unit test
    sys.path.insert(0, str(PROJECT_ROOT / "02_scraping_traffy_playwright" / "src"))
    import merge_external_dataset as med  # noqa: E402

    cams = pd.DataFrame({"cam_id": [1], "lat": [13.75], "lon": [100.53]})
    inc = pd.DataFrame(
        {
            "nearest_cam_id": [1, 1],
            "lat": [13.75, 13.75],
            "lon": [100.53, 100.53],
            "timestamp": pd.to_datetime(["2026-08-25 06:30:00", "2026-08-25 08:30:00"]),
            "problem_type": ["flood", "flood"],
        }
    )
    hrs = pd.DataFrame({"cam_id": [1, 1], "timestamp": pd.to_datetime(["2026-08-25 07:00:00", "2026-08-25 09:00:00"])})
    tc = med.trailing_counts(inc, hrs, cameras=cams)
    assert tc["traffy_flood_count"].tolist() == [1, 2]


def test_module03_uniform_pcu_and_occupancy_bounds():
    for rel in ("data/vehicle_counts.parquet", "data/vehicle_counts_sample.parquet"):
        df = pd.read_parquet(PROJECT_ROOT / rel)
        expected_pcu = (
            1.0 * df["car_count"]
            + 0.33 * df["motorcycle_count"]
            + 2.5 * df["bus_count"]
            + 1.5 * df["truck_count"]
        )
        assert np.max(np.abs(df["pcu_score"] - expected_pcu)) < 1e-3
        assert df["road_occupancy_ratio"].min() >= 0.0
        assert df["road_occupancy_ratio"].max() <= 1.0


def test_module04_analytics_clusters_tidal_and_rain():
    veh = pd.read_parquet(PROJECT_ROOT / "data" / "vehicle_counts.parquet")
    ana = pd.read_parquet(PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet")
    clu = pd.read_parquet(PROJECT_ROOT / "data" / "camera_clusters_pca.parquet")
    tidal = pd.read_parquet(PROJECT_ROOT / "data" / "footbridge_tidal_flow.parquet")
    rain = pd.read_parquet(PROJECT_ROOT / "data" / "rain_resilience_ranking.parquet")

    # 1. Wet-pavement empty-frame inflation must be controlled (< +2.5 CI on <=2 vehicle frames)
    merged = ana.merge(veh[["cam_id", "timestamp", "total_vehicle_count"]], on=["cam_id", "timestamp"])
    empty = merged[merged["total_vehicle_count"] <= 2]
    wet_ci = empty[empty["wet_road_flag"]]["congestion_index"].mean()
    dry_ci = empty[~empty["wet_road_flag"]]["congestion_index"].mean()
    assert (wet_ci - dry_ci) < 2.5

    # 2. Cluster archetype labels must match centroid properties
    prof = clu.groupby("archetype_label")[
        ["morning_rush_score", "midday_score", "evening_rush_score", "motorcycle_share", "heavy_vehicle_share", "weekend_weekday_ratio"]
    ].mean()
    prof["overall_ci"] = prof[["morning_rush_score", "midday_score", "evening_rush_score"]].mean(axis=1)
    assert prof["overall_ci"].idxmax() == "All-Day Heavy Traffic"
    assert prof["motorcycle_share"].idxmax() == "Central Motorcycle Intersections"
    assert prof["heavy_vehicle_share"].idxmax() == "Outer Freight & Weekend Roads"
    assert prof["weekend_weekday_ratio"].idxmin() == "Weekday Evening Outbound"

    # 3. Reversible-lane recommendations must only fire when max_cong >= 40
    assert ((~tidal["is_congested_reversible_candidate"]) & (tidal["recommended_direction"] != "Balanced")).sum() == 0
    assert "pcu_imbalance" in tidal.columns

    # 4. Rain resilience ranking includes PCU delta, p/q-values, and censoring count
    for col in ("delta_pcu_rain", "delta_ci_p_value", "delta_ci_q_value", "censored_event_count"):
        assert col in rain.columns


def test_module05_option_a_leak_free_and_alert_calibration():
    schema_30m = json.loads((PROJECT_ROOT / "models" / "lgbm_feature_schema.json").read_text(encoding="utf-8"))
    schema_fut = json.loads((PROJECT_ROOT / "models" / "lgbm_future_planner_schema.json").read_text(encoding="utf-8"))
    metrics_30m = json.loads((PROJECT_ROOT / "data" / "ml_model_metrics.json").read_text(encoding="utf-8"))
    shap_df = pd.read_parquet(PROJECT_ROOT / "data" / "ml_shap_importance.parquet")
    oof_df = pd.read_parquet(PROJECT_ROOT / "data" / "ml_future_planner_oof.parquet")

    banned_human = {
        "visual_rain_flag",
        "wet_road_flag",
        "rain_severity_score",
        "city_wet_rate_t0",
        "city_rain_rate_t0",
        "city_rain_severity_t0",
        "rain_x_flood_prior",
    }
    assert banned_human.isdisjoint(set(schema_30m["feature_columns"]))
    assert banned_human.isdisjoint(set(shap_df["feature"].tolist()))

    banned_fut = {"cluster_id", "temp_c", "humidity_pct", "wind_speed_kmh"}
    assert banned_fut.isdisjoint(set(schema_fut["feature_columns"]))

    # Calibrated early warning F1 & recall must outperform naive persistence
    ew = metrics_30m["early_warning_classification"]
    assert ew["ensemble_calibrated"]["gridlock_75_f1"] > ew["naive_persistence"]["gridlock_75_f1"]
    assert ew["ensemble_calibrated"]["gridlock_75_recall"] >= ew["naive_persistence"]["gridlock_75_recall"]

    # Strict OOF dry baseline must match OOF prediction on dry slots
    dry_slots = oof_df[(oof_df["rain_mm"] == 0) & (oof_df["rain_roll3h"] == 0)]
    assert np.max(np.abs(dry_slots["oof_pred_ci"] - dry_slots["oof_pred_dry_ci"])) < 1e-6


def test_module06_monotonic_rain_sweep_and_aq_merge():
    sys.path.insert(0, str(PROJECT_ROOT / "06_bi_dashboard" / "src"))
    import data_loader as dl  # noqa: E402
    import routing_engine as re_eng  # noqa: E402

    # 1. Tab 3 Air Quality hourly-floored merge must preserve >59,000 rows (not 72)
    vc = pd.read_parquet(PROJECT_ROOT / "data" / "vehicle_counts.parquet", columns=["cam_id", "timestamp", "bus_count", "truck_count"])
    ext = pd.read_parquet(PROJECT_ROOT / "data" / "external_weather_poi.parquet", columns=["cam_id", "timestamp", "pm25", "no2"])
    vc["hour_ts"] = pd.to_datetime(vc["timestamp"]).dt.floor("h")
    merged_aq = vc.merge(ext.rename(columns={"timestamp": "hour_ts"}), on=["cam_id", "hour_ts"], how="inner")
    assert len(merged_aq) == len(vc)

    # 2. Monotonic rain sweep across all 100 cameras for 30-min Live Nowcast
    meta = pd.read_parquet(PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet")
    ana = pd.read_parquet(PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet")
    test_feats = pd.read_parquet(PROJECT_ROOT / "05_ds_ml_forecasting" / "workspace" / "ml_test_features.parquet")
    booster_30m = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "lgbm_congestion_forecaster.txt"))
    schema_30m = json.loads((PROJECT_ROOT / "models" / "lgbm_feature_schema.json").read_text(encoding="utf-8"))

    target_ts = pd.Timestamp("2026-08-31 17:30:00")
    snap = ana[(ana["timestamp"] - target_ts).abs() <= pd.Timedelta(minutes=6)].drop_duplicates("cam_id")
    prev_preds = None
    for rain_val in (0.0, 2.0, 5.0, 10.0, 20.0, 35.0):
        fc = re_eng.predict_city_100_cams(
            booster=booster_30m,
            schema=schema_30m,
            meta_df=meta,
            snap_df=snap,
            all_slot_df=ana,
            test_feats_df=test_feats,
            target_ts=target_ts,
            rain_mm_override=rain_val,
        )
        if rain_val == 0.0:
            assert (fc["weather_delta"] == 0.0).all()
        assert (fc["weather_delta"] >= -1e-6).all()
        if prev_preds is not None:
            assert (fc["pred_sim_ci"].to_numpy() >= prev_preds - 0.1).all()
        prev_preds = fc["pred_sim_ci"].to_numpy()

    # 3. Monotonic rain sweep across all 100 cameras for Future Planner (Expected + P80)
    booster_fut = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "lgbm_future_planner.txt"))
    booster_p80 = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "lgbm_future_planner_p80.txt"))
    schema_fut = json.loads((PROJECT_ROOT / "models" / "lgbm_future_planner_schema.json").read_text(encoding="utf-8"))
    traffy = pd.read_parquet(PROJECT_ROOT / "data" / "traffy_camera_counts.parquet")
    flood_map = traffy.set_index("cam_id")["traffy_flood_count"].astype(float).to_dict()

    prev_fut, prev_p80 = None, None
    for rain_val in (0.0, 5.0, 10.0, 20.0, 35.0):
        ff = re_eng.predict_city_future_date(
            booster=booster_fut,
            schema=schema_fut,
            meta_df=meta,
            target_dt=target_ts,
            is_holiday=False,
            rain_mm=rain_val,
            rain_roll3h=rain_val * 2.0,
            temp_c=29.0,
            humidity_pct=78.0,
            wind_speed_kmh=8.0,
            flood_map=flood_map,
            booster_p80=booster_p80,
        )
        assert (ff["weather_delta"] >= -1e-6).all()
        if prev_fut is not None:
            assert (ff["pred_ci"].to_numpy() >= prev_fut - 0.1).all()
            assert (ff["pred_p80"].to_numpy() >= prev_p80 - 0.1).all()
        prev_fut = ff["pred_ci"].to_numpy()
        prev_p80 = ff["pred_p80"].to_numpy()

    # 4. Tab 3 single-camera What-If monotonic check
    w0 = dl.run_what_if_forecast(booster_30m, schema_30m, test_feats, cam_id=913, hour=17, congestion_t0=48.0, rain_mm=0.0)
    w20 = dl.run_what_if_forecast(booster_30m, schema_30m, test_feats, cam_id=913, hour=17, congestion_t0=48.0, rain_mm=20.0)
    assert w20["pred_simulated"] >= w0["pred_simulated"]
