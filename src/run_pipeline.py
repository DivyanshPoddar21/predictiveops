#!/usr/bin/env python3
"""
run_pipeline.py – PredictiveOps Phase 7: Automated Re-runnable Pipeline.

Modes:
  1. frozen_eval:
     Evaluates new raw telemetry data against existing frozen models and baselines
     without refitting. Generates results.json with event counts, Wilson intervals,
     and a distribution drift report.

  2. retrain:
     Executes full retraining pipeline with chronological 80/20 split, flat-sensor
     exclusion from fitting, new baseline medians, scaler, Isolation Forest,
     Autoencoder, percentile thresholds, ECDF health index, and 480-trial counterfactual
     fault injection sweep.

Optionally promotes artifacts to models/ and data/processed/ when --promote is passed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

# Seed setup for reproducibility
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf                       # noqa: E402
tf.random.set_seed(SEED)
from tensorflow import keras                   # noqa: E402
from tensorflow.keras import layers, callbacks # noqa: E402
keras.utils.set_random_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import (  # noqa: E402
    CONTINUOUS_COLS,
    _classify_rake,
    compute_baseline_medians,
    build_features,
    scale,
)
from evaluate_injection import (  # noqa: E402
    get_static_threshold,
    compute_device_gaps,
    run_sweep,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("run_pipeline")

EXPECTED_COLUMNS = [
    "DeviceID", "Time", "Train Dir", "Rake Type", "Coach Count", "Axle Count",
    "Max Right Temp", "Max Left Temp", "Max Diff Temp", "Avg Speed",
    "Train No", "Train Name", "Remarks",
]

KNOWN_TRAIN_RAKE_GROUPS = {
    "ICF", "LHB", "VANDEBHARAT", "ENGINE", "UNKNOWN", "BCN_FAMILY", "FREIGHT_OTHER"
}


# ── Statistical Helpers ──────────────────────────────────────────────────────

def wilson_interval(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Calculate 95% Wilson score confidence interval [lower, upper] as percentages (0..100)."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + ((z**2) / (4 * (n**2))))
    lower = max(0.0, center - half_width) * 100.0
    upper = min(1.0, center + half_width) * 100.0
    return round(lower, 2), round(upper, 2)


def build_autoencoder(n_features: int) -> keras.Model:
    """Standard PredictiveOps Autoencoder architecture."""
    inp = keras.Input(shape=(n_features,))
    x = layers.Dense(16, activation="relu")(inp)
    x = layers.Dense(8, activation="relu")(x)
    x = layers.Dense(4, activation="relu")(x)
    x = layers.Dense(8, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(n_features, activation="linear")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model


# ── Ingestion ────────────────────────────────────────────────────────────────

def load_and_combine_inputs(input_paths: list[str]) -> pd.DataFrame:
    """Load one or more xlsx or csv files, concatenate and deduplicate on DeviceID+Time."""
    dfs = []
    for p_str in input_paths:
        p = Path(p_str)
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")
        log.info("Reading %s...", p.name)
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p, index_col=False)
            df = df.iloc[:, :len(EXPECTED_COLUMNS)]
            df.columns = [str(c).strip() for c in EXPECTED_COLUMNS]
        else:
            df = pd.read_excel(p, sheet_name="in", engine="openpyxl")
            df.columns = [str(c).strip() for c in df.columns]

        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"File {p.name} is missing expected columns: {missing}")
        dfs.append(df[EXPECTED_COLUMNS])

    combined = pd.concat(dfs, ignore_index=True)
    initial_len = len(combined)

    # Standardize Time column
    def _parse_time(x):
        if pd.isna(x):
            return pd.NaT
        if isinstance(x, (pd.Timestamp, datetime.datetime, datetime.date)):
            return pd.to_datetime(x)
        if isinstance(x, (int, float)):
            return pd.to_datetime("1899-12-30") + pd.to_timedelta(x, "D")
        s = str(x).strip().replace("T", " ")
        t = pd.to_datetime(s, format="%d-%m-%Y %H:%M:%S", errors="coerce")
        if pd.isna(t):
            t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        if pd.isna(t):
            t = pd.to_datetime(s, errors="coerce")
        return t

    combined["Time"] = combined["Time"].apply(_parse_time)
    combined = combined.dropna(subset=["Time"]).copy()

    # Drop duplicates on DeviceID + Time and sort by DeviceID and Time (consistent with original ingestion)
    combined = combined.drop_duplicates(subset=["DeviceID", "Time"]).sort_values(["DeviceID", "Time"]).reset_index(drop=True)
    combined["row_id"] = combined.index
    log.info("Combined %d input rows into %d unique passes (%d duplicates/invalid dropped)",
             initial_len, len(combined), initial_len - len(combined))
    return combined


# ── Feature Cleaning and Encoding Helpers ────────────────────────────────────

def clean_telemetry(df: pd.DataFrame, median_speeds: dict[str, float] | None = None) -> pd.DataFrame:
    """Perform rake classification, speed imputation, and suspect flat sensor detection."""
    df = df.copy()
    if "Rake_Group" not in df.columns:
        df["Rake_Group"] = df["Rake Type"].apply(_classify_rake)

    # Speed imputation (> 130 km/h)
    speed_imputed = (df["Avg Speed"] > 130.0).astype(int)
    df["Speed_Imputed"] = speed_imputed

    if median_speeds is None:
        # Compute from current data where speed <= 130
        valid_speeds = df[df["Avg Speed"] <= 130.0]
        median_speeds = valid_speeds.groupby("Rake_Group")["Avg Speed"].median().to_dict()
        overall_med = valid_speeds["Avg Speed"].median() if len(valid_speeds) > 0 else 50.0
    else:
        overall_med = 50.0

    imputed_vals = df["Rake_Group"].map(median_speeds).fillna(overall_med)
    df["Avg Speed"] = np.where(df["Speed_Imputed"] == 1, imputed_vals, df["Avg Speed"])

    # Suspect flat sensor
    left, right = df["Max Left Temp"], df["Max Right Temp"]
    suspect = (
        (np.abs(left - right) < 0.3) &
        left.between(34.0, 36.0) &
        right.between(34.0, 36.0)
    )
    df["Suspect_Flat_Sensor"] = suspect.astype(int)
    return df


# ── Mode 1: Frozen Evaluation ────────────────────────────────────────────────

def run_frozen_eval(combined_df: pd.DataFrame, out_dir: Path) -> dict:
    """Evaluate combined data against frozen models in models/."""
    log.info("── Mode: frozen_eval ──")
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / "models" / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"models/config.json not found at {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    feat_cols = json.loads((ROOT / config["feature_columns_path"]).read_text(encoding="utf-8"))
    thresholds = config["thresholds"]
    gate_val = config["gating"]["gate_value_degC"]
    static_map = config["static_baselines"]["rake_group_mapping"]

    medians_noflat = json.loads((ROOT / config["primary_models"]["baseline_medians"]).read_text(encoding="utf-8"))
    scaler_noflat = joblib.load(ROOT / config["primary_models"]["scaler"])
    if_noflat = joblib.load(ROOT / config["primary_models"]["isolation_forest"])
    ae_noflat = keras.models.load_model(ROOT / config["primary_models"]["autoencoder"], compile=False)

    # Clean telemetry using frozen medians
    cleaned_df = clean_telemetry(combined_df)
    features_df = build_features(cleaned_df, medians_noflat)

    # One-hot encode ensuring all training feature columns exist
    ohe_cols = ["Rake_Group", "Train Dir", "DeviceID"]
    encoded = pd.get_dummies(features_df, columns=ohe_cols, drop_first=False, dtype=int)
    for col in feat_cols:
        if col not in encoded.columns:
            encoded[col] = 0

    scaled_df = scale(encoded, scaler_noflat)
    X = scaled_df[feat_cols].values.astype(np.float32)

    # Model scores
    if_scores = -if_noflat.score_samples(X)
    recon = ae_noflat(X, training=False).numpy()
    ae_scores = np.mean((X - recon) ** 2, axis=1)

    # Health Index calculation using clean train score distributions from models or reference
    scores_ref_path = ROOT / "data" / "processed" / "scores_v3.csv"
    if not scores_ref_path.exists():
        scores_ref_path = ROOT / "data" / "processed" / "scores.csv"
    fu_ref_path = ROOT / "data" / "processed" / "features_unscaled.csv"
    if scores_ref_path.exists() and fu_ref_path.exists():
        sc_ref = pd.read_csv(scores_ref_path)
        fu_ref = pd.read_csv(fu_ref_path)
        cl_mask = (fu_ref["split"] == "train") & (fu_ref.get("Suspect_Flat_Sensor", 0) == 0)
        cl_idx = fu_ref[cl_mask].index
        ae_col = "ae_score_noflat" if "ae_score_noflat" in sc_ref.columns else "ae_score"
        if_col = "if_score_noflat" if "if_score_noflat" in sc_ref.columns else "if_score"
        ae_train_clean = np.sort(sc_ref.loc[cl_idx, ae_col].values.astype(float))
        if_train_clean = np.sort(sc_ref.loc[cl_idx, if_col].values.astype(float))
    else:
        ae_train_clean = np.sort(ae_scores)
        if_train_clean = np.sort(if_scores)

    ae_ecdf = np.searchsorted(ae_train_clean, ae_scores, side="right") / len(ae_train_clean)
    if_ecdf = np.searchsorted(if_train_clean, if_scores, side="right") / len(if_train_clean)
    ae_health = np.round(100.0 * (1.0 - ae_ecdf), 2)
    if_health = np.round(100.0 * (1.0 - if_ecdf), 2)

    temp_resid = features_df["Temp_Resid_Rake"].values
    if_w_thr = thresholds["isolation_forest"]["watch"]
    if_a_thr = thresholds["isolation_forest"]["alert"]
    ae_w_thr = thresholds["autoencoder"]["watch"]
    ae_a_thr = thresholds["autoencoder"]["alert"]

    # Gated tiers
    if_tier = np.where((if_scores > if_a_thr) & (temp_resid >= gate_val), "Alert",
              np.where((if_scores >= if_w_thr) & (temp_resid >= gate_val), "Watch", "Normal"))
    ae_tier = np.where((ae_scores > ae_a_thr) & (temp_resid >= gate_val), "Alert",
              np.where((ae_scores >= ae_w_thr) & (temp_resid >= gate_val), "Watch", "Normal"))

    order = {"Normal": 0, "Watch": 1, "Alert": 2}
    comb_tier = [
        it if order[it] >= order[at] else at
        for it, at in zip(if_tier, ae_tier)
    ]

    # Pattern anomaly: statistical anomaly without 5 °C rise
    stat_elevated = (if_scores >= if_w_thr) | (ae_scores >= ae_w_thr)
    pattern_anomaly = stat_elevated & (temp_resid < gate_val)

    # Static rule
    static_thrs = [static_map.get(rg, 80.0) for rg in features_df["Rake_Group"]]
    static_exceeded = features_df["Max_Temp"].values > np.array(static_thrs)

    n_total = len(combined_df)
    times = pd.to_datetime(combined_df["Time"])

    # Metrics with Wilson intervals
    def _metrics(series_bool):
        k = int(series_bool.sum())
        rate = round(float(k / n_total), 4)
        pct = round(rate * 100.0, 2)
        ci_low, ci_high = wilson_interval(k, n_total)
        rule_of_three = round(3.0 / n_total, 4) if k == 0 and n_total > 0 else None
        return {
            "count": k,
            "rate": rate,
            "percentage": pct,
            "wilson_95_ci_percent": [ci_low, ci_high],
            "zero_event_upper_bound_3_over_n": rule_of_three,
        }

    ae_gated_w = (ae_scores >= ae_w_thr) & (temp_resid >= gate_val)
    ae_gated_a = (ae_scores > ae_a_thr) & (temp_resid >= gate_val)
    if_gated_w = (if_scores >= if_w_thr) & (temp_resid >= gate_val)
    if_gated_a = (if_scores > if_a_thr) & (temp_resid >= gate_val)

    events = {
        "autoencoder_gated_watch": _metrics(ae_gated_w),
        "autoencoder_gated_alert": _metrics(ae_gated_a),
        "isolation_forest_gated_watch": _metrics(if_gated_w),
        "isolation_forest_gated_alert": _metrics(if_gated_a),
        "combined_watch": _metrics(np.array(comb_tier) == "Watch"),
        "combined_alert": _metrics(np.array(comb_tier) == "Alert"),
        "pattern_anomaly": _metrics(pattern_anomaly),
        "static_rule_exceeded": _metrics(static_exceeded),
    }

    # Drift report
    drift = {}
    shifts = {}
    for dev in sorted(features_df["DeviceID"].unique()):
        for rg in sorted(features_df["Rake_Group"].unique()):
            sub = features_df[(features_df["DeviceID"] == dev) & (features_df["Rake_Group"] == rg)]
            if len(sub) > 0:
                eval_med = float(sub["Max_Temp"].median())
                key = f"{dev}||{rg}"
                base_med = medians_noflat.get("pair", {}).get(key,
                           medians_noflat.get("group", {}).get(rg, medians_noflat.get("global", 45.0)))
                shifts[f"{dev}_{rg}"] = {
                    "device": dev,
                    "rake_group": rg,
                    "eval_median_max_temp_degC": round(eval_med, 2),
                    "baseline_median_max_temp_degC": round(base_med, 2),
                    "shift_degC": round(eval_med - base_med, 2),
                    "count": len(sub),
                }

    unseen_rakes = [rg for rg in features_df["Rake_Group"] if rg not in KNOWN_TRAIN_RAKE_GROUPS]
    share_unseen = round(len(unseen_rakes) / n_total, 4)

    speeds = combined_df["Avg Speed"].values
    speed_summary = {
        "min": round(float(np.min(speeds)), 2),
        "max": round(float(np.max(speeds)), 2),
        "mean": round(float(np.mean(speeds)), 2),
        "median": round(float(np.median(speeds)), 2),
        "p5": round(float(np.percentile(speeds, 5)), 2),
        "p95": round(float(np.percentile(speeds, 95)), 2),
    }

    drift = {
        "device_rake_median_shifts": shifts,
        "share_of_passes_in_unseen_rake_groups": share_unseen,
        "speed_range_kmh": speed_summary,
    }

    results = {
        "mode": "frozen_eval",
        "n_passes": n_total,
        "date_range": {
            "start": str(times.min()),
            "end": str(times.max()),
            "span_days": round((times.max() - times.min()).total_seconds() / 86400.0, 2),
        },
        "per_device_counts": combined_df["DeviceID"].value_counts().to_dict(),
        "events": events,
        "drift_report": drift,
    }

    # Save results.json
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Saved %s", res_path)

    # Save per-pass scored CSV
    scores_out = features_df[["row_id", "Time", "DeviceID", "Rake_Group", "Max_Temp", "Temp_Resid_Rake"]].copy()
    scores_out["if_score"] = if_scores
    scores_out["if_health"] = if_health
    scores_out["if_tier"] = if_tier
    scores_out["ae_score"] = ae_scores
    scores_out["ae_health"] = ae_health
    scores_out["ae_tier"] = ae_tier
    scores_out["combined_tier"] = comb_tier
    scores_out["pattern_anomaly"] = pattern_anomaly
    scores_out["static_exceeded"] = static_exceeded
    scores_out.to_csv(out_dir / "scores.csv", index=False)
    log.info("Saved %s", out_dir / "scores.csv")
    return results


# ── Mode 2: Retraining Pipeline ──────────────────────────────────────────────

def run_retrain(combined_df: pd.DataFrame, out_dir: Path, promote: bool = False) -> dict:
    """Execute full retraining pipeline with 80/20 chronological split and sweep validation."""
    log.info("── Mode: retrain (promote=%s) ──", promote)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_out = out_dir / "models"
    models_out.mkdir(parents=True, exist_ok=True)

    n_total = len(combined_df)

    # Chronological partition (earliest 80% train, latest 20% test by pass count)
    combined_df = combined_df.sort_values("Time").reset_index(drop=True)
    split_idx = int(n_total * 0.8)
    combined_df["split"] = ["train" if i < split_idx else "test" for i in range(n_total)]
    n_train = split_idx
    n_test = n_total - split_idx
    cutoff_time = str(combined_df.loc[split_idx, "Time"])
    log.info("Dataset split: %d total passes -> %d train, %d test (cutoff=%s)",
             n_total, n_train, n_test, cutoff_time)

    # Clean telemetry
    cleaned_df = clean_telemetry(combined_df)
    # Compute Max_Temp needed by compute_baseline_medians
    cleaned_df["Max_Temp"] = cleaned_df[["Max Left Temp", "Max Right Temp"]].max(axis=1)

    # Drop Suspect_Flat_Sensor rows from fitting
    train_clean_mask = (cleaned_df["split"] == "train") & (cleaned_df["Suspect_Flat_Sensor"] == 0)
    n_train_clean = int(train_clean_mask.sum())
    log.info("Clean training rows (excluding flat sensor): %d (excluded %d)",
             n_train_clean, n_train - n_train_clean)

    # Baseline medians recomputed from clean train rows only
    medians = compute_baseline_medians(cleaned_df, train_clean_mask)
    (models_out / "baseline_medians_noflat.json").write_text(json.dumps(medians, indent=2), encoding="utf-8")
    log.info("Saved %s", models_out / "baseline_medians_noflat.json")

    # Feature engineering
    features_df = build_features(cleaned_df, medians)

    # One-hot encode while preserving metadata columns (matching original features_unscaled.csv)
    saved_device = features_df["DeviceID"].copy()
    saved_rake_group = features_df["Rake_Group"].copy()
    ohe_cols = ["Rake_Group", "Train Dir", "DeviceID"]
    encoded = pd.get_dummies(features_df, columns=ohe_cols, drop_first=False, dtype=int)
    encoded.insert(2, "DeviceID", saved_device)
    encoded.insert(3, "Rake_Group", saved_rake_group)

    features_unscaled_path = out_dir / "features_unscaled.csv"
    encoded.to_csv(features_unscaled_path, index=False)
    log.info("Saved %s", features_unscaled_path)

    # Update train_clean_mask to match encoded
    train_clean_mask = (encoded["split"] == "train") & (encoded["Suspect_Flat_Sensor"] == 0)

    feat_cols = [c for c in encoded.columns if c not in {
        "row_id", "DeviceID", "Time", "Train Dir", "Rake Type", "Rake_Group",
        "Train No", "Train Name", "Remarks", "split",
    }]
    (models_out / "feature_columns.json").write_text(json.dumps(feat_cols, indent=2), encoding="utf-8")
    log.info("Saved %s (%d features)", models_out / "feature_columns.json", len(feat_cols))

    # Scaler fit on clean train rows only
    scaler = MinMaxScaler()
    scaler.fit(encoded.loc[train_clean_mask, CONTINUOUS_COLS])
    joblib.dump(scaler, models_out / "scaler_noflat.joblib")
    log.info("Saved %s", models_out / "scaler_noflat.joblib")

    # Scale dataset
    scaled_df = scale(encoded.copy(), scaler)
    features_scaled_path = out_dir / "features.csv"
    scaled_df.to_csv(features_scaled_path, index=False)
    log.info("Saved %s", features_scaled_path)

    X_train_clean = scaled_df.loc[train_clean_mask, feat_cols].values.astype(np.float32)
    X_all = scaled_df[feat_cols].values.astype(np.float32)

    # Train Isolation Forest
    log.info("Training Isolation Forest (n_estimators=300, random_state=42)...")
    clf = IsolationForest(n_estimators=300, random_state=SEED)
    clf.fit(X_train_clean)
    joblib.dump(clf, models_out / "isolation_forest_noflat.joblib")
    log.info("Saved %s", models_out / "isolation_forest_noflat.joblib")

    # Train Autoencoder with chronological 85/15 validation split
    log.info("Training Autoencoder...")
    train_clean_df = scaled_df[train_clean_mask].sort_values("Time").reset_index(drop=True)
    val_split = int(len(train_clean_df) * 0.85)
    X_fit = train_clean_df.iloc[:val_split][feat_cols].values.astype(np.float32)
    X_val = train_clean_df.iloc[val_split:][feat_cols].values.astype(np.float32)

    ae = build_autoencoder(len(feat_cols))
    es = callbacks.EarlyStopping(patience=20, restore_best_weights=True, monitor="val_loss")
    ae.fit(
        X_fit, X_fit,
        validation_data=(X_val, X_val),
        epochs=300, batch_size=32,
        callbacks=[es],
        verbose=0,
    )
    ae.save(models_out / "autoencoder_noflat.keras")
    log.info("Saved %s", models_out / "autoencoder_noflat.keras")

    # Threshold computation from clean train scores
    if_scores_all = -clf.score_samples(X_all)
    if_scores_train_clean = if_scores_all[train_clean_mask.values]
    if_watch = float(np.percentile(if_scores_train_clean, 95))
    if_alert = float(np.percentile(if_scores_train_clean, 99))

    recon_all = ae(X_all, training=False).numpy()
    ae_scores_all = np.mean((X_all - recon_all) ** 2, axis=1)
    ae_scores_train_clean = ae_scores_all[train_clean_mask.values]
    ae_watch = float(np.percentile(ae_scores_train_clean, 95))
    ae_alert = float(np.percentile(ae_scores_train_clean, 99))

    thresholds = {
        "isolation_forest": {"watch": if_watch, "alert": if_alert},
        "autoencoder": {"watch": ae_watch, "alert": ae_alert},
    }
    (models_out / "thresholds_noflat.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    log.info("Saved %s", models_out / "thresholds_noflat.json")

    # ECDF Health Index over clean train scores
    sorted_ae_clean = np.sort(ae_scores_train_clean)
    sorted_if_clean = np.sort(if_scores_train_clean)
    ae_ecdf = np.searchsorted(sorted_ae_clean, ae_scores_all, side="right") / len(sorted_ae_clean)
    if_ecdf = np.searchsorted(sorted_if_clean, if_scores_all, side="right") / len(sorted_if_clean)
    ae_health = np.round(100.0 * (1.0 - ae_ecdf), 2)
    if_health = np.round(100.0 * (1.0 - if_ecdf), 2)

    # Save config.json
    gate_val = 5.0
    static_map = {
        "ICF": 80.0, "LHB": 80.0, "VANDEBHARAT": 80.0, "ENGINE": 80.0, "UNKNOWN": 80.0,
        "BCN_FAMILY": 90.0, "FREIGHT_OTHER": 90.0,
    }
    config = {
        "project": "PredictiveOps",
        "version": "2.1.0",
        "primary_models": {
            "isolation_forest": "models/isolation_forest_noflat.joblib",
            "autoencoder": "models/autoencoder_noflat.keras",
            "scaler": "models/scaler_noflat.joblib",
            "baseline_medians": "models/baseline_medians_noflat.json",
        },
        "feature_columns_path": "models/feature_columns.json",
        "thresholds": thresholds,
        "gating": {
            "feature": "Temp_Resid_Rake",
            "gate_value_degC": gate_val,
            "condition": "Temp_Resid_Rake >= 5.0",
        },
        "static_baselines": {
            "passenger_engine_unknown_degC": 80.0,
            "freight_degC": 90.0,
            "rake_group_mapping": static_map,
        },
        "train_test_split": {
            "cutoff_timestamp": cutoff_time,
            "train_ratio": 0.8,
            "train_rows": n_train,
            "test_rows": n_test,
        },
    }
    (models_out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    log.info("Saved %s", models_out / "config.json")

    # Gated Tiers and scores dataframe
    temp_resid = features_df["Temp_Resid_Rake"].values
    if_tier = np.where((if_scores_all > if_alert) & (temp_resid >= gate_val), "Alert",
              np.where((if_scores_all >= if_watch) & (temp_resid >= gate_val), "Watch", "Normal"))
    ae_tier = np.where((ae_scores_all > ae_alert) & (temp_resid >= gate_val), "Alert",
              np.where((ae_scores_all >= ae_watch) & (temp_resid >= gate_val), "Watch", "Normal"))

    scores_df = pd.DataFrame({
        "row_id": features_df["row_id"],
        "Time": features_df["Time"],
        "DeviceID": features_df["DeviceID"],
        "Rake_Group": features_df["Rake_Group"],
        "split": features_df["split"],
        "if_score": if_scores_all,
        "if_health": if_health,
        "if_tier": if_tier,
        "ae_score": ae_scores_all,
        "ae_health": ae_health,
        "ae_tier": ae_tier,
    })
    scores_df.to_csv(out_dir / "scores.csv", index=False)
    scores_df.to_csv(out_dir / "scores_v3.csv", index=False)
    log.info("Saved %s and scores_v3.csv", out_dir / "scores.csv")

    # Evaluate clean test false alarm rates
    test_mask = (features_df["split"] == "test").values
    ae_test_w_gated = int(((ae_scores_all[test_mask] >= ae_watch) & (temp_resid[test_mask] >= gate_val)).sum())
    ae_test_a_gated = int(((ae_scores_all[test_mask] > ae_alert) & (temp_resid[test_mask] >= gate_val)).sum())
    if_test_w_gated = int(((if_scores_all[test_mask] >= if_watch) & (temp_resid[test_mask] >= gate_val)).sum())
    if_test_a_gated = int(((if_scores_all[test_mask] > if_alert) & (temp_resid[test_mask] >= gate_val)).sum())

    def _ci_dict(k, n):
        low, high = wilson_interval(k, n)
        r = round(k / n, 4) if n > 0 else 0.0
        rule_of_three = round(3.0 / n, 4) if k == 0 and n > 0 else None
        return {
            "count": int(k),
            "total": int(n),
            "rate": r,
            "percentage": round(r * 100.0, 2),
            "wilson_95_ci_percent": [low, high],
            "zero_event_upper_bound_3_over_n": rule_of_three,
        }

    test_metrics = {
        "autoencoder_gated_watch": _ci_dict(ae_test_w_gated, n_test),
        "autoencoder_gated_alert": _ci_dict(ae_test_a_gated, n_test),
        "isolation_forest_gated_watch": _ci_dict(if_test_w_gated, n_test),
        "isolation_forest_gated_alert": _ci_dict(if_test_a_gated, n_test),
    }

    # 480-trial Counterfactual Injection Sweep
    log.info("Running 480-trial counterfactual injection sweep (seed 42)...")
    dev_gaps = compute_device_gaps(encoded[encoded["split"] == "test"])
    sweep_df, trial_details = run_sweep(
        df=encoded,
        feat_cols=feat_cols,
        thresholds=thresholds,
        medians=medians,
        scaler=scaler,
        if_model=clf,
        ae_model=ae,
        dev_gaps=dev_gaps,
        magnitudes=[10.0, 20.0, 30.0, 40.0],
        lengths=[10, 20, 30],
        trials_per_combo=40,
    )
    sweep_csv_path = out_dir / "injection_results_v4.csv"
    sweep_df.to_csv(sweep_csv_path, index=False)
    log.info("Saved %s (%d trials)", sweep_csv_path, len(sweep_df))

    # Overall sweep metrics
    n_trials = len(sweep_df)
    ae_alert_hits = (sweep_df["ae_gated_alert_pass"] != "never").sum()
    if_alert_hits = (sweep_df["if_gated_alert_pass"] != "never").sum()
    static_hits = (sweep_df["static_pass"] != "never").sum()

    # Median injected rise at first alert
    ae_alert_trials = sweep_df[sweep_df["ae_gated_alert_pass"] != "never"]
    ae_rises = ae_alert_trials.apply(
        lambda r: (float(r["ramp_magnitude_degC"]) * int(r["ae_gated_alert_pass"]) / (int(r["ramp_length_passes"]) - 1)),
        axis=1
    )
    if_alert_trials = sweep_df[sweep_df["if_gated_alert_pass"] != "never"]
    if_rises = if_alert_trials.apply(
        lambda r: (float(r["ramp_magnitude_degC"]) * int(r["if_gated_alert_pass"]) / (int(r["ramp_length_passes"]) - 1)),
        axis=1
    )
    static_alert_trials = sweep_df[sweep_df["static_pass"] != "never"]
    stat_rises = static_alert_trials["static_rise_degC"].astype(float)

    by_mag = {}
    for mag in [10.0, 20.0, 30.0, 40.0]:
        sub_mag = sweep_df[sweep_df["ramp_magnitude_degC"] == mag]
        n_m = len(sub_mag)
        ae_m_hits = (sub_mag["ae_gated_alert_pass"] != "never").sum()
        if_m_hits = (sub_mag["if_gated_alert_pass"] != "never").sum()
        st_m_hits = (sub_mag["static_pass"] != "never").sum()

        ae_m_trials = sub_mag[sub_mag["ae_gated_alert_pass"] != "never"]
        ae_m_rises = ae_m_trials.apply(
            lambda r: (float(r["ramp_magnitude_degC"]) * int(r["ae_gated_alert_pass"]) / (int(r["ramp_length_passes"]) - 1)),
            axis=1
        )
        if_m_trials = sub_mag[sub_mag["if_gated_alert_pass"] != "never"]
        if_m_rises = if_m_trials.apply(
            lambda r: (float(r["ramp_magnitude_degC"]) * int(r["if_gated_alert_pass"]) / (int(r["ramp_length_passes"]) - 1)),
            axis=1
        )
        st_m_trials = sub_mag[sub_mag["static_pass"] != "never"]
        st_m_rises = st_m_trials["static_rise_degC"].astype(float)

        by_mag[str(int(mag))] = {
            "n_trials": n_m,
            "autoencoder": {
                "detected_trials": int(ae_m_hits),
                "detection_rate": round(float(ae_m_hits / n_m), 4) if n_m > 0 else 0.0,
                "median_rise_degC": round(float(ae_m_rises.median()), 2) if len(ae_m_rises) > 0 else None,
            },
            "isolation_forest": {
                "detected_trials": int(if_m_hits),
                "detection_rate": round(float(if_m_hits / n_m), 4) if n_m > 0 else 0.0,
                "median_rise_degC": round(float(if_m_rises.median()), 2) if len(if_m_rises) > 0 else None,
            },
            "static_rule": {
                "detected_trials": int(st_m_hits),
                "detection_rate": round(float(st_m_hits / n_m), 4) if n_m > 0 else 0.0,
                "median_rise_degC": round(float(st_m_rises.median()), 2) if len(st_m_rises) > 0 else None,
            },
        }

    sweep_metrics = {
        "n_trials": n_trials,
        "autoencoder_gated_alert_detection": _ci_dict(ae_alert_hits, n_trials),
        "isolation_forest_gated_alert_detection": _ci_dict(if_alert_hits, n_trials),
        "static_rule_detection": _ci_dict(static_hits, n_trials),
        "median_injected_rise_at_first_alert_degC": {
            "autoencoder": round(float(ae_rises.median()), 2) if len(ae_rises) > 0 else None,
            "isolation_forest": round(float(if_rises.median()), 2) if len(if_rises) > 0 else None,
            "static_rule": round(float(stat_rises.median()), 2) if len(stat_rises) > 0 else None,
        },
        "by_ramp_magnitude": by_mag,
    }

    results = {
        "mode": "retrain",
        "dataset": {
            "total_passes": n_total,
            "train_passes": n_train,
            "test_passes": n_test,
            "clean_train_passes": n_train_clean,
            "cutoff_timestamp": cutoff_time,
        },
        "clean_test_false_alarms": test_metrics,
        "counterfactual_sweep_detection": sweep_metrics,
    }

    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Saved %s", res_path)

    # Promotion to live models/ and data/processed/ if --promote is set
    if promote:
        log.info("── PROMOTING ARTIFACTS TO models/ and data/processed/ ──")
        live_models = ROOT / "models"
        live_processed = ROOT / "data" / "processed"
        live_models.mkdir(exist_ok=True)
        live_processed.mkdir(exist_ok=True)

        for f in models_out.iterdir():
            if f.is_file():
                dest = live_models / f.name
                shutil.copy2(f, dest)
                log.info("Promoted %s -> %s", f.name, dest)

        for fname in ["features_unscaled.csv", "features.csv", "scores.csv", "scores_v3.csv", "injection_results_v4.csv"]:
            src = out_dir / fname
            if src.exists():
                dest = live_processed / fname
                shutil.copy2(src, dest)
                log.info("Promoted %s -> %s", fname, dest)

    return results


# ── CLI Interface ────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="PredictiveOps Re-runnable Pipeline")
    parser.add_argument("--input", nargs="+", required=True, help="One or more Excel files (.xlsx) with sheet 'in'")
    parser.add_argument("--out-dir", required=True, help="Output directory (e.g. runs/<name>)")
    parser.add_argument("--mode", choices=["retrain", "frozen_eval"], required=True, help="Pipeline mode")
    parser.add_argument("--promote", action="store_true", default=False, help="Promote models and processed data to models/ and data/processed/")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    combined = load_and_combine_inputs(args.input)

    if args.mode == "frozen_eval":
        results = run_frozen_eval(combined, out_dir)
        print("\n" + "=" * 65)
        print("FROZEN EVALUATION COMPLETE")
        print("=" * 65)
        print(f"Total passes evaluated : {results['n_passes']}")
        print(f"Date range             : {results['date_range']['start']} to {results['date_range']['end']}")
        print(f"AE Gated Alert         : {results['events']['autoencoder_gated_alert']['count']}/{results['n_passes']} ({results['events']['autoencoder_gated_alert']['percentage']}%)")
        print(f"IF Gated Alert         : {results['events']['isolation_forest_gated_alert']['count']}/{results['n_passes']} ({results['events']['isolation_forest_gated_alert']['percentage']}%)")
        print(f"Results JSON           : {out_dir / 'results.json'}")
    else:
        results = run_retrain(combined, out_dir, promote=args.promote)
        print("\n" + "=" * 65)
        print("RETRAINING PIPELINE COMPLETE")
        print("=" * 65)
        ds = results["dataset"]
        print(f"Total passes           : {ds['total_passes']} ({ds['train_passes']} train, {ds['test_passes']} test)")
        fa = results["clean_test_false_alarms"]
        print(f"AE Gated Watch/Alert   : {fa['autoencoder_gated_watch']['count']}/{ds['test_passes']} ({fa['autoencoder_gated_watch']['percentage']}%) Watch, {fa['autoencoder_gated_alert']['count']}/{ds['test_passes']} ({fa['autoencoder_gated_alert']['percentage']}%) Alert")
        print(f"IF Gated Watch/Alert   : {fa['isolation_forest_gated_watch']['count']}/{ds['test_passes']} ({fa['isolation_forest_gated_watch']['percentage']}%) Watch, {fa['isolation_forest_gated_alert']['count']}/{ds['test_passes']} ({fa['isolation_forest_gated_alert']['percentage']}%) Alert")
        sw = results["counterfactual_sweep_detection"]
        print(f"Sweep Detection Rate   : AE {sw['autoencoder_gated_alert_detection']['percentage']}% (95% CI: {sw['autoencoder_gated_alert_detection']['wilson_95_ci_percent']}%), IF {sw['isolation_forest_gated_alert_detection']['percentage']}% (95% CI: {sw['isolation_forest_gated_alert_detection']['wilson_95_ci_percent']}%)")
        print(f"Median Rise at Alert   : AE {sw['median_injected_rise_at_first_alert_degC']['autoencoder']}°C, IF {sw['median_injected_rise_at_first_alert_degC']['isolation_forest']}°C, Static {sw['median_injected_rise_at_first_alert_degC']['static_rule']}°C")
        print(f"Results JSON           : {out_dir / 'results.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
