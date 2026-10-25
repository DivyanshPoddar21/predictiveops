#!/usr/bin/env python3
"""
train_noflat.py – Retrain models excluding Suspect_Flat_Sensor == 1 rows.

Excludes rows with Suspect_Flat_Sensor == 1 from:
  (a) baseline medians calculation
  (b) scaler fit
  (c) Isolation Forest and Autoencoder training
  (d) threshold computation

Saves:
  - models/baseline_medians_noflat.json
  - models/scaler_noflat.joblib
  - models/isolation_forest_noflat.joblib
  - models/autoencoder_noflat.keras
  - models/thresholds_noflat.json
  - data/processed/scores_v3.csv (scoring all rows with original & noflat models)
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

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
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import CONTINUOUS_COLS, compute_baseline_medians, build_features, scale  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("train_noflat")
logging.getLogger("preprocessing").setLevel(logging.WARNING)


def build_autoencoder(n_features: int) -> keras.Model:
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


def main() -> int:
    try:
        log.info("── Training Flat-Sensor Robustness Variant (_noflat) ──")
        models_dir = ROOT / "models"
        feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))

        # Load raw unscaled features
        df_unscaled = pd.read_csv(ROOT / "data" / "processed" / "features_unscaled.csv")
        df_unscaled["Time"] = pd.to_datetime(df_unscaled["Time"])

        # Train clean mask (train split AND Suspect_Flat_Sensor == 0)
        train_clean_mask = (df_unscaled["split"] == "train") & (df_unscaled["Suspect_Flat_Sensor"] == 0)
        log.info("Total train rows: %d, Clean train rows (excluding flat sensors): %d, Excluded: %d",
                 (df_unscaled["split"] == "train").sum(), train_clean_mask.sum(),
                 ((df_unscaled["split"] == "train") & (df_unscaled["Suspect_Flat_Sensor"] == 1)).sum())

        # (a) Baseline medians excluding flat sensor rows
        medians_noflat = compute_baseline_medians(df_unscaled, train_clean_mask)
        (models_dir / "baseline_medians_noflat.json").write_text(
            json.dumps(medians_noflat, indent=2), encoding="utf-8"
        )
        log.info("Saved models/baseline_medians_noflat.json (global median: %.3f)", medians_noflat["global"])

        # Recompute features with medians_noflat
        df_clean = df_unscaled.copy()
        df_clean = build_features(df_clean, medians_noflat)

        # (b) Scaler fit on train clean rows only
        scaler_noflat = MinMaxScaler()
        scaler_noflat.fit(df_clean.loc[train_clean_mask, CONTINUOUS_COLS])
        joblib.dump(scaler_noflat, models_dir / "scaler_noflat.joblib")
        log.info("Saved models/scaler_noflat.joblib fitted on %d clean train rows", train_clean_mask.sum())

        # Scale full dataset for model inputs (all rows preserved for scoring)
        df_scaled = scale(df_clean.copy(), scaler_noflat)
        X_train_clean = df_scaled.loc[train_clean_mask, feat_cols].values.astype(np.float32)
        X_all = df_scaled[feat_cols].values.astype(np.float32)

        # (c1) Isolation Forest trained on clean train rows only
        log.info("Training Isolation Forest on clean train rows...")
        clf_noflat = IsolationForest(n_estimators=300, random_state=SEED)
        clf_noflat.fit(X_train_clean)
        joblib.dump(clf_noflat, models_dir / "isolation_forest_noflat.joblib")
        log.info("Saved models/isolation_forest_noflat.joblib")

        # (c2) Autoencoder trained on clean train rows only (last 15% by time as val)
        log.info("Training Autoencoder on clean train rows...")
        train_clean_df = df_scaled[train_clean_mask].sort_values("Time").reset_index(drop=True)
        val_split = int(len(train_clean_df) * 0.85)
        train_fit = train_clean_df.iloc[:val_split]
        train_val = train_clean_df.iloc[val_split:]

        X_fit = train_fit[feat_cols].values.astype(np.float32)
        X_val = train_val[feat_cols].values.astype(np.float32)
        log.info("AE clean train fit: %d rows, val: %d rows", len(X_fit), len(X_val))

        ae_noflat = build_autoencoder(len(feat_cols))
        es = callbacks.EarlyStopping(patience=20, restore_best_weights=True, monitor="val_loss")
        history = ae_noflat.fit(
            X_fit, X_fit,
            validation_data=(X_val, X_val),
            epochs=300, batch_size=32,
            callbacks=[es],
            verbose=0,
        )
        ae_noflat.save(models_dir / "autoencoder_noflat.keras")
        log.info("Saved models/autoencoder_noflat.keras (%d epochs, val_loss=%.6f)",
                 len(history.history["loss"]), history.history["val_loss"][-1])

        # (d) Threshold computation from clean train scores only
        if_scores_all = -clf_noflat.score_samples(X_all)
        if_scores_train_clean = if_scores_all[train_clean_mask.values]
        if_w_noflat = float(np.percentile(if_scores_train_clean, 95))
        if_a_noflat = float(np.percentile(if_scores_train_clean, 99))

        recon_all = ae_noflat(X_all, training=False).numpy()
        ae_scores_all = np.mean((X_all - recon_all) ** 2, axis=1)
        ae_scores_train_clean = ae_scores_all[train_clean_mask.values]
        ae_w_noflat = float(np.percentile(ae_scores_train_clean, 95))
        ae_a_noflat = float(np.percentile(ae_scores_train_clean, 99))

        thresholds_noflat = {
            "isolation_forest": {"watch": if_w_noflat, "alert": if_a_noflat},
            "autoencoder": {"watch": ae_w_noflat, "alert": ae_a_noflat},
        }
        (models_dir / "thresholds_noflat.json").write_text(
            json.dumps(thresholds_noflat, indent=2), encoding="utf-8"
        )
        log.info("Saved models/thresholds_noflat.json:")
        log.info("  IF noflat: watch(P95)=%.6f, alert(P99)=%.6f", if_w_noflat, if_a_noflat)
        log.info("  AE noflat: watch(P95)=%.6f, alert(P99)=%.6f", ae_w_noflat, ae_a_noflat)

        # Compute ECDF health index and tiers for noflat variant across all rows
        def get_health_and_tier(scores_all, scores_clean, watch_thr, alert_thr):
            sorted_clean = np.sort(scores_clean)
            ecdf = np.searchsorted(sorted_clean, scores_all, side="right") / len(sorted_clean)
            health = 100.0 * (1.0 - ecdf)
            tier = np.where(scores_all > alert_thr, "Alert",
                   np.where(scores_all >= watch_thr, "Watch", "Normal"))
            return health, tier

        if_health_noflat, if_tier_noflat = get_health_and_tier(
            if_scores_all, if_scores_train_clean, if_w_noflat, if_a_noflat
        )
        ae_health_noflat, ae_tier_noflat = get_health_and_tier(
            ae_scores_all, ae_scores_train_clean, ae_w_noflat, ae_a_noflat
        )

        # Load original scores to create combined scores_v3.csv
        orig_scores = pd.read_csv(ROOT / "data" / "processed" / "scores.csv")
        scores_v3 = orig_scores.copy()
        scores_v3["if_score_noflat"] = if_scores_all
        scores_v3["if_health_noflat"] = if_health_noflat
        scores_v3["if_tier_noflat"] = if_tier_noflat
        scores_v3["ae_score_noflat"] = ae_scores_all
        scores_v3["ae_health_noflat"] = ae_health_noflat
        scores_v3["ae_tier_noflat"] = ae_tier_noflat

        scores_v3_path = ROOT / "data" / "processed" / "scores_v3.csv"
        scores_v3.to_csv(scores_v3_path, index=False)
        log.info("Saved %s (%d rows x %d cols)", scores_v3_path.name, len(scores_v3), len(scores_v3.columns))

        # Check clean test tier counts
        test_mask = scores_v3["split"] == "test"
        print("\nOriginal vs NoFlat Test Split Tier Counts (N=120):")
        print("  IF Original:", scores_v3.loc[test_mask, "if_tier"].value_counts().to_dict())
        print("  IF NoFlat:  ", scores_v3.loc[test_mask, "if_tier_noflat"].value_counts().to_dict())
        print("  AE Original:", scores_v3.loc[test_mask, "ae_tier"].value_counts().to_dict())
        print("  AE NoFlat:  ", scores_v3.loc[test_mask, "ae_tier_noflat"].value_counts().to_dict())

        return 0

    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
