#!/usr/bin/env python3
"""
train_models.py – PredictiveOps Phase 3A: Anomaly Models & Health Index.

Trains:
  - Isolation Forest (sklearn)
  - Autoencoder (Keras / TensorFlow)

Produces:
  - models/isolation_forest.joblib
  - models/autoencoder.keras
  - models/thresholds.json
  - data/processed/scores.csv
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
from scipy import stats as sp_stats
from sklearn.ensemble import IsolationForest

# Seed everything before TF import
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf                       # noqa: E402
tf.random.set_seed(SEED)
from tensorflow import keras                   # noqa: E402
from tensorflow.keras import layers, callbacks # noqa: E402
keras.utils.set_random_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"
FEATURE_COLS_JSON = ROOT / "models" / "feature_columns.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("train_models")


# ── data loading ─────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(FEATURES_CSV)
    feat_cols = json.loads(FEATURE_COLS_JSON.read_text(encoding="utf-8"))
    train = df[df["split"] == "train"].copy()
    test  = df[df["split"] == "test"].copy()
    log.info("Loaded %d rows (%d train, %d test), %d feature columns",
             len(df), len(train), len(test), len(feat_cols))
    return df, train, test, feat_cols


# ── Isolation Forest ─────────────────────────────────────────────────────────

def train_isolation_forest(X_train: np.ndarray, X_all: np.ndarray):
    log.info("── Isolation Forest ──")
    clf = IsolationForest(n_estimators=300, random_state=SEED)
    clf.fit(X_train)
    scores = -clf.score_samples(X_all)  # higher = more anomalous
    log.info("IF scores: min=%.4f, max=%.4f, mean=%.4f", scores.min(), scores.max(), scores.mean())
    return clf, scores


# ── Autoencoder ──────────────────────────────────────────────────────────────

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


def train_autoencoder(train_df: pd.DataFrame, feat_cols: list[str], X_all: np.ndarray):
    log.info("── Autoencoder ──")
    # Validate on the last 15% (by time) of train rows
    train_sorted = train_df.sort_values("Time").reset_index(drop=True)
    n = len(train_sorted)
    val_split = int(n * 0.85)

    train_fit = train_sorted.iloc[:val_split]
    train_val = train_sorted.iloc[val_split:]

    X_fit = train_fit[feat_cols].values.astype(np.float32)
    X_val = train_val[feat_cols].values.astype(np.float32)
    log.info("AE fit: %d rows (time: %s -> %s), val: %d rows (time: %s -> %s)",
             len(X_fit), train_fit["Time"].min(), train_fit["Time"].max(),
             len(X_val), train_val["Time"].min(), train_val["Time"].max())

    model = build_autoencoder(len(feat_cols))
    es = callbacks.EarlyStopping(patience=20, restore_best_weights=True,
                                 monitor="val_loss")
    history = model.fit(
        X_fit, X_fit,
        validation_data=(X_val, X_val),
        epochs=300, batch_size=32,
        callbacks=[es],
        verbose=0,
    )
    epochs_run = len(history.history["loss"])
    final_train_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]
    log.info("AE finished: %d epochs, train_loss=%.6f, val_loss=%.6f",
             epochs_run, final_train_loss, final_val_loss)

    # Per-row reconstruction MSE
    recon = model.predict(X_all, verbose=0)
    scores = np.mean((X_all - recon) ** 2, axis=1)
    log.info("AE scores: min=%.6f, max=%.6f, mean=%.6f", scores.min(), scores.max(), scores.mean())
    return model, scores, epochs_run, final_train_loss, final_val_loss


# ── Health Index & thresholds ────────────────────────────────────────────────

def compute_health(scores_all: np.ndarray, scores_train: np.ndarray, label: str):
    """Return (health, tier, watch_thr, alert_thr) arrays and thresholds."""
    watch_thr = float(np.percentile(scores_train, 95))
    alert_thr = float(np.percentile(scores_train, 99))
    log.info("%s thresholds: watch(P95)=%.6f, alert(P99)=%.6f", label, watch_thr, alert_thr)

    # ECDF from train scores
    sorted_train = np.sort(scores_train)
    ecdf_vals = np.searchsorted(sorted_train, scores_all, side="right") / len(sorted_train)
    health = 100.0 * (1.0 - ecdf_vals)

    # Risk tier: "Normal" below watch, "Watch" between watch and alert, "Alert" above alert
    tier = np.where(scores_all > alert_thr, "Alert",
           np.where(scores_all >= watch_thr, "Watch", "Normal"))

    return health, tier, watch_thr, alert_thr


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    try:
        df, train_df, test_df, feat_cols = load_data()
        X_all   = df[feat_cols].values.astype(np.float32)
        X_train = train_df[feat_cols].values.astype(np.float32)
        n_train, n_test = len(train_df), len(test_df)

        # 1 – Isolation Forest
        if_model, if_scores = train_isolation_forest(X_train, X_all)

        # 2 – Autoencoder
        ae_model, ae_scores, ae_epochs, ae_train_loss, ae_val_loss = \
            train_autoencoder(train_df, feat_cols, X_all)

        # 3 – Health Index & tiers
        train_mask = (df["split"] == "train").values
        if_train_scores = if_scores[train_mask]
        ae_train_scores = ae_scores[train_mask]

        if_health, if_tier, if_watch, if_alert = compute_health(if_scores, if_train_scores, "IF")
        ae_health, ae_tier, ae_watch, ae_alert = compute_health(ae_scores, ae_train_scores, "AE")

        # 4 – Save models
        models_dir = ROOT / "models"
        models_dir.mkdir(exist_ok=True)
        joblib.dump(if_model, models_dir / "isolation_forest.joblib")
        ae_model.save(models_dir / "autoencoder.keras")
        thresholds = {
            "isolation_forest": {"watch": if_watch, "alert": if_alert},
            "autoencoder":      {"watch": ae_watch, "alert": ae_alert},
        }
        (models_dir / "thresholds.json").write_text(
            json.dumps(thresholds, indent=2), encoding="utf-8"
        )
        log.info("Saved models: isolation_forest.joblib, autoencoder.keras, thresholds.json")

        # 5 – scores.csv
        scores_df = pd.DataFrame({
            "row_id":     df["row_id"],
            "Time":       df["Time"],
            "DeviceID":   df["DeviceID"],
            "Rake_Group": df["Rake_Group"],
            "split":      df["split"],
            "if_score":   if_scores,
            "if_health":  if_health,
            "if_tier":    if_tier,
            "ae_score":   ae_scores,
            "ae_health":  ae_health,
            "ae_tier":    ae_tier,
        })
        scores_path = ROOT / "data" / "processed" / "scores.csv"
        scores_df.to_csv(scores_path, index=False)
        log.info("Saved %s (%d rows)", scores_path.name, len(scores_df))

        # Assertions
        assert len(scores_df) == len(df), f"Expected {len(df)} rows, got {len(scores_df)}"
        assert scores_df.isna().sum().sum() == 0, "scores.csv has NaN values"
        log.info("✓ scores.csv: %d rows, 0 NaN", len(scores_df))

        # ── PRINT RESULTS ────────────────────────────────────────────────
        print("\n" + "=" * 70)
        print("PHASE 3A RESULTS")
        print("=" * 70)

        print(f"\nTrain rows: {n_train} | Test rows: {n_test}")
        print(f"\nAutoencoder: {ae_epochs} epochs, final train_loss={ae_train_loss:.6f}, "
              f"val_loss={ae_val_loss:.6f}")

        # Tier counts per model × split
        for model_name, tier_col in [("Isolation Forest", "if_tier"), ("Autoencoder", "ae_tier")]:
            print(f"\n{model_name} tier counts:")
            for split_name in ["train", "test"]:
                sub = scores_df[scores_df["split"] == split_name]
                vc = sub[tier_col].value_counts().to_dict()
                print(f"  {split_name}: {vc}")

        # Spearman correlation on test
        test_scores = scores_df[scores_df["split"] == "test"]
        rho, pval = sp_stats.spearmanr(test_scores["if_score"], test_scores["ae_score"])
        print(f"\nSpearman(if_score, ae_score) on test: rho={rho:.4f}, p={pval:.2e}")

        # Top-10 test rows per model (need Rake Type and unscaled Max_Temp, Avg Speed)
        fu = pd.read_csv(ROOT / "data" / "processed" / "features_unscaled.csv")
        merged = test_scores.merge(
            fu[["row_id", "Rake Type", "Max_Temp", "Avg Speed"]],
            on="row_id", how="left",
        )

        for model_name, score_col, health_col, tier_col in [
            ("Isolation Forest", "if_score", "if_health", "if_tier"),
            ("Autoencoder", "ae_score", "ae_health", "ae_tier"),
        ]:
            top10 = merged.nlargest(10, score_col)
            print(f"\nTop-10 highest {model_name} scores (test):")
            print(top10[["row_id", "DeviceID", "Rake Type", "Max_Temp", "Avg Speed",
                         score_col, health_col, tier_col]].to_string(index=False))

        print("\n" + "=" * 70)
        return 0

    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
