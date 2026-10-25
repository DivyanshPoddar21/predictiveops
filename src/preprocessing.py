#!/usr/bin/env python3
"""
preprocessing.py – PredictiveOps Phase 2: Data Preprocessing & Feature Engineering.

Stages:
  1. Ingestion          – load raw Excel, parse Time, drop empties, sort, add row_id
  2. Rake grouping      – map Rake Type → Rake_Group
  3. Cleaning           – speed outliers, floor, suspect-flat-sensor flag
  4. Feature engineering – thermal metrics, cyclic hour, per-device lag/rolling, Temp_Resid_Rake
  5. Encoding & scaling  – one-hot, time-split MinMaxScaler, save artefacts
  6. Output & verify     – write CSVs, assert 583 rows / no NaN / no inf

Public API (importable):
  build_features(df, medians)  – stage 4, adds all engineered columns
  scale(df, scaler)            – apply a fitted MinMaxScaler to CONTINUOUS_COLS
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "050626_175011_train_summary.xlsx"
SHEET = "in"
EXPECTED_ROWS = 583

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("preprocessing")


# ── helpers ──────────────────────────────────────────────────────────────────

def _parse_time_column(series: pd.Series) -> pd.Series:
    """Parse mixed Excel-serial / string datetime column."""
    def _parse(x):
        if pd.isna(x):
            return pd.NaT
        if isinstance(x, (int, float)):
            return pd.to_datetime(x, unit="D", origin="1899-12-30")
        return pd.to_datetime(x)
    return series.apply(_parse)


# ── 1. Ingestion ─────────────────────────────────────────────────────────────

def ingest(path: Path = RAW_FILE) -> pd.DataFrame:
    log.info("── Stage 1: Ingestion ──")
    df = pd.read_excel(path, sheet_name=SHEET, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    log.info("Loaded %d rows × %d cols from %s", len(df), len(df.columns), path.name)
    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"

    # Parse Time
    df["Time"] = _parse_time_column(df["Time"])
    log.info("Time range: %s  →  %s", df["Time"].min(), df["Time"].max())

    # Drop empty columns
    drop_cols = ["Train No", "Train Name", "Remarks"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    log.info("Dropped columns: %s  →  %d cols remain", drop_cols, len(df.columns))

    # Sort
    df.sort_values(["DeviceID", "Time"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.insert(0, "row_id", range(len(df)))
    log.info("Sorted by DeviceID, Time. Added row_id 0–%d", len(df) - 1)
    return df


# ── 2. Rake grouping ────────────────────────────────────────────────────────

BCN_FAMILY = {"BCNA", "BCN", "BCNHL", "BOBSN", "BCNHL/BOBSN"}

KEEP_AS_IS = {"LHB", "ICF", "VANDEBHARAT", "ENGINE", "UNKNOWN"}

def _classify_rake(raw: str) -> str:
    raw = str(raw).strip().upper()
    if raw in KEEP_AS_IS:
        return raw
    # BCN family (handle slash-combined codes)
    parts = {p.strip() for p in raw.split("/")}
    if parts & BCN_FAMILY or raw in BCN_FAMILY:
        return "BCN_FAMILY"
    return "FREIGHT_OTHER"


def add_rake_group(df: pd.DataFrame) -> pd.DataFrame:
    log.info("── Stage 2: Rake Grouping ──")
    df["Rake_Group"] = df["Rake Type"].apply(_classify_rake)

    # Log the mapping
    mapping = df.groupby("Rake Type")["Rake_Group"].first().to_dict()
    log.info("Rake Type → Rake_Group mapping:")
    for raw, grp in sorted(mapping.items()):
        log.info("  %-20s → %s", raw, grp)

    vc = df["Rake_Group"].value_counts()
    log.info("Rake_Group value counts:\n%s", vc.to_string())
    return df


# ── 3. Cleaning ──────────────────────────────────────────────────────────────

SPEED_OUTLIER_THRESHOLD = 130

def clean(df: pd.DataFrame) -> pd.DataFrame:
    log.info("── Stage 3: Cleaning ──")

    # 3a. Speed outliers → replace with group median (from non-outlier rows)
    outlier_mask = df["Avg Speed"] > SPEED_OUTLIER_THRESHOLD
    group_medians = (
        df.loc[~outlier_mask]
        .groupby("Rake_Group")["Avg Speed"]
        .median()
    )
    df["Speed_Imputed"] = outlier_mask.astype(int)
    df.loc[outlier_mask, "Avg Speed"] = df.loc[outlier_mask, "Rake_Group"].map(group_medians)
    log.info("Speed outliers (>%d): %d rows imputed with Rake_Group median",
             SPEED_OUTLIER_THRESHOLD, outlier_mask.sum())

    # 3b. Floor speed
    df["Avg Speed"] = np.maximum(df["Avg Speed"], 0.5)
    log.info("Floored Avg Speed to minimum 0.5")

    # 3c. Suspect flat sensor flag
    left, right = df["Max Left Temp"], df["Max Right Temp"]
    suspect = (
        (np.abs(left - right) < 0.3) &
        left.between(34, 36) &
        right.between(34, 36)
    )
    df["Suspect_Flat_Sensor"] = suspect.astype(int)
    n_suspect = suspect.sum()
    log.info("Suspect_Flat_Sensor = 1: %d rows", n_suspect)
    if n_suspect:
        per_device = df.loc[suspect].groupby("DeviceID").size()
        log.info("  by DeviceID:\n%s", per_device.to_string())
    return df


# ── 4. Feature engineering (importable) ──────────────────────────────────────

def compute_baseline_medians(df: pd.DataFrame, train_mask: pd.Series) -> dict:
    """Compute Max_Temp medians for Temp_Resid_Rake from train-split rows.

    Returns a dict with keys:
      "pair"   -> {(DeviceID, Rake_Group): median}  (JSON-safe: "DeviceID||Rake_Group")
      "group"  -> {Rake_Group: median}
      "global" -> float
    """
    train = df.loc[train_mask]
    pair_med = train.groupby(["DeviceID", "Rake_Group"])["Max_Temp"].median()
    group_med = train.groupby("Rake_Group")["Max_Temp"].median()
    global_med = float(train["Max_Temp"].median())

    # JSON-serialisable format
    return {
        "pair": {f"{d}||{r}": float(v) for (d, r), v in pair_med.items()},
        "group": {str(k): float(v) for k, v in group_med.items()},
        "global": global_med,
    }


def _lookup_median(row, medians: dict) -> float:
    key = f"{row['DeviceID']}||{row['Rake_Group']}"
    if key in medians["pair"]:
        return medians["pair"][key]
    rg = str(row["Rake_Group"])
    if rg in medians["group"]:
        return medians["group"][rg]
    return medians["global"]


def build_features(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """Stage 4: add all engineered feature columns. Importable."""
    log.info("── Stage 4: Feature Engineering ──")

    if "Rake_Group" not in df.columns:
        df["Rake_Group"] = df["Rake Type"].apply(_classify_rake)

    df["Max_Temp"] = df[["Max Left Temp", "Max Right Temp"]].max(axis=1)
    df["Thermal_Load_Ratio"] = np.log1p(df["Max_Temp"] / df["Avg Speed"])
    df["Rel_Thermal_Divergence"] = df["Max Diff Temp"] / df["Max_Temp"]

    # Temp_Resid_Rake: Max_Temp minus baseline median for (DeviceID, Rake_Group)
    baseline = df.apply(lambda r: _lookup_median(r, medians), axis=1)
    df["Temp_Resid_Rake"] = df["Max_Temp"] - baseline
    log.info("Temp_Resid_Rake: mean=%.3f, std=%.3f", df["Temp_Resid_Rake"].mean(), df["Temp_Resid_Rake"].std())

    # Cyclic hour features
    hour_frac = df["Time"].dt.hour + df["Time"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24)

    # Per-device lag & rolling (ordered by Time)
    df.sort_values(["DeviceID", "Time"], inplace=True)
    df["Delta_Max_Temp"] = df.groupby("DeviceID")["Max_Temp"].diff().fillna(0)
    df["Roll5_Max_Temp"] = (
        df.groupby("DeviceID")["Max_Temp"]
        .transform(lambda s: s.rolling(5, min_periods=1).mean())
    )

    log.info("Added: Max_Temp, Thermal_Load_Ratio, Rel_Thermal_Divergence, Temp_Resid_Rake, "
             "hour_sin, hour_cos, Delta_Max_Temp, Roll5_Max_Temp")
    return df


# ── 5. Encoding & Scaling ───────────────────────────────────────────────────

CONTINUOUS_COLS = [
    "Coach Count", "Axle Count",
    "Max Right Temp", "Max Left Temp", "Max Diff Temp", "Avg Speed",
    "Max_Temp", "Thermal_Load_Ratio", "Rel_Thermal_Divergence",
    "Temp_Resid_Rake",
    "Delta_Max_Temp", "Roll5_Max_Temp",
]

META_COLS = ["row_id", "Time", "DeviceID", "Rake Type", "Rake_Group", "split"]


def scale(df: pd.DataFrame, scaler: MinMaxScaler) -> pd.DataFrame:
    """Apply a fitted MinMaxScaler to CONTINUOUS_COLS. Importable."""
    df[CONTINUOUS_COLS] = scaler.transform(df[CONTINUOUS_COLS])
    return df


def encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    log.info("── Stage 5: Encoding & Scaling ──")

    # Preserve metadata copies before one-hot encoding consumes the originals
    saved_device = df["DeviceID"].copy()
    saved_rake_group = df["Rake_Group"].copy()

    # One-hot encode
    ohe_cols = ["Rake_Group", "Train Dir", "DeviceID"]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)

    # Re-insert metadata columns
    df.insert(2, "DeviceID", saved_device)
    df.insert(3, "Rake_Group", saved_rake_group)
    log.info("One-hot encoded: %s  →  %d total columns (metadata preserved)", ohe_cols, len(df.columns))

    # Time-based train/test split (80 / 20 by time range)
    t_min, t_max = df["Time"].min(), df["Time"].max()
    cutoff = t_min + 0.8 * (t_max - t_min)
    df["split"] = np.where(df["Time"] <= cutoff, "train", "test")
    n_train = (df["split"] == "train").sum()
    n_test = (df["split"] == "test").sum()
    log.info("Time-split cutoff: %s", cutoff)
    log.info("Train rows: %d | Test rows: %d", n_train, n_test)

    # Save unscaled features first (before scaling)
    _save_unscaled(df)

    # Fit scaler on train rows only
    train_mask = df["split"] == "train"
    scaler = MinMaxScaler()
    scaler.fit(df.loc[train_mask, CONTINUOUS_COLS])
    df = scale(df, scaler)
    log.info("MinMaxScaler fitted on %d train rows, applied to all %d rows",
             train_mask.sum(), len(df))

    # Determine model-input feature columns (exclude meta)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    log.info("Model feature columns (%d): %s", len(feature_cols), feature_cols)

    # Save artefacts
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(scaler, models_dir / "scaler.joblib")
    (models_dir / "feature_columns.json").write_text(
        json.dumps(feature_cols, indent=2), encoding="utf-8"
    )
    log.info("Saved models/scaler.joblib and models/feature_columns.json")

    return df


def _save_unscaled(df: pd.DataFrame) -> None:
    """Save the unscaled feature CSV (called before scaling is applied)."""
    out = ROOT / "data" / "processed" / "features_unscaled.csv"
    df.to_csv(out, index=False)
    log.info("Saved %s (%d rows)", out.name, len(df))


# ── 6. Output & Verification ────────────────────────────────────────────────

def save_and_verify(df: pd.DataFrame) -> None:
    log.info("── Stage 6: Output & Verification ──")

    out_scaled = ROOT / "data" / "processed" / "features.csv"
    df.to_csv(out_scaled, index=False)
    log.info("Saved %s (%d rows)", out_scaled.name, len(df))

    # Verify both files
    for label, path in [("unscaled", ROOT / "data" / "processed" / "features_unscaled.csv"),
                        ("scaled", out_scaled)]:
        check = pd.read_csv(path)
        assert len(check) == EXPECTED_ROWS, f"{label}: expected {EXPECTED_ROWS} rows, got {len(check)}"
        nan_count = check.isna().sum().sum()
        assert nan_count == 0, f"{label}: found {nan_count} NaN values"
        numeric = check.select_dtypes(include=[np.number])
        inf_count = np.isinf(numeric.values).sum()
        assert inf_count == 0, f"{label}: found {inf_count} inf values"
        log.info("✓ %s – %d rows, 0 NaN, 0 inf", label, len(check))

    # Summary
    print("\n" + "=" * 70)
    print(f"Final shape: {df.shape}")
    print(f"\nColumns ({len(df.columns)}):")
    for c in df.columns:
        print(f"  {c}")

    # Engineered-feature describe
    eng_feats = [
        "Max_Temp", "Thermal_Load_Ratio", "Rel_Thermal_Divergence",
        "Temp_Resid_Rake",
        "hour_sin", "hour_cos", "Delta_Max_Temp", "Roll5_Max_Temp",
    ]
    present = [c for c in eng_feats if c in df.columns]
    if present:
        print(f"\nEngineered feature statistics (scaled):")
        print(df[present].describe().to_string())

    # Flag counts
    for flag in ("Speed_Imputed", "Suspect_Flat_Sensor"):
        if flag in df.columns:
            vc = df[flag].value_counts().to_dict()
            print(f"\n{flag} counts: {vc}")

    # Split counts
    if "split" in df.columns:
        print(f"\nTrain/test split: {df['split'].value_counts().to_dict()}")

    print("=" * 70)


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    try:
        df = ingest()
        df = add_rake_group(df)
        df = clean(df)

        # Compute baseline medians from train-split (need time-split first for medians)
        # We need Max_Temp before computing medians, so build basic features first
        df["Max_Temp"] = df[["Max Left Temp", "Max Right Temp"]].max(axis=1)

        # Determine train mask (same 80% time-range logic)
        t_min, t_max = df["Time"].min(), df["Time"].max()
        cutoff = t_min + 0.8 * (t_max - t_min)
        train_mask = df["Time"] <= cutoff

        medians = compute_baseline_medians(df, train_mask)
        log.info("Baseline medians computed: %d pair, %d group, global=%.3f",
                 len(medians["pair"]), len(medians["group"]), medians["global"])

        # Save baseline medians
        models_dir = ROOT / "models"
        models_dir.mkdir(exist_ok=True)
        (models_dir / "baseline_medians.json").write_text(
            json.dumps(medians, indent=2), encoding="utf-8"
        )
        log.info("Saved models/baseline_medians.json")

        # Drop temporary Max_Temp (build_features will recreate it)
        df.drop(columns=["Max_Temp"], inplace=True)

        df = build_features(df, medians)
        df = encode_and_scale(df)
        save_and_verify(df)
        log.info("Phase 2 preprocessing completed successfully.")
        return 0
    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
