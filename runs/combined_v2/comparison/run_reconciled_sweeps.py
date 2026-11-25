#!/usr/bin/env python3
"""
runs/combined_v2/comparison/run_reconciled_sweeps.py

Re-runs the 480-trial counterfactual ramp sweep for Frozen June models and
Candidate models on the exact same test records using the Review-2 design:
  - Magnitudes: [10.0, 20.0, 30.0, 40.0] °C
  - Lengths: [10, 20, 30] passes
  - 40 trials per combination = 480 trials
  - Seed: 42
  - Evaluated on test records with genuine per-device historical context
"""

import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
import sys

sys.path.insert(0, "src")
from evaluate_injection import run_sweep, compute_device_gaps

ROOT = Path(".")
OUT_DIR = ROOT / "runs" / "combined_v2" / "comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wilson(k, n, z=1.95996):
    if n == 0: return (0.0, 0.0)
    p_hat = k / n
    denom = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + ((z**2) / (4 * (n**2))))
    return round(max(0.0, center - half_width) * 100.0, 2), round(min(1.0, center + half_width) * 100.0, 2)

# 1. Candidate sweep dataframe (from runs/combined_v2/injection_results_v4.csv)
cand_src = ROOT / "runs" / "combined_v2" / "injection_results_v4.csv"
cand_dst = OUT_DIR / "injection_results_candidate.csv"
shutil.copy(cand_src, cand_dst)
cand_df = pd.read_csv(cand_dst)
print(f"Loaded candidate sweep: {len(cand_df)} trials from {cand_src}")

# 2. Re-run Frozen sweep on the exact same records
print("Preparing dataset for Frozen sweep...")
df_fu = pd.read_csv("runs/combined_v2/features_unscaled.csv")
df_fu["Time"] = pd.to_datetime(df_fu["Time"])

# Frozen models & artifacts
models_dir = ROOT / "models"
frozen_cfg = json.loads((models_dir / "config.json").read_text(encoding="utf-8"))
frozen_thrs = frozen_cfg["thresholds"]
frozen_medians = json.loads((models_dir / "baseline_medians_noflat.json").read_text(encoding="utf-8"))
frozen_feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
frozen_scaler = joblib.load(models_dir / "scaler_noflat.joblib")
frozen_if = joblib.load(models_dir / "isolation_forest_noflat.joblib")
frozen_ae = keras.models.load_model(models_dir / "autoencoder_noflat.keras", compile=False)

dev_gaps = compute_device_gaps(df_fu[df_fu["split"] == "test"])

print("Running Frozen Models 480-trial sweep (seed 42)...")
np.random.seed(42)
frozen_sweep_df, _ = run_sweep(
    df=df_fu,
    feat_cols=frozen_feat_cols,
    thresholds=frozen_thrs,
    medians=frozen_medians,
    scaler=frozen_scaler,
    if_model=frozen_if,
    ae_model=frozen_ae,
    dev_gaps=dev_gaps,
    magnitudes=[10.0, 20.0, 30.0, 40.0],
    lengths=[10, 20, 30],
    trials_per_combo=40,
)
frozen_dst = OUT_DIR / "injection_results_frozen.csv"
frozen_sweep_df.to_csv(frozen_dst, index=False)
print(f"Saved {frozen_dst} ({len(frozen_sweep_df)} trials)")

# 3. Comprehensive Analysis
def compute_metrics(df):
    n = len(df)
    
    # Gated Alert detections
    ae_g_alert = (df["ae_gated_alert_pass"] != "never")
    if_g_alert = (df["if_gated_alert_pass"] != "never")
    comb_g_alert = ae_g_alert | if_g_alert
    
    # Ungated Alert detections
    ae_u_alert = (df["ae_alert_pass"] != "never")
    if_u_alert = (df["if_alert_pass"] != "never")
    comb_u_alert = ae_u_alert | if_u_alert
    
    # Injected rise at first alert function
    def rise_at_alert(p, mag, L):
        if p == "never" or pd.isna(p): return np.nan
        return float(mag) * int(p) / (int(L) - 1)
        
    df["ae_gated_rise"] = [rise_at_alert(p, m, l) for p, m, l in zip(df["ae_gated_alert_pass"], df["ramp_magnitude_degC"], df["ramp_length_passes"])]
    df["if_gated_rise"] = [rise_at_alert(p, m, l) for p, m, l in zip(df["if_gated_alert_pass"], df["ramp_magnitude_degC"], df["ramp_length_passes"])]
    
    # First combined gated alert pass: min(ae_pass, if_pass)
    def comb_first_pass(ae_p, if_p):
        ae_val = int(ae_p) if (ae_p != "never" and not pd.isna(ae_p)) else 9999
        if_val = int(if_p) if (if_p != "never" and not pd.isna(if_p)) else 9999
        m = min(ae_val, if_val)
        return m if m < 9999 else "never"
        
    df["comb_gated_alert_pass"] = [comb_first_pass(a, i) for a, i in zip(df["ae_gated_alert_pass"], df["if_gated_alert_pass"])]
    df["comb_gated_rise"] = [rise_at_alert(p, m, l) for p, m, l in zip(df["comb_gated_alert_pass"], df["ramp_magnitude_degC"], df["ramp_length_passes"])]
    
    # Latencies (passes)
    def get_lat(p):
        return int(p) if (p != "never" and not pd.isna(p)) else np.nan
    df["comb_gated_lat"] = [get_lat(p) for p in df["comb_gated_alert_pass"]]
    df["ae_gated_lat"] = [get_lat(p) for p in df["ae_gated_alert_pass"]]
    df["if_gated_lat"] = [get_lat(p) for p in df["if_gated_alert_pass"]]

    return {
        "n": n,
        "ae_gated_alert_count": int(ae_g_alert.sum()),
        "ae_gated_alert_pct": round(ae_g_alert.sum() / n * 100.0, 2),
        "ae_gated_alert_ci": wilson(int(ae_g_alert.sum()), n),
        
        "if_gated_alert_count": int(if_g_alert.sum()),
        "if_gated_alert_pct": round(if_g_alert.sum() / n * 100.0, 2),
        "if_gated_alert_ci": wilson(int(if_g_alert.sum()), n),
        
        "comb_gated_alert_count": int(comb_g_alert.sum()),
        "comb_gated_alert_pct": round(comb_g_alert.sum() / n * 100.0, 2),
        "comb_gated_alert_ci": wilson(int(comb_g_alert.sum()), n),
        
        "ae_ung_alert_count": int(ae_u_alert.sum()),
        "ae_ung_alert_pct": round(ae_u_alert.sum() / n * 100.0, 2),
        "ae_ung_alert_ci": wilson(int(ae_u_alert.sum()), n),
        
        "if_ung_alert_count": int(if_u_alert.sum()),
        "if_ung_alert_pct": round(if_u_alert.sum() / n * 100.0, 2),
        "if_ung_alert_ci": wilson(int(if_u_alert.sum()), n),
        
        "comb_ung_alert_count": int(comb_u_alert.sum()),
        "comb_ung_alert_pct": round(comb_u_alert.sum() / n * 100.0, 2),
        "comb_ung_alert_ci": wilson(int(comb_u_alert.sum()), n),
        
        "comb_rise_median": round(float(df["comb_gated_rise"].dropna().median()), 2) if len(df["comb_gated_rise"].dropna()) else None,
        "ae_rise_median": round(float(df["ae_gated_rise"].dropna().median()), 2) if len(df["ae_gated_rise"].dropna()) else None,
        "if_rise_median": round(float(df["if_gated_rise"].dropna().median()), 2) if len(df["if_gated_rise"].dropna()) else None,
        
        "comb_lat_median": round(float(df["comb_gated_lat"].dropna().median()), 2) if len(df["comb_gated_lat"].dropna()) else None,
        "ae_lat_median": round(float(df["ae_gated_lat"].dropna().median()), 2) if len(df["ae_gated_lat"].dropna()) else None,
        "if_lat_median": round(float(df["if_gated_lat"].dropna().median()), 2) if len(df["if_gated_lat"].dropna()) else None,
        
        "df": df
    }

f_metrics = compute_metrics(frozen_sweep_df)
c_metrics = compute_metrics(cand_df)

print("\n" + "="*90)
print("RECONCILED 480-TRIAL SYNTHETIC RAMP SWEEP (SEED 42, REVIEW-2 DESIGN)")
print("="*90)
fmt_h = "{:<32} | {:<27} | {:<27}"
print(fmt_h.format("Metric", "Frozen June Models", "Candidate (combined_v2)"))
print("-" * 90)

print(fmt_h.format(
    "Combined Gated Alert Detection",
    f"{f_metrics['comb_gated_alert_count']}/480 ({f_metrics['comb_gated_alert_pct']}%) [{f_metrics['comb_gated_alert_ci'][0]}%, {f_metrics['comb_gated_alert_ci'][1]}%]",
    f"{c_metrics['comb_gated_alert_count']}/480 ({c_metrics['comb_gated_alert_pct']}%) [{c_metrics['comb_gated_alert_ci'][0]}%, {c_metrics['comb_gated_alert_ci'][1]}%]"
))
print(fmt_h.format(
    "  - Autoencoder Gated Alert",
    f"{f_metrics['ae_gated_alert_count']}/480 ({f_metrics['ae_gated_alert_pct']}%) [{f_metrics['ae_gated_alert_ci'][0]}%, {f_metrics['ae_gated_alert_ci'][1]}%]",
    f"{c_metrics['ae_gated_alert_count']}/480 ({c_metrics['ae_gated_alert_pct']}%) [{c_metrics['ae_gated_alert_ci'][0]}%, {c_metrics['ae_gated_alert_ci'][1]}%]"
))
print(fmt_h.format(
    "  - Isolation Forest Gated Alert",
    f"{f_metrics['if_gated_alert_count']}/480 ({f_metrics['if_gated_alert_pct']}%) [{f_metrics['if_gated_alert_ci'][0]}%, {f_metrics['if_gated_alert_ci'][1]}%]",
    f"{c_metrics['if_gated_alert_count']}/480 ({c_metrics['if_gated_alert_pct']}%) [{c_metrics['if_gated_alert_ci'][0]}%, {c_metrics['if_gated_alert_ci'][1]}%]"
))

print(fmt_h.format(
    "Combined Ungated Alert Detection",
    f"{f_metrics['comb_ung_alert_count']}/480 ({f_metrics['comb_ung_alert_pct']}%) [{f_metrics['comb_ung_alert_ci'][0]}%, {f_metrics['comb_ung_alert_ci'][1]}%]",
    f"{c_metrics['comb_ung_alert_count']}/480 ({c_metrics['comb_ung_alert_pct']}%) [{c_metrics['comb_ung_alert_ci'][0]}%, {c_metrics['comb_ung_alert_ci'][1]}%]"
))
print(fmt_h.format(
    "  - Autoencoder Ungated Alert",
    f"{f_metrics['ae_ung_alert_count']}/480 ({f_metrics['ae_ung_alert_pct']}%) [{f_metrics['ae_ung_alert_ci'][0]}%, {f_metrics['ae_ung_alert_ci'][1]}%]",
    f"{c_metrics['ae_ung_alert_count']}/480 ({c_metrics['ae_ung_alert_pct']}%) [{c_metrics['ae_ung_alert_ci'][0]}%, {c_metrics['ae_ung_alert_ci'][1]}%]"
))
print(fmt_h.format(
    "  - Isolation Forest Ungated Alert",
    f"{f_metrics['if_ung_alert_count']}/480 ({f_metrics['if_ung_alert_pct']}%) [{f_metrics['if_ung_alert_ci'][0]}%, {f_metrics['if_ung_alert_ci'][1]}%]",
    f"{c_metrics['if_ung_alert_count']}/480 ({c_metrics['if_ung_alert_pct']}%) [{c_metrics['if_ung_alert_ci'][0]}%, {c_metrics['if_ung_alert_ci'][1]}%]"
))

print(fmt_h.format(
    "Median Rise at First Alert (°C)",
    f"Comb: {f_metrics['comb_rise_median']} | AE: {f_metrics['ae_rise_median']} | IF: {f_metrics['if_rise_median']}",
    f"Comb: {c_metrics['comb_rise_median']} | AE: {c_metrics['ae_rise_median']} | IF: {c_metrics['if_rise_median']}"
))
print(fmt_h.format(
    "Median Alert Latency (passes)",
    f"Comb: {f_metrics['comb_lat_median']} | AE: {f_metrics['ae_lat_median']} | IF: {f_metrics['if_lat_median']}",
    f"Comb: {c_metrics['comb_lat_median']} | AE: {c_metrics['ae_lat_median']} | IF: {c_metrics['if_lat_median']}"
))

# 4. Breakdown per Ramp Size and Length (over detected trials only)
print("\n" + "="*95)
print("MEDIAN RISE AT FIRST ALERT (°C) PER RAMP MAGNITUDE & LENGTH (DETECTED TRIALS ONLY)")
print("="*95)
fmt_grid = "{:<8} | {:<7} | {:>14} | {:>14} | {:>14} | {:>14}"
print(fmt_grid.format("Mag", "Length", "Frozen AE Rise", "Cand AE Rise", "Frozen IF Rise", "Cand IF Rise"))
print("-" * 95)

for mag in [10.0, 20.0, 30.0, 40.0]:
    for length in [10, 20, 30]:
        f_sub = f_metrics["df"][(f_metrics["df"]["ramp_magnitude_degC"] == mag) & (f_metrics["df"]["ramp_length_passes"] == length)]
        c_sub = c_metrics["df"][(c_metrics["df"]["ramp_magnitude_degC"] == mag) & (c_metrics["df"]["ramp_length_passes"] == length)]
        
        f_ae_r = f_sub["ae_gated_rise"].dropna()
        c_ae_r = c_sub["ae_gated_rise"].dropna()
        f_if_r = f_sub["if_gated_rise"].dropna()
        c_if_r = c_sub["if_gated_rise"].dropna()
        
        f_ae_str = f"{f_ae_r.median():.2f} ({len(f_ae_r)}/40)" if len(f_ae_r) else "N/A (0/40)"
        c_ae_str = f"{c_ae_r.median():.2f} ({len(c_ae_r)}/40)" if len(c_ae_r) else "N/A (0/40)"
        f_if_str = f"{f_if_r.median():.2f} ({len(f_if_r)}/40)" if len(f_if_r) else "N/A (0/40)"
        c_if_str = f"{c_if_r.median():.2f} ({len(c_if_r)}/40)" if len(c_if_r) else "N/A (0/40)"
        
        print(fmt_grid.format(f"+{int(mag)}°C", f"{length}p", f_ae_str, c_ae_str, f_if_str, c_if_str))

print("="*95)
