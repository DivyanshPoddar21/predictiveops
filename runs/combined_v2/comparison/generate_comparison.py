#!/usr/bin/env python3
"""
runs/combined_v2/comparison/generate_comparison.py

Reconciles Frozen June Models vs Candidate Retrained Models on the exact same
999 test records (cutoff 2026-11-04 04:26:48).

Saves per-pass CSVs:
  - runs/combined_v2/comparison/frozen_test_999.csv
  - runs/combined_v2/comparison/candidate_test_999.csv
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
import sys

sys.path.insert(0, "src")
from preprocessing import scale

ROOT = Path(".")
COMP_DIR = ROOT / "runs" / "combined_v2" / "comparison"
COMP_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load test partition features_unscaled
fu = pd.read_csv("runs/combined_v2/features_unscaled.csv")
test_mask = (fu["split"] == "test")
test_df = fu[test_mask].copy().reset_index(drop=True)
test_df["Time"] = pd.to_datetime(test_df["Time"])
n_test = len(test_df)
assert n_test == 999, f"Expected 999 test records, got {n_test}"

# 2. Candidate Evaluation
cand_scores = pd.read_csv("runs/combined_v2/scores.csv")
cand_test_sc = cand_scores[test_mask].copy().reset_index(drop=True)
cand_cfg = json.loads(Path("runs/combined_v2/models/config.json").read_text())
cand_thrs = cand_cfg["thresholds"]
cand_gate = cand_cfg["gating"]["gate_value_degC"]

cand_ae_scores = cand_test_sc["ae_score"].values
cand_if_scores = cand_test_sc["if_score"].values
cand_resid = test_df["Temp_Resid_Rake"].values  # Unscaled degrees C

cand_ae_w = cand_thrs["autoencoder"]["watch"]
cand_ae_a = cand_thrs["autoencoder"]["alert"]
cand_if_w = cand_thrs["isolation_forest"]["watch"]
cand_if_a = cand_thrs["isolation_forest"]["alert"]

# Ungated
cand_ae_ung = np.where(cand_ae_scores > cand_ae_a, "Alert", np.where(cand_ae_scores >= cand_ae_w, "Watch", "Normal"))
cand_if_ung = np.where(cand_if_scores > cand_if_a, "Alert", np.where(cand_if_scores >= cand_if_w, "Watch", "Normal"))
cand_comb_ung = np.where((cand_ae_ung == "Alert") | (cand_if_ung == "Alert"), "Alert",
                np.where((cand_ae_ung == "Watch") | (cand_if_ung == "Watch"), "Watch", "Normal"))

# Gated
cand_ae_gat = np.where((cand_ae_scores > cand_ae_a) & (cand_resid >= cand_gate), "Alert",
              np.where((cand_ae_scores >= cand_ae_w) & (cand_resid >= cand_gate), "Watch", "Normal"))
cand_if_gat = np.where((cand_if_scores > cand_if_a) & (cand_resid >= cand_gate), "Alert",
              np.where((cand_if_scores >= cand_if_w) & (cand_resid >= cand_gate), "Watch", "Normal"))
cand_comb_gat = np.where((cand_ae_gat == "Alert") | (cand_if_gat == "Alert"), "Alert",
                np.where((cand_ae_gat == "Watch") | (cand_if_gat == "Watch"), "Watch", "Normal"))

cand_df_out = pd.DataFrame({
    "DeviceID": test_df["DeviceID"],
    "Time": test_df["Time"],
    "Rake_Group": test_df["Rake_Group"],
    "Max_Temp": test_df["Max_Temp"],
    "Temp_Resid_Rake": cand_resid,
    "ae_score": cand_ae_scores,
    "ae_tier_ungated": cand_ae_ung,
    "ae_tier_gated": cand_ae_gat,
    "if_score": cand_if_scores,
    "if_tier_ungated": cand_if_ung,
    "if_tier_gated": cand_if_gat,
    "combined_tier_ungated": cand_comb_ung,
    "combined_tier_gated": cand_comb_gat
})
cand_out_path = COMP_DIR / "candidate_test_999.csv"
cand_df_out.to_csv(cand_out_path, index=False)
print(f"Saved {cand_out_path}")

# 3. Frozen June Evaluation
frozen_cfg = json.loads(Path("models/config.json").read_text())
frozen_thrs = frozen_cfg["thresholds"]
frozen_gate = frozen_cfg["gating"]["gate_value_degC"]
frozen_medians = json.loads(Path("models/baseline_medians_noflat.json").read_text())
frozen_feat_cols = json.loads(Path("models/feature_columns.json").read_text())
frozen_scaler = joblib.load("models/scaler_noflat.joblib")
frozen_if = joblib.load("models/isolation_forest_noflat.joblib")
frozen_ae = keras.models.load_model("models/autoencoder_noflat.keras", compile=False)

frozen_bases = [
    frozen_medians["pair"].get(f"{d}||{rg}", frozen_medians["group"].get(rg, frozen_medians["global"]))
    for d, rg in zip(test_df["DeviceID"], test_df["Rake_Group"])
]
raw_frozen_resid = test_df["Max_Temp"].values - np.array(frozen_bases)

test_df_frozen = test_df.copy()
test_df_frozen["Temp_Resid_Rake"] = raw_frozen_resid

# Scaling for model input (scale copies or handles in-place; we use raw_frozen_resid for gating!)
frozen_scaled = scale(test_df_frozen.copy(), frozen_scaler)
frozen_X_scaled = frozen_scaled[frozen_feat_cols].values.astype(np.float32)

frozen_ae_recon = frozen_ae(frozen_X_scaled, training=False).numpy()
frozen_ae_scores = np.mean(np.square(frozen_X_scaled - frozen_ae_recon), axis=1)
frozen_if_scores = -frozen_if.score_samples(frozen_X_scaled)

frozen_ae_w = frozen_thrs["autoencoder"]["watch"]
frozen_ae_a = frozen_thrs["autoencoder"]["alert"]
frozen_if_w = frozen_thrs["isolation_forest"]["watch"]
frozen_if_a = frozen_thrs["isolation_forest"]["alert"]

# Ungated
froz_ae_ung = np.where(frozen_ae_scores > frozen_ae_a, "Alert", np.where(frozen_ae_scores >= frozen_ae_w, "Watch", "Normal"))
froz_if_ung = np.where(frozen_if_scores > frozen_if_a, "Alert", np.where(frozen_if_scores >= frozen_if_w, "Watch", "Normal"))
froz_comb_ung = np.where((froz_ae_ung == "Alert") | (froz_if_ung == "Alert"), "Alert",
                np.where((froz_ae_ung == "Watch") | (froz_if_ung == "Watch"), "Watch", "Normal"))

# Gated (using raw_frozen_resid in degrees Celsius)
froz_ae_gat = np.where((frozen_ae_scores > frozen_ae_a) & (raw_frozen_resid >= frozen_gate), "Alert",
              np.where((frozen_ae_scores >= frozen_ae_w) & (raw_frozen_resid >= frozen_gate), "Watch", "Normal"))
froz_if_gat = np.where((frozen_if_scores > frozen_if_a) & (raw_frozen_resid >= frozen_gate), "Alert",
              np.where((frozen_if_scores >= frozen_if_w) & (raw_frozen_resid >= frozen_gate), "Watch", "Normal"))
froz_comb_gat = np.where((froz_ae_gat == "Alert") | (froz_if_gat == "Alert"), "Alert",
                np.where((froz_ae_gat == "Watch") | (froz_if_gat == "Watch"), "Watch", "Normal"))

frozen_df_out = pd.DataFrame({
    "DeviceID": test_df["DeviceID"],
    "Time": test_df["Time"],
    "Rake_Group": test_df["Rake_Group"],
    "Max_Temp": test_df["Max_Temp"],
    "Temp_Resid_Rake": raw_frozen_resid,
    "ae_score": frozen_ae_scores,
    "ae_tier_ungated": froz_ae_ung,
    "ae_tier_gated": froz_ae_gat,
    "if_score": frozen_if_scores,
    "if_tier_ungated": froz_if_ung,
    "if_tier_gated": froz_if_gat,
    "combined_tier_ungated": froz_comb_ung,
    "combined_tier_gated": froz_comb_gat
})
frozen_out_path = COMP_DIR / "frozen_test_999.csv"
frozen_df_out.to_csv(frozen_out_path, index=False)
print(f"Saved {frozen_out_path}")

# 4. Print Computed Tier Counts directly from CSVs
print("\n" + "="*80)
print("TIER COUNTS COMPUTED DIRECTLY FROM THE COMPARISON CSVS (999 PASSES)")
print("="*80)
print("\n--- CANDIDATE RETRAINED MODEL (combined_v2) ---")
print("Ungated Tiers:")
print("  Autoencoder     :", cand_df_out["ae_tier_ungated"].value_counts().to_dict())
print("  Isolation Forest:", cand_df_out["if_tier_ungated"].value_counts().to_dict())
print("  Combined        :", cand_df_out["combined_tier_ungated"].value_counts().to_dict())
print("Gated Tiers (Residual >= 5.0 °C):")
print("  Autoencoder     :", cand_df_out["ae_tier_gated"].value_counts().to_dict())
print("  Isolation Forest:", cand_df_out["if_tier_gated"].value_counts().to_dict())
print("  Combined        :", cand_df_out["combined_tier_gated"].value_counts().to_dict())
print("Cumulative Gated Alarms (>= Watch):")
print("  Autoencoder Watch+Alert:", (cand_df_out["ae_tier_gated"] != "Normal").sum())
print("  Autoencoder Alert      :", (cand_df_out["ae_tier_gated"] == "Alert").sum())
print("  Isolation Forest Watch+Alert:", (cand_df_out["if_tier_gated"] != "Normal").sum())
print("  Isolation Forest Alert      :", (cand_df_out["if_tier_gated"] == "Alert").sum())

print("\n--- FROZEN JUNE MODEL (models/) ---")
print("Ungated Tiers:")
print("  Autoencoder     :", frozen_df_out["ae_tier_ungated"].value_counts().to_dict())
print("  Isolation Forest:", frozen_df_out["if_tier_ungated"].value_counts().to_dict())
print("  Combined        :", frozen_df_out["combined_tier_ungated"].value_counts().to_dict())
print("Gated Tiers (Residual >= 5.0 °C):")
print("  Autoencoder     :", frozen_df_out["ae_tier_gated"].value_counts().to_dict())
print("  Isolation Forest:", frozen_df_out["if_tier_gated"].value_counts().to_dict())
print("  Combined        :", frozen_df_out["combined_tier_gated"].value_counts().to_dict())
print("Cumulative Gated Alarms (>= Watch):")
print("  Autoencoder Watch+Alert:", (frozen_df_out["ae_tier_gated"] != "Normal").sum())
print("  Autoencoder Alert      :", (frozen_df_out["ae_tier_gated"] == "Alert").sum())
print("  Isolation Forest Watch+Alert:", (frozen_df_out["if_tier_gated"] != "Normal").sum())
print("  Isolation Forest Alert      :", (frozen_df_out["if_tier_gated"] == "Alert").sum())

# 5. Check and Show (a): T-024 pass
print("\n" + "="*80)
print("CHECK (a): 8 NOV 13:17:56 BGP-1 T-024 PASS IN TEST CSVS")
print("="*80)
cand_t024 = cand_df_out[(cand_df_out["Time"] == "2026-11-08 13:17:56") & (cand_df_out["DeviceID"] == "HABD-BGP-1")]
froz_t024 = frozen_df_out[(frozen_df_out["Time"] == "2026-11-08 13:17:56") & (frozen_df_out["DeviceID"] == "HABD-BGP-1")]

print("Candidate CSV row:")
print(cand_t024.to_string(index=False))
print("\nFrozen CSV row:")
print(froz_t024.to_string(index=False))
assert len(froz_t024) == 1, "T-024 pass not found in frozen test CSV!"
assert froz_t024["combined_tier_gated"].values[0] == "Alert", f"Expected frozen gated tier Alert, got {froz_t024['combined_tier_gated'].values[0]}"
print("[PASS] Check (a) confirmed: T-024 pass is in test CSV and frozen gated tier is Alert.")

# 6. Check and Show (b): Frozen gated combined counts equal runs/nov_frozen filtered
print("\n" + "="*80)
print("CHECK (b): FROZEN GATED COUNTS VS runs/nov_frozen FILTERED TO 999 TIMESTAMPS")
print("="*80)
df_nf = pd.read_csv("runs/nov_frozen/scores.csv")
df_nf_test = df_nf[df_nf["Time"].isin(test_df["Time"].dt.strftime("%Y-%m-%d %H:%M:%S"))].sort_values("Time").reset_index(drop=True)
nf_comb_counts = df_nf_test["combined_tier"].value_counts().to_dict()
nf_ae_counts = df_nf_test["ae_tier"].value_counts().to_dict()
nf_if_counts = df_nf_test["if_tier"].value_counts().to_dict()

fr_comb_counts = frozen_df_out["combined_tier_gated"].value_counts().to_dict()
fr_ae_counts = frozen_df_out["ae_tier_gated"].value_counts().to_dict()
fr_if_counts = frozen_df_out["if_tier_gated"].value_counts().to_dict()

print(f"nov_frozen filtered combined: {nf_comb_counts}")
print(f"frozen_test_999 combined   : {fr_comb_counts}")
print(f"nov_frozen filtered AE      : {nf_ae_counts}")
print(f"frozen_test_999 AE          : {fr_ae_counts}")
print(f"nov_frozen filtered IF      : {nf_if_counts}")
print(f"frozen_test_999 IF          : {fr_if_counts}")

assert nf_comb_counts == fr_comb_counts, f"Mismatch in combined counts: {nf_comb_counts} vs {fr_comb_counts}"
assert nf_ae_counts == fr_ae_counts, f"Mismatch in AE counts: {nf_ae_counts} vs {fr_ae_counts}"
assert nf_if_counts == fr_if_counts, f"Mismatch in IF counts: {nf_if_counts} vs {fr_if_counts}"
print("[PASS] Check (b) confirmed: Frozen gated counts match runs/nov_frozen filtered to the 999 timestamps exactly.")

# 7. Check and Show (c): Candidate counts equal runs/combined_v2/results.json
print("\n" + "="*80)
print("CHECK (c): CANDIDATE COUNTS VS runs/combined_v2/results.json")
print("="*80)
comb_v2_res = json.loads(Path("runs/combined_v2/results.json").read_text())
res_fa = comb_v2_res["clean_test_false_alarms"]

ae_gw_expected = res_fa["autoencoder_gated_watch"]["count"]
ae_ga_expected = res_fa["autoencoder_gated_alert"]["count"]
if_gw_expected = res_fa["isolation_forest_gated_watch"]["count"]
if_ga_expected = res_fa["isolation_forest_gated_alert"]["count"]

ae_gw_csv = int((cand_df_out["ae_tier_gated"] != "Normal").sum())
ae_ga_csv = int((cand_df_out["ae_tier_gated"] == "Alert").sum())
if_gw_csv = int((cand_df_out["if_tier_gated"] != "Normal").sum())
if_ga_csv = int((cand_df_out["if_tier_gated"] == "Alert").sum())

print(f"AE Gated Watch (cumulative) -> CSV: {ae_gw_csv} | results.json: {ae_gw_expected}")
print(f"AE Gated Alert              -> CSV: {ae_ga_csv} | results.json: {ae_ga_expected}")
print(f"IF Gated Watch (cumulative) -> CSV: {if_gw_csv} | results.json: {if_gw_expected}")
print(f"IF Gated Alert              -> CSV: {if_ga_csv} | results.json: {if_ga_expected}")

assert ae_gw_csv == ae_gw_expected, f"AE Watch mismatch: {ae_gw_csv} vs {ae_gw_expected}"
assert ae_ga_csv == ae_ga_expected, f"AE Alert mismatch: {ae_ga_csv} vs {ae_ga_expected}"
assert if_gw_csv == if_gw_expected, f"IF Watch mismatch: {if_gw_csv} vs {if_gw_expected}"
assert if_ga_csv == if_ga_expected, f"IF Alert mismatch: {if_ga_csv} vs {if_ga_expected}"
print("[PASS] Check (c) confirmed: Candidate counts match runs/combined_v2/results.json exactly.")
