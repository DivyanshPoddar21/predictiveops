#!/usr/bin/env python3
"""
evaluate_phase3d.py – Phase 3D: Robustness & Reporting Fixes.

Produces:
  1. Detailed Lead-Time Reporting Table across sweep combinations.
  2. Runs 480-trial sweep for the _noflat model variant.
  3. Saves data/processed/injection_results_v3.csv.
  4. Side-by-side comparison tables (Original vs _noflat):
     - Test tier counts
     - Clean-test FPR (unrestricted vs gated at Temp_Resid_Rake >= 5.0)
     - Sweep detection rates (ungated and gated)
     - List of clean test rows still flagged under the gated rule
  5. Evaluates whether any headline metric shifts by >5 percentage points.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import build_features, scale  # noqa: E402
from evaluate_injection import get_static_threshold, compute_device_gaps, bootstrap_ci, run_sweep  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("evaluate_phase3d")
logging.getLogger("preprocessing").setLevel(logging.ERROR)


def load_noflat_artifacts():
    models_dir = ROOT / "models"
    feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
    thresholds_noflat = json.loads((models_dir / "thresholds_noflat.json").read_text(encoding="utf-8"))
    medians_noflat = json.loads((models_dir / "baseline_medians_noflat.json").read_text(encoding="utf-8"))
    scaler_noflat = joblib.load(models_dir / "scaler_noflat.joblib")
    if_noflat = joblib.load(models_dir / "isolation_forest_noflat.joblib")
    ae_noflat = keras.models.load_model(models_dir / "autoencoder_noflat.keras", compile=False)

    return feat_cols, thresholds_noflat, medians_noflat, scaler_noflat, if_noflat, ae_noflat


def print_lead_time_table(res_df: pd.DataFrame, title: str):
    """Table 1: Detailed Lead-Time Reporting Table."""
    print("\n" + "=" * 115)
    print(title)
    print("=" * 115)
    header = (
        f"{'Ramp Mag':<9} | {'Length':<6} | {'Model':<16} | {'n_trials':<8} | "
        f"{'n_static':<8} | {'n_alert<stat':<12} | {'frac_alert_stat_never':<22} | "
        f"{'Median Lead Passes [95% CI]':<26}"
    )
    print(header)
    print("-" * 115)

    rng = np.random.default_rng(SEED)

    for mag in [10.0, 20.0, 30.0, 40.0]:
        for L in [10, 20, 30]:
            sub = res_df[(res_df["ramp_magnitude_degC"] == mag) & (res_df["ramp_length_passes"] == L)]
            n_trials = len(sub)
            static_fired_mask = sub["static_pass"] != "never"
            n_static_fired = int(static_fired_mask.sum())

            for model_name, pfx in [("IsolationForest", "if"), ("Autoencoder", "ae")]:
                alert_fired_mask = sub[f"{pfx}_alert_pass"] != "never"
                p_alert = pd.to_numeric(sub[f"{pfx}_alert_pass"], errors="coerce")
                p_static = pd.to_numeric(sub["static_pass"], errors="coerce")

                # model alerted before static
                both_fired = alert_fired_mask & static_fired_mask
                alert_before_static = both_fired & (p_alert < p_static)
                n_before = int(alert_before_static.sum())

                # fraction model alerted & static never
                alert_stat_never = alert_fired_mask & (~static_fired_mask)
                frac_stat_never = float(alert_stat_never.sum() / n_trials * 100.0)

                # lead passes
                if n_static_fired >= 10:
                    leads = sub[f"{pfx}_lead_passes"].dropna().values
                    if len(leads) > 0:
                        med_lead = float(np.median(leads))
                        ci = bootstrap_ci(leads, lambda s: float(np.median(s)), n_boot=1000, rng=rng)
                        lead_str = f"{med_lead:4.1f} [{ci[0]:3.1f} - {ci[1]:3.1f}]"
                    else:
                        lead_str = "N/A"
                else:
                    lead_str = "n too small"

                print(
                    f"{f'+{mag:.0f}°C':<9} | {f'{L}p':<6} | {model_name:<16} | "
                    f"{n_trials:<8} | {n_static_fired:<8} | {n_before:<12} | "
                    f"{frac_stat_never:5.1f}% ({alert_stat_never.sum():2d}/{n_trials})    | "
                    f"{lead_str:<26}"
                )
        print("-" * 115)


def _lookup_baseline(row: pd.Series, medians: dict) -> float:
    key = f"{row['DeviceID']}||{row['Rake_Group']}"
    if key in medians.get("pair", {}):
        return medians["pair"][key]
    rg = str(row["Rake_Group"])
    if rg in medians.get("group", {}):
        return medians["group"][rg]
    return medians["global"]


def analyze_clean_test(df: pd.DataFrame, scores_df: pd.DataFrame, thresholds: dict,
                       thresholds_noflat: dict, medians_orig: dict,
                       medians_noflat: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    test_scores = scores_df[scores_df["split"] == "test"].copy()
    test_sub = df.loc[df["split"] == "test", ["row_id", "DeviceID", "Rake_Group", "Max_Temp", "Avg Speed", "Rake Type"]].copy()

    # Recompute residuals under respective medians
    test_sub["Temp_Resid_Rake_orig"] = test_sub["Max_Temp"] - test_sub.apply(lambda r: _lookup_baseline(r, medians_orig), axis=1)
    test_sub["Temp_Resid_Rake_noflat"] = test_sub["Max_Temp"] - test_sub.apply(lambda r: _lookup_baseline(r, medians_noflat), axis=1)
    test_sub.drop(columns=["DeviceID", "Rake_Group"], inplace=True)

    merged = test_scores.merge(test_sub, on="row_id", how="left")
    n_test = len(merged)

    # Thresholds
    if_w_orig = thresholds["isolation_forest"]["watch"]
    if_a_orig = thresholds["isolation_forest"]["alert"]
    ae_w_orig = thresholds["autoencoder"]["watch"]
    ae_a_orig = thresholds["autoencoder"]["alert"]

    if_w_nf = thresholds_noflat["isolation_forest"]["watch"]
    if_a_nf = thresholds_noflat["isolation_forest"]["alert"]
    ae_w_nf = thresholds_noflat["autoencoder"]["watch"]
    ae_a_nf = thresholds_noflat["autoencoder"]["alert"]

    # Original rules
    if_w_orig_mask = merged["if_score"] >= if_w_orig
    if_a_orig_mask = merged["if_score"] > if_a_orig
    ae_w_orig_mask = merged["ae_score"] >= ae_w_orig
    ae_a_orig_mask = merged["ae_score"] > ae_a_orig

    if_w_orig_gated = if_w_orig_mask & (merged["Temp_Resid_Rake_orig"] >= 5.0)
    if_a_orig_gated = if_a_orig_mask & (merged["Temp_Resid_Rake_orig"] >= 5.0)
    ae_w_orig_gated = ae_w_orig_mask & (merged["Temp_Resid_Rake_orig"] >= 5.0)
    ae_a_orig_gated = ae_a_orig_mask & (merged["Temp_Resid_Rake_orig"] >= 5.0)

    # NoFlat rules (use Temp_Resid_Rake_noflat!)
    if_w_nf_mask = merged["if_score_noflat"] >= if_w_nf
    if_a_nf_mask = merged["if_score_noflat"] > if_a_nf
    ae_w_nf_mask = merged["ae_score_noflat"] >= ae_w_nf
    ae_a_nf_mask = merged["ae_score_noflat"] > ae_a_nf

    if_w_nf_gated = if_w_nf_mask & (merged["Temp_Resid_Rake_noflat"] >= 5.0)
    if_a_nf_gated = if_a_nf_mask & (merged["Temp_Resid_Rake_noflat"] >= 5.0)
    ae_w_nf_gated = ae_w_nf_mask & (merged["Temp_Resid_Rake_noflat"] >= 5.0)
    ae_a_nf_gated = ae_a_nf_mask & (merged["Temp_Resid_Rake_noflat"] >= 5.0)

    stats = {
        "n_test": n_test,
        "original": {
            "if_watch_unrestricted": if_w_orig_mask.sum() / n_test * 100.0,
            "if_alert_unrestricted": if_a_orig_mask.sum() / n_test * 100.0,
            "if_watch_gated": if_w_orig_gated.sum() / n_test * 100.0,
            "if_alert_gated": if_a_orig_gated.sum() / n_test * 100.0,
            "ae_watch_unrestricted": ae_w_orig_mask.sum() / n_test * 100.0,
            "ae_alert_unrestricted": ae_a_orig_mask.sum() / n_test * 100.0,
            "ae_watch_gated": ae_w_orig_gated.sum() / n_test * 100.0,
            "ae_alert_gated": ae_a_orig_gated.sum() / n_test * 100.0,
            "if_unrestricted_watch_count": int(if_w_orig_mask.sum()),
            "if_unrestricted_alert_count": int(if_a_orig_mask.sum()),
            "if_gated_watch_count": int(if_w_orig_gated.sum()),
            "if_gated_alert_count": int(if_a_orig_gated.sum()),
            "ae_unrestricted_watch_count": int(ae_w_orig_mask.sum()),
            "ae_unrestricted_alert_count": int(ae_a_orig_mask.sum()),
            "ae_gated_watch_count": int(ae_w_orig_gated.sum()),
            "ae_gated_alert_count": int(ae_a_orig_gated.sum()),
        },
        "noflat": {
            "if_watch_unrestricted": if_w_nf_mask.sum() / n_test * 100.0,
            "if_alert_unrestricted": if_a_nf_mask.sum() / n_test * 100.0,
            "if_watch_gated": if_w_nf_gated.sum() / n_test * 100.0,
            "if_alert_gated": if_a_nf_gated.sum() / n_test * 100.0,
            "ae_watch_unrestricted": ae_w_nf_mask.sum() / n_test * 100.0,
            "ae_alert_unrestricted": ae_a_nf_mask.sum() / n_test * 100.0,
            "ae_watch_gated": ae_w_nf_gated.sum() / n_test * 100.0,
            "ae_alert_gated": ae_a_nf_gated.sum() / n_test * 100.0,
            "if_unrestricted_watch_count": int(if_w_nf_mask.sum()),
            "if_unrestricted_alert_count": int(if_a_nf_mask.sum()),
            "if_gated_watch_count": int(if_w_nf_gated.sum()),
            "if_gated_alert_count": int(if_a_nf_gated.sum()),
            "ae_unrestricted_watch_count": int(ae_w_nf_mask.sum()),
            "ae_unrestricted_alert_count": int(ae_a_nf_mask.sum()),
            "ae_gated_watch_count": int(ae_w_nf_gated.sum()),
            "ae_gated_alert_count": int(ae_a_nf_gated.sum()),
        },
    }

    # Gated flagged rows list
    orig_cols = ["row_id", "DeviceID", "Rake Type", "Max_Temp", "Avg Speed", "Temp_Resid_Rake_orig"]
    merged["if_orig_gated_tier"] = np.where(if_a_orig_gated, "Alert", np.where(if_w_orig_gated, "Watch", "Normal"))
    merged["ae_orig_gated_tier"] = np.where(ae_a_orig_gated, "Alert", np.where(ae_w_orig_gated, "Watch", "Normal"))
    orig_flagged = merged.loc[if_w_orig_gated | ae_w_orig_gated,
                              orig_cols + ["if_score", "if_orig_gated_tier", "ae_score", "ae_orig_gated_tier"]].copy()
    orig_flagged.rename(columns={"Temp_Resid_Rake_orig": "Temp_Resid_Rake"}, inplace=True)

    nf_cols = ["row_id", "DeviceID", "Rake Type", "Max_Temp", "Avg Speed", "Temp_Resid_Rake_noflat"]
    merged["if_nf_gated_tier"] = np.where(if_a_nf_gated, "Alert", np.where(if_w_nf_gated, "Watch", "Normal"))
    merged["ae_nf_gated_tier"] = np.where(ae_a_nf_gated, "Alert", np.where(ae_w_nf_gated, "Watch", "Normal"))
    noflat_flagged = merged.loc[if_w_nf_gated | ae_w_nf_gated,
                                nf_cols + ["if_score_noflat", "if_nf_gated_tier", "ae_score_noflat", "ae_nf_gated_tier"]].copy()
    noflat_flagged.rename(columns={"Temp_Resid_Rake_noflat": "Temp_Resid_Rake"}, inplace=True)

    return stats, orig_flagged, noflat_flagged


def main() -> int:
    try:
        log.info("── Phase 3D: Robustness & Reporting Fixes ──")
        df_unscaled = pd.read_csv(ROOT / "data" / "processed" / "features_unscaled.csv")
        df_unscaled["Time"] = pd.to_datetime(df_unscaled["Time"])
        test_df = df_unscaled[df_unscaled["split"] == "test"].copy()
        dev_gaps = compute_device_gaps(test_df)

        thresholds_orig = json.loads((ROOT / "models" / "thresholds.json").read_text(encoding="utf-8"))
        medians_orig = json.loads((ROOT / "models" / "baseline_medians.json").read_text(encoding="utf-8"))

        # ── 1. Lead-Time Table on Phase 3C Sweep (v2) ────────────────────────
        res_v2_path = ROOT / "data" / "processed" / "injection_results_v2.csv"
        res_v2 = pd.read_csv(res_v2_path)
        print_lead_time_table(
            res_v2,
            "TABLE 1: DETAILED LEAD-TIME REPORTING (Original Models, 480 Trials, 95% Bootstrap CIs)"
        )

        # ── 2. Run 480-Trial Sweep for _noflat Variant ────────────────────────
        out_v3_path = ROOT / "data" / "processed" / "injection_results_v3.csv"
        feat_cols, thresholds_nf, medians_nf, scaler_nf, if_nf, ae_nf = load_noflat_artifacts()
        if out_v3_path.exists() and len(pd.read_csv(out_v3_path)) == 480:
            log.info("Loaded existing %s (480 rows)", out_v3_path.name)
            res_v3 = pd.read_csv(out_v3_path)
        else:
            log.info("Running 480-trial sweep for _noflat model variant...")
            np.random.seed(SEED)
            res_v3, _ = run_sweep(
                df_unscaled, feat_cols, thresholds_nf, medians_nf, scaler_nf, if_nf, ae_nf, dev_gaps,
                magnitudes=[10.0, 20.0, 30.0, 40.0],
                lengths=[10, 20, 30],
                trials_per_combo=40,
            )
            res_v3.to_csv(out_v3_path, index=False)
            log.info("Saved %s (%d rows)", out_v3_path.name, len(res_v3))

        # ── 3. Side-by-Side Comparison Tables ────────────────────────────────
        scores_v3_path = ROOT / "data" / "processed" / "scores_v3.csv"
        scores_v3 = pd.read_csv(scores_v3_path)
        test_mask = scores_v3["split"] == "test"

        clean_stats, orig_flagged, noflat_flagged = analyze_clean_test(
            df_unscaled, scores_v3, thresholds_orig, thresholds_nf, medians_orig, medians_nf
        )

        # Side-by-side Table
        print("\n" + "=" * 95)
        print("TABLE 2: ORIGINAL VS _NOFLAT MODEL COMPARISON (Side-by-Side)")
        print("=" * 95)
        print(f"{'Evaluation Metric':<45} | {'Original Models':<22} | {'_noflat Variant':<22}")
        print("-" * 95)

        # Tier counts
        if_orig_tiers = scores_v3.loc[test_mask, "if_tier"].value_counts().to_dict()
        if_nf_tiers = scores_v3.loc[test_mask, "if_tier_noflat"].value_counts().to_dict()
        ae_orig_tiers = scores_v3.loc[test_mask, "ae_tier"].value_counts().to_dict()
        ae_nf_tiers = scores_v3.loc[test_mask, "ae_tier_noflat"].value_counts().to_dict()

        print(f"{'IF Test Tiers (N=120)':<45} | {str(if_orig_tiers):<22} | {str(if_nf_tiers):<22}")
        print(f"{'AE Test Tiers (N=120)':<45} | {str(ae_orig_tiers):<22} | {str(ae_nf_tiers):<22}")
        print("-" * 95)

        # Clean-test FPR
        c_orig = clean_stats["original"]
        c_nf = clean_stats["noflat"]
        fpr_rows = [
            ("Clean Test IF Watch FPR (Unrestricted)", f"{c_orig['if_watch_unrestricted']:.2f}% ({c_orig['if_unrestricted_watch_count']}/120)", f"{c_nf['if_watch_unrestricted']:.2f}% ({c_nf['if_unrestricted_watch_count']}/120)"),
            ("Clean Test IF Alert FPR (Unrestricted)", f"{c_orig['if_alert_unrestricted']:.2f}% ({c_orig['if_unrestricted_alert_count']}/120)", f"{c_nf['if_alert_unrestricted']:.2f}% ({c_nf['if_unrestricted_alert_count']}/120)"),
            ("Clean Test IF Watch FPR (Gated >=5°C)", f"{c_orig['if_watch_gated']:.2f}% ({c_orig['if_gated_watch_count']}/120)", f"{c_nf['if_watch_gated']:.2f}% ({c_nf['if_gated_watch_count']}/120)"),
            ("Clean Test IF Alert FPR (Gated >=5°C)", f"{c_orig['if_alert_gated']:.2f}% ({c_orig['if_gated_alert_count']}/120)", f"{c_nf['if_alert_gated']:.2f}% ({c_nf['if_gated_alert_count']}/120)"),
            ("Clean Test AE Watch FPR (Unrestricted)", f"{c_orig['ae_watch_unrestricted']:.2f}% ({c_orig['ae_unrestricted_watch_count']}/120)", f"{c_nf['ae_watch_unrestricted']:.2f}% ({c_nf['ae_unrestricted_watch_count']}/120)"),
            ("Clean Test AE Alert FPR (Unrestricted)", f"{c_orig['ae_alert_unrestricted']:.2f}% ({c_orig['ae_unrestricted_alert_count']}/120)", f"{c_nf['ae_alert_unrestricted']:.2f}% ({c_nf['ae_unrestricted_alert_count']}/120)"),
            ("Clean Test AE Watch FPR (Gated >=5°C)", f"{c_orig['ae_watch_gated']:.2f}% ({c_orig['ae_gated_watch_count']}/120)", f"{c_nf['ae_watch_gated']:.2f}% ({c_nf['ae_gated_watch_count']}/120)"),
            ("Clean Test AE Alert FPR (Gated >=5°C)", f"{c_orig['ae_alert_gated']:.2f}% ({c_orig['ae_gated_alert_count']}/120)", f"{c_nf['ae_alert_gated']:.2f}% ({c_nf['ae_gated_alert_count']}/120)"),
        ]
        for label, o_val, nf_val in fpr_rows:
            print(f"{label:<45} | {o_val:<22} | {nf_val:<22}")
        print("-" * 95)

        # Sweep detection rates
        n_sweep = len(res_v2)
        if_w_rate_orig = (res_v2["if_watch_pass"] != "never").mean() * 100.0
        if_w_rate_nf = (res_v3["if_watch_pass"] != "never").mean() * 100.0
        if_a_rate_orig = (res_v2["if_alert_pass"] != "never").mean() * 100.0
        if_a_rate_nf = (res_v3["if_alert_pass"] != "never").mean() * 100.0

        if_gw_rate_orig = (res_v2["if_gated_watch_pass"] != "never").mean() * 100.0
        if_gw_rate_nf = (res_v3["if_gated_watch_pass"] != "never").mean() * 100.0
        if_ga_rate_orig = (res_v2["if_gated_alert_pass"] != "never").mean() * 100.0
        if_ga_rate_nf = (res_v3["if_gated_alert_pass"] != "never").mean() * 100.0

        ae_w_rate_orig = (res_v2["ae_watch_pass"] != "never").mean() * 100.0
        ae_w_rate_nf = (res_v3["ae_watch_pass"] != "never").mean() * 100.0
        ae_a_rate_orig = (res_v2["ae_alert_pass"] != "never").mean() * 100.0
        ae_a_rate_nf = (res_v3["ae_alert_pass"] != "never").mean() * 100.0

        ae_gw_rate_orig = (res_v2["ae_gated_watch_pass"] != "never").mean() * 100.0
        ae_gw_rate_nf = (res_v3["ae_gated_watch_pass"] != "never").mean() * 100.0
        ae_ga_rate_orig = (res_v2["ae_gated_alert_pass"] != "never").mean() * 100.0
        ae_ga_rate_nf = (res_v3["ae_gated_alert_pass"] != "never").mean() * 100.0

        sweep_rows = [
            ("IF Sweep Watch Detection Rate (Ungated)", f"{if_w_rate_orig:.1f}%", f"{if_w_rate_nf:.1f}%"),
            ("IF Sweep Alert Detection Rate (Ungated)", f"{if_a_rate_orig:.1f}%", f"{if_a_rate_nf:.1f}%"),
            ("IF Sweep Watch Detection Rate (Gated)", f"{if_gw_rate_orig:.1f}%", f"{if_gw_rate_nf:.1f}%"),
            ("IF Sweep Alert Detection Rate (Gated)", f"{if_ga_rate_orig:.1f}%", f"{if_ga_rate_nf:.1f}%"),
            ("AE Sweep Watch Detection Rate (Ungated)", f"{ae_w_rate_orig:.1f}%", f"{ae_w_rate_nf:.1f}%"),
            ("AE Sweep Alert Detection Rate (Ungated)", f"{ae_a_rate_orig:.1f}%", f"{ae_a_rate_nf:.1f}%"),
            ("AE Sweep Watch Detection Rate (Gated)", f"{ae_gw_rate_orig:.1f}%", f"{ae_gw_rate_nf:.1f}%"),
            ("AE Sweep Alert Detection Rate (Gated)", f"{ae_ga_rate_orig:.1f}%", f"{ae_ga_rate_nf:.1f}%"),
        ]
        for label, o_val, nf_val in sweep_rows:
            print(f"{label:<45} | {o_val:<22} | {nf_val:<22}")
        print("-" * 95)

        # Table 3: Clean Test Rows still flagged under gated rule
        print("\n" + "=" * 95)
        print("TABLE 3A: CLEAN TEST ROWS STILL FLAGGED UNDER GATED RULE (Original Models)")
        print("=" * 95)
        print(orig_flagged.to_string(index=False))

        print("\n" + "=" * 95)
        print("TABLE 3B: CLEAN TEST ROWS STILL FLAGGED UNDER GATED RULE (_noflat Models)")
        print("=" * 95)
        print(noflat_flagged.to_string(index=False))

        # Check maximum delta
        deltas = [
            abs(c_orig["if_watch_unrestricted"] - c_nf["if_watch_unrestricted"]),
            abs(c_orig["if_alert_unrestricted"] - c_nf["if_alert_unrestricted"]),
            abs(c_orig["if_watch_gated"] - c_nf["if_watch_gated"]),
            abs(c_orig["if_alert_gated"] - c_nf["if_alert_gated"]),
            abs(c_orig["ae_watch_unrestricted"] - c_nf["ae_watch_unrestricted"]),
            abs(c_orig["ae_alert_unrestricted"] - c_nf["ae_alert_unrestricted"]),
            abs(c_orig["ae_watch_gated"] - c_nf["ae_watch_gated"]),
            abs(c_orig["ae_alert_gated"] - c_nf["ae_alert_gated"]),
            abs(if_w_rate_orig - if_w_rate_nf),
            abs(if_a_rate_orig - if_a_rate_nf),
            abs(if_gw_rate_orig - if_gw_rate_nf),
            abs(if_ga_rate_orig - if_ga_rate_nf),
            abs(ae_w_rate_orig - ae_w_rate_nf),
            abs(ae_a_rate_orig - ae_a_rate_nf),
            abs(ae_gw_rate_orig - ae_gw_rate_nf),
            abs(ae_ga_rate_orig - ae_ga_rate_nf),
        ]
        max_delta = max(deltas)

        # ── 4. State in one printed line ─────────────────────────────────────
        print("\n" + "=" * 95)
        if max_delta <= 5.0:
            conclusion = f"CONCLUSION: No, the _noflat variant does NOT change any headline number by more than 5 percentage points (maximum observed delta is {max_delta:.2f} percentage points)."
        else:
            conclusion = f"CONCLUSION: Yes, the _noflat variant changes at least one headline number by more than 5 percentage points (maximum observed delta is {max_delta:.2f} percentage points)."
        print(conclusion)
        print("=" * 95)

        return 0

    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
