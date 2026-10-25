#!/usr/bin/env python3
"""
evaluate_phase3e.py – Phase 3E: Promote _noflat to Primary.

Produces:
  1. Lead-Time Table for _noflat models (reuses injection_results_v3.csv).
  2. Saves data/processed/injection_results_v4.csv (copy with _noflat provenance).
  3. Prints _noflat headline numbers: clean-test FPR and sweep detection rates.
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
log = logging.getLogger("evaluate_phase3e")
logging.getLogger("preprocessing").setLevel(logging.ERROR)


def _lookup_baseline(row: pd.Series, medians: dict) -> float:
    key = f"{row['DeviceID']}||{row['Rake_Group']}"
    if key in medians.get("pair", {}):
        return medians["pair"][key]
    rg = str(row["Rake_Group"])
    if rg in medians.get("group", {}):
        return medians["group"][rg]
    return medians["global"]


def main() -> int:
    try:
        log.info("── Phase 3E: Promote _noflat to Primary ──")

        # ── Load artifacts ──────────────────────────────────────────────────
        models_dir = ROOT / "models"
        config = json.loads((models_dir / "config.json").read_text(encoding="utf-8"))

        feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
        thresholds_nf = config["thresholds"]
        medians_nf = json.loads((ROOT / config["primary_models"]["baseline_medians"]).read_text(encoding="utf-8"))
        scaler_nf = joblib.load(ROOT / config["primary_models"]["scaler"])
        if_nf = joblib.load(ROOT / config["primary_models"]["isolation_forest"])
        ae_nf = keras.models.load_model(ROOT / config["primary_models"]["autoencoder"], compile=False)

        df_unscaled = pd.read_csv(ROOT / "data" / "processed" / "features_unscaled.csv")
        df_unscaled["Time"] = pd.to_datetime(df_unscaled["Time"])

        # ── 1. Lead-Time Table (_noflat models, _v4) ────────────────────────
        res_v3_path = ROOT / "data" / "processed" / "injection_results_v3.csv"
        if res_v3_path.exists() and len(pd.read_csv(res_v3_path)) == 480:
            res_v4 = pd.read_csv(res_v3_path)
            log.info("Loaded existing injection_results_v3.csv (480 rows) for _v4 report")
        else:
            # Generate if missing
            test_df = df_unscaled[df_unscaled["split"] == "test"].copy()
            dev_gaps = compute_device_gaps(test_df)
            np.random.seed(SEED)
            res_v4, _ = run_sweep(
                df_unscaled, feat_cols, thresholds_nf, medians_nf, scaler_nf, if_nf, ae_nf,
                dev_gaps,
                magnitudes=[10.0, 20.0, 30.0, 40.0],
                lengths=[10, 20, 30],
                trials_per_combo=40,
            )

        # Save as _v4
        out_v4_path = ROOT / "data" / "processed" / "injection_results_v4.csv"
        res_v4.to_csv(out_v4_path, index=False)
        log.info("Saved %s (%d rows)", out_v4_path.name, len(res_v4))

        # Print lead-time table
        rng = np.random.default_rng(SEED)
        print("\n" + "=" * 115)
        print("TABLE 1: LEAD-TIME REPORTING (_noflat Primary Models, 480 Trials, 95% Bootstrap CIs)")
        print("=" * 115)
        header = (
            f"{'Ramp Mag':<9} | {'Length':<6} | {'Model':<16} | {'n_trials':<8} | "
            f"{'n_static':<8} | {'n_alert<stat':<12} | {'frac_alert_stat_never':<22} | "
            f"{'Median Lead Passes [95% CI]':<26}"
        )
        print(header)
        print("-" * 115)

        for mag in [10.0, 20.0, 30.0, 40.0]:
            for L in [10, 20, 30]:
                sub = res_v4[(res_v4["ramp_magnitude_degC"] == mag) & (res_v4["ramp_length_passes"] == L)]
                n_trials = len(sub)
                static_fired_mask = sub["static_pass"] != "never"
                n_static_fired = int(static_fired_mask.sum())

                for model_name, pfx in [("IsolationForest", "if"), ("Autoencoder", "ae")]:
                    alert_fired_mask = sub[f"{pfx}_alert_pass"] != "never"
                    p_alert = pd.to_numeric(sub[f"{pfx}_alert_pass"], errors="coerce")
                    p_static = pd.to_numeric(sub["static_pass"], errors="coerce")

                    both_fired = alert_fired_mask & static_fired_mask
                    alert_before_static = both_fired & (p_alert < p_static)
                    n_before = int(alert_before_static.sum())

                    alert_stat_never = alert_fired_mask & (~static_fired_mask)
                    frac_stat_never = float(alert_stat_never.sum() / n_trials * 100.0)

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

        # ── 2. Headline Numbers: Clean-Test FPR ─────────────────────────────
        scores_v3 = pd.read_csv(ROOT / "data" / "processed" / "scores_v3.csv")
        test_scores = scores_v3[scores_v3["split"] == "test"].copy()
        test_unscaled = df_unscaled[df_unscaled["split"] == "test"].copy()

        # Recompute Temp_Resid_Rake under _noflat medians
        test_unscaled["Temp_Resid_Rake_nf"] = test_unscaled["Max_Temp"] - test_unscaled.apply(
            lambda r: _lookup_baseline(r, medians_nf), axis=1
        )

        merged = test_scores.merge(
            test_unscaled[["row_id", "Temp_Resid_Rake_nf"]],
            on="row_id", how="left",
        )
        n_test = len(merged)

        if_w_nf = thresholds_nf["isolation_forest"]["watch"]
        if_a_nf = thresholds_nf["isolation_forest"]["alert"]
        ae_w_nf = thresholds_nf["autoencoder"]["watch"]
        ae_a_nf = thresholds_nf["autoencoder"]["alert"]

        # Unrestricted
        if_w_mask = merged["if_score_noflat"] >= if_w_nf
        if_a_mask = merged["if_score_noflat"] > if_a_nf
        ae_w_mask = merged["ae_score_noflat"] >= ae_w_nf
        ae_a_mask = merged["ae_score_noflat"] > ae_a_nf

        # Gated
        gate = merged["Temp_Resid_Rake_nf"] >= 5.0
        if_w_gated = if_w_mask & gate
        if_a_gated = if_a_mask & gate
        ae_w_gated = ae_w_mask & gate
        ae_a_gated = ae_a_mask & gate

        print("\n" + "=" * 80)
        print("HEADLINE NUMBERS: _NOFLAT PRIMARY MODEL (Clean Test, N=120)")
        print("=" * 80)
        fpr_rows = [
            ("IF Watch FPR (Unrestricted)", if_w_mask.sum(), n_test),
            ("IF Alert FPR (Unrestricted)", if_a_mask.sum(), n_test),
            ("IF Watch FPR (Gated >=5°C)", if_w_gated.sum(), n_test),
            ("IF Alert FPR (Gated >=5°C)", if_a_gated.sum(), n_test),
            ("AE Watch FPR (Unrestricted)", ae_w_mask.sum(), n_test),
            ("AE Alert FPR (Unrestricted)", ae_a_mask.sum(), n_test),
            ("AE Watch FPR (Gated >=5°C)", ae_w_gated.sum(), n_test),
            ("AE Alert FPR (Gated >=5°C)", ae_a_gated.sum(), n_test),
        ]
        for label, count, total in fpr_rows:
            pct = count / total * 100.0
            print(f"  {label:<40} {pct:6.2f}% ({count}/{total})")
        print("-" * 80)

        # ── 3. Headline Numbers: Sweep Detection Rates ──────────────────────
        n_sweep = len(res_v4)
        sweep_rows = [
            ("IF Sweep Watch Detection Rate (Ungated)",
             (res_v4["if_watch_pass"] != "never").sum(), n_sweep),
            ("IF Sweep Alert Detection Rate (Ungated)",
             (res_v4["if_alert_pass"] != "never").sum(), n_sweep),
            ("IF Sweep Watch Detection Rate (Gated)",
             (res_v4["if_gated_watch_pass"] != "never").sum(), n_sweep),
            ("IF Sweep Alert Detection Rate (Gated)",
             (res_v4["if_gated_alert_pass"] != "never").sum(), n_sweep),
            ("AE Sweep Watch Detection Rate (Ungated)",
             (res_v4["ae_watch_pass"] != "never").sum(), n_sweep),
            ("AE Sweep Alert Detection Rate (Ungated)",
             (res_v4["ae_alert_pass"] != "never").sum(), n_sweep),
            ("AE Sweep Watch Detection Rate (Gated)",
             (res_v4["ae_gated_watch_pass"] != "never").sum(), n_sweep),
            ("AE Sweep Alert Detection Rate (Gated)",
             (res_v4["ae_gated_alert_pass"] != "never").sum(), n_sweep),
        ]
        print("\nSWEEP DETECTION RATES: _NOFLAT PRIMARY MODEL (480 Trials)")
        print("-" * 80)
        for label, count, total in sweep_rows:
            pct = count / total * 100.0
            print(f"  {label:<45} {pct:5.1f}% ({count}/{total})")
        print("=" * 80)

        return 0

    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
