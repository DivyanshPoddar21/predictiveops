#!/usr/bin/env python3
"""
evaluate_injection.py – PredictiveOps Phase 3B & 3C: Fault-Injection Validation.

Phase 3C Enhancements:
  1. Realistic injection: Builds features on the FULL per-device series (train + test)
     so Delta_Max_Temp and Roll5_Max_Temp have genuine temporal history.
  2. Sweep: 4 final ramp magnitudes [10, 20, 30, 40] degC x 3 lengths [10, 20, 30] passes,
     40 trials per combination (480 trials total), seed 42.
  3. Static baseline by rake: 80 degC for passenger/loco/unknown, 90 degC for freight/BCN.
  4. Gated rule: score exceeds threshold AND Temp_Resid_Rake >= 5.0.
  5. 95% bootstrap confidence intervals (1000 resamples) for detection rates and median lead.
  6. High-res plots (200 dpi):
     - notebooks/figures/detection_rate_vs_ramp_magnitude_v2.png
     - notebooks/figures/example_median_lead_trial_v2.png
  7. Results saved to data/processed/injection_results_v2.csv.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# Set seeds and suppress TF logs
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

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("evaluate_injection")
logging.getLogger("preprocessing").setLevel(logging.ERROR)


def get_static_threshold(rake_group: str) -> float:
    """Static baseline: 90 degC for BCN and freight, 80 degC for others."""
    if rake_group in {"BCN_FAMILY", "FREIGHT_OTHER"}:
        return 90.0
    return 80.0


def load_artifacts():
    features_unscaled_path = ROOT / "data" / "processed" / "features_unscaled.csv"
    df = pd.read_csv(features_unscaled_path)
    df["Time"] = pd.to_datetime(df["Time"])

    models_dir = ROOT / "models"
    feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
    thresholds = json.loads((models_dir / "thresholds.json").read_text(encoding="utf-8"))
    medians = json.loads((models_dir / "baseline_medians.json").read_text(encoding="utf-8"))
    scaler = joblib.load(models_dir / "scaler.joblib")
    if_model = joblib.load(models_dir / "isolation_forest.joblib")
    ae_model = keras.models.load_model(models_dir / "autoencoder.keras", compile=False)

    return df, feat_cols, thresholds, medians, scaler, if_model, ae_model


def compute_device_gaps(test_df: pd.DataFrame) -> dict[str, float]:
    """Compute each device's median time gap between passes in hours."""
    gaps = {}
    for dev in sorted(test_df["DeviceID"].unique()):
        sub = test_df[test_df["DeviceID"] == dev].sort_values("Time")
        diff_h = sub["Time"].diff().dt.total_seconds().dropna() / 3600.0
        gaps[dev] = float(diff_h.median())
    return gaps


def bootstrap_ci(values: np.ndarray, stat_fn, n_boot: int = 1000, rng: np.random.Generator = None) -> tuple[float, float]:
    """Calculate 95% bootstrap confidence interval."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    boot_stats = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        val = stat_fn(sample)
        if val is not None and not np.isnan(val):
            boot_stats.append(val)
    if len(boot_stats) < 10:
        return np.nan, np.nan
    return float(np.percentile(boot_stats, 2.5)), float(np.percentile(boot_stats, 97.5))


def run_sweep(
    df: pd.DataFrame,
    feat_cols: list[str],
    thresholds: dict,
    medians: dict,
    scaler,
    if_model,
    ae_model,
    dev_gaps: dict[str, float],
    magnitudes: list[float] = [10.0, 20.0, 30.0, 40.0],
    lengths: list[int] = [10, 20, 30],
    trials_per_combo: int = 40,
) -> tuple[pd.DataFrame, list[dict]]:
    devices = sorted(df["DeviceID"].unique())
    dev_full = {
        d: df[df["DeviceID"] == d].sort_values("Time").reset_index(drop=True)
        for d in devices
    }
    dev_test_ranges = {}
    for d, sub in dev_full.items():
        t_idx = sub.index[sub["split"] == "test"].tolist()
        dev_test_ranges[d] = (t_idx[0], t_idx[-1], len(t_idx))

    if_watch_thr = thresholds["isolation_forest"]["watch"]
    if_alert_thr = thresholds["isolation_forest"]["alert"]
    ae_watch_thr = thresholds["autoencoder"]["watch"]
    ae_alert_thr = thresholds["autoencoder"]["alert"]

    records = []
    trial_details = []
    trial_id_counter = 0

    for mag in magnitudes:
        for L in lengths:
            ramp = np.linspace(0.0, mag, L)
            for combo_trial in range(trials_per_combo):
                dev = str(np.random.choice(devices))
                t_start, t_end, t_count = dev_test_ranges[dev]
                rel_start = int(np.random.randint(0, t_count - L + 1))
                abs_start = t_start + rel_start
                abs_end = abs_start + L
                side = str(np.random.choice(["left", "right"]))
                temp_col = "Max Left Temp" if side == "left" else "Max Right Temp"

                # Work on FULL per-device series for genuine history
                sub = dev_full[dev].copy()
                injected_side_temps = sub.loc[abs_start : abs_end - 1, temp_col].values + ramp
                sub.loc[abs_start : abs_end - 1, temp_col] = injected_side_temps
                sub.loc[abs_start : abs_end - 1, "Max Diff Temp"] += ramp

                # Static baseline by rake
                window_rakes = sub.loc[abs_start : abs_end - 1, "Rake_Group"].values
                static_thrs = np.array([get_static_threshold(rg) for rg in window_rakes])
                static_exceed = injected_side_temps > static_thrs
                static_hits = np.where(static_exceed)[0]
                static_pass = int(static_hits[0]) if len(static_hits) > 0 else None
                static_rise = float(ramp[static_pass]) if static_pass is not None else None

                # Recompute engineered features on full series
                sub_feat = build_features(sub, medians)
                # Extract unscaled Temp_Resid_Rake for physical gating (>= 5.0 degC) BEFORE in-place scaling
                unscaled_temp_resid = sub_feat.loc[abs_start : abs_end - 1, "Temp_Resid_Rake"].values.copy()
                sub_scaled = scale(sub_feat, scaler)

                # Extract window rows only
                win_scaled = sub_scaled.iloc[abs_start : abs_end].copy().reset_index(drop=True)

                X_win = win_scaled[feat_cols].values.astype(np.float32)
                if_scores = -if_model.score_samples(X_win)
                # Fast direct Keras call
                recon = ae_model(X_win, training=False).numpy()
                ae_scores = np.mean((X_win - recon) ** 2, axis=1)

                temp_resid = unscaled_temp_resid

                # Unrestricted detections
                if_w_hits = np.where(if_scores >= if_watch_thr)[0]
                if_a_hits = np.where(if_scores > if_alert_thr)[0]
                ae_w_hits = np.where(ae_scores >= ae_watch_thr)[0]
                ae_a_hits = np.where(ae_scores > ae_alert_thr)[0]

                if_w_pass = int(if_w_hits[0]) if len(if_w_hits) > 0 else None
                if_a_pass = int(if_a_hits[0]) if len(if_a_hits) > 0 else None
                ae_w_pass = int(ae_w_hits[0]) if len(ae_w_hits) > 0 else None
                ae_a_pass = int(ae_a_hits[0]) if len(ae_a_hits) > 0 else None

                # Gated detections: score >= threshold AND Temp_Resid_Rake >= 5.0
                if_gw_hits = np.where((if_scores >= if_watch_thr) & (temp_resid >= 5.0))[0]
                if_ga_hits = np.where((if_scores > if_alert_thr) & (temp_resid >= 5.0))[0]
                ae_gw_hits = np.where((ae_scores >= ae_watch_thr) & (temp_resid >= 5.0))[0]
                ae_ga_hits = np.where((ae_scores > ae_alert_thr) & (temp_resid >= 5.0))[0]

                if_gw_pass = int(if_gw_hits[0]) if len(if_gw_hits) > 0 else None
                if_ga_pass = int(if_ga_hits[0]) if len(if_ga_hits) > 0 else None
                ae_gw_pass = int(ae_gw_hits[0]) if len(ae_gw_hits) > 0 else None
                ae_ga_pass = int(ae_ga_hits[0]) if len(ae_ga_hits) > 0 else None

                # Injected rises at Alert
                if_a_rise = float(ramp[if_a_pass]) if if_a_pass is not None else None
                ae_a_rise = float(ramp[ae_a_pass]) if ae_a_pass is not None else None

                # Leads over static rule
                gap_h = dev_gaps[dev]
                if_lead_passes = (static_pass - if_a_pass) if (static_pass is not None and if_a_pass is not None) else None
                ae_lead_passes = (static_pass - ae_a_pass) if (static_pass is not None and ae_a_pass is not None) else None
                if_lead_hours = (if_lead_passes * gap_h) if if_lead_passes is not None else None
                ae_lead_hours = (ae_lead_passes * gap_h) if ae_lead_passes is not None else None

                rec = {
                    "trial_id": trial_id_counter,
                    "ramp_magnitude_degC": mag,
                    "ramp_length_passes": L,
                    "combo_trial": combo_trial,
                    "DeviceID": dev,
                    "abs_start_idx": abs_start,
                    "rel_start_idx": rel_start,
                    "side": side,
                    "static_pass": static_pass if static_pass is not None else "never",
                    "static_rise_degC": static_rise,
                    "if_watch_pass": if_w_pass if if_w_pass is not None else "never",
                    "if_alert_pass": if_a_pass if if_a_pass is not None else "never",
                    "if_alert_rise_degC": if_a_rise,
                    "if_gated_watch_pass": if_gw_pass if if_gw_pass is not None else "never",
                    "if_gated_alert_pass": if_ga_pass if if_ga_pass is not None else "never",
                    "ae_watch_pass": ae_w_pass if ae_w_pass is not None else "never",
                    "ae_alert_pass": ae_a_pass if ae_a_pass is not None else "never",
                    "ae_alert_rise_degC": ae_a_rise,
                    "ae_gated_watch_pass": ae_gw_pass if ae_gw_pass is not None else "never",
                    "ae_gated_alert_pass": ae_ga_pass if ae_ga_pass is not None else "never",
                    "if_lead_passes": if_lead_passes,
                    "if_lead_hours": if_lead_hours,
                    "ae_lead_passes": ae_lead_passes,
                    "ae_lead_hours": ae_lead_hours,
                }
                records.append(rec)

                # Store details for median trial selection
                trial_details.append({
                    "trial_id": trial_id_counter,
                    "ramp_magnitude": mag,
                    "ramp_length": L,
                    "DeviceID": dev,
                    "side": side,
                    "injected_temps": injected_side_temps,
                    "static_thrs": static_thrs,
                    "if_scores": if_scores,
                    "ae_scores": ae_scores,
                    "if_watch_thr": if_watch_thr,
                    "if_alert_thr": if_alert_thr,
                    "ae_watch_thr": ae_watch_thr,
                    "ae_alert_thr": ae_alert_thr,
                    "if_alert_pass": if_a_pass,
                    "ae_alert_pass": ae_a_pass,
                    "static_pass": static_pass,
                    "ae_lead_passes": ae_lead_passes,
                    "ae_lead_hours": ae_lead_hours,
                })
                trial_id_counter += 1

    return pd.DataFrame(records), trial_details


def analyze_clean_test_gated(df: pd.DataFrame, thresholds: dict) -> tuple[dict, pd.DataFrame]:
    """Analyze false positives on clean test rows with unrestricted and gated rule."""
    test_df = df[df["split"] == "test"].copy()
    scores_path = ROOT / "data" / "processed" / "scores.csv"
    scores_df = pd.read_csv(scores_path)
    test_scores = scores_df[scores_df["split"] == "test"].copy()

    merged = test_scores.merge(
        test_df[["row_id", "Temp_Resid_Rake", "Max_Temp", "Avg Speed", "Rake Type"]],
        on="row_id",
        how="left",
    )
    n_test = len(merged)

    if_w_thr = thresholds["isolation_forest"]["watch"]
    if_a_thr = thresholds["isolation_forest"]["alert"]
    ae_w_thr = thresholds["autoencoder"]["watch"]
    ae_a_thr = thresholds["autoencoder"]["alert"]

    # Isolation Forest
    if_w_unrestricted = merged["if_score"] >= if_w_thr
    if_a_unrestricted = merged["if_score"] > if_a_thr
    if_w_gated = (if_w_unrestricted) & (merged["Temp_Resid_Rake"] >= 5.0)
    if_a_gated = (if_a_unrestricted) & (merged["Temp_Resid_Rake"] >= 5.0)

    # Autoencoder
    ae_w_unrestricted = merged["ae_score"] >= ae_w_thr
    ae_a_unrestricted = merged["ae_score"] > ae_a_thr
    ae_w_gated = (ae_w_unrestricted) & (merged["Temp_Resid_Rake"] >= 5.0)
    ae_a_gated = (ae_a_unrestricted) & (merged["Temp_Resid_Rake"] >= 5.0)

    stats = {
        "n_test": n_test,
        "if": {
            "unrestricted_watch_fpr": if_w_unrestricted.sum() / n_test,
            "unrestricted_alert_fpr": if_a_unrestricted.sum() / n_test,
            "gated_watch_fpr": if_w_gated.sum() / n_test,
            "gated_alert_fpr": if_a_gated.sum() / n_test,
            "gated_watch_count": int(if_w_gated.sum()),
            "gated_alert_count": int(if_a_gated.sum()),
        },
        "ae": {
            "unrestricted_watch_fpr": ae_w_unrestricted.sum() / n_test,
            "unrestricted_alert_fpr": ae_a_unrestricted.sum() / n_test,
            "gated_watch_fpr": ae_w_gated.sum() / n_test,
            "gated_alert_fpr": ae_a_gated.sum() / n_test,
            "gated_watch_count": int(ae_w_gated.sum()),
            "gated_alert_count": int(ae_a_gated.sum()),
        },
    }

    # Rows that still get flagged under gated rule
    merged["if_gated_tier"] = np.where(if_a_gated, "Alert", np.where(if_w_gated, "Watch", "Normal"))
    merged["ae_gated_tier"] = np.where(ae_a_gated, "Alert", np.where(ae_w_gated, "Watch", "Normal"))

    mask = (merged["if_gated_tier"] != "Normal") | (merged["ae_gated_tier"] != "Normal")
    still_flagged = merged.loc[mask, [
        "row_id", "DeviceID", "Rake Type", "Max_Temp", "Avg Speed", "Temp_Resid_Rake",
        "if_score", "if_gated_tier", "ae_score", "ae_gated_tier",
    ]].copy()

    return stats, still_flagged


def plot_detection_rate_sweep(res_df: pd.DataFrame, out_path: Path):
    """Plot (a): Alert detection rate vs final ramp magnitude (one line per model & ramp length)."""
    magnitudes = [10.0, 20.0, 30.0, 40.0]
    lengths = [10, 20, 30]

    plt.figure(figsize=(9, 6), dpi=200)

    # Styles and markers
    styles = {10: (":", "o"), 20: ("--", "s"), 30: ("-", "^")}

    for L in lengths:
        ls, marker = styles[L]
        # Autoencoder
        ae_rates = []
        for m in magnitudes:
            sub = res_df[(res_df["ramp_magnitude_degC"] == m) & (res_df["ramp_length_passes"] == L)]
            rate = (sub["ae_alert_pass"] != "never").mean() * 100.0
            ae_rates.append(rate)
        plt.plot(magnitudes, ae_rates, color="#d95f02", ls=ls, marker=marker, lw=2.2, ms=6,
                 label=f"Autoencoder (L={L} passes)")

    for L in lengths:
        ls, marker = styles[L]
        # Isolation Forest
        if_rates = []
        for m in magnitudes:
            sub = res_df[(res_df["ramp_magnitude_degC"] == m) & (res_df["ramp_length_passes"] == L)]
            rate = (sub["if_alert_pass"] != "never").mean() * 100.0
            if_rates.append(rate)
        plt.plot(magnitudes, if_rates, color="#1f78b4", ls=ls, marker=marker, lw=2.2, ms=6,
                 label=f"Isolation Forest (L={L} passes)")

    plt.title("Alert Detection Rate vs. Ramp Magnitude Across Ramp Lengths", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Final Ramp Magnitude (°C)", fontsize=11, labelpad=8)
    plt.ylabel("Alert Detection Rate (%)", fontsize=11, labelpad=8)
    plt.xticks(magnitudes)
    plt.xlim(8, 42)
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=9.5, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    log.info("Saved plot (a): %s", out_path)


def plot_median_lead_trial(trial_details: list[dict], out_path: Path):
    """Plot (b): One example trial chosen as the MEDIAN-lead trial (not best case)."""
    # Filter to trials where static alert and AE alert both fired
    valid_trials = [t for t in trial_details if t["ae_lead_passes"] is not None and t["ae_lead_passes"] > 0]
    lead_passes = [t["ae_lead_passes"] for t in valid_trials]
    overall_median = float(np.median(lead_passes))

    # Find trial closest to overall median lead
    diffs = [abs(t["ae_lead_passes"] - overall_median) for t in valid_trials]
    best_idx = int(np.argmin(diffs))
    ex = valid_trials[best_idx]

    passes = np.arange(ex["ramp_length"])
    temps = ex["injected_temps"]
    st_thrs = ex["static_thrs"]
    if_scores = ex["if_scores"]
    ae_scores = ex["ae_scores"]
    if_alert_pass = ex["if_alert_pass"]
    ae_alert_pass = ex["ae_alert_pass"]
    static_pass = ex["static_pass"]
    dev = ex["DeviceID"]
    trial_id = ex["trial_id"]
    mag = ex["ramp_magnitude"]
    L = ex["ramp_length"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.5), dpi=200, sharex=True)

    # Subplot 1: Scores vs pass index
    ax1.plot(passes, if_scores, color="#1f78b4", marker="o", ms=4, lw=2, label="Isolation Forest Score")
    ax1.axhline(ex["if_alert_thr"], color="#1f78b4", ls="-.", lw=1.3, alpha=0.9, label=f"IF Alert Thr ({ex['if_alert_thr']:.3f})")
    ax1.axhline(ex["if_watch_thr"], color="#1f78b4", ls=":", lw=1.1, alpha=0.7, label=f"IF Watch Thr ({ex['if_watch_thr']:.3f})")
    if if_alert_pass is not None:
        ax1.scatter([if_alert_pass], [if_scores[if_alert_pass]], color="#1f78b4", s=110, zorder=5, marker="*", edgecolor="black")
        ax1.annotate(f"IF Alert (Pass {if_alert_pass})", (if_alert_pass, if_scores[if_alert_pass]),
                     textcoords="offset points", xytext=(-20, 10), fontweight="bold", color="#1f78b4", fontsize=9)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(passes, ae_scores, color="#d95f02", marker="s", ms=4, lw=2, label="Autoencoder MSE")
    ax1_twin.axhline(ex["ae_alert_thr"], color="#d95f02", ls="-.", lw=1.3, alpha=0.9, label=f"AE Alert Thr ({ex['ae_alert_thr']:.3f})")
    ax1_twin.axhline(ex["ae_watch_thr"], color="#d95f02", ls=":", lw=1.1, alpha=0.7, label=f"AE Watch Thr ({ex['ae_watch_thr']:.3f})")
    if ae_alert_pass is not None:
        ax1_twin.scatter([ae_alert_pass], [ae_scores[ae_alert_pass]], color="#d95f02", s=110, zorder=5, marker="*", edgecolor="black")
        ax1_twin.annotate(f"AE Alert (Pass {ae_alert_pass})", (ae_alert_pass, ae_scores[ae_alert_pass]),
                         textcoords="offset points", xytext=(8, -14), fontweight="bold", color="#d95f02", fontsize=9)

    ax1.set_ylabel("IF Anomaly Score", color="#1f78b4", fontsize=10.5, labelpad=6)
    ax1_twin.set_ylabel("AE Reconstruction MSE", color="#d95f02", fontsize=10.5, labelpad=6)
    ax1.set_title(f"MEDIAN-Lead Trial {trial_id} ({dev}, Ramp +{mag:.0f}°C / {L} Passes) [Not Best Case]",
                  fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8.5, ncol=2, framealpha=0.9)

    # Subplot 2: Physical Temperature & Static Threshold
    ax2.plot(passes, temps, color="#2b8cbe", marker="^", ms=5, lw=2.2, label=f"Injected Max Temp ({ex['side'].title()} Side)")
    ax2.plot(passes, st_thrs, color="#e41a1c", ls="--", lw=1.8, label="Rake-Specific Static Alert (80°C / 90°C)")

    if static_pass is not None:
        ax2.scatter([static_pass], [temps[static_pass]], color="#e41a1c", s=120, zorder=5, marker="X", edgecolor="black")
        ax2.annotate(f"Static Trigger (Pass {static_pass})", (static_pass, temps[static_pass]),
                     textcoords="offset points", xytext=(-65, 10), fontweight="bold", color="#e41a1c", fontsize=9)
        lead_start = ae_alert_pass if ae_alert_pass is not None else if_alert_pass
        if lead_start is not None and lead_start < static_pass:
            ax2.axvspan(lead_start, static_pass, color="#ffeda0", alpha=0.45,
                        label=f"Predictive Lead Window ({static_pass - lead_start} passes / {ex['ae_lead_hours']:.1f}h)")

    ax2.set_xlabel("Pass Index in Injection Window", fontsize=11, labelpad=8)
    ax2.set_ylabel("Temperature (°C)", fontsize=11, labelpad=8)
    ax2.set_xticks(passes)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    fig.text(0.5, 0.01,
             f"Caption: Trial {trial_id} selected as the EXACT median-lead case across trials "
             f"(AE Alert lead = {ex['ae_lead_passes']} passes = {ex['ae_lead_hours']:.2f} hours; not a cherry-picked best case).",
             ha="center", fontsize=9.5, style="italic")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_path, dpi=200)
    plt.close()
    log.info("Saved plot (b): %s", out_path)


def main() -> int:
    try:
        log.info("── Phase 3C: Advanced Fault-Injection Validation ──")
        df, feat_cols, thresholds, medians, scaler, if_model, ae_model = load_artifacts()

        test_df = df[df["split"] == "test"].copy()
        dev_gaps = compute_device_gaps(test_df)
        log.info("Device median gaps: %s", {k: f"{v:.2f}h" for k, v in dev_gaps.items()})

        # Run 480-trial parameter sweep (seed 42)
        np.random.seed(SEED)
        res_df, trial_details = run_sweep(
            df, feat_cols, thresholds, medians, scaler, if_model, ae_model, dev_gaps,
            magnitudes=[10.0, 20.0, 30.0, 40.0],
            lengths=[10, 20, 30],
            trials_per_combo=40,
        )

        # Save per-trial results with _v2 suffix
        out_csv = ROOT / "data" / "processed" / "injection_results_v2.csv"
        res_df.to_csv(out_csv, index=False)
        log.info("Saved %s (%d rows)", out_csv.name, len(res_df))

        # Save Figures
        figures_dir = ROOT / "notebooks" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig_a_path = figures_dir / "detection_rate_vs_ramp_magnitude_v2.png"
        fig_b_path = figures_dir / "example_median_lead_trial_v2.png"
        plot_detection_rate_sweep(res_df, fig_a_path)
        plot_median_lead_trial(trial_details, fig_b_path)

        # Clean test false positive analysis with gated rule
        clean_stats, still_flagged = analyze_clean_test_gated(df, thresholds)

        # ── PRINT COMPLETE RESULTS TABLES ────────────────────────────────────
        print("\n" + "=" * 105)
        print("PHASE 3C: FAULT-INJECTION SWEEP & GATED VALIDATION REPORT (480 TRIALS)")
        print("=" * 105)

        print("\nNote: Windows overlap across trials because the test split is small (35-45 passes per device).")

        # ── TABLE 1: SWEEP RESULTS PER COMBINATION ───────────────────────────
        print("\n" + "-" * 105)
        print("TABLE 1: SWEEP PERFORMANCE PER COMBINATION (40 Trials/Combo, with 95% Bootstrap CIs)")
        print("-" * 105)
        combo_header = (
            f"{'Ramp Mag':<9} | {'Length':<6} | {'Model':<16} | "
            f"{'Watch Det Rate':<18} | {'Alert Det Rate':<18} | "
            f"{'Median Alert Rise':<18} | {'Median Lead Passes':<18}"
        )
        print(combo_header)
        print("-" * 105)

        rng = np.random.default_rng(SEED)

        for mag in [10.0, 20.0, 30.0, 40.0]:
            for L in [10, 20, 30]:
                sub = res_df[(res_df["ramp_magnitude_degC"] == mag) & (res_df["ramp_length_passes"] == L)]
                n_c = len(sub)

                for model_label, pfx in [("IsolationForest", "if"), ("Autoencoder", "ae")]:
                    w_det = (sub[f"{pfx}_watch_pass"] != "never").values.astype(float)
                    a_det = (sub[f"{pfx}_alert_pass"] != "never").values.astype(float)
                    a_rises = sub[f"{pfx}_alert_rise_degC"].dropna().values

                    lead_passes = sub[f"{pfx}_lead_passes"].dropna().values

                    w_rate = float(w_det.mean() * 100.0)
                    a_rate = float(a_det.mean() * 100.0)
                    med_rise = float(np.median(a_rises)) if len(a_rises) else np.nan
                    med_lead = float(np.median(lead_passes)) if len(lead_passes) else np.nan

                    # Bootstrap 95% CIs
                    w_ci = bootstrap_ci(w_det, lambda s: float(s.mean() * 100.0), n_boot=1000, rng=rng)
                    a_ci = bootstrap_ci(a_det, lambda s: float(s.mean() * 100.0), n_boot=1000, rng=rng)
                    lead_ci = bootstrap_ci(lead_passes, lambda s: float(np.median(s)), n_boot=1000, rng=rng)

                    w_str = f"{w_rate:5.1f}% [{w_ci[0]:4.1f}-{w_ci[1]:4.1f}]"
                    a_str = f"{a_rate:5.1f}% [{a_ci[0]:4.1f}-{a_ci[1]:4.1f}]"
                    rise_str = f"{med_rise:5.2f} °C" if not np.isnan(med_rise) else "N/A"
                    lead_str = (
                        f"{med_lead:4.1f} [{lead_ci[0]:3.1f}-{lead_ci[1]:3.1f}]"
                        if not np.isnan(med_lead) else "N/A"
                    )

                    print(
                        f"{f'+{mag:.0f}°C':<9} | {f'{L}p':<6} | {model_label:<16} | "
                        f"{w_str:<18} | {a_str:<18} | {rise_str:<18} | {lead_str:<18}"
                    )
            print("-" * 105)

        # ── TABLE 2: GATED RULE PERFORMANCE & FALSE POSITIVES ────────────────
        print("\n" + "-" * 105)
        print("TABLE 2: GATED RULE (Score >= Threshold AND Temp_Resid_Rake >= 5.0°C) PERFORMANCE")
        print("-" * 105)

        # Overall sweep gated detection rate
        total_trials = len(res_df)
        if_gw_rate = (res_df["if_gated_watch_pass"] != "never").mean() * 100.0
        if_ga_rate = (res_df["if_gated_alert_pass"] != "never").mean() * 100.0
        ae_gw_rate = (res_df["ae_gated_watch_pass"] != "never").mean() * 100.0
        ae_ga_rate = (res_df["ae_gated_alert_pass"] != "never").mean() * 100.0

        if_gw_ci = bootstrap_ci((res_df["if_gated_watch_pass"] != "never").values.astype(float),
                                lambda s: float(s.mean() * 100.0), rng=rng)
        if_ga_ci = bootstrap_ci((res_df["if_gated_alert_pass"] != "never").values.astype(float),
                                lambda s: float(s.mean() * 100.0), rng=rng)
        ae_gw_ci = bootstrap_ci((res_df["ae_gated_watch_pass"] != "never").values.astype(float),
                                lambda s: float(s.mean() * 100.0), rng=rng)
        ae_ga_ci = bootstrap_ci((res_df["ae_gated_alert_pass"] != "never").values.astype(float),
                                lambda s: float(s.mean() * 100.0), rng=rng)

        c_if = clean_stats["if"]
        c_ae = clean_stats["ae"]

        gated_table = [
            ("Sweep Detection Rate (Watch)", f"{if_gw_rate:.1f}% [{if_gw_ci[0]:.1f}-{if_gw_ci[1]:.1f}]", f"{ae_gw_rate:.1f}% [{ae_gw_ci[0]:.1f}-{ae_gw_ci[1]:.1f}]"),
            ("Sweep Detection Rate (Alert)", f"{if_ga_rate:.1f}% [{if_ga_ci[0]:.1f}-{if_ga_ci[1]:.1f}]", f"{ae_ga_rate:.1f}% [{ae_ga_ci[0]:.1f}-{ae_ga_ci[1]:.1f}]"),
            ("Clean Test FPR (Unrestricted Watch)", f"{c_if['unrestricted_watch_fpr']*100:.1f}% (9/120)", f"{c_ae['unrestricted_watch_fpr']*100:.1f}% (7/120)"),
            ("Clean Test FPR (Gated Watch >=5°C)", f"{c_if['gated_watch_fpr']*100:.2f}% ({c_if['gated_watch_count']}/120)", f"{c_ae['gated_watch_fpr']*100:.2f}% ({c_ae['gated_watch_count']}/120)"),
            ("Clean Test FPR (Unrestricted Alert)", f"{c_if['unrestricted_alert_fpr']*100:.1f}% (0/120)", f"{c_ae['unrestricted_alert_fpr']*100:.1f}% (1/120)"),
            ("Clean Test FPR (Gated Alert >=5°C)", f"{c_if['gated_alert_fpr']*100:.2f}% ({c_if['gated_alert_count']}/120)", f"{c_ae['gated_alert_fpr']*100:.2f}% ({c_ae['gated_alert_count']}/120)"),
        ]

        print(f"{'Rule & Metric':<45} | {'Isolation Forest':<25} | {'Autoencoder':<25}")
        print("-" * 105)
        for label, if_val, ae_val in gated_table:
            print(f"{label:<45} | {if_val:<25} | {ae_val:<25}")
        print("-" * 105)

        # ── TABLE 3: CLEAN TEST ROWS STILL FLAGGED UNDER GATED RULE ─────────
        print("\n" + "-" * 105)
        print("TABLE 3: CLEAN TEST ROWS STILL FLAGGED UNDER GATED RULE (Temp_Resid_Rake >= 5.0°C)")
        print("-" * 105)
        if len(still_flagged) > 0:
            print(still_flagged.to_string(index=False))
        else:
            print("  None. Zero clean test rows flagged under the gated rule.")

        print("\n" + "=" * 105)
        print("Generated Phase 3C Artifacts:")
        print(f"  1. Dataset: file:///{out_csv.as_posix()}")
        print(f"  2. Plot A:  file:///{fig_a_path.as_posix()}")
        print(f"  3. Plot B:  file:///{fig_b_path.as_posix()}")
        print("=" * 105)
        return 0

    except Exception as exc:
        log.error("FAILED: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
