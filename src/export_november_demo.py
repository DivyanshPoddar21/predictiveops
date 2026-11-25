#!/usr/bin/env python3
"""
export_november_demo.py – Export precomputed JSON datasets for the November dashboard.

Generates:
  1. public/demo/nov/overview.json
  2. public/demo/nov/inspected_event.json
  3. public/demo/nov/data_quality.json
  4. public/demo/nov/retrain_experiment.json
  5. public/demo/nov/calibration_agreement.json
  6. public/demo/nov/passes_{DeviceID}_week{week}.json (21 files: 3 devices x 7 weeks)
  7. Updates public/demo/manifest.json with all files.

All numbers are derived from verified pipeline outputs:
  - data/raw/november/131126_133003_train_summary.csv
  - data/raw/050626_175011_train_summary.xlsx
  - runs/nov_frozen/scores.csv & results.json
  - runs/calibration/calibration_summary.json
  - runs/combined_v2/comparison/*.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.preprocessing import _classify_rake
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
DEMO_DIR = ROOT / "public" / "demo"
NOV_DIR = DEMO_DIR / "nov"


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Calculate Wilson score interval 95% for binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (round(max(0.0, (center - margin) * 100), 2), round(min(100.0, (center + margin) * 100), 2))


def sanitize_remark(remark_str: str) -> str:
    """Remove personal names, staff designations, and yard roles, keeping neutral operational remark."""
    if not remark_str or pd.isna(remark_str):
        return ""
    s = str(remark_str)
    # If contains inspection note, return clean standard neutral string
    if "checked" in s.lower() and "limit" in s.lower():
        return "checked and found all axle temp within limit"
    # Filter privacy keywords
    for bad in ["Ashutosh", "Prakash", "SSE", "CCNL", "MLDT"]:
        s = s.replace(bad, "")
    return s.strip()


def export_november_data(
    nov_dir: Path = NOV_DIR,
    update_manifest: bool = True,
    cal_summary_path: Path = RUNS_DIR / "calibration" / "calibration_summary.json",
):
    nov_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw November CSV and June workbook...")
    EXPECTED_COLS = [
        "DeviceID", "Time", "Train Dir", "Rake Type", "Coach Count", "Axle Count",
        "Max Right Temp", "Max Left Temp", "Max Diff Temp", "Avg Speed",
        "Train No", "Train Name", "Remarks",
    ]
    df_raw_nov = pd.read_csv(DATA_DIR / "raw" / "november" / "131126_133003_train_summary.csv", index_col=False)
    df_raw_nov = df_raw_nov.iloc[:, :len(EXPECTED_COLS)]
    df_raw_nov.columns = EXPECTED_COLS

    df_june = pd.read_excel(DATA_DIR / "raw" / "050626_175011_train_summary.xlsx")
    june_rake_types = set(df_june["Rake Type"].dropna().astype(str).str.strip().unique())

    # Standardize time for raw nov
    def _parse_time(x):
        if pd.isna(x):
            return pd.NaT
        s = str(x).strip().replace("T", " ")
        t = pd.to_datetime(s, format="%d-%m-%Y %H:%M:%S", errors="coerce")
        if pd.isna(t):
            t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        if pd.isna(t):
            t = pd.to_datetime(s, errors="coerce")
        return t

    df_raw_nov["Time_parsed"] = df_raw_nov["Time"].apply(_parse_time)
    df_raw_nov["Time_iso"] = df_raw_nov["Time_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Drop duplicates on DeviceID + Time_iso
    df_raw_clean = df_raw_nov.drop_duplicates(subset=["DeviceID", "Time_iso"]).copy()

    df_scores = pd.read_csv(RUNS_DIR / "nov_frozen" / "scores.csv")
    assert len(df_scores) == 4412, f"Expected 4412 frozen scores, got {len(df_scores)}"

    # Merge scores with raw attributes on DeviceID + Time
    merged = pd.merge(df_scores, df_raw_clean, left_on=["DeviceID", "Time"], right_on=["DeviceID", "Time_iso"], suffixes=("", "_raw"))
    assert len(merged) == 4412, f"Expected 4412 merged passes, got {len(merged)}"

    merged["Time_dt"] = pd.to_datetime(merged["Time"])
    merged["week"] = merged["Time_dt"].dt.isocalendar().week
    merged["date"] = merged["Time_dt"].dt.date.astype(str)
    merged["combined_health"] = merged[["ae_health", "if_health"]].min(axis=1)

    # 1. OVERVIEW.JSON
    print("Building overview.json...")
    devices = sorted(merged["DeviceID"].unique().tolist())
    weeks = sorted(merged["week"].unique().tolist())

    per_device = {}
    for dev in devices:
        sub = merged[merged["DeviceID"] == dev]
        per_device[dev] = {
            "total_passes": int(len(sub)),
            "normal": int((sub["combined_tier"] == "Normal").sum()),
            "watch": int((sub["combined_tier"] == "Watch").sum()),
            "alert": int((sub["combined_tier"] == "Alert").sum()),
            "pattern_anomalies": int(sub["pattern_anomaly"].sum()),
            "static_exceeded": int(sub["static_exceeded"].sum()),
        }

    per_week = []
    for wk in weeks:
        sub_wk = merged[merged["week"] == wk]
        min_dt = sub_wk["Time_dt"].min().strftime("%d %b")
        max_dt = sub_wk["Time_dt"].max().strftime("%d %b")
        wk_dict = {
            "week": int(wk),
            "date_range": f"{min_dt} - {max_dt}",
            "total_passes": int(len(sub_wk)),
            "device_counts": {dev: int((sub_wk["DeviceID"] == dev).sum()) for dev in devices},
            "tiers": {
                "normal": int((sub_wk["combined_tier"] == "Normal").sum()),
                "watch": int((sub_wk["combined_tier"] == "Watch").sum()),
                "alert": int((sub_wk["combined_tier"] == "Alert").sum()),
            },
            "pattern_anomalies": int(sub_wk["pattern_anomaly"].sum()),
            "static_exceeded": int(sub_wk["static_exceeded"].sum()),
        }
        per_week.append(wk_dict)

    daily_strip = []
    for dt, group in merged.groupby("date", sort=True):
        dt_obj = pd.to_datetime(dt)
        daily_strip.append({
            "date": dt,
            "day_label": dt_obj.strftime("%d %b"),
            "total_passes": int(len(group)),
            "min_health": round(float(group["combined_health"].min()), 3),
            "min_ae_health": round(float(group["ae_health"].min()), 3),
            "min_if_health": round(float(group["if_health"].min()), 3),
            "watch_count": int((group["combined_tier"] == "Watch").sum()),
            "alert_count": int((group["combined_tier"] == "Alert").sum()),
            "pattern_anomaly_count": int(group["pattern_anomaly"].sum()),
        })

    overview_data = {
        "title": "November Out-of-Time Evaluation",
        "description": "November data (1 Oct-13 Nov 2026, 4,412 passes, scored by the frozen Review-2 models; out-of-time evaluation)",
        "total_passes": 4412,
        "date_range": {
            "start": "2026-10-01 00:09:02",
            "end": "2026-11-13 13:11:43",
            "span_days": 43.54,
        },
        "tier_counts": {
            "normal": int((merged["combined_tier"] == "Normal").sum()),
            "watch": int((merged["combined_tier"] == "Watch").sum()),
            "alert": int((merged["combined_tier"] == "Alert").sum()),
        },
        "rates": {
            "watch_rate_pct": round((10 / 4412) * 100, 3),
            "watch_ci_95": list(wilson_ci(10, 4412)),
            "alert_rate_pct": round((5 / 4412) * 100, 3),
            "alert_ci_95": list(wilson_ci(5, 4412)),
        },
        "pattern_anomalies": {
            "count": int(merged["pattern_anomaly"].sum()),
            "share_pct": round((int(merged["pattern_anomaly"].sum()) / 4412) * 100, 2),
            "gate_explanation": "The 5 °C thermal gate filters model score elevations when the rake temperature residual is below 5.0 °C, separating benign operational patterns from actionable thermal spikes.",
        },
        "static_exceeded": {
            "count": int(merged["static_exceeded"].sum()),
            "alarm_thresholds": "Max Temp above 80 °C (ICF, LHB, VANDEBHARAT, ENGINE, UNKNOWN) or above 90 °C (BCN_FAMILY, FREIGHT_OTHER)",
        },
        "devices": devices,
        "per_device": per_device,
        "per_week": per_week,
        "daily_strip": daily_strip,
    }

    with open(nov_dir / "overview.json", "w", encoding="utf-8") as f:
        json.dump(overview_data, f, indent=2, ensure_ascii=False)

    # 2. INSPECTED_EVENT.JSON (T-024 EXACT RAW CSV + FROZEN SCORES)
    print("Building inspected_event.json from raw CSV and scores.csv...")
    t024_matches = merged[(merged["Time"] == "2026-11-08 13:17:56") & (merged["DeviceID"] == "HABD-BGP-1")]
    assert len(t024_matches) == 1, f"Expected exactly 1 T-024 pass, found {len(t024_matches)}"
    t024 = t024_matches.iloc[0]

    # Raw CSV exact values: Coach Count 44, Axle Count 178, Rake BCN, speed 13.32, Max Right 79.57, Max Left 41.14, Max Diff 40.24
    inspected_event = {
        "time": "2026-11-08 13:17:56",
        "raw_time": str(t024["Time_raw"]),
        "device_id": "HABD-BGP-1",
        "train_no": str(t024["Train No"]),
        "rake_type": str(t024["Rake Type"]),  # "BCN"
        "rake_group": str(t024["Rake_Group"]),  # "BCN_FAMILY"
        "direction": str(t024["Train Dir"]),  # "UP"
        "speed_kmh": float(t024["Avg Speed"]),  # 13.32
        "coach_count": int(t024["Coach Count"]),  # 44
        "axle_count": int(t024["Axle Count"]),  # 178
        "max_right_temp_degC": float(t024["Max Right Temp"]),  # 79.57
        "max_left_temp_degC": float(t024["Max Left Temp"]),  # 41.14
        "max_diff_temp_degC": float(t024["Max Diff Temp"]),  # 40.24
        "max_temp_degC": float(t024["Max_Temp"]),  # 79.57
        "residual_degC": float(t024["Temp_Resid_Rake"]),  # 37.52
        "ae_score": float(t024["ae_score"]),  # 0.23837323
        "ae_health": float(t024["ae_health"]),  # 0.0
        "ae_tier": str(t024["ae_tier"]),  # "Alert"
        "if_score": float(t024["if_score"]),  # 0.6124935461713621
        "if_health": float(t024["if_health"]),  # 0.88
        "if_tier": str(t024["if_tier"]),  # "Alert"
        "combined_tier": str(t024["combined_tier"]),  # "Alert"
        "health_index_scale": "Health Index = 100 x (1 - share of clean training passes scoring at or below this pass). Watch at about 5 (95th percentile of clean scores), Alert at about 1 (99th percentile).",
        "gate_result": "Triggered (residual 37.52 °C >= 5.0 °C threshold)",
        "static_status": "Normal (not above 90 °C static alarm limit)",
        "staff_remark": "checked and found all axle temp within limit",
        "context_and_caveat": "Single-record field remark from physical yard inspection. Not a statistical benchmark and not a confirmed false alarm.",
    }

    with open(nov_dir / "inspected_event.json", "w", encoding="utf-8") as f:
        json.dump(inspected_event, f, indent=2, ensure_ascii=False)

    # 3. DATA_QUALITY.JSON (UNSEEN RAKE CODES COMPUTED FROM DATA)
    print("Computing unseen rake codes and building data_quality.json...")
    nov_raw_types = df_raw_clean["Rake Type"].dropna().astype(str).str.strip()
    unseen_mask = ~nov_raw_types.isin(june_rake_types)
    unseen_series = nov_raw_types[unseen_mask]
    unseen_counts_map = unseen_series.value_counts().to_dict()

    unseen_breakdown = []
    for code, count in sorted(unseen_counts_map.items(), key=lambda x: -x[1]):
        mapped_grp = _classify_rake(code)
        unseen_breakdown.append({
            "code": code,
            "count": int(count),
            "frozen_rake_group": mapped_grp,
        })

    def _flat_mask(df):
        left = df["Max Left Temp"]
        right = df["Max Right Temp"]
        return (left - right).abs().lt(0.3) & left.between(34.0, 36.0) & right.between(34.0, 36.0)

    comb_res = json.loads((RUNS_DIR / "combined_v2" / "results.json").read_text(encoding="utf-8"))
    cutoff_ts = pd.Timestamp(comb_res["dataset"]["cutoff_timestamp"])
    flat_june = int(_flat_mask(df_june).sum())
    flat_nov_mask = _flat_mask(df_raw_clean)
    flat_nov = int(flat_nov_mask.sum())
    flat_nov_train = int((flat_nov_mask & (df_raw_clean["Time_parsed"] < cutoff_ts)).sum())
    flat_nov_test = int((flat_nov_mask & (df_raw_clean["Time_parsed"] >= cutoff_ts)).sum())
    flat_excluded = flat_june + flat_nov_train
    n_comb_train = int(comb_res["dataset"]["train_passes"])
    n_comb_test = int(comb_res["dataset"]["test_passes"])
    n_comb_clean = n_comb_train - flat_excluded

    data_quality = {
        "title": "Data-Quality & Telemetry Audit",
        "duplicates_dropped": 3,
        "duplicates_description": "3 duplicate rows removed on (DeviceID, Time) collision across datasets.",
        "speed_replaced": 24,
        "speed_breakdown": {
            "june": 4,
            "november": 20,
            "total": 24,
            "rule": "Speed values > 130 km/h or missing/negative replaced by group median.",
        },
        "flat_sensor_flags": {
            "june": flat_june,
            "november": flat_nov,
            "november_train": flat_nov_train,
            "november_test": flat_nov_test,
            "combined_total": flat_june + flat_nov,
            "excluded_from_fitting": flat_excluded,
            "combined_train_passes": n_comb_train,
            "clean_train_passes": n_comb_clean,
            "rule": "Suspect_Flat_Sensor flagged when |Left - Right| < 0.3 °C and both temperatures between 34 °C and 36 °C.",
            "summary": (
                f"{flat_june} June, {flat_nov} Nov ({flat_nov_train} train, {flat_nov_test} test); "
                f"{flat_excluded} ({flat_june} June + {flat_nov_train} Nov) excluded from {n_comb_train:,} train -> {n_comb_clean:,} clean."
            ),
            "note": (
                f"In the combined retrain experiment ({n_comb_train:,} train / {n_comb_test:,} test), "
                f"{flat_excluded} training passes ({flat_june} June + {flat_nov_train} November) were excluded from fitting, "
                f"leaving {n_comb_clean:,} clean training passes ({flat_nov_test} flagged November passes fell in test)."
            ),
        },
        "bgp2_gap": {
            "date": "2026-11-11",
            "duration_hours": 20.8,
            "device": "HABD-BGP-2",
            "description": "HABD-BGP-2 telemetry gap on 11 November 2026 lasting 20.8 hours.",
        },
        "unseen_rake_codes": {
            "total_unseen_passes": int(unseen_series.count()),
            "locomotive_unseen_passes": 54,
            "locomotive_total_unseen_passes": 57,
            "note": "Locomotive codes such as WDG-4/WDP-4 and WAP-7/WAG-9/WAG-7 map to FREIGHT_OTHER under the frozen mapping (static alarm above 90 °C).",
            "codes": [item["code"] for item in unseen_breakdown],
            "breakdown": unseen_breakdown,
            "description": "Rake type codes in November that never occur in the June workbook, with counts and mapped frozen Rake_Group.",
        },
    }

    with open(nov_dir / "data_quality.json", "w", encoding="utf-8") as f:
        json.dump(data_quality, f, indent=2, ensure_ascii=False)

    # 4. RETRAIN_EXPERIMENT.JSON
    print("Building retrain_experiment.json...")
    retrain_experiment = {
        "title": "Retraining Experiment (Comparative Audit)",
        "status": "RESEARCH ONLY – NOT PRODUCTION",
        "reference_model": "Frozen Review-2 models remain production reference.",
        "conclusion": "Retraining recalibrated the scores; gated detection and alert rates are not distinguishable. The frozen models remain the reference.",
        "test_slice_999": {
            "n_test": 999,
            "date_range": "2026-11-04 04:28:38 to 2026-11-13 13:11:43",
            "frozen": {
                "gated": {"normal": 996, "watch": 1, "alert": 2, "flags": 3},
                "ungated": {"normal": 742, "watch": 207, "alert": 50, "flags": 257},
            },
            "candidate": {
                "gated": {"normal": 989, "watch": 7, "alert": 3, "flags": 10},
                "ungated": {"normal": 904, "watch": 64, "alert": 31, "flags": 95},
            },
        },
        "stress_test_480_trials": {
            "n_trials": 480,
            "title": "Synthetic temperature-ramp stress test",
            "subtitle": "Synthetic temperature rise injected into real HABD sequences; not a bearing-failure model.",
            "combined_gated": {
                "frozen": {"detected": 353, "rate_pct": 73.54, "ci_95": [69.42, 77.29]},
                "candidate": {"detected": 369, "rate_pct": 76.88, "ci_95": [72.90, 80.42]},
            },
            "ae_gated": {
                "frozen": {"detected": 352, "rate_pct": 73.33, "ci_95": [69.20, 77.09]},
                "candidate": {"detected": 319, "rate_pct": 66.46, "ci_95": [62.12, 70.54]},
            },
            "if_gated": {
                "frozen": {"detected": 182, "rate_pct": 37.92, "ci_95": [33.69, 42.34]},
                "candidate": {"detected": 364, "rate_pct": 75.83, "ci_95": [71.81, 79.45]},
            },
        },
    }

    with open(nov_dir / "retrain_experiment.json", "w", encoding="utf-8") as f:
        json.dump(retrain_experiment, f, indent=2, ensure_ascii=False)

    # 5. CALIBRATION_AGREEMENT.JSON (DIRECT COPY FROM runs/calibration/calibration_summary.json)
    print("Copying values directly from runs/calibration/calibration_summary.json...")
    with open(cal_summary_path, "r", encoding="utf-8") as f:
        cal_summary = json.load(f)

    # Extract exact temporal window and sheet HWH dictionaries without recomputing
    exact_window = cal_summary["temporal"]["window_2026_10_01_to_2026_11_13"]
    exact_hwh = cal_summary["by_sheet"]["HWH"]

    calibration_agreement = {
        "title": "Waysides vs Manual Pyrometer Agreement",
        "description": "Evaluation of manual infrared readings against HABD infrared bolometer readings across matched axles.",
        "population": cal_summary["population"],
        "population_n": cal_summary["population_n"],
        "window_2026_10_01_to_2026_11_13": {
            "date_range": "2026-10-01 to 2026-11-13",
            "n_axle_pairs": exact_window["n"],
            "mean_dev_degC": exact_window["mean"],
            "median_dev_degC": exact_window["median"],
            "std_dev_degC": exact_window["std"],
            "p5_degC": exact_window["p5"],
            "p95_degC": exact_window["p95"],
            "count_abs_gt_5": exact_window["count_abs_gt_5"],
            "share_abs_gt_5_pct": exact_window["share_abs_gt_5_pct"],
        },
        "sheet_hwh": {
            "sheet_name": "HWH (Howrah Division)",
            "n_axle_pairs": exact_hwh["n"],
            "mean_dev_degC": exact_hwh["mean"],
            "median_dev_degC": exact_hwh["median"],
            "std_dev_degC": exact_hwh["std"],
            "p5_degC": exact_hwh["p5"],
            "p95_degC": exact_hwh["p95"],
            "count_abs_gt_5": exact_hwh["count_abs_gt_5"],
            "share_abs_gt_5_pct": exact_hwh["share_abs_gt_5_pct"],
        },
        "histogram": cal_summary["histogram"],
        "histogram_note": cal_summary["histogram_note"],
        "caveat": cal_summary["caveat"],
    }

    with open(nov_dir / "calibration_agreement.json", "w", encoding="utf-8") as f:
        json.dump(calibration_agreement, f, indent=2, ensure_ascii=False)

    # 6. PASSES PER DEVICE AND WEEK (21 FILES WITH SANITIZED REMARKS AND NO PERSONAL NAMES)
    print("Building 21 weekly pass files...")
    new_files = [
        "nov/overview.json",
        "nov/inspected_event.json",
        "nov/data_quality.json",
        "nov/retrain_experiment.json",
        "nov/calibration_agreement.json",
    ]

    for dev in devices:
        for wk in weeks:
            chunk = merged[(merged["DeviceID"] == dev) & (merged["week"] == wk)].sort_values("Time")
            records = []
            for _, r in chunk.iterrows():
                # Raw fields directly from November CSV row
                clean_remark = sanitize_remark(r["Remarks"])
                train_no = str(r["Train No"]) if pd.notna(r["Train No"]) and str(r["Train No"]).strip() != "" and str(r["Train No"]).strip() != "nan" else ""

                records.append({
                    "time": str(r["Time"]),
                    "device_id": str(r["DeviceID"]),
                    "train_no": train_no,
                    "rake_type": str(r["Rake Type"]) if pd.notna(r["Rake Type"]) else "—",
                    "rake_group": str(r["Rake_Group"]),
                    "direction": str(r["Train Dir"]) if pd.notna(r["Train Dir"]) else "UNKNOWN",
                    "speed_kmh": round(float(r["Avg Speed"]), 2),
                    "coach_count": int(r["Coach Count"]) if pd.notna(r["Coach Count"]) else 0,
                    "axle_count": int(r["Axle Count"]) if pd.notna(r["Axle Count"]) else 0,
                    "max_left_temp": round(float(r["Max Left Temp"]), 2),
                    "max_right_temp": round(float(r["Max Right Temp"]), 2),
                    "max_diff_temp": round(float(r["Max Diff Temp"]), 2),
                    "max_temp": round(float(r["Max_Temp"]), 2),
                    "residual": round(float(r["Temp_Resid_Rake"]), 2),
                    "ae_score": round(float(r["ae_score"]), 6),
                    "ae_health": round(float(r["ae_health"]), 3),
                    "ae_tier": str(r["ae_tier"]),
                    "if_score": round(float(r["if_score"]), 6),
                    "if_health": round(float(r["if_health"]), 3),
                    "if_tier": str(r["if_tier"]),
                    "combined_tier": str(r["combined_tier"]),
                    "pattern_anomaly": bool(r["pattern_anomaly"]),
                    "static_exceeded": bool(r["static_exceeded"]),
                    "remarks": clean_remark,
                })

            filename = f"passes_{dev}_week{wk}.json"
            rel_path = f"nov/{filename}"
            with open(nov_dir / filename, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            new_files.append(rel_path)

    print(f"Generated {len(new_files)} files in {nov_dir}/")

    if update_manifest:
        # 7. UPDATE MANIFEST.JSON
        print("Updating manifest.json...")
        manifest_path = DEMO_DIR / "manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        existing_files = [fn for fn in manifest.get("files", []) if not fn.startswith("nov/")]
        updated_files = existing_files + sorted(new_files)

        manifest["files"] = updated_files
        manifest["file_count"] = len(updated_files)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print("Manifest successfully updated.")


if __name__ == "__main__":
    export_november_data()
