#!/usr/bin/env python3
"""
test_static_demo.py – Tests for Phase 8: Static Demo on Vercel.

Verifies:
  1. public/demo/manifest.json exists, contains valid metadata and git commit.
  2. Every file listed in manifest.json exists in public/demo/ and parses as valid JSON.
  3. The default scenario file (BGP-1, left, +20°C, 20 passes) shows the Alert at pass 12
     with a 12.6°C rise.
  4. public/vercel.json exists and specifies {"cleanUrls": true}.
  5. public/ contains no raw Excel/CSV files (.xlsx, .csv), no models (.joblib, .keras), and no databases (.db).
  6. November dataset: 4,412 passes, 10 Watch, 5 Alert, 936 Pattern Anomalies, T-024 pass Alert.
  7. T-024 card fields match raw November CSV row and scores.csv row exactly.
  8. Unseen rake codes computed from data without BVZI.
  9. Calibration agreement values copied directly from runs/calibration/calibration_summary.json.
  10. Zero officer names / role fragments in public/.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "public"
DEMO_DIR = PUBLIC_DIR / "demo"
NOV_DIR = DEMO_DIR / "nov"
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"


def test_manifest_and_all_files_exist_and_parse():
    manifest_path = DEMO_DIR / "manifest.json"
    assert manifest_path.exists(), f"manifest.json not found at {manifest_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "files" in manifest, "manifest.json missing 'files' key"
    assert "git_commit" in manifest, "manifest.json missing 'git_commit' key"
    assert "export_timestamp" in manifest, "manifest.json missing 'export_timestamp' key"

    files = manifest["files"]
    assert len(files) >= 100, f"Expected at least 100 precomputed files, got {len(files)}"

    for filename in files:
        filepath = DEMO_DIR / filename
        assert filepath.exists(), f"File {filename} listed in manifest does not exist on disk"
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
            assert data is not None
        except Exception as exc:
            pytest.fail(f"File {filename} failed to parse as valid JSON: {exc}")


def test_default_scenario_shows_alert_at_pass_12_with_12_6_rise():
    """Verify default scenario (BGP-1, left, +20, 20 passes) shows Alert at pass 12 with 12.6°C rise."""
    default_scenario_path = DEMO_DIR / "sim_HABD-BGP-1_left_20_20.json"
    assert default_scenario_path.exists(), f"Default scenario file not found: {default_scenario_path}"

    data = json.loads(default_scenario_path.read_text(encoding="utf-8"))
    assert data["device_id"] == "HABD-BGP-1"
    assert data["side"] == "left"
    assert float(data["ramp_magnitude_degC"]) == 20.0
    assert int(data["ramp_length_passes"]) == 20

    assert data["model_first_alert_pass"] == 12, f"Expected model_first_alert_pass=12, got {data['model_first_alert_pass']}"
    assert data["ae_first_alert_pass"] == 12, f"Expected ae_first_alert_pass=12, got {data['ae_first_alert_pass']}"

    passes = data.get("passes", [])
    assert len(passes) == 20, f"Expected 20 passes, got {len(passes)}"

    pass_12 = passes[12]
    assert pass_12["pass_index"] == 12
    assert pass_12["combined_tier"] == "Alert", f"Expected pass 12 combined_tier='Alert', got {pass_12['combined_tier']}"
    assert pass_12["ae_tier"] == "Alert", f"Expected pass 12 ae_tier='Alert', got {pass_12['ae_tier']}"

    injected_rise = float(pass_12["injected_temp_rise_degC"])
    assert round(injected_rise, 1) == 12.6, f"Expected injected rise ~12.6°C at pass 12, got {injected_rise:.2f}°C"


def test_vercel_config_and_clean_public_dir():
    """Verify vercel.json configuration and ensure no forbidden artifacts exist in public/."""
    vercel_path = PUBLIC_DIR / "vercel.json"
    assert vercel_path.exists(), "public/vercel.json is missing"

    vcfg = json.loads(vercel_path.read_text(encoding="utf-8"))
    assert vcfg.get("cleanUrls") is True, f"Expected cleanUrls=true in vercel.json, got {vcfg}"

    forbidden_exts = {".xlsx", ".xls", ".csv", ".joblib", ".keras", ".h5", ".db", ".sqlite"}
    all_files = list(PUBLIC_DIR.rglob("*"))
    violating = [str(f.relative_to(PUBLIC_DIR)) for f in all_files if f.is_file() and f.suffix.lower() in forbidden_exts]
    assert not violating, f"Found forbidden file types in public/: {violating}"


def test_november_overview_metrics():
    """Verify November overview counts: 4,412 passes, 10 Watch, 5 Alert, 936 Pattern Anomalies, Static 0."""
    ov_path = NOV_DIR / "overview.json"
    assert ov_path.exists(), f"overview.json not found at {ov_path}"

    ov = json.loads(ov_path.read_text(encoding="utf-8"))
    assert ov["total_passes"] == 4412, f"Expected 4412 passes, got {ov['total_passes']}"
    assert ov["tier_counts"]["watch"] == 10, f"Expected 10 Watch, got {ov['tier_counts']['watch']}"
    assert ov["tier_counts"]["alert"] == 5, f"Expected 5 Alert, got {ov['tier_counts']['alert']}"
    assert ov["pattern_anomalies"]["count"] == 936, f"Expected 936 Pattern Anomalies, got {ov['pattern_anomalies']['count']}"
    assert ov["static_exceeded"]["count"] == 0, f"Expected 0 static exceeded, got {ov['static_exceeded']['count']}"

    # Verify pass chunking across 21 files (3 devices x 7 weeks)
    devices = ["HABD-BGP-1", "HABD-BGP-2", "HABD-BHLE-1"]
    weeks = [40, 41, 42, 43, 44, 45, 46]
    total_chunked_passes = 0

    for dev in devices:
        for wk in weeks:
            fn = NOV_DIR / f"passes_{dev}_week{wk}.json"
            assert fn.exists(), f"Missing pass file: {fn}"
            chunk_passes = json.loads(fn.read_text(encoding="utf-8"))
            total_chunked_passes += len(chunk_passes)

    assert total_chunked_passes == 4412, f"Expected 4412 total passes across 21 files, got {total_chunked_passes}"


def test_november_t024_card_compares_with_raw_csv_and_scores():
    """Item 1: Compare every T-024 card field with raw CSV row and scores row."""
    # 1. Read raw CSV row
    raw_csv = DATA_DIR / "raw" / "november" / "131126_133003_train_summary.csv"
    assert raw_csv.exists()
    df_raw = pd.read_csv(raw_csv, index_col=False)
    cols = [
        "DeviceID", "Time", "Train Dir", "Rake Type", "Coach Count", "Axle Count",
        "Max Right Temp", "Max Left Temp", "Max Diff Temp", "Avg Speed",
        "Train No", "Train Name", "Remarks",
    ]
    df_raw = df_raw.iloc[:, :len(cols)]
    df_raw.columns = cols

    csv_matches = df_raw[(df_raw["DeviceID"] == "HABD-BGP-1") & (df_raw["Time"] == "08-11-2026 13:17:56")]
    assert len(csv_matches) == 1, "Expected exactly 1 raw CSV match for T-024"
    csv_row = csv_matches.iloc[0]

    # Raw CSV assertions: Coach Count 44, Axle Count 178, Rake BCN, speed 13.32, Max Right 79.57, Max Left 41.14, Max Diff 40.24
    assert int(csv_row["Coach Count"]) == 44
    assert int(csv_row["Axle Count"]) == 178
    assert str(csv_row["Rake Type"]).strip() == "BCN"
    assert float(csv_row["Avg Speed"]) == 13.32
    assert float(csv_row["Max Right Temp"]) == 79.57
    assert float(csv_row["Max Left Temp"]) == 41.14
    assert float(csv_row["Max Diff Temp"]) == 40.24
    assert str(csv_row["Train No"]).strip() == "T-024"

    # 2. Read frozen scores row
    df_scores = pd.read_csv(RUNS_DIR / "nov_frozen" / "scores.csv")
    scores_matches = df_scores[(df_scores["DeviceID"] == "HABD-BGP-1") & (df_scores["Time"] == "2026-11-08 13:17:56")]
    assert len(scores_matches) == 1
    scores_row = scores_matches.iloc[0]

    # Scores assertions
    assert float(scores_row["ae_health"]) == 0.0
    assert float(scores_row["if_health"]) == 0.88
    assert scores_row["ae_tier"] == "Alert"
    assert scores_row["if_tier"] == "Alert"
    assert scores_row["combined_tier"] == "Alert"
    assert float(scores_row["Temp_Resid_Rake"]) == 37.52

    # 3. Read generated inspected_event.json
    iev_path = NOV_DIR / "inspected_event.json"
    assert iev_path.exists()
    iev = json.loads(iev_path.read_text(encoding="utf-8"))

    # Compare every card field with CSV row
    assert iev["device_id"] == csv_row["DeviceID"]
    assert iev["raw_time"] == csv_row["Time"]
    assert iev["coach_count"] == int(csv_row["Coach Count"])
    assert iev["coach_count"] == 44, "Coach count must be 44, not 59"
    assert iev["axle_count"] == int(csv_row["Axle Count"])
    assert iev["axle_count"] == 178, "Axle count must be 178, not 236"
    assert iev["rake_type"] == csv_row["Rake Type"]
    assert iev["speed_kmh"] == float(csv_row["Avg Speed"])
    assert iev["max_right_temp_degC"] == float(csv_row["Max Right Temp"])
    assert iev["max_left_temp_degC"] == float(csv_row["Max Left Temp"])
    assert iev["max_diff_temp_degC"] == float(csv_row["Max Diff Temp"])
    assert iev["max_diff_temp_degC"] == 40.24
    assert iev["train_no"] == "T-024"

    # Compare with scores row
    assert iev["ae_health"] == float(scores_row["ae_health"])
    assert iev["if_health"] == float(scores_row["if_health"])
    assert iev["ae_tier"] == scores_row["ae_tier"]
    assert iev["if_tier"] == scores_row["if_tier"]
    assert iev["combined_tier"] == scores_row["combined_tier"]
    assert iev["residual_degC"] == float(scores_row["Temp_Resid_Rake"])
    assert iev["health_index_scale"] == "Health Index = 100 x (1 - share of clean training passes scoring at or below this pass). Watch at about 5 (95th percentile of clean scores), Alert at about 1 (99th percentile)."

    # Check neutral remark and no staff names
    assert iev["staff_remark"] == "checked and found all axle temp within limit"


def test_unseen_rake_codes_computed_from_data():
    """Item 2: Compute unseen rake codes from November CSV vs June workbook, assert no BVZI."""
    df_june = pd.read_excel(DATA_DIR / "raw" / "050626_175011_train_summary.xlsx")
    june_codes = set(df_june["Rake Type"].dropna().astype(str).str.strip().unique())

    df_nov = pd.read_csv(DATA_DIR / "raw" / "november" / "131126_133003_train_summary.csv", index_col=False)
    nov_codes = df_nov["Rake Type"].dropna().astype(str).str.strip()

    # Assert BVZI is nowhere in raw November CSV
    assert "BVZI" not in nov_codes.values, "BVZI should not exist in raw November CSV"

    unseen = nov_codes[~nov_codes.isin(june_codes)]
    unseen_counts = unseen.value_counts().to_dict()

    dq_path = NOV_DIR / "data_quality.json"
    assert dq_path.exists()
    dq = json.loads(dq_path.read_text(encoding="utf-8"))

    dq_unseen = dq["unseen_rake_codes"]
    assert "BVZI" not in dq_unseen["codes"], "BVZI must be removed from data_quality.json"
    assert set(dq_unseen["codes"]) == set(unseen_counts.keys())
    assert dq_unseen["total_unseen_passes"] == 71

    # Every unseen code maps to FREIGHT_OTHER
    for item in dq_unseen["breakdown"]:
        assert item["code"] in unseen_counts
        assert item["count"] == unseen_counts[item["code"]]
        assert item["frozen_rake_group"] == "FREIGHT_OTHER"

    # Verify locomotive note and pass counts
    assert "Locomotive codes such as WDG-4/WDP-4 and WAP-7/WAG-9/WAG-7" in dq_unseen["note"]
    assert dq_unseen["locomotive_unseen_passes"] == 54


def test_calibration_panel_copies_summary_identically():
    """Item 3: Verify calibration_agreement.json copies runs/calibration/calibration_summary.json without recomputing."""
    cal_sum_path = RUNS_DIR / "calibration" / "calibration_summary.json"
    assert cal_sum_path.exists()
    cal_sum = json.loads(cal_sum_path.read_text(encoding="utf-8"))

    demo_cal_path = NOV_DIR / "calibration_agreement.json"
    assert demo_cal_path.exists()
    demo_cal = json.loads(demo_cal_path.read_text(encoding="utf-8"))

    sum_win = cal_sum["temporal"]["window_2026_10_01_to_2026_11_13"]
    demo_win = demo_cal["window_2026_10_01_to_2026_11_13"]

    assert demo_win["n_axle_pairs"] == sum_win["n"] == 11829
    assert demo_win["mean_dev_degC"] == sum_win["mean"] == -1.12
    assert demo_win["median_dev_degC"] == sum_win["median"] == -0.9
    assert demo_win["std_dev_degC"] == sum_win["std"] == 3.08
    assert demo_win["p5_degC"] == sum_win["p5"] == -6.3
    assert demo_win["p95_degC"] == sum_win["p95"] == 3.5
    assert demo_win["share_abs_gt_5_pct"] == sum_win["share_abs_gt_5_pct"] == 10.47

    sum_hwh = cal_sum["by_sheet"]["HWH"]
    demo_hwh = demo_cal["sheet_hwh"]

    assert demo_hwh["n_axle_pairs"] == sum_hwh["n"] == 90142
    assert demo_hwh["mean_dev_degC"] == sum_hwh["mean"] == -1.27
    assert demo_hwh["median_dev_degC"] == sum_hwh["median"] == -1.2
    assert demo_hwh["std_dev_degC"] == sum_hwh["std"] == 2.9
    assert demo_hwh["p5_degC"] == sum_hwh["p5"] == -6.1
    assert demo_hwh["p95_degC"] == sum_hwh["p95"] == 3.2
    assert demo_hwh["share_abs_gt_5_pct"] == sum_hwh["share_abs_gt_5_pct"] == 10.03


def test_privacy_check_public_zero_personal_names():
    """Item 5: Search public/ for officer names and role fragments. Must be 0."""
    targets = ["Ashutosh", "Prakash", "SSE", "CCNL"]
    for p in PUBLIC_DIR.rglob("*"):
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="ignore")
            for t in targets:
                assert t not in text, f"Privacy violation: Found '{t}' in {p.relative_to(PUBLIC_DIR)}"
            cleaned = text.replace("across 4 sheets (HWH, MLDT, SDAH, ASN)", "")
            assert "MLDT" not in cleaned, f"Privacy violation: Found 'MLDT' outside sheet list in {p.relative_to(PUBLIC_DIR)}"


def test_public_zero_stop_train_instructions():
    """Fix 1: Verify no file under public/ contains 'stop train' (case-insensitive)."""
    for p in PUBLIC_DIR.rglob("*"):
        if p.is_file() and p.suffix in [".json", ".html", ".js", ".css"]:
            text = p.read_text(encoding="utf-8", errors="ignore").lower()
            assert "stop train" not in text, f"Instruction violation: 'stop train' found in {p.relative_to(PUBLIC_DIR)}"


def test_november_exported_passes_tier_counts():
    """Fix 3: Verify exported November pass JSONs contain exactly 5 Alert and 10 Watch passes."""
    nov_pass_files = list(NOV_DIR.glob("passes_*.json"))
    assert len(nov_pass_files) == 21, f"Expected 21 pass files, found {len(nov_pass_files)}"

    total_passes = 0
    alert_count = 0
    watch_count = 0
    pattern_count = 0

    for pf in nov_pass_files:
        passes = json.loads(pf.read_text(encoding="utf-8"))
        for p in passes:
            total_passes += 1
            if p.get("combined_tier") == "Alert":
                alert_count += 1
            elif p.get("combined_tier") == "Watch":
                watch_count += 1
            if p.get("pattern_anomaly"):
                pattern_count += 1

    assert total_passes == 4412
    assert alert_count == 5, f"Expected 5 Alert passes, found {alert_count}"
    assert watch_count == 10, f"Expected 10 Watch passes, found {watch_count}"
    assert pattern_count == 936, f"Expected 936 Pattern anomalies, found {pattern_count}"


def test_calibration_histogram_bins_sum_to_n():
    """Fix 5 / Round 3: Calibration histogram has explicit overflow bins (< -15 and > +15) and sums to N (127,906)."""
    cal_path = NOV_DIR / "calibration_agreement.json"
    assert cal_path.exists()
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    hist = data["histogram"]
    n_expected = data["population_n"]
    assert n_expected == 127906
    assert len(hist) == 32, f"Expected 32 histogram bins, got {len(hist)}"
    assert hist[0] == {"bin": "< -15", "count": 482}, f"Unexpected low overflow bin: {hist[0]}"
    assert hist[-1] == {"bin": "> +15", "count": 98}, f"Unexpected high overflow bin: {hist[-1]}"
    bin_sum = sum(b["count"] for b in hist)
    assert bin_sum == n_expected, f"Histogram bin counts sum to {bin_sum}, expected {n_expected}"


def test_wording_static_population_and_caveat():
    """Round 3: Verify static rule wording (above 80/90, no >=), 4 sheets population, and caveat wording."""
    ov = json.loads((NOV_DIR / "overview.json").read_text(encoding="utf-8"))
    alarm_text = ov["static_exceeded"]["alarm_thresholds"]
    assert ">=" not in alarm_text, f"Unexpected '>=' in alarm_thresholds: {alarm_text}"
    assert "above 80" in alarm_text and "above 90" in alarm_text, f"Missing 'above 80'/'above 90': {alarm_text}"

    cal_sum = json.loads((RUNS_DIR / "calibration" / "calibration_summary.json").read_text(encoding="utf-8"))
    cal_demo = json.loads((NOV_DIR / "calibration_agreement.json").read_text(encoding="utf-8"))
    html_text = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")

    expected_sheets = "across 4 sheets (HWH, MLDT, SDAH, ASN)"
    assert expected_sheets in cal_sum["population"]
    assert expected_sheets in cal_demo["population"]
    assert expected_sheets in html_text

    assert "across 4 Divisions" not in json.dumps(cal_sum)
    assert "across 4 Divisions" not in json.dumps(cal_demo)
    assert "across 4 Divisions" not in html_text

    expected_caveat_phrase = "consistent with regression to the mean"
    softened_phrase = "may carry measurement noise (for example operator targeting angle, distance, bearing cooling)"
    hist_note_expected = "2 records deviate by more than 100 C (likely entry errors); kept in N."

    for label, text in [
        ("calibration_summary.json", cal_sum["caveat"]),
        ("calibration_agreement.json", cal_demo["caveat"]),
        ("public/index.html", html_text),
    ]:
        assert "due to regression to the mean" not in text, f"Found stale 'due to regression to the mean' in {label}"
        assert expected_caveat_phrase in text, f"Missing '{expected_caveat_phrase}' in {label}"
        assert softened_phrase in " ".join(text.split()), f"Missing softened noise wording in {label}"

    assert "HWH Division Sheet" not in html_text
    assert "HWH sheet" in html_text
    assert cal_sum["histogram_note"] == hist_note_expected
    assert cal_demo["histogram_note"] == hist_note_expected
    assert hist_note_expected in html_text

    dq = json.loads((NOV_DIR / "data_quality.json").read_text(encoding="utf-8"))
    ff = dq["flat_sensor_flags"]
    assert ff["june"] == 11
    assert ff["november"] == 190
    assert ff["november_train"] == 174
    assert ff["november_test"] == 16
    assert ff["excluded_from_fitting"] == 185
    assert ff["combined_train_passes"] == 3996
    assert ff["clean_train_passes"] == 3811
    assert ff["combined_train_passes"] - ff["excluded_from_fitting"] == ff["clean_train_passes"]


def test_exported_files_match_script_regeneration(tmp_path):
    """Round 3: Verify exported calibration_summary, calibration_agreement, and overview equal script outputs."""
    from src.parse_calibration import parse_calibration_data, build_aggregates
    from src.export_november_demo import export_november_data

    # 1. Regenerate calibration summary in-memory and compare with runs/calibration/calibration_summary.json
    sheet_accounting, extracted_pairs, bgp_oct_nov_rows, date_breakdown, _ = parse_calibration_data()
    regen_summary = build_aggregates(extracted_pairs, sheet_accounting, bgp_oct_nov_rows, date_breakdown)
    disk_summary_path = RUNS_DIR / "calibration" / "calibration_summary.json"
    disk_summary = json.loads(disk_summary_path.read_text(encoding="utf-8"))
    assert disk_summary == regen_summary, "runs/calibration/calibration_summary.json differs from parse_calibration.py output!"

    # 2. Regenerate November demo JSONs into tmp_path and compare with public/demo/nov/
    export_november_data(nov_dir=tmp_path, update_manifest=False, cal_summary_path=disk_summary_path)
    for fname in ["overview.json", "calibration_agreement.json", "inspected_event.json", "data_quality.json", "retrain_experiment.json"]:
        disk_text = (NOV_DIR / fname).read_text(encoding="utf-8")
        regen_text = (tmp_path / fname).read_text(encoding="utf-8")
        assert disk_text == regen_text, f"public/demo/nov/{fname} differs from export_november_demo.py output!"


def test_ui_round5_structure_in_html():
    """Round 5: Verify HTML contains alerts feed logic, daily/per-pass chart logic, pagination, stress-test label, table format, and short dropdown."""
    html_text = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")

    # 1. Alerts feed in November mode + pattern toggle
    assert "renderNovemberAlertsFeed" in html_text
    assert "novIncludePatternToggle" in html_text

    # 2. Daily vs per-pass chart & thin static limit lines & Alert/Watch points
    assert "Daily Max Temp" in html_text
    assert "Alert Pass" in html_text and "Watch Pass" in html_text
    assert "Static Limit 90°C (Freight)" in html_text

    # 3. Synthetic stress test dataset label
    assert "simDatasetBadge" in html_text
    assert "Runs on: Review-2 June 2026 test passes" in html_text
    assert "not November telemetry" in html_text

    # 4. Pagination at 100 rows
    assert "TABLE_PAGE_SIZE = 100" in html_text
    assert "tablePrevBtn" in html_text and "tableNextBtn" in html_text
    assert "Showing ${startIdx + 1}-${endIdx} of ${totalRows}" in html_text

    # 5. Retraining table 1-dp formatting & CSS wrapping
    for cell_str in ["73.5% [69.4, 77.3]", "76.9% [72.9, 80.4]", "73.3% [69.2, 77.1]", "66.5% [62.1, 70.5]", "37.9% [33.7, 42.3]", "75.8% [71.8, 79.4]"]:
        assert cell_str in html_text, f"Missing formatted metric: {cell_str}"
    assert "white-space: normal;" in html_text

    # 6. Short dropdown & no stray flex gap around Train T-024 span
    assert "Review-2 (May–Jun 2026, 583 passes)" in html_text
    assert "November (Oct–Nov 2026, 4,412 passes)" in html_text
    assert '<span>Inspected Event: 2026-11-08 13:17:56 HABD-BGP-1 (Train <span id="ievTrain">T-024</span>)</span>' in html_text


def test_ui_round6_retraining_notes_conclusion_and_all_weeks_chart():
    """Round 6: Verify updated retraining notes, audit conclusion, and All Weeks chart HI removal."""
    html_text = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    norm_html = " ".join(html_text.split())

    assert "no false alarm spike" not in html_text.lower()
    assert "Candidate flags more passes (10 vs 3); intervals overlap, difference not statistically distinguishable." in norm_html
    assert "Frozen AE point estimate higher; intervals overlap." in norm_html
    assert "Large difference (intervals do not overlap); likely reflects the wider training baselines (not tested)." in norm_html
    assert "Retraining recalibrated the scores; combined gated detection and alert rates are not statistically distinguishable. The frozen models remain the reference." in norm_html

    # Verify All Weeks daily mode hides datasets 1, 2, 3 (Daily Min HI / AE / IF)
    assert "mainChart.data.datasets[1].hidden = true;" in html_text
    assert "mainChart.data.datasets[2].hidden = true;" in html_text
    assert "mainChart.data.datasets[3].hidden = true;" in html_text


def _serve_public_ephemeral():
    import functools
    import http.server
    import threading

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    class HighBacklogHTTPServer(http.server.ThreadingHTTPServer):
        request_queue_size = 64
        daemon_threads = True
        allow_reuse_address = True

    handler = functools.partial(QuietHandler, directory=str(PUBLIC_DIR))
    server = HighBacklogHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, port


def test_ui_dataset_switching_resets_and_zero_console_404_errors():
    """Verify initial load, June All Devices merged replay == sum of singles, full dataset resets, 0 console errors, and 0 404s."""
    from playwright.sync_api import sync_playwright

    server, port = _serve_public_ephemeral()
    url = f"http://127.0.0.1:{port}/index.html"

    def read_cards(page):
        return page.evaluate("""() => ({
            total: parseInt(document.getElementById('cardTotal').textContent, 10),
            normal: parseInt(document.getElementById('cardNormal').textContent, 10),
            watch: parseInt(document.getElementById('cardWatch').textContent, 10),
            alert: parseInt(document.getElementById('cardAlert').textContent, 10),
            pattern: parseInt(document.getElementById('cardPattern').textContent, 10),
        })""")

    def assert_june_clean(page, label: str, expected_device: str | None = None):
        dev_opts = page.locator("#deviceSelect option").evaluate_all("els => els.map(e => e.value)")
        assert dev_opts == ["all", "HABD-BGP-1", "HABD-BGP-2", "HABD-BHLE-1"], f"{label}: unexpected device options {dev_opts}"
        if expected_device is not None:
            assert page.locator("#deviceSelect").input_value() == expected_device
        assert not page.locator("#novemberPanels").is_visible(), f"{label}: novemberPanels still visible"
        assert not page.locator("#novFilterControls").is_visible(), f"{label}: novFilterControls still visible"
        assert not page.locator("#novPatternToggleWrap").is_visible(), f"{label}: novPatternToggleWrap still visible"
        assert not page.locator("#novIncludePatternToggle").is_checked(), f"{label}: pattern toggle remained checked"

        cards = {
            "cardTotal": page.locator("#cardTotal").inner_text(),
            "cardTotalSub": page.locator("#cardTotalSub").inner_text(),
            "cardNormal": page.locator("#cardNormal").inner_text(),
            "cardWatch": page.locator("#cardWatch").inner_text(),
            "cardWatchSub": page.locator("#cardWatchSub").inner_text(),
            "cardAlert": page.locator("#cardAlert").inner_text(),
            "cardAlertSub": page.locator("#cardAlertSub").inner_text(),
            "cardPattern": page.locator("#cardPattern").inner_text(),
        }
        for cid, val in cards.items():
            for forbidden in ("Oct", "Nov", "4,412", "4412", "0.227%", "0.113%"):
                assert forbidden not in val, f"{label}: stale text {forbidden!r} in #{cid}={val!r}"
        assert cards["cardTotalSub"] == "31 May – 5 Jun 2026"
        assert cards["cardWatchSub"] == "elevated score + 5°C gate"
        assert cards["cardAlertSub"] == "alert score + 5°C gate"

    def run_replay_to_done(page):
        page.click("#replayBtn")
        page.wait_for_function(
            "() => (document.getElementById('replayStatus')?.textContent || '').startsWith('Done:')",
            timeout=30000,
        )

    def run_sequence(browser, fn):
        console_errs, page_errs, http_errs = [], [], []
        context = browser.new_context()
        page = context.new_page()
        page.on("console", lambda m: console_errs.append((m.type, m.text)) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: page_errs.append(str(e)))
        page.on("response", lambda r: http_errs.append((r.status, r.url)) if r.status >= 400 else None)
        fn(page)
        context.close()
        assert not console_errs, f"Unexpected console errors/warnings: {console_errs}"
        assert not page_errs, f"Unexpected page errors: {page_errs}"
        assert not http_errs, f"Unexpected HTTP >=400 responses: {http_errs}"

    try:
        # 1) load -> Replay in June for each single device AND All Devices; verify sum equivalence
        def seq_load_replay_all_and_each(page):
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            assert_june_clean(page, "load", expected_device="all")
            initial_cards = read_cards(page)
            assert initial_cards == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}

            per_device_counts = {}
            for dev in ("HABD-BGP-1", "HABD-BGP-2", "HABD-BHLE-1"):
                page.select_option("#deviceSelect", dev)
                page.wait_for_timeout(300)
                run_replay_to_done(page)
                assert_june_clean(page, f"Replay ({dev})", expected_device=dev)
                per_device_counts[dev] = read_cards(page)

            page.select_option("#deviceSelect", "all")
            page.wait_for_timeout(300)
            run_replay_to_done(page)
            assert_june_clean(page, "Replay (all)", expected_device="all")
            all_counts = read_cards(page)

            expected_sum = {
                k: sum(per_device_counts[d][k] for d in ("HABD-BGP-1", "HABD-BGP-2", "HABD-BHLE-1"))
                for k in ("total", "normal", "watch", "alert", "pattern")
            }
            assert all_counts == expected_sum == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            assert page.locator("#replayStatus").inner_text() == "Done: 120 passes scored."

        # 2) load -> November -> June -> Replay
        def seq_load_nov_june_replay(page):
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            page.select_option("#datasetSelect", "november")
            page.wait_for_timeout(1200)
            assert page.locator("#deviceSelect").input_value() == "all"
            assert page.locator("#cardTotal").inner_text() == "4412"
            page.check("#novIncludePatternToggle")
            page.select_option("#novWeekSelect", "45")
            page.wait_for_timeout(300)
            page.select_option("#datasetSelect", "june")
            page.wait_for_timeout(700)
            assert page.locator("#replayStatus").inner_text() == ""
            assert read_cards(page) == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            assert_june_clean(page, "load->Nov->June", expected_device="all")
            run_replay_to_done(page)
            assert read_cards(page) == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            assert_june_clean(page, "load->Nov->June->Replay", expected_device="all")

        # 3) June -> November -> Replay -> June -> Replay
        def seq_june_nov_replay_june_replay(page):
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            page.select_option("#datasetSelect", "november")
            page.wait_for_timeout(1200)
            page.click("#replayBtn")
            page.wait_for_timeout(700)
            assert "Pass " in page.locator("#replayStatus").inner_text() or "Done:" in page.locator("#replayStatus").inner_text()
            assert read_cards(page)["total"] > 0
            page.select_option("#datasetSelect", "june")
            page.wait_for_timeout(700)
            assert page.locator("#replayStatus").inner_text() == ""
            assert read_cards(page) == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            assert_june_clean(page, "June->Nov->Replay->June", expected_device="all")
            run_replay_to_done(page)
            assert read_cards(page) == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            assert_june_clean(page, "June->Nov->Replay->June->Replay", expected_device="all")

        # 4) November All Devices + All Weeks replay (per-pass + count-up 4412/4397/10/5/936), HABD-BGP-1 + All Weeks (1373), Week 46 (466)
        def seq_nov_all_and_single_device_replay(page):
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            page.select_option("#datasetSelect", "november")
            page.wait_for_timeout(1200)
            assert page.locator("#deviceSelect").input_value() == "all"
            assert page.locator("#novWeekSelect").input_value() == "all"
            assert page.locator("#cardPatternSub").inner_text() == "Unusual pattern, not an alert: no 5 °C rise"
            y_min_nov = page.evaluate("() => mainChart.options.scales.y.min")
            assert y_min_nov <= 20, f"Chart Y min {y_min_nov} must not exceed 20"

            # Static All Devices + All Weeks preserves Daily Max Temp overview
            static_overview = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                scoredLen: scoredPasses.length,
            })""")
            assert "Daily Max Temp" in static_overview["title"]
            assert static_overview["ds1Hidden"] is True
            assert static_overview["scoredLen"] == 4412

            # Verify duplicate concurrent startReplay calls do not launch parallel replays & chart switches to Per-Pass
            page.select_option("#novSpeedSelect", "10")
            page.wait_for_timeout(100)
            page.evaluate("() => { startReplay(); startReplay(); }")
            page.wait_for_timeout(350)
            mid_state = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                ds2Hidden: mainChart.data.datasets[2].hidden,
                ds3Hidden: mainChart.data.datasets[3].hidden,
                chartPts: mainChart.data.datasets[0].data.length,
            })""")
            mid_cards = read_cards(page)
            assert 0 < mid_cards["total"] <= 4412
            assert "Per-Pass" in mid_state["title"]
            assert not mid_state["ds1Hidden"] and not mid_state["ds2Hidden"] and not mid_state["ds3Hidden"]
            assert mid_state["chartPts"] > 0

            page.wait_for_function(
                "() => (document.getElementById('replayStatus')?.textContent || '').startsWith('Done:')",
                timeout=30000,
            )
            assert page.locator("#replayStatus").inner_text() == "Done: 4412 passes replayed."
            assert read_cards(page) == {"total": 4412, "normal": 4397, "watch": 10, "alert": 5, "pattern": 936}
            fin_all = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                ds2Hidden: mainChart.data.datasets[2].hidden,
                ds3Hidden: mainChart.data.datasets[3].hidden,
                scoredLen: scoredPasses.length,
                alertsPlotted: mainChart.data.datasets[8].data.length,
                watchesPlotted: mainChart.data.datasets[9].data.length,
                chrono: scoredPasses.every((p, i) => i === 0 || scoredPasses[i - 1].time <= p.time),
            })""")
            assert "Per-Pass" in fin_all["title"]
            assert not fin_all["ds1Hidden"] and not fin_all["ds2Hidden"] and not fin_all["ds3Hidden"]
            assert fin_all["scoredLen"] == 4412
            assert fin_all["alertsPlotted"] == 5 and fin_all["watchesPlotted"] == 10
            assert fin_all["chrono"] is True

            # Single device HABD-BGP-1 + All Weeks (40-46) -> Per-Pass (static & replay, 1373 records)
            page.select_option("#deviceSelect", "HABD-BGP-1")
            page.wait_for_timeout(600)
            assert page.locator("#replayStatus").inner_text() == ""
            assert page.locator("#novWeekSelect").input_value() == "all"
            bgp1_static = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                scoredLen: scoredPasses.length,
            })""")
            assert "Per-Pass" in bgp1_static["title"] and bgp1_static["ds1Hidden"] is False
            assert bgp1_static["scoredLen"] == 1373

            run_replay_to_done(page)
            assert page.locator("#replayStatus").inner_text() == "Done: 1373 passes replayed."
            assert read_cards(page) == {"total": 1373, "normal": 1368, "watch": 4, "alert": 1, "pattern": 357}
            bgp1_replay = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                alertsPlotted: mainChart.data.datasets[8].data.length,
                watchesPlotted: mainChart.data.datasets[9].data.length,
                chrono: scoredPasses.every((p, i) => i === 0 || scoredPasses[i - 1].time <= p.time),
            })""")
            assert "Per-Pass" in bgp1_replay["title"] and bgp1_replay["ds1Hidden"] is False
            assert bgp1_replay["alertsPlotted"] == 1 and bgp1_replay["watchesPlotted"] == 4
            assert bgp1_replay["chrono"] is True

            # All Devices + Week 46 -> 466 records in Per-Pass mode without decimation
            page.select_option("#deviceSelect", "all")
            page.wait_for_timeout(400)
            page.select_option("#novWeekSelect", "46")
            page.wait_for_timeout(400)
            wk46 = page.evaluate("""() => ({
                title: document.getElementById('mainChartTitle').textContent,
                ds1Hidden: mainChart.data.datasets[1].hidden,
                scoredLen: scoredPasses.length,
                chartPts: mainChart.data.datasets[0].data.length,
                chrono: scoredPasses.every((p, i) => i === 0 || scoredPasses[i - 1].time <= p.time),
            })""")
            assert "Per-Pass" in wk46["title"] and wk46["ds1Hidden"] is False
            assert wk46["scoredLen"] == 466 and wk46["chartPts"] == 466
            assert wk46["chrono"] is True

            # Changing another control while idle clears status message
            page.select_option("#filterTier", "Alert")
            page.wait_for_timeout(200)
            assert page.locator("#replayStatus").inner_text() == ""

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            run_sequence(browser, seq_load_replay_all_and_each)
            run_sequence(browser, seq_load_nov_june_replay)
            run_sequence(browser, seq_june_nov_replay_june_replay)
            run_sequence(browser, seq_nov_all_and_single_device_replay)

            # 5) Rapid June -> November -> June switch aborts stale delayed November fetch without corrupting June UI
            context = browser.new_context()
            page = context.new_page()
            page_errs = []
            page.on("pageerror", lambda e: page_errs.append(str(e)))
            def delayed_overview(route):
                import time as _t
                _t.sleep(0.35)
                route.continue_()
            page.route("**/demo/nov/overview.json", delayed_overview)
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(300)
            page.select_option("#datasetSelect", "november")
            page.wait_for_timeout(50)
            page.select_option("#datasetSelect", "june")
            page.wait_for_timeout(800)
            assert_june_clean(page, "Rapid Nov->June abort", expected_device="all")
            assert read_cards(page) == {"total": 120, "normal": 114, "watch": 5, "alert": 1, "pattern": 7}
            context.close()

            # 6) Verify non-OK / non-JSON fetch handling produces readable message and clears on control change
            context = browser.new_context()
            page = context.new_page()
            page_errs = []
            page.on("pageerror", lambda e: page_errs.append(str(e)))
            page.route(
                "**/demo/replay_HABD-BGP-1.json",
                lambda route: route.fulfill(status=200, content_type="text/html", body="The page could not be found"),
            )
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            page.select_option("#deviceSelect", "HABD-BGP-1")
            page.wait_for_timeout(300)
            page.click("#replayBtn")
            page.wait_for_timeout(500)
            status_text = page.locator("#replayStatus").inner_text()
            assert "Replay unavailable:" in status_text, f"Expected readable message, got {status_text!r}"
            assert "Unexpected token" not in status_text
            page.select_option("#filterTier", "Watch")
            page.wait_for_timeout(200)
            assert page.locator("#replayStatus").inner_text() == ""
            context.close()
            browser.close()
            assert not page_errs
    finally:
        server.shutdown()


def test_retrain_ungated_note_and_ui_labels_updated():
    raw_html = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    html_text = " ".join(raw_html.split())
    assert "Candidate model recalibrated unscaled raw scores" not in html_text
    assert "Ungated flags are fewer because the retrained scores are calibrated to autumn baselines" in html_text
    assert "Unseen Rake Codes in June" not in html_text
    assert "Rake codes in November not seen in June" in html_text
    assert "All Devices (3 Waysides)" not in html_text
    assert "All Devices (3 Detectors)" in html_text
    assert "Unusual pattern, not an alert: no 5 °C rise" in html_text





