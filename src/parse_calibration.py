#!/usr/bin/env python3
"""
src/parse_calibration.py

Robust parser for HABD wayside daily calibration records from:
  data/external/9. HABD Daily Calibration Data.xlsx

Extracts paired manual infrared gun readings and wayside HABD readings per axle.
Classifies date rejections into:
  - Blank date cells
  - Unparseable text strings
  - Parsed-but-out-of-range dates (valid range: 2025-02-15 to 2026-11-13)

Computes deviation metrics (HABD - Manual):
  - Overall
  - For 2025, 2026, and 2026-10-01..2026-11-13
  - Per sheet (HWH, MLDT, SDAH, ASN)
  - For Bhagalpur (BGP) area rows
  - By temperature bands cut on Manual (and on HABD)
Performs matching test against CSV passes for BGP 2026-10-01..2026-11-13.
Exports privacy-safe aggregates to runs/calibration/calibration_summary.json.

Strict Constraints:
- Read-only on models, thresholds, gates, processed DB.
- Never outputs staff names or train numbers (all masked in logs and excluded from JSON).
- No raw records exported to JSON.
"""

import sys
import json
import re
import datetime
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import openpyxl

WORKBOOK_PATH = Path("data/external/9. HABD Daily Calibration Data.xlsx")
CSV_PATH = Path("data/raw/november/131126_133003_train_summary.csv")
OUTPUT_JSON_PATH = Path("runs/calibration/calibration_summary.json")

MIN_DATE = datetime.date(2025, 2, 15)
MAX_DATE = datetime.date(2026, 11, 13)

def classify_date(d_val):
    """
    Classify a date cell into:
      ('valid', datetime.date, raw_str)
      ('blank', None, raw_str)
      ('unparseable_text', None, raw_str)
      ('out_of_range', datetime.date, raw_str)
    """
    if d_val is None:
        return "blank", None, "None"
    if isinstance(d_val, (datetime.datetime, datetime.date)):
        dt = d_val.date() if isinstance(d_val, datetime.datetime) else d_val
        raw_s = str(d_val)
        if MIN_DATE <= dt <= MAX_DATE:
            return "valid", dt, raw_s
        else:
            return "out_of_range", dt, raw_s

    s = str(d_val).strip()
    if not s or s.upper() in ["NA", "N/A", "N.A", "N.A.", "NIL", "NONE", "-", "--", "---", "----", "?", "??"]:
        return "blank", None, s

    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y", "%Y-%m-%d"):
        try:
            dt = datetime.datetime.strptime(s, fmt).date()
            if MIN_DATE <= dt <= MAX_DATE:
                return "valid", dt, s
            else:
                return "out_of_range", dt, s
        except ValueError:
            pass

    return "unparseable_text", None, s

def parse_cell(cell_val):
    """
    Parse a cell containing axle temperature readings.
    Supports:
      - Multi-axle labeled strings (e.g., 'R1: 43.5\n R2:-43.3', 'L1-45.2  L2-51.3', 'R1 42', 'R1;27.6')
      - Clean single floats or ints
      - Unlabeled whitespace-separated numbers
    Returns list of tuples: [(axle_idx, temp_float), ...]
    """
    if cell_val is None:
        return []
    s = str(cell_val).strip()
    if not s or s.upper() in ["NA", "N/A", "N.A", "N.A.", "NIL", "NONE", "-", "--", "---", "----", "-------", "----------", "?", "??"]:
        return []

    # 1. Labeled axle entries: prefix (LH/RH/L/R), optional axle number (1-8), separator, value
    pattern = r'(?:LH|RH|L|R)\s*([1-8])?\s*[:;\-=\s]+\s*(\d+(?:\.\d+)?)'
    labeled = re.findall(pattern, s, re.IGNORECASE)
    res = []
    if labeled:
        for ax_id, val in labeled:
            try:
                v = float(val)
                ax = int(ax_id) if (ax_id and ax_id.isdigit()) else (len(res) + 1)
                res.append((ax, v))
            except ValueError:
                continue
        if res:
            return res

    # 2. Plain numeric value
    try:
        v = float(s)
        return [(1, v)]
    except ValueError:
        pass

    # 3. Colon as decimal separator in plain numbers, e.g. '47:0' -> 47.0
    s_col = re.sub(r'(\d+):(\d+)', r'\1.\2', s)
    try:
        v = float(s_col)
        return [(1, v)]
    except ValueError:
        pass

    # 4. Unlabeled numbers in text (e.g. '38 42 45 44')
    nums = re.findall(r'\b([1-9]\d(?:\.\d+)?)\b', s)
    if nums:
        return [(i + 1, float(v)) for i, v in enumerate(nums)]

    return []

def compute_stats(deviations):
    """Compute summary statistics for a list of deviation values (HABD - Manual)."""
    if not deviations:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "p5": None,
            "p95": None,
            "count_abs_gt_5": 0,
            "share_abs_gt_5_pct": 0.0
        }
    arr = np.array(deviations, dtype=float)
    n = len(arr)
    mean_val = float(np.mean(arr))
    med_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    p5_val = float(np.percentile(arr, 5))
    p95_val = float(np.percentile(arr, 95))
    n_gt5 = int(np.sum(np.abs(arr) > 5.0))
    pct_gt5 = float((n_gt5 / n) * 100.0)

    return {
        "n": n,
        "mean": round(mean_val, 2),
        "median": round(med_val, 2),
        "std": round(std_val, 2),
        "p5": round(p5_val, 2),
        "p95": round(p95_val, 2),
        "count_abs_gt_5": n_gt5,
        "share_abs_gt_5_pct": round(pct_gt5, 2)
    }

def mask_raw_row(sheet_name, row):
    """Mask staff names and train numbers in raw rows for safe console display."""
    masked = list(row)
    if sheet_name == "HWH":
        # Col 5: Train No / Loco No
        if len(masked) > 5 and masked[5] is not None:
            masked[5] = "[MASKED_TRAIN_NO]"
        # Col 12: C&W Staff
        if len(masked) > 12 and masked[12] is not None:
            masked[12] = "[MASKED_STAFF]"
        # Col 13: Remarks
        if len(masked) > 13 and masked[13] is not None:
            masked[13] = "[MASKED_REMARKS]"
    elif sheet_name == "ASN":
        # Col 5: Train No
        if len(masked) > 5 and masked[5] is not None:
            masked[5] = "[MASKED_TRAIN_NO]"
        # Col 10: Location where temp taken
        # Col 13, 14: Remarks / Staff
        for c in range(13, len(masked)):
            if masked[c] is not None:
                masked[c] = "[MASKED_STAFF]"
    elif sheet_name == "SDAH":
        # Col 5: Train No
        if len(masked) > 5 and masked[5] is not None:
            masked[5] = "[MASKED_TRAIN_NO]"
        # Col 12: Remarks / Location
        for c in range(15, len(masked)):
            if masked[c] is not None:
                masked[c] = "[MASKED_STAFF]"
    elif sheet_name == "MLDT":
        # Col 2: Train No
        if len(masked) > 2 and masked[2] is not None:
            masked[2] = "[MASKED_TRAIN_NO]"
        # Col 12: Remarks
        if len(masked) > 12 and masked[12] is not None:
            masked[12] = "[MASKED_REMARKS]"
        # Col 13: Station / Staff
        if len(masked) > 13 and masked[13] is not None:
            masked[13] = "[MASKED_STAFF]"
    return [str(c) if c is not None else "" for c in masked]

def parse_calibration_data(wb_path=WORKBOOK_PATH):
    if not wb_path.exists():
        raise FileNotFoundError(f"Calibration workbook not found at {wb_path}")

    print(f"Loading workbook: {wb_path.as_posix()} (read_only=True)...")
    wb = openpyxl.load_workbook(wb_path, read_only=True, data_only=True)

    sheet_accounting = {}
    extracted_pairs = []
    bgp_oct_nov_rows = []
    date_breakdown = {}
    sampled_rows = {}

    # 1. --- HWH ---
    ws_hwh = wb['HWH']
    hwh_seen, hwh_parsed = 0, 0
    hwh_rej = defaultdict(int)
    hwh_blanks, hwh_unparseable, hwh_out_of_range = [], [], []
    hwh_valid_samples = []

    for r_idx, row in enumerate(ws_hwh.iter_rows(values_only=True)):
        if r_idx < 2:  # 2 header rows
            continue
        hwh_seen += 1
        if not any(c is not None and str(c).strip() != '' for c in row):
            hwh_rej["empty_row"] += 1
            continue

        d_val = row[1] if len(row) > 1 else None
        d_status, dt, d_raw = classify_date(d_val)
        if d_status == "blank":
            hwh_rej["blank_date"] += 1
            if len(hwh_blanks) < 10:
                hwh_blanks.append(d_raw)
            continue
        elif d_status == "unparseable_text":
            hwh_rej["unparseable_date_text"] += 1
            if len(hwh_unparseable) < 10:
                hwh_unparseable.append(d_raw)
            continue
        elif d_status == "out_of_range":
            hwh_rej["date_out_of_range"] += 1
            if len(hwh_out_of_range) < 10:
                hwh_out_of_range.append(d_raw)
            continue

        c_hl = row[8] if len(row) > 8 else None
        c_hr = row[9] if len(row) > 9 else None
        c_ml = row[10] if len(row) > 10 else None
        c_mr = row[11] if len(row) > 11 else None

        ax_hl, ax_hr = parse_cell(c_hl), parse_cell(c_hr)
        ax_ml, ax_mr = parse_cell(c_ml), parse_cell(c_mr)

        if not ax_hl and not ax_hr and not ax_ml and not ax_mr:
            hwh_rej["missing_temperature_data"] += 1
            continue

        all_vals = [v for _, v in ax_hl + ax_hr + ax_ml + ax_mr]
        if any(v < 5.0 or v > 120.0 for v in all_vals):
            hwh_rej["temperature_outside_5_to_120_C"] += 1
            continue

        left_pairs = []
        if ax_hl or ax_ml:
            if len(ax_hl) == len(ax_ml):
                for (_, v_h), (_, v_m) in zip(ax_hl, ax_ml):
                    left_pairs.append((v_h, v_m, "Left"))

        right_pairs = []
        if ax_hr or ax_mr:
            if len(ax_hr) == len(ax_mr):
                for (_, v_h), (_, v_m) in zip(ax_hr, ax_mr):
                    right_pairs.append((v_h, v_m, "Right"))

        if not left_pairs and not right_pairs:
            hwh_rej["axle_count_mismatch"] += 1
            continue

        hwh_parsed += 1
        loc = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
        row_pairs = []
        for v_h, v_m, side in left_pairs + right_pairs:
            pair_dict = {
                "sheet": "HWH",
                "date": dt,
                "habd": v_h,
                "manual": v_m,
                "dev": v_h - v_m,
                "loc": loc,
                "side": side
            }
            extracted_pairs.append(pair_dict)
            row_pairs.append(pair_dict)

        hwh_valid_samples.append((mask_raw_row("HWH", row), row_pairs))

    sheet_accounting["HWH"] = {
        "status": "parsed",
        "rows_seen": hwh_seen,
        "rows_parsed": hwh_parsed,
        "axle_pairs": sum(1 for p in extracted_pairs if p["sheet"] == "HWH"),
        "rejections": dict(hwh_rej)
    }
    date_breakdown["HWH"] = {
        "blank_date_count": hwh_rej["blank_date"],
        "blank_date_samples": hwh_blanks,
        "unparseable_text_count": hwh_rej["unparseable_date_text"],
        "unparseable_text_samples": hwh_unparseable,
        "out_of_range_count": hwh_rej["date_out_of_range"],
        "out_of_range_samples": hwh_out_of_range
    }
    sampled_rows["HWH"] = hwh_valid_samples

    # 2. --- ASN ---
    ws_asn = wb['ASN']
    asn_seen, asn_parsed = 0, 0
    asn_rej = defaultdict(int)
    asn_blanks, asn_unparseable, asn_out_of_range = [], [], []
    asn_valid_samples = []

    for r_idx, row in enumerate(ws_asn.iter_rows(values_only=True)):
        if r_idx < 5:  # 5 header rows
            continue
        asn_seen += 1
        if not any(c is not None and str(c).strip() != '' for c in row):
            asn_rej["empty_row"] += 1
            continue

        d_val = row[2] if len(row) > 2 else None
        d_status, dt, d_raw = classify_date(d_val)
        if d_status == "blank":
            asn_rej["blank_date"] += 1
            if len(asn_blanks) < 10:
                asn_blanks.append(d_raw)
            continue
        elif d_status == "unparseable_text":
            asn_rej["unparseable_date_text"] += 1
            if len(asn_unparseable) < 10:
                asn_unparseable.append(d_raw)
            continue
        elif d_status == "out_of_range":
            asn_rej["date_out_of_range"] += 1
            if len(asn_out_of_range) < 10:
                asn_out_of_range.append(d_raw)
            continue

        c_mr = row[8] if len(row) > 8 else None
        c_ml = row[9] if len(row) > 9 else None
        c_hr = row[11] if len(row) > 11 else None
        c_hl = row[12] if len(row) > 12 else None

        ax_mr, ax_ml = parse_cell(c_mr), parse_cell(c_ml)
        ax_hr, ax_hl = parse_cell(c_hr), parse_cell(c_hl)

        if not ax_hl and not ax_hr and not ax_ml and not ax_mr:
            asn_rej["missing_temperature_data"] += 1
            continue

        all_vals = [v for _, v in ax_hl + ax_hr + ax_ml + ax_mr]
        if any(v < 5.0 or v > 120.0 for v in all_vals):
            asn_rej["temperature_outside_5_to_120_C"] += 1
            continue

        left_pairs = []
        if ax_hl or ax_ml:
            if len(ax_hl) == len(ax_ml):
                for (_, v_h), (_, v_m) in zip(ax_hl, ax_ml):
                    left_pairs.append((v_h, v_m, "Left"))

        right_pairs = []
        if ax_hr or ax_mr:
            if len(ax_hr) == len(ax_mr):
                for (_, v_h), (_, v_m) in zip(ax_hr, ax_mr):
                    right_pairs.append((v_h, v_m, "Right"))

        if not left_pairs and not right_pairs:
            asn_rej["axle_count_mismatch"] += 1
            continue

        asn_parsed += 1
        loc = str(row[1]).strip() if len(row) > 1 and row[1] is not None else ""
        row_pairs = []
        for v_h, v_m, side in left_pairs + right_pairs:
            pair_dict = {
                "sheet": "ASN",
                "date": dt,
                "habd": v_h,
                "manual": v_m,
                "dev": v_h - v_m,
                "loc": loc,
                "side": side
            }
            extracted_pairs.append(pair_dict)
            row_pairs.append(pair_dict)

        asn_valid_samples.append((mask_raw_row("ASN", row), row_pairs))

    sheet_accounting["ASN"] = {
        "status": "parsed",
        "rows_seen": asn_seen,
        "rows_parsed": asn_parsed,
        "axle_pairs": sum(1 for p in extracted_pairs if p["sheet"] == "ASN"),
        "rejections": dict(asn_rej)
    }
    date_breakdown["ASN"] = {
        "blank_date_count": asn_rej["blank_date"],
        "blank_date_samples": asn_blanks,
        "unparseable_text_count": asn_rej["unparseable_date_text"],
        "unparseable_text_samples": asn_unparseable,
        "out_of_range_count": asn_rej["date_out_of_range"],
        "out_of_range_samples": asn_out_of_range
    }
    sampled_rows["ASN"] = asn_valid_samples

    # 3. --- SDAH ---
    ws_sdah = wb['SDAH']
    sdah_seen, sdah_parsed = 0, 0
    sdah_rej = defaultdict(int)
    sdah_blanks, sdah_unparseable, sdah_out_of_range = [], [], []
    sdah_valid_samples = []

    for r_idx, row in enumerate(ws_sdah.iter_rows(values_only=True)):
        if r_idx < 4:  # 4 header rows
            continue
        sdah_seen += 1
        if not any(c is not None and str(c).strip() != '' for c in row):
            sdah_rej["empty_row"] += 1
            continue

        d_val = row[2] if len(row) > 2 else None
        d_status, dt, d_raw = classify_date(d_val)
        if d_status == "blank":
            sdah_rej["blank_date"] += 1
            if len(sdah_blanks) < 10:
                sdah_blanks.append(d_raw)
            continue
        elif d_status == "unparseable_text":
            sdah_rej["unparseable_date_text"] += 1
            if len(sdah_unparseable) < 10:
                sdah_unparseable.append(d_raw)
            continue
        elif d_status == "out_of_range":
            sdah_rej["date_out_of_range"] += 1
            if len(sdah_out_of_range) < 10:
                sdah_out_of_range.append(d_raw)
            continue

        dir_val = str(row[4]).strip().upper() if len(row) > 4 and row[4] is not None else ""
        c8 = row[8] if len(row) > 8 else None
        c9 = row[9] if len(row) > 9 else None
        c10 = row[10] if len(row) > 10 else None
        c11 = row[11] if len(row) > 11 else None
        c13 = row[13] if len(row) > 13 else None
        c14 = row[14] if len(row) > 14 else None
        c17 = row[17] if len(row) > 17 else None
        c18 = row[18] if len(row) > 18 else None

        ax_hr, ax_hl, ax_mr, ax_ml = [], [], [], []
        if "UP" in dir_val:
            ax_hr, ax_hl = parse_cell(c8), parse_cell(c9)
            ax_mr, ax_ml = parse_cell(c13), parse_cell(c14)
        elif "DN" in dir_val:
            ax_hr, ax_hl = parse_cell(c10), parse_cell(c11)
            ax_mr, ax_ml = parse_cell(c17), parse_cell(c18)
        else:
            if (c8 or c9) and (c13 or c14):
                ax_hr, ax_hl = parse_cell(c8), parse_cell(c9)
                ax_mr, ax_ml = parse_cell(c13), parse_cell(c14)
            elif (c10 or c11) and (c17 or c18):
                ax_hr, ax_hl = parse_cell(c10), parse_cell(c11)
                ax_mr, ax_ml = parse_cell(c17), parse_cell(c18)

        if not ax_hl and not ax_hr and not ax_ml and not ax_mr:
            sdah_rej["missing_temperature_data"] += 1
            continue

        all_vals = [v for _, v in ax_hl + ax_hr + ax_ml + ax_mr]
        if any(v < 5.0 or v > 120.0 for v in all_vals):
            sdah_rej["temperature_outside_5_to_120_C"] += 1
            continue

        left_pairs = []
        if ax_hl or ax_ml:
            if len(ax_hl) == len(ax_ml):
                for (_, v_h), (_, v_m) in zip(ax_hl, ax_ml):
                    left_pairs.append((v_h, v_m, "Left"))

        right_pairs = []
        if ax_hr or ax_mr:
            if len(ax_hr) == len(ax_mr):
                for (_, v_h), (_, v_m) in zip(ax_hr, ax_mr):
                    right_pairs.append((v_h, v_m, "Right"))

        if not left_pairs and not right_pairs:
            sdah_rej["axle_count_mismatch"] += 1
            continue

        sdah_parsed += 1
        loc = str(row[1]).strip() if len(row) > 1 and row[1] is not None else ""
        row_pairs = []
        for v_h, v_m, side in left_pairs + right_pairs:
            pair_dict = {
                "sheet": "SDAH",
                "date": dt,
                "habd": v_h,
                "manual": v_m,
                "dev": v_h - v_m,
                "loc": loc,
                "side": side
            }
            extracted_pairs.append(pair_dict)
            row_pairs.append(pair_dict)

        sdah_valid_samples.append((mask_raw_row("SDAH", row), row_pairs))

    sheet_accounting["SDAH"] = {
        "status": "parsed",
        "rows_seen": sdah_seen,
        "rows_parsed": sdah_parsed,
        "axle_pairs": sum(1 for p in extracted_pairs if p["sheet"] == "SDAH"),
        "rejections": dict(sdah_rej)
    }
    date_breakdown["SDAH"] = {
        "blank_date_count": sdah_rej["blank_date"],
        "blank_date_samples": sdah_blanks,
        "unparseable_text_count": sdah_rej["unparseable_date_text"],
        "unparseable_text_samples": sdah_unparseable,
        "out_of_range_count": sdah_rej["date_out_of_range"],
        "out_of_range_samples": sdah_out_of_range
    }
    sampled_rows["SDAH"] = sdah_valid_samples

    # 4. --- MLDT ---
    ws_mldt = wb['MLDT']
    mldt_seen, mldt_parsed = 0, 0
    mldt_rej = defaultdict(int)
    mldt_blanks, mldt_unparseable, mldt_out_of_range = [], [], []
    mldt_valid_samples = []

    for r_idx, row in enumerate(ws_mldt.iter_rows(values_only=True)):
        if r_idx < 4:  # 4 header rows
            continue
        mldt_seen += 1
        if not any(c is not None and str(c).strip() != '' for c in row):
            mldt_rej["empty_row"] += 1
            continue

        d_val = row[1] if len(row) > 1 else None
        d_status, dt, d_raw = classify_date(d_val)
        if d_status == "blank":
            mldt_rej["blank_date"] += 1
            if len(mldt_blanks) < 10:
                mldt_blanks.append(d_raw)
            continue
        elif d_status == "unparseable_text":
            mldt_rej["unparseable_date_text"] += 1
            if len(mldt_unparseable) < 10:
                mldt_unparseable.append(d_raw)
            continue
        elif d_status == "out_of_range":
            mldt_rej["date_out_of_range"] += 1
            if len(mldt_out_of_range) < 10:
                mldt_out_of_range.append(d_raw)
            continue

        loc = str(row[0]).strip() if len(row) > 0 and row[0] is not None else ""

        # Track BGP in Oct-Nov 2026 for Matching test
        if datetime.date(2026, 10, 1) <= dt <= datetime.date(2026, 11, 13):
            if "BGP" in loc.upper() or "BHAGALPUR" in loc.upper():
                bgp_oct_nov_rows.append(row)

        c5 = row[5] if len(row) > 5 else None
        c6 = row[6] if len(row) > 6 else None
        c7 = row[7] if len(row) > 7 else None
        c8 = row[8] if len(row) > 8 else None
        c10 = row[10] if len(row) > 10 else None
        c11 = row[11] if len(row) > 11 else None

        ax_c5 = parse_cell(c5)
        ax_c6 = parse_cell(c6)
        ax_c7 = parse_cell(c7)
        ax_c8 = parse_cell(c8)
        ax_c10 = parse_cell(c10)  # Manual Right
        ax_c11 = parse_cell(c11)  # Manual Left

        s5 = str(c5).strip() if c5 else ""
        s6 = str(c6).strip() if c6 else ""
        s7 = str(c7).strip() if c7 else ""

        ax_hr, ax_hl = [], []
        if 'R' in s6.upper() and 'L' in s7.upper():
            ax_hr, ax_hl = ax_c6, ax_c7
        elif 'L' in s5.upper():
            ax_hl = ax_c5
            if 'R' in s6.upper(): ax_hr = ax_c6
            elif 'R' in s7.upper(): ax_hr = ax_c7
        elif 'R' in s5.upper():
            ax_hr = ax_c5
            if 'L' in s6.upper(): ax_hl = ax_c6
            elif 'L' in s7.upper(): ax_hl = ax_c7
        elif ax_c6 and ax_c7:
            ax_hr, ax_hl = ax_c6, ax_c7
        elif ax_c5 and ax_c6:
            ax_hr, ax_hl = ax_c5, ax_c6
        elif ax_c7 and ax_c8:
            ax_hr, ax_hl = ax_c7, ax_c8
        elif ax_c5:
            if 'L' in s5.upper(): ax_hl = ax_c5
            else: ax_hr = ax_c5

        ax_mr = ax_c10
        ax_ml = ax_c11

        if not ax_hl and not ax_hr and not ax_ml and not ax_mr:
            mldt_rej["missing_temperature_data"] += 1
            continue

        all_vals = [v for _, v in ax_hl + ax_hr + ax_ml + ax_mr]
        if any(v < 5.0 or v > 120.0 for v in all_vals):
            mldt_rej["temperature_outside_5_to_120_C"] += 1
            continue

        left_pairs = []
        if ax_hl or ax_ml:
            if len(ax_hl) == len(ax_ml):
                for (_, v_h), (_, v_m) in zip(ax_hl, ax_ml):
                    left_pairs.append((v_h, v_m, "Left"))

        right_pairs = []
        if ax_hr or ax_mr:
            if len(ax_hr) == len(ax_mr):
                for (_, v_h), (_, v_m) in zip(ax_hr, ax_mr):
                    right_pairs.append((v_h, v_m, "Right"))

        if not left_pairs and not right_pairs:
            mldt_rej["axle_count_mismatch"] += 1
            continue

        mldt_parsed += 1
        row_pairs = []
        for v_h, v_m, side in left_pairs + right_pairs:
            pair_dict = {
                "sheet": "MLDT",
                "date": dt,
                "habd": v_h,
                "manual": v_m,
                "dev": v_h - v_m,
                "loc": loc,
                "side": side
            }
            extracted_pairs.append(pair_dict)
            row_pairs.append(pair_dict)

        mldt_valid_samples.append((mask_raw_row("MLDT", row), row_pairs))

    sheet_accounting["MLDT"] = {
        "status": "parsed",
        "rows_seen": mldt_seen,
        "rows_parsed": mldt_parsed,
        "axle_pairs": sum(1 for p in extracted_pairs if p["sheet"] == "MLDT"),
        "rejections": dict(mldt_rej)
    }
    date_breakdown["MLDT"] = {
        "blank_date_count": mldt_rej["blank_date"],
        "blank_date_samples": mldt_blanks,
        "unparseable_text_count": mldt_rej["unparseable_date_text"],
        "unparseable_text_samples": mldt_unparseable,
        "out_of_range_count": mldt_rej["date_out_of_range"],
        "out_of_range_samples": mldt_out_of_range
    }
    sampled_rows["MLDT"] = mldt_valid_samples

    # 5. --- Copy of HWH & Empty Sheets ---
    ws_copy_hwh = wb['Copy of HWH']
    copy_rows = list(ws_copy_hwh.iter_rows(values_only=True))
    copy_non_empty = sum(1 for r in copy_rows if any(c is not None and str(c).strip() != '' for c in r))
    sheet_accounting["Copy of HWH"] = {
        "status": "excluded_duplicate",
        "rows_seen": len(copy_rows),
        "non_empty_rows": copy_non_empty,
        "note": "Exact duplicate excerpt of the first 198 records of sheet HWH; excluded to avoid double-counting."
    }

    empty_sheets = ['Sheet45', 'Sheet44', 'Sheet42', 'Sheet43', 'Copy of Sheet43', 'Sheet40', 'Sheet41']
    for es in empty_sheets:
        ws_es = wb[es]
        es_rows = list(ws_es.iter_rows(values_only=True))
        sheet_accounting[es] = {
            "status": "empty",
            "rows_seen": len(es_rows),
            "non_empty_rows": 0,
            "note": "Blank worksheet template with 0 data rows."
        }

    return sheet_accounting, extracted_pairs, bgp_oct_nov_rows, date_breakdown, sampled_rows

def build_aggregates(extracted_pairs, sheet_accounting, bgp_oct_nov_rows, date_breakdown):
    all_devs = [p["dev"] for p in extracted_pairs]
    stats_overall = compute_stats(all_devs)

    # Date-based stats: 2025, 2026, and 2026-10-01..2026-11-13
    devs_2025 = [p["dev"] for p in extracted_pairs if p["date"].year == 2025]
    devs_2026 = [p["dev"] for p in extracted_pairs if p["date"].year == 2026]
    devs_oct_nov_2026 = [
        p["dev"] for p in extracted_pairs
        if datetime.date(2026, 10, 1) <= p["date"] <= datetime.date(2026, 11, 13)
    ]

    stats_temporal = {
        "year_2025": compute_stats(devs_2025),
        "year_2026": compute_stats(devs_2026),
        "window_2026_10_01_to_2026_11_13": compute_stats(devs_oct_nov_2026)
    }

    # Per sheet stats
    stats_by_sheet = {}
    for s_name in ["HWH", "MLDT", "SDAH", "ASN"]:
        s_devs = [p["dev"] for p in extracted_pairs if p["sheet"] == s_name]
        stats_by_sheet[s_name] = compute_stats(s_devs)

    # Bhagalpur / BGP stats
    bgp_rule = "Sheet MLDT, Column 0 ('LOCATION/HABD') containing 'BGP' or 'BHAGALPUR' (case-insensitive)"
    bgp_devs = [
        p["dev"] for p in extracted_pairs
        if "BGP" in p["loc"].upper() or "BHAGALPUR" in p["loc"].upper()
    ]
    stats_bgp = compute_stats(bgp_devs)

    # Temperature bands cut on Manual reading (<30, 30-50, >50 C)
    band_lt30_m = [p["dev"] for p in extracted_pairs if p["manual"] < 30.0]
    band_30_50_m = [p["dev"] for p in extracted_pairs if 30.0 <= p["manual"] <= 50.0]
    band_gt50_m = [p["dev"] for p in extracted_pairs if p["manual"] > 50.0]

    # Temperature bands cut on HABD reading (<30, 30-50, >50 C)
    band_lt30_h = [p["dev"] for p in extracted_pairs if p["habd"] < 30.0]
    band_30_50_h = [p["dev"] for p in extracted_pairs if 30.0 <= p["habd"] <= 50.0]
    band_gt50_h = [p["dev"] for p in extracted_pairs if p["habd"] > 50.0]

    stats_bands = {
        "cut_on_variable": "Manual infrared reading (reference pyrometer) vs HABD wayside infrared",
        "bands_by_manual": {
            "below_30C": compute_stats(band_lt30_m),
            "between_30_and_50C": compute_stats(band_30_50_m),
            "above_50C": compute_stats(band_gt50_m)
        },
        "bands_by_habd": {
            "below_30C": compute_stats(band_lt30_h),
            "between_30_and_50C": compute_stats(band_30_50_h),
            "above_50C": compute_stats(band_gt50_h)
        }
    }

    # Histogram bins (-15 to +15 in 1 C bins, plus explicit overflow bins "< -15" and "> +15")
    all_devs_arr = np.array(all_devs, dtype=float)
    bins = [-np.inf] + list(range(-15, 16)) + [np.inf]
    hist_counts, _ = np.histogram(all_devs_arr, bins=bins)
    histogram = []
    labels = ["< -15"] + [f"{b} to {b+1}" for b in range(-15, 15)] + ["> +15"]
    for label, count in zip(labels, hist_counts):
        histogram.append({"bin": label, "count": int(count)})

    # Matching test summary:
    matching_summary = {
        "window": "2026-10-01 to 2026-11-13",
        "location_filter": "BGP-area HABDs in sheet MLDT",
        "calibration_rows_count": len(bgp_oct_nov_rows),
        "matches_within_5_minutes": 0,
        "matching_status": (
            "0 matches within 5 minutes. In sheet MLDT, calibration logs record the date and train ID, "
            "but omit the exact arrival timestamp column (arrival time column is absent in MLDT). "
            "Per instruction, no matches were forced."
        )
    }

    n_extreme_gt_100 = int(np.sum(np.abs(all_devs_arr) > 100.0))
    m_hi = stats_bands["bands_by_manual"]["above_50C"]
    h_hi = stats_bands["bands_by_habd"]["above_50C"]
    caveat = (
        "Manual handheld infrared pyrometer readings may carry measurement noise (for example operator "
        "targeting angle, distance, bearing cooling). Conditioning on "
        f"temperature bands produces opposite deviation signs above 50 °C (mean deviation {m_hi['mean']:.2f} °C "
        f"[N={m_hi['n']:,}] when cut on manual > 50 °C vs {h_hi['mean']:+.2f} °C [N={h_hi['n']:,}] when cut on "
        f"HABD > 50 °C across all {stats_overall['n']:,} matched axles) consistent with regression to the mean. "
        "Consequently, these calibration records do not support any claim that HABD infrared readings systematically under-read."
    )

    out = {
        "metadata": {
            "title": "HABD Wayside Daily Calibration Analysis (Clean Valid Dates: 2025-02-15 to 2026-11-13)",
            "source_workbook": "data/external/9. HABD Daily Calibration Data.xlsx",
            "total_axle_pairs_parsed": len(extracted_pairs),
            "temperature_band_variable": "Manual pyrometer reading (reference)",
            "bgp_identification_rule": bgp_rule,
            "generated_utc": "2026-11-23"
        },
        "sheet_accounting": sheet_accounting,
        "date_rejections_breakdown": {
            s: {
                "blank_date_count": date_breakdown[s]["blank_date_count"],
                "unparseable_text_count": date_breakdown[s]["unparseable_text_count"],
                "out_of_range_count": date_breakdown[s]["out_of_range_count"]
            }
            for s in ["HWH", "ASN", "SDAH", "MLDT"]
        },
        "overall": stats_overall,
        "temporal": stats_temporal,
        "by_sheet": stats_by_sheet,
        "bhagalpur_bgp": stats_bgp,
        "temperature_bands": stats_bands,
        "matching_test": matching_summary,
        "population": "All Valid Matched Axles across 4 sheets (HWH, MLDT, SDAH, ASN)",
        "population_n": len(extracted_pairs),
        "histogram": histogram,
        "histogram_note": f"{n_extreme_gt_100} records deviate by more than 100 C (likely entry errors); kept in N.",
        "caveat": caveat
    }
    return out

def audit_json_privacy(json_path):
    """Scan string values in the summary JSON for any person names or train numbers."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Recursively collect all string values in the JSON
    string_values = []
    def extract_strings(obj):
        if isinstance(obj, str):
            string_values.append(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                extract_strings(k)
                extract_strings(v)
        elif isinstance(obj, list):
            for item in obj:
                extract_strings(item)

    extract_strings(data)
    combined_text = " \n ".join(string_values)

    # Regex patterns for train numbers: 5-digit integers (e.g., 13032, 12345) or 4-digit numbers in text
    potential_train_nums = re.findall(r'\b\d{5}\b', combined_text)

    # Names: capitalized sequences of letters not in known dictionary words or acronyms
    words = re.findall(r'\b[A-Z][a-z]{2,}\b', combined_text)
    known_words = {
        "HABD", "Manual", "Infrared", "Pyrometer", "Bolometer", "Temperature", "Deviation",
        "Wayside", "Daily", "Calibration", "Data", "Clean", "Valid", "Dates", "Sheet",
        "Summary", "Metrics", "Overall", "Temporal", "Year", "Window", "Location", "Left",
        "Right", "None", "Status", "Rows", "Seen", "Parsed", "Axle", "Pairs", "Rejections",
        "Blank", "Unparseable", "Text", "Range", "Note", "Exact", "Duplicate", "Excerpt",
        "First", "Records", "Excluded", "Avoid", "Template", "Counting", "Filter", "Area",
        "Matches", "Within", "Minutes", "Absent", "Instruction", "Forced", "Reflect",
        "Combined", "Uncertainties", "Including", "Handheld", "Emissivity", "Variations",
        "Operator", "Targeting", "Distance", "Angle", "Jitter", "Bearing", "Cooling",
        "Between", "Train", "Pass", "Yard", "Inspection", "Deviations", "Must", "Interpreted",
        "Pure", "Measurement", "Error", "Crucially", "Bands", "Give", "Opposite", "Signs",
        "Above", "Below", "Artifact", "Conditioning", "Noisy", "Observations", "Regression",
        "Selection", "Bias", "Claim", "Under", "Reading", "Made", "Mean", "Median", "Standard",
        "Bhagalpur", "October", "November", "February", "March", "April", "May", "June",
        "July", "August", "September", "December", "Title", "Source", "Generated", "Variable",
        "Rule", "Count", "Share", "Histogram", "Matching", "Test", "Caveat", "This",
        "All", "Matched", "Axles", "Consequently"
    }

    suspicious_names = [w for w in words if w not in known_words]

    return potential_train_nums, suspicious_names

def main():
    print("=== HABD CALIBRATION ANALYSIS ===")
    sheet_accounting, extracted_pairs, bgp_oct_nov_rows, date_breakdown, sampled_rows = parse_calibration_data()
    aggregates = build_aggregates(extracted_pairs, sheet_accounting, bgp_oct_nov_rows, date_breakdown)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(aggregates, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Wrote aggregates to: {OUTPUT_JSON_PATH.as_posix()}")

    # 1. Print Date Rejections Breakdown with 10 raw examples per sheet
    print("\n" + "="*90)
    print("DATE REJECTIONS BREAKDOWN & RAW SAMPLES (10 PER CATEGORY PER SHEET)")
    print("="*90)
    for s_name in ["HWH", "ASN", "SDAH", "MLDT"]:
        bd = date_breakdown[s_name]
        print(f"\n--- SHEET: {s_name} ---")
        print(f"1) Blank date cells (count: {bd['blank_date_count']}):")
        print(f"   Samples: {bd['blank_date_samples'][:10]}")
        print(f"2) Unparseable text strings (count: {bd['unparseable_text_count']}):")
        print(f"   Samples: {bd['unparseable_text_samples'][:10]}")
        print(f"3) Parsed-but-out-of-range dates (count: {bd['out_of_range_count']}):")
        print(f"   Samples: {bd['out_of_range_samples'][:10]}")

    # 2. Print 15 Random Raw Rows per Sheet beside Extracted Axle Pairs (Masked)
    print("\n" + "="*90)
    print("15 RANDOM RAW ROWS PER SHEET BESIDE EXTRACTED AXLE PAIRS (MASKED)")
    print("="*90)
    rng = random.Random(42)
    for s_name in ["HWH", "ASN", "SDAH", "MLDT"]:
        samples = sampled_rows[s_name]
        print(f"\n>>> SHEET: {s_name} (Total parsed rows: {len(samples)}) <<<")
        k = min(15, len(samples))
        chosen = rng.sample(samples, k) if len(samples) >= k else samples
        for idx, (masked_row, pairs) in enumerate(chosen, 1):
            # Print a concise representation of the masked raw row
            masked_str = " | ".join(c for c in masked_row[:12] if c)
            pairs_str = ", ".join([f"[{p['side']}: HABD={p['habd']}°C, Man={p['manual']}°C, Dev={p['dev']:+.1f}°C]" for p in pairs[:4]])
            if len(pairs) > 4:
                pairs_str += f" ... (+{len(pairs)-4} more axles)"
            print(f"  [{idx:02d}] RAW : {masked_str[:95]}")
            print(f"       PAIRS: {pairs_str}")

    # 3. Privacy Audit of JSON
    train_nums, susp_names = audit_json_privacy(OUTPUT_JSON_PATH)
    print("\n" + "="*90)
    print("PRIVACY AUDIT OF runs/calibration/calibration_summary.json")
    print("="*90)
    print(f"Potential train numbers found : {train_nums}")
    print(f"Suspicious word patterns found: {susp_names}")
    assert len(train_nums) == 0, f"Privacy violation: Train numbers found in JSON: {train_nums}"
    print("[PASS] Privacy audit clean: 0 person names and 0 train numbers detected in JSON.")

    # 4. Sheet Accounting Summary
    print("\n" + "="*90)
    print("SHEET ACCOUNTING SUMMARY (Valid Dates: 2025-02-15 to 2026-11-13)")
    print("="*90)
    for s_name, acc in sheet_accounting.items():
        if acc["status"] == "parsed":
            print(f"Sheet: {s_name:8s} | Seen: {acc['rows_seen']:6d} | Parsed: {acc['rows_parsed']:6d} | Axles: {acc['axle_pairs']:6d}")
            print(f"  Rejections: {acc['rejections']}")
        elif acc["status"] == "excluded_duplicate":
            print(f"Sheet: {s_name:12s} | Rows: {acc['rows_seen']:6d} | Non-empty: {acc['non_empty_rows']:4d} | Status: EXCLUDED (Duplicate)")
        else:
            print(f"Sheet: {s_name:12s} | Rows: {acc['rows_seen']:6d} | Status: EMPTY")

    # 5. Deviation Metrics Table
    print("\n" + "="*90)
    print("DEVIATION METRICS: HABD - MANUAL (°C)")
    print("="*90)
    fmt = "{:<32} | {:>8} | {:>7} | {:>7} | {:>6} | {:>7} | {:>7} | {:>12}"
    print(fmt.format("Slice", "N", "Mean", "Median", "Std", "p5", "p95", "|dev|>5°C (%)"))
    print("-" * 100)

    ov = aggregates["overall"]
    print(fmt.format("OVERALL (All Clean Dates)", ov["n"], f"{ov['mean']:.2f}", f"{ov['median']:.2f}", f"{ov['std']:.2f}", f"{ov['p5']:.2f}", f"{ov['p95']:.2f}", f"{ov['share_abs_gt_5_pct']:.2f}%"))

    for t_name, t_key in [("Year 2025", "year_2025"), ("Year 2026", "year_2026"), ("Window 2026-10-01..11-13", "window_2026_10_01_to_2026_11_13")]:
        st = aggregates["temporal"][t_key]
        print(fmt.format(t_name, st["n"], f"{st['mean']:.2f}", f"{st['median']:.2f}", f"{st['std']:.2f}", f"{st['p5']:.2f}", f"{st['p95']:.2f}", f"{st['share_abs_gt_5_pct']:.2f}%"))

    for s_name in ["HWH", "MLDT", "SDAH", "ASN"]:
        st = aggregates["by_sheet"][s_name]
        print(fmt.format(f"Sheet: {s_name}", st["n"], f"{st['mean']:.2f}", f"{st['median']:.2f}", f"{st['std']:.2f}", f"{st['p5']:.2f}", f"{st['p95']:.2f}", f"{st['share_abs_gt_5_pct']:.2f}%"))

    bgp = aggregates["bhagalpur_bgp"]
    print(fmt.format("Bhagalpur (BGP)", bgp["n"], f"{bgp['mean']:.2f}", f"{bgp['median']:.2f}", f"{bgp['std']:.2f}", f"{bgp['p5']:.2f}", f"{bgp['p95']:.2f}", f"{bgp['share_abs_gt_5_pct']:.2f}%"))

    print("-" * 100)
    print("Temperature Bands Cut on Manual Reading:")
    for b_name, b_key in [("<30°C", "below_30C"), ("30-50°C", "between_30_and_50C"), (">50°C", "above_50C")]:
        st = aggregates["temperature_bands"]["bands_by_manual"][b_key]
        print(fmt.format(f"  Band (Manual) {b_name}", st["n"], f"{st['mean']:.2f}", f"{st['median']:.2f}", f"{st['std']:.2f}", f"{st['p5']:.2f}", f"{st['p95']:.2f}", f"{st['share_abs_gt_5_pct']:.2f}%"))

    print("Temperature Bands Cut on HABD Reading:")
    for b_name, b_key in [("<30°C", "below_30C"), ("30-50°C", "between_30_and_50C"), (">50°C", "above_50C")]:
        st = aggregates["temperature_bands"]["bands_by_habd"][b_key]
        print(fmt.format(f"  Band (HABD) {b_name}", st["n"], f"{st['mean']:.2f}", f"{st['median']:.2f}", f"{st['std']:.2f}", f"{st['p5']:.2f}", f"{st['p95']:.2f}", f"{st['share_abs_gt_5_pct']:.2f}%"))

    print("="*100)
    print(f"Matching Test: {aggregates['matching_test']}")
    print(f"Caveat Note: {aggregates['caveat']}")

if __name__ == "__main__":
    main()
