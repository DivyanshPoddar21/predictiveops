#!/usr/bin/env python3
"""
verify_env.py - PredictiveOps environment and dataset verification.

Checks:
  1. Python version
  2. Every package in requirements.txt imports (and reports installed vs pinned version)
  3. data/raw/050626_175011_train_summary.xlsx exists
  4. Sheet 'in' has valid row count and expected 13 columns

Exit code 0 on success, 1 on any failed check.
"""
from __future__ import annotations

import importlib
import logging
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
DATASET = ROOT / "data" / "raw" / "050626_175011_train_summary.xlsx"
SHEET = "in"
EXPECTED_COLUMNS = [
    "DeviceID", "Time", "Train Dir", "Rake Type", "Coach Count", "Axle Count",
    "Max Right Temp", "Max Left Temp", "Max Diff Temp", "Avg Speed",
    "Train No", "Train Name", "Remarks",
]
# pip distribution name -> import name (only where they differ)
IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "python-dateutil": "dateutil",
    "pyyaml": "yaml",
}
MIN_PY, MAX_PY_EXCL = (3, 10), (3, 13)  # TensorFlow 2.18 supports 3.9-3.12; we require 3.10+

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("verify_env")


def check_python() -> bool:
    v = sys.version_info
    log.info("Python %d.%d.%d (%s)", v.major, v.minor, v.micro, sys.executable)
    if not (MIN_PY <= (v.major, v.minor) < MAX_PY_EXCL):
        log.error(
            "Python %d.%d is outside the supported range 3.10-3.12 (TensorFlow 2.18 has no wheels "
            "for 3.13+). FIX: create a venv with a supported interpreter, e.g. "
            "`py -3.11 -m venv .venv` (Windows) or `python3.11 -m venv .venv` (Linux/macOS).",
            v.major, v.minor,
        )
        return False
    return True


def parse_requirements(path: Path) -> list[tuple[str, str | None]]:
    reqs: list[tuple[str, str | None]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:==\s*([^\s;]+))?", line)
        if m:
            reqs.append((m.group(1), m.group(2)))
    return reqs


def check_imports() -> bool:
    if not REQUIREMENTS.is_file():
        log.error("requirements.txt not found at %s. FIX: re-run `python setup_project.py`.", REQUIREMENTS)
        return False
    ok = True
    for dist, pinned in parse_requirements(REQUIREMENTS):
        module = IMPORT_NAMES.get(dist.lower(), dist.replace("-", "_"))
        try:
            importlib.import_module(module)
        except Exception as exc:  # ImportError, but TF can raise others (DLL / ABI issues)
            ok = False
            log.error(
                "IMPORT FAIL  %-16s (%s: %s). FIX: `pip install -r requirements.txt` inside the active venv.",
                dist, type(exc).__name__, exc,
            )
            continue
        try:
            installed = metadata.version(dist)
        except metadata.PackageNotFoundError:
            installed = "unknown"
        if pinned and installed != pinned:
            log.warning("IMPORT OK    %-16s installed=%s pinned=%s (version drift)", dist, installed, pinned)
        else:
            log.info("IMPORT OK    %-16s %s", dist, installed)
    return ok


def check_dataset() -> bool:
    if not DATASET.is_file():
        log.error(
            "Dataset missing: %s. FIX: copy 050626_175011_train_summary.xlsx into data/raw/.",
            DATASET,
        )
        return False
    log.info("Dataset found: %s", DATASET)
    try:
        import pandas as pd

        df = pd.read_excel(DATASET, sheet_name=SHEET, engine="openpyxl")
    except ValueError as exc:
        log.error("Cannot read sheet '%s': %s. FIX: confirm the workbook has a sheet named 'in'.", SHEET, exc)
        return False
    except Exception as exc:
        log.error("Failed to read workbook: %s: %s. FIX: check the file is a valid, non-corrupt .xlsx.",
                  type(exc).__name__, exc)
        return False

    df.columns = [str(c).strip() for c in df.columns]
    log.info("Sheet '%s' shape: %d rows x %d columns", SHEET, *df.shape)
    log.info("Columns: %s", list(df.columns))

    ok = True
    if df.shape[1] != len(EXPECTED_COLUMNS) or len(df) == 0:
        log.error(
            "Shape mismatch: expected (N, %d) with N > 0, got %s. FIX: confirm you copied the original, unmodified export.",
            len(EXPECTED_COLUMNS), df.shape,
        )
        ok = False
    if list(df.columns) != EXPECTED_COLUMNS:
        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
        log.warning("Column names differ from expectation. missing=%s unexpected=%s", missing, extra)
    return ok


def main() -> int:
    results = {
        "python": check_python(),
        "imports": check_imports(),
        "dataset": check_dataset(),
    }
    print()
    for name, passed in results.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if all(results.values()):
        print("\nEnvironment verified. Ready for Phase 2 (EDA & preprocessing).")
        return 0
    print("\nVerification FAILED. Fix the errors above and re-run: python src/verify_env.py")
    return 1


if __name__ == "__main__":
    sys.exit(main())
