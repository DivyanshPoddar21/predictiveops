#!/usr/bin/env python3
"""
setup_project.py - PredictiveOps Phase 1 scaffolding.

Creates the project tree, writes requirements.txt and src/verify_env.py.
Idempotent: existing files are kept unless --force is passed.

Usage:
    python setup_project.py [--root predictiveops] [--force]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

log = logging.getLogger("setup_project")

DIRECTORIES = [
    "data/raw",
    "data/processed",
    "models",
    "notebooks",
    "src",
]

REQUIREMENTS = """\
# PredictiveOps - pinned dependencies (Python 3.10-3.12 required by TensorFlow 2.18)

# Core data & math
numpy==1.26.4
pandas==2.2.3
openpyxl==3.1.5

# Machine learning
scikit-learn==1.5.2
joblib==1.4.2

# Deep learning
tensorflow==2.18.0

# Visualization
matplotlib==3.9.2
seaborn==0.13.2

# API & routing
fastapi==0.115.5
uvicorn==0.32.1
pydantic==2.10.3

# Utilities
python-dateutil==2.9.0.post0
tqdm==4.67.1
"""

VERIFY_ENV = r'''#!/usr/bin/env python3
"""
verify_env.py - PredictiveOps environment and dataset verification.

Checks:
  1. Python version
  2. Every package in requirements.txt imports (and reports installed vs pinned version)
  3. data/raw/050626_175011_train_summary.xlsx exists
  4. Sheet 'in' has exactly 583 rows x 13 columns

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
EXPECTED_SHAPE = (583, 13)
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
    if df.shape != EXPECTED_SHAPE:
        log.error(
            "Shape mismatch: expected %s, got %s. FIX: confirm you copied the original, unmodified export.",
            EXPECTED_SHAPE, df.shape,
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
'''

GITIGNORE = """\
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
data/processed/*
models/*
!data/processed/.gitkeep
!models/.gitkeep
"""


def write_file(path: Path, content: str, force: bool) -> None:
    if path.exists() and not force:
        log.info("SKIP    %s (exists; use --force to overwrite)", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    log.info("WRITE   %s (%d bytes)", path, len(content.encode("utf-8")))


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold the PredictiveOps project.")
    parser.add_argument("--root", default="predictiveops", help="project root directory name")
    parser.add_argument("--force", action="store_true", help="overwrite existing generated files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    root = Path(args.root).resolve()
    log.info("Scaffolding PredictiveOps at %s", root)
    try:
        for d in DIRECTORIES:
            p = root / d
            p.mkdir(parents=True, exist_ok=True)
            log.info("MKDIR   %s", p)
            if d != "src":
                (p / ".gitkeep").touch()
        write_file(root / "requirements.txt", REQUIREMENTS, args.force)
        write_file(root / "src" / "__init__.py", "", args.force)
        write_file(root / "src" / "verify_env.py", VERIFY_ENV, args.force)
        write_file(root / ".gitignore", GITIGNORE, args.force)
    except OSError as exc:
        log.error("Filesystem error: %s. FIX: check write permissions for %s.", exc, root)
        return 1

    log.info("Done. Next: cd %s && pip install -r requirements.txt", root.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
