# PredictiveOps

PredictiveOps is a hot axle bearing anomaly detection prototype designed for Indian Railways wayside Hot Axle Box Detector (HABD) monitoring (`HABD-BGP-1`, `HABD-BGP-2`, and `HABD-BHLE-1`). It couples baseline-residual feature engineering (`Temp_Resid_Rake`) with unsupervised machine learning models (Isolation Forest and Autoencoder) and a 5 °C physical temperature gate to flag thermal abnormalities prior to fixed-threshold static alarms.

**Decision-support boundary:** PredictiveOps supports, and does not replace, the static HABD alarm rules (`max_temp > 80 °C` for `ICF`, `LHB`, `VANDEBHARAT`, `ENGINE`, `UNKNOWN`; `max_temp > 90 °C` for `BCN_FAMILY`, `FREIGHT_OTHER`).

---

## Datasets

| Dataset | Window | File | Passes (Clean/Deduped) | Role |
|---|---|---|---:|---|
| **Review-2 (June 2026)** | 31 May – 5 Jun 2026 (~5.6 days) | `data/raw/050626_175011_train_summary.xlsx` (sheet `in`) | **583** (463 train / 120 test) | Frozen production-reference training & test split (`v1.0-frozen`); 11 `Suspect_Flat_Sensor` passes flagged |
| **October–November 2026** | 1 Oct – 13 Nov 2026 (~43.5 days) | `data/raw/november/131126_133003_train_summary.csv` | **4,412** (from 4,415 CSV rows; 3 dupes dropped on `DeviceID` + `Time`) | Out-of-time evaluation against frozen Review-2 models (10 Watch, 5 Alert, 936 Pattern Anomalies, 0 static exceeded; 190 flat-sensor passes) |
| **Combined Retrain Experiment** | May–Jun + Oct–Nov 2026 | Both raw files above | **4,995** (3,996 train / 999 test; 185 flat-sensor train passes excluded -> 3,811 clean fit passes) | Research-only retraining comparison (`runs/combined_v2/`); frozen Review-2 models remain reference |
| **Wayside Calibration Workbook** | 15 Feb 2025 – 13 Nov 2026 (valid date range) | `data/external/9. HABD Daily Calibration Data.xlsx` (`HWH`, `MLDT`, `SDAH`, `ASN`) | **127,906** valid paired axle readings | Sensor agreement audit comparing HABD infrared vs. manual handheld pyrometer readings (`runs/calibration/calibration_summary.json`) |

*(Raw telemetry CSV/XLSX files, calibration workbooks, trained model binaries, and `data/processed/predictiveops.db` are local-only artifacts and are excluded from version control.)*

---

## Setup & Quickstart

### 1. Environment Setup
Create and activate a virtual environment, then install dependencies:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run API & Live Dashboard Server
Launch the FastAPI server (`http://localhost:8000`):
```bash
uvicorn src.api:app --port 8000
```
To serve an experimental model directory instead of the frozen `models/` reference, set `PREDICTIVEOPS_CONFIG`:
```powershell
$env:PREDICTIVEOPS_CONFIG = "runs/combined_v2/models/config.json"
uvicorn src.api:app --port 8000
```

### 3. Run Test Suite
Run API consistency, data/privacy, regeneration-equivalence, and static dashboard checks:
```bash
pytest tests/ -v
```

---

## Pipeline Workflows (`src/run_pipeline.py`)

`src/run_pipeline.py` keeps `models/`, thresholds, the 5 °C gate, and `data/processed/` untouched unless `--promote` is explicitly supplied.

### 1. Frozen Evaluation (`--mode frozen_eval`)
Score telemetry batches against the frozen Review-2 models (`models/`) without refitting and write `results.json` / `scores.csv`:
```bash
# Out-of-time evaluation on October–November CSV:
python src/run_pipeline.py --input data/raw/november/131126_133003_train_summary.csv --out-dir runs/nov_frozen --mode frozen_eval

# Reproducibility check on Review-2 workbook:
python src/run_pipeline.py --input data/raw/050626_175011_train_summary.xlsx --out-dir runs/repro_check --mode frozen_eval
```

### 2. Candidate Retraining (`--mode retrain`)
Concatenate one or more input files, deduplicate on `DeviceID` + `Time`, perform an 80/20 chronological split, exclude `Suspect_Flat_Sensor` rows from fitting, recompute baseline medians and scaling, fit candidate Isolation Forest and Autoencoder models, calibrate P95/P99 thresholds, and run the 480-trial synthetic ramp sweep:
```bash
# Research-only combined retrain (does NOT overwrite models/ or data/processed/):
python src/run_pipeline.py --input data/raw/050626_175011_train_summary.xlsx data/raw/november/131126_133003_train_summary.csv --out-dir runs/combined_v2 --mode retrain
```
Add `--promote` only when intentionally promoting a candidate run to `models/` and `data/processed/`.

---

## Calibration Audit & Static Dashboard Export

### 1. Run Calibration Parser (`src/parse_calibration.py`)
Parses sheets `HWH`, `MLDT`, `SDAH`, and `ASN` in `data/external/9. HABD Daily Calibration Data.xlsx` (excluding `Copy of HWH` and empty templates, filtering temperatures outside 5–120 °C, and masking train numbers/staff names), computes deviation aggregates (`HABD - Manual`) and 32 histogram bins (`"< -15"` to `"> +15"`), audits privacy, and writes:
- `runs/calibration/calibration_summary.json`

```bash
python src/parse_calibration.py
```

### 2. Export Static Dashboard Artifacts (`src/export_static_demo.py` & `src/export_november_demo.py`)
Build or refresh static precomputed JSON files under `public/demo/`:

- **June Review-2 demo bundle** (`public/demo/` — 72 synthetic ramp scenarios + device histories/alerts):
  ```bash
  python src/export_static_demo.py
  ```
- **November out-of-time demo bundle** (`public/demo/nov/` — overview, T-024 inspected event, data quality audit, retraining comparison, calibration agreement copied from `runs/calibration/calibration_summary.json`, 21 weekly pass chunk files, and `public/demo/manifest.json`):
  ```bash
  python src/export_november_demo.py
  ```

### 3. Serve `public/` Locally
Preview the complete static dashboard locally with Python's built-in HTTP server:
```bash
python -m http.server 8765 --directory public
```
Open **[http://localhost:8765](http://localhost:8765)** (or `http://localhost:8765/index.html`) in your browser and switch between `Review-2 (May–Jun 2026, 583 passes)` and `November (Oct–Nov 2026, 4,412 passes)` via the dataset selector.

---

## Limitations

- **No Real Failure Labels**: Neither the June (583 passes) nor the October–November (4,412 passes) telemetry dataset contains confirmed bearing-failure or hot-box burn-off ground-truth labels. Anomaly detection sensitivity and lead times are evaluated using synthetic temperature-ramp injections rather than observed failures.
- **Static HABD Rule Stays Primary**: The 5 °C gated ML tiers (Watch / Alert) are strictly advisory decision support. Existing statutory railway static alarm thresholds (`max_temp > 80 °C` for `ICF`, `LHB`, `VANDEBHARAT`, `ENGINE`, `UNKNOWN`; `max_temp > 90 °C` for `BCN_FAMILY`, `FREIGHT_OTHER`) remain in force and are not replaced.
- **Candidate Models Are Research Only**: The combined-data retrained models under `runs/combined_v2/` are for offline comparative audit only. Across the 480-trial stress test and 999-pass test split, combined gated detection rates are not statistically distinguishable from the frozen Review-2 reference (`models/` remains the active reference).
- **Lower November Baselines (Cause Unproven)**: Median `Max_Temp` values in the October–November batch are lower than frozen June baselines in 19 of 20 observed `(DeviceID, Rake_Group)` combinations (ranging from `-2.04` to `-17.05 °C` lower, contributing to a `21.21%` pattern-anomaly rate while the 5 °C thermal gate keeps escalations at `0.34%`). Because ambient weather logs, timetable speed shifts, and hardware recalibration records are not established as ground truth here, the underlying cause of the lower baselines remains unproven.
- **No Unpaired Causal Calibration Claims**: Handheld pyrometer calibration deviations (`mean -1.34 °C`, `N = 127,906`) reflect operator targeting jitter, emissivity, and yard cooling intervals alongside wayside readings; conditioning on noisy bands shows opposite-signed shifts above 50 °C consistent with regression to the mean, and `MLDT` logs lack pass-level arrival timestamps (`0` 5-minute matches forced).
