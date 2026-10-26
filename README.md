# PredictiveOps

PredictiveOps is a hot axle bearing anomaly detection system designed for Indian Railways wayside Hot Axle Box Detector (HABD) monitoring. It ingest pass records from multi-track wayside detectors and couples baseline-residual feature engineering with unsupervised machine learning models (Isolation Forest and Autoencoder) to detect thermal abnormalities prior to fixed-threshold temperature alarms. An interactive dashboard provides live streaming pass scoring, health index tracking, and counterfactual ramp-fault injection testing.

## Setup & Quickstart

### 1. Environment Setup
Create and activate a virtual environment, then install dependencies:
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Data Placement
Ensure raw HABD data files are placed in `data/raw/`:
- `data/raw/HABD-BGP-1.csv`
- `data/raw/HABD-BGP-2.csv`
- `data/raw/HABD-BHLE-1.csv`

### 3. Preprocessing & Feature Pipeline
Run the unified preprocessing pipeline to clean data, engineer baseline-residual features, and generate train/test splits:
```bash
python src/preprocessing.py
```

### 4. Run the API & Dashboard Server
Launch the FastAPI server with Uvicorn:
```bash
uvicorn src.api:app --port 8000
```
Open your browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

### 5. Run Test Suite
Run training-serving consistency, input validation, and state-safety tests:
```bash
pytest -v
```

## Retraining on new data

The automated pipeline (`src/run_pipeline.py`) allows re-running evaluations and retraining on new telemetry batches without modifying model architectures, hyperparameters, percentile thresholds (P95/P99), or the 5 °C physical consistency gate. Existing models in `models/` and datasets in `data/processed/` are preserved unless `--promote` is explicitly passed.

### 1. Evaluate Frozen Models on New Data (`frozen_eval`)
Assess new raw telemetry passes against existing frozen models without refitting. Generates `runs/<name>/results.json` containing total passes, date ranges, per-device counts, Wilson 95% confidence intervals on gated alert/watch/pattern-anomaly events (with rule-of-three $3/n$ bounds for zero counts), and detector temperature drift metrics:
```bash
python src/run_pipeline.py --input data/raw/050626_175011_train_summary.xlsx --out-dir runs/frozen_eval_batch1 --mode frozen_eval
```

### 2. Retrain Models and Run Counterfactual Sweep (`retrain`)
Concatenates input workbooks, deduplicates on `DeviceID` + `Time`, partitions a chronological 80/20 train/test split, excludes suspect flat sensors, recomputes baseline medians and MinMaxScaler, fits Isolation Forest and Autoencoder models, calibrates thresholds, and executes the 480-trial counterfactual ramp-heating sweep:
```bash
python src/run_pipeline.py --input data/raw/050626_175011_train_summary.xlsx --out-dir runs/retrain_batch1 --mode retrain
```

### 3. Promote Retrained Models to Production (`--promote`)
To deploy retrained models to the default `models/` directory and update `data/processed/`:
```bash
python src/run_pipeline.py --input data/raw/050626_175011_train_summary.xlsx --out-dir runs/retrain_batch1 --mode retrain --promote
```

### 4. Serve an Experimental Run via the API
The API dynamically loads model configurations from the `PREDICTIVEOPS_CONFIG` environment variable (defaults to `models/config.json` if unset):
```bash
# Windows PowerShell:
$env:PREDICTIVEOPS_CONFIG = "runs/retrain_batch1/models/config.json"
uvicorn src.api:app --port 8000

# Linux / macOS:
export PREDICTIVEOPS_CONFIG="runs/retrain_batch1/models/config.json"
uvicorn src.api:app --port 8000
```

## Limitations

- **Short Time Window**: The models are trained on approximately 6 days of operational wayside detector data (31 May to 5 June 2026).
- **No Real Failure Ground Truth**: The observational dataset contains no confirmed real bearing failures or catastrophic journal burn-offs.
- **Simulated Fault Testing**: Performance evaluations and lead-time comparisons against static rules are evaluated strictly via synthetic ramp-heating fault injections.
- **Physical Gate Trade-off**: The 5 °C gate delays the autoencoder's median alert by about 2.1 to 3.2 °C of injected rise (11.6/12.6/13.8 ungated versus 13.7/15.8/16.8 gated) and lowers detection from 92.7% to 89.4% of the 480 trials, in exchange for fewer false alarms on clean test passes.
- **Single Training Window Thresholds**: Model alert and watch thresholds were calibrated empirically over a single training window; real-world deployment across seasons and differing ambient weather conditions requires periodic baseline recalibration.
