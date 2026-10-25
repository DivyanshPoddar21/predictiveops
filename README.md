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
pytest tests/test_api.py -v
```

## Limitations

- **Short Time Window**: The models are trained on approximately 6 days of operational wayside detector data (31 May to 5 June 2026).
- **No Real Failure Ground Truth**: The observational dataset contains no confirmed real bearing failures or catastrophic journal burn-offs.
- **Simulated Fault Testing**: Performance evaluations and lead-time comparisons against static rules are evaluated strictly via synthetic ramp-heating fault injections.
- **Single Training Window Thresholds**: Model alert and watch thresholds were calibrated empirically over a single training window; real-world deployment across seasons and differing ambient weather conditions requires periodic baseline recalibration.
