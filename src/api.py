#!/usr/bin/env python3
"""
api.py – PredictiveOps Scoring API (FastAPI).

Loads models from models/config.json at startup.
All model paths come from config – nothing is hard-coded.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import tensorflow as tf  # noqa: E402
tf.get_logger().setLevel("ERROR")
from tensorflow import keras  # noqa: E402

# ── Resolve project root ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import (  # noqa: E402
    _classify_rake,
    build_features,
    scale,
    CONTINUOUS_COLS,
)
from storage import (  # noqa: E402
    init_db,
    save_pass,
    save_alert,
    get_alerts,
    get_history,
    get_recommendation,
    record_run,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("api")

# ── Global state ─────────────────────────────────────────────────────────────
def get_config_path() -> Path:
    env_cfg = os.environ.get("PREDICTIVEOPS_CONFIG")
    if env_cfg:
        p = Path(env_cfg)
        return p if p.is_absolute() else ROOT / p
    return ROOT / "models" / "config.json"

CONFIG_PATH = get_config_path()

_state = {
    "config": {},
    "feat_cols": [],
    "thresholds": {},
    "medians": {},
    "scaler": None,
    "if_model": None,
    "ae_model": None,
    "gate_value": 5.0,
    "static_map": {},
    "device_history": defaultdict(pd.DataFrame),
    "known_devices": set(),
    "loaded": False,
}

_api_log_path: Path = ROOT / "data" / "processed" / "api_log.jsonl"

# ── Pydantic models ──────────────────────────────────────────────────────────

KNOWN_DEVICES = {"HABD-BGP-1", "HABD-BGP-2", "HABD-BHLE-1"}


class PassRecord(BaseModel):
    DeviceID: str
    Time: str
    Train_Dir: str = Field(..., alias="Train Dir")
    Rake_Type: str = Field(..., alias="Rake Type")
    Coach_Count: int = Field(..., alias="Coach Count", ge=0)
    Axle_Count: int = Field(..., alias="Axle Count", ge=0)
    Max_Right_Temp: float = Field(..., alias="Max Right Temp", ge=-20, le=150)
    Max_Left_Temp: float = Field(..., alias="Max Left Temp", ge=-20, le=150)
    Max_Diff_Temp: float = Field(..., alias="Max Diff Temp", ge=-20, le=150)
    Avg_Speed: float = Field(..., alias="Avg Speed", ge=0)

    model_config = {"populate_by_name": True}

    @field_validator("DeviceID")
    @classmethod
    def validate_device(cls, v: str) -> str:
        if v not in KNOWN_DEVICES:
            raise ValueError(f"Unknown DeviceID '{v}'. Known: {sorted(KNOWN_DEVICES)}")
        return v


class ScoreResponse(BaseModel):
    row_id: int
    DeviceID: str
    Time: str
    if_score: float
    ae_score: float
    if_health: float
    ae_health: float
    if_gated_tier: str
    ae_gated_tier: str
    combined_tier: str
    static_rule_status: str
    static_threshold_degC: float
    Temp_Resid_Rake: float
    Speed_Imputed: int
    Suspect_Flat_Sensor: int
    pattern_anomaly: bool = False
    recommendation: str = ""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _compute_health_index(score: float, model_key: str) -> float:
    """Map anomaly score → 0..100 health index using clean training scores ECDF."""
    clean_scores = _state.get("clean_train_ae_scores") if model_key == "autoencoder" else _state.get("clean_train_if_scores")
    if clean_scores is not None and len(clean_scores) > 0:
        ecdf = np.searchsorted(clean_scores, score, side="right") / len(clean_scores)
        return float(round(100.0 * (1.0 - ecdf), 2))

    a = _state["thresholds"][model_key]["alert"]
    if a <= 0:
        return 100.0
    return max(0.0, 100.0 * (1.0 - score / (2.0 * a)))


def _tier_from_score(score: float, model_key: str, temp_resid: float) -> str:
    """Gated tier: score >= threshold AND Temp_Resid_Rake >= gate_value."""
    w = _state["thresholds"][model_key]["watch"]
    a = _state["thresholds"][model_key]["alert"]
    gate = _state["gate_value"]
    if score > a and temp_resid >= gate:
        return "Alert"
    if score >= w and temp_resid >= gate:
        return "Watch"
    return "Normal"


def _static_rule_status(max_temp: float, rake_group: str) -> tuple[str, float]:
    thr = _state["static_map"].get(rake_group, 80.0)
    if max_temp > thr:
        return "EXCEEDED", thr
    return "OK", thr


def _combined_tier(if_tier: str, ae_tier: str) -> str:
    order = {"Normal": 0, "Watch": 1, "Alert": 2}
    return if_tier if order.get(if_tier, 0) >= order.get(ae_tier, 0) else ae_tier


def _raw_row_to_df(record: PassRecord) -> pd.DataFrame:
    """Convert a PassRecord to a single-row DataFrame."""
    return pd.DataFrame([{
        "DeviceID": record.DeviceID,
        "Time": pd.to_datetime(record.Time),
        "Train Dir": record.Train_Dir,
        "Rake Type": record.Rake_Type,
        "Coach Count": record.Coach_Count,
        "Axle Count": record.Axle_Count,
        "Max Right Temp": record.Max_Right_Temp,
        "Max Left Temp": record.Max_Left_Temp,
        "Max Diff Temp": record.Max_Diff_Temp,
        "Avg Speed": record.Avg_Speed,
    }])


def _apply_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning logic as preprocessing.py (single code path)."""
    # Rake grouping
    df["Rake_Group"] = df["Rake Type"].apply(_classify_rake)

    # Speed outlier imputation (>130 → Rake_Group median from history)
    outlier_mask = df["Avg Speed"] > 130
    if outlier_mask.any():
        dev = df["DeviceID"].iloc[0]
        hist = _state["device_history"].get(dev, pd.DataFrame())
        if len(hist) > 0 and "Avg Speed" in hist.columns and "Rake_Group" in hist.columns:
            non_outlier = hist[hist["Avg Speed"] <= 130]
            group_meds = non_outlier.groupby("Rake_Group")["Avg Speed"].median()
            df.loc[outlier_mask, "Avg Speed"] = df.loc[outlier_mask, "Rake_Group"].map(group_meds)
            still_na = df["Avg Speed"].isna()
            if still_na.any():
                global_med = non_outlier["Avg Speed"].median()
                df.loc[still_na, "Avg Speed"] = global_med if not pd.isna(global_med) else 30.0
        else:
            df.loc[outlier_mask, "Avg Speed"] = 30.0

    df["Speed_Imputed"] = outlier_mask.astype(int)

    # Floor speed
    df["Avg Speed"] = np.maximum(df["Avg Speed"], 0.5)

    # Suspect flat sensor
    left, right = df["Max Left Temp"], df["Max Right Temp"]
    suspect = (
        (np.abs(left - right) < 0.3) &
        left.between(34, 36) &
        right.between(34, 36)
    )
    df["Suspect_Flat_Sensor"] = suspect.astype(int)

    return df


def _score_row(device_series: pd.DataFrame) -> dict:
    """Score the LAST row of a device series, using full history for features."""
    if not _state["loaded"]:
        _load_models()

    medians = _state["medians"]
    feat_cols = _state["feat_cols"]
    scaler = _state["scaler"]
    if_model = _state["if_model"]
    ae_model = _state["ae_model"]

    # Filter to raw columns to avoid duplicated one-hot columns
    raw_cols = [
        "row_id", "DeviceID", "Time", "Train Dir", "Rake Type", "Rake_Group",
        "Coach Count", "Axle Count", "Max Right Temp", "Max Left Temp",
        "Max Diff Temp", "Avg Speed", "Speed_Imputed", "Suspect_Flat_Sensor"
    ]
    base_df = device_series[[c for c in raw_cols if c in device_series.columns]].copy()
    if "Rake_Group" not in base_df.columns:
        base_df["Rake_Group"] = base_df["Rake Type"].apply(_classify_rake)

    series_with_features = build_features(base_df, medians)

    # Get the unscaled Temp_Resid_Rake for the last row BEFORE scaling
    last_idx = series_with_features.index[-1]
    temp_resid_unscaled = float(series_with_features.loc[last_idx, "Temp_Resid_Rake"])

    # One-hot encode
    ohe_cols = ["Rake_Group", "Train Dir", "DeviceID"]
    series_encoded = pd.get_dummies(series_with_features, columns=ohe_cols, drop_first=False, dtype=int)

    # Ensure all feature columns exist
    for col in feat_cols:
        if col not in series_encoded.columns:
            series_encoded[col] = 0

    # Scale continuous columns
    series_scaled = scale(series_encoded, scaler)

    # Extract the last row's feature vector
    last_row = series_scaled.iloc[[-1]]
    X = last_row[feat_cols].values.astype(np.float32)

    # Score
    if_score = float(-if_model.score_samples(X)[0])
    recon = ae_model(X, training=False).numpy()
    ae_score = float(np.mean((X - recon) ** 2))

    return {
        "if_score": if_score,
        "ae_score": ae_score,
        "temp_resid_unscaled": temp_resid_unscaled,
    }


def _append_api_log(entry: dict) -> None:
    if os.environ.get("PYTEST_RUNNING") == "1" or os.environ.get("TESTING") == "1" or "pytest" in sys.modules:
        return
    _api_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(_api_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


# ── Startup / Lifespan ──────────────────────────────────────────────────────

def _load_models():
    """Load all models and seed device history. Called once at startup."""
    config_path = get_config_path()
    log.info("Loading models from %s", config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _state["config"] = config

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute() and p.exists():
            return p
        if (ROOT / p).exists():
            return ROOT / p
        if (config_path.parent / p).exists():
            return config_path.parent / p
        if (config_path.parent / p.name).exists():
            return config_path.parent / p.name
        return ROOT / p

    _state["feat_cols"] = json.loads(
        _resolve(config["feature_columns_path"]).read_text(encoding="utf-8")
    )
    _state["thresholds"] = config["thresholds"]
    _state["medians"] = json.loads(
        _resolve(config["primary_models"]["baseline_medians"]).read_text(encoding="utf-8")
    )
    _state["scaler"] = joblib.load(_resolve(config["primary_models"]["scaler"]))
    _state["if_model"] = joblib.load(_resolve(config["primary_models"]["isolation_forest"]))
    _state["ae_model"] = keras.models.load_model(
        _resolve(config["primary_models"]["autoencoder"]), compile=False
    )
    _state["gate_value"] = config["gating"]["gate_value_degC"]
    _state["static_map"] = config["static_baselines"]["rake_group_mapping"]

    # Seed per-device history from features_unscaled.csv
    fu_run_path = config_path.parent.parent / "features_unscaled.csv"
    fu_path = fu_run_path if fu_run_path.exists() else (ROOT / "data" / "processed" / "features_unscaled.csv")
    fu = pd.read_csv(fu_path)
    fu["Time"] = pd.to_datetime(fu["Time"])

    # Recover Train Dir from one-hot columns if needed
    if "Train Dir" not in fu.columns:
        if "Train Dir_UP" in fu.columns:
            fu["Train Dir"] = np.where(fu["Train Dir_UP"] == 1, "UP", "DOWN")
        else:
            fu["Train Dir"] = "UP"

    raw_cols = [
        "row_id", "DeviceID", "Time", "Train Dir", "Rake Type",
        "Coach Count", "Axle Count", "Max Right Temp", "Max Left Temp",
        "Max Diff Temp", "Avg Speed", "Speed_Imputed", "Suspect_Flat_Sensor", "split"
    ]
    fu_raw = fu[[c for c in raw_cols if c in fu.columns]].copy()
    if "Rake_Group" in fu.columns:
        fu_raw["Rake_Group"] = fu["Rake_Group"]
    else:
        fu_raw["Rake_Group"] = fu_raw["Rake Type"].apply(_classify_rake)

    seed_df = fu_raw[fu_raw["split"] == "train"] if "split" in fu_raw.columns else fu_raw
    test_df = fu_raw[fu_raw["split"] == "test"] if "split" in fu_raw.columns else fu_raw

    device_hist = defaultdict(pd.DataFrame)
    test_passes = defaultdict(pd.DataFrame)
    known = set()
    for dev in fu["DeviceID"].unique():
        dev_df = seed_df[seed_df["DeviceID"] == dev].sort_values("Time").reset_index(drop=True)
        device_hist[dev] = dev_df
        t_df = test_df[test_df["DeviceID"] == dev].sort_values("Time").reset_index(drop=True)
        test_passes[dev] = t_df
        known.add(dev)

    _state["device_history"] = device_hist
    _state["test_passes"] = test_passes
    _state["known_devices"] = known

    # Load clean train scores from scores.csv for ECDF health index calculation
    scores_run_path = config_path.parent.parent / "scores.csv"
    scores_path = scores_run_path if scores_run_path.exists() else (ROOT / "data" / "processed" / "scores.csv")
    if scores_path.exists():
        sc_df = pd.read_csv(scores_path)
        clean_mask = (fu_raw["split"] == "train") & (fu_raw["Suspect_Flat_Sensor"] == 0)
        clean_idx = fu_raw[clean_mask].index
        _state["clean_train_ae_scores"] = np.sort(sc_df.loc[clean_idx, "ae_score"].values.astype(float))
        _state["clean_train_if_scores"] = np.sort(sc_df.loc[clean_idx, "if_score"].values.astype(float))
    else:
        _state["clean_train_ae_scores"] = np.array([])
        _state["clean_train_if_scores"] = np.array([])

    _state["loaded"] = True

    # Initialize SQLite database
    try:
        init_db(config_version=config.get("version", "2.0.0"))
    except Exception as exc:
        log.warning("Database init failed: %s", exc)

    log.info("Loaded %d devices, %d total history rows",
             len(known), sum(len(v) for v in device_hist.values()))
    log.info("Primary models: IF=%s, AE=%s",
             config["primary_models"]["isolation_forest"],
             config["primary_models"]["autoencoder"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not _state["loaded"]:
        _load_models()
    yield


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PredictiveOps Scoring API",
    description="Hot bearing detection anomaly scoring for railway axle monitoring.",
    version="2.0.0",
    lifespan=lifespan,
)

# Eagerly load on import so models are always available immediately
_load_models()


# ── Static files ─────────────────────────────────────────────────────────────

STATIC_DIR = ROOT / "static"
STATIC_DIR.mkdir(exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>PredictiveOps API</h1><p>Dashboard not yet built.</p>")


# ── POST /score ──────────────────────────────────────────────────────────────

@app.post("/score", response_model=ScoreResponse)
def score_pass(record: PassRecord):
    dev = record.DeviceID
    raw_df = _raw_row_to_df(record)
    raw_df = _apply_cleaning(raw_df)

    # Assign row_id
    hist = _state["device_history"].get(dev, pd.DataFrame())
    if len(hist) > 0 and "row_id" in hist.columns:
        new_row_id = int(hist["row_id"].max()) + 1
    else:
        new_row_id = 0

    raw_df["row_id"] = new_row_id

    # Append to history
    combined = pd.concat([hist, raw_df], ignore_index=True)
    combined["Time"] = pd.to_datetime(combined["Time"])
    combined.sort_values("Time", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    _state["device_history"][dev] = combined

    # Score using full device series
    result = _score_row(combined)
    if_score = result["if_score"]
    ae_score = result["ae_score"]
    temp_resid = result["temp_resid_unscaled"]

    # Health index
    if_health = _compute_health_index(if_score, "isolation_forest")
    ae_health = _compute_health_index(ae_score, "autoencoder")

    # Tiers
    if_tier = _tier_from_score(if_score, "isolation_forest", temp_resid)
    ae_tier = _tier_from_score(ae_score, "autoencoder", temp_resid)
    combined_t = _combined_tier(if_tier, ae_tier)

    # Static rule
    rake_group = raw_df["Rake_Group"].iloc[0]
    max_temp = float(raw_df[["Max Left Temp", "Max Right Temp"]].max(axis=1).iloc[0])
    static_status, static_thr = _static_rule_status(max_temp, rake_group)

    speed_imputed = int(raw_df["Speed_Imputed"].iloc[0])
    suspect_flat = int(raw_df["Suspect_Flat_Sensor"].iloc[0])

    # Pattern anomaly: model flagged (un-gated watch or alert) but gated blocked by temp_resid < gate
    w_if = _state["thresholds"]["isolation_forest"]["watch"]
    a_if = _state["thresholds"]["isolation_forest"]["alert"]
    w_ae = _state["thresholds"]["autoencoder"]["watch"]
    a_ae = _state["thresholds"]["autoencoder"]["alert"]
    gate = _state["gate_value"]

    model_flagged = bool(if_score >= w_if or ae_score >= w_ae)
    gate_blocked = bool(temp_resid < gate)
    pattern_anomaly = bool(model_flagged and gate_blocked)

    recommendation = get_recommendation(combined_t, pattern_anomaly)

    # Save to SQLite storage
    now_iso = datetime.now(timezone.utc).isoformat()
    pass_dict = {
        "device": dev,
        "time": record.Time,
        "rake_type": record.Rake_Type,
        "rake_group": rake_group,
        "max_right_temp": record.Max_Right_Temp,
        "max_left_temp": record.Max_Left_Temp,
        "max_diff_temp": record.Max_Diff_Temp,
        "speed": record.Avg_Speed,
        "features_used": json.dumps({
            "Temp_Resid_Rake": temp_resid,
            "Avg Speed": record.Avg_Speed,
            "Speed_Imputed": speed_imputed,
            "Suspect_Flat_Sensor": suspect_flat,
        }),
        "if_score": if_score,
        "ae_score": ae_score,
        "if_health": if_health,
        "ae_health": ae_health,
        "if_tier": if_tier,
        "ae_tier": ae_tier,
        "combined_tier": combined_t,
        "static_rule_status": static_status,
        "static_threshold_degC": static_thr,
        "temp_resid_rake": temp_resid,
        "speed_imputed": speed_imputed,
        "suspect_flat_sensor": suspect_flat,
        "pattern_anomaly": int(pattern_anomaly),
        "flags": json.dumps({
            "speed_imputed": speed_imputed,
            "suspect_flat_sensor": suspect_flat,
            "pattern_anomaly": int(pattern_anomaly),
        }),
        "recommendation": recommendation,
        "created_at": now_iso,
    }

    try:
        pass_id = save_pass(pass_dict)

        if combined_t in ("Watch", "Alert") or pattern_anomaly:
            event_type = "pattern-anomaly" if pattern_anomaly else combined_t
            if combined_t == "Alert":
                reason = f"Combined tier Alert: Model anomaly score in alert range with thermal rise {temp_resid:.2f}°C >= 5.0°C gate."
            elif combined_t == "Watch":
                reason = f"Combined tier Watch: Model anomaly score elevated with thermal rise {temp_resid:.2f}°C >= 5.0°C gate."
            else:
                reason = f"Pattern anomaly: Model flagged anomaly (IF={if_score:.4f}, AE={ae_score:.4f}), but thermal rise {temp_resid:.2f}°C < 5.0°C gate."

            alert_dict = {
                "pass_id": pass_id,
                "device": dev,
                "time": record.Time,
                "event_type": event_type,
                "tier": combined_t,
                "reason": reason,
                "recommendation": recommendation,
                "temp_resid": temp_resid,
                "max_temp": max_temp,
                "created_at": now_iso,
            }
            save_alert(alert_dict)
    except Exception as exc:
        log.warning("Failed saving pass/alert to storage: %s", exc)

    response = ScoreResponse(
        row_id=new_row_id,
        DeviceID=dev,
        Time=record.Time,
        if_score=if_score,
        ae_score=ae_score,
        if_health=if_health,
        ae_health=ae_health,
        if_gated_tier=if_tier,
        ae_gated_tier=ae_tier,
        combined_tier=combined_t,
        static_rule_status=static_status,
        static_threshold_degC=static_thr,
        Temp_Resid_Rake=temp_resid,
        Speed_Imputed=speed_imputed,
        Suspect_Flat_Sensor=suspect_flat,
        pattern_anomaly=pattern_anomaly,
        recommendation=recommendation,
    )

    _append_api_log(response.model_dump())
    return response


# ── GET /devices ─────────────────────────────────────────────────────────────

@app.get("/devices")
def list_devices():
    return {"devices": sorted(_state["known_devices"])}


# ── GET /devices/{id}/recent ─────────────────────────────────────────────────

@app.get("/devices/{device_id}/recent")
def device_recent(device_id: str, n: int = Query(default=50, ge=1, le=500)):
    if device_id not in _state["known_devices"]:
        raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")
    hist = _state["device_history"].get(device_id, pd.DataFrame())
    if len(hist) == 0:
        return {"device_id": device_id, "passes": []}

    recent = hist.tail(n).copy()
    cols = [c for c in [
        "row_id", "Time", "Rake Type", "Rake_Group",
        "Max Right Temp", "Max Left Temp", "Max Diff Temp",
        "Avg Speed", "Speed_Imputed", "Suspect_Flat_Sensor",
    ] if c in recent.columns]
    result = recent[cols].copy()
    result["Time"] = result["Time"].astype(str)
    return {"device_id": device_id, "passes": result.to_dict(orient="records")}


# ── GET /summary ─────────────────────────────────────────────────────────────

@app.get("/summary")
def summary():
    result = {}
    for dev in sorted(_state["known_devices"]):
        result[dev] = {"total_passes": 0, "Normal": 0, "Watch": 0, "Alert": 0}
        hist = _state["device_history"].get(dev, pd.DataFrame())
        if len(hist) > 0:
            result[dev]["total_passes"] = len(hist)

    if _api_log_path.exists():
        try:
            with open(_api_log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        e = json.loads(line)
                        dev = e.get("DeviceID", "")
                        tier = e.get("combined_tier", "Normal")
                        if dev in result:
                            result[dev][tier] = result[dev].get(tier, 0) + 1
        except Exception:
            pass

    return {"summary": result}


# ── GET /health ──────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": _state["loaded"],
        "devices": len(_state["known_devices"]),
        "config_version": _state["config"].get("version", "unknown"),
    }


# ── GET /alerts ──────────────────────────────────────────────────────────────

@app.get("/alerts")
def list_alerts(limit: int = Query(default=50, ge=1, le=500)):
    alerts_list = get_alerts(limit=limit)
    return {"alerts": alerts_list, "count": len(alerts_list)}


# ── GET /history/{device_id} ─────────────────────────────────────────────────

@app.get("/history/{device_id}")
def device_history_endpoint(device_id: str, n: int = Query(default=100, ge=1, le=500)):
    if device_id not in _state["known_devices"]:
        raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")
    passes_list = get_history(device_id=device_id, n=n)
    return {"device_id": device_id, "passes": passes_list, "count": len(passes_list)}


# ── GET /replay/{device_id} ─────────────────────────────────────────────────

@app.get("/replay/{device_id}")
def replay_device(device_id: str, n: int = Query(default=50, ge=1, le=500)):
    if device_id not in _state["known_devices"]:
        raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")
    
    # Always work on a pure deep copy of the test passes, never touching live device_history
    t_passes = _state.get("test_passes", {}).get(device_id, pd.DataFrame()).copy(deep=True)
    if len(t_passes) == 0:
        hist = _state["device_history"].get(device_id, pd.DataFrame()).copy(deep=True)
        t_passes = hist.tail(n).copy(deep=True)
    else:
        t_passes = t_passes.tail(n).copy(deep=True)

    cols = [c for c in [
        "row_id", "Time", "DeviceID", "Train Dir", "Rake Type",
        "Coach Count", "Axle Count",
        "Max Right Temp", "Max Left Temp", "Max Diff Temp",
        "Avg Speed",
    ] if c in t_passes.columns]
    result = t_passes[cols].copy(deep=True)
    result["Time"] = result["Time"].astype(str)
    return {"device_id": device_id, "passes": result.to_dict(orient="records")}


# ── POST /simulate_fault ────────────────────────────────────────────────────

class SimulateFaultRequest(BaseModel):
    device_id: Optional[str] = None
    side: Optional[str] = "left"
    ramp_magnitude: Optional[float] = 20.0
    ramp_length: Optional[int] = 20
    start_index: Optional[int] = None


@app.post("/simulate_fault")
def simulate_fault(
    req: Optional[SimulateFaultRequest] = None,
    device_id: Optional[str] = Query(default=None),
    side: Optional[str] = Query(default=None),
    ramp_magnitude: Optional[float] = Query(default=None),
    ramp_length: Optional[int] = Query(default=None),
    start_index: Optional[int] = Query(default=None),
):
    dev = (req.device_id if req and req.device_id else None) or device_id
    if not dev or dev not in _state["known_devices"]:
        raise HTTPException(status_code=404 if dev else 400, detail=f"Unknown or missing device: {dev}")

    s = (req.side if req and req.side else None) or side or "left"
    if s not in ("left", "right"):
        raise HTTPException(status_code=400, detail="side must be 'left' or 'right'")

    mag = (req.ramp_magnitude if req and req.ramp_magnitude is not None else None) or ramp_magnitude or 20.0
    if mag < 1 or mag > 100:
        raise HTTPException(status_code=400, detail="ramp_magnitude must be 1..100")

    length = (req.ramp_length if req and req.ramp_length is not None else None) or ramp_length or 20
    if length < 2 or length > 50:
        raise HTTPException(status_code=400, detail="ramp_length must be 2..50")

    # Strictly operate on deep copies to guarantee live device_history is never mutated
    hist_copy = _state["device_history"].get(dev, pd.DataFrame()).copy(deep=True)
    if len(hist_copy) == 0:
        raise HTTPException(status_code=400, detail="No history for device")

    test_source = _state.get("test_passes", {}).get(dev, pd.DataFrame())
    if len(test_source) < length:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough test rows ({len(test_source)}) for ramp length {length} in test split",
        )

    # Restrict window strictly to test split; deterministic seed 42 as in evaluate_phase3e.py
    max_start = len(test_source) - length
    st_idx = (req.start_index if req and req.start_index is not None else None) or start_index
    if st_idx is not None:
        rel_start = max(0, min(int(st_idx), max_start))
    else:
        rng = np.random.default_rng(42)
        rel_start = int(rng.integers(0, max_start + 1))

    sim_rows = test_source.iloc[rel_start : rel_start + length].copy(deep=True)
    ramp = np.linspace(0.0, mag, length)
    temp_col = "Max Left Temp" if s == "left" else "Max Right Temp"

    original_temps = sim_rows[temp_col].values.copy()
    sim_rows[temp_col] = original_temps + ramp
    sim_rows["Max Diff Temp"] = sim_rows["Max Diff Temp"].values + ramp

    # Read-only copy of baseline history
    pre_test = hist_copy.copy(deep=True)

    results = []
    for i in range(length):
        row = sim_rows.iloc[i]
        max_temp = max(float(row["Max Left Temp"]), float(row["Max Right Temp"]))
        rake_group = _classify_rake(str(row["Rake Type"]))
        static_thr = _state["static_map"].get(rake_group, 80.0)

        r = {
            "pass_index": i,
            "injected_temp_rise_degC": float(ramp[i]),
            "max_temp_degC": float(max_temp),
            "original_max_temp_degC": float(max(
                original_temps[i],
                row["Max Right Temp"] if s == "left" else row["Max Left Temp"]
            )),
            "injected_side_original_temp": float(original_temps[i]),
            "injected_side_simulated_temp": float(original_temps[i] + ramp[i]),
            "static_threshold_degC": float(static_thr),
            "static_exceeded": bool(max_temp > static_thr),
            "time": str(row["Time"]),
            "rake_type": str(row.get("Rake Type", "")),
        }

        partial = pd.concat([pre_test, sim_rows.head(i + 1)], ignore_index=True)
        partial["Time"] = pd.to_datetime(partial["Time"])
        partial.sort_values("Time", inplace=True)

        if "Rake_Group" not in partial.columns:
            partial["Rake_Group"] = partial["Rake Type"].apply(_classify_rake)
        if "Speed_Imputed" not in partial.columns:
            partial["Speed_Imputed"] = 0
        if "Suspect_Flat_Sensor" not in partial.columns:
            lt, rt = partial["Max Left Temp"], partial["Max Right Temp"]
            suspect = (np.abs(lt - rt) < 0.3) & lt.between(34, 36) & rt.between(34, 36)
            partial["Suspect_Flat_Sensor"] = suspect.astype(int)

        try:
            score_result = _score_row(partial)
            temp_resid = score_result["temp_resid_unscaled"]
            if_tier = _tier_from_score(score_result["if_score"], "isolation_forest", temp_resid)
            ae_tier = _tier_from_score(score_result["ae_score"], "autoencoder", temp_resid)
            if_health = _compute_health_index(score_result["if_score"], "isolation_forest")
            ae_health = _compute_health_index(score_result["ae_score"], "autoencoder")
            r["if_score"] = score_result["if_score"]
            r["ae_score"] = score_result["ae_score"]
            r["if_health"] = if_health
            r["ae_health"] = ae_health
            r["if_tier"] = if_tier
            r["ae_tier"] = ae_tier
            r["combined_tier"] = _combined_tier(if_tier, ae_tier)
            r["Temp_Resid_Rake"] = temp_resid
        except Exception as e:
            r["if_score"] = None
            r["ae_score"] = None
            r["if_health"] = None
            r["ae_health"] = None
            r["if_tier"] = "Error"
            r["ae_tier"] = "Error"
            r["combined_tier"] = "Error"
            r["Temp_Resid_Rake"] = None
            log.warning("Simulation scoring error at pass %d: %s", i, e)

        results.append(r)

    model_alert_pass = None
    ae_alert_pass = None
    static_alert_pass = None
    for r in results:
        if static_alert_pass is None and r["static_exceeded"]:
            static_alert_pass = r["pass_index"]
        if model_alert_pass is None and r.get("combined_tier") == "Alert":
            model_alert_pass = r["pass_index"]
        if ae_alert_pass is None and r.get("ae_tier") == "Alert":
            ae_alert_pass = r["pass_index"]

    valid_ae_health = [r["ae_health"] for r in results if r.get("ae_health") is not None]
    valid_if_health = [r["if_health"] for r in results if r.get("if_health") is not None]
    min_ae_health = min(valid_ae_health) if valid_ae_health else None
    min_if_health = min(valid_if_health) if valid_if_health else None
    min_health_index = min(min_ae_health, min_if_health) if (min_ae_health is not None and min_if_health is not None) else None

    return {
        "device_id": dev,
        "side": s,
        "ramp_magnitude_degC": mag,
        "ramp_length_passes": length,
        "start_index": rel_start,
        "start_time": str(sim_rows.iloc[0]["Time"]),
        "passes": results,
        "model_first_alert_pass": model_alert_pass,
        "ae_first_alert_pass": ae_alert_pass,
        "static_first_alert_pass": static_alert_pass,
        "min_ae_health": min_ae_health,
        "min_if_health": min_if_health,
        "min_health_index": min_health_index,
        "label": "SIMULATION – not a real observation",
    }
