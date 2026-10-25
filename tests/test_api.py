#!/usr/bin/env python3
"""
test_api.py – PredictiveOps Phase 4A: Training-Serving Consistency Tests.

Tests:
  1. Replay all 120 test-split rows through POST /score and assert scores match
     data/processed/scores.csv within 1e-5.
  2. Invalid input returns HTTP 422.
  3. Unknown DeviceID is rejected.
  4. Row with Avg Speed 2400 is scored with Speed_Imputed = 1.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Ensure project root is on the path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ["PYTEST_RUNNING"] = "1"

# Clear any leftover api_log so tests are clean
api_log = ROOT / "data" / "processed" / "api_log.jsonl"
if api_log.exists():
    api_log.unlink()

from src.api import app, _state  # noqa: E402

client = TestClient(app)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def test_data():
    """Load the test-split rows from features_unscaled.csv and reference scores."""
    fu = pd.read_csv(ROOT / "data" / "processed" / "features_unscaled.csv")
    fu["Time"] = pd.to_datetime(fu["Time"])

    scores = pd.read_csv(ROOT / "data" / "processed" / "scores.csv")

    # Get test-split rows
    test_fu = fu[fu["split"] == "test"].sort_values("Time").reset_index(drop=True)
    test_scores = scores[scores["split"] == "test"].sort_values("Time").reset_index(drop=True)

    # Recover Train Dir from one-hot columns
    if "Train Dir" not in test_fu.columns:
        if "Train Dir_UP" in test_fu.columns:
            test_fu["Train Dir"] = np.where(test_fu["Train Dir_UP"] == 1, "UP", "DOWN")
        else:
            test_fu["Train Dir"] = "UP"

    return test_fu, test_scores


# ── Test 1: Score consistency ────────────────────────────────────────────────

def test_replay_test_split_scores(test_data):
    """Replay all 120 test-split rows and verify scores match reference within 1e-5."""
    test_fu, test_scores = test_data

    from src.api import get_config_path
    cfg_p = get_config_path()
    cfg_data = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
    expected_test_rows = cfg_data.get("train_test_split", {}).get("test_rows", len(test_fu))

    assert len(test_fu) == expected_test_rows, f"Expected {expected_test_rows} test rows, got {len(test_fu)}"
    assert len(test_scores) == expected_test_rows

    mismatches = []
    for idx in range(len(test_fu)):
        row = test_fu.iloc[idx]
        ref = test_scores.iloc[idx]

        payload = {
            "DeviceID": str(row["DeviceID"]),
            "Time": str(row["Time"]),
            "Train Dir": str(row["Train Dir"]),
            "Rake Type": str(row["Rake Type"]),
            "Coach Count": int(row["Coach Count"]),
            "Axle Count": int(row["Axle Count"]),
            "Max Right Temp": float(row["Max Right Temp"]),
            "Max Left Temp": float(row["Max Left Temp"]),
            "Max Diff Temp": float(row["Max Diff Temp"]),
            "Avg Speed": float(row["Avg Speed"]),
        }

        resp = client.post("/score", json=payload)
        assert resp.status_code == 200, f"Row {idx}: HTTP {resp.status_code}, {resp.text}"
        data = resp.json()

        ref_if = float(ref["if_score"])
        ref_ae = float(ref["ae_score"])
        got_if = float(data["if_score"])
        got_ae = float(data["ae_score"])

        if abs(got_if - ref_if) > 1e-5:
            mismatches.append(f"Row {idx} (row_id={int(row['row_id'])}): if_score mismatch: {got_if} vs {ref_if}")
        if abs(got_ae - ref_ae) > 1e-5:
            mismatches.append(f"Row {idx} (row_id={int(row['row_id'])}): ae_score mismatch: {got_ae} vs {ref_ae}")

    if mismatches:
        # Print first 10 mismatches for debugging
        msg = f"{len(mismatches)} score mismatches:\n" + "\n".join(mismatches[:10])
        pytest.fail(msg)


# ── Test 2: Invalid input returns 422 ────────────────────────────────────────

def test_invalid_input_422():
    """Invalid body should return HTTP 422."""
    # Missing required fields
    resp = client.post("/score", json={"DeviceID": "HABD-BGP-1"})
    assert resp.status_code == 422

    # Temperature out of range
    resp = client.post("/score", json={
        "DeviceID": "HABD-BGP-1",
        "Time": "2026-06-05 12:00:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 10,
        "Axle Count": 40,
        "Max Right Temp": 200.0,  # exceeds 150
        "Max Left Temp": 40.0,
        "Max Diff Temp": 5.0,
        "Avg Speed": 50.0,
    })
    assert resp.status_code == 422


# ── Test 3: Unknown DeviceID is rejected ─────────────────────────────────────

def test_unknown_device_rejected():
    """Unknown DeviceID should return HTTP 422."""
    resp = client.post("/score", json={
        "DeviceID": "HABD-FAKE-999",
        "Time": "2026-06-05 12:00:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 10,
        "Axle Count": 40,
        "Max Right Temp": 45.0,
        "Max Left Temp": 40.0,
        "Max Diff Temp": 5.0,
        "Avg Speed": 50.0,
    })
    assert resp.status_code == 422


# ── Test 4: Speed imputation ────────────────────────────────────────────────

def test_speed_imputed_flag():
    """A row with Avg Speed 2400 should be scored with Speed_Imputed = 1."""
    resp = client.post("/score", json={
        "DeviceID": "HABD-BGP-1",
        "Time": "2026-06-05 18:00:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 10,
        "Axle Count": 40,
        "Max Right Temp": 45.0,
        "Max Left Temp": 42.0,
        "Max Diff Temp": 5.0,
        "Avg Speed": 2400.0,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["Speed_Imputed"] == 1, f"Expected Speed_Imputed=1, got {data['Speed_Imputed']}"


# ── Test 5: Health endpoint ──────────────────────────────────────────────────

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True


# ── Test 6: Devices endpoint ────────────────────────────────────────────────

def test_devices_endpoint():
    resp = client.get("/devices")
    assert resp.status_code == 200
    data = resp.json()
    assert "HABD-BGP-1" in data["devices"]
    assert len(data["devices"]) == 3


# ── Test 7: Replay/State safety ──────────────────────────────────────────────

def test_replay_state_safety():
    """Calling /replay twice returns identical responses, and /score output for a fixed row is unchanged."""
    dev = "HABD-BGP-1"
    fixed_row = {
        "DeviceID": dev,
        "Time": "2026-06-05 21:00:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 12,
        "Axle Count": 48,
        "Max Right Temp": 48.0,
        "Max Left Temp": 46.0,
        "Max Diff Temp": 2.0,
        "Avg Speed": 55.0,
    }

    # Backup the device history before replay
    hist_backup = _state["device_history"][dev].copy(deep=True)

    # 1. First call to /replay
    r1 = client.get(f"/replay/{dev}?n=20")
    assert r1.status_code == 200
    data1 = r1.json()

    # 2. Second call to /replay
    r2 = client.get(f"/replay/{dev}?n=20")
    assert r2.status_code == 200
    data2 = r2.json()

    # Assert both /replay responses are identical
    assert data1 == data2
    assert len(data1["passes"]) == 20

    # Also test simulate_fault does not mutate state
    s1 = client.post(f"/simulate_fault?device_id={dev}&side=left&ramp_magnitude=30&ramp_length=20")
    s2 = client.post(f"/simulate_fault?device_id={dev}&side=left&ramp_magnitude=30&ramp_length=20")
    assert s1.status_code == 200
    assert s2.status_code == 200
    assert s1.json() == s2.json()

    # Assert device history length and content are completely unchanged by replay and simulation
    assert len(_state["device_history"][dev]) == len(hist_backup)
    pd.testing.assert_frame_equal(_state["device_history"][dev], hist_backup)

    # 3. Call /score with the fixed row after replay & simulation
    resp_after = client.post("/score", json=fixed_row)
    assert resp_after.status_code == 200
    score_after = resp_after.json()

    # Verify that if we score on clean backup history without replay/simulation, it's identical
    _state["device_history"][dev] = hist_backup.copy(deep=True)
    resp_clean = client.post("/score", json=fixed_row)
    assert resp_clean.status_code == 200
    score_clean = resp_clean.json()

    assert abs(score_after["if_score"] - score_clean["if_score"]) < 1e-9
    assert abs(score_after["ae_score"] - score_clean["ae_score"]) < 1e-9
    assert score_after["combined_tier"] == score_clean["combined_tier"]


# ── Test 8: api_log.jsonl skipped under tests ────────────────────────────────

def test_api_log_not_polluted_by_tests():
    """Verify that api_log.jsonl is not written or polluted during test execution."""
    assert not api_log.exists() or api_log.stat().st_size == 0


# ── Test 9: Alerts endpoint ─────────────────────────────────────────────────

def test_alerts_endpoint():
    """GET /alerts returns 200 and a list of alerts from the database."""
    resp = client.get("/alerts?limit=50")
    assert resp.status_code == 200
    data = resp.json()
    assert "alerts" in data
    assert "count" in data
    assert isinstance(data["alerts"], list)
    if data["count"] > 0:
        a = data["alerts"][0]
        assert "device" in a
        assert "time" in a
        assert "event_type" in a
        assert "reason" in a
        assert "recommendation" in a


# ── Test 10: History endpoint ────────────────────────────────────────────────

def test_history_endpoint():
    """GET /history/{device_id} returns 200 and passes; unknown device returns 404."""
    resp = client.get("/history/HABD-BGP-1?n=20")
    assert resp.status_code == 200
    data = resp.json()
    assert data["device_id"] == "HABD-BGP-1"
    assert "passes" in data
    assert isinstance(data["passes"], list)

    # Unknown device
    bad = client.get("/history/HABD-UNKNOWN-999")
    assert bad.status_code == 404


# ── Test 11: Recommendation text and pattern anomaly flag ───────────────────

def test_recommendation_and_pattern_anomaly():
    """Verify recommendation texts and pattern_anomaly behavior in /score."""
    normal_payload = {
        "DeviceID": "HABD-BGP-1",
        "Time": "2026-06-05 22:00:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 12,
        "Axle Count": 48,
        "Max Right Temp": 35.0,
        "Max Left Temp": 35.0,
        "Max Diff Temp": 0.0,
        "Avg Speed": 50.0,
    }
    resp = client.post("/score", json=normal_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "recommendation" in data
    assert data["combined_tier"] == "Normal"
    if not data["pattern_anomaly"]:
        assert data["recommendation"] == "No action. Continue routine monitoring."
    else:
        assert data["recommendation"] == (
            "Unusual pattern without a temperature rise of 5 degC or more over baseline. "
            "Check data quality (sensor or speed reading)."
        )

    # Test Alert recommendation text
    alert_payload = {
        "DeviceID": "HABD-BGP-1",
        "Time": "2026-06-05 22:30:00",
        "Train Dir": "UP",
        "Rake Type": "ICF",
        "Coach Count": 12,
        "Axle Count": 48,
        "Max Right Temp": 78.0,
        "Max Left Temp": 40.0,
        "Max Diff Temp": 38.0,
        "Avg Speed": 50.0,
    }
    resp_alert = client.post("/score", json=alert_payload)
    assert resp_alert.status_code == 200
    data_alert = resp_alert.json()
    assert data_alert["combined_tier"] == "Alert"
    assert data_alert["recommendation"] == (
        "Recommend TxR inspection of this train's axle boxes at the next opportunity "
        "(check the hotter side first). This prototype supports, and does not replace, "
        "the static HABD alarm rules."
    )


# ── Test 12: Real SQLite database is never touched under pytest ─────────────

def test_real_db_not_touched_by_tests():
    """Verify data/processed/predictiveops.db is never used as active DB during pytest."""
    from src.storage import get_db_path, REAL_DB_PATH
    active_path = get_db_path()
    assert active_path != REAL_DB_PATH, f"Active DB path {active_path} should not be real DB path under pytest!"
    assert "test" in str(active_path).lower()

