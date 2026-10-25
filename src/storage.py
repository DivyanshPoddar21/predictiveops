#!/usr/bin/env python3
"""
storage.py – SQLite storage for PredictiveOps.

Manages data/processed/predictiveops.db with tables:
  - passes: every scored pass with device, time, rake type, raw temps, speed,
            features used, scores, health indices, tiers, static-rule status,
            flags, and recommendation.
  - alerts: one row for every Watch/Alert/pattern-anomaly event with reason text.
  - runs: model config version, timestamps, and metadata.

Under pytest, automatically uses a temporary database so the real file is never touched.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
REAL_DB_PATH = ROOT / "data" / "processed" / "predictiveops.db"

log = logging.getLogger("storage")

# ── Recommendations ──────────────────────────────────────────────────────────
REC_NORMAL = "No action. Continue routine monitoring."
REC_WATCH = "Flag for attention. Compare with this device's previous passes and re-check on the next pass."
REC_ALERT = (
    "Recommend TxR inspection of this train's axle boxes at the next opportunity "
    "(check the hotter side first). This prototype supports, and does not replace, "
    "the static HABD alarm rules."
)
REC_PATTERN_ANOMALY = (
    "Unusual pattern without a temperature rise of 5 degC or more over baseline. "
    "Check data quality (sensor or speed reading)."
)


def get_recommendation(combined_tier: str, pattern_anomaly: bool) -> str:
    """Return decision-support recommendation text."""
    if combined_tier == "Alert":
        return REC_ALERT
    elif combined_tier == "Watch":
        return REC_WATCH
    elif pattern_anomaly:
        return REC_PATTERN_ANOMALY
    else:
        return REC_NORMAL


def is_testing() -> bool:
    """Return True if running under pytest or test environment."""
    return bool(
        os.environ.get("PYTEST_RUNNING") == "1"
        or os.environ.get("TESTING") == "1"
        or "pytest" in sys.modules
    )


def get_db_path(custom_path: Optional[str | Path] = None) -> Path:
    """Resolve database path. Uses a temporary database when under test."""
    if custom_path:
        return Path(custom_path)
    if "PREDICTIVEOPS_DB_PATH" in os.environ:
        return Path(os.environ["PREDICTIVEOPS_DB_PATH"])
    if is_testing():
        temp_dir = Path(tempfile.gettempdir())
        return temp_dir / "predictiveops_test.db"
    return REAL_DB_PATH


def get_connection(db_path: Optional[str | Path] = None) -> sqlite3.Connection:
    """Open SQLite connection with row factory and foreign keys enabled."""
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(
    db_path: Optional[str | Path] = None,
    config_version: str = "2.0.0",
    seed_if_empty: bool = True,
) -> Path:
    """
    Initialize SQLite schema for PredictiveOps.
    Creates tables passes, alerts, and runs if missing.
    If the database is newly created (or passes table is empty) and seed_if_empty is True,
    populates passes with the stored test-split passes so history is immediately available.
    """
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(path) as conn:
        cursor = conn.cursor()

        # Runs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_version TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                details TEXT
            )
        """)

        # Passes table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS passes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device TEXT NOT NULL,
                time TEXT NOT NULL,
                rake_type TEXT,
                rake_group TEXT,
                max_right_temp REAL,
                max_left_temp REAL,
                max_diff_temp REAL,
                speed REAL,
                features_used TEXT,
                if_score REAL,
                ae_score REAL,
                if_health REAL,
                ae_health REAL,
                if_tier TEXT,
                ae_tier TEXT,
                combined_tier TEXT,
                static_rule_status TEXT,
                static_threshold_degC REAL,
                temp_resid_rake REAL,
                speed_imputed INTEGER DEFAULT 0,
                suspect_flat_sensor INTEGER DEFAULT 0,
                pattern_anomaly INTEGER DEFAULT 0,
                flags TEXT,
                recommendation TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Alerts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pass_id INTEGER,
                device TEXT NOT NULL,
                time TEXT NOT NULL,
                event_type TEXT NOT NULL,
                tier TEXT,
                reason TEXT NOT NULL,
                recommendation TEXT,
                temp_resid REAL,
                max_temp REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (pass_id) REFERENCES passes(id)
            )
        """)

        # Indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_passes_dev_time ON passes(device, time)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_dev_time ON alerts(device, time)")

        # Record run
        cursor.execute(
            "INSERT INTO runs (config_version, timestamp, details) VALUES (?, ?, ?)",
            (config_version, datetime.now(timezone.utc).isoformat(), "API initialization"),
        )

        # Check if passes table is empty
        cursor.execute("SELECT COUNT(*) AS cnt FROM passes")
        count = cursor.fetchone()["cnt"]

        # Only seed real DB or non-empty test request if seed_if_empty is True and table is empty
        if count == 0 and seed_if_empty and not is_testing():
            _seed_stored_test_passes(conn)

        conn.commit()

    return path


def _seed_stored_test_passes(conn: sqlite3.Connection) -> None:
    """Pre-seed stored test-split passes from features_unscaled.csv and scores.csv."""
    fu_path = ROOT / "data" / "processed" / "features_unscaled.csv"
    sc_path = ROOT / "data" / "processed" / "scores.csv"

    if not fu_path.exists() or not sc_path.exists():
        return

    try:
        import pandas as pd

        fu = pd.read_csv(fu_path)
        sc = pd.read_csv(sc_path)

        test_fu = fu[fu["split"] == "test"].copy()
        test_sc = sc[sc["split"] == "test"].copy()

        if len(test_fu) == 0 or len(test_sc) == 0:
            return

        merged = pd.merge(
            test_fu,
            test_sc[["row_id", "if_score", "if_health", "if_tier", "ae_score", "ae_health", "ae_tier"]],
            on="row_id",
            how="inner",
        ).sort_values("Time")

        # Static mapping
        static_map = {
            "ICF": 80.0, "LHB": 80.0, "VANDEBHARAT": 80.0,
            "ENGINE": 80.0, "UNKNOWN": 80.0,
            "BCN_FAMILY": 90.0, "FREIGHT_OTHER": 90.0,
        }

        # Thresholds for noflat (primary)
        w_if, a_if = 0.5423476679092013, 0.6054409210213966
        w_ae, a_ae = 0.06486852094531058, 0.08713332623243339

        order = {"Normal": 0, "Watch": 1, "Alert": 2}

        cursor = conn.cursor()
        for _, row in merged.iterrows():
            dev = str(row["DeviceID"])
            time_str = str(row["Time"])
            rake_type = str(row.get("Rake Type", ""))
            rake_group = str(row.get("Rake_Group", "UNKNOWN"))
            mr = float(row["Max Right Temp"])
            ml = float(row["Max Left Temp"])
            md = float(row["Max Diff Temp"])
            max_t = max(mr, ml)
            spd = float(row["Avg Speed"])
            temp_resid = float(row.get("Temp_Resid_Rake", 0.0))
            if_sc = float(row["if_score"])
            ae_sc = float(row["ae_score"])
            if_h = float(row["if_health"])
            ae_h = float(row["ae_health"])

            # Gated tiers
            if_tier = "Alert" if (if_sc > a_if and temp_resid >= 5.0) else ("Watch" if (if_sc >= w_if and temp_resid >= 5.0) else "Normal")
            ae_tier = "Alert" if (ae_sc > a_ae and temp_resid >= 5.0) else ("Watch" if (ae_sc >= w_ae and temp_resid >= 5.0) else "Normal")
            comb_tier = if_tier if order.get(if_tier, 0) >= order.get(ae_tier, 0) else ae_tier

            # Static rule
            stat_thr = static_map.get(rake_group, 80.0)
            stat_status = "EXCEEDED" if max_t > stat_thr else "OK"

            # Flags
            spd_imp = int(row.get("Speed_Imputed", 0))
            susp_flat = int(row.get("Suspect_Flat_Sensor", 0))
            model_flagged = bool(if_sc >= w_if or ae_sc >= w_ae)
            gate_blocked = bool(temp_resid < 5.0)
            pat_anom = int(model_flagged and gate_blocked)

            flags_json = json.dumps({
                "speed_imputed": spd_imp,
                "suspect_flat_sensor": susp_flat,
                "pattern_anomaly": pat_anom,
            })

            features_json = json.dumps({
                "Temp_Resid_Rake": temp_resid,
                "Avg Speed": spd,
                "Speed_Imputed": spd_imp,
                "Suspect_Flat_Sensor": susp_flat,
            })

            rec = get_recommendation(comb_tier, bool(pat_anom))
            now_iso = datetime.now(timezone.utc).isoformat()

            cursor.execute("""
                INSERT INTO passes (
                    device, time, rake_type, rake_group,
                    max_right_temp, max_left_temp, max_diff_temp, speed,
                    features_used, if_score, ae_score, if_health, ae_health,
                    if_tier, ae_tier, combined_tier,
                    static_rule_status, static_threshold_degC, temp_resid_rake,
                    speed_imputed, suspect_flat_sensor, pattern_anomaly,
                    flags, recommendation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dev, time_str, rake_type, rake_group,
                mr, ml, md, spd,
                features_json, if_sc, ae_sc, if_h, ae_h,
                if_tier, ae_tier, comb_tier,
                stat_status, stat_thr, temp_resid,
                spd_imp, susp_flat, pat_anom,
                flags_json, rec, now_iso
            ))
            pass_id = cursor.lastrowid

            # Seed alert if applicable
            if comb_tier in ("Watch", "Alert") or pat_anom == 1:
                event_type = "pattern-anomaly" if pat_anom == 1 else comb_tier
                if comb_tier == "Alert":
                    reason = f"Combined tier Alert: Model anomaly score in alert range with thermal rise {temp_resid:.2f}°C >= 5.0°C gate."
                elif comb_tier == "Watch":
                    reason = f"Combined tier Watch: Model anomaly score elevated with thermal rise {temp_resid:.2f}°C >= 5.0°C gate."
                else:
                    reason = f"Pattern anomaly: Model flagged anomaly (IF={if_sc:.4f}, AE={ae_sc:.4f}), but thermal rise {temp_resid:.2f}°C < 5.0°C gate."

                cursor.execute("""
                    INSERT INTO alerts (
                        pass_id, device, time, event_type, tier, reason,
                        recommendation, temp_resid, max_temp, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    pass_id, dev, time_str, event_type, comb_tier, reason,
                    rec, temp_resid, max_t, now_iso
                ))

        conn.commit()
        log.info("Successfully seeded %d test passes into database", len(merged))
    except Exception as exc:
        log.warning("Could not seed test passes: %s", exc)


def save_pass(pass_dict: Dict[str, Any], db_path: Optional[str | Path] = None) -> int:
    """Save a scored pass record to SQLite passes table. Returns pass_id."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO passes (
                device, time, rake_type, rake_group,
                max_right_temp, max_left_temp, max_diff_temp, speed,
                features_used, if_score, ae_score, if_health, ae_health,
                if_tier, ae_tier, combined_tier,
                static_rule_status, static_threshold_degC, temp_resid_rake,
                speed_imputed, suspect_flat_sensor, pattern_anomaly,
                flags, recommendation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pass_dict.get("device") or pass_dict.get("DeviceID"),
            pass_dict.get("time") or pass_dict.get("Time"),
            pass_dict.get("rake_type") or pass_dict.get("Rake Type"),
            pass_dict.get("rake_group") or pass_dict.get("Rake_Group"),
            pass_dict.get("max_right_temp") or pass_dict.get("Max Right Temp"),
            pass_dict.get("max_left_temp") or pass_dict.get("Max Left Temp"),
            pass_dict.get("max_diff_temp") or pass_dict.get("Max Diff Temp"),
            pass_dict.get("speed") or pass_dict.get("Avg Speed"),
            pass_dict.get("features_used", "{}"),
            pass_dict.get("if_score", 0.0),
            pass_dict.get("ae_score", 0.0),
            pass_dict.get("if_health", 0.0),
            pass_dict.get("ae_health", 0.0),
            pass_dict.get("if_tier", "Normal"),
            pass_dict.get("ae_tier", "Normal"),
            pass_dict.get("combined_tier", "Normal"),
            pass_dict.get("static_rule_status", "OK"),
            pass_dict.get("static_threshold_degC", 80.0),
            pass_dict.get("temp_resid_rake", 0.0),
            int(pass_dict.get("speed_imputed", 0)),
            int(pass_dict.get("suspect_flat_sensor", 0)),
            int(pass_dict.get("pattern_anomaly", 0)),
            pass_dict.get("flags", "{}"),
            pass_dict.get("recommendation", ""),
            pass_dict.get("created_at") or datetime.now(timezone.utc).isoformat(),
        ))
        conn.commit()
        return cursor.lastrowid


def save_alert(alert_dict: Dict[str, Any], db_path: Optional[str | Path] = None) -> int:
    """Save an alert record to SQLite alerts table. Returns alert_id."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO alerts (
                pass_id, device, time, event_type, tier, reason,
                recommendation, temp_resid, max_temp, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            alert_dict.get("pass_id"),
            alert_dict.get("device") or alert_dict.get("DeviceID"),
            alert_dict.get("time") or alert_dict.get("Time"),
            alert_dict.get("event_type", "Alert"),
            alert_dict.get("tier", "Alert"),
            alert_dict.get("reason", ""),
            alert_dict.get("recommendation", ""),
            alert_dict.get("temp_resid", 0.0),
            alert_dict.get("max_temp", 0.0),
            alert_dict.get("created_at") or datetime.now(timezone.utc).isoformat(),
        ))
        conn.commit()
        return cursor.lastrowid


def get_alerts(limit: int = 50, db_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Retrieve up to limit latest alerts from database."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, pass_id, device, time, event_type, tier, reason,
                   recommendation, temp_resid, max_temp, created_at
            FROM alerts
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_history(device_id: str, n: int = 100, db_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Retrieve up to n latest passes for a device from database, ordered chronologically."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, device, time, rake_type, rake_group,
                   max_right_temp, max_left_temp, max_diff_temp, speed,
                   features_used, if_score, ae_score, if_health, ae_health,
                   if_tier, ae_tier, combined_tier,
                   static_rule_status, static_threshold_degC, temp_resid_rake,
                   speed_imputed, suspect_flat_sensor, pattern_anomaly,
                   flags, recommendation, created_at
            FROM passes
            WHERE device = ?
            ORDER BY time DESC, id DESC
            LIMIT ?
        """, (device_id, n))
        rows = cursor.fetchall()
        # Return in ascending order (chronological for charting)
        result = [dict(row) for row in rows]
        result.reverse()
        return result


def record_run(
    config_version: str,
    details: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> int:
    """Record a model run or reload in SQLite runs table."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO runs (config_version, timestamp, details) VALUES (?, ?, ?)",
            (config_version, datetime.now(timezone.utc).isoformat(), details or ""),
        )
        conn.commit()
        return cursor.lastrowid
