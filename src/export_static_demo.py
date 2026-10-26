#!/usr/bin/env python3
"""
export_static_demo.py – PredictiveOps Phase 8: Precompute Static Demo Artifacts for Vercel.

Diverts SQLite to a temporary file (so real database data/processed/predictiveops.db is untouched)
and runs the real scoring pipeline via FastAPI TestClient to generate plain JSON files in public/demo/.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Resolve project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
log = logging.getLogger("export_static_demo")


def get_git_commit() -> str:
    """Retrieve the current git commit hash."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception:
        return "unknown"


def main() -> int:
    # ── 1. Divert storage to a temporary SQLite database ─────────────────────
    temp_dir = Path(tempfile.mkdtemp(prefix="predictiveops_export_"))
    temp_db_path = temp_dir / "export_temp.db"
    log.info("Diverting database to temporary store: %s", temp_db_path)

    os.environ["PREDICTIVEOPS_DB_PATH"] = str(temp_db_path)
    os.environ["TESTING"] = "1"
    os.environ["PYTEST_RUNNING"] = "1"

    from storage import init_db  # noqa: E402
    init_db(temp_db_path, config_version="2.1.0", seed_if_empty=False)

    from api import app, _state  # noqa: E402
    from fastapi.testclient import TestClient  # noqa: E402

    client = TestClient(app)

    # ── 2. Output directory setup ────────────────────────────────────────────
    public_dir = ROOT / "public"
    demo_dir = public_dir / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    log.info("Export directory: %s", demo_dir)

    created_files: list[str] = []

    def _write_json(filename: str, data: dict | list) -> None:
        target = demo_dir / filename
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        created_files.append(filename)

    # ── 3. Export health.json and devices.json ────────────────────────────────
    log.info("Exporting health.json and devices.json...")
    health_resp = client.get("/health")
    assert health_resp.status_code == 200, f"Health check failed: {health_resp.text}"
    _write_json("health.json", health_resp.json())

    devices_resp = client.get("/devices")
    assert devices_resp.status_code == 200, f"Devices check failed: {devices_resp.text}"
    devices_data = devices_resp.json()
    _write_json("devices.json", devices_data)

    devices = devices_data.get("devices", sorted(_state["known_devices"]))
    log.info("Target devices (%d): %s", len(devices), devices)

    # Backup clean baseline device history so simulation runs against baseline history
    baseline_history = {dev: df.copy(deep=True) for dev, df in _state["device_history"].items()}

    # ── 4. Export replay_<device>.json & score test passes into SQLite ────────
    log.info("Exporting replay data and scoring passes across devices...")
    for dev in devices:
        rep_resp = client.get(f"/replay/{dev}?n=120")
        assert rep_resp.status_code == 200, f"Replay failed for {dev}: {rep_resp.text}"
        rep_data = rep_resp.json()
        _write_json(f"replay_{dev}.json", rep_data)

        # Replay each pass through POST /score so temporary SQLite store is populated
        passes = rep_data.get("passes", [])
        log.info("  Replaying %d test passes through /score for %s...", len(passes), dev)
        for p in passes:
            s_resp = client.post("/score", json=p)
            assert s_resp.status_code == 200, f"Score failed for pass {p.get('row_id')}: {s_resp.text}"

    # ── 5. Export history_<device>.json and alerts.json ───────────────────────
    log.info("Exporting history for each device...")
    for dev in devices:
        hist_resp = client.get(f"/history/{dev}?n=100")
        assert hist_resp.status_code == 200, f"History failed for {dev}: {hist_resp.text}"
        _write_json(f"history_{dev}.json", hist_resp.json())

    log.info("Exporting alerts.json (after all replays scored)...")
    alerts_resp = client.get("/alerts?limit=50")
    assert alerts_resp.status_code == 200, f"Alerts failed: {alerts_resp.text}"
    alerts_data = alerts_resp.json()
    _write_json("alerts.json", alerts_data)
    log.info("  Total alerts exported: %d", alerts_data.get("count", 0))

    # ── 6. Export 72 simulation combinations (3 dev x 2 sides x 4 mags x 3 lens)
    log.info("Exporting 72 simulation scenarios...")
    # Restore clean baseline history so simulation runs exactly as from startup
    for dev, df in baseline_history.items():
        _state["device_history"][dev] = df.copy(deep=True)
    sides = ["left", "right"]
    magnitudes = [10, 20, 30, 40]
    lengths = [10, 20, 30]

    sim_count = 0
    for dev in devices:
        for side in sides:
            for mag in magnitudes:
                for length in lengths:
                    sim_url = f"/simulate_fault?device_id={dev}&side={side}&ramp_magnitude={mag}&ramp_length={length}"
                    sim_resp = client.post(sim_url)
                    assert sim_resp.status_code == 200, f"Simulate fault failed for {sim_url}: {sim_resp.text}"
                    sim_data = sim_resp.json()
                    filename = f"sim_{dev}_{side}_{mag}_{length}.json"
                    _write_json(filename, sim_data)
                    sim_count += 1

    log.info("  Successfully exported %d simulation files", sim_count)

    # ── 7. Generate manifest.json ────────────────────────────────────────────
    log.info("Generating manifest.json...")
    git_commit = get_git_commit()
    timestamp = datetime.now(timezone.utc).isoformat()
    manifest = {
        "export_timestamp": timestamp,
        "git_commit": git_commit,
        "file_count": len(created_files),
        "files": sorted(created_files),
    }
    manifest_path = demo_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Saved %s (manifest lists %d files, commit %s)", manifest_path, len(created_files), git_commit[:8])

    # ── 8. Cleanup temporary directory ───────────────────────────────────────
    try:
        shutil.rmtree(temp_dir, ignore_errors=True)
    except Exception as exc:
        log.warning("Could not remove temp dir: %s", exc)

    # ── 9. Summary & verification ────────────────────────────────────────────
    total_bytes = sum(f.stat().st_size for f in demo_dir.glob("*") if f.is_file())
    log.info("Done! Exported %d files to %s (%.2f KB total)", len(created_files) + 1, demo_dir, total_bytes / 1024.0)
    print("\n" + "=" * 60)
    print("STATIC DEMO EXPORT COMPLETE")
    print("=" * 60)
    print(f"Destination directory : {demo_dir}")
    print(f"Total files written   : {len(created_files) + 1}")
    print(f"Total size            : {total_bytes / 1024.0:.2f} KB")
    print(f"Git commit            : {git_commit}")
    print(f"Manifest path         : {manifest_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
