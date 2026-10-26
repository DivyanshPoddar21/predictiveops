#!/usr/bin/env python3
"""
test_static_demo.py – Tests for Phase 8: Static Demo on Vercel.

Verifies:
  1. public/demo/manifest.json exists, contains valid metadata and git commit.
  2. Every file listed in manifest.json exists in public/demo/ and parses as valid JSON.
  3. The default scenario file (BGP-1, left, +20°C, 20 passes) shows the Alert at pass 12
     with a 12.6°C rise.
  4. public/vercel.json exists and specifies {"cleanUrls": true}.
  5. public/ contains no raw Excel files (.xlsx), no models (.joblib, .keras), and no databases (.db).
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "public"
DEMO_DIR = PUBLIC_DIR / "demo"


def test_manifest_and_all_files_exist_and_parse():
    manifest_path = DEMO_DIR / "manifest.json"
    assert manifest_path.exists(), f"manifest.json not found at {manifest_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "files" in manifest, "manifest.json missing 'files' key"
    assert "git_commit" in manifest, "manifest.json missing 'git_commit' key"
    assert "export_timestamp" in manifest, "manifest.json missing 'export_timestamp' key"

    files = manifest["files"]
    assert len(files) >= 80, f"Expected at least 80 precomputed files, got {len(files)}"

    # Check each file exists and parses as valid JSON
    for filename in files:
        filepath = DEMO_DIR / filename
        assert filepath.exists(), f"File {filename} listed in manifest does not exist on disk"
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
            assert data is not None
        except Exception as exc:
            pytest.fail(f"File {filename} failed to parse as valid JSON: {exc}")


def test_default_scenario_shows_alert_at_pass_12_with_12_6_rise():
    """Verify default scenario (BGP-1, left, +20, 20 passes) shows Alert at pass 12 with 12.6°C rise."""
    # Look for the scenario file for HABD-BGP-1, left, +20°C, 20 passes
    default_scenario_path = DEMO_DIR / "sim_HABD-BGP-1_left_20_20.json"
    assert default_scenario_path.exists(), f"Default scenario file not found: {default_scenario_path}"

    data = json.loads(default_scenario_path.read_text(encoding="utf-8"))
    assert data["device_id"] == "HABD-BGP-1"
    assert data["side"] == "left"
    assert float(data["ramp_magnitude_degC"]) == 20.0
    assert int(data["ramp_length_passes"]) == 20

    # Model and Autoencoder first alert pass should be 12
    assert data["model_first_alert_pass"] == 12, f"Expected model_first_alert_pass=12, got {data['model_first_alert_pass']}"
    assert data["ae_first_alert_pass"] == 12, f"Expected ae_first_alert_pass=12, got {data['ae_first_alert_pass']}"

    passes = data.get("passes", [])
    assert len(passes) == 20, f"Expected 20 passes, got {len(passes)}"

    pass_12 = passes[12]
    assert pass_12["pass_index"] == 12
    assert pass_12["combined_tier"] == "Alert", f"Expected pass 12 combined_tier='Alert', got {pass_12['combined_tier']}"
    assert pass_12["ae_tier"] == "Alert", f"Expected pass 12 ae_tier='Alert', got {pass_12['ae_tier']}"

    injected_rise = float(pass_12["injected_temp_rise_degC"])
    assert round(injected_rise, 1) == 12.6, f"Expected injected rise ~12.6°C at pass 12, got {injected_rise:.2f}°C"


def test_vercel_config_and_clean_public_dir():
    """Verify vercel.json configuration and ensure no forbidden artifacts exist in public/."""
    vercel_path = PUBLIC_DIR / "vercel.json"
    assert vercel_path.exists(), "public/vercel.json is missing"

    vcfg = json.loads(vercel_path.read_text(encoding="utf-8"))
    assert vcfg.get("cleanUrls") is True, f"Expected cleanUrls=true in vercel.json, got {vcfg}"

    forbidden_exts = {".xlsx", ".xls", ".joblib", ".keras", ".h5", ".db", ".sqlite"}
    all_files = list(PUBLIC_DIR.rglob("*"))
    violating = [str(f.relative_to(PUBLIC_DIR)) for f in all_files if f.is_file() and f.suffix.lower() in forbidden_exts]
    assert not violating, f"Found forbidden file types in public/: {violating}"
