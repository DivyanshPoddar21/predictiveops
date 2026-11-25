#!/usr/bin/env python3
"""
capture_screenshots.py – Capture UI verification screenshots using Playwright.
Saves screenshots to runs/screenshots/:
  1. 01_november_overview.png
  2. 02_daily_strip.png
  3. 03_pass_table_alerts_only.png
  4. 04_pass_table_watches_only.png
  5. 05_t024_card.png
  6. 06_data_quality_sensor_panel.png
"""
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = ROOT / "runs" / "screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

URL = "http://localhost:8765/index.html"


def capture():
    print(f"Connecting to {URL} with Playwright...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1350})
        page = context.new_page()

        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_timeout(2000)

        # Switch to November dataset
        print("Switching dataset dropdown to 'november'...")
        page.select_option("#datasetSelect", "november")
        page.wait_for_timeout(2500)

        # 1. Overview
        print("Capturing 01_november_overview.png...")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(500)
        page.screenshot(path=str(SCREENSHOT_DIR / "01_november_overview.png"), full_page=False)

        # 2. Daily Strip
        print("Capturing 02_daily_strip.png...")
        strip_el = page.locator(".daily-strip-container")
        strip_el.scroll_into_view_if_needed()
        strip_el.screenshot(path=str(SCREENSHOT_DIR / "02_daily_strip.png"))

        # 3. Pass table with Alerts Only
        print("Applying tier filter: 'Alert' (Alerts Only)...")
        page.select_option("#filterTier", "Alert")
        page.wait_for_timeout(1000)
        table_el = page.locator(".table-container")
        table_el.scroll_into_view_if_needed()
        print("Capturing 03_pass_table_alerts_only.png...")
        table_el.screenshot(path=str(SCREENSHOT_DIR / "03_pass_table_alerts_only.png"))

        # 4. Pass table with Watches Only
        print("Applying tier filter: 'Watch' (Watches Only)...")
        page.select_option("#filterTier", "Watch")
        page.wait_for_timeout(1000)
        print("Capturing 04_pass_table_watches_only.png...")
        table_el.screenshot(path=str(SCREENSHOT_DIR / "04_pass_table_watches_only.png"))

        # Reset filter
        page.select_option("#filterTier", "all")
        page.wait_for_timeout(500)

        # 5. T-024 Card
        print("Capturing 05_t024_card.png...")
        t024_el = page.locator("#inspectedEventCard")
        t024_el.scroll_into_view_if_needed()
        t024_el.screenshot(path=str(SCREENSHOT_DIR / "05_t024_card.png"))

        # 6. Data-quality and sensor panels
        print("Capturing 06_data_quality_sensor_panel.png...")
        dual_el = page.locator(".dual-panel-grid")
        dual_el.scroll_into_view_if_needed()
        dual_el.screenshot(path=str(SCREENSHOT_DIR / "06_data_quality_sensor_panel.png"))

        # 7. Retraining panel
        print("Capturing 07_retrain_panel.png...")
        retrain_el = page.locator(".retrain-panel")
        retrain_el.scroll_into_view_if_needed()
        retrain_el.screenshot(path=str(SCREENSHOT_DIR / "07_retrain_panel.png"))

        # 8. Chart (All Weeks Daily mode)
        print("Capturing 08_chart_all_weeks.png...")
        chart_el = page.locator(".chart-container")
        chart_el.scroll_into_view_if_needed()
        page.wait_for_timeout(600)
        chart_el.screenshot(path=str(SCREENSHOT_DIR / "08_chart_all_weeks.png"))

        # 9. Chart (Single Week 45 Per-Pass mode)
        print("Selecting Week 45 and capturing 09_chart_week45_per_pass.png...")
        page.select_option("#novWeekSelect", "45")
        page.wait_for_timeout(1200)
        chart_el.scroll_into_view_if_needed()
        chart_el.screenshot(path=str(SCREENSHOT_DIR / "09_chart_week45_per_pass.png"))

        # Reset Week back to 'all' and capture paginated table
        page.select_option("#novWeekSelect", "all")
        page.wait_for_timeout(800)
        print("Capturing 10_pass_table_paginated.png...")
        table_el.scroll_into_view_if_needed()
        table_el.screenshot(path=str(SCREENSHOT_DIR / "10_pass_table_paginated.png"))

        # 11. November Alerts & Event Feed
        print("Capturing 11_alerts_feed_november.png...")
        alerts_el = page.locator(".alerts-panel")
        alerts_el.scroll_into_view_if_needed()
        alerts_el.screenshot(path=str(SCREENSHOT_DIR / "11_alerts_feed_november.png"))

        # 12. Synthetic stress-test panel
        print("Capturing 12_sim_panel_november.png...")
        sim_el = page.locator(".sim-panel")
        sim_el.scroll_into_view_if_needed()
        sim_el.screenshot(path=str(SCREENSHOT_DIR / "12_sim_panel_november.png"))

        browser.close()
        print("All screenshots successfully captured!")


if __name__ == "__main__":
    capture()
