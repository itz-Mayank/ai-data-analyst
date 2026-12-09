"""Capture README screenshots (and optionally a short demo video) of the running app with Playwright.

Usage:
    streamlit run app/streamlit_app.py            # in another terminal
    python scripts/capture_screens.py             # screenshots of every tab
    python scripts/capture_screens.py --ask "Which region generated the highest revenue?" --video

The --ask flow needs a working LLM provider configured in the environment (it types real questions).
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
URL = "http://localhost:8501"


def wait_idle(page: Page, timeout: float = 240) -> None:
    """Wait until Streamlit has finished running the script (no 'Running...' status widget)."""
    page.wait_for_timeout(800)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            page.wait_for_timeout(600)
            if page.locator('[data-testid="stStatusWidget"]').count() == 0:
                return
        page.wait_for_timeout(500)


def click_tab(page: Page, label: str) -> None:
    # Tab names start with an icon ligature, so match the label at the end of the name.
    page.get_by_role("tab", name=re.compile(rf"{re.escape(label)}$")).click()
    wait_idle(page)
    page.wait_for_timeout(1200)  # let Plotly finish drawing


def ask(page: Page, question: str, pause_ms: int = 0) -> None:
    box = page.get_by_placeholder("Ask a question about your data…")
    box.click()
    box.type(question, delay=35)
    box.press("Enter")
    page.wait_for_timeout(1500)
    wait_idle(page, timeout=600)
    page.wait_for_timeout(2000 + pause_ms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", action="append", default=[], help="question(s) to ask (needs an LLM)")
    parser.add_argument("--video", action="store_true", help="record a demo video to docs/demo.webm")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--height", type=int, default=1700, help="window height (Streamlit scrolls internally)")
    args = parser.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    video_dir = ROOT / "docs" / "_video"

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx_kwargs = {"viewport": {"width": 1440, "height": 900 if args.video else args.height}, "device_scale_factor": 1}
        if args.video:
            ctx_kwargs["record_video_dir"] = str(video_dir)
            ctx_kwargs["record_video_size"] = {"width": 1440, "height": 900}
        ctx = browser.new_context(**ctx_kwargs)
        page = ctx.new_page()
        page.goto(URL)
        wait_idle(page)
        load = page.get_by_role("button", name="Load sample dataset").first
        if load.is_visible() and load.is_enabled():
            load.click()
            wait_idle(page)

        if args.ask:
            click_tab(page, "Ask")
            for i, q in enumerate(args.ask, 1):
                ask(page, q)
                page.screenshot(path=str(SHOTS / f"{args.prefix}ask_{i}.png"), full_page=True)
            if args.video:
                for tab in ("Dashboard", "Data quality"):
                    click_tab(page, tab)
                    page.wait_for_timeout(1500)
        else:
            for tab, name in [("Dashboard", "dashboard"), ("Data quality", "data_quality"), ("Data", "data"),
                              ("Ask", "ask_empty")]:
                click_tab(page, tab)
                page.screenshot(path=str(SHOTS / f"{args.prefix}{name}.png"), full_page=True)
        ctx.close()
        browser.close()

    if args.video:
        videos = sorted(video_dir.glob("*.webm"), key=lambda f: f.stat().st_mtime)
        if videos:
            target = ROOT / "docs" / "demo_raw.webm"
            shutil.move(str(videos[-1]), target)
            print(f"video: {target}")
        shutil.rmtree(video_dir, ignore_errors=True)
    print(f"screenshots in {SHOTS}")


if __name__ == "__main__":
    main()
