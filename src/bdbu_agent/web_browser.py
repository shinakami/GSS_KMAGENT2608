"""Optional JavaScript rendering for public pages with strict request filtering."""

from __future__ import annotations

import os
from pathlib import Path


def _browser_executable() -> str | None:
    configured = os.getenv("BDBU_WEB_BROWSER_EXECUTABLE", "").strip()
    candidates = [
        configured,
        "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ]
    return next((item for item in candidates if item and Path(item).is_file()), None)


def render_public_page(url: str, *, timeout: float, validate_url) -> tuple[str, bytes]:
    """Render one page. Every browser request is checked against the public-URL policy."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("JavaScript renderer is unavailable; install playwright") from exc

    validate_url(url)
    executable = _browser_executable()
    with sync_playwright() as runtime:
        launch_args = {"headless": True}
        if executable:
            launch_args["executable_path"] = executable
        browser = runtime.chromium.launch(**launch_args)
        try:
            page = browser.new_page(java_script_enabled=True)

            def guard(route):
                request = route.request
                if request.resource_type in {"image", "media", "font"}:
                    route.abort()
                    return
                try:
                    validate_url(request.url)
                except Exception:
                    route.abort()
                    return
                route.continue_()

            page.route("**/*", guard)
            page.goto(url, wait_until="domcontentloaded", timeout=max(1, int(timeout * 1000)))
            page.wait_for_timeout(750)
            final_url = page.url
            validate_url(final_url)
            return final_url, page.content().encode("utf-8")
        finally:
            browser.close()
