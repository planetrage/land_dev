"""
page_screenshot.py — Capture page screenshots at mobile and desktop viewports.

Uses Playwright (sync API) to render pages in headless Chromium and capture
full-page and above-fold screenshots. Saves to exports/screenshots/{domain}/.

Playwright is an optional dependency. If not installed, functions raise
RuntimeError with install instructions.

All operations are read-only — captures only, no page mutations.
"""

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional dependency check (same pattern as stealth_fetcher)
# ---------------------------------------------------------------------------

_PLAYWRIGHT_AVAILABLE = None


def is_playwright_available() -> bool:
    """Check if playwright is installed and importable."""
    global _PLAYWRIGHT_AVAILABLE
    if _PLAYWRIGHT_AVAILABLE is None:
        try:
            from playwright.sync_api import sync_playwright  # noqa: F401

            _PLAYWRIGHT_AVAILABLE = True
        except ImportError:
            _PLAYWRIGHT_AVAILABLE = False
    return _PLAYWRIGHT_AVAILABLE


# ---------------------------------------------------------------------------
# Viewport Definitions
# ---------------------------------------------------------------------------

VIEWPORTS = {
    "mobile": {"width": 375, "height": 667},
    "desktop": {"width": 1440, "height": 900},
}

DEFAULT_TIMEOUT = 30_000  # 30 seconds
DEFAULT_WAIT_AFTER_LOAD = 2_000  # 2 seconds for JS rendering


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sanitize_domain(url: str) -> str:
    """
    Extract domain from URL and sanitize for filesystem use.

    >>> sanitize_domain("https://www.example.com/page")
    'example-com'
    """
    if not url or not isinstance(url, str):
        return "unknown"

    # Strip scheme
    for prefix in ("https://", "http://"):
        if url.startswith(prefix):
            url = url[len(prefix):]
            break

    # Strip www
    if url.startswith("www."):
        url = url[4:]

    # Take domain only
    domain = url.split("/")[0].split(":")[0].strip()

    # Replace dots/special chars with hyphens
    sanitized = re.sub(r"[^a-zA-Z0-9\-]", "-", domain)
    sanitized = re.sub(r"-+", "-", sanitized).strip("-")

    return sanitized.lower() or "unknown"


def validate_url(url: str) -> str:
    """Validate and normalize URL. Adds https:// if no scheme present."""
    if not url or not isinstance(url, str):
        raise ValueError("URL cannot be empty")

    url = url.strip()

    if not re.match(r"^https?://", url):
        url = f"https://{url}"

    # Basic URL shape check
    if not re.match(r"^https?://[a-zA-Z0-9]", url):
        raise ValueError(f"Invalid URL: {url}")

    return url


# ---------------------------------------------------------------------------
# Screenshot Capture
# ---------------------------------------------------------------------------


def capture_screenshots(
    url: str,
    output_dir: str | Path,
    viewport: str = "both",
    full_page: bool = True,
) -> dict:
    """
    Capture screenshots of a URL at specified viewports.

    Args:
        url: URL to capture (will add https:// if missing).
        output_dir: Base directory for screenshots.
        viewport: "mobile", "desktop", or "both".
        full_page: Whether to capture full-page in addition to above-fold.

    Returns:
        Dict with capture results: {url, domain, viewport, screenshots: [...], captured_at}.

    Raises:
        RuntimeError: If Playwright not installed.
        ValueError: If URL is invalid or viewport unknown.
    """
    if not is_playwright_available():
        raise RuntimeError(
            "Playwright not installed. "
            "Run: pip install 'land_dev[screenshots]' && playwright install chromium"
        )

    url = validate_url(url)
    domain = sanitize_domain(url)

    if viewport not in ("mobile", "desktop", "both"):
        raise ValueError(f"Unknown viewport: {viewport}. Use mobile, desktop, or both.")

    # Determine viewports to capture
    viewports_to_capture = []
    if viewport == "both":
        viewports_to_capture = ["desktop", "mobile"]
    else:
        viewports_to_capture = [viewport]

    # Ensure output directory exists
    out_path = Path(output_dir) / domain
    out_path.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    screenshots = []
    captured_at = datetime.now(timezone.utc).isoformat()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        for vp_name in viewports_to_capture:
            vp = VIEWPORTS[vp_name]
            context = browser.new_context(
                viewport=vp,
                user_agent=(
                    "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36"
                    if vp_name == "mobile"
                    else "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
            )
            page = context.new_page()

            try:
                page.goto(url, timeout=DEFAULT_TIMEOUT, wait_until="networkidle")
                page.wait_for_timeout(DEFAULT_WAIT_AFTER_LOAD)
            except Exception:
                # Fall back to domcontentloaded if networkidle times out
                try:
                    page.goto(url, timeout=DEFAULT_TIMEOUT, wait_until="domcontentloaded")
                    page.wait_for_timeout(DEFAULT_WAIT_AFTER_LOAD)
                except Exception as e:
                    screenshots.append({
                        "viewport": vp_name,
                        "error": f"Failed to load page: {type(e).__name__}: {e}",
                    })
                    context.close()
                    continue

            # Above-fold screenshot (viewport clip)
            above_fold_path = out_path / f"{vp_name}_above_fold.png"
            page.screenshot(
                path=str(above_fold_path),
                clip={"x": 0, "y": 0, "width": vp["width"], "height": vp["height"]},
            )
            screenshots.append({
                "viewport": vp_name,
                "type": "above_fold",
                "path": str(above_fold_path),
                "dimensions": f"{vp['width']}x{vp['height']}",
            })

            # Full-page screenshot
            if full_page:
                full_page_path = out_path / f"{vp_name}_full_page.png"
                page.screenshot(path=str(full_page_path), full_page=True)
                screenshots.append({
                    "viewport": vp_name,
                    "type": "full_page",
                    "path": str(full_page_path),
                    "dimensions": f"{vp['width']}xfull",
                })

            context.close()

        browser.close()

    return {
        "url": url,
        "domain": domain,
        "viewport": viewport,
        "output_dir": str(out_path),
        "screenshots": screenshots,
        "captured_at": captured_at,
    }


# ---------------------------------------------------------------------------
# High-Level Orchestrator
# ---------------------------------------------------------------------------


def run_snapshot(
    url: str,
    viewport: str = "both",
    output_base: str | Path | None = None,
) -> dict:
    """
    Run screenshot capture with default configuration.

    Args:
        url: URL to capture.
        viewport: "mobile", "desktop", or "both".
        output_base: Base output directory (default: exports/screenshots/).

    Returns:
        Capture result dict.
    """
    if output_base is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        output_base = repo_root / "exports" / "screenshots"

    result = capture_screenshots(url, output_base, viewport=viewport)

    # Print summary
    print(f"=== Screenshot Capture: {result['url']} ===")
    print(f"Domain: {result['domain']}")
    print(f"Output: {result['output_dir']}")
    print()

    for shot in result["screenshots"]:
        if "error" in shot:
            print(f"  ERROR [{shot['viewport']}]: {shot['error']}")
        else:
            print(f"  [{shot['viewport']}] {shot['type']}: {shot['path']}")
            print(f"    Dimensions: {shot['dimensions']}")

    print(f"\nCaptured at: {result['captured_at']}")

    return result


# ---------------------------------------------------------------------------
# CLI entry point (python -m engine.intake.page_screenshot)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture page screenshots")
    parser.add_argument("--url", required=True, help="URL to capture")
    parser.add_argument(
        "--viewport",
        default="both",
        choices=["mobile", "desktop", "both"],
        help="Viewport to capture (default: both)",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    try:
        if args.json:
            import json as json_mod

            result = capture_screenshots(
                args.url,
                args.output_dir or (Path(__file__).resolve().parent.parent.parent / "exports" / "screenshots"),
                viewport=args.viewport,
            )
            print(json_mod.dumps(result, indent=2))
        else:
            run_snapshot(args.url, viewport=args.viewport, output_base=args.output_dir)
    except (RuntimeError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
