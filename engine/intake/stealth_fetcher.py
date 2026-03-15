"""
stealth_fetcher.py

Fallback fetcher using Scrapling StealthyFetcher for blocked pages.

Retries pages that were blocked during the primary requests-based crawl
using a headless Camoufox browser with anti-detection capabilities.

Requires: pip install "scrapling[fetchers]" && scrapling install
Graceful degradation: if scrapling is not installed, returns empty results.
"""

import logging
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from engine.intake.blocked_page_classifier import (
    BlockedReason,
    classify_response,
    extract_signature_snippet,
)

logger = logging.getLogger(__name__)

# Lazy import check — scrapling is optional
_SCRAPLING_AVAILABLE = None  # tri-state: None=unchecked, True, False

# BlockedReasons that should NOT be retried (waste of browser resources)
_SKIP_REASONS = frozenset({"rate_limited_429"})

# Default timeout for stealth fetches (browsers are slow)
_STEALTH_TIMEOUT = 60


def is_scrapling_available() -> bool:
    """Check if scrapling is installed and importable.

    Returns:
        True if scrapling.fetchers can be imported, False otherwise.
        Result is cached after first check.
    """
    global _SCRAPLING_AVAILABLE
    if _SCRAPLING_AVAILABLE is None:
        try:
            from scrapling.fetchers import StealthyFetcher  # noqa: F401
            _SCRAPLING_AVAILABLE = True
        except ImportError:
            _SCRAPLING_AVAILABLE = False
            logger.info("scrapling not installed; stealth fetcher unavailable")
    return _SCRAPLING_AVAILABLE


def _should_retry(blocked_reason_value: str) -> bool:
    """Decide whether a blocked reason is worth retrying with stealth.

    Args:
        blocked_reason_value: The .value string of a BlockedReason enum.

    Returns:
        True if this reason is worth retrying, False to skip.
    """
    return blocked_reason_value not in _SKIP_REASONS


def fetch_with_stealth(url: str, timeout: int = _STEALTH_TIMEOUT) -> dict:
    """Fetch a single URL using StealthyFetcher.

    Args:
        url: Absolute URL to fetch.
        timeout: Timeout in seconds (default 60, browser is slow).

    Returns:
        Dict with keys: status_code, headers, body, elapsed_ms, error.
        On failure, status_code=0 and error contains the message.
    """
    from scrapling.fetchers import StealthyFetcher

    start = time.monotonic()
    try:
        page = StealthyFetcher.fetch(
            url,
            headless=True,
            network_idle=True,
            solve_cloudflare=True,
            timeout=timeout,
        )
        elapsed_ms = int((time.monotonic() - start) * 1000)

        # Decode body text
        body_text = ""
        if page.body:
            encoding = getattr(page, "encoding", None) or "utf-8"
            try:
                body_text = page.body.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                body_text = page.body.decode("utf-8", errors="replace")

        return {
            "status_code": page.status,
            "headers": dict(page.headers) if page.headers else {},
            "body": body_text,
            "elapsed_ms": elapsed_ms,
            "error": None,
        }
    except Exception as e:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.warning("StealthyFetcher failed for %s: %s", url, e)
        return {
            "status_code": 0,
            "headers": {},
            "body": "",
            "elapsed_ms": elapsed_ms,
            "error": str(e),
        }


def _extract_page_data(url: str, status_code: int, elapsed_ms: int,
                       headers: dict, body: str) -> dict:
    """Parse HTML and extract SEO signals from a stealth-fetched page.

    Reuses extraction functions from site_scraper to produce the same
    page_data dict shape as fetch_page().
    """
    from engine.intake.site_scraper import (
        _detect_rendering_signals,
        _extract_h1,
        _extract_internal_links,
        _extract_meta_description,
        _extract_title,
        _extract_visible_text,
        _has_json_ld,
        _has_viewport_meta,
    )

    parsed = urlparse(url)
    relative_path = parsed.path or "/"
    if parsed.query:
        relative_path += f"?{parsed.query}"
    domain = parsed.hostname.replace("www.", "") if parsed.hostname else ""

    soup = BeautifulSoup(body, "html.parser")

    title = _extract_title(soup)
    has_h1, h1_text = _extract_h1(soup)
    has_meta, meta_text = _extract_meta_description(soup)
    has_schema = _has_json_ld(soup)
    has_viewport = _has_viewport_meta(soup)
    rendering_signals = _detect_rendering_signals(body, soup)

    visible_text = _extract_visible_text(soup)
    word_count = len(visible_text.split()) if visible_text else 0

    internal_links = _extract_internal_links(
        BeautifulSoup(body, "html.parser"),
        url,
        domain,
    )

    return {
        "url": relative_path,
        "title": title,
        "word_count": word_count,
        "visible_text": visible_text,
        "has_h1": has_h1,
        "h1_text": h1_text,
        "has_meta_description": has_meta,
        "meta_description": meta_text,
        "has_schema": has_schema,
        "response_code": status_code,
        "response_time_ms": elapsed_ms,
        "has_viewport": has_viewport,
        "internal_links": internal_links,
        "rendering_signals": rendering_signals,
    }


def retry_blocked_pages(
    blocked_records: list,
    base_url: str,
    timeout: int = _STEALTH_TIMEOUT,
    delay: float = 1.0,
) -> dict:
    """Retry blocked pages using StealthyFetcher.

    Args:
        blocked_records: List of BlockedPageRecord.to_dict() dicts.
        base_url: The site's base URL for resolving relative paths.
        timeout: Per-page timeout in seconds.
        delay: Delay between stealth fetches in seconds.

    Returns:
        Dict with:
            resolved: list of page_data dicts (same shape as fetch_page output)
            still_blocked: list of updated BlockedPageRecord dicts
            stats: dict of {reason: {attempted, resolved, still_blocked, skipped}}
    """
    resolved = []
    still_blocked = []
    stats = {}

    if not blocked_records:
        return {"resolved": resolved, "still_blocked": still_blocked, "stats": stats}

    # Initialize stats for all reasons present
    for record in blocked_records:
        reason = record["blocked_reason"]
        if reason not in stats:
            stats[reason] = {"attempted": 0, "resolved": 0, "still_blocked": 0, "skipped": 0}

    retryable = []
    for record in blocked_records:
        reason = record["blocked_reason"]
        if not _should_retry(reason):
            stats[reason]["skipped"] += 1
            still_blocked.append({
                **record,
                "fetcher_used": record.get("fetcher_used", "requests"),
            })
            logger.info("[stealth] Skipping %s (reason: %s)", record["url"], reason)
        else:
            retryable.append(record)

    for i, record in enumerate(retryable):
        reason = record["blocked_reason"]
        stats[reason]["attempted"] += 1

        # Reconstruct full URL
        full_url = urljoin(base_url, record["url"])
        logger.info(
            "[stealth] Retrying [%d/%d]: %s (reason: %s)",
            i + 1, len(retryable), full_url, reason,
        )

        result = fetch_with_stealth(full_url, timeout=timeout)

        if result["error"] or result["status_code"] == 0:
            stats[reason]["still_blocked"] += 1
            still_blocked.append({
                **record,
                "fetcher_used": "scrapling_stealth",
            })
            logger.warning("[stealth] Fetch failed for %s: %s", full_url, result["error"])
            if i < len(retryable) - 1:
                time.sleep(delay)
            continue

        # Re-classify the stealth response
        new_reason = classify_response(
            result["status_code"], result["headers"], result["body"],
        )

        if new_reason == BlockedReason.not_blocked:
            # Resolved — extract SEO data
            page_data = _extract_page_data(
                full_url, result["status_code"], result["elapsed_ms"],
                result["headers"], result["body"],
            )
            page_data["fetcher_used"] = "scrapling_stealth"
            resolved.append(page_data)
            stats[reason]["resolved"] += 1
            logger.info("[stealth] RESOLVED: %s", full_url)
        else:
            # Still blocked even with stealth
            snippet = extract_signature_snippet(result["body"], new_reason)
            still_blocked.append({
                "url": record["url"],
                "blocked_reason": new_reason.value,
                "status_code": result["status_code"],
                "fetcher_used": "scrapling_stealth",
                "signature_snippet": snippet,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            stats[reason]["still_blocked"] += 1
            logger.info(
                "[stealth] Still blocked: %s (now: %s)", full_url, new_reason.value,
            )

        # Delay between retries (not after last one)
        if i < len(retryable) - 1:
            time.sleep(delay)

    return {"resolved": resolved, "still_blocked": still_blocked, "stats": stats}
