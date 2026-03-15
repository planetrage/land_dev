"""
pagespeed_fetcher.py

Optional PageSpeed Insights enrichment for SEO audit intake configs.

Calls Google's PageSpeed Insights API (free, no key required for basic usage)
to extract Core Web Vitals and performance recommendations for crawled pages.

Zero LLM calls. All extraction is deterministic.
Additive only — never removes existing config fields.
Graceful failure — returns config unchanged on any error.

Usage:
    from engine.intake.pagespeed_fetcher import enrich_with_pagespeed

    config = enrich_with_pagespeed(config, max_pages=3)
"""

import logging
import os
import time
from datetime import datetime, timezone

import requests

from engine._retry import http_retry

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------

PSI_API_ENDPOINT = "https://www.googleapis.com/pagespeedonline/v5/runPagespeed"
DEFAULT_STRATEGY = "mobile"
DEFAULT_MAX_PAGES = 3
DEFAULT_TIMEOUT = 60  # PSI is slow, needs generous timeout
DEFAULT_DELAY = 2.0   # Delay between API calls

# Lighthouse audit IDs → our field names
METRIC_AUDIT_IDS = {
    "largest-contentful-paint": "lcp_ms",
    "first-contentful-paint": "fcp_ms",
    "cumulative-layout-shift": "cls",
    "total-blocking-time": "tbt_ms",
    "interactive": "tti_ms",
    "speed-index": "speed_index_ms",
    "server-response-time": "ttfb_ms",
}

# Google's official CWV thresholds
CWV_THRESHOLDS = {
    "lcp_ms": {"good": 2500, "poor": 4000},
    "fcp_ms": {"good": 1800, "poor": 3000},
    "cls": {"good": 0.1, "poor": 0.25},
    "tbt_ms": {"good": 200, "poor": 600},
    "ttfb_ms": {"good": 800, "poor": 1800},
}


# -------------------------------------------------------------------------
# Parsing helpers
# -------------------------------------------------------------------------


def _parse_psi_response(data: dict) -> dict:
    """Parse raw PSI API JSON into a core_web_vitals dict.

    Args:
        data: Raw JSON response from the PSI API.

    Returns:
        Normalized core_web_vitals dict.
    """
    result = {}

    lighthouse = data.get("lighthouseResult", {})
    categories = lighthouse.get("categories", {})
    perf = categories.get("performance", {})
    audits = lighthouse.get("audits", {})

    # Performance score (0-1)
    score = perf.get("score")
    result["performance_score"] = score
    result["performance_score_display"] = (
        round(score * 100) if score is not None else None
    )

    # Extract each metric
    for audit_id, field_name in METRIC_AUDIT_IDS.items():
        audit = audits.get(audit_id, {})
        value = audit.get("numericValue")
        if value is not None:
            # CLS is unitless, everything else is ms — round ms values
            if field_name == "cls":
                result[field_name] = round(value, 3)
            else:
                result[field_name] = round(value)
        else:
            result[field_name] = None

    # Recommendations and diagnostics
    result["recommendations"] = _extract_recommendations(audits)
    result["diagnostics"] = _extract_diagnostics(audits)

    # Rating
    result["rating"] = _classify_performance(score) if score is not None else "unknown"

    return result


def _extract_recommendations(audits: dict, max_recs: int = 5) -> list:
    """Extract top recommendations sorted by estimated savings.

    Filters to audits that failed (score < 1) and have overallSavingsMs > 0.

    Args:
        audits: The lighthouseResult.audits dict from PSI response.
        max_recs: Maximum recommendations to include.

    Returns:
        List of recommendation dicts sorted by savings descending.
    """
    recs = []
    for audit_id, audit in audits.items():
        score = audit.get("score")
        if score is None or score >= 1:
            continue

        details = audit.get("details", {})
        savings_ms = details.get("overallSavingsMs", 0)
        if savings_ms <= 0:
            continue

        recs.append({
            "audit_id": audit_id,
            "title": audit.get("title", audit_id),
            "savings_ms": round(savings_ms),
            "description": audit.get("description", ""),
        })

    recs.sort(key=lambda r: r["savings_ms"], reverse=True)
    return recs[:max_recs]


def _extract_diagnostics(audits: dict) -> dict:
    """Extract diagnostic metrics from Lighthouse audits.

    Args:
        audits: The lighthouseResult.audits dict.

    Returns:
        Dict with dom_size, total_byte_weight, total_tasks_over_50ms.
    """
    diag = {}

    dom_audit = audits.get("dom-size", {})
    dom_value = dom_audit.get("numericValue")
    diag["dom_size"] = round(dom_value) if dom_value is not None else None

    byte_audit = audits.get("total-byte-weight", {})
    byte_value = byte_audit.get("numericValue")
    diag["total_byte_weight"] = round(byte_value) if byte_value is not None else None

    tasks_audit = audits.get("mainthread-work-breakdown", {})
    tasks_value = tasks_audit.get("numericValue")
    diag["main_thread_work_ms"] = round(tasks_value) if tasks_value is not None else None

    return diag


def _classify_performance(score: float) -> str:
    """Classify performance score using Google's thresholds.

    Args:
        score: Performance score 0-1.

    Returns:
        'good' (>=0.9), 'needs-improvement' (0.5-0.89), or 'poor' (<0.5).
    """
    if score >= 0.9:
        return "good"
    if score >= 0.5:
        return "needs-improvement"
    return "poor"


# -------------------------------------------------------------------------
# Page selection
# -------------------------------------------------------------------------


def _select_pages_for_psi(
    page_samples: list,
    domain: str,
    has_ssl: bool = True,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list:
    """Select a representative subset of pages for PSI analysis.

    Always includes homepage. Then picks pages from diverse URL patterns
    (different first path segments) to get a representative sample.

    Args:
        page_samples: List of page_sample dicts from scraper.
        domain: Domain name (e.g. 'goonzerflow.com').
        has_ssl: Whether site has SSL (determines http vs https).
        max_pages: Maximum pages to select.

    Returns:
        List of absolute URL strings selected for PSI analysis.
    """
    if not page_samples or max_pages <= 0:
        return []

    scheme = "https" if has_ssl else "http"
    base = f"{scheme}://{domain}"

    selected = []
    seen_segments = set()

    # Pass 1: homepage always first
    for page in page_samples:
        url = page.get("url", "")
        if url in ("/", ""):
            selected.append(f"{base}/")
            seen_segments.add("/")
            break

    if not selected:
        # No explicit homepage found, use first page
        first_url = page_samples[0].get("url", "/")
        selected.append(f"{base}{first_url}")
        segment = _first_segment(first_url)
        seen_segments.add(segment)

    if len(selected) >= max_pages:
        return selected[:max_pages]

    # Pass 2: pick one from each unique first path segment
    for page in page_samples:
        if len(selected) >= max_pages:
            break
        url = page.get("url", "")
        if url in ("/", ""):
            continue
        segment = _first_segment(url)
        if segment not in seen_segments:
            selected.append(f"{base}{url}")
            seen_segments.add(segment)

    # Pass 3: fill remaining slots from pages not yet selected
    if len(selected) < max_pages:
        selected_urls = set(selected)
        for page in page_samples:
            if len(selected) >= max_pages:
                break
            url = page.get("url", "")
            abs_url = f"{base}{url}"
            if abs_url not in selected_urls:
                selected.append(abs_url)
                selected_urls.add(abs_url)

    return selected[:max_pages]


def _first_segment(url_path: str) -> str:
    """Extract first path segment from a URL path.

    '/blog/some-post' -> '/blog'
    '/about' -> '/about'
    '/' -> '/'
    """
    parts = url_path.strip("/").split("/")
    if parts and parts[0]:
        return f"/{parts[0]}"
    return "/"


# -------------------------------------------------------------------------
# API call
# -------------------------------------------------------------------------


def fetch_pagespeed(
    url: str,
    strategy: str = DEFAULT_STRATEGY,
    api_key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict | None:
    """Fetch PageSpeed Insights data for a single URL.

    Args:
        url: Absolute URL to analyze.
        strategy: 'mobile' or 'desktop'.
        api_key: Optional Google API key for higher quotas.
        timeout: Request timeout in seconds.

    Returns:
        Parsed core_web_vitals dict, or None on failure.
    """
    params = {
        "url": url,
        "strategy": strategy,
    }
    if api_key:
        params["key"] = api_key

    @http_retry
    def _get() -> dict:
        resp = requests.get(PSI_API_ENDPOINT, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    try:
        data = _get()
        result = _parse_psi_response(data)
        result["strategy"] = strategy
        result["fetch_timestamp"] = datetime.now(timezone.utc).isoformat()
        return result

    except requests.Timeout:
        logger.warning("PSI timeout for %s", url)
        return None
    except requests.ConnectionError:
        logger.warning("PSI connection error for %s", url)
        return None
    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        if status == 429:
            logger.warning("PSI rate limited (429) for %s", url)
        else:
            logger.warning("PSI returned %s for %s", status, url)
        return None
    except requests.RequestException as e:
        logger.warning("PSI request error for %s: %s", url, e)
        return None
    except (ValueError, KeyError) as e:
        logger.warning("PSI parse error for %s: %s", url, e)
        return None


# -------------------------------------------------------------------------
# Summary builder
# -------------------------------------------------------------------------


def _build_pagespeed_summary(
    results: list,
    strategy: str,
    api_key_used: bool,
    errors: list,
) -> dict:
    """Build aggregate summary from per-page CWV results.

    Args:
        results: List of (url, core_web_vitals_dict) tuples.
        strategy: Strategy used ('mobile' or 'desktop').
        api_key_used: Whether an API key was provided.
        errors: List of (url, error_reason) tuples for failed fetches.

    Returns:
        pagespeed_summary dict for scrape_metadata.
    """
    summary = {
        "pages_measured": len(results),
        "strategy": strategy,
        "api_key_used": api_key_used,
        "fetch_errors": [{"url": url, "reason": reason} for url, reason in errors],
    }

    if not results:
        summary.update({
            "avg_performance_score": None,
            "avg_lcp_ms": None,
            "avg_cls": None,
            "avg_fcp_ms": None,
            "avg_tbt_ms": None,
            "avg_ttfb_ms": None,
            "worst_lcp": None,
            "worst_cls": None,
            "overall_rating": "unknown",
            "recommendation_themes": [],
        })
        return summary

    # Compute averages (skip None values)
    def _avg(field):
        vals = [cwv.get(field) for _, cwv in results if cwv.get(field) is not None]
        return round(sum(vals) / len(vals)) if vals else None

    def _avg_float(field):
        vals = [cwv.get(field) for _, cwv in results if cwv.get(field) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary["avg_performance_score"] = _avg("performance_score_display")
    summary["avg_lcp_ms"] = _avg("lcp_ms")
    summary["avg_fcp_ms"] = _avg("fcp_ms")
    summary["avg_tbt_ms"] = _avg("tbt_ms")
    summary["avg_ttfb_ms"] = _avg("ttfb_ms")
    summary["avg_cls"] = _avg_float("cls")

    # Worst offenders
    lcp_pages = [(url, cwv.get("lcp_ms", 0)) for url, cwv in results if cwv.get("lcp_ms") is not None]
    if lcp_pages:
        worst_lcp = max(lcp_pages, key=lambda x: x[1])
        summary["worst_lcp"] = {"url": worst_lcp[0], "lcp_ms": worst_lcp[1]}
    else:
        summary["worst_lcp"] = None

    cls_pages = [(url, cwv.get("cls", 0)) for url, cwv in results if cwv.get("cls") is not None]
    if cls_pages:
        worst_cls = max(cls_pages, key=lambda x: x[1])
        summary["worst_cls"] = {"url": worst_cls[0], "cls": worst_cls[1]}
    else:
        summary["worst_cls"] = None

    # Overall rating from average score
    avg_score_raw = [cwv.get("performance_score") for _, cwv in results if cwv.get("performance_score") is not None]
    if avg_score_raw:
        summary["overall_rating"] = _classify_performance(sum(avg_score_raw) / len(avg_score_raw))
    else:
        summary["overall_rating"] = "unknown"

    # Recommendation themes (deduplicated)
    themes = []
    seen = set()
    for _, cwv in results:
        for rec in cwv.get("recommendations", []):
            aid = rec.get("audit_id", "")
            if aid and aid not in seen:
                themes.append(aid)
                seen.add(aid)
    summary["recommendation_themes"] = themes

    return summary


# -------------------------------------------------------------------------
# Main enrichment entry point
# -------------------------------------------------------------------------


def enrich_with_pagespeed(
    config: dict,
    max_pages: int = DEFAULT_MAX_PAGES,
    strategy: str = DEFAULT_STRATEGY,
    api_key: str | None = None,
    delay: float = DEFAULT_DELAY,
) -> dict:
    """Enrich an audit intake config with PageSpeed Insights data.

    Main entry point. Follows the serp_enricher pattern:
    - Additive only (never removes existing fields)
    - Graceful failure (returns config unchanged on error)
    - Zero LLM calls

    Args:
        config: Audit intake config dict from scrape_site().
        max_pages: Maximum pages to fetch PSI for (default 3).
        strategy: 'mobile' or 'desktop'.
        api_key: Optional Google API key. Falls back to PAGESPEED_API_KEY env var.
        delay: Delay between API calls in seconds.

    Returns:
        Config dict with core_web_vitals added to page_samples
        and pagespeed_summary added to scrape_metadata.
    """
    if not isinstance(config, dict):
        return config

    domain = config.get("domain")
    if not domain:
        return config

    observed = config.get("observed_inputs", {})
    page_samples = observed.get("page_samples", [])
    if not page_samples:
        return config

    # Resolve API key
    if api_key is None:
        api_key = os.environ.get("PAGESPEED_API_KEY")

    has_ssl = observed.get("has_ssl", True)

    # Select pages for PSI
    urls = _select_pages_for_psi(page_samples, domain, has_ssl, max_pages)
    if not urls:
        return config

    logger.info("PageSpeed: fetching %d page(s) for %s", len(urls), domain)

    # Fetch PSI data for each selected URL
    results = []  # (relative_url, cwv_dict)
    errors = []   # (url, reason)

    for i, abs_url in enumerate(urls):
        if i > 0:
            time.sleep(delay)

        logger.info("PageSpeed [%d/%d]: %s", i + 1, len(urls), abs_url)
        cwv = fetch_pagespeed(abs_url, strategy=strategy, api_key=api_key)

        if cwv is None:
            errors.append((abs_url, "fetch_failed"))
            continue

        # Find the relative URL to match back to page_samples
        # Strip scheme+domain to get relative path
        scheme = "https" if has_ssl else "http"
        base = f"{scheme}://{domain}"
        rel_url = abs_url[len(base):] if abs_url.startswith(base) else abs_url
        if not rel_url:
            rel_url = "/"

        results.append((rel_url, cwv))

    # Attach CWV data to matching page_samples
    for rel_url, cwv in results:
        for page in page_samples:
            page_url = page.get("url", "")
            if page_url == rel_url or (rel_url == "/" and page_url in ("/", "")):
                page["core_web_vitals"] = cwv
                break

    # Build and attach summary
    summary = _build_pagespeed_summary(results, strategy, bool(api_key), errors)
    config.setdefault("scrape_metadata", {})["pagespeed_summary"] = summary

    return config


# -------------------------------------------------------------------------
# Competitor PageSpeed
# -------------------------------------------------------------------------


def fetch_competitor_pagespeed(
    competitor_domains: list[str],
    max_competitors: int = 3,
    api_key: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
    delay: float = DEFAULT_DELAY,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Fetch PageSpeed scores for competitor homepages.

    Runs PSI on competitor homepage URLs (mobile only by default).
    Returns a dict mapping domain → result dict with score and key metrics.

    Args:
        competitor_domains: List of competitor domain strings.
        max_competitors: Maximum competitors to check (default 3).
        api_key: Optional Google API key. Falls back to PAGESPEED_API_KEY env var.
        strategy: 'mobile' or 'desktop'.
        delay: Delay between API calls in seconds.
        timeout: Request timeout in seconds.

    Returns:
        Dict mapping domain to result dict with score and key CWV metrics.
        Empty dict if no results.
    """
    if not competitor_domains:
        return {}

    if api_key is None:
        api_key = os.environ.get("PAGESPEED_API_KEY")

    # Deduplicate and cap
    seen = set()
    domains_to_check = []
    for d in competitor_domains:
        d_clean = d.strip().lower()
        if d_clean and d_clean not in seen:
            seen.add(d_clean)
            domains_to_check.append(d_clean)
        if len(domains_to_check) >= max_competitors:
            break

    results = {}
    for i, domain in enumerate(domains_to_check):
        if i > 0:
            time.sleep(delay)

        url = f"https://{domain}/"
        logger.info("Competitor PSI [%d/%d]: %s", i + 1, len(domains_to_check), url)

        cwv = fetch_pagespeed(url, strategy=strategy, api_key=api_key, timeout=timeout)
        if cwv is None:
            logger.warning("Competitor PSI: no data for %s", domain)
            continue

        results[domain] = {
            "score": cwv.get("performance_score_display"),
            "lcp_ms": cwv.get("lcp_ms"),
            "cls": cwv.get("cls"),
            "fcp_ms": cwv.get("fcp_ms"),
            "tbt_ms": cwv.get("tbt_ms"),
            "ttfb_ms": cwv.get("ttfb_ms"),
            "rating": cwv.get("rating", "unknown"),
        }

    return results
