"""
dataforseo_fetcher.py

DataForSEO API integration for SEO audit intake enrichment.

Calls DataForSEO Labs and Backlinks APIs to fetch domain rank overview,
organic keyword rankings, backlink summary, and competitor domains.

Zero LLM calls. All extraction is deterministic.
Additive only — never removes existing config fields.
Graceful failure — returns config unchanged on any error.

Activation: Set DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD in environment.
When inactive: All functions return None. Pipeline continues without data.

Auth: HTTP Basic Auth (login:password) to https://api.dataforseo.com/v3/

Usage:
    from engine.intake.dataforseo_fetcher import enrich_with_dataforseo

    config = enrich_with_dataforseo(config)
"""

import logging
import os
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------

DATAFORSEO_BASE = "https://api.dataforseo.com"
DEFAULT_LOCATION_CODE = 2840  # United States
DEFAULT_LANGUAGE_CODE = "en"
DEFAULT_TIMEOUT = 60
DEFAULT_DELAY = 0.5  # seconds between API calls to avoid rate limits
DEFAULT_KEYWORD_LIMIT = 50
DEFAULT_COMPETITOR_LIMIT = 10


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------


def _get_credentials() -> Optional[tuple]:
    """Read DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD from environment.

    Returns:
        (login, password) tuple or None if either is unset.
    """
    login = os.environ.get("DATAFORSEO_LOGIN", "").strip()
    password = os.environ.get("DATAFORSEO_PASSWORD", "").strip()
    if login and password:
        return (login, password)
    return None


def _api_post(
    endpoint: str,
    payload: list,
    creds: tuple,
) -> Optional[dict]:
    """POST to a DataForSEO endpoint with HTTP Basic Auth.

    Args:
        endpoint: API path (e.g. '/v3/dataforseo_labs/google/domain_rank_overview/live').
        payload: JSON-serialisable list (DataForSEO always takes a list of task objects).
        creds: (login, password) tuple.

    Returns:
        Parsed JSON dict or None on any failure.
    """
    url = f"{DATAFORSEO_BASE}{endpoint}"
    try:
        resp = requests.post(
            url,
            json=payload,
            auth=creds,
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        # DataForSEO envelope-level status
        if data.get("status_code") != 20000:
            logger.warning(
                "DataForSEO envelope error %s: %s",
                data.get("status_code"),
                data.get("status_message"),
            )
            return None
        return data
    except requests.RequestException as exc:
        logger.warning("DataForSEO request failed [%s]: %s", endpoint, exc)
        return None
    except (ValueError, KeyError) as exc:
        logger.warning("DataForSEO JSON parse error [%s]: %s", endpoint, exc)
        return None


def _extract_result(data: Optional[dict]) -> Optional[dict]:
    """Pull the first task result dict from a DataForSEO response envelope.

    Returns None when the task itself reports an error or data is None.
    """
    try:
        if not data:
            return None
        tasks = data.get("tasks", [])
        if not tasks:
            return None
        task = tasks[0]
        if task.get("status_code") != 20000:
            logger.warning(
                "DataForSEO task error %s: %s",
                task.get("status_code"),
                task.get("status_message"),
            )
            return None
        result = task.get("result") or []
        return result[0] if result else None
    except (IndexError, TypeError):
        return None


def _safe_int(val, default: int = 0) -> int:
    """Coerce value to int; return default on failure.

    Handles float strings like '3.7' by converting via float first.
    """
    if val is None:
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _safe_float(val, default: float = 0.0) -> float:
    """Coerce value to float; return default on failure."""
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


# -------------------------------------------------------------------------
# Public API Functions
# -------------------------------------------------------------------------


def domain_rank_overview(domain: str, creds: tuple) -> Optional[dict]:
    """Fetch domain rank overview: organic traffic estimate and keyword count.

    Endpoint: POST /v3/dataforseo_labs/google/domain_rank_overview/live

    Args:
        domain: Target domain (e.g. 'example.com').
        creds: (login, password) tuple.

    Returns:
        Dict with organic_traffic, organic_keywords, domain_rank or None.
    """
    payload = [{
        "target": domain,
        "language_code": DEFAULT_LANGUAGE_CODE,
        "location_code": DEFAULT_LOCATION_CODE,
    }]
    data = _api_post(
        "/v3/dataforseo_labs/google/domain_rank_overview/live", payload, creds
    )
    if not data:
        return None

    result = _extract_result(data)
    if not result:
        return None

    # domain_rank_overview returns metrics directly on result[0], no items list
    organic = (result.get("metrics") or {}).get("organic") or {}
    etv = _safe_int(organic.get("etv"))
    count = _safe_int(organic.get("count"))

    if etv <= 0 and count <= 0:
        return None

    return {
        "organic_traffic": etv,
        "organic_keywords": count,
    }


def ranked_keywords(
    domain: str, creds: tuple, limit: int = DEFAULT_KEYWORD_LIMIT
) -> Optional[list]:
    """Fetch top organic keyword rankings for a domain.

    Endpoint: POST /v3/dataforseo_labs/google/ranked_keywords/live

    Args:
        domain: Target domain (e.g. 'example.com').
        creds: (login, password) tuple.
        limit: Maximum keywords to return (default: 50).

    Returns:
        List of keyword dicts or None if unavailable.
        Each dict: {keyword, position, search_volume, cpc, url, traffic_percent}
    """
    payload = [{
        "target": domain,
        "language_code": DEFAULT_LANGUAGE_CODE,
        "location_code": DEFAULT_LOCATION_CODE,
        "limit": limit,
        "order_by": ["keyword_data.keyword_info.search_volume,desc"],
    }]
    data = _api_post(
        "/v3/dataforseo_labs/google/ranked_keywords/live", payload, creds
    )
    if not data:
        return None

    result = _extract_result(data)
    if not result:
        return None

    items = result.get("items") or []
    if not items:
        return None

    keywords = []
    for item in items:
        kw_data = item.get("keyword_data") or {}
        kw_info = kw_data.get("keyword_info") or {}
        serp_item = (item.get("ranked_serp_element") or {}).get("serp_item") or {}

        keyword = kw_data.get("keyword", "")
        if not keyword:
            continue

        keywords.append({
            "keyword": keyword,
            "position": _safe_int(serp_item.get("rank_absolute")),
            "search_volume": _safe_int(kw_info.get("search_volume")),
            "cpc": _safe_float(kw_info.get("cpc")),
            "url": serp_item.get("url", "") or "",
            "traffic_percent": 0.0,  # Not available per-keyword from this endpoint
        })

    return keywords if keywords else None


def backlink_summary(domain: str, creds: tuple) -> Optional[dict]:
    """Fetch backlink profile: total backlinks, referring domains, and domain rank.

    Endpoint: POST /v3/backlinks/summary/live

    DataForSEO's domain 'rank' (0-100) is used as the authority score proxy.
    Top anchors are not available from this endpoint alone; top_anchors is empty.

    Args:
        domain: Target domain (e.g. 'example.com').
        creds: (login, password) tuple.

    Returns:
        Dict with total_backlinks, referring_domains, authority_score, top_anchors
        or None if unavailable.
    """
    payload = [{
        "target": domain,
        "target_type": "domain",
        "include_subdomains": True,
    }]
    data = _api_post("/v3/backlinks/summary/live", payload, creds)
    if not data:
        return None

    result = _extract_result(data)
    if not result:
        return None

    total_bl = _safe_int(result.get("backlinks"))
    referring_domains = _safe_int(result.get("referring_domains"))
    # DataForSEO 'rank' is a 0-100 authority-style metric
    authority_score = _safe_int(result.get("rank"))

    if total_bl <= 0 and referring_domains <= 0:
        return None

    return {
        "total_backlinks": total_bl,
        "referring_domains": referring_domains,
        "authority_score": authority_score,
        "top_anchors": [],  # Requires separate /v3/backlinks/anchors/live call
    }


def competitors_domain(
    domain: str, creds: tuple, limit: int = DEFAULT_COMPETITOR_LIMIT
) -> Optional[list]:
    """Fetch domains competing for the same organic keywords.

    Endpoint: POST /v3/dataforseo_labs/google/competitors_domain/live

    Args:
        domain: Target domain (e.g. 'example.com').
        creds: (login, password) tuple.
        limit: Maximum competitors to return (default: 10).

    Returns:
        List of competitor dicts or None if unavailable.
        Each dict: {domain, common_keywords, organic_traffic, authority_score,
                    referring_domains}
    """
    payload = [{
        "target": domain,
        "language_code": DEFAULT_LANGUAGE_CODE,
        "location_code": DEFAULT_LOCATION_CODE,
        "limit": limit,
        "order_by": ["intersections,desc"],
    }]
    data = _api_post(
        "/v3/dataforseo_labs/google/competitors_domain/live", payload, creds
    )
    if not data:
        return None

    result = _extract_result(data)
    if not result:
        return None

    items = result.get("items") or []
    if not items:
        return None

    competitors = []
    for item in items:
        comp_domain = item.get("domain", "")
        if not comp_domain:
            continue

        # Use full_domain_metrics when available, else metrics
        full = (item.get("full_domain_metrics") or item.get("metrics") or {})
        organic = full.get("organic") or {}

        competitors.append({
            "domain": comp_domain,
            "common_keywords": _safe_int(item.get("intersections")),
            "organic_traffic": _safe_int(organic.get("etv")),
            # authority_score and referring_domains not available from this endpoint
            "authority_score": 0,
            "referring_domains": 0,
        })

    return competitors if competitors else None


# -------------------------------------------------------------------------
# Pipeline Enrichment
# -------------------------------------------------------------------------


def enrich_with_dataforseo(
    config: dict,
    keyword_limit: int = DEFAULT_KEYWORD_LIMIT,
    competitor_limit: int = DEFAULT_COMPETITOR_LIMIT,
) -> dict:
    """Enrich an intake config with DataForSEO data.

    Follows the same enrichment contract as enrich_with_semrush:
    additive only, graceful failure, returns config unchanged on error.

    Writes to config["semrush_enrichment"] using the flat dict format that
    bundle_assembler.py expects (via the {"data": bundle} wrapper in
    assemble_from_sources). Also writes nested overview/backlinks keys for
    manifest reading compatibility in run_audit_from_scrape.py.

    Args:
        config: Intake config dict (from scraper or saved crawl config).
        keyword_limit: Max keywords to fetch (default: 50).
        competitor_limit: Max competitors to fetch (default: 10).

    Returns:
        Config dict with DataForSEO enrichment added under "semrush_enrichment"
        (or unchanged on failure / missing credentials).
    """
    creds = _get_credentials()
    if not creds:
        logger.info("DataForSEO: no credentials, skipping enrichment")
        return config

    domain = config.get("domain", "")
    if not domain:
        logger.warning("DataForSEO: no domain in config, skipping")
        return config

    logger.info("DataForSEO: fetching data for %s", domain)

    try:
        overview = domain_rank_overview(domain, creds)
        time.sleep(DEFAULT_DELAY)
        kw_list = ranked_keywords(domain, creds, limit=keyword_limit)
        time.sleep(DEFAULT_DELAY)
        backlinks = backlink_summary(domain, creds)
        time.sleep(DEFAULT_DELAY)
        competitors = competitors_domain(domain, creds, limit=competitor_limit)

        if not any([overview, kw_list, backlinks, competitors]):
            logger.info("DataForSEO: no data returned for %s", domain)
            return config

        # ------------------------------------------------------------------
        # Build flat enrichment dict.
        #
        # bundle_assembler.assemble_from_sources wraps this as {"data": bundle}
        # then reads flat fields like data["authority_score"], data["keywords"],
        # data["organic_competitors"], etc.
        # ------------------------------------------------------------------
        enrichment: dict = {}

        if overview:
            enrichment["organic_traffic"] = overview["organic_traffic"]
            enrichment["organic_keywords"] = overview["organic_keywords"]
            enrichment["total_keywords"] = overview["organic_keywords"]

        if backlinks:
            enrichment["authority_score"] = backlinks["authority_score"]
            enrichment["referring_domains"] = backlinks["referring_domains"]
            enrichment["backlinks_total"] = backlinks["total_backlinks"]
            enrichment["top_anchors"] = backlinks["top_anchors"]

        if kw_list:
            enrichment["keywords"] = kw_list

        if competitors:
            enrichment["organic_competitors"] = competitors

        # keyword_gap must be an int (bundle_assembler._extract_keywords does
        # int(data.get("keyword_gap", 0))). DataForSEO competitors_domain does
        # not return per-keyword gap data — set to 0.
        enrichment["keyword_gap"] = 0

        # ------------------------------------------------------------------
        # Also include nested format for manifest reading compatibility.
        # run_audit_from_scrape.py reads semrush.get("overview"),
        # semrush.get("backlinks"), semrush.get("keywords") etc.
        # ------------------------------------------------------------------
        if overview or backlinks:
            enrichment["overview"] = {
                "authority_score": enrichment.get("authority_score"),
                "organic_traffic": enrichment.get("organic_traffic"),
                "organic_keywords": enrichment.get("organic_keywords"),
            }
        else:
            enrichment["overview"] = None

        if backlinks:
            enrichment["backlinks"] = {
                "total_backlinks": backlinks["total_backlinks"],
                "referring_domains": backlinks["referring_domains"],
                "authority_score": backlinks["authority_score"],
            }
        else:
            enrichment["backlinks"] = None

        enrichment["source"] = "dataforseo"
        enrichment["enrichment_available"] = True

        config["semrush_enrichment"] = enrichment

        # Summary for scrape_metadata (used by manifest)
        summary = {
            "has_overview": overview is not None,
            "keyword_count": len(kw_list) if kw_list else 0,
            "competitor_count": len(competitors) if competitors else 0,
            "has_backlinks": backlinks is not None,
            "authority_score": enrichment.get("authority_score"),
            "referring_domains": enrichment.get("referring_domains"),
        }
        config.setdefault("scrape_metadata", {})["dataforseo_summary"] = summary

        logger.info(
            "DataForSEO enrichment loaded: overview=%s, keywords=%d, "
            "competitors=%d, backlinks=%s",
            "yes" if overview else "no",
            len(kw_list) if kw_list else 0,
            len(competitors) if competitors else 0,
            "yes" if backlinks else "no",
        )

    except Exception as exc:
        logger.warning("DataForSEO enrichment failed for %s: %s", domain, exc)

    return config
