"""
land_dev_intake.py - Adapter to convert Pete's scraper data into engine crawl config.

Pete's scraper produces structured data about property/construction sites.
This adapter converts that format into the dict format that the engine's
run_audit pipeline expects as a crawl config.

Input format (Pete's scraper output):
{
    "domain": "example-construction.com",
    "business_name": "Example Construction LLC",
    "business_type": "civil_engineering",   # e.g. civil_engineering, general_contractor, excavation
    "source": "pete_scraper",
    "location": "Austin, TX",               # optional
    "phone": "512-555-0100",                # optional
    "pages": [
        {"url": "/", "title": "Home", "content": "Full page text..."},
        {"url": "/services", "title": "Services", "content": "..."},
    ],
    "meta": {                               # optional enrichment Pete has already gathered
        "google_rating": 4.5,
        "review_count": 23,
        "years_in_business": 12
    }
}

Output format (engine crawl config):
{
    "domain": "example-construction.com",
    "business_name": "Example Construction LLC",
    "business_type": "civil_engineering",
    "paid": False,
    "homepage_url": "https://example-construction.com",
    "page_samples": [...],   # converted pages
    "scrape_metadata": {...},
    "pete_meta": {...}       # pass-through of Pete's metadata
}
"""

from __future__ import annotations
from typing import Any


def convert_land_dev_data(pete_data: dict[str, Any]) -> dict[str, Any]:
    """
    Convert Pete's scraper output into an engine crawl config.

    Args:
        pete_data: Dict from Pete's scraper (see module docstring for format).

    Returns:
        Crawl config dict compatible with engine.intake.run_audit_from_scrape.

    Raises:
        ValueError: If required fields (domain, pages) are missing.
    """
    # --- Validate required fields ---
    domain = pete_data.get("domain", "").strip()
    if not domain:
        raise ValueError("pete_data must include 'domain'")

    pages = pete_data.get("pages", [])
    if not pages:
        raise ValueError("pete_data must include at least one page in 'pages'")

    # --- Build base URL ---
    # TODO: Pete's scraper may provide the full URL directly; adjust if needed
    homepage_url = pete_data.get("homepage_url") or f"https://{domain}"

    # --- Convert page samples ---
    # TODO: Map Pete's page fields to engine's expected page_samples format.
    # Engine expects: [{"url": full_url, "title": str, "meta_description": str,
    #                   "h1": str, "body_text": str, "word_count": int,
    #                   "status_code": int, "internal_links": [...]}]
    page_samples = []
    for page in pages:
        url = page.get("url", "")
        # Normalize relative URLs to absolute
        if url.startswith("/"):
            url = homepage_url.rstrip("/") + url
        elif not url.startswith("http"):
            url = homepage_url.rstrip("/") + "/" + url.lstrip("/")

        page_samples.append({
            "url": url,
            "title": page.get("title", ""),
            "meta_description": page.get("meta_description", ""),
            # TODO: Pete may store H1 separately or it may need to be extracted from content
            "h1": page.get("h1", page.get("title", "")),
            "body_text": page.get("content", page.get("body_text", "")),
            "word_count": len(page.get("content", page.get("body_text", "")).split()),
            "status_code": page.get("status_code", 200),
            "internal_links": page.get("internal_links", []),
            # TODO: Map any additional fields Pete provides
        })

    # --- Build crawl config ---
    crawl_config = {
        "domain": domain,
        "business_name": pete_data.get("business_name", ""),
        # TODO: Map Pete's business_type codes to engine's expected taxonomy
        "business_type": _map_business_type(pete_data.get("business_type", "")),
        "paid": pete_data.get("paid", False),
        "homepage_url": homepage_url,
        "page_samples": page_samples,
        "scrape_metadata": {
            "source": pete_data.get("source", "pete_scraper"),
            "total_pages_crawled": len(pages),
            "possible_bot_blocking": False,
            "possible_js_rendering": False,
            "rendering_signals": [],
            "scraper_limitations": [],
            # TODO: Add any scraper health signals Pete provides
        },
        # Pass Pete's extra metadata through unchanged
        "pete_meta": pete_data.get("meta", {}),
    }

    # --- Optional enrichment fields Pete may provide ---
    if pete_data.get("location"):
        crawl_config["location"] = pete_data["location"]

    if pete_data.get("phone"):
        crawl_config["phone"] = pete_data["phone"]

    # TODO: If Pete has competitor data, map it to the enrichment_bundle format

    return crawl_config


def _map_business_type(pete_type: str) -> str:
    """
    Map Pete's business_type codes to engine taxonomy.

    TODO: Expand this mapping as Pete's scraper taxonomy becomes clear.
    """
    _type_map = {
        # Pete's codes → engine codes
        "civil_engineering": "civil_engineering",
        "general_contractor": "general_contractor",
        "excavation": "excavation",
        "land_clearing": "land_clearing",
        "grading": "grading",
        "utilities": "utilities",
        "paving": "paving",
        "landscaping": "landscaping",
        # TODO: Add more mappings from Pete's taxonomy
    }
    return _type_map.get(pete_type, pete_type or "general_contractor")
