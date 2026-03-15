"""
serp_enricher.py

Optional SERP enrichment for SEO audit intake configs.

Uses SearXNG to gather competitive intelligence before audit generation:
- Indexed page estimates (site: query)
- Branded SERP presence (brand name query)
- Competitive landscape (service + location query)
- Review presence (domain + reviews query)

Zero LLM calls. All extraction is deterministic.
Additive only — never removes existing config fields.
Graceful failure — returns config unchanged on any error.
"""

import logging
import re
from urllib.parse import urlparse

import requests

from engine.llm.config import get_searxng_url
from engine._retry import http_retry
from engine.intake.serp_feature_detector import detect_serp_features

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Visibility signal patterns (Signals 1-2)
# GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
# -------------------------------------------------------------------------

_GBP_PATTERNS = [
    re.compile(r"maps\.google\.com", re.IGNORECASE),
    re.compile(r"google\.com/maps", re.IGNORECASE),
    re.compile(r"goo\.gl/maps", re.IGNORECASE),
    re.compile(r"g\.page/", re.IGNORECASE),
    re.compile(r"business\.google\.com", re.IGNORECASE),
]
_RATING_RE = re.compile(r"\b(\d(?:\.\d)?)\s*(?:stars?|/5|out\s+of\s+5)\b", re.IGNORECASE)
_REVIEW_COUNT_RE = re.compile(r"\b(\d+)\s*(?:Google\s+)?(?:reviews?|ratings?)\b", re.IGNORECASE)
_SERP_SOCIAL_DOMAINS = {
    "facebook.com": "facebook",
    "instagram.com": "instagram",
    "linkedin.com": "linkedin",
    "youtube.com": "youtube",
    "twitter.com": "twitter",
    "x.com": "twitter",
    "tiktok.com": "tiktok",
}
_DIRECTORY_DOMAINS = frozenset({
    "yelp.com", "bbb.org", "yellowpages.com", "tripadvisor.com",
    "angi.com", "houzz.com", "thumbtack.com", "homeadvisor.com",
    "bark.com", "expertise.com", "manta.com", "merchantcircle.com",
    "citysearch.com", "superpages.com",
})

# -------------------------------------------------------------------------
# Extraction Helpers
# -------------------------------------------------------------------------


def extract_domain(url: str) -> str:
    """Parse domain from URL, stripping www. prefix.

    Args:
        url: Full URL or domain string.

    Returns:
        Bare domain (e.g., 'example.com').
    """
    if not url:
        return ""

    # Add scheme if missing so urlparse works
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    domain = parsed.netloc or parsed.path.split("/")[0]
    domain = domain.lower().strip()

    if domain.startswith("www."):
        domain = domain[4:]

    return domain


def extract_business_name(config: dict) -> str:
    """Extract business name from config.

    Strategy: homepage title split on ' | ' or ' - ', fallback to domain.

    Args:
        config: Audit intake config dict.

    Returns:
        Best-guess business name string.
    """
    page_samples = config.get("observed_inputs", {}).get("page_samples", [])

    # Find homepage title
    for page in page_samples:
        if not isinstance(page, dict):
            continue
        url = page.get("url", "")
        if url in ("/", "", "/#"):
            title = page.get("title", "")
            if title:
                # Split on common separators
                for sep in [" | ", " - ", " — ", " – "]:
                    if sep in title:
                        return title.split(sep)[0].strip()
                return title.strip()

    # Fallback: humanize domain
    domain = config.get("domain", "")
    if domain:
        name = domain.split(".")[0]
        return name.replace("-", " ").replace("_", " ").title()

    return ""


def extract_primary_service(config: dict) -> str:
    """Extract primary service/product from config.

    Strategy: homepage H1 text, fallback to homepage title.

    Args:
        config: Audit intake config dict.

    Returns:
        Primary service description, or empty string.
    """
    page_samples = config.get("observed_inputs", {}).get("page_samples", [])

    for page in page_samples:
        if not isinstance(page, dict):
            continue
        url = page.get("url", "")
        if url in ("/", "", "/#"):
            h1 = page.get("h1", "")
            if h1 and isinstance(h1, str) and len(h1.strip()) > 3:
                return h1.strip()
            title = page.get("title", "")
            if title:
                for sep in [" | ", " - ", " — ", " – "]:
                    if sep in title:
                        return title.split(sep)[0].strip()
                return title.strip()

    return ""


def extract_location(config: dict) -> str:
    """Extract location from client_assumptions via pattern matching.

    Looks for common city/state patterns in known_constraints and intake_notes.

    Args:
        config: Audit intake config dict.

    Returns:
        Location string (e.g., 'Austin TX'), or empty string.
    """
    client = config.get("client_assumptions", {})
    if not isinstance(client, dict):
        return ""

    # Gather all text to scan
    texts = []
    constraints = client.get("known_constraints", [])
    if isinstance(constraints, list):
        texts.extend(str(c) for c in constraints)
    notes = client.get("intake_notes", "")
    if isinstance(notes, str):
        texts.append(notes)

    combined = " ".join(texts)

    # US state abbreviations
    state_pattern = re.compile(
        r'\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?),?\s*'
        r'(AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|'
        r'MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|'
        r'SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)\b'
    )

    match = state_pattern.search(combined)
    if match:
        return f"{match.group(1)} {match.group(2)}"

    return ""


# -------------------------------------------------------------------------
# SearXNG Query
# -------------------------------------------------------------------------


def _query_searxng(query: str, searxng_url: str, timeout: int = 10) -> dict:
    """Execute a SearXNG search query.

    Args:
        query: Search query string.
        searxng_url: Base URL of SearXNG instance.
        timeout: Request timeout in seconds.

    Returns:
        Raw SearXNG response dict, or empty dict on failure.
    """
    if not query or not searxng_url:
        return {}

    @http_retry
    def _get() -> dict:
        resp = requests.get(
            f"{searxng_url.rstrip('/')}/search",
            params={"q": query, "format": "json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    try:
        return _get()
    except Exception as e:
        logger.warning(f"SearXNG query failed for '{query}': {type(e).__name__}: {e}")
        return {}


# -------------------------------------------------------------------------
# Result Parsers
# -------------------------------------------------------------------------


def _extract_competitors(results: list, target_domain: str, max_count: int = 5) -> list:
    """Extract competitor domains with SERP context from search results.

    Args:
        results: List of SearXNG result dicts.
        target_domain: Domain to exclude from competitors.
        max_count: Maximum competitors to return.

    Returns:
        List of competitor dicts with 'domain', 'title', 'snippet' keys.
        Legacy callers that expect plain strings should use
        ``[c["domain"] if isinstance(c, dict) else c for c in competitors]``.
    """
    if not results or not isinstance(results, list):
        return []

    target_normalized = extract_domain(target_domain)
    seen = set()
    competitors = []

    for result in results:
        if not isinstance(result, dict):
            continue
        url = result.get("url", "")
        domain = extract_domain(url)

        if not domain or domain == target_normalized:
            continue

        # Skip common non-competitor domains
        skip_domains = {
            "google.com", "youtube.com", "facebook.com", "twitter.com",
            "linkedin.com", "instagram.com", "pinterest.com", "reddit.com",
            "wikipedia.org", "yelp.com", "bbb.org", "mapquest.com",
        }
        if domain in skip_domains:
            continue

        if domain not in seen:
            seen.add(domain)
            entry = {
                "domain": domain,
                "title": (result.get("title") or "").strip(),
                "snippet": (result.get("content") or "").strip(),
            }
            competitors.append(entry)

        if len(competitors) >= max_count:
            break

    return competitors


def _check_branded_presence(results: list, target_domain: str) -> tuple:
    """Check if target domain appears in search results.

    Args:
        results: List of SearXNG result dicts.
        target_domain: Domain to look for.

    Returns:
        Tuple of (present: bool, position: int|None).
        Position is 1-indexed, None if not found.
    """
    if not results or not isinstance(results, list):
        return False, None

    target_normalized = extract_domain(target_domain)

    for i, result in enumerate(results):
        if not isinstance(result, dict):
            continue
        url = result.get("url", "")
        domain = extract_domain(url)
        if domain == target_normalized:
            return True, i + 1

    return False, None


def _parse_result_count(raw_response: dict) -> int:
    """Parse estimated result count from SearXNG response.

    Args:
        raw_response: Raw SearXNG JSON response.

    Returns:
        Estimated result count, or 0 if unavailable.
    """
    if not isinstance(raw_response, dict):
        return 0

    count = raw_response.get("number_of_results", 0)
    if isinstance(count, (int, float)):
        return int(count)

    if isinstance(count, str):
        # Parse numeric strings like "1,234"
        cleaned = count.replace(",", "").strip()
        try:
            return int(float(cleaned))
        except (ValueError, TypeError):
            return 0

    return 0


# -------------------------------------------------------------------------
# Visibility Signal Detectors (Signals 1-2)
# GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
# -------------------------------------------------------------------------


def _detect_gbp_presence(brand_results: list) -> dict:
    """Detect Google Business Profile signals from branded SERP results.

    Looks for Google Maps URLs, ratings, and review counts in snippets.
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        brand_results: SearXNG result list from branded query.

    Returns:
        local_trust dict with gbp_detected, rating, review_count, recent_reviews.
    """
    gbp_detected = False
    rating = None
    review_count = None

    for result in brand_results[:10]:
        if not isinstance(result, dict):
            continue
        url = result.get("url", "") or ""
        content = result.get("content", "") or ""
        title = result.get("title", "") or ""
        combined = f"{url} {title} {content}"

        for pat in _GBP_PATTERNS:
            if pat.search(combined):
                gbp_detected = True
                break

        if rating is None:
            m = _RATING_RE.search(content)
            if m:
                try:
                    rating = float(m.group(1))
                    gbp_detected = True
                except (ValueError, IndexError):
                    pass

        if review_count is None:
            m = _REVIEW_COUNT_RE.search(content)
            if m:
                try:
                    review_count = int(m.group(1))
                    gbp_detected = True
                except (ValueError, IndexError):
                    pass

    return {
        "gbp_detected": gbp_detected,
        "rating": rating,
        "review_count": review_count,
        "recent_reviews": None,  # Requires API — not available from SERP scraping
    }


def _analyze_brand_serp_ownership(
    brand_results: list,
    target_domain: str,
    branded_present: bool,
    branded_position: "int | None",
) -> dict:
    """Analyze brand SERP ownership from branded query results.

    Detects: position 1 ownership, knowledge panel, social profiles in SERP,
    and whether directory listings dominate the brand query.
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        brand_results: SearXNG result list from branded query.
        target_domain: The site's domain.
        branded_present: Whether target ranked in branded results.
        branded_position: 1-indexed position of target, or None.

    Returns:
        brand_serp dict with owns_position_1, knowledge_panel,
        social_profiles_found, directory_dominated.
    """
    owns_position_1 = branded_present and branded_position == 1
    knowledge_panel = False
    social_profiles: list = []
    directory_dominated = False

    if not brand_results:
        return {
            "owns_position_1": owns_position_1,
            "knowledge_panel": knowledge_panel,
            "social_profiles_found": social_profiles,
            "directory_dominated": directory_dominated,
        }

    # Knowledge panel: Wikipedia or Wikidata in top 3
    for result in brand_results[:3]:
        if not isinstance(result, dict):
            continue
        domain = extract_domain(result.get("url", ""))
        if domain in ("wikipedia.org", "wikidata.org"):
            knowledge_panel = True
            break

    # Social profiles appearing in top 10 branded results
    seen_social: set = set()
    for result in brand_results[:10]:
        if not isinstance(result, dict):
            continue
        domain = extract_domain(result.get("url", ""))
        if domain in _SERP_SOCIAL_DOMAINS and domain not in seen_social:
            seen_social.add(domain)
            social_profiles.append(_SERP_SOCIAL_DOMAINS[domain])

    # Directory dominated: 3+ of the non-target top-5 results are directory sites
    non_target = [
        r for r in brand_results[:7]
        if isinstance(r, dict)
        and extract_domain(r.get("url", "")) != extract_domain(target_domain)
    ][:5]
    dir_count = sum(
        1 for r in non_target
        if extract_domain(r.get("url", "")) in _DIRECTORY_DOMAINS
    )
    directory_dominated = dir_count >= 3

    return {
        "owns_position_1": owns_position_1,
        "knowledge_panel": knowledge_panel,
        "social_profiles_found": social_profiles,
        "directory_dominated": directory_dominated,
    }


# -------------------------------------------------------------------------
# Main Enrichment
# -------------------------------------------------------------------------


def enrich_intake_with_serp(config: dict) -> dict:
    """Enrich an audit intake config with SearXNG SERP data.

    Runs up to 4 queries:
    1. site:{domain} — indexed pages estimate
    2. "{business_name}" — branded presence
    3. {service} {location} — competitive landscape
    4. {domain} reviews — review presence

    Additive only: never removes existing config fields.
    Graceful failure: returns config unchanged on errors.

    Args:
        config: Audit intake config dict.

    Returns:
        Config dict with serp_evidence and enriched estimated_inputs.
    """
    if not isinstance(config, dict):
        return config

    domain = config.get("domain", "")
    if not domain:
        return config

    searxng_url = get_searxng_url()
    if not searxng_url:
        return config

    business_name = extract_business_name(config)
    primary_service = extract_primary_service(config)
    location = extract_location(config)

    serp_evidence = {
        "source": "searxng",
        "searxng_url": searxng_url,
        "queries": {},
    }

    # Ensure estimated_inputs exists
    if "estimated_inputs" not in config:
        config["estimated_inputs"] = {}

    # Track raw responses for SERP feature detection later
    _raw_responses = {}

    # Query 1: site:{domain} — indexed pages
    site_query = f"site:{domain}"
    site_response = _query_searxng(site_query, searxng_url)
    site_results = site_response.get("results", [])
    indexed_estimate = _parse_result_count(site_response)

    serp_evidence["queries"]["site_index"] = {
        "query": site_query,
        "result_count": indexed_estimate,
        "top_results": len(site_results),
    }

    if indexed_estimate > 0:
        config["estimated_inputs"]["indexed_pages_estimate"] = indexed_estimate

    # Query 2: "{business_name}" — branded presence + GBP/brand SERP signals
    brand_results: list = []
    branded_present = False
    branded_position = None

    if business_name:
        brand_query = f'"{business_name}"'
        brand_response = _query_searxng(brand_query, searxng_url)
        brand_results = brand_response.get("results", [])
        branded_present, branded_position = _check_branded_presence(
            brand_results, domain
        )

        serp_evidence["queries"]["branded"] = {
            "query": brand_query,
            "result_count": _parse_result_count(brand_response),
            "target_present": branded_present,
            "target_position": branded_position,
        }

    config["estimated_inputs"]["branded_serp_presence"] = branded_present
    if business_name:
        _raw_responses["branded"] = brand_response

    # Signal 1: Google Business Profile detection from branded SERP results
    # Signal 2: Brand SERP ownership analysis
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    config["local_trust"] = _detect_gbp_presence(brand_results)
    config["brand_serp"] = _analyze_brand_serp_ownership(
        brand_results, domain, branded_present, branded_position
    )
    logger.info(
        "[serp] GBP detected=%s | owns_position_1=%s | social_profiles=%s",
        config["local_trust"]["gbp_detected"],
        config["brand_serp"]["owns_position_1"],
        config["brand_serp"]["social_profiles_found"],
    )

    # Query 3: {service} {location} — competitive landscape
    serp_competitors = []
    if primary_service:
        parts = [primary_service]
        if location:
            parts.append(location)
        competitive_query = " ".join(parts)

        competitive_response = _query_searxng(competitive_query, searxng_url)
        competitive_results = competitive_response.get("results", [])
        serp_competitors = _extract_competitors(competitive_results, domain)

        serp_evidence["queries"]["competitive"] = {
            "query": competitive_query,
            "result_count": _parse_result_count(competitive_response),
            "competitors_found": len(serp_competitors),
            "competitors": serp_competitors,
        }

    if primary_service:
        _raw_responses["competitive"] = competitive_response

    # estimated_inputs stores plain domain strings for config serialization
    config["estimated_inputs"]["serp_competitors"] = [
        c["domain"] if isinstance(c, dict) else c for c in serp_competitors
    ]

    # Query 4: {domain} reviews
    review_query = f"{domain} reviews"
    review_response = _query_searxng(review_query, searxng_url)
    review_results = review_response.get("results", [])
    review_present, review_position = _check_branded_presence(
        review_results, domain
    )

    serp_evidence["queries"]["reviews"] = {
        "query": review_query,
        "result_count": _parse_result_count(review_response),
        "target_present": review_present,
        "target_position": review_position,
    }

    # Update traffic source if it was assumed
    if config["estimated_inputs"].get("traffic_source") == "assumed":
        if indexed_estimate > 0 or branded_present:
            config["estimated_inputs"]["traffic_source"] = "searxng"

    # SERP feature detection on the richest available query response.
    # Prefer competitive (most SERP features), fall back to branded.
    try:
        feature_response = (
            _raw_responses.get("competitive")
            or _raw_responses.get("branded")
        )
        if feature_response:
            serp_features = detect_serp_features(feature_response, domain)
            serp_evidence["serp_features"] = serp_features
    except Exception as e:
        logger.warning(f"SERP feature detection failed: {type(e).__name__}: {e}")

    # Attach serp_evidence to config
    config["serp_evidence"] = serp_evidence

    return config
