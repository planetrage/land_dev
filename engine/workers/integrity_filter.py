"""
Post-LLM integrity filter for SEO audit outputs.

Deterministic enforcement layer that strips or rewrites unsupported claims
before they reach the renderer. Runs AFTER the consistency validator (detection)
and AFTER all 4 LLM parse calls.

Three filters run in sequence:
1. Schema contradiction filter — strips schema recommendations when evidence shows >=80% coverage
2. Numeric claim validator — rewrites fabricated numbers not present in evidence
3. Free-text URL validator — annotates fabricated URLs found in LLM output text

Each filter action reduces decision confidence via the penalty calculator.
"""
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# =============================================================================
# Filter 1: Schema Contradiction Filter
# =============================================================================

SCHEMA_PATTERNS = [
    re.compile(r'implement\s+schema', re.IGNORECASE),
    re.compile(r'add\s+schema\s+markup', re.IGNORECASE),
    re.compile(r'missing\s+structured\s+data', re.IGNORECASE),
    re.compile(r'add\s+structured\s+data', re.IGNORECASE),
    re.compile(r'implement\s+structured\s+data', re.IGNORECASE),
    re.compile(r'schema\s+markup\s+(?:is\s+)?(?:not|missing|absent|needed|required)', re.IGNORECASE),
    re.compile(r'no\s+schema', re.IGNORECASE),
    re.compile(r'lacks?\s+schema', re.IGNORECASE),
    re.compile(r'without\s+schema', re.IGNORECASE),
]


def _text_matches_schema_pattern(text: str) -> bool:
    """Check if text contains schema recommendation patterns."""
    return any(p.search(text) for p in SCHEMA_PATTERNS)


def _item_text(item: dict, fields: list) -> str:
    """Concatenate text fields from a dict for pattern scanning."""
    parts = []
    for f in fields:
        val = item.get(f, "")
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            parts.extend(str(v) for v in val)
    return " ".join(parts)


def filter_schema_contradictions(
    issues: list,
    opportunities: list,
    recommendations: dict,
    crawl_pages: list,
) -> dict:
    """
    Strip schema-related recommendations when evidence shows >=80% coverage.

    Returns:
        {active: bool, stripped: list[str], issues: list, opportunities: list, recommendations: dict}
    """
    total = len(crawl_pages)
    if total == 0:
        return {"active": False, "stripped": [], "issues": issues,
                "opportunities": opportunities, "recommendations": recommendations}

    has_schema_count = sum(1 for p in crawl_pages if p.get("has_schema"))
    coverage = has_schema_count / total

    if coverage < 0.80:
        return {"active": False, "stripped": [], "issues": issues,
                "opportunities": opportunities, "recommendations": recommendations}

    stripped = []

    # Filter issues
    filtered_issues = []
    for issue in issues:
        text = _item_text(issue, ["impact", "explanation", "fix_guidance", "category"])
        evidence_text = " ".join(issue.get("evidence", []))
        combined = f"{text} {evidence_text}"
        if _text_matches_schema_pattern(combined):
            stripped.append(f"issue: {issue.get('impact', '?')[:80]}")
        else:
            filtered_issues.append(issue)

    # Filter opportunities
    filtered_opps = []
    for opp in opportunities:
        text = _item_text(opp, ["description", "type"])
        if _text_matches_schema_pattern(text):
            stripped.append(f"opportunity: {opp.get('description', '?')[:80]}")
        else:
            filtered_opps.append(opp)

    # Filter recommendation plan items
    filtered_recs = _filter_rec_items(recommendations, stripped)

    return {
        "active": True,
        "stripped": stripped,
        "issues": filtered_issues,
        "opportunities": filtered_opps,
        "recommendations": filtered_recs,
    }


def _filter_rec_items(recommendations: dict, stripped: list) -> dict:
    """Remove schema-related items from recommendation plan lists."""
    recs = recommendations.copy()

    # Filter prioritization lists
    prio = recs.get("prioritization", {})
    if isinstance(prio, dict):
        new_prio = {}
        for key, items in prio.items():
            if isinstance(items, list):
                filtered = []
                for item in items:
                    text = str(item) if not isinstance(item, dict) else item.get("action", "")
                    if _text_matches_schema_pattern(text):
                        stripped.append(f"prioritization.{key}: {str(text)[:80]}")
                    else:
                        filtered.append(item)
                new_prio[key] = filtered
            else:
                new_prio[key] = items
        recs["prioritization"] = new_prio

    # Filter recommendation plan lists
    inner_recs = recs.get("recommendations", {})
    if isinstance(inner_recs, dict):
        new_inner = {}
        for key, items in inner_recs.items():
            if isinstance(items, list):
                filtered = []
                for item in items:
                    text = str(item)
                    if _text_matches_schema_pattern(text):
                        stripped.append(f"recommendations.{key}: {text[:80]}")
                    else:
                        filtered.append(item)
                new_inner[key] = filtered
            else:
                new_inner[key] = items
        recs["recommendations"] = new_inner

    return recs


# =============================================================================
# Filter 2: Numeric Claim Validator
# =============================================================================

# Patterns matching source/current-state numeric claims (NOT targets)
NUMERIC_CLAIM_PATTERNS = [
    # Word count claims: "from 76 words", "currently has 76 words", "only 76 words"
    (re.compile(r'from\s+(\d{1,6})\s+words', re.IGNORECASE), "word_count",
     lambda m: f"from its current content"),
    (re.compile(r'currently\s+has\s+(\d{1,6})\s+words', re.IGNORECASE), "word_count",
     lambda m: f"currently has limited content"),
    (re.compile(r'only\s+(\d{1,6})\s+words', re.IGNORECASE), "word_count",
     lambda m: f"limited content"),
    (re.compile(r'has\s+(\d{1,6})\s+words', re.IGNORECASE), "word_count",
     lambda m: f"has limited content"),
    # Ranking claims
    (re.compile(r'ranking\s+at\s+position\s+(\d{1,4})', re.IGNORECASE), "ranking",
     lambda m: "current ranking position"),
    # Traffic claims
    (re.compile(r'(\d{1,3}(?:,\d{3})*)\s+monthly\s+(?:visits?|visitors?|sessions?)', re.IGNORECASE), "traffic",
     lambda m: "current monthly visits"),
    # Bounce rate
    (re.compile(r'bounce\s+rate\s+of\s+(\d{1,3}(?:\.\d+)?)%', re.IGNORECASE), "bounce",
     lambda m: "current bounce rate"),
    # Conversion rate
    (re.compile(r'conversion\s+rate\s+of\s+(\d{1,3}(?:\.\d+)?)%', re.IGNORECASE), "conversion",
     lambda m: "current conversion rate"),
]


def _build_evidence_numbers(crawl_pages: list) -> set:
    """Build set of known numbers from crawl evidence."""
    numbers = set()
    total = len(crawl_pages)

    for page in crawl_pages:
        wc = page.get("word_count", 0)
        if isinstance(wc, (int, float)):
            numbers.add(int(wc))
        rt = page.get("response_time_ms", 0)
        if isinstance(rt, (int, float)):
            numbers.add(int(rt))
        rc = page.get("response_code", 0)
        if isinstance(rc, (int, float)):
            numbers.add(int(rc))

    # Derived aggregate stats
    if total > 0:
        numbers.add(total)
        word_counts = [p.get("word_count", 0) for p in crawl_pages if isinstance(p.get("word_count", 0), (int, float))]
        if word_counts:
            numbers.add(int(sum(word_counts) / len(word_counts)))  # average

        # Percentage-based stats
        thin = sum(1 for p in crawl_pages if p.get("word_count", 0) < 300)
        missing_h1 = sum(1 for p in crawl_pages if not p.get("has_h1"))
        missing_meta = sum(1 for p in crawl_pages if not p.get("has_meta_description"))
        missing_schema = sum(1 for p in crawl_pages if not p.get("has_schema"))

        for count in [thin, missing_h1, missing_meta, missing_schema,
                      total - thin, total - missing_h1, total - missing_meta, total - missing_schema]:
            numbers.add(count)
            if total > 0:
                numbers.add(int(count * 100 / total))  # percentage

    return numbers


def _number_in_evidence(num: int, evidence_numbers: set, tolerance: float = 0.05) -> bool:
    """Check if a number exists in evidence, with ±tolerance for rounding."""
    if num in evidence_numbers:
        return True
    for known in evidence_numbers:
        if known == 0:
            continue
        if abs(num - known) / max(abs(known), 1) <= tolerance:
            return True
    return False


def _parse_claim_number(match_text: str) -> Optional[int]:
    """Parse a number from a regex match group, handling commas."""
    text = match_text.replace(",", "")
    try:
        return int(float(text))
    except (ValueError, TypeError):
        return None


def filter_numeric_claims(
    issues: list,
    opportunities: list,
    recommendations: dict,
    crawl_pages: list,
) -> dict:
    """
    Detect and rewrite fabricated numbers not present in evidence.

    Returns:
        {rewritten: list[str], issues: list, opportunities: list, recommendations: dict}
    """
    evidence_numbers = _build_evidence_numbers(crawl_pages)
    rewritten = []

    def rewrite_text(text: str) -> str:
        nonlocal rewritten
        if not isinstance(text, str):
            return text
        result = text
        for pattern, claim_type, replacement_fn in NUMERIC_CLAIM_PATTERNS:
            for match in pattern.finditer(result):
                num = _parse_claim_number(match.group(1))
                if num is not None and not _number_in_evidence(num, evidence_numbers):
                    original = match.group(0)
                    replacement = replacement_fn(match)
                    result = result.replace(original, replacement, 1)
                    rewritten.append(f"{claim_type}: '{original}' -> '{replacement}'")
        return result

    def rewrite_item(item: dict, fields: list) -> dict:
        for f in fields:
            val = item.get(f)
            if isinstance(val, str):
                item[f] = rewrite_text(val)
            elif isinstance(val, list):
                item[f] = [rewrite_text(v) if isinstance(v, str) else v for v in val]
        return item

    # Rewrite issues
    for issue in issues:
        rewrite_item(issue, ["impact", "explanation", "fix_guidance", "evidence"])

    # Rewrite opportunities
    for opp in opportunities:
        rewrite_item(opp, ["description"])

    # Rewrite recommendation plan items
    _rewrite_rec_items(recommendations, rewrite_text)

    return {
        "rewritten": rewritten,
        "issues": issues,
        "opportunities": opportunities,
        "recommendations": recommendations,
    }


def _rewrite_rec_items(recommendations: dict, rewrite_fn):
    """Apply rewrite function to all text items in recommendations."""
    prio = recommendations.get("prioritization", {})
    if isinstance(prio, dict):
        for key, items in prio.items():
            if isinstance(items, list):
                prio[key] = [
                    ({"action": rewrite_fn(item["action"])} if isinstance(item, dict) and "action" in item
                     else rewrite_fn(item) if isinstance(item, str) else item)
                    for item in items
                ]

    inner_recs = recommendations.get("recommendations", {})
    if isinstance(inner_recs, dict):
        for key, items in inner_recs.items():
            if isinstance(items, list):
                inner_recs[key] = [
                    rewrite_fn(item) if isinstance(item, str) else item
                    for item in items
                ]


# =============================================================================
# Filter 3: Free-Text URL Validator
# =============================================================================

# URL pattern: match paths like /services, /blog/post-name, /about-us
# - Negative lookbehind prevents mid-word matches (WAF/CDN, 403/404, example.com/)
# - Must start with lowercase letter after / (prevents /CDN, /404, /5xx)
# - No IGNORECASE — real URL paths are lowercase by convention
URL_PATTERN = re.compile(
    r'(?<![a-zA-Z0-9.])'           # not preceded by letter, digit, or dot
    r'(/[a-z][a-z0-9\-_]*'         # /lowercase-start segment
    r'(?:/[a-z0-9][a-z0-9\-_]*)*'  # optional additional path segments
    r'/?)'                          # optional trailing slash
)

# Single-word slugs that appear after "/" in LLM prose but are NOT site paths.
# These are generic English or technical words used in SEO audit text.
# Multi-segment paths and hyphenated slugs bypass this check entirely.
_NON_PATH_WORDS = frozenset({
    # Generic words from real audit false positives
    "value", "industry", "bot", "index", "quote", "help",
    "search", "type", "format", "source", "target",
    "image", "text", "content", "link", "page", "site",
    "file", "data", "code", "node", "path", "host",
    "root", "name", "info", "time", "mode", "or",
    "and", "the", "web", "app", "etc", "per", "all",
    # Technical terms that appear lowercase in audit text
    "cdn", "api", "ssl", "http", "https", "dns", "cms",
    "css", "js", "seo", "waf", "php", "html", "xml",
    "json", "smtp", "ftp", "ssh", "tcp", "udp", "url",
})


def _looks_like_real_path(url: str) -> bool:
    """
    Determine if a matched URL-like string is a genuine site path
    vs. a sentence fragment that happened to follow a '/'.

    Real paths: /services, /blog/post-name, /about-us, /contact
    Not paths: /value, /industry, /bot, /index, /quote, /help
    """
    stripped = url.strip("/")
    if not stripped:
        return False

    segments = stripped.split("/")

    # Multi-segment paths are almost always real: /blog/post-name
    if len(segments) >= 2:
        return True

    word = segments[0]

    # Very short single words (≤2 chars) are not paths
    if len(word) <= 2:
        return False

    # Contains dots — domain fragment, not a path
    if "." in word:
        return False

    # Contains a hyphen — almost always a real slug: /about-us, /managed-services
    if "-" in word:
        return True

    # Check against known non-path words
    if word.lower() in _NON_PATH_WORDS:
        return False

    return True


def _normalize_url(url: str) -> str:
    """Normalize URL for comparison: lowercase, strip trailing slash."""
    return url.strip().strip("/").lower()


def _url_is_known(url: str, known_urls: set, known_prefixes: set) -> bool:
    """Check if a URL exists in the known set, with trailing slash and prefix matching."""
    normalized = _normalize_url(url)
    if not normalized:
        return True  # empty path, skip

    if normalized in known_urls:
        return True

    # Check prefix match (e.g., /blog/ matches when /blog/post-1 exists)
    if any(k.startswith(normalized + "/") or k.startswith(normalized) for k in known_urls):
        return True

    # Check suffix match (e.g., /post-1 matches /blog/post-1)
    if any(k.endswith("/" + normalized) or k.endswith(normalized) for k in known_urls):
        return True

    return False


def filter_free_text_urls(
    issues: list,
    opportunities: list,
    recommendations: dict,
    known_urls: set,
) -> dict:
    """
    Record fabricated URLs found in LLM output text as structural corrections.

    Body text stays clean — no inline annotations. Fabricated URLs are recorded
    in a corrections list for the integrity summary.

    Returns:
        {annotated: list[str], corrections: list[dict], issues: list, opportunities: list, recommendations: dict}
    """
    if not known_urls:
        return {"annotated": [], "corrections": [], "issues": issues,
                "opportunities": opportunities, "recommendations": recommendations}

    annotated = []
    corrections = []

    # Build normalized known set
    normalized_known = set(_normalize_url(u) for u in known_urls if u)

    # Track current scan section for penalizable classification
    _current_section = {"value": "issues"}

    def scan_text(text: str) -> str:
        """Scan text for fabricated URLs — record but do not modify body text."""
        nonlocal annotated, corrections
        if not isinstance(text, str):
            return text
        for match in URL_PATTERN.finditer(text):
            url = match.group(1)
            # Skip sentence fragments that look like paths but aren't
            if not _looks_like_real_path(url):
                continue
            if not _url_is_known(url, normalized_known, normalized_known):
                if f"annotated: {url}" not in annotated:
                    annotated.append(f"annotated: {url}")
                    section = _current_section["value"]
                    penalizable = section == "issues"
                    corrections.append({
                        "original_text": url,
                        "corrected_text": url,
                        "reason": f"Proposed page {url} not found in crawl evidence",
                        "penalizable": penalizable,
                        "source": section,
                    })
        return text  # body text unchanged

    def scan_item(item: dict, fields: list) -> dict:
        for f in fields:
            val = item.get(f)
            if isinstance(val, str):
                scan_text(val)
            elif isinstance(val, list):
                for v in val:
                    if isinstance(v, str):
                        scan_text(v)
        return item

    # Scan issues (penalizable — false claims about existing pages)
    _current_section["value"] = "issues"
    for issue in issues:
        scan_item(issue, ["impact", "explanation", "fix_guidance", "evidence"])

    # Scan opportunities (not penalizable — proposed new pages are legitimate)
    _current_section["value"] = "opportunities"
    for opp in opportunities:
        scan_item(opp, ["description"])

    # Scan recommendation plan items (not penalizable — proposed new pages)
    _current_section["value"] = "recommendations"
    _scan_rec_items(recommendations, scan_text)

    return {
        "annotated": annotated,
        "corrections": corrections,
        "issues": issues,
        "opportunities": opportunities,
        "recommendations": recommendations,
    }


def _annotate_rec_items(recommendations: dict, annotate_fn):
    """Apply annotation function to all text items in recommendations."""
    prio = recommendations.get("prioritization", {})
    if isinstance(prio, dict):
        for key, items in prio.items():
            if isinstance(items, list):
                prio[key] = [
                    ({"action": annotate_fn(item["action"])} if isinstance(item, dict) and "action" in item
                     else annotate_fn(item) if isinstance(item, str) else item)
                    for item in items
                ]

    inner_recs = recommendations.get("recommendations", {})
    if isinstance(inner_recs, dict):
        for key, items in inner_recs.items():
            if isinstance(items, list):
                inner_recs[key] = [
                    annotate_fn(item) if isinstance(item, str) else item
                    for item in items
                ]


def _scan_rec_items(recommendations: dict, scan_fn):
    """Scan all text items in recommendations (read-only, no mutation)."""
    prio = recommendations.get("prioritization", {})
    if isinstance(prio, dict):
        for key, items in prio.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and "action" in item:
                        scan_fn(item["action"])
                    elif isinstance(item, str):
                        scan_fn(item)

    inner_recs = recommendations.get("recommendations", {})
    if isinstance(inner_recs, dict):
        for key, items in inner_recs.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str):
                        scan_fn(item)


# =============================================================================
# Confidence Penalty Calculator
# =============================================================================


def calculate_integrity_penalty(total_actions: int) -> dict:
    """
    Calculate confidence penalty based on total integrity filter actions.

    Schedule:
        1 action = -5%
        2 actions = -8%
        3 actions = -10%
        4+ actions = -10% + 3% per additional action
        Cap: -30% maximum
    """
    if total_actions == 0:
        return {"penalty": 0.0, "basis": [], "total_actions": 0}

    if total_actions == 1:
        penalty = 0.05
    elif total_actions == 2:
        penalty = 0.08
    elif total_actions == 3:
        penalty = 0.10
    else:
        penalty = 0.10 + 0.03 * (total_actions - 3)

    penalty = min(penalty, 0.30)

    return {
        "penalty": round(penalty, 2),
        "basis": [],  # populated by caller
        "total_actions": total_actions,
    }


# =============================================================================
# Main Entry Point
# =============================================================================


def run_integrity_filter(
    analysis: dict,
    issues: list,
    opportunities: list,
    recommendations: dict,
    crawl_pages: list,
    known_urls: set,
) -> dict:
    """
    Run all integrity filters in sequence: schema -> numeric -> URL.

    Args:
        analysis: Parsed analysis dict (read-only reference).
        issues: Parsed issues list (filtered in place).
        opportunities: Parsed opportunities list (filtered in place).
        recommendations: Parsed recommendations dict (filtered in place).
        crawl_pages: List of page sample dicts from crawl data.
        known_urls: Set of known page URL paths.

    Returns:
        {
            clean: bool,
            total_actions: int,
            penalty: dict,
            schema_filter: {active, stripped},
            numeric_filter: {rewritten},
            url_filter: {annotated},
            all_actions: list[str],
            issues: list,
            opportunities: list,
            recommendations: dict,
        }
    """
    all_actions = []

    # Filter 1: Schema contradictions
    schema_result = filter_schema_contradictions(
        issues, opportunities, recommendations, crawl_pages
    )
    issues = schema_result["issues"]
    opportunities = schema_result["opportunities"]
    recommendations = schema_result["recommendations"]
    all_actions.extend(schema_result["stripped"])

    # Filter 2: Numeric claims
    numeric_result = filter_numeric_claims(
        issues, opportunities, recommendations, crawl_pages
    )
    issues = numeric_result["issues"]
    opportunities = numeric_result["opportunities"]
    recommendations = numeric_result["recommendations"]
    all_actions.extend(numeric_result["rewritten"])

    # Filter 3: Free-text URLs
    url_result = filter_free_text_urls(
        issues, opportunities, recommendations, known_urls
    )
    issues = url_result["issues"]
    opportunities = url_result["opportunities"]
    recommendations = url_result["recommendations"]
    all_actions.extend(url_result["annotated"])

    total_actions = len(all_actions)

    # Count only penalizable URL corrections toward penalty
    # Schema stripped + numeric rewritten are always penalizable
    # URL corrections from opportunities/recommendations are NOT penalizable
    penalizable_url_corrections = sum(
        1 for c in url_result.get("corrections", [])
        if c.get("penalizable", True)
    )
    penalizable_actions = (
        len(schema_result["stripped"])
        + len(numeric_result["rewritten"])
        + penalizable_url_corrections
    )

    # Confidence penalty based on penalizable actions only
    penalty = calculate_integrity_penalty(penalizable_actions)
    penalty["basis"] = all_actions[:10]  # Cap basis to 10 items for readability

    if total_actions > 0:
        logger.warning(
            f"Integrity filter: {total_actions} action(s) taken "
            f"({penalizable_actions} penalizable), "
            f"(schema={len(schema_result['stripped'])}, "
            f"numeric={len(numeric_result['rewritten'])}, "
            f"url={len(url_result['annotated'])}), "
            f"confidence penalty={penalty['penalty']:.0%}"
        )

    # Build structured integrity_corrections from all three filters
    integrity_corrections = []

    for item in schema_result["stripped"]:
        integrity_corrections.append({
            "original_text": item,
            "corrected_text": "(removed)",
            "reason": "Schema recommendation contradicts crawl evidence",
        })

    for item in numeric_result["rewritten"]:
        # Parse "type: 'original' -> 'replacement'" format
        parts = item.split("'")
        original = parts[1] if len(parts) >= 2 else item
        replacement = parts[3] if len(parts) >= 4 else item
        integrity_corrections.append({
            "original_text": original,
            "corrected_text": replacement,
            "reason": "Numeric claim not found in crawl evidence",
        })

    integrity_corrections.extend(url_result.get("corrections", []))

    return {
        "clean": total_actions == 0,
        "total_actions": total_actions,
        "penalty": penalty,
        "schema_filter": {
            "active": schema_result["active"],
            "stripped": schema_result["stripped"],
        },
        "numeric_filter": {
            "rewritten": numeric_result["rewritten"],
        },
        "url_filter": {
            "annotated": url_result["annotated"],
        },
        "integrity_corrections": integrity_corrections,
        "all_actions": all_actions,
        "issues": issues,
        "opportunities": opportunities,
        "recommendations": recommendations,
    }
