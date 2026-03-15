"""Source-grounded citation verification for SEO audit claims.

Deterministic post-generation verifier that checks every factual claim
in the base audit against the actual crawl data.  No LLM calls — pure
data matching.

Runs after ``_generate_seo_audit()`` and before C1/C2/C3 workers so
downstream layers only see verified (or corrected) evidence.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Claim extraction patterns
# ---------------------------------------------------------------------------

# "24/30 pages" or "24 of 30 pages" or "24 out of 30 pages"
_RE_PAGE_RATIO = re.compile(
    r"(\d+)\s*(?:/|of|out of)\s*(\d+)\s+pages?",
    re.IGNORECASE,
)

# URL path references like "/products/tub-5", "/about", "/services/plumbing"
# Require at least one letter to avoid matching bare numbers like "/113"
_RE_URL_PATH = re.compile(
    r"(?<!\w)(/(?=[a-z0-9\-_/]*[a-zA-Z])[a-z0-9\-_/]{2,})(?:\s|[,;).\"]|$)",
    re.IGNORECASE,
)

# Word count claims: "/path at 81 words" or "81 words on /path"
_RE_WORDCOUNT_URL_FIRST = re.compile(
    r"(/[a-z0-9\-_/]+)\s+(?:at|with|has|contains)\s+(\d+)\s+words?",
    re.IGNORECASE,
)
_RE_WORDCOUNT_COUNT_FIRST = re.compile(
    r"(\d+)\s+words?\s+(?:on|for|at)\s+(/[a-z0-9\-_/]+)",
    re.IGNORECASE,
)

# "X pages missing meta descriptions" or "X/Y pages without meta descriptions"
_RE_META_MISSING_COUNT = re.compile(
    r"(\d+)\s*(?:/\s*(\d+))?\s+pages?\s+(?:missing|without|lacking|no)\s+meta\s+descriptions?",
    re.IGNORECASE,
)

# "X pages missing H1" or "X/Y pages without H1"
_RE_H1_MISSING_COUNT = re.compile(
    r"(\d+)\s*(?:/\s*(\d+))?\s+pages?\s+(?:missing|without|lacking|no)\s+h1",
    re.IGNORECASE,
)

# "X pages have/with structured data" or "X pages without schema"
_RE_SCHEMA_COUNT = re.compile(
    r"(\d+)\s*(?:/\s*(\d+))?\s+pages?\s+(?:have|with|contain)\s+(?:structured\s+data|schema)",
    re.IGNORECASE,
)
_RE_SCHEMA_MISSING_COUNT = re.compile(
    r"(\d+)\s*(?:/\s*(\d+))?\s+pages?\s+(?:missing|without|lacking|no)\s+(?:structured\s+data|schema)",
    re.IGNORECASE,
)

# "X pages under N words" or "X pages with fewer than N words"
_RE_THIN_PAGE_COUNT = re.compile(
    r"(\d+)\s*(?:/\s*(\d+))?\s+pages?\s+(?:under|below|with\s+fewer\s+than|with\s+less\s+than)\s+(\d+)\s+words?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_path(path: str) -> str:
    """Normalize a URL path for matching: lowercase, strip trailing slash."""
    path = path.strip().lower()
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return path


def _page_path(page: dict) -> str:
    """Extract normalized path from a page_sample dict."""
    url = page.get("url", "")
    parsed = urlparse(url)
    path = parsed.path if parsed.path else url
    return _normalize_path(path)


def _build_page_index(page_samples: list[dict]) -> dict[str, dict]:
    """Build a path → page dict index for O(1) lookups."""
    index: dict[str, dict] = {}
    for page in page_samples:
        if not isinstance(page, dict):
            continue
        path = _page_path(page)
        if path:
            index[path] = page
    return index


# ---------------------------------------------------------------------------
# Individual claim verifiers
# ---------------------------------------------------------------------------

def _verify_page_ratio_claims(
    text: str,
    total_pages: int,
) -> list[dict]:
    """Verify "X/Y pages" claims against actual page count."""
    results = []
    for match in _RE_PAGE_RATIO.finditer(text):
        claimed_x = int(match.group(1))
        claimed_y = int(match.group(2))
        claim_text = match.group(0)

        verified = claimed_y == total_pages
        correction = None
        if not verified:
            correction = claim_text.replace(
                f"{claimed_y} pages" if f"{claimed_y} pages" in claim_text
                else f"{claimed_y} page",
                f"{total_pages} pages",
            )

        results.append({
            "type": "page_ratio",
            "claim": claim_text,
            "claimed_total": claimed_y,
            "actual_total": total_pages,
            "verified": verified,
            "correction": correction,
        })

    return results


def _verify_url_references(
    text: str,
    page_index: dict[str, dict],
) -> list[dict]:
    """Verify that referenced URL paths exist in the crawl data."""
    results = []
    seen_paths: set[str] = set()

    for match in _RE_URL_PATH.finditer(text):
        path = _normalize_path(match.group(1))
        if path in seen_paths:
            continue
        seen_paths.add(path)

        verified = path in page_index
        results.append({
            "type": "url_reference",
            "claim": path,
            "verified": verified,
            "correction": None if verified else f"URL {path} not found in crawl data",
        })

    return results


def _verify_word_count_claims(
    text: str,
    page_index: dict[str, dict],
) -> list[dict]:
    """Verify word count claims for specific URLs."""
    results = []

    for pattern in (_RE_WORDCOUNT_URL_FIRST, _RE_WORDCOUNT_COUNT_FIRST):
        for match in pattern.finditer(text):
            if pattern is _RE_WORDCOUNT_URL_FIRST:
                path = _normalize_path(match.group(1))
                claimed_count = int(match.group(2))
            else:
                claimed_count = int(match.group(1))
                path = _normalize_path(match.group(2))

            page = page_index.get(path)
            if page is None:
                results.append({
                    "type": "word_count",
                    "claim": match.group(0),
                    "url": path,
                    "claimed_count": claimed_count,
                    "actual_count": None,
                    "verified": False,
                    "correction": f"URL {path} not found in crawl data",
                })
                continue

            actual = page.get("word_count", 0)
            # 5% tolerance
            tolerance = max(actual * 0.05, 5)
            verified = abs(claimed_count - actual) <= tolerance

            correction = None
            if not verified:
                correction = match.group(0).replace(
                    str(claimed_count), str(actual)
                )

            results.append({
                "type": "word_count",
                "claim": match.group(0),
                "url": path,
                "claimed_count": claimed_count,
                "actual_count": actual,
                "verified": verified,
                "correction": correction,
            })

    return results


def _verify_meta_description_claims(
    text: str,
    page_samples: list[dict],
    total_pages: int,
) -> list[dict]:
    """Verify claims about missing meta descriptions."""
    results = []
    actual_missing = sum(
        1 for p in page_samples
        if isinstance(p, dict) and not p.get("has_meta_description", False)
    )

    for match in _RE_META_MISSING_COUNT.finditer(text):
        claimed_missing = int(match.group(1))
        claimed_total = int(match.group(2)) if match.group(2) else total_pages
        claim_text = match.group(0)

        total_ok = claimed_total == total_pages
        count_ok = claimed_missing == actual_missing
        verified = total_ok and count_ok

        correction = None
        if not verified:
            correction = f"{actual_missing}/{total_pages} pages missing meta descriptions"

        results.append({
            "type": "meta_description_count",
            "claim": claim_text,
            "claimed_missing": claimed_missing,
            "actual_missing": actual_missing,
            "claimed_total": claimed_total,
            "actual_total": total_pages,
            "verified": verified,
            "correction": correction,
        })

    return results


def _verify_h1_claims(
    text: str,
    page_samples: list[dict],
    total_pages: int,
) -> list[dict]:
    """Verify claims about missing H1 tags."""
    results = []
    actual_missing = sum(
        1 for p in page_samples
        if isinstance(p, dict) and not p.get("has_h1", False)
    )

    for match in _RE_H1_MISSING_COUNT.finditer(text):
        claimed_missing = int(match.group(1))
        claimed_total = int(match.group(2)) if match.group(2) else total_pages
        claim_text = match.group(0)

        total_ok = claimed_total == total_pages
        count_ok = claimed_missing == actual_missing
        verified = total_ok and count_ok

        correction = None
        if not verified:
            correction = f"{actual_missing}/{total_pages} pages missing H1"

        results.append({
            "type": "h1_count",
            "claim": claim_text,
            "claimed_missing": claimed_missing,
            "actual_missing": actual_missing,
            "claimed_total": claimed_total,
            "actual_total": total_pages,
            "verified": verified,
            "correction": correction,
        })

    return results


def _verify_schema_claims(
    text: str,
    page_samples: list[dict],
    total_pages: int,
) -> list[dict]:
    """Verify claims about structured data / schema markup presence."""
    results = []
    actual_with_schema = sum(
        1 for p in page_samples
        if isinstance(p, dict) and p.get("has_schema", False)
    )
    actual_missing_schema = total_pages - actual_with_schema

    for match in _RE_SCHEMA_COUNT.finditer(text):
        claimed = int(match.group(1))
        claimed_total = int(match.group(2)) if match.group(2) else total_pages
        claim_text = match.group(0)

        verified = (claimed == actual_with_schema and claimed_total == total_pages)
        correction = None
        if not verified:
            correction = f"{actual_with_schema}/{total_pages} pages have structured data"

        results.append({
            "type": "schema_count",
            "claim": claim_text,
            "claimed": claimed,
            "actual": actual_with_schema,
            "verified": verified,
            "correction": correction,
        })

    for match in _RE_SCHEMA_MISSING_COUNT.finditer(text):
        claimed = int(match.group(1))
        claimed_total = int(match.group(2)) if match.group(2) else total_pages
        claim_text = match.group(0)

        verified = (claimed == actual_missing_schema and claimed_total == total_pages)
        correction = None
        if not verified:
            correction = f"{actual_missing_schema}/{total_pages} pages missing structured data"

        results.append({
            "type": "schema_missing_count",
            "claim": claim_text,
            "claimed": claimed,
            "actual": actual_missing_schema,
            "verified": verified,
            "correction": correction,
        })

    return results


def _verify_thin_page_claims(
    text: str,
    page_samples: list[dict],
    total_pages: int,
) -> list[dict]:
    """Verify claims like 'X/Y pages under N words'."""
    results = []

    for match in _RE_THIN_PAGE_COUNT.finditer(text):
        claimed_count = int(match.group(1))
        claimed_total = int(match.group(2)) if match.group(2) else total_pages
        word_threshold = int(match.group(3))
        claim_text = match.group(0)

        actual_count = sum(
            1 for p in page_samples
            if isinstance(p, dict) and p.get("word_count", 0) < word_threshold
        )

        total_ok = claimed_total == total_pages
        count_ok = claimed_count == actual_count
        verified = total_ok and count_ok

        correction = None
        if not verified:
            correction = f"{actual_count}/{total_pages} pages under {word_threshold} words"

        results.append({
            "type": "thin_page_count",
            "claim": claim_text,
            "claimed_count": claimed_count,
            "actual_count": actual_count,
            "word_threshold": word_threshold,
            "verified": verified,
            "correction": correction,
        })

    return results


# ---------------------------------------------------------------------------
# Text extraction from audit dict
# ---------------------------------------------------------------------------

def _extract_verifiable_text(audit: dict) -> str:
    """Collect all text from audit fields that may contain factual claims."""
    parts: list[str] = []

    # Analysis summary
    analysis = audit.get("analysis", {})
    if isinstance(analysis, dict):
        parts.append(analysis.get("summary", ""))
        for risk in analysis.get("primary_risks", []):
            if isinstance(risk, str):
                parts.append(risk)
        for strength in analysis.get("primary_strengths", []):
            if isinstance(strength, str):
                parts.append(strength)

    # Issues
    for issue in audit.get("issues", []):
        if not isinstance(issue, dict):
            continue
        parts.append(issue.get("impact", ""))
        parts.append(issue.get("explanation", ""))
        parts.append(issue.get("fix_guidance", ""))
        for ev in issue.get("evidence", []):
            if isinstance(ev, str):
                parts.append(ev)

    # Opportunities
    for opp in audit.get("opportunities", []):
        if not isinstance(opp, dict):
            continue
        parts.append(opp.get("description", ""))
        for page in opp.get("suggested_pages", []):
            if isinstance(page, str):
                parts.append(page)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Correction application
# ---------------------------------------------------------------------------

def _apply_corrections(audit: dict, corrections: list[dict]) -> dict:
    """Apply verified corrections to audit text fields.

    Only corrects claims where a specific numeric correction is available.
    Returns a new audit dict (shallow copy with mutated text fields).
    """
    if not corrections:
        return audit

    # Build replacement map: original claim text → corrected text
    replacements: dict[str, str] = {}
    for c in corrections:
        if not c.get("verified") and c.get("correction") and c.get("claim"):
            # Only replace if correction is a text substitution (not a note)
            correction = c["correction"]
            claim = c["claim"]
            # Skip "URL not found" notes — those are flagged, not corrected
            if "not found in crawl data" in correction:
                continue
            replacements[claim] = correction

    if not replacements:
        return audit

    def _fix_text(text: str) -> str:
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def _fix_list(items: list) -> list:
        return [_fix_text(item) if isinstance(item, str) else item for item in items]

    # Apply to analysis
    audit = {**audit}  # shallow copy top level
    if "analysis" in audit and isinstance(audit["analysis"], dict):
        analysis = {**audit["analysis"]}
        if "summary" in analysis:
            analysis["summary"] = _fix_text(analysis["summary"])
        if "primary_risks" in analysis:
            analysis["primary_risks"] = _fix_list(analysis["primary_risks"])
        if "primary_strengths" in analysis:
            analysis["primary_strengths"] = _fix_list(analysis["primary_strengths"])
        audit["analysis"] = analysis

    # Apply to issues
    if "issues" in audit and isinstance(audit["issues"], list):
        fixed_issues = []
        for issue in audit["issues"]:
            if not isinstance(issue, dict):
                fixed_issues.append(issue)
                continue
            issue = {**issue}
            for field in ("impact", "explanation", "fix_guidance"):
                if field in issue and isinstance(issue[field], str):
                    issue[field] = _fix_text(issue[field])
            if "evidence" in issue and isinstance(issue["evidence"], list):
                issue["evidence"] = _fix_list(issue["evidence"])
            fixed_issues.append(issue)
        audit["issues"] = fixed_issues

    # Apply to opportunities
    if "opportunities" in audit and isinstance(audit["opportunities"], list):
        fixed_opps = []
        for opp in audit["opportunities"]:
            if not isinstance(opp, dict):
                fixed_opps.append(opp)
                continue
            opp = {**opp}
            if "description" in opp and isinstance(opp["description"], str):
                opp["description"] = _fix_text(opp["description"])
            fixed_opps.append(opp)
        audit["opportunities"] = fixed_opps

    return audit


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def verify_audit_claims(
    audit: dict,
    page_samples: list[dict],
) -> dict:
    """Verify all factual claims in an audit against crawl data.

    Extracts numeric and URL-based claims from the audit's issues,
    opportunities, and analysis fields, then checks each against the
    actual crawl data in ``page_samples``.

    Args:
        audit: The SEO audit artifact (post ``_generate_seo_audit``).
        page_samples: The crawled page data list.

    Returns:
        Verification report dict with keys:
            total_claims: int
            verified: int
            unverified: int
            corrections: list[dict]  — each with type, claim, verified, correction
            corrected_audit: dict  — audit with unverified claims auto-corrected
    """
    if not page_samples:
        return {
            "total_claims": 0,
            "verified": 0,
            "unverified": 0,
            "corrections": [],
            "corrected_audit": audit,
        }

    total_pages = len([p for p in page_samples if isinstance(p, dict)])
    page_index = _build_page_index(page_samples)
    text = _extract_verifiable_text(audit)

    all_claims: list[dict] = []

    # Run all verifiers
    all_claims.extend(_verify_page_ratio_claims(text, total_pages))
    all_claims.extend(_verify_url_references(text, page_index))
    all_claims.extend(_verify_word_count_claims(text, page_index))
    all_claims.extend(_verify_meta_description_claims(text, page_samples, total_pages))
    all_claims.extend(_verify_h1_claims(text, page_samples, total_pages))
    all_claims.extend(_verify_schema_claims(text, page_samples, total_pages))
    all_claims.extend(_verify_thin_page_claims(text, page_samples, total_pages))

    verified_count = sum(1 for c in all_claims if c.get("verified"))
    unverified_count = len(all_claims) - verified_count

    # Auto-correct unverified claims
    corrected_audit = _apply_corrections(audit, all_claims)

    return {
        "total_claims": len(all_claims),
        "verified": verified_count,
        "unverified": unverified_count,
        "corrections": [c for c in all_claims if not c.get("verified")],
        "corrected_audit": corrected_audit,
    }
