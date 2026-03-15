"""
Post-LLM consistency validator for SEO audit outputs.

Catches cross-call coherence issues that individual parsers cannot detect:
- Traffic claims without supporting data
- Out-of-scope advice (paid ads, social media campaigns)
- Recommendations for pages not in crawl data
- Severity contradictions between issues and analysis

Runs AFTER all 4 LLM calls complete, BEFORE audit dict assembly.
Does NOT modify outputs — flags violations for logging and future gating.
"""
import logging
import re

logger = logging.getLogger(__name__)


def validate_audit_coherence(
    analysis: dict,
    issues: list,
    opportunities: list,
    recommendations: dict,
    provenance: dict,
    page_urls: list,
) -> list:
    """
    Validate cross-call coherence of audit outputs.

    Args:
        analysis: Parsed analysis dict from Call 1.
        issues: Parsed issues list from Call 2.
        opportunities: Parsed opportunities list from Call 3.
        recommendations: Parsed recommendations dict from Call 4.
        provenance: Intake provenance dict.
        page_urls: List of known page URLs from crawl data.

    Returns:
        List of violation dicts: {type, severity, message, source}.
        Empty list = clean audit.
    """
    violations = []

    violations.extend(_check_traffic_claims(analysis, issues, provenance))
    violations.extend(_check_out_of_scope(issues, opportunities, recommendations))
    violations.extend(_check_unknown_urls(issues, opportunities, page_urls))
    violations.extend(_check_severity_coherence(analysis, issues))

    if violations:
        logger.warning(
            f"Consistency validator found {len(violations)} violation(s): "
            + ", ".join(v["type"] for v in violations)
        )

    return violations


def _check_traffic_claims(analysis: dict, issues: list, provenance: dict) -> list:
    """Flag traffic-specific claims when no traffic data is available."""
    violations = []
    traffic_source = provenance.get("traffic_source", "assumed")
    has_traffic = traffic_source not in ("assumed", "none", "unknown")

    if has_traffic:
        return []

    traffic_patterns = [
        r'\b\d{1,3}(?:,\d{3})*\s*(?:monthly\s+)?(?:visitors?|visits|sessions)\b',
        r'\b(?:organic\s+)?traffic\s+(?:of|is|was|at)\s+\d',
        r'\b\d+%?\s+(?:traffic|visitors?)\s+(?:increase|decrease|drop|growth)\b',
    ]

    # Check analysis summary
    summary = analysis.get("summary", "")
    for pattern in traffic_patterns:
        if re.search(pattern, summary, re.IGNORECASE):
            violations.append({
                "type": "traffic_claim_without_data",
                "severity": "major",
                "message": f"Analysis summary references traffic metrics but traffic_source is '{traffic_source}'",
                "source": "analysis.summary",
            })
            break

    # Check issue evidence
    for i, issue in enumerate(issues):
        evidence_text = " ".join(issue.get("evidence", []))
        for pattern in traffic_patterns:
            if re.search(pattern, evidence_text, re.IGNORECASE):
                violations.append({
                    "type": "traffic_claim_without_data",
                    "severity": "minor",
                    "message": f"Issue [{i}] evidence references traffic metrics without traffic data",
                    "source": f"issues[{i}].evidence",
                })
                break

    return violations


def _check_out_of_scope(issues: list, opportunities: list, recommendations: dict) -> list:
    """Flag advice about paid ads, social media, or other non-SEO channels."""
    violations = []

    out_of_scope_patterns = [
        r'\b(?:google\s+ads?|ppc|pay[- ]per[- ]click|adwords)\b',
        r'\b(?:facebook|instagram|tiktok|twitter|linkedin)\s+(?:ads?|campaign|marketing)\b',
        r'\b(?:social\s+media)\s+(?:campaign|strategy|marketing|advertising)\b',
        r'\b(?:paid\s+(?:search|traffic|advertising|campaign))\b',
        r'\b(?:email\s+marketing\s+campaign)\b',
    ]

    # Check issues
    for i, issue in enumerate(issues):
        text = f"{issue.get('impact', '')} {issue.get('explanation', '')} {issue.get('fix_guidance', '')}"
        for pattern in out_of_scope_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                violations.append({
                    "type": "out_of_scope_advice",
                    "severity": "minor",
                    "message": f"Issue [{i}] recommends non-SEO channel activity",
                    "source": f"issues[{i}]",
                })
                break

    # Check opportunities
    for i, opp in enumerate(opportunities):
        text = opp.get("description", "")
        for pattern in out_of_scope_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                violations.append({
                    "type": "out_of_scope_advice",
                    "severity": "minor",
                    "message": f"Opportunity [{i}] recommends non-SEO channel activity",
                    "source": f"opportunities[{i}]",
                })
                break

    # Check recommendations
    all_recs_text = ""
    recs_data = recommendations.get("recommendations", {})
    for key in ("30_day_plan", "90_day_plan"):
        items = recs_data.get(key, [])
        if isinstance(items, list):
            all_recs_text += " ".join(str(x) for x in items) + " "

    prioritization = recommendations.get("prioritization", {})
    for key in ("immediate", "short_term", "long_term"):
        items = prioritization.get(key, [])
        if isinstance(items, list):
            all_recs_text += " ".join(str(x) for x in items) + " "

    for pattern in out_of_scope_patterns:
        if re.search(pattern, all_recs_text, re.IGNORECASE):
            violations.append({
                "type": "out_of_scope_advice",
                "severity": "minor",
                "message": "Recommendations include non-SEO channel advice",
                "source": "recommendations",
            })
            break

    return violations


def _check_unknown_urls(issues: list, opportunities: list, page_urls: list) -> list:
    """Flag references to URLs not found in the crawl data."""
    violations = []

    if not page_urls:
        return []

    # Normalize known URLs for matching
    known = set()
    for url in page_urls:
        normalized = url.strip().strip("/").lower()
        known.add(normalized)
        # Also add without leading slash
        if normalized.startswith("/"):
            known.add(normalized[1:])

    # Require at least one letter in the path to avoid matching numeric ratios like /20
    url_pattern = re.compile(r'(/[a-zA-Z0-9_\-/]*[a-zA-Z][a-zA-Z0-9_\-/]*(?:\.[a-zA-Z]{2,4})?)')

    # Check issue evidence
    for i, issue in enumerate(issues):
        evidence_text = " ".join(issue.get("evidence", []))
        found_urls = url_pattern.findall(evidence_text)
        for url in found_urls:
            normalized = url.strip().strip("/").lower()
            if normalized and normalized not in known and not normalized.startswith("http"):
                # Allow partial matches (suffix matching)
                if not any(k.endswith(normalized) or normalized.endswith(k) for k in known):
                    violations.append({
                        "type": "unknown_url_reference",
                        "severity": "minor",
                        "message": f"Issue [{i}] references URL '{url}' not in crawl data",
                        "source": f"issues[{i}].evidence",
                    })

    # Check opportunity suggested pages
    for i, opp in enumerate(opportunities):
        for page in opp.get("suggested_pages", []):
            if not isinstance(page, str):
                continue
            if page.startswith("/"):
                normalized = page.strip().strip("/").lower()
                if normalized and normalized not in known:
                    if not any(k.endswith(normalized) or normalized.endswith(k) for k in known):
                        # Only flag if it looks like it should be an existing page
                        # New page suggestions (like "/blog/new-article") are allowed
                        pass  # Don't flag — opportunities can suggest new pages

    return violations


def _check_severity_coherence(analysis: dict, issues: list) -> list:
    """Flag when issue severity contradicts overall health assessment."""
    violations = []

    health_score = analysis.get("overall_health_score", 50)
    high_count = sum(1 for i in issues if i.get("severity") == "high")

    # If health score is high but many critical issues, flag it
    if health_score >= 80 and high_count >= 3:
        violations.append({
            "type": "severity_contradiction",
            "severity": "major",
            "message": f"Health score is {health_score}/100 but {high_count} high-severity issues identified",
            "source": "analysis + issues",
        })

    # If health score is very low but no high-severity issues
    if health_score <= 30 and high_count == 0:
        violations.append({
            "type": "severity_contradiction",
            "severity": "minor",
            "message": f"Health score is {health_score}/100 but no high-severity issues identified",
            "source": "analysis + issues",
        })

    return violations
