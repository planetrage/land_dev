"""
seo_primary_constraint_worker.py

Worker that determines the single primary SEO constraint for an audit.

This worker uses a hybrid approach:
1. Deterministic rules shortlist candidate constraint categories
2. LLM selects the final constraint from the shortlist
3. Output is structured, bounded, and auditable

The primary constraint represents the single structural factor most limiting
organic growth. Identifying it correctly prevents misallocated execution spend.
"""

import logging
import re
from datetime import datetime, timezone

from engine.llm.model_policy import get_audit_model, get_model_info
from engine.store.json_store import JsonStore
from engine._retry import llm_retry

logger = logging.getLogger(__name__)


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors."""
    return llm.generate(prompt, **kwargs)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------


CONSTRAINT_CATEGORIES = ["content", "technical", "authority", "ux", "crawl"]

# Patterns that indicate an issue is about crawl access / reachability
# (not an actual site structural problem)
_CRAWL_ACCESS_PATTERNS = [
    re.compile(r'\b(?:403|404|5\d{2}|50[0-9])\b'),
    re.compile(r'\b(?:crawl|crawled|crawling|crawlable|crawlability)\b', re.IGNORECASE),
    re.compile(r'\b(?:blocked|blocking|inaccessible|unreachable)\b', re.IGNORECASE),
    re.compile(r'\b(?:bot[- ]?block|waf|firewall|captcha)\b', re.IGNORECASE),
    re.compile(r'\bpages?\s+(?:not\s+)?(?:found|accessible|reachable|returned)\b', re.IGNORECASE),
]

CATEGORY_MAPPING = {
    "content": "content",
    "on-page": "content",
    "technical": "technical",
    "off-page": "authority",
    "ux": "ux",
    "crawl": "crawl",
}

BLOCKING_CATEGORIES = ["technical", "crawl"]

DEFAULT_CONSTRAINT_CATEGORY = "content"


# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------


class NoValidConstraintError(Exception):
    """Raised when no category meets the shortlist requirements."""
    pass


# -----------------------------------------------------------------------------
# Timestamp Helpers
# -----------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# -----------------------------------------------------------------------------
# Safe Access Helpers
# -----------------------------------------------------------------------------


def _safe_get(obj, *keys, default=None):
    """Safely navigate nested dict keys."""
    if obj is None:
        return default
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _safe_str(value, default="") -> str:
    """Safely convert value to string."""
    if value is None:
        return default
    try:
        return str(value)
    except Exception:
        return default


# -----------------------------------------------------------------------------
# Shortlisting Logic (Deterministic)
# -----------------------------------------------------------------------------


def _map_issue_category(issue_category) -> str:
    """
    Map issue category to constraint category.

    Args:
        issue_category: Category from issue record (may be None or non-string).

    Returns:
        Normalized constraint category.
    """
    if issue_category is None:
        return DEFAULT_CONSTRAINT_CATEGORY

    try:
        category_str = str(issue_category).lower().strip()
    except Exception:
        return DEFAULT_CONSTRAINT_CATEGORY

    return CATEGORY_MAPPING.get(category_str, DEFAULT_CONSTRAINT_CATEGORY)


def _calculate_category_scores(issues: list) -> tuple:
    """
    Calculate weighted scores for each constraint category.

    Rules:
    - Each issue contributes to its mapped category
    - HIGH severity issues count double (weight=2)
    - MEDIUM severity issues count normally (weight=1)
    - LOW severity issues count half (weight=0.5)

    Args:
        issues: List of issue dicts from audit.

    Returns:
        Tuple of (scores dict, issue_counts dict).
    """
    scores = {cat: 0.0 for cat in CONSTRAINT_CATEGORIES}
    issue_counts = {cat: 0 for cat in CONSTRAINT_CATEGORIES}

    severity_weights = {
        "high": 2.0,
        "medium": 1.0,
        "low": 0.5,
    }

    if not isinstance(issues, list):
        return scores, issue_counts

    for issue in issues:
        if not isinstance(issue, dict):
            continue

        issue_category = issue.get("category")
        constraint_category = _map_issue_category(issue_category)

        severity_raw = issue.get("severity")
        severity = _safe_str(severity_raw, "medium").lower().strip()
        weight = severity_weights.get(severity, 1.0)

        if constraint_category in scores:
            scores[constraint_category] += weight
            issue_counts[constraint_category] += 1

    return scores, issue_counts


def _apply_blocking_priority(scores: dict) -> dict:
    """
    Apply priority boost to categories that block indexing or ranking.

    Technical and crawl issues prevent other optimizations from having effect.
    They receive a 1.5x multiplier when they have meaningful scores.

    Args:
        scores: Current category scores.

    Returns:
        Adjusted scores with blocking priority applied.
    """
    if not isinstance(scores, dict):
        return {cat: 0.0 for cat in CONSTRAINT_CATEGORIES}

    adjusted = dict(scores)

    for category in BLOCKING_CATEGORIES:
        if adjusted.get(category, 0) >= 2.0:
            adjusted[category] = adjusted[category] * 1.5

    return adjusted


def _filter_offpage_only(scores: dict, issue_counts: dict, issues: list) -> dict:
    """
    Remove authority category if it's purely off-page with no on-site component.

    Authority cannot be primary if there are no on-site issues to address first.

    Args:
        scores: Current category scores.
        issue_counts: Count of issues per category.
        issues: Original issue list.

    Returns:
        Filtered scores.
    """
    if not isinstance(scores, dict):
        return {cat: 0.0 for cat in CONSTRAINT_CATEGORIES}

    filtered = dict(scores)

    if not isinstance(issues, list):
        return filtered

    has_onsite_issues = False
    for i in issues:
        if not isinstance(i, dict):
            continue
        cat = _map_issue_category(i.get("category"))
        if cat in ["content", "technical", "ux", "crawl"]:
            has_onsite_issues = True
            break

    authority_score = filtered.get("authority", 0)
    if authority_score > 0 and has_onsite_issues:
        onsite_score = sum(
            filtered.get(cat, 0)
            for cat in ["content", "technical", "ux", "crawl"]
        )
        if onsite_score > authority_score:
            filtered["authority"] = 0

    return filtered


def _build_shortlist(issues: list) -> list:
    """
    Build shortlist of candidate constraint categories.

    Rules:
    1. Only categories appearing in ≥2 issues may be shortlisted
    2. HIGH severity issues count double
    3. Categories that block indexing/ranking get priority
    4. Off-page only categories cannot be primary

    Args:
        issues: List of issue dicts from audit.

    Returns:
        List of shortlisted category names, sorted by score descending.

    Raises:
        NoValidConstraintError: If no category meets shortlist requirements.
    """
    if not issues or not isinstance(issues, list):
        raise NoValidConstraintError("No issues provided; cannot determine primary constraint")

    valid_issues = [i for i in issues if isinstance(i, dict)]
    if not valid_issues:
        raise NoValidConstraintError("No valid issue dicts found; cannot determine primary constraint")

    scores, issue_counts = _calculate_category_scores(valid_issues)

    candidates = {
        cat: score
        for cat, score in scores.items()
        if issue_counts.get(cat, 0) >= 2
    }

    if not candidates:
        categories_with_issues = [cat for cat, count in issue_counts.items() if count > 0]
        if categories_with_issues:
            max_count_cat = max(categories_with_issues, key=lambda c: issue_counts.get(c, 0))
            if issue_counts.get(max_count_cat, 0) >= 1:
                candidates = {max_count_cat: scores.get(max_count_cat, 0)}

    if not candidates:
        raise NoValidConstraintError(
            f"No category has sufficient issues. Issue counts: {issue_counts}"
        )

    adjusted_scores = _apply_blocking_priority(candidates)
    filtered_scores = _filter_offpage_only(adjusted_scores, issue_counts, valid_issues)

    final_candidates = {cat: score for cat, score in filtered_scores.items() if score > 0}

    if not final_candidates:
        first_candidate = list(candidates.keys())[0] if candidates else DEFAULT_CONSTRAINT_CATEGORY
        final_candidates = {first_candidate: candidates.get(first_candidate, 1.0)}

    sorted_candidates = sorted(
        final_candidates.keys(),
        key=lambda c: final_candidates.get(c, 0),
        reverse=True
    )

    result = sorted_candidates if sorted_candidates else [DEFAULT_CONSTRAINT_CATEGORY]
    return result, final_candidates


def _apply_stability_bias(
    shortlist: list,
    scores: dict,
    domain: str,
    store,
) -> list:
    """Apply stability bias when top-2 categories are within 15% of each other.

    If the domain has a previous audit whose C1 category matches one of the
    current top-2 candidates, prefer the previous category to avoid
    flip-flopping across runs.  When the gap exceeds 15%, allow genuine shifts.

    Args:
        shortlist: Sorted list of candidate category names.
        scores: Dict mapping category names to their weighted scores.
        domain: Domain being audited.
        store: JsonStore instance (or None to skip).

    Returns:
        Possibly reordered shortlist.
    """
    if store is None or len(shortlist) < 2:
        return shortlist

    top_score = scores.get(shortlist[0], 0)
    second_score = scores.get(shortlist[1], 0)

    if top_score <= 0:
        return shortlist

    gap_pct = (top_score - second_score) / top_score

    if gap_pct > 0.15:
        # Gap > 15% — genuine shift, no bias needed
        return shortlist

    # Look up most recent previous audit for this domain
    try:
        previous_audits = store.list_by_field("seo_audits", "domain", domain)
    except Exception:
        return shortlist

    if not previous_audits or not isinstance(previous_audits, list):
        return shortlist

    # Sort by created_at descending to find most recent with primary_constraint
    previous_audits.sort(
        key=lambda a: a.get("created_at", a.get("updated_at", "")),
        reverse=True,
    )

    previous_type = None
    for prev in previous_audits:
        pc = prev.get("primary_constraint")
        if isinstance(pc, dict) and pc.get("type"):
            previous_type = pc["type"]
            break

    if previous_type is None:
        return shortlist

    top_two = shortlist[:2]
    if previous_type in top_two and previous_type != shortlist[0]:
        # Previous C1 is in top-2 but not currently first — swap it to first
        new_shortlist = list(shortlist)
        idx = new_shortlist.index(previous_type)
        new_shortlist[0], new_shortlist[idx] = new_shortlist[idx], new_shortlist[0]
        logger.info(
            "[stability_bias] Applied for %s: preferring previous C1 category "
            "'%s' over '%s' (gap %.1f%% <= 15%%)",
            domain, previous_type, shortlist[0], gap_pct * 100,
        )
        return new_shortlist

    return shortlist


def _gather_evidence_for_category(category: str, issues: list) -> list:
    """
    Gather evidence from issues for a specific category.

    Args:
        category: The constraint category.
        issues: List of issue dicts.

    Returns:
        List of evidence dicts with issue_id and signal.
    """
    evidence = []

    if not isinstance(issues, list):
        return evidence

    for issue in issues:
        if not isinstance(issue, dict):
            continue

        issue_category = _map_issue_category(issue.get("category"))
        if issue_category == category:
            issue_id = _safe_str(issue.get("id"), "unknown")
            evidence_items = issue.get("evidence", [])

            if not isinstance(evidence_items, list):
                evidence_items = []

            signal = None
            if evidence_items:
                first_item = evidence_items[0]
                if isinstance(first_item, list) and first_item:
                    signal = first_item[0]
                else:
                    signal = first_item

            if signal is None:
                signal = issue.get("impact", "No signal recorded")

            signal_str = _safe_str(signal, "No signal recorded")[:200]

            evidence.append({
                "issue_id": issue_id,
                "signal": signal_str,
            })

            if len(evidence) >= 5:
                break

    return evidence


# -----------------------------------------------------------------------------
# Confidence Calculation
# -----------------------------------------------------------------------------


def _calculate_confidence(
    shortlist: list,
    issues: list,
    intake_provenance: dict
) -> tuple:
    """
    Calculate confidence score based on data quality and shortlist clarity.

    Args:
        shortlist: List of candidate categories.
        issues: List of issues.
        intake_provenance: Provenance metadata.

    Returns:
        Tuple of (confidence_score, confidence_basis_list).
    """
    confidence = 1.0
    basis = []

    if not isinstance(intake_provenance, dict):
        intake_provenance = {}

    crawl_depth = _safe_str(intake_provenance.get("crawl_depth"), "none").lower()
    if crawl_depth == "none":
        confidence -= 0.3
        basis.append("No crawl data available (-30%)")
    elif crawl_depth == "sampled":
        confidence -= 0.15
        basis.append("Limited crawl depth (sampled) (-15%)")
    elif crawl_depth == "partial":
        confidence -= 0.05
        basis.append("Partial crawl depth (-5%)")

    traffic_source = _safe_str(intake_provenance.get("traffic_source"), "assumed").lower()
    if traffic_source == "assumed":
        confidence -= 0.15
        basis.append("Traffic data assumed, not verified (-15%)")
    elif traffic_source == "third_party_estimate":
        confidence -= 0.05
        basis.append("Traffic from third-party estimate (-5%)")

    issue_count = len(issues) if isinstance(issues, list) else 0
    if issue_count < 5:
        confidence -= 0.1
        basis.append(f"Limited issue count ({issue_count} issues) (-10%)")

    shortlist_len = len(shortlist) if isinstance(shortlist, list) else 0
    if shortlist_len == 1:
        basis.append("Single clear candidate (+0%)")
    elif shortlist_len == 2:
        confidence -= 0.05
        basis.append("Two candidate categories (-5%)")
    elif shortlist_len >= 3:
        confidence -= 0.1
        basis.append(f"Multiple candidate categories ({shortlist_len}) (-10%)")

    confidence_notes = intake_provenance.get("confidence_notes", [])
    if isinstance(confidence_notes, list) and confidence_notes:
        penalty = 0.02 * min(len(confidence_notes), 5)
        confidence -= penalty
        basis.append(f"{len(confidence_notes)} provenance caveats noted")

    confidence = max(0.15, min(0.95, confidence))

    if confidence == 0.15:
        basis.append("Confidence at minimum floor due to limited data.")

    return round(confidence, 2), basis


# -----------------------------------------------------------------------------
# LLM Selection
# -----------------------------------------------------------------------------


def _build_competitor_context(audit: dict) -> str:
    """Build competitor SERP contrast block from audit's serp_evidence."""
    serp_evidence = audit.get("serp_evidence") or audit.get("inputs", {}).get("serp_evidence")
    if not serp_evidence or not isinstance(serp_evidence, dict):
        return ""

    queries = serp_evidence.get("queries", {})
    competitive = queries.get("competitive", {})
    competitors = competitive.get("competitors", [])
    if not competitors:
        return ""

    # Format competitor data with titles/snippets when available
    lines = []
    for c in competitors[:5]:
        if isinstance(c, dict):
            domain = c["domain"]
            title = c.get("title", "")
            snippet = c.get("snippet", "")
            parts = [f"  - {domain}"]
            if title:
                parts.append(f'    Title: "{title}"')
            if snippet:
                parts.append(f'    Snippet: "{snippet}"')
            lines.append("\n".join(parts))
        else:
            lines.append(f"  - {c}")
    formatted = "\n".join(lines)

    return f"""
COMPETITOR SERP CONTRAST (REQUIRED when data present):

The following competitor domains and their SERP appearances were observed:
{formatted}

When referencing competitors, do NOT just name domains.
Instead, describe the CONTRAST in how they present versus the audited site:

WRONG: 'informational publishers like thewindowsclub.com dominate adjacent SERPs'

RIGHT: 'When a business owner searches for IT help, competing results lead with \
specific problem statements and solution promises — for example, [competitor] \
titles their page [observed title pattern]. Your listing currently leads with a \
brand slogan that does not communicate what you do or who you help.'

Use ACTUAL title/snippet patterns from the SERP data provided above.
If title/snippet text is available, reference it specifically.
If only domains are available, describe the TYPE of content they present \
(how-to guides, troubleshooting steps, product comparisons) versus the \
audited site's positioning.

The goal is to make the business owner FEEL the gap — not just know \
competitors exist.

COMPETITOR INTENT CLARITY: These may be informational publishers, not direct competitors. Name once, then describe the pattern. If the brand name could be confused with a technical term, note this as brand-intent ambiguity risk.

Reference at least 2 competitor domains.
"""


def _build_selection_prompt(
    domain: str,
    shortlist: list,
    issues: list,
    analysis: dict,
    intake_provenance: dict,
    page_count: int = 0,
    competitor_context: str = "",
) -> str:
    """
    Build prompt for LLM to select primary constraint from shortlist.

    Args:
        domain: Domain being audited.
        shortlist: List of candidate categories (pre-validated).
        issues: List of issue dicts.
        analysis: Analysis dict from audit.
        intake_provenance: Provenance metadata.

    Returns:
        Formatted prompt string.
    """
    domain = _safe_str(domain, "unknown.com")

    if not isinstance(shortlist, list) or not shortlist:
        shortlist = [DEFAULT_CONSTRAINT_CATEGORY]

    shortlist_str = ", ".join(shortlist)

    issues_by_category = {cat: [] for cat in shortlist}

    if isinstance(issues, list):
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            cat = _map_issue_category(issue.get("category"))
            if cat in issues_by_category:
                issues_by_category[cat].append(issue)

    issues_text = ""
    for cat in shortlist:
        issues_text += f"\n{cat.upper()} ISSUES:\n"
        cat_issues = issues_by_category.get(cat, [])
        for issue in cat_issues[:3]:
            severity = _safe_str(issue.get("severity"), "medium")
            impact = _safe_str(issue.get("impact"), "Unknown impact")
            issues_text += f"  - [{severity}] {impact}\n"
        if not cat_issues:
            issues_text += "  - No specific issues recorded\n"

    if not isinstance(intake_provenance, dict):
        intake_provenance = {}

    crawl_depth = _safe_str(intake_provenance.get("crawl_depth"), "unknown")
    traffic_source = _safe_str(intake_provenance.get("traffic_source"), "unknown")
    confidence_notes = intake_provenance.get("confidence_notes", [])
    if not isinstance(confidence_notes, list):
        confidence_notes = []

    provenance_text = f"""
DATA CONFIDENCE:
- Crawl depth: {crawl_depth}
- Traffic source: {traffic_source}
- Caveats: {len(confidence_notes)} noted
"""

    if crawl_depth in ["none", "sampled"]:
        provenance_text += "\nIMPORTANT: Limited crawl data means this assessment is based on a sample. Use hedged language.\n"

    if not isinstance(analysis, dict):
        analysis = {}

    health_score = analysis.get("overall_health_score", "Unknown")
    summary = _safe_str(analysis.get("summary"), "No summary available")

    # Business-framing instruction when crawl coverage is very limited
    business_framing = ""
    if 0 < page_count <= 2:
        business_framing = """
BUSINESS FRAMING (MANDATORY — limited crawl coverage):
Frame the primary constraint in BUSINESS terms, not technical terms. The constraint should describe a growth bottleneck that a business owner would recognize.

WRONG framing: "Missing meta description on the homepage"
RIGHT framing: "Homepage under-communicates core service positioning in search results, likely suppressing clicks and lead quality from search"

Missing meta description, vague title, absent schema — these are SUPPORTING EVIDENCE for the constraint, not the constraint itself.

The constraint should connect to: lead generation, competitive positioning, service clarity, trust signals, or revenue impact. A business owner should read the constraint and think "that matters to my business" not "that sounds like a formatting fix."
"""

    return f"""You are an expert SEO consultant determining the PRIMARY constraint for: {domain}

SITE STATUS:
Health Score: {health_score}/100
Summary: {summary}

{provenance_text}

SHORTLISTED CATEGORIES (you MUST choose from these only):
{shortlist_str}

ISSUES BY CATEGORY:
{issues_text}
{competitor_context}
YOUR TASK:
1. Select ONE category from the shortlist as the PRIMARY constraint
2. Explain WHY this is primary (what does it block?)
3. List what effects are blocked until this is resolved
4. Use ONLY the evidence provided - do not invent signals

RESPONSE FORMAT (follow exactly):
SELECTED: <category>
STATEMENT: <single sentence describing the constraint — at least 15 words, framed as a business growth limiter, no HTML element names like "meta description" or "schema markup" in this line>
THIS_MEANS: <one sentence translating the constraint into a plain-English business consequence — leads, visibility, revenue, or market share>
WHY_PRIMARY: <causal explanation of why this blocks other progress>
BLOCKING_EFFECTS: <comma-separated list of what this blocks>

CONSTRAINT CLASSIFICATION:
Classify by root cause: WHAT the page communicates = content. HOW the page is served = technical.

Remember:
- Choose from shortlist ONLY: {shortlist_str}
- Base your reasoning ONLY on provided issues
- If data is limited, acknowledge uncertainty in your statement
- The primary constraint must be about what you CAN observe on the crawled pages, not about what the crawler could not access
- Do NOT make crawl access, crawlability, or indexing discoverability the primary constraint — those are scraper limitations, not confirmed site problems
- Focus on actionable on-page findings: missing metadata, thin content, absent schema, structural issues observable in the HTML
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words", "minimum indexable threshold", "competitive ranking typically requires X words", or "industry best practice suggests". If word count is relevant, state the actual count and say whether it is sufficient depends on the competitive landscape, which requires additional data.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Use specific numbers, specific pages, specific competitors. Numbers over adjectives ("210 words" not "thin content"). Constraints over lists. Cause over description ("thin pages prevent topical authority interpretation" not "pages are thin").
{business_framing}"""


def _parse_llm_response(response, shortlist: list, issues: list) -> dict:
    """
    Parse LLM response into structured primary constraint object.

    Args:
        response: Raw LLM response.
        shortlist: Valid category options.
        issues: Issues for evidence gathering.

    Returns:
        Structured primary constraint dict.
    """
    if not isinstance(shortlist, list) or not shortlist:
        shortlist = [DEFAULT_CONSTRAINT_CATEGORY]

    selected = None
    statement = "Unable to determine primary constraint"
    this_means = ""
    why_primary = "Insufficient data for causal analysis"
    blocking_effects = []

    response_str = _safe_str(response, "")

    if response_str:
        try:
            lines = response_str.strip().split("\n")
        except Exception:
            lines = []

        for line in lines:
            try:
                line = _safe_str(line, "").strip()
            except Exception:
                continue

            if line.startswith("SELECTED:"):
                value = line.replace("SELECTED:", "").strip().lower()
                if value in shortlist:
                    selected = value
                else:
                    for cat in shortlist:
                        if cat in value:
                            selected = cat
                            break
            elif line.startswith("STATEMENT:"):
                statement = line.replace("STATEMENT:", "").strip()
                if not statement:
                    statement = "Unable to determine primary constraint"
            elif line.startswith("THIS_MEANS:"):
                this_means = line.replace("THIS_MEANS:", "").strip()
            elif line.startswith("WHY_PRIMARY:"):
                why_primary = line.replace("WHY_PRIMARY:", "").strip()
                if not why_primary:
                    why_primary = "Insufficient data for causal analysis"
            elif line.startswith("BLOCKING_EFFECTS:"):
                effects_str = line.replace("BLOCKING_EFFECTS:", "").strip()
                try:
                    blocking_effects = [e.strip() for e in effects_str.split(",") if e.strip()]
                except Exception:
                    blocking_effects = []

    if selected is None:
        selected = shortlist[0]

    if not isinstance(issues, list):
        issues = []

    evidence = _gather_evidence_for_category(selected, issues)

    if not blocking_effects:
        blocking_effects = ["Further optimization efforts may be ineffective"]

    result = {
        "type": selected,
        "statement": _safe_str(statement, "Unable to determine primary constraint")[:500],
        "why_this_is_primary": _safe_str(why_primary, "Insufficient data for causal analysis")[:1000],
        "blocking_effects": blocking_effects[:5],
        "evidence": evidence,
    }
    if this_means:
        result["this_means"] = _safe_str(this_means)[:300]

    return result


# -----------------------------------------------------------------------------
# Constraint Statement Quality Validator (Deterministic)
# -----------------------------------------------------------------------------

# HTML element names that should NOT appear in the constraint headline.
# They belong in supporting evidence, not the business-level statement.
_HTML_ELEMENT_TERMS = [
    "meta description",
    "meta-description",
    " h1 ",
    " h1,",
    " h1.",
    "schema markup",
    "schema.org",
    "structured data",
    "title tag",
    "canonical",
    "alt text",
    "alt attribute",
    "robots.txt",
    "sitemap",
    "json-ld",
]


def _constraint_needs_rewrite(statement: str) -> tuple[bool, str]:
    """
    Deterministic check: does the constraint statement read as a
    business-level growth limiter, or as a technical formatting fix?

    Returns (needs_rewrite, reason).
    """
    if not statement:
        return True, "empty statement"

    words = statement.split()

    # Rule 1: too short — can be described in under 8 words
    if len(words) < 8:
        return True, f"too short ({len(words)} words, minimum 15)"

    # Rule 2: still too short for business framing
    if len(words) < 15:
        return True, f"under 15 words ({len(words)} words)"

    # Rule 3: contains HTML element names as the focus
    statement_lower = f" {statement.lower()} "
    for term in _HTML_ELEMENT_TERMS:
        if term.lower() in statement_lower:
            return True, f"contains HTML element name '{term.strip()}'"

    return False, ""


def _build_rewrite_prompt(
    domain: str,
    original_statement: str,
    why_primary: str,
    rewrite_reason: str,
) -> str:
    """
    Build a prompt that rewrites a too-technical constraint statement
    into business-level language.
    """
    return f"""Rewrite this SEO constraint statement for {domain}.

ORIGINAL STATEMENT: {original_statement}
WHY PRIMARY: {why_primary}
PROBLEM: {rewrite_reason}

REWRITE RULES:
- The constraint must describe a BUSINESS growth limiter, not a technical fix
- It must be at least 15 words
- Do NOT mention specific HTML elements (meta description, H1, schema, title tag, canonical) in the main statement — those belong in supporting evidence
- Connect the constraint to: lead generation, competitive positioning, service clarity, trust signals, or revenue impact
- A business owner should read it and think "that matters to my business" not "that sounds like a formatting fix"

WRONG: "Missing meta description on the homepage reduces SERP snippet quality"
RIGHT: "The homepage does not clearly position the company's services for high-intent search queries, reducing the site's ability to win qualified clicks over competitors who present explicit service language in search results"

After the constraint statement, add one sentence starting with "THIS_MEANS:" that translates the constraint into a plain-English business consequence (leads, visibility, revenue, market share).

RESPONSE FORMAT (follow exactly):
STATEMENT: <rewritten constraint statement, at least 15 words, no HTML element names>
THIS_MEANS: <one sentence connecting to business outcomes like leads, revenue, visibility>
"""


# -----------------------------------------------------------------------------
# Scraper-Limited Constraint Filter (Deterministic)
# -----------------------------------------------------------------------------


def _is_scraper_limited(audit: dict) -> bool:
    """
    Detect if this audit is scraper-limited: few pages due to bot-blocking
    or JS-rendering, NOT because the site is actually broken.
    """
    page_samples = _safe_get(audit, "inputs", "page_samples", default=[])
    if not isinstance(page_samples, list):
        page_samples = []

    if len(page_samples) >= 3:
        return False

    # Check homepage is accessible (status 200)
    homepage_ok = False
    for page in page_samples:
        if isinstance(page, dict) and page.get("url") in ("/", ""):
            code = page.get("response_code") or page.get("status_code") or 200
            if code == 200:
                homepage_ok = True
                break

    if not homepage_ok and len(page_samples) > 0:
        # If we have any pages, homepage was probably accessible
        homepage_ok = True

    provenance = audit.get("intake_provenance", {})
    if not isinstance(provenance, dict):
        provenance = {}

    bot_blocking = provenance.get("possible_bot_blocking", False)
    js_rendering = provenance.get("possible_js_rendering", False)

    return homepage_ok and (bot_blocking or js_rendering)


def _issue_is_about_crawl_access(issue: dict) -> bool:
    """Check if an issue is primarily about crawl reachability, not site structure."""
    text = " ".join([
        _safe_str(issue.get("impact"), ""),
        _safe_str(issue.get("explanation"), ""),
        _safe_str(issue.get("fix_guidance"), ""),
    ])
    matches = sum(1 for p in _CRAWL_ACCESS_PATTERNS if p.search(text))
    return matches >= 2


# Keywords that indicate a constraint statement is about crawl access/reachability
# rather than an actionable on-page or content problem.
_CRAWL_STATEMENT_KEYWORDS = [
    "crawl",
    "crawlability",
    "indexability",
    "discoverable",
    "reachable",
    "accessible to crawlers",
    "pages crawled",
    "bot-blocking",
    "bot blocking",
    "rendering limitations",
    "rendering constraints",
    "indexing key pages",
    "discovering and indexing",
    "discovery of",
    "under-indexed",
    "not reliably rendered",
    "can't reliably access",
    "cannot reliably access",
    "crawlers can't",
    "crawlers cannot",
]


def _statement_is_about_crawl_access(text: str) -> bool:
    """
    Check if a constraint statement is primarily about crawl access.

    Returns True if 2+ crawl-access keywords appear in the text.
    """
    if not text:
        return False
    text_lower = text.lower()
    matches = sum(1 for kw in _CRAWL_STATEMENT_KEYWORDS if kw in text_lower)
    return matches >= 2


def _filter_scraper_limited_constraints(shortlist: list, issues: list, audit: dict) -> list:
    """
    Remove crawlability/reachability constraints when the audit is scraper-limited.

    When a scraper can only reach 1-2 pages due to bot-blocking or JS-rendering,
    crawl access issues are a SCRAPER limitation, not a confirmed site problem.
    Diagnosing them as the primary constraint is misleading.

    Returns filtered shortlist. Falls back to 'content' if all candidates removed.
    """
    if not _is_scraper_limited(audit):
        return shortlist

    filtered = list(shortlist)

    # Always remove 'crawl' — crawl issues are the scraper's limitation
    if "crawl" in filtered:
        logger.info("[constraint_filter] Removed 'crawl' candidate — scraper limitation, not confirmed site issue")
        filtered.remove("crawl")

    # Remove 'technical' only if technical issues are primarily about access/reachability
    if "technical" in filtered:
        tech_issues = [
            i for i in issues
            if isinstance(i, dict) and _map_issue_category(i.get("category")) == "technical"
        ]
        if tech_issues:
            access_count = sum(1 for i in tech_issues if _issue_is_about_crawl_access(i))
            if access_count > len(tech_issues) / 2:
                logger.info(
                    f"[constraint_filter] Removed 'technical' candidate — "
                    f"{access_count}/{len(tech_issues)} technical issues are about crawl access"
                )
                filtered.remove("technical")

    if not filtered:
        logger.info("[constraint_filter] All candidates removed — falling back to 'content'")
        filtered = [DEFAULT_CONSTRAINT_CATEGORY]

    return filtered


# -----------------------------------------------------------------------------
# Main Worker Logic
# -----------------------------------------------------------------------------


def _determine_primary_constraint(audit: dict, llm, store=None) -> dict:
    """
    Determine the primary SEO constraint for an audit.

    Args:
        audit: The SEO audit artifact.
        llm: LLM provider instance.
        store: Optional JsonStore for stability bias (previous audit lookup).

    Returns:
        Primary constraint dict with required structure.

    Raises:
        NoValidConstraintError: If no valid constraint can be determined.
    """
    if not isinstance(audit, dict):
        raise NoValidConstraintError("Invalid audit object provided")

    domain = _safe_str(audit.get("domain"), "unknown.com")
    issues = audit.get("issues", [])
    analysis = audit.get("analysis", {})
    intake_provenance = audit.get("intake_provenance", {})

    if not isinstance(issues, list):
        issues = []
    if not isinstance(analysis, dict):
        analysis = {}
    if not isinstance(intake_provenance, dict):
        intake_provenance = {}

    scraper_limited = _is_scraper_limited(audit)
    page_samples = _safe_get(audit, "inputs", "page_samples", default=[])
    page_count = len(page_samples) if isinstance(page_samples, list) else 0

    shortlist, shortlist_scores = _build_shortlist(issues)

    # Deterministic filter: remove crawlability constraints when scraper-limited
    shortlist = _filter_scraper_limited_constraints(shortlist, issues, audit)

    # Stability bias: prefer previous C1 category when top-2 are close
    shortlist = _apply_stability_bias(shortlist, shortlist_scores, domain, store)

    confidence, confidence_basis = _calculate_confidence(
        shortlist, issues, intake_provenance
    )

    # Build competitor context from SERP evidence
    comp_context = _build_competitor_context(audit)

    prompt = _build_selection_prompt(
        domain, shortlist, issues, analysis, intake_provenance,
        page_count=page_count,
        competitor_context=comp_context,
    )

    try:
        response = _call_llm(llm, prompt)
    except Exception as e:
        response = ""
        confidence_basis.append(f"LLM generation failed: {type(e).__name__}")
        confidence = max(0.15, confidence - 0.2)

    result = _parse_llm_response(response, shortlist, issues)

    # Post-LLM filter: even if the shortlist allowed "technical", the LLM may
    # have written a statement that is actually about crawl access/reachability.
    # When scraper-limited, reject it and fall back to a non-crawl constraint.
    if scraper_limited and _statement_is_about_crawl_access(result.get("statement", "")):
        logger.info(
            "[constraint_filter] Removed crawl-related constraint — "
            "scraper limitation detected in statement text: %s",
            result.get("statement", "")[:120],
        )
        # Build a non-crawl shortlist: exclude "crawl" and "technical"
        # (since the LLM chose technical but made it about crawl)
        fallback_shortlist = [c for c in shortlist if c not in ("crawl", "technical")]
        if not fallback_shortlist:
            fallback_shortlist = [DEFAULT_CONSTRAINT_CATEGORY]

        # Re-run LLM with tighter shortlist
        confidence_basis.append("Crawl-related constraint filtered — re-selected from on-page/content candidates")
        fallback_prompt = _build_selection_prompt(
            domain, fallback_shortlist, issues, analysis, intake_provenance,
            page_count=page_count,
            competitor_context=comp_context,
        )
        try:
            fallback_response = _call_llm(llm, fallback_prompt)
        except Exception:
            fallback_response = ""

        result = _parse_llm_response(fallback_response, fallback_shortlist, issues)

    # Post-LLM quality gate: validate the constraint statement reads as a
    # business-level growth limiter, not a technical formatting fix.
    # Only attempt rewrite when crawl coverage is limited (≤ 2 pages).
    if 0 < page_count <= 2:
        needs_rewrite, rewrite_reason = _constraint_needs_rewrite(result.get("statement", ""))
        if needs_rewrite:
            logger.info(
                "[constraint_quality] Statement needs rewrite (%s): %s",
                rewrite_reason,
                result.get("statement", "")[:120],
            )
            rewrite_prompt = _build_rewrite_prompt(
                domain,
                result.get("statement", ""),
                result.get("why_this_is_primary", ""),
                rewrite_reason,
            )
            try:
                rewrite_response = _call_llm(llm, rewrite_prompt)
                rewrite_str = _safe_str(rewrite_response, "")
                for rline in rewrite_str.strip().split("\n"):
                    rline = rline.strip()
                    if rline.startswith("STATEMENT:"):
                        new_statement = rline.replace("STATEMENT:", "").strip()
                        if new_statement and len(new_statement.split()) >= 15:
                            result["statement"] = new_statement[:500]
                            logger.info("[constraint_quality] Rewritten: %s", new_statement[:120])
                    elif rline.startswith("THIS_MEANS:"):
                        new_means = rline.replace("THIS_MEANS:", "").strip()
                        if new_means:
                            result["this_means"] = new_means[:300]
            except Exception as e:
                logger.warning("[constraint_quality] Rewrite failed: %s", e)

    result["confidence"] = confidence
    result["confidence_basis"] = confidence_basis

    return result


# -----------------------------------------------------------------------------
# Worker Execution
# -----------------------------------------------------------------------------


def run_once(store: JsonStore) -> dict:
    """
    Execute one pass of the primary constraint worker.

    Iterates all audits in seo_audits, determines primary constraint,
    and saves results back to the audit record.

    Args:
        store: JsonStore instance.

    Returns:
        Execution summary dict.
    """
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "errors": [],
    }

    try:
        llm = get_audit_model()
    except Exception as e:
        error_msg = f"Failed to get LLM provider: {type(e).__name__}: {e}"
        print(f"[primary_constraint_worker] ERROR: {error_msg}")
        result["errors"].append(error_msg)
        result["failed"] += 1
        return result

    model_info = get_model_info(llm)

    try:
        all_audits = store.list_all("seo_audits")
    except Exception as e:
        error_msg = f"Failed to list audits: {type(e).__name__}: {e}"
        print(f"[primary_constraint_worker] ERROR: {error_msg}")
        result["errors"].append(error_msg)
        result["failed"] += 1
        return result

    if not isinstance(all_audits, list):
        all_audits = []

    print(f"[primary_constraint_worker] Found {len(all_audits)} audit(s)")
    print(f"[C1] model={model_info['model_used']} provider={model_info['provider_used']}")

    for audit in all_audits:
        if not isinstance(audit, dict):
            continue

        audit_id = _safe_str(audit.get("id"), "unknown")
        domain = _safe_str(audit.get("domain"), "unknown")

        existing = audit.get("primary_constraint")
        if existing:
            print(f"[primary_constraint_worker] Skipping {domain} - already has primary_constraint")
            continue

        result["processed"] += 1
        print(f"[primary_constraint_worker] Processing: {domain} ({audit_id})")

        try:
            primary_constraint = _determine_primary_constraint(audit, llm, store=store)
            primary_constraint["model_used"] = model_info["model_used"]
            primary_constraint["provider_used"] = model_info["provider_used"]

            constraint_type = primary_constraint.get("type", "unknown")
            constraint_confidence = primary_constraint.get("confidence", 0)
            constraint_statement = _safe_str(primary_constraint.get("statement"), "")[:80]

            print(f"[primary_constraint_worker]   Primary constraint: {constraint_type}")
            print(f"[primary_constraint_worker]   Confidence: {constraint_confidence}")
            print(f"[primary_constraint_worker]   Statement: {constraint_statement}...")

            updated_audit = dict(audit)
            updated_audit["primary_constraint"] = primary_constraint
            updated_audit["updated_at"] = _now_iso()

            store.save("seo_audits", updated_audit)

            print("[primary_constraint_worker]   Saved to audit record")

            result["succeeded"] += 1

        except NoValidConstraintError as e:
            error_msg = f"No valid constraint for {domain}: {e}"
            print(f"[primary_constraint_worker]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

        except Exception as e:
            error_msg = f"Failed to process {domain}: {type(e).__name__}: {e}"
            print(f"[primary_constraint_worker]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[primary_constraint_worker] Complete: {result['succeeded']}/{result['processed']} succeeded")

    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Command-line interface for primary constraint determination.

    Usage:
        python -m engine.workers.primary_constraint_worker
        python -m engine.workers.primary_constraint_worker --data-path ./my_data
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Primary Constraint Worker - Determine single primary constraint",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to the JSON data directory (default: ./data)",
    )

    args = parser.parse_args()

    print(f"[primary_constraint_worker] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store)

    if result["failed"] > 0:
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
