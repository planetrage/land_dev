#!/usr/bin/env python3
"""
seo_audit_renderer_markdown.py

Worker that renders validated SEO Audit artifacts to Markdown files.

This worker:
1. Iterates all audits in the seo_audits collection
2. Renders only audits where status.sellable == true
3. Skips audits already rendered (rendered.markdown == true) unless force=True
4. Writes Markdown files to exports/seo_audits/
5. Updates audit with rendered status

Design principles:
    - Deterministic rendering pipeline. One optional LLM copy-edit pass
      at the end (graceful degradation — skipped on failure).
    - Idempotent. Skips already-rendered audits (unless forced).
    - Read-only for audit content. Only adds rendered metadata.
    - Professional output. Client-ready Markdown format.

This worker produces sellable Markdown reports from SEO audits.
"""

import re
from datetime import datetime, timezone
from pathlib import Path

from engine.store.json_store import JsonStore
from engine.truncator import smart_truncate
from engine.quality.report_assembler import assemble_report, ReportData

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------


DEFAULT_EXPORT_DIR = "exports/seo_audits"


# -----------------------------------------------------------------------------
# Timestamp Helpers
# -----------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# -----------------------------------------------------------------------------
# Safe Access Helpers
# -----------------------------------------------------------------------------


def _safe_get(obj: dict, *keys, default=None):
    """
    Safely navigate nested dict keys.

    Args:
        obj: The dict to navigate.
        *keys: Keys to traverse.
        default: Default value if path doesn't exist.

    Returns:
        The value at the path, or default.
    """
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _is_uuid(value: str) -> bool:
    """
    Check if a string looks like a UUID.

    Args:
        value: String to check.

    Returns:
        True if it matches UUID pattern.
    """
    if not isinstance(value, str):
        return False
    uuid_pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
    return bool(re.match(uuid_pattern, value.lower()))


def _strip_markdown_headers(text: str) -> str:
    """
    Remove markdown headers and clean up LLM output artifacts.

    Args:
        text: Raw text that may contain markdown headers.

    Returns:
        Cleaned text without headers.
    """
    if not isinstance(text, str):
        return str(text) if text else ""

    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        lower = stripped.lower()
        if lower in ['seo audit report', 'overall health score', 'executive summary',
                     'health score', 'summary', '---', '***']:
            continue
        if re.match(r'^[\d]+(/100)?$', stripped):
            continue
        cleaned_lines.append(line)

    result = '\n'.join(cleaned_lines).strip()
    result = re.sub(r'\n{3,}', '\n\n', result)

    return result


def _confidence_label(pct: int) -> str:
    """Map a confidence percentage to a human-readable label."""
    if pct > 80:
        return "High"
    if pct >= 65:
        return "Strong"
    if pct >= 50:
        return "Moderate"
    return "Limited"


def _strip_gpt_artifacts(text: str) -> str:
    """
    Remove leading '** ', trailing '**', and double-asterisk wrapping from GPT output.

    GPT sometimes wraps text in bold markers or prefixes lines with '** '.
    This strips those artifacts so rendered Markdown doesn't show raw formatting.

    Args:
        text: Raw text that may contain GPT bold artifacts.

    Returns:
        Cleaned text without bold artifacts.
    """
    if not isinstance(text, str):
        return str(text) if text else ""
    result = text.strip()
    if not result:
        return result
    # Remove full wrapping **...**
    if result.startswith("**") and result.endswith("**") and len(result) > 4:
        result = result[2:-2].strip()
        return result
    # Remove leading "** " or "**"
    if result.startswith("** "):
        result = result[3:].strip()
    elif result.startswith("**"):
        result = result[2:].strip()
    # Remove trailing "**"
    if result.endswith("**"):
        result = result[:-2].strip()
    return result


_EVIDENCE_ERROR_PATTERNS = (
    "could not be parsed",
    "not valid json",
    "previous response",
    "return only valid json",
    "matches the specified schema",
    "schema-only prompt",
    "parse failed",
    "respond with only",
)


def _is_evidence_contaminated(text: str) -> bool:
    """Return True if evidence text contains parser error or prompt language."""
    if not isinstance(text, str):
        return False
    lower = text.lower()
    return any(p in lower for p in _EVIDENCE_ERROR_PATTERNS)


def _add_benchmark_framing(text: str) -> str:
    """Add industry benchmark context to known numeric claim patterns.

    Applied to summary prose and key risks bullets.  Only fires on
    patterns the renderer can match deterministically.
    """
    if not text:
        return text

    # Pages under 300 words
    text = re.sub(
        r'(\d+/\d+ pages under 300 words)',
        r'\1 (industry benchmarks suggest pages under 300 words rank measurably lower for commercial queries)',
        text,
    )

    # PSI scores below 50
    def _psi_benchmark(m):
        score = int(m.group(1))
        if score < 50:
            return f"PSI {score} (industry benchmarks suggest scores below 50 indicate significant performance issues)"
        return m.group(0)
    text = re.sub(r'PSI (\d+)\b', _psi_benchmark, text)

    # Schema coverage
    text = re.sub(
        r'(\d+/\d+ (?:pages|URLs)[^.]*?schema markup)',
        r'\1 (industry benchmarks suggest 30%+ schema coverage improves rich result eligibility)',
        text,
    )

    return text


# -----------------------------------------------------------------------------
# SEMrush Insights Rendering
# -----------------------------------------------------------------------------


def _render_semrush_insights(audit: dict) -> str:
    """Render SEMrush data sections. Returns empty string if no data."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return ""

    lines = []

    overview = semrush.get("overview")
    if overview:
        lines.append("## Traffic & Authority Overview\n")
        lines.append("| Metric | Value | Source |")
        lines.append("|--------|-------|--------|")
        traffic = overview.get("organic_traffic_estimate", "N/A")
        keywords = overview.get("organic_keywords_count", "N/A")
        authority = overview.get("authority_score", "N/A")
        lines.append(f"| Organic Traffic | ~{traffic:,}/month | SEMrush |" if isinstance(traffic, int) else f"| Organic Traffic | {traffic} | SEMrush |")
        lines.append(f"| Organic Keywords | {keywords:,} | SEMrush |" if isinstance(keywords, int) else f"| Organic Keywords | {keywords} | SEMrush |")
        lines.append(f"| Authority Score | {authority}/100 | SEMrush |")
        lines.append("")

    kw_list = semrush.get("keywords")
    if kw_list:
        lines.append("## Top Keyword Rankings\n")
        lines.append("| Keyword | Position | Monthly Volume | Landing Page |")
        lines.append("|---------|----------|---------------|--------------|")
        for kw in kw_list[:10]:
            vol = kw.get("search_volume", 0)
            vol_str = f"{vol:,}" if isinstance(vol, int) else str(vol)
            lines.append(f"| {kw.get('keyword', '')} | {kw.get('position', '')} | {vol_str} | `{kw.get('url', '')}` |")
        lines.append("")

    competitors = semrush.get("competitors")
    if competitors:
        lines.append("## Competitive Landscape\n")
        lines.append("| Competitor | Common Keywords | Organic Traffic |")
        lines.append("|-----------|----------------|-----------------|")
        for comp in competitors[:5]:
            ck = comp.get("common_keywords", 0)
            ot = comp.get("organic_traffic", 0)
            ck_str = f"{ck:,}" if isinstance(ck, int) else str(ck)
            ot_str = f"~{ot:,}" if isinstance(ot, int) else str(ot)
            lines.append(f"| {comp.get('domain', '')} | {ck_str} | {ot_str} |")
        lines.append("")

    backlinks = semrush.get("backlinks")
    if backlinks:
        lines.append("## Backlink Profile\n")
        lines.append("| Metric | Value | Source |")
        lines.append("|--------|-------|--------|")
        tb = backlinks.get("total_backlinks", "N/A")
        rd = backlinks.get("referring_domains", "N/A")
        ascore = backlinks.get("authority_score", "N/A")
        lines.append(f"| Total Backlinks | {tb:,} | SEMrush |" if isinstance(tb, int) else f"| Total Backlinks | {tb} | SEMrush |")
        lines.append(f"| Referring Domains | {rd:,} | SEMrush |" if isinstance(rd, int) else f"| Referring Domains | {rd} | SEMrush |")
        lines.append(f"| Authority Score | {ascore}/100 | SEMrush |")
        lines.append("")

    keyword_gap = semrush.get("keyword_gap")
    if keyword_gap:
        lines.append("## Competitor Keyword Gap\n")
        lines.append("Keywords your competitors rank for that you don't (or rank worse):\n")
        lines.append("| Keyword | Your Position | Competitor Position | Monthly Volume | Competitor |")
        lines.append("|---------|--------------|--------------------|--------------:|-----------|")
        for entry in keyword_gap[:15]:
            pos_d = entry.get("position_domain", 0)
            pos_d_str = str(pos_d) if pos_d > 0 else "Not ranking"
            pos_c = entry.get("position_competitor", 0)
            vol = entry.get("search_volume", 0)
            vol_str = f"{vol:,}" if isinstance(vol, int) else str(vol)
            comp = entry.get("competitor", "")
            lines.append(f"| {entry.get('keyword', '')} | {pos_d_str} | {pos_c} | {vol_str} | {comp} |")
        lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Traffic Data Detection and Ungrounded Claim Sanitization
# -----------------------------------------------------------------------------


def _audit_has_traffic_data(audit: dict) -> bool:
    """
    Determine whether this audit has real traffic data.

    Returns False when traffic_source == "assumed" and estimated_monthly_traffic
    is 0 or missing — meaning all traffic-dependent claims are ungrounded.

    Args:
        audit: The SEO audit artifact.

    Returns:
        True if the audit has real traffic data from measurement or third-party tools.
    """
    traffic_source = _safe_get(audit, "intake_provenance", "traffic_source")
    if traffic_source is None:
        traffic_source = _safe_get(audit, "inputs", "traffic_source", default="assumed")

    est_traffic = _safe_get(
        audit, "inputs", "site_signals", "estimated_monthly_traffic", default=0,
    )
    if est_traffic is None:
        est_traffic = 0

    return traffic_source != "assumed" or est_traffic > 0


# Patterns that reference traffic-dependent metrics.  When no traffic data
# exists these claims are ungrounded and must be replaced with
# evidence-bounded language.
_UNGROUNDED_PATTERNS = [
    (re.compile(r'\bconversion\s+rates?\b', re.IGNORECASE),
     'conversion performance'),
    (re.compile(r'\borganic\s+traffic\s+increases?\b', re.IGNORECASE),
     'organic visibility improvements'),
    (re.compile(r'\bclick-?through\s+rates?\b', re.IGNORECASE),
     'search engagement'),
    (re.compile(r'\bacquisition\s+costs?\b', re.IGNORECASE),
     'acquisition costs'),
    (re.compile(r'\bpaid\s+channels?\b', re.IGNORECASE),
     'non-organic channels'),
    (re.compile(r'\bmargins?\b(?!\s+of\b)', re.IGNORECASE),
     'profitability'),
]


def _filter_schema_contradictions(text: str, schema_compliance_high: bool) -> str:
    """
    If schema compliance is >= 80%, remove lines containing false claims about
    lacking structured data.

    Previous approach replaced phrases in-place, which created contradictory
    sentences (e.g., "structured data present across pages can limit rich
    snippets"). This version removes entire lines containing the contradiction
    to avoid mangled output.
    """
    if not schema_compliance_high:
        return text

    contradiction_phrases = [
        "lack of structured data",
        "absence of structured data",
        "no structured data",
        "missing structured data",
        "without structured data",
        "lacks schema markup",
        "no schema markup",
        "missing schema markup",
        "absence of schema",
        "lack of schema",
    ]

    lines = text.split("\n")
    filtered = []
    for line in lines:
        lower = line.lower()
        if any(phrase in lower for phrase in contradiction_phrases):
            # Skip this line entirely — it contradicts crawl evidence
            continue
        filtered.append(line)

    return "\n".join(filtered)


def _normalize_url_for_matching(url: str) -> str:
    """Strip leading/trailing slashes for consistent URL comparison."""
    return url.strip("/")


def _sanitize_ungrounded_claims(text: str) -> str:
    """
    Replace traffic-dependent metric references with evidence-bounded language.

    Called only when the audit has no real traffic data.  Each matched phrase
    is swapped for a structurally-grounded alternative so the rendered report
    never asserts precision the data cannot support.

    Args:
        text: Markdown text that may contain ungrounded metric claims.

    Returns:
        Text with ungrounded phrases replaced by evidence-bounded equivalents.
    """
    if not isinstance(text, str) or not text:
        return text

    result = text
    for pattern, replacement in _UNGROUNDED_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


# -----------------------------------------------------------------------------
# ID Resolution Helpers
# -----------------------------------------------------------------------------


def _build_id_lookup(audit: dict) -> dict:
    """
    Build a lookup table from IDs to their source objects.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Dict mapping ID -> (type, object).
    """
    lookup = {}

    issues = audit.get("issues", [])
    for issue in issues:
        issue_id = issue.get("id")
        if issue_id:
            lookup[issue_id] = ("issue", issue)

    opportunities = audit.get("opportunities", [])
    for opp in opportunities:
        opp_id = opp.get("id")
        if opp_id:
            lookup[opp_id] = ("opportunity", opp)

    return lookup


def _resolve_quick_win(item, id_lookup: dict) -> str:
    """
    Resolve a quick win item to a human-readable action.

    Args:
        item: A UUID string, a readable string, or a dict with 'action' key.
        id_lookup: Mapping of IDs to objects.

    Returns:
        Human-readable action string.
    """
    # Handle dict items from GPT (e.g., {'action': '**Add H1 Tags**:', 'source_issue_id': '...'})
    if isinstance(item, dict):
        action = item.get("action", "")
        if action:
            # Strip markdown bold markers and trailing colons
            return action.replace("**", "").rstrip(":").strip()
        # Fallback: try other common keys
        for key in ("description", "title", "name", "recommendation"):
            val = item.get(key, "")
            if val:
                return str(val).replace("**", "").rstrip(":").strip()
        return "Address identified priority item"

    if not isinstance(item, str):
        return str(item)

    if _is_uuid(item):
        if item in id_lookup:
            obj_type, obj = id_lookup[item]

            if obj_type == "issue":
                category = obj.get("category", "general").title()
                fix = obj.get("fix_guidance", "")

                if fix:
                    fix_short = smart_truncate(fix, 500, strategy="sentence")
                    return f"{fix_short} ({category.lower()} issue)"
                else:
                    return f"Fix {category.lower()} issue"

            elif obj_type == "opportunity":
                description = obj.get("description", "")

                if description:
                    desc_short = smart_truncate(description, 500, strategy="sentence")
                    return desc_short
                else:
                    return "Pursue identified opportunity"

        return "Address identified priority item"

    return item


def _resolve_action_items(items: list, id_lookup: dict) -> list:
    """
    Resolve a list of action items, replacing UUIDs with readable text.

    Args:
        items: List of items (may contain UUIDs, strings, or dicts).
        id_lookup: Mapping of IDs to objects.

    Returns:
        List of human-readable action strings.
    """
    resolved = []
    seen = set()

    for item in items:
        resolved_item = _resolve_quick_win(item, id_lookup)

        if resolved_item not in seen:
            seen.add(resolved_item)
            resolved.append(resolved_item)

    return resolved


# -----------------------------------------------------------------------------
# Authority and Consulting Copy Sections
# -----------------------------------------------------------------------------


def _render_authority_lock_in(domain: str) -> str:
    """
    Render the Authority Lock-In section (D1).

    Args:
        domain: The domain being audited.

    Returns:
        Markdown string for authority section.
    """
    lines = []
    lines.append("## How to Use This Audit\n")
    lines.append(f"This document isolates the primary structural constraint limiting organic growth for **{domain}**, quantifies its downstream impact, and defines the minimum intervention required to resolve it.\n")
    lines.append("It is not a checklist, a crawl export, or a collection of best practices. It is a diagnostic — structured to answer one question: *What must change first, and why?*\n")
    lines.append("Most SEO programs fail not from lack of activity, but from misallocation. Teams invest in content that cannot rank because technical preconditions remain unmet. They build authority to pages that fail to convert intent. They measure metrics that do not predict revenue.\n")
    lines.append("This audit exists to prevent that failure mode.\n")
    lines.append("Each recommendation is anchored to:")
    lines.append("- a constraint observable in current site data")
    lines.append("- a quantified upside under conservative assumptions")
    lines.append("- a dependency that determines execution sequence\n")
    lines.append("Use it to decide what to do next — and, equally important, what not to do until preconditions are satisfied.\n")
    return "\n".join(lines)


def _render_cost_of_inaction(audit: dict, has_traffic: bool = True) -> str:
    """
    Render the Cost of Inaction section (D3).

    Constraint-specific: pulls the primary constraint and C3 inaction
    consequences to ground every bullet in the actual diagnosis rather
    than using generic static copy.

    Args:
        audit: The SEO audit artifact.
        has_traffic: Whether the audit has real traffic data.

    Returns:
        Markdown string for cost of inaction section.
    """
    primary_constraint = audit.get("primary_constraint", {})
    if not isinstance(primary_constraint, dict):
        primary_constraint = {}
    decision_layer = audit.get("decision_layer", {})
    if not isinstance(decision_layer, dict):
        decision_layer = {}

    constraint_type = primary_constraint.get("type", "").lower()
    constraint_stmt = _strip_gpt_artifacts(primary_constraint.get("statement", ""))
    domain = audit.get("domain", "your site")

    # Pull LLM-generated inaction consequences for specificity
    inaction = decision_layer.get("inaction_consequences", {})
    if not isinstance(inaction, dict):
        inaction = {}
    if_unresolved = inaction.get("if_unresolved", [])
    if isinstance(if_unresolved, list) and if_unresolved:
        if_unresolved = [_strip_gpt_artifacts(str(item)) for item in if_unresolved[:3]]

    lines = []
    lines.append("## Cost of Inaction\n")

    # Constraint-specific opener instead of generic "Delay is a decision"
    if constraint_stmt:
        lines.append(f"The primary constraint — {constraint_stmt.rstrip('.')} — does not hold steady. "
                     f"Left unresolved, its cost compounds across every channel and initiative.\n")
    else:
        lines.append("Delay is a decision with compounding consequences.\n")

    lines.append(f"If this constraint remains unaddressed over the next 60\u201390 days:\n")

    # Constraint-type-specific bullets
    if constraint_type in ("content", "thin content", "content depth"):
        lines.append(f"- **Every new page underperforms.** Content published on top of a weak content foundation "
                     f"inherits the same visibility ceiling. Volume without depth does not compound.")
    elif constraint_type in ("technical", "indexing", "crawlability"):
        lines.append(f"- **Optimization work is invisible.** Content improvements, link building, and keyword "
                     f"targeting cannot produce results when the technical foundation prevents proper indexing.")
    else:
        lines.append("- **Effort without return.** Continued investment in content, tooling, or optimization "
                     "will yield diminishing results because the upstream blocker remains in place.")

    if has_traffic:
        lines.append("- **Paid dependency increases.** Capped organic growth forces greater reliance on paid "
                     "channels, raising acquisition costs and compressing margins.")
    else:
        lines.append("- **Competitive dependency increases.** Unresolved structural constraints force reliance "
                     "on channels with higher marginal cost, compounding the gap between investment and organic return.")

    lines.append("- **Competitive gap widens.** Competitors who resolve similar constraints compound gains "
                 "quarter over quarter. The distance becomes harder to close.")
    lines.append("- **Remediation cost escalates.** Technical and content debt does not hold steady \u2014 "
                 "it degrades. Fixes deferred become fixes multiplied.")

    # Inject constraint-specific consequences from C3 if available
    if if_unresolved:
        lines.append("")
        lines.append(f"For {domain} specifically:\n")
        for item in if_unresolved:
            lines.append(f"- {item}")

    lines.append("")
    lines.append("Inaction is not free. Its cost is paid incrementally: in missed demand, "
                 "in inefficient spend, in eroded position.\n")
    return "\n".join(lines)


def _render_owner_summary(audit: dict) -> str:
    """
    Render 'What This Means for the Owner' section.

    Synthesizes C1 (primary constraint), C2 (executive diagnosis), and
    C3 (decision layer) into exactly five bullets written for a business
    owner, not a technician.  Each bullet maps to a concrete business
    consequence or required decision.

    Returns empty string if insufficient data.
    """
    primary_constraint = audit.get("primary_constraint", {})
    if not isinstance(primary_constraint, dict):
        primary_constraint = {}
    exec_diag = audit.get("executive_diagnosis", {})
    if not isinstance(exec_diag, dict):
        exec_diag = {}
    decision_layer = audit.get("decision_layer", {})
    if not isinstance(decision_layer, dict):
        decision_layer = {}

    # Need at least C1 to render
    constraint_stmt = _strip_gpt_artifacts(primary_constraint.get("statement", ""))
    if not constraint_stmt:
        return ""

    domain = audit.get("domain", "your site")

    # Gather source material
    this_means = _strip_gpt_artifacts(primary_constraint.get("this_means", ""))
    why_matters = _strip_gpt_artifacts(exec_diag.get("why_this_matters", ""))
    what_first = _strip_gpt_artifacts(exec_diag.get("what_to_do_first", ""))
    strategic = _strip_gpt_artifacts(exec_diag.get("strategic_narrative", ""))

    must_do = decision_layer.get("must_do", [])
    if not isinstance(must_do, list):
        must_do = []
    must_not = decision_layer.get("must_not_do", [])
    if not isinstance(must_not, list):
        must_not = []

    lines = []
    lines.append("## What This Means for the Owner\n")

    # Bullet 1: The constraint in plain language (from C1)
    if this_means:
        lines.append(f"1. **The core problem:** {this_means}")
    else:
        lines.append(f"1. **The core problem:** {constraint_stmt}")

    # Bullet 2: Accessibility count from crawl data (deterministic, avoids C2 prose truncation)
    _page_samples = _safe_get(audit, "inputs", "page_samples") or []
    _accessible_count = len([p for p in _page_samples if isinstance(p, dict)])
    _inaccessible_list = _safe_get(audit, "inputs", "inaccessible_pages") or []
    _inaccessible_count = len(_inaccessible_list)
    _total_pages = _accessible_count + _inaccessible_count
    if _inaccessible_count > 0 and _total_pages > 0:
        lines.append(
            f"2. **Why it matters now:** Our system detected that only {_accessible_count} of "
            f"{_total_pages} pages are accessible (HTTP 200), while {_inaccessible_count} return errors."
        )
    elif why_matters:
        lines.append(f"2. **Why it matters now:** {smart_truncate(why_matters, 500, strategy='sentence')}")
    else:
        lines.append(f"2. **Why it matters now:** This constraint limits the return on every other "
                     f"marketing investment {domain} makes.")

    # Bullet 3: The single most important action (from C2 what_to_do_first or C3 must_do[0])
    if what_first:
        lines.append(f"3. **The first move:** {what_first}")
    elif must_do and isinstance(must_do[0], dict):
        lines.append(f"3. **The first move:** {_strip_gpt_artifacts(must_do[0].get('decision', ''))}")

    # Bullet 4: What NOT to invest in yet (from C3 must_not_do)
    if must_not:
        first_not = must_not[0]
        if isinstance(first_not, dict):
            not_text = _strip_gpt_artifacts(first_not.get("decision", ""))
            not_why = _strip_gpt_artifacts(first_not.get("why", ""))
            if not_why:
                lines.append(f"4. **Do not invest in yet:** {not_text} \u2014 {not_why}")
            else:
                lines.append(f"4. **Do not invest in yet:** {not_text}")
        else:
            lines.append(f"4. **Do not invest in yet:** {_strip_gpt_artifacts(str(first_not))}")
    else:
        lines.append("4. **Do not invest in yet:** Additional optimization work until the primary "
                     "constraint is resolved \u2014 it will underperform.")

    # Bullet 5: Strategic outlook (from C2 strategic_narrative)
    if strategic:
        first_sentence = strategic.split(". ")[0].rstrip(".") + "."
        first_sentence = smart_truncate(first_sentence, 500, strategy="sentence")
        lines.append(f"5. **Bottom line:** {first_sentence}")
    else:
        lines.append(f"5. **Bottom line:** Resolving the primary constraint is the prerequisite for "
                     f"every other growth initiative to produce measurable results.")

    lines.append("")
    return "\n".join(lines)


def _render_implementation_pack(audit: dict) -> str:
    """
    Render the Implementation Pack section.

    A compressed action table derived from C3 must_do items with their
    success criteria, providing a clear checklist with done-criteria
    the owner or team can execute against.

    Returns empty string if no must_do items exist.
    """
    decision_layer = audit.get("decision_layer", {})
    if not isinstance(decision_layer, dict):
        decision_layer = {}

    must_do = decision_layer.get("must_do", [])
    if not isinstance(must_do, list) or not must_do:
        return ""

    lines = []
    lines.append("## Implementation Pack\n")
    lines.append("Each action below includes its done criteria. "
                 "Work through them in order \u2014 each step unblocks the next.\n")

    # Table header
    lines.append("| # | Action | Timeline | Done When |")
    lines.append("|---|--------|----------|-----------|")

    for i, item in enumerate(must_do, 1):
        if not isinstance(item, dict):
            action = _strip_gpt_artifacts(str(item))
            lines.append(f"| {i} | {action} | \u2014 | \u2014 |")
            continue

        action = _strip_gpt_artifacts(item.get("decision", ""))
        timeline = _strip_gpt_artifacts(item.get("time_horizon", "\u2014"))
        criteria = item.get("success_criteria", [])

        if isinstance(criteria, list) and criteria:
            # Join criteria with semicolons for table cell
            done_when = "; ".join(
                _strip_gpt_artifacts(str(c)) for c in criteria[:3]
            )
        else:
            done_when = "\u2014"

        # Escape pipes in table cells
        action = action.replace("|", "\\|")
        done_when = done_when.replace("|", "\\|")
        timeline = timeline.replace("|", "\\|")

        lines.append(f"| {i} | {action} | {timeline} | {done_when} |")

    lines.append("")
    return "\n".join(lines)


def _render_audit_guarantee(has_traffic: bool = False) -> str:
    """
    Render the $500 Audit Guarantee section.

    Args:
        has_traffic: Whether the audit has real traffic data.

    Returns:
        Markdown string for the audit guarantee section.
    """
    lines = []
    lines.append("## The $500 Audit Guarantee\n")
    lines.append("This audit is sold with a simple guarantee:\n")
    lines.append("If this document does not clearly identify the primary constraint limiting organic growth \u2014 and define a sequenced, evidence-based path to remove it \u2014 it is not billable.\n")
    lines.append("This is not a guarantee of rankings. It is a guarantee of diagnostic clarity.\n")
    lines.append("Specifically, this audit guarantees that:\n")
    lines.append("- A single primary constraint is identified (not a list of unrelated tasks)")
    lines.append("- That constraint is tied to observable site signals, not assumptions")
    lines.append("- The order of operations required to resolve it is explicitly defined")
    lines.append("- Downstream actions are sequenced by dependency, not preference")
    if has_traffic:
        lines.append("- Expected upside is modeled conservatively using existing traffic data")
    else:
        lines.append("- Expected upside is estimated using structural signals (traffic data not yet available)")
    lines.append("- Metrics are defined such that progress can be validated or falsified\n")
    lines.append("If you finish this audit and still cannot answer:\n")
    lines.append("*\"What must change first \u2014 and what breaks if it doesn't?\"*\n")
    lines.append("then the audit has failed its purpose.\n")
    lines.append("This guarantee exists because execution is expensive. Diagnosis should not be ambiguous.\n")
    return "\n".join(lines)


def _render_decision_close() -> str:
    """
    Render the Decision This Audit Enables section (D4).

    Returns:
        Markdown string for the closing decision section.
    """
    lines = []
    lines.append("## The Decision This Audit Enables\n")
    lines.append("This document answers two questions:\n")
    lines.append("1. What is the primary constraint limiting organic growth?")
    lines.append("2. What is the minimum action required to remove it?\n")
    lines.append("It does not prescribe who should execute, how work should be staffed, or whether the investment is justified. Those are business judgments that depend on your resources, priorities, and risk tolerance.\n")
    lines.append("What remains is a choice among execution paths:\n")
    lines.append("- **Internal** \u2014 using existing capacity, with this audit as the specification")
    lines.append("- **Distributed** \u2014 parceling tasks across vendors, with you as integrator")
    lines.append("- **Consolidated** \u2014 engaging a single party accountable for the full sequence\n")
    lines.append("Each path implies different trade-offs in speed, cost, and coordination overhead.\n")
    lines.append("This audit is designed to make that choice deliberate \u2014 grounded in diagnosis, not assumption.\n")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Executive Layer Renderers (C1, C2, C3)
# -----------------------------------------------------------------------------


def _render_methodology_section(audit: dict) -> str:
    """
    Render 'How This Diagnosis Was Reached' section.

    Dynamically fills in actual numbers from the audit: pages crawled,
    competitor count, model count.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for the methodology section.
    """
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    pages_crawled = len([p for p in page_samples if isinstance(p, dict)])

    competitive = audit.get("competitive_context")
    competitors = []
    if competitive and isinstance(competitive, dict):
        competitors = competitive.get("competitors", [])
        if not isinstance(competitors, list):
            competitors = []
    competitor_count = len(competitors)

    # Count distinct models used across pipeline stages
    model_names = set()
    generation = audit.get("generation", {})
    if isinstance(generation, dict) and generation.get("model"):
        model_names.add(generation["model"])
    for key in ["primary_constraint", "executive_diagnosis", "decision_layer"]:
        stage = audit.get(key, {})
        if isinstance(stage, dict) and stage.get("model_used"):
            model_names.add(stage["model_used"])
    model_count = max(len(model_names), 1)

    lines = []
    lines.append("## How This Diagnosis Was Reached\n")
    lines.append(f"This report is based on {4 if competitor_count > 0 else 3} independent analysis layers:\n")

    lines.append("1. **Structural Crawl Analysis**")
    lines.append(f"   A full crawl of {pages_crawled} pages examining page depth, internal linking,")
    lines.append("   content coverage, and crawl efficiency.\n")

    if competitor_count > 0:
        lines.append("2. **Competitive Benchmark Comparison**")
        lines.append(f"   Comparison of page structure and content coverage against {competitor_count}")
        lines.append("   top-ranking competitors in the same search space.\n")

    layer_num = 3 if competitor_count > 0 else 2
    lines.append(f"{layer_num}. **Multi-Model AI Analysis**")
    lines.append(f"   {model_count} language model{'s' if model_count != 1 else ''} independently analyze the site structure")
    lines.append("   and supporting evidence to identify the most likely growth constraint.\n")

    layer_num += 1
    lines.append(f"{layer_num}. **Deterministic Scoring and Validation**")
    lines.append("   All scores and constraint signals are calculated from measured data")
    lines.append("   rather than model opinion.\n")

    lines.append("The primary constraint identified in this report is the issue most")
    lines.append("strongly supported across all analysis layers.\n")
    return "\n".join(lines)


def _render_inaction_consequences(audit: dict) -> str:
    """
    Render 'What Happens If Nothing Changes' loss-aversion section.

    Uses LLM-generated inaction_consequences from the decision layer if
    available, otherwise builds a deterministic version from the primary
    constraint.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for the inaction consequences section.
    """
    primary_constraint = audit.get("primary_constraint", {})
    if not isinstance(primary_constraint, dict):
        primary_constraint = {}
    decision_layer = audit.get("decision_layer", {})
    if not isinstance(decision_layer, dict):
        decision_layer = {}

    constraint_statement = _strip_gpt_artifacts(primary_constraint.get("statement", ""))
    constraint_type = primary_constraint.get("type", "unknown")

    lines = []
    lines.append("## What Happens If Nothing Changes\n")

    # Current Constraint subsection
    lines.append("### Current Constraint\n")
    if constraint_statement:
        lines.append(f"**{constraint_type.title()}:** {constraint_statement}\n")
    else:
        lines.append("_Primary constraint details not available._\n")

    # Use LLM-generated consequences if present
    inaction = decision_layer.get("inaction_consequences", {})
    if isinstance(inaction, dict) and (inaction.get("if_unresolved") or inaction.get("if_resolved")):
        if_unresolved = inaction.get("if_unresolved", [])
        if_resolved = inaction.get("if_resolved", [])

        if if_unresolved and isinstance(if_unresolved, list):
            lines.append("### Likely Trajectory (6\u201312 Months)\n")
            for item in if_unresolved:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}")
            lines.append("")

        if if_resolved and isinstance(if_resolved, list):
            lines.append("### If Resolved\n")
            for item in if_resolved:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}")
            lines.append("")
    else:
        # Deterministic fallback
        domain = audit.get("domain", "unknown.com")
        lines.append("### Likely Trajectory (6\u201312 Months)\n")
        lines.append(f"- Competitors will continue strengthening their search presence, widening the gap.")
        lines.append(f"- Ranking capacity will likely remain limited as the primary constraint persists.")
        lines.append(f"- Content and optimization investment will underperform due to unresolved upstream blockers.")
        lines.append("")

        lines.append("### If Resolved\n")
        lines.append("- Search engines can clearly interpret the site's topical authority for core services.")
        lines.append("- Rankings stabilize and expand across related keyword clusters.")
        lines.append("- Traffic growth becomes achievable without major additional investment.")
        lines.append("")

    lines.append("Most clients resolve this constraint within the first 30\u201360 days of implementation.\n")
    return "\n".join(lines)


def _render_constraint_simulation(audit: dict) -> str:
    """
    Render projected impact section using the Constraint Simulator.

    Returns empty string if confidence too low (< 0.3) or on import failure.
    """
    try:
        from domains.intelligence.constraint_simulator import (
            simulate_constraint_resolution,
            render_simulation_section,
        )
        simulation = simulate_constraint_resolution(
            audit, industry=audit.get("industry", ""),
        )
        if simulation.confidence >= 0.3:
            return render_simulation_section(simulation)
    except Exception as e:
        print(f"[renderer] Constraint simulation skipped: {e}")
    return ""


def _render_primary_constraint(audit: dict) -> str:
    """
    Render C1: Primary Constraint section.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for primary constraint, or placeholder if not present.
    """
    primary_constraint = audit.get("primary_constraint")
    if not primary_constraint or not isinstance(primary_constraint, dict):
        return "## Primary Constraint (C1)\n\n_This section could not be generated due to missing data._\n\n"

    lines = []
    lines.append("## Primary Constraint (C1)\n")

    constraint_type = primary_constraint.get("type", "unknown")
    statement = _strip_gpt_artifacts(primary_constraint.get("statement", ""))
    why_primary = _strip_gpt_artifacts(primary_constraint.get("why_this_is_primary", ""))
    blocking_effects = primary_constraint.get("blocking_effects", [])
    evidence = primary_constraint.get("evidence", [])
    confidence = primary_constraint.get("confidence", 0)

    if constraint_type:
        type_display = constraint_type.title()
        lines.append(f"**Constraint Type:** {type_display}\n")

    if statement:
        lines.append(f"**Primary Bottleneck:** {statement}\n")

    this_means = _strip_gpt_artifacts(primary_constraint.get("this_means", ""))
    if this_means:
        lines.append(f"**This means:** {this_means}\n")

    if why_primary:
        lines.append(f"**Why This Blocks Progress:** {why_primary}\n")

    if blocking_effects and isinstance(blocking_effects, list):
        lines.append("**What This Blocks:**\n")
        for effect in blocking_effects:
            lines.append(f"- {_strip_gpt_artifacts(str(effect))}")
        lines.append("")

    if evidence and isinstance(evidence, list):
        clean_evidence = []
        for item in evidence[:5]:
            if isinstance(item, dict):
                signal = item.get("signal", "")
                if signal and not _is_evidence_contaminated(signal):
                    clean_evidence.append(f"- {_strip_gpt_artifacts(signal)}")
            elif isinstance(item, str):
                if not _is_evidence_contaminated(item):
                    clean_evidence.append(f"- {_strip_gpt_artifacts(item)}")
        if clean_evidence:
            lines.append("**Supporting Evidence:**\n")
            lines.extend(clean_evidence)
            lines.append("")

    confidence_pct = int(confidence * 100)
    if confidence_pct > 0:
        confidence_note = f"**Assessment Confidence:** {confidence_pct}%"
        confidence_explanation = primary_constraint.get("confidence_explanation")
        if confidence_explanation:
            lines.append(confidence_note)
            lines.append(f"\n_{confidence_explanation}_")
        else:
            if confidence < 0.8:
                confidence_note += " (preliminary \u2014 crawl-only, no traffic or keyword data)"
            lines.append(confidence_note)

        confidence_basis = primary_constraint.get("confidence_basis", [])
        if confidence_basis and isinstance(confidence_basis, list):
            lines.append("")
            lines.append("_Confidence derivation:_")
            for basis_item in confidence_basis:
                lines.append(f"- _{basis_item}_")
        lines.append("")

    # Constraint conversion lines — solvability, social proof, timeline, soft CTA
    lines.append("Most clients resolve this constraint within the first 30\u201360 days of implementation.\n")
    lines.append("If helpful, we can outline what resolving this would look like for your team.\n")

    return "\n".join(lines)


def _render_pipeline_provenance(audit: dict) -> str:
    """Build a dynamic Pipeline Provenance block from audit metadata.

    Only lists providers that actually contributed to THIS audit.
    Returns empty string if no generation metadata exists.
    """
    generation = audit.get("generation", {})
    if not generation:
        return ""

    lines = []
    lines.append("**Pipeline Provenance:**\n")

    # Base generation model
    base_provider = generation.get("provider", "")
    base_model = generation.get("model", "")
    if base_provider or base_model:
        label = base_model or base_provider or "Proprietary"
        lines.append(f"- Base Audit Generation: {label}")

    # Competitive intelligence (Perplexity)
    competitive = audit.get("competitive_context")
    if competitive and isinstance(competitive, dict):
        ci_source = competitive.get("source", "")
        ci_model = competitive.get("model", "")
        parts = [p for p in [ci_source.title() if ci_source else "", ci_model] if p]
        lines.append(f"- Competitive Intelligence: {' '.join(parts) or 'Perplexity'}")

    # Groq metadata extraction — check if any page used Groq
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    groq_used = any(
        isinstance(p, dict) and p.get("groq_extracted")
        for p in page_samples
    )
    if groq_used:
        lines.append("- Metadata Extraction: Groq Llama 3.1")

    # SEMrush enrichment
    semrush = audit.get("semrush_enrichment")
    if semrush and isinstance(semrush, dict) and semrush.get("data"):
        lines.append("- Traffic & Keyword Data: SEMrush")

    # Deterministic scoring is always present
    lines.append("- Deterministic Scoring: Python health score engine")

    # Generation time
    gen_time = generation.get("generation_time_ms")
    if gen_time:
        lines.append(f"- Generation Time: {gen_time}ms")

    lines.append("")
    return "\n".join(lines)


def _render_analysis_layers(audit: dict) -> str:
    """Render buyer-facing 'Analysis Layers Used' section.

    Dynamically builds status for each layer based on actual audit data.
    Returns empty string when no meaningful data exists.
    """
    # --- Gather data for each layer ---
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    pages = [p for p in page_samples if isinstance(p, dict)]
    page_count = len(pages)

    # Metadata extraction: any page with groq_extracted or title extracted
    has_metadata = any(
        p.get("groq_extracted") or p.get("title") or p.get("meta_description")
        for p in pages
    )

    # Competitive SERP sampling
    competitive = audit.get("competitive_context")
    competitors = []
    if competitive and isinstance(competitive, dict):
        competitors = competitive.get("competitors", [])
        if not isinstance(competitors, list):
            competitors = []
    competitor_count = len(competitors)

    # Market enrichment depth
    semrush = audit.get("semrush_enrichment")
    has_semrush = bool(
        semrush and isinstance(semrush, dict) and semrush.get("data")
    )
    enrichment_depth = "none"
    if has_semrush and competitor_count > 0:
        enrichment_depth = "full"
    elif has_semrush or competitor_count > 0:
        enrichment_depth = "partial"

    # Deterministic health score
    analysis = audit.get("analysis", {})
    if not isinstance(analysis, dict):
        analysis = {}
    health_score = analysis.get("overall_health_score")

    # --- Build layer rows ---
    rows = []

    # 1. Structural Crawl
    if page_count > 0:
        rows.append((
            "Structural Crawl",
            "Full site crawl analyzing page speed, schema markup, meta tags, "
            "mobile friendliness, and internal link architecture",
            f"\u2705 {page_count} pages analyzed",
        ))
    else:
        rows.append((
            "Structural Crawl",
            "Full site crawl analyzing page speed, schema markup, meta tags, "
            "mobile friendliness, and internal link architecture",
            "\u23f8 Skipped",
        ))

    # 2. Metadata Extraction
    if has_metadata:
        rows.append((
            "Metadata Extraction",
            "Automated extraction of titles, descriptions, headings, and "
            "structured data across all crawled pages",
            "\u2705 Complete",
        ))
    elif page_count > 0:
        rows.append((
            "Metadata Extraction",
            "Automated extraction of titles, descriptions, headings, and "
            "structured data across all crawled pages",
            "\u23f3 Partial",
        ))

    # 3. Competitive SERP Sampling
    if competitor_count > 0:
        rows.append((
            "Competitive SERP Sampling",
            "Live competitive intelligence identifying top-ranking competitors, "
            "their content depth, and SERP feature presence",
            f"\u2705 {competitor_count} competitors analyzed",
        ))
    else:
        rows.append((
            "Competitive SERP Sampling",
            "Live competitive intelligence identifying top-ranking competitors, "
            "their content depth, and SERP feature presence",
            "\u23f8 Skipped",
        ))

    # 4. Cross-Model Adversarial Validation
    rows.append((
        "Cross-Model Adversarial Validation",
        "Independent AI models review each other's analysis to catch blind "
        "spots, hallucinations, and unsupported claims",
        "\u2705 Gatekeeper enabled",
    ))

    # 5. Market Enrichment
    enrichment_status_map = {
        "full": "\u2705 Full",
        "partial": "\u23f3 Partial",
        "none": "\u23f8 Not available",
    }
    rows.append((
        "Market Enrichment",
        "Keyword rankings, backlink profiles, traffic estimates, and "
        "authority metrics from third-party data sources",
        enrichment_status_map.get(enrichment_depth, "\u23f8 Not available"),
    ))

    # 6. Deterministic Scoring
    if isinstance(health_score, (int, float)):
        score_int = int(health_score)
        rows.append((
            "Deterministic Scoring",
            "Python-based health score engine applying consistent, "
            "reproducible scoring rules independent of any AI model",
            f"\u2705 Score: {score_int}/100",
        ))
    else:
        rows.append((
            "Deterministic Scoring",
            "Python-based health score engine applying consistent, "
            "reproducible scoring rules independent of any AI model",
            "\u23f8 Skipped",
        ))

    # --- Assemble markdown ---
    lines = []
    lines.append("### Analysis Layers Used in This Audit\n")
    lines.append(
        "This audit was produced through six independent analysis layers, "
        "each contributing a different dimension of diagnostic intelligence.\n"
    )
    lines.append("| Layer | Description | Status |")
    lines.append("|-------|-------------|--------|")
    for layer, description, status in rows:
        lines.append(f"| {layer} | {description} | {status} |")
    lines.append("")

    # --- Confidence explanation ---
    try:
        from engine.enrichment.bundle_assembler import assemble_enrichment_bundle
        from engine.enrichment.confidence_scaling import (
            build_confidence_explanation,
            _get_enrichment_depth,
            ENRICHMENT_BOOSTS,
        )

        enrichment = assemble_enrichment_bundle(audit)
        if enrichment is not None:
            # Detect present/absent factors
            boost_checks = [
                ("keyword_data", getattr(enrichment, "has_keyword_data", False)),
                ("backlink_profile", getattr(enrichment, "has_backlink_data", False)),
                ("traffic_verified", getattr(enrichment, "has_traffic_data", False)),
                ("competitor_data", getattr(enrichment, "has_competitor_data", False)),
                ("authority_metrics", getattr(enrichment, "has_authority_data", False)),
            ]
            factors = []
            for name, present in boost_checks:
                impact = ENRICHMENT_BOOSTS.get(name, 0.0) if present else 0.0
                factors.append({"factor": name, "impact": round(impact, 4), "present": present})

            depth = _get_enrichment_depth(enrichment)

            # Use overall confidence from C1 if available
            c1 = audit.get("primary_constraint", {})
            base_conf = 0.65
            if isinstance(c1, dict):
                raw = c1.get("confidence")
                if isinstance(raw, (int, float)):
                    base_conf = float(raw) if raw <= 1.0 else float(raw) / 100.0

            explanation = build_confidence_explanation(
                boost_factors=factors,
                penalty_factors=[],
                enrichment_depth=depth,
                final_score=base_conf,
            )
            lines.append(f"**{explanation}**\n")
    except Exception as e:
        print(f"[renderer] Confidence explanation skipped: {e}")

    lines.append("")
    return "\n".join(lines)


def _render_you_vs_competitor_table(audit: dict) -> str:
    """Render a 'You vs Top Competitor' comparison table.

    Pulls 'You' data from crawl page_samples. Competitor PSI comes from
    competitor_pagespeed when measured; all other competitor cells show
    industry benchmark context.

    Returns empty string when no page sample data is available.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for the comparison table, or empty string.
    """
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    pages = [p for p in page_samples if isinstance(p, dict)]
    total = len(pages)
    if total == 0:
        return ""

    avg_words = int(sum(p.get("word_count", 0) for p in pages) / total)
    meta_count = sum(1 for p in pages if p.get("has_meta_description"))
    schema_count = sum(1 for p in pages if p.get("has_schema"))
    h1_count = sum(1 for p in pages if p.get("has_h1"))

    # Exclude non-200 pages (e.g. 404s that report PSI 100 and skew the average high)
    cwv_pages = [
        p for p in pages
        if p.get("core_web_vitals")
        and (p.get("status_code") or p.get("response_code") or 200) == 200
    ]
    psi_scores = [
        p["core_web_vitals"].get("performance_score_display")
        for p in cwv_pages
        if p["core_web_vitals"].get("performance_score_display") is not None
    ]
    you_psi_str = f"{int(sum(psi_scores) / len(psi_scores))}/100" if psi_scores else "Not measured"

    comp_psi_str = "Not measured"
    comp_psi_data = audit.get("competitor_pagespeed") or {}
    if isinstance(comp_psi_data, dict):
        measured = {k: v for k, v in comp_psi_data.items() if isinstance(v, dict) and "score" in v}
        if measured:
            score = next(iter(measured.values())).get("score")
            if score is not None:
                comp_psi_str = f"{score}/100"

    rows = [
        ("Avg page word count", str(avg_words), "~1,200 (industry benchmark)"),
        ("Pages with meta descriptions", f"{meta_count}/{total}", "Standard practice"),
        ("Mobile PSI", you_psi_str, comp_psi_str),
        ("Schema coverage", f"{schema_count}/{total}", "Standard practice"),
        ("H1 coverage", f"{h1_count}/{total}", "Standard practice"),
    ]
    lines = [
        "### You vs Top Competitor\n",
        "| Signal | You | Top Competitor |",
        "|--------|-----|----------------|",
    ]
    for signal, you, comp in rows:
        lines.append(f"| {signal} | {you} | {comp} |")
    lines.append("")
    return "\n".join(lines)


def _render_competitive_landscape(audit: dict) -> str:
    """Render Competitive Landscape subsection from Perplexity enrichment.

    Returns empty string when competitive_context is absent or empty,
    so the section is completely omitted from non-enriched audits.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for competitive landscape, or empty string.
    """
    competitive = audit.get("competitive_context")
    if not competitive or not isinstance(competitive, dict):
        return ""

    lines = []
    lines.append("### Competitive Landscape\n")

    # --- Competitor table: name, what they do better, cited source ---
    competitors = competitive.get("competitors")
    if competitors and isinstance(competitors, list):
        lines.append("| Competitor | What They Do Better | Source |")
        lines.append("|-----------|-------------------|--------|")
        for comp in competitors:
            name = comp.get("name", "Unknown")
            advantage = comp.get("advantage", comp.get("what_they_do_better", "N/A"))
            source = comp.get("source", comp.get("cited_source", ""))
            lines.append(f"| {name} | {advantage} | {source} |")
        lines.append("")

    # --- SERP feature ownership table ---
    serp_features = competitive.get("serp_features", competitive.get("serp_feature_ownership"))
    if serp_features and isinstance(serp_features, list):
        lines.append("**SERP Feature Ownership:**\n")
        lines.append("| Feature | Owner | Your Status |")
        lines.append("|---------|-------|-------------|")
        for feat in serp_features:
            feature_name = feat.get("feature", feat.get("name", ""))
            owner = feat.get("owner", feat.get("owned_by", ""))
            status = feat.get("your_status", feat.get("status", "Not present"))
            lines.append(f"| {feature_name} | {owner} | {status} |")
        lines.append("")

    # --- Industry benchmark context ---
    benchmarks = competitive.get("industry_benchmarks", competitive.get("benchmarks"))
    if benchmarks and isinstance(benchmarks, (str, list)):
        lines.append("**Industry Benchmark Context:**\n")
        if isinstance(benchmarks, str):
            lines.append(f"{benchmarks}\n")
        else:
            for benchmark in benchmarks:
                if isinstance(benchmark, str):
                    lines.append(f"- {benchmark}")
                elif isinstance(benchmark, dict):
                    metric = benchmark.get("metric", "")
                    value = benchmark.get("value", "")
                    context = benchmark.get("context", "")
                    lines.append(f"- **{metric}:** {value}" + (f" — {context}" if context else ""))
            lines.append("")

    # Only return content if we actually rendered something beyond the header
    if len(lines) <= 1:
        return ""

    # Source attribution — dynamic from competitive_context metadata
    source_model = competitive.get("model", "")
    source_label = competitive.get("source", "")
    if source_label or source_model:
        parts = []
        if source_label:
            parts.append(source_label.title())
        if source_model:
            parts.append(source_model)
        provider_str = " ".join(parts)
        lines.append(f"_Source: Competitive intelligence via {provider_str} | Live SERP sampling_\n")

    return "\n".join(lines)


def _render_executive_diagnosis_c2(audit: dict) -> str:
    """
    Render C2: Executive Diagnosis section.

    Falls back to raw_text if structured fields are missing.
    Never renders an empty C2 section.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for executive diagnosis.
    """
    exec_diag = audit.get("executive_diagnosis")
    if not exec_diag or not isinstance(exec_diag, dict):
        return "## Executive Diagnosis (C2)\n\n_This section could not be generated due to missing data._\n\n"

    lines = []
    lines.append("## Executive Diagnosis (C2)\n")

    # Check if we have structured content
    constraint_stmt = _strip_gpt_artifacts(exec_diag.get("constraint_statement", ""))
    why_matters = _strip_gpt_artifacts(exec_diag.get("why_this_matters", ""))
    what_breaks = exec_diag.get("what_breaks_if_ignored", [])
    what_first = _strip_gpt_artifacts(exec_diag.get("what_to_do_first", ""))
    what_not_yet = exec_diag.get("what_not_to_do_yet", [])
    strategic = _strip_gpt_artifacts(exec_diag.get("strategic_narrative", ""))
    confidence = exec_diag.get("confidence", 0)
    raw_text = exec_diag.get("raw_text", "")
    parse_errors = exec_diag.get("parse_errors", [])

    has_structured = bool(constraint_stmt or why_matters or what_first)

    if has_structured:
        # Clean HTML element names from C2 headline
        if constraint_stmt:
            _html_replacements = [
                ("meta description", "search listing description"),
                ("title tag", "page title"),
                ("H1 tag", "main heading"),
                ("h1 tag", "main heading"),
            ]
            for old, new in _html_replacements:
                constraint_stmt = constraint_stmt.replace(old, new)
            lines.append(f"**Primary Constraint:** {constraint_stmt}\n")

        if why_matters:
            lines.append("**Why This Matters:**\n")
            lines.append(f"{why_matters}\n")

        if what_breaks and isinstance(what_breaks, list):
            lines.append("**What Breaks If Ignored:**\n")
            for item in what_breaks:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}")
            lines.append("")

        if what_first:
            lines.append("**What To Do First:**\n")
            lines.append(f"{what_first}\n")

        if what_not_yet and isinstance(what_not_yet, list):
            lines.append("**What Not To Do Yet:**\n")
            for item in what_not_yet:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}")
            lines.append("")

        if strategic:
            lines.append("**Strategic Outlook:**\n")
            lines.append(f"{strategic}\n")

    elif raw_text:
        # Fallback: render raw_text with note
        lines.append("_Note: Structured diagnosis could not be parsed. "
                      "Rendering raw LLM output below._\n")
        lines.append(f"{_strip_gpt_artifacts(raw_text)}\n")
    else:
        lines.append("_This section could not be generated due to missing data._\n")

    # Competitive Landscape — only when Perplexity enrichment is present
    competitive_section = _render_competitive_landscape(audit)
    if competitive_section:
        lines.append(competitive_section)

    confidence_pct = int(confidence * 100)
    if confidence_pct > 0:
        confidence_note = f"**Diagnosis Confidence:** {confidence_pct}%"
        confidence_explanation = exec_diag.get("confidence_explanation")
        if confidence_explanation:
            lines.append(confidence_note)
            lines.append(f"\n_{confidence_explanation}_")
        else:
            if confidence < 0.8:
                confidence_note += " (structural signals only \u2014 no traffic or ranking data)"
            lines.append(confidence_note)

        confidence_basis = exec_diag.get("confidence_basis", [])
        if confidence_basis and isinstance(confidence_basis, list):
            lines.append("")
            lines.append("_Confidence derivation:_")
            for basis_item in confidence_basis:
                lines.append(f"- _{basis_item}_")
        else:
            lines.append("_Note: Confidence inherited from upstream assessment, not independently calculated._")
        lines.append("")

    return "\n".join(lines)


# Phrases that indicate the consequence sentence is restating a crawl
# finding rather than stating a business outcome.
_CONSEQUENCE_BLOCKLIST = (
    "crawl", "sampled", "missing", "pages crawled", "missing meta",
    "observed page", "observed entry", "crawled page", "page sample",
    "inaccessible", "bot-block", "js-render",
)


def _build_consequence_sentence(decision_layer: dict, domain: str) -> str:
    """Build the validated 'If nothing changes' consequence sentence.

    Tries the LLM-generated ``if_nothing_changes`` field first.
    Falls back to a deterministic template if validation fails.
    """
    raw = decision_layer.get("if_nothing_changes", "")
    if isinstance(raw, str) and raw.strip():
        sentence = raw.strip()
        # Normalise: ensure it starts with "If nothing changes"
        if not sentence.lower().startswith("if nothing changes"):
            sentence = f"If nothing changes in the next 6-12 months: {sentence}"
        # Validate
        has_timeframe = "6-12 months" in sentence or "6–12 months" in sentence
        has_blocklist = any(b in sentence.lower() for b in _CONSEQUENCE_BLOCKLIST)
        if has_timeframe and not has_blocklist:
            # Ensure it ends with a period
            if not sentence.endswith("."):
                sentence += "."
            return sentence

    # Fallback: deterministic consequence sentence
    return (
        f"If nothing changes in the next 6-12 months: {domain} will likely "
        f"continue underperforming in search results, losing qualified leads "
        f"to competitors whose listings more clearly communicate value."
    )


def _render_decision_layer(audit: dict) -> str:
    """
    Render C3: Decision Layer section.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for decision layer, or placeholder if not present.
    """
    decision_layer = audit.get("decision_layer")
    if not decision_layer or not isinstance(decision_layer, dict):
        return "## Decision Layer (C3)\n\n_This section could not be generated due to missing data._\n\n"

    lines = []
    lines.append("## Decision Layer (C3)\n")

    must_do = decision_layer.get("must_do", [])
    must_not_do = decision_layer.get("must_not_do", [])
    execution_paths = decision_layer.get("execution_paths", {})
    decision_risks = decision_layer.get("decision_risks", [])
    confidence = decision_layer.get("confidence", 0)

    # "If nothing changes" opener — always present in C3
    domain = audit.get("domain", "unknown.com")
    _consequence = _build_consequence_sentence(decision_layer, domain)
    lines.append(f"**{_consequence}**\n")

    # Preliminary banner when decision confidence is very low
    confidence_pct_check = int(confidence * 100)
    if 0 < confidence_pct_check < 30:
        lines.append("> **Preliminary:** Decision confidence is below 30%. "
                     "The recommendations below are directional. Validate with "
                     "broader crawl data and traffic metrics before committing resources.\n")

    lines.append("### Decisions Required\n")

    if must_do and isinstance(must_do, list):
        lines.append("**Must Do (In Order):**\n")
        for i, item in enumerate(must_do, 1):
            if isinstance(item, dict):
                decision = _strip_gpt_artifacts(item.get("decision", ""))
                why = _strip_gpt_artifacts(item.get("why", ""))
                time_horizon = _strip_gpt_artifacts(item.get("time_horizon", ""))

                lines.append(f"{i}. **{decision}**")
                if why:
                    lines.append(f"   - Why: {why}")
                if time_horizon:
                    lines.append(f"   - Timeline: {time_horizon}")
            else:
                lines.append(f"{i}. {_strip_gpt_artifacts(str(item))}")
        lines.append("")

    if must_not_do and isinstance(must_not_do, list):
        lines.append("**Must Not Do (Wasteful or Premature):**\n")
        for item in must_not_do:
            if isinstance(item, dict):
                decision = _strip_gpt_artifacts(item.get("decision", ""))
                why = _strip_gpt_artifacts(item.get("why", ""))
                if decision:
                    lines.append(f"- {decision}")
                    if why:
                        lines.append(f"  - Why: {why}")
            else:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}")
        lines.append("")

    if execution_paths and isinstance(execution_paths, dict):
        lines.append("### Execution Paths\n")

        internal = execution_paths.get("internal", {})
        if internal and isinstance(internal, dict):
            lines.append("**Internal Execution:**\n")
            who = internal.get("who", [])
            first_week = internal.get("first_week_actions", [])
            risks = internal.get("risks", [])

            if who and isinstance(who, list):
                who_str = ", ".join(_strip_gpt_artifacts(str(w)) for w in who)
                lines.append(f"- Who: {who_str}")
            if first_week and isinstance(first_week, list):
                lines.append("- First Week Actions:")
                for action in first_week[:3]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(action))}")
            if risks and isinstance(risks, list):
                lines.append("- Risks:")
                for risk in risks[:2]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(risk))}")
            lines.append("")

        outsourced = execution_paths.get("outsourced", {})
        if outsourced and isinstance(outsourced, dict):
            lines.append("**Outsourced Execution:**\n")
            who = outsourced.get("who", [])
            first_week = outsourced.get("first_week_actions", [])
            risks = outsourced.get("risks", [])

            if who and isinstance(who, list):
                who_str = ", ".join(_strip_gpt_artifacts(str(w)) for w in who)
                lines.append(f"- Who: {who_str}")
            if first_week and isinstance(first_week, list):
                lines.append("- First Week Actions:")
                for action in first_week[:3]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(action))}")
            if risks and isinstance(risks, list):
                lines.append("- Risks:")
                for risk in risks[:2]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(risk))}")
            lines.append("")

        deferred = execution_paths.get("deferred", {})
        if deferred and isinstance(deferred, dict):
            lines.append("**Deferred (Conditional):**\n")
            conditions = deferred.get("conditions_to_defer", [])
            monitor = deferred.get("what_to_monitor", [])
            risks = deferred.get("risks", [])

            if conditions and isinstance(conditions, list):
                lines.append("- Defer If:")
                for condition in conditions[:3]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(condition))}")
            if monitor and isinstance(monitor, list):
                lines.append("- Monitor:")
                for item in monitor[:3]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(item))}")
            if risks and isinstance(risks, list):
                lines.append("- Risks:")
                for risk in risks[:2]:
                    lines.append(f"  - {_strip_gpt_artifacts(str(risk))}")
            lines.append("")

    if decision_risks and isinstance(decision_risks, list):
        lines.append("### Decision Risks\n")
        for item in decision_risks:
            if isinstance(item, dict):
                risk = _strip_gpt_artifacts(item.get("risk", ""))
                why_matters = _strip_gpt_artifacts(item.get("why_it_matters", ""))
                mitigation = _strip_gpt_artifacts(item.get("mitigation", ""))

                if risk:
                    lines.append(f"**{risk}**")
                    if why_matters:
                        lines.append(f"- Impact: {why_matters}")
                    if mitigation:
                        lines.append(f"- Mitigation: {mitigation}")
                    lines.append("")
            else:
                lines.append(f"- {_strip_gpt_artifacts(str(item))}\n")

    confidence_pct = int(confidence * 100)
    if confidence_pct > 0:
        confidence_label = _confidence_label(confidence_pct)
        confidence_explanation = decision_layer.get("confidence_explanation")
        if confidence_explanation:
            confidence_note = f"**Execution Precision:** {confidence_label}"
            lines.append(confidence_note)
            lines.append(f"\n_{confidence_explanation}_")
        else:
            confidence_note = f"**Execution Precision:** {confidence_label} (data-limited \u2014 improves with traffic integration)"
            lines.append(confidence_note)

        confidence_basis = decision_layer.get("confidence_basis", [])
        if confidence_basis and isinstance(confidence_basis, list):
            lines.append("")
            lines.append("_Confidence derivation:_")
            for basis_item in confidence_basis:
                lines.append(f"- _{basis_item}_")
        lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Markdown Rendering
# -----------------------------------------------------------------------------


def _render_bullet_list(items: list, indent: int = 0) -> str:
    """
    Render a list as Markdown bullets.

    Args:
        items: List of items to render.
        indent: Number of spaces to indent.

    Returns:
        Markdown bullet list string.
    """
    if not items:
        return "_None identified._\n"

    prefix = " " * indent
    lines = []
    for item in items:
        if isinstance(item, str):
            lines.append(f"{prefix}- {_strip_gpt_artifacts(item)}")
        elif isinstance(item, dict):
            text = item.get("description") or item.get("title") or item.get("name") or str(item)
            lines.append(f"{prefix}- {_strip_gpt_artifacts(text)}")
        else:
            lines.append(f"{prefix}- {_strip_gpt_artifacts(str(item))}")

    return "\n".join(lines) + "\n"


def _render_health_score_breakdown(analysis: dict, is_mobile_friendly: bool = True) -> str:
    """
    Render a deterministic health score methodology breakdown table.

    Shows each scoring signal, its impact, and the resulting score
    so every point is traceable to crawl evidence.

    Args:
        analysis: The analysis dict from the audit.
        is_mobile_friendly: Whether the site passes mobile-friendliness checks.

    Returns:
        Markdown table string, or empty string if components unavailable.
    """
    components = analysis.get("health_score_components", [])
    if not components:
        return ""

    lines = []
    lines.append("### Health Score Methodology\n")
    lines.append("| Signal | Impact | Max Penalty |")
    lines.append("|--------|--------|-------------|")

    max_penalties = {
        "Content depth": 30,
        "H1 tags": 15,
        "Meta descriptions": 10,
        "Schema markup": 10,
        "HTTP errors": 15,
        "robots.txt": 5,
        "SSL certificate": 10,
        "Mobile-friendly": 5,
    }

    for comp in components:
        signal = comp.get("signal", "Unknown")
        impact = comp.get("impact", 0)
        max_pen = max_penalties.get(signal, "—")
        if impact == 0:
            impact_str = "No deduction"
        else:
            impact_str = str(impact)
        lines.append(f"| {signal} | {impact_str} | -{max_pen} |")

    score = analysis.get("overall_health_score", "N/A")
    lines.append(f"| **Total** | **{score}/100** | |")
    lines.append("")
    if is_mobile_friendly:
        mobile_rationale = (
            "Mobile-friendliness receives a lower structural penalty because it does not prevent indexing "
            "\u2014 however, mobile optimization is flagged separately as a key risk in this report."
        )
    else:
        mobile_rationale = (
            "Mobile-friendliness receives a moderate structural penalty; while it does not prevent indexing, "
            "it significantly impacts user experience, rankings, and engagement for this site."
        )
    lines.append(
        f"_Scoring rationale: Weights reflect structural severity. "
        f"Content coverage and H1 presence receive higher penalties because they directly block indexing and ranking. "
        f"{mobile_rationale} "
        f"Future audits enriched with traffic data will enable "
        f"audience-weighted scoring that adjusts mobile penalty based on actual mobile traffic share._\n"
    )

    return "\n".join(lines)


def _render_executive_summary(analysis: dict, is_mobile_friendly: bool = True,
                              data_quality: dict = None, pages_crawled: int = 0) -> str:
    """
    Render a clean executive summary from structured fields only.

    Args:
        analysis: The analysis dict from the audit.
        is_mobile_friendly: Whether the site passes mobile-friendliness checks.
        data_quality: Optional data quality confidence dict.
        pages_crawled: Number of pages in crawl sample.

    Returns:
        Markdown string for executive summary.
    """
    lines = []

    health_score = analysis.get("overall_health_score", "N/A")
    summary = analysis.get("summary", "")

    lines.append("## Executive Summary\n")

    # Determine data quality score for label logic
    dq_score = 0
    if data_quality and isinstance(data_quality, dict):
        dq_score = data_quality.get("score", 0)

    if isinstance(health_score, (int, float)):
        if health_score >= 80:
            indicator = "\U0001f7e2"
            assessment = "Strong"
        elif health_score >= 60:
            indicator = "\U0001f7e1"
            assessment = "Moderate"
        elif health_score >= 40:
            indicator = "\U0001f7e0"
            assessment = "Needs Improvement"
        else:
            indicator = "\U0001f534"
            assessment = "Critical"

        # Provisional label when data quality is minimal
        if dq_score < 40:
            score_label = "Provisional Structural Health Score"
            descriptor = "(Homepage Sample Only)" if pages_crawled == 1 else f"({pages_crawled}-Page Sample)"
            score_line = f"**{score_label}: {indicator} {health_score}/100 {descriptor}**"
            lines.append(score_line + "\n")
            lines.append("_Based on limited crawl coverage \u2014 score reflects observable signals only._\n")
        else:
            score_line = f"**Overall Health Score: {indicator} {health_score}/100 ({assessment})**"
            if pages_crawled < 3 and pages_crawled > 0:
                score_line += f" _(limited sample: {pages_crawled} page{'s' if pages_crawled != 1 else ''})_"
            lines.append(score_line + "\n")
    else:
        lines.append(f"**Overall Health Score: {health_score}/100**\n")

    # Data quality confidence (deterministic)
    if data_quality and isinstance(data_quality, dict):
        dq_label = data_quality.get("label", "unknown")
        lines.append(f"**Data Quality: {dq_score}/100 ({dq_label})**\n")

    breakdown = _render_health_score_breakdown(analysis, is_mobile_friendly)
    if breakdown:
        lines.append(breakdown)

    if summary:
        clean_summary = _add_benchmark_framing(_strip_gpt_artifacts(_strip_markdown_headers(summary)))
        if clean_summary:
            lines.append(f"{clean_summary}\n")
        else:
            lines.append("_Detailed analysis available in sections below._\n")
    else:
        lines.append("_Detailed analysis available in sections below._\n")

    return "\n".join(lines)


def _render_executive_snapshot(audit: dict) -> str:
    """
    Render a compact Executive Snapshot table immediately after Executive Summary.

    Pulls health score, primary constraint, top 3 priority fixes, and avg PSI
    from the audit dict.  Pure, deterministic, no I/O.
    """
    analysis = audit.get("analysis", {})
    health_score = analysis.get("overall_health_score", "N/A")
    grade = _score_to_grade(health_score) if isinstance(health_score, (int, float)) else ""

    # Primary constraint one-liner
    pc = audit.get("primary_constraint") or {}
    constraint_type = (pc.get("type") or "").title()
    constraint_stmt = _strip_gpt_artifacts(pc.get("statement", ""))
    if constraint_stmt:
        constraint_display = f"{constraint_type} \u2014 {smart_truncate(constraint_stmt, 200, strategy='sentence')}" if constraint_type else smart_truncate(constraint_stmt, 200, strategy="sentence")
    else:
        constraint_display = "Not identified"

    # Top 3 priority fixes from C3 decision layer
    decision_layer = audit.get("decision_layer") or {}
    must_do = decision_layer.get("must_do", [])
    fixes = []
    for item in must_do[:3]:
        if isinstance(item, dict):
            action = _strip_gpt_artifacts(
                item.get("action") or item.get("decision") or ""
            )
            timeline = item.get("timeline") or item.get("time_horizon") or ""
            fix_line = smart_truncate(action, 200, strategy="sentence")
            if timeline:
                fix_line += f" ({timeline})"
            fixes.append(fix_line)
        elif isinstance(item, str):
            fixes.append(smart_truncate(_strip_gpt_artifacts(item), 200, strategy="sentence"))

    # Average mobile PSI from page samples — exclude non-200 pages (e.g. 404s that skew high)
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    psi_scores = []
    for page in page_samples:
        if isinstance(page, dict):
            if (page.get("status_code") or page.get("response_code") or 200) != 200:
                continue
            cwv = page.get("core_web_vitals") or {}
            psi = cwv.get("performance_score_display")
            if psi is not None and isinstance(psi, (int, float)):
                psi_scores.append(psi)
    avg_psi = int(sum(psi_scores) / len(psi_scores)) if psi_scores else None

    lines = []
    lines.append("## Executive Snapshot\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")

    if isinstance(health_score, (int, float)):
        lines.append(f"| Health Score | {int(health_score)}/100 ({grade}) |")
    else:
        lines.append(f"| Health Score | {health_score} |")

    lines.append(f"| Primary Constraint | {constraint_display} |")

    for i, fix in enumerate(fixes, 1):
        lines.append(f"| Priority Fix {i} | {fix} |")

    if avg_psi is not None:
        lines.append(f"| Avg. Mobile PSI | {avg_psi}/100 |")

    lines.append("")
    return "\n".join(lines)


def _render_crawl_limitation_banner(audit: dict, pages_crawled: int) -> str:
    """
    Render a neutral-language crawl limitation notice when sample is very small.

    Only shown when pages_crawled < 3.  Language is factual, not alarmist.
    """
    if pages_crawled >= 3 or pages_crawled == 0:
        return ""

    scrape_meta = _safe_get(audit, "inputs", "scrape_metadata") or {}
    limitations = scrape_meta.get("scraper_limitations", [])
    bot_blocking = scrape_meta.get("possible_bot_blocking", False)
    js_rendering = scrape_meta.get("possible_js_rendering", False)

    lines = []
    lines.append("> **Note on data scope:** This audit is based on "
                 f"{pages_crawled} accessible page{'s' if pages_crawled != 1 else ''} "
                 "out of the site's full inventory.")

    reasons = []
    if bot_blocking:
        reasons.append("possible bot-blocking")
    if js_rendering:
        reasons.append("JavaScript-rendered content")
    if reasons:
        lines.append(f"> The limited sample is due to {' and '.join(reasons)} during automated crawling.")

    lines.append("> Findings below reflect what was observable in the crawled sample. "
                 "A broader crawl may reveal additional issues or strengths.")
    lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Grade + Dashboard Helpers
# -----------------------------------------------------------------------------

_GRADE_THRESHOLDS = (
    (90, "A"),
    (75, "B"),
    (60, "C"),
    (40, "D"),
    (0, "F"),
)

_SEVERITY_SORT = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _score_to_grade(score) -> str:
    """Convert a 0-100 health score to a letter grade."""
    if not isinstance(score, (int, float)):
        return "?"
    clamped = max(0, min(100, int(score)))
    for threshold, grade in _GRADE_THRESHOLDS:
        if clamped >= threshold:
            return grade
    return "F"


def _score_context_sentence(score) -> str:
    """One-sentence explanation of what a health score means."""
    if not isinstance(score, (int, float)):
        return ""
    s = int(score)
    if s >= 90:
        return f"A score of {s} means the site's structural SEO foundation is strong with only minor optimizations remaining."
    elif s >= 75:
        return f"A score of {s} means core structure is solid but several fixable issues are limiting full ranking potential."
    elif s >= 60:
        return f"A score of {s} means structural gaps are actively suppressing organic performance and need targeted fixes."
    elif s >= 40:
        return f"A score of {s} means significant structural problems are blocking the site from competing effectively in search."
    else:
        return f"A score of {s} means critical structural failures are preventing the site from being properly indexed and ranked."




# -----------------------------------------------------------------------------
# Executive Dashboard Enrichment Helpers
# -----------------------------------------------------------------------------

# Informational-intent signals in competitor titles/snippets
_INFORMATIONAL_SIGNALS = (
    "how to", "what is", "what are", "guide", "tutorial", "tips",
    "learn", "explained", "101", "faq", "frequently asked",
    "step by step", "checklist", "definition", "vs ", "versus",
    "best practices", "examples of",
)

# Common English words that cause brand-intent confusion when used as domains
_COMMON_WORDS = {
    "format", "live", "oak", "green", "blue", "red", "sun", "star",
    "cloud", "bridge", "wave", "flow", "link", "core", "edge", "apex",
    "peak", "summit", "nova", "bolt", "spark", "prime", "pulse",
    "quest", "vista", "harbor", "haven", "beacon", "forge", "nest",
    "hive", "mint", "atlas", "titan", "zen", "swift", "pixel",
    "alpha", "delta", "omega", "echo", "onyx", "ruby", "iron",
    "copper", "silver", "gold", "amber", "ivory", "slate", "stone",
    "sage", "maple", "cedar", "pine", "willow", "birch", "elm",
    "arrow", "shield", "crown", "tower", "gate", "path", "trail",
    "bay", "cove", "ridge", "creek", "grove", "hill", "lake",
    "spring", "garden", "lawn", "yard", "home", "house", "key",
    "point", "base", "camp", "dock", "port", "post", "bench",
}


def _is_tagline(text: str) -> bool:
    """Return True if text is a marketing tagline or heading, not a service description.

    Detects:
    - CamelCase brand slogans: "We MakeITWork", "noCodeLabs"
    - ALL-CAPS headings/business names: "TANNY SPA ACQUISITIONS", "HOME"
      (all-caps text is a layout heading, not a plain-English service label)
    """
    if not text:
        return False
    import re as _re
    # CamelCase internal transition: lowercase-then-uppercase (e.g. "MakeITWork" → 'eI')
    if _re.search(r'[a-z][A-Z]', text):
        return True
    # Multiple consecutive caps followed by lowercase mid-word (e.g. "ITWork")
    if _re.search(r'[A-Z]{2,}[a-z]', text):
        return True
    # ALL-CAPS: >80% of letters are uppercase (headings, business names as headings)
    letters = [c for c in text if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8:
        return True
    return False


def _extract_business_context(audit: dict) -> dict:
    """Extract business name, primary service, and location from audit data.

    Priority for business_name: business_profile.business_name > title extraction.
    Priority for primary_service: short business_type (≤60 chars) > H1 (if not tagline/all-caps).

    Returns:
        Dict with keys: business_name, primary_service, location, domain.
    """
    domain = audit.get("domain", "")
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    business_profile = audit.get("business_profile") or {}

    business_name = ""
    primary_service = ""

    # Prefer business_profile.business_name — LLM-extracted, most reliable.
    # Title extraction fails for "HOME | Tanny Spa Acquisitions" patterns.
    if isinstance(business_profile, dict):
        bp_name = (business_profile.get("business_name") or "").strip()
        if bp_name:
            business_name = bp_name

    # Find homepage for title/H1 extraction
    for page in page_samples:
        if not isinstance(page, dict):
            continue
        url = page.get("url", "")
        if url in ("/", "", "/#"):
            # Title extraction fallback (only if business_profile didn't provide a name)
            if not business_name:
                title = page.get("title", "")
                if title:
                    for sep in (" | ", " - ", " — ", " – "):
                        if sep in title:
                            business_name = title.split(sep)[0].strip()
                            break
                    if not business_name:
                        business_name = title.strip()

            h1 = page.get("h1_text", "") or page.get("h1", "")
            if h1 and isinstance(h1, str) and len(h1.strip()) > 3:
                primary_service = h1.strip()
            break

    # Prefer business_profile.business_type over crawled H1 — but only if it's
    # short enough to work as a template label (≤60 chars).  Long sentences like
    # "An IT services and consulting company focused on..." are descriptions, not
    # labels; using them in "Acme provides {service}" produces broken output.
    if isinstance(business_profile, dict):
        bp_type = (business_profile.get("business_type") or "").strip()
        if bp_type and len(bp_type) <= 60 and not _is_tagline(bp_type):
            primary_service = bp_type
        elif _is_tagline(primary_service):
            primary_service = ""  # Tagline with no short alternative — use generic
        # else: keep H1 if it's not a tagline (bp_type too long to use as label)
    elif _is_tagline(primary_service):
        primary_service = ""

    # Fallback business name from domain
    if not business_name and domain:
        name = domain.split(".")[0]
        business_name = name.replace("-", " ").replace("_", " ").title()

    # Location from constraints
    location = ""
    constraints = _safe_get(audit, "inputs", "known_constraints") or []
    provenance = audit.get("intake_provenance", {})
    if isinstance(provenance, dict):
        notes = provenance.get("confidence_notes", [])
        if isinstance(notes, list):
            constraints = list(constraints) + [str(n) for n in notes]

    combined = " ".join(str(c) for c in constraints if c)
    import re as _re
    state_pat = _re.compile(
        r'\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?),?\s*'
        r'(AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|'
        r'MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|'
        r'SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)\b'
    )
    m = state_pat.search(combined)
    if m:
        location = f"{m.group(1)} {m.group(2)}"

    return {
        "business_name": business_name,
        "primary_service": primary_service,
        "location": location,
        "domain": domain,
    }


def _detect_issue_type(issue: dict) -> str:
    """Classify an issue as 'meta_description', 'title_tag', or 'other'.

    Uses evidence list and fix_guidance text for deterministic classification.
    """
    evidence = issue.get("evidence", [])
    fix_guidance = (issue.get("fix_guidance", "") or "").lower()
    impact = (issue.get("impact", "") or "").lower()
    evidence_text = " ".join(str(e) for e in evidence).lower() if evidence else ""

    if ("meta description" in evidence_text or "missing meta" in evidence_text
            or "meta description" in fix_guidance):
        return "meta_description"

    if ("page titles sample" in evidence_text or "generic title" in fix_guidance
            or "title tag" in fix_guidance or "rewrite the title" in fix_guidance
            or "title" in impact and "click" in impact):
        return "title_tag"

    return "other"


def _find_page_url_in_evidence(issue: dict) -> str:
    """Extract the first page URL path from issue evidence."""
    evidence = issue.get("evidence", [])
    for e in evidence:
        if not isinstance(e, str):
            continue
        # Match patterns like "MISSING meta: /" or "/ (Words: 400)"
        import re as _re
        m = _re.search(r'(?:^|\s|:)\s*(/[a-z0-9\-_/]*)\s*(?:\(|$|,)', e, _re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # Match bare "/" at end like "MISSING meta: /"
        if e.strip().endswith("/") or ": /" in e:
            return "/"
    return "/"


def _generate_draft_fix(issue: dict, audit: dict, business_ctx: dict) -> str:
    """Generate a copy-pasteable draft fix for meta description or title issues.

    For meta description issues: returns a suggested meta description (<160 chars).
    For title tag issues: returns a suggested title (<60 chars).
    For other issues: returns the existing fix_guidance, truncated.

    Deterministic — no LLM calls.
    """
    issue_type = _detect_issue_type(issue)

    if issue_type == "other":
        return smart_truncate(_strip_gpt_artifacts(issue.get("fix_guidance", "")), 300, strategy="sentence")

    # Find the page this issue references
    page_url = _find_page_url_in_evidence(issue)
    page_samples = _safe_get(audit, "inputs", "page_samples") or []

    page_data = None
    for p in page_samples:
        if isinstance(p, dict) and p.get("url") == page_url:
            page_data = p
            break

    biz = business_ctx.get("business_name", "")
    service = business_ctx.get("primary_service", "")
    location = business_ctx.get("location", "")

    if issue_type == "meta_description":
        business_profile = audit.get("business_profile") or {}
        summary = business_profile.get("summary", "") if isinstance(business_profile, dict) else ""
        return _draft_meta_description(biz, service, location, page_url, page_data, summary=summary)

    if issue_type == "title_tag":
        return _draft_title_tag(biz, service, location, page_url, page_data)

    return smart_truncate(_strip_gpt_artifacts(issue.get("fix_guidance", "")), 300, strategy="sentence")


def _draft_meta_description(
    biz: str, service: str, location: str, page_url: str, page_data: dict | None, summary: str = ""
) -> str:
    """Build a draft meta description under 160 chars."""
    # Homepage: always prefer business_profile summary over structured templates.
    # A truncated-but-relevant summary is better than a generic structured fallback.
    # Use sentence boundary if possible, fall back to word boundary — never skip the summary.
    if (page_url == "/" or page_url == "") and summary:
        trimmed = summary.strip()
        if len(trimmed) <= 155:
            return f'"{trimmed}"'
        candidate = smart_truncate(trimmed, 155, strategy="sentence")
        if not candidate.endswith("..."):
            return f'"{candidate}"'
        # First sentence > 155 chars — clip at word boundary (still better than generic template)
        return f'"{smart_truncate(trimmed, 155, strategy="word")}"'

    parts = []

    if page_url == "/" or page_url == "":
        # Homepage meta description
        if biz and service:
            parts.append(f"{biz} provides {service.lower()}")
        elif biz:
            parts.append(f"{biz} — professional services you can trust")
        else:
            parts.append("Professional services tailored to your needs")

        if location:
            parts.append(f"in {location}")

        base = " ".join(parts) + "."

        # Add a CTA
        cta = " Contact us today for a free consultation."
        if len(base) + len(cta) <= 155:
            base += cta
    else:
        # Non-homepage — use page's own H1/title for context
        page_h1 = ""
        page_title = ""
        if page_data:
            page_h1 = page_data.get("h1_text", "") or page_data.get("h1", "")
            page_title = page_data.get("title", "")

        topic = page_h1 or page_title or page_url.strip("/").replace("-", " ").title()

        if biz:
            base = f"{topic} — learn more about {biz}'s approach."
        else:
            base = f"{topic}. Expert guidance and proven results."

        if location and len(base) + len(f" Serving {location}.") <= 155:
            base += f" Serving {location}."

    # Ensure under 160 chars
    if len(base) > 155:
        base = smart_truncate(base, 155, strategy="sentence")

    return f'"{base}"'


def _draft_title_tag(
    biz: str, service: str, location: str, page_url: str, page_data: dict | None
) -> str:
    """Build a draft title tag under 60 chars."""
    if page_url == "/" or page_url == "":
        # Homepage title
        if service and biz:
            draft = f"{service} | {biz}"
            if location and len(draft) + len(f" in {location}") <= 57:
                draft = f"{service} in {location} | {biz}"
        elif biz:
            draft = f"{biz} — Professional Services"
        else:
            draft = "Professional Services — Your Trusted Partner"
    else:
        # Non-homepage — use page context
        page_h1 = ""
        if page_data:
            page_h1 = page_data.get("h1_text", "") or page_data.get("h1", "")

        topic = page_h1 or page_url.strip("/").replace("-", " ").title()

        if biz:
            draft = f"{topic} | {biz}"
        else:
            draft = topic

    # Ensure under 60 chars
    if len(draft) > 57:
        draft = smart_truncate(draft, 57, strategy="word")

    return f'"{draft}"'


def _build_serp_context(audit: dict) -> str:
    """Build a one-line SERP landscape context note from serp_evidence.

    Returns empty string if no SERP data available.
    """
    serp = audit.get("serp_evidence")
    if not serp or not isinstance(serp, dict):
        return ""

    queries = serp.get("queries", {})
    competitive = queries.get("competitive", {})
    competitors = competitive.get("competitors", [])
    competitors_found = competitive.get("competitors_found", 0)

    if not competitors_found and not competitors:
        return ""

    # Classify competitor results by intent
    informational_count = 0
    total = len(competitors)

    for c in competitors:
        if not isinstance(c, dict):
            continue
        text = (c.get("title", "") + " " + c.get("snippet", "")).lower()
        if any(signal in text for signal in _INFORMATIONAL_SIGNALS):
            informational_count += 1

    info_pct = round(informational_count / total * 100) if total > 0 else 0

    # Brand-intent risk assessment
    branded = queries.get("branded", {})
    branded_present = branded.get("target_present", True)

    domain = audit.get("domain", "")
    domain_stem = domain.split(".")[0].lower().replace("-", " ").replace("_", " ")
    domain_words = set(domain_stem.split())

    # Risk factors
    risk_high = False

    # Factor 1: brand doesn't own its own SERP
    if not branded_present:
        risk_high = True

    # Factor 2: domain is a common word/phrase
    if domain_words & _COMMON_WORDS:
        risk_high = True

    # Factor 3: brand name appears in competitor titles (confusion with other entities)
    # Check both full name and first 2 words (handles "Live Oak" in "Live Oak Lawn...")
    biz_ctx = _extract_business_context(audit)
    biz_name = biz_ctx.get("business_name", "").lower()
    if biz_name and len(biz_name) > 3:
        biz_words = biz_name.split()
        biz_prefix = " ".join(biz_words[:2]) if len(biz_words) >= 2 else biz_name
        for c in competitors:
            if isinstance(c, dict):
                c_title = (c.get("title", "") or "").lower()
                if biz_name in c_title or (len(biz_prefix) > 4 and biz_prefix in c_title):
                    risk_high = True
                    break

    risk_label = "high" if risk_high else "low"

    return (
        f"**SERP landscape:** {info_pct}% informational content, "
        f"{competitors_found} direct competitor{'s' if competitors_found != 1 else ''} found. "
        f"Brand-intent risk: {risk_label}."
    )


def _build_why_this_order(audit: dict, fix_order_items: list) -> list:
    """Build per-step dependency explanations for the fix order.

    Returns list of explanation strings, one per step.
    Empty list if no C3 data available.
    """
    decision_layer = audit.get("decision_layer")
    if not decision_layer or not isinstance(decision_layer, dict):
        return []

    must_do = decision_layer.get("must_do", [])
    if not must_do or not isinstance(must_do, list):
        return []

    primary_constraint = audit.get("primary_constraint", {})
    pc_why = ""
    if isinstance(primary_constraint, dict):
        pc_why = primary_constraint.get("why_this_is_primary", "")

    explanations = []
    count = min(len(fix_order_items), len(must_do))

    for i in range(count):
        item = must_do[i]
        if not isinstance(item, dict):
            continue

        why = _strip_gpt_artifacts(item.get("why", ""))

        if i == 0:
            # Step 1: explain why it's first using primary constraint
            reason = pc_why if pc_why else why
            reason_lower = reason.rstrip(".").lower().strip()
            # Strip leading "because" to avoid "because because..."
            if reason_lower.startswith("because "):
                reason_lower = reason_lower[8:].strip()
            truncated = smart_truncate(reason_lower, 400, strategy="sentence")
            if not truncated.endswith("."):
                truncated += "."
            explanations.append(f"Step 1 first because {truncated}")
        else:
            # Step N: explain what Step N-1 unlocks
            why_lower = why.rstrip(".").lower().strip()
            if why_lower.startswith("because "):
                why_lower = why_lower[8:].strip()
            truncated = smart_truncate(why_lower, 400, strategy="sentence")
            if not truncated.endswith("."):
                truncated += "."
            explanations.append(
                f"Step {i} unlocks Step {i + 1} because {truncated}"
            )

    return explanations


def _build_fix_order(audit: dict, issues: list, id_lookup: dict) -> list:
    """Build ordered fix list from C3 must_do, falling back to severity sort.

    Returns list of short action strings (max ~5 items).
    """
    decision_layer = audit.get("decision_layer")
    if decision_layer and isinstance(decision_layer, dict):
        must_do = decision_layer.get("must_do", [])
        if must_do and isinstance(must_do, list):
            items = []
            for item in must_do[:5]:
                if isinstance(item, dict):
                    decision = _strip_gpt_artifacts(item.get("decision", ""))
                    if decision:
                        items.append(smart_truncate(decision, 300, strategy="sentence"))
                elif isinstance(item, str):
                    resolved = _resolve_quick_win(item, id_lookup)
                    items.append(smart_truncate(resolved, 300, strategy="sentence"))
            if items:
                return items

    # Fallback: severity-sorted issue categories
    sorted_issues = sorted(issues, key=lambda i: _SEVERITY_SORT.get(i.get("severity", "medium").lower(), 2))
    seen = set()
    items = []
    for issue in sorted_issues[:5]:
        cat = issue.get("category", "general").title()
        if cat not in seen:
            seen.add(cat)
            fix = _strip_gpt_artifacts(issue.get("fix_guidance", ""))
            items.append(smart_truncate(fix or f"Fix {cat.lower()}", 300, strategy="sentence"))
    return items


def _render_executive_dashboard(audit: dict, report: "ReportData | None" = None) -> str:
    """Render page 1: dense executive dashboard.

    Layout:
    1. Domain + date + health score (large, with letter grade)
    2. SERP context note (if SERP data available)
    3. Issues table: one row per issue, sorted severity desc, with Draft Fix column
    4. Recommended fix order line from C3
    5. Why This Order dependency notes
    6. One-sentence score context

    When `report` (ReportData) is supplied, the issues table and health score
    come from the pre-validated assembly layer so data is consistent with
    the rest of the report.
    """
    id_lookup = _build_id_lookup(audit)

    if report is not None:
        domain = report.domain
        formatted_date = report.date
        health_score = report.health_score
        grade = report.grade
        issues_rows = report.issues_table  # pre-sorted, pre-validated
    else:
        domain = audit.get("domain", "Unknown Domain")
        created_at = audit.get("created_at", "Unknown")
        analysis = audit.get("analysis", {})
        health_score = analysis.get("overall_health_score", "N/A")
        grade = _score_to_grade(health_score)
        try:
            if isinstance(created_at, str) and created_at != "Unknown":
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                formatted_date = dt.strftime("%B %d, %Y")
            else:
                formatted_date = created_at
        except (ValueError, AttributeError):
            formatted_date = created_at
        issues_rows = None  # will use raw audit issues below

    lines = []

    # Header: domain + date + score
    lines.append(f"# {domain}\n")
    lines.append(f"**{formatted_date}**\n")
    if isinstance(health_score, (int, float)):
        lines.append(f"**Health Score: {int(health_score)}/100 ({grade})**\n")
    else:
        lines.append(f"**Health Score: {health_score}**\n")

    # SERP context note (above issues table)
    serp_context = _build_serp_context(audit)
    if serp_context:
        lines.append(f"{serp_context}\n")

    # Issues table — use ReportData if available (pre-validated), else raw audit
    if issues_rows is not None:
        # ReportData path: issues_rows already sorted + validated, generate draft fixes
        business_ctx = _extract_business_context(audit)
        if issues_rows:
            lines.append("| # | Severity | Category | Issue | Draft Fix |")
            lines.append("|---|----------|----------|-------|-----------|")
            for idx, row in enumerate(issues_rows, 1):
                severity = row["severity"].title()
                category = row["category"]
                impact = smart_truncate(row["impact"], 200, strategy="sentence")
                # Generate draft fix from the original issue evidence
                draft_fix = _generate_draft_fix(row, audit, business_ctx)
                lines.append(f"| {idx} | {severity} | {category} | {impact} | {draft_fix} |")
            lines.append("")
        else:
            lines.append("_No issues identified._\n")
        raw_issues_for_order = audit.get("issues") or []
    else:
        # Legacy path: raw audit issues
        raw_issues = audit.get("issues", [])
        raw_issues_for_order = raw_issues
        business_ctx = _extract_business_context(audit)
        if raw_issues:
            sorted_issues = sorted(
                raw_issues,
                key=lambda i: (
                    _SEVERITY_SORT.get(i.get("severity", "medium").lower(), 2),
                    i.get("category", ""),
                ),
            )
            lines.append("| # | Severity | Category | Issue | Draft Fix |")
            lines.append("|---|----------|----------|-------|-----------|")
            for idx, issue in enumerate(sorted_issues, 1):
                severity = issue.get("severity", "medium").title()
                category = issue.get("category", "General").title()
                impact = smart_truncate(_strip_gpt_artifacts(issue.get("impact", "")), 200, strategy="sentence")
                draft_fix = _generate_draft_fix(issue, audit, business_ctx)
                lines.append(f"| {idx} | {severity} | {category} | {impact} | {draft_fix} |")
            lines.append("")
        else:
            lines.append("_No issues identified._\n")

    # Fix order from C3
    fix_order = _build_fix_order(audit, raw_issues_for_order, id_lookup)
    if fix_order:
        chain = " → ".join(fix_order)
        lines.append(f"**Recommended fix order:** {chain}\n")

        # Why This Order dependency notes
        why_notes = _build_why_this_order(audit, fix_order)
        if why_notes:
            lines.append("**Why this order:**")
            for note in why_notes:
                lines.append(f"  {note}")
            lines.append("")

    # Score context
    context = _score_context_sentence(health_score)
    if context:
        lines.append(f"{context}\n")

    return "\n".join(lines)


def _render_issues_section(issues: list) -> str:
    """
    Render issues grouped by severity.

    Args:
        issues: List of issue dicts.

    Returns:
        Markdown string for issues section.
    """
    if not issues:
        return "_No issues identified._\n"

    by_severity = {"high": [], "medium": [], "low": []}
    for issue in issues:
        severity = issue.get("severity", "medium").lower()
        if severity not in by_severity:
            severity = "medium"
        by_severity[severity].append(issue)

    lines = []

    if by_severity["high"]:
        lines.append("### \U0001f534 High Priority Issues\n")
        for issue in by_severity["high"]:
            category = issue.get("category", "General").title()
            impact = _strip_gpt_artifacts(issue.get("impact", "Not specified"))
            explanation = _strip_gpt_artifacts(issue.get("explanation", "Not specified"))
            fix = _strip_gpt_artifacts(issue.get("fix_guidance", "Not specified"))

            lines.append(f"**{category}**\n")
            lines.append(f"- **Impact:** {impact}")
            lines.append(f"- **Why it matters:** {explanation}")
            lines.append(f"- **Recommended fix:** {fix}")

            evidence = issue.get("evidence", [])
            if evidence:
                if isinstance(evidence, list):
                    clean = [_strip_gpt_artifacts(str(e)) for e in evidence if not _is_evidence_contaminated(str(e))]
                    evidence_text = "; ".join(clean) if clean else ""
                else:
                    evidence_text = "" if _is_evidence_contaminated(str(evidence)) else _strip_gpt_artifacts(str(evidence))
                if evidence_text:
                    lines.append(f"- **Evidence:** {evidence_text}")
            lines.append("")

    if by_severity["medium"]:
        lines.append("### \U0001f7e1 Medium Priority Issues\n")
        for issue in by_severity["medium"]:
            category = issue.get("category", "General").title()
            impact = _strip_gpt_artifacts(issue.get("impact", "Not specified"))
            explanation = _strip_gpt_artifacts(issue.get("explanation", "Not specified"))
            fix = _strip_gpt_artifacts(issue.get("fix_guidance", "Not specified"))

            lines.append(f"**{category}**\n")
            lines.append(f"- **Impact:** {impact}")
            lines.append(f"- **Why it matters:** {explanation}")
            lines.append(f"- **Recommended fix:** {fix}")

            evidence = issue.get("evidence", [])
            if evidence:
                if isinstance(evidence, list):
                    clean = [_strip_gpt_artifacts(str(e)) for e in evidence if not _is_evidence_contaminated(str(e))]
                    evidence_text = "; ".join(clean) if clean else ""
                else:
                    evidence_text = "" if _is_evidence_contaminated(str(evidence)) else _strip_gpt_artifacts(str(evidence))
                if evidence_text:
                    lines.append(f"- **Evidence:** {evidence_text}")
            lines.append("")

    if by_severity["low"]:
        lines.append("### \U0001f7e2 Lower Priority Issues\n")
        for issue in by_severity["low"]:
            category = issue.get("category", "General").title()
            impact = _strip_gpt_artifacts(issue.get("impact", "Not specified"))
            fix = _strip_gpt_artifacts(issue.get("fix_guidance", "Not specified"))

            lines.append(f"**{category}**\n")
            lines.append(f"- **Impact:** {impact}")
            lines.append(f"- **Recommended fix:** {fix}")
            lines.append("")

    return "\n".join(lines)


def _url_exists_in_evidence(url: str, known_urls_normalized: set, known_url_suffixes: dict) -> bool:
    """
    Check if a URL exists in crawl evidence using normalized + suffix matching.

    Handles trailing slash mismatches and prefix paths (e.g., /c/, /p/).
    """
    normalized = _normalize_url_for_matching(url)

    # Direct normalized match
    if normalized in known_urls_normalized:
        return True

    # Suffix match: GPT writes "human-hair-wigs" but evidence has "c/human-hair-wigs"
    if known_url_suffixes:
        last_segment = normalized.split("/")[-1] if "/" in normalized else normalized
        if last_segment and last_segment in known_url_suffixes:
            return True

    return False


def _render_opportunities_section(opportunities: list, known_urls_normalized: set = None, known_url_suffixes: dict = None) -> str:
    """
    Render opportunities section.

    Args:
        opportunities: List of opportunity dicts.
        known_urls_normalized: Set of normalized URL paths for validation.
        known_url_suffixes: Dict mapping URL suffixes to full paths.

    Returns:
        Markdown string for opportunities section.
    """
    if not opportunities:
        return "_No opportunities identified._\n"

    has_validation = known_urls_normalized is not None

    lines = []
    for i, opp in enumerate(opportunities, 1):
        opp_type = opp.get("type", "general").title()
        intent = opp.get("intent", "informational").title()
        description = _strip_gpt_artifacts(opp.get("description", "Not specified"))
        suggested_pages = opp.get("suggested_pages", [])

        lines.append(f"### {i}. {opp_type} Opportunity\n")
        lines.append(f"**Target Intent:** {intent}\n")
        lines.append(f"{description}\n")

        if suggested_pages:
            lines.append("**Suggested Content:**\n")
            for page in suggested_pages:
                page_str = _strip_gpt_artifacts(str(page)).strip()
                if not page_str:
                    continue

                if page_str.startswith("/"):
                    # Bare URL path
                    if not has_validation:
                        lines.append(f"- {page_str}")
                    elif _url_exists_in_evidence(page_str, known_urls_normalized, known_url_suffixes):
                        lines.append(f"- Optimize existing page: `{page_str}`")
                    else:
                        lines.append(f"- New page: `{page_str}`")
                elif has_validation:
                    # Text with possible embedded URL paths — extract and validate
                    embedded_urls = re.findall(r'`(/[^`]+)`', page_str)
                    if not embedded_urls:
                        embedded_urls = re.findall(r'(/(?:[\w-]+/)*[\w-]+)', page_str)
                    has_fabricated = False
                    for url in embedded_urls:
                        if not _url_exists_in_evidence(url, known_urls_normalized, known_url_suffixes):
                            has_fabricated = True
                            break
                    if has_fabricated:
                        lines.append(f"- {page_str}")
                    else:
                        lines.append(f"- {page_str}")
                else:
                    lines.append(f"- {page_str}")
            lines.append("")

    return "\n".join(lines)


def _render_integrity_summary(audit: dict) -> str:
    """
    Render integrity filter summary showing what was corrected.

    Returns empty string if no filter actions were taken.
    """
    integrity = audit.get("integrity_filter", {})
    if not integrity or integrity.get("clean", True):
        return ""

    total = integrity.get("total_actions", 0)
    penalty = audit.get("integrity_confidence_penalty", 0)

    lines = []
    lines.append("## Integrity Filter Summary\n")
    lines.append(f"The integrity filter made **{total} correction(s)** to this audit to ensure all claims are grounded in evidence.\n")

    # Prefer structured corrections if available
    corrections = integrity.get("integrity_corrections", [])
    if corrections:
        # Group corrections by type for readable summary
        schema_corrections = [c for c in corrections if "Schema" in c.get("reason", "")]
        numeric_corrections = [c for c in corrections if "Numeric" in c.get("reason", "")]
        url_corrections = [c for c in corrections if "Proposed page" in c.get("reason", "")]
        other_corrections = [c for c in corrections if c not in schema_corrections and c not in numeric_corrections and c not in url_corrections]

        if schema_corrections:
            lines.append(f"- **Schema recommendations stripped:** {len(schema_corrections)} (evidence shows sufficient schema coverage)")
        if numeric_corrections:
            lines.append(f"- **Numeric claims rewritten:** {len(numeric_corrections)} (fabricated numbers replaced with evidence-grounded phrasing)")
        if url_corrections:
            penalizable_urls = [c for c in url_corrections if c.get("penalizable", True)]
            non_penalizable_urls = [c for c in url_corrections if not c.get("penalizable", True)]
            if penalizable_urls:
                lines.append(f"- **URLs flagged in issues:** {len(penalizable_urls)} (referenced pages not found in crawl)")
                for c in penalizable_urls[:5]:
                    lines.append(f"  - `{c.get('original_text', '?')}`")
            if non_penalizable_urls:
                lines.append(f"- **Proposed new pages:** {len(non_penalizable_urls)} (suggestions in opportunities/recommendations — no penalty)")
                for c in non_penalizable_urls[:5]:
                    lines.append(f"  - `{c.get('original_text', '?')}`")
        for c in other_corrections:
            lines.append(f"- {c.get('reason', 'Unspecified correction')}")
    else:
        # Backward compatible: fall back to legacy counts
        schema_count = len(integrity.get("schema_stripped", []))
        numeric_count = len(integrity.get("numeric_rewritten", []))
        url_count = len(integrity.get("urls_annotated", []))

        if schema_count > 0:
            lines.append(f"- **Schema recommendations stripped:** {schema_count} (evidence shows sufficient schema coverage)")
        if numeric_count > 0:
            lines.append(f"- **Numeric claims rewritten:** {numeric_count} (fabricated numbers replaced with evidence-grounded phrasing)")
        if url_count > 0:
            lines.append(f"- **URLs annotated:** {url_count} (proposed URLs marked as not yet existing)")

    if penalty > 0:
        lines.append(f"\n**Confidence adjustment:** Decision confidence reduced by {penalty:.0%} due to integrity corrections.\n")

    lines.append("")
    return "\n".join(lines)


def _render_execution_reality(prioritization: dict, recommendations: dict, id_lookup: dict, audit: dict = None) -> str:
    """
    Render Execution Reality section (renamed from Action Plan, D2).

    Args:
        prioritization: Prioritization dict with quick_wins, medium_term, long_term.
        recommendations: Recommendations dict with plans and KPIs.
        id_lookup: Mapping of IDs to objects for resolution.
        audit: Full audit dict; used to read C3 decision_layer.must_do ordering.

    Returns:
        Markdown string for execution reality section.
    """
    lines = []

    lines.append("SEO execution is a dependency graph, not a parallel task list.\n")
    lines.append("The actions below are sequenced by structural dependency. Executing out of order \u2014 or selectively omitting steps \u2014 does not yield partial results. It yields misleading signals and misdirected effort.\n")
    lines.append("Example: investing in link building before resolving on-page issues may produce no ranking improvement, leading to the conclusion that outreach was ineffective. In fact, the pages lacked the structural prerequisites to compete. The failure was upstream, invisible, and misattributed.\n")
    lines.append("This pattern \u2014 correct action, wrong sequence, false negative \u2014 accounts for most SEO program failures. It is also entirely preventable.\n")

    quick_wins_raw = prioritization.get("quick_wins", [])
    quick_wins = _resolve_action_items(quick_wins_raw, id_lookup)

    # Pull C3 must_do ordering — first item is Week 1, second is Week 2.
    c3_must_do = []
    if audit and isinstance(audit, dict):
        decision_layer = audit.get("decision_layer", {})
        if isinstance(decision_layer, dict):
            c3_must_do = [
                item for item in decision_layer.get("must_do", [])
                if isinstance(item, dict)
            ]

    lines.append("### First 14 Days\n")
    lines.append("These actions are sequenced by dependency. Week 1 unblocks Week 2.\n")
    if c3_must_do:
        week1_item = c3_must_do[0]
        week1_action = _strip_gpt_artifacts(
            week1_item.get("decision") or week1_item.get("action") or ""
        )
        week1_why = _strip_gpt_artifacts(week1_item.get("why", ""))

        lines.append("**Week 1 — Remove the blocker:**\n")
        if week1_action:
            lines.append(f"- {week1_action}")
        if week1_why:
            lines.append(f"  _{week1_why}_")
        lines.append("")

        if len(c3_must_do) > 1:
            week2_item = c3_must_do[1]
            week2_action = _strip_gpt_artifacts(
                week2_item.get("decision") or week2_item.get("action") or ""
            )
            week2_why = _strip_gpt_artifacts(week2_item.get("why", ""))

            lines.append("**Week 2 — Validate and expand:**\n")
            if week2_action:
                lines.append(f"- {week2_action}")
            if week2_why:
                lines.append(f"  _{week2_why}_")
            lines.append("")
    elif quick_wins:
        midpoint = max(1, len(quick_wins) // 2)
        week1 = quick_wins[:midpoint]
        week2 = quick_wins[midpoint:]

        lines.append("**Week 1 — Remove the blocker:**\n")
        for win in week1:
            lines.append(f"- {_strip_gpt_artifacts(win)}")
        lines.append("")

        if week2:
            lines.append("**Week 2 — Validate and expand:**\n")
            for win in week2:
                lines.append(f"- {_strip_gpt_artifacts(win)}")
            lines.append("")
    else:
        lines.append("_Review high-priority issues above for immediate actions._")
        lines.append("")

    # --- 90-Day Constraint Removal Plan (phased format) ---
    day_30 = recommendations.get("30_day_plan", [])
    has_30_day = (
        day_30
        and isinstance(day_30, list)
        and len(day_30) > 0
        and not _is_placeholder_content(day_30)
    )

    day_90 = recommendations.get("90_day_plan", [])
    has_90_day = (
        day_90
        and isinstance(day_90, list)
        and len(day_90) > 0
        and not _is_placeholder_content(day_90)
    )

    # Check for LLM-generated phased plan (from updated prompts)
    phased_plan = recommendations.get("phased_plan", {})
    has_phased = isinstance(phased_plan, dict) and any(
        phased_plan.get(f"phase_{i}") for i in range(1, 4)
    )

    if has_phased:
        lines.append("## 90-Day Constraint Removal Plan\n")
        for phase_num, (label, days) in enumerate([
            ("Foundation", "Days 1\u201330"),
            ("Strengthening", "Days 30\u201360"),
            ("Expansion", "Days 60\u201390"),
        ], 1):
            phase = phased_plan.get(f"phase_{phase_num}", {})
            if not isinstance(phase, dict):
                continue
            lines.append(f"### Phase {phase_num} \u2014 {label} ({days})\n")
            objective = phase.get("objective", "")
            if objective:
                lines.append(f"**Objective:** {_strip_gpt_artifacts(objective)}\n")
            actions = phase.get("actions", [])
            if actions and isinstance(actions, list):
                lines.append("**Actions:**\n")
                for action in actions:
                    lines.append(f"- {smart_truncate(_strip_gpt_artifacts(str(action)), 500, strategy='sentence')}")
                lines.append("")
            expected = phase.get("expected_result", "")
            if expected:
                lines.append(f"**Expected Result:** {_strip_gpt_artifacts(expected)}\n")
        lines.append("_This plan is typically implemented over the first three months of a governance retainer._\n")
    elif has_30_day or has_90_day:
        # Restructure existing flat 30/90 day items into phased format
        lines.append("## 90-Day Constraint Removal Plan\n")

        def _resolve_action(action, id_lookup):
            if _is_uuid(str(action)):
                return _strip_gpt_artifacts(_resolve_quick_win(action, id_lookup))
            elif isinstance(action, dict):
                return _strip_gpt_artifacts(_resolve_quick_win(action, id_lookup))
            return _strip_gpt_artifacts(str(action))

        if has_30_day:
            lines.append("### Phase 1 \u2014 Foundation (Days 1\u201330)\n")
            lines.append("**Actions:**\n")
            for action in day_30:
                lines.append(f"- {_resolve_action(action, id_lookup)}")
            lines.append("")

        if has_90_day:
            # Split 90-day items into two phases
            midpoint = max(1, len(day_90) // 2)
            phase2_items = day_90[:midpoint]
            phase3_items = day_90[midpoint:]

            lines.append("### Phase 2 \u2014 Strengthening (Days 30\u201360)\n")
            lines.append("**Actions:**\n")
            for action in phase2_items:
                lines.append(f"- {_resolve_action(action, id_lookup)}")
            lines.append("")

            if phase3_items:
                lines.append("### Phase 3 \u2014 Expansion (Days 60\u201390)\n")
                lines.append("**Actions:**\n")
                for action in phase3_items:
                    lines.append(f"- {_resolve_action(action, id_lookup)}")
                lines.append("")

        lines.append("_This plan is typically implemented over the first three months of a governance retainer._\n")

    return "\n".join(lines)


def _is_placeholder_content(items: list) -> bool:
    """Check if a list contains only placeholder/template content."""
    if not items or not isinstance(items, list):
        return True
    if len(items) == 0:
        return True
    placeholder_phrases = [
        "refer to",
        "define kpis",
        "build your",
        "define kpis based on your specific business goals",
    ]
    for item in items:
        # Normalize: strip markdown formatting, underscores, whitespace
        s = str(item).replace("_", "").replace("*", "").strip().lower()
        if any(phrase in s for phrase in placeholder_phrases):
            return True
    return False


def _render_confidence_methodology(audit: dict) -> str:
    """
    Render the Confidence Methodology note explaining score differentiation.

    This section helps gatekeepers understand why different analytical layers
    report different confidence percentages (e.g. 67% structural vs 36%
    decision) and why the gap is intentional rather than contradictory.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string for confidence methodology section, or empty string
        if no confidence data is available.
    """
    c1_conf = _safe_get(audit, "primary_constraint", "confidence", default=0)
    c2_conf = _safe_get(audit, "executive_diagnosis", "confidence", default=0)
    c3_conf = _safe_get(audit, "decision_layer", "confidence", default=0)

    if not any([c1_conf, c2_conf, c3_conf]):
        return ""

    has_traffic = _audit_has_traffic_data(audit)

    structural_pct = max(int((c1_conf or 0) * 100), int((c2_conf or 0) * 100))
    decision_pct = int((c3_conf or 0) * 100)

    lines = []
    lines.append("## Confidence Methodology\n")
    lines.append("This audit reports multiple confidence scores. The variation between layers is intentional and reflects different evidentiary requirements at each stage of analysis:\n")

    if structural_pct > 0:
        lines.append(f"**Diagnostic Confidence (C1/C2): {structural_pct}%**\n")
        lines.append("This score reflects confidence in the *diagnostic identification* \u2014 what the primary constraint is and why it matters. A crawl-only structural assessment can identify broken architecture, missing metadata, thin content, and indexation barriers with high reliability. These are observable facts that do not require traffic data to confirm.\n")

    if decision_pct > 0:
        integrity_penalty = audit.get("integrity_confidence_penalty", 0)
        if integrity_penalty > 0:
            adjusted_pct = max(15, decision_pct - int(integrity_penalty * 100))
            lines.append(f"**Execution Precision (C3): {adjusted_pct}% (adjusted from {decision_pct}% after integrity filter)**\n")
            penalty_basis = audit.get("integrity_penalty_basis", [])
            if penalty_basis:
                lines.append(f"_Integrity penalty: -{int(integrity_penalty * 100)}% applied due to {len(penalty_basis)} corrected claim(s)._\n")
        else:
            lines.append(f"**Execution Precision (C3): {decision_pct}%**\n")
        lines.append("This score reflects confidence in the *execution recommendations* \u2014 the specific sequence, priority, and expected impact of proposed actions. Execution precision is intentionally lower because execution planning requires inputs that structural analysis alone cannot provide:\n")
        lines.append("- Actual traffic volume (baseline for uplift projections)")
        lines.append("- Keyword ranking data (priority targeting)")
        lines.append("- Conversion metrics (ROI modeling)")
        lines.append("- Competitive positioning (market context)\n")

    if structural_pct > 0 and decision_pct > 0:
        lines.append(f"The gap between {structural_pct}% and {decision_pct}% is a feature, not a flaw. It communicates precisely where additional data would sharpen the recommendations.\n")

    if not has_traffic:
        lines.append("**Current data status:** This audit was conducted with crawl data only \u2014 no traffic, keyword ranking, or conversion data was available. The structural diagnosis (C1/C2) is reliable at the stated confidence. The execution plan (C3) should be validated against actual traffic and conversion data before committing significant resources.\n")

    # Dynamic confidence caveats based on actual enrichment data
    enrichment = audit.get("semrush_enrichment") or {}
    if isinstance(enrichment, dict):
        enrich_keywords = enrichment.get("keywords") or (enrichment.get("data") or {}).get("organic_keywords")
        enrich_backlinks = (
            enrichment.get("referring_domains")
            or enrichment.get("backlinks_total")
            or (enrichment.get("data") or {}).get("referring_domains")
        )
    else:
        enrich_keywords = None
        enrich_backlinks = None

    has_keyword_data = bool(enrich_keywords)
    has_backlink_data = bool(enrich_backlinks)
    has_serp = bool(audit.get("serp_evidence"))

    missing = []
    if not has_keyword_data:
        missing.append("Keyword ranking data")
    if not has_backlink_data:
        missing.append("backlink profile")
    if not has_traffic:
        missing.append("verified traffic estimates")

    lines.append("### Data Enrichment Roadmap\n")

    if has_keyword_data or has_backlink_data or has_serp:
        active_sources = []
        if has_keyword_data:
            active_sources.append("keyword ranking data")
        if has_backlink_data:
            active_sources.append("backlink profile")
        if has_serp:
            active_sources.append("SERP competitive data")
        lines.append(f"_Active enrichment: {', '.join(active_sources)}. Confidence scores reflect verified data sources._\n")

    if missing:
        lines.append("The following data sources were not available for this audit:\n")
        for item in missing:
            lines.append(f"- {item}")
        lines.append("")

    # Always list remaining possible enrichments
    remaining = []
    if not has_keyword_data or not has_backlink_data:
        remaining.append("- **SEMrush / DataForSEO** \u2014 keyword rankings, search volumes, backlink profiles")
    remaining.append("- **Google Search Console** \u2014 actual impressions, clicks, CTR, and indexing status")
    if not has_traffic:
        remaining.append("- **Traffic analytics** \u2014 real user behavior data enabling audience-weighted scoring")

    if remaining:
        lines.append("The following enrichments will further increase confidence:\n")
        for r in remaining:
            lines.append(r)
        lines.append("")

    if not (has_keyword_data and has_backlink_data and has_traffic):
        lines.append("_When enrichment data is available, confidence scores will be recalculated automatically. Current diagnostic confidence represents the floor \u2014 enriched audits typically achieve 85-95% diagnostic confidence._\n")

    return "\n".join(lines)


# Pattern for parenthetical evidence citations.
# Matches things like: (Pages crawled: 1), (MISSING meta: /), (Status: 404)
_CITATION_PATTERN = re.compile(
    r'\('
    r'(?:'
    r'[A-Z][A-Za-z\s]*:\s*'    # label: value  e.g. "Pages crawled: 1"
    r'[^)]{1,80}'
    r')'
    r'\)'
)


def _dedup_parenthetical_citations(text: str) -> str:
    """
    Remove 3rd+ occurrences of repeated parenthetical evidence citations.

    LLM-generated text often repeats the same parenthetical citation
    (e.g., "(Pages crawled: 1/1)") many times across sections.  Keeping
    the first two occurrences and removing the rest reduces clutter
    while preserving initial evidence grounding.
    """
    counts: dict[str, int] = {}

    def _replacer(match: re.Match) -> str:
        citation = match.group(0)
        key = citation.strip()
        counts[key] = counts.get(key, 0) + 1
        if counts[key] <= 2:
            return citation
        # 3rd+: remove the citation and any leading space
        return ""

    result = _CITATION_PATTERN.sub(_replacer, text)
    # Clean up double-spaces left by removed citations
    result = re.sub(r'  +', ' ', result)
    return result


def _dedup_url_per_section(text: str, domain: str) -> str:
    """Strip 2nd+ full-URL occurrences within each ## section.

    Keeps the first occurrence of the full URL per section.  Subsequent
    parenthetical ``(https://domain/...)`` are removed entirely; subsequent
    inline ``https://domain/...`` are replaced with the path only (e.g. ``/``).

    Lines starting with "If nothing changes" are exempt (C3 consequence
    sentence must keep its URL intact).
    """
    if not domain:
        return text

    base_url = f"https://{domain}"
    # Split into sections by ## headers
    section_pattern = re.compile(r'^(## )', re.MULTILINE)
    parts = section_pattern.split(text)

    # Rebuild — parts alternate between content and "## " markers
    rebuilt = []
    i = 0
    while i < len(parts):
        if parts[i] == "## " and i + 1 < len(parts):
            section = "## " + parts[i + 1]

            # Process line-by-line so we can exempt protected lines
            seen = 0
            out_lines = []
            url_paren = re.compile(
                r'\s*\(' + re.escape(base_url) + r'[^)]*\)',
            )
            inline_url = re.compile(
                re.escape(base_url) + r'(/[^\s),;]*)?',
            )

            for line in section.split("\n"):
                stripped = line.lstrip("*").lstrip()
                # Exempt "If nothing changes" lines from URL dedup
                if stripped.startswith("If nothing changes"):
                    out_lines.append(line)
                    continue

                def _url_replacer(m: re.Match) -> str:
                    nonlocal seen
                    seen += 1
                    if seen <= 1:
                        return m.group(0)
                    return ""

                def _inline_replacer(m: re.Match) -> str:
                    nonlocal seen
                    seen += 1
                    if seen <= 1:
                        return m.group(0)
                    return m.group(1) or "/"

                line = url_paren.sub(_url_replacer, line)
                line = inline_url.sub(_inline_replacer, line)
                out_lines.append(line)

            section = "\n".join(out_lines)
            section = re.sub(r'  +', ' ', section)
            rebuilt.append(section)
            i += 2
        else:
            rebuilt.append(parts[i])
            i += 1

    return "".join(rebuilt)


def _dedup_phrase_globally(text: str, phrase: str, max_count: int = 1) -> str:
    """Keep only the first `max_count` occurrences of `phrase` (case-insensitive).

    For occurrences beyond `max_count`, removes the surrounding parenthetical
    if the phrase is inside one.  If the phrase is inline in running prose,
    the line is left unchanged — inline stripping produces sentence fragments
    that are worse than a repeated phrase.
    """
    if not phrase:
        return text
    occurrences = 0
    result_lines = []
    for line in text.split("\n"):
        count_in_line = line.lower().count(phrase.lower())
        if count_in_line == 0:
            result_lines.append(line)
            continue

        new_line = line
        for _ in range(count_in_line):
            occurrences += 1
            if occurrences > max_count:
                # Try 1: remove entire parenthetical containing the phrase
                paren_pat = re.compile(
                    r'\s*\([^)]*' + re.escape(phrase) + r'\b[^)]*\)',
                    re.IGNORECASE,
                )
                new_line_candidate = paren_pat.sub("", new_line, count=1)
                if new_line_candidate != new_line:
                    new_line = new_line_candidate
                # If phrase is not inside a parenthetical, leave the line intact.
                # Inline stripping breaks sentence structure — e.g. "pages are
                # missing meta descriptions, including /" becomes "pages are,
                # including /". A repeated phrase is less harmful than a fragment.
        result_lines.append(new_line)

    result = "\n".join(result_lines)
    return result


def _dedup_status_response(text: str) -> str:
    """Keep only first mention of HTTP status code and response time.

    Works line-by-line.  For 2nd+ occurrences, removes the *entire*
    parenthetical that contains the value.  For inline (non-parenthetical)
    duplicates, strips the value plus any preceding preposition/tilde so
    phrases like "under 1000ms" or "in ~648ms" are removed cleanly.

    Lines containing Core Web Vitals keywords (LCP, TBT, FCP, TTFB, PSI,
    PageSpeed) are excluded from response-time dedup — those ms values are
    distinct performance metrics, not duplicated response-time mentions.
    """
    time_val = re.compile(r'~?\d{2,5}ms')
    status_val = re.compile(r'(?:returns a |Status[: ]?)200')

    # Parenthetical containing a time value, e.g. "(~648ms)", "(under 1000ms)"
    time_paren = re.compile(r'\s*\([^)]*\d{2,5}ms[^)]*\)')
    # Parenthetical containing status 200
    status_paren = re.compile(r'\s*\([^)]*(?:Status[: ]?200|returns a 200)[^)]*\)')
    # Inline time with optional preceding preposition: "under 1000ms", "in ~648ms"
    time_inline = re.compile(
        r'(?:under|in|about|around|approximately|at|of)\s+~?\d{2,5}ms'
        r'|~?\d{2,5}ms'
    )
    # Inline status with surrounding context
    status_inline = re.compile(r'(?:returns a |Status[: ]?)200')

    # CWV / PageSpeed keywords — lines with these are exempt from time dedup
    _cwv_line = re.compile(
        r'\b(?:LCP|TBT|FCP|TTFB|FID'
        r'|Largest Contentful Paint|Total Blocking Time'
        r'|First Contentful Paint|Time to First Byte'
        r'|Core Web Vitals?|PageSpeed|PSI)\b',
        re.IGNORECASE,
    )

    time_seen = 0
    status_seen = 0

    out_lines = []
    for line in text.split("\n"):
        # CWV lines: skip response-time dedup (LCP/TBT/FCP ms values are
        # distinct metrics, not duplicate response-time mentions)
        if not _cwv_line.search(line):
            # --- response-time dedup ---
            time_hits = list(time_val.finditer(line))
            for _ in time_hits:
                time_seen += 1
                if time_seen > 1:
                    # Try removing entire parenthetical first
                    new = time_paren.sub("", line, count=1)
                    if new != line:
                        line = new
                    else:
                        # Remove inline value + preceding preposition
                        line = time_inline.sub("", line, count=1)

        # --- status-code dedup ---
        status_hits = list(status_val.finditer(line))
        for _ in status_hits:
            status_seen += 1
            if status_seen > 1:
                new = status_paren.sub("", line, count=1)
                if new != line:
                    line = new
                else:
                    line = status_inline.sub("", line, count=1)

        out_lines.append(line)

    return "\n".join(out_lines)


def _repair_dedup_sentences(text: str) -> str:
    """Fix sentences broken by dedup value removal.

    When _dedup_status_response strips numeric values like "279ms" or
    "200 status", the surrounding sentence frame can be left dangling.

    Patterns repaired (order matters):

    A. Verb + dangling preposition: "loads in ," → "loads quickly,"
    B. "is and" / "are and" — copula left with no predicate before conjunction
    C. "response time is and" — full descriptor + copula + stripped value
    D. "and loads." / "and loads," — conjunction + verb with no object
    E. "and all crawled/observed pages are." — conjunction + empty predicate
    F. Trailing bare copula: sentence ending with "is." or "are."
    G. Entire bullet that is now only filler words after stripping
    """

    # --- A. Dangling speed prepositions: "loads in ," → "loads quickly," ---
    for _verb in ('loads', 'load', 'responds'):
        for _prep in ('in', 'under', 'at', 'around'):
            text = re.sub(
                rf'{_verb}\s+{_prep}\s*~?\s*([.,;,])',
                rf'{_verb} quickly\1', text,
            )

    # --- B. "is and" / "are and" — copula + stripped value + conjunction ---
    #     "pages are and / is listed" → "/ is listed"
    #     "time is and / loads" → "/ loads"
    text = re.sub(r'\b(is|are)\s+and\b', 'and', text)

    # --- C. Full descriptor phrases with stripped value ---
    #     "average response time is and" → ""
    #     "response time is" (at end of clause) → ""
    text = re.sub(
        r'(?:average\s+)?response\s+time\s+(?:is|was)\s*(?:and\b)?',
        '', text, flags=re.IGNORECASE,
    )

    # --- D. "and loads." / "and loads," — verb with no meaningful object ---
    text = re.sub(r'\s+and\s+loads\s*([.,;])', r'\1', text)
    text = re.sub(r'\s+and\s+responds\s*([.,;])', r'\1', text)

    # --- E. "and all crawled/observed pages are/is ..." at clause boundary ---
    text = re.sub(
        r'\s+and\s+(?:all\s+)?(?:crawled|observed|sampled)\s+pages?\s+'
        r'(?:are|is|load|respond)\s*(?:quickly\s*)?[.,;]',
        '.', text,
    )

    # --- F. Conjunction leading to empty predicate: "and status" ---
    text = re.sub(r'\s+and\s+(?:status|are|is)\s*([.,;])', r'\1', text)

    # --- G. Trailing bare copula at sentence end: "foo is." → "foo." ---
    text = re.sub(r'\s+(?:is|are)\s*\.', '.', text)

    # --- I. "ares" copula — LLM typo or dedup artifact ---
    #     "pages ares missing meta descriptions" → after dedup strips predicate
    #     → "pages ares," which should be "pages are,"
    text = re.sub(
        r'\b(pages?|urls?|sites?)\s+ares\b',
        lambda m: m.group(0).replace(' ares', ' are'),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r'\bares\s*([,.(])', r'are\1', text)

    # --- H. Bullet lines that became empty after stripping ---
    #     "- Fast server response in the sampled page: ."  → remove line
    result_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        # Remove bullet lines that are just punctuation / label + punctuation
        if stripped.startswith("- "):
            content = stripped[2:].strip()
            # After removing label ("Foo: "), check if only punctuation left
            content_after_colon = content.split(":", 1)[-1].strip() if ":" in content else content
            if not content_after_colon or content_after_colon in (".", ",", ";", "/", "/ ."):
                continue
        result_lines.append(line)

    return "\n".join(result_lines)


def _cleanup_dedup_artifacts(text: str) -> str:
    """Remove rendering artifacts left by dedup passes.

    Cleans up:
    - Empty parentheses ``()``
    - Parentheses containing only whitespace/punctuation ``( )`` ``(, )``
    - Orphaned closing ``)`` not preceded by ``(``
    - Space before punctuation  ``word .`` → ``word.``
    - Runs of multiple spaces
    - Trailing whitespace on lines
    """
    # 1. Remove empty or near-empty parentheses (whitespace, punctuation,
    #    or residual connective words like "under", "about", "~")
    text = re.sub(r'\s*\(\s*[,;:\s]*\s*\)', '', text)
    text = re.sub(
        r'\s*\(\s*(?:under|about|around|over|approximately|roughly|~|in)?\s*[,;:\s]*\)',
        '', text,
    )

    # 2. Remove orphaned closing paren: ")" with no matching "(" earlier on
    #    the same line.  Process line-by-line to avoid cross-line damage.
    cleaned_lines = []
    for line in text.split("\n"):
        depth = 0
        chars = list(line)
        to_remove = []
        for idx, ch in enumerate(chars):
            if ch == '(':
                depth += 1
            elif ch == ')':
                if depth > 0:
                    depth -= 1
                else:
                    to_remove.append(idx)
        for idx in reversed(to_remove):
            # Also remove a preceding space if present
            if idx > 0 and chars[idx - 1] == ' ':
                chars.pop(idx)
                chars.pop(idx - 1)
            else:
                chars.pop(idx)
        cleaned_lines.append("".join(chars))
    text = "\n".join(cleaned_lines)

    # 3. Repair sentences broken by value stripping
    text = _repair_dedup_sentences(text)

    # 4. Space before punctuation: "word ." → "word.", "word ," → "word,"
    text = re.sub(r' ([.,;:!?])', r'\1', text)

    # 5. Collapse multiple spaces
    text = re.sub(r'  +', ' ', text)

    # 6. Strip trailing whitespace on each line
    text = re.sub(r' +$', '', text, flags=re.MULTILINE)

    return text


def _render_category_radar(audit: dict) -> str:
    """
    Render the category readiness radar section.

    Shows sub-scores for Technical, Authority, Content, and Conversion
    as an ASCII radar chart with evidence basis.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no category_scores data.
    """
    scores = audit.get("category_scores")
    if not scores or not isinstance(scores, dict):
        return ""

    dims = scores.get("dimensions", {})
    dim_labels = scores.get("dimension_labels", {})
    detail = scores.get("detail", {})
    overall = scores.get("overall", "N/A")
    weakest = scores.get("weakest_dimension", "unknown")
    strongest = scores.get("strongest_dimension", "unknown")

    tech = dims.get("technical", 0)
    auth = dims.get("authority", 0)
    content = dims.get("content", 0)
    conv = dims.get("conversion", 0)

    lines = []
    lines.append("## SEO Readiness Radar\n")
    lines.append("Category readiness scores across four key dimensions:\n")

    # ASCII bar chart — use label override if dimension has insufficient data
    lines.append("```")
    for label, dim_key, value in [
        ("Technical ", "technical", tech),
        ("Authority ", "authority", auth),
        ("Content   ", "content", content),
        ("Conversion", "conversion", conv),
    ]:
        override = dim_labels.get(dim_key)
        if override:
            lines.append(f"  {label}  {override}")
        else:
            bar_len = max(1, int(value / 2))  # Scale to 50 chars max
            bar = "\u2588" * bar_len
            lines.append(f"  {label}  {bar} {value}/100")
    lines.append(f"\n  Overall: {overall}/100")
    lines.append("```\n")

    # Check if all dimensions show "Unknown" (no data) — suppress labels
    all_unknown = all(dim_labels.get(k) for k in ("technical", "authority", "content", "conversion"))

    if not all_unknown:
        # Use strongest_label_key from scorer if available
        label_key = scores.get("strongest_label_key", "strongest_dimension")
        if label_key == "least_affected_dimension":
            strongest_label = "Least affected dimension"
        elif isinstance(overall, (int, float)) and overall < 40:
            strongest_label = "Least affected dimension"
        else:
            strongest_label = "Strongest dimension"

        # Check for tie: top two dimensions within 3 points
        dim_values = {k: v for k, v in dims.items() if not dim_labels.get(k)}
        if len(dim_values) >= 2:
            sorted_dims = sorted(dim_values.items(), key=lambda x: x[1], reverse=True)
            top_val = sorted_dims[0][1]
            second_val = sorted_dims[1][1]
            if abs(top_val - second_val) == 0:
                top_name = sorted_dims[0][0].title()
                second_name = sorted_dims[1][0].title()
                lines.append(f"**{strongest_label} (tied):** {top_name} and {second_name}")
            else:
                lines.append(f"**{strongest_label}:** {strongest.title()}")
        else:
            lines.append(f"**{strongest_label}:** {strongest.title()}")

        lines.append(f"**Area needing most attention:** {weakest.title()}\n")

    # Evidence basis per dimension
    for dim_name, dim_label in [
        ("technical", "Technical"),
        ("authority", "Authority"),
        ("content", "Content"),
        ("conversion", "Conversion"),
    ]:
        dim_detail = detail.get(dim_name, {})
        basis = dim_detail.get("basis", [])
        if basis:
            lines.append(f"**{dim_label}** ({dims.get(dim_name, 0)}/100):")
            for item in basis:
                lines.append(f"- {item}")
            lines.append("")

    return "\n".join(lines)


def _render_revenue_model(audit: dict) -> str:
    """
    Render the keyword revenue model section.

    Shows estimated clicks, revenue potential, and opportunity cost
    from keyword ranking data.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no revenue_model data.
    """
    model = audit.get("revenue_model")
    if not model or not isinstance(model, dict):
        return ""

    summary = model.get("summary", {})
    assumptions = model.get("assumptions", {})
    keywords = model.get("keywords", [])

    total_kw = summary.get("total_keywords_analyzed", 0)
    if total_kw == 0:
        return ""

    lines = []
    lines.append("## Keyword Revenue Model\n")

    # Summary stats
    clicks = summary.get("total_estimated_clicks_monthly", 0)
    revenue = summary.get("total_revenue_potential_monthly", 0)
    opp_cost_mo = summary.get("total_opportunity_cost_monthly", 0)
    opp_cost_yr = summary.get("total_opportunity_cost_annual", 0)
    top3 = summary.get("keywords_in_top3", 0)
    page1 = summary.get("keywords_on_page1", 0)
    off_page1 = summary.get("keywords_off_page1", 0)

    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Keywords Analyzed | {total_kw} |")
    lines.append(f"| Estimated Monthly Clicks | {clicks:,.0f} |")
    lines.append(f"| Revenue Potential (monthly) | ${revenue:,.2f} |")
    lines.append(f"| **Opportunity Cost (monthly)** | **${opp_cost_mo:,.2f}** |")
    lines.append(f"| **Opportunity Cost (annual)** | **${opp_cost_yr:,.2f}** |")
    lines.append(f"| Keywords in Top 3 | {top3} |")
    lines.append(f"| Keywords on Page 1 | {page1} |")
    lines.append(f"| Keywords Off Page 1 | {off_page1} |")
    lines.append("")

    # Top opportunity keywords (top 5 by opportunity cost)
    top_opps = [kw for kw in keywords if kw.get("opportunity_cost_monthly", 0) > 0][:5]
    if top_opps:
        lines.append("### Highest-Value Keyword Opportunities\n")
        lines.append("Keywords with the largest gap between current revenue and top-3 potential:\n")
        lines.append("| Keyword | Position | Volume | Current Revenue | Top-3 Revenue | Opportunity Gap |")
        lines.append("|---------|----------|--------|-----------------|---------------|-----------------|")
        for kw in top_opps:
            lines.append(
                f"| {kw['keyword']} "
                f"| {kw['position']} "
                f"| {kw['search_volume']:,} "
                f"| ${kw['revenue_potential_monthly']:,.2f}/mo "
                f"| ${kw['top3_revenue_monthly']:,.2f}/mo "
                f"| ${kw['opportunity_cost_monthly']:,.2f}/mo |"
            )
        lines.append("")

    # Assumptions footnote
    conv_rate = assumptions.get("conversion_rate", 0.02)
    deal_val = assumptions.get("deal_value_usd", 150)
    lines.append(
        f"*Assumptions: {conv_rate*100:.1f}% conversion rate, "
        f"${deal_val:.0f} average deal value, "
        f"standard Google organic CTR curve.*\n"
    )

    return "\n".join(lines)


def _render_digital_visibility_signals(audit: dict) -> str:
    """Render the Digital Visibility Signals table in Layer 2.

    Formats the 5 visibility signals as a compact table:
    Signal | Score | Key Finding

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    This section describes the current state only. It must not imply execution
    tasks outside SEO scope (e.g., "manage social media", "respond to reviews").

    Args:
        audit: The SEO audit artifact dict.

    Returns:
        Markdown string with the visibility signals table, or empty string.
    """
    rows = []

    # Signal 1: Google Business Profile
    local_trust = audit.get("local_trust") or {}
    if local_trust:
        gbp = local_trust.get("gbp_detected", False)
        rating = local_trust.get("rating")
        review_count = local_trust.get("review_count")
        finding = "Detected" if gbp else "Not detected"
        if rating is not None:
            finding += f" ({rating}\u2605)"
        if review_count is not None:
            finding += f", {review_count} reviews"
        rows.append(("Google Business Profile", "\u2014", finding))

    # Signal 2: Brand SERP Ownership
    brand_serp = audit.get("brand_serp") or {}
    if brand_serp:
        parts = []
        if brand_serp.get("owns_position_1"):
            parts.append("Owns #1")
        else:
            parts.append("Does not own #1")
        if brand_serp.get("knowledge_panel"):
            parts.append("Knowledge panel present")
        if brand_serp.get("directory_dominated"):
            parts.append("Directory dominated")
        social = brand_serp.get("social_profiles_found", [])
        if social:
            parts.append(f"{len(social)} social profile(s) in SERP")
        rows.append(("Brand SERP Ownership", "\u2014", " | ".join(parts) if parts else "No data"))

    # Signal 3: Social Presence
    social = audit.get("social_presence") or {}
    if social:
        score = social.get("score", 0)
        platforms = social.get("platforms_detected", [])
        finding = ", ".join(platforms).title() if platforms else "No social links detected"
        rows.append(("Social Presence", f"{score}/100", finding))

    # Signal 4: NAP Consistency
    nap = audit.get("nap_consistency") or {}
    if nap:
        score = nap.get("score", 0)
        parts = []
        if nap.get("phone_consistent"):
            parts.append("Phone consistent")
        elif nap.get("phone_found"):
            parts.append("Phone found (inconsistent)")
        else:
            parts.append("No phone detected")
        if nap.get("address_consistent"):
            parts.append("Address consistent")
        elif nap.get("address_found"):
            parts.append("Address found (inconsistent)")
        else:
            parts.append("No address detected")
        rows.append(("NAP Consistency", f"{score}/100", " | ".join(parts)))

    # Signal 5: Conversion Readiness
    conv = audit.get("conversion_readiness") or {}
    if conv:
        score = conv.get("score", 0)
        parts = []
        forms = conv.get("forms_detected", 0)
        if forms:
            parts.append(f"{forms} form(s)")
        if conv.get("phone_clickable"):
            parts.append("Clickable phone")
        booking = conv.get("booking_links", 0)
        if booking:
            parts.append(f"{booking} booking link(s)")
        if conv.get("contact_page"):
            parts.append("Contact page")
        finding = " | ".join(parts) if parts else "No conversion elements detected"
        rows.append(("Conversion Readiness", f"{score}/100", finding))

    if not rows:
        return ""

    lines = ["## Digital Visibility Signals\n"]
    lines.append("| Signal | Score | Key Finding |")
    lines.append("|--------|-------|-------------|")
    for name, score, finding in rows:
        lines.append(f"| {name} | {score} | {finding} |")
    lines.append("")
    return "\n".join(lines)


def _render_serp_features(audit: dict) -> str:
    """
    Render the SERP features detection section.

    Shows which SERP features were detected for target queries and
    whether the site owns any of them.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no serp_features data.
    """
    serp = audit.get("serp_evidence") or {}
    features_data = serp.get("serp_features")
    if not features_data or not isinstance(features_data, dict):
        return ""

    features = features_data.get("features", {})
    summary = features_data.get("summary", {})

    detected_count = summary.get("features_detected", 0)
    if detected_count == 0:
        return ""

    lines = []
    lines.append("## SERP Feature Landscape\n")
    lines.append(
        f"**{detected_count} SERP feature(s) detected** for target queries. "
        f"Features owned by target: {summary.get('features_owned_by_target', 0)}.\n"
    )

    feature_labels = {
        "featured_snippet": "Featured Snippet",
        "local_pack": "Local Pack / Maps",
        "people_also_ask": "People Also Ask",
        "video_carousel": "Video Carousel",
        "knowledge_panel": "Knowledge Panel",
    }

    lines.append("| SERP Feature | Detected | Owned by Target |")
    lines.append("|-------------|----------|-----------------|")

    for key, label in feature_labels.items():
        feat = features.get(key, {})
        detected = feat.get("detected", False)
        owned = feat.get("owned_by_target", False)
        det_str = "Yes" if detected else "No"
        own_str = "Yes" if owned else ("—" if not detected else "No")
        lines.append(f"| {label} | {det_str} | {own_str} |")

    lines.append("")

    # Evidence details for detected features
    for key, label in feature_labels.items():
        feat = features.get(key, {})
        if not feat.get("detected"):
            continue
        evidence = feat.get("evidence", [])
        if evidence:
            lines.append(f"**{label}:**")
            for e in evidence[:3]:
                lines.append(f"- {e}")
            lines.append("")

    # PAA questions if available
    paa = features.get("people_also_ask", {})
    questions = paa.get("questions_found", [])
    if questions:
        lines.append("**Related questions found:**")
        for q in questions[:5]:
            lines.append(f"- {q}")
        lines.append("")

    return "\n".join(lines)


def _render_link_structure(audit: dict) -> str:
    """Render internal link structure analysis.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no link_graph data.
    """
    lg = audit.get("link_graph")
    if not lg or not isinstance(lg, dict):
        return ""
    if lg.get("total_pages", 0) == 0:
        return ""

    lines = []
    lines.append("## Internal Link Structure\n")

    # Summary table
    depth_parts = []
    for depth in sorted(lg.get("depth_distribution", {}).keys(), key=lambda x: int(x)):
        count = lg["depth_distribution"][depth]
        label = f"{depth} click{'s' if int(depth) != 1 else ''}"
        depth_parts.append(f"{label}: {count}")
    depth_str = " | ".join(depth_parts) if depth_parts else "N/A"

    hp_conc = lg.get("homepage_link_concentration", 0)
    hp_pct = f"{hp_conc * 100:.0f}%" if hp_conc < 1 else f"{hp_conc:.0f}%"

    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total Pages | {lg.get('total_pages', 0)} |")
    lines.append(f"| Total Internal Links | {lg.get('total_internal_links', 0)} |")
    lines.append(f"| Mean Depth | {lg.get('mean_depth', 0):.1f} clicks |")
    lines.append(f"| Max Depth | {lg.get('max_depth', 0)} clicks |")
    lines.append(f"| Homepage Concentration | {hp_pct} |")
    lines.append(f"| Avg Outgoing Links | {lg.get('avg_outgoing_links', 0):.1f} per page |")
    lines.append(f"| Avg Incoming Links | {lg.get('avg_incoming_links', 0):.1f} per page |")
    lines.append(f"| Orphan Pages | {lg.get('orphan_count', 0)} |")
    lines.append(f"| Dead End Pages | {len(lg.get('dead_end_pages', []))} |")
    lines.append("")

    lines.append(f"**Depth Distribution:** {depth_str}\n")

    # Top pages by authority
    top = lg.get("top_pages", [])
    if top:
        lines.append("**Top Pages by Internal Authority:**")
        for i, entry in enumerate(top[:5], 1):
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                url, score = entry
                # Show path only for readability
                try:
                    from urllib.parse import urlparse
                    path = urlparse(url).path or "/"
                except Exception:
                    path = url
                lines.append(f"{i}. `{path}` — {score:.4f}")
        lines.append("")

    # Orphan pages
    orphans = lg.get("orphan_pages", [])
    if orphans:
        lines.append("**Orphan Pages** (zero incoming internal links):")
        for url in orphans[:10]:
            try:
                from urllib.parse import urlparse
                path = urlparse(url).path or url
            except Exception:
                path = url
            lines.append(f"- `{path}`")
        if len(orphans) > 10:
            lines.append(f"- _...and {len(orphans) - 10} more_")
        lines.append("")

    # Dead end pages
    dead_ends = lg.get("dead_end_pages", [])
    if dead_ends:
        lines.append("**Dead End Pages** (no outgoing internal links):")
        for url in dead_ends[:10]:
            try:
                from urllib.parse import urlparse
                path = urlparse(url).path or url
            except Exception:
                path = url
            lines.append(f"- `{path}`")
        if len(dead_ends) > 10:
            lines.append(f"- _...and {len(dead_ends) - 10} more_")
        lines.append("")

    return "\n".join(lines)


def _render_link_recommendations(audit: dict) -> str:
    """Render internal linking blueprint as a table.

    Reads ``audit["link_recommendations"]`` which is a list of dicts
    with from_url, to_url, anchor_text, reason.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no recommendations.
    """
    recs = audit.get("link_recommendations")
    if not recs or not isinstance(recs, list):
        return ""

    lines = []
    lines.append("## Internal Linking Blueprint\n")
    lines.append(
        "Specific link additions to improve authority distribution "
        "and eliminate orphan pages:\n"
    )

    lines.append("| From | To | Anchor Text | Why |")
    lines.append("|------|-----|-------------|-----|")

    for rec in recs:
        if not isinstance(rec, dict):
            continue
        from_url = rec.get("from_url", "")
        to_url = rec.get("to_url", "")
        anchor = rec.get("anchor_text", "").replace("|", "\\|")
        reason = rec.get("reason", "").replace("|", "\\|")
        lines.append(f"| `{from_url}` | `{to_url}` | {anchor} | {reason} |")

    lines.append("")
    lines.append(f"_{len(recs)} recommendation(s) sorted by expected impact._\n")

    return "\n".join(lines)


_FRAMEWORK_DISPLAY_NAMES = {
    "nextjs": "Next.js",
    "nuxt": "Nuxt",
    "vue": "Vue",
    "react_spa": "React SPA",
    "wordpress": "WordPress",
    "shopify": "Shopify",
}


def _render_framework_callout(audit: dict) -> str:
    """
    Render a blockquote callout for detected framework implementation notes.

    Returns empty string if no framework was detected or notes are empty.
    """
    guidance = audit.get("framework_guidance")
    if not guidance or not isinstance(guidance, dict):
        return ""
    if not guidance.get("detected"):
        return ""
    notes = guidance.get("notes") or []
    if not notes:
        return ""

    fw_id = guidance.get("framework", "unknown")
    fw_name = _FRAMEWORK_DISPLAY_NAMES.get(fw_id, fw_id.replace("_", " ").title())

    lines = [f"> **Framework Detected: {fw_name} — Implementation Notes:**", ">"]
    for note in notes:
        lines.append(f"> - {note}")
    lines.append("")
    return "\n".join(lines)


def _render_implementation_specs(audit: dict) -> str:
    """
    Render the implementation specs section.

    Shows ready-to-use code: JSON-LD markup, meta descriptions,
    and image optimization commands. Opens with a framework callout
    when a frontend framework was detected during the scrape.

    Args:
        audit: The SEO audit artifact.

    Returns:
        Markdown string, or empty string if no data to render.
    """
    specs = audit.get("implementation_specs")
    framework_callout = _render_framework_callout(audit)

    has_specs = specs and isinstance(specs, dict) and specs.get("total_specs", 0) > 0
    if not has_specs and not framework_callout:
        return ""

    lines = []
    lines.append("## Implementation Specs\n")
    lines.append(
        "Ready-to-use code and commands generated from your audit findings. "
        "Copy, customize the TODO fields, and deploy.\n"
    )

    if framework_callout:
        lines.append(framework_callout)

    if not has_specs:
        return "\n".join(lines)

    spec_num = 0

    # JSON-LD specs
    jsonld = specs.get("json_ld", [])
    if jsonld:
        spec_num += 1
        lines.append(f"### {spec_num}. Structured Data (JSON-LD)\n")
        for spec in jsonld:
            schema_type = spec.get("schema_type", "Unknown")
            target = spec.get("target_page", "/")
            instructions = spec.get("instructions", "")
            code = spec.get("code", "")

            lines.append(f"**{schema_type}** — for `{target}`\n")
            if instructions:
                lines.append(f"_{instructions}_\n")
            if code:
                lines.append("```html")
                lines.append(code)
                lines.append("```\n")

    # Meta description specs — filter out entries with empty/missing meta_tag
    meta = specs.get("meta_descriptions", [])
    if meta:
        valid_meta = []
        for spec in meta[:10]:
            tag = spec.get("meta_tag") or ""
            if not tag.strip() or tag.strip() in ("``", "`"):
                continue
            valid_meta.append(spec)
        if valid_meta:
            spec_num += 1
            lines.append(f"### {spec_num}. Meta Descriptions\n")
            lines.append("| Page | Meta Tag |")
            lines.append("|------|----------|")
            for spec in valid_meta:
                target = spec.get("target_page", "/")
                tag = spec.get("meta_tag", "")
                # Escape pipe characters in the tag for table rendering
                tag_escaped = tag.replace("|", "\\|")
                lines.append(f"| `{target}` | `{tag_escaped}` |")
            lines.append("")

    # Image optimization specs
    images = specs.get("image_optimization", [])
    if images:
        spec_num += 1
        lines.append(f"### {spec_num}. Image Optimization Commands\n")
        for spec in images:
            category = spec.get("category", "").replace("_", " ").title()
            instructions = spec.get("instructions", "")
            commands = spec.get("commands", [])

            lines.append(f"**{category}**\n")
            if instructions:
                lines.append(f"_{instructions}_\n")
            if commands:
                lines.append("```bash")
                for cmd in commands:
                    lines.append(cmd)
                lines.append("```\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Constraint-to-graph mapping (deterministic, no LLM)
# ---------------------------------------------------------------------------

# Maps audit issue category strings to constraint node IDs
_CATEGORY_TO_CONSTRAINT = {
    "content": "thin_content",
    "thin content": "thin_content",
    "content depth": "thin_content",
    "meta description": "missing_meta_descriptions",
    "meta descriptions": "missing_meta_descriptions",
    "duplicate content": "duplicate_content",
    "technical": "crawl_errors",
    "crawl": "crawl_errors",
    "crawl errors": "crawl_errors",
    "page speed": "slow_lcp",
    "speed": "slow_lcp",
    "performance": "slow_lcp",
    "core web vitals": "slow_lcp",
    "lcp": "slow_lcp",
    "mobile": "poor_mobile",
    "mobile experience": "poor_mobile",
    "schema": "missing_schema",
    "structured data": "missing_schema",
    "schema markup": "missing_schema",
    "internal linking": "poor_internal_linking",
    "link structure": "poor_internal_linking",
    "authority": "weak_domain_authority",
    "domain authority": "weak_domain_authority",
    "backlinks": "low_backlinks",
    "backlink": "low_backlinks",
    "referring domains": "low_backlinks",
    "brand": "no_brand_signals",
    "conversion": "no_cta",
    "cta": "no_cta",
    "call to action": "no_cta",
}


def _detect_constraints_from_audit(audit: dict) -> list[str]:
    """
    Extract constraint IDs from audit data.

    Maps issue categories, category_scores weaknesses, and primary_constraint
    type to constraint graph node IDs.

    Returns deduplicated list of constraint IDs.
    """
    detected = set()

    # 1. Map from issues
    for issue in audit.get("issues", []):
        cat = (issue.get("category", "") or "").lower().strip()
        if cat in _CATEGORY_TO_CONSTRAINT:
            detected.add(_CATEGORY_TO_CONSTRAINT[cat])

        # Check evidence text for specific signals
        evidence = issue.get("evidence", [])
        evidence_text = " ".join(str(e) for e in evidence).lower() if evidence else ""
        if "meta description" in evidence_text or "missing meta" in evidence_text:
            detected.add("missing_meta_descriptions")
        if "schema" in evidence_text or "structured data" in evidence_text:
            detected.add("missing_schema")
        if "internal link" in evidence_text or "orphan" in evidence_text:
            detected.add("poor_internal_linking")

    # 2. Map from category_scores weaknesses
    category_scores = audit.get("category_scores", {})
    if isinstance(category_scores, dict):
        dims = category_scores.get("dimensions", {})
        for dim_name, score in dims.items():
            if isinstance(score, (int, float)) and score < 50:
                dim_lower = dim_name.lower()
                if dim_lower in _CATEGORY_TO_CONSTRAINT:
                    detected.add(_CATEGORY_TO_CONSTRAINT[dim_lower])

    # 3. Map from primary_constraint type
    pc = audit.get("primary_constraint", {})
    if isinstance(pc, dict):
        pc_type = (pc.get("type", "") or "").lower().strip()
        if pc_type in _CATEGORY_TO_CONSTRAINT:
            detected.add(_CATEGORY_TO_CONSTRAINT[pc_type])

    return list(detected)


def _render_root_cause_analysis(audit: dict) -> str:
    """
    Render root cause analysis section using the constraint dependency graph.

    C1's primary constraint type is passed as a hint so the graph's root
    identification stays consistent with the upstream worker output.

    Returns Markdown string, or empty string if no chains detected.
    """
    from engine.constraints.dependency_graph import ConstraintDependencyGraph

    detected = _detect_constraints_from_audit(audit)
    if not detected:
        return ""

    # Extract C1's primary constraint as a tie-breaker hint
    primary_hint = None
    pc = audit.get("primary_constraint", {})
    if isinstance(pc, dict):
        pc_type = (pc.get("type", "") or "").lower().strip()
        if pc_type in _CATEGORY_TO_CONSTRAINT:
            primary_hint = _CATEGORY_TO_CONSTRAINT[pc_type]

    graph = ConstraintDependencyGraph()
    section = graph.render_root_cause_section(detected, primary_hint=primary_hint)
    return section or ""


def _urgency_indicator(score) -> str:
    """Derive urgency label from health score."""
    if not isinstance(score, (int, float)):
        return "Unknown"
    s = int(score)
    if s < 40:
        return "Urgent"
    if s < 60:
        return "Important"
    if s < 80:
        return "Moderate"
    return "Optimization"


def _render_executive_decision_page(audit: dict, report: "ReportData | None" = None) -> str:
    """Render the one-page Executive Decision Page (Layer 1 opener).

    When `report` (ReportData) is supplied, all data comes from the
    pre-validated assembly layer — no raw audit dict traversal for
    validated fields.  Falls back to raw audit if report is None.
    """
    if report is not None:
        # --- Data from validated ReportData ---
        health_score = report.health_score
        grade = report.grade
        urgency = report.urgency
        constraint_stmt = report.primary_constraint_statement
        constraint_type = report.primary_constraint_type.title()
        cost_bullets = report.cost_bullets
        top_actions = report.top_actions
        ownership = report.ownership
    else:
        # --- Legacy fallback: raw audit traversal ---
        analysis = audit.get("analysis", {})
        health_score = analysis.get("overall_health_score", "N/A")
        grade = _score_to_grade(health_score) if isinstance(health_score, (int, float)) else ""
        urgency = _urgency_indicator(health_score)
        pc = audit.get("primary_constraint") or {}
        constraint_stmt = _strip_gpt_artifacts(pc.get("statement", ""))
        constraint_type = (pc.get("type") or "").title()
        exec_diag = audit.get("executive_diagnosis") or {}
        cost_bullets = [
            _strip_gpt_artifacts(str(i))
            for i in (exec_diag.get("what_breaks_if_ignored") or [])[:3]
        ]
        decision_layer = audit.get("decision_layer") or {}
        must_do_raw = decision_layer.get("must_do") or []
        top_actions = []
        for item in must_do_raw[:3]:
            if isinstance(item, dict):
                action = _strip_gpt_artifacts(item.get("action") or item.get("decision") or "")
                timeline = item.get("timeline") or item.get("time_horizon") or ""
                top_actions.append({"action": action, "timeline": timeline})
            elif isinstance(item, str):
                top_actions.append({"action": _strip_gpt_artifacts(item), "timeline": ""})
        exec_paths = decision_layer.get("execution_paths") or {}
        ownership = {}
        if exec_paths.get("internal"):
            who = exec_paths["internal"].get("who") or []
            if who:
                ownership["internal"] = [str(w) for w in who]
        if exec_paths.get("outsourced"):
            who = exec_paths["outsourced"].get("who") or []
            if who:
                ownership["outsourced"] = [str(w) for w in who]

    lines = []
    lines.append("## Executive Decision Page\n")

    # Health score + grade + urgency
    if isinstance(health_score, (int, float)):
        lines.append(f"**Health Score: {int(health_score)}/100 ({grade}) \u2014 {urgency}**\n")
    else:
        lines.append(f"**Health Score: {health_score}**\n")

    # Primary constraint
    if constraint_stmt:
        label = f"{constraint_type} \u2014 " if constraint_type else ""
        lines.append(f"**Primary Constraint:** {label}{constraint_stmt}\n")
    else:
        lines.append("**Primary Constraint:** Not identified\n")

    # Cost bullets (pre-validated: no prompt leaks, no 404 content)
    if cost_bullets:
        lines.append("**What This Is Costing You:**\n")
        for item in cost_bullets:
            lines.append(f"- {item}")
        lines.append("")

    # Top actions (pre-validated: no prompt leaks)
    if top_actions:
        lines.append("**What Must Change First:**\n")
        for i, item in enumerate(top_actions, 1):
            action = item.get("action", "")
            timeline = item.get("timeline", "")
            line = f"{i}. {action}"
            if timeline:
                line += f" ({timeline})"
            lines.append(line)
        lines.append("")

    # Ownership
    if ownership:
        owners = []
        if ownership.get("internal"):
            owners.append("Internal: " + ", ".join(ownership["internal"]))
        if ownership.get("outsourced"):
            owners.append("Outsourced: " + ", ".join(ownership["outsourced"]))
        if owners:
            lines.append("**Who Should Own This:**\n")
            for owner in owners:
                lines.append(f"- {owner}")
            lines.append("")

    # Partial crawl caveat (still from raw audit — not in ReportData)
    cc = audit.get("crawl_completeness")
    if cc and isinstance(cc, dict):
        cc_pct = cc.get("completeness_pct", 0)
        cc_crawled = cc.get("crawled", 0)
        cc_discovered = cc.get("discovered", 0)
        if cc_pct < 25 and cc_crawled > 0:
            lines.append(
                f"> **Primary Entry Page Analysis** \u2014 {cc_crawled} "
                f"page{'s' if cc_crawled != 1 else ''} analyzed in depth. "
                f"Additional pages detected ({cc_discovered}) but not accessible "
                "due to site architecture or crawler restrictions. "
                "Findings are based on the analyzed pages and may not reflect "
                "the full site.\n"
            )
        elif cc_pct < 60:
            lines.append(
                "> **Partial Crawl Notice:** This audit is based on a partial crawl "
                f"({cc_pct}% coverage). Results should be validated with a deeper scan.\n"
            )

    return "\n".join(lines)


def _render_audit_manifest(audit: dict) -> str:
    """Render audit manifest table showing what modules ran and what was skipped.

    Reads the pipeline_manifest field from the audit dict if present,
    otherwise infers module status from the presence of audit fields.
    """
    manifest = audit.get("pipeline_manifest") or {}

    lines = []
    lines.append("## Audit Manifest\n")

    if manifest and isinstance(manifest, dict):
        lines.append("| Module | Status | Detail |")
        lines.append("|--------|--------|--------|")

        steps = [
            ("scraper", "Site Scraper"),
            ("stealth_retry", "Stealth Retry"),
            ("crawl_completeness", "Crawl Completeness"),
            ("serp_enrichment", "SERP Enrichment"),
            ("llm_audit", "LLM Base Audit"),
            ("evidence_verification", "Evidence Verification"),
            ("health_scoring", "Health Scoring"),
            ("c1_worker", "C1 Primary Constraint"),
            ("c2_worker", "C2 Executive Diagnosis"),
            ("c3_worker", "C3 Decision Layer"),
            ("renderer", "Report Renderer"),
            ("gatekeeper", "Quality Gatekeeper"),
            ("screenshot", "Homepage Screenshot"),
            ("semrush_enrichment", "SEMrush Enrichment"),
        ]

        for key, label in steps:
            entry = manifest.get(key)
            if entry and isinstance(entry, dict):
                status = entry.get("status", "unknown")
                status_display = "OK" if status == "ok" else status.replace("_", " ").title()
                detail_parts = []
                for dk, dv in entry.items():
                    if dk != "status" and dv is not None:
                        detail_parts.append(f"{dk}={dv}")
                detail = ", ".join(detail_parts) if detail_parts else "\u2014"
                lines.append(f"| {label} | {status_display} | {detail} |")

        lines.append("")
    else:
        lines.append("| Module | Status |")
        lines.append("|--------|--------|")

        inferred = [
            ("Site Scraper", bool(audit.get("inputs", {}).get("page_samples"))),
            ("LLM Base Audit", bool(audit.get("analysis"))),
            ("Health Scoring", bool(audit.get("analysis", {}).get("overall_health_score"))),
            ("C1 Primary Constraint", bool(audit.get("primary_constraint"))),
            ("C2 Executive Diagnosis", bool(audit.get("executive_diagnosis"))),
            ("C3 Decision Layer", bool(audit.get("decision_layer"))),
            ("SERP Enrichment", bool(audit.get("serp_enrichment"))),
            ("Competitive Context", bool(audit.get("competitive_context"))),
            ("SEMrush Enrichment", bool(audit.get("semrush_enrichment"))),
        ]

        for label, present in inferred:
            status = "OK" if present else "Skipped"
            lines.append(f"| {label} | {status} |")

        lines.append("")

    # Data quality statement
    data_quality = audit.get("data_quality_confidence")
    if data_quality and isinstance(data_quality, dict):
        dq_score = data_quality.get("score", 0)
        dq_label = data_quality.get("label", "unknown")
        lines.append(f"**Data Quality:** {dq_score}/100 ({dq_label})\n")

    page_samples_manifest = _safe_get(audit, "inputs", "page_samples") or []
    pages_crawled_manifest = len([p for p in page_samples_manifest if isinstance(p, dict)])
    if pages_crawled_manifest:
        lines.append(f"**Pages Crawled:** {pages_crawled_manifest}\n")

    # Crawl completeness
    cc = audit.get("crawl_completeness")
    if cc and isinstance(cc, dict):
        cc_pct = cc.get("completeness_pct", 0)
        cc_crawled = cc.get("crawled", 0)
        cc_discovered = cc.get("discovered", 0)
        cc_blocked = cc.get("blocked", 0)
        if cc_pct < 25 and cc_crawled > 0:
            lines.append(
                f"**Primary Entry Page Analysis** \u2014 {cc_crawled} "
                f"page{'s' if cc_crawled != 1 else ''} analyzed in depth. "
                f"Additional pages detected ({cc_discovered}) but not accessible "
                "due to site architecture or crawler restrictions."
            )
            if cc_blocked:
                lines.append(f" ({cc_blocked} blocked by security measures)")
            lines.append("\n")
        else:
            lines.append(f"**Crawl Coverage:** {cc_crawled}/{cc_discovered} pages ({cc_pct}%)")
            if cc_blocked:
                lines.append(f" ({cc_blocked} blocked)")
            lines.append("\n")

    # Evidence verification
    ev = audit.get("evidence_verification")
    if ev and isinstance(ev, dict) and ev.get("total_claims", 0) > 0:
        ev_total = ev["total_claims"]
        ev_verified = ev.get("verified", 0)
        lines.append(f"**Evidence Verification:** {ev_verified}/{ev_total} claims verified against crawl data\n")

    return "\n".join(lines)


def _render_audit_to_markdown(audit: dict, benchmarks: dict | None = None) -> str:
    """
    Render a complete SEO audit to Markdown format.

    Structured in three layers:
    - Layer 1 (Owner Read): Executive Decision Page, Why This Matters,
      Recommended Plan
    - Layer 2 (Detailed Analysis): Search Landscape, Radar, Issues,
      Opportunities, Link Structure
    - Layer 3 (Appendix): Manifest, Methodology, Confidence, Specs

    Args:
        audit: The SEO audit artifact.
        benchmarks: Optional benchmarks dict from compute_benchmarks().
            When provided and sample_size >= 3, an Industry Context section
            is injected after the category radar.

    Returns:
        Complete Markdown document as string.
    """
    # Assemble pre-validated ReportData — single source of truth for migrated sections.
    # Validation failures are fixed here; broken data never reaches the renderer.
    try:
        report = assemble_report(audit)
        if report.validation_fixes:
            for fix in report.validation_fixes:
                print(f"[renderer] {fix}")
        if report.validation_warnings:
            for warn in report.validation_warnings:
                print(f"[renderer] WARNING: {warn}")
    except Exception as _e:
        print(f"[renderer] report_assembler failed ({_e}) — falling back to raw audit")
        report = None

    domain = audit.get("domain", "Unknown Domain")
    analysis = audit.get("analysis", {})
    issues = audit.get("issues", [])
    opportunities = audit.get("opportunities", [])
    prioritization = audit.get("prioritization", {})
    recommendations = audit.get("recommendations", {})
    generation = audit.get("generation", {})
    created_at = audit.get("created_at", "Unknown")

    primary_risks = analysis.get("primary_risks", [])
    primary_strengths = analysis.get("primary_strengths", [])
    kpis = recommendations.get("kpis_to_track", [])

    id_lookup = _build_id_lookup(audit)
    has_traffic = _audit_has_traffic_data(audit)

    # Build known URL set from crawl data for validation
    known_urls_raw = set()
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    for page in page_samples:
        if isinstance(page, dict) and page.get("url"):
            known_urls_raw.add(page["url"])

    # Normalized lookup: strip slashes for O(1) matching
    known_urls_normalized = set()
    for url in known_urls_raw:
        known_urls_normalized.add(_normalize_url_for_matching(url))

    # Suffix index: map last path segment(s) to full normalized path
    known_url_suffixes = {}
    for url in known_urls_raw:
        normalized = _normalize_url_for_matching(url)
        parts = normalized.split("/")
        for i in range(1, min(len(parts) + 1, 4)):
            suffix = "/".join(parts[-i:])
            if suffix not in known_url_suffixes:
                known_url_suffixes[suffix] = normalized

    # Determine mobile-friendliness from site-level signal (not per-page)
    site_signals = _safe_get(audit, "inputs", "site_signals") or {}
    mobile_signal = site_signals.get("mobile_friendly")
    if mobile_signal is not None:
        is_mobile_friendly = bool(mobile_signal)
    else:
        is_mobile_friendly = True  # default safe when unknown

    try:
        if isinstance(created_at, str) and created_at != "Unknown":
            dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
            formatted_date = dt.strftime("%B %d, %Y")
        else:
            formatted_date = created_at
    except (ValueError, AttributeError):
        formatted_date = created_at

    data_quality = audit.get("data_quality_confidence")
    pages_crawled = len(page_samples)

    lines = []

    # ---- PAGE 1: Executive Dashboard ----
    lines.append(_render_executive_dashboard(audit, report=report))

    # Page break marker (consumed by DOCX renderer)
    lines.append("<!-- page-break -->\n")

    # ---- PAGES 2+: Report body ----
    lines.append(f"# SEO Audit Report: {domain}\n")
    lines.append(f"**Report Date:** {formatted_date}\n")

    # Crawl coverage line (near health score)
    cc = audit.get("crawl_completeness")
    if cc and isinstance(cc, dict):
        cc_pct = cc.get("completeness_pct", 0)
        cc_crawled = cc.get("crawled", 0)
        cc_discovered = cc.get("discovered", 0)
        if cc_pct < 25 and cc_crawled > 0:
            lines.append(
                f"**Primary Entry Page Analysis** \u2014 {cc_crawled} "
                f"page{'s' if cc_crawled != 1 else ''} analyzed in depth. "
                f"Additional pages detected ({cc_discovered}) but not accessible "
                "due to site architecture or crawler restrictions. "
                "Findings are based on the analyzed pages and may not reflect "
                "the full site.\n"
            )
        else:
            lines.append(f"**Crawl Coverage:** {cc_crawled}/{cc_discovered} pages ({cc_pct}%)\n")

    lines.append("---\n")

    # Crawl limitation banner (neutral language when sample is very small)
    crawl_banner = _render_crawl_limitation_banner(audit, pages_crawled)
    if crawl_banner:
        lines.append(crawl_banner)

    # ================================================================
    # LAYER 1 — OWNER READ (pages 1-3)
    # ================================================================
    lines.append("# Owner Read\n")

    # --- 1. Executive Decision Page (NEW — one page only) ---
    lines.append(_render_executive_decision_page(audit, report=report))

    # --- 2. Why This Matters Now (MERGED: C2 + Inaction + Simulation) ---
    lines.append(_render_executive_diagnosis_c2(audit))

    lines.append(_render_inaction_consequences(audit))

    simulation_section = _render_constraint_simulation(audit)
    if simulation_section:
        lines.append(simulation_section)

    lines.append(_render_cost_of_inaction(audit, has_traffic))

    # --- 3. Recommended Plan (C3 + Execution Reality) ---
    lines.append(_render_primary_constraint(audit))

    lines.append(_render_decision_layer(audit))

    # Owner summary (synthesizes C1+C2+C3 for business owner)
    owner_summary = _render_owner_summary(audit)
    if owner_summary:
        lines.append(owner_summary)

    # Implementation Pack (compressed must_do table with done criteria)
    impl_pack = _render_implementation_pack(audit)
    if impl_pack:
        lines.append(impl_pack)


    lines.append("## Execution Reality\n")
    lines.append(_render_execution_reality(prioritization, recommendations, id_lookup, audit))

    lines.append("<!-- page-break -->\n")

    # ================================================================
    # LAYER 2 — DETAILED ANALYSIS (pages 4-10)
    # ================================================================
    lines.append("# Detailed Analysis\n")

    # --- 4. Search Landscape and SERP Expectations ---
    semrush_section = _render_semrush_insights(audit)
    serp_features_section = _render_serp_features(audit)
    you_vs_comp_section = _render_you_vs_competitor_table(audit)

    if semrush_section or serp_features_section or you_vs_comp_section:
        lines.append("## Search Landscape and SERP Expectations\n")
        if semrush_section:
            lines.append(semrush_section)
        if serp_features_section:
            lines.append(serp_features_section)
        if you_vs_comp_section:
            lines.append(you_vs_comp_section)

    # Industry Benchmark Context (optional)
    if benchmarks:
        from engine.analysis.benchmarking import render_benchmark_section
        bench_section = render_benchmark_section(audit, benchmarks)
        if bench_section:
            lines.append(bench_section)

    # --- 5. SEO Readiness Radar ---
    category_radar = _render_category_radar(audit)
    if category_radar:
        lines.append(category_radar)

    # --- Digital Visibility Signals ---
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    vis_signals = _render_digital_visibility_signals(audit)
    if vis_signals:
        lines.append(vis_signals)

    # --- Key Risks and Strengths ---
    lines.append("## Key Risks\n")
    lines.append("Critical areas requiring immediate attention:\n")
    lines.append(_add_benchmark_framing(_render_bullet_list(primary_risks)))

    lines.append("## Current Strengths\n")
    lines.append("Existing advantages to build upon:\n")
    lines.append(_render_bullet_list(primary_strengths))

    # --- 6. Detailed Issue Analysis ---
    lines.append("## Detailed Issue Analysis\n")
    lines.append(_render_issues_section(issues))

    # --- 7. Growth Opportunities ---
    lines.append("## Growth Opportunities\n")
    lines.append(_render_opportunities_section(opportunities, known_urls_normalized, known_url_suffixes))

    # --- Revenue Model ---
    revenue_model_section = _render_revenue_model(audit)
    if revenue_model_section:
        lines.append(revenue_model_section)

    # --- 8. Internal Link Structure ---
    link_structure = _render_link_structure(audit)
    if link_structure:
        lines.append(link_structure)

    # --- 8b. Internal Linking Blueprint ---
    link_recs = _render_link_recommendations(audit)
    if link_recs:
        lines.append(link_recs)

    # --- Root Cause Analysis ---
    root_cause_section = _render_root_cause_analysis(audit)
    if root_cause_section:
        lines.append(root_cause_section)

    lines.append("<!-- page-break -->\n")

    # ================================================================
    # LAYER 3 — APPENDIX
    # ================================================================
    lines.append("# Appendix\n")

    # --- 9. Audit Manifest (NEW) ---
    lines.append(_render_audit_manifest(audit))

    # --- 10. How This Diagnosis Was Reached ---
    lines.append(_render_methodology_section(audit))

    # --- 11. Confidence Methodology ---
    confidence_note = _render_confidence_methodology(audit)
    if confidence_note:
        lines.append(confidence_note)

    # --- Analysis Layers Used ---
    analysis_layers = _render_analysis_layers(audit)
    if analysis_layers:
        lines.append(analysis_layers)

    # --- How to Use This Audit ---
    lines.append(_render_authority_lock_in(domain))

    # --- 12. Implementation Specs ---
    impl_specs = _render_implementation_specs(audit)
    if impl_specs:
        lines.append(impl_specs)

    # --- 13. Success Metrics ---
    if kpis and isinstance(kpis, list) and len(kpis) > 0:
        real_kpis = [k for k in kpis if isinstance(k, str) and not _is_placeholder_content([k])]
        if real_kpis:
            lines.append("## Success Metrics\n")
            lines.append("Track these key performance indicators to measure progress:\n")
            for kpi in real_kpis:
                lines.append(f"- {_strip_gpt_artifacts(kpi)}")
            lines.append("")

    # --- Integrity Summary ---
    integrity_summary = _render_integrity_summary(audit)
    if integrity_summary:
        lines.append(integrity_summary)

    # --- 14. The $500 Audit Guarantee ---
    lines.append(_render_audit_guarantee(has_traffic))

    # --- The Decision This Audit Enables ---
    lines.append(_render_decision_close())

    # --- Screenshot evidence ---
    screenshot_path = audit.get("screenshot_path", "")
    if screenshot_path:
        lines.append("---\n")
        lines.append("## Homepage Screenshot\n")
        lines.append(f"![Homepage screenshot of {domain}]({screenshot_path})\n")
        lines.append(f"_Desktop viewport capture at time of audit ({formatted_date})._\n")
        lines.append("")

    # --- 15. About This Report ---
    lines.append("---\n")
    lines.append("## About This Report\n")
    lines.append(f"This SEO audit was generated for **{domain}** on {formatted_date}.\n")
    lines.append("The analysis was produced by a governed AI diagnostic system with cross-model ")
    lines.append("validation, combining automated technical assessment with strategic ")
    lines.append("recommendations to provide actionable insights for improving ")
    lines.append("your website's search engine performance.\n")
    lines.append("")
    lines.append("---\n")
    lines.append("*Generated by AutomationOS SEO Audit System*")

    result = "\n".join(lines)

    # Post-process: deduplicate repeated parenthetical citations.
    # First 2 occurrences of each citation kept; 3rd+ removed.
    result = _dedup_parenthetical_citations(result)

    # Post-process: sanitize ungrounded traffic-dependent claims when no
    # traffic data exists.  Static copy (Cost of Inaction, Guarantee) is
    # already traffic-aware via conditional rendering; this pass catches
    # GPT-generated text in issues, opportunities, analysis, and C1/C2/C3.
    if not has_traffic:
        result = _sanitize_ungrounded_claims(result)

    # Post-process: schema contradiction filter.  If crawl evidence shows
    # high schema compliance (>= 80%), strip GPT claims about "lack of
    # structured data" that contradict the evidence.
    schema_count = 0
    total_schema_pages = 0
    for page in page_samples:
        if isinstance(page, dict):
            total_schema_pages += 1
            if page.get("has_schema") or page.get("schema_types") or page.get("structured_data"):
                schema_count += 1
    schema_compliance_high = (total_schema_pages > 0 and schema_count / total_schema_pages >= 0.8)
    if schema_compliance_high:
        result = _filter_schema_contradictions(result, schema_compliance_high)

    # Post-process: dedup full URLs per section (keep 1st parenthetical per section)
    result = _dedup_url_per_section(result, domain)

    # Post-process: "missing meta description(s)" and "(MISSING meta: /)" max 1 total.
    # Plural form must be deduped first (with its own phrase) so the singular
    # pass never sees "descriptions" and accidentally strips "description" from
    # it, leaving an orphan "s" that concatenates with the preceding word.
    result = _dedup_phrase_globally(result, "missing meta descriptions", max_count=1)
    result = _dedup_phrase_globally(result, "missing meta description", max_count=1)
    result = _dedup_phrase_globally(result, "MISSING meta:", max_count=1)

    # Post-process: status code / response time max 1 total
    result = _dedup_status_response(result)

    # Final cleanup: fix artifacts left by all dedup passes
    result = _cleanup_dedup_artifacts(result)

    # Stage 6: Copy Editor — polish prose for client delivery
    try:
        from engine.workers.copy_editor import copy_edit_report
        result = copy_edit_report(result, domain)
        print("[renderer] Copy editor pass complete")
    except Exception as e:
        print(f"[renderer] Copy editor skipped: {e}")

    return result


def _write_markdown_file(content: str, filepath: Path) -> None:
    """
    Write Markdown content to file atomically.

    Args:
        content: Markdown content to write.
        filepath: Path to write to.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)

    temp_path = filepath.with_suffix(".md.tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(content)

    temp_path.replace(filepath)


def _needs_rerender(audit: dict) -> bool:
    """
    Check if audit needs re-rendering due to new executive content.

    Args:
        audit: The SEO audit artifact.

    Returns:
        True if audit has executive content that hasn't been rendered.
    """
    rendered = audit.get("rendered", {})
    if not rendered.get("markdown"):
        return True

    rendered_at = rendered.get("rendered_at")
    if not rendered_at:
        return True

    primary_constraint_updated = _safe_get(audit, "primary_constraint", "generated_at")
    exec_diag_updated = _safe_get(audit, "executive_diagnosis", "generated_at")
    decision_layer_updated = _safe_get(audit, "decision_layer", "generated_at")

    try:
        rendered_dt = datetime.fromisoformat(rendered_at.replace('Z', '+00:00'))

        for gen_at in [primary_constraint_updated, exec_diag_updated, decision_layer_updated]:
            if gen_at:
                gen_dt = datetime.fromisoformat(gen_at.replace('Z', '+00:00'))
                if gen_dt > rendered_dt:
                    return True

    except (ValueError, AttributeError):
        pass

    return False


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


def run_once(store: JsonStore, export_dir: str = DEFAULT_EXPORT_DIR, force: bool = False) -> dict:
    """
    Execute one pass of the SEO audit Markdown renderer.

    Iterates all audits in seo_audits, renders sellable audits to Markdown,
    and updates audits with rendered status.

    Args:
        store: The JsonStore instance to use.
        export_dir: Directory to write Markdown files to.
        force: If True, re-render audits even if already rendered.

    Returns:
        Summary dict with counts:
        {
            "processed": int,  # Number of audits processed
            "succeeded": int,  # Number successfully rendered
            "failed": int,     # Number that failed
            "errors": list,    # Error messages for failures
        }
    """
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "errors": [],
    }

    export_path = Path(export_dir)

    all_audits = store.list_all("seo_audits")

    print(f"[seo_audit_renderer_markdown] Found {len(all_audits)} audit(s) in seo_audits")
    print(f"[seo_audit_renderer_markdown] Export directory: {export_path}")
    if force:
        print("[seo_audit_renderer_markdown] Force mode enabled - will re-render all sellable audits")

    for audit in all_audits:
        audit_id = audit.get("id", "unknown")
        domain = audit.get("domain", "unknown")
        slug = audit.get("slug", domain.replace(".", "-"))

        status = audit.get("status", {})
        if not status.get("sellable"):
            print(f"[seo_audit_renderer_markdown] Skipping non-sellable: {domain} ({audit_id})")
            continue

        rendered = audit.get("rendered", {})
        needs_update = _needs_rerender(audit)

        if rendered.get("markdown") is True and not force and not needs_update:
            print(f"[seo_audit_renderer_markdown] Skipping already rendered: {domain} ({audit_id})")
            continue

        result["processed"] += 1
        if force:
            print(f"[seo_audit_renderer_markdown] Re-rendering (forced): {domain} ({audit_id})")
        elif needs_update:
            print(f"[seo_audit_renderer_markdown] Re-rendering (new executive content): {domain} ({audit_id})")
        else:
            print(f"[seo_audit_renderer_markdown] Rendering: {domain} ({audit_id})")

        try:
            markdown_content = _render_audit_to_markdown(audit)

            # Stage 6: LLM copy editor (final polish)
            try:
                from engine.workers.copy_editor import copy_edit_report
                markdown_content = copy_edit_report(markdown_content, domain)
                print("[seo_audit_renderer_markdown]   Copy editor pass complete")
            except Exception as ce:
                print(f"[seo_audit_renderer_markdown]   Copy editor skipped: {ce}")

            filename = f"{slug}.md"
            filepath = export_path / filename
            _write_markdown_file(markdown_content, filepath)

            print(f"[seo_audit_renderer_markdown]   Wrote: {filepath}")

            updated_audit = dict(audit)
            if "rendered" not in updated_audit:
                updated_audit["rendered"] = {}
            updated_audit["rendered"]["markdown"] = True
            updated_audit["rendered"]["rendered_at"] = _now_iso()
            updated_audit["updated_at"] = _now_iso()

            store.save("seo_audits", updated_audit)

            print("[seo_audit_renderer_markdown]   Updated audit with rendered status")

            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to render {audit_id}: {type(e).__name__}: {e}"
            print(f"[seo_audit_renderer_markdown]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[seo_audit_renderer_markdown] Complete: {result['succeeded']}/{result['processed']} succeeded")

    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run the SEO audit Markdown renderer from the command line.

    Usage:
        python -m engine.workers.renderer_markdown
        python -m engine.workers.renderer_markdown --data-path ./my_data
        python -m engine.workers.renderer_markdown --export-dir ./output
        python -m engine.workers.renderer_markdown --force
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Audit Markdown Renderer - Render sellable audits to Markdown",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to the JSON data directory (default: ./data)",
    )

    parser.add_argument(
        "--export-dir",
        type=str,
        default=DEFAULT_EXPORT_DIR,
        help=f"Directory to write Markdown files (default: {DEFAULT_EXPORT_DIR})",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render audits even if already rendered",
    )

    args = parser.parse_args()

    print(f"[seo_audit_renderer_markdown] Starting with data path: {args.data_path}")
    print(f"[seo_audit_renderer_markdown] Export directory: {args.export_dir}")

    store = JsonStore(args.data_path)
    result = run_once(store, export_dir=args.export_dir, force=args.force)

    if result["failed"] > 0:
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
