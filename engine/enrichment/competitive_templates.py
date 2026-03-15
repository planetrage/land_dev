"""Competitive narrative templates — prompt fragments for C2/C3 enrichment.

Each template function takes an ``EnrichmentBundle`` and returns a plain-text
prompt fragment (``str``) or ``None`` when the supporting data is insufficient.

The master function ``build_competitive_narrative()`` assembles all available
fragments into a single prompt section.  When no enrichment data exists it
returns an empty string — zero change to existing prompt behaviour.

No LLM calls.  Pure deterministic text assembly.
"""

from __future__ import annotations

from engine.enrichment.enrichment_bundle import EnrichmentBundle


# ---------------------------------------------------------------------------
# 1. Authority Delta Framing
# ---------------------------------------------------------------------------

def render_authority_delta(enrichment: EnrichmentBundle) -> str | None:
    """Frame the domain-authority gap between audited site and competitors.

    Requires: authority data on the audited domain AND at least one
    competitor with a non-zero domain_authority.
    """
    if not enrichment.has_authority_data:
        return None

    comps_with_da = [
        c for c in enrichment.competitors if c.domain_authority > 0
    ]
    if not comps_with_da:
        return None

    our_da = enrichment.authority.domain_authority
    avg_da = sum(c.domain_authority for c in comps_with_da) / len(comps_with_da)
    delta = abs(our_da - avg_da)

    if our_da < avg_da:
        direction = "deficit"
        implication = (
            "search engines are more likely to rank competitor pages above "
            "yours for contested queries"
        )
    else:
        direction = "advantage"
        implication = (
            "you have a trust signal edge — the priority is converting "
            "that authority into visible content"
        )

    top = max(comps_with_da, key=lambda c: c.domain_authority)

    source_note = f"Based on {enrichment.authority.source} data." if enrichment.authority.source else ""

    return (
        f"AUTHORITY DELTA: Your domain authority is {our_da:.0f}. "
        f"Your top {len(comps_with_da)} competitor(s) average {avg_da:.0f} "
        f"(highest: {top.domain} at {top.domain_authority:.0f}). "
        f"This {direction} of {delta:.0f} points means {implication}. "
        f"{source_note} (confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 2. Backlink Gap Analysis
# ---------------------------------------------------------------------------

def render_backlink_gap(enrichment: EnrichmentBundle) -> str | None:
    """Frame the referring-domain gap versus top competitor.

    Requires: backlink data on the audited domain AND at least one
    competitor with referring_domains > 0.
    """
    if not enrichment.has_backlink_data:
        return None

    comps_with_bl = [
        c for c in enrichment.competitors if c.referring_domains > 0
    ]
    if not comps_with_bl:
        return None

    our_rd = enrichment.backlinks.referring_domains
    top = max(comps_with_bl, key=lambda c: c.referring_domains)
    gap = top.referring_domains - our_rd

    if gap > 0:
        strategy = (
            f"closing this gap requires a sustained link-building or "
            f"digital PR campaign targeting {gap}+ unique domains"
        )
    else:
        strategy = (
            "your backlink profile is competitive — focus on "
            "content quality and technical health to maintain the edge"
        )

    source_note = f"Based on {enrichment.backlinks.source} data." if enrichment.backlinks.source else ""

    return (
        f"BACKLINK GAP: You have {our_rd:,} referring domains. "
        f"{top.domain} has {top.referring_domains:,}. "
        f"The {abs(gap):,}-domain gap suggests {strategy}. "
        f"{source_note} (confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 3. Content Depth Comparison
# ---------------------------------------------------------------------------

def render_content_depth(enrichment: EnrichmentBundle) -> str | None:
    """Compare average content depth between audited site and competitors.

    Requires: at least one content_depth entry AND your_avg_word_count > 0.
    """
    if not enrichment.has_content_depth:
        return None
    if enrichment.your_avg_word_count <= 0:
        return None

    our_wc = enrichment.your_avg_word_count
    entries = enrichment.content_depth
    avg_comp_wc = sum(e.avg_word_count for e in entries) / len(entries)

    if avg_comp_wc <= 0:
        return None

    ratio = our_wc / avg_comp_wc
    top = max(entries, key=lambda e: e.avg_word_count)

    if ratio < 0.75:
        impact = (
            "this content gap likely limits your topical authority "
            "and reduces ranking potential for competitive queries"
        )
    elif ratio < 1.0:
        impact = (
            "your content is within range but thinner than the "
            "competitive average — targeted expansion on key pages "
            "could close the gap"
        )
    else:
        impact = (
            "your content depth is competitive — focus on quality, "
            "structure, and internal linking rather than word count"
        )

    topic_note = f" on {top.topic}" if top.topic else ""

    return (
        f"CONTENT DEPTH: Competitor analysis shows {top.competitor_domain} "
        f"publishes ~{top.avg_word_count:,}-word content{topic_note}. "
        f"Your equivalent pages average {our_wc:,} words. "
        f"Competitive average is {avg_comp_wc:,.0f} words. {impact.capitalize()}. "
        f"(confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 4. SERP Feature Visibility
# ---------------------------------------------------------------------------

def render_serp_features(enrichment: EnrichmentBundle) -> str | None:
    """Highlight SERP features competitors hold and you don't.

    Requires: at least one SERP feature entry.
    """
    if not enrichment.has_serp_features:
        return None

    held = [f for f in enrichment.serp_features if f.your_status.lower() not in ("not present", "none", "")]
    missing = [f for f in enrichment.serp_features if f.your_status.lower() in ("not present", "none", "")]

    if not missing and not held:
        return None

    parts = []
    if missing:
        owners = {}
        for f in missing:
            owners.setdefault(f.owner, []).append(f.feature)
        owner_strs = [
            f"{domain} holds {', '.join(feats)}"
            for domain, feats in owners.items()
            if domain
        ]
        feature_names = ", ".join(f.feature for f in missing)
        parts.append(
            f"Your competitors appear in these SERP features you do not hold: "
            f"{feature_names}."
        )
        if owner_strs:
            parts.append(f"Specifically: {'; '.join(owner_strs)}.")
        parts.append(
            f"Each missing feature is a visibility opportunity "
            f"that competitors are capturing instead."
        )

    if held:
        held_names = ", ".join(f.feature for f in held)
        parts.append(f"You currently hold: {held_names}.")

    return (
        f"SERP FEATURE VISIBILITY: {' '.join(parts)} "
        f"(confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 5. Keyword Overlap Analysis
# ---------------------------------------------------------------------------

def render_keyword_overlap(enrichment: EnrichmentBundle) -> str | None:
    """Frame the keyword coverage gap versus competitors.

    Requires: keyword data with total_market_keywords > 0.
    """
    if not enrichment.has_keyword_data:
        return None

    kw = enrichment.keywords
    if kw.total_market_keywords <= 0:
        return None

    coverage_pct = (
        (kw.your_ranking_keywords / kw.total_market_keywords * 100)
        if kw.total_market_keywords > 0
        else 0
    )

    parts = [
        f"Of {kw.total_market_keywords:,} keywords in your market, "
        f"you rank for {kw.your_ranking_keywords:,} ({coverage_pct:.0f}%)."
    ]

    # Top competitor by keyword count
    if kw.competitor_keywords:
        top_domain, top_count = max(kw.competitor_keywords, key=lambda x: x[1])
        parts.append(
            f"{top_domain} ranks for {top_count:,}."
        )

    if kw.gap_keywords > 0:
        parts.append(
            f"{kw.gap_keywords:,} keywords represent untapped opportunity "
            f"where competitors rank and you do not."
        )

    source_note = f"Based on {kw.source} data." if kw.source else ""

    return (
        f"KEYWORD OVERLAP: {' '.join(parts)} "
        f"{source_note} (confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 6. PageSpeed Posture
# ---------------------------------------------------------------------------

def render_pagespeed_posture(enrichment: EnrichmentBundle) -> str | None:
    """Frame the site's performance posture from PageSpeed data.

    Requires: pagespeed data with at least one page measured.
    """
    if not enrichment.has_pagespeed:
        return None

    ps = enrichment.pagespeed
    parts = []

    if ps.avg_performance_score is not None:
        rating = f" ({ps.overall_rating})" if ps.overall_rating else ""
        parts.append(
            f"Average performance score {ps.avg_performance_score:.0f}/100{rating} "
            f"across {ps.pages_measured} page(s)."
        )

    if ps.worst_lcp_ms is not None and ps.worst_lcp_url:
        parts.append(f"Worst LCP: {ps.worst_lcp_ms:,}ms on {ps.worst_lcp_url}.")

    if not parts:
        return None

    return (
        f"PAGESPEED POSTURE: {' '.join(parts)} "
        f"(confidence: {enrichment.confidence})"
    )


# ---------------------------------------------------------------------------
# 7. Competitor PageSpeed (Measured)
# ---------------------------------------------------------------------------

def render_competitor_pagespeed(enrichment: EnrichmentBundle) -> str | None:
    """Render measured competitor PageSpeed scores.

    Only renders scores that were actually measured via the PageSpeed API.
    Requires: at least one competitor_pagespeed entry.
    """
    if not enrichment.has_competitor_pagespeed:
        return None

    lines = []
    for entry in enrichment.competitor_pagespeed:
        if entry.score is not None:
            rating = f" ({entry.rating})" if entry.rating and entry.rating != "unknown" else ""
            lcp_note = f", LCP {entry.lcp_ms:,}ms" if entry.lcp_ms is not None else ""
            lines.append(f"  - {entry.domain}: {entry.score}/100{rating}{lcp_note}")
        else:
            lines.append(f"  - {entry.domain}: measurement failed")

    if not lines:
        return None

    return (
        "COMPETITOR PAGESPEED (MEASURED — use these numbers, do NOT estimate "
        "or fabricate competitor performance scores):\n"
        + "\n".join(lines)
    )


# ---------------------------------------------------------------------------
# Master assembler
# ---------------------------------------------------------------------------

_TEMPLATE_FUNCTIONS = [
    render_authority_delta,
    render_backlink_gap,
    render_content_depth,
    render_serp_features,
    render_keyword_overlap,
    render_pagespeed_posture,
    render_competitor_pagespeed,
]


def build_competitive_narrative(enrichment: EnrichmentBundle | None) -> str:
    """Assemble all available competitive narrative fragments.

    Returns a structured prompt section ready for injection into C2/C3
    prompts.  Only includes narratives where supporting data exists.
    Returns empty string if no enrichment or no competitive data available.
    """
    if enrichment is None:
        return ""

    fragments = []
    for fn in _TEMPLATE_FUNCTIONS:
        result = fn(enrichment)
        if result is not None:
            fragments.append(result)

    if not fragments:
        return ""

    header = (
        "COMPETITIVE POSITIONING ANALYSIS:\n"
        "(Use this data to strengthen your diagnosis. "
        "Do NOT override structural scoring with competitive data.)\n"
        "PERFORMANCE DATA RULE: For competitor performance claims, use ONLY "
        "the measured PageSpeed data provided. Do NOT fabricate or estimate "
        "performance metrics like PSI scores, load times, or bounce rates. "
        "If no measured data exists for a competitor, say 'performance data "
        "not available' instead of guessing.\n"
    )
    return header + "\n\n".join(fragments)
