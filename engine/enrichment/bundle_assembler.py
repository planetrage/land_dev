"""Build an EnrichmentBundle from existing audit data.

Bridges the gap between the current audit dict structure (Perplexity
``competitive_context``, SERP evidence, SEMrush enrichment) and the
typed ``EnrichmentBundle`` that narrative templates consume.

When SEMrush or other data sources populate richer fields in the future,
this assembler extracts them automatically.

No LLM calls.  Pure deterministic mapping.
"""

from __future__ import annotations

from datetime import datetime, timezone

from engine.enrichment.enrichment_bundle import (
    AuthorityMetrics,
    BacklinkProfile,
    CompetitorPageSpeedEntry,
    CompetitorProfile,
    ContentDepthEntry,
    EnrichmentBundle,
    KeywordData,
    PageSpeedSummary,
    PerKeywordEntry,
    SerpFeatureEntry,
    TrafficEstimate,
)


def assemble_enrichment_bundle(audit: dict) -> EnrichmentBundle | None:
    """Build an EnrichmentBundle from an audit artifact dict.

    Returns None when the audit contains no usable competitive data
    (i.e., no Perplexity context, no SERP evidence, no SEMrush data).
    """
    domain = audit.get("domain", "")

    competitors = _extract_competitors(audit)
    authority = _extract_authority(audit)
    backlinks = _extract_backlinks(audit)
    keywords = _extract_keywords(audit)
    keyword_rankings = _extract_keyword_rankings(audit)
    keyword_gap_detail = _extract_keyword_gap_detail(audit)
    traffic = _extract_traffic(audit)
    pagespeed = _extract_pagespeed(audit)
    comp_pagespeed = _extract_competitor_pagespeed(audit)
    serp_features = _extract_serp_features(audit)
    content_depth = _extract_content_depth(audit)
    your_wc = _extract_your_word_count(audit)

    # Determine overall confidence
    confidence = "estimated"
    semrush = audit.get("semrush_enrichment")
    if semrush and isinstance(semrush, dict) and semrush.get("data"):
        confidence = "measured"

    # Determine sources
    sources_list: list[str] = []
    competitive = audit.get("competitive_context")
    if competitive and isinstance(competitive, dict):
        sources_list.append(competitive.get("source", "perplexity"))
    if semrush and isinstance(semrush, dict) and semrush.get("data"):
        sources_list.append("semrush")
    serp = audit.get("serp_evidence")
    if serp and isinstance(serp, dict) and serp.get("queries"):
        sources_list.append("serp_evidence")
    ps_meta = audit.get("scrape_metadata")
    if ps_meta and isinstance(ps_meta, dict) and ps_meta.get("pagespeed_summary"):
        sources_list.append("pagespeed_insights")

    source_str = "+".join(sources_list) if sources_list else ""

    # Only return a bundle if we have something useful
    has_data = (
        competitors
        or authority is not None
        or backlinks is not None
        or keywords is not None
        or keyword_rankings
        or traffic is not None
        or pagespeed is not None
        or comp_pagespeed
        or serp_features
        or content_depth
    )
    if not has_data:
        return None

    return EnrichmentBundle(
        domain=domain,
        competitors=tuple(competitors),
        authority=authority,
        backlinks=backlinks,
        keywords=keywords,
        keyword_rankings=tuple(keyword_rankings),
        keyword_gap_detail=tuple(keyword_gap_detail),
        traffic=traffic,
        pagespeed=pagespeed,
        competitor_pagespeed=tuple(comp_pagespeed),
        serp_features=tuple(serp_features),
        content_depth=tuple(content_depth),
        your_avg_word_count=your_wc,
        source=source_str,
        sources=tuple(sources_list),
        confidence=confidence,
        assembled_at=datetime.now(timezone.utc).isoformat(),
    )


def assemble_from_sources(
    domain: str,
    semrush_bundle: dict | None = None,
    perplexity_context: dict | None = None,
    serp_evidence: dict | None = None,
    pagespeed_summary: dict | None = None,
    page_samples: list | None = None,
) -> EnrichmentBundle | None:
    """Assemble from individual source dicts (convenience wrapper).

    Builds an audit-shaped dict internally and delegates to
    ``assemble_enrichment_bundle()`` so extraction logic is not duplicated.
    """
    audit: dict = {"domain": domain}
    if semrush_bundle:
        audit["semrush_enrichment"] = {"data": semrush_bundle}
    if perplexity_context:
        audit["competitive_context"] = perplexity_context
    if serp_evidence:
        audit["serp_evidence"] = serp_evidence
    if pagespeed_summary:
        audit.setdefault("scrape_metadata", {})["pagespeed_summary"] = pagespeed_summary
    if page_samples:
        audit["inputs"] = {"page_samples": page_samples}
    return assemble_enrichment_bundle(audit)


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def _extract_competitors(audit: dict) -> list[CompetitorProfile]:
    """Extract competitor profiles from Perplexity and/or SEMrush data."""
    competitors = []
    seen_domains: set[str] = set()

    # Perplexity competitive_context
    cc = audit.get("competitive_context")
    if cc and isinstance(cc, dict):
        for comp in cc.get("competitors", []):
            if not isinstance(comp, dict):
                continue
            domain = comp.get("name", comp.get("domain", "")).strip()
            if not domain or domain in seen_domains:
                continue
            seen_domains.add(domain)
            competitors.append(CompetitorProfile(
                domain=domain,
                advantage=comp.get("advantage", comp.get("what_they_do_better", "")),
                source=comp.get("source", comp.get("cited_source", "")),
            ))

    # SEMrush enrichment — organic competitors
    semrush = audit.get("semrush_enrichment")
    if semrush and isinstance(semrush, dict):
        data = semrush.get("data", {})
        for comp in data.get("organic_competitors", []):
            if not isinstance(comp, dict):
                continue
            domain = comp.get("domain", "").strip()
            if not domain or domain in seen_domains:
                continue
            seen_domains.add(domain)
            competitors.append(CompetitorProfile(
                domain=domain,
                domain_authority=float(comp.get("authority_score", 0)),
                referring_domains=int(comp.get("referring_domains", 0)),
                organic_traffic=int(comp.get("organic_traffic", 0)),
                common_keywords=int(comp.get("common_keywords", 0)),
                source="semrush",
            ))

    # SERP evidence competitors (basic — domain + snippet only)
    serp = audit.get("serp_evidence", {})
    if isinstance(serp, dict):
        for query_data in serp.get("queries", {}).values():
            if not isinstance(query_data, dict):
                continue
            for comp in query_data.get("competitors", []):
                if not isinstance(comp, dict):
                    continue
                domain = comp.get("domain", "").strip()
                if not domain or domain in seen_domains:
                    continue
                seen_domains.add(domain)
                competitors.append(CompetitorProfile(
                    domain=domain,
                    advantage=comp.get("snippet", ""),
                    source="serp_evidence",
                ))

    return competitors


def _extract_authority(audit: dict) -> AuthorityMetrics | None:
    """Extract authority metrics from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return None
    data = semrush.get("data", {})
    da = float(data.get("authority_score", 0))
    rd = int(data.get("referring_domains", 0))
    bl = int(data.get("backlinks_total", 0))
    dr = data.get("domain_rank")
    if da <= 0 and rd <= 0:
        return None
    return AuthorityMetrics(
        domain_authority=da,
        domain_rank=int(dr) if dr is not None else None,
        referring_domains=rd,
        backlinks_total=bl,
        source="semrush",
        confidence="measured",
    )


def _extract_backlinks(audit: dict) -> BacklinkProfile | None:
    """Extract backlink profile from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return None
    data = semrush.get("data", {})
    rd = int(data.get("referring_domains", 0))
    bl = int(data.get("backlinks_total", 0))
    if rd <= 0:
        return None

    # Extract top anchors with counts if available
    anchors: list[tuple[str, int]] = []
    for anchor in data.get("top_anchors", []):
        if isinstance(anchor, dict) and anchor.get("anchor"):
            anchors.append((anchor["anchor"], int(anchor.get("count", 0))))

    return BacklinkProfile(
        referring_domains=rd,
        total_backlinks=bl,
        top_anchors=tuple(anchors),
        source="semrush",
    )


def _extract_keywords(audit: dict) -> KeywordData | None:
    """Extract keyword landscape from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return None
    data = semrush.get("data", {})
    total = int(data.get("total_keywords", 0))
    your_count = int(data.get("organic_keywords", 0))
    if total <= 0 and your_count <= 0:
        return None
    gap = int(data.get("keyword_gap", 0))

    comp_kws = []
    for comp in data.get("organic_competitors", []):
        if isinstance(comp, dict) and comp.get("domain") and comp.get("common_keywords"):
            comp_kws.append((comp["domain"], int(comp["common_keywords"])))

    return KeywordData(
        total_market_keywords=total,
        your_ranking_keywords=your_count,
        competitor_keywords=tuple(comp_kws),
        gap_keywords=gap,
        source="semrush",
    )


def _extract_keyword_rankings(audit: dict) -> list[PerKeywordEntry]:
    """Extract per-keyword ranking data from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return []
    data = semrush.get("data", {})
    keywords = data.get("keywords", [])
    if not isinstance(keywords, list):
        return []

    entries = []
    for kw in keywords:
        if not isinstance(kw, dict) or not kw.get("keyword"):
            continue
        entries.append(PerKeywordEntry(
            keyword=kw["keyword"],
            position=_safe_int(kw.get("position")),
            search_volume=_safe_int(kw.get("search_volume")),
            cpc=_safe_float(kw.get("cpc")),
            url=kw.get("url"),
            traffic_percent=_safe_float(kw.get("traffic_percent")),
        ))
    return entries


def _extract_keyword_gap_detail(audit: dict) -> list[dict]:
    """Extract per-keyword gap data from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return []
    data = semrush.get("data", {})
    gap = data.get("keyword_gap")
    if isinstance(gap, list):
        return [g for g in gap if isinstance(g, dict)]
    return []


def _extract_traffic(audit: dict) -> TrafficEstimate | None:
    """Extract traffic estimates from SEMrush enrichment."""
    semrush = audit.get("semrush_enrichment")
    if not semrush or not isinstance(semrush, dict):
        return None
    data = semrush.get("data", {})
    monthly = int(data.get("organic_traffic", 0))
    kw_count = int(data.get("organic_keywords", 0))
    if monthly <= 0 and kw_count <= 0:
        return None
    return TrafficEstimate(
        monthly_organic=monthly,
        organic_keywords=kw_count,
        source="semrush",
    )


def _extract_pagespeed(audit: dict) -> PageSpeedSummary | None:
    """Extract PageSpeed summary from scrape_metadata."""
    meta = audit.get("scrape_metadata")
    if not meta or not isinstance(meta, dict):
        return None
    ps = meta.get("pagespeed_summary")
    if not ps or not isinstance(ps, dict):
        return None
    pages = int(ps.get("pages_measured", 0))
    if pages <= 0:
        return None

    worst = ps.get("worst_lcp", {})
    if not isinstance(worst, dict):
        worst = {}

    return PageSpeedSummary(
        pages_measured=pages,
        avg_performance_score=_safe_float(ps.get("avg_performance_score")),
        overall_rating=ps.get("overall_rating", ""),
        worst_lcp_ms=_safe_int(worst.get("lcp_ms")),
        worst_lcp_url=worst.get("url", ""),
    )


def _extract_competitor_pagespeed(audit: dict) -> list[CompetitorPageSpeedEntry]:
    """Extract competitor PageSpeed data from audit."""
    cp = audit.get("competitor_pagespeed")
    if not cp or not isinstance(cp, dict):
        return []
    entries = []
    for domain, data in cp.items():
        if not isinstance(data, dict):
            continue
        entries.append(CompetitorPageSpeedEntry(
            domain=domain,
            score=_safe_int(data.get("score")),
            lcp_ms=_safe_int(data.get("lcp_ms")),
            cls=_safe_float(data.get("cls")),
            fcp_ms=_safe_int(data.get("fcp_ms")),
            tbt_ms=_safe_int(data.get("tbt_ms")),
            ttfb_ms=_safe_int(data.get("ttfb_ms")),
            rating=data.get("rating", "unknown"),
        ))
    return entries


def _extract_serp_features(audit: dict) -> list[SerpFeatureEntry]:
    """Extract SERP feature data from Perplexity competitive_context."""
    cc = audit.get("competitive_context")
    if not cc or not isinstance(cc, dict):
        return []
    features = []
    for feat in cc.get("serp_features", []):
        if not isinstance(feat, dict):
            continue
        name = feat.get("feature", feat.get("name", ""))
        if not name:
            continue
        features.append(SerpFeatureEntry(
            feature=name,
            owner=feat.get("owner", feat.get("owned_by", "")),
            your_status=feat.get("your_status", feat.get("status", "Not present")),
        ))
    return features


def _extract_content_depth(audit: dict) -> list[ContentDepthEntry]:
    """Extract content depth comparisons from Perplexity benchmarks."""
    cc = audit.get("competitive_context")
    if not cc or not isinstance(cc, dict):
        return []
    entries = []
    for bench in cc.get("industry_benchmarks", []):
        if not isinstance(bench, dict):
            continue
        metric = bench.get("metric", "").lower()
        if "word" not in metric and "content" not in metric:
            continue
        value_str = bench.get("value", "")
        # Try to extract a number from the value
        wc = _parse_number(value_str)
        if wc <= 0:
            continue
        entries.append(ContentDepthEntry(
            competitor_domain="industry average",
            avg_word_count=wc,
            topic=bench.get("context", ""),
            source=bench.get("source", "perplexity"),
        ))
    return entries


def _extract_your_word_count(audit: dict) -> int:
    """Calculate average word count from page samples."""
    pages = []
    inputs = audit.get("inputs", {})
    if isinstance(inputs, dict):
        pages = inputs.get("page_samples", [])
    if not pages:
        return 0
    word_counts = []
    for p in pages:
        if isinstance(p, dict):
            wc = p.get("word_count", 0)
            if isinstance(wc, (int, float)) and wc > 0:
                word_counts.append(int(wc))
    return int(sum(word_counts) / len(word_counts)) if word_counts else 0


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _parse_number(s: str) -> int:
    """Extract the first integer from a string like '1200 words'."""
    import re
    match = re.search(r"(\d[\d,]*)", s)
    if match:
        return int(match.group(1).replace(",", ""))
    return 0


def _safe_int(val) -> int | None:
    """Convert to int or return None."""
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _safe_float(val) -> float | None:
    """Convert to float or return None."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
