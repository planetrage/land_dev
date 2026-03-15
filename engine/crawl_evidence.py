"""
crawl_evidence.py

Builds structured evidence tables from crawl page_samples for prompt injection.

This module exists because the prompts in seo_audit_worker, seo_primary_constraint_worker,
seo_executive_diagnosis_worker, and seo_decision_layer_worker currently receive
compressed summaries instead of raw crawl evidence.

The result: LLMs hallucinate issues (e.g., "slow load times" when avg is 316ms),
produce generic recommendations with [bracket placeholders], and cannot cite
specific URLs in their analysis.

USAGE:
    from engine.crawl_evidence import build_evidence_block

    evidence = build_evidence_block(config_or_audit)
    prompt = f"...\n{evidence}\n..."

Every prompt in the audit pipeline should include the output of build_evidence_block().
"""

from typing import Optional

from engine.evidence_sources import get_provenance_legend
from engine.workers.seo_evidence_scaler import (
    should_scale,
    build_scaled_evidence_table,
    build_scaled_statistics,
)


def build_evidence_table(page_samples: list) -> str:
    """
    Build a formatted evidence table from crawl page_samples.

    Args:
        page_samples: List of page sample dicts from crawl config.

    Returns:
        Formatted markdown table string with per-URL metrics.
    """
    if not page_samples:
        return "NO CRAWL DATA AVAILABLE \u2014 all analysis below is speculative.\n"

    # Detect if any page has CWV data
    has_cwv = any(p.get("core_web_vitals") for p in page_samples)

    if has_cwv:
        header = "URL                                          | Words | H1  | Meta | Schema | Status | Speed  | PSI"
        sep =    "---------------------------------------------|-------|-----|------|--------|--------|--------|----"
    else:
        header = "URL                                          | Words | H1  | Meta | Schema | Status | Speed"
        sep =    "---------------------------------------------|-------|-----|------|--------|--------|------"

    lines = [header, sep]

    for page in page_samples:
        url = page.get("url", "/unknown")
        # Truncate long URLs for table formatting
        url_display = url[:45].ljust(45)

        word_count = page.get("word_count", 0)
        has_h1 = "\u2713" if page.get("has_h1") else "\u2717"
        has_meta = "\u2713" if page.get("has_meta_description") else "\u2717"
        has_schema = "\u2713" if page.get("has_schema") else "\u2717"
        status = page.get("response_code", "?")
        speed_ms = page.get("response_time_ms", 0)

        row = f"{url_display}| {str(word_count).rjust(5)} | {has_h1}   | {has_meta}    | {has_schema}      | {str(status).rjust(6)} | {speed_ms}ms"

        if has_cwv:
            cwv = page.get("core_web_vitals", {})
            psi = cwv.get("performance_score_display")
            row += f" | {psi if psi is not None else '-':>3}"

        lines.append(row)

    return "\n".join(lines)


def build_summary_statistics(page_samples: list, crawl_metrics: dict = None) -> str:
    """
    Build summary statistics from crawl page_samples.

    Includes explicit URL lists for key signals so LLMs can copy
    directly instead of scanning the table (prevents hallucination).

    Args:
        page_samples: List of page sample dicts.
        crawl_metrics: Optional structural metrics from BFS crawl.

    Returns:
        Formatted summary statistics string.
    """
    if not page_samples:
        return "No crawl data \u2014 statistics unavailable.\n"

    total = len(page_samples)
    word_counts = [p.get("word_count", 0) for p in page_samples]
    avg_words = sum(word_counts) / total if total > 0 else 0

    thin_pages = [p for p in page_samples if p.get("word_count", 0) < 300]
    very_thin = [p for p in page_samples if p.get("word_count", 0) < 50]
    missing_h1 = [p for p in page_samples if not p.get("has_h1")]
    has_h1 = [p for p in page_samples if p.get("has_h1")]
    missing_meta = [p for p in page_samples if not p.get("has_meta_description")]
    has_meta = [p for p in page_samples if p.get("has_meta_description")]
    missing_schema = [p for p in page_samples if not p.get("has_schema")]
    errors = [p for p in page_samples if p.get("response_code", 200) >= 400]
    response_times = [p.get("response_time_ms", 0) for p in page_samples]
    avg_response = sum(response_times) / total if total > 0 else 0
    has_title = [p for p in page_samples if p.get("title")]

    lines = [
        f"Pages crawled: {total}",
        f"Average word count: {avg_words:.0f}",
        f"Pages with page titles: {len(has_title)}/{total} ({len(has_title)/total*100:.0f}%)",
        f"Pages with <300 words (thin): {len(thin_pages)}/{total} ({len(thin_pages)/total*100:.0f}%)",
        f"  NOTE: 300 words is the industry-standard minimum for indexable content",
        f"Pages with <50 words (stub): {len(very_thin)}/{total} ({len(very_thin)/total*100:.0f}%)",
        "",
        f"Pages missing H1: {len(missing_h1)}/{total} ({len(missing_h1)/total*100:.0f}%)",
        f"  MISSING H1: {', '.join(p.get('url', '?') for p in missing_h1) or 'none'}",
        f"  HAS H1: {', '.join(p.get('url', '?') for p in has_h1) or 'none'}",
        "",
        f"Pages missing meta description: {len(missing_meta)}/{total} ({len(missing_meta)/total*100:.0f}%)",
        f"  MISSING meta: {', '.join(p.get('url', '?') for p in missing_meta) or 'none'}",
        f"  HAS meta: {', '.join(p.get('url', '?') for p in has_meta) or 'none'}",
        "",
        f"Pages with schema markup: {total - len(missing_schema)}/{total} ({(total - len(missing_schema))/total*100:.0f}%)",
        f"HTTP errors (4xx/5xx): {len(errors)}/{total}",
        f"Average response time: {avg_response:.0f}ms",
    ]

    # Flag speed outliers explicitly
    slow_pages = [p for p in page_samples if p.get("response_time_ms", 0) > 1000]
    fast_pages = [p for p in page_samples if p.get("response_time_ms", 0) <= 1000]
    if slow_pages:
        lines.append("")
        lines.append(f"SPEED OUTLIERS (>1000ms): {len(slow_pages)}/{total} pages")
        for p in slow_pages:
            lines.append(f"  {p.get('url', '?')} \u2192 {p.get('response_time_ms', 0)}ms")
        if len(fast_pages) > 0:
            fast_avg = sum(p.get("response_time_ms", 0) for p in fast_pages) / len(fast_pages)
            lines.append(f"FAST PAGES (\u22641000ms): {len(fast_pages)}/{total} pages (avg {fast_avg:.0f}ms)")
        else:
            lines.append(f"FAST PAGES (\u22641000ms): 0/{total} pages")
    else:
        lines.append(f"All {total} pages load under 1000ms (no speed outliers)")

    # Flag specific problematic pages
    if errors:
        lines.append("")
        lines.append("ERROR PAGES:")
        for p in errors:
            lines.append(f"  {p.get('url', '?')} \u2192 HTTP {p.get('response_code', '?')}")

    if very_thin:
        lines.append("")
        lines.append("STUB PAGES (<50 words \u2014 likely incomplete or placeholder):")
        for p in very_thin:
            lines.append(f"  {p.get('url', '?')} \u2192 {p.get('word_count', 0)} words")

    # Core Web Vitals section (when PageSpeed data available)
    cwv_pages = [p for p in page_samples if p.get("core_web_vitals")]
    if cwv_pages:
        lines.append("")
        lines.append(f"CORE WEB VITALS (PageSpeed Insights, {len(cwv_pages)} page(s) measured, mobile):")
        perf_scores = [p["core_web_vitals"].get("performance_score_display") for p in cwv_pages
                       if p["core_web_vitals"].get("performance_score_display") is not None]
        lcp_vals = [p["core_web_vitals"].get("lcp_ms") for p in cwv_pages
                    if p["core_web_vitals"].get("lcp_ms") is not None]
        cls_vals = [p["core_web_vitals"].get("cls") for p in cwv_pages
                    if p["core_web_vitals"].get("cls") is not None]
        fcp_vals = [p["core_web_vitals"].get("fcp_ms") for p in cwv_pages
                    if p["core_web_vitals"].get("fcp_ms") is not None]
        tbt_vals = [p["core_web_vitals"].get("tbt_ms") for p in cwv_pages
                    if p["core_web_vitals"].get("tbt_ms") is not None]
        ttfb_vals = [p["core_web_vitals"].get("ttfb_ms") for p in cwv_pages
                     if p["core_web_vitals"].get("ttfb_ms") is not None]

        if perf_scores:
            avg_perf = sum(perf_scores) / len(perf_scores)
            lines.append(f"  Average Performance Score: {avg_perf:.0f}/100")
        if lcp_vals:
            avg_lcp = sum(lcp_vals) / len(lcp_vals)
            lcp_label = "GOOD" if avg_lcp <= 2500 else "NEEDS IMPROVEMENT" if avg_lcp <= 4000 else "POOR"
            lines.append(f"  Average LCP: {avg_lcp:.0f}ms ({lcp_label})")
        if cls_vals:
            avg_cls = sum(cls_vals) / len(cls_vals)
            cls_label = "GOOD" if avg_cls <= 0.1 else "NEEDS IMPROVEMENT" if avg_cls <= 0.25 else "POOR"
            lines.append(f"  Average CLS: {avg_cls:.3f} ({cls_label})")
        if fcp_vals:
            avg_fcp = sum(fcp_vals) / len(fcp_vals)
            fcp_label = "GOOD" if avg_fcp <= 1800 else "NEEDS IMPROVEMENT" if avg_fcp <= 3000 else "POOR"
            lines.append(f"  Average FCP: {avg_fcp:.0f}ms ({fcp_label})")
        if tbt_vals:
            avg_tbt = sum(tbt_vals) / len(tbt_vals)
            tbt_label = "GOOD" if avg_tbt <= 200 else "NEEDS IMPROVEMENT" if avg_tbt <= 600 else "POOR"
            lines.append(f"  Average TBT (FID proxy): {avg_tbt:.0f}ms ({tbt_label})")
        if ttfb_vals:
            avg_ttfb = sum(ttfb_vals) / len(ttfb_vals)
            ttfb_label = "GOOD" if avg_ttfb <= 800 else "NEEDS IMPROVEMENT" if avg_ttfb <= 1800 else "POOR"
            lines.append(f"  Average TTFB: {avg_ttfb:.0f}ms ({ttfb_label})")

        lines.append("  Per-page breakdown:")
        for p in cwv_pages:
            cwv = p["core_web_vitals"]
            psi = cwv.get("performance_score_display", "?")
            lcp = cwv.get("lcp_ms", "?")
            fcp = cwv.get("fcp_ms", "?")
            tbt = cwv.get("tbt_ms", "?")
            cls_v = cwv.get("cls")
            cls_str = f"{cls_v:.3f}" if cls_v is not None else "?"
            lines.append(
                f"    {p.get('url', '?')} -> PSI {psi}, LCP {lcp}ms, "
                f"FCP {fcp}ms, TBT {tbt}ms, CLS {cls_str}"
            )

        # Top recommendations across all measured pages
        all_recs = {}
        for p in cwv_pages:
            for rec in p["core_web_vitals"].get("recommendations", []):
                aid = rec.get("audit_id", "")
                if aid and aid not in all_recs:
                    all_recs[aid] = rec
        sorted_recs = sorted(all_recs.values(), key=lambda r: r.get("savings_ms", 0), reverse=True)
        if sorted_recs:
            lines.append("  Top opportunities:")
            for rec in sorted_recs[:3]:
                lines.append(f"    - {rec.get('title', rec.get('audit_id', '?'))} (est. {rec.get('savings_ms', 0)}ms savings)")

    lines.append("")
    lines.append("CONTENT BENCHMARKS (industry standard):")
    lines.append("  Minimum for indexable page: 300 words")
    lines.append("  Minimum for competitive ranking: 800-1500 words (varies by intent)")
    lines.append("  Legal/policy pages: 300-500 words minimum")
    lines.append("  NOTE: Do NOT conflate page titles with meta descriptions. Report them separately.")

    # Structural crawl metrics (when BFS data available)
    if crawl_metrics and isinstance(crawl_metrics, dict):
        lines.append("")
        lines.append("SITE STRUCTURE METRICS (from BFS crawl):")

        depth_dist = crawl_metrics.get("depth_distribution", {})
        if depth_dist:
            depth_str = ", ".join(
                f"depth {k}: {v}" for k, v in sorted(depth_dist.items())
            )
            lines.append(f"  Crawl depth distribution: {depth_str}")

        orphan_pages = crawl_metrics.get("orphan_pages", [])
        orphan_count = crawl_metrics.get("orphan_page_count", len(orphan_pages))
        if orphan_count > 0:
            orphan_list = ", ".join(orphan_pages[:10])
            if orphan_count > 10:
                orphan_list += f" (+{orphan_count - 10} more)"
            lines.append(f"  Orphan pages (no inbound links): {orphan_count} ({orphan_list})")
        else:
            lines.append("  Orphan pages (no inbound links): 0")

        avg_wc = crawl_metrics.get("avg_word_count", 0)
        lines.append(f"  Average word count (BFS sample): {avg_wc:.0f}")

        pct_thin = crawl_metrics.get("pct_thin_pages", 0)
        thin_label = "GOOD" if pct_thin < 20 else "CONCERN" if pct_thin < 50 else "POOR"
        lines.append(f"  Thin pages (<400 words): {pct_thin:.0f}% ({thin_label})")

        hp_conc = crawl_metrics.get("homepage_link_concentration", 0)
        lines.append(f"  Homepage link concentration: {hp_conc:.0f}%")
        if hp_conc > 50:
            lines.append("    WARNING: Over half of internal links point to homepage — poor link distribution")

    return "\n".join(lines)


def build_domain_context(page_samples: list, domain: str = "") -> str:
    """
    Infer domain/site context from crawl data.

    Instead of the LLM guessing what kind of site this is,
    extract it from page titles, meta descriptions, and H1s.

    Args:
        page_samples: List of page sample dicts.
        domain: Domain name.

    Returns:
        Domain context string for prompt injection.
    """
    if not page_samples:
        return f"Site type for {domain}: Unknown (no crawl data)\n"

    # Collect all text signals
    titles = [p.get("title", "") for p in page_samples if p.get("title")]
    h1s = [p.get("h1_text", "") for p in page_samples if p.get("h1_text")]
    metas = [p.get("meta_description", "") for p in page_samples if p.get("meta_description")]

    all_text = " ".join(titles + h1s + metas).lower()

    # Extract URL patterns
    urls = [p.get("url", "") for p in page_samples]
    url_patterns = []
    if any("/blog" in u for u in urls):
        url_patterns.append("blog section")
    if any("/reviews" in u for u in urls):
        url_patterns.append("review pages")
    if any("/states" in u for u in urls):
        url_patterns.append("state/location pages")
    if any("/tools" in u for u in urls):
        url_patterns.append("tool pages")

    lines = [
        f"SITE CONTEXT (inferred from crawl data for {domain}):",
        f"  Page titles sample: {'; '.join(titles[:5])}",
        f"  URL patterns: {', '.join(url_patterns) if url_patterns else 'flat structure'}",
    ]

    # Detect site type from content signals
    if any(kw in all_text for kw in ["casino", "slots", "rtp", "bonus", "payout", "igaming"]):
        lines.append("  Detected site type: iGaming / Casino affiliate")
    elif any(kw in all_text for kw in ["saas", "pricing", "api", "platform"]):
        lines.append("  Detected site type: SaaS / Technology")
    elif any(kw in all_text for kw in ["recipe", "cooking", "food"]):
        lines.append("  Detected site type: Food / Recipe")
    elif any(kw in all_text for kw in ["ecommerce", "shop", "cart", "product"]):
        lines.append("  Detected site type: E-commerce")
    else:
        lines.append("  Detected site type: Content / Informational")

    return "\n".join(lines)


def build_visibility_signals_block(source: dict) -> str:
    """Build a compact visibility signals block for LLM prompt injection.

    Reads local_trust, brand_serp, social_presence, nap_consistency,
    and conversion_readiness from the source dict (config or audit).

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    These signals provide context for constraint analysis only. They must NOT
    be used to generate execution tasks outside SEO scope (e.g., "manage social
    media", "respond to reviews", "set up Google My Business").

    Args:
        source: Config or audit dict with visibility signal keys.

    Returns:
        Formatted string ready for prompt injection, or empty string if no data.
    """
    lines = []

    # Signal 1: Google Business Profile
    local_trust = source.get("local_trust") or {}
    if local_trust:
        gbp = "Yes" if local_trust.get("gbp_detected") else "No"
        detail = f"detected={gbp}"
        rating = local_trust.get("rating")
        review_count = local_trust.get("review_count")
        if rating is not None:
            detail += f", rating={rating}"
        if review_count is not None:
            detail += f", reviews={review_count}"
        lines.append(f"  Google Business Profile: {detail}")

    # Signal 2: Brand SERP Ownership
    brand_serp = source.get("brand_serp") or {}
    if brand_serp:
        pos1 = "Yes" if brand_serp.get("owns_position_1") else "No"
        kp = "Yes" if brand_serp.get("knowledge_panel") else "No"
        social_in_serp = ", ".join(brand_serp.get("social_profiles_found", [])) or "none"
        dir_dom = "Yes" if brand_serp.get("directory_dominated") else "No"
        lines.append(
            f"  Brand SERP: owns_#1={pos1} | knowledge_panel={kp} "
            f"| social_in_serp={social_in_serp} | directory_dominated={dir_dom}"
        )

    # Signal 3: Social Presence
    social = source.get("social_presence") or {}
    if social:
        platforms = ", ".join(social.get("platforms_detected", [])) or "none"
        score = social.get("score", 0)
        lines.append(f"  Social presence: {platforms} (score={score}/100)")

    # Signal 4: NAP Consistency
    nap = source.get("nap_consistency") or {}
    if nap:
        phone = "consistent" if nap.get("phone_consistent") else (
            "found" if nap.get("phone_found") else "not_found"
        )
        addr = "consistent" if nap.get("address_consistent") else (
            "found" if nap.get("address_found") else "not_found"
        )
        score = nap.get("score", 0)
        lines.append(f"  NAP consistency: phone={phone} | address={addr} (score={score}/100)")

    # Signal 5: Conversion Readiness
    conv = source.get("conversion_readiness") or {}
    if conv:
        forms = conv.get("forms_detected", 0)
        phone_cta = "Yes" if conv.get("phone_clickable") else "No"
        booking = conv.get("booking_links", 0)
        contact = "Yes" if conv.get("contact_page") else "No"
        score = conv.get("score", 0)
        lines.append(
            f"  Conversion readiness: forms={forms} | clickable_phone={phone_cta} "
            f"| booking_links={booking} | contact_page={contact} (score={score}/100)"
        )

    if not lines:
        return ""

    result = [
        "DIGITAL VISIBILITY SIGNALS [CRAWL+SERP]:",
        "  (context for diagnosis only — do not generate social/review execution tasks)",
    ]
    result.extend(lines)
    result.append("")
    return "\n".join(result)


def build_evidence_block(
    source: dict,
    include_table: bool = True,
    include_stats: bool = True,
    include_context: bool = True,
    semrush_bundle: dict = None,
    serp_evidence: dict = None,
) -> str:
    """
    Build the complete evidence block for prompt injection.

    This is the main entry point. Pass either a crawl config dict
    or an audit dict (which contains page_samples in inputs).

    Args:
        source: Either a crawl config dict or audit dict.
        include_table: Include per-URL evidence table.
        include_stats: Include summary statistics.
        include_context: Include inferred domain context.

    Returns:
        Complete evidence block string ready for prompt injection.
    """
    # Extract page_samples from either config or audit format
    page_samples = None
    domain = source.get("domain", "unknown")

    # Try crawl config format
    observed = source.get("observed_inputs", {})
    if observed:
        page_samples = observed.get("page_samples", [])

    # Try audit format (normalized inputs)
    if not page_samples:
        inputs = source.get("inputs", {})
        page_samples = inputs.get("page_samples", [])

    if not page_samples:
        return "\u26a0 NO CRAWL EVIDENCE AVAILABLE \u2014 analysis is speculative.\n"

    # Crawl metadata — config format reads from observed_inputs
    crawl_source = observed.get("crawl_source", "unknown")
    has_ssl = observed.get("has_ssl", None)
    has_robots = observed.get("has_robots_txt", None)
    has_sitemap = observed.get("has_sitemap", None)
    mobile_friendly = observed.get("mobile_friendly", None)

    # Extract crawl_metrics from scrape_metadata or inputs
    scrape_meta = source.get("scrape_metadata", {})
    crawl_metrics = scrape_meta.get("crawl_metrics")
    if not crawl_metrics:
        inputs = source.get("inputs", {})
        crawl_metrics = inputs.get("crawl_metrics")

    # Fallback: audit format stores site signals in inputs.site_signals
    if not observed:
        _inputs = source.get("inputs", {})
        _site_sig = _inputs.get("site_signals", {})
        if crawl_source == "unknown":
            crawl_source = _inputs.get("crawl_source", "unknown")
        if has_ssl is None:
            has_ssl = _site_sig.get("has_ssl")
        if mobile_friendly is None:
            mobile_friendly = _site_sig.get("mobile_friendly")

    sections = []

    # Header
    sections.append("\u2550" * 51)
    sections.append(f"CRAWL EVIDENCE FOR {domain.upper()}")
    sections.append(f"Source: {crawl_source} | Pages: {len(page_samples)}")
    sections.append("\u2550" * 51)

    # Provenance legend
    sections.append(get_provenance_legend())

    # Scaling flag
    scaling = should_scale(len(page_samples))

    # Site-level signals
    site_signals = []
    if has_ssl is not None:
        site_signals.append(f"SSL: {'\u2713' if has_ssl else '\u2717'}")
    if has_robots is not None:
        site_signals.append(f"robots.txt: {'\u2713' if has_robots else '\u2717 MISSING'}")
    if has_sitemap is not None:
        site_signals.append(f"Sitemap: {'\u2713' if has_sitemap else '\u2717'}")
    if mobile_friendly is not None:
        mf_label = "\u2713 (mobile-friendly)" if mobile_friendly else "\u2717 (NOT mobile-friendly \u2014 this is a WEAKNESS, not a strength)"
        site_signals.append(f"Mobile-friendly: {mf_label}")
    if site_signals:
        sections.append("Site signals: " + " | ".join(site_signals))

    sections.append("")

    if include_context:
        sections.append(build_domain_context(page_samples, domain))
        sections.append("")

    # Business profile (present when full audit dict is passed)
    bp = source.get("business_profile") or {}
    if bp and isinstance(bp, dict) and bp.get("business_name"):
        sections.append("BUSINESS PROFILE [BUSINESS_PROFILE]:")
        sections.append(f"  Name: {bp.get('business_name', 'Unknown')}")
        sections.append(f"  Type: {bp.get('business_type', 'Unknown')}")
        if bp.get("summary"):
            sections.append(f"  Summary: {bp['summary']}")
        if bp.get("target_audience"):
            sections.append(f"  Target audience: {bp['target_audience']}")
        sections.append("")

    if include_table:
        if scaling:
            sections.append("PER-PAGE EVIDENCE (SCALED — showing top offenders per category):")
            sections.append(build_scaled_evidence_table(page_samples))
        else:
            sections.append("PER-PAGE EVIDENCE:")
            sections.append(build_evidence_table(page_samples))
        sections.append("")

    if include_stats:
        if scaling:
            sections.append("CRAWL STATISTICS (SCALED):")
            sections.append(build_scaled_statistics(page_samples))
        else:
            sections.append("CRAWL STATISTICS:")
            sections.append(build_summary_statistics(page_samples, crawl_metrics=crawl_metrics))
        sections.append("")

    # Category radar scores (present when full audit dict is passed)
    cs = source.get("category_scores") or {}
    if cs and isinstance(cs, dict) and cs.get("dimensions"):
        dims = cs["dimensions"]
        sections.append("CATEGORY RADAR SCORES [CATEGORY_SCORES]:")
        for dim, score in dims.items():
            label = "GOOD" if score >= 80 else "FAIR" if score >= 60 else "POOR"
            sections.append(f"  {dim.title()}: {score}/100 ({label})")
        detail = cs.get("detail", {})
        for dim, d in detail.items():
            basis = d.get("basis", [])
            if basis:
                sections.append(f"  {dim.title()} basis: {'; '.join(basis)}")
        sections.append("")

    # Competitor PageSpeed (present when full audit dict is passed)
    comp_psi = source.get("competitor_pagespeed") or {}
    if isinstance(comp_psi, dict):
        actual_comps = {k: v for k, v in comp_psi.items()
                        if isinstance(v, dict) and "score" in v}
        if actual_comps:
            sections.append("COMPETITOR PAGESPEED [COMPETITOR_PSI]:")
            for comp_domain, data in actual_comps.items():
                score = data.get("score", "?")
                lcp = data.get("lcp_ms", "?")
                tbt = data.get("tbt_ms", "?")
                fcp = data.get("fcp_ms", "?")
                rating = data.get("rating", "?")
                sections.append(
                    f"  {comp_domain}: PSI {score}/100 ({rating}) | "
                    f"LCP {lcp}ms | FCP {fcp}ms | TBT {tbt}ms"
                )
            sections.append("")

    # SEMrush enrichment (if available)
    if semrush_bundle and isinstance(semrush_bundle, dict):
        sections.append("=" * 60)
        sections.append("SEMRUSH ENRICHMENT DATA [SEMRUSH]")
        sections.append("=" * 60)

        overview = semrush_bundle.get("overview")
        if overview:
            sections.append(f"Organic Traffic Estimate: {overview.get('organic_traffic_estimate', 'N/A')} monthly visits [SEMRUSH]")
            sections.append(f"Organic Keywords: {overview.get('organic_keywords_count', 'N/A')} [SEMRUSH]")
            sections.append(f"Authority Score: {overview.get('authority_score', 'N/A')}/100 [SEMRUSH]")

        keywords = semrush_bundle.get("keywords")
        if keywords:
            sections.append("")
            sections.append(f"TOP KEYWORD RANKINGS ({len(keywords)} keywords) [SEMRUSH]:")
            for kw in keywords[:10]:
                sections.append(
                    f"  - \"{kw['keyword']}\" \u2192 position {kw['position']}, "
                    f"volume {kw['search_volume']}/mo, "
                    f"landing: {kw['url']}"
                )

        competitors = semrush_bundle.get("competitors")
        if competitors:
            sections.append("")
            sections.append(f"TOP COMPETITORS ({len(competitors)}) [SEMRUSH]:")
            for comp in competitors[:5]:
                sections.append(
                    f"  - {comp['domain']}: {comp['common_keywords']} common keywords, "
                    f"~{comp['organic_traffic']} organic traffic"
                )

        backlinks = semrush_bundle.get("backlinks")
        if backlinks:
            sections.append("")
            sections.append("BACKLINK PROFILE [SEMRUSH]:")
            sections.append(f"  Total backlinks: {backlinks.get('total_backlinks', 'N/A')}")
            sections.append(f"  Referring domains: {backlinks.get('referring_domains', 'N/A')}")
            sections.append(f"  Authority score: {backlinks.get('authority_score', 'N/A')}/100")

        sections.append("")

    # SERP enrichment (if available)
    # Try explicit param first, fall back to source dict
    serp = serp_evidence or source.get("serp_evidence")
    if serp and isinstance(serp, dict) and serp.get("queries"):
        sections.append("=" * 60)
        sections.append("SERP EVIDENCE (SearXNG) [SERP]")
        sections.append("=" * 60)

        queries = serp["queries"]

        site_idx = queries.get("site_index", {})
        if site_idx:
            idx_count = site_idx.get("result_count", 0)
            sections.append(f"Indexed pages estimate: ~{idx_count} [SERP]")

        branded = queries.get("branded", {})
        if branded:
            brand_present = branded.get("branded_presence", False)
            sections.append(f"Branded SERP presence: {'Yes' if brand_present else 'No'} [SERP]")

        competitive = queries.get("competitive", {})
        if competitive:
            comp_query = competitive.get("query", "")
            comp_list = competitive.get("competitors", [])
            sections.append(f"Competitive query: \"{comp_query}\" [SERP]")
            if comp_list:
                sections.append(f"SERP competitors ({len(comp_list)}) [SERP]:")
                for comp in comp_list:
                    if isinstance(comp, dict):
                        sections.append(f"  - {comp.get('domain', '?')}: {comp.get('title', '')}")
                    else:
                        sections.append(f"  - {comp}")

        reviews = queries.get("reviews", {})
        if reviews:
            rev_count = reviews.get("result_count", 0)
            sections.append(f"Review mentions: ~{rev_count} results [SERP]")

        serp_features = serp.get("serp_features")
        if serp_features and isinstance(serp_features, dict):
            feat_list = [k for k, v in serp_features.items() if v]
            if feat_list:
                sections.append(f"SERP features detected: {', '.join(feat_list)} [SERP]")

        sections.append("")

    # Digital Visibility Signals (Signals 1-5)
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    vis_block = build_visibility_signals_block(source)
    if vis_block:
        sections.append(vis_block)

    # Citation requirement
    sections.append("\u2550" * 51)
    sections.append("CITATION REQUIREMENT:")
    sections.append("Every claim in your analysis MUST reference specific URLs")
    sections.append("from the evidence table above. Do not make claims about")
    sections.append("pages not listed. Do not invent issues not observable in")
    sections.append("the data. If the data is insufficient to support a claim,")
    sections.append("say so explicitly rather than guessing.")
    sections.append("")
    sections.append("CRITICAL \u2014 DO NOT MISATTRIBUTE:")
    sections.append("When citing which pages are missing H1, meta, or schema,")
    sections.append("copy EXACTLY from the MISSING/HAS lists in CRAWL STATISTICS.")
    sections.append("Do NOT scan the table yourself \u2014 use the pre-computed lists.")
    sections.append("Page titles and meta descriptions are DIFFERENT signals \u2014 report them separately.")
    sections.append("\u2550" * 51)

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Convenience: health score from crawl data (deterministic, not LLM)
# ---------------------------------------------------------------------------

def calculate_health_score(page_samples: list, observed: dict = None) -> dict:
    """
    Calculate a deterministic health score from crawl evidence.

    This replaces the hardcoded 62 in _parse_analysis_response.
    Every point deduction is traceable to specific evidence.

    Args:
        page_samples: List of page sample dicts.
        observed: Site-level observed inputs dict.

    Returns:
        Dict with score, deductions list, and calculation basis.
    """
    if not page_samples:
        return {"score": 0, "basis": "no_data", "deductions": ["No crawl data available"]}

    observed = observed or {}
    score = 100
    deductions = []
    components = []
    total = len(page_samples)

    # Content depth (max -30 points)
    thin_pct = sum(1 for p in page_samples if p.get("word_count", 0) < 300) / total
    if thin_pct > 0.8:
        score -= 30
        deductions.append(f"-30: {thin_pct*100:.0f}% of pages are thin (<300 words)")
        components.append({"signal": "Content depth", "impact": -30})
    elif thin_pct > 0.5:
        score -= 20
        deductions.append(f"-20: {thin_pct*100:.0f}% of pages are thin (<300 words)")
        components.append({"signal": "Content depth", "impact": -20})
    elif thin_pct > 0.2:
        score -= 10
        deductions.append(f"-10: {thin_pct*100:.0f}% of pages are thin (<300 words)")
        components.append({"signal": "Content depth", "impact": -10})
    else:
        components.append({"signal": "Content depth", "impact": 0})

    # H1 coverage (max -15 points)
    missing_h1_pct = sum(1 for p in page_samples if not p.get("has_h1")) / total
    if missing_h1_pct > 0.5:
        score -= 15
        deductions.append(f"-15: {missing_h1_pct*100:.0f}% of pages missing H1")
        components.append({"signal": "H1 tags", "impact": -15})
    elif missing_h1_pct > 0.2:
        score -= 8
        deductions.append(f"-8: {missing_h1_pct*100:.0f}% of pages missing H1")
        components.append({"signal": "H1 tags", "impact": -8})
    else:
        components.append({"signal": "H1 tags", "impact": 0})

    # Meta descriptions (max -10 points)
    missing_meta_pct = sum(1 for p in page_samples if not p.get("has_meta_description")) / total
    if missing_meta_pct > 0.5:
        score -= 10
        deductions.append(f"-10: {missing_meta_pct*100:.0f}% of pages missing meta description")
        components.append({"signal": "Meta descriptions", "impact": -10})
    elif missing_meta_pct > 0.2:
        score -= 5
        deductions.append(f"-5: {missing_meta_pct*100:.0f}% of pages missing meta description")
        components.append({"signal": "Meta descriptions", "impact": -5})
    else:
        components.append({"signal": "Meta descriptions", "impact": 0})

    # Schema markup (max -10 points)
    missing_schema_pct = sum(1 for p in page_samples if not p.get("has_schema")) / total
    if missing_schema_pct > 0.8:
        score -= 10
        deductions.append(f"-10: {missing_schema_pct*100:.0f}% of pages have no schema markup")
        components.append({"signal": "Schema markup", "impact": -10})
    elif missing_schema_pct > 0.5:
        score -= 5
        deductions.append(f"-5: {missing_schema_pct*100:.0f}% of pages have no schema markup")
        components.append({"signal": "Schema markup", "impact": -5})
    else:
        components.append({"signal": "Schema markup", "impact": 0})

    # HTTP errors (max -15 points)
    error_count = sum(1 for p in page_samples if p.get("response_code", 200) >= 400)
    if error_count > 0:
        error_pct = error_count / total
        if error_pct > 0.1:
            score -= 15
            deductions.append(f"-15: {error_count} pages returning HTTP errors")
            components.append({"signal": "HTTP errors", "impact": -15})
        else:
            penalty = 5 * error_count
            score -= penalty
            deductions.append(f"-{penalty}: {error_count} page(s) returning HTTP errors")
            components.append({"signal": "HTTP errors", "impact": -penalty})
    else:
        components.append({"signal": "HTTP errors", "impact": 0})

    # robots.txt missing (max -5 points)
    if observed.get("has_robots_txt") is False:
        score -= 5
        deductions.append("-5: robots.txt missing")
        components.append({"signal": "robots.txt", "impact": -5})
    else:
        components.append({"signal": "robots.txt", "impact": 0})

    # SSL (max -10 points)
    if observed.get("has_ssl") is False:
        score -= 10
        deductions.append("-10: No SSL certificate")
        components.append({"signal": "SSL certificate", "impact": -10})
    else:
        components.append({"signal": "SSL certificate", "impact": 0})

    # Mobile-friendly (max -5 points)
    if observed.get("mobile_friendly") is False:
        score -= 5
        deductions.append("-5: Not mobile-friendly")
        components.append({"signal": "Mobile-friendly", "impact": -5})
    else:
        components.append({"signal": "Mobile-friendly", "impact": 0})

    # Core Web Vitals / PageSpeed (max -10 points)
    cwv_scores = [
        p["core_web_vitals"].get("performance_score")
        for p in page_samples
        if p.get("core_web_vitals") and p["core_web_vitals"].get("performance_score") is not None
    ]
    if cwv_scores:
        avg_perf = sum(cwv_scores) / len(cwv_scores)
        if avg_perf < 0.5:
            score -= 10
            deductions.append(f"-10: Poor PageSpeed performance (avg {avg_perf*100:.0f}/100)")
            components.append({"signal": "Core Web Vitals", "impact": -10})
        elif avg_perf < 0.9:
            score -= 5
            deductions.append(f"-5: PageSpeed needs improvement (avg {avg_perf*100:.0f}/100)")
            components.append({"signal": "Core Web Vitals", "impact": -5})
        else:
            components.append({"signal": "Core Web Vitals", "impact": 0})
    else:
        components.append({"signal": "Core Web Vitals", "impact": 0})

    score = max(0, score)

    return {
        "score": score,
        "basis": "crawl_evidence",
        "total_pages": total,
        "deductions": deductions,
        "health_score_components": components,
    }
