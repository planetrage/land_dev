"""
Evidence scaler for large sites.

Sites with >SCALING_THRESHOLD pages get compressed evidence:
- Aggregate statistics instead of per-page listings
- Top-N worst offenders for each signal category
- Full URL lists replaced with counts + examples

Sites below threshold: evidence passes through unchanged.
"""
import logging

logger = logging.getLogger(__name__)

SCALING_THRESHOLD = 60  # pages - above this, compress evidence
TOP_N_OFFENDERS = 5     # show worst N examples per category


def should_scale(page_count: int) -> bool:
    """Check if evidence should be scaled based on page count."""
    return page_count > SCALING_THRESHOLD


def scale_page_list(pages: list, label: str, top_n: int = TOP_N_OFFENDERS) -> list:
    """
    Compress a page list into aggregate stats + top offenders.

    Args:
        pages: List of page dicts or URL strings.
        label: Category label (e.g., "THIN PAGES", "MISSING H1").
        top_n: Number of worst offenders to show.

    Returns:
        List of evidence lines (compressed).
    """
    if not pages:
        return [f"{label}: 0 pages"]

    total = len(pages)
    lines = [f"{label}: {total} pages total"]

    shown = pages[:top_n]
    for item in shown:
        if isinstance(item, dict):
            url = item.get("url", item.get("path", "unknown"))
            word_count = item.get("word_count", "")
            extra = f" ({word_count} words)" if word_count else ""
            lines.append(f"  - {url}{extra}")
        elif isinstance(item, str):
            lines.append(f"  - {item}")

    remaining = total - len(shown)
    if remaining > 0:
        lines.append(f"  ... and {remaining} more")

    return lines


def scale_evidence_stats(crawl_stats: dict) -> list:
    """
    Produce aggregate statistics from crawl data.

    Args:
        crawl_stats: Dict with page-level statistics.

    Returns:
        List of aggregate evidence lines.
    """
    lines = []

    total = crawl_stats.get("total_pages", 0)
    lines.append(f"AGGREGATE STATISTICS ({total} pages crawled):")

    thin = crawl_stats.get("thin_pages", 0)
    medium = crawl_stats.get("medium_pages", 0)
    thick = crawl_stats.get("thick_pages", 0)
    if total > 0:
        lines.append(f"  Content depth: {thin} thin (<300w, {thin*100//total}%), "
                     f"{medium} medium (300-800w, {medium*100//total}%), "
                     f"{thick} substantial (800w+, {thick*100//total}%)")

    missing_h1 = crawl_stats.get("missing_h1", 0)
    has_h1 = crawl_stats.get("has_h1", 0)
    lines.append(f"  H1 tags: {has_h1} present, {missing_h1} missing ({missing_h1*100//max(total,1)}% missing)")

    missing_meta = crawl_stats.get("missing_meta", 0)
    has_meta = crawl_stats.get("has_meta", 0)
    lines.append(f"  Meta descriptions: {has_meta} present, {missing_meta} missing ({missing_meta*100//max(total,1)}% missing)")

    has_schema = crawl_stats.get("has_schema", 0)
    lines.append(f"  Schema markup: {has_schema}/{total} pages ({has_schema*100//max(total,1)}%)")

    mobile_friendly = crawl_stats.get("mobile_friendly", None)
    if mobile_friendly is not None:
        lines.append(f"  Mobile-friendly: {'Yes' if mobile_friendly else 'No'}")

    avg_speed = crawl_stats.get("avg_response_time_ms", None)
    slow_pages = crawl_stats.get("slow_pages", 0)
    if avg_speed is not None:
        lines.append(f"  Avg response time: {avg_speed:.0f}ms ({slow_pages} pages >1000ms)")

    return lines


def build_scaled_evidence_table(page_samples: list) -> str:
    """
    Build a compressed evidence table for large sites.

    Shows top offenders per category instead of all pages.
    """
    total = len(page_samples)
    lines = []
    lines.append(f"SCALED EVIDENCE ({total} pages — showing top {TOP_N_OFFENDERS} offenders per category)")
    lines.append("")

    # Thinnest content
    sorted_by_words = sorted(page_samples, key=lambda p: p.get("word_count", 0))
    thin = [p for p in sorted_by_words if p.get("word_count", 0) < 300]
    lines.extend(scale_page_list(thin, f"THIN PAGES (<300 words, {len(thin)}/{total})"))
    lines.append("")

    # Missing H1
    missing_h1 = [p for p in page_samples if not p.get("has_h1")]
    lines.extend(scale_page_list(
        [{"url": p.get("url", "?"), "word_count": p.get("word_count", 0)} for p in missing_h1],
        f"MISSING H1 ({len(missing_h1)}/{total})",
    ))
    lines.append("")

    # Missing meta
    missing_meta = [p for p in page_samples if not p.get("has_meta_description")]
    lines.extend(scale_page_list(
        [p.get("url", "?") for p in missing_meta],
        f"MISSING META DESCRIPTION ({len(missing_meta)}/{total})",
    ))
    lines.append("")

    # Speed outliers
    slow = sorted(
        [p for p in page_samples if p.get("response_time_ms", 0) > 1000],
        key=lambda p: p.get("response_time_ms", 0),
        reverse=True,
    )
    if slow:
        lines.append(f"SPEED OUTLIERS (>1000ms): {len(slow)} pages")
        for p in slow[:TOP_N_OFFENDERS]:
            lines.append(f"  - {p.get('url', '?')} \u2192 {p.get('response_time_ms', 0)}ms")
        remaining = len(slow) - TOP_N_OFFENDERS
        if remaining > 0:
            lines.append(f"  ... and {remaining} more")
    else:
        lines.append(f"All {total} pages load under 1000ms (no speed outliers)")

    return "\n".join(lines)


def build_scaled_statistics(page_samples: list) -> str:
    """
    Build compressed summary statistics for large sites.

    Replaces full URL listings with counts + top-N examples.
    """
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
    has_title = [p for p in page_samples if p.get("title")]
    errors = [p for p in page_samples if p.get("response_code", 200) >= 400]
    response_times = [p.get("response_time_ms", 0) for p in page_samples]
    avg_response = sum(response_times) / total if total > 0 else 0

    lines = [
        f"Pages crawled: {total}",
        f"Average word count: {avg_words:.0f}",
        f"Pages with page titles: {len(has_title)}/{total} ({len(has_title)*100//total}%)",
        f"Pages with <300 words (thin): {len(thin_pages)}/{total} ({len(thin_pages)*100//total}%)",
        f"Pages with <50 words (stub): {len(very_thin)}/{total} ({len(very_thin)*100//total}%)",
        "",
        f"Pages missing H1: {len(missing_h1)}/{total} ({len(missing_h1)*100//total}%)",
    ]

    # Top-N missing H1 (not full list)
    if missing_h1:
        top_missing = missing_h1[:TOP_N_OFFENDERS]
        lines.append(f"  MISSING H1 (top {min(TOP_N_OFFENDERS, len(missing_h1))} of {len(missing_h1)}): "
                     + ", ".join(p.get("url", "?") for p in top_missing))
        if len(missing_h1) > TOP_N_OFFENDERS:
            lines.append(f"  ... and {len(missing_h1) - TOP_N_OFFENDERS} more")
    lines.append(f"  HAS H1: {len(has_h1)}/{total} pages")

    lines.append("")
    lines.append(f"Pages missing meta description: {len(missing_meta)}/{total} ({len(missing_meta)*100//total}%)")

    if missing_meta:
        top_missing = missing_meta[:TOP_N_OFFENDERS]
        lines.append(f"  MISSING meta (top {min(TOP_N_OFFENDERS, len(missing_meta))} of {len(missing_meta)}): "
                     + ", ".join(p.get("url", "?") for p in top_missing))
        if len(missing_meta) > TOP_N_OFFENDERS:
            lines.append(f"  ... and {len(missing_meta) - TOP_N_OFFENDERS} more")
    lines.append(f"  HAS meta: {len(has_meta)}/{total} pages")

    lines.append("")
    lines.append(f"Pages with schema markup: {total - len(missing_schema)}/{total} ({(total - len(missing_schema))*100//total}%)")
    lines.append(f"HTTP errors (4xx/5xx): {len(errors)}/{total}")
    lines.append(f"Average response time: {avg_response:.0f}ms")

    # Speed outliers (top-N only)
    slow_pages = sorted(
        [p for p in page_samples if p.get("response_time_ms", 0) > 1000],
        key=lambda p: p.get("response_time_ms", 0),
        reverse=True,
    )
    if slow_pages:
        lines.append("")
        lines.append(f"SPEED OUTLIERS (>1000ms): {len(slow_pages)}/{total} pages")
        for p in slow_pages[:TOP_N_OFFENDERS]:
            lines.append(f"  {p.get('url', '?')} \u2192 {p.get('response_time_ms', 0)}ms")
        if len(slow_pages) > TOP_N_OFFENDERS:
            lines.append(f"  ... and {len(slow_pages) - TOP_N_OFFENDERS} more")
    else:
        lines.append(f"All {total} pages load under 1000ms (no speed outliers)")

    # Error pages (top-N)
    if errors:
        lines.append("")
        lines.append(f"ERROR PAGES: {len(errors)} total")
        for p in errors[:TOP_N_OFFENDERS]:
            lines.append(f"  {p.get('url', '?')} \u2192 HTTP {p.get('response_code', '?')}")

    # Stub pages (top-N)
    if very_thin:
        lines.append("")
        lines.append(f"STUB PAGES (<50 words): {len(very_thin)} total")
        for p in very_thin[:TOP_N_OFFENDERS]:
            lines.append(f"  {p.get('url', '?')} \u2192 {p.get('word_count', 0)} words")
        if len(very_thin) > TOP_N_OFFENDERS:
            lines.append(f"  ... and {len(very_thin) - TOP_N_OFFENDERS} more")

    lines.append("")
    lines.append("CONTENT DEPTH NOTE:")
    lines.append("  Whether content depth is sufficient depends on the competitive landscape for target queries.")
    lines.append("  Do not cite generic word-count ranges as universal rules.")

    return "\n".join(lines)
