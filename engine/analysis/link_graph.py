"""Internal link graph analysis — depth, orphans, PageRank-lite, link recs.

Pure deterministic analysis on crawl data.  No LLM, no external APIs.
Consumes ``page_samples`` from the scraper and produces ``LinkGraphMetrics``
and actionable internal linking recommendations.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List
from urllib.parse import urlparse, urljoin

from engine.truncator import smart_truncate


@dataclass
class LinkGraphMetrics:
    """Internal link graph analysis results."""

    total_pages: int = 0
    total_internal_links: int = 0

    # Depth distribution
    depth_distribution: Dict[int, int] = field(default_factory=dict)
    mean_depth: float = 0.0
    max_depth: int = 0

    # Homepage concentration
    homepage_outgoing_links: int = 0
    homepage_link_concentration: float = 0.0  # 0.0-1.0

    # Orphan pages
    orphan_pages: List[str] = field(default_factory=list)
    orphan_count: int = 0

    # PageRank-lite
    page_authority: Dict[str, float] = field(default_factory=dict)
    top_pages: List[tuple] = field(default_factory=list)
    bottom_pages: List[tuple] = field(default_factory=list)

    # Distribution stats
    avg_outgoing_links: float = 0.0
    avg_incoming_links: float = 0.0
    dead_end_pages: List[str] = field(default_factory=list)
    over_linked_pages: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-safe)."""
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# URL normalization
# ---------------------------------------------------------------------------

def _normalize_url(url: str, base_url: str = "") -> str:
    """Normalize URL for graph matching: lowercase, strip trailing slash.

    Handles relative paths (e.g. ``/about``) by resolving them against
    *base_url* first so they become proper absolute URLs.
    """
    url = url.strip().lower()
    parsed = urlparse(url)

    # Relative path — resolve against base_url
    if not parsed.scheme and not parsed.netloc and base_url:
        url = urljoin(base_url, url)
        parsed = urlparse(url)

    # Strip www. for consistent matching (www.example.com == example.com)
    netloc = parsed.netloc
    if netloc.startswith("www."):
        netloc = netloc[4:]

    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme}://{netloc}{path}"


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyze_link_graph(
    pages: list[dict],
    homepage_url: str,
) -> LinkGraphMetrics:
    """Analyze internal link structure from crawled page data.

    Args:
        pages: List of page dicts from the scraper, each containing
               ``url`` and optionally ``internal_links`` (list of URLs).
        homepage_url: The canonical homepage URL.

    Returns:
        LinkGraphMetrics with all computed metrics.
    """
    if not pages:
        return LinkGraphMetrics()

    # Derive base origin from homepage for resolving relative paths
    _hp_parsed = urlparse(homepage_url)
    base_origin = f"{_hp_parsed.scheme}://{_hp_parsed.netloc}"

    homepage_norm = _normalize_url(homepage_url, base_origin)

    # Build the set of known (crawled) page URLs
    page_urls: list[str] = []
    url_set: set[str] = set()
    for p in pages:
        raw_url = p.get("url", "")
        if not raw_url:
            continue
        norm = _normalize_url(raw_url, base_origin)
        if norm not in url_set:
            url_set.add(norm)
            page_urls.append(norm)

    total_pages = len(page_urls)
    if total_pages == 0:
        return LinkGraphMetrics()

    # Build adjacency: {source_url: [target_urls]} (only targets in crawled set)
    adjacency: dict[str, list[str]] = {u: [] for u in page_urls}
    outgoing_counts: dict[str, int] = {u: 0 for u in page_urls}
    inbound_counts: dict[str, int] = {u: 0 for u in page_urls}
    total_edges = 0

    for p in pages:
        raw_url = p.get("url", "")
        if not raw_url:
            continue
        src = _normalize_url(raw_url, base_origin)
        if src not in url_set:
            continue

        links = p.get("internal_links", [])
        if not isinstance(links, list):
            continue

        seen_targets: set[str] = set()
        for link in links:
            if not isinstance(link, str):
                continue
            target = _normalize_url(link, base_origin)
            if target == src:
                continue  # skip self-links
            if target not in url_set:
                continue  # skip links to uncrawled pages
            if target in seen_targets:
                continue  # deduplicate
            seen_targets.add(target)
            adjacency[src].append(target)
            inbound_counts[target] += 1
            total_edges += 1

        outgoing_counts[src] = len(seen_targets)

    # -- Depth distribution via BFS from homepage --
    depth_map: dict[str, int] = {}
    if homepage_norm in url_set:
        queue: deque[tuple[str, int]] = deque([(homepage_norm, 0)])
        depth_map[homepage_norm] = 0
        while queue:
            current, depth = queue.popleft()
            for neighbor in adjacency.get(current, []):
                if neighbor not in depth_map:
                    depth_map[neighbor] = depth + 1
                    queue.append((neighbor, depth + 1))

    depth_distribution: dict[int, int] = {}
    for d in depth_map.values():
        depth_distribution[d] = depth_distribution.get(d, 0) + 1

    depths = list(depth_map.values())
    mean_depth = sum(depths) / len(depths) if depths else 0.0
    max_depth = max(depths) if depths else 0

    # -- Homepage concentration --
    hp_outgoing = outgoing_counts.get(homepage_norm, 0)
    hp_concentration = hp_outgoing / total_edges if total_edges > 0 else 0.0

    # -- Orphan pages (zero inbound, excluding homepage) --
    orphans = [
        u for u in page_urls
        if inbound_counts[u] == 0 and u != homepage_norm
    ]

    # -- Dead end pages (zero outgoing) --
    dead_ends = [u for u in page_urls if outgoing_counts[u] == 0]

    # -- Over-linked pages (>50 outgoing) --
    over_linked = [u for u in page_urls if outgoing_counts[u] > 50]

    # -- Average links --
    avg_outgoing = sum(outgoing_counts.values()) / total_pages if total_pages > 0 else 0.0
    avg_incoming = sum(inbound_counts.values()) / total_pages if total_pages > 0 else 0.0

    # -- PageRank-lite --
    authority = _compute_pagerank_lite(adjacency)

    sorted_authority = sorted(authority.items(), key=lambda x: x[1], reverse=True)
    top_5 = sorted_authority[:5]
    bottom_5 = sorted_authority[-5:] if len(sorted_authority) > 5 else sorted_authority[:]

    return LinkGraphMetrics(
        total_pages=total_pages,
        total_internal_links=total_edges,
        depth_distribution=depth_distribution,
        mean_depth=round(mean_depth, 2),
        max_depth=max_depth,
        homepage_outgoing_links=hp_outgoing,
        homepage_link_concentration=round(hp_concentration, 4),
        orphan_pages=sorted(orphans),
        orphan_count=len(orphans),
        page_authority=authority,
        top_pages=[(url, round(score, 4)) for url, score in top_5],
        bottom_pages=[(url, round(score, 4)) for url, score in bottom_5],
        avg_outgoing_links=round(avg_outgoing, 2),
        avg_incoming_links=round(avg_incoming, 2),
        dead_end_pages=sorted(dead_ends),
        over_linked_pages=sorted(over_linked),
    )


# ---------------------------------------------------------------------------
# PageRank-lite
# ---------------------------------------------------------------------------

def _compute_pagerank_lite(
    adjacency: dict[str, list[str]],
    iterations: int = 20,
    damping: float = 0.85,
) -> dict[str, float]:
    """Simplified PageRank using iterative power method.

    Each page starts with score 1/N.  Each iteration distributes
    score along outgoing links with damping factor.

    Args:
        adjacency: {source_url: [target_urls]}
        iterations: Number of iterations (20 is sufficient for small graphs).
        damping: Damping factor (standard 0.85).

    Returns:
        {url: normalized_score} where scores sum to ~1.0.
    """
    pages = list(adjacency.keys())
    n = len(pages)
    if n == 0:
        return {}

    scores: dict[str, float] = {p: 1.0 / n for p in pages}
    base = (1.0 - damping) / n

    # Build reverse adjacency for efficient inbound lookup
    inbound: dict[str, list[str]] = {p: [] for p in pages}
    for src, targets in adjacency.items():
        for t in targets:
            if t in inbound:
                inbound[t].append(src)

    # Cache outgoing counts
    out_count: dict[str, int] = {p: len(adjacency[p]) for p in pages}

    for _ in range(iterations):
        new_scores: dict[str, float] = {}
        # Collect dangling node score (pages with no outgoing links)
        dangling_sum = sum(scores[p] for p in pages if out_count[p] == 0)
        dangling_contrib = damping * dangling_sum / n

        for page in pages:
            incoming_score = sum(
                scores[src] / out_count[src]
                for src in inbound[page]
                if out_count[src] > 0
            )
            new_scores[page] = base + damping * incoming_score + dangling_contrib

        scores = new_scores

    # Normalize to sum to 1.0
    total = sum(scores.values())
    if total > 0:
        scores = {p: s / total for p, s in scores.items()}

    return scores


# ---------------------------------------------------------------------------
# Link recommendations
# ---------------------------------------------------------------------------

@dataclass
class LinkRecommendation:
    """A single internal link recommendation."""

    from_url: str
    to_url: str
    anchor_text: str
    reason: str
    priority: int = 0  # lower = higher priority

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _url_path(url: str) -> str:
    """Extract the path from a URL for display."""
    try:
        return urlparse(url).path or "/"
    except Exception:
        return url  # Defensive fallback — display-only, not critical


def _derive_anchor_text(page: dict) -> str:
    """Derive suggested anchor text from a page's H1 or title.

    Falls back to a cleaned-up version of the URL path.
    """
    h1 = page.get("h1_text", "").strip()
    if h1:
        # Truncate to reasonable anchor text length
        if len(h1) > 60:
            h1 = smart_truncate(h1, 60, strategy="word")
        return h1

    title = page.get("title", "").strip()
    if title:
        # Remove domain suffix from title (common pattern: "Page | Domain")
        for sep in (" | ", " - ", " — ", " – "):
            if sep in title:
                title = title.split(sep)[0].strip()
        if len(title) > 60:
            title = smart_truncate(title, 60, strategy="word")
        return title

    # Fall back to path-based anchor
    path = _url_path(page.get("url", "/"))
    slug = path.rstrip("/").split("/")[-1] if path != "/" else "home"
    return slug.replace("-", " ").replace("_", " ").title()


def _classify_page_intent(page: dict) -> str:
    """Rough intent classification from URL path patterns."""
    url = page.get("url", "").lower()
    path = _url_path(url).lower()

    commercial_signals = (
        "/product", "/shop", "/store", "/pricing",
        "/service", "/buy", "/order", "/quote",
    )
    for signal in commercial_signals:
        if signal in path:
            return "commercial"

    info_signals = ("/blog", "/article", "/guide", "/how-to", "/faq", "/about")
    for signal in info_signals:
        if signal in path:
            return "informational"

    return "general"


def generate_link_recommendations(
    pages: list[dict],
    metrics: LinkGraphMetrics,
    homepage_url: str,
    max_recommendations: int = 15,
) -> list[LinkRecommendation]:
    """Generate specific internal link recommendations.

    Uses PageRank scores, orphan detection, and link structure to produce
    actionable "from → to" recommendations with suggested anchor text.

    Priority order:
    1. Orphan pages — link from the most relevant hub page
    2. High-authority pages with few outgoing → link to low-authority pages
    3. Homepage → add links to important unlisted pages

    Args:
        pages: List of page dicts from the scraper.
        metrics: Pre-computed LinkGraphMetrics from ``analyze_link_graph``.
        homepage_url: The canonical homepage URL.
        max_recommendations: Maximum recommendations to return (default 15).

    Returns:
        List of LinkRecommendation sorted by priority (most impactful first).
    """
    if not pages or metrics.total_pages < 2:
        return []

    _hp_parsed = urlparse(homepage_url)
    base_origin = f"{_hp_parsed.scheme}://{_hp_parsed.netloc}"

    # Build page lookup by normalized URL
    page_by_url: dict[str, dict] = {}
    for p in pages:
        url = p.get("url", "")
        if not url:
            continue
        norm = _normalize_url(url, base_origin)
        page_by_url[norm] = p

    homepage_norm = _normalize_url(homepage_url, base_origin)
    authority = metrics.page_authority

    # Build outgoing link sets per page
    outgoing_sets: dict[str, set[str]] = {}
    for p in pages:
        url = p.get("url", "")
        if not url:
            continue
        src = _normalize_url(url, base_origin)
        links = p.get("internal_links", [])
        targets = set()
        for link in links:
            if isinstance(link, str):
                targets.add(_normalize_url(link, base_origin))
        outgoing_sets[src] = targets

    recommendations: list[LinkRecommendation] = []

    # --- Strategy 1: Link orphan pages from hub pages ---
    # Sort hub candidates by authority (highest first)
    hub_candidates = sorted(
        authority.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    for orphan_url in metrics.orphan_pages:
        orphan_page = page_by_url.get(orphan_url)
        if not orphan_page:
            continue

        anchor = _derive_anchor_text(orphan_page)
        intent = _classify_page_intent(orphan_page)

        # Find best hub: highest authority page that doesn't already link here
        for hub_url, _score in hub_candidates:
            if hub_url == orphan_url:
                continue
            existing_links = outgoing_sets.get(hub_url, set())
            if orphan_url in existing_links:
                continue

            reason = "Orphan page"
            if intent == "commercial":
                reason += " with commercial intent"
            elif intent == "informational":
                reason += " with informational value"

            recommendations.append(LinkRecommendation(
                from_url=_url_path(hub_url),
                to_url=_url_path(orphan_url),
                anchor_text=anchor,
                reason=reason,
                priority=0,
            ))
            break

    # --- Strategy 2: High-authority pages with few outgoing links ---
    # These pages hoard authority that could be distributed
    median_outgoing = sorted(
        len(outgoing_sets.get(u, set())) for u in authority
    )
    median_val = median_outgoing[len(median_outgoing) // 2] if median_outgoing else 0

    # Low-authority pages that could benefit from a link
    low_authority = sorted(
        ((u, s) for u, s in authority.items()
         if u != homepage_norm and u not in metrics.orphan_pages),
        key=lambda x: x[1],
    )

    high_auth_pages = [
        (u, s) for u, s in authority.items()
        if s > 1.0 / max(metrics.total_pages, 1) * 1.5  # above-average authority
        and len(outgoing_sets.get(u, set())) <= max(median_val, 2)
        and u != homepage_norm
    ]
    high_auth_pages.sort(key=lambda x: x[1], reverse=True)

    for hub_url, _hub_score in high_auth_pages:
        existing = outgoing_sets.get(hub_url, set())
        for target_url, _target_score in low_authority:
            if target_url == hub_url or target_url in existing:
                continue
            target_page = page_by_url.get(target_url)
            if not target_page:
                continue
            anchor = _derive_anchor_text(target_page)
            recommendations.append(LinkRecommendation(
                from_url=_url_path(hub_url),
                to_url=_url_path(target_url),
                anchor_text=anchor,
                reason="Distribute authority from high-authority page",
                priority=1,
            ))
            break  # one recommendation per hub page

    # --- Strategy 3: Homepage linking gaps ---
    hp_links = outgoing_sets.get(homepage_norm, set())

    # Important pages not linked from homepage: high authority or commercial intent
    important_unlinked = []
    for url, page in page_by_url.items():
        if url == homepage_norm:
            continue
        if url in hp_links:
            continue
        score = authority.get(url, 0)
        intent = _classify_page_intent(page)
        # Prioritize commercial pages and high-authority pages
        importance = score * 2 if intent == "commercial" else score
        important_unlinked.append((url, page, importance))

    important_unlinked.sort(key=lambda x: x[2], reverse=True)

    for url, page, _importance in important_unlinked[:5]:
        anchor = _derive_anchor_text(page)
        intent = _classify_page_intent(page)
        reason = "High-priority page not linked from homepage"
        if intent == "commercial":
            reason = "Commercial page not linked from homepage"
        recommendations.append(LinkRecommendation(
            from_url="/",
            to_url=_url_path(url),
            anchor_text=anchor,
            reason=reason,
            priority=2,
        ))

    # Sort by priority, then deduplicate (same from→to pair)
    recommendations.sort(key=lambda r: r.priority)
    seen: set[tuple[str, str]] = set()
    deduped: list[LinkRecommendation] = []
    for rec in recommendations:
        key = (rec.from_url, rec.to_url)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(rec)

    return deduped[:max_recommendations]
