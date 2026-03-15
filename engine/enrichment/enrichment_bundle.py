"""EnrichmentBundle — canonical container for competitive intelligence data.

Frozen dataclasses that aggregate competitor, authority, backlink, keyword,
SERP feature, traffic, PageSpeed, and per-keyword ranking data from multiple
sources (Perplexity, SEMrush, PageSpeed Insights, etc.) into a single object
the narrative templates can consume.

All fields optional — templates degrade gracefully when data is absent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class CompetitorProfile:
    """A single competitor with available metrics."""

    domain: str
    advantage: str = ""
    source: str = ""
    domain_authority: float = 0.0
    referring_domains: int = 0
    organic_traffic: int = 0
    common_keywords: int = 0
    top_keywords: Tuple[str, ...] = ()
    content_word_count_avg: int = 0


@dataclass(frozen=True)
class AuthorityMetrics:
    """Domain authority and trust signals for the audited domain."""

    domain_authority: float = 0.0
    domain_rank: Optional[int] = None
    referring_domains: int = 0
    backlinks_total: int = 0
    source: str = ""
    confidence: str = "estimated"


@dataclass(frozen=True)
class BacklinkProfile:
    """Backlink profile summary."""

    referring_domains: int = 0
    total_backlinks: int = 0
    dofollow_ratio: float = 0.0
    top_anchors: Tuple[Tuple[str, int], ...] = ()
    source: str = ""


@dataclass(frozen=True)
class KeywordData:
    """Keyword landscape metrics."""

    total_market_keywords: int = 0
    your_ranking_keywords: int = 0
    competitor_keywords: Tuple[Tuple[str, int], ...] = ()  # (domain, count)
    gap_keywords: int = 0
    source: str = ""


@dataclass(frozen=True)
class PerKeywordEntry:
    """A single keyword with ranking and traffic data."""

    keyword: str
    position: Optional[int] = None
    search_volume: Optional[int] = None
    cpc: Optional[float] = None
    url: Optional[str] = None
    traffic_percent: Optional[float] = None


@dataclass(frozen=True)
class TrafficEstimate:
    """Organic traffic estimates for the audited domain."""

    monthly_organic: int = 0
    organic_keywords: int = 0
    source: str = ""


@dataclass(frozen=True)
class PageSpeedSummary:
    """Aggregated PageSpeed Insights metrics."""

    pages_measured: int = 0
    avg_performance_score: Optional[float] = None
    overall_rating: str = ""
    worst_lcp_ms: Optional[int] = None
    worst_lcp_url: str = ""
    source: str = "pagespeed_insights"


@dataclass(frozen=True)
class ContentDepthEntry:
    """Content depth comparison for a specific competitor."""

    competitor_domain: str
    avg_word_count: int = 0
    topic: str = ""
    source: str = ""


@dataclass(frozen=True)
class SerpFeatureEntry:
    """A single SERP feature and its ownership."""

    feature: str
    owner: str = ""
    your_status: str = "Not present"


@dataclass(frozen=True)
class CompetitorPageSpeedEntry:
    """Measured PageSpeed score for a single competitor homepage."""

    domain: str
    score: Optional[int] = None
    lcp_ms: Optional[int] = None
    cls: Optional[float] = None
    fcp_ms: Optional[int] = None
    tbt_ms: Optional[int] = None
    ttfb_ms: Optional[int] = None
    rating: str = "unknown"


@dataclass(frozen=True)
class EnrichmentBundle:
    """Aggregated competitive intelligence for prompt injection.

    Constructed by the bundle assembler from Perplexity, SEMrush, SERP
    evidence, PageSpeed Insights, or any future data source.  Templates
    read this; they never read raw audit dicts directly.
    """

    domain: str
    competitors: Tuple[CompetitorProfile, ...] = ()
    authority: AuthorityMetrics | None = None
    backlinks: BacklinkProfile | None = None
    keywords: KeywordData | None = None
    keyword_rankings: Tuple[PerKeywordEntry, ...] = ()
    keyword_gap_detail: Tuple[dict, ...] = ()
    traffic: TrafficEstimate | None = None
    pagespeed: PageSpeedSummary | None = None
    competitor_pagespeed: Tuple[CompetitorPageSpeedEntry, ...] = ()
    serp_features: Tuple[SerpFeatureEntry, ...] = ()
    content_depth: Tuple[ContentDepthEntry, ...] = ()
    your_avg_word_count: int = 0
    source: str = ""
    sources: Tuple[str, ...] = ()
    confidence: str = "estimated"
    assembled_at: str = ""

    # -- convenience predicates ------------------------------------------

    @property
    def has_competitor_data(self) -> bool:
        return len(self.competitors) > 0

    @property
    def has_authority_data(self) -> bool:
        return self.authority is not None and self.authority.domain_authority > 0

    @property
    def has_backlink_data(self) -> bool:
        return self.backlinks is not None and self.backlinks.referring_domains > 0

    @property
    def has_keyword_data(self) -> bool:
        return self.keywords is not None and self.keywords.total_market_keywords > 0

    @property
    def has_keyword_rankings(self) -> bool:
        return len(self.keyword_rankings) > 0

    @property
    def has_serp_features(self) -> bool:
        return len(self.serp_features) > 0

    @property
    def has_content_depth(self) -> bool:
        return len(self.content_depth) > 0

    @property
    def has_pagespeed(self) -> bool:
        return self.pagespeed is not None and self.pagespeed.pages_measured > 0

    @property
    def has_competitor_pagespeed(self) -> bool:
        return len(self.competitor_pagespeed) > 0

    @property
    def has_traffic_data(self) -> bool:
        return self.traffic is not None and self.traffic.monthly_organic > 0

    # -- serialization ---------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize the entire bundle to a plain dict (JSON-safe)."""
        return asdict(self)
