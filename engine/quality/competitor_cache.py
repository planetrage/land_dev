"""
competitor_cache.py

Caches Perplexity competitive context and competitor PageSpeed data
per domain so that re-runs produce identical competitors within the TTL.

Cache file location: data/competitor_cache/{domain-slug}.json

Cache structure:
    {
      "domain": "formatc-llc.com",
      "cached_at": "2026-03-13T...",
      "ttl_days": 30,
      "competitors": [...],
      "serp_features": [...],
      "industry_benchmarks": [...],
      "source": "perplexity",
      "model": "sonar",
      "competitor_pagespeed": {...}   # added after PSI fetch
    }

Why:
    Perplexity returns different competitors each call (non-deterministic).
    Caching ensures v9's great local competitors persist to v10 re-runs.
    --fresh-competitors bypasses cache when intentionally refreshing.
"""

import json
import os
from datetime import datetime, timezone

DEFAULT_CACHE_DIR = "data/competitor_cache"
DEFAULT_TTL_DAYS = 30


def _domain_to_slug(domain: str) -> str:
    """Convert domain to filename-safe slug."""
    return domain.lower().replace(".", "-").replace("/", "").strip("-")


def _cache_path(domain: str, cache_dir: str) -> str:
    """Return the full path to the cache file for a domain."""
    slug = _domain_to_slug(domain)
    return os.path.join(cache_dir, f"{slug}.json")


def load_competitor_cache(
    domain: str,
    cache_dir: str = DEFAULT_CACHE_DIR,
    ttl_days: int = DEFAULT_TTL_DAYS,
) -> dict | None:
    """Load cached competitor data for a domain.

    Args:
        domain: The audited domain.
        cache_dir: Directory containing cache files.
        ttl_days: Maximum age in days before cache is considered expired.

    Returns:
        The full cache dict if valid and not expired, else None.
    """
    path = _cache_path(domain, cache_dir)
    if not os.path.isfile(path):
        return None

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError):
        return None

    cached_at_str = data.get("cached_at", "")
    if not cached_at_str:
        return None

    try:
        cached_at = datetime.fromisoformat(cached_at_str.replace("Z", "+00:00"))
        age_days = (datetime.now(timezone.utc) - cached_at).days
    except (ValueError, TypeError):
        return None

    effective_ttl = data.get("ttl_days", ttl_days)
    if age_days > effective_ttl:
        return None  # expired

    return data


def save_competitor_cache(
    domain: str,
    competitive_context: dict,
    cache_dir: str = DEFAULT_CACHE_DIR,
    ttl_days: int = DEFAULT_TTL_DAYS,
    competitor_pagespeed: dict | None = None,
) -> str:
    """Save Perplexity competitive context (and optional PSI data) to cache.

    Args:
        domain: The audited domain.
        competitive_context: Dict from fetch_competitive_context().
        cache_dir: Directory to write the cache file.
        ttl_days: Cache lifetime in days.
        competitor_pagespeed: Optional PSI scores dict keyed by competitor domain.

    Returns:
        Path to the written cache file.
    """
    os.makedirs(cache_dir, exist_ok=True)

    now = datetime.now(timezone.utc).isoformat()

    cache_data = {
        "domain": domain,
        "cached_at": now,
        "ttl_days": ttl_days,
        "competitors": competitive_context.get("competitors", []),
        "serp_features": competitive_context.get("serp_features", []),
        "industry_benchmarks": competitive_context.get("industry_benchmarks", []),
        "source": competitive_context.get("source", "perplexity"),
        "model": competitive_context.get("model", ""),
    }

    if competitor_pagespeed:
        cache_data["competitor_pagespeed"] = competitor_pagespeed

    path = _cache_path(domain, cache_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return path


def update_competitor_pagespeed_cache(
    domain: str,
    competitor_pagespeed: dict,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> None:
    """Write competitor PageSpeed data into an existing cache entry.

    No-op if no cache file exists for the domain (PSI-only data is not
    worth creating a cache file on its own — the Perplexity data owns
    the cache lifecycle).

    Args:
        domain: The audited domain.
        competitor_pagespeed: PSI scores dict keyed by competitor domain.
        cache_dir: Cache directory.
    """
    path = _cache_path(domain, cache_dir)
    if not os.path.isfile(path):
        return

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError):
        return

    data["competitor_pagespeed"] = competitor_pagespeed

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def rebuild_competitive_context_from_cache(cached: dict) -> dict:
    """Reconstruct a competitive_context dict from a cache entry.

    Returns a dict compatible with what fetch_competitive_context() returns.
    """
    return {
        "competitors": cached.get("competitors", []),
        "serp_features": cached.get("serp_features", []),
        "industry_benchmarks": cached.get("industry_benchmarks", []),
        "source": cached.get("source", "perplexity"),
        "model": cached.get("model", ""),
    }
