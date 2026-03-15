"""
framework_guidance.py

Deterministic module that detects a site's frontend framework from crawl markers
and returns framework-specific SEO implementation recommendations.

Detection sources:
    - audit["inputs"]["scrape_metadata"]["rendering_signals"]
    - audit["inputs"]["page_samples"][*]["body_text"] / ["raw_html"]

Design principles:
    - Fully deterministic. No LLM calls.
    - Additive only. Appends framework_guidance to audit; never removes existing keys.
    - Graceful degradation. Unknown framework → empty notes list, not an error.
"""

import re
from datetime import datetime, timezone

from engine.store.json_store import JsonStore

# -----------------------------------------------------------------------------
# Framework Identifiers
# -----------------------------------------------------------------------------

FRAMEWORK_NEXTJS = "nextjs"
FRAMEWORK_NUXT = "nuxt"
FRAMEWORK_VUE = "vue"
FRAMEWORK_REACT_SPA = "react_spa"
FRAMEWORK_WORDPRESS = "wordpress"
FRAMEWORK_SHOPIFY = "shopify"
FRAMEWORK_UNKNOWN = "unknown"

# -----------------------------------------------------------------------------
# Detection Patterns
# Ordered from most-specific to least-specific so the first match wins when
# signals are ambiguous (e.g. Next.js is detected before generic React SPA).
# -----------------------------------------------------------------------------

# Each entry is (framework_id, list_of_compiled_patterns)
# A framework is detected when ANY pattern matches ANY searched text blob.

_DETECTION_RULES: list = [
    (
        FRAMEWORK_NEXTJS,
        [
            re.compile(r"__NEXT_DATA__", re.IGNORECASE),
            re.compile(r'id=["\']__next["\']', re.IGNORECASE),
            re.compile(r"next\.js", re.IGNORECASE),
            re.compile(r"/_next/static/", re.IGNORECASE),
        ],
    ),
    (
        FRAMEWORK_NUXT,
        [
            re.compile(r"__NUXT__", re.IGNORECASE),
            re.compile(r'id=["\']__nuxt["\']', re.IGNORECASE),
            re.compile(r"nuxt\.js", re.IGNORECASE),
            re.compile(r"/_nuxt/", re.IGNORECASE),
        ],
    ),
    (
        FRAMEWORK_VUE,
        [
            # id="app" alone is too noisy; require a secondary Vue signal
            re.compile(r'id=["\']app["\'][^>]*data-v-', re.IGNORECASE),
            re.compile(r"vue\.runtime", re.IGNORECASE),
            re.compile(r"vue\.min\.js", re.IGNORECASE),
            re.compile(r"/vue@\d", re.IGNORECASE),
        ],
    ),
    (
        FRAMEWORK_REACT_SPA,
        [
            re.compile(r"data-reactroot", re.IGNORECASE),
            re.compile(r'id=["\']root["\'][^>]*>', re.IGNORECASE),
            re.compile(r"react-dom", re.IGNORECASE),
            re.compile(r"chunk\.js", re.IGNORECASE),  # CRA build artefact
        ],
    ),
    (
        FRAMEWORK_WORDPRESS,
        [
            re.compile(r"/wp-content/", re.IGNORECASE),
            re.compile(r"/wp-json/", re.IGNORECASE),
            re.compile(r"/wp-includes/", re.IGNORECASE),
            re.compile(r'generator.*WordPress', re.IGNORECASE),
        ],
    ),
    (
        FRAMEWORK_SHOPIFY,
        [
            re.compile(r"Shopify\.theme", re.IGNORECASE),
            re.compile(r"cdn\.shopify\.com", re.IGNORECASE),
            re.compile(r"/collections/", re.IGNORECASE),  # Shopify URL pattern
            re.compile(r"shopify-section", re.IGNORECASE),
        ],
    ),
]

# -----------------------------------------------------------------------------
# Implementation Notes
# -----------------------------------------------------------------------------

_NOTES: dict = {
    FRAMEWORK_NEXTJS: [
        "Ensure pages use getStaticProps or getServerSideProps for SSR. "
        "Verify routes exist as static exports or server-rendered paths. "
        "Use next/head for meta tags. "
        "Test with curl to confirm HTML is served without JS.",
        "Check that the <title> and meta description are set inside next/head per page, "
        "not just in _app.js, so each route gets its own tags.",
        "Use next/image for all images to get automatic WebP conversion, "
        "responsive srcsets, and lazy loading without extra configuration.",
        "Verify sitemap.xml is generated at build time (next-sitemap or App Router sitemap.ts) "
        "and submitted to Google Search Console.",
        "Run `next build && next export` (or check the Pages/App Router output) "
        "and confirm no pages fall back to client-side-only rendering for SEO-critical routes.",
    ],
    FRAMEWORK_NUXT: [
        "Use Nuxt's built-in useSeoMeta() or useHead() composables to set meta tags "
        "per page — avoid setting them only in nuxt.config.ts app.head.",
        "Enable server-side rendering (ssr: true in nuxt.config.ts) for all public-facing "
        "routes. Verify HTML content is present in curl responses before JS executes.",
        "Generate a static sitemap using the @nuxtjs/sitemap module and confirm it "
        "includes all content pages.",
        "Use Nuxt's <NuxtLink> for internal links to preserve SPA navigation performance "
        "while keeping crawlable anchor tags in the HTML.",
        "Check the Nuxt route rules config — pages marked with `ssr: false` will be "
        "invisible to crawlers.",
    ],
    FRAMEWORK_VUE: [
        "Pure Vue SPA pages are not crawlable without SSR or prerendering. "
        "Migrate SEO-critical pages to Vue SSR (Nuxt) or add a prerender step.",
        "Use vue-meta or @vueuse/head to set per-route <title> and meta description "
        "tags — document.title changes in mounted() are not seen by crawlers.",
        "Verify that canonical and Open Graph tags are set server-side or during prerender, "
        "not via client-only JavaScript.",
        "Consider prerender-spa-plugin or a hosted prerendering service for a faster path "
        "to crawlability without a full SSR migration.",
    ],
    FRAMEWORK_REACT_SPA: [
        "React SPA pages rendered entirely client-side are not reliably crawled. "
        "Add server-side rendering (Next.js, Remix) or a prerendering service for "
        "SEO-critical routes.",
        "React Helmet or react-helmet-async can set <title> and meta tags, but these "
        "only take effect after JS executes. Crawlers may see the default empty tags.",
        "Test each important URL with curl to confirm the raw HTML contains the page's "
        "main heading and meta description — not just a <div id='root'></div> shell.",
        "If a full SSR migration is not feasible, use dynamic rendering: serve "
        "pre-rendered HTML to bots and the SPA to browsers.",
    ],
    FRAMEWORK_WORDPRESS: [
        "Use Yoast or RankMath for meta descriptions. "
        "Check that the theme uses proper heading hierarchy. "
        "Verify schema via plugin settings.",
        "Confirm that wp-json REST API endpoints are not indexed by search engines "
        "unless intentional. Add Disallow: /wp-json/ to robots.txt if not needed.",
        "Use a caching plugin (WP Super Cache, W3 Total Cache, or WP Rocket) to reduce "
        "TTFB — slow WordPress installs are a common crawl budget drain.",
        "Check that wp-content/uploads images have descriptive alt text set in the "
        "Media Library, not just file names.",
        "Run the WordPress Health Check (Tools > Site Health) and resolve any "
        "critical issues before the audit findings are actioned.",
    ],
    FRAMEWORK_SHOPIFY: [
        "Edit meta titles and descriptions via product/page admin or via the theme's "
        "SEO fields — do not hardcode them in Liquid templates.",
        "Use theme Liquid (schema JSON-LD blocks) for structured data. "
        "Check robots.txt via Shopify admin (Online Store > Domains > robots.txt).",
        "Shopify auto-generates canonical tags but they can be overridden by duplicated "
        "product URLs under multiple collections. Verify canonicals in <head> are correct.",
        "Use Shopify's built-in image CDN — reference image URLs with `img_url` filter "
        "and add width/height attributes to prevent layout shift.",
        "The /password, /cart, and /checkout paths are blocked from crawlers by default. "
        "Confirm that product and collection pages return 200 and are in the sitemap.",
    ],
    FRAMEWORK_UNKNOWN: [],
}

# -----------------------------------------------------------------------------
# Safe Access Helper
# -----------------------------------------------------------------------------


def _safe_get(obj: dict, *keys, default=None):
    """Safely navigate nested dict keys."""
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


# -----------------------------------------------------------------------------
# Text Corpus Builder
# -----------------------------------------------------------------------------


def _build_search_corpus(audit: dict) -> str:
    """
    Collect all framework-signal-bearing text from the audit into one string.

    Sources:
        - scrape_metadata.rendering_signals (list of strings)
        - page_samples[*].raw_html / body_text (first 10 pages, first 5000 chars each)
    """
    parts: list[str] = []

    # Rendering signals collected by the scraper
    rendering_signals = _safe_get(audit, "inputs", "scrape_metadata", "rendering_signals") or []
    if isinstance(rendering_signals, list):
        parts.extend(str(s) for s in rendering_signals)

    # Page HTML / body text
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    for page in page_samples[:10]:
        if not isinstance(page, dict):
            continue
        for field in ("raw_html", "body_text", "html"):
            content = page.get(field, "") or ""
            if content:
                parts.append(content[:5000])
                break  # one field per page is enough

    return "\n".join(parts)


# -----------------------------------------------------------------------------
# Detection
# -----------------------------------------------------------------------------


def detect_framework(audit: dict) -> str:
    """
    Detect the site's frontend framework from crawl markers.

    Args:
        audit: The SEO audit dict (must include inputs.page_samples or
               inputs.scrape_metadata).

    Returns:
        One of the FRAMEWORK_* constants. Returns FRAMEWORK_UNKNOWN when no
        markers are found.
    """
    corpus = _build_search_corpus(audit)
    if not corpus:
        return FRAMEWORK_UNKNOWN

    for framework_id, patterns in _DETECTION_RULES:
        for pattern in patterns:
            if pattern.search(corpus):
                return framework_id

    return FRAMEWORK_UNKNOWN


# -----------------------------------------------------------------------------
# Guidance Builder
# -----------------------------------------------------------------------------


def build_framework_guidance(audit: dict) -> dict:
    """
    Build framework detection result and implementation notes for an audit.

    Args:
        audit: The SEO audit dict.

    Returns:
        Dict with 'framework', 'detected', 'notes', 'generated_at'.
    """
    framework = detect_framework(audit)
    notes = _NOTES.get(framework, [])

    return {
        "framework": framework,
        "detected": framework != FRAMEWORK_UNKNOWN,
        "notes": notes,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


def run_once(store: JsonStore, force: bool = False) -> dict:
    """
    Execute one pass of the framework guidance worker.

    Iterates all audits in seo_audits, detects the framework, appends guidance,
    and saves the updated audits back to JsonStore.

    Args:
        store: The JsonStore instance.
        force: If True, regenerate even if framework_guidance already exists.

    Returns:
        Summary dict with counts and per-framework breakdown.
    """
    result: dict = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "frameworks_detected": {},
        "errors": [],
    }

    all_audits = store.list_all("seo_audits")
    print(f"[framework_guidance] Found {len(all_audits)} audit(s) in seo_audits")
    if force:
        print("[framework_guidance] Force mode enabled — will regenerate all guidance")

    for audit in all_audits:
        audit_id = audit.get("id", "unknown")
        domain = audit.get("domain", "unknown")

        if audit.get("framework_guidance") and not force:
            print(f"[framework_guidance] Skipping already processed: {domain} ({audit_id})")
            continue

        result["processed"] += 1
        print(f"[framework_guidance] Processing: {domain} ({audit_id})")

        try:
            guidance = build_framework_guidance(audit)
            framework = guidance["framework"]

            print(f"[framework_guidance]   Detected framework: {framework}")
            print(f"[framework_guidance]   Implementation notes: {len(guidance['notes'])}")

            result["frameworks_detected"][framework] = (
                result["frameworks_detected"].get(framework, 0) + 1
            )

            updated_audit = dict(audit)
            updated_audit["framework_guidance"] = guidance
            updated_audit["updated_at"] = datetime.now(timezone.utc).isoformat()

            store.save("seo_audits", updated_audit)
            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to process {audit_id}: {type(e).__name__}: {e}"
            print(f"[framework_guidance]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[framework_guidance] Complete: {result['succeeded']}/{result['processed']} succeeded")
    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """Run the framework guidance worker from the command line."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Framework Guidance — detect frontend framework and emit SEO implementation notes",
    )
    parser.add_argument("--data-path", type=str, default="./data")
    parser.add_argument("--force", action="store_true", help="Regenerate even if already present")

    args = parser.parse_args()
    print(f"[framework_guidance] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store, force=args.force)

    if result["failed"] > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
