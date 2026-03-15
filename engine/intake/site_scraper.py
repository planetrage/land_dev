"""
site_scraper.py

Automated site scraper for SEO audit intake.

Takes a domain URL, crawls the homepage and follows internal links
(up to a configurable max), and extracts per-page SEO signals that
match the PENDING_AUDITS intake contract used by seo_audit_worker.py.

Two-pass crawl strategy:
    Pass 1  — Discover: homepage + nav/footer + /sitemap.xml + /robots.txt
    Pass 2  — Fetch: priority pages first (service, about, contact), then BFS

Browser-like request posture to avoid false 4xx from bot-blocking servers:
    - requests.Session for cookie persistence
    - Realistic Chrome User-Agent
    - Full browser headers (Accept, Accept-Language, Referer, etc.)

Dependencies: requests, beautifulsoup4 (already in project).
No headless browser required.

Usage:
    from engine.intake.site_scraper import scrape_site

    result = scrape_site("https://example.com", max_pages=20)
    # result is a dict matching the PENDING_AUDITS contract
"""

import json
import logging
import re
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup

from engine.intake.blocked_page_classifier import (
    BlockedReason,
    classify_response,
    extract_signature_snippet,
)
from engine.intake.blocked_page_schema import BlockedPageRecord
from engine.intake.groq_metadata_extractor import extract_metadata_with_groq
from engine.intake.page_screenshot import is_playwright_available

# Lazy import — only loaded when Playwright is actually available
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 20
DEFAULT_MAX_DEPTH = 3
DEFAULT_DELAY = 0.5
DEFAULT_TIMEOUT = 15
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Pages containing these path segments are fetched first in Pass 2
PRIORITY_SEGMENTS = (
    "service", "about", "contact", "blog", "pricing",
    "product", "solution", "feature", "team", "faq",
)

# JS framework markers checked on every page
JS_FRAMEWORK_MARKERS = (
    "__NEXT_DATA__",
    "window.__NUXT__",
    "__NUXT__",
    "data-reactroot",
    'id="root"',
    'id="app"',
    'id="__next"',
    "window.__INITIAL_STATE__",
)

NON_PAGE_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
    ".css", ".js", ".xml", ".ico", ".woff", ".woff2", ".ttf",
    ".mp4", ".mp3", ".zip", ".gz",
)

# ---------------------------------------------------------------------------
# Visibility signal constants (Signals 3-5)
# GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
# ---------------------------------------------------------------------------

_SOCIAL_PLATFORM_DOMAINS = {
    "facebook.com": "facebook",
    "instagram.com": "instagram",
    "linkedin.com": "linkedin",
    "youtube.com": "youtube",
    "twitter.com": "twitter",
    "x.com": "twitter",
    "tiktok.com": "tiktok",
    "pinterest.com": "pinterest",
}

_BOOKING_PATTERNS = [
    re.compile(r"calendly\.com", re.IGNORECASE),
    re.compile(r"acuityscheduling\.com", re.IGNORECASE),
    re.compile(r"appointlet\.com", re.IGNORECASE),
    re.compile(r"setmore\.com", re.IGNORECASE),
    re.compile(r"hubspot\.com/meetings", re.IGNORECASE),
    re.compile(r"[/?](?:book|booking|schedule|appointment)(?:[/\-_]|$)", re.IGNORECASE),
]

# US phone: optional country code, optional parens, flexible separators
_PHONE_RE = re.compile(r"\b(?:\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}\b")

# US street address: number + street + city + state abbrev + zip
_ADDRESS_RE = re.compile(
    r"\b\d{2,5}\s+[A-Za-z][A-Za-z\s]{2,30},\s*[A-Za-z]+(?:\s+[A-Za-z]+)?,\s*[A-Z]{2}\s+\d{5}\b"
)


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------


def _create_session(user_agent: str = DEFAULT_USER_AGENT) -> requests.Session:
    """Create a requests.Session with browser-like headers."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": user_agent,
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;"
            "q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",
        "Cache-Control": "no-cache",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
    })
    return session


# ---------------------------------------------------------------------------
# Page-level extraction (unchanged from v1)
# ---------------------------------------------------------------------------


def _extract_visible_text(soup: BeautifulSoup) -> str:
    """Extract visible text from a parsed HTML document.

    Strips script, style, noscript, and similar non-visible elements
    before extracting text.
    """
    for tag in soup.find_all(["script", "style", "noscript", "iframe", "svg"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_title(soup: BeautifulSoup) -> str:
    """Extract the <title> tag text."""
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        return title_tag.string.strip()
    return ""


def _extract_h1(soup: BeautifulSoup) -> tuple:
    """Extract H1 presence and text.

    Returns:
        (has_h1: bool, h1_text: str)
    """
    h1 = soup.find("h1")
    if h1:
        text = h1.get_text(strip=True)
        return (True, text)
    return (False, "")


def _extract_meta_description(soup: BeautifulSoup) -> tuple:
    """Extract meta description presence and content.

    Returns:
        (has_meta: bool, meta_text: str)
    """
    meta = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta and meta.get("content", "").strip():
        return (True, meta["content"].strip())
    return (False, "")


def _has_viewport_meta(soup: BeautifulSoup) -> bool:
    """Check for mobile viewport meta tag."""
    viewport = soup.find("meta", attrs={"name": re.compile(r"^viewport$", re.I)})
    return viewport is not None


def _has_json_ld(soup: BeautifulSoup) -> bool:
    """Check for JSON-LD structured data."""
    scripts = soup.find_all("script", attrs={"type": "application/ld+json"})
    for script in scripts:
        if script.string and script.string.strip():
            try:
                json.loads(script.string)
                return True
            except (json.JSONDecodeError, TypeError):
                continue
    return False


def _normalize_crawl_url(url: str) -> str:
    """Normalize a URL for crawl deduplication.

    Strips fragment, query parameters, and trailing slash (except root "/").
    Ensures bare domains get a trailing slash (e.g. https://example.com/).

    Args:
        url: Absolute URL to normalize.

    Returns:
        Canonicalized URL string.
    """
    parsed = urlparse(url)
    # Strip fragment and query
    cleaned = parsed._replace(fragment="", query="")
    # Normalize path: strip trailing slash except root
    path = cleaned.path
    if path and path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    elif not path:
        path = "/"
    cleaned = cleaned._replace(path=path)
    return cleaned.geturl()


def _extract_internal_links(soup: BeautifulSoup, base_url: str, domain: str) -> list:
    """Extract internal links from a page.

    Args:
        soup: Parsed HTML.
        base_url: The page URL for resolving relative links.
        domain: The target domain (e.g. "example.com").

    Returns:
        List of absolute internal URLs (deduplicated, sorted).
    """
    seen = set()
    links = []

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()

        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue

        absolute = urljoin(base_url, href)
        parsed = urlparse(absolute)

        if parsed.hostname and parsed.hostname.replace("www.", "") != domain.replace("www.", ""):
            continue

        if parsed.scheme not in ("http", "https"):
            continue

        normalized = parsed._replace(fragment="").geturl()

        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in NON_PAGE_EXTENSIONS):
            continue

        if normalized not in seen:
            seen.add(normalized)
            links.append(normalized)

    return sorted(links)


def _extract_links_with_playwright(
    url: str,
    domain: str,
    timeout_ms: int = 15000,
) -> list[str]:
    """Fetch page with Playwright and extract internal links from rendered DOM.

    Used as fallback when standard HTML parsing finds zero internal links
    (common with Next.js, React Router, and other SPA frameworks).

    Args:
        url: Page URL to render.
        domain: Target domain for internal link filtering.
        timeout_ms: Navigation timeout in milliseconds.

    Returns:
        List of absolute internal URLs, or empty list on failure.
    """
    if not is_playwright_available():
        logger.warning("[scrape] Playwright not available — skipping JS link extraction")
        return []

    links = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            try:
                page.goto(url, timeout=timeout_ms, wait_until="networkidle")
            except Exception:
                # Fallback to domcontentloaded on networkidle timeout
                try:
                    page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                except Exception as nav_err:
                    logger.warning("[scrape] Playwright navigation failed: %s", nav_err)
                    browser.close()
                    return []

            # Wait for JS hydration
            page.wait_for_timeout(2000)

            rendered_html = page.content()
            browser.close()

        soup = BeautifulSoup(rendered_html, "html.parser")
        links = _extract_internal_links(soup, url, domain)
    except Exception as exc:
        logger.warning("[scrape] Playwright link extraction failed: %s", exc)

    return links


def _fetch_page_with_playwright(
    url: str,
    domain: str,
    timeout_ms: int = 15000,
) -> dict | None:
    """Fetch a single page with Playwright and extract SEO signals.

    Used for CSR (client-side rendered) pages that return 404 on direct HTTP
    GET but may render when a real browser navigates to them (e.g. a Next.js
    server, or a SPA host with a catch-all fallback handler).

    Reuses the same extraction pipeline as fetch_page() so the returned dict
    has the same shape as a normal page_samples entry.

    Args:
        url: Absolute URL to fetch.
        domain: Target domain for internal link filtering.
        timeout_ms: Playwright navigation timeout in milliseconds.

    Returns:
        Page data dict with fetch_method="playwright_csr", or None if
        Playwright is unavailable, navigation fails, or the page returns
        no meaningful content.
    """
    if not is_playwright_available():
        logger.warning("[scrape CSR] Playwright not available — cannot fetch: %s", url)
        return None

    parsed = urlparse(url)
    relative_path = parsed.path or "/"
    if parsed.query:
        relative_path += f"?{parsed.query}"

    rendered_html = ""
    status_code = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            pw_page = browser.new_page()
            try:
                response = pw_page.goto(url, timeout=timeout_ms, wait_until="networkidle")
                status_code = response.status if response else 0
            except Exception:
                try:
                    response = pw_page.goto(
                        url, timeout=timeout_ms, wait_until="domcontentloaded"
                    )
                    status_code = response.status if response else 0
                except Exception as nav_err:
                    logger.warning(
                        "[scrape CSR] Navigation failed for %s: %s", url, nav_err
                    )
                    browser.close()
                    return None

            # Allow time for JS hydration
            pw_page.wait_for_timeout(2000)
            rendered_html = pw_page.content()
            browser.close()
    except Exception as exc:
        logger.warning("[scrape CSR] Playwright fetch failed for %s: %s", url, exc)
        return None

    if not rendered_html:
        return None

    soup = BeautifulSoup(rendered_html, "html.parser")

    title = _extract_title(soup)
    has_h1, h1_text = _extract_h1(soup)
    has_meta, meta_text = _extract_meta_description(soup)
    has_schema = _has_json_ld(soup)
    has_viewport = _has_viewport_meta(soup)
    has_canonical, canonical_url = _extract_canonical(soup)
    image_count, images_missing_alt = _extract_image_stats(soup)
    schema_data = _extract_schema_data(soup)
    schema_validation = _run_schema_validation(rendered_html, relative_path)
    rendering_signals = _detect_rendering_signals(rendered_html, soup)
    external_link_count = _count_external_links(
        BeautifulSoup(rendered_html, "html.parser"), domain
    )
    page_signals = _extract_page_signals(soup, rendered_html, domain)
    visible_text = _extract_visible_text(soup)
    word_count = len(visible_text.split()) if visible_text else 0
    internal_links = _extract_internal_links(
        BeautifulSoup(rendered_html, "html.parser"),
        url,
        domain,
    )

    return {
        "url": relative_path,
        "title": title,
        "word_count": word_count,
        "visible_text": visible_text,
        "has_h1": has_h1,
        "h1_text": h1_text,
        "has_meta_description": has_meta,
        "meta_description": meta_text,
        "has_schema": has_schema,
        "has_canonical": has_canonical,
        "canonical_url": canonical_url,
        "image_count": image_count,
        "images_missing_alt": images_missing_alt,
        "schema_data": schema_data,
        "schema_validation": schema_validation,
        "response_code": status_code,
        "response_time_ms": 0,
        "has_viewport": has_viewport,
        "internal_links": internal_links,
        "internal_link_count": len(internal_links),
        "external_link_count": external_link_count,
        "rendering_signals": rendering_signals,
        "page_signals": page_signals,
        "fetch_method": "playwright_csr",
    }


def _count_external_links(soup: BeautifulSoup, domain: str) -> int:
    """Count external links on a page.

    Args:
        soup: Parsed HTML.
        domain: The site domain (e.g. "example.com").

    Returns:
        Number of unique external links.
    """
    seen = set()

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()

        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue

        parsed = urlparse(href)
        hostname = parsed.hostname
        if not hostname:
            continue  # relative links are internal

        if hostname.replace("www.", "") == domain.replace("www.", ""):
            continue  # same domain = internal

        if parsed.scheme not in ("http", "https", ""):
            continue

        if href not in seen:
            seen.add(href)

    return len(seen)


def _extract_page_signals(soup: BeautifulSoup, html_text: str, domain: str) -> dict:
    """Extract per-page visibility signals for post-crawl aggregation.

    Must be called BEFORE _extract_visible_text (which decomposes the soup).

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        soup: Parsed HTML (not yet decomposed).
        html_text: Raw HTML string for form detection.
        domain: Site domain for filtering internal links.

    Returns:
        Dict with social_platforms, has_tel_link, has_form, booking_urls.
    """
    social_platforms: set = set()
    has_tel_link = False
    booking_urls: list = []

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        if not href:
            continue

        # Social platform detection (external links only)
        if href.startswith(("http://", "https://")):
            parsed_href = urlparse(href)
            host = (parsed_href.hostname or "").lower()
            if host.startswith("www."):
                host = host[4:]
            platform = _SOCIAL_PLATFORM_DOMAINS.get(host)
            if platform:
                social_platforms.add(platform)

        # Clickable phone links
        if href.lower().startswith("tel:"):
            has_tel_link = True

        # Booking/scheduling links (cap at 3)
        if len(booking_urls) < 3:
            for pat in _BOOKING_PATTERNS:
                if pat.search(href):
                    booking_urls.append(href[:100])
                    break

    # Form presence in raw HTML (fastest check)
    has_form = "<form" in html_text.lower()

    return {
        "social_platforms": sorted(social_platforms),
        "has_tel_link": has_tel_link,
        "has_form": has_form,
        "booking_urls": booking_urls,
    }


def _extract_image_stats(soup: BeautifulSoup) -> tuple:
    """Extract image count and missing alt text count.

    Args:
        soup: Parsed HTML.

    Returns:
        (image_count: int, images_missing_alt: int)
    """
    images = soup.find_all("img")
    image_count = len(images)
    missing_alt = 0

    for img in images:
        alt = img.get("alt")
        if alt is None or alt.strip() == "":
            missing_alt += 1

    return (image_count, missing_alt)


def _extract_canonical(soup: BeautifulSoup) -> tuple:
    """Extract canonical tag presence and URL.

    Args:
        soup: Parsed HTML.

    Returns:
        (has_canonical: bool, canonical_url: str)
    """
    link = soup.find("link", attrs={"rel": "canonical"})
    if link and link.get("href", "").strip():
        return (True, link["href"].strip())
    return (False, "")


def _extract_schema_data(soup: BeautifulSoup) -> list:
    """Extract parsed JSON-LD structured data objects from the page.

    Args:
        soup: Parsed HTML.

    Returns:
        List of parsed JSON-LD dicts. Empty list if none found.
    """
    schemas = []
    scripts = soup.find_all("script", attrs={"type": "application/ld+json"})
    for script in scripts:
        if script.string and script.string.strip():
            try:
                data = json.loads(script.string)
                schemas.append(data)
            except (json.JSONDecodeError, TypeError):
                continue
    return schemas


def _run_schema_validation(html: str, url: str) -> dict:
    """Run governance-grade schema validation and serialize to JSON-safe dict.

    Args:
        html: Raw HTML string.
        url: Page URL (relative path).

    Returns:
        JSON-serializable dict with validation results.
    """
    try:
        from engine.intake.schema_validator import validate_schema
        report = validate_schema(html, url)
        return {
            "entities_found": report.entity_count(),
            "errors": report.error_count(),
            "warnings": report.warning_count(),
            "types_found": list(report.types_found()),
            "missing_for_page_type": list(report.missing_for_page_type),
            "page_type_hint": report.page_type_hint,
            "issues": [
                {
                    "severity": iss.severity.value,
                    "category": iss.category.value,
                    "schema_type": iss.schema_type,
                    "message": iss.message,
                    "property_name": iss.property_name,
                }
                for iss in report.issues
            ],
        }
    except Exception as e:
        logger.warning("Schema validation failed for %s: %s", url, e)
        return {"entities_found": 0, "errors": 0, "warnings": 0,
                "types_found": [], "missing_for_page_type": [],
                "page_type_hint": "unknown", "issues": []}


# ---------------------------------------------------------------------------
# JS-render / bot-blocking detection (deterministic)
# ---------------------------------------------------------------------------


def _detect_rendering_signals(html: str, soup: BeautifulSoup) -> dict:
    """Detect JS framework markers and rendering signals from HTML.

    Args:
        html: Raw HTML string.
        soup: Parsed BeautifulSoup (before decompose).

    Returns:
        Dict with boolean signal flags.
    """
    signals = {
        "has_js_framework_markers": False,
        "framework_markers_found": [],
        "has_noscript_warning": False,
        "low_text_high_scripts": False,
    }

    # Check for JS framework markers in raw HTML
    for marker in JS_FRAMEWORK_MARKERS:
        if marker in html:
            signals["has_js_framework_markers"] = True
            signals["framework_markers_found"].append(marker)

    # Check for noscript warnings
    noscript_tags = soup.find_all("noscript")
    for ns in noscript_tags:
        ns_text = ns.get_text(strip=True).lower()
        if any(kw in ns_text for kw in ("enable javascript", "javascript is required",
                                         "need to enable", "browser does not support")):
            signals["has_noscript_warning"] = True
            break

    # Low visible text vs many script tags
    scripts = soup.find_all("script")
    body = soup.find("body")
    if body:
        body_text = body.get_text(separator=" ", strip=True)
        word_count = len(body_text.split()) if body_text else 0
        if len(scripts) > 10 and word_count < 50:
            signals["low_text_high_scripts"] = True

    return signals


# ---------------------------------------------------------------------------
# Discovery helpers (Pass 1)
# ---------------------------------------------------------------------------


def _fetch_robots_txt(session: requests.Session, base_url: str,
                      timeout: int) -> list:
    """Parse /robots.txt for Sitemap: directives.

    Returns:
        List of sitemap URLs found.
    """
    robots_url = urljoin(base_url, "/robots.txt")
    try:
        resp = session.get(robots_url, timeout=timeout)
        if resp.status_code != 200:
            return []
    except requests.RequestException:
        return []

    sitemaps = []
    for line in resp.text.splitlines():
        line = line.strip()
        if line.lower().startswith("sitemap:"):
            url = line.split(":", 1)[1].strip()
            if url:
                sitemaps.append(url)
    return sitemaps


def _fetch_sitemap_urls(session: requests.Session, sitemap_url: str,
                        domain: str, timeout: int) -> list:
    """Parse a sitemap XML and extract internal URLs.

    Handles both sitemap index files and regular sitemaps.

    Returns:
        List of internal page URLs from the sitemap.
    """
    try:
        resp = session.get(sitemap_url, timeout=timeout)
        if resp.status_code != 200:
            return []
    except requests.RequestException:
        return []

    urls = []
    try:
        root = ElementTree.fromstring(resp.content)
    except ElementTree.ParseError:
        return []

    # Handle namespace
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    # Check if this is a sitemap index
    for sitemap_tag in root.findall(f"{ns}sitemap"):
        loc = sitemap_tag.find(f"{ns}loc")
        if loc is not None and loc.text:
            # Recurse into sub-sitemaps (one level only)
            urls.extend(
                _fetch_sitemap_urls(session, loc.text.strip(), domain, timeout)
            )

    # Regular sitemap <url><loc>
    for url_tag in root.findall(f"{ns}url"):
        loc = url_tag.find(f"{ns}loc")
        if loc is not None and loc.text:
            url = loc.text.strip()
            parsed = urlparse(url)
            url_domain = parsed.hostname or ""
            if url_domain.replace("www.", "") == domain.replace("www.", ""):
                path_lower = parsed.path.lower()
                if not any(path_lower.endswith(ext) for ext in NON_PAGE_EXTENSIONS):
                    urls.append(url)

    return urls


def _extract_nav_links(soup: BeautifulSoup, base_url: str, domain: str) -> list:
    """Extract links from nav, header, and footer elements.

    These are typically the most important pages on a site.

    Returns:
        List of absolute internal URLs.
    """
    nav_links = []
    seen = set()

    for container in soup.find_all(["nav", "header", "footer"]):
        for a_tag in container.find_all("a", href=True):
            href = a_tag["href"].strip()
            if href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue

            absolute = urljoin(base_url, href)
            parsed = urlparse(absolute)

            if parsed.hostname and parsed.hostname.replace("www.", "") != domain.replace("www.", ""):
                continue
            if parsed.scheme not in ("http", "https"):
                continue

            normalized = parsed._replace(fragment="").geturl()
            path_lower = parsed.path.lower()
            if any(path_lower.endswith(ext) for ext in NON_PAGE_EXTENSIONS):
                continue

            if normalized not in seen:
                seen.add(normalized)
                nav_links.append(normalized)

    return nav_links


def _prioritize_urls(urls: list, start_url: str) -> list:
    """Sort URLs so priority pages come first.

    Priority pages (service, about, contact, blog, etc.) are sorted
    before deeper paths.

    Args:
        urls: List of absolute URLs to sort.
        start_url: The homepage URL (always first).

    Returns:
        Sorted list of URLs with priority pages first.
    """
    start_norm = urlparse(start_url)._replace(fragment="").geturl()

    priority = []
    rest = []

    for url in urls:
        norm = urlparse(url)._replace(fragment="").geturl()
        if norm == start_norm:
            continue  # Homepage handled separately

        path_lower = urlparse(url).path.lower()
        is_priority = any(seg in path_lower for seg in PRIORITY_SEGMENTS)
        # Shallow paths (depth 1-2) are also priority
        depth = len([p for p in path_lower.strip("/").split("/") if p])
        if is_priority or depth <= 1:
            priority.append(url)
        else:
            rest.append(url)

    # Sort priority by path depth (shallower first)
    priority.sort(key=lambda u: len(urlparse(u).path.strip("/").split("/")))
    rest.sort(key=lambda u: len(urlparse(u).path.strip("/").split("/")))

    return priority + rest


def _detect_csr_trap(
    homepage_rendering: dict,
    homepage_code: int,
    inaccessible_pages: list,
) -> bool:
    """Detect the CSR (Client-Side Rendering) trap pattern.

    A CSR trap occurs when the homepage returns 200 with JS framework markers
    (Next.js, Nuxt, React) but most discovered inner pages return 404. This
    indicates client-side routing without a server fallback: inner routes only
    render when the JS bundle handles navigation, but return 404 on direct
    HTTP requests.

    Args:
        homepage_rendering: rendering_signals dict from the homepage fetch.
        homepage_code: HTTP status code from the homepage.
        inaccessible_pages: List of inaccessible page dicts (response_code, url).

    Returns:
        True if the site exhibits the CSR trap pattern.
    """
    if homepage_code != 200:
        return False
    if not homepage_rendering.get("has_js_framework_markers"):
        return False
    not_found = sum(1 for p in inaccessible_pages if p.get("response_code") == 404)
    if not_found < 2:
        return False
    # CSR trap: majority of inaccessible pages are 404, not bot-blocked or 5xx
    return not_found / len(inaccessible_pages) > 0.5


# ---------------------------------------------------------------------------
# Single page fetch
# ---------------------------------------------------------------------------


def fetch_page(url: str, session: requests.Session | None = None,
               timeout: int = DEFAULT_TIMEOUT,
               referer: str | None = None) -> dict:
    """Fetch a single page and extract SEO signals.

    Args:
        url: Absolute URL to fetch.
        session: requests.Session to use (created if None).
        timeout: Request timeout in seconds.
        referer: Referer header value (set to homepage for internal pages).

    Returns:
        Dict with page-level SEO signals matching the page_samples contract:
        {url, title, word_count, has_h1, h1_text, has_meta_description,
         meta_description, has_schema, response_code, response_time_ms,
         has_viewport, internal_links, rendering_signals}

        On request failure, returns a minimal dict with the error status.
    """
    if session is None:
        session = _create_session()

    if referer:
        session.headers["Referer"] = referer

    parsed = urlparse(url)
    relative_path = parsed.path or "/"
    if parsed.query:
        relative_path += f"?{parsed.query}"

    try:
        start = time.monotonic()
        resp = session.get(url, timeout=timeout, allow_redirects=True)
        elapsed_ms = int((time.monotonic() - start) * 1000)
    except requests.RequestException as e:
        logger.warning("Failed to fetch %s: %s", url, e)
        return {
            "url": relative_path,
            "title": "",
            "word_count": 0,
            "visible_text": "",
            "has_h1": False,
            "h1_text": "",
            "has_meta_description": False,
            "meta_description": "",
            "has_schema": False,
            "has_canonical": False,
            "canonical_url": "",
            "image_count": 0,
            "images_missing_alt": 0,
            "schema_data": [],
            "schema_validation": {},
            "response_code": 0,
            "response_time_ms": 0,
            "has_viewport": False,
            "internal_links": [],
            "internal_link_count": 0,
            "external_link_count": 0,
            "rendering_signals": {},
            "error": str(e),
        }

    # Non-HTML responses
    content_type = resp.headers.get("Content-Type", "")
    if "text/html" not in content_type:
        return {
            "url": relative_path,
            "title": "",
            "word_count": 0,
            "visible_text": "",
            "has_h1": False,
            "h1_text": "",
            "has_meta_description": False,
            "meta_description": "",
            "has_schema": False,
            "has_canonical": False,
            "canonical_url": "",
            "image_count": 0,
            "images_missing_alt": 0,
            "schema_data": [],
            "schema_validation": {},
            "response_code": resp.status_code,
            "response_time_ms": elapsed_ms,
            "has_viewport": False,
            "internal_links": [],
            "internal_link_count": 0,
            "external_link_count": 0,
            "rendering_signals": {},
        }

    # Classify whether the response is blocked/challenged
    blocked_reason = classify_response(
        resp.status_code, dict(resp.headers), resp.text,
    )
    if blocked_reason != BlockedReason.not_blocked:
        snippet = extract_signature_snippet(resp.text, blocked_reason)
        return {
            "url": relative_path,
            "title": "",
            "word_count": 0,
            "visible_text": "",
            "has_h1": False,
            "h1_text": "",
            "has_meta_description": False,
            "meta_description": "",
            "has_schema": False,
            "has_canonical": False,
            "canonical_url": "",
            "image_count": 0,
            "images_missing_alt": 0,
            "schema_data": [],
            "schema_validation": {},
            "response_code": resp.status_code,
            "response_time_ms": elapsed_ms,
            "has_viewport": False,
            "internal_links": [],
            "internal_link_count": 0,
            "external_link_count": 0,
            "rendering_signals": {},
            "blocked_reason": blocked_reason,
            "blocked_snippet": snippet,
        }

    # Safety: ensure response text looks like HTML, not binary garbage.
    # This catches cases where Content-Encoding (e.g. Brotli) wasn't
    # decoded — the text will be full of non-printable characters.
    html_text = resp.text
    sample = html_text[:512]
    non_printable = sum(1 for c in sample if ord(c) < 32 and c not in "\n\r\t")
    if len(sample) > 0 and non_printable / len(sample) > 0.1:
        content_encoding = resp.headers.get("Content-Encoding", "unknown")
        logger.warning(
            "Response for %s appears to be binary/garbled (%d/%d non-printable "
            "chars in first 512). Possible undecoded Content-Encoding: %s.",
            url, non_printable, len(sample), content_encoding,
        )
        return {
            "url": relative_path,
            "title": "",
            "word_count": 0,
            "visible_text": "",
            "has_h1": False,
            "h1_text": "",
            "has_meta_description": False,
            "meta_description": "",
            "has_schema": False,
            "has_canonical": False,
            "canonical_url": "",
            "image_count": 0,
            "images_missing_alt": 0,
            "schema_data": [],
            "schema_validation": {},
            "response_code": resp.status_code,
            "response_time_ms": elapsed_ms,
            "has_viewport": False,
            "internal_links": [],
            "internal_link_count": 0,
            "external_link_count": 0,
            "rendering_signals": {},
            "error": f"Undecoded content (Content-Encoding: {content_encoding})",
        }

    soup = BeautifulSoup(html_text, "html.parser")

    title = _extract_title(soup)
    has_h1, h1_text = _extract_h1(soup)
    has_meta, meta_text = _extract_meta_description(soup)
    has_schema = _has_json_ld(soup)
    has_viewport = _has_viewport_meta(soup)
    has_canonical, canonical_url = _extract_canonical(soup)
    image_count, images_missing_alt = _extract_image_stats(soup)
    schema_data = _extract_schema_data(soup)

    # Run structured data validation (governance-grade validator)
    schema_validation = _run_schema_validation(html_text, relative_path)

    # Detect JS rendering signals before decompose mutates the soup
    rendering_signals = _detect_rendering_signals(html_text, soup)

    # Groq LLM fallback: if deterministic parsing got nothing useful,
    # try extracting metadata with Groq (Llama 3.1). Graceful skip if
    # GROQ_API_KEY is missing or the call fails.
    groq_used = False
    if not title and not has_h1 and not has_meta:
        groq_meta = extract_metadata_with_groq(html_text, url)
        if groq_meta:
            groq_used = True
            if groq_meta.get("title"):
                title = groq_meta["title"]
            if groq_meta.get("h1"):
                has_h1 = True
                h1_text = groq_meta["h1"]
            if groq_meta.get("meta_description"):
                has_meta = True
                meta_text = groq_meta["meta_description"]

    # Extract domain for link filtering
    domain = parsed.hostname.replace("www.", "") if parsed.hostname else ""
    external_link_count = _count_external_links(soup, domain)

    # Extract per-page visibility signals before soup decompose
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    page_signals = _extract_page_signals(soup, html_text, domain)

    # Extract visible text last — decompose mutates the soup
    visible_text = _extract_visible_text(soup)
    word_count = len(visible_text.split()) if visible_text else 0

    # Fresh parse for internal links (decompose mutated soup above).
    # Use resp.url (post-redirect) as base so relative hrefs resolve
    # to the canonical host (e.g. www.example.com, not example.com).
    link_base = getattr(resp, "url", None)
    if not isinstance(link_base, str):
        link_base = url
    internal_links = _extract_internal_links(
        BeautifulSoup(html_text, "html.parser"),
        link_base,
        domain,
    )

    result = {
        "url": relative_path,
        "title": title,
        "word_count": word_count,
        "visible_text": visible_text,
        "has_h1": has_h1,
        "h1_text": h1_text,
        "has_meta_description": has_meta,
        "meta_description": meta_text,
        "has_schema": has_schema,
        "has_canonical": has_canonical,
        "canonical_url": canonical_url,
        "image_count": image_count,
        "images_missing_alt": images_missing_alt,
        "schema_data": schema_data,
        "schema_validation": schema_validation,
        "response_code": resp.status_code,
        "response_time_ms": elapsed_ms,
        "has_viewport": has_viewport,
        "internal_links": internal_links,
        "internal_link_count": len(internal_links),
        "external_link_count": external_link_count,
        "rendering_signals": rendering_signals,
        "page_signals": page_signals,
    }
    if groq_used:
        result["groq_extracted"] = True
    return result


# ---------------------------------------------------------------------------
# Post-crawl visibility signal aggregators (Signals 3-5)
# GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
# ---------------------------------------------------------------------------


def _detect_social_presence(page_samples: list) -> dict:
    """Aggregate social platform links found across all crawled pages.

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        page_samples: List of crawled page dicts.

    Returns:
        Dict with platforms_detected, platforms_linked, score.
    """
    all_platforms: set = set()
    for page in page_samples:
        sigs = page.get("page_signals", {})
        for platform in sigs.get("social_platforms", []):
            all_platforms.add(platform)

    count = len(all_platforms)
    if count == 0:
        score = 0
    elif count <= 2:
        score = 40
    elif count <= 4:
        score = 70
    else:
        score = 90

    return {
        "platforms_detected": sorted(all_platforms),
        "platforms_linked": count,
        "score": score,
    }


def _detect_nap_consistency(page_samples: list) -> dict:
    """Check Name-Address-Phone consistency across crawled pages.

    Extracts phone numbers and addresses from visible_text via regex,
    then checks if values appear consistently across multiple pages.

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        page_samples: List of crawled page dicts (must have visible_text).

    Returns:
        Dict with phone_found, phone_consistent, address_found, address_consistent, score.
    """
    phones_by_page: dict = {}
    addresses_by_page: dict = {}

    for page in page_samples:
        url = page.get("url", "/")
        text = page.get("visible_text", "")
        if not text:
            continue

        phone_matches = {m.group(0).strip() for m in _PHONE_RE.finditer(text)}
        addr_matches = {m.group(0).strip() for m in _ADDRESS_RE.finditer(text)}

        if phone_matches:
            phones_by_page[url] = phone_matches
        if addr_matches:
            addresses_by_page[url] = addr_matches

    phone_found = bool(phones_by_page)
    address_found = bool(addresses_by_page)

    phone_consistent = False
    if phone_found:
        all_phones = [p for phones in phones_by_page.values() for p in phones]
        most_common = max(set(all_phones), key=all_phones.count)
        phone_consistent = all(most_common in phones for phones in phones_by_page.values())

    address_consistent = False
    if address_found:
        all_addrs = [a for addrs in addresses_by_page.values() for a in addrs]
        most_common = max(set(all_addrs), key=all_addrs.count)
        consistent_count = sum(1 for addrs in addresses_by_page.values() if most_common in addrs)
        address_consistent = consistent_count >= 2

    if phone_found and phone_consistent and address_found and address_consistent:
        score = 100
    elif (phone_found and phone_consistent) or (address_found and address_consistent):
        score = 60
    elif phone_found or address_found:
        score = 30
    else:
        score = 0

    return {
        "phone_found": phone_found,
        "phone_consistent": phone_consistent,
        "address_found": address_found,
        "address_consistent": address_consistent,
        "score": score,
    }


def _detect_conversion_readiness(page_samples: list) -> dict:
    """Detect conversion readiness signals across all crawled pages.

    Looks for forms, clickable phone links, booking/scheduling links,
    and contact page presence.

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope

    Args:
        page_samples: List of crawled page dicts.

    Returns:
        Dict with forms_detected, phone_clickable, booking_links, contact_page, score.
    """
    forms_detected = 0
    phone_clickable = False
    all_booking_urls: set = set()
    contact_page = False

    for page in page_samples:
        url = page.get("url", "/")
        sigs = page.get("page_signals", {})

        if sigs.get("has_form"):
            forms_detected += 1
        if sigs.get("has_tel_link"):
            phone_clickable = True
        all_booking_urls.update(sigs.get("booking_urls", []))

        # Contact page: URL path contains contact-related segment
        url_lower = url.lower()
        if any(kw in url_lower for kw in ("/contact", "/get-in-touch", "/reach-us", "/reach", "/talk-to")):
            contact_page = True

    booking_links = len(all_booking_urls)
    signals_present = sum([
        forms_detected > 0,
        phone_clickable,
        booking_links > 0,
        contact_page,
    ])

    if signals_present == 4:
        score = 100
    elif signals_present == 3:
        score = 75
    elif signals_present == 2:
        score = 50
    else:
        score = 25

    return {
        "forms_detected": forms_detected,
        "phone_clickable": phone_clickable,
        "booking_links": booking_links,
        "contact_page": contact_page,
        "score": score,
    }


# ---------------------------------------------------------------------------
# Structural metrics
# ---------------------------------------------------------------------------


def _compute_crawl_metrics(
    page_samples: list,
    url_depth: dict,
    inbound_links: dict,
    homepage_norm: str,
    max_depth: int,
    total_internal_links_seen: int,
    homepage_inbound_count: int,
) -> dict:
    """Compute structural metrics from BFS crawl data.

    Args:
        page_samples: List of crawled page dicts (2xx only).
        url_depth: Mapping of normalized URL → crawl depth.
        inbound_links: Mapping of normalized URL → inbound link count.
        homepage_norm: Normalized homepage URL.
        max_depth: The max_depth setting used for this crawl.
        total_internal_links_seen: Total internal link edges observed.
        homepage_inbound_count: Count of links pointing to homepage.

    Returns:
        Dict with orphan_pages, orphan_page_count, avg_word_count,
        pct_thin_pages, homepage_link_concentration, depth_distribution,
        max_depth_used.
    """
    total = len(page_samples) if page_samples else 0

    # Orphan pages: 0 inbound links, excluding homepage
    orphan_urls = []
    for page in page_samples:
        page_url = page.get("url", "/")
        # Build a normalized version for lookup — page_url is relative
        # so we match against what we tracked
        page_norm = None
        for norm_url, depth in url_depth.items():
            # Match by relative path
            parsed = urlparse(norm_url)
            rel = parsed.path or "/"
            if parsed.query:
                rel += f"?{parsed.query}"
            if rel == page_url:
                page_norm = norm_url
                break

        if page_norm and page_norm != homepage_norm:
            if inbound_links.get(page_norm, 0) == 0:
                orphan_urls.append(page_url)

    # Average word count
    word_counts = [p.get("word_count", 0) for p in page_samples]
    avg_word_count = round(sum(word_counts) / total, 1) if total > 0 else 0

    # Thin pages (< 400 words)
    thin_count = sum(1 for wc in word_counts if wc < 400)
    pct_thin_pages = round((thin_count / total) * 100, 1) if total > 0 else 0

    # Homepage link concentration
    if total_internal_links_seen > 0:
        homepage_link_concentration = round(
            (homepage_inbound_count / total_internal_links_seen) * 100, 1
        )
    else:
        homepage_link_concentration = 0

    # Depth distribution
    depth_dist = {}
    for norm_url in url_depth:
        d = str(url_depth[norm_url])
        depth_dist[d] = depth_dist.get(d, 0) + 1

    return {
        "orphan_pages": orphan_urls,
        "orphan_page_count": len(orphan_urls),
        "avg_word_count": avg_word_count,
        "pct_thin_pages": pct_thin_pages,
        "homepage_link_concentration": homepage_link_concentration,
        "depth_distribution": depth_dist,
        "max_depth_used": max_depth,
    }


# ---------------------------------------------------------------------------
# Site-level crawl (two-pass)
# ---------------------------------------------------------------------------


def scrape_site(
    start_url: str,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    delay: float = DEFAULT_DELAY,
    timeout: int = DEFAULT_TIMEOUT,
    user_agent: str = DEFAULT_USER_AGENT,
    stealth_retry: bool = False,
    render_js: bool = False,
) -> dict:
    """Crawl a site starting from start_url and produce an audit intake config.

    Multi-pass strategy:
        Pass 1   — Discover URLs from homepage, nav/footer, sitemap, robots.txt.
        Pass 1.5 — (auto) If zero links detected and JS framework markers found
                   (or render_js=True), re-fetch homepage with Playwright to
                   extract JS-rendered navigation links.
        Pass 2   — Fetch priority pages first, then remaining BFS.
        Pass 3   — (optional) Retry blocked pages with Scrapling StealthyFetcher.
        Pass 4   — (optional) CSR trap recovery: if render_js=True and the site
                   has JS framework markers with most pages returning 404, use
                   Playwright to fetch each 404 page directly. Commercial pages
                   (/about, /contact, /services) are prioritized over blog posts.
                   Pages tagged fetch_method="playwright_csr" in page_samples.

    Only 2xx HTML pages go into page_samples. Non-2xx pages are stored
    in observed_inputs.inaccessible_pages. JS-rendering and bot-blocking
    signals are detected and stored in scrape_metadata.

    Args:
        start_url: The homepage URL (e.g. "https://example.com").
        max_pages: Maximum number of pages to crawl (default 20).
        max_depth: Maximum BFS depth from homepage (default 3).
        delay: Seconds to wait between requests (default 0.5).
        timeout: Per-request timeout in seconds (default 15).
        user_agent: User-Agent header value.
        stealth_retry: If True, retry blocked pages with Scrapling StealthyFetcher.
        render_js: If True, enables both JS link extraction (Pass 1.5) and CSR
            page recovery via Playwright (Pass 4) for sites with client-side
            routing that returns 404 on direct HTTP requests.

    Returns:
        Dict matching the PENDING_AUDITS intake contract with keys:
        domain, observed_inputs, estimated_inputs, client_assumptions,
        scrape_metadata.
    """
    parsed_start = urlparse(start_url)
    if not parsed_start.scheme:
        start_url = "https://" + start_url
        parsed_start = urlparse(start_url)

    domain = parsed_start.hostname
    if domain and domain.startswith("www."):
        domain = domain[4:]

    has_ssl = parsed_start.scheme == "https"

    # Normalize start URL
    if not parsed_start.path or parsed_start.path == "":
        start_url = start_url.rstrip("/") + "/"

    session = _create_session(user_agent)

    # ------------------------------------------------------------------
    # Pass 1: Discovery — homepage + nav/footer + sitemap + robots.txt
    # ------------------------------------------------------------------
    logger.info("Pass 1: Discovering URLs for %s", domain)

    homepage_data = fetch_page(start_url, session=session, timeout=timeout)
    homepage_rendering = homepage_data.get("rendering_signals", {})

    # Collect discovered URLs from homepage links
    discovered_urls = set()
    for link in homepage_data.get("internal_links", []):
        discovered_urls.add(link)

    # Extract nav/header/footer links (most important pages).
    # Also resolve canonical start_url: if the homepage redirects (e.g.
    # non-www -> www), update start_url so all subsequent urljoin calls
    # use the canonical host.  Without this, inner-page URLs resolve to
    # the wrong host and hit 404 / TLS errors.  HEAD can return 405 on
    # some hosts, so we piggyback on this existing GET request.
    if homepage_data.get("response_code") == 200:
        try:
            hp_resp = session.get(start_url, timeout=timeout)
            # Resolve canonical host from redirect chain
            resolved_url = getattr(hp_resp, "url", None)
            if isinstance(resolved_url, str):
                parsed_resolved = urlparse(resolved_url)
                if not parsed_resolved.path or parsed_resolved.path == "":
                    resolved_url = resolved_url.rstrip("/") + "/"
                if resolved_url != start_url:
                    logger.info("Resolved start_url: %s -> %s", start_url, resolved_url)
                    start_url = resolved_url
            if hp_resp.status_code == 200 and "text/html" in hp_resp.headers.get("Content-Type", ""):
                hp_soup = BeautifulSoup(hp_resp.text, "html.parser")
                nav_links = _extract_nav_links(hp_soup, start_url, domain)
                discovered_urls.update(nav_links)
        except requests.RequestException:
            pass

    # Fetch sitemap URLs
    sitemap_urls_found = []
    # Check robots.txt for Sitemap: directives
    robot_sitemaps = _fetch_robots_txt(session, start_url, timeout)
    for sm_url in robot_sitemaps:
        sitemap_urls_found.extend(
            _fetch_sitemap_urls(session, sm_url, domain, timeout)
        )

    # Also try default /sitemap.xml
    default_sitemap = urljoin(start_url, "/sitemap.xml")
    if default_sitemap not in robot_sitemaps:
        sitemap_urls_found.extend(
            _fetch_sitemap_urls(session, default_sitemap, domain, timeout)
        )

    discovered_urls.update(sitemap_urls_found)
    logger.info("Pass 1 complete: %d URLs discovered", len(discovered_urls))

    # ------------------------------------------------------------------
    # Pass 1.5: JS-rendered link extraction (SPA fallback)
    # ------------------------------------------------------------------
    js_rendering_used = False
    js_links_extracted = 0
    homepage_links = homepage_data.get("internal_links", [])
    js_detected = homepage_rendering.get("has_js_framework_markers", False)

    need_js = (
        (len(discovered_urls) == 0)
        or (len(homepage_links) == 0 and (render_js or js_detected))
    )

    if need_js:
        logger.info(
            "Pass 1.5: Zero links + JS framework detected — "
            "attempting Playwright rendering on homepage"
        )
        js_links = _extract_links_with_playwright(start_url, domain)
        if js_links:
            discovered_urls.update(js_links)
            homepage_data["internal_links"] = js_links
            homepage_data["internal_link_count"] = len(js_links)
            js_rendering_used = True
            js_links_extracted = len(js_links)
            logger.info(
                "Pass 1.5 complete: Playwright extracted %d links from homepage",
                len(js_links),
            )
        else:
            logger.info("Pass 1.5: Playwright returned no additional links")

    # ------------------------------------------------------------------
    # Pass 2: Depth-aware BFS — priority pages first, then BFS by depth
    # ------------------------------------------------------------------
    logger.info("Pass 2: Fetching pages (max %d, max depth %d)", max_pages, max_depth)

    # Build prioritized queue (homepage already fetched)
    priority_urls = _prioritize_urls(list(discovered_urls), start_url)

    visited = set()
    homepage_norm = _normalize_crawl_url(start_url)
    visited.add(homepage_norm)

    # Depth tracking: normalized URL → BFS depth from homepage
    url_depth = {homepage_norm: 0}

    # Inbound link tracking: normalized URL → count of pages linking to it
    inbound_links = {}
    total_internal_links_seen = 0
    homepage_inbound_count = 0

    # Track inbound links from homepage's internal links
    for link in homepage_data.get("internal_links", []):
        link_norm = _normalize_crawl_url(link)
        inbound_links[link_norm] = inbound_links.get(link_norm, 0) + 1
        total_internal_links_seen += 1
        if link_norm == homepage_norm:
            homepage_inbound_count += 1

    page_samples = []
    inaccessible_pages = []
    blocked_pages = []
    any_viewport = False
    all_rendering_signals = {}
    scraper_limitations = []

    # Process homepage first
    hp_code = homepage_data.get("response_code", 0)
    hp_blocked = homepage_data.get("blocked_reason")

    if homepage_data.get("has_viewport"):
        any_viewport = True

    if hp_blocked:
        record = BlockedPageRecord(
            url=homepage_data["url"],
            blocked_reason=hp_blocked,
            status_code=hp_code,
            fetcher_used="requests",
            signature_snippet=homepage_data.get("blocked_snippet", ""),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        blocked_pages.append(record)
        logger.warning("[scrape] BLOCKED: %s — %s", start_url, hp_blocked.value)
    elif 200 <= hp_code < 300:
        sample = {k: v for k, v in homepage_data.items()
                  if k not in ("error", "has_viewport",
                               "rendering_signals", "blocked_reason", "blocked_snippet")}
        page_samples.append(sample)
    elif hp_code > 0:
        inaccessible_pages.append({
            "url": homepage_data["url"],
            "response_code": hp_code,
            "error": homepage_data.get("error", ""),
        })

    if homepage_rendering:
        all_rendering_signals["homepage"] = homepage_rendering

    # Seed BFS queue: priority URLs at depth 1 first, then BFS discoveries
    bfs_queue = deque()
    for url in priority_urls:
        norm = _normalize_crawl_url(url)
        if norm not in visited:
            bfs_queue.append((url, 1))
            if norm not in url_depth:
                url_depth[norm] = 1

    while bfs_queue and len(page_samples) < max_pages:
        url, depth = bfs_queue.popleft()

        norm = _normalize_crawl_url(url)
        if norm in visited:
            continue
        visited.add(norm)

        # Enforce max_depth
        if depth > max_depth:
            continue

        # Polite delay
        time.sleep(delay)

        logger.info("Scraping [%d/%d] depth=%d: %s", len(page_samples) + 1, max_pages, depth, url)
        page_data = fetch_page(
            url, session=session, timeout=timeout, referer=start_url,
        )

        code = page_data.get("response_code", 0)

        if page_data.get("has_viewport"):
            any_viewport = True

        # Collect rendering signals
        pg_signals = page_data.get("rendering_signals", {})
        if pg_signals and pg_signals.get("has_js_framework_markers"):
            all_rendering_signals[page_data["url"]] = pg_signals

        # Track inbound links and enqueue newly discovered URLs
        child_depth = depth + 1
        for link in page_data.get("internal_links", []):
            link_norm = _normalize_crawl_url(link)
            inbound_links[link_norm] = inbound_links.get(link_norm, 0) + 1
            total_internal_links_seen += 1
            if link_norm == homepage_norm:
                homepage_inbound_count += 1
            if link_norm not in visited and child_depth <= max_depth:
                if link_norm not in url_depth:
                    url_depth[link_norm] = child_depth
                bfs_queue.append((link, child_depth))

        # Check for blocked page
        pg_blocked = page_data.get("blocked_reason")
        if pg_blocked:
            record = BlockedPageRecord(
                url=page_data["url"],
                blocked_reason=pg_blocked,
                status_code=code,
                fetcher_used="requests",
                signature_snippet=page_data.get("blocked_snippet", ""),
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            blocked_pages.append(record)
            logger.warning("[scrape] BLOCKED: %s — %s", url, pg_blocked.value)
        elif 200 <= code < 300:
            sample = {k: v for k, v in page_data.items()
                      if k not in ("error", "has_viewport",
                                   "rendering_signals", "blocked_reason", "blocked_snippet")}
            page_samples.append(sample)
        elif code > 0:
            inaccessible_pages.append({
                "url": page_data["url"],
                "response_code": code,
                "error": page_data.get("error", ""),
            })
        else:
            # Network error (code == 0)
            inaccessible_pages.append({
                "url": page_data["url"],
                "response_code": 0,
                "error": page_data.get("error", "Connection failed"),
            })

    # ------------------------------------------------------------------
    # Pass 3 (optional): Stealth retry of blocked pages
    # ------------------------------------------------------------------
    stealth_stats = {}
    if stealth_retry and blocked_pages:
        from engine.intake.stealth_fetcher import (
            is_scrapling_available,
            retry_blocked_pages,
        )

        if is_scrapling_available():
            logger.info(
                "Pass 3: Retrying %d blocked page(s) with stealth fetcher",
                len(blocked_pages),
            )
            retry_result = retry_blocked_pages(
                blocked_records=[bp.to_dict() for bp in blocked_pages],
                base_url=start_url,
                timeout=60,
                delay=1.0,
            )

            # Merge resolved pages into page_samples
            for page_data in retry_result["resolved"]:
                if page_data.get("has_viewport"):
                    any_viewport = True
                sample = {k: v for k, v in page_data.items()
                          if k not in ("error", "has_viewport",
                                       "rendering_signals", "blocked_reason",
                                       "blocked_snippet", "fetcher_used")}
                page_samples.append(sample)

            # Replace blocked_pages with only still-blocked
            blocked_pages = [
                BlockedPageRecord(
                    url=sb["url"],
                    blocked_reason=BlockedReason(sb["blocked_reason"]),
                    status_code=sb["status_code"],
                    fetcher_used=sb["fetcher_used"],
                    signature_snippet=sb.get("signature_snippet", ""),
                    timestamp=sb["timestamp"],
                )
                for sb in retry_result["still_blocked"]
            ]

            stealth_stats = retry_result["stats"]

            resolved_count = len(retry_result["resolved"])
            still_count = len(retry_result["still_blocked"])
            logger.info(
                "Pass 3 complete: %d resolved, %d still blocked",
                resolved_count, still_count,
            )
        else:
            logger.warning(
                "stealth_retry=True but scrapling not installed. "
                "Install with: pip install 'scrapling[fetchers]' && scrapling install"
            )

    # ------------------------------------------------------------------
    # Pass 4 (optional): CSR page recovery via Playwright
    # Detects the "CSR trap" — JS framework on homepage, 404s everywhere
    # else — and attempts to fetch each 404 page with a real browser.
    # ------------------------------------------------------------------
    csr_trap_detected = False
    csr_pass_enabled = False
    csr_pages_attempted = 0
    csr_pages_resolved = 0

    if render_js:
        csr_trap_detected = _detect_csr_trap(
            homepage_rendering=homepage_rendering,
            homepage_code=hp_code,
            inaccessible_pages=inaccessible_pages,
        )

    if csr_trap_detected and is_playwright_available():
        csr_pass_enabled = True
        csr_candidates = [
            p for p in inaccessible_pages if p.get("response_code") == 404
        ]
        still_inaccessible = [
            p for p in inaccessible_pages if p.get("response_code") != 404
        ]

        # Sort: commercial pages first, blog posts last (reuse priority logic)
        csr_full_urls = [urljoin(start_url, p["url"]) for p in csr_candidates]
        csr_prioritized = _prioritize_urls(csr_full_urls, start_url)
        csr_url_to_page = {urljoin(start_url, p["url"]): p for p in csr_candidates}
        csr_sorted = [
            csr_url_to_page[u] for u in csr_prioritized if u in csr_url_to_page
        ]

        logger.info(
            "Pass 4: CSR trap detected — attempting Playwright for %d 404 page(s)",
            len(csr_sorted),
        )

        for page_info in csr_sorted:
            if len(page_samples) >= max_pages:
                still_inaccessible.append(page_info)
                continue

            csr_pages_attempted += 1
            full_url = urljoin(start_url, page_info["url"])
            time.sleep(delay)
            logger.info("[scrape CSR] Fetching: %s", full_url)
            page_data = _fetch_page_with_playwright(full_url, domain)

            if page_data and page_data.get("word_count", 0) > 0:
                sample = {
                    k: v for k, v in page_data.items()
                    if k not in ("error", "has_viewport", "rendering_signals",
                                 "blocked_reason", "blocked_snippet")
                }
                if page_data.get("has_viewport"):
                    any_viewport = True
                page_samples.append(sample)
                csr_pages_resolved += 1
                logger.info(
                    "[scrape CSR] Resolved: %s (%d words)",
                    page_info["url"], page_data["word_count"],
                )
            else:
                still_inaccessible.append(page_info)
                logger.info("[scrape CSR] No content recovered: %s", page_info["url"])

        inaccessible_pages = still_inaccessible
        logger.info(
            "Pass 4 complete: %d/%d CSR pages resolved",
            csr_pages_resolved, csr_pages_attempted,
        )
    elif csr_trap_detected:
        logger.warning(
            "CSR trap detected but Playwright not available. "
            "Install with: pip install playwright && playwright install chromium"
        )

    # ------------------------------------------------------------------
    # Detect bot-blocking / JS-rendering patterns
    # ------------------------------------------------------------------
    possible_bot_blocking = False
    possible_js_rendering = False

    # Also flag bot-blocking if classifier found blocked pages
    if blocked_pages:
        possible_bot_blocking = True
        reason_counts = {}
        for bp in blocked_pages:
            rv = bp.blocked_reason.value
            reason_counts[rv] = reason_counts.get(rv, 0) + 1
        reason_summary = ", ".join(f"{r}: {c}" for r, c in sorted(reason_counts.items()))
        scraper_limitations.append(
            f"{len(blocked_pages)} page(s) blocked ({reason_summary})."
        )
        logger.info(
            "[scrape-audit] Blocked pages: %d (%s)", len(blocked_pages), reason_summary,
        )

    total_fetched = len(page_samples) + len(inaccessible_pages) + len(blocked_pages)
    if total_fetched > 1 and hp_code == 200:
        error_ratio = (len(inaccessible_pages) + len(blocked_pages)) / total_fetched
        if error_ratio > 0.5:
            possible_bot_blocking = True
            scraper_limitations.append(
                f"High error ratio ({len(inaccessible_pages)}/{total_fetched} pages "
                f"returned non-2xx). Possible bot-blocking detected."
            )

    # Check for JS framework markers across pages
    if any(s.get("has_js_framework_markers") for s in all_rendering_signals.values()):
        possible_js_rendering = True
        frameworks = set()
        for s in all_rendering_signals.values():
            frameworks.update(s.get("framework_markers_found", []))
        scraper_limitations.append(
            f"JS framework markers detected ({', '.join(sorted(frameworks))}). "
            f"Some content may require a JS-capable renderer for accurate extraction."
        )

    # Check noscript warnings
    if any(s.get("has_noscript_warning") for s in all_rendering_signals.values()):
        scraper_limitations.append(
            "Pages contain <noscript> warnings — content may be JS-dependent."
        )

    # ------------------------------------------------------------------
    # Compute structural crawl metrics
    # ------------------------------------------------------------------
    crawl_metrics = _compute_crawl_metrics(
        page_samples=page_samples,
        url_depth=url_depth,
        inbound_links=inbound_links,
        homepage_norm=homepage_norm,
        max_depth=max_depth,
        total_internal_links_seen=total_internal_links_seen,
        homepage_inbound_count=homepage_inbound_count,
    )

    # ------------------------------------------------------------------
    # Post-crawl visibility signal analysis (Signals 3-5)
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    # ------------------------------------------------------------------
    social_presence = _detect_social_presence(page_samples)
    nap_consistency = _detect_nap_consistency(page_samples)
    conversion_readiness = _detect_conversion_readiness(page_samples)
    logger.info(
        "[scrape] Visibility signals — social: %d platforms, NAP score: %d, conversion score: %d",
        social_presence["platforms_linked"],
        nap_consistency["score"],
        conversion_readiness["score"],
    )

    # ------------------------------------------------------------------
    # Build output matching PENDING_AUDITS contract
    # ------------------------------------------------------------------
    result = {
        "domain": domain,
        "observed_inputs": {
            "has_ssl": has_ssl,
            "mobile_friendly": any_viewport,
            "pages_analyzed": len(page_samples),
            "crawl_source": "automated_scraper",
            "page_samples": page_samples,
            "inaccessible_pages": inaccessible_pages,
        },
        "estimated_inputs": {
            "estimated_monthly_traffic": 0,
            "traffic_source": "assumed",
        },
        "client_assumptions": {
            "known_constraints": [],
            "intake_notes": (
                f"Automated scrape of {domain} on "
                f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
            ),
        },
        "scrape_metadata": {
            "start_url": start_url,
            "pages_found": len(visited),
            "pages_scraped": len(page_samples),
            "inaccessible_count": len(inaccessible_pages),
            "max_pages": max_pages,
            "max_depth": max_depth,
            "delay_seconds": delay,
            "user_agent": user_agent,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "possible_bot_blocking": possible_bot_blocking,
            "possible_js_rendering": possible_js_rendering,
            "rendering_signals": all_rendering_signals,
            "scraper_limitations": scraper_limitations,
            "blocked_pages": [bp.to_dict() for bp in blocked_pages],
            "blocked_count": len(blocked_pages),
            "stealth_retry_enabled": stealth_retry,
            "stealth_retry_stats": stealth_stats,
            "js_rendering_used": js_rendering_used,
            "js_links_extracted": js_links_extracted,
            "csr_trap_detected": csr_trap_detected,
            "csr_pass_enabled": csr_pass_enabled,
            "csr_pages_attempted": csr_pages_attempted,
            "csr_pages_resolved": csr_pages_resolved,
            "crawl_metrics": crawl_metrics,
        },
        # Signal 3: Social Presence (from crawl external links)
        # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
        "social_presence": social_presence,
        # Signal 4: NAP Consistency (from visible_text regex)
        "nap_consistency": nap_consistency,
        # Signal 5: Conversion Readiness (from crawl signals)
        "conversion_readiness": conversion_readiness,
    }

    return result
