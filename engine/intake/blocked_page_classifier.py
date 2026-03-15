"""
blocked_page_classifier.py

Deterministic classifier for blocked/challenged HTTP responses.

Takes a response's status code, headers, and body text and returns
the most specific BlockedReason explaining why the page was blocked.

Priority order (most specific first):
    1. Body content signatures (Cloudflare Turnstile > Cloudflare Challenge >
       reCAPTCHA > hCAPTCHA > Generic CAPTCHA > WAF)
    2. Status code + header combinations (429, 403+CF, 503+CF, etc.)
    3. JS-required detection (200 with empty body + noscript/framework markers)
    4. NOT_BLOCKED (default)

No I/O. No LLM. Deterministic.
"""

import re
from enum import Enum

# JS framework markers (shared with site_scraper)
_JS_FRAMEWORK_MARKERS = (
    "__NEXT_DATA__",
    "window.__NUXT__",
    "__NUXT__",
    "data-reactroot",
    'id="root"',
    'id="app"',
    'id="__next"',
    "window.__INITIAL_STATE__",
)


class BlockedReason(Enum):
    """Classification of why a page fetch was blocked."""

    cloudflare_turnstile = "cloudflare_turnstile"
    cloudflare_challenge = "cloudflare_challenge"
    recaptcha = "recaptcha"
    hcaptcha = "hcaptcha"
    generic_captcha = "generic_captcha"
    bot_detection_403 = "bot_detection_403"
    bot_detection_503 = "bot_detection_503"
    rate_limited_429 = "rate_limited_429"
    js_required = "js_required"
    waf_blocked = "waf_blocked"
    not_blocked = "not_blocked"


# ---------------------------------------------------------------------------
# Body-content signature patterns (checked in priority order)
# ---------------------------------------------------------------------------

# Each entry: (BlockedReason, list-of-lowercase-markers)
_BODY_SIGNATURES = [
    # Most specific first
    (BlockedReason.cloudflare_turnstile, [
        "cf-turnstile",
        "challenges.cloudflare.com/turnstile",
    ]),
    (BlockedReason.cloudflare_challenge, [
        "just a moment",
        "checking your browser",
        "cf-please-wait",
        "challenges.cloudflare.com",
        "cf-browser-verification",
        "_cf_chl_opt",
    ]),
    (BlockedReason.recaptcha, [
        "g-recaptcha",
        "www.google.com/recaptcha",
        "grecaptcha",
    ]),
    (BlockedReason.hcaptcha, [
        "h-captcha",
        "hcaptcha.com",
        "hcaptcha",
    ]),
    (BlockedReason.generic_captcha, [
        "verify you are human",
        "are you a robot",
        "complete the security check",
        "prove you are not a robot",
        "bot verification",
    ]),
]


def _get_header_value(headers: dict, key: str) -> str:
    """Case-insensitive header lookup."""
    key_lower = key.lower()
    for k, v in headers.items():
        if k.lower() == key_lower:
            return str(v).lower()
    return ""


def _is_cloudflare(headers: dict) -> bool:
    """Check if response comes from Cloudflare."""
    if _get_header_value(headers, "cf-ray"):
        return True
    if "cloudflare" in _get_header_value(headers, "server"):
        return True
    if _get_header_value(headers, "cf-mitigated"):
        return True
    return False


def _count_visible_words(body_text: str) -> int:
    """Rough word count of visible text (strips HTML tags)."""
    if not body_text:
        return 0
    # Remove all HTML tags
    text = re.sub(r"<[^>]+>", " ", body_text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return len(text.split()) if text else 0


def _has_noscript_content(body_text: str) -> bool:
    """Check if <noscript> tags contain meaningful content."""
    if not body_text:
        return False
    matches = re.findall(r"<noscript[^>]*>(.*?)</noscript>", body_text, re.DOTALL | re.IGNORECASE)
    for content in matches:
        text = re.sub(r"<[^>]+>", " ", content).strip()
        if len(text) > 20:
            return True
    return False


def _has_js_framework_markers(body_text: str) -> bool:
    """Check for JS framework markers in the body."""
    for marker in _JS_FRAMEWORK_MARKERS:
        if marker in body_text:
            return True
    return False


def classify_response(status_code: int, headers: dict, body_text: str) -> BlockedReason:
    """Classify why an HTTP response represents a blocked page.

    Checks body content signatures first (most specific wins), then
    falls back to status code + header heuristics.

    Args:
        status_code: HTTP response status code.
        headers: Response headers as a dict.
        body_text: Raw HTML body text.

    Returns:
        The most specific BlockedReason, or NOT_BLOCKED if the page
        appears to be a normal response.
    """
    body_lower = body_text.lower() if body_text else ""

    # --- Phase 1: Body content signatures (most specific first) ---
    for reason, markers in _BODY_SIGNATURES:
        for marker in markers:
            if marker in body_lower:
                return reason

    # WAF check: "access denied" with 403
    if status_code == 403 and "access denied" in body_lower:
        return BlockedReason.waf_blocked

    # --- Phase 2: Status code + header heuristics ---
    if status_code == 429:
        return BlockedReason.rate_limited_429

    if status_code == 403:
        return BlockedReason.bot_detection_403

    if status_code == 503:
        if _is_cloudflare(headers):
            return BlockedReason.cloudflare_challenge
        return BlockedReason.bot_detection_503

    # --- Phase 3: JS-required detection (200 responses only) ---
    if 200 <= status_code < 300:
        word_count = _count_visible_words(body_text)
        if word_count < 50:
            if _has_noscript_content(body_text) and _has_js_framework_markers(body_text):
                return BlockedReason.js_required

    # --- Default ---
    return BlockedReason.not_blocked


def extract_signature_snippet(body_text: str, reason: BlockedReason) -> str:
    """Extract a short snippet showing why the page was classified as blocked.

    Returns the first 200 characters around the matching signature,
    or an empty string for NOT_BLOCKED.

    Args:
        body_text: Raw HTML body text.
        reason: The classified BlockedReason.

    Returns:
        A string of at most 200 characters showing the relevant content.
    """
    if reason == BlockedReason.not_blocked:
        return ""

    body_lower = body_text.lower() if body_text else ""

    # Find which marker matched
    markers_to_check = []

    for r, markers in _BODY_SIGNATURES:
        if r == reason:
            markers_to_check = markers
            break

    # Status-code-based reasons: look for generic indicators
    if not markers_to_check:
        status_markers = {
            BlockedReason.waf_blocked: ["access denied"],
            BlockedReason.rate_limited_429: ["rate limit", "too many requests", "retry-after"],
            BlockedReason.bot_detection_403: ["forbidden", "access denied", "blocked"],
            BlockedReason.bot_detection_503: ["service unavailable", "temporarily unavailable"],
            BlockedReason.cloudflare_challenge: ["cloudflare", "cf-"],
            BlockedReason.js_required: ["noscript", "enable javascript"],
        }
        markers_to_check = status_markers.get(reason, [])

    for marker in markers_to_check:
        idx = body_lower.find(marker)
        if idx >= 0:
            # Grab context around the match
            start = max(0, idx - 40)
            end = min(len(body_text), idx + 160)
            return body_text[start:end].strip()

    # Fallback: first 200 chars of body
    if body_text:
        return body_text[:200].strip()
    return ""
