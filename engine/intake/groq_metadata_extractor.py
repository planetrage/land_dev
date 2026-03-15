"""
groq_metadata_extractor.py

LLM-powered metadata extraction fallback for pages where deterministic
HTML parsing fails (JS-rendered content, non-standard markup).

Uses Groq (Llama 3.1) for fast, cheap extraction from raw HTML.
Called only when title, meta description, or H1 are all empty after
BeautifulSoup parsing — never as a first pass.

Environment variables:
    GROQ_API_KEY: Required for extraction to run.

Design:
    - Graceful skip: no API key or any failure = returns None
    - Truncates HTML to avoid token limits (first 6000 chars)
    - Returns structured dict or None
    - Never raises exceptions to callers
"""

import json
import logging
import os
import re

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Extract SEO metadata from this HTML. The page may use JavaScript rendering or non-standard markup, so look carefully for content clues.

Return a JSON object with exactly these keys:
{{
  "title": "The page title (from <title>, og:title, or best guess from headings)",
  "meta_description": "Meta description (from meta name=description, og:description, or first meaningful paragraph)",
  "h1": "The main H1 heading text (or the most prominent heading if H1 is missing)",
  "h2s": ["List of H2 headings found"],
  "word_count_estimate": 0
}}

Rules:
- Extract what IS present. Return empty string "" for fields truly not found.
- For word_count_estimate, estimate visible text words (exclude scripts/styles).
- Return ONLY the JSON object. No markdown fences, no explanation.

HTML (truncated):
{html}"""

# Truncate HTML sent to Groq to stay well within token limits
MAX_HTML_CHARS = 6000

# Model for metadata extraction — Llama 3.1 8B is fast and cheap
GROQ_EXTRACTION_MODEL = "llama-3.1-8b-instant"


def _get_groq_api_key() -> str | None:
    """Read GROQ_API_KEY from environment."""
    return os.environ.get("GROQ_API_KEY", "").strip() or None


def _truncate_html(html: str) -> str:
    """Truncate HTML for LLM consumption.

    Keeps <head> content (metadata-rich) and beginning of <body>.
    """
    if len(html) <= MAX_HTML_CHARS:
        return html

    # Try to keep head + beginning of body
    head_end = html.lower().find("</head>")
    if head_end != -1 and head_end < MAX_HTML_CHARS:
        head_portion = html[: head_end + 7]
        remaining = MAX_HTML_CHARS - len(head_portion)
        body_start = html.lower().find("<body", head_end)
        if body_start != -1 and remaining > 200:
            body_portion = html[body_start : body_start + remaining]
            return head_portion + "\n" + body_portion

    return html[:MAX_HTML_CHARS]


def _extract_json_from_response(text: str) -> dict | None:
    """Extract JSON object from LLM response text."""
    text = text.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    return None


def _create_groq_provider(api_key: str):
    """Create a GroqProvider instance for metadata extraction.

    Returns:
        GroqProvider instance, or None if import fails.
    """
    try:
        from engine.llm.groq_provider import GroqProvider
        return GroqProvider(
            api_key=api_key,
            model=GROQ_EXTRACTION_MODEL,
            temperature=0.1,
            max_tokens=800,
        )
    except Exception as e:
        logger.warning("[Groq extractor] Could not create provider: %s", e)
        return None


def extract_metadata_with_groq(html: str, url: str = "") -> dict | None:
    """Extract page metadata from raw HTML using Groq LLM.

    Called as a fallback when deterministic parsing yields empty
    title, meta description, and H1.

    Args:
        html: Raw HTML string of the page.
        url: Page URL (for logging only).

    Returns:
        Dict with title, meta_description, h1, h2s, word_count_estimate
        keys, or None on any failure.
    """
    api_key = _get_groq_api_key()
    if not api_key:
        return None

    if not html or not html.strip():
        return None

    provider = _create_groq_provider(api_key)
    if not provider:
        return None

    truncated = _truncate_html(html)
    prompt = EXTRACTION_PROMPT.format(html=truncated)

    try:
        response = provider.generate(prompt)
    except Exception as e:
        logger.warning("[Groq extractor] LLM call failed for %s: %s", url, e)
        return None

    parsed = _extract_json_from_response(response)
    if not parsed:
        logger.warning("[Groq extractor] Could not parse JSON for %s", url)
        return None

    # Normalize fields
    result = {
        "title": str(parsed.get("title", "")).strip(),
        "meta_description": str(parsed.get("meta_description", "")).strip(),
        "h1": str(parsed.get("h1", "")).strip(),
        "h2s": [],
        "word_count_estimate": 0,
    }

    h2s = parsed.get("h2s", [])
    if isinstance(h2s, list):
        result["h2s"] = [str(h).strip() for h in h2s if str(h).strip()]

    wc = parsed.get("word_count_estimate", 0)
    if isinstance(wc, (int, float)):
        result["word_count_estimate"] = max(0, int(wc))

    logger.info(
        "[Groq extractor] Extracted metadata for %s: title=%r, h1=%r",
        url, result["title"][:50], result["h1"][:50],
    )

    return result
