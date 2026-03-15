"""
Business Profile Generator — one LLM call to understand what a business does.

Runs early in the pipeline (after scrape, before analysis workers) to produce
a structured business profile from crawl data.  The profile answers "what does
this business actually do?" — a semantic question that the deterministic
domain_profile_classifier was never designed to answer.

The domain_profile_classifier continues to handle structural classification
(ecommerce vs local_service vs SaaS).  This module handles the semantic layer.

Design:
    - Single LLM call, ~1000 tokens in / ~200 tokens out
    - Uses get_audit_model() for accuracy (feeds Perplexity, C2, gatekeeper)
    - Graceful failure: returns None on any error (pipeline continues without)
    - Prompt explicitly says "do NOT infer from the domain name"
"""

import json
import logging
import re

from engine.llm.model_policy import get_audit_model, get_model_info
from engine._retry import llm_retry

logger = logging.getLogger(__name__)


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors."""
    return llm.generate(prompt, **kwargs)


def _build_crawl_summary(page_samples: list, domain: str,
                         max_pages: int = 15,
                         text_limit: int = 200) -> str:
    """Condense crawl data into a compact text block for the LLM prompt.

    Includes URL, title, H1, and first ~200 words of visible text per page.
    Caps at max_pages to keep the prompt under ~1000 tokens.

    Args:
        page_samples: List of page dicts from the scraper.
        domain: The domain being audited.
        max_pages: Maximum pages to include in the summary.
        text_limit: Max words of visible_text per page.

    Returns:
        Formatted string summarizing the crawl data.
    """
    lines = [f"Crawl data for {domain} ({len(page_samples)} pages scraped):"]
    lines.append("")

    for i, page in enumerate(page_samples[:max_pages]):
        if not isinstance(page, dict):
            continue

        url = page.get("url", "/")
        title = page.get("title", "").strip()
        h1 = page.get("h1_text", "").strip()
        word_count = page.get("word_count", 0)

        # First N words of visible text
        visible = page.get("visible_text", "")
        if visible:
            words = visible.split()[:text_limit]
            snippet = " ".join(words)
            if len(words) == text_limit:
                snippet += "..."
        else:
            snippet = ""

        lines.append(f"Page {i + 1}: {url}")
        if title:
            lines.append(f"  Title: {title}")
        if h1:
            lines.append(f"  H1: {h1}")
        lines.append(f"  Words: {word_count}")
        if snippet:
            lines.append(f"  Content: {snippet}")
        lines.append("")

    return "\n".join(lines)


_PROFILE_PROMPT = """Based on the crawl data below, describe what this business does.

RULES:
- Be specific about what they SELL, who they SERVE, and what SERVICES they offer.
- Do NOT infer from the domain name — only use the actual page content.
- If you cannot determine something with confidence, say "Not determinable".
- Return ONLY valid JSON matching the schema below. No markdown fences.

{crawl_summary}

Return this exact JSON structure:
{{
  "business_name": "The business name as it appears on the site",
  "business_type": "One sentence: what kind of business this is",
  "products": ["specific product 1", "specific product 2"],
  "services": ["specific service 1", "specific service 2"],
  "target_audience": "Who they serve (residential, B2B, etc.)",
  "geography": "Service area if determinable, else 'Not determinable'",
  "summary": "2-3 sentence description of what this business does, what it sells, and who it serves."
}}"""


def _extract_json(text: str) -> dict | None:
    """Extract a JSON object from LLM response text."""
    text = text.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    # Find embedded JSON
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    return None


def _validate_profile(profile: dict) -> dict:
    """Ensure all required fields exist with correct types."""
    required_strings = ["business_name", "business_type", "target_audience",
                        "geography", "summary"]
    required_lists = ["products", "services"]

    for field in required_strings:
        if not isinstance(profile.get(field), str):
            profile[field] = profile.get(field, "") or ""

    for field in required_lists:
        val = profile.get(field)
        if not isinstance(val, list):
            profile[field] = []
        else:
            profile[field] = [str(item) for item in val if item]

    return profile


def generate_business_profile(
    page_samples: list,
    domain: str,
    llm=None,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> dict | None:
    """Generate a structured business profile from crawl data via one LLM call.

    Args:
        page_samples: List of page sample dicts from the scraper.
        domain: The domain being profiled.
        llm: Optional pre-configured LLM provider. If None, uses get_audit_model().
        provider_override: Override LLM provider.
        model_override: Override LLM model.

    Returns:
        Dict with business_name, business_type, products, services,
        target_audience, geography, summary — or None on failure.
    """
    if not page_samples:
        logger.info("[BusinessProfile] No page samples — skipping")
        return None

    if llm is None:
        llm = get_audit_model(
            provider_override=provider_override,
            model_override=model_override,
        )

    info = get_model_info(llm)

    crawl_summary = _build_crawl_summary(page_samples, domain)
    prompt = _PROFILE_PROMPT.format(crawl_summary=crawl_summary)

    try:
        response = _call_llm(llm, prompt)
    except Exception as e:
        logger.warning(f"[BusinessProfile] LLM call failed: {type(e).__name__}: {e}")
        return None

    parsed = _extract_json(response)
    if not parsed:
        logger.warning("[BusinessProfile] Could not parse JSON from LLM response")
        return None

    profile = _validate_profile(parsed)
    profile["model"] = info.get("model_used", "unknown")
    profile["provider"] = info.get("provider_used", "unknown")

    logger.info(f"[BusinessProfile] Generated for {domain}: {profile.get('business_type', '?')}")
    return profile
