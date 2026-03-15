"""
perplexity_client.py

Thin wrapper over the Perplexity Sonar API for competitive intelligence.

Uses the OpenAI-compatible chat completions endpoint with Perplexity models.
Returns structured competitive context or None on any failure.

Environment variables:
    PERPLEXITY_API_KEY: API key for Perplexity (required)
    PERPLEXITY_MODEL: Model to use. Default: "sonar"

Design:
    - Graceful failure: returns None on missing key, network error, parse error
    - Zero LLM calls within AutomationOS — the Perplexity call IS the LLM call
    - Citations are extracted from the response and attached to each competitor
    - Never raises exceptions to callers
"""

import json
import logging
import os
import re

import requests

from engine._retry import http_retry

logger = logging.getLogger(__name__)


def _get_api_key() -> str | None:
    """Read PERPLEXITY_API_KEY from environment."""
    return os.environ.get("PERPLEXITY_API_KEY", "").strip() or None


def _get_model() -> str:
    """Read PERPLEXITY_MODEL from environment with default."""
    return os.environ.get("PERPLEXITY_MODEL", "sonar").strip()


PERPLEXITY_API_URL = "https://api.perplexity.ai/chat/completions"


def _build_query(domain: str, constraint_type: str,
                 constraint_statement: str,
                 business_description: str = "") -> str:
    """Build the competitive intelligence query for Perplexity.

    Args:
        domain: The domain being audited.
        constraint_type: C1 constraint type (content, technical, etc.).
        constraint_statement: C1 constraint statement in business terms.
        business_description: Classified business type from crawl data
            (e.g., "e-commerce site selling used hot tubs"). Prevents
            Perplexity from inferring the wrong vertical from the domain name.

    Returns:
        Query string for the Perplexity system/user prompt.
    """
    business_context = ""
    if business_description:
        business_context = (
            f"\n\nBUSINESS CONTEXT: {business_description}. "
            f"Search for competitors in this specific market.\n"
        )

    return (
        f"For the website {domain}, which has an SEO constraint in the "
        f"'{constraint_type}' category: \"{constraint_statement}\""
        f"{business_context}\n\n"
        f"Provide competitive intelligence:\n"
        f"1. Name 3-5 competitors that rank for similar keywords or serve "
        f"the same market. For each, state what they do better in terms of "
        f"the identified constraint.\n"
        f"2. Describe the SERP feature landscape for this market — which "
        f"features appear (featured snippets, local packs, knowledge panels, "
        f"people also ask) and who owns them.\n"
        f"3. Provide industry benchmarks relevant to the constraint "
        f"(e.g., typical word counts, page speed, content depth) with "
        f"citations.\n\n"
        f"Return a JSON object with these exact keys:\n"
        f'{{\n'
        f'  "competitors": [\n'
        f'    {{"name": "domain.com", "advantage": "what they do better", '
        f'"source": "citation URL"}}\n'
        f'  ],\n'
        f'  "serp_features": [\n'
        f'    {{"feature": "Featured Snippet", "owner": "domain.com", '
        f'"your_status": "Not present"}}\n'
        f'  ],\n'
        f'  "industry_benchmarks": [\n'
        f'    {{"metric": "Average word count", "value": "1200 words", '
        f'"context": "for service pages in this vertical", '
        f'"source": "citation URL"}}\n'
        f'  ]\n'
        f'}}\n\n'
        f"Return ONLY the JSON object. No markdown fences."
    )


def _extract_json_from_response(text: str) -> dict | None:
    """Extract JSON object from Perplexity response text.

    Handles raw JSON, markdown-fenced JSON, and embedded JSON.
    """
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


def _attach_citations(parsed: dict, citations: list) -> dict:
    """Attach Perplexity citation URLs to competitor/benchmark entries.

    Perplexity returns citations as a list of URLs. References in the
    response text use [1], [2] etc. We attach citation URLs to entries
    that reference them by index.

    Args:
        parsed: The parsed JSON response.
        citations: List of citation URL strings from Perplexity.

    Returns:
        The parsed dict with citation URLs attached where possible.
    """
    if not citations or not isinstance(citations, list):
        return parsed

    # Enrich competitors
    for comp in parsed.get("competitors", []):
        if isinstance(comp, dict):
            source = comp.get("source", "")
            if not source or source.startswith("["):
                # Try to resolve citation index like "[1]"
                match = re.search(r"\[(\d+)\]", str(source))
                if match:
                    idx = int(match.group(1)) - 1  # 1-indexed
                    if 0 <= idx < len(citations):
                        comp["source"] = citations[idx]

    # Enrich benchmarks
    for bench in parsed.get("industry_benchmarks", []):
        if isinstance(bench, dict):
            source = bench.get("source", "")
            if not source or source.startswith("["):
                match = re.search(r"\[(\d+)\]", str(source))
                if match:
                    idx = int(match.group(1)) - 1
                    if 0 <= idx < len(citations):
                        bench["source"] = citations[idx]

    return parsed


def fetch_competitive_context(
    domain: str,
    constraint_type: str,
    constraint_statement: str,
    business_description: str = "",
    timeout: int = 30,
) -> dict | None:
    """Fetch competitive intelligence from Perplexity Sonar API.

    Args:
        domain: Domain being audited.
        constraint_type: C1 constraint category.
        constraint_statement: C1 constraint statement.
        business_description: Classified business type from crawl data.
        timeout: HTTP timeout in seconds.

    Returns:
        Dict with 'competitors', 'serp_features', 'industry_benchmarks'
        keys, or None on any failure.
    """
    api_key = _get_api_key()
    if not api_key:
        logger.info("[Perplexity] No PERPLEXITY_API_KEY set — skipping enrichment")
        return None

    model = _get_model()
    query = _build_query(domain, constraint_type, constraint_statement,
                         business_description=business_description)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a competitive intelligence analyst. "
                    "Return structured JSON with citations. "
                    "Be specific — use real competitor names and real data."
                ),
            },
            {
                "role": "user",
                "content": query,
            },
        ],
        "max_tokens": 1500,
        "return_citations": True,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    @http_retry
    def _post() -> dict:
        resp = requests.post(
            PERPLEXITY_API_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    try:
        data = _post()
    except requests.RequestException as e:
        logger.warning(f"[Perplexity] API call failed: {type(e).__name__}: {e}")
        return None
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"[Perplexity] Invalid JSON response: {e}")
        return None

    # Extract content from OpenAI-compatible response
    choices = data.get("choices", [])
    if not choices:
        logger.warning("[Perplexity] Empty choices in response")
        return None

    message = choices[0].get("message", {})
    content = message.get("content", "")
    if not content:
        logger.warning("[Perplexity] Empty content in response")
        return None

    # Extract citations (Perplexity-specific field)
    citations = data.get("citations", [])

    # Parse the JSON from content
    parsed = _extract_json_from_response(content)
    if not parsed:
        logger.warning("[Perplexity] Could not parse JSON from response content")
        return None

    # Validate minimum structure
    if not isinstance(parsed.get("competitors"), list):
        parsed["competitors"] = []
    if not isinstance(parsed.get("serp_features"), list):
        parsed["serp_features"] = []
    if not isinstance(parsed.get("industry_benchmarks"), list):
        parsed["industry_benchmarks"] = []

    # Attach citation URLs
    parsed = _attach_citations(parsed, citations)

    # Tag source
    parsed["source"] = "perplexity"
    parsed["model"] = model

    return parsed
