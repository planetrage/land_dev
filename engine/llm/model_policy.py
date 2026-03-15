"""
model_policy.py

Centralized model selection for audit-grade LLM calls.

All SEO audit workers (base, C1, C2, C3) must use get_audit_model()
instead of get_llm_provider() directly. This ensures audit work always
uses a capable model, not a mini variant.

OpenAI preference order (best first):
    gpt-5.2 > gpt-5 > o3 > gpt-4.1 > gpt-4o

Mini models (gpt-4o-mini, gpt-3.5-turbo) produce shallow audit output
and trigger a warning + automatic upgrade.

Copy-editor config (Stage 6):
    Default provider: anthropic (cross-provider from generator)
    Default model: claude-sonnet-4-6
    Temperature: 0.0 (deterministic editing)
    Max tokens: 8192
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

MINI_PATTERNS = {"mini", "gpt-3.5"}

# Default audit model when configured model is a mini variant
DEFAULT_AUDIT_MODEL = "gpt-5.2"

# Copy-editor defaults — cross-provider from the audit generator
COPY_EDITOR_CONFIG = {
    "provider": "anthropic",
    "model": "claude-sonnet-4-6",
    "temperature": 0.0,
    "max_tokens": 8192,
}


def _is_mini_model(model: str) -> bool:
    """Check if a model identifier is a mini/budget variant."""
    model_lower = model.lower()
    for pattern in MINI_PATTERNS:
        if pattern in model_lower:
            return True
    return False


def get_audit_model(
    provider_override: str | None = None,
    model_override: str | None = None,
) -> Any:
    """Get an LLM provider instance configured for audit-grade work.

    This is the single entry point for all audit workers. It reads the
    standard env-var configuration, then enforces model quality:

    - If the resolved model is a mini variant and no explicit model_override
      was given, it auto-upgrades to DEFAULT_AUDIT_MODEL and prints a warning.
    - If the caller explicitly passes a mini model via model_override, it
      warns but respects the choice.

    Args:
        provider_override: Force a specific provider ("openai", "anthropic", etc.).
        model_override: Force a specific model ("gpt-4o", "gpt-5.2", etc.).

    Returns:
        An LLM provider instance (same interface as get_llm_provider()).
    """
    from engine.llm.config import (
        get_anthropic_config,
        get_openai_config,
        get_provider_name,
    )

    provider_name = (
        provider_override
        or os.environ.get("LLM_PROVIDER")
        or get_provider_name()
    ).lower()

    if provider_name == "openai":
        config = get_openai_config()
        model = model_override or config["model"]

        if _is_mini_model(model) and not model_override:
            logger.warning(
                "Configured model '%s' is a mini variant. "
                "Upgrading to '%s' for audit quality.",
                model,
                DEFAULT_AUDIT_MODEL,
            )
            print(
                f"[model-policy] WARNING: '{model}' is a mini model — "
                f"upgrading to '{DEFAULT_AUDIT_MODEL}' for audit quality"
            )
            model = DEFAULT_AUDIT_MODEL
        elif _is_mini_model(model) and model_override:
            print(
                f"[model-policy] WARNING: '{model}' is a mini model. "
                f"Audit output quality may be shallow."
            )

        from engine.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(
            api_key=config["api_key"],
            model=model,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
        )

    if provider_name == "anthropic":
        config = get_anthropic_config()
        model = model_override or config["model"]

        from engine.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            api_key=config["api_key"],
            model=model,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
        )

    # For other providers, fall through to standard factory
    from engine.llm.providers import get_provider

    return get_provider(provider_name)


def get_copy_editor_provider(generator_provider: str | None = None) -> Any:
    """Get an LLM provider for the Stage 6 copy editor.

    Cross-provider routing: returns a DIFFERENT provider from the one
    that generated the audit content. If generator is openai, editor
    uses anthropic. If generator is anthropic, editor uses openai.

    Falls back through: explicit env override → cross-provider →
    same-provider → stub.

    Args:
        generator_provider: Name of the provider that generated the audit
            (e.g. "openai", "anthropic"). Used to pick the opposite.

    Returns:
        An LLM provider instance configured for copy editing.

    Raises:
        ValueError: If no provider can be resolved at all.
    """
    from engine.llm.config import get_anthropic_config, get_openai_config

    # 1. Explicit env var override
    explicit = os.environ.get("COPY_EDITOR_PROVIDER", "").strip().lower()
    explicit_model = os.environ.get("COPY_EDITOR_MODEL", "").strip() or None

    if explicit:
        logger.info("[copy-editor] Using explicit provider: %s", explicit)
        return get_audit_model(
            provider_override=explicit,
            model_override=explicit_model,
        )

    gen = (generator_provider or "").lower()

    # 2. Cross-provider routing
    if gen != "anthropic":
        # Generator is openai (or unknown) → editor uses anthropic
        try:
            config = get_anthropic_config()
            from engine.llm.anthropic_provider import AnthropicProvider

            return AnthropicProvider(
                api_key=config["api_key"],
                model=COPY_EDITOR_CONFIG["model"],
                temperature=COPY_EDITOR_CONFIG["temperature"],
                max_tokens=COPY_EDITOR_CONFIG["max_tokens"],
            )
        except Exception as exc:
            logger.debug("[copy-editor] Anthropic unavailable: %s", exc)

    if gen != "openai":
        # Generator is anthropic → editor uses openai
        try:
            config = get_openai_config()
            from engine.llm.openai_provider import OpenAIProvider

            return OpenAIProvider(
                api_key=config["api_key"],
                model=config["model"],
                temperature=COPY_EDITOR_CONFIG["temperature"],
                max_tokens=COPY_EDITOR_CONFIG["max_tokens"],
            )
        except Exception as exc:
            logger.debug("[copy-editor] OpenAI unavailable: %s", exc)

    # 3. Same-provider fallback (better than nothing)
    try:
        return get_audit_model()
    except Exception as exc:
        logger.debug("[copy-editor] Audit model fallback failed: %s", exc)

    # 4. Last resort: stub
    from engine.llm.providers import get_provider

    return get_provider("stub")


def get_model_info(provider: Any) -> dict:
    """Extract model name and provider name from a provider instance.

    Returns:
        Dict with 'model_used' and 'provider_used' keys.
    """
    model = getattr(provider, "model_name", getattr(provider, "_model", "unknown"))

    cls_name = type(provider).__name__.lower()
    if "openai" in cls_name:
        prov = "openai"
    elif "anthropic" in cls_name:
        prov = "anthropic"
    elif "groq" in cls_name:
        prov = "groq"
    elif "ollama" in cls_name:
        prov = "ollama"
    elif "stub" in cls_name:
        prov = "stub"
    else:
        prov = cls_name

    return {
        "model_used": model,
        "provider_used": prov,
    }
