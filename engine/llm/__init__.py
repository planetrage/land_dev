"""
engine.llm

LLM abstraction layer for Content OS.

This package provides a clean interface for LLM access. Callers should
use get_llm_provider() to obtain a provider instance without knowing
or caring which implementation is in use.

Usage:
    from engine.llm import get_llm_provider

    llm = get_llm_provider()
    response = llm.generate("Write a haiku about automation")

The provider is selected via the LLM_PROVIDER environment variable.
Default is "stub" (deterministic, no API calls).

Available providers:
    - stub: Deterministic stub for testing (default)
    - openai: OpenAI API (requires OPENAI_API_KEY)
"""

from engine.llm.model_policy import get_audit_model, get_model_info
from engine.llm.providers import (
    LLMProvider,
    clear_provider_cache,
    get_current_provider_name,
    get_provider,
    list_providers,
)

# Alias for cleaner external API
get_llm_provider = get_provider


__all__ = [
    "get_llm_provider",
    "get_provider",
    "get_audit_model",
    "get_model_info",
    "list_providers",
    "get_current_provider_name",
    "clear_provider_cache",
    "LLMProvider",
]
