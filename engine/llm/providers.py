# --- core/llm/providers.py ---

"""
providers.py

LLM provider registry and factory for Content OS.

This module provides a unified interface for obtaining LLM provider
instances. It handles provider selection, configuration, and instantiation.

Usage:
    from engine.llm.providers import get_provider

    # Get the configured provider (based on LLM_PROVIDER env var)
    llm = get_provider()
    response = llm.generate("Write a haiku")

    # Get a specific provider
    llm = get_provider("openai")

Design principles:
    - Single entry point for provider access
    - Environment-driven configuration
    - Lazy instantiation
    - Provider-agnostic interface
"""

from typing import Any, Protocol

# -----------------------------------------------------------------------------
# Provider Protocol
# -----------------------------------------------------------------------------


class LLMProvider(Protocol):
    """
    Protocol defining the LLM provider interface.

    All providers must implement this interface to be compatible
    with the Content OS pipeline.
    """

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a text completion."""
        ...


# -----------------------------------------------------------------------------
# Provider Registry
# -----------------------------------------------------------------------------


_provider_cache: dict[str, Any] = {}


def _create_stub_provider() -> Any:
    """Create a stub provider instance."""
    from engine.llm.stub import StubLLMProvider
    return StubLLMProvider()


def _create_openai_provider() -> Any:
    """Create an OpenAI provider instance."""
    from engine.llm.config import get_openai_config
    from engine.llm.openai_provider import OpenAIProvider

    config = get_openai_config()
    return OpenAIProvider(
        api_key=config["api_key"],
        model=config["model"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
    )


def _create_ollama_provider() -> Any:
    """Create an Ollama provider instance."""
    from engine.llm.config import get_ollama_config
    from engine.llm.ollama_provider import OllamaProvider

    config = get_ollama_config()
    return OllamaProvider(
        model=config["model"],
        base_url=config["base_url"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
    )


def _create_lmstudio_provider() -> Any:
    """Create an LM Studio provider instance."""
    from engine.llm.config import get_lmstudio_config
    from engine.llm.lmstudio_provider import LMStudioProvider

    config = get_lmstudio_config()
    return LMStudioProvider(
        model=config["model"],
        base_url=config["base_url"],
        api_key=config["api_key"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
    )


def _create_anthropic_provider() -> Any:
    """Create an Anthropic provider instance."""
    from engine.llm.anthropic_provider import AnthropicProvider
    from engine.llm.config import get_anthropic_config

    config = get_anthropic_config()
    return AnthropicProvider(
        api_key=config["api_key"],
        model=config["model"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
    )


def _create_groq_provider() -> Any:
    """Create a Groq provider instance."""
    from engine.llm.config import get_groq_config
    from engine.llm.groq_provider import GroqProvider

    config = get_groq_config()
    return GroqProvider(
        api_key=config["api_key"],
        model=config["model"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
    )


PROVIDER_FACTORIES = {
    "stub": _create_stub_provider,
    "openai": _create_openai_provider,
    "ollama": _create_ollama_provider,
    "lmstudio": _create_lmstudio_provider,
    "anthropic": _create_anthropic_provider,
    "groq": _create_groq_provider,
}


# -----------------------------------------------------------------------------
# Public Interface
# -----------------------------------------------------------------------------


def get_provider(provider_name: str | None = None) -> Any:
    """
    Get an LLM provider instance.

    If no provider name is specified, uses the LLM_PROVIDER environment
    variable. Defaults to "stub" if not set.

    Provider instances are cached for reuse.

    Args:
        provider_name: Optional provider name override.

    Returns:
        An LLM provider instance.

    Raises:
        ValueError: If the provider name is unknown.
    """
    if provider_name is None:
        from engine.llm.config import get_provider_name
        provider_name = get_provider_name()

    provider_name = provider_name.lower()

    # Return cached instance if available
    if provider_name in _provider_cache:
        return _provider_cache[provider_name]

    # Create new instance
    if provider_name not in PROVIDER_FACTORIES:
        valid = ", ".join(sorted(PROVIDER_FACTORIES.keys()))
        raise ValueError(
            f"Unknown LLM provider: '{provider_name}'. "
            f"Valid options: {valid}"
        )

    provider = PROVIDER_FACTORIES[provider_name]()
    _provider_cache[provider_name] = provider

    return provider


def clear_provider_cache() -> None:
    """
    Clear the provider cache.

    Useful for testing or when configuration changes.
    """
    _provider_cache.clear()


def list_providers() -> list[str]:
    """
    List available provider names.

    Returns:
        List of valid provider names.
    """
    return sorted(PROVIDER_FACTORIES.keys())


def get_current_provider_name() -> str:
    """
    Get the name of the currently configured provider.

    Returns:
        Provider name based on environment configuration.
    """
    from engine.llm.config import get_provider_name
    return get_provider_name()
