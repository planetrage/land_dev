# --- core/llm/config.py ---

"""
config.py

Configuration for LLM providers in Content OS.

This module handles provider selection and configuration via environment
variables. It provides a clean interface for the rest of the system to
obtain configured LLM instances without knowing implementation details.

Environment variables:
    LLM_PROVIDER: Which provider to use ("stub", "openai", "ollama", "lmstudio", "anthropic", "groq"). Default: "stub"

    OpenAI:
        OPENAI_API_KEY: API key for OpenAI (required if provider is "openai")
        OPENAI_MODEL: Model to use with OpenAI. Default: "gpt-4o-mini"
        OPENAI_TEMPERATURE: Temperature for generation. Default: 0.7
        OPENAI_MAX_TOKENS: Max tokens for generation. Default: 4096

    Ollama:
        OLLAMA_BASE_URL: Base URL for Ollama API. Default: "http://localhost:11434"
        OLLAMA_MODEL: Model to use with Ollama. Default: "llama3"
        OLLAMA_TEMPERATURE: Temperature for generation. Default: 0.7
        OLLAMA_MAX_TOKENS: Max tokens for generation. Default: 4096

    LM Studio:
        LMSTUDIO_BASE_URL: Base URL for LM Studio API. Default: "http://localhost:1234/v1"
        LMSTUDIO_MODEL: Model to use with LM Studio. Default: "local-model"
        LMSTUDIO_API_KEY: API key for LM Studio. Default: "lm-studio"
        LMSTUDIO_TEMPERATURE: Temperature for generation. Default: 0.7
        LMSTUDIO_MAX_TOKENS: Max tokens for generation. Default: 4096

    Anthropic:
        ANTHROPIC_API_KEY: API key for Anthropic (required if provider is "anthropic")
        ANTHROPIC_MODEL: Model to use with Anthropic. Default: "claude-3-haiku-20240307"
        ANTHROPIC_TEMPERATURE: Temperature for generation. Default: 0.7
        ANTHROPIC_MAX_TOKENS: Max tokens for generation. Default: 4096

    Groq:
        GROQ_API_KEY: API key for Groq (required if provider is "groq")
        GROQ_MODEL: Model to use with Groq. Default: "llama3-8b-8192"
        GROQ_TEMPERATURE: Temperature for generation. Default: 0.7
        GROQ_MAX_TOKENS: Max tokens for generation. Default: 4096

Design principles:
    - Environment-driven configuration
    - Sensible defaults
    - Fail fast on misconfiguration
    - Provider-agnostic interface
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# Load .env from project root
# -----------------------------------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# -----------------------------------------------------------------------------
# Default Configuration
# -----------------------------------------------------------------------------


DEFAULTS = {
    "LLM_PROVIDER": "stub",
    "OPENAI_MODEL": "gpt-5.2",
    "OPENAI_TEMPERATURE": "0.7",
    "OPENAI_MAX_TOKENS": "4096",
    "OLLAMA_BASE_URL": "http://localhost:11434",
    "OLLAMA_MODEL": "llama3",
    "OLLAMA_TEMPERATURE": "0.7",
    "OLLAMA_MAX_TOKENS": "4096",
    "LMSTUDIO_BASE_URL": "http://localhost:1234/v1",
    "LMSTUDIO_MODEL": "local-model",
    "LMSTUDIO_API_KEY": "lm-studio",
    "LMSTUDIO_TEMPERATURE": "0.7",
    "LMSTUDIO_MAX_TOKENS": "4096",
    "ANTHROPIC_MODEL": "claude-3-haiku-20240307",
    "ANTHROPIC_TEMPERATURE": "0.7",
    "ANTHROPIC_MAX_TOKENS": "4096",
    "GROQ_MODEL": "llama3-8b-8192",
    "GROQ_TEMPERATURE": "0.7",
    "GROQ_MAX_TOKENS": "4096",
    "SEARXNG_URL": "http://localhost:8888",
}


# -----------------------------------------------------------------------------
# Configuration Accessors
# -----------------------------------------------------------------------------


def get_provider_name() -> str:
    """
    Get the configured LLM provider name.

    Returns:
        Provider name ("stub", "openai", "ollama", "lmstudio", "anthropic", "groq", etc.)
    """
    return os.environ.get("LLM_PROVIDER", DEFAULTS["LLM_PROVIDER"]).lower()


def get_openai_config() -> dict[str, Any]:
    """
    Get OpenAI-specific configuration.

    Returns:
        Dict with api_key, model, temperature, max_tokens.

    Raises:
        ValueError: If OPENAI_API_KEY is not set.
    """
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is required when using OpenAI provider. "
            "Set it in your environment or .env file."
        )

    return {
        "api_key": api_key,
        "model": os.environ.get("OPENAI_MODEL", DEFAULTS["OPENAI_MODEL"]),
        "temperature": float(os.environ.get("OPENAI_TEMPERATURE", DEFAULTS["OPENAI_TEMPERATURE"])),
        "max_tokens": int(os.environ.get("OPENAI_MAX_TOKENS", DEFAULTS["OPENAI_MAX_TOKENS"])),
    }


def get_ollama_config() -> dict[str, Any]:
    """
    Get Ollama-specific configuration.

    Returns:
        Dict with base_url, model, temperature, max_tokens.
    """
    return {
        "base_url": os.environ.get("OLLAMA_BASE_URL", DEFAULTS["OLLAMA_BASE_URL"]),
        "model": os.environ.get("OLLAMA_MODEL", DEFAULTS["OLLAMA_MODEL"]),
        "temperature": float(os.environ.get("OLLAMA_TEMPERATURE", DEFAULTS["OLLAMA_TEMPERATURE"])),
        "max_tokens": int(os.environ.get("OLLAMA_MAX_TOKENS", DEFAULTS["OLLAMA_MAX_TOKENS"])),
    }


def get_lmstudio_config() -> dict[str, Any]:
    """
    Get LM Studio-specific configuration.

    Returns:
        Dict with base_url, model, api_key, temperature, max_tokens.
    """
    return {
        "base_url": os.environ.get("LMSTUDIO_BASE_URL", DEFAULTS["LMSTUDIO_BASE_URL"]),
        "model": os.environ.get("LMSTUDIO_MODEL", DEFAULTS["LMSTUDIO_MODEL"]),
        "api_key": os.environ.get("LMSTUDIO_API_KEY", DEFAULTS["LMSTUDIO_API_KEY"]),
        "temperature": float(os.environ.get("LMSTUDIO_TEMPERATURE", DEFAULTS["LMSTUDIO_TEMPERATURE"])),
        "max_tokens": int(os.environ.get("LMSTUDIO_MAX_TOKENS", DEFAULTS["LMSTUDIO_MAX_TOKENS"])),
    }


def get_anthropic_config() -> dict[str, Any]:
    """
    Get Anthropic-specific configuration.

    Returns:
        Dict with api_key, model, temperature, max_tokens.

    Raises:
        ValueError: If ANTHROPIC_API_KEY is not set.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable is required when using Anthropic provider. "
            "Set it in your environment or .env file."
        )

    return {
        "api_key": api_key,
        "model": os.environ.get("ANTHROPIC_MODEL", DEFAULTS["ANTHROPIC_MODEL"]),
        "temperature": float(os.environ.get("ANTHROPIC_TEMPERATURE", DEFAULTS["ANTHROPIC_TEMPERATURE"])),
        "max_tokens": int(os.environ.get("ANTHROPIC_MAX_TOKENS", DEFAULTS["ANTHROPIC_MAX_TOKENS"])),
    }


def get_groq_config() -> dict[str, Any]:
    """
    Get Groq-specific configuration.

    Returns:
        Dict with api_key, model, temperature, max_tokens.

    Raises:
        ValueError: If GROQ_API_KEY is not set.
    """
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable is required when using Groq provider. "
            "Set it in your environment or .env file."
        )

    return {
        "api_key": api_key,
        "model": os.environ.get("GROQ_MODEL", DEFAULTS["GROQ_MODEL"]),
        "temperature": float(os.environ.get("GROQ_TEMPERATURE", DEFAULTS["GROQ_TEMPERATURE"])),
        "max_tokens": int(os.environ.get("GROQ_MAX_TOKENS", DEFAULTS["GROQ_MAX_TOKENS"])),
    }


def get_searxng_url() -> str:
    """
    Get the configured SearXNG base URL.

    Returns:
        SearXNG URL string.
    """
    return os.environ.get("SEARXNG_URL", DEFAULTS["SEARXNG_URL"])


def get_stub_config() -> dict[str, Any]:
    """
    Get stub provider configuration.

    Returns:
        Dict with stub-specific settings (currently empty).
    """
    return {}


def get_provider_config() -> dict[str, Any]:
    """
    Get configuration for the currently selected provider.

    Returns:
        Provider-specific configuration dict.
    """
    provider = get_provider_name()

    if provider == "openai":
        return get_openai_config()
    elif provider == "ollama":
        return get_ollama_config()
    elif provider == "lmstudio":
        return get_lmstudio_config()
    elif provider == "anthropic":
        return get_anthropic_config()
    elif provider == "groq":
        return get_groq_config()
    elif provider == "stub":
        return get_stub_config()
    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Valid options: 'stub', 'openai', 'ollama', 'lmstudio', 'anthropic', 'groq'"
        )


# -----------------------------------------------------------------------------
# Debug Helper
# -----------------------------------------------------------------------------


def debug_print_llm_env() -> None:
    """
    Print current LLM environment configuration for debugging.

    Sensitive values (API keys) are masked. This function must be
    called explicitly and is never invoked automatically.
    """
    provider = os.environ.get("LLM_PROVIDER", DEFAULTS["LLM_PROVIDER"])

    print(f"LLM_PROVIDER: {provider}")

    if provider.lower() == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        masked_key = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) > 8 else "***"
        print(f"OPENAI_API_KEY: {masked_key}")
        print(f"OPENAI_MODEL: {os.environ.get('OPENAI_MODEL', DEFAULTS['OPENAI_MODEL'])}")
        print(f"OPENAI_TEMPERATURE: {os.environ.get('OPENAI_TEMPERATURE', DEFAULTS['OPENAI_TEMPERATURE'])}")
        print(f"OPENAI_MAX_TOKENS: {os.environ.get('OPENAI_MAX_TOKENS', DEFAULTS['OPENAI_MAX_TOKENS'])}")

    elif provider.lower() == "ollama":
        print(f"OLLAMA_BASE_URL: {os.environ.get('OLLAMA_BASE_URL', DEFAULTS['OLLAMA_BASE_URL'])}")
        print(f"OLLAMA_MODEL: {os.environ.get('OLLAMA_MODEL', DEFAULTS['OLLAMA_MODEL'])}")
        print(f"OLLAMA_TEMPERATURE: {os.environ.get('OLLAMA_TEMPERATURE', DEFAULTS['OLLAMA_TEMPERATURE'])}")
        print(f"OLLAMA_MAX_TOKENS: {os.environ.get('OLLAMA_MAX_TOKENS', DEFAULTS['OLLAMA_MAX_TOKENS'])}")

    elif provider.lower() == "lmstudio":
        api_key = os.environ.get("LMSTUDIO_API_KEY", DEFAULTS["LMSTUDIO_API_KEY"])
        masked_key = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) > 8 else api_key
        print(f"LMSTUDIO_BASE_URL: {os.environ.get('LMSTUDIO_BASE_URL', DEFAULTS['LMSTUDIO_BASE_URL'])}")
        print(f"LMSTUDIO_MODEL: {os.environ.get('LMSTUDIO_MODEL', DEFAULTS['LMSTUDIO_MODEL'])}")
        print(f"LMSTUDIO_API_KEY: {masked_key}")
        print(f"LMSTUDIO_TEMPERATURE: {os.environ.get('LMSTUDIO_TEMPERATURE', DEFAULTS['LMSTUDIO_TEMPERATURE'])}")
        print(f"LMSTUDIO_MAX_TOKENS: {os.environ.get('LMSTUDIO_MAX_TOKENS', DEFAULTS['LMSTUDIO_MAX_TOKENS'])}")

    elif provider.lower() == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        masked_key = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) > 8 else "***"
        print(f"ANTHROPIC_API_KEY: {masked_key}")
        print(f"ANTHROPIC_MODEL: {os.environ.get('ANTHROPIC_MODEL', DEFAULTS['ANTHROPIC_MODEL'])}")
        print(f"ANTHROPIC_TEMPERATURE: {os.environ.get('ANTHROPIC_TEMPERATURE', DEFAULTS['ANTHROPIC_TEMPERATURE'])}")
        print(f"ANTHROPIC_MAX_TOKENS: {os.environ.get('ANTHROPIC_MAX_TOKENS', DEFAULTS['ANTHROPIC_MAX_TOKENS'])}")

    elif provider.lower() == "groq":
        api_key = os.environ.get("GROQ_API_KEY", "")
        masked_key = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) > 8 else "***"
        print(f"GROQ_API_KEY: {masked_key}")
        print(f"GROQ_MODEL: {os.environ.get('GROQ_MODEL', DEFAULTS['GROQ_MODEL'])}")
        print(f"GROQ_TEMPERATURE: {os.environ.get('GROQ_TEMPERATURE', DEFAULTS['GROQ_TEMPERATURE'])}")
        print(f"GROQ_MAX_TOKENS: {os.environ.get('GROQ_MAX_TOKENS', DEFAULTS['GROQ_MAX_TOKENS'])}")

    elif provider.lower() == "stub":
        print("(stub provider has no configuration)")
