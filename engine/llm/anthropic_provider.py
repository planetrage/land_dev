# --- core/llm/anthropic_provider.py ---

"""
anthropic_provider.py

Anthropic Claude LLM provider implementation for Content OS.

This module provides a concrete LLM provider that calls the Anthropic
Messages API (Claude 3+). It implements the same interface as other
providers, allowing seamless swapping without changing any callers.

Uses the official anthropic Python SDK.
"""

import time
from typing import Any

import anthropic


class AnthropicProvider:
    """
    Anthropic Claude LLM provider using the Messages API.

    Implements the standard LLM provider interface for Content OS.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-haiku-20240307",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        """
        Initialize the Anthropic provider.

        Args:
            api_key: Anthropic API key.
            model: Model identifier to use.
            temperature: Default sampling temperature.
            max_tokens: Default maximum tokens for generation.
        """
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=self._api_key)
        self._last_generation_metadata: dict[str, Any] | None = None

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        return self._model

    @property
    def temperature(self) -> float:
        """Return the configured temperature."""
        return self._temperature

    @property
    def max_tokens(self) -> int:
        """Return the configured max tokens."""
        return self._max_tokens

    @property
    def last_generation_metadata(self) -> dict[str, Any] | None:
        """
        Return metadata from the most recent generate() call.

        Returns:
            Dict with provider, model, token counts, cost_usd,
            generation_time_ms, and finish_reason.
        """
        return self._last_generation_metadata

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a completion using the Anthropic Messages API.

        Args:
            prompt: The user prompt to send to the model.
            system_prompt: Optional system prompt.
            temperature: Override default temperature if provided.
            max_tokens: Override default max tokens if provided.

        Returns:
            The generated text as a string.
        """
        effective_temperature = temperature if temperature is not None else self._temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens

        messages = [
            {"role": "user", "content": prompt}
        ]

        start_time_ms = int(time.time() * 1000)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": effective_max_tokens,
            "temperature": effective_temperature,
            "messages": messages,
        }

        if system_prompt:
            kwargs["system"] = system_prompt

        response = self._client.messages.create(**kwargs)

        end_time_ms = int(time.time() * 1000)
        generation_time_ms = end_time_ms - start_time_ms

        # Extract text from response
        text = ""
        if response.content:
            for block in response.content:
                if hasattr(block, "text"):
                    text += block.text

        # Extract token usage
        prompt_tokens = None
        completion_tokens = None
        total_tokens = None

        if response.usage:
            prompt_tokens = getattr(response.usage, "input_tokens", None)
            completion_tokens = getattr(response.usage, "output_tokens", None)
            if prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

        # Determine finish reason
        finish_reason = response.stop_reason or "stop"

        self._last_generation_metadata = {
            "provider": "anthropic",
            "model": response.model or self._model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": None,
            "generation_time_ms": generation_time_ms,
            "finish_reason": finish_reason,
        }

        return text or ""
