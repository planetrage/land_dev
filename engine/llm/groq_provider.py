# --- core/llm/groq_provider.py ---

"""
groq_provider.py

Groq LLM provider implementation for Content OS.

This module provides a concrete LLM provider that calls the Groq API.
Groq exposes an OpenAI-compatible chat completions endpoint.

Uses the official groq Python SDK.
"""

import time
from typing import Any

from groq import Groq


class GroqProvider:
    """
    Groq LLM provider using the OpenAI-compatible chat completions API.

    Implements the standard LLM provider interface for Content OS.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama3-8b-8192",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        """
        Initialize the Groq provider.

        Args:
            api_key: Groq API key.
            model: Model identifier to use.
            temperature: Default sampling temperature.
            max_tokens: Default maximum tokens for generation.
        """
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = Groq(api_key=self._api_key)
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
        Generate a completion using the Groq chat completions API.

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

        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        start_time_ms = int(time.time() * 1000)

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=effective_temperature,
            max_tokens=effective_max_tokens,
        )

        end_time_ms = int(time.time() * 1000)
        generation_time_ms = end_time_ms - start_time_ms

        # Extract text from response
        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice and choice.message else ""
        finish_reason = choice.finish_reason if choice else "stop"

        # Extract token usage
        prompt_tokens = None
        completion_tokens = None
        total_tokens = None

        if response.usage:
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens

        self._last_generation_metadata = {
            "provider": "groq",
            "model": response.model or self._model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": None,
            "generation_time_ms": generation_time_ms,
            "finish_reason": finish_reason or "stop",
        }

        return text or ""
