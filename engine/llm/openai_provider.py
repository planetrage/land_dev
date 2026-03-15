"""
openai_provider.py

OpenAI LLM provider implementation for Content OS.

This module provides a concrete LLM provider that calls the OpenAI Chat
Completions API. It implements the same interface as the stub provider,
allowing seamless swapping without changing any callers.

Includes cost tracking based on token usage and model pricing.
"""

import time

from openai import OpenAI

MODEL_PRICING = {
    "gpt-5.2": {
        "input_per_1k": 0.010,
        "output_per_1k": 0.030,
    },
    "gpt-5": {
        "input_per_1k": 0.008,
        "output_per_1k": 0.025,
    },
    "o3": {
        "input_per_1k": 0.010,
        "output_per_1k": 0.040,
    },
    "gpt-4.1": {
        "input_per_1k": 0.006,
        "output_per_1k": 0.020,
    },
    "gpt-4o": {
        "input_per_1k": 0.005,
        "output_per_1k": 0.015,
    },
    "gpt-4o-mini": {
        "input_per_1k": 0.00015,
        "output_per_1k": 0.00060,
    },
    "gpt-4-turbo": {
        "input_per_1k": 0.01,
        "output_per_1k": 0.03,
    },
    "gpt-4": {
        "input_per_1k": 0.03,
        "output_per_1k": 0.06,
    },
    "gpt-3.5-turbo": {
        "input_per_1k": 0.0005,
        "output_per_1k": 0.0015,
    },
}


class OpenAIProvider:
    """
    OpenAI LLM provider using the Chat Completions API.

    Implements the standard LLM provider interface for Content OS.
    Tracks token usage and computes cost for each generation.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        """
        Initialize the OpenAI provider.

        Args:
            api_key: OpenAI API key.
            model: Model identifier to use.
            temperature: Default sampling temperature.
            max_tokens: Default maximum tokens for generation.
        """
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = OpenAI(api_key=self._api_key)
        self._last_generation_metadata: dict | None = None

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
    def last_generation_metadata(self) -> dict | None:
        """
        Return metadata from the most recent generate() call.

        Returns:
            Dict with provider, model, token counts, cost_usd,
            generation_time_ms, and finish_reason. None if no
            generation has occurred.
        """
        return self._last_generation_metadata

    def _compute_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """
        Compute USD cost based on token usage and model pricing.

        Args:
            model: The model identifier used.
            prompt_tokens: Number of input tokens.
            completion_tokens: Number of output tokens.

        Returns:
            Cost in USD as a float. Returns 0.0 if model not in pricing table.
        """
        pricing = MODEL_PRICING.get(model)

        if pricing is None:
            for known_model in MODEL_PRICING:
                if known_model in model:
                    pricing = MODEL_PRICING[known_model]
                    break

        if pricing is None:
            return 0.0

        input_cost = (prompt_tokens / 1000) * pricing["input_per_1k"]
        output_cost = (completion_tokens / 1000) * pricing["output_per_1k"]

        return input_cost + output_cost

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a completion using the OpenAI Chat Completions API.

        Args:
            prompt: The user prompt to send to the model.
            system_prompt: Optional system prompt.
            temperature: Override default temperature if provided.
            max_tokens: Override default max tokens if provided.

        Returns:
            The generated text as a string.

        Side effects:
            Updates self.last_generation_metadata with token usage,
            cost, and timing information.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        effective_temperature = temperature if temperature is not None else self._temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens

        start_time_ms = int(time.time() * 1000)

        # Newer models require max_completion_tokens; older ones use max_tokens
        uses_new_param = any(
            self._model.startswith(p)
            for p in ("gpt-5", "gpt-4.1", "o3", "o1")
        )

        token_param = (
            {"max_completion_tokens": effective_max_tokens}
            if uses_new_param
            else {"max_tokens": effective_max_tokens}
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=effective_temperature,
            **token_param,
        )

        end_time_ms = int(time.time() * 1000)
        generation_time_ms = end_time_ms - start_time_ms

        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice and choice.message else ""
        finish_reason = choice.finish_reason if choice else "unknown"

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        model_used = response.model or self._model
        cost_usd = self._compute_cost(model_used, prompt_tokens, completion_tokens)

        self._last_generation_metadata = {
            "provider": "openai",
            "model": model_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "generation_time_ms": generation_time_ms,
            "finish_reason": finish_reason or "unknown",
        }

        return text or ""
