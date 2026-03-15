"""
lmstudio_provider.py

LM Studio LLM provider implementation for Content OS.

This module provides a concrete LLM provider that calls LM Studio's
OpenAI-compatible local HTTP API. It implements the same interface as
OpenAIProvider and StubLLMProvider, allowing seamless swapping without
changing any callers.

LM Studio runs locally, so there is no cost associated with usage.
Token counts are extracted from the response or estimated if not provided.

Default endpoint: http://localhost:1234/v1
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any


class LMStudioProvider:
    """
    LM Studio LLM provider using OpenAI-compatible chat completions API.

    Implements the standard LLM provider interface for Content OS.
    Tracks timing and token usage for each generation.
    """

    def __init__(
        self,
        model: str = "local-model",
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "lm-studio",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        """
        Initialize the LM Studio provider.

        Args:
            model: Model identifier to use.
            base_url: Base URL for LM Studio API.
            api_key: API key (optional, LM Studio ignores it).
            temperature: Default sampling temperature.
            max_tokens: Default maximum tokens for generation.
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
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
            generation_time_ms, and finish_reason. None if no
            generation has occurred.
        """
        return self._last_generation_metadata

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count from text using word count heuristic.

        Args:
            text: The text to estimate tokens for.

        Returns:
            Estimated token count (words * 1.3).
        """
        word_count = len(text.split())
        return int(word_count * 1.3)

    def _make_request(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Make an HTTP POST request to the LM Studio API.

        Args:
            endpoint: API endpoint path.
            payload: JSON payload to send.

        Returns:
            Parsed JSON response.

        Raises:
            RuntimeError: If the request fails.
        """
        url = f"{self._base_url}{endpoint}"
        data = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        request = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                response_body = response.read().decode("utf-8")
                return json.loads(response_body)

        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Failed to connect to LM Studio at {self._base_url}. "
                f"Ensure LM Studio is running with a model loaded. Error: {e}"
            ) from e

        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8")
            except Exception:
                pass
            raise RuntimeError(
                f"LM Studio API request failed with status {e.code}: {e.reason}. "
                f"Response: {error_body}"
            ) from e

        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Failed to parse LM Studio response as JSON: {e}"
            ) from e

        except TimeoutError as e:
            raise RuntimeError(
                "LM Studio request timed out after 300 seconds"
            ) from e

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a completion using the LM Studio chat completions API.

        Args:
            prompt: The user prompt to send to the model.
            system_prompt: Optional system prompt.
            temperature: Override default temperature if provided.
            max_tokens: Override default max tokens if provided.

        Returns:
            The generated text as a string.

        Side effects:
            Updates self.last_generation_metadata with token usage,
            cost (always 0.0), and timing information.
        """
        effective_temperature = temperature if temperature is not None else self._temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens

        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": effective_temperature,
            "max_tokens": effective_max_tokens,
        }

        start_time_ms = int(time.time() * 1000)

        try:
            response = self._make_request("/chat/completions", payload)
        except RuntimeError:
            raise

        end_time_ms = int(time.time() * 1000)
        generation_time_ms = end_time_ms - start_time_ms

        choices = response.get("choices", [])
        choice = choices[0] if choices else None

        text = ""
        finish_reason = "stop"

        if choice:
            message = choice.get("message", {})
            text = message.get("content", "")
            finish_reason = choice.get("finish_reason", "stop") or "stop"

        usage = response.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

        if prompt_tokens is None:
            prompt_tokens = self._estimate_tokens(prompt)
            if system_prompt:
                prompt_tokens += self._estimate_tokens(system_prompt)

        if completion_tokens is None:
            completion_tokens = self._estimate_tokens(text)

        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens

        model_used = response.get("model", self._model)

        self._last_generation_metadata = {
            "provider": "lmstudio",
            "model": model_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": 0.0,
            "generation_time_ms": generation_time_ms,
            "finish_reason": finish_reason,
        }

        return text or ""
