"""
ollama_provider.py

Ollama LLM provider implementation for Content OS.

This module provides a concrete LLM provider that calls the Ollama local
HTTP API. It implements the same interface as OpenAIProvider and StubLLMProvider,
allowing seamless swapping without changing any callers.

Ollama runs locally, so there is no cost associated with usage.
Ollama does not return token usage, so those fields are set to None.

Default endpoint: http://localhost:11434
Generate endpoint: POST /api/generate
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any


class OllamaProvider:
    """
    Ollama LLM provider using the local HTTP API.

    Implements the standard LLM provider interface for Content OS.
    """

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        """
        Initialize the Ollama provider.

        Args:
            model: Model identifier to use.
            base_url: Base URL for Ollama API.
            temperature: Default sampling temperature.
            max_tokens: Default maximum tokens for generation.
        """
        self._model = model
        self._base_url = base_url.rstrip("/")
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
            Dict with provider, model, token counts (None), cost_usd (None),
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
        Generate a completion using the Ollama API.

        Args:
            prompt: The user prompt to send to the model.
            system_prompt: Optional system prompt.
            temperature: Override default temperature if provided.
            max_tokens: Override default max tokens if provided.

        Returns:
            The generated text as a string.

        Raises:
            RuntimeError: If the request fails.
        """
        effective_temperature = temperature if temperature is not None else self._temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens

        # Build payload for Ollama /api/generate
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": effective_temperature,
                "num_predict": effective_max_tokens,
            },
        }

        if system_prompt:
            payload["system"] = system_prompt

        url = f"{self._base_url}/api/generate"
        data = json.dumps(payload).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_time_ms = int(time.time() * 1000)

        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                response_body = response.read().decode("utf-8")
                result = json.loads(response_body)

        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Failed to connect to Ollama at {self._base_url}. "
                f"Ensure Ollama is running. Error: {e}"
            ) from e

        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"Ollama API request failed with status {e.code}: {e.reason}"
            ) from e

        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Failed to parse Ollama response as JSON: {e}"
            ) from e

        except TimeoutError as e:
            raise RuntimeError(
                "Ollama request timed out after 300 seconds"
            ) from e

        end_time_ms = int(time.time() * 1000)
        generation_time_ms = end_time_ms - start_time_ms

        # Extract response text
        text = result.get("response", "")

        # Ollama does not return token usage
        self._last_generation_metadata = {
            "provider": "ollama",
            "model": self._model,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cost_usd": None,
            "generation_time_ms": generation_time_ms,
            "finish_reason": "stop" if result.get("done", True) else "length",
        }

        return text or ""
