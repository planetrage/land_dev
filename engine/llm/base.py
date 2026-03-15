# core/llm/base.py

from abc import ABC, abstractmethod

from engine.llm.types import LLMResponse


class LLMProvider(ABC):
    """
    Abstract base class for all LLM providers.
    """

    @abstractmethod
    def generate(
        self,
        *,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """
        Generate text from a prompt.

        Must return a canonical LLMResponse.
        Must raise LLMError subclasses on failure.
        """
        raise NotImplementedError
