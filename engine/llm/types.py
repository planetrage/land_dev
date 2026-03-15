# core/llm/types.py

from typing import Optional, TypedDict


class LLMUsage(TypedDict, total=False):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMResponse(TypedDict):
    """
    Canonical response shape returned by ALL LLM providers.
    """
    content: str                 # The generated text
    model: str                   # Model identifier
    provider: str                # anthropic, openai, local, etc
    usage: LLMUsage
    finish_reason: Optional[str]
