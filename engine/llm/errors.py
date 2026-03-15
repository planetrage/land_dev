# core/llm/errors.py

class LLMError(Exception):
    """Base LLM exception."""


class LLMTimeoutError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMInvalidResponseError(LLMError):
    pass
