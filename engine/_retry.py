"""
Shared tenacity retry helpers for the SEO pipeline.

Two decorators are exported:

  llm_retry   — wraps a single llm.generate() call.  Retries on transient
                provider errors (connection failures, timeouts, rate limits).
                Does NOT retry on LLMParseFailure; that exception is raised by
                downstream parse helpers, not by generate() itself.

  http_retry  — wraps a raw HTTP fetch helper.  Retries on connection
                failures, timeouts, and HTTP error responses (raise_for_status).
                The outer public function should still catch and return a safe
                default so callers get None/{} instead of a RetryError.

Before-sleep callback logs every retry attempt in a consistent format:
  [retry] <func_name> attempt <N> after <exception>
"""

import logging

import requests.exceptions
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


def _before_sleep(retry_state: RetryCallState) -> None:
    func_name = retry_state.fn.__name__ if retry_state.fn else "unknown"
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    print(f"[retry] {func_name} attempt {retry_state.attempt_number} after {exc}")


# ---------------------------------------------------------------------------
# HTTP retry
# ---------------------------------------------------------------------------
# Used by: pagespeed_fetcher, perplexity_client, seo_serp_enricher
# The decorated helper raises on error so tenacity can see it.
# The outer public function wraps it in try/except and returns None/{}.

http_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.HTTPError,
        )
    ),
    before_sleep=_before_sleep,
    reraise=True,
)


# ---------------------------------------------------------------------------
# LLM retry
# ---------------------------------------------------------------------------
# Used by: seo_audit_worker, seo_primary_constraint_worker,
#          seo_executive_diagnosis_worker, seo_decision_layer_worker,
#          business_profile_generator, gatekeeper, seo_audit_copy_editor
#
# Retries on transient SDK errors only — not on authentication failures,
# not-found errors, or any non-transient problem.

_LLM_TRANSIENT: tuple = ()

try:
    import openai
    _LLM_TRANSIENT += (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.RateLimitError,
    )
except ImportError:
    pass

try:
    import anthropic
    _LLM_TRANSIENT += (
        anthropic.APIConnectionError,
        anthropic.APITimeoutError,
        anthropic.RateLimitError,
    )
except ImportError:
    pass

if _LLM_TRANSIENT:
    llm_retry = retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(_LLM_TRANSIENT),
        before_sleep=_before_sleep,
        reraise=True,
    )
else:
    # Fallback when neither SDK is importable (e.g. test environments)
    llm_retry = retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        before_sleep=_before_sleep,
        reraise=True,
    )
