"""
blocked_page_schema.py

Frozen dataclass recording a blocked page encounter during scraping.

Each record captures the URL, the classified reason, the HTTP status,
which fetcher was used, a signature snippet for debugging, and a timestamp.
"""

from dataclasses import dataclass

from engine.intake.blocked_page_classifier import BlockedReason


@dataclass(frozen=True)
class BlockedPageRecord:
    """Immutable record of a page that was blocked during scraping."""

    url: str
    blocked_reason: BlockedReason
    status_code: int
    fetcher_used: str
    signature_snippet: str
    timestamp: str

    def __post_init__(self):
        if not self.url or not self.url.strip():
            raise ValueError("url cannot be empty")
        if not self.timestamp or not self.timestamp.strip():
            raise ValueError("timestamp cannot be empty")

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-safe)."""
        return {
            "url": self.url,
            "blocked_reason": self.blocked_reason.value,
            "status_code": self.status_code,
            "fetcher_used": self.fetcher_used,
            "signature_snippet": self.signature_snippet,
            "timestamp": self.timestamp,
        }
