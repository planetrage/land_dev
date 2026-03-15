"""
Evidence source labeling.

Applies provenance prefixes to evidence block lines:
  [CRAWL]     - derived from site crawl data
  [SEMRUSH]   - from SEMrush API (already applied in 2B)
  [ESTIMATED] - inferred or estimated, not directly measured
  [CONFIG]    - from user-provided crawl configuration
"""


def label_crawl(text: str) -> str:
    """Label a line as crawl-derived data."""
    return f"[CRAWL] {text}"


def label_estimated(text: str) -> str:
    """Label a line as estimated/inferred data."""
    return f"[ESTIMATED] {text}"


def label_config(text: str) -> str:
    """Label a line as user-provided configuration."""
    return f"[CONFIG] {text}"


def label_semrush(text: str) -> str:
    """Label a line as SEMrush-derived. (Convenience - 2B already applies these.)"""
    return f"[SEMRUSH] {text}"


def get_provenance_legend() -> str:
    """Return a legend block explaining provenance labels for inclusion in evidence."""
    return (
        "DATA PROVENANCE LEGEND:\n"
        "  [CRAWL]     = Directly observed from site crawl\n"
        "  [SEMRUSH]   = From SEMrush API data\n"
        "  [ESTIMATED] = Inferred or estimated from available signals\n"
        "  [CONFIG]    = User-provided in crawl configuration\n"
    )
