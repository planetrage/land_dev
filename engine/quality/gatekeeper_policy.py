"""
Conditional gatekeeper policy.

Determines whether an audit should go through adversarial Claude review
or can skip it based on risk signals. Saves Anthropic credits by ~75%
while maintaining quality on high-risk audits.

Pure logic. No I/O. No LLM calls.
"""

from __future__ import annotations

import random


def should_gatekeep(
    audit: dict,
    domain: str = "",
    known_domains: set[str] | None = None,
    enrichment_changed: bool = False,
    sampling_rate: float = 0.20,
    paid_audit: bool = False,
    _random_fn=None,
) -> tuple[bool, str]:
    """
    Determine if this audit needs adversarial gatekeeper review.

    Returns:
        (should_review: bool, reason: str)

    Always reviews when:
    - paid_audit=True (paid deliverables always get adversarial review)
    - C1 confidence < 70%
    - Health score < 40 (high-risk diagnosis)
    - Domain not seen before (first audit for this domain)
    - Enrichment source changed (new provider added)

    Samples randomly at sampling_rate for all others.
    """
    # Paid audits always get reviewed — no exceptions
    if paid_audit:
        return True, "Paid audit — review required"

    # Extract confidence from primary_constraint or decision_layer
    confidence = _extract_confidence(audit)

    # Extract health score
    score = _extract_health_score(audit)

    # Low confidence — high risk of hallucination
    if confidence > 0 and confidence < 0.70:
        return True, f"Low confidence ({confidence:.0%}) — review required"

    # Low health score — high-risk diagnosis, more likely to be wrong
    if score < 40:
        return True, f"Low health score ({score}) — review required"

    # New domain — no prior audit history to validate against
    if known_domains is not None and domain and domain not in known_domains:
        return True, f"New domain ({domain}) — review required"

    # Enrichment source changed — new data may introduce new claim types
    if enrichment_changed:
        return True, "Enrichment source changed — review required"

    # Random sampling for routine audits
    rand_fn = _random_fn or random.random
    if rand_fn() < sampling_rate:
        return True, f"Random sampling ({sampling_rate:.0%} rate)"

    return False, "Skipped — routine audit within normal parameters"


def _extract_confidence(audit: dict) -> float:
    """Extract confidence, checking primary_constraint then decision_layer."""
    pc = audit.get("primary_constraint", {})
    if isinstance(pc, dict) and "confidence" in pc:
        return float(pc["confidence"])
    dl = audit.get("decision_layer", {})
    if isinstance(dl, dict) and "confidence" in dl:
        return float(dl["confidence"])
    return 0.0


def _extract_health_score(audit: dict) -> int:
    """Extract overall health score from audit."""
    analysis = audit.get("analysis", {})
    for path in [
        analysis.get("overall_health_score"),
        analysis.get("health_score"),
        audit.get("health_score"),
    ]:
        if path is not None:
            return int(path)
    return 50  # Default to mid-range if missing (don't trigger review)
