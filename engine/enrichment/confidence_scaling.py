"""Dynamic confidence recalculation based on enrichment data richness.

Boosts C1/C2/C3 confidence scores when keyword, backlink, traffic,
competitor, or authority data is present in the EnrichmentBundle.

Confidence auto-scales so buyers see confidence increase as more data
sources become available (SEMrush, GSC, etc.).

Pure function — no I/O, no LLM calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.enrichment.enrichment_bundle import EnrichmentBundle


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Boost applied when each data source is present (max total = 0.35)
ENRICHMENT_BOOSTS = {
    "keyword_data": 0.10,       # +10% if ranking data present
    "backlink_profile": 0.08,   # +8% if backlink profile included
    "traffic_verified": 0.07,   # +7% if traffic verified (GSC or SEMrush)
    "competitor_data": 0.05,    # +5% if competitor sampling complete
    "authority_metrics": 0.05,  # +5% if domain authority data present
}

# Penalties for data quality issues
ENRICHMENT_PENALTIES = {
    "competitor_incomplete": -0.05,  # Competitor sampling < 3 domains
    "traffic_estimated": -0.03,      # Traffic is estimated, not verified
    "stale_data": -0.05,            # Data older than 30 days
}

CONFIDENCE_FLOOR = 0.55   # Never below 55% with enrichment recalculation
CONFIDENCE_CEILING = 0.95  # Never above 95% even with full enrichment

# Max total enrichment boost per layer
LAYER_BOOST_CAPS = {
    "C1": 0.15,  # Structural data usually sufficient
    "C2": 0.25,  # Benefits most from market data
    "C3": 0.20,  # Depends on both structural and market
}


# ---------------------------------------------------------------------------
# Core recalculation
# ---------------------------------------------------------------------------

def recalculate_confidence(
    base_confidence: float,
    enrichment: "EnrichmentBundle",
    layer: str = "C1",
    data_age_days: int = 0,
) -> dict:
    """Recalculate confidence score based on enrichment data richness.

    Args:
        base_confidence: Original confidence from structural analysis (0.0-1.0).
        enrichment: The enrichment bundle for this audit.
        layer: Which analysis layer (C1, C2, or C3) — different layers
               have different base sensitivities.
        data_age_days: Age of enrichment data in days (0 = fresh).

    Returns:
        {
            "score": float,           # Final confidence 0.0-1.0
            "base": float,            # Original structural confidence
            "enrichment_boost": float, # Total boost from enrichment
            "penalties": float,        # Total penalties applied
            "net_adjustment": float,   # enrichment_boost + penalties
            "explanation": str,        # Human-readable explanation
            "factors": [               # Individual factor breakdown
                {"factor": "keyword_data", "impact": +0.10, "present": True},
                ...
            ]
        }
    """
    factors = []
    total_boost = 0.0
    total_penalty = 0.0
    penalty_factors = []

    # --- Detect which data sources are present ---
    has_keyword = getattr(enrichment, "has_keyword_data", False)
    has_backlink = getattr(enrichment, "has_backlink_data", False)
    has_competitor = getattr(enrichment, "has_competitor_data", False)
    has_authority = getattr(enrichment, "has_authority_data", False)

    # Traffic: use has_traffic_data if available, else infer from source
    has_traffic = getattr(enrichment, "has_traffic_data", False)
    if not has_traffic:
        source = getattr(enrichment, "source", "") or ""
        has_traffic = "semrush" in source.lower()

    # --- Apply boosts ---
    boost_checks = [
        ("keyword_data", has_keyword, ENRICHMENT_BOOSTS["keyword_data"]),
        ("backlink_profile", has_backlink, ENRICHMENT_BOOSTS["backlink_profile"]),
        ("traffic_verified", has_traffic, ENRICHMENT_BOOSTS["traffic_verified"]),
        ("competitor_data", has_competitor, ENRICHMENT_BOOSTS["competitor_data"]),
        ("authority_metrics", has_authority, ENRICHMENT_BOOSTS["authority_metrics"]),
    ]

    for factor_name, present, boost_value in boost_checks:
        impact = boost_value if present else 0.0
        total_boost += impact
        factors.append({
            "factor": factor_name,
            "impact": round(impact, 4),
            "present": present,
        })

    # Cap boost per layer
    boost_cap = LAYER_BOOST_CAPS.get(layer, 0.20)
    if total_boost > boost_cap:
        total_boost = boost_cap

    # --- Apply penalties ---

    # Competitor incomplete: fewer than 3 competitors
    competitors = getattr(enrichment, "competitors", ())
    if has_competitor and len(competitors) < 3:
        penalty = ENRICHMENT_PENALTIES["competitor_incomplete"]
        total_penalty += penalty
        penalty_factors.append({
            "factor": "competitor_incomplete",
            "impact": penalty,
            "detail": f"{len(competitors)} competitor(s) sampled (< 3)",
        })

    # Traffic estimated vs verified
    confidence_level = getattr(enrichment, "confidence", "estimated")
    if has_traffic and confidence_level == "estimated":
        penalty = ENRICHMENT_PENALTIES["traffic_estimated"]
        total_penalty += penalty
        penalty_factors.append({
            "factor": "traffic_estimated",
            "impact": penalty,
            "detail": "Traffic data is estimated, not directly measured",
        })

    # Stale data
    if data_age_days > 30:
        penalty = ENRICHMENT_PENALTIES["stale_data"]
        total_penalty += penalty
        penalty_factors.append({
            "factor": "stale_data",
            "impact": penalty,
            "detail": f"Enrichment data is {data_age_days} days old (> 30 days)",
        })

    # --- Calculate final score ---
    net_adjustment = total_boost + total_penalty  # penalty is negative
    score = base_confidence + net_adjustment
    score = max(CONFIDENCE_FLOOR, min(CONFIDENCE_CEILING, score))
    score = round(score, 2)

    # --- Build explanation ---
    enrichment_depth = _get_enrichment_depth(enrichment)
    explanation = build_confidence_explanation(
        boost_factors=factors,
        penalty_factors=penalty_factors,
        enrichment_depth=enrichment_depth,
        final_score=score,
    )

    # Merge penalty factors into factors list for unified output
    all_factors = list(factors)
    for pf in penalty_factors:
        all_factors.append({
            "factor": pf["factor"],
            "impact": pf["impact"],
            "present": True,
        })

    return {
        "score": score,
        "base": round(base_confidence, 2),
        "enrichment_boost": round(total_boost, 4),
        "penalties": round(total_penalty, 4),
        "net_adjustment": round(net_adjustment, 4),
        "explanation": explanation,
        "factors": all_factors,
    }


# ---------------------------------------------------------------------------
# Enrichment depth inference
# ---------------------------------------------------------------------------

def _get_enrichment_depth(enrichment: "EnrichmentBundle") -> str:
    """Determine enrichment depth from bundle.

    Uses enrichment_depth property if available (Terminal 1 interface),
    otherwise infers from has_* flags.
    """
    depth = getattr(enrichment, "enrichment_depth", None)
    if depth:
        return depth

    # Infer from has_* flags
    flags = [
        getattr(enrichment, "has_keyword_data", False),
        getattr(enrichment, "has_backlink_data", False),
        getattr(enrichment, "has_competitor_data", False),
        getattr(enrichment, "has_authority_data", False),
    ]
    count = sum(1 for f in flags if f)
    if count == 0:
        return "none"
    if count <= 2:
        return "partial"
    return "full"


# ---------------------------------------------------------------------------
# Explanation generator
# ---------------------------------------------------------------------------

_FACTOR_LABELS = {
    "keyword_data": "keyword ranking data",
    "backlink_profile": "backlink profile",
    "traffic_verified": "verified traffic estimates",
    "competitor_data": "competitor analysis",
    "authority_metrics": "domain authority metrics",
}


def build_confidence_explanation(
    boost_factors: list,
    penalty_factors: list,
    enrichment_depth: str,
    final_score: float,
) -> str:
    """Generate human-readable confidence explanation for the audit.

    Example outputs:
    - "Confidence: 82% — enhanced by keyword ranking data (+10%) and
       verified traffic estimates (+7%). Backlink profile not available."
    - "Confidence: 68% — structural analysis only. Confidence will increase
       with keyword ranking data, backlink profile, and traffic verification."
    """
    pct = int(final_score * 100)

    present = [f for f in boost_factors if f["present"]]
    absent = [f for f in boost_factors if not f["present"]]

    # No enrichment data at all
    if not present:
        missing_labels = [_FACTOR_LABELS.get(f["factor"], f["factor"]) for f in absent]
        if missing_labels:
            return (
                f"Confidence: {pct}% — structural analysis only. "
                f"Confidence will increase with {_join_list(missing_labels)}."
            )
        return f"Confidence: {pct}% — structural analysis only."

    # Some enrichment present
    boost_parts = []
    for f in present:
        label = _FACTOR_LABELS.get(f["factor"], f["factor"])
        if f["impact"] > 0:
            boost_parts.append(f"{label} (+{int(f['impact'] * 100)}%)")
        else:
            boost_parts.append(label)

    result = f"Confidence: {pct}% — enhanced by {_join_list(boost_parts)}"

    # Add penalties
    if penalty_factors:
        penalty_notes = [pf["detail"] for pf in penalty_factors]
        result += f". Adjusted for: {'; '.join(penalty_notes)}"

    result += "."

    # Note missing data sources
    if absent:
        missing_labels = [_FACTOR_LABELS.get(f["factor"], f["factor"]) for f in absent]
        result += f" {_join_list(missing_labels, capitalize=True)} not available."

    return result


def _join_list(items: list[str], capitalize: bool = False) -> str:
    """Join a list with commas and 'and'."""
    if not items:
        return ""
    if capitalize and items:
        items = list(items)
        items[0] = items[0][0].upper() + items[0][1:]
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"
