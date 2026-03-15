"""
seo_audit_worker.py

Primary intake and diagnostic engine for AutomationOS SEO Audit product.

This worker serves as the entry point for paid SEO audits, transforming
structured client inputs into a comprehensive, decision-grade diagnostic
artifact. It is designed to support audits priced at $500+ by producing
executive-ready analysis that drives clear business decisions.

Architecture Philosophy:
    This worker follows the same intake methodology used by senior consultants:
    selective, representative inputs are synthesized into actionable diagnosis.
    Exhaustive data collection is neither required nor desirable at the
    diagnostic stage — clarity of signal matters more than volume of data.

Input Design:
    The intake configuration accepts curated site signals rather than raw
    crawl data. This is intentional. A skilled diagnostician does not need
    every page to identify structural constraints. Representative samples,
    combined with key performance indicators, are sufficient to surface
    the primary failure modes limiting organic growth.

    Future enrichment via automated crawlers, SEMrush API, or browser agents
    will enhance input fidelity but will not change the diagnostic model.
    The architecture supports progressive input sophistication without
    requiring it for accurate diagnosis.

Output:
    A structured SEO Audit artifact containing:
    - Quantified health assessment
    - Prioritized issue identification with severity classification
    - Growth opportunity mapping
    - Actionable 30/90-day execution roadmaps
    - Generation metadata for quality assurance

This worker uses the shared LLM adapter for synthesis, maintaining
provider-agnostic execution controlled by the orchestrator.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from uuid import uuid4

from engine.llm.model_policy import get_audit_model, get_model_info
from engine.store.json_store import JsonStore
from engine._retry import llm_retry
from engine.crawl_evidence import build_evidence_block, calculate_health_score
from engine.workers.domain_profile_classifier import classify_domain, build_classification_context
from engine.workers.consistency_validator import validate_audit_coherence
from engine.workers.integrity_filter import run_integrity_filter

logger = logging.getLogger(__name__)


# =============================================================================
# LLM Response Parsing Infrastructure
# =============================================================================


class LLMParseFailure(Exception):
    """Raised when LLM output cannot be parsed after retry."""
    pass


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors.

    LLMParseFailure is never raised here — it comes from downstream parse
    helpers — so the retry_if_exception_type filter in llm_retry is sufficient
    to prevent retrying content failures.
    """
    return llm.generate(prompt, **kwargs)


def _escape_newlines_in_strings(text: str) -> str:
    """
    Replace literal newlines/CRs inside JSON string values with escape sequences.

    Uses a state machine to track string boundaries without regex so it handles
    nested escaped characters correctly.
    """
    result = []
    in_string = False
    i = 0
    while i < len(text):
        ch = text[i]
        if not in_string:
            result.append(ch)
            if ch == '"':
                in_string = True
        else:
            if ch == '\\':
                result.append(ch)
                i += 1
                if i < len(text):
                    result.append(text[i])
            elif ch == '"':
                in_string = False
                result.append(ch)
            elif ch == '\n':
                result.append('\\n')
            elif ch == '\r':
                result.append('\\r')
            else:
                result.append(ch)
        i += 1
    return ''.join(result)


def _repair_at_error_position(text: str, error_pos: int) -> str:
    """
    Escape an unescaped double quote near the JSON parse error position.

    "Expecting ',' delimiter" fires when a string ends prematurely at an
    interior unescaped quote. Walk backward from error_pos within a 100-char
    window to find the offending quote and escape it.

    Only acts when the error character looks like string content (alphanumeric,
    space, punctuation) — not when the error is at a JSON structural character
    like `}`, `]`, `,`, which indicates a different type of parse failure.
    """
    if error_pos <= 0 or error_pos >= len(text):
        return text
    # Only repair when error position is at a string-content character.
    # If the parser tripped on a structural character, an interior quote is not the cause.
    if text[error_pos] in ',}]:{[':
        return text

    window_start = max(0, error_pos - 100)
    prefix = text[window_start:error_pos]

    for i in range(len(prefix) - 1, -1, -1):
        if prefix[i] == '"':
            # Count preceding backslashes to determine if already escaped
            num_bs = 0
            j = i - 1
            while j >= 0 and prefix[j] == '\\':
                num_bs += 1
                j -= 1
            if num_bs % 2 == 0:
                # Unescaped — this is the premature string terminator
                escaped_prefix = prefix[:i] + '\\"' + prefix[i + 1:]
                return text[:window_start] + escaped_prefix + text[error_pos:]
    return text


def _extract_partial_array(text: str) -> list:
    """
    Extract complete JSON objects from a malformed array.

    Parses object-by-object, stopping at the first unparseable object.
    Returns whatever complete objects were found before the failure point.
    A partial result (5 of 7 issues) is better than zero issues crashing the pipeline.
    """
    text = text.strip()
    if not text.startswith('['):
        return []

    objects = []
    i = 1  # skip opening [

    while i < len(text):
        # Skip whitespace and commas between objects
        while i < len(text) and text[i] in ' \t\n\r,':
            i += 1

        if i >= len(text) or text[i] == ']':
            break

        if text[i] != '{':
            break  # unexpected token

        # Find this object's closing brace using depth counting
        depth = 0
        in_str = False
        j = i
        while j < len(text):
            c = text[j]
            if in_str:
                if c == '\\':
                    j += 1  # skip escape sequence
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        break
            j += 1

        if depth != 0:
            break  # unclosed object

        candidate = text[i:j + 1]
        try:
            obj = json.loads(_repair_llm_json(candidate))
            objects.append(obj)
        except (json.JSONDecodeError, ValueError):
            break  # stop at first unparseable object

        i = j + 1

    return objects


def _extract_partial_dict(text: str) -> dict:
    """
    Recover completed top-level key-value pairs from a truncated JSON object.

    If the LLM output was cut off mid-value the closing brace is missing.
    Walk the top-level structure to find the last completed pair (i.e. the last
    top-level comma), then close the dict at that point and parse it.

    Returns {} if nothing usable is found.
    """
    text = text.strip()
    if not text.startswith('{'):
        return {}

    depth = 0
    in_str = False
    last_top_comma = -1
    i = 0
    while i < len(text):
        c = text[i]
        if in_str:
            if c == '\\':
                i += 2
                continue
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in '{[':
                depth += 1
            elif c in '}]':
                depth -= 1
            elif c == ',' and depth == 1:
                last_top_comma = i
        i += 1

    if last_top_comma == -1:
        return {}

    candidate = text[:last_top_comma] + '}'
    try:
        return json.loads(_repair_llm_json(candidate))
    except (json.JSONDecodeError, ValueError):
        return {}


def _build_minimal_recommendations(issues: list, opportunities: list) -> dict:
    """
    Synthesise a minimal but structurally valid recommendations dict from
    already-parsed issues and opportunities.

    Used as the last-resort fallback when all JSON extraction strategies have
    failed for the recommendations response.  Produces a degraded-but-usable
    artifact so the audit can complete rather than crash.
    """
    high = [i for i in issues if isinstance(i, dict) and i.get("severity") == "high"]
    medium = [i for i in issues if isinstance(i, dict) and i.get("severity") == "medium"]

    def _label(issue: dict) -> str:
        cat = issue.get("category", "SEO issue")
        impact = issue.get("impact", "")
        return f"Address {cat}: {impact}" if impact else f"Address {cat}"

    immediate = [_label(i) for i in high[:3]]
    short_term = [_label(i) for i in medium[:3]]
    long_term = [
        o.get("description", "Expand content coverage")[:100]
        for o in opportunities[:3]
        if isinstance(o, dict)
    ]
    thirty_day = [_label(i) for i in (high + medium)[:5]]
    ninety_day = [
        o.get("description", "Build topical authority")[:100]
        for o in opportunities[:5]
        if isinstance(o, dict)
    ]

    return {
        "prioritization": {
            "immediate": immediate or ["Fix critical SEO issues identified in audit"],
            "short_term": short_term or ["Improve on-page optimisation"],
            "long_term": long_term or ["Build content depth and authority"],
        },
        "thirty_day_plan": thirty_day or ["Complete technical SEO fixes", "Optimise priority pages"],
        "ninety_day_plan": ninety_day or ["Develop content strategy", "Build internal linking structure"],
        "kpis_to_track": ["Organic search impressions", "Click-through rate", "Core Web Vitals"],
        "quick_wins": [_label(i) for i in high[:2]] or ["Optimise title tags and meta descriptions"],
    }


def _repair_llm_json(text: str) -> str:
    """
    Repair common LLM JSON issues before parsing.

    Fixes:
    - JavaScript comments (// and /* */)
    - Single quotes instead of double quotes
    - Unquoted property names (e.g., category: instead of "category":)
    - Trailing commas before } or ]
    - Literal newlines/CRs inside string values
    """
    # Remove single-line comments (// ...)
    text = re.sub(r'//[^\n]*', '', text)
    # Remove multi-line comments (/* ... */)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    # Replace single quotes with double quotes
    text = text.replace("'", '"')
    # Quote unquoted property names: word followed by colon after { , or newline
    text = re.sub(r'(?<=[\{\[,\n])\s*(\w+)\s*:', r' "\1":', text)
    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)
    # Escape literal newlines/CRs inside string values
    text = _escape_newlines_in_strings(text)
    return text


def _safe_parse_json(raw_response: str, context: str = "") -> dict | list:
    """
    Extract and parse JSON from an LLM response.

    Handles:
    - Clean JSON
    - JSON wrapped in ```json ... ``` fences
    - JSON wrapped in ``` ... ``` fences
    - Leading/trailing whitespace and newlines
    - JavaScript-style JSON (unquoted keys, trailing commas, comments)

    Args:
        raw_response: The raw LLM response text.
        context: Description of what we're parsing (for error messages).

    Returns:
        Parsed JSON as dict or list.

    Raises:
        LLMParseFailure: If JSON cannot be extracted or parsed.
    """
    if not raw_response or not raw_response.strip():
        raise LLMParseFailure(f"Empty LLM response for {context}")

    text = raw_response.strip()

    # Strip markdown fences
    fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Repair common LLM JSON issues before first parse attempt
    text = _repair_llm_json(text)

    # Try 1: standard parse after basic repair
    first_error: json.JSONDecodeError | None = None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        first_error = e

    # Try 1b: trim to JSON object/array boundaries
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue

    # Try 2: aggressive repair — escape the unescaped quote at the error position
    repaired = _repair_at_error_position(text, first_error.pos)
    if repaired != text:
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

    # Try 3: json5 handles JavaScript-style quirks natively (optional dependency)
    try:
        import json5  # type: ignore[import]
        return json5.loads(text)
    except ImportError:
        pass  # json5 not installed — fall through to next strategy
    except Exception:
        pass  # json5 parse failed — fall through to partial array extraction

    # Try 4: partial array extraction — recover complete objects before the failure
    if text.lstrip().startswith('['):
        partial = _extract_partial_array(text)
        if partial:
            logger.warning(
                f"Partial JSON extraction for {context}: recovered {len(partial)} objects"
            )
            return partial

    raise LLMParseFailure(
        f"Failed to parse JSON for {context}: {str(first_error)}\n"
        f"First 200 chars: {text[:200]}"
    )


def _validate_parsed_output(data, schema_name: str, required_fields: list, context: str = "") -> bool:
    """
    Validate parsed JSON against expected schema.

    Args:
        data: Parsed JSON (dict or list).
        schema_name: Name of the schema being validated.
        required_fields: List of required field names (for dicts) or
            required per-item fields (for lists).
        context: Description for error messages.

    Returns:
        True if valid.

    Raises:
        LLMParseFailure: If validation fails.
    """
    if schema_name == "analysis" and isinstance(data, dict):
        missing = [f for f in required_fields if f not in data or data[f] is None]
        if missing:
            raise LLMParseFailure(f"Analysis missing required fields {missing}: {context}")
        return True

    if schema_name in ("issues", "opportunities") and isinstance(data, list):
        if len(data) == 0:
            raise LLMParseFailure(f"{schema_name} returned empty list: {context}")
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise LLMParseFailure(f"{schema_name}[{i}] is not a dict: {context}")
            missing = [f for f in required_fields if f not in item]
            if missing:
                logger.warning(f"{schema_name}[{i}] missing fields {missing} — padding with defaults")
                for f in missing:
                    item[f] = "" if f != "severity" else "medium"
        return True

    if schema_name == "recommendations" and isinstance(data, dict):
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise LLMParseFailure(f"Recommendations missing required fields {missing}: {context}")
        return True

    raise LLMParseFailure(f"Unexpected data type for {schema_name}: {type(data).__name__}: {context}")

# =============================================================================
# $500 SEO AUDIT GUARANTEE
# =============================================================================
#
# Every paid audit produced by this system guarantees the following deliverables:
#
# [ ] PRIMARY CONSTRAINT IDENTIFICATION
#     - Isolation of the single structural factor most limiting organic growth
#     - Clear articulation of why this constraint blocks downstream progress
#
# [ ] EXPLICIT PRIORITIZATION
#     - Ranked ordering of what must be addressed first
#     - Severity classification (high/medium/low) for all identified issues
#
# [ ] DEPENDENCY-ORDERED EXECUTION LOGIC
#     - Clear specification of what cannot succeed until preconditions are met
#     - Prevention of wasted effort on actions blocked by upstream failures
#
# [ ] QUANTIFIED BUSINESS IMPACT MODELING
#     - Conservative traffic uplift projections across multiple scenarios
#     - Revenue and profit estimates tied to stated assumptions
#     - Transparent confidence scoring based on input completeness
#
# [ ] DECISION BOUNDARIES
#     - Explicit guidance on what to do next
#     - Equally explicit guidance on what NOT to do until dependencies resolve
#
# [ ] CONFIDENCE SCORING
#     - Numeric confidence tied directly to data completeness
#     - Clear documentation of which missing inputs reduce projection accuracy
#
# [ ] STANDALONE DIAGNOSTIC VALUE
#     - Report is actionable without purchasing additional services
#     - No artificial information gating or upsell pressure
#     - Can be handed directly to internal teams or third-party vendors
#
# [ ] EXECUTION-READY FORMAT
#     - Structured for immediate use as a work specification
#     - 30-day and 90-day action plans with specific deliverables
#     - KPIs defined for progress measurement
#
# -----------------------------------------------------------------------------
# WHY THIS AUDIT IS WORTH $500+
# -----------------------------------------------------------------------------
#
# 1. DIAGNOSTIC CLARITY OVER DATA VOLUME
#    - A 10,000-page crawl export does not tell you what to fix first
#    - This audit does
#
# 2. PREVENTS MISALLOCATED EXECUTION SPEND
#    - Most SEO programs fail from mis-sequencing, not lack of effort
#    - Correct diagnosis prevents $10K+ in wasted implementation
#
# 3. MIRRORS SENIOR CONSULTANT METHODOLOGY
#    - Same framework used by $500/hr strategy consultants
#    - Synthesizes signals into decisions, not lists into paralysis
#
# 4. DECISION-GRADE, NOT INFORMATION-GRADE
#    - Output is a decision document, not a reference document
#    - Reader knows exactly what to do after reading
#
# =============================================================================


# =============================================================================
# AUDIT INTAKE CONTRACT (PAID AUDITS)
# =============================================================================
#
# This section defines the input contract for paid SEO audits.
# The diagnostic model is designed to produce valid, actionable output
# across a range of input completeness levels.
#
# -----------------------------------------------------------------------------
# REQUIRED INPUTS (audit will not proceed without these)
# -----------------------------------------------------------------------------
#
# - domain: string
#     The primary domain under audit (e.g., "example.com")
#
# - page_samples: list of dicts (minimum 1 required)
#     Representative pages spanning key site sections
#     Each entry: {url, title, word_count}
#
# - At least ONE traffic-related signal must be present:
#     - estimated_monthly_traffic (in observed_inputs or estimated_inputs)
#     - OR client-provided traffic data
#
# -----------------------------------------------------------------------------
# INPUT PROVENANCE CATEGORIES
# -----------------------------------------------------------------------------
#
# All numeric inputs must be explicitly categorized by source:
#
# 1. OBSERVED_INPUTS
#    - Data directly sampled or measured from the site
#    - Highest confidence level
#    - Examples: page count from sitemap, SSL status, mobile-friendly test
#
# 2. ESTIMATED_INPUTS
#    - Data inferred from third-party tools or heuristics
#    - Medium confidence level
#    - Examples: traffic estimates from SEMrush/Ahrefs, backlink counts
#
# 3. CLIENT_ASSUMPTIONS
#    - Business context provided by the client
#    - Confidence depends on client accuracy
#    - Examples: conversion rate, average order value, revenue targets
#
# -----------------------------------------------------------------------------
# DEFAULT ASSUMPTIONS (applied when optional data is missing)
# -----------------------------------------------------------------------------
#
# - Conversion rate: 1.5% (conservative industry benchmark)
# - Value per conversion: $150 (blended lead gen / e-commerce assumption)
# - Gross margin: 60% (typical for service businesses)
# - Traffic estimates: derived from backlink/domain age signals if not provided
#
# All defaults are labeled as conservative assumptions in the audit artifact.
#
# -----------------------------------------------------------------------------
# CONFIDENCE IMPACT MATRIX
# -----------------------------------------------------------------------------
#
# Missing Input                    | Confidence Impact | Validity Impact
# ---------------------------------|-------------------|----------------
# Actual traffic data              | -25%              | None
# Conversion rate data             | -15%              | None
# Revenue/AOV data                 | -10%              | None
# GSC impressions/CTR              | -10%              | None
# Fewer than 5 page samples        | -15%              | None
# Missing health score             | -10%              | None
# No executive diagnosis           | -10%              | None
#
# CRITICAL: No combination of missing optional inputs invalidates an audit.
# Reduced confidence affects projection precision, not diagnostic validity.
#
# =============================================================================


# -----------------------------------------------------------------------------
# Conservative Default Values
# -----------------------------------------------------------------------------
# These defaults are explicitly labeled for transparency in all downstream use.
# They represent conservative industry benchmarks, not optimistic projections.

CONSERVATIVE_DEFAULTS = {
    "health_score": 55,
    "health_score_label": "estimated (conservative default)",
    "conversion_rate": 0.015,
    "conversion_rate_label": "1.5% (conservative industry benchmark)",
    "value_per_conversion": 150.0,
    "value_per_conversion_label": "$150 (blended lead gen / e-commerce assumption)",
    "gross_margin": 0.60,
    "gross_margin_label": "60% (typical for service businesses)",
}


# -----------------------------------------------------------------------------
# Audit Intake Configuration
# -----------------------------------------------------------------------------
# This section defines the diagnostic input layer for SEO audits.
#
# IMPORTANT: All inputs are now explicitly categorized by provenance:
# - observed_inputs: directly measured or sampled (high confidence)
# - estimated_inputs: inferred from tools or heuristics (medium confidence)
# - client_assumptions: business context from client (variable confidence)
#
# This separation ensures all downstream calculations can trace their
# data sources and appropriately caveat any projections.


PENDING_AUDITS = [
    {
        "domain": "liveoakyard.com",

        # ---------------------------------------------------------------------
        # OBSERVED INPUTS
        # Data directly sampled or measured from the site
        # Confidence: HIGH - these are factual observations
        # ---------------------------------------------------------------------
        "observed_inputs": {
            "has_ssl": True,
            "mobile_friendly": True,
            "pages_analyzed": 12,
            "crawl_source": "manual",
            "page_samples": [
                {"url": "/", "title": "Lawn Care Services", "word_count": 650},
                {"url": "/lawn-mowing", "title": "Lawn Mowing", "word_count": 420},
                {"url": "/services/landscaping", "title": "LandScaping", "word_count": 380},
                {"url": "/blog", "title": "Blog", "word_count": 450},
                {"url": "/contact", "title": "Contact", "word_count": 380},
            ],
        },

        # ---------------------------------------------------------------------
        # ESTIMATED INPUTS
        # Data inferred from third-party tools or heuristics
        # Confidence: MEDIUM - subject to tool accuracy and timing
        # ---------------------------------------------------------------------
        "estimated_inputs": {
            "estimated_domain_age_years": 5,
            "estimated_monthly_traffic": 15000,
            "traffic_source": "third_party_estimate",
            "backlink_estimate": 250,
            "indexed_pages_estimate": 150,
        },

        # ---------------------------------------------------------------------
        # CLIENT ASSUMPTIONS
        # Business context provided by the client
        # Confidence: VARIABLE - depends on client data accuracy
        # ---------------------------------------------------------------------
        "client_assumptions": {
            "known_constraints": [
                "WordPress CMS",
                "Shared hosting",
                "Limited development resources",
            ],
            "conversion_rate": 0.02,
            "average_order_value": 120,
            "gross_margin": 0.55,
            "intake_notes": "Seasonal demand; strong word-of-mouth but weak online lead flow.",
        },
    },
]


# -----------------------------------------------------------------------------
# Intake Validation
# -----------------------------------------------------------------------------


class IntakeValidationError(Exception):
    """Raised when audit intake fails minimum requirements."""
    pass


def _validate_intake(domain_config: dict) -> list:
    """
    Validate that minimum required inputs are present.

    This check runs BEFORE any audit generation begins.
    If validation fails, the audit is not created and an error is raised.

    Required inputs:
    - domain (non-empty string)
    - at least 1 page_sample
    - at least 1 traffic-related signal

    Args:
        domain_config: The intake configuration to validate.

    Returns:
        List of confidence notes/caveats based on input completeness.

    Raises:
        IntakeValidationError: If minimum requirements are not met.
    """
    errors = []
    confidence_notes = []

    domain = domain_config.get("domain", "").strip()
    if not domain:
        errors.append("REQUIRED: domain must be a non-empty string")

    observed = domain_config.get("observed_inputs", {})
    page_samples = observed.get("page_samples", [])

    scrape_meta = domain_config.get("scrape_metadata", {})
    scraper_limited = (
        scrape_meta.get("possible_bot_blocking")
        or scrape_meta.get("possible_js_rendering")
    )
    min_pages = 1

    if len(page_samples) < min_pages:
        errors.append(f"REQUIRED: at least {min_pages} page_samples (found {len(page_samples)})")
    elif len(page_samples) < 3 and scraper_limited:
        confidence_notes.append(
            f"Only {len(page_samples)} page(s) accessible (bot-blocking or JS-rendering detected). "
            f"Audit based on limited data."
        )
    elif len(page_samples) < 5:
        confidence_notes.append(f"Limited page sample size ({len(page_samples)} pages) may reduce issue detection accuracy")

    # Blocked pages classifier note
    blocked_count = scrape_meta.get("blocked_count", 0)
    if blocked_count > 0:
        blocked_list = scrape_meta.get("blocked_pages", [])
        # Group by category
        cf_count = sum(1 for b in blocked_list if b.get("blocked_reason", "").startswith("cloudflare"))
        captcha_count = sum(1 for b in blocked_list
                           if b.get("blocked_reason", "") in ("recaptcha", "hcaptcha", "generic_captcha"))
        other_count = blocked_count - cf_count - captcha_count
        parts = []
        if cf_count:
            parts.append(f"Cloudflare: {cf_count}")
        if captcha_count:
            parts.append(f"CAPTCHA: {captcha_count}")
        if other_count:
            parts.append(f"other: {other_count}")
        detail = ", ".join(parts) if parts else "various"
        confidence_notes.append(
            f"{blocked_count} page(s) blocked by bot detection ({detail}). "
            f"Audit based on accessible pages only."
        )

    # Stealth retry results note
    stealth_stats = scrape_meta.get("stealth_retry_stats", {})
    if stealth_stats:
        total_attempted = sum(s.get("attempted", 0) for s in stealth_stats.values())
        total_resolved = sum(s.get("resolved", 0) for s in stealth_stats.values())
        if total_attempted > 0:
            resolved_details = [
                f"{reason}: {s['resolved']}"
                for reason, s in sorted(stealth_stats.items())
                if s.get("resolved", 0) > 0
            ]
            detail_str = f" ({', '.join(resolved_details)})" if resolved_details else ""
            confidence_notes.append(
                f"Stealth fetcher resolved {total_resolved}/{total_attempted} "
                f"blocked page(s){detail_str}."
            )

    estimated = domain_config.get("estimated_inputs", {})
    client = domain_config.get("client_assumptions", {})

    has_traffic_signal = (
        estimated.get("estimated_monthly_traffic") is not None or
        client.get("actual_monthly_traffic") is not None
    )

    if not has_traffic_signal:
        errors.append("REQUIRED: at least one traffic signal (estimated_monthly_traffic or actual_monthly_traffic)")

    traffic_source = estimated.get("traffic_source", "assumed")
    if traffic_source == "assumed":
        confidence_notes.append("Traffic data is assumed, not measured or estimated from tools")
    elif traffic_source == "third_party_estimate":
        confidence_notes.append("Traffic estimates from third-party tools may vary \u00b150% from actual")

    if estimated.get("backlink_estimate") is None:
        confidence_notes.append("No backlink data provided; authority assessment is limited")

    if client.get("conversion_rate") is None:
        confidence_notes.append(f"Using default conversion rate ({CONSERVATIVE_DEFAULTS['conversion_rate_label']}); provide actual rate for better ROI accuracy")

    if client.get("average_order_value") is None:
        confidence_notes.append(f"Using default value per conversion ({CONSERVATIVE_DEFAULTS['value_per_conversion_label']}); provide actual AOV for better ROI accuracy")

    if errors:
        error_msg = "Intake validation failed:\n  - " + "\n  - ".join(errors)
        raise IntakeValidationError(error_msg)

    return confidence_notes


# -----------------------------------------------------------------------------
# Timestamp Utilities
# -----------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string for audit record-keeping."""
    return datetime.now(timezone.utc).isoformat()


def _new_uuid() -> str:
    """Generate a unique identifier for audit artifacts and issue tracking."""
    return str(uuid4())


# -----------------------------------------------------------------------------
# Input Normalization
# -----------------------------------------------------------------------------


def _normalize_inputs(domain_config: dict) -> dict:
    """
    Normalize intake configuration into a flat inputs structure for prompts.

    This function merges observed_inputs, estimated_inputs, and client_assumptions
    into a single structure while preserving provenance metadata.

    Args:
        domain_config: The raw intake configuration.

    Returns:
        Normalized inputs dict with provenance tracking.
    """
    observed = domain_config.get("observed_inputs", {})
    estimated = domain_config.get("estimated_inputs", {})
    client = domain_config.get("client_assumptions", {})

    inputs = {
        "crawl_source": observed.get("crawl_source", "none"),
        "pages_analyzed": observed.get("pages_analyzed", 0),
        "page_samples": observed.get("page_samples", []),
        "inaccessible_pages": observed.get("inaccessible_pages", []),
        "site_signals": {
            "has_ssl": observed.get("has_ssl"),
            "mobile_friendly": observed.get("mobile_friendly"),
            "estimated_domain_age_years": estimated.get("estimated_domain_age_years"),
            "estimated_monthly_traffic": estimated.get("estimated_monthly_traffic"),
            "backlink_estimate": estimated.get("backlink_estimate"),
            "indexed_pages_estimate": estimated.get("indexed_pages_estimate"),
        },
        "known_constraints": client.get("known_constraints", []),
        "traffic_source": estimated.get("traffic_source", "assumed"),
    }

    # Copy crawl metrics from scrape_metadata if available
    scrape_metadata = domain_config.get("scrape_metadata", {})
    if scrape_metadata.get("crawl_metrics"):
        inputs["crawl_metrics"] = scrape_metadata["crawl_metrics"]

    # Visibility signals (Signals 1-5) for prompt injection
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    inputs["visibility_signals"] = {
        "local_trust": domain_config.get("local_trust"),
        "brand_serp": domain_config.get("brand_serp"),
        "social_presence": domain_config.get("social_presence"),
        "nap_consistency": domain_config.get("nap_consistency"),
        "conversion_readiness": domain_config.get("conversion_readiness"),
    }

    return inputs


def _build_intake_provenance(domain_config: dict, confidence_notes: list) -> dict:
    """
    Build the intake provenance object for the audit artifact.

    This object documents the source and confidence level of all inputs,
    enabling downstream consumers to appropriately caveat projections.

    Args:
        domain_config: The intake configuration.
        confidence_notes: List of caveats from validation.

    Returns:
        Intake provenance dict.
    """
    observed = domain_config.get("observed_inputs", {})
    estimated = domain_config.get("estimated_inputs", {})

    page_count = len(observed.get("page_samples", []))
    crawl_source = observed.get("crawl_source", "none")

    if crawl_source == "none" or page_count == 0:
        crawl_depth = "none"
    elif page_count < 10:
        crawl_depth = "sampled"
    elif page_count < 50:
        crawl_depth = "partial"
    else:
        crawl_depth = "full"

    traffic_source = estimated.get("traffic_source", "assumed")

    # Check for scraper limitation flags
    scrape_metadata = domain_config.get("scrape_metadata", {})
    scraper_limitations = scrape_metadata.get("scraper_limitations", [])
    if scrape_metadata.get("possible_bot_blocking"):
        confidence_notes.append(
            "Possible bot-blocking detected: HTTP errors may be false positives. "
            "Do not treat HTTP error codes as the primary constraint."
        )
    if scrape_metadata.get("possible_js_rendering"):
        confidence_notes.append(
            "JS framework markers detected: page content may be incomplete. "
            "Low word counts may reflect JS-rendering limitations, not actual thin content."
        )
    for limitation in scraper_limitations:
        if limitation not in confidence_notes:
            confidence_notes.append(limitation)

    return {
        "crawl_depth": crawl_depth,
        "traffic_source": traffic_source,
        "confidence_notes": confidence_notes,
        "last_intake_revision_at": _now_iso(),
        "possible_bot_blocking": scrape_metadata.get("possible_bot_blocking", False),
        "possible_js_rendering": scrape_metadata.get("possible_js_rendering", False),
        "input_categories": {
            "observed_fields": list(observed.keys()),
            "estimated_fields": list(estimated.keys()),
            "client_fields": list(domain_config.get("client_assumptions", {}).keys()),
        },
    }


# -----------------------------------------------------------------------------
# Diagnostic Prompt Construction
# -----------------------------------------------------------------------------


def _build_provenance_context(inputs: dict, provenance: dict, serp_evidence: dict = None) -> str:
    """
    Build a provenance context string for inclusion in prompts.

    This ensures the LLM understands the confidence level of inputs
    and does not generate claims beyond what the data supports.

    Args:
        inputs: Normalized inputs dict.
        provenance: Intake provenance dict.
        serp_evidence: Optional SERP enrichment data from SearXNG.

    Returns:
        Formatted provenance context string.
    """
    lines = [
        "DATA PROVENANCE AND CONFIDENCE:",
        f"  - Crawl depth: {provenance.get('crawl_depth', 'unknown')}",
        f"  - Traffic data source: {provenance.get('traffic_source', 'unknown')}",
    ]

    confidence_notes = provenance.get("confidence_notes", [])
    if confidence_notes:
        lines.append("  - Confidence caveats:")
        for note in confidence_notes:
            lines.append(f"      * {note}")

    # Append SERP intelligence when available
    if serp_evidence and isinstance(serp_evidence, dict):
        queries = serp_evidence.get("queries", {})

        site_index = queries.get("site_index", {})
        indexed = site_index.get("result_count", 0)
        if indexed > 0:
            lines.append(f"  - Indexed pages (SearXNG): ~{indexed}")

        branded = queries.get("branded", {})
        if branded:
            present = branded.get("target_present", False)
            if present:
                pos = branded.get("target_position")
                pos_note = f" (position {pos})" if pos else ""
                lines.append(f"  - Branded SERP presence: Yes{pos_note}")
            else:
                lines.append("  - Branded SERP presence: No (domain does not appear in top results for its own brand name)")

        competitive = queries.get("competitive", {})
        competitors = competitive.get("competitors", [])
        if competitors:
            # Normalize: competitors may be dicts or plain strings
            comp_names = [
                c["domain"] if isinstance(c, dict) else c
                for c in competitors[:5]
            ]
            lines.append(f"  - SERP competitors (from search results only): {', '.join(comp_names)}")
            lines.append("    NOTE: These competitors were observed in SERP results, not inferred. Only reference them as 'domains that currently rank for related queries'.")
            lines.append("    Distinguish DIRECT competitors (similar services) from INFORMATIONAL competitors (publishers/platforms). If primarily informational publishers, note this suggests an opportunity — few direct service providers competing, but the audited site does not yet position itself as the service-oriented alternative.")

    # Page count for limited-sample guardrails
    page_samples = inputs.get("page_samples", [])
    n_pages = len(page_samples)
    if n_pages > 0:
        lines.append(f"  - Pages in sample: {n_pages}")

    # Include structural crawl metrics when available
    crawl_metrics = inputs.get("crawl_metrics", {})
    if crawl_metrics:
        depth_dist = crawl_metrics.get("depth_distribution", {})
        if depth_dist:
            depth_str = ", ".join(
                f"depth {k}: {v}" for k, v in sorted(depth_dist.items())
            )
            lines.append(f"  - Crawl depth distribution: {depth_str}")
        orphan_count = crawl_metrics.get("orphan_page_count", 0)
        if orphan_count > 0:
            lines.append(f"  - Orphan pages (no inbound links): {orphan_count}")
        pct_thin = crawl_metrics.get("pct_thin_pages", 0)
        if pct_thin > 20:
            lines.append(f"  - Thin content warning: {pct_thin:.0f}% of pages under 400 words")

    lines.append("")
    lines.append("IMPORTANT INSTRUCTIONS:")
    lines.append("  - Do NOT claim precision beyond what the input data supports")
    lines.append("  - Use hedging language (e.g., 'likely', 'estimated', 'approximately') for uncertain metrics")
    lines.append("  - If traffic data is estimated, acknowledge this in your analysis")
    lines.append("  - Focus on directional insights rather than specific numbers when data is limited")

    # When sample is very small, add strict guardrails against sitewide generalizations
    if 0 < n_pages < 3:
        lines.append("")
        lines.append("LIMITED SAMPLE GUARDRAILS (MANDATORY — only {n} page(s) were crawled):".format(n=n_pages))
        lines.append("  - NEVER use 'sitewide', 'across the site', 'all pages', or 'entire site' — say 'in the sampled page(s)' instead")
        lines.append("  - NEVER generalize from this sample to pages not crawled")
        lines.append("  - Frame every finding as 'observed in the crawled sample' not as a definitive site assessment")
        lines.append("  - Do NOT claim issues exist on pages you have not seen")
        lines.append("  - If a pattern appears in the sample, say 'the sampled page shows…' not 'the site has…'")

    return "\n".join(lines)


def _build_analysis_prompt(domain: str, inputs: dict, provenance: dict, semrush_bundle: dict = None, domain_classification: dict = None, serp_evidence: dict = None, business_profile: dict = None) -> str:
    """Construct primary diagnostic prompt with full crawl evidence."""
    page_samples = inputs.get("page_samples", [])
    site_signals = inputs.get("site_signals", {})
    constraints = inputs.get("known_constraints", [])

    # Build evidence block from raw crawl data
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    _vis = inputs.get("visibility_signals", {})
    evidence = build_evidence_block({
        "domain": domain,
        "observed_inputs": {
            "page_samples": page_samples,
            "crawl_source": inputs.get("crawl_source", "unknown"),
            "has_ssl": site_signals.get("has_ssl"),
            "has_robots_txt": site_signals.get("has_robots_txt"),
            "has_sitemap": site_signals.get("has_sitemap"),
            "mobile_friendly": site_signals.get("mobile_friendly"),
        },
        "local_trust": _vis.get("local_trust"),
        "brand_serp": _vis.get("brand_serp"),
        "social_presence": _vis.get("social_presence"),
        "nap_consistency": _vis.get("nap_consistency"),
        "conversion_readiness": _vis.get("conversion_readiness"),
    }, semrush_bundle=semrush_bundle)

    constraints_text = "\n".join([f"  - {c}" for c in constraints]) if constraints else "  - None specified"
    provenance_context = _build_provenance_context(inputs, provenance, serp_evidence=serp_evidence)

    # Domain classification context (if available)
    classification_context = ""
    if domain_classification:
        classification_context = build_classification_context(domain_classification)
        if classification_context:
            classification_context = f"\n{classification_context}\n"

    # Business profile context (LLM-generated semantic understanding)
    if isinstance(business_profile, dict) and business_profile.get("summary"):
        bp_block = (
            f"\nBUSINESS PROFILE (from crawl analysis):\n"
            f"  {business_profile['summary']}\n"
        )
        classification_context = classification_context + bp_block

    return f"""You are an expert SEO consultant performing a comprehensive audit for: {domain}

{provenance_context}
{classification_context}
{evidence}

Known Constraints:
{constraints_text}

Based ONLY on the crawl evidence above, provide your analysis.

CRITICAL: Binary signals (Mobile-friendly, SSL, robots.txt) marked with \u2717 are WEAKNESSES, not strengths.
If a signal shows \u2717, it MUST NOT appear as a strength under any framing (e.g., "potential for improvement").
Only signals marked \u2713 may be listed as strengths.

Respond with ONLY valid JSON. No markdown fences. No commentary. No text before or after the JSON.

{{"overall_health_score": 50, "summary": "2-3 sentence executive summary referencing specific URLs and metrics.", "primary_risks": ["risk 1 citing specific URLs or statistics", "risk 2", "risk 3"], "primary_strengths": ["strength 1 based on observable signals", "strength 2"]}}

RULES:
- overall_health_score must be a number, not a string
- primary_risks: 3-5 items, each MUST cite specific URLs or statistics from the crawl data
- primary_strengths: 2-4 items, each based on observable signals marked \u2713
- Do NOT list risks that are not observable in the evidence
- Use hedged language for uncertain metrics
- Limit parenthetical citations to TWO per section. Consolidate data limitations into a single note.
- The primary constraint must be based on what you CAN observe in the crawled pages, not on what the crawler could not access. Crawl access limitations are a scraper artifact, not a confirmed site structural problem.
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words", "minimum indexable threshold", "competitive ranking typically requires X words", or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Avoid generic SEO explanations. Use specific numbers, specific pages, specific competitors.
BAD: "Improving content depth will likely improve rankings."
GOOD: "Your three core service pages average 210 words while the top three competitors average 870-1,200 words. Until those pages reach comparable topical coverage, Google is unlikely to treat them as authoritative landing pages."
Rules: Numbers over adjectives ("210 words" not "thin content"). Constraints over lists (primary constraint, not 10 things to fix). Cause over description ("thin pages prevent topical authority interpretation" not "pages are thin")."""


def _build_issues_prompt(domain: str, inputs: dict, provenance: dict, semrush_bundle: dict = None, domain_classification: dict = None, serp_evidence: dict = None, business_profile: dict = None) -> str:
    """Construct issue identification prompt with full crawl evidence."""
    site_signals = inputs.get("site_signals", {})
    provenance_context = _build_provenance_context(inputs, provenance, serp_evidence=serp_evidence)

    # Build evidence block from raw crawl data
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    _vis = inputs.get("visibility_signals", {})
    page_samples = inputs.get("page_samples", [])
    evidence = build_evidence_block({
        "domain": domain,
        "observed_inputs": {
            "page_samples": page_samples,
            "crawl_source": inputs.get("crawl_source", "unknown"),
            "has_ssl": site_signals.get("has_ssl"),
            "has_robots_txt": site_signals.get("has_robots_txt"),
            "has_sitemap": site_signals.get("has_sitemap"),
            "mobile_friendly": site_signals.get("mobile_friendly"),
        },
        "local_trust": _vis.get("local_trust"),
        "brand_serp": _vis.get("brand_serp"),
        "social_presence": _vis.get("social_presence"),
        "nap_consistency": _vis.get("nap_consistency"),
        "conversion_readiness": _vis.get("conversion_readiness"),
    }, semrush_bundle=semrush_bundle)

    # Domain classification context
    classification_context = ""
    if domain_classification:
        classification_context = build_classification_context(domain_classification)
        if classification_context:
            classification_context = f"\n{classification_context}\n"

    # Business profile context (LLM-generated semantic understanding)
    if isinstance(business_profile, dict) and business_profile.get("summary"):
        bp_block = (
            f"\nBUSINESS PROFILE (from crawl analysis):\n"
            f"  {business_profile['summary']}\n"
        )
        classification_context = classification_context + bp_block

    return f"""You are an expert SEO consultant identifying specific issues for: {domain}

{provenance_context}
{classification_context}
{evidence}

Based on the crawl evidence above, identify 5-8 specific SEO issues.

RULES:
- Every issue MUST reference specific URLs from the evidence table
- Do NOT claim issues that contradict the evidence (e.g., do not claim slow load times if avg response is under 500ms)
- Do NOT invent issues about pages not in the crawl data
- If the evidence shows a metric is healthy, do not list it as an issue
- "Observed in sampled pages" is NOT valid evidence. Cite actual URLs and numbers.

Respond with ONLY valid JSON. No markdown fences. No commentary. No text before or after the JSON.

[{{"category": "technical", "severity": "high", "impact": "one sentence on business impact", "evidence": ["specific URL or metric from crawl data"], "explanation": "why this matters for SEO", "fix_guidance": "specific steps to resolve"}}]

RULES FOR JSON:
- Return 5-8 issues as a JSON array
- category must be one of: technical, content, on-page, off-page, ux
- severity must be one of: low, medium, high
- evidence must contain at least 1 item citing actual URLs or statistics from the crawl data
- Do NOT invent issues for unobserved parts of the site
- Each issue may reference at most TWO specific URLs. Do NOT scatter data caveats across issues.
- Do NOT list "crawl access", "crawlability", or "pages not reachable" as an issue category. Those are scraper limitations, not confirmed site problems. Focus on what IS observable in the crawled pages.
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words", "minimum indexable threshold", or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Use specific numbers, specific pages, specific competitors. Numbers over adjectives. Constraints over lists. Cause over description."""


def _build_opportunities_prompt(domain: str, inputs: dict, provenance: dict, semrush_bundle: dict = None, domain_classification: dict = None, serp_evidence: dict = None, business_profile: dict = None) -> str:
    """Construct opportunity identification prompt with full crawl evidence."""
    site_signals = inputs.get("site_signals", {})
    provenance_context = _build_provenance_context(inputs, provenance, serp_evidence=serp_evidence)

    # Build evidence block from raw crawl data
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    _vis = inputs.get("visibility_signals", {})
    page_samples = inputs.get("page_samples", [])
    evidence = build_evidence_block({
        "domain": domain,
        "observed_inputs": {
            "page_samples": page_samples,
            "crawl_source": inputs.get("crawl_source", "unknown"),
            "has_ssl": site_signals.get("has_ssl"),
            "has_robots_txt": site_signals.get("has_robots_txt"),
            "has_sitemap": site_signals.get("has_sitemap"),
            "mobile_friendly": site_signals.get("mobile_friendly"),
        },
        "local_trust": _vis.get("local_trust"),
        "brand_serp": _vis.get("brand_serp"),
        "social_presence": _vis.get("social_presence"),
        "nap_consistency": _vis.get("nap_consistency"),
        "conversion_readiness": _vis.get("conversion_readiness"),
    }, semrush_bundle=semrush_bundle)

    # Domain classification context
    classification_context = ""
    if domain_classification:
        classification_context = build_classification_context(domain_classification)
        if classification_context:
            classification_context = f"\n{classification_context}\n"

    # Business profile context (LLM-generated semantic understanding)
    if isinstance(business_profile, dict) and business_profile.get("summary"):
        bp_block = (
            f"\nBUSINESS PROFILE (from crawl analysis):\n"
            f"  {business_profile['summary']}\n"
        )
        classification_context = classification_context + bp_block

    return f"""You are an expert SEO consultant identifying growth opportunities for: {domain}

{provenance_context}
{classification_context}
{evidence}

Based on the crawl evidence above, identify 4-6 specific growth opportunities.

RULES:
- Every opportunity MUST relate to the actual content visible in the crawl evidence
- Use real page topics (e.g., "Expand /blog/highest-rtp-slots-guide from 28 words to 1500+")
- Do NOT use generic bracket placeholders like [Primary Service] or [Product Category]
- The site type and content focus are visible in the evidence \u2014 use them
- Do not overstate potential gains. Use conservative estimates.

Respond with ONLY valid JSON. No markdown fences. No commentary. No text before or after the JSON.

[{{"type": "content", "intent": "informational", "description": "what the opportunity is and why it matters, referencing specific pages", "suggested_pages": ["/page-idea-1", "/page-idea-2"]}}]

RULES FOR JSON:
- Return 4-6 opportunities as a JSON array
- type must be one of: content, technical, monetization
- intent must be one of: informational, commercial
- suggested_pages: 2-3 items each. Use actual URL paths from the crawl data when suggesting existing page optimization. Use descriptive titles for new content proposals.
- Do NOT overstate potential gains
- Each opportunity includes ONE evidence summary sentence. Limit parenthetical citations to TWO.
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words" or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Use specific numbers, specific pages, specific competitors. Numbers over adjectives. Constraints over lists. Cause over description."""


def _build_recommendations_prompt(domain: str, analysis: dict, issues: list, opportunities: list, provenance: dict, serp_evidence: dict = None) -> str:
    """
    Construct the execution planning prompt for actionable recommendations.

    Args:
        domain: The domain under audit.
        analysis: Synthesized health assessment from initial diagnosis.
        issues: Identified issues with severity classification.
        opportunities: Mapped growth opportunities.
        provenance: Intake provenance for confidence context.

    Returns:
        A structured prompt designed to elicit execution-ready recommendations.
    """
    issues_summary = "\n".join([
        f"  - [{i.get('severity', 'medium')}] {i.get('category', 'general')}: {i.get('impact', 'Unknown impact')}"
        for i in issues[:5]
    ])

    opps_summary = "\n".join([
        f"  - [{o.get('type', 'content')}] {o.get('description', 'Unknown')[:50]}..."
        for o in opportunities[:4]
    ])

    provenance_context = _build_provenance_context({}, provenance, serp_evidence=serp_evidence)

    health_score = analysis.get("overall_health_score", CONSERVATIVE_DEFAULTS["health_score"])

    return f"""You are an expert SEO consultant creating an action plan for: {domain}

{provenance_context}

CURRENT STATE:
Health Score: {health_score}/100 (estimated)
Summary: {analysis.get('summary', 'No summary available')}

TOP ISSUES:
{issues_summary}

TOP OPPORTUNITIES:
{opps_summary}

Create a prioritized action plan based on the issues and opportunities above.

Respond with ONLY valid JSON. No markdown fences. No commentary. No text before or after the JSON.

{{"prioritization": {{"immediate": ["action 1", "action 2"], "short_term": ["action 1", "action 2"], "long_term": ["action 1"]}}, "thirty_day_plan": ["step 1", "step 2", "step 3"], "ninety_day_plan": ["step 1", "step 2", "step 3"], "kpis_to_track": ["KPI 1", "KPI 2", "KPI 3"], "quick_wins": ["quick win 1", "quick win 2"]}}

RULES:
- thirty_day_plan: 3-5 specific, actionable steps referencing actual site pages where possible
- ninety_day_plan: 3-5 strategic steps building on the 30-day foundation
- kpis_to_track: 3-5 measurable indicators. Reference crawl-derived signals, not assumed traffic baselines.
- quick_wins: 2-3 low-effort, high-impact actions
- All items must be grounded in the provided data. Do not reference metrics you don't have.
- Frame projected outcomes as estimates, not guarantees.
- Limit parenthetical citations to TWO per recommendation. Place global data limitations in a single note.
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words" or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Use specific numbers, specific pages, specific competitors. Numbers over adjectives. Constraints over lists. Cause over description."""


# -----------------------------------------------------------------------------
# Response Parsing and Structuring
# -----------------------------------------------------------------------------


def _parse_analysis_response(llm_response: str, provenance: dict) -> dict:
    """Parse analysis JSON response into structured analysis dict."""
    confidence_level = "estimated"
    if provenance.get("crawl_depth") == "full" and provenance.get("traffic_source") == "client_provided":
        confidence_level = "calculated"

    data = _safe_parse_json(llm_response, context="analysis")
    _validate_parsed_output(data, "analysis",
        ["overall_health_score", "summary", "primary_risks", "primary_strengths"],
        context="analysis")

    # Ensure health_score is numeric
    health_score = data.get("overall_health_score", 50)
    if isinstance(health_score, str):
        match = re.search(r'\d+', health_score)
        health_score = int(match.group()) if match else 50

    return {
        "overall_health_score": health_score,
        "health_score_confidence": confidence_level,
        "summary": str(data.get("summary", "Analysis completed."))[:500],
        "primary_risks": data.get("primary_risks", []),
        "primary_strengths": data.get("primary_strengths", []),
    }


_PROMPT_LEAK_PATTERNS = (
    "return only valid json",
    "matches the specified schema",
    "array of objects",
    "respond with only valid json",
    "could not be parsed",
    "previous response was not valid",
    "exact schema",
    "schema-only prompt",
)


def _contains_prompt_leak(text: str) -> bool:
    """Check if text contains leaked LLM prompt/error language."""
    if not isinstance(text, str):
        return False
    lower = text.lower()
    return any(pattern in lower for pattern in _PROMPT_LEAK_PATTERNS)


def _issue_is_contaminated(item: dict) -> bool:
    """Return True if any text field in an issue contains prompt leak artifacts."""
    for field in ("category", "impact", "explanation", "fix_guidance"):
        if _contains_prompt_leak(str(item.get(field, ""))):
            return True
    evidence = item.get("evidence", [])
    if isinstance(evidence, str):
        evidence = [evidence]
    if isinstance(evidence, list):
        for e in evidence:
            if _contains_prompt_leak(str(e)):
                return True
    return False


def _parse_issues_response(llm_response: str) -> list:
    """Parse issue identification JSON response into structured issue records."""
    data = _safe_parse_json(llm_response, context="issues")
    _validate_parsed_output(data, "issues",
        ["category", "severity", "impact", "evidence", "explanation", "fix_guidance"],
        context="issues")

    clean = []
    for item in data:
        # Reject issues that contain leaked prompt text
        if _issue_is_contaminated(item):
            logger.warning(f"Rejected contaminated issue (prompt leak): category={item.get('category')}")
            continue

        item["id"] = _new_uuid()
        # Normalize severity
        sev = str(item.get("severity", "medium")).lower().strip()
        if sev not in ("low", "medium", "high"):
            sev = "medium"
        item["severity"] = sev
        # Ensure evidence is a list
        if isinstance(item.get("evidence"), str):
            item["evidence"] = [item["evidence"]]
        elif not isinstance(item.get("evidence"), list):
            item["evidence"] = []

        clean.append(item)

    if not clean:
        raise LLMParseFailure("All issues rejected as contaminated (prompt text leaked into output)")

    return clean


def _parse_opportunities_response(llm_response: str) -> list:
    """Parse opportunity identification JSON response into structured opportunity records."""
    data = _safe_parse_json(llm_response, context="opportunities")
    _validate_parsed_output(data, "opportunities",
        ["type", "intent", "description", "suggested_pages"],
        context="opportunities")

    for item in data:
        item["id"] = _new_uuid()
        # Normalize type
        opp_type = str(item.get("type", "content")).lower().strip()
        if opp_type not in ("content", "technical", "monetization"):
            opp_type = "content"
        item["type"] = opp_type
        # Normalize intent
        intent = str(item.get("intent", "informational")).lower().strip()
        if intent not in ("informational", "commercial"):
            intent = "informational"
        item["intent"] = intent
        # Ensure suggested_pages is a list
        if isinstance(item.get("suggested_pages"), str):
            item["suggested_pages"] = [item["suggested_pages"]]
        elif not isinstance(item.get("suggested_pages"), list):
            item["suggested_pages"] = []

    return data


def _parse_recommendations_response(llm_response: str, issues: list, opportunities: list) -> dict:
    """Parse recommendations JSON response into prioritized execution plans.

    Fallback chain (recommendations is a dict, not an array):
    1–4. _safe_parse_json: standard repair → boundary trim → repair-at-error → json5
    5.   _extract_partial_dict: recover keys completed before a truncation point
    6.   _build_minimal_recommendations: synthesise from already-parsed issues/opps
         rather than crashing the entire audit.
    """
    try:
        data = _safe_parse_json(llm_response, context="recommendations")
    except LLMParseFailure:
        # Try 5: partial dict extraction for truncated responses
        text = llm_response.strip()
        fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        data = _extract_partial_dict(_repair_llm_json(text))
        if data:
            logger.warning(
                "Partial dict extraction for recommendations: recovered keys %s",
                list(data.keys()),
            )
        else:
            # Try 6: synthesise from issues/opportunities already in scope
            logger.warning(
                "All JSON extraction failed for recommendations — "
                "generating minimal from issues/opportunities"
            )
            data = _build_minimal_recommendations(issues, opportunities)

    # Pad any missing required keys so partial extractions don't fail validation
    missing_keys = [k for k in ("prioritization", "thirty_day_plan", "ninety_day_plan", "kpis_to_track") if k not in data]
    if missing_keys:
        minimal = _build_minimal_recommendations(issues, opportunities)
        for k in missing_keys:
            data[k] = minimal[k]
        logger.warning("Padded missing recommendations keys: %s", missing_keys)

    _validate_parsed_output(data, "recommendations",
        ["prioritization", "thirty_day_plan", "ninety_day_plan", "kpis_to_track"],
        context="recommendations")

    quick_wins_raw = data.get("quick_wins", [])
    # Map quick wins to the format the renderer expects
    quick_wins = []
    for i, qw in enumerate(quick_wins_raw):
        quick_wins.append({
            "action": qw,
            "source_issue_id": issues[i]["id"] if i < len(issues) and isinstance(issues[i], dict) else None,
        })

    return {
        "prioritization": {
            "quick_wins": quick_wins,
            **data.get("prioritization", {}),
        },
        "recommendations": {
            "30_day_plan": data.get("thirty_day_plan", []),
            "90_day_plan": data.get("ninety_day_plan", []),
            "kpis_to_track": data.get("kpis_to_track", []),
        },
    }


def _calculate_data_quality_confidence(domain_config: dict) -> dict:
    """
    Compute a deterministic data quality confidence score (0-100).

    Measures how much of the site we actually observed, independent of
    any LLM analysis. Displayed alongside the health score to distinguish
    'site is healthy' from 'we didn't see enough to know'.

    Components (sum to 100 max):
        Pages crawled depth:  0-40
        No bot-blocking:      0-15
        No JS-rendering:      0-10
        Traffic data source:  0-20
        Homepage accessible:  0-15
    """
    observed = domain_config.get("observed_inputs", {})
    estimated = domain_config.get("estimated_inputs", {})
    scrape_meta = domain_config.get("scrape_metadata", {})
    page_samples = observed.get("page_samples", [])

    score = 0
    basis = []

    # Pages crawled
    n_pages = len(page_samples)
    if n_pages >= 10:
        score += 40
        basis.append(f"{n_pages} pages crawled (+40)")
    elif n_pages >= 5:
        score += 25
        basis.append(f"{n_pages} pages crawled (+25)")
    elif n_pages >= 3:
        score += 15
        basis.append(f"{n_pages} pages crawled (+15)")
    elif n_pages >= 1:
        score += 5
        basis.append(f"{n_pages} page(s) crawled (+5)")
    else:
        basis.append("No pages crawled (+0)")

    # Bot-blocking
    if not scrape_meta.get("possible_bot_blocking"):
        score += 15
        basis.append("No bot-blocking detected (+15)")
    else:
        basis.append("Possible bot-blocking detected (+0)")

    # JS-rendering
    if not scrape_meta.get("possible_js_rendering"):
        score += 10
        basis.append("No JS-rendering issues (+10)")
    else:
        basis.append("JS framework markers detected (+0)")

    # Traffic source
    traffic_source = estimated.get("traffic_source", "assumed")
    if traffic_source in ("client_provided", "semrush"):
        score += 20
        basis.append(f"Traffic source: {traffic_source} (+20)")
    elif traffic_source == "third_party_estimate":
        score += 10
        basis.append("Traffic from third-party estimate (+10)")
    elif traffic_source == "searxng":
        score += 5
        basis.append("Traffic from SearXNG SERP (+5)")
    else:
        basis.append("Traffic assumed (+0)")

    # Homepage accessible
    homepage_ok = any(
        isinstance(p, dict) and p.get("url") in ("/", "")
        for p in page_samples
    )
    if homepage_ok:
        score += 15
        basis.append("Homepage accessible (+15)")
    else:
        basis.append("Homepage not in sample (+0)")

    # Label
    if score >= 70:
        label = "good"
    elif score >= 40:
        label = "limited"
    else:
        label = "minimal"

    return {
        "score": min(score, 100),
        "label": label,
        "basis": basis,
    }


def _generate_seo_audit(domain_config: dict, llm, confidence_notes: list, semrush_bundle: dict = None) -> dict:
    """
    Orchestrate the complete audit generation process.

    Args:
        domain_config: Intake configuration for the domain under audit.
        llm: Provider instance from the LLM adapter layer.
        confidence_notes: List of caveats from intake validation.
        semrush_bundle: Optional SEMrush enrichment data (None if unavailable).

    Returns:
        Complete SEO Audit artifact ready for storage and enrichment.
    """
    now = _now_iso()
    audit_id = _new_uuid()
    generation_start = time.time()

    domain = domain_config.get("domain", "unknown.com")

    inputs = _normalize_inputs(domain_config)
    intake_provenance = _build_intake_provenance(domain_config, confidence_notes)

    # Extract SERP evidence if present (added by seo_serp_enricher)
    serp_evidence = domain_config.get("serp_evidence")

    # Enrich provenance with SEMrush data if available
    if semrush_bundle and isinstance(semrush_bundle, dict):
        if semrush_bundle.get("overview"):
            intake_provenance["traffic_source"] = "semrush"
        intake_provenance["has_keyword_data"] = bool(semrush_bundle.get("keywords"))
        intake_provenance["has_competitor_data"] = bool(semrush_bundle.get("competitors"))
        intake_provenance["has_backlink_data"] = bool(semrush_bundle.get("backlinks"))

    # Classify domain profile (deterministic, no LLM)
    page_samples_for_classify = inputs.get("page_samples", [])
    domain_classification = classify_domain(page_samples_for_classify, domain)
    logger.info(f"Domain classification for {domain}: {domain_classification['profile']} ({domain_classification['confidence']})")

    # Read LLM-generated business profile from config (produced by business_profile_generator)
    business_profile = domain_config.get("business_profile")

    total_prompt_tokens = 0
    total_completion_tokens = 0

    def _track_tokens():
        nonlocal total_prompt_tokens, total_completion_tokens
        pm = getattr(llm, "last_generation_metadata", None)
        if isinstance(pm, dict):
            total_prompt_tokens += pm.get("prompt_tokens") or 0
            total_completion_tokens += pm.get("completion_tokens") or 0

    # --- Call 1: Analysis ---
    analysis_prompt = _build_analysis_prompt(domain, inputs, intake_provenance, semrush_bundle=semrush_bundle, domain_classification=domain_classification, serp_evidence=serp_evidence, business_profile=business_profile)
    analysis_response = _call_llm(llm, analysis_prompt)
    _track_tokens()

    try:
        analysis = _parse_analysis_response(analysis_response, intake_provenance)
    except LLMParseFailure as e:
        logger.warning(f"Analysis parse failed, retrying with schema-only prompt: {e}")
        retry_response = _call_llm(
            llm,
            "Your previous response could not be parsed as JSON. "
            "Return ONLY valid JSON. Every string value must have properly escaped quotes. "
            "Do not use newlines inside string values. "
            "Respond with ONLY valid JSON matching this exact schema:\n\n"
            '{"overall_health_score": 50, "summary": "text", '
            '"primary_risks": ["risk"], "primary_strengths": ["strength"]}',
        )
        _track_tokens()
        analysis = _parse_analysis_response(retry_response, intake_provenance)

    # Deterministic health score from crawl evidence (always overrides GPT)
    _page_samples = inputs.get('page_samples', [])
    _observed = domain_config.get('observed_inputs', {})
    _health = calculate_health_score(_page_samples, _observed)
    analysis['overall_health_score'] = _health['score']
    analysis['health_score_basis'] = _health['basis']
    analysis['health_score_deductions'] = _health['deductions']

    # Post-filter: strip strengths that reference binary signals marked as weaknesses
    _blocked_keywords = []
    if _observed.get("mobile_friendly") is False:
        _blocked_keywords.append("mobile")
    if _observed.get("has_robots_txt") is False:
        _blocked_keywords.append("robots")
    if _blocked_keywords:
        _raw = analysis.get("primary_strengths", [])
        _filtered = [s for s in _raw if not any(kw in s.lower() for kw in _blocked_keywords)]
        analysis["primary_strengths"] = _filtered if _filtered else ["SSL certificate present and valid"]
        _summary = analysis.get("summary", "")
        for kw in _blocked_keywords:
            _lines = _summary.split("\n")
            _lines = [l for l in _lines if kw not in l.lower()]
            _summary = "\n".join(_lines)
        analysis["summary"] = _summary

    # --- Call 2: Issues ---
    issues_prompt = _build_issues_prompt(domain, inputs, intake_provenance, semrush_bundle=semrush_bundle, domain_classification=domain_classification, serp_evidence=serp_evidence, business_profile=business_profile)
    issues_response = _call_llm(llm, issues_prompt)
    _track_tokens()

    try:
        issues = _parse_issues_response(issues_response)
    except LLMParseFailure as e:
        logger.warning(f"Issues parse failed, retrying with schema-only prompt: {e}")
        retry_response = _call_llm(
            llm,
            "Return ONLY valid JSON. Every string value must have properly escaped quotes. "
            "Do not use newlines inside string values. "
            "Return a JSON array of SEO issues. No explanation text. Each object must have: "
            "category (string), severity (high/medium/low), impact (string), "
            "evidence (array of strings), explanation (string), fix_guidance (string).",
        )
        _track_tokens()
        try:
            issues = _parse_issues_response(retry_response)
        except LLMParseFailure as e2:
            raise LLMParseFailure(
                f"Issues extraction failed after 2 attempts. "
                f"First error: {e}. Second error: {e2}"
            )

    # --- Call 3: Opportunities ---
    opps_prompt = _build_opportunities_prompt(domain, inputs, intake_provenance, semrush_bundle=semrush_bundle, domain_classification=domain_classification, serp_evidence=serp_evidence, business_profile=business_profile)
    opps_response = _call_llm(llm, opps_prompt)
    _track_tokens()

    try:
        opportunities = _parse_opportunities_response(opps_response)
    except LLMParseFailure as e:
        logger.warning(f"Opportunities parse failed, retrying with schema-only prompt: {e}")
        retry_response = _call_llm(
            llm,
            "Your previous response could not be parsed as JSON. "
            "Return ONLY valid JSON. Every string value must have properly escaped quotes. "
            "Do not use newlines inside string values. "
            "Respond with ONLY valid JSON matching this exact schema:\n\n"
            '[{"type": "content", "intent": "informational", '
            '"description": "text", "suggested_pages": ["/page"]}]',
        )
        _track_tokens()
        opportunities = _parse_opportunities_response(retry_response)

    # --- Call 4: Recommendations ---
    recs_prompt = _build_recommendations_prompt(domain, analysis, issues, opportunities, intake_provenance, serp_evidence=serp_evidence)
    recs_response = _call_llm(llm, recs_prompt)
    _track_tokens()

    try:
        recs = _parse_recommendations_response(recs_response, issues, opportunities)
    except LLMParseFailure as e:
        logger.warning(f"Recommendations parse failed, retrying with context-anchored prompt: {e}")
        _issues_snippet = "\n".join(
            f"  - [{i.get('severity', '?')}] {i.get('category', '?')}: {i.get('impact', '')}"
            for i in issues[:3]
        ) or "  (none parsed)"
        retry_response = _call_llm(
            llm,
            f"You are an SEO consultant creating an action plan for {domain}. "
            f"The site has a health score of {analysis.get('overall_health_score', 'unknown')}/100. "
            f"Top issues:\n{_issues_snippet}\n\n"
            "Your previous response could not be parsed as JSON. "
            "Return ONLY valid JSON. Every string value must have properly escaped quotes. "
            "Do not use newlines inside string values. "
            "Respond with ONLY valid JSON matching this exact schema:\n\n"
            '{"prioritization": {"immediate": ["action"], "short_term": ["action"], '
            '"long_term": ["action"]}, "thirty_day_plan": ["step"], '
            '"ninety_day_plan": ["step"], "kpis_to_track": ["kpi"], '
            '"quick_wins": ["win"]}',
        )
        _track_tokens()
        recs = _parse_recommendations_response(retry_response, issues, opportunities)

    # --- Post-LLM Consistency Validation ---
    _crawl_pages = inputs.get("page_samples", [])
    page_urls = [p.get("url", "") for p in _crawl_pages if isinstance(p, dict)]
    coherence_violations = validate_audit_coherence(
        analysis=analysis,
        issues=issues,
        opportunities=opportunities,
        recommendations=recs,
        provenance=intake_provenance,
        page_urls=page_urls,
    )

    # --- Post-LLM Integrity Filter (Phase 3) ---
    known_urls_set = set(p.get("url", "") for p in _crawl_pages if isinstance(p, dict) and p.get("url"))
    integrity_result = run_integrity_filter(
        analysis=analysis,
        issues=issues,
        opportunities=opportunities,
        recommendations=recs,
        crawl_pages=_crawl_pages,
        known_urls=known_urls_set,
    )
    issues = integrity_result["issues"]
    opportunities = integrity_result["opportunities"]
    recs = integrity_result["recommendations"]

    generation_time_ms = int((time.time() - generation_start) * 1000)

    provider_name = llm.__class__.__name__
    model_name = getattr(llm, "model_name", "unknown")
    cost_usd = 0.0

    last_metadata = getattr(llm, "last_generation_metadata", None)
    if isinstance(last_metadata, dict):
        provider_name = last_metadata.get("provider", provider_name)
        model_name = last_metadata.get("model", model_name)
        cost_usd = last_metadata.get("cost_usd") or 0.0

    audit = {
        "id": audit_id,
        "domain": domain,
        "inputs": inputs,
        "intake_provenance": intake_provenance,
        "analysis": analysis,
        "issues": issues,
        "opportunities": opportunities,
        "prioritization": recs["prioritization"],
        "recommendations": recs["recommendations"],
        "status": {
            "sellable": True,
            "audit_tier": "paid_500",
        },
        "generation": {
            "provider": provider_name,
            "model": model_name,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "cost_usd": cost_usd,
            "generation_time_ms": generation_time_ms,
        },
        "serp_evidence": serp_evidence,
        "semrush_enrichment": semrush_bundle,
        "domain_classification": domain_classification,
        "business_profile": business_profile,
        # Visibility signals (Signals 1-5) — for renderer and C2/C3 workers
        # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
        "local_trust": domain_config.get("local_trust"),
        "brand_serp": domain_config.get("brand_serp"),
        "social_presence": domain_config.get("social_presence"),
        "nap_consistency": domain_config.get("nap_consistency"),
        "conversion_readiness": domain_config.get("conversion_readiness"),
        "coherence_violations": coherence_violations,
        "integrity_filter": {
            "total_actions": integrity_result["total_actions"],
            "clean": integrity_result["clean"],
            "penalty": integrity_result["penalty"],
            "schema_stripped": integrity_result["schema_filter"]["stripped"],
            "numeric_rewritten": integrity_result["numeric_filter"]["rewritten"],
            "urls_annotated": integrity_result["url_filter"]["annotated"],
            "integrity_corrections": integrity_result.get("integrity_corrections", []),
            "all_actions": integrity_result["all_actions"],
        },
        "integrity_confidence_penalty": integrity_result["penalty"]["penalty"],
        "integrity_penalty_basis": integrity_result["penalty"]["basis"],
        "data_quality_confidence": _calculate_data_quality_confidence(domain_config),
        "created_at": now,
        "updated_at": now,
    }

    # Assemble enrichment summary (additive, never blocks audit generation)
    try:
        from engine.enrichment.bundle_assembler import assemble_enrichment_bundle
        _enrichment = assemble_enrichment_bundle(audit)
        if _enrichment is not None:
            audit["enrichment_summary"] = _enrichment.to_dict()
    except Exception as e:
        print(f"[audit_worker] Enrichment summary skipped: {e}")
        audit.setdefault("pipeline_warnings", []).append(
            f"enrichment_summary failed: {type(e).__name__}: {e}"
        )

    # Internal link graph analysis (deterministic, no LLM)
    try:
        from engine.analysis.link_graph import (
            analyze_link_graph,
            generate_link_recommendations,
        )
        _lg_pages = inputs.get("page_samples", [])
        _lg_homepage = f"https://{domain}/"
        _lg_metrics = analyze_link_graph(_lg_pages, _lg_homepage)
        audit["link_graph"] = _lg_metrics.to_dict()

        # Generate internal linking blueprint
        _lg_recs = generate_link_recommendations(
            _lg_pages, _lg_metrics, _lg_homepage,
        )
        if _lg_recs:
            audit["link_recommendations"] = [r.to_dict() for r in _lg_recs]
    except Exception as e:
        print(f"[audit_worker] Link graph analysis skipped: {e}")
        audit.setdefault("pipeline_warnings", []).append(
            f"link_graph failed: {type(e).__name__}: {e}"
        )

    return audit


# -----------------------------------------------------------------------------
# Worker Execution
# -----------------------------------------------------------------------------


def run_once(store: JsonStore) -> dict:
    """
    Execute a single pass of the SEO audit intake and diagnostic pipeline.

    Args:
        store: JsonStore instance for audit persistence.

    Returns:
        Execution summary with processing counts and any error details.
    """
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "skipped_validation": 0,
        "errors": [],
    }

    llm = get_audit_model()
    model_info = get_model_info(llm)

    print(f"[audit_worker] Found {len(PENDING_AUDITS)} domain(s) in intake queue")
    print(f"[base] model={model_info['model_used']} provider={model_info['provider_used']}")

    for domain_config in PENDING_AUDITS:
        result["processed"] += 1
        domain = domain_config.get("domain", "unknown.com")

        print(f"[audit_worker] Processing: {domain}")

        try:
            confidence_notes = _validate_intake(domain_config)
            if confidence_notes:
                print("[audit_worker]   Confidence notes:")
                for note in confidence_notes:
                    print(f"[audit_worker]     - {note}")
        except IntakeValidationError as e:
            error_msg = f"Intake validation failed for {domain}:\n{e}"
            print(f"[audit_worker]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["skipped_validation"] += 1
            result["failed"] += 1
            continue

        try:
            existing_audits = store.list_by_field("seo_audits", "domain", domain)
            if existing_audits:
                print(f"[audit_worker]   Audit already exists for {domain}, skipping")
                continue

            print("[audit_worker]   Generating diagnostic artifact via LLM...")
            audit = _generate_seo_audit(domain_config, llm, confidence_notes)
            audit_id = audit["id"]

            print(f"[audit_worker]   Created audit: {audit_id}")
            print(f"[audit_worker]   Health score: {audit['analysis']['overall_health_score']}/100")
            print(f"[audit_worker]   Issues identified: {len(audit['issues'])}")
            print(f"[audit_worker]   Opportunities mapped: {len(audit['opportunities'])}")
            print(f"[audit_worker]   Crawl depth: {audit['intake_provenance']['crawl_depth']}")
            print(f"[audit_worker]   Traffic source: {audit['intake_provenance']['traffic_source']}")

            store.save("seo_audits", audit)

            print("[audit_worker]   Saved to seo_audits collection")

            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to process {domain}: {type(e).__name__}: {e}"
            print(f"[audit_worker]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[audit_worker] Complete: {result['succeeded']}/{result['processed']} succeeded")
    if result["skipped_validation"] > 0:
        print(f"[audit_worker] Skipped due to validation: {result['skipped_validation']}")

    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Command-line interface for manual audit generation.

    Usage:
        python -m engine.workers.audit_worker
        python -m engine.workers.audit_worker --data-path ./my_data
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Audit Worker - Generate decision-grade diagnostic artifacts",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to the JSON data directory (default: ./data)",
    )

    args = parser.parse_args()

    print(f"[audit_worker] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store)

    if result["failed"] > 0:
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()