#!/usr/bin/env python3
"""
seo_decision_layer_worker.py

C3 Decision Layer Worker for SEO audits.

Purpose:
- Converts C1 (primary_constraint) + C2 (executive_diagnosis) into
  an explicit set of business decisions + execution paths.
- Produces a structured, bounded output that is "decision-grade".

Pipeline:
audit_worker (creates audit artifact)
→ primary_constraint_worker (C1)
→ executive_diagnosis_worker (C2)
→ decision_layer_worker (C3)  <-- THIS WORKER

Outputs:
Adds `decision_layer` to each audit record, with:
- must_do / must_not_do
- execution_paths (internal / outsourced / deferred)
- decision_risks
- owners + first_week_actions
- confidence + confidence_basis
"""

import json
from datetime import datetime, timezone
from typing import List, Optional

from engine.llm.model_policy import get_audit_model, get_model_info
from engine.store.json_store import JsonStore
from engine._retry import llm_retry
from engine.crawl_evidence import build_evidence_block


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors."""
    return llm.generate(prompt, **kwargs)


# ---------------------------------------------------------------------
# Timestamp
# ---------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------
# Safe helpers
# ---------------------------------------------------------------------


def _safe_get(obj: dict, *keys, default=None):
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _build_competitor_context(audit: dict) -> str:
    """Build competitor SERP contrast block from audit's serp_evidence."""
    serp_evidence = audit.get("serp_evidence") or audit.get("inputs", {}).get("serp_evidence")
    if not serp_evidence or not isinstance(serp_evidence, dict):
        return ""

    queries = serp_evidence.get("queries", {})
    competitive = queries.get("competitive", {})
    competitors = competitive.get("competitors", [])
    if not competitors:
        return ""

    # Format competitor data with titles/snippets when available
    lines = []
    for c in competitors[:5]:
        if isinstance(c, dict):
            domain = c["domain"]
            title = c.get("title", "")
            snippet = c.get("snippet", "")
            parts = [f"  - {domain}"]
            if title:
                parts.append(f'    Title: "{title}"')
            if snippet:
                parts.append(f'    Snippet: "{snippet}"')
            lines.append("\n".join(parts))
        else:
            lines.append(f"  - {c}")
    formatted = "\n".join(lines)

    return f"""
COMPETITOR SERP CONTRAST (REQUIRED when data present):

The following competitor domains and their SERP appearances were observed:
{formatted}

When referencing competitors, do NOT just name domains.
Instead, describe the CONTRAST in how they present versus the audited site:

WRONG: 'informational publishers like thewindowsclub.com dominate adjacent SERPs'

RIGHT: 'When a business owner searches for IT help, competing results lead with \
specific problem statements and solution promises — for example, [competitor] \
titles their page [observed title pattern]. Your listing currently leads with a \
brand slogan that does not communicate what you do or who you help.'

Use ACTUAL title/snippet patterns from the SERP data provided above.
If title/snippet text is available, reference it specifically.
If only domains are available, describe the TYPE of content they present \
(how-to guides, troubleshooting steps, product comparisons) versus the \
audited site's positioning.

The goal is to make the business owner FEEL the gap — not just know \
competitors exist.

Reference at least 2 competitor domains.
"""


def _compact_issue(issue: dict) -> str:
    cat = (issue.get("category") or "unknown").strip()
    sev = (issue.get("severity") or "medium").strip()
    impact = (issue.get("impact") or "").strip()
    return f"[{sev}] {cat}: {impact}"[:220]


# ---------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------


def _calculate_decision_confidence(audit: dict) -> (float, List[str]):
    """
    Decision confidence is downstream of:
    - C1 confidence
    - intake provenance quality (crawl depth, traffic source caveats)
    - completeness of C2 executive diagnosis
    """
    basis: List[str] = []

    c1_conf = _safe_get(audit, "primary_constraint", "confidence", default=None)
    if isinstance(c1_conf, (int, float)):
        confidence = float(c1_conf)
        basis.append(f"Base from C1 primary_constraint confidence ({confidence})")
    else:
        confidence = 0.65
        basis.append("C1 confidence missing; defaulted to 0.65")

    provenance = audit.get("intake_provenance", {}) if isinstance(audit.get("intake_provenance"), dict) else {}
    crawl_depth = provenance.get("crawl_depth", "unknown")
    traffic_source = provenance.get("traffic_source", "unknown")
    caveats = provenance.get("confidence_notes", []) if isinstance(provenance.get("confidence_notes"), list) else []

    if crawl_depth in ["none"]:
        confidence -= 0.20
        basis.append("No crawl depth (none) (-0.20)")
    elif crawl_depth in ["sampled"]:
        confidence -= 0.10
        basis.append("Limited crawl depth (sampled) (-0.10)")
    elif crawl_depth in ["partial"]:
        confidence -= 0.05
        basis.append("Partial crawl depth (-0.05)")
    else:
        basis.append(f"Crawl depth: {crawl_depth} (+0.00)")

    if traffic_source == "assumed":
        confidence -= 0.10
        basis.append("Traffic source assumed (-0.10)")
    elif traffic_source == "third_party_estimate":
        confidence -= 0.05
        basis.append("Traffic source third_party_estimate (-0.05)")
    else:
        basis.append(f"Traffic source: {traffic_source} (+0.00)")

    # Check C2 completeness
    c2 = audit.get("executive_diagnosis", {})
    if not isinstance(c2, dict) or not c2:
        confidence -= 0.15
        basis.append("C2 executive_diagnosis missing/empty (-0.15)")
    else:
        required = ["constraint_statement", "why_this_matters", "what_to_do_first"]
        missing = [k for k in required if not (c2.get(k) or "").strip()]
        if missing:
            confidence -= 0.08
            basis.append(f"C2 missing fields {missing} (-0.08)")
        else:
            basis.append("C2 present with required fields (+0.00)")

    if caveats:
        penalty = 0.02 * min(len(caveats), 5)
        confidence -= penalty
        basis.append(f"{len(caveats)} provenance caveats (-{penalty:.2f})")

    confidence = _clamp(confidence, 0.15, 0.95)

    if confidence == 0.15:
        basis.append("Confidence at minimum floor due to limited data.")

    return round(confidence, 2), basis


# ---------------------------------------------------------------------
# Prompt + Parsing
# ---------------------------------------------------------------------


DECISION_LAYER_PROMPT = """You are generating the C3 DECISION LAYER for a paid SEO audit.

RULES (STRICT):
- Use ONLY the provided audit data.
- Do NOT invent metrics, page counts, or tool outputs.
- If evidence is limited, say so in decision_risks and keep actions conservative.
- Output MUST be valid JSON only. No markdown. No commentary.

CONTEXT:
Domain: {domain}

PRIMARY CONSTRAINT (C1):
{primary_constraint_json}

EXECUTIVE DIAGNOSIS (C2):
{executive_diagnosis_json}


{evidence}

ANALYSIS (from audit):
{analysis_json}

TOP ISSUES (from audit):
{issues_text}

YOUR TASK:
Return a JSON object with this exact shape:

{{
  "if_nothing_changes": "If nothing changes in the next 6-12 months: {domain} will [specific business consequence]. This MUST be a single forward-looking sentence about lost leads, revenue, or competitive position. Do NOT restate crawl findings, missing elements, or audit data. Reference competitor domains if SERP data was provided.",
  "must_do": [
    {{
      "decision": "string",
      "why": "string (plain English, causal)",
      "success_criteria": ["string", "..."],
      "time_horizon": "1-2w | 30d | 90d"
    }}
  ],
  "must_not_do": [
    {{
      "decision": "string",
      "why": "string"
    }}
  ],
  "execution_paths": {{
    "internal": {{
      "who": ["role", "..."],
      "first_week_actions": ["string", "..."],
      "risks": ["string", "..."]
    }},
    "outsourced": {{
      "who": ["vendor_role", "..."],
      "first_week_actions": ["string", "..."],
      "risks": ["string", "..."]
    }},
    "deferred": {{
      "conditions_to_defer": ["string", "..."],
      "what_to_monitor": ["string", "..."],
      "risks": ["string", "..."]
    }}
  }},
  "decision_risks": [
    {{
      "risk": "string",
      "why_it_matters": "string",
      "mitigation": "string"
    }}
  ],
  "inaction_consequences": {{
    "if_unresolved": [
      "Consequence 1 if the primary constraint persists over 6-12 months — frame as lost opportunity, not fear. Use specific data where possible.",
      "Consequence 2",
      "Consequence 3"
    ],
    "if_resolved": [
      "Positive outcome 1 if the constraint is removed — frame as achievable gains anchored to evidence.",
      "Positive outcome 2",
      "Positive outcome 3"
    ]
  }},
  "notes": {{
    "assumptions_used": ["string", "..."],
    "unknowns": ["string", "..."]
  }}
}}

REQUIREMENTS:
- if_nothing_changes: MUST begin with "If nothing changes in the next 6-12 months: {domain} will". MUST state a BUSINESS consequence (lost clicks, leads, revenue, or competitive position). MUST NOT contain crawl statistics, "missing", "sampled", "Pages crawled", "MISSING meta", or "observed page". Reference competitor domains if SERP data was provided.
  WRONG: "If nothing changes: the page is missing a meta description."
  RIGHT: "If nothing changes in the next 6-12 months: example.com will continue losing qualified service leads to competitors whose search listings clearly communicate their offerings."
- must_do: 3 to 5 items, ordered by dependency (what must happen first).
- must_not_do: 2 to 4 items (wasted effort or premature actions).
- execution_paths: Keep actions aligned to the primary constraint.
- decision_risks: 3 to 6 items.
- inaction_consequences: 3-4 bullets per sub-key. "if_unresolved" describes what happens if the primary constraint persists (lost opportunity framing, NOT fear). "if_resolved" describes the positive trajectory if the constraint is removed. Both must reference specific data from the audit where possible.
- Use hedged language when confidence is limited ("likely", "appears", "suggests").
- Do not mention SEO jargon unless necessary (if used, keep simple).
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words", "minimum indexable threshold", "competitive ranking typically requires X words", or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.

EVIDENCE-ANCHORED LANGUAGE RULE:
Every claim must reference a measurable signal from the crawl or enrichment data. Avoid generic SEO explanations. Use specific numbers, specific pages, specific competitors.
BAD: "Improving content depth will likely improve rankings."
GOOD: "Your three core service pages average 210 words while the top three competitors average 870-1,200 words. Until those pages reach comparable topical coverage, Google is unlikely to treat them as authoritative landing pages."
Rules: Numbers over adjectives. Constraints over lists. Cause over description.

Return JSON now.
"""


def _build_prompt(audit: dict) -> str:
    domain = audit.get("domain", "unknown.com")

    primary_constraint = audit.get("primary_constraint", {})
    executive_diagnosis = audit.get("executive_diagnosis", {})
    analysis = audit.get("analysis", {})

    issues = audit.get("issues", [])
    if isinstance(issues, list):
        issues_text = "\n".join([f"- {_compact_issue(i)}" for i in issues[:8]])
    else:
        issues_text = f"- {str(issues)[:500]}"


    # Build evidence from audit page_samples (includes visibility signals)
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    _page_samples = audit.get('inputs', {}).get('page_samples', [])
    _evidence = ''
    if _page_samples:
        _evidence = build_evidence_block({
            "domain": audit.get("domain", "unknown"),
            "observed_inputs": {"page_samples": _page_samples},
            "local_trust": audit.get("local_trust"),
            "brand_serp": audit.get("brand_serp"),
            "social_presence": audit.get("social_presence"),
            "nap_consistency": audit.get("nap_consistency"),
            "conversion_readiness": audit.get("conversion_readiness"),
        })
    else:
        _evidence = '⚠ NO CRAWL EVIDENCE — decision layer is speculative.'

    # Build competitor context from SERP evidence
    _comp_context = _build_competitor_context(audit)
    if _comp_context:
        _evidence += "\n" + _comp_context

    # Competitive narrative enrichment (additive — empty string when no data)
    try:
        from engine.enrichment.bundle_assembler import assemble_enrichment_bundle
        from engine.enrichment.competitive_templates import build_competitive_narrative
        enrichment = assemble_enrichment_bundle(audit)
        narrative = build_competitive_narrative(enrichment)
        if narrative:
            _evidence += "\n\n" + narrative
            _evidence += "\n\nFactor competitive positioning into your priority recommendations."
    except Exception as e:
        print(f"[C3] Competitive narrative skipped: {e}")

    return DECISION_LAYER_PROMPT.format(
        domain=domain,
        primary_constraint_json=json.dumps(primary_constraint, indent=2)[:4000],
        executive_diagnosis_json=json.dumps(executive_diagnosis, indent=2)[:4000],
        analysis_json=json.dumps(analysis, indent=2)[:4000],
        issues_text=issues_text[:3000],
        evidence=_evidence,
    )


def _extract_json(text: str) -> Optional[dict]:
    """
    Best-effort extraction of JSON object from a model response.
    We insist on a dict. If parsing fails, return None.
    """
    if not text:
        return None

    t = text.strip()

    # Common failure mode: leading/trailing commentary
    first = t.find("{")
    last = t.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None

    candidate = t[first:last + 1]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None  # Best-effort JSON extraction — caller handles None


def _validate_decision_layer(obj: dict) -> List[str]:
    """
    Return list of validation errors. Empty = valid enough.
    We keep this permissive but structural.
    """
    errors: List[str] = []

    for key in ["must_do", "must_not_do", "execution_paths", "decision_risks", "notes"]:
        if key not in obj:
            errors.append(f"Missing top-level key: {key}")

    if "execution_paths" in obj and isinstance(obj["execution_paths"], dict):
        for path in ["internal", "outsourced", "deferred"]:
            if path not in obj["execution_paths"]:
                errors.append(f"Missing execution_paths.{path}")

    # Type checks (light)
    if "must_do" in obj and not isinstance(obj["must_do"], list):
        errors.append("must_do must be a list")
    if "must_not_do" in obj and not isinstance(obj["must_not_do"], list):
        errors.append("must_not_do must be a list")
    if "decision_risks" in obj and not isinstance(obj["decision_risks"], list):
        errors.append("decision_risks must be a list")

    return errors


# ---------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------


def _can_process(audit: dict) -> (bool, str):
    if not isinstance(audit, dict):
        return False, "Audit record is not a dict"

    if audit.get("decision_layer"):
        return False, "decision_layer already exists"

    if not audit.get("primary_constraint"):
        return False, "Missing primary_constraint (run primary_constraint_worker first)"

    if not audit.get("executive_diagnosis"):
        return False, "Missing executive_diagnosis (run executive_diagnosis_worker first)"

    return True, ""


REPAIR_PROMPT = """Your previous response was not valid JSON. Please fix it.

ERROR: {error}

ORIGINAL (truncated):
{raw_text}

Return ONLY the corrected JSON object. No markdown fences, no commentary."""


def _generate_decision_layer(audit: dict, llm) -> dict:
    prompt = _build_prompt(audit)
    response = _call_llm(llm, prompt)
    raw_text = (response or "").strip()

    # Attempt 1: parse JSON
    parsed = _extract_json(response)
    parse_errors = []

    if parsed:
        errors = _validate_decision_layer(parsed)
        if errors:
            parsed = None
            parse_errors.extend(errors)
    else:
        parse_errors.append("Could not extract JSON from LLM response")

    # Attempt 2: retry with repair prompt
    if not parsed:
        error_msg = "; ".join(parse_errors)
        repair = REPAIR_PROMPT.format(error=error_msg, raw_text=raw_text[:3000])
        try:
            print("[decision_layer_worker] JSON parse failed, retrying with repair prompt...")
            retry_text = _call_llm(llm, repair)
            parsed = _extract_json(retry_text)
            if parsed:
                retry_errors = _validate_decision_layer(parsed)
                if retry_errors:
                    parse_errors.extend([f"Retry: {e}" for e in retry_errors])
                    parsed = None
                else:
                    print("[decision_layer_worker] Retry succeeded")
            else:
                parse_errors.append("Retry: still could not parse JSON")
        except Exception as e:
            parse_errors.append(f"Retry failed: {e}")

    if not parsed:
        raise ValueError(
            "Decision layer JSON failed after retry: " + "; ".join(parse_errors)
        )

    confidence, confidence_basis = _calculate_decision_confidence(audit)

    from engine.llm.model_policy import get_model_info as _gmi
    _info = _gmi(llm)

    decision_layer = {
        "c3_version": "1.0",
        "generated_at": _now_iso(),
        "confidence": confidence,
        "confidence_basis": confidence_basis,
        "data_provenance": audit.get("intake_provenance", {}),
        "model_used": _info["model_used"],
        "provider_used": _info["provider_used"],
        **parsed,
    }

    updated = dict(audit)
    updated["decision_layer"] = decision_layer
    updated["updated_at"] = _now_iso()

    return updated


# ---------------------------------------------------------------------
# Worker runner
# ---------------------------------------------------------------------


def run_once(store: JsonStore) -> dict:
    result = {
        "processed": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
    }

    llm = get_audit_model()
    model_info = get_model_info(llm)
    audits = store.list_all("seo_audits")

    print(f"[decision_layer_worker] Found {len(audits)} audit(s)")
    print(f"[C3] model={model_info['model_used']} provider={model_info['provider_used']}")

    for audit in audits:
        domain = audit.get("domain", "unknown")
        audit_id = audit.get("id", "unknown")

        ok, reason = _can_process(audit)
        if not ok:
            result["skipped"] += 1
            print(f"[decision_layer_worker] Skipping {domain}: {reason}")
            continue

        result["processed"] += 1
        print(f"[decision_layer_worker] Processing: {domain} ({audit_id})")

        try:
            updated = _generate_decision_layer(audit, llm)
            store.save("seo_audits", updated)
            print(f"[decision_layer_worker] OK decision_layer saved for {domain}")
            result["succeeded"] += 1
        except Exception as e:
            msg = f"{domain}: {type(e).__name__}: {e}"
            print(f"[decision_layer_worker] ERROR: {msg}")
            result["errors"].append(msg)
            result["failed"] += 1

            # Persist the error in the audit so it's diagnosable without console
            audit["c3_error"] = {
                "error_type": type(e).__name__,
                "error_message": str(e),
                "failed_at": _now_iso(),
            }
            try:
                store.save("seo_audits", audit)
            except Exception:
                pass  # Don't mask the original error

    print(f"[decision_layer_worker] Complete: {result['succeeded']} succeeded, {result['skipped']} skipped, {result['failed']} failed")
    return result


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="SEO Decision Layer Worker (C3)")
    parser.add_argument("--data-path", type=str, default="./data", help="Path to JSON data directory")
    args = parser.parse_args()

    print(f"[decision_layer_worker] Starting with data path: {args.data_path}")
    store = JsonStore(args.data_path)

    res = run_once(store)
    if res["failed"] > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
