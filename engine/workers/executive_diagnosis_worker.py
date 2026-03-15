#!/usr/bin/env python3
"""
SEO Executive Diagnosis Worker
Generates C2 Executive Diagnosis layer from primary constraint.
Runs after primary_constraint_worker.py

Output is strict JSON with fields:
    constraint_statement, why_this_matters, what_breaks_if_ignored,
    what_to_do_first, what_not_to_do_yet, strategic_narrative, confidence

Stores raw_text alongside structured output. If JSON parse fails after
one retry, raw_text is preserved and parse_errors are recorded so the
renderer can fall back gracefully.
"""

import json
import re
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from engine.llm.model_policy import get_audit_model, get_model_info
from engine.store.json_store import JsonStore
from engine._retry import llm_retry
from engine.crawl_evidence import build_evidence_block
from engine.intake.perplexity_client import fetch_competitive_context
from engine.quality.competitor_cache import (
    load_competitor_cache,
    save_competitor_cache,
    rebuild_competitive_context_from_cache,
    DEFAULT_CACHE_DIR,
)


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors."""
    return llm.generate(prompt, **kwargs)

EXECUTIVE_DIAGNOSIS_PROMPT = """You are generating an executive diagnosis for an SEO audit.

This is NOT a technical report. This is a business decision document.
Your job: translate a structural constraint into business consequences.

CONTEXT:
Domain: {domain}
Primary Constraint Type: {constraint_type}
Constraint Statement: {constraint_statement}
Why This Is Primary: {why_primary}
Confidence: {confidence}

{evidence}
{competitor_context}
{perplexity_context}
ANALYSIS SUMMARY:
{analysis}

IDENTIFIED ISSUES:
{issues}

TASK:
Generate an executive diagnosis that:
1. States the constraint in business terms (not SEO jargon)
2. Quantifies impact using the crawl evidence above
3. Names specific URLs that demonstrate the problem
4. Defines what action to take first — and what NOT to do yet

CONSTRAINT CLASSIFICATION:
Classify by root cause: WHAT the page communicates = content. HOW the page is served = technical.

STRICT REQUIREMENTS:
- Every claim MUST reference specific URLs or metrics from the crawl evidence
- Do NOT invent metrics not present in the evidence
- Do NOT claim precision beyond the stated confidence level
- If confidence < 0.8, use hedged language ("likely", "appears to", "suggests")
- Frame as business decisions and consequences, not technical tasks
- Use plain English
- Do NOT use generic SEO benchmark language like "common benchmark 800-1500 words", "minimum indexable threshold", "competitive ranking typically requires X words", or "industry best practice suggests". State actual metrics and note that sufficiency depends on the competitive landscape.
- For competitor performance claims, use ONLY the measured PageSpeed data provided. Do NOT fabricate or estimate performance metrics like PSI scores, load times, or bounce rates. If no measured data exists for a competitor, say "performance data not available" instead of guessing.

BUSINESS INSIGHT REQUIREMENT:
In the "why_this_matters" section, include one paragraph that connects the diagnosis to a business outcome a company owner would immediately understand. Think about:
- How does this affect lead generation?
- How does this affect trust when someone Googles the company?
- How does this compare to what competitors communicate?
- What does a potential customer experience when they see this in search results?

If Competitive Context data is available above, you MUST:
- Reference specific competitors BY NAME in "why_this_matters" and "what_breaks_if_ignored". Do NOT describe competitors generically ("a competitor whose listing..."). Use their actual names from the competitive context.
- Cite Perplexity source URLs using [Source](URL) format when available
- Use competitor advantages to frame urgency — show what the business owner is losing to specific named rivals
- Reference industry benchmarks from the competitive context to quantify the gap

WRONG: "competitors will capture clicks because their listings spell out the experience"
RIGHT: "klwines.com and totalwine.com will capture those clicks because they list specific product categories and regional availability that your site does not communicate"

When competitive context is provided, every mention of competitive pressure in "why_this_matters" and "what_breaks_if_ignored" MUST name the actual competitor domains. Generic phrasing is not acceptable when you have the names.

Example tone: "When someone searches for IT support in your area and your listing appears without a clear description of what you do, they are more likely to click a competitor whose snippet explicitly states their services and coverage area. That is a lead lost before your site even loads."

One tight paragraph. No fluff. Connect technical findings to business consequences.

EVIDENCE-ANCHORED LANGUAGE (CRITICAL):
Every claim must reference a measurable signal from the crawl or enrichment data. Avoid generic SEO explanations. Use specific numbers, specific pages, specific competitors.
BAD: "Improving content depth will likely improve rankings."
GOOD: "Your three core service pages average 210 words while the top three competitors average 870-1,200 words. Until those pages reach comparable topical coverage, Google is unlikely to treat them as authoritative landing pages."
Rules: Numbers over adjectives. Constraints over lists. Cause over description.

TONE — SYSTEM VOICE (CRITICAL):
Frame all findings as system discoveries, not manual observations. Use language like
"Our system detected...", "The diagnostic identified...", "Analysis revealed..." instead of
"Your pages are...", "The site has...". The audit should read as if an intelligent system
found something specific, not as if a person browsed the site.

OUTPUT FORMAT:
Return a JSON object with exactly these keys. No markdown fences, no extra text.

{{
  "constraint_statement": "One sentence — what is the primary bottleneck in business terms? Do NOT use HTML element names (meta description, title tag, H1, schema, canonical). Describe the business consequence instead. Reference the key statistic.",
  "why_this_matters": "2-3 sentences explaining business impact. Cite specific URLs and metrics. Include one paragraph connecting to a business outcome a company owner would immediately understand. Reference competitors by name when competitive context is available.",
  "what_breaks_if_ignored": ["Bullet 1 referencing evidence and competitor names when available", "Bullet 2 referencing evidence"],
  "what_to_do_first": "Single clear action. Name the specific pages to prioritize.",
  "what_not_to_do_yet": ["Thing 1 that would waste effort", "Thing 2 that would waste effort"],
  "strategic_narrative": "2-3 sentence synthesis of the overall situation and recommended direction.",
  "confidence": {confidence}
}}

Generate the executive diagnosis JSON now:"""

REPAIR_PROMPT = """Your previous response was not valid JSON. Here is the error:
{error}

Please return ONLY a valid JSON object with these exact keys:
- constraint_statement (string)
- why_this_matters (string)
- what_breaks_if_ignored (array of strings)
- what_to_do_first (string)
- what_not_to_do_yet (array of strings)
- strategic_narrative (string)
- confidence (number between 0 and 1)

No markdown fences, no explanation. Just the JSON object.

Your previous response was:
{raw_text}"""

REQUIRED_FIELDS = ("constraint_statement", "why_this_matters", "what_to_do_first")


def _extract_json(text: str) -> dict | None:
    """Try to extract a JSON object from LLM response text.

    Handles:
        - Raw JSON
        - JSON wrapped in markdown fences (```json ... ```)
        - JSON embedded in surrounding text
    """
    text = text.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last fence lines
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Try direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    # Try to find JSON object in text
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    return None


def _validate_diagnosis(obj: dict) -> list:
    """Validate that parsed diagnosis has required fields.

    Returns:
        List of error messages (empty if valid).
    """
    errors = []
    for field in REQUIRED_FIELDS:
        val = obj.get(field, "")
        if not val or (isinstance(val, str) and not val.strip()):
            errors.append(f"Missing or empty required field: {field}")

    # Validate list fields
    for list_field in ("what_breaks_if_ignored", "what_not_to_do_yet"):
        val = obj.get(list_field)
        if val is not None and not isinstance(val, list):
            errors.append(f"Field '{list_field}' must be an array, got {type(val).__name__}")

    return errors


def parse_executive_diagnosis_response(response_text: str, confidence: float,
                                        llm=None) -> dict:
    """Parse LLM response into structured executive diagnosis.

    Attempts JSON extraction. If it fails and an llm is provided,
    sends one repair prompt. Always stores raw_text.

    Returns:
        Dict with structured fields + raw_text + optional parse_errors.
    """
    raw_text = response_text.strip()
    parse_errors = []

    # Attempt 1: parse JSON
    obj = _extract_json(response_text)
    if obj is not None:
        validation_errors = _validate_diagnosis(obj)
        if not validation_errors:
            return _build_result(obj, confidence, raw_text)
        parse_errors.extend(validation_errors)

    # Attempt 2: retry with repair prompt (if llm provided)
    if llm is not None:
        error_msg = "; ".join(parse_errors) if parse_errors else "Could not parse JSON from response"
        repair = REPAIR_PROMPT.format(error=error_msg, raw_text=raw_text[:2000])
        try:
            retry_text = _call_llm(llm, repair, max_tokens=1500)
            raw_text_retry = retry_text.strip()
            obj2 = _extract_json(retry_text)
            if obj2 is not None:
                validation_errors2 = _validate_diagnosis(obj2)
                if not validation_errors2:
                    result = _build_result(obj2, confidence, raw_text)
                    result["retry_used"] = True
                    return result
                parse_errors.extend([f"Retry: {e}" for e in validation_errors2])
            else:
                parse_errors.append("Retry: still could not parse JSON")
                # Include retry raw text
                raw_text = raw_text + "\n\n--- RETRY ---\n" + raw_text_retry
        except Exception as e:
            parse_errors.append(f"Retry failed: {str(e)}")

    # Fallback: return what we have with parse_errors
    result = {
        "constraint_statement": "",
        "why_this_matters": "",
        "what_breaks_if_ignored": [],
        "what_to_do_first": "",
        "what_not_to_do_yet": [],
        "strategic_narrative": "",
        "confidence": max(0.15, min(0.95, confidence)),
        "confidence_basis": ["Parse failure — structured fields unavailable"],
        "raw_text": raw_text,
        "parse_errors": parse_errors,
    }

    # If we got a partial parse, use what we can
    if obj is not None:
        for key in ("constraint_statement", "why_this_matters", "what_to_do_first",
                     "strategic_narrative"):
            val = obj.get(key, "")
            if isinstance(val, str) and val.strip():
                result[key] = val.strip()
        for key in ("what_breaks_if_ignored", "what_not_to_do_yet"):
            val = obj.get(key)
            if isinstance(val, list):
                result[key] = val

    return result


def _build_result(obj: dict, confidence: float, raw_text: str) -> dict:
    """Build a clean result dict from a validated JSON object."""
    what_breaks = obj.get("what_breaks_if_ignored", [])
    if isinstance(what_breaks, str):
        what_breaks = [what_breaks]

    what_not = obj.get("what_not_to_do_yet", [])
    if isinstance(what_not, str):
        what_not = [what_not]

    confidence_basis = []
    if confidence >= 0.8:
        confidence_basis.append("High quality intake data")
    else:
        confidence_basis.append("Limited intake data - conclusions are preliminary")

    final_confidence = max(0.15, min(0.95, obj.get("confidence", confidence)))

    if final_confidence == 0.15:
        confidence_basis.append("Confidence at minimum floor due to limited data.")

    return {
        "constraint_statement": obj.get("constraint_statement", "").strip(),
        "why_this_matters": obj.get("why_this_matters", "").strip(),
        "what_breaks_if_ignored": what_breaks,
        "what_to_do_first": obj.get("what_to_do_first", "").strip(),
        "what_not_to_do_yet": what_not,
        "strategic_narrative": obj.get("strategic_narrative", "").strip(),
        "confidence": final_confidence,
        "confidence_basis": confidence_basis,
        "raw_text": raw_text,
    }


def format_issues_for_prompt(issues: list) -> str:
    """Format issues into concise executive-safe list."""

    if not isinstance(issues, list):
        return "No issues recorded"

    formatted_lines = []
    count = 0

    for issue in issues:
        if not isinstance(issue, dict):
            continue

        severity = issue.get("severity", "medium")
        category = issue.get("category", "unknown")
        impact = issue.get("impact", "Unknown impact")

        if isinstance(severity, str):
            severity = severity.upper()
        else:
            severity = "MEDIUM"

        if isinstance(category, str):
            category = category.lower()
        else:
            category = "unknown"

        if isinstance(impact, str):
            impact_str = impact[:100]
        else:
            impact_str = "Unknown impact"

        evidence = issue.get("evidence", [])
        evidence_signal = ""
        if isinstance(evidence, list) and evidence:
            first_evidence = evidence[0]
            if isinstance(first_evidence, dict) and "signal" in first_evidence:
                evidence_signal = f" (Signal: {str(first_evidence['signal'])[:50]})"
            elif isinstance(first_evidence, str):
                evidence_signal = f" (Signal: {first_evidence[:50]})"

        formatted_lines.append(f"[{severity} / {category}] {impact_str}{evidence_signal}")

        count += 1
        if count >= 6:
            break

    if not formatted_lines:
        return "No issues recorded"

    return "\n".join(formatted_lines)


def format_analysis_for_prompt(analysis) -> str:
    """Format analysis dict into readable text."""

    if isinstance(analysis, str):
        return analysis

    if not isinstance(analysis, dict):
        return "No analysis available"

    parts = []

    if "overall_health_score" in analysis:
        parts.append(f"Health Score: {analysis['overall_health_score']}/100")

    if "summary" in analysis:
        summary = analysis["summary"]
        if isinstance(summary, str):
            parts.append(f"Summary: {summary}")

    if parts:
        return "\n".join(parts)

    return "No analysis available"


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

COMPETITOR INTENT CLARITY: These may be informational publishers, not direct competitors. Name once, then describe the pattern. If the brand name could be confused with a technical term, note this as brand-intent ambiguity risk.

REQUIRED: You MUST:
- Name at least 2 of these domains in your analysis
- State the likely business consequence of that positioning gap
- Keep competitor references to 3 sentences maximum
- Do NOT fabricate beyond this data
"""


def _build_perplexity_competitive_section(competitive_context: dict | None) -> str:
    """Format Perplexity competitive intelligence as a prompt section.

    Returns empty string when competitive_context is absent, so the
    prompt section is cleanly omitted for non-enriched audits.

    Args:
        competitive_context: Dict from fetch_competitive_context(), or None.

    Returns:
        Formatted prompt section string, or empty string.
    """
    if not competitive_context or not isinstance(competitive_context, dict):
        return ""

    lines = ["COMPETITIVE CONTEXT (from Perplexity research — use to contextualize, "
             "NEVER to override structural scoring):\n"]

    # Competitors
    competitors = competitive_context.get("competitors", [])
    if competitors:
        lines.append("Named Competitors:")
        for comp in competitors:
            if not isinstance(comp, dict):
                continue
            name = comp.get("name", "Unknown")
            advantage = comp.get("advantage", "N/A")
            source = comp.get("source", "")
            source_note = f" [Source: {source}]" if source else ""
            lines.append(f"  - {name}: {advantage}{source_note}")
        lines.append("")

    # SERP features
    serp_features = competitive_context.get("serp_features", [])
    if serp_features:
        lines.append("SERP Feature Landscape:")
        for feat in serp_features:
            if not isinstance(feat, dict):
                continue
            feature_name = feat.get("feature", "")
            owner = feat.get("owner", "")
            status = feat.get("your_status", "Not present")
            lines.append(f"  - {feature_name}: owned by {owner} (your status: {status})")
        lines.append("")

    # Benchmarks
    benchmarks = competitive_context.get("industry_benchmarks", [])
    if benchmarks:
        lines.append("Industry Benchmarks:")
        for bench in benchmarks:
            if not isinstance(bench, dict):
                continue
            metric = bench.get("metric", "")
            value = bench.get("value", "")
            context = bench.get("context", "")
            source = bench.get("source", "")
            source_note = f" [Source: {source}]" if source else ""
            ctx_note = f" ({context})" if context else ""
            lines.append(f"  - {metric}: {value}{ctx_note}{source_note}")
        lines.append("")

    lines.append("IMPORTANT: This competitive data contextualizes the constraint "
                 "identified by crawl analysis. It does NOT change what the "
                 "primary constraint is — only helps explain WHY it matters "
                 "in the competitive landscape.\n")

    # Only return if we had actual data beyond the header/footer
    if not competitors and not serp_features and not benchmarks:
        return ""

    return "\n".join(lines)


def _fetch_and_store_competitive_context(
    audit: dict,
    fresh_competitors: bool = False,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> dict | None:
    """Fetch Perplexity competitive context and store it on the audit.

    Checks the competitor cache first (unless fresh_competitors=True).
    Saves the result to cache after a successful Perplexity call so that
    subsequent runs for the same domain use the same competitors.

    Args:
        audit: The audit dict.
        fresh_competitors: If True, bypass cache and query Perplexity fresh.
        cache_dir: Directory for competitor cache files.

    Returns:
        The competitive_context dict, or None.
    """
    primary = audit.get("primary_constraint", {})
    if not isinstance(primary, dict):
        return None

    domain = audit.get("domain", "")
    constraint_type = primary.get("type", "")
    constraint_statement = primary.get("statement", "")

    if not domain or not constraint_type or not constraint_statement:
        return None

    # --- Cache check ---
    if not fresh_competitors:
        cached = load_competitor_cache(domain, cache_dir=cache_dir)
        if cached:
            result = rebuild_competitive_context_from_cache(cached)
            audit["competitive_context"] = result
            age_days = 0
            try:
                from datetime import datetime, timezone
                cached_at = datetime.fromisoformat(
                    cached["cached_at"].replace("Z", "+00:00")
                )
                age_days = (datetime.now(timezone.utc) - cached_at).days
            except Exception:
                pass
            print(f"[C2] Competitor cache hit for {domain} (age: {age_days}d)")
            return result

    # --- Perplexity fetch ---
    # Prefer LLM-generated business profile (semantic understanding) over
    # the deterministic domain classifier description.
    business_description = ""
    bp = audit.get("business_profile")
    if isinstance(bp, dict) and bp.get("summary"):
        business_description = bp["summary"]
    else:
        classification = audit.get("domain_classification", {})
        if isinstance(classification, dict):
            description = classification.get("description", "")
            if description and classification.get("confidence") != "low":
                business_description = description

    result = fetch_competitive_context(
        domain=domain,
        constraint_type=constraint_type,
        constraint_statement=constraint_statement,
        business_description=business_description,
    )

    if result:
        audit["competitive_context"] = result
        cache_path = save_competitor_cache(domain, result, cache_dir=cache_dir)
        print(f"[C2] Perplexity competitive context loaded for {domain} (cached: {cache_path})")
    else:
        print(f"[C2] No Perplexity enrichment for {domain} (skipped or unavailable)")

    return result


def generate_executive_diagnosis(
    audit: dict,
    llm=None,
    provider_override: str | None = None,
    model_override: str | None = None,
    fresh_competitors: bool = False,
    competitor_cache_dir: str = DEFAULT_CACHE_DIR,
) -> dict:
    """Generate executive diagnosis from audit data with full crawl evidence.

    Args:
        audit: The audit dict (must have domain, analysis, issues, primary_constraint).
        llm: Optional pre-configured LLM provider. If None, uses get_audit_model().
        provider_override: Override LLM provider.
        model_override: Override LLM model.
        fresh_competitors: If True, bypass competitor cache and re-query Perplexity.
        competitor_cache_dir: Directory for competitor cache files.

    Returns:
        Updated audit dict with executive_diagnosis, or None on skip.
    """
    required_fields = ["domain", "analysis", "issues", "primary_constraint"]
    for field in required_fields:
        if field not in audit:
            print(f"[C2] Skipping {audit.get('domain', 'unknown')}: missing {field}")
            return None

    primary_constraint = audit["primary_constraint"]
    if not isinstance(primary_constraint, dict):
        print(f"[C2] Skipping {audit.get('domain', 'unknown')}: invalid primary_constraint")
        return None

    constraint_type = primary_constraint.get("type")
    constraint_statement = primary_constraint.get("statement")
    why_primary = primary_constraint.get("why_this_is_primary")
    confidence = primary_constraint.get("confidence", 0.7)

    if not constraint_type or not constraint_statement:
        print(f"[C2] Skipping {audit.get('domain', 'unknown')}: primary_constraint missing required fields")
        return None

    # Use audit-grade model
    if llm is None:
        llm = get_audit_model(
            provider_override=provider_override,
            model_override=model_override,
        )

    model_info = get_model_info(llm)
    print(f"[C2] model={model_info['model_used']} provider={model_info['provider_used']} domain={audit['domain']}")

    issues_text = format_issues_for_prompt(audit["issues"])
    analysis_text = format_analysis_for_prompt(audit["analysis"])

    # Build evidence block from audit's page_samples (includes visibility signals)
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    page_samples = audit.get("inputs", {}).get("page_samples", [])
    evidence = ""
    if page_samples:
        evidence = build_evidence_block({
            "domain": audit["domain"],
            "observed_inputs": {
                "page_samples": page_samples,
            },
            "local_trust": audit.get("local_trust"),
            "brand_serp": audit.get("brand_serp"),
            "social_presence": audit.get("social_presence"),
            "nap_consistency": audit.get("nap_consistency"),
            "conversion_readiness": audit.get("conversion_readiness"),
        })
    else:
        evidence = "NO CRAWL EVIDENCE AVAILABLE — diagnosis is speculative."

    # Build competitor context from SERP evidence
    competitor_context = _build_competitor_context(audit)

    # Perplexity competitive intelligence (optional — skips if no API key)
    competitive_context = audit.get("competitive_context")
    if not competitive_context or fresh_competitors:
        competitive_context = _fetch_and_store_competitive_context(
            audit,
            fresh_competitors=fresh_competitors,
            cache_dir=competitor_cache_dir,
        )
    perplexity_section = _build_perplexity_competitive_section(competitive_context)

    prompt = EXECUTIVE_DIAGNOSIS_PROMPT.format(
        domain=audit["domain"],
        constraint_type=constraint_type,
        constraint_statement=constraint_statement,
        why_primary=why_primary or "Not specified",
        confidence=confidence,
        analysis=analysis_text,
        issues=issues_text,
        evidence=evidence,
        competitor_context=competitor_context,
        perplexity_context=perplexity_section,
    )

    # Competitive narrative enrichment (additive — empty string when no data)
    try:
        from engine.enrichment.bundle_assembler import assemble_enrichment_bundle
        from engine.enrichment.competitive_templates import build_competitive_narrative
        enrichment = assemble_enrichment_bundle(audit)
        narrative = build_competitive_narrative(enrichment)
        if narrative:
            prompt += f"\n\n{narrative}\n\nUse this competitive data to strengthen your diagnosis."
    except Exception as e:
        print(f"[C2] Competitive narrative skipped: {e}")

    response = _call_llm(llm, prompt, max_tokens=1500)
    executive_diagnosis = parse_executive_diagnosis_response(response, confidence, llm=llm)

    # Attach model metadata
    executive_diagnosis["model_used"] = model_info["model_used"]
    executive_diagnosis["provider_used"] = model_info["provider_used"]

    audit["executive_diagnosis"] = executive_diagnosis

    return audit


def main():
    """
    Command-line interface for executive diagnosis worker.

    Usage:
        python -m engine.workers.executive_diagnosis_worker
        python -m engine.workers.executive_diagnosis_worker --data-path ./my_data
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="SEO Executive Diagnosis Worker - Generate C2 executive layer",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to the JSON data directory (default: ./data)",
    )

    args = parser.parse_args()

    print(f"[C2] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    llm = get_audit_model()

    audits = store.list_all("seo_audits")

    if not audits:
        print("[C2] No audits found")
        return

    print(f"[C2] Processing {len(audits)} audits...")

    processed = 0
    skipped = 0

    for audit in audits:
        domain = audit.get("domain", "unknown")

        if "executive_diagnosis" in audit:
            skipped += 1
            continue

        print(f"[C2] Generating executive diagnosis for {domain}...")

        updated_audit = generate_executive_diagnosis(audit, llm)

        if updated_audit:
            store.save("seo_audits", updated_audit)
            processed += 1
            print(f"[C2] Executive diagnosis saved for {domain}")

    print(f"[C2] Complete: {processed} processed, {skipped} skipped")


if __name__ == "__main__":
    main()
