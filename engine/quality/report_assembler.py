"""
report_assembler.py

Single source of truth for every data point the renderer needs.

Assembles a validated ReportData from a raw audit dict.
All validation and fixing happens here — the renderer becomes dumb formatting.

Usage:
    from engine.quality.report_assembler import assemble_report
    report = assemble_report(audit)
    # report.health_score, report.issues_table, etc. — all pre-validated
"""

import re
from dataclasses import dataclass
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Grade / Urgency helpers  (local copies — no import dependency on renderer)
# ---------------------------------------------------------------------------

_GRADE_THRESHOLDS = ((90, "A"), (75, "B"), (60, "C"), (40, "D"))

_PROMPT_LEAK_PATTERNS = (
    "return only valid json",
    "return a json array",
    "matches the specified schema",
    "could not be parsed",
    "not valid json",
    "previous response",
    "parse failed",
    "respond with only",
    "as an ai language model",
    "i cannot provide",
    "schema-only prompt",
    "exactly these keys",
    "do not include any additional",
    "your previous response could not",
)

_TRUNCATION_PATTERNS = (
    re.compile(r"\bpages ares\b", re.IGNORECASE),
    re.compile(r"\bURLs ares\b", re.IGNORECASE),
)

# Substitutions that fix known LLM text artifacts
_TEXT_FIXES = (
    (re.compile(r"\bpages ares\b", re.IGNORECASE), "pages are"),
    (re.compile(r"\bURLs ares\b", re.IGNORECASE), "URLs are"),
)


def _grade(score: int) -> str:
    for threshold, letter in _GRADE_THRESHOLDS:
        if score >= threshold:
            return letter
    return "F"


def _urgency(score: int) -> str:
    if score < 40:
        return "Urgent"
    if score < 60:
        return "Important"
    if score < 80:
        return "Moderate"
    return "Optimization"


def _safe_get(obj, *keys, default=None):
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _strip_artifacts(text: str) -> str:
    """Remove GPT bold artifacts from text."""
    if not isinstance(text, str):
        return str(text) if text else ""
    result = text.strip()
    if result.startswith("**") and result.endswith("**") and len(result) > 4:
        return result[2:-2].strip()
    if result.startswith("** "):
        result = result[3:].strip()
    elif result.startswith("**"):
        result = result[2:].strip()
    if result.endswith("**"):
        result = result[:-2].strip()
    return result


def _has_prompt_leak(text: str) -> bool:
    if not isinstance(text, str):
        return False
    lower = text.lower()
    return any(p in lower for p in _PROMPT_LEAK_PATTERNS)


def _has_404_in_meta(text: str) -> bool:
    return isinstance(text, str) and "404 not found" in text.lower()


def _has_truncation_artifact(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return any(p.search(text) for p in _TRUNCATION_PATTERNS)


def _is_200_page(page: dict) -> bool:
    code = page.get("status_code") or page.get("response_code") or 200
    return int(code) == 200


def _normalize_url(url: str) -> str:
    return url.strip("/")


# ---------------------------------------------------------------------------
# ReportData — frozen dataclass (single source of truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportData:
    # Cover
    domain: str
    date: str
    health_score: int
    grade: str
    urgency: str

    # Executive Decision Page (Layer 1 opener)
    primary_constraint_type: str
    primary_constraint_statement: str
    cost_bullets: list          # from C2 what_breaks_if_ignored, max 3
    top_actions: list           # from C3 must_do dicts, max 3
    ownership: dict             # {'internal': [...], 'outsourced': [...]}

    # Data tables — ALL deterministic, no LLM
    issues_table: list          # [{severity, category, impact, fix_guidance}]
    crawl_stats: dict           # {pages, thin_count, meta_missing, h1_missing, schema_count, inaccessible}
    psi_stats: dict             # {avg_200_only, worst_url, worst_score, sample_size}
    link_stats: dict            # {orphans, dead_ends, depth_distribution, homepage_concentration}
    radar_scores: dict          # {tech, authority, content, conversion, overall, weakest, strongest}
    visibility_signals: dict    # raw from digital_visibility or {}
    competitor_table: list      # [{name, what_better, source}]
    you_vs_competitor: dict     # {avg_words, meta_fraction, psi, schema_fraction, h1_fraction, comp_psi}
    serp_features: list         # [{feature, owner, your_status}]
    implementation_specs: list  # [{url, type, draft, char_count}] — 200-status only, no "404 Not Found"
    link_recommendations: list  # [{from_url, to_url, anchor, why}]

    # LLM narrative slots — can be empty; report still works without them
    c2_narrative: str
    c2_what_to_do_first: str
    c2_what_not_to_do: list
    c2_strategic_outlook: str
    c3_must_do: list
    c3_must_not_do: list
    c3_execution_paths: dict
    c3_decision_risks: list
    cost_of_inaction: str
    owner_summary: list         # 5 bullets synthesised from C1+C2+C3

    # Manifest / quality
    manifest: dict
    evidence_verification: dict
    confidence: dict

    # Validation log (populated by assemble_report — callers may log or ignore)
    validation_warnings: list
    validation_fixes: list


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_report(audit: dict) -> ReportData:
    """
    Build a pre-validated ReportData from a raw SEO audit dict.

    All validation and fixing is performed here.  The renderer consumes
    ReportData and does formatting only — no data decisions.

    Validation failures are logged to ReportData.validation_warnings and
    ReportData.validation_fixes.  Data is always fixed before returning;
    broken data is never passed downstream.
    """
    warnings: list = []
    fixes: list = []

    # ------------------------------------------------------------------
    # 1. Raw extraction helpers
    # ------------------------------------------------------------------
    domain = audit.get("domain", "unknown.com")
    created_at = audit.get("created_at", "")
    analysis = audit.get("analysis") or {}
    page_samples_raw = _safe_get(audit, "inputs", "page_samples") or []
    page_samples = [p for p in page_samples_raw if isinstance(p, dict)]
    pages_200 = [p for p in page_samples if _is_200_page(p)]

    known_urls_raw = {p["url"] for p in page_samples if p.get("url")}
    known_urls_norm = {_normalize_url(u) for u in known_urls_raw}

    primary_constraint = audit.get("primary_constraint") or {}
    exec_diag = audit.get("executive_diagnosis") or {}
    decision_layer = audit.get("decision_layer") or {}

    # ------------------------------------------------------------------
    # 2. Cover fields
    # ------------------------------------------------------------------
    date = _assemble_date(created_at)

    raw_score = analysis.get("overall_health_score")
    health_score, score_fix = _assemble_health_score(raw_score)
    if score_fix:
        fixes.append(score_fix)

    computed_grade = _grade(health_score)
    computed_urgency = _urgency(health_score)

    # ------------------------------------------------------------------
    # 3. Executive Decision Page
    # ------------------------------------------------------------------
    pc_type = _strip_artifacts(primary_constraint.get("type", "") or "")
    pc_statement = _strip_artifacts(primary_constraint.get("statement", "") or "")

    if _has_prompt_leak(pc_statement):
        warnings.append("prompt-leak: primary_constraint.statement contains leaked prompt text")
        pc_statement = ""
    if _has_truncation_artifact(pc_statement):
        warnings.append("truncation: primary_constraint.statement contains 'ares' artifact")

    cost_bullets = _assemble_cost_bullets(exec_diag, warnings)
    top_actions = _assemble_top_actions(decision_layer, warnings)
    ownership = _assemble_ownership(decision_layer)

    # ------------------------------------------------------------------
    # 4. Data tables
    # ------------------------------------------------------------------
    issues_table = _assemble_issues_table(
        audit.get("issues") or [], page_samples, known_urls_norm, warnings,
    )

    crawl_stats = _assemble_crawl_stats(page_samples)

    # Validate: crawl_stats.pages must equal len(page_samples)
    if crawl_stats["pages"] != len(page_samples):
        warnings.append(
            f"consistency: crawl_stats.pages={crawl_stats['pages']} "
            f"!= len(page_samples)={len(page_samples)}"
        )

    psi_stats = _assemble_psi_stats(pages_200, warnings)
    link_stats = _assemble_link_stats(audit)
    radar_scores = _assemble_radar_scores(audit, pages_200, warnings, fixes)
    visibility_signals = audit.get("digital_visibility") or {}
    competitor_table = _assemble_competitor_table(audit)
    you_vs_competitor = _assemble_you_vs_competitor(page_samples, pages_200, audit)
    serp_features = _assemble_serp_features(audit)
    implementation_specs = _assemble_implementation_specs(audit, pages_200, warnings, fixes)
    link_recommendations = _assemble_link_recommendations(audit)

    # ------------------------------------------------------------------
    # 5. LLM narrative slots — prompt-leak and artifact checks
    # ------------------------------------------------------------------
    c2_narrative = _clean_narrative(exec_diag.get("constraint_statement", "") or "", "c2.constraint_statement", warnings)
    c2_what_to_do_first = _clean_narrative(exec_diag.get("what_to_do_first", "") or "", "c2.what_to_do_first", warnings)
    c2_what_not_to_do = _clean_list(exec_diag.get("what_not_to_do_yet", []), "c2.what_not_to_do_yet", warnings)
    c2_strategic_outlook = _clean_narrative(exec_diag.get("strategic_narrative", "") or "", "c2.strategic_narrative", warnings)

    c3_must_do = _assemble_c3_must_do(decision_layer, warnings)
    c3_must_not_do = _assemble_c3_list(decision_layer.get("must_not_do") or [], "c3.must_not_do", warnings)
    c3_execution_paths = decision_layer.get("execution_paths") or {}
    c3_decision_risks = _assemble_c3_list(decision_layer.get("decision_risks") or [], "c3.decision_risks", warnings)

    inaction = decision_layer.get("if_nothing_changes", "") or ""
    cost_of_inaction = _clean_narrative(inaction, "c3.if_nothing_changes", warnings)

    owner_summary = _assemble_owner_summary(primary_constraint, exec_diag, decision_layer, domain, warnings)

    # ------------------------------------------------------------------
    # 6. Manifest / quality
    # ------------------------------------------------------------------
    manifest = audit.get("pipeline_manifest") or {}
    evidence_verification = audit.get("evidence_verification") or {}
    confidence = _assemble_confidence(primary_constraint, exec_diag, decision_layer)

    return ReportData(
        domain=domain,
        date=date,
        health_score=health_score,
        grade=computed_grade,
        urgency=computed_urgency,
        primary_constraint_type=pc_type,
        primary_constraint_statement=pc_statement,
        cost_bullets=cost_bullets,
        top_actions=top_actions,
        ownership=ownership,
        issues_table=issues_table,
        crawl_stats=crawl_stats,
        psi_stats=psi_stats,
        link_stats=link_stats,
        radar_scores=radar_scores,
        visibility_signals=visibility_signals,
        competitor_table=competitor_table,
        you_vs_competitor=you_vs_competitor,
        serp_features=serp_features,
        implementation_specs=implementation_specs,
        link_recommendations=link_recommendations,
        c2_narrative=c2_narrative,
        c2_what_to_do_first=c2_what_to_do_first,
        c2_what_not_to_do=c2_what_not_to_do,
        c2_strategic_outlook=c2_strategic_outlook,
        c3_must_do=c3_must_do,
        c3_must_not_do=c3_must_not_do,
        c3_execution_paths=c3_execution_paths,
        c3_decision_risks=c3_decision_risks,
        cost_of_inaction=cost_of_inaction,
        owner_summary=owner_summary,
        manifest=manifest,
        evidence_verification=evidence_verification,
        confidence=confidence,
        validation_warnings=warnings,
        validation_fixes=fixes,
    )


# ---------------------------------------------------------------------------
# Field assemblers
# ---------------------------------------------------------------------------


def _assemble_date(created_at: str) -> str:
    if not created_at:
        return datetime.now(timezone.utc).strftime("%B %d, %Y")
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        return dt.strftime("%B %d, %Y")
    except (ValueError, AttributeError):
        return created_at


def _assemble_health_score(raw) -> tuple:
    """Return (int_score, fix_description_or_None)."""
    if raw is None:
        return 0, "fix: health_score missing → defaulted to 0"
    if isinstance(raw, float):
        score = int(raw)
        fix = f"fix: health_score was float {raw} → coerced to int {score}"
    elif isinstance(raw, int):
        score = raw
        fix = None
    else:
        try:
            score = int(raw)
            fix = f"fix: health_score was {type(raw).__name__} '{raw}' → coerced to int {score}"
        except (ValueError, TypeError):
            return 0, f"fix: health_score '{raw}' could not be parsed → defaulted to 0"

    if score < 0:
        return 0, f"fix: health_score {score} < 0 → clamped to 0"
    if score > 100:
        return 100, f"fix: health_score {score} > 100 → clamped to 100"
    return score, fix


def _assemble_cost_bullets(exec_diag: dict, warnings: list) -> list:
    raw = exec_diag.get("what_breaks_if_ignored") or []
    if not isinstance(raw, list):
        return []
    bullets = []
    for item in raw[:3]:
        text = _strip_artifacts(str(item))
        if _has_prompt_leak(text):
            warnings.append(f"prompt-leak: cost_bullet skipped: {text[:60]!r}")
            continue
        if _has_404_in_meta(text):
            warnings.append(f"404-filter: cost_bullet skipped (contains '404 Not Found'): {text[:60]!r}")
            continue
        bullets.append(text)
    return bullets


def _assemble_top_actions(decision_layer: dict, warnings: list) -> list:
    must_do = decision_layer.get("must_do") or []
    if not isinstance(must_do, list):
        return []
    actions = []
    for item in must_do[:3]:
        if isinstance(item, dict):
            action_text = _strip_artifacts(item.get("action") or item.get("decision") or "")
            if _has_prompt_leak(action_text):
                warnings.append(f"prompt-leak: top_action skipped: {action_text[:60]!r}")
                continue
            actions.append({
                "action": action_text,
                "why": _strip_artifacts(item.get("why", "") or ""),
                "timeline": _strip_artifacts(item.get("timeline") or item.get("time_horizon") or ""),
                "success_criteria": item.get("success_criteria") or [],
            })
        elif isinstance(item, str):
            text = _strip_artifacts(item)
            if not _has_prompt_leak(text):
                actions.append({"action": text, "why": "", "timeline": "", "success_criteria": []})
    return actions


def _assemble_ownership(decision_layer: dict) -> dict:
    paths = decision_layer.get("execution_paths") or {}
    if not isinstance(paths, dict):
        return {}
    result = {}
    if paths.get("internal"):
        who = paths["internal"].get("who") or []
        if who:
            result["internal"] = [str(w) for w in who]
    if paths.get("outsourced"):
        who = paths["outsourced"].get("who") or []
        if who:
            result["outsourced"] = [str(w) for w in who]
    return result


def _assemble_issues_table(
    issues: list,
    page_samples: list,
    known_urls_norm: set,
    warnings: list,
) -> list:
    """Build issues table. Flag issues whose evidence URLs aren't in the crawl."""
    table = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue

        severity = (issue.get("severity") or "medium").lower()
        category = (issue.get("category") or "General").title()
        impact = _strip_artifacts(issue.get("impact", "") or "")
        fix_guidance = _strip_artifacts(issue.get("fix_guidance", "") or "")

        if _has_prompt_leak(impact) or _has_prompt_leak(fix_guidance):
            warnings.append(f"prompt-leak: issues_table row skipped ({category})")
            continue

        # Check evidence URLs against known crawl
        evidence = issue.get("evidence") or []
        if isinstance(evidence, list):
            for ev in evidence:
                ev_str = str(ev)
                url_matches = re.findall(r'/[\w/\-]+', ev_str)
                for url in url_matches:
                    norm = _normalize_url(url)
                    if norm and len(norm) > 2 and norm not in known_urls_norm:
                        # Only warn, don't skip — issues are still valid
                        warnings.append(
                            f"url-validation: issue '{category}' evidence URL "
                            f"'{url}' not found in page_samples"
                        )
                        break

        table.append({
            "severity": severity,
            "category": category,
            "impact": impact,
            "fix_guidance": fix_guidance,
            "evidence": evidence,
        })

    # Sort: high → medium → low, then category for stability
    _sev_order = {"high": 0, "medium": 1, "low": 2}
    table.sort(key=lambda r: (_sev_order.get(r["severity"], 1), r["category"]))
    return table


def _assemble_crawl_stats(page_samples: list) -> dict:
    """Compute deterministic crawl statistics from page samples."""
    total = len(page_samples)
    thin_count = sum(1 for p in page_samples if (p.get("word_count") or 0) < 300)
    meta_missing = sum(1 for p in page_samples if not p.get("has_meta_description"))
    h1_missing = sum(1 for p in page_samples if not p.get("has_h1"))
    schema_count = sum(
        1 for p in page_samples
        if p.get("has_schema") or p.get("schema_types") or p.get("structured_data")
    )
    inaccessible = sum(
        1 for p in page_samples
        if not _is_200_page(p)
    )
    return {
        "pages": total,
        "thin_count": thin_count,
        "meta_missing": meta_missing,
        "h1_missing": h1_missing,
        "schema_count": schema_count,
        "inaccessible": inaccessible,
    }


def _assemble_psi_stats(pages_200: list, warnings: list) -> dict:
    """Compute PSI stats from 200-status pages only."""
    psi_pages = []
    for p in pages_200:
        cwv = p.get("core_web_vitals")
        if not cwv or not isinstance(cwv, dict):
            continue
        score = cwv.get("performance_score_display")
        if score is None:
            continue
        try:
            psi_pages.append((p.get("url", ""), int(score)))
        except (ValueError, TypeError):
            warnings.append(
                f"psi-parse: could not parse performance_score_display={score!r} for {p.get('url', '?')}"
            )

    if not psi_pages:
        return {"avg_200_only": None, "worst_url": None, "worst_score": None, "sample_size": 0}

    avg = int(sum(s for _, s in psi_pages) / len(psi_pages))
    worst_url, worst_score = min(psi_pages, key=lambda x: x[1])

    return {
        "avg_200_only": avg,
        "worst_url": worst_url,
        "worst_score": worst_score,
        "sample_size": len(psi_pages),
    }


def _assemble_link_stats(audit: dict) -> dict:
    """Extract link graph statistics."""
    link_analysis = audit.get("link_analysis") or {}
    if not isinstance(link_analysis, dict):
        return {}
    return {
        "orphans": link_analysis.get("orphan_pages") or link_analysis.get("orphan_count", 0),
        "dead_ends": link_analysis.get("dead_ends") or link_analysis.get("dead_end_count", 0),
        "depth_distribution": link_analysis.get("depth_distribution") or {},
        "homepage_concentration": link_analysis.get("homepage_concentration", 0),
    }


def _assemble_radar_scores(
    audit: dict, pages_200: list, warnings: list, fixes: list
) -> dict:
    """
    Extract and validate radar dimension scores.

    Validation rules:
    - If no backlink data: authority caps at 50
    - If >75% pages inaccessible: no dimension exceeds 40
    """
    scores = audit.get("category_scores") or {}
    if not isinstance(scores, dict):
        return {}

    dims = scores.get("dimensions") or {}
    tech = int(dims.get("technical") or 0)
    auth = int(dims.get("authority") or 0)
    content = int(dims.get("content") or 0)
    conv = int(dims.get("conversion") or 0)
    overall = scores.get("overall", 0)
    weakest = scores.get("weakest_dimension", "")
    strongest = scores.get("strongest_dimension", "")

    # Rule: no backlink data → authority caps at 50
    has_backlink_data = _has_backlink_data(audit)
    if not has_backlink_data and auth > 50:
        fixes.append(f"fix: radar authority {auth} → 50 (no backlink data)")
        auth = 50

    # Rule: if >75% pages inaccessible, no dimension exceeds 40
    page_samples_raw = _safe_get(audit, "inputs", "page_samples") or []
    page_samples = [p for p in page_samples_raw if isinstance(p, dict)]
    total = len(page_samples)
    if total > 0:
        inaccessible = sum(1 for p in page_samples if not _is_200_page(p))
        inaccessible_pct = inaccessible / total
        if inaccessible_pct > 0.75:
            capped = []
            if tech > 40:
                capped.append(f"tech {tech}→40")
                tech = 40
            if auth > 40:
                capped.append(f"auth {auth}→40")
                auth = 40
            if content > 40:
                capped.append(f"content {content}→40")
                content = 40
            if conv > 40:
                capped.append(f"conv {conv}→40")
                conv = 40
            if capped:
                fixes.append(
                    f"fix: radar scores capped at 40 ({inaccessible_pct:.0%} pages inaccessible): "
                    + ", ".join(capped)
                )

    return {
        "tech": tech,
        "authority": auth,
        "content": content,
        "conversion": conv,
        "overall": overall,
        "weakest": weakest,
        "strongest": strongest,
        "detail": scores.get("detail") or {},
    }


def _has_backlink_data(audit: dict) -> bool:
    """Return True if the audit has any backlink / domain authority data."""
    semrush = audit.get("semrush_enrichment") or {}
    if isinstance(semrush, dict) and semrush.get("backlinks"):
        return True
    enrichment = audit.get("serp_enrichment") or {}
    if isinstance(enrichment, dict) and enrichment.get("backlink_profile"):
        return True
    return False


def _assemble_competitor_table(audit: dict) -> list:
    competitive = audit.get("competitive_context") or {}
    if not isinstance(competitive, dict):
        return []
    competitors = competitive.get("competitors") or []
    if not isinstance(competitors, list):
        return []
    result = []
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        result.append({
            "name": comp.get("name", "Unknown"),
            "what_better": comp.get("advantage") or comp.get("what_they_do_better", "N/A"),
            "source": comp.get("source") or comp.get("cited_source", ""),
        })
    return result


def _assemble_you_vs_competitor(
    page_samples: list, pages_200: list, audit: dict
) -> dict:
    """Build the 'You vs Top Competitor' comparison data.

    PSI uses 200-status pages only.
    """
    total = len(page_samples)
    if total == 0:
        return {}

    avg_words = int(sum(p.get("word_count", 0) or 0 for p in page_samples) / total)
    meta_count = sum(1 for p in page_samples if p.get("has_meta_description"))
    schema_count = sum(
        1 for p in page_samples
        if p.get("has_schema") or p.get("schema_types") or p.get("structured_data")
    )
    h1_count = sum(1 for p in page_samples if p.get("has_h1"))

    # PSI from 200-status pages only
    psi_scores = []
    for p in pages_200:
        cwv = p.get("core_web_vitals") or {}
        score = cwv.get("performance_score_display")
        if score is not None:
            try:
                psi_scores.append(int(score))
            except (ValueError, TypeError):
                pass
    you_psi = int(sum(psi_scores) / len(psi_scores)) if psi_scores else None

    # Competitor PSI
    comp_psi = None
    comp_psi_data = audit.get("competitor_pagespeed") or {}
    if isinstance(comp_psi_data, dict):
        measured = {k: v for k, v in comp_psi_data.items() if isinstance(v, dict) and "score" in v}
        if measured:
            raw_score = next(iter(measured.values())).get("score")
            if raw_score is not None:
                try:
                    comp_psi = int(raw_score)
                except (ValueError, TypeError):
                    pass

    return {
        "avg_words": avg_words,
        "meta_fraction": f"{meta_count}/{total}",
        "psi": you_psi,
        "schema_fraction": f"{schema_count}/{total}",
        "h1_fraction": f"{h1_count}/{total}",
        "comp_psi": comp_psi,
    }


def _assemble_serp_features(audit: dict) -> list:
    competitive = audit.get("competitive_context") or {}
    if not isinstance(competitive, dict):
        return []
    features = competitive.get("serp_features") or competitive.get("serp_feature_ownership") or []
    if not isinstance(features, list):
        return []
    result = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        result.append({
            "feature": feat.get("feature") or feat.get("name", ""),
            "owner": feat.get("owner") or feat.get("owned_by", ""),
            "your_status": feat.get("your_status") or feat.get("status", "Not present"),
        })
    return result


def _assemble_implementation_specs(
    audit: dict, pages_200: list, warnings: list, fixes: list
) -> list:
    """
    Build implementation specs (meta descriptions, JSON-LD, image specs).

    Rules:
    - Only include specs for pages with status 200
    - Filter out any spec whose draft contains '404 Not Found'
    """
    specs = audit.get("implementation_specs") or {}
    if not isinstance(specs, dict):
        return []

    pages_200_urls = {_normalize_url(p.get("url", "")) for p in pages_200}
    result = []

    # Meta descriptions
    for spec in specs.get("meta_descriptions") or []:
        if not isinstance(spec, dict):
            continue
        target = spec.get("target_page", "/")
        tag = spec.get("meta_tag", "") or ""

        if _has_404_in_meta(tag):
            fixes.append(f"fix: implementation_spec removed (404 in meta_tag): {target}")
            warnings.append(f"404-filter: meta spec for {target} contained '404 Not Found'")
            continue

        norm_target = _normalize_url(target)
        if pages_200_urls and norm_target and norm_target not in pages_200_urls:
            # Non-200 page — skip
            fixes.append(f"fix: implementation_spec skipped (non-200 page): {target}")
            continue

        if _has_prompt_leak(tag):
            warnings.append(f"prompt-leak: meta_spec for {target} contains leaked prompt text")
            continue

        result.append({
            "url": target,
            "type": "meta_description",
            "draft": tag,
            "char_count": len(tag),
        })

    # JSON-LD
    for spec in specs.get("json_ld") or []:
        if not isinstance(spec, dict):
            continue
        target = spec.get("target_page", "/")
        norm_target = _normalize_url(target)
        if pages_200_urls and norm_target and norm_target not in pages_200_urls:
            fixes.append(f"fix: json-ld spec skipped (non-200 page): {target}")
            continue
        result.append({
            "url": target,
            "type": "json_ld",
            "schema_type": spec.get("schema_type", ""),
            "code": spec.get("code", ""),
            "instructions": spec.get("instructions", ""),
        })

    return result


def _assemble_link_recommendations(audit: dict) -> list:
    recs = audit.get("link_recommendations") or []
    if not isinstance(recs, list):
        return []
    result = []
    for rec in recs:
        if not isinstance(rec, dict):
            continue
        result.append({
            "from_url": rec.get("from_url") or rec.get("source_url", ""),
            "to_url": rec.get("to_url") or rec.get("target_url", ""),
            "anchor": rec.get("anchor_text") or rec.get("anchor", ""),
            "why": _strip_artifacts(rec.get("why") or rec.get("reason", "")),
        })
    return result


def _clean_narrative(text: str, field_name: str, warnings: list) -> str:
    """Strip artifacts, fix known LLM text errors, check for prompt leaks."""
    if not isinstance(text, str):
        return ""
    cleaned = _strip_artifacts(text)
    if _has_prompt_leak(cleaned):
        warnings.append(f"prompt-leak: {field_name} contains leaked prompt text → cleared")
        return ""
    if _has_404_in_meta(cleaned):
        warnings.append(f"404-filter: {field_name} contains '404 Not Found' → cleared")
        return ""
    # Fix known LLM truncation artifacts ("pages ares" → "pages are")
    for pattern, replacement in _TEXT_FIXES:
        if pattern.search(cleaned):
            warnings.append(f"truncation-fix: {field_name} 'ares' artifact corrected")
            cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _clean_list(items: list, field_name: str, warnings: list) -> list:
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        text = _clean_narrative(str(item), field_name, warnings)
        if text:
            result.append(text)
    return result


def _assemble_c3_must_do(decision_layer: dict, warnings: list) -> list:
    must_do = decision_layer.get("must_do") or []
    if not isinstance(must_do, list):
        return []
    result = []
    for item in must_do:
        if isinstance(item, dict):
            decision = _clean_narrative(item.get("decision", "") or "", "c3.must_do.decision", warnings)
            result.append({
                "decision": decision,
                "why": _clean_narrative(item.get("why", "") or "", "c3.must_do.why", warnings),
                "time_horizon": _strip_artifacts(item.get("time_horizon", "") or ""),
                "success_criteria": item.get("success_criteria") or [],
            })
        elif isinstance(item, str):
            text = _clean_narrative(item, "c3.must_do", warnings)
            if text:
                result.append({"decision": text, "why": "", "time_horizon": "", "success_criteria": []})
    return result


def _assemble_c3_list(items: list, field_name: str, warnings: list) -> list:
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if isinstance(item, dict):
            cleaned = {k: _strip_artifacts(v) if isinstance(v, str) else v for k, v in item.items()}
            result.append(cleaned)
        elif isinstance(item, str):
            text = _clean_narrative(item, field_name, warnings)
            if text:
                result.append({"decision": text})
    return result


def _assemble_owner_summary(
    primary_constraint: dict,
    exec_diag: dict,
    decision_layer: dict,
    domain: str,
    warnings: list,
) -> list:
    """Assemble 5 owner-facing bullets from C1+C2+C3."""
    bullets = []

    # 1. Core problem
    this_means = _strip_artifacts(primary_constraint.get("this_means", "") or "")
    stmt = _strip_artifacts(primary_constraint.get("statement", "") or "")
    bullet_1 = this_means or stmt
    if _has_prompt_leak(bullet_1):
        warnings.append("prompt-leak: owner_summary bullet 1 cleared")
        bullet_1 = ""
    bullets.append(bullet_1)

    # 2. Why it matters
    why = _strip_artifacts(exec_diag.get("why_this_matters", "") or "")
    if _has_prompt_leak(why):
        warnings.append("prompt-leak: owner_summary bullet 2 cleared")
        why = ""
    bullets.append(why.split(". ")[0].rstrip(".") + "." if why else "")

    # 3. First move
    what_first = _strip_artifacts(exec_diag.get("what_to_do_first", "") or "")
    if _has_prompt_leak(what_first):
        warnings.append("prompt-leak: owner_summary bullet 3 cleared")
        what_first = ""
    must_do = decision_layer.get("must_do") or []
    if not what_first and must_do and isinstance(must_do[0], dict):
        what_first = _strip_artifacts(must_do[0].get("decision", "") or "")
    bullets.append(what_first)

    # 4. What NOT to do
    must_not = decision_layer.get("must_not_do") or []
    not_text = ""
    if must_not and isinstance(must_not[0], dict):
        not_text = _strip_artifacts(must_not[0].get("decision", "") or "")
    bullets.append(not_text)

    # 5. Strategic outlook
    strategic = _strip_artifacts(exec_diag.get("strategic_narrative", "") or "")
    if _has_prompt_leak(strategic):
        warnings.append("prompt-leak: owner_summary bullet 5 cleared")
        strategic = ""
    bullets.append(strategic.split(". ")[0].rstrip(".") + "." if strategic else "")

    return bullets


def _assemble_confidence(
    primary_constraint: dict,
    exec_diag: dict,
    decision_layer: dict,
) -> dict:
    """Collect confidence scores from C1, C2, C3."""
    c1_conf = primary_constraint.get("confidence")
    c2_conf = exec_diag.get("confidence")
    c3_conf = decision_layer.get("confidence")

    def _to_float(v):
        if v is None:
            return None
        try:
            f = float(v)
            return f if f <= 1.0 else f / 100.0
        except (ValueError, TypeError):
            return None

    return {
        "c1": _to_float(c1_conf),
        "c2": _to_float(c2_conf),
        "c3": _to_float(c3_conf),
    }
