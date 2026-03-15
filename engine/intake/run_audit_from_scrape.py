#!/usr/bin/env python3
"""
run_audit_from_scrape.py

End-to-end pipeline: scrape a live site, then run the full SEO audit.

Combines site_scraper (intake) with run_audit_from_crawl (pipeline)
so a single command takes a URL and produces a rendered audit report.

Usage:
    python -m engine.intake.run_audit_from_scrape --url https://example.com
    python -m engine.intake.run_audit_from_scrape --url https://example.com --max-pages 10
    python -m engine.intake.run_audit_from_scrape --url https://example.com --scrape-only
    python -m engine.intake.run_audit_from_scrape --url https://example.com --provider openai --clean
"""

import argparse
import json
import os
import sys
import time
from urllib.parse import urlparse

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

from engine.intake.site_scraper import scrape_site
from engine.quality.evidence_verifier import verify_audit_claims


def calculate_crawl_completeness(config: dict) -> dict:
    """Calculate crawl completeness from scrape results.

    Counts total discovered URLs (page URLs + all internal_links from
    crawled pages + inaccessible + blocked) vs successfully crawled pages.

    Args:
        config: The scrape result dict.

    Returns:
        Dict with discovered, crawled, blocked, completeness_pct.
    """
    observed = config.get("observed_inputs", {})
    page_samples = observed.get("page_samples", [])
    inaccessible = observed.get("inaccessible_pages", [])
    metadata = config.get("scrape_metadata", {})
    blocked = metadata.get("blocked_pages", [])

    crawled = len([p for p in page_samples if isinstance(p, dict)])
    blocked_count = len(blocked)

    # Build the total discovered URL set from all sources.
    # Normalize to path-only so absolute and relative URLs deduplicate.
    discovered_urls: set[str] = set()

    def _normalize_url(raw: str) -> str:
        """Strip scheme+host, return lowercase path without trailing slash."""
        raw = raw.strip()
        parsed = urlparse(raw)
        path = parsed.path if parsed.path else "/"
        return path.rstrip("/").lower() or "/"

    # Add all crawled page URLs
    for page in page_samples:
        if isinstance(page, dict) and page.get("url"):
            discovered_urls.add(_normalize_url(page["url"]))

    # Add all internal links found on crawled pages
    for page in page_samples:
        if not isinstance(page, dict):
            continue
        for link in page.get("internal_links", []):
            if isinstance(link, str) and link.strip():
                discovered_urls.add(_normalize_url(link))

    # Add inaccessible page URLs
    for page in inaccessible:
        if isinstance(page, dict) and page.get("url"):
            discovered_urls.add(_normalize_url(page["url"]))

    # Add blocked page URLs
    for page in blocked:
        if isinstance(page, dict) and page.get("url"):
            discovered_urls.add(_normalize_url(page["url"]))

    discovered = len(discovered_urls)

    if discovered == 0:
        completeness_pct = 100.0
    else:
        completeness_pct = round(crawled / discovered * 100, 1)

    return {
        "discovered": discovered,
        "crawled": crawled,
        "blocked": blocked_count,
        "completeness_pct": completeness_pct,
    }


def save_crawl_config(config: dict, output_dir: str) -> str:
    """Save scrape result as a crawl config JSON file.

    Args:
        config: The scrape result dict.
        output_dir: Directory to write the config file.

    Returns:
        Path to the saved config file.
    """
    os.makedirs(output_dir, exist_ok=True)
    domain = config.get("domain", "unknown")
    filename = domain.replace(".", "_").replace("-", "_") + "_config.json"
    path = os.path.join(output_dir, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return path


def _build_visibility_signals_manifest(config: dict, manifest: dict) -> None:
    """Populate manifest with visibility signal statuses from scraper + SERP data.

    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    """
    signals = {}

    gbp = config.get("local_trust") or {}
    signals["gbp"] = "detected" if gbp.get("gbp_detected") else "not_detected"

    brand = config.get("brand_serp") or {}
    signals["brand_serp"] = "owns_position_1" if brand.get("owns_position_1") else "missing"

    social = config.get("social_presence") or {}
    signals["social"] = social.get("score", 0)

    nap = config.get("nap_consistency") or {}
    signals["nap"] = nap.get("score", 0)

    conv = config.get("conversion_readiness") or {}
    signals["conversion"] = conv.get("score", 0)

    active = sum(1 for k, v in signals.items() if v not in (0, "not_detected", "missing"))
    manifest["visibility_signals"] = {"status": "ok", "active": active, "signals": signals}


def _print_manifest(manifest: dict, domain: str) -> None:
    """Print a human-readable pipeline execution manifest."""
    # Ordered list of modules to report on
    steps = [
        ("scraper", "Scraper"),
        ("stealth_retry", "Stealth retry (Scrapling)"),
        ("csr_rendering", "CSR rendering (Playwright)"),
        ("crawl_completeness", "Crawl completeness"),
        ("screenshots", "Screenshots (Playwright)"),
        ("serp_enrichment", "SERP enrichment (SearXNG)"),
        ("visibility_signals", "Visibility signals (5 signals)"),
        ("dataforseo_enrichment", "DataForSEO enrichment"),
        ("semrush_enrichment", "SEMrush enrichment"),
        ("pagespeed_enrichment", "PageSpeed enrichment"),
        ("business_profile", "Business profile (LLM)"),
        ("perplexity_enrichment", "Perplexity competitor discovery"),
        ("llm_audit", "LLM audit generation"),
        ("framework_guidance", "Framework detection"),
        ("evidence_verification", "Evidence verification"),
        ("health_scoring", "Health scoring"),
        ("c1_worker", "C1 Primary Constraint"),
        ("c2_worker", "C2 Executive Diagnosis"),
        ("competitor_pagespeed", "Competitor PageSpeed"),
        ("c3_worker", "C3 Decision Layer"),
        ("copy_editor", "Copy editor"),
        ("gatekeeper", "Gatekeeper"),
        ("markdown_render", "Markdown render"),
        ("docx_export", "DOCX export"),
    ]

    lines = [f"\nPIPELINE MANIFEST — {domain}", "=" * (20 + len(domain))]
    active = 0
    total = 0

    for key, label in steps:
        entry = manifest.get(key)
        if entry is None:
            continue
        total += 1
        status = entry.get("status", "unknown")

        if status == "ok":
            active += 1
            detail = _format_manifest_detail(key, entry)
            lines.append(f"  + {label}{detail}")
        elif status == "reviewed":
            active += 1
            result = entry.get("result", "")
            grounded = entry.get("grounded", 0)
            total_claims = entry.get("total", 0)
            lines.append(f"  + {label} ({result} — {grounded}/{total_claims} grounded)")
        elif status == "skipped":
            reason = entry.get("reason", "")
            lines.append(f"  - {label} ({reason})")
        elif status == "failed":
            lines.append(f"  ! {label} (failed)")
        elif status == "error":
            reason = entry.get("reason", "")
            lines.append(f"  ! {label} (error: {reason})")

    lines.append(f"\nDATA QUALITY: {active}/{total} modules active")
    print("\n".join(lines))


def _format_manifest_detail(key: str, entry: dict) -> str:
    """Format the parenthetical detail for an active manifest step."""
    if key == "scraper":
        return f" ({entry.get('method', 'requests')}, {entry.get('pages', 0)} pages)"
    if key == "stealth_retry":
        attempted = entry.get("attempted", 0)
        if attempted == 0:
            return " (no blocked pages)"
        return f" ({entry.get('resolved', 0)}/{attempted} resolved)"
    if key == "csr_rendering":
        if not entry.get("trap_detected"):
            return " (no CSR trap)"
        recovered = entry.get("recovered", 0)
        attempted = entry.get("attempted", 0)
        return f" ({recovered}/{attempted} pages recovered)"
    if key == "llm_audit":
        return f" ({entry.get('model', '?')} via {entry.get('provider', '?')})"
    if key == "framework_guidance":
        fw = entry.get("framework", "unknown")
        notes = entry.get("notes", 0)
        return f" ({fw}, {notes} notes)"
    if key == "health_scoring":
        return f" ({entry.get('score', '?')}/100)"
    if key == "serp_enrichment":
        return f" ({entry.get('competitors_found', 0)} competitors)"
    if key == "perplexity_enrichment":
        return f" ({entry.get('competitors', 0)} competitor(s), {entry.get('model', '?')})"
    if key == "dataforseo_enrichment":
        return f" (authority: {entry.get('authority_score', 'N/A')})"
    if key == "semrush_enrichment":
        return f" (authority: {entry.get('authority_score', 'N/A')})"
    if key == "pagespeed_enrichment":
        return f" (avg {entry.get('avg_performance', '?')}/100)"
    if key == "competitor_pagespeed":
        return f" ({entry.get('competitors_measured', 0)} competitor(s))"
    if key == "visibility_signals":
        return f" ({entry.get('active', 0)}/5 active)"
    if key == "screenshots":
        return ""
    if key == "docx_export":
        return ""
    return ""


def _save_manifest(manifest: dict, data_path: str, audit_id: str) -> str:
    """Save the pipeline manifest as a JSON file alongside audit data."""
    manifest_dir = os.path.join(data_path, "pipeline_manifests")
    os.makedirs(manifest_dir, exist_ok=True)
    path = os.path.join(manifest_dir, f"{audit_id}_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[scrape-audit] Manifest saved: {path}")
    return path


def clean_domain_audits(data_path: str, domain: str, mode: str = "soft") -> int:
    """Delete stale audits for a domain before running a new audit.

    Args:
        data_path: Root data directory (contains seo_audits/).
        domain: Domain to filter audits by.
        mode: "soft" deletes only incomplete audits (missing C2 or C3).
              "hard" deletes ALL audits for the domain.

    Returns:
        Number of audits deleted.
    """
    import glob as _glob

    audit_dir = os.path.join(data_path, "seo_audits")
    if not os.path.isdir(audit_dir):
        return 0

    removed = 0
    for fpath in _glob.glob(os.path.join(audit_dir, "*.json")):
        try:
            with open(fpath, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, IOError):
            continue

        if data.get("domain") != domain:
            continue

        if mode == "hard":
            os.remove(fpath)
            removed += 1
            print(f"  [clean-hard] Removed {os.path.basename(fpath)}")
        elif mode == "soft":
            has_c2 = bool(data.get("executive_diagnosis"))
            has_c3 = bool(data.get("decision_layer"))
            if not has_c2 or not has_c3:
                os.remove(fpath)
                removed += 1
                missing = []
                if not has_c2:
                    missing.append("C2")
                if not has_c3:
                    missing.append("C3")
                print(f"  [clean-soft] Removed {os.path.basename(fpath)} (missing {', '.join(missing)})")

    return removed


def run_full_pipeline(config: dict, args, manifest: dict | None = None,
                      fresh_competitors: bool = False) -> None:
    """Run the full audit pipeline on a scrape result.

    Reuses run_audit_from_crawl logic: validate, generate base audit,
    run C1/C2/C3 workers, render markdown report.

    Args:
        manifest: Optional dict populated with step outcomes. Mutated in place.
    """
    from engine.llm.model_policy import get_audit_model, get_model_info
    from engine.store.json_store import JsonStore
    from engine.crawl_evidence import calculate_health_score
    from engine.workers.audit_worker import (
        _validate_intake,
        _generate_seo_audit,
        IntakeValidationError,
    )

    domain = config.get("domain", "unknown")

    # Use audit-grade model policy
    llm = get_audit_model(
        provider_override=args.provider,
        model_override=getattr(args, "model", None),
    )
    info = get_model_info(llm)
    print(f"[scrape-audit] model={info['model_used']} provider={info['provider_used']}")
    if manifest is not None:
        manifest["llm_audit"] = {
            "status": "ok",
            "model": info["model_used"],
            "provider": info["provider_used"],
        }

    # Validate intake
    try:
        confidence_notes = _validate_intake(config)
        if confidence_notes:
            print("[scrape-audit] Confidence notes:")
            for note in confidence_notes:
                print(f"  - {note}")
    except IntakeValidationError as e:
        print(f"[scrape-audit] Validation failed: {e}")
        sys.exit(1)

    # Clean existing audits if --clean
    store = JsonStore(args.data_path)
    if args.clean:
        n = clean_domain_audits(args.data_path, domain, mode=args.clean)
        print(f"[scrape-audit] Cleaned {n} stale audit(s) for {domain}")

    # Generate base audit
    print(f"[scrape-audit] Generating audit for: {domain}")
    print("[scrape-audit] This may take 30-60 seconds (multiple LLM calls)...")

    # Use SEMrush enrichment from scrape phase if available, otherwise fetch
    semrush_bundle = config.get("semrush_enrichment")
    if not semrush_bundle:
        try:
            from engine.workers.semrush_ingestion_worker import fetch_enrichment
            semrush_bundle = fetch_enrichment(domain)
            if semrush_bundle:
                print(f"[scrape-audit] SEMrush enrichment loaded for {domain}")
        except ImportError:
            pass

    audit = _generate_seo_audit(config, llm, confidence_notes, semrush_bundle=semrush_bundle)

    # Detect framework and attach guidance (deterministic, no LLM)
    from engine.workers.framework_guidance import build_framework_guidance
    audit["framework_guidance"] = build_framework_guidance(audit)
    fw = audit["framework_guidance"]["framework"]
    note_count = len(audit["framework_guidance"]["notes"])
    print(f"[scrape-audit] Framework detected: {fw} ({note_count} implementation notes)")
    if manifest is not None:
        manifest["framework_guidance"] = {
            "status": "ok",
            "framework": fw,
            "notes": note_count,
        }

    # Attach health score components
    page_samples = config.get("observed_inputs", {}).get("page_samples", [])
    observed = config.get("observed_inputs", {})
    health = calculate_health_score(page_samples, observed)
    audit.setdefault("analysis", {})["health_score_components"] = health.get(
        "health_score_components", []
    )
    if manifest is not None:
        manifest["health_scoring"] = {
            "status": "ok",
            "score": audit["analysis"]["overall_health_score"],
        }

    print(f"[scrape-audit] Audit generated: {audit['id']}")
    print(f"[scrape-audit] Health score: {audit['analysis']['overall_health_score']}/100")
    print(f"[scrape-audit] Issues: {len(audit['issues'])}")
    print(f"[scrape-audit] Opportunities: {len(audit['opportunities'])}")

    # Evidence verification: check LLM claims against crawl data
    verification = verify_audit_claims(audit, page_samples)
    audit = verification["corrected_audit"]
    audit["evidence_verification"] = {
        "total_claims": verification["total_claims"],
        "verified": verification["verified"],
        "unverified": verification["unverified"],
        "corrections": verification["corrections"],
    }
    if verification["total_claims"] > 0:
        print(f"[scrape-audit] Evidence verification: {verification['verified']}/{verification['total_claims']} claims verified")
        if verification["unverified"] > 0:
            print(f"[scrape-audit]   {verification['unverified']} claim(s) auto-corrected from crawl data")
    if manifest is not None:
        manifest["evidence_verification"] = {
            "status": "ok",
            "total_claims": verification["total_claims"],
            "verified": verification["verified"],
            "unverified": verification["unverified"],
        }

    # Attach crawl completeness to audit for renderer access
    if config.get("crawl_completeness"):
        audit["crawl_completeness"] = config["crawl_completeness"]

    # Capture known domains BEFORE run_c1_c2_c3 saves the current audit.
    # This ensures the new_domain trigger fires correctly for first-time domains.
    known_domains = {a.get("domain") for a in store.list_all("seo_audits") if a.get("domain")}

    # Run C1/C2/C3 unless skipped
    if not args.skip_workers:
        from run_audit_from_crawl import run_c1_c2_c3
        audit = run_c1_c2_c3(audit, store, fresh_competitors=fresh_competitors)
        if manifest is not None:
            manifest["c1_worker"] = {"status": "ok" if audit.get("primary_constraint") else "failed"}
            manifest["c2_worker"] = {"status": "ok" if audit.get("executive_diagnosis") else "failed"}
            # Perplexity enrichment manifest
            comp_ctx = audit.get("competitive_context")
            if comp_ctx and isinstance(comp_ctx, dict) and comp_ctx.get("source") == "perplexity":
                manifest["perplexity_enrichment"] = {
                    "status": "ok",
                    "competitors": len(comp_ctx.get("competitors", [])),
                    "model": comp_ctx.get("model", "unknown"),
                }
            else:
                manifest["perplexity_enrichment"] = {
                    "status": "skipped",
                    "reason": "no Perplexity API key or competitive context unavailable",
                }
            if audit.get("decision_layer"):
                manifest["c3_worker"] = {"status": "ok"}
            else:
                c3_err = audit.get("c3_error", {})
                manifest["c3_worker"] = {
                    "status": "failed",
                    "error": c3_err.get("error_message", "unknown"),
                }
            # Competitor PageSpeed manifest
            comp_psi = audit.get("competitor_pagespeed")
            if comp_psi and isinstance(comp_psi, dict):
                manifest["competitor_pagespeed"] = {
                    "status": "ok",
                    "competitors_measured": len(comp_psi),
                }
            else:
                manifest["competitor_pagespeed"] = {
                    "status": "skipped",
                    "reason": "no competitor domains or PSI unavailable",
                }
    else:
        store.save("seo_audits", audit)
        print("[scrape-audit] Skipped C1/C2/C3 workers (--skip-workers)")
        if manifest is not None:
            manifest["c1_worker"] = {"status": "skipped"}
            manifest["c2_worker"] = {"status": "skipped"}
            manifest["c3_worker"] = {"status": "skipped"}

    # Render report
    if args.output:
        output_path = args.output
    else:
        os.makedirs("./exports/seo_audits", exist_ok=True)
        output_path = f"./exports/seo_audits/{domain.replace('.', '-')}.md"

    paid_audit = getattr(args, "paid", False)
    from run_audit_from_crawl import render_report
    render_report(audit, output_path, known_domains=known_domains,
                  paid_audit=paid_audit, manifest=manifest)

    return audit


def main():
    parser = argparse.ArgumentParser(
        description="Scrape a site and run the SEO audit pipeline",
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Homepage URL to scrape (e.g. https://example.com)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=20,
        help="Maximum pages to crawl (default: 20)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum BFS crawl depth from homepage (default: 3)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between requests in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only scrape and save config, don't run audit pipeline",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="LLM provider to use (openai, anthropic, etc.)",
    )
    parser.add_argument(
        "--data-path",
        default="./data",
        help="Path to data directory (default: ./data)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for rendered report",
    )
    parser.add_argument(
        "--config-dir",
        default="./data/crawl_configs",
        help="Directory to save crawl config (default: ./data/crawl_configs)",
    )
    parser.add_argument(
        "--skip-workers",
        action="store_true",
        help="Skip C1/C2/C3 workers (base audit only)",
    )
    parser.add_argument(
        "--clean",
        choices=["soft", "hard"],
        default=None,
        help="Clean stale audits before running: soft=incomplete only, hard=all",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model (e.g. gpt-4o, gpt-5.2)",
    )
    parser.add_argument(
        "--render-js",
        action="store_true",
        help="Use Playwright for JS-rendered link extraction (for SPAs like Next.js)",
    )
    parser.add_argument(
        "--skip-serp",
        action="store_true",
        help="Skip SearXNG SERP enrichment before audit",
    )
    parser.add_argument(
        "--skip-semrush",
        action="store_true",
        help="Skip SEMrush API enrichment",
    )
    parser.add_argument(
        "--skip-pagespeed",
        action="store_true",
        help="Skip Google PageSpeed Insights enrichment",
    )
    parser.add_argument(
        "--max-pagespeed-pages",
        type=int,
        default=3,
        help="Maximum pages to fetch PageSpeed data for (default: 3)",
    )
    parser.add_argument(
        "--skip-screenshots",
        action="store_true",
        help="Skip homepage screenshot capture",
    )
    parser.add_argument(
        "--paid",
        action="store_true",
        help="Paid audit — always run adversarial gatekeeper review",
    )
    parser.add_argument(
        "--fresh-competitors",
        action="store_true",
        help="Bypass competitor cache and re-query Perplexity + PageSpeed fresh",
    )

    args = parser.parse_args()

    if args.render_js:
        print("[scrape-audit] --render-js enabled: Playwright JS rendering "
              "for link extraction (SPA support)")

    t0 = time.time()
    manifest = {}

    # Step 1: Scrape
    print(f"[scrape-audit] Scraping: {args.url}")
    print(f"[scrape-audit] Max pages: {args.max_pages}, max depth: {args.max_depth}, delay: {args.delay}s")

    config = scrape_site(
        start_url=args.url,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        delay=args.delay,
        stealth_retry=args.render_js,
        render_js=args.render_js,
    )

    domain = config.get("domain", "unknown")
    pages_scraped = len(config.get("observed_inputs", {}).get("page_samples", []))
    inaccessible = len(config.get("observed_inputs", {}).get("inaccessible_pages", []))
    print(f"[scrape-audit] Scraped {pages_scraped} pages from {domain}")
    if inaccessible:
        print(f"[scrape-audit] Inaccessible pages: {inaccessible}")

    # Report scraper limitations
    metadata = config.get("scrape_metadata", {})
    if metadata.get("possible_bot_blocking"):
        print("[scrape-audit] WARNING: Possible bot-blocking detected")
    if metadata.get("possible_js_rendering"):
        print("[scrape-audit] WARNING: JS framework markers detected")
    for limitation in metadata.get("scraper_limitations", []):
        print(f"[scrape-audit]   {limitation}")

    # Manifest: scraper
    manifest["scraper"] = {
        "status": "ok",
        "method": "requests",
        "pages": pages_scraped,
        "inaccessible": inaccessible,
    }

    # Crawl completeness score
    crawl_completeness = calculate_crawl_completeness(config)
    config["crawl_completeness"] = crawl_completeness
    pct = crawl_completeness["completeness_pct"]
    disc = crawl_completeness["discovered"]
    print(f"[scrape-audit] Crawl coverage: {pages_scraped}/{disc} pages ({pct}%)")
    if pct < 60:
        print("[scrape-audit] WARNING: Low crawl coverage — audit based on partial data")
    manifest["crawl_completeness"] = {
        "status": "ok",
        "discovered": disc,
        "crawled": crawl_completeness["crawled"],
        "blocked": crawl_completeness["blocked"],
        "completeness_pct": pct,
    }

    # Report stealth retry results
    stealth_stats = metadata.get("stealth_retry_stats", {})
    if stealth_stats:
        print("[scrape-audit] Stealth retry results:")
        total_attempted = 0
        total_resolved = 0
        for reason, counts in sorted(stealth_stats.items()):
            attempted = counts.get("attempted", 0)
            resolved = counts.get("resolved", 0)
            skipped = counts.get("skipped", 0)
            total_attempted += attempted
            total_resolved += resolved
            if skipped:
                print(f"[scrape-audit]   {reason}: skipped ({skipped})")
            elif attempted:
                print(f"[scrape-audit]   {reason}: {resolved}/{attempted} resolved")
        manifest["stealth_retry"] = {
            "status": "ok",
            "attempted": total_attempted,
            "resolved": total_resolved,
        }
    elif args.render_js:
        # --render-js was on but no blocked pages to retry
        manifest["stealth_retry"] = {"status": "ok", "attempted": 0, "resolved": 0}
    else:
        manifest["stealth_retry"] = {"status": "skipped", "reason": "--render-js not set"}

    # Report CSR rendering results
    csr_trap = metadata.get("csr_trap_detected", False)
    csr_enabled = metadata.get("csr_pass_enabled", False)
    csr_attempted = metadata.get("csr_pages_attempted", 0)
    csr_resolved = metadata.get("csr_pages_resolved", 0)
    if csr_enabled:
        print(f"[scrape-audit] CSR rendering: {csr_resolved} page(s) recovered via Playwright")
        manifest["csr_rendering"] = {
            "status": "ok",
            "trap_detected": csr_trap,
            "attempted": csr_attempted,
            "recovered": csr_resolved,
        }
    elif csr_trap:
        manifest["csr_rendering"] = {
            "status": "skipped",
            "reason": "CSR trap detected but Playwright not available",
        }
    elif args.render_js:
        manifest["csr_rendering"] = {
            "status": "ok",
            "trap_detected": False,
            "attempted": 0,
            "recovered": 0,
        }
    else:
        manifest["csr_rendering"] = {"status": "skipped", "reason": "--render-js not set"}

    # Step 1.25: Schema validation summary (computed during scrape)
    page_samples_list = config.get("observed_inputs", {}).get("page_samples", [])
    schema_issues_total = 0
    schema_pages_with_data = 0
    for page in page_samples_list:
        sv = page.get("schema_validation", {})
        if sv.get("entities_found", 0) > 0:
            schema_pages_with_data += 1
        schema_issues_total += len(sv.get("issues", []))

    print(f"[scrape-audit] Schema validation: {schema_pages_with_data}/{len(page_samples_list)} pages have structured data")
    if schema_issues_total:
        print(f"[scrape-audit] Schema validation: {schema_issues_total} issue(s) found")
    missing_types = set()
    for page in page_samples_list:
        sv = page.get("schema_validation", {})
        missing_types.update(sv.get("missing_for_page_type", []))
    if missing_types:
        print(f"[scrape-audit] Schema validation: missing types for page context: {', '.join(sorted(missing_types))}")

    # Step 1.5: Homepage screenshot (unless --skip-screenshots)
    if not args.skip_screenshots and not args.scrape_only:
        try:
            from engine.intake.page_screenshot import (
                capture_screenshots,
                is_playwright_available,
            )
            if is_playwright_available():
                print("[scrape-audit] Capturing homepage screenshot (desktop)...")
                shot_result = capture_screenshots(
                    args.url,
                    os.path.join("exports", "screenshots"),
                    viewport="desktop",
                    full_page=False,
                )
                # Find the above-fold desktop screenshot path
                screenshot_ok = False
                for shot in shot_result.get("screenshots", []):
                    if shot.get("viewport") == "desktop" and "error" not in shot:
                        config["screenshot_path"] = shot["path"]
                        print(f"[scrape-audit] Screenshot saved: {shot['path']}")
                        screenshot_ok = True
                        break
                if screenshot_ok:
                    manifest["screenshots"] = {"status": "ok", "path": config["screenshot_path"]}
                else:
                    print("[scrape-audit] WARNING: Screenshot capture produced no usable image")
                    manifest["screenshots"] = {"status": "skipped", "reason": "no usable image"}
            else:
                print("[scrape-audit] Skipping screenshots (Playwright not installed)")
                manifest["screenshots"] = {"status": "skipped", "reason": "Playwright not installed"}
        except Exception as e:
            print(f"[scrape-audit] WARNING: Screenshot capture failed ({type(e).__name__}: {e}), continuing without")
            manifest["screenshots"] = {"status": "skipped", "reason": str(e)}
    else:
        manifest["screenshots"] = {"status": "skipped", "reason": "--skip-screenshots" if args.skip_screenshots else "scrape-only mode"}

    # Step 1.75: SERP enrichment (unless --skip-serp)
    if not args.skip_serp and not args.scrape_only:
        try:
            from engine.intake.serp_enricher import enrich_intake_with_serp
            print("[scrape-audit] Running SearXNG SERP enrichment...")
            config = enrich_intake_with_serp(config)

            serp = config.get("serp_evidence")
            if serp is not None:
                queries = serp.get("queries", {}) if isinstance(serp, dict) else {}
                site_idx = queries.get("site_index", {})
                branded = queries.get("branded", {})
                competitive = queries.get("competitive", {})

                idx_count = site_idx.get("result_count", 0)
                brand_present = branded.get("target_present", False)
                comp_count = competitive.get("competitors_found", 0)

                print(f"[scrape-audit] SERP: ~{idx_count} indexed pages")
                print(f"[scrape-audit] SERP: branded presence = {brand_present}")
                print(f"[scrape-audit] SERP: {comp_count} competitor(s) found")
                manifest["serp_enrichment"] = {
                    "status": "ok",
                    "indexed_pages": idx_count,
                    "competitors_found": comp_count,
                }
            else:
                print("[scrape-audit] SERP: no enrichment data returned")
                manifest["serp_enrichment"] = {"status": "skipped", "reason": "no data returned"}
        except Exception as e:
            print(f"[scrape-audit] WARNING: SERP enrichment failed ({type(e).__name__}: {e}), continuing without")
            if config.get("serp_evidence"):
                manifest["serp_enrichment"] = {"status": "ok"}
            else:
                manifest["serp_enrichment"] = {"status": "skipped", "reason": str(e)}
    else:
        manifest["serp_enrichment"] = {"status": "skipped", "reason": "--skip-serp" if args.skip_serp else "scrape-only mode"}

    # Step 1.5b: Visibility signals manifest (from scraper + SERP — already computed)
    # GUARDRAIL: visibility signals inform diagnosis, never generate execution scope
    _build_visibility_signals_manifest(config, manifest)

    # Step 1.6: External SEO enrichment — DataForSEO (primary) → SEMrush (fallback)
    if not args.skip_semrush and not args.scrape_only:
        enrichment_done = False

        # --- Try DataForSEO first ---
        try:
            from engine.intake.dataforseo_fetcher import (
                enrich_with_dataforseo,
                _get_credentials,
            )
            if _get_credentials():
                print("[scrape-audit] Running DataForSEO enrichment...")
                config = enrich_with_dataforseo(config)
                enrichment = config.get("semrush_enrichment")
                if enrichment and enrichment.get("source") == "dataforseo":
                    enrichment_done = True
                    authority = enrichment.get("authority_score")
                    kw_count = len(enrichment.get("keywords") or [])
                    ref_domains = enrichment.get("referring_domains")
                    backlinks_total = enrichment.get("backlinks_total")
                    print(f"[scrape-audit] DataForSEO: authority score = {authority or 'N/A'}")
                    print(f"[scrape-audit] DataForSEO: {kw_count} keyword(s) ranked")
                    print(f"[scrape-audit] DataForSEO: {ref_domains or 'N/A'} referring domains")
                    dfs_status = "partial" if authority is None and backlinks_total is None else "ok"
                    manifest["dataforseo_enrichment"] = {
                        "status": dfs_status,
                        "authority_score": authority,
                        "keywords": kw_count,
                    }
                else:
                    print("[scrape-audit] DataForSEO: no data returned")
                    manifest["dataforseo_enrichment"] = {
                        "status": "skipped",
                        "reason": "no data returned",
                    }
            else:
                manifest["dataforseo_enrichment"] = {
                    "status": "skipped",
                    "reason": "no credentials",
                }
        except Exception as e:
            print(f"[scrape-audit] WARNING: DataForSEO enrichment failed ({type(e).__name__}: {e}), trying SEMrush")
            manifest["dataforseo_enrichment"] = {"status": "skipped", "reason": str(e)}

        # --- Fall back to SEMrush if DataForSEO produced nothing ---
        if not enrichment_done:
            try:
                from engine.intake.semrush_fetcher import enrich_with_semrush
                print("[scrape-audit] Running SEMrush enrichment...")
                config = enrich_with_semrush(config)

                semrush = config.get("semrush_enrichment")
                if semrush:
                    overview = semrush.get("overview") or {}
                    keywords = semrush.get("keywords") or []
                    backlinks = semrush.get("backlinks") or {}
                    gap = semrush.get("keyword_gap") or []

                    authority = overview.get("authority_score")
                    ref_domains = backlinks.get("referring_domains")
                    print(f"[scrape-audit] SEMrush: authority score = {authority or 'N/A'}")
                    print(f"[scrape-audit] SEMrush: {len(keywords)} keyword(s) ranked")
                    print(f"[scrape-audit] SEMrush: {len(gap)} keyword gap opportunit(ies)")
                    print(f"[scrape-audit] SEMrush: {ref_domains or 'N/A'} referring domains")
                    semrush_status = "partial" if authority is None and ref_domains is None else "ok"
                    manifest["semrush_enrichment"] = {
                        "status": semrush_status,
                        "authority_score": authority,
                        "keywords": len(keywords),
                    }
                else:
                    print("[scrape-audit] SEMrush: no data returned (API key may be missing)")
                    manifest["semrush_enrichment"] = {
                        "status": "skipped",
                        "reason": "no data (API key missing?)",
                    }
            except Exception as e:
                print(f"[scrape-audit] WARNING: SEMrush enrichment failed ({type(e).__name__}: {e}), continuing without")
                manifest["semrush_enrichment"] = {"status": "skipped", "reason": str(e)}
        else:
            manifest["semrush_enrichment"] = {
                "status": "skipped",
                "reason": "DataForSEO used as primary",
            }
    else:
        reason = "--skip-semrush" if args.skip_semrush else "scrape-only mode"
        manifest["dataforseo_enrichment"] = {"status": "skipped", "reason": reason}
        manifest["semrush_enrichment"] = {"status": "skipped", "reason": reason}

    # Step 1.75: PageSpeed Insights enrichment (unless --skip-pagespeed)
    if not args.skip_pagespeed:
        try:
            from engine.intake.pagespeed_fetcher import enrich_with_pagespeed
            api_key = os.environ.get("PAGESPEED_API_KEY")
            max_psi = args.max_pagespeed_pages
            print(f"[scrape-audit] Running PageSpeed Insights ({max_psi} page(s), mobile)...")
            config = enrich_with_pagespeed(
                config,
                max_pages=max_psi,
                api_key=api_key,
            )

            summary = config.get("scrape_metadata", {}).get("pagespeed_summary", {})
            if summary and summary.get("pages_measured", 0) > 0:
                avg_perf = summary.get("avg_performance_score", "N/A")
                measured = summary.get("pages_measured", 0)
                rating = summary.get("overall_rating", "unknown")
                print(f"[scrape-audit] PageSpeed: {measured} page(s) measured")
                print(f"[scrape-audit] PageSpeed: avg performance = {avg_perf}/100 ({rating})")
                if summary.get("worst_lcp"):
                    wl = summary["worst_lcp"]
                    print(f"[scrape-audit] PageSpeed: worst LCP = {wl['lcp_ms']}ms ({wl['url']})")
                manifest["pagespeed_enrichment"] = {
                    "status": "ok",
                    "pages_measured": measured,
                    "avg_performance": avg_perf,
                }
            else:
                print("[scrape-audit] PageSpeed: no data returned")
                manifest["pagespeed_enrichment"] = {"status": "skipped", "reason": "no data returned"}
        except Exception as e:
            print(f"[scrape-audit] WARNING: PageSpeed enrichment failed ({type(e).__name__}: {e}), continuing without")
            manifest["pagespeed_enrichment"] = {"status": "skipped", "reason": str(e)}
    else:
        manifest["pagespeed_enrichment"] = {"status": "skipped", "reason": "--skip-pagespeed"}

    # Step 1.8: Business profile generation (LLM-based semantic understanding)
    if not args.scrape_only:
        try:
            from engine.workers.business_profile_generator import generate_business_profile
            from engine.llm.model_policy import get_audit_model as _get_bpg_model

            bp_page_samples = config.get("observed_inputs", {}).get("page_samples", [])
            print(f"[scrape-audit] Generating business profile for {domain}...")
            bp_llm = _get_bpg_model(
                provider_override=args.provider,
                model_override=getattr(args, "model", None),
            )
            business_profile = generate_business_profile(
                bp_page_samples, domain, llm=bp_llm,
            )
            if business_profile:
                config["business_profile"] = business_profile
                print(f"[scrape-audit] Business profile: {business_profile.get('business_type', '?')}")
                manifest["business_profile"] = {"status": "ok"}
            else:
                print("[scrape-audit] Business profile: generation returned no result")
                manifest["business_profile"] = {"status": "skipped", "reason": "no result"}
        except Exception as e:
            print(f"[scrape-audit] WARNING: Business profile failed ({type(e).__name__}: {e}), continuing without")
            manifest["business_profile"] = {"status": "skipped", "reason": str(e)}

    # Save crawl config
    config_path = save_crawl_config(config, args.config_dir)
    print(f"[scrape-audit] Crawl config saved: {config_path}")

    if args.scrape_only:
        elapsed = time.time() - t0
        print(f"\n[scrape-audit] === SCRAPE COMPLETE ({elapsed:.1f}s) ===")
        print(f"  Domain:  {domain}")
        print(f"  Pages:   {pages_scraped}")
        print(f"  Config:  {config_path}")
        return

    # Step 2: Run audit pipeline
    fresh_competitors = getattr(args, "fresh_competitors", False)
    audit = run_full_pipeline(config, args, manifest=manifest,
                              fresh_competitors=fresh_competitors)

    elapsed = time.time() - t0

    # Build and print manifest
    manifest["domain"] = domain
    manifest["audit_id"] = audit["id"]
    manifest["elapsed_seconds"] = round(elapsed, 1)
    manifest["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    _print_manifest(manifest, domain)
    _save_manifest(manifest, args.data_path, audit["id"])

    print(f"\n[scrape-audit] === PIPELINE COMPLETE ({elapsed:.1f}s) ===")
    print(f"  Domain:     {domain}")
    print(f"  Audit ID:   {audit['id']}")
    print(f"  Pages:      {pages_scraped}")
    print(f"  Config:     {config_path}")


if __name__ == "__main__":
    main()
