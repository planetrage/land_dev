"""
seo_category_scorer.py

Deterministic radar sub-scorer for Technical, Authority, Content, and
Conversion dimensions.  Every point deduction traces to a specific crawl
data point.  Zero LLM involvement.

Scoring rules (v2.0):
    TECHNICAL  — start 100, deductions for 404s, missing schema, PSI, LCP,
                 blocked pages, SSL, mobile.
    AUTHORITY  — start 50 (no data) or 100 (data exists), deductions for low
                 referring domains, low authority score, no branded SERP.
    CONTENT    — start 100, deductions for thin pages, missing H1, missing
                 meta description, low avg word count.
    CONVERSION — start 100, deductions for non-working contact page, no forms
                 (live pages only), no phone, no booking, compound zero-path.

    OVERALL = Technical 30% + Content 30% + Authority 20% + Conversion 20%

    All scores floor at 0.
"""

from datetime import datetime, timezone

from engine.store.json_store import JsonStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_get(obj: dict, *keys, default=None):
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _clamp(value: float, low: float = 0, high: float = 100) -> int:
    return int(max(low, min(high, round(value))))


# ---------------------------------------------------------------------------
# TECHNICAL (start at 100)
# ---------------------------------------------------------------------------

def score_technical(audit: dict) -> dict:
    """Score Technical dimension from crawl data.

    Deductions:
        Per 404 page:            -8 pts  (cap -80)
        Per page missing schema: -1 pt   (cap -15)
        PSI avg < 50:            -15 pts
        PSI avg 50-70:           -10 pts
        PSI avg 70-90:           -5 pts
        LCP worst > 10s:         -10 pts
        LCP worst > 5s:          -5 pts
        Per blocked page:        -5 pts  (cap -15)
        SSL missing:             -10 pts
        Mobile-unfriendly:       -10 pts
    """
    score = 100
    breakdown = {}

    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    inaccessible = _safe_get(audit, "inputs", "inaccessible_pages") or []
    site_signals = _safe_get(audit, "inputs", "site_signals") or {}

    # --- 404 pages ---
    pages_404 = [p for p in inaccessible
                 if isinstance(p, dict) and p.get("response_code") == 404]
    count_404 = len(pages_404)
    if count_404 > 0:
        penalty = min(count_404 * 8, 80)
        score -= penalty
        breakdown["404_pages"] = {
            "count": count_404,
            "penalty": -penalty,
            "detail": f"{count_404} page(s) returning 404, -8 each (cap -80)",
        }

    # --- Missing schema (structured data) ---
    pages_missing_schema = [p for p in page_samples
                            if isinstance(p, dict) and not p.get("has_schema")]
    count_no_schema = len(pages_missing_schema)
    if count_no_schema > 0:
        penalty = min(count_no_schema * 1, 15)
        score -= penalty
        breakdown["missing_schema"] = {
            "count": count_no_schema,
            "penalty": -penalty,
            "detail": f"{count_no_schema} page(s) missing structured data, -1 each (cap -15)",
        }

    # --- PSI average ---
    enrichment = _safe_get(audit, "enrichment_summary") or {}
    pagespeed = enrichment.get("pagespeed") or {}
    psi_avg = pagespeed.get("avg_performance_score")
    # Also check core_web_vitals on page_samples
    if psi_avg is None:
        psi_scores = []
        for p in page_samples:
            if isinstance(p, dict):
                rc = p.get("response_code") or p.get("status_code")
                if rc is not None and rc != 200:
                    continue
                cwv = p.get("core_web_vitals") or {}
                psd = cwv.get("performance_score_display")
                if isinstance(psd, (int, float)):
                    psi_scores.append(psd)
        if psi_scores:
            psi_avg = sum(psi_scores) / len(psi_scores)

    if psi_avg is not None and isinstance(psi_avg, (int, float)):
        if psi_avg < 50:
            score -= 15
            breakdown["psi_avg"] = {
                "value": round(psi_avg, 1),
                "penalty": -15,
                "detail": f"PSI average {psi_avg:.0f}/100 (< 50)",
            }
        elif psi_avg < 70:
            score -= 10
            breakdown["psi_avg"] = {
                "value": round(psi_avg, 1),
                "penalty": -10,
                "detail": f"PSI average {psi_avg:.0f}/100 (50-70)",
            }
        elif psi_avg < 90:
            score -= 5
            breakdown["psi_avg"] = {
                "value": round(psi_avg, 1),
                "penalty": -5,
                "detail": f"PSI average {psi_avg:.0f}/100 (70-90)",
            }

    # --- LCP worst ---
    worst_lcp_ms = pagespeed.get("worst_lcp_ms")
    if worst_lcp_ms is None:
        # Check core_web_vitals on page_samples (200-response pages only)
        lcp_values = []
        for p in page_samples:
            if isinstance(p, dict):
                rc = p.get("response_code") or p.get("status_code")
                if rc is not None and rc != 200:
                    continue
                cwv = p.get("core_web_vitals") or {}
                lcp = cwv.get("lcp_ms")
                if isinstance(lcp, (int, float)):
                    lcp_values.append(lcp)
        if lcp_values:
            worst_lcp_ms = max(lcp_values)

    if worst_lcp_ms is not None and isinstance(worst_lcp_ms, (int, float)):
        if worst_lcp_ms > 10000:
            score -= 10
            breakdown["lcp_worst"] = {
                "value_ms": worst_lcp_ms,
                "penalty": -10,
                "detail": f"Worst LCP {worst_lcp_ms}ms (> 10s)",
            }
        elif worst_lcp_ms > 5000:
            score -= 5
            breakdown["lcp_worst"] = {
                "value_ms": worst_lcp_ms,
                "penalty": -5,
                "detail": f"Worst LCP {worst_lcp_ms}ms (> 5s)",
            }

    # --- Blocked pages ---
    blocked = _safe_get(audit, "scrape_metadata", "blocked_pages") or []
    count_blocked = len(blocked)
    if count_blocked > 0:
        penalty = min(count_blocked * 5, 15)
        score -= penalty
        breakdown["blocked_pages"] = {
            "count": count_blocked,
            "penalty": -penalty,
            "detail": f"{count_blocked} blocked page(s), -5 each (cap -15)",
        }

    # --- SSL ---
    has_ssl = site_signals.get("has_ssl")
    if has_ssl is False:
        score -= 10
        breakdown["ssl_missing"] = {
            "penalty": -10,
            "detail": "No SSL certificate detected",
        }

    # --- Mobile ---
    mobile = site_signals.get("mobile_friendly")
    if mobile is False:
        score -= 10
        breakdown["mobile_unfriendly"] = {
            "penalty": -10,
            "detail": "Site not mobile-friendly",
        }

    score = _clamp(score)

    # Build basis list from breakdown for renderer compatibility
    basis = [v["detail"] + f": {v['penalty']} pts" if "penalty" in v and ": " not in v["detail"]
             else v["detail"]
             for v in breakdown.values()]

    return {
        "score": score,
        "basis": basis,
        "score_breakdown": breakdown,
    }


# ---------------------------------------------------------------------------
# AUTHORITY (start at 50 or 100)
# ---------------------------------------------------------------------------

def _has_backlink_data(audit: dict) -> bool:
    """Check whether any backlink/authority data exists in the audit."""
    enrichment = _safe_get(audit, "enrichment_summary") or {}
    authority = enrichment.get("authority") or {}
    backlinks = enrichment.get("backlinks") or {}

    # Also check legacy semrush_enrichment path
    semrush = _safe_get(audit, "semrush_enrichment") or {}
    semrush_bl = semrush.get("backlinks") or {}
    semrush_ov = semrush.get("overview") or {}

    has_rd = (
        authority.get("referring_domains") is not None
        or backlinks.get("referring_domains") is not None
        or semrush_bl.get("referring_domains") is not None
    )
    has_da = (
        authority.get("domain_authority") is not None
        or semrush_ov.get("authority_score") is not None
    )
    return has_rd or has_da


def _get_referring_domains(audit: dict):
    """Extract referring_domains from enrichment or semrush data."""
    enrichment = _safe_get(audit, "enrichment_summary") or {}
    authority = enrichment.get("authority") or {}
    backlinks = enrichment.get("backlinks") or {}
    semrush = _safe_get(audit, "semrush_enrichment") or {}
    semrush_bl = semrush.get("backlinks") or {}

    for source in [authority, backlinks, semrush_bl]:
        val = source.get("referring_domains")
        if val is not None and isinstance(val, (int, float)):
            return val
    return None


def _get_authority_score(audit: dict):
    """Extract domain authority / authority score."""
    enrichment = _safe_get(audit, "enrichment_summary") or {}
    authority = enrichment.get("authority") or {}
    semrush = _safe_get(audit, "semrush_enrichment") or {}
    semrush_ov = semrush.get("overview") or {}

    for source_key, field in [
        (authority, "domain_authority"),
        (semrush_ov, "authority_score"),
    ]:
        val = source_key.get(field)
        if val is not None and isinstance(val, (int, float)):
            return val
    return None


def _has_branded_serp(audit: dict) -> bool:
    """Check if branded SERP presence exists."""
    # Check brand_serp visibility signal
    brand_serp = audit.get("brand_serp") or {}
    if brand_serp.get("owns_position_1"):
        return True

    # Check serp_evidence branded query
    serp = audit.get("serp_evidence") or {}
    queries = serp.get("queries") or {}
    branded = queries.get("branded") or {}
    if branded.get("target_present"):
        return True

    return False


def score_authority(audit: dict) -> dict:
    """Score Authority dimension from backlink/SERP data.

    Start at 50 if no backlink data, 100 if data exists.

    Deductions (only if data exists):
        referring_domains < 10:       -30 pts
        referring_domains 10-50:      -15 pts
        authority_score < 20:         -25 pts
        authority_score 20-40:        -15 pts
        No branded SERP presence:     -10 pts
    """
    has_data = _has_backlink_data(audit)
    insufficient_data = not has_data
    score = 100 if has_data else 50
    breakdown = {}

    if insufficient_data:
        breakdown["no_data"] = {
            "penalty": 0,
            "detail": "No backlink data available — starting at 50 (unknown)",
        }

    if has_data:
        referring_domains = _get_referring_domains(audit)
        authority_val = _get_authority_score(audit)

        if referring_domains is not None:
            if referring_domains < 10:
                score -= 30
                breakdown["low_referring_domains"] = {
                    "value": referring_domains,
                    "penalty": -30,
                    "detail": f"Referring domains: {referring_domains} (< 10)",
                }
            elif referring_domains < 50:
                score -= 15
                breakdown["moderate_referring_domains"] = {
                    "value": referring_domains,
                    "penalty": -15,
                    "detail": f"Referring domains: {referring_domains} (10-50)",
                }

        if authority_val is not None:
            if authority_val < 20:
                score -= 25
                breakdown["low_authority"] = {
                    "value": authority_val,
                    "penalty": -25,
                    "detail": f"Authority score: {authority_val} (< 20)",
                }
            elif authority_val < 40:
                score -= 15
                breakdown["moderate_authority"] = {
                    "value": authority_val,
                    "penalty": -15,
                    "detail": f"Authority score: {authority_val} (20-40)",
                }

    # Branded SERP — applies whether or not backlink data exists
    if not _has_branded_serp(audit):
        score -= 10
        breakdown["no_branded_serp"] = {
            "penalty": -10,
            "detail": "No branded SERP presence detected",
        }

    score = _clamp(score)

    basis = [v["detail"] for v in breakdown.values()]

    return {
        "score": score,
        "basis": basis,
        "score_breakdown": breakdown,
        "insufficient_data": insufficient_data,
    }


# ---------------------------------------------------------------------------
# CONTENT (start at 100)
# ---------------------------------------------------------------------------

def score_content(audit: dict) -> dict:
    """Score Content dimension from crawl data.

    Deductions:
        Per thin page (<300 words): -4 pts  (cap -60)
        Per page missing H1:       -3 pts  (cap -15)
        Per page missing meta desc: -2 pts  (cap -20)
        Avg word count < 150:       -10 pts
        Avg word count 150-300:     -5 pts
    """
    score = 100
    breakdown = {}

    page_samples = _safe_get(audit, "inputs", "page_samples") or []

    word_counts = []
    thin_count = 0
    missing_h1 = 0
    missing_meta = 0

    for page in page_samples:
        if not isinstance(page, dict):
            continue
        wc = page.get("word_count")
        if isinstance(wc, (int, float)):
            word_counts.append(wc)
            if wc < 300:
                thin_count += 1

        if not page.get("has_h1"):
            missing_h1 += 1

        if not page.get("has_meta_description"):
            missing_meta += 1

    # --- Thin pages ---
    if thin_count > 0:
        penalty = min(thin_count * 4, 60)
        score -= penalty
        breakdown["thin_pages"] = {
            "count": thin_count,
            "penalty": -penalty,
            "detail": f"{thin_count} thin page(s) (< 300 words), -4 each (cap -60)",
        }

    # --- Missing H1 ---
    if missing_h1 > 0:
        penalty = min(missing_h1 * 3, 15)
        score -= penalty
        breakdown["missing_h1"] = {
            "count": missing_h1,
            "penalty": -penalty,
            "detail": f"{missing_h1} page(s) missing H1, -3 each (cap -15)",
        }

    # --- Missing meta description ---
    if missing_meta > 0:
        penalty = min(missing_meta * 2, 20)
        score -= penalty
        breakdown["missing_meta_description"] = {
            "count": missing_meta,
            "penalty": -penalty,
            "detail": f"{missing_meta} page(s) missing meta description, -2 each (cap -20)",
        }

    # --- Avg word count ---
    if word_counts:
        avg_wc = sum(word_counts) / len(word_counts)
        if avg_wc < 150:
            score -= 10
            breakdown["low_avg_word_count"] = {
                "value": round(avg_wc, 1),
                "penalty": -10,
                "detail": f"Average word count {avg_wc:.0f} (< 150)",
            }
        elif avg_wc < 300:
            score -= 5
            breakdown["moderate_avg_word_count"] = {
                "value": round(avg_wc, 1),
                "penalty": -5,
                "detail": f"Average word count {avg_wc:.0f} (< 300)",
            }

    score = _clamp(score)

    basis = [v["detail"] for v in breakdown.values()]

    return {
        "score": score,
        "basis": basis,
        "score_breakdown": breakdown,
    }


# ---------------------------------------------------------------------------
# CONVERSION (start at 100)
# ---------------------------------------------------------------------------

def score_conversion(audit: dict) -> dict:
    """Score Conversion dimension from crawl data.

    Deductions:
        No working contact page (or contact URL is non-200): -25 pts
        No forms on any 200-status page:                     -20 pts
        No clickable phone number (tel:):                    -15 pts
        No booking/scheduling links on 200-status pages:     -10 pts
        Compound — zero conversion path (all missing and no
            contact URL anywhere in crawl):                  -15 pts additional
                                                             (-85 total)
    """
    score = 100
    breakdown = {}

    conv = audit.get("conversion_readiness") or {}
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    inaccessible = _safe_get(audit, "inputs", "inaccessible_pages") or []

    # Live pages = 200-status or no status (assumed reachable)
    def _is_live(p: dict) -> bool:
        rc = p.get("response_code") or p.get("status_code")
        return rc is None or rc == 200

    live_pages = [p for p in page_samples if isinstance(p, dict) and _is_live(p)]

    # --- Contact page detection ---
    # A working contact = conv.contact_page is True OR a contact URL in page_samples with 200/no status
    # contact_is_broken = contact URL exists but returns non-200 (includes 404 in page_samples or inaccessible)
    # contact_url_exists_anywhere = any contact URL found in crawl (used for compound penalty)
    contact_kws = ("/contact", "/get-in-touch", "/reach-us")
    has_working_contact = bool(conv.get("contact_page", False))
    contact_is_broken = False
    contact_url_exists_anywhere = False

    for p in page_samples:
        if not isinstance(p, dict):
            continue
        url_lower = (p.get("url") or "").lower()
        if any(kw in url_lower for kw in contact_kws):
            contact_url_exists_anywhere = True
            rc = p.get("response_code") or p.get("status_code")
            if rc is None or rc == 200:
                has_working_contact = True
            else:
                contact_is_broken = True
            break

    if not contact_url_exists_anywhere:
        for p in inaccessible:
            if not isinstance(p, dict):
                continue
            url_lower = (p.get("url") or "").lower()
            if any(kw in url_lower for kw in contact_kws):
                contact_url_exists_anywhere = True
                contact_is_broken = True
                break

    if not has_working_contact or contact_is_broken:
        score -= 25
        reason = (
            "Contact page returns non-200 status (broken)"
            if contact_is_broken
            else "No contact page detected"
        )
        breakdown["no_contact_page"] = {
            "penalty": -25,
            "detail": reason,
        }

    # --- No forms (200-status pages only) ---
    forms_detected = int(conv.get("forms_detected") or 0)
    if forms_detected == 0:
        for p in live_pages:
            sigs = p.get("page_signals") or {}
            if sigs.get("has_form"):
                forms_detected += 1
    if forms_detected == 0:
        score -= 20
        breakdown["no_forms"] = {
            "penalty": -20,
            "detail": "No forms detected on any live page",
        }

    # --- No clickable phone (200-status pages only) ---
    phone_clickable = bool(conv.get("phone_clickable", False))
    if not phone_clickable:
        for p in live_pages:
            sigs = p.get("page_signals") or {}
            if sigs.get("has_tel_link"):
                phone_clickable = True
                break
    if not phone_clickable:
        score -= 15
        breakdown["no_phone"] = {
            "penalty": -15,
            "detail": "No clickable phone number (tel: link) detected",
        }

    # --- No booking/scheduling links (200-status pages only) ---
    booking_links = int(conv.get("booking_links") or 0)
    if booking_links == 0:
        for p in live_pages:
            sigs = p.get("page_signals") or {}
            if sigs.get("booking_urls"):
                booking_links += len(sigs["booking_urls"])
    if booking_links == 0:
        score -= 10
        breakdown["no_booking"] = {
            "penalty": -10,
            "detail": "No booking/scheduling links detected",
        }

    # --- Compound penalty: zero conversion path ---
    # Fires only when the site made NO conversion attempt at all:
    # no contact URL anywhere in the crawl (not even broken), no forms,
    # no phone, no booking.  A broken /contact (404) does NOT trigger this —
    # the site at least tried.
    if (
        not has_working_contact
        and not contact_url_exists_anywhere
        and forms_detected == 0
        and not phone_clickable
        and booking_links == 0
    ):
        score -= 15
        breakdown["zero_conversion_path"] = {
            "penalty": -15,
            "detail": "Site has no conversion path — no contact, forms, phone, or booking",
        }

    score = _clamp(score)

    basis = [v["detail"] for v in breakdown.values()]

    return {
        "score": score,
        "basis": basis,
        "score_breakdown": breakdown,
    }


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def build_category_scores(audit: dict) -> dict:
    """Build complete category radar scores.

    Overall = Technical 30% + Content 30% + Authority 20% + Conversion 20%.

    Labels:
        health_score < 40 → "Least affected dimension" instead of "Strongest"
        Authority with no data → "Unknown (insufficient data)"
    """
    technical = score_technical(audit)
    authority = score_authority(audit)
    content = score_content(audit)
    conversion = score_conversion(audit)

    scores = {
        "technical": technical,
        "authority": authority,
        "content": content,
        "conversion": conversion,
    }

    dims = {
        "technical": technical["score"],
        "authority": authority["score"],
        "content": content["score"],
        "conversion": conversion["score"],
    }

    # Overall weighted average
    overall = round(
        dims["technical"] * 0.30
        + dims["content"] * 0.30
        + dims["authority"] * 0.20
        + dims["conversion"] * 0.20,
    )

    # Authority with no data → display label override
    dim_labels = {}
    if authority.get("insufficient_data"):
        dim_labels["authority"] = "Unknown (insufficient data)"

    # Weakest / strongest
    weakest = min(dims.items(), key=lambda x: x[1])
    strongest = max(dims.items(), key=lambda x: x[1])

    # Label override for low health scores
    strongest_label_key = "strongest_dimension"
    if overall < 40:
        strongest_label_key = "least_affected_dimension"

    return {
        "version": "2.0",
        "dimensions": dims,
        "dimension_labels": dim_labels,
        "detail": scores,
        "overall": overall,
        "weakest_dimension": weakest[0],
        "strongest_dimension": strongest[0],
        "strongest_label_key": strongest_label_key,
        "generated_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def run_once(store: JsonStore, force: bool = False) -> dict:
    """Execute one pass of the SEO category scorer worker."""
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "errors": [],
    }

    all_audits = store.list_all("seo_audits")
    print(f"[seo_category_scorer] Found {len(all_audits)} audit(s) in seo_audits")
    if force:
        print("[seo_category_scorer] Force mode enabled - will regenerate all scores")

    for audit in all_audits:
        audit_id = audit.get("id", "unknown")
        domain = audit.get("domain", "unknown")

        existing = audit.get("category_scores")
        if existing and not force:
            print(f"[seo_category_scorer] Skipping already processed: {domain} ({audit_id})")
            continue

        result["processed"] += 1
        print(f"[seo_category_scorer] Processing: {domain} ({audit_id})")

        try:
            category_scores = build_category_scores(audit)

            dims = category_scores["dimensions"]
            labels = category_scores.get("dimension_labels", {})
            for dim_name in ["technical", "authority", "content", "conversion"]:
                label = labels.get(dim_name)
                if label:
                    print(f"[seo_category_scorer]   {dim_name.title()}: {label}")
                else:
                    print(f"[seo_category_scorer]   {dim_name.title()}: {dims[dim_name]}")
            print(f"[seo_category_scorer]   Overall: {category_scores['overall']}")
            print(f"[seo_category_scorer]   Weakest: {category_scores['weakest_dimension']}")

            updated_audit = dict(audit)
            updated_audit["category_scores"] = category_scores
            updated_audit["updated_at"] = _now_iso()

            store.save("seo_audits", updated_audit)
            print("[seo_category_scorer]   Saved category scores")

            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to process {audit_id}: {type(e).__name__}: {e}"
            print(f"[seo_category_scorer]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[seo_category_scorer] Complete: {result['succeeded']}/{result['processed']} succeeded")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Category Scorer - Produce radar sub-scores from audit data",
    )
    parser.add_argument("--data-path", type=str, default="./data")
    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()
    print(f"[seo_category_scorer] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store, force=args.force)

    if result["failed"] > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
