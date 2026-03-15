"""
seo_audit_validator.py

Worker that validates SEO Audit artifacts for renderability and sellability.

This worker:
1. Iterates all audits in the seo_audits collection
2. Runs deterministic validation checks against each audit
3. Generates a checklist and status for each audit
4. Saves updated audits back to JsonStore

Design principles:
    - Fully deterministic. No LLM calls.
    - Idempotent. Skips already-validated audits.
    - Explicit. Every check is visible and documented.
    - Professional. Ensures audits meet quality bar before selling.

This worker ensures SEO audits are renderable and sellable.
"""

from datetime import datetime, timezone

from engine.store.json_store import JsonStore

# -----------------------------------------------------------------------------
# Timestamp Helpers
# -----------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# -----------------------------------------------------------------------------
# Validation Helpers
# -----------------------------------------------------------------------------


def _safe_get(obj: dict, *keys, default=None):
    """
    Safely navigate nested dict keys.

    Args:
        obj: The dict to navigate.
        *keys: Keys to traverse.
        default: Default value if path doesn't exist.

    Returns:
        The value at the path, or default.
    """
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


def _is_list_with_min_length(value, min_length: int) -> bool:
    """
    Check if value is a list with at least min_length items.

    Args:
        value: The value to check.
        min_length: Minimum required length.

    Returns:
        True if value is a list with >= min_length items.
    """
    return isinstance(value, list) and len(value) >= min_length


# -----------------------------------------------------------------------------
# Validation Logic
# -----------------------------------------------------------------------------


def _validate_audit(audit: dict) -> dict:
    """
    Run all validation checks on an SEO audit.

    Args:
        audit: The SEO audit artifact to validate.

    Returns:
        Dict with checklist and status.
    """
    # Extract nested values safely
    health_score = _safe_get(audit, "analysis", "overall_health_score")
    summary = _safe_get(audit, "analysis", "summary", default="")
    primary_risks = _safe_get(audit, "analysis", "primary_risks", default=[])
    primary_strengths = _safe_get(audit, "analysis", "primary_strengths", default=[])
    issues = _safe_get(audit, "issues", default=[])
    opportunities = _safe_get(audit, "opportunities", default=[])
    quick_wins = _safe_get(audit, "prioritization", "quick_wins", default=[])
    day_30_plan = _safe_get(audit, "recommendations", "30_day_plan", default=[])
    day_90_plan = _safe_get(audit, "recommendations", "90_day_plan", default=[])
    kpis = _safe_get(audit, "recommendations", "kpis_to_track", default=[])
    total_tokens = _safe_get(audit, "generation", "total_tokens", default=0)

    # Run individual checks
    has_health_score = (
        health_score is not None
        and isinstance(health_score, (int, float))
        and 0 <= health_score <= 100
    )

    has_executive_summary = (
        isinstance(summary, str)
        and len(summary) >= 200
    )

    has_primary_risks = _is_list_with_min_length(primary_risks, 1)

    has_primary_strengths = _is_list_with_min_length(primary_strengths, 1)

    issues_count_ok = _is_list_with_min_length(issues, 5)

    opportunities_count_ok = _is_list_with_min_length(opportunities, 3)

    has_prioritization = _is_list_with_min_length(quick_wins, 3)

    has_30_day_plan = _is_list_with_min_length(day_30_plan, 4)

    has_90_day_plan = _is_list_with_min_length(day_90_plan, 4)

    has_kpis = _is_list_with_min_length(kpis, 4)

    generation_quality_ok = (
        total_tokens is not None
        and isinstance(total_tokens, (int, float))
        and total_tokens > 0
    )

    # Build checklist
    checklist = {
        "has_health_score": has_health_score,
        "has_executive_summary": has_executive_summary,
        "has_primary_risks": has_primary_risks,
        "has_primary_strengths": has_primary_strengths,
        "issues_count_ok": issues_count_ok,
        "opportunities_count_ok": opportunities_count_ok,
        "has_prioritization": has_prioritization,
        "has_30_day_plan": has_30_day_plan,
        "has_90_day_plan": has_90_day_plan,
        "has_kpis": has_kpis,
        "generation_quality_ok": generation_quality_ok,
    }

    # Determine if all checks pass
    all_checks_pass = all(checklist.values())

    # Build status
    status = {
        "validated": True,
        "renderable": all_checks_pass,
        "sellable": all_checks_pass,
    }

    return {
        "checklist": checklist,
        "status": status,
    }


def _get_failed_checks(checklist: dict) -> list:
    """
    Get list of failed check names.

    Args:
        checklist: The validation checklist.

    Returns:
        List of check names that failed.
    """
    return [check for check, passed in checklist.items() if not passed]


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


def run_once(store: JsonStore) -> dict:
    """
    Execute one pass of the SEO audit validator.

    Iterates all audits in seo_audits, validates each one,
    and saves the updated audits with checklist and status.

    Args:
        store: The JsonStore instance to use.

    Returns:
        Summary dict with counts:
        {
            "processed": int,  # Number of audits processed
            "succeeded": int,  # Number successfully validated
            "failed": int,     # Number that failed validation
            "errors": list,    # Error messages for failures
        }
    """
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "errors": [],
    }

    # Get all SEO audits
    all_audits = store.list_all("seo_audits")

    print(f"[seo_audit_validator] Found {len(all_audits)} audit(s) in seo_audits")

    for audit in all_audits:
        audit_id = audit.get("id", "unknown")
        domain = audit.get("domain", "unknown")

        # Skip already validated audits
        existing_status = _safe_get(audit, "status", default={})
        if existing_status.get("validated") is True:
            print(f"[seo_audit_validator] Skipping already validated: {domain} ({audit_id})")
            continue

        result["processed"] += 1
        print(f"[seo_audit_validator] Validating: {domain} ({audit_id})")

        try:
            # Run validation
            validation_result = _validate_audit(audit)
            checklist = validation_result["checklist"]
            status = validation_result["status"]

            # Log results
            failed_checks = _get_failed_checks(checklist)
            if status["sellable"]:
                print("[seo_audit_validator]   OK All checks passed - renderable and sellable")
            else:
                print(f"[seo_audit_validator]   FAIL Failed checks: {', '.join(failed_checks)}")

            # Update the audit
            updated_audit = dict(audit)
            updated_audit["checklist"] = checklist
            updated_audit["status"] = status
            updated_audit["updated_at"] = _now_iso()

            # Save updated audit
            store.save("seo_audits", updated_audit)

            print("[seo_audit_validator]   Saved validation results")

            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to validate {audit_id}: {type(e).__name__}: {e}"
            print(f"[seo_audit_validator]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[seo_audit_validator] Complete: {result['succeeded']}/{result['processed']} succeeded")

    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run the SEO audit validator from the command line.

    Usage:
        python -m core.workers.seo_audit_validator
        python -m core.workers.seo_audit_validator --data-path ./my_data
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Audit Validator - Validate audits for renderability and sellability",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to the JSON data directory (default: ./data)",
    )

    args = parser.parse_args()

    print(f"[seo_audit_validator] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store)

    # Exit with error code if any failures
    if result["failed"] > 0:
        sys.exit(1)

    # Exit with code 0 even if nothing to process
    sys.exit(0)


if __name__ == "__main__":
    main()
