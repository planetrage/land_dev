"""
Bulk Domain Scanner — outbound prospecting tool.

Scans a list of domains (CSV or text, one per line) and outputs a scored
prospect CSV. No LLM, no PageSpeed, no gatekeeper — just crawl + score.

Usage:
    python scripts/bulk_scan.py domains.txt --output prospects.csv --delay 1.0
"""
import sys
import os
import csv
import time
import argparse
import requests
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.intake.site_scraper import scrape_site
from engine.crawl_evidence import calculate_health_score


CSV_FIELDNAMES = [
    "domain", "exists", "ssl", "score", "grade",
    "word_count", "has_meta", "has_h1", "has_schema",
    "mobile_friendly", "primary_issue",
]

_PRECHECK_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def _grade(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 45:
        return "D"
    return "F"


def _site_exists(domain: str, timeout: int = 5) -> tuple:
    """Quick HTTP pre-flight check. Returns (exists, final_url)."""
    for scheme in ("https", "http"):
        url = f"{scheme}://{domain}/"
        try:
            r = requests.get(
                url, timeout=timeout, allow_redirects=True,
                headers=_PRECHECK_HEADERS,
            )
            if r.status_code < 500:
                return True, r.url
        except Exception:
            continue
    return False, ""


def _homepage_signals(page_samples: list) -> dict:
    """Extract quick signals from the first (homepage) page sample."""
    if not page_samples:
        return {"word_count": 0, "has_meta": False, "has_h1": False, "has_schema": False}
    p = page_samples[0]
    return {
        "word_count": p.get("word_count", 0),
        "has_meta": bool(p.get("has_meta_description")),
        "has_h1": bool(p.get("has_h1")),
        "has_schema": bool(p.get("has_schema")),
    }


def _primary_issue(deductions: list) -> str:
    """Return the most impactful deduction as a short label."""
    if not deductions:
        return "none"
    worst, worst_val = deductions[0], 0
    for d in deductions:
        try:
            val = abs(int(d.split(":")[0].replace("-", "").strip()))
            if val > worst_val:
                worst_val, worst = val, d
        except (ValueError, IndexError):
            continue
    parts = worst.split(":", 1)
    return (parts[1].strip() if len(parts) > 1 else worst)[:80]


def scan_domain(domain: str) -> dict:
    """
    Scan a single domain. Returns a row dict matching CSV_FIELDNAMES.
    Does NOT sleep — callers own rate limiting.
    """
    domain = domain.strip().lower()
    domain = domain.replace("https://", "").replace("http://", "").rstrip("/")

    row = dict(
        domain=domain, exists=False, ssl=False, score=0, grade="F",
        word_count=0, has_meta=False, has_h1=False, has_schema=False,
        mobile_friendly=False, primary_issue="unreachable",
    )

    if not domain or "." not in domain:
        row["primary_issue"] = "invalid"
        return row

    # Step 1: HTTP check — does the site exist?
    exists, final_url = _site_exists(domain)
    if not exists:
        return row
    row["exists"] = True
    row["ssl"] = final_url.startswith("https://")

    # Step 2: Scrape homepage only
    start_url = f"https://{domain}/" if row["ssl"] else f"http://{domain}/"
    try:
        crawl = scrape_site(start_url, max_pages=1)
    except Exception as e:
        row["primary_issue"] = f"scrape_error: {str(e)[:60]}"
        return row

    observed = crawl.get("observed_inputs", {})
    page_samples = observed.get("page_samples", [])

    # Scraper's SSL detection is more accurate than redirect URL
    if observed.get("has_ssl") is not None:
        row["ssl"] = bool(observed["has_ssl"])
    row["mobile_friendly"] = bool(observed.get("mobile_friendly"))

    # Step 3: Deterministic health score
    health = calculate_health_score(page_samples, observed)
    row["score"] = max(0, min(100, health.get("score", 0)))
    row["grade"] = _grade(row["score"])

    # Step 4: Homepage signals
    row.update(_homepage_signals(page_samples))

    # Step 5: Primary issue from deductions
    row["primary_issue"] = _primary_issue(health.get("deductions", [])) or "none"

    return row


def _load_domains(path: str) -> list:
    """Load domains from a text or CSV file."""
    domains = []
    with open(path, encoding="utf-8") as f:
        sample = f.read(512)
        f.seek(0)
        if "," in sample:
            reader = csv.reader(f)
            for row in reader:
                for cell in row:
                    cell = cell.strip()
                    if cell and "." in cell and not cell.startswith("#"):
                        domains.append(cell)
                        break
        else:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    domains.append(line)
    return [d for d in domains if d]


def main():
    parser = argparse.ArgumentParser(
        description="Bulk domain scanner for outbound prospecting.",
    )
    parser.add_argument("input", help="Domains file (text or CSV, one per line)")
    parser.add_argument("--output", default="prospects.csv", help="Output CSV path (default: prospects.csv)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between domain scans (default: 1.0)")
    args = parser.parse_args()

    domains = _load_domains(args.input)
    total = len(domains)
    est_min = total * (args.delay + 1.5) / 60
    print(f"Loaded {total} domains  |  delay={args.delay}s  |  est. {est_min:.1f} min")
    print(f"Output: {args.output}")
    print("-" * 60)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for i, domain in enumerate(domains, 1):
        print(f"[{i:>4}/{total}] {domain:<40}", end=" ", flush=True)
        t0 = time.time()

        row = scan_domain(domain)
        elapsed = time.time() - t0

        if not row["exists"]:
            print(f"UNREACHABLE  ({elapsed:.1f}s)")
        else:
            issue_preview = row["primary_issue"][:35]
            print(f"score={row['score']:>3} {row['grade']}  {issue_preview:<35}  ({elapsed:.1f}s)")

        results.append(row)

        if i < total:
            wait = args.delay - elapsed
            if wait > 0:
                time.sleep(wait)

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    # Summary
    reachable = [r for r in results if r["exists"]]
    print(f"\n{'='*60}")
    print(f"Scanned: {len(results)}  |  Reachable: {len(reachable)}  |  Unreachable: {len(results) - len(reachable)}")
    if reachable:
        avg = sum(r["score"] for r in reachable) / len(reachable)
        grade_dist = {}
        for r in reachable:
            grade_dist[r["grade"]] = grade_dist.get(r["grade"], 0) + 1
        print(f"Avg score: {avg:.0f}  |  " + "  ".join(f"{g}:{c}" for g, c in sorted(grade_dist.items())))
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
