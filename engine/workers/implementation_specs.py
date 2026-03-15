"""
seo_implementation_specs.py

Worker that generates copy-pasteable implementation specs from audit findings.

Produces actual code and text that clients can directly use:
- JSON-LD structured data markup for missing schema types
- Exact meta description text for pages missing them
- Specific image optimization commands for large/unoptimized images

Design principles:
    - Fully deterministic. No LLM calls.
    - Idempotent. Skips already-processed audits unless forced.
    - Actionable output. Every spec is ready to paste or execute.
    - Non-destructive. Preserves all existing audit data.
"""

import json
import re
from datetime import datetime, timezone

from engine.store.json_store import JsonStore
from engine.truncator import smart_truncate

# -----------------------------------------------------------------------------
# Timestamp Helpers
# -----------------------------------------------------------------------------


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# -----------------------------------------------------------------------------
# Safe Access Helpers
# -----------------------------------------------------------------------------


def _safe_get(obj: dict, *keys, default=None):
    """Safely navigate nested dict keys."""
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
        if current is None:
            return default
    return current


# -----------------------------------------------------------------------------
# JSON-LD Generators
# -----------------------------------------------------------------------------

# Minimal JSON-LD templates per schema type
# These produce valid, spec-compliant markup from available audit data.


def _generate_organization_jsonld(audit: dict) -> dict:
    """Generate Organization JSON-LD from audit data."""
    domain = audit.get("domain", "example.com")
    page_samples = _safe_get(audit, "inputs", "page_samples") or []

    # Extract business name from homepage title
    name = domain.split(".")[0].replace("-", " ").replace("_", " ").title()
    for page in page_samples:
        if isinstance(page, dict) and page.get("url", "") in ("/", "", "/#"):
            title = page.get("title", "")
            if title:
                for sep in (" | ", " - ", " — ", " – "):
                    if sep in title:
                        name = title.split(sep)[0].strip()
                        break
                else:
                    name = title.strip()
                break

    return {
        "@context": "https://schema.org",
        "@type": "Organization",
        "name": name,
        "url": f"https://{domain}",
        "logo": f"https://{domain}/logo.png",
        "description": "TODO: Add your business description",
        "sameAs": [
            "TODO: Add social media profile URLs",
        ],
    }


def _generate_website_jsonld(audit: dict) -> dict:
    """Generate WebSite JSON-LD with search action."""
    domain = audit.get("domain", "example.com")
    name = domain.split(".")[0].replace("-", " ").replace("_", " ").title()

    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    for page in page_samples:
        if isinstance(page, dict) and page.get("url", "") in ("/", "", "/#"):
            title = page.get("title", "")
            if title:
                for sep in (" | ", " - ", " — ", " – "):
                    if sep in title:
                        name = title.split(sep)[0].strip()
                        break

    return {
        "@context": "https://schema.org",
        "@type": "WebSite",
        "name": name,
        "url": f"https://{domain}",
        "potentialAction": {
            "@type": "SearchAction",
            "target": f"https://{domain}/search?q={{search_term_string}}",
            "query-input": "required name=search_term_string",
        },
    }


def _generate_localbusiness_jsonld(audit: dict) -> dict:
    """Generate LocalBusiness JSON-LD from audit data."""
    domain = audit.get("domain", "example.com")
    name = domain.split(".")[0].replace("-", " ").replace("_", " ").title()

    return {
        "@context": "https://schema.org",
        "@type": "LocalBusiness",
        "name": name,
        "url": f"https://{domain}",
        "telephone": "TODO: Add phone number",
        "address": {
            "@type": "PostalAddress",
            "streetAddress": "TODO: Add street address",
            "addressLocality": "TODO: Add city",
            "addressRegion": "TODO: Add state",
            "postalCode": "TODO: Add ZIP",
            "addressCountry": "US",
        },
        "openingHours": "TODO: Add hours (e.g., Mo-Fr 09:00-17:00)",
    }


def _generate_breadcrumb_jsonld(url: str, domain: str) -> dict:
    """Generate BreadcrumbList JSON-LD for a URL path."""
    path = url.strip("/")
    parts = path.split("/") if path else []

    items = [
        {
            "@type": "ListItem",
            "position": 1,
            "name": "Home",
            "item": f"https://{domain}/",
        }
    ]

    cumulative = ""
    for i, part in enumerate(parts):
        cumulative += f"/{part}"
        label = part.replace("-", " ").replace("_", " ").title()
        items.append({
            "@type": "ListItem",
            "position": i + 2,
            "name": label,
            "item": f"https://{domain}{cumulative}",
        })

    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": items,
    }


JSONLD_GENERATORS = {
    "Organization": _generate_organization_jsonld,
    "WebSite": _generate_website_jsonld,
    "LocalBusiness": _generate_localbusiness_jsonld,
}

# Page type → schema types that should exist
PAGE_TYPE_SCHEMAS = {
    "homepage": ("Organization", "WebSite"),
    "service": ("Organization",),
    "local_business": ("LocalBusiness", "Organization"),
    "generic": ("Organization", "WebSite"),
}


def generate_jsonld_specs(audit: dict) -> list:
    """
    Generate JSON-LD implementation specs for missing schema types.

    Analyzes page samples for existing schema data and generates
    markup for any missing types appropriate to the page.

    Args:
        audit: The SEO audit dict.

    Returns:
        List of spec dicts with 'schema_type', 'target_page', 'code'.
    """
    specs = []
    domain = audit.get("domain", "example.com")
    page_samples = _safe_get(audit, "inputs", "page_samples") or []

    # Determine what schema types already exist
    existing_types = set()
    for page in page_samples:
        if not isinstance(page, dict):
            continue
        schema_types = page.get("schema_types", [])
        if isinstance(schema_types, list):
            existing_types.update(schema_types)
        structured = page.get("structured_data", {})
        if isinstance(structured, dict):
            for sd_type in structured.get("types_found", []):
                existing_types.update([sd_type] if isinstance(sd_type, str) else [])

    # Determine page classification from domain_classification
    classification = audit.get("domain_classification", {}) or {}
    business_type = classification.get("business_type", "").lower()

    if "local" in business_type:
        needed_schemas = PAGE_TYPE_SCHEMAS["local_business"]
    elif any(
        page.get("url", "") in ("/", "", "/#")
        for page in page_samples
        if isinstance(page, dict)
    ):
        needed_schemas = PAGE_TYPE_SCHEMAS["homepage"]
    else:
        needed_schemas = PAGE_TYPE_SCHEMAS["generic"]

    # Generate markup for missing types
    for schema_type in needed_schemas:
        if schema_type in existing_types:
            continue
        generator = JSONLD_GENERATORS.get(schema_type)
        if not generator:
            continue

        jsonld = generator(audit)
        code = (
            '<script type="application/ld+json">\n'
            + json.dumps(jsonld, indent=2)
            + "\n</script>"
        )

        specs.append({
            "spec_type": "json_ld",
            "schema_type": schema_type,
            "target_page": "/",
            "code": code,
            "instructions": f"Add this {schema_type} markup to your homepage <head> section.",
        })

    # Generate BreadcrumbList for non-homepage pages without breadcrumbs
    if "BreadcrumbList" not in existing_types:
        for page in page_samples:
            if not isinstance(page, dict):
                continue
            url = page.get("url", "")
            if url and url not in ("/", "", "/#") and "/" in url.strip("/"):
                jsonld = _generate_breadcrumb_jsonld(url, domain)
                code = (
                    '<script type="application/ld+json">\n'
                    + json.dumps(jsonld, indent=2)
                    + "\n</script>"
                )
                specs.append({
                    "spec_type": "json_ld",
                    "schema_type": "BreadcrumbList",
                    "target_page": url,
                    "code": code,
                    "instructions": f"Add BreadcrumbList markup to {url}.",
                })
                break  # One example is enough

    return specs


# -----------------------------------------------------------------------------
# Meta Description Generator
# -----------------------------------------------------------------------------

# Max meta description length (Google typically shows ~155-160 chars)
META_MAX_LEN = 155


def _looks_like_tagline(text: str) -> bool:
    """Return True if text looks like a CamelCase marketing tagline, not a service description.

    Detects patterns like "We MakeITWork" or "noCodeLabs" where a word has
    uppercase letters embedded inside it — a clear indicator of a brand slogan,
    not a plain-English service description.
    """
    if not text:
        return False
    import re as _re
    # CamelCase internal transition: lowercase-then-uppercase (e.g. "MakeITWork" → 'eI')
    if _re.search(r'[a-z][A-Z]', text):
        return True
    # Multiple consecutive caps followed by lowercase mid-word (e.g. "ITWork")
    if _re.search(r'[A-Z]{2,}[a-z]', text):
        return True
    return False


def generate_meta_specs(audit: dict) -> list:
    """
    Generate meta description specs for pages missing them.

    Only processes pages that returned HTTP 200. Non-200 pages are skipped
    with a deferred note — their content may be a 404 or error page.

    Constructs descriptions from available page data (title, H1, content).
    For the homepage, prefers the business_profile summary when available.

    Args:
        audit: The SEO audit dict.

    Returns:
        List of spec dicts with 'target_page', 'meta_tag', 'text'.
    """
    specs = []
    domain = audit.get("domain", "example.com")
    page_samples = _safe_get(audit, "inputs", "page_samples") or []
    business_profile = audit.get("business_profile") or {}

    deferred_count = 0

    for page in page_samples:
        if not isinstance(page, dict):
            continue

        # Skip non-200 pages — their title/H1 may be error content (e.g. "404 Not Found")
        # Field may be "status_code" or "response_code" depending on scraper version.
        status_code = page.get("status_code") or page.get("response_code")
        if status_code is not None and status_code != 200:
            deferred_count += 1
            continue

        # Content-based guard: skip pages whose title or H1 indicates an error page.
        # CSR sites may return response_code 200 but render a 404 error page in the DOM.
        title = page.get("title", "") or ""
        h1 = page.get("h1_text", "") or page.get("h1", "") or ""
        if "404" in title or "not found" in title.lower() or "404" in h1 or "not found" in h1.lower():
            deferred_count += 1
            continue

        meta = page.get("meta_description") or page.get("meta_desc") or ""
        if meta and isinstance(meta, str) and len(meta.strip()) > 10:
            continue  # Already has a meta description

        url = page.get("url", "/unknown")
        is_homepage = url in ("/", "", "/#")

        # For the homepage, use business_profile summary if it truncates cleanly.
        # If the first sentence exceeds META_MAX_LEN, smart_truncate falls back to
        # clause/word and appends "..." — in that case fall through to signal-based generation.
        _summary_used = False
        if is_homepage and isinstance(business_profile, dict) and business_profile.get("summary"):
            raw = business_profile["summary"].strip()
            if len(raw) <= META_MAX_LEN:
                description = raw
                _summary_used = True
            else:
                candidate = smart_truncate(raw, META_MAX_LEN, strategy="sentence")
                if not candidate.endswith("..."):
                    description = candidate
                    _summary_used = True
        if not _summary_used:
            # Build a description from available signals.
            # For the homepage, prefer business_profile.business_type over raw H1 —
            # H1s are often taglines ("We MakeITWork"), not service descriptions.
            base_text = ""
            if is_homepage and isinstance(business_profile, dict):
                bp_type = (business_profile.get("business_type") or "").strip()
                if bp_type:
                    base_text = bp_type
            if not base_text and h1 and len(h1) > 10 and not _looks_like_tagline(h1):
                base_text = h1
            elif not base_text and title:
                # Strip site name suffix from title
                for sep in (" | ", " - ", " — ", " – "):
                    if sep in title:
                        base_text = title.split(sep)[0].strip()
                        break
                else:
                    base_text = title

            if not base_text:
                base_text = f"Learn more about {domain}"

            # Construct a professional meta description
            if is_homepage:
                description = f"{base_text}. Professional services from {domain}. Get started today."
            else:
                path_label = url.strip("/").split("/")[-1].replace("-", " ").replace("_", " ").title()
                description = f"{base_text}. Explore our {path_label.lower()} offerings at {domain}."

            description = smart_truncate(description, META_MAX_LEN, strategy="sentence")

        meta_tag = f'<meta name="description" content="{description}">'

        specs.append({
            "spec_type": "meta_description",
            "target_page": url,
            "text": description,
            "meta_tag": meta_tag,
            "instructions": f"Add this meta description to the <head> of {url}.",
        })

    if deferred_count:
        specs.append({
            "spec_type": "meta_description_deferred",
            "note": (
                f"Meta descriptions deferred for {deferred_count} page"
                f"{'s' if deferred_count != 1 else ''} — "
                "these URLs must return HTTP 200 before descriptions can be drafted."
            ),
        })

    # Deduplicate: if the same URL appears twice, keep only the first entry
    seen_urls: set = set()
    deduped = []
    for spec in specs:
        url_key = spec.get("target_page")
        if url_key is None:
            deduped.append(spec)  # deferred notes have no target_page
        elif url_key not in seen_urls:
            seen_urls.add(url_key)
            deduped.append(spec)
    return deduped


# -----------------------------------------------------------------------------
# Image Optimization Command Generator
# -----------------------------------------------------------------------------

# Common image issue patterns in audit findings
IMAGE_ISSUE_PATTERNS = [
    re.compile(r"image.*optim", re.IGNORECASE),
    re.compile(r"large\s+image", re.IGNORECASE),
    re.compile(r"image.*compress", re.IGNORECASE),
    re.compile(r"missing\s+alt", re.IGNORECASE),
    re.compile(r"alt\s+text", re.IGNORECASE),
    re.compile(r"next[\s-]*gen\s+image", re.IGNORECASE),
    re.compile(r"webp|avif", re.IGNORECASE),
    re.compile(r"lazy\s+load", re.IGNORECASE),
]


def generate_image_specs(audit: dict) -> list:
    """
    Generate image optimization commands from audit findings.

    Scans issues for image-related problems and generates specific
    shell commands and HTML snippets for fixes.

    Args:
        audit: The SEO audit dict.

    Returns:
        List of spec dicts with 'issue', 'commands', 'instructions'.
    """
    specs = []
    issues = audit.get("issues", [])
    domain = audit.get("domain", "example.com")

    has_image_issues = False
    image_issues = []

    for issue in issues:
        if not isinstance(issue, dict):
            continue
        text = " ".join([
            issue.get("impact", ""),
            issue.get("explanation", ""),
            issue.get("fix_guidance", ""),
            issue.get("category", ""),
        ])
        for pattern in IMAGE_ISSUE_PATTERNS:
            if pattern.search(text):
                has_image_issues = True
                image_issues.append(issue)
                break

    if not has_image_issues:
        return specs

    # Generate WebP conversion commands
    specs.append({
        "spec_type": "image_optimization",
        "category": "format_conversion",
        "instructions": "Convert images to WebP format for 25-35% smaller file sizes.",
        "commands": [
            "# Convert all JPEG images to WebP (requires cwebp from libwebp)",
            "find ./images -name '*.jpg' -exec sh -c "
            "'cwebp -q 80 \"$1\" -o \"${1%.jpg}.webp\"' _ {} \\;",
            "",
            "# Convert all PNG images to WebP",
            "find ./images -name '*.png' -exec sh -c "
            "'cwebp -q 80 \"$1\" -o \"${1%.png}.webp\"' _ {} \\;",
            "",
            "# Batch resize large images to max 1920px width (requires ImageMagick)",
            "find ./images -name '*.jpg' -exec mogrify -resize '1920x>' {} \\;",
        ],
    })

    # Generate responsive image HTML
    specs.append({
        "spec_type": "image_optimization",
        "category": "responsive_images",
        "instructions": "Use responsive image markup with srcset for proper sizing.",
        "commands": [
            "<!-- Responsive image with WebP fallback -->",
            "<picture>",
            '  <source srcset="/images/hero.webp" type="image/webp">',
            '  <source srcset="/images/hero.jpg" type="image/jpeg">',
            '  <img src="/images/hero.jpg"',
            '       alt="Descriptive alt text for accessibility and SEO"',
            '       width="1200" height="630"',
            '       loading="lazy"',
            '       decoding="async">',
            "</picture>",
        ],
    })

    # Generate lazy loading snippet
    specs.append({
        "spec_type": "image_optimization",
        "category": "lazy_loading",
        "instructions": "Add native lazy loading to below-the-fold images.",
        "commands": [
            "<!-- Add loading='lazy' to all images below the fold -->",
            "<!-- Before: -->",
            '<img src="/images/photo.jpg" alt="Photo">',
            "",
            "<!-- After: -->",
            '<img src="/images/photo.jpg" alt="Photo" loading="lazy" decoding="async">',
            "",
            "# Bulk add lazy loading with sed (for HTML files):",
            "find . -name '*.html' -exec sed -i "
            "'s/<img /<img loading=\"lazy\" decoding=\"async\" /g' {} \\;",
        ],
    })

    # Alt text guidance if specifically flagged
    alt_issues = [
        i for i in image_issues
        if any(
            p.search(i.get("fix_guidance", "") + i.get("explanation", ""))
            for p in [re.compile(r"alt\s+text|missing\s+alt", re.IGNORECASE)]
        )
    ]
    if alt_issues:
        specs.append({
            "spec_type": "image_optimization",
            "category": "alt_text",
            "instructions": "Add descriptive alt text to all images.",
            "commands": [
                "<!-- Pattern for good alt text: -->",
                '<img src="/images/team-photo.jpg"',
                f'     alt="The {domain} team collaborating in our office"',
                '     width="800" height="600">',
                "",
                "<!-- Decorative images (no alt needed): -->",
                '<img src="/images/divider.svg" alt="" role="presentation">',
            ],
        })

    return specs


# -----------------------------------------------------------------------------
# Aggregate Builder
# -----------------------------------------------------------------------------


def build_implementation_specs(audit: dict) -> dict:
    """
    Build complete implementation specs from audit data.

    Args:
        audit: The SEO audit dict.

    Returns:
        Implementation specs dict with all generated code/commands.
    """
    jsonld_specs = generate_jsonld_specs(audit)
    meta_specs = generate_meta_specs(audit)
    image_specs = generate_image_specs(audit)

    all_specs = jsonld_specs + meta_specs + image_specs

    return {
        "version": "1.0",
        "total_specs": len(all_specs),
        "json_ld": jsonld_specs,
        "meta_descriptions": meta_specs,
        "image_optimization": image_specs,
        "summary": {
            "json_ld_count": len(jsonld_specs),
            "meta_description_count": len(meta_specs),
            "image_optimization_count": len(image_specs),
        },
        "generated_at": _now_iso(),
    }


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


def run_once(store: JsonStore, force: bool = False) -> dict:
    """
    Execute one pass of the implementation spec generator.

    Iterates all audits in seo_audits, generates implementation specs,
    and saves the updated audits back to JsonStore.

    Args:
        store: The JsonStore instance.
        force: If True, regenerate even if already present.

    Returns:
        Summary dict with counts.
    """
    result = {
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "errors": [],
    }

    all_audits = store.list_all("seo_audits")
    print(f"[seo_implementation_specs] Found {len(all_audits)} audit(s) in seo_audits")
    if force:
        print("[seo_implementation_specs] Force mode enabled - will regenerate all specs")

    for audit in all_audits:
        audit_id = audit.get("id", "unknown")
        domain = audit.get("domain", "unknown")

        existing = audit.get("implementation_specs")
        if existing and not force:
            print(f"[seo_implementation_specs] Skipping already processed: {domain} ({audit_id})")
            continue

        result["processed"] += 1
        print(f"[seo_implementation_specs] Processing: {domain} ({audit_id})")

        try:
            specs = build_implementation_specs(audit)

            summary = specs["summary"]
            print(f"[seo_implementation_specs]   JSON-LD specs: {summary['json_ld_count']}")
            print(f"[seo_implementation_specs]   Meta specs: {summary['meta_description_count']}")
            print(f"[seo_implementation_specs]   Image specs: {summary['image_optimization_count']}")

            updated_audit = dict(audit)
            updated_audit["implementation_specs"] = specs
            updated_audit["updated_at"] = _now_iso()

            store.save("seo_audits", updated_audit)
            print("[seo_implementation_specs]   Saved implementation specs")

            result["succeeded"] += 1

        except Exception as e:
            error_msg = f"Failed to process {audit_id}: {type(e).__name__}: {e}"
            print(f"[seo_implementation_specs]   ERROR: {error_msg}")
            result["errors"].append(error_msg)
            result["failed"] += 1

    print(f"[seo_implementation_specs] Complete: {result['succeeded']}/{result['processed']} succeeded")
    return result


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------


def main() -> None:
    """Run the implementation spec generator from command line."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="SEO Implementation Specs - Generate copy-pasteable code from audit findings",
    )
    parser.add_argument("--data-path", type=str, default="./data")
    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()
    print(f"[seo_implementation_specs] Starting with data path: {args.data_path}")

    store = JsonStore(args.data_path)
    result = run_once(store, force=args.force)

    if result["failed"] > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
