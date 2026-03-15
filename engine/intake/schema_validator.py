"""
Schema.org structured data validator for SEO intake.

Extracts JSON-LD and microdata from HTML, validates against schema.org
type requirements and Google rich results criteria, and reports what
exists, what's missing, and what's invalid.

Pure functions: HTML string → SchemaValidationReport.
No network I/O — validation is against hardcoded schema.org and Google
rich results requirements.
"""

import json
import re
from typing import Any

from bs4 import BeautifulSoup

from engine.intake.schema_validation_schema import (
    IssueCategory,
    IssueSeverity,
    SchemaEntity,
    SchemaIssue,
    SchemaValidationReport,
)

# ---------------------------------------------------------------------------
# Schema.org required/recommended properties per type
# Source: schema.org specs + Google Search Central structured data docs
# ---------------------------------------------------------------------------

# (required_properties, recommended_properties)
SCHEMA_REQUIREMENTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "Organization": (
        ("name", "url"),
        ("logo", "description", "sameAs", "contactPoint"),
    ),
    "WebSite": (
        ("name", "url"),
        ("potentialAction", "description"),
    ),
    "LocalBusiness": (
        ("name", "address"),
        ("telephone", "openingHours", "geo", "url", "priceRange", "image"),
    ),
    "Article": (
        ("headline", "datePublished", "author"),
        ("image", "dateModified", "publisher", "description"),
    ),
    "NewsArticle": (
        ("headline", "datePublished", "author"),
        ("image", "dateModified", "publisher", "description"),
    ),
    "BlogPosting": (
        ("headline", "datePublished", "author"),
        ("image", "dateModified", "publisher", "description"),
    ),
    "Product": (
        ("name",),
        ("image", "description", "offers", "brand", "review", "aggregateRating"),
    ),
    "FAQPage": (
        ("mainEntity",),
        (),
    ),
    "HowTo": (
        ("name", "step"),
        ("description", "image", "totalTime"),
    ),
    "BreadcrumbList": (
        ("itemListElement",),
        (),
    ),
    "WebPage": (
        ("name",),
        ("description", "url", "breadcrumb"),
    ),
    "Service": (
        ("name",),
        ("description", "provider", "offers", "serviceType", "areaServed"),
    ),
    "ProfessionalService": (
        ("name",),
        ("description", "provider", "offers", "serviceType", "areaServed",
         "address", "telephone"),
    ),
    "SiteNavigationElement": (
        ("name",),
        ("url",),
    ),
}

# ---------------------------------------------------------------------------
# Google Rich Results requirements (stricter than schema.org)
# These are the minimum for eligibility in Google rich results.
# ---------------------------------------------------------------------------

GOOGLE_RICH_RESULTS: dict[str, tuple[str, ...]] = {
    "Article": ("headline", "image", "datePublished", "author"),
    "NewsArticle": ("headline", "image", "datePublished", "author"),
    "BlogPosting": ("headline", "image", "datePublished", "author"),
    "Product": ("name", "image", "offers"),
    "FAQPage": ("mainEntity",),
    "HowTo": ("name", "step"),
    "BreadcrumbList": ("itemListElement",),
    "LocalBusiness": ("name", "address", "telephone"),
    "Organization": ("name", "url", "logo"),
    "WebSite": ("name", "url", "potentialAction"),
}

# ---------------------------------------------------------------------------
# Page type inference → expected schema types
# ---------------------------------------------------------------------------

PAGE_TYPE_EXPECTED_SCHEMAS: dict[str, tuple[str, ...]] = {
    "homepage": ("Organization", "WebSite"),
    "article": ("Article", "BreadcrumbList"),
    "blog_post": ("BlogPosting", "BreadcrumbList"),
    "product": ("Product", "BreadcrumbList"),
    "faq": ("FAQPage",),
    "service": ("Service", "Organization"),
    "local_business": ("LocalBusiness",),
    "generic": ("Organization", "WebSite"),
}


# ---------------------------------------------------------------------------
# JSON-LD extraction
# ---------------------------------------------------------------------------


def _extract_json_ld(soup: BeautifulSoup) -> list[tuple[dict, list[SchemaIssue]]]:
    """
    Extract and parse all JSON-LD blocks from HTML.

    Returns list of (parsed_dict, parse_issues) tuples.
    """
    results = []
    scripts = soup.find_all("script", attrs={"type": "application/ld+json"})

    for script in scripts:
        text = script.string
        if not text or not text.strip():
            results.append(
                (
                    {},
                    [
                        SchemaIssue(
                            severity=IssueSeverity.error,
                            category=IssueCategory.parse_error,
                            schema_type="unknown",
                            message="Empty JSON-LD script block found",
                        )
                    ],
                )
            )
            continue

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            results.append(
                (
                    {},
                    [
                        SchemaIssue(
                            severity=IssueSeverity.error,
                            category=IssueCategory.parse_error,
                            schema_type="unknown",
                            message=f"Invalid JSON in JSON-LD block: {e}",
                        )
                    ],
                )
            )
            continue

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    results.append((item, []))
        elif isinstance(data, dict):
            # Handle @graph
            if "@graph" in data:
                graph = data["@graph"]
                if isinstance(graph, list):
                    for item in graph:
                        if isinstance(item, dict):
                            results.append((item, []))
            else:
                results.append((data, []))

    return results


def _json_ld_to_entity(data: dict) -> SchemaEntity | None:
    """Convert a parsed JSON-LD dict to a SchemaEntity."""
    schema_type = data.get("@type", "")
    if isinstance(schema_type, list):
        schema_type = schema_type[0] if schema_type else ""
    if not schema_type:
        return None

    # Strip schema.org prefix if present
    schema_type = re.sub(r"^https?://schema\.org/", "", schema_type)

    props = tuple(
        k for k in data.keys() if not k.startswith("@")
    )

    return SchemaEntity(
        source="json-ld",
        schema_type=schema_type,
        properties=props,
        raw=data,
    )


# ---------------------------------------------------------------------------
# Microdata extraction
# ---------------------------------------------------------------------------


def _extract_microdata(soup: BeautifulSoup) -> list[SchemaEntity]:
    """Extract microdata entities from HTML itemscope/itemtype/itemprop."""
    entities = []
    items = soup.find_all(attrs={"itemscope": True})

    for item in items:
        # Skip nested items (only extract top-level)
        parent = item.parent
        is_nested = False
        while parent:
            if parent.has_attr("itemscope"):
                is_nested = True
                break
            parent = parent.parent
        if is_nested:
            continue

        itemtype = item.get("itemtype", "")
        if not itemtype:
            continue

        # Extract type name from URL
        schema_type = re.sub(r"^https?://schema\.org/", "", itemtype)

        # Collect itemprop names from descendants
        props = []
        for child in item.find_all(attrs={"itemprop": True}):
            prop = child.get("itemprop", "")
            if prop and prop not in props:
                props.append(prop)

        entities.append(
            SchemaEntity(
                source="microdata",
                schema_type=schema_type,
                properties=tuple(props),
            )
        )

    return entities


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_entity(entity: SchemaEntity) -> list[SchemaIssue]:
    """Validate a schema entity against schema.org requirements."""
    issues = []
    schema_type = entity.schema_type

    # Check if it's a known type
    reqs = SCHEMA_REQUIREMENTS.get(schema_type)
    if reqs is None:
        # Not in our requirements map — just note it
        issues.append(
            SchemaIssue(
                severity=IssueSeverity.info,
                category=IssueCategory.invalid_type,
                schema_type=schema_type,
                message=f"Type '{schema_type}' is not in the validated types list; skipping property checks",
            )
        )
        return issues

    required, recommended = reqs

    # Check required properties
    for prop in required:
        if not entity.has_property(prop):
            issues.append(
                SchemaIssue(
                    severity=IssueSeverity.error,
                    category=IssueCategory.missing_required,
                    schema_type=schema_type,
                    property_name=prop,
                    message=f"{schema_type} is missing required property '{prop}'",
                )
            )

    # Check recommended properties
    for prop in recommended:
        if not entity.has_property(prop):
            issues.append(
                SchemaIssue(
                    severity=IssueSeverity.warning,
                    category=IssueCategory.missing_recommended,
                    schema_type=schema_type,
                    property_name=prop,
                    message=f"{schema_type} is missing recommended property '{prop}'",
                )
            )

    # Google rich results check
    google_reqs = GOOGLE_RICH_RESULTS.get(schema_type)
    if google_reqs:
        missing_for_rich = [p for p in google_reqs if not entity.has_property(p)]
        if missing_for_rich:
            issues.append(
                SchemaIssue(
                    severity=IssueSeverity.warning,
                    category=IssueCategory.google_rich_results,
                    schema_type=schema_type,
                    message=(
                        f"{schema_type} is missing properties for Google rich results: "
                        f"{', '.join(missing_for_rich)}"
                    ),
                )
            )

    # JSON-LD specific: validate value types for key properties
    if entity.source == "json-ld" and entity.raw:
        issues.extend(_validate_json_ld_values(entity))

    return issues


def _validate_json_ld_values(entity: SchemaEntity) -> list[SchemaIssue]:
    """Validate JSON-LD property values for common issues."""
    issues = []
    data = entity.raw
    schema_type = entity.schema_type

    # Check 'name' is a non-empty string
    if "name" in data:
        name = data["name"]
        if not isinstance(name, str) or not name.strip():
            issues.append(
                SchemaIssue(
                    severity=IssueSeverity.error,
                    category=IssueCategory.invalid_value,
                    schema_type=schema_type,
                    property_name="name",
                    message=f"{schema_type}.name must be a non-empty string",
                )
            )

    # Check 'url' is a valid-looking URL
    if "url" in data:
        url = data["url"]
        if not isinstance(url, str) or not re.match(r"^https?://", url):
            issues.append(
                SchemaIssue(
                    severity=IssueSeverity.error,
                    category=IssueCategory.invalid_value,
                    schema_type=schema_type,
                    property_name="url",
                    message=f"{schema_type}.url must be a valid URL starting with http(s)://",
                )
            )

    # Check 'logo' is a string URL or ImageObject
    if "logo" in data:
        logo = data["logo"]
        if isinstance(logo, str):
            if not re.match(r"^https?://", logo):
                issues.append(
                    SchemaIssue(
                        severity=IssueSeverity.error,
                        category=IssueCategory.invalid_value,
                        schema_type=schema_type,
                        property_name="logo",
                        message=f"{schema_type}.logo URL must start with http(s)://",
                    )
                )
        elif isinstance(logo, dict):
            if "url" not in logo and "@id" not in logo:
                issues.append(
                    SchemaIssue(
                        severity=IssueSeverity.warning,
                        category=IssueCategory.invalid_value,
                        schema_type=schema_type,
                        property_name="logo",
                        message=f"{schema_type}.logo ImageObject should have a 'url' property",
                    )
                )

    return issues


# ---------------------------------------------------------------------------
# Page type inference
# ---------------------------------------------------------------------------


def _infer_page_type(url: str, soup: BeautifulSoup) -> str:
    """Infer the page type from URL path and HTML content."""
    path = url.lower().rstrip("/")

    # Homepage
    if not path or path in ("/", "") or re.match(r"^https?://[^/]+/?$", path):
        return "homepage"

    # Blog / article patterns
    if re.search(r"/blog/|/article/|/post/|/news/", path):
        return "blog_post"

    # Product patterns
    if re.search(r"/product/|/shop/|/item/|/buy/", path):
        return "product"

    # FAQ
    if re.search(r"/faq|/frequently-asked|/questions", path):
        return "faq"

    # Service pages
    if re.search(r"/service/|/services/", path):
        return "service"

    # Check HTML for clues
    if soup.find("article"):
        return "article"

    return "generic"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_schema(html: str, url: str = "/") -> SchemaValidationReport:
    """
    Validate structured data in an HTML page.

    Pure function: HTML string + URL → SchemaValidationReport.

    Extracts all JSON-LD and microdata, validates each entity against
    schema.org type requirements and Google rich results criteria,
    and identifies what structured data types are missing for the
    inferred page type.

    Args:
        html: Raw HTML string of the page.
        url: The page URL (used for page type inference).

    Returns:
        SchemaValidationReport with entities, issues, and missing types.
    """
    soup = BeautifulSoup(html, "html.parser")
    all_entities: list[SchemaEntity] = []
    all_issues: list[SchemaIssue] = []

    # Extract JSON-LD
    json_ld_results = _extract_json_ld(soup)
    for data, parse_issues in json_ld_results:
        all_issues.extend(parse_issues)
        if data:
            entity = _json_ld_to_entity(data)
            if entity:
                all_entities.append(entity)

    # Extract microdata
    microdata_entities = _extract_microdata(soup)
    all_entities.extend(microdata_entities)

    # Validate each entity
    for entity in all_entities:
        entity_issues = _validate_entity(entity)
        all_issues.extend(entity_issues)

    # Infer page type and check for missing schemas
    page_type = _infer_page_type(url, soup)
    expected = PAGE_TYPE_EXPECTED_SCHEMAS.get(page_type, ())
    types_present = {e.schema_type for e in all_entities}
    missing = tuple(t for t in expected if t not in types_present)

    return SchemaValidationReport(
        url=url,
        entities=tuple(all_entities),
        issues=tuple(all_issues),
        missing_for_page_type=missing,
        page_type_hint=page_type,
    )
