"""
Schema validation report types for structured data analysis.

Frozen dataclasses representing the output of Schema.org validation
against a page's HTML. No I/O, no side effects.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Tuple


class IssueSeverity(Enum):
    """Severity of a schema validation issue."""

    error = "error"
    warning = "warning"
    info = "info"


class IssueCategory(Enum):
    """Category of schema validation issue."""

    missing_required = "missing_required"
    missing_recommended = "missing_recommended"
    invalid_value = "invalid_value"
    invalid_type = "invalid_type"
    parse_error = "parse_error"
    google_rich_results = "google_rich_results"


@dataclass(frozen=True)
class SchemaEntity:
    """A single structured data entity found in the page."""

    source: str  # "json-ld" or "microdata"
    schema_type: str  # e.g. "Organization", "WebSite", "LocalBusiness"
    properties: Tuple[str, ...]  # property names present
    raw: Any = None  # the parsed dict (for JSON-LD) or None

    def __post_init__(self):
        if not self.source or self.source not in ("json-ld", "microdata"):
            raise ValueError(
                f"SchemaEntity.source must be 'json-ld' or 'microdata', got '{self.source}'"
            )
        if not self.schema_type or not self.schema_type.strip():
            raise ValueError("SchemaEntity.schema_type cannot be empty")
        if not isinstance(self.properties, tuple):
            raise ValueError(
                f"SchemaEntity.properties must be a tuple, got {type(self.properties).__name__}"
            )

    def has_property(self, name: str) -> bool:
        return name in self.properties


@dataclass(frozen=True)
class SchemaIssue:
    """A single validation issue found during schema analysis."""

    severity: IssueSeverity
    category: IssueCategory
    schema_type: str
    message: str
    property_name: str = ""

    def __post_init__(self):
        if not self.message or not self.message.strip():
            raise ValueError("SchemaIssue.message cannot be empty")


@dataclass(frozen=True)
class SchemaValidationReport:
    """
    Complete structured data validation report for a single page.

    Contains all extracted entities, all issues found, and
    recommendations for missing structured data types.
    """

    url: str
    entities: Tuple[SchemaEntity, ...]
    issues: Tuple[SchemaIssue, ...]
    missing_for_page_type: Tuple[str, ...]  # schema types that should exist
    page_type_hint: str = "generic"  # inferred page type

    def __post_init__(self):
        if not isinstance(self.entities, tuple):
            raise ValueError("entities must be a tuple")
        if not isinstance(self.issues, tuple):
            raise ValueError("issues must be a tuple")
        if not isinstance(self.missing_for_page_type, tuple):
            raise ValueError("missing_for_page_type must be a tuple")

    def entity_count(self) -> int:
        return len(self.entities)

    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.error)

    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.warning)

    def types_found(self) -> Tuple[str, ...]:
        return tuple(sorted({e.schema_type for e in self.entities}))

    def has_type(self, schema_type: str) -> bool:
        return any(e.schema_type == schema_type for e in self.entities)
