"""
report_validator.py

Last quality gate — runs after copy_edit_report(), before DOCX export.

Fixes deterministic output defects and flags cross-section inconsistencies
that individual renderer functions cannot see in isolation.

Function:
    validate_report(markdown: str, audit: dict) -> tuple[str, list[str]]
    Returns: (cleaned_markdown, warnings)
"""

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Prompt-leak patterns (mirrors _EVIDENCE_ERROR_PATTERNS in the renderer)
# ---------------------------------------------------------------------------

_PROMPT_LEAK_PATTERNS = (
    "Return ONLY valid JSON",
    "return only valid json",
    "matches the specified schema",
    "schema-only prompt",
    "could not be parsed",
    "not valid json",
    "previous response",
    "parse failed",
    "respond with only",
    "as an AI language model",
    "I cannot provide",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _split_preserving_code_blocks(markdown: str):
    """
    Yield (chunk, is_code_block) tuples so prose fixes can skip code blocks.

    Uses triple-backtick fences as boundaries. The capturing group in re.split
    means odd-indexed elements are the fence blocks themselves.
    """
    parts = re.split(r"(```[^\n]*\n.*?```)", markdown, flags=re.DOTALL)
    for i, part in enumerate(parts):
        yield part, (i % 2 == 1)


def _apply_to_prose(markdown: str, fn) -> str:
    """Apply fn to prose sections only, leaving code blocks untouched."""
    result = []
    for chunk, is_code in _split_preserving_code_blocks(markdown):
        if is_code:
            result.append(chunk)
        else:
            result.append(fn(chunk))
    return "".join(result)


# ---------------------------------------------------------------------------
# Fix 1: Phantom text patterns
# ---------------------------------------------------------------------------


def _fix_phantom_text(text: str) -> tuple[str, list[str]]:
    """Fix known phantom-text artifacts and flag broken clauses."""
    warnings: list[str] = []

    # "pages ares" / "URLs ares" — grammatical ghost artifact
    if re.search(r"\bpages ares\b", text, re.IGNORECASE):
        text = re.sub(r"\bpages ares\b", "pages are", text, flags=re.IGNORECASE)
        warnings.append("phantom-text: corrected 'pages ares' → 'pages are'")

    if re.search(r"\bURLs ares\b", text, re.IGNORECASE):
        text = re.sub(r"\bURLs ares\b", "URLs are", text, flags=re.IGNORECASE)
        warnings.append("phantom-text: corrected 'URLs ares' → 'URLs are'")

    # Broken clause: "are (" or "are ," with no predicate — flag but don't mutate
    for m in re.finditer(r"\bare\s+[,(]", text):
        context = text[max(0, m.start() - 30) : m.end() + 20]
        warnings.append(f"phantom-text: possible broken clause near: {context!r}")

    # Lines containing "404 Not Found" inside a meta description recommendation
    lines_out = []
    for line in text.splitlines(keepends=True):
        if "404 Not Found" in line and (
            "meta" in line.lower() or "description" in line.lower()
        ):
            warnings.append(
                f"phantom-text: removed line with '404 Not Found' in meta spec: {line.strip()!r}"
            )
            continue
        lines_out.append(line)
    text = "".join(lines_out)

    return text, warnings


# ---------------------------------------------------------------------------
# Fix 2: Prompt/system text leak
# ---------------------------------------------------------------------------


def _fix_prompt_leaks(text: str) -> tuple[str, list[str]]:
    """Remove lines that contain leaked LLM prompt or system text."""
    warnings: list[str] = []
    lines_out = []
    for line in text.splitlines(keepends=True):
        line_lower = line.lower()
        leaked = False
        for pattern in _PROMPT_LEAK_PATTERNS:
            if pattern.lower() in line_lower:
                warnings.append(
                    f"prompt-leak: removed line containing {pattern!r}: {line.strip()!r}"
                )
                leaked = True
                break
        if not leaked:
            lines_out.append(line)
    return "".join(lines_out), warnings


# ---------------------------------------------------------------------------
# Fix 3: Cross-section consistency checks (warn only)
# ---------------------------------------------------------------------------


def _extract_health_scores(markdown: str) -> list[int]:
    """Find all 'Health Score | X/100' values in the document."""
    return [
        int(m.group(1))
        for m in re.finditer(r"Health Score\s*\|\s*(\d+)/100", markdown)
    ]


def _extract_table_psi(markdown: str) -> Optional[int]:
    """Extract PSI value from the 'You vs Top Competitor' table."""
    m = re.search(r"Mobile PSI\s*\|\s*(\d+)/100", markdown)
    return int(m.group(1)) if m else None


def _check_consistency(markdown: str, audit: dict) -> list[str]:
    """Emit warnings for cross-section inconsistencies. Does not mutate markdown."""
    warnings: list[str] = []

    # Health score consistency across sections
    scores = _extract_health_scores(markdown)
    unique_scores = set(scores)
    if len(unique_scores) > 1:
        warnings.append(
            f"consistency: health score appears as multiple values {sorted(unique_scores)} — "
            "cover page and Executive Decision Page may be out of sync"
        )

    # PSI in body text vs comparison table (allow 5-point tolerance)
    table_psi = _extract_table_psi(markdown)
    if table_psi is not None:
        inline_psi = [
            int(m.group(1))
            for m in re.finditer(
                r"(?:scored?|PSI of|performance score of)\s+(\d+)",
                markdown,
                re.IGNORECASE,
            )
        ]
        for val in inline_psi:
            if abs(val - table_psi) > 5:
                warnings.append(
                    f"consistency: PSI body text ({val}) differs from comparison table "
                    f"({table_psi}) by more than 5 points — possible stale reference"
                )

    # 404 pages should not appear in meta description implementation specs
    four_oh_four_urls: set[str] = set(
        m.group(1)
        for m in re.finditer(r"404[^)]*?(/[^\s|,)\n]+)", markdown, re.IGNORECASE)
    )
    if four_oh_four_urls:
        meta_spec_urls: set[str] = set(
            m.group(1)
            for m in re.finditer(
                r"Add this meta description[^.]+?of\s+(/[^\s.\n]+)",
                markdown,
                re.IGNORECASE,
            )
        )
        for url in four_oh_four_urls & meta_spec_urls:
            warnings.append(
                f"consistency: {url} is flagged as 404 in issues but has a meta description "
                "spec — implementation spec should be removed"
            )

    return warnings


# ---------------------------------------------------------------------------
# Fix 4: Truncation artifacts
# ---------------------------------------------------------------------------


def _fix_truncation_artifacts(text: str) -> tuple[str, list[str]]:
    """Fix four-dot artifacts and flag suspected mid-word truncations."""
    warnings: list[str] = []

    # Four or more dots → three dots
    quad_dots = re.findall(r"\.{4,}", text)
    if quad_dots:
        text = re.sub(r"\.{4,}", "...", text)
        warnings.append(
            f"truncation: replaced {len(quad_dots)} instance(s) of '....' with '...'"
        )

    # Lines ending with "..." where the preceding word is very short (< 3 chars)
    for m in re.finditer(r"\b(\w{1,2})\.\.\.$", text, re.MULTILINE):
        context = text[max(0, m.start() - 20) : m.end()]
        warnings.append(f"truncation: possible mid-word cut near: {context!r}")

    # Broken parentheticals like "(e...."
    for m in re.finditer(r"\(e\.{3,}", text):
        context = text[max(0, m.start() - 10) : m.end() + 10]
        warnings.append(f"truncation: broken parenthetical near: {context!r}")

    return text, warnings


# ---------------------------------------------------------------------------
# Fix 5: Formatting hygiene
# ---------------------------------------------------------------------------


def _fix_formatting(text: str) -> tuple[str, list[str]]:
    """Collapse double spaces, remove empty table rows, drop duplicate lines."""
    warnings: list[str] = []

    # Double spaces → single space
    if "  " in text:
        text = re.sub(r"  +", " ", text)
        warnings.append("formatting: collapsed double spaces")

    # Empty table rows — lines consisting only of pipes and whitespace
    before = text
    text = re.sub(r"^\|(\s*\|)+\s*$", "", text, flags=re.MULTILINE)
    if text != before:
        warnings.append("formatting: removed empty table row(s)")

    # Duplicate consecutive non-empty lines
    lines = text.splitlines(keepends=True)
    deduped: list[str] = []
    prev_stripped: Optional[str] = None
    dup_count = 0
    for line in lines:
        stripped = line.rstrip("\n\r")
        if stripped and stripped == prev_stripped:
            dup_count += 1
        else:
            deduped.append(line)
            prev_stripped = stripped
    if dup_count:
        warnings.append(f"formatting: removed {dup_count} duplicate consecutive line(s)")
    text = "".join(deduped)

    return text, warnings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_report(markdown: str, audit: dict) -> tuple[str, list[str]]:
    """
    Scan and clean a rendered audit report before DOCX export.

    Applies deterministic fixes for phantom text, prompt leaks, truncation
    artifacts, and formatting hygiene. Emits warnings for cross-section
    inconsistencies that require human review.

    Args:
        markdown: Rendered audit markdown (after copy_edit_report).
        audit:    The SEO audit dict (used for consistency checks).

    Returns:
        (cleaned_markdown, warnings) where warnings is a list of human-readable
        strings describing every fix applied or issue flagged.
    """
    all_warnings: list[str] = []

    def _prose_fixes(chunk: str) -> str:
        chunk, w1 = _fix_phantom_text(chunk)
        chunk, w2 = _fix_prompt_leaks(chunk)
        chunk, w3 = _fix_truncation_artifacts(chunk)
        chunk, w4 = _fix_formatting(chunk)
        all_warnings.extend(w1 + w2 + w3 + w4)
        return chunk

    markdown = _apply_to_prose(markdown, _prose_fixes)

    # Cross-section consistency (read-only — warns, does not mutate)
    all_warnings.extend(_check_consistency(markdown, audit))

    return markdown, all_warnings
