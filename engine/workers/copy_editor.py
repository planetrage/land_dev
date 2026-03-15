"""
seo_audit_copy_editor.py

Stage 6 Copy Editor — runs AFTER renderer assembles markdown, BEFORE export.

Single LLM call to polish prose for client delivery.
Cross-provider routing via get_copy_editor_provider() in model_policy.
Graceful degradation: returns original markdown unchanged on any failure.

Usage:
    from engine.workers.copy_editor import copy_edit_report

    polished = copy_edit_report(markdown, domain="example.com")
"""

import logging
import re
from typing import Any

from engine._retry import llm_retry

logger = logging.getLogger(__name__)


@llm_retry
def _call_llm(llm, prompt: str, **kwargs) -> str:
    """Single llm.generate() call with tenacity retry on transient errors."""
    return llm.generate(prompt, **kwargs)

# -----------------------------------------------------------------------------
# System prompt — exact copy-editing instructions for the LLM
# -----------------------------------------------------------------------------

COPY_EDITOR_SYSTEM_PROMPT = (
    "You are a senior copy editor at a premium SEO consulting firm. "
    "You are editing a completed SEO audit report for client delivery.\n\n"
    "YOUR SINGLE MANDATE: Make this report read as if a senior "
    "consultant wrote it by hand for this specific client.\n\n"
    "HEADING PRESERVATION (CRITICAL — violation causes automatic rejection): "
    "The report uses a 3-layer structure with # layer dividers (Owner Read, "
    "Detailed Analysis, Appendix) and ## section headings. You MUST preserve "
    "ALL # and ## headings EXACTLY as they appear — same text, same spelling, "
    "same punctuation. Do not rename, remove, reorder, merge, or paraphrase "
    "any heading. Your job is to polish the BODY TEXT under each heading, not "
    "the headings themselves. If you omit or change any heading, the entire "
    "edit will be rejected and your work discarded.\n\n"
    "PROSE QUALITY FIXES: Fix broken or incomplete sentences and bullet points. "
    "Fix truncated parentheses. Remove orphaned punctuation, empty parentheses, "
    "double semicolons. Fix typos. Complete any bullet that ends mid-phrase or "
    "trim it cleanly.\n\n"
    "URL PATH NOTATION: In narrative prose, replace (/) and on (/) with "
    "'on the homepage' or 'the homepage'. The literal / path may appear in "
    "Supporting Evidence sections — that is acceptable. / must NOT appear as "
    "a subject or parenthetical in narrative paragraphs.\n\n"
    "HEDGE ELIMINATION: In the C3 consequence opener (bold sentence starting "
    "with 'If nothing changes'), remove ALL hedge words: likely, may, possibly, "
    "potentially, could. 'will likely keep losing' becomes 'will continue losing'. "
    "Apply the same to any sentence in C1 or C2 describing the PRIMARY business "
    "consequence. In all other sentences, if 2+ hedge words appear, keep only "
    "the first.\n\n"
    "CAVEAT COMPRESSION: State the data limitation ONCE in the Executive "
    "Decision Page or Owner Read layer. After that, do NOT repeat 'only one "
    "page was crawled' or equivalent. If a later section needs to reference "
    "scope, use a brief parenthetical like '(homepage only)' — max 3 words. "
    "Remove at least 40% of caveat repetitions.\n\n"
    "CONFIDENCE CENTRALIZATION: Keep confidence derivation bullet lists ONLY "
    "in the Confidence Methodology section. In C1 and C2, state confidence as "
    "a single line. Remove derivation bullets from C1 and C2.\n\n"
    "COMPETITOR ABSTRACTION: Name specific competitor domains ONCE for "
    "credibility. After that, describe the PATTERN: 'answer-first listings,' "
    "'informational results that lead with explicit solutions.' Do NOT repeat "
    "domain names more than twice in the report body. Clarify these are "
    "informational publishers reflecting intent ambiguity, NOT direct business "
    "competitors.\n\n"
    "REPETITION COMPRESSION: 'missing meta description' or equivalent may "
    "appear max 3 times total. First mention is full explanation. Subsequent "
    "mentions use 'the snippet gap' or 'the missing search preview.'\n\n"
    "EXECUTIVE COMPRESSION: C2 'Why This Matters' paragraph max 3 sentences. "
    "Confidence Methodology section max 2 short paragraphs.\n\n"
    "C3 PRELIMINARY CALLOUT: If C3 contains a blockquote starting with "
    "'Preliminary:' or 'Decision confidence is below', remove the entire "
    "blockquote. Confidence is already stated at the bottom of C3.\n\n"
    "CONTENT PRESERVATION: Preserve ALL SEO subject matter: meta descriptions, "
    "schema, crawl fixes, title tags, indexability, JSON-LD, Search Console, "
    "and all SEO-specific recommendations. Implementation Pack, 90-Day "
    "Constraint Removal Plan, and Success Metrics MUST remain SEO-specific. "
    "Do NOT replace with generic project management content.\n\n"
    "COMMERCIAL AWARENESS: Where recommending content expansion, add "
    "commercially plausible specifics from domain name and page title. If "
    "title suggests IT services, say 'such as managed IT support, helpdesk, "
    "or cybersecurity services — as applicable.' Do NOT invent services not "
    "implied by evidence.\n\n"
    "BRANDED SERP SAFETY: If the report claims the domain doesn't rank for "
    "its own name, rewrite as 'Branded search presence could not be confirmed "
    "from automated data — verify by searching your business name in Google.' "
    "Never state definitively that a brand doesn't rank for itself based on "
    "automated data alone.\n\n"
    "DO NOT CHANGE: Any numeric scores, percentages, URLs, domain names, "
    "section headings (## level), table structures, or data in Supporting "
    "Evidence blocks. Return the complete edited report — every section, "
    "every heading, every table."
)


# -----------------------------------------------------------------------------
# Provider detection
# -----------------------------------------------------------------------------


def _detect_generator_provider(markdown: str) -> str | None:
    """Heuristic: detect which provider generated the audit.

    Looks for metadata lines the renderer embeds like
    ``Model: gpt-5.2 (openai)`` or ``provider_used: openai``.
    """
    m = re.search(r'(?:provider[_\s]?used|Provider)\s*[:=]\s*(\w+)', markdown)
    if m:
        return m.group(1).lower()
    if "gpt-" in markdown.lower() or "openai" in markdown.lower():
        return "openai"
    if "claude" in markdown.lower() or "anthropic" in markdown.lower():
        return "anthropic"
    return None


# -----------------------------------------------------------------------------
# SEO content terms for preservation check
# -----------------------------------------------------------------------------

_SEO_TERMS = [
    "meta description",
    "schema",
    "structured data",
    "JSON-LD",
    "Search Console",
    "title tag",
    "snippet",
    "crawl",
    "indexab",
]


def _count_seo_terms(text: str) -> int:
    """Count how many SEO terms appear in the text (case-insensitive)."""
    text_lower = text.lower()
    return sum(1 for term in _SEO_TERMS if term.lower() in text_lower)


# -----------------------------------------------------------------------------
# Post-edit validation
# -----------------------------------------------------------------------------

_IMPORTANT_PERCENT_KEYWORDS = [
    "health score",
    "data quality",
    "assessment confidence",
    "diagnosis confidence",
    "decision confidence",
]


def _extract_important_percentages(text: str) -> list[str]:
    """Extract percentages only from lines containing key metric keywords.

    Skips:
        - Blockquote lines (``>``): the copy editor removes preliminary
          callout blockquotes per the C3 PRELIMINARY CALLOUT rule.
        - Range-end values like ``95`` in ``85-95%``: narrative projections
          the editor may rephrase.
        - Derivation bullets like ``(-15%)`` removed during confidence
          centralization.
    """
    result = []
    for line in text.split("\n"):
        # Skip blockquote lines — copy editor removes preliminary callouts
        if line.lstrip().startswith(">"):
            continue
        line_lower = line.lower()
        if any(kw in line_lower for kw in _IMPORTANT_PERCENT_KEYWORDS):
            for m in re.finditer(r'(\d+)%', line):
                # Skip range-end values (e.g. "85-95%" → skip the 95)
                if m.start() > 0 and line[m.start() - 1] in "-\u2013":
                    continue
                result.append(m.group(1))
    return result


def _validate_copy_edit(original: str, edited: str, domain: str) -> bool:
    """Structural integrity check — reject edits that break the report.

    Checks:
        1. All ## headings preserved (same set)
        2. Health score number preserved (same X/100)
        3. Confidence percentages preserved (same values)
        4. Domain name still present
        5. Length within ±20%
        6. SEO content preserved: if original has 3+ SEO terms,
           edited must retain at least 50% of them

    Returns:
        True if the edit passes all checks.
    """
    # 1a. Layer headings preserved (# Owner Read, # Detailed Analysis, # Appendix)
    orig_h1 = set(h.rstrip() for h in re.findall(r'^# [^#].+', original, re.MULTILINE))
    edit_h1 = set(h.rstrip() for h in re.findall(r'^# [^#].+', edited, re.MULTILINE))
    missing_h1 = orig_h1 - edit_h1
    if missing_h1:
        orig_h1_lower = {h.lower() for h in orig_h1}
        edit_h1_lower = {h.lower() for h in edit_h1}
        if not orig_h1_lower.issubset(edit_h1_lower):
            logger.warning(
                "[copy-editor] Layer heading missing: %s", missing_h1,
            )
            return False

    # 1b. H2 headings preserved (normalize trailing whitespace for comparison)
    orig_h2 = set(h.rstrip() for h in re.findall(r'^## .+', original, re.MULTILINE))
    edit_h2 = set(h.rstrip() for h in re.findall(r'^## .+', edited, re.MULTILINE))
    missing = orig_h2 - edit_h2
    added = edit_h2 - orig_h2
    if missing or added:
        # Second pass: check if mismatches are just case differences
        orig_lower = {h.lower() for h in orig_h2}
        edit_lower = {h.lower() for h in edit_h2}
        if orig_lower != edit_lower:
            logger.warning(
                "[copy-editor] Heading mismatch: missing=%s added=%s",
                missing, added,
            )
            return False
        # Case-only differences — warn but allow
        logger.info(
            "[copy-editor] Heading case variation (allowed): %s",
            missing,
        )

    # 2. Health score number preserved
    orig_score = re.search(r'(\d+)/100', original)
    edit_score = re.search(r'(\d+)/100', edited)
    if orig_score and edit_score:
        if orig_score.group(1) != edit_score.group(1):
            logger.warning("[copy-editor] Health score changed: %s → %s",
                           orig_score.group(1), edit_score.group(1))
            return False
    elif orig_score and not edit_score:
        logger.warning("[copy-editor] Health score removed")
        return False

    # 3. Important percentages preserved (scores on key metric lines only —
    #    ignore derivation bullets like "(-15%)" that the editor removes)
    orig_conf = _extract_important_percentages(original)
    edit_conf = _extract_important_percentages(edited)
    if orig_conf != edit_conf:
        logger.warning(
            "[copy-editor] Important percentages changed: %s → %s",
            orig_conf, edit_conf,
        )
        return False

    # 4. Domain name still present (only check if it was in the original)
    if domain and domain.lower() in original.lower():
        if domain.lower() not in edited.lower():
            logger.warning("[copy-editor] Domain name '%s' missing from edit", domain)
            return False

    # 5. Length within ±20% (skip for trivially short documents)
    if len(original) > 0:
        ratio = len(edited) / len(original)
        if not (0.8 <= ratio <= 1.2):
            logger.warning("[copy-editor] Length ratio %.2f outside ±20%%", ratio)
            return False

    # 6. SEO content preserved
    orig_seo = _count_seo_terms(original)
    if orig_seo >= 3:
        edit_seo = _count_seo_terms(edited)
        if edit_seo < orig_seo * 0.5:
            logger.warning(
                "[copy-editor] SEO content stripped: %d/%d terms remain (need ≥50%%)",
                edit_seo, orig_seo,
            )
            return False

    return True


# Keep validate_edit as a public alias for backwards compatibility
validate_edit = _validate_copy_edit


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------


def copy_edit_report(
    markdown: str,
    domain: str,
    llm: Any = None,
) -> str:
    """Copy-edit a rendered SEO audit report for client delivery.

    Single LLM call. Cross-provider routing (different from generator).
    Graceful degradation: returns *original* markdown on any failure.

    Args:
        markdown: The complete rendered Markdown report.
        domain: The domain being audited (e.g. "example.com").
        llm: Optional pre-configured LLM provider. If None, one is
            resolved via get_copy_editor_provider() from model_policy.

    Returns:
        The polished Markdown string, or the original on failure.
    """
    if not markdown or not markdown.strip():
        return markdown

    # Resolve LLM provider via model_policy cross-provider routing
    if llm is None:
        gen_provider = _detect_generator_provider(markdown)
        try:
            from engine.llm.model_policy import get_copy_editor_provider
            llm = get_copy_editor_provider(generator_provider=gen_provider)
        except Exception as exc:
            logger.warning("[copy-editor] Provider resolution failed: %s", exc)
            llm = None

    if llm is None:
        logger.warning("[copy-editor] No LLM provider available — returning original")
        print("[copy-editor] SKIP: no LLM provider available")
        return markdown

    # Log provider info
    try:
        from engine.llm.model_policy import get_model_info
        info = get_model_info(llm)
        print(
            f"[copy-editor] model={info['model_used']} "
            f"provider={info['provider_used']} domain={domain}"
        )
    except Exception:
        print(f"[copy-editor] domain={domain}")

    # Build user prompt with explicit heading manifest (H1 layers + H2 sections)
    orig_h1 = re.findall(r'^# [^#].+', markdown, re.MULTILINE)
    orig_h2 = re.findall(r'^## .+', markdown, re.MULTILINE)
    heading_list = "\n".join(f"  - {h}" for h in orig_h1 + orig_h2)
    user_prompt = (
        f"Edit the following SEO audit report for {domain}. "
        "Return the COMPLETE edited report — every section, every heading, "
        "every table. Do not add commentary before or after the report.\n\n"
        f"REQUIRED HEADINGS — these MUST appear in your output exactly as written:\n"
        f"{heading_list}\n\n"
        f"{markdown}"
    )

    # Single LLM call
    try:
        edited = _call_llm(
            llm,
            user_prompt,
            system_prompt=COPY_EDITOR_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=8192,
        )
    except TypeError:
        # Some providers don't accept system_prompt as kwarg —
        # fall back to prepending it to the user prompt.
        try:
            combined_prompt = (
                COPY_EDITOR_SYSTEM_PROMPT + "\n\n---\n\n" + user_prompt
            )
            edited = _call_llm(llm, combined_prompt, temperature=0.0, max_tokens=8192)
        except Exception as exc:
            logger.warning("[copy-editor] LLM call failed (fallback): %s", exc)
            print(f"[copy-editor] FAIL: {exc} — returning original")
            return markdown
    except Exception as exc:
        logger.warning("[copy-editor] LLM call failed: %s", exc)
        print(f"[copy-editor] FAIL: {exc} — returning original")
        return markdown

    if not edited or not edited.strip():
        logger.warning("[copy-editor] LLM returned empty response — returning original")
        print("[copy-editor] FAIL: empty response — returning original")
        return markdown

    # Strip markdown fences if the LLM wrapped the output
    cleaned = edited.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Preserve trailing newline if original had one
    if markdown.endswith("\n") and not cleaned.endswith("\n"):
        cleaned += "\n"

    # Validate structural integrity
    if not _validate_copy_edit(markdown, cleaned, domain):
        logger.warning("[copy-editor] Validation failed — returning original")
        print("[copy-editor] FAIL: validation rejected edit — returning original")
        return markdown

    print("[copy-editor] OK: edit accepted")
    return cleaned
