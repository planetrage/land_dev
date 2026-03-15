"""
truncator.py

Universal text truncation for the land_dev engine.

One function. One behaviour. Use this everywhere.
"""

import re

# Trailing conjunctions and prepositions that are meaningless alone at the end
# of a truncated string.
_TRAILING_NOISE = re.compile(
    r"\s+(and|or|but|the|a|an|of|to|for|in|on|with|at|by|from|that|which|is|was)\s*$",
    re.IGNORECASE,
)

# Trailing punctuation fragments that look broken after a cut
_TRAILING_PUNCT = re.compile(r"[,;:]\s*$")


def smart_truncate(
    text: str,
    max_chars: int,
    *,
    strategy: str = "sentence",
) -> str:
    """Universal truncation that NEVER cuts mid-word.

    Strategies (applied in order, falling through to the next if no boundary found):
      - "sentence": cut at the last sentence boundary (. ! ?) before the limit
      - "clause":   cut at the last clause boundary (, ; :) before the limit
      - "word":     cut at the last word boundary (space) before the limit

    The strategy argument sets the *starting* strategy; all strategies fall
    through to the next one before resorting to a hard cut.

    Post-processing (applied after any cut):
      - Strip trailing conjunctions / prepositions (and, or, but, the, …)
      - Strip trailing punctuation fragments (, ; :)
      - Strip trailing whitespace
      - Append "..." only when text was actually truncated
      - Never produce "...." or ",..."

    Returns:
      The (possibly truncated) string. Empty input → empty string.
    """
    # Validate strategy eagerly so callers catch typos even when text fits.
    strategies = _strategy_order(strategy)

    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text

    window = text[:max_chars]

    for strat in strategies:
        result = _try_cut(window, strat, max_chars)
        if result is not None:
            return _finalise(result, text)

    # Hard cut (only reached when there are no spaces — e.g. a single huge token)
    return text[: max_chars - 3] + "..."


# --------------------------------------------------------------------------- #
# Internal helpers                                                             #
# --------------------------------------------------------------------------- #

def _strategy_order(start: str) -> list:
    """Return the fallthrough chain beginning at *start*."""
    order = ["sentence", "clause", "word"]
    if start not in order:
        raise ValueError(f"Unknown strategy {start!r}. Choose: sentence, clause, word")
    idx = order.index(start)
    return order[idx:]


def _try_cut(window: str, strategy: str, max_chars: int) -> "str | None":
    """Attempt to find a cut point for *strategy*.  Returns None if not found."""
    min_pos = max_chars // 4  # require at least 25 % of the text to be kept

    if strategy == "sentence":
        # Look for the rightmost sentence-ending character followed by space or EOS
        for pattern in (r"[.!?]\s", r"[.!?]$"):
            match = None
            for m in re.finditer(pattern, window):
                match = m
            if match:
                end = match.end() if window[match.start() + 1 : match.start() + 2].strip() == "" else match.start() + 1
                # For "X. Y" the boundary is after the "."; we include the "."
                pos = match.start() + 1
                if pos >= min_pos:
                    return window[:pos].rstrip()
        return None

    if strategy == "clause":
        last = -1
        for i, ch in enumerate(window):
            if ch in ",;:":
                last = i
        if last >= min_pos:
            return window[:last].rstrip()
        return None

    if strategy == "word":
        last_space = window.rfind(" ")
        if last_space >= min_pos:
            return window[:last_space].rstrip()
        return None

    return None  # pragma: no cover


def _finalise(cut: str, original: str) -> str:
    """Apply post-processing and conditionally append '...'."""
    cut = cut.rstrip()

    # Strip trailing noise words (only if we're going to add ellipsis)
    cut = _TRAILING_NOISE.sub("", cut).rstrip()
    cut = _TRAILING_PUNCT.sub("", cut).rstrip()

    # Guard: never produce empty string from a non-empty input
    if not cut:
        return original[: max(3, len(original) // 2)] + "..."

    # Determine whether we actually truncated
    if cut == original.rstrip():
        return cut

    # Avoid double/triple dots: "end." + "..." → "end..."
    if cut.endswith("..."):
        return cut
    if cut.endswith(".."):
        return cut + "."
    if cut.endswith(".") or cut.endswith("!") or cut.endswith("?"):
        # Already ends with sentence punctuation — no ellipsis needed
        return cut

    return cut + "..."
