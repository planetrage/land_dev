"""Text sanitization for DOCX output.

Three-stage pipeline applied to EVERY string before it enters python-docx:
1. Explicit emoji -> text label replacements
2. Punctuation normalization (smart quotes, dashes)
3. Catch-all emoji strip for anything missed
"""
import re
import unicodedata


EMOJI_REPLACEMENTS = {
    "\U0001F7E2": "PASS",            # 🟢
    "\U0001F534": "HIGH PRIORITY",   # 🔴
    "\U0001F7E1": "MEDIUM PRIORITY", # 🟡
    "\U0001F7E0": "ELEVATED",        # 🟠
    "\u2713": "Yes",                 # ✓
    "\u2717": "No",                  # ✗
    "\u2714": "Yes",                 # ✔
    "\u2718": "No",                  # ✘
    "\u26A0\uFE0F": "WARNING",       # ⚠️
    "\u26A0": "WARNING",             # ⚠
    "\U0001F680": "",                # 🚀
    "\U0001F4C5": "",                # 📅
    "\U0001F4C6": "",                # 📆
    "\U0001F4CB": "",                # 📋
    "\U0001F3AF": "",                # 🎯
    "\U0001F512": "",                # 🔒
    "\U0001F4A1": "",                # 💡
    "\U0001F4CA": "",                # 📊
    "\U0001F3C6": "",                # 🏆
}

PUNCTUATION_REPLACEMENTS = {
    "\u2014": " - ",   # em-dash
    "\u2013": " - ",   # en-dash
    "\u2018": "'",     # left single smart quote
    "\u2019": "'",     # right single smart quote
    "\u201C": '"',     # left double smart quote
    "\u201D": '"',     # right double smart quote
    "\u2026": "...",   # ellipsis
    "\u00A0": " ",     # non-breaking space
    "\u200B": "",      # zero-width space
    "\u200E": "",      # LTR mark
    "\u200F": "",      # RTL mark
    "\uFEFF": "",      # BOM
}

_INVISIBLE_REPLACEMENTS = {
    "\u00AD": "",       # soft hyphen
    "\u2011": "-",      # non-breaking hyphen -> ASCII hyphen
    "\u2010": "-",      # hyphen -> ASCII hyphen
    "\uFFFD": "",       # replacement character (formatc-llc.com bug)
    "\uFFFC": "",       # object replacement character
    "\u200C": "",       # zero-width non-joiner
    "\u200D": "",       # zero-width joiner
    "\u2060": "",       # word joiner
}


def _strip_control_chars(text: str) -> str:
    """Remove control characters, zero-width chars, and private-use chars.

    Keeps newline, carriage return, and tab.  Strips everything in Unicode
    categories Cc (control), Cf (format), Co (private use), Cs (surrogate).
    """
    result = []
    for char in text:
        cat = unicodedata.category(char)
        if cat.startswith("C") and char not in ("\n", "\r", "\t"):
            continue
        result.append(char)
    return "".join(result)


_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def sanitize_for_docx(text: str) -> str:
    """Sanitize text for DOCX output.

    Three-stage pipeline:
    1. Explicit emoji -> text label replacements
    2. Punctuation normalization (smart quotes, dashes)
    3. Catch-all emoji strip for anything missed

    Called on EVERY string before it enters python-docx.
    """
    if not text:
        return text

    for emoji, replacement in EMOJI_REPLACEMENTS.items():
        text = text.replace(emoji, replacement)

    for char, replacement in PUNCTUATION_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    for char, replacement in _INVISIBLE_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    text = _EMOJI_PATTERN.sub("", text)

    # Strip remaining control characters (catches anything missed above)
    text = _strip_control_chars(text)

    # Collapse double spaces from removals
    text = re.sub(r"  +", " ", text)

    # Strip leading/trailing whitespace left by removals
    text = text.strip()

    return text
