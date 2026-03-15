"""DOCX renderer for SEO audit reports.

Reads a rendered markdown audit file and converts it into a branded Word
document suitable for paid client delivery.  The markdown is the source
of truth -- this module never re-runs the pipeline or accesses audit JSON.

Usage:
    python -m engine.workers.renderer_docx <markdown_path> [output_path]
"""
import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml, OxmlElement

from engine.workers.audit_sanitizer import sanitize_for_docx


# ---------------------------------------------------------------------------
# Brand colours
# ---------------------------------------------------------------------------
_BLUE = RGBColor(0x2E, 0x75, 0xB6)
_NAVY = RGBColor(0x1A, 0x36, 0x5D)
_DARK = RGBColor(0x1A, 0x1A, 0x1A)
_DARK_GRAY = RGBColor(0x2D, 0x37, 0x48)
_GRAY = RGBColor(0x66, 0x66, 0x66)
_LIGHT_GRAY = RGBColor(0x99, 0x99, 0x99)
_MID_GRAY = RGBColor(0x33, 0x33, 0x33)

# Score-band colours (text)
_GREEN = RGBColor(0x27, 0xAE, 0x60)
_YELLOW_DARK = RGBColor(0xF3, 0x9C, 0x12)
_ORANGE = RGBColor(0xE6, 0x7E, 0x22)
_RED = RGBColor(0xC0, 0x39, 0x2B)

# Score-band cell backgrounds (hex strings for XML shading)
_GREEN_BG = "C6EFCE"
_YELLOW_BG = "FFEB9C"
_ORANGE_BG = "FFE0B2"
_RED_BG = "FFC7CE"

# Severity column badge backgrounds
_SEVERITY_COLORS = {
    "high": _RED_BG,
    "medium": _ORANGE_BG,
    "low": _YELLOW_BG,
}


def _score_band_color(score: int) -> RGBColor:
    """Return the text color for a health score value."""
    if score > 80:
        return _GREEN
    if score >= 60:
        return _YELLOW_DARK
    if score >= 40:
        return _ORANGE
    return _RED


def _score_band_bg(score: int) -> str:
    """Return hex background color string for a score value."""
    if score > 80:
        return _GREEN_BG
    if score >= 60:
        return _YELLOW_BG
    if score >= 40:
        return _ORANGE_BG
    return _RED_BG


# ===================================================================
# Markdown parser
# ===================================================================

_HEALTH_RE = re.compile(
    r"\*\*(?:Overall|Provisional Structural)?\s*Health Score:.*?(\d+)/100"
    r"(?:\s*\(([^)]+)\))?\*\*",
)

_RADAR_LINE_RE = re.compile(r"^\s*(\w[\w\s]*?)\s+[█]+\s+(\d+)/100\s*$")
_RADAR_OVERALL_RE = re.compile(r"^\s*Overall:\s*(\d+)/100\s*$")

_BOLD_LINE_RE = re.compile(r"^\*\*(.+?)\*\*\s*$")

_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")

_NUMBERED_RE = re.compile(r"^(\d+)\.\s+(.+)")

_SCREENSHOT_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")

_BLOCKQUOTE_RE = re.compile(r"^>\s?(.*)")

_ITALIC_LINE_RE = re.compile(r"^_(.+?)_\s*$")


def _parse_radar_block(code_lines: list):
    """Attempt to parse a fenced code block as radar data.

    Returns {"dimensions": [(name, score), ...], "overall": int|None}
    or None if lines don't match the radar pattern.
    """
    dimensions = []
    overall = None

    for line in code_lines:
        if not line.strip():
            continue
        m_dim = _RADAR_LINE_RE.match(line)
        if m_dim:
            dimensions.append((m_dim.group(1).strip(), int(m_dim.group(2))))
            continue
        m_ov = _RADAR_OVERALL_RE.match(line)
        if m_ov:
            overall = int(m_ov.group(1))
            continue
        # Unrecognized non-blank line → not a radar block
        return None

    if not dimensions:
        return None
    return {"dimensions": dimensions, "overall": overall}


def parse_markdown(md_text: str) -> list:
    """Parse rendered markdown into structured section dicts.

    Returns a list of dicts, each with a ``type`` key and type-specific
    payload keys (``text``, ``headers``, ``rows``, ``score``, etc.).
    """
    lines = md_text.split("\n")
    sections: list = []
    i = 0
    in_c3 = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines and horizontal rules
        if not stripped or stripped == "---":
            i += 1
            continue

        # Page break marker from dashboard renderer
        if stripped == "<!-- page-break -->":
            sections.append({"type": "page_break"})
            i += 1
            continue

        # Fenced code block (``` ... ```)
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1  # skip closing ```

            radar = _parse_radar_block(code_lines)
            if radar is not None:
                sections.append({
                    "type": "radar",
                    "dimensions": radar["dimensions"],
                    "overall": radar["overall"],
                })
            else:
                sections.append({
                    "type": "code_block",
                    "lang": lang,
                    "lines": code_lines,
                })
            continue

        # Headings
        if stripped.startswith("# ") and not stripped.startswith("## "):
            text = stripped[2:].strip()
            if "decision layer" in text.lower() and "c3" in text.lower():
                in_c3 = True
            else:
                in_c3 = False
            sections.append({"type": "h1", "text": text})
            i += 1
            continue

        if stripped.startswith("### "):
            sections.append({"type": "h3", "text": stripped[4:].strip()})
            i += 1
            continue

        if stripped.startswith("## "):
            text = stripped[3:].strip()
            if "decision layer" in text.lower() and "c3" in text.lower():
                in_c3 = True
            else:
                in_c3 = False
            sections.append({"type": "h2", "text": text})
            i += 1
            continue

        # Health score line
        m_health = _HEALTH_RE.search(stripped)
        if m_health:
            score = int(m_health.group(1))
            qualifier = m_health.group(2) or ""
            sections.append({
                "type": "health_score",
                "score": score,
                "qualifier": qualifier.strip(),
            })
            i += 1
            continue

        # Table block
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            headers, rows = _parse_table_block(table_lines)
            if headers:
                sections.append({
                    "type": "table",
                    "headers": headers,
                    "rows": rows,
                })
            continue

        # Screenshot image  ![alt](path)
        m_shot = _SCREENSHOT_RE.match(stripped)
        if m_shot:
            sections.append({
                "type": "screenshot",
                "alt": m_shot.group(1),
                "path": m_shot.group(2),
            })
            i += 1
            continue

        # Blockquote
        m_bq = _BLOCKQUOTE_RE.match(stripped)
        if m_bq:
            bq_parts = [m_bq.group(1)]
            i += 1
            while i < len(lines):
                m2 = _BLOCKQUOTE_RE.match(lines[i].strip())
                if m2:
                    bq_parts.append(m2.group(1))
                    i += 1
                else:
                    break
            sections.append({"type": "blockquote", "text": " ".join(bq_parts)})
            continue

        # Bullet
        if stripped.startswith("- ") or stripped.startswith("* "):
            bullet_text = stripped[2:]
            # Gather continuation lines (indented)
            i += 1
            while i < len(lines) and lines[i].startswith("  ") and not lines[i].strip().startswith("- "):
                bullet_text += " " + lines[i].strip()
                i += 1
            sections.append({"type": "bullet", "text": bullet_text})
            continue

        # Numbered item
        m_num = _NUMBERED_RE.match(stripped)
        if m_num:
            num = int(m_num.group(1))
            item_text = m_num.group(2)
            # Gather continuation lines
            i += 1
            while i < len(lines) and lines[i].startswith("   ") and not _NUMBERED_RE.match(lines[i].strip()):
                cont = lines[i].strip()
                if cont.startswith("- "):
                    # Sub-bullet under numbered item: inline it
                    item_text += "\n" + cont
                else:
                    item_text += " " + cont
                i += 1
            sections.append({
                "type": "numbered",
                "text": item_text,
                "number": num,
            })
            continue

        # Italic standalone line (_text_)
        m_ital = _ITALIC_LINE_RE.match(stripped)
        if m_ital:
            sections.append({"type": "italic_line", "text": m_ital.group(1)})
            i += 1
            continue

        # Bold standalone line  **text**
        m_bold = _BOLD_LINE_RE.match(stripped)
        if m_bold:
            bold_text = m_bold.group(1)
            # C3 callout detection
            if in_c3 and bold_text.lower().startswith("if nothing changes"):
                sections.append({"type": "c3_callout", "text": bold_text})
            else:
                sections.append({"type": "bold_line", "text": bold_text})
            i += 1
            continue

        # Paragraph (default)
        sections.append({"type": "paragraph", "text": stripped})
        i += 1

    return sections


def _parse_table_block(table_lines: list):
    """Parse a markdown table into headers and rows."""
    if len(table_lines) < 2:
        return [], []

    def _split_row(line: str) -> list:
        cells = line.strip().strip("|").split("|")
        return [c.strip() for c in cells]

    headers = _split_row(table_lines[0])
    rows = []
    for tl in table_lines[1:]:
        if _TABLE_SEP_RE.match(tl):
            continue
        rows.append(_split_row(tl))
    return headers, rows


# ===================================================================
# Inline formatting parser
# ===================================================================

_INLINE_RE = re.compile(r"(\*\*(.+?)\*\*|\*(.+?)\*)")


def _parse_inline(text: str) -> list:
    """Parse inline bold/italic markdown into (text, bold, italic) tuples."""
    parts = []
    last_end = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > last_end:
            parts.append((text[last_end:m.start()], False, False))
        if m.group(2):  # bold
            parts.append((m.group(2), True, False))
        elif m.group(3):  # italic
            parts.append((m.group(3), False, True))
        last_end = m.end()
    if last_end < len(text):
        parts.append((text[last_end:], False, False))
    if not parts:
        parts.append((text, False, False))
    return parts


# ===================================================================
# Style setup
# ===================================================================

def _setup_styles(doc: Document):
    """Configure professional document styles."""
    from docx.shared import Pt as _Pt

    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)
    font.color.rgb = _DARK

    para = style.paragraph_format
    para.space_after = Pt(6)
    para.line_spacing = 1.15

    h1 = doc.styles["Heading 1"]
    h1.font.name = "Calibri"
    h1.font.size = Pt(18)
    h1.font.bold = True
    h1.font.color.rgb = _NAVY
    h1.paragraph_format.space_before = Pt(18)
    h1.paragraph_format.space_after = Pt(12)

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Calibri"
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = _DARK_GRAY
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(8)

    h3 = doc.styles["Heading 3"]
    h3.font.name = "Calibri"
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.color.rgb = _MID_GRAY
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(6)

    # List Bullet — ensure font matches body text
    list_bullet = doc.styles["List Bullet"]
    list_bullet.font.name = "Calibri"
    list_bullet.font.size = Pt(11)
    list_bullet.font.color.rgb = _DARK
    list_bullet.paragraph_format.space_after = Pt(4)


def _patch_bullet_numbering(doc: Document):
    """Patch bullet numbering to use Calibri for PDF compatibility.

    The default python-docx numbering definitions use Symbol font for
    bullet characters.  Many PDF converters lack Symbol, causing blank
    squares.  This rewrites every bullet-level definition to use Calibri
    with U+2022 (standard bullet).
    """
    try:
        numbering_elm = doc.part.numbering_part.element
    except Exception:
        return  # no numbering part = no list paragraphs were added

    for abstractNum in numbering_elm.findall(qn("w:abstractNum")):
        for lvl in abstractNum.findall(qn("w:lvl")):
            numFmt = lvl.find(qn("w:numFmt"))
            if numFmt is not None and numFmt.get(qn("w:val")) == "bullet":
                # Swap bullet character to standard Unicode bullet
                lvlText = lvl.find(qn("w:lvlText"))
                if lvlText is not None:
                    lvlText.set(qn("w:val"), "\u2022")

                # Swap font from Symbol/Wingdings to Arial
                rPr = lvl.find(qn("w:rPr"))
                if rPr is None:
                    rPr = OxmlElement("w:rPr")
                    lvl.append(rPr)

                rFonts = rPr.find(qn("w:rFonts"))
                if rFonts is None:
                    rFonts = OxmlElement("w:rFonts")
                    rPr.append(rFonts)

                rFonts.set(qn("w:ascii"), "Calibri")
                rFonts.set(qn("w:hAnsi"), "Calibri")
                rFonts.set(qn("w:hint"), "default")


# ===================================================================
# Domain string normalization
# ===================================================================


def _normalize_domain(domain: str) -> str:
    """Ensure hyphens in domain names are standard ASCII hyphens.

    GPT and other upstream tools sometimes emit non-breaking hyphens,
    hyphen-minus look-alikes, or replacement characters.  Normalize
    them all to plain ``-`` (U+002D).
    """
    return (
        domain
        .replace("\u2011", "-")   # non-breaking hyphen
        .replace("\u2010", "-")   # hyphen
        .replace("\u2012", "-")   # figure dash
        .replace("\u2013", "-")   # en-dash
        .replace("\uFFFD", "-")   # replacement character
    )


# ===================================================================
# Cover page
# ===================================================================

def _add_cover_health_badge(doc: Document, score: int):
    """Large color-coded health score badge for the cover page."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT

    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "4320")  # 3 inches in twips
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    cell = table.rows[0].cells[0]
    bg_hex = _score_band_bg(score)
    shading = parse_xml(
        f'<w:shd {nsdecls("w")} w:fill="{bg_hex}" w:val="clear"/>'
    )
    cell._tc.get_or_add_tcPr().append(shading)
    _set_cell_borders(cell, color=bg_hex, sz="4")

    if cell.paragraphs:
        cell.paragraphs[0].clear()

    p = cell.paragraphs[0] if cell.paragraphs else cell.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    run_label = p.add_run("HEALTH SCORE")
    run_label.font.size = Pt(9)
    run_label.font.bold = True
    run_label.font.color.rgb = _DARK

    p2 = cell.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(8)
    run_score = p2.add_run(str(score))
    run_score.font.size = Pt(36)
    run_score.font.bold = True
    run_score.font.color.rgb = _score_band_color(score)
    run_suffix = p2.add_run(" / 100")
    run_suffix.font.size = Pt(14)
    run_suffix.font.color.rgb = _GRAY


def _add_cover_page(
    doc: Document, domain: str, date_str: str,
    health_score: int = None, logo_path: str = None,
):
    """Cover page with domain as hero element and optional health badge."""
    # Brand mark / logo — pushed down with large top whitespace
    if logo_path and Path(logo_path).exists():
        p_spacer = doc.add_paragraph()
        p_spacer.paragraph_format.space_before = Pt(200)
        p_spacer.paragraph_format.space_after = Pt(0)
        doc.add_picture(logo_path, width=Inches(2.0))
        last_para = doc.paragraphs[-1]
        last_para.paragraph_format.space_after = Pt(8)
        last_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    else:
        p_brand = doc.add_paragraph()
        p_brand.paragraph_format.space_before = Pt(250)
        p_brand.paragraph_format.space_after = Pt(8)
        p_brand.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p_brand.add_run("NOCODELABS")
        run.font.size = Pt(14)
        run.font.color.rgb = _GRAY
        run.font.bold = False

    # Report type
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_sub.paragraph_format.space_after = Pt(8)
    run = p_sub.add_run("SEO Structural Diagnostic")
    run.font.size = Pt(20)
    run.font.bold = True
    run.font.color.rgb = _DARK

    # Domain hero — largest element on the page
    p_domain = doc.add_paragraph()
    p_domain.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_domain.paragraph_format.space_after = Pt(16)
    run = p_domain.add_run(sanitize_for_docx(_normalize_domain(domain)))
    run.font.size = Pt(34)
    run.font.bold = True
    run.font.color.rgb = _DARK

    # Thin blue divider
    p_div = doc.add_paragraph()
    p_div.paragraph_format.space_after = Pt(24)
    pPr = p_div._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="1" w:color="2E75B6"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)

    # Tagline
    p_tag = doc.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_tag.paragraph_format.space_after = Pt(6)
    run = p_tag.add_run("Constraint-Based Growth Analysis")
    run.font.size = Pt(14)
    run.font.color.rgb = _GRAY

    # Date
    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_date.paragraph_format.space_after = Pt(6)
    run = p_date.add_run(sanitize_for_docx(date_str))
    run.font.size = Pt(12)
    run.font.color.rgb = _LIGHT_GRAY

    # Health score badge
    if health_score is not None:
        _add_cover_health_badge(doc, health_score)

    # Prepared by
    p_prep = doc.add_paragraph()
    p_prep.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_prep.paragraph_format.space_before = Pt(6)
    p_prep.paragraph_format.space_after = Pt(4)
    run = p_prep.add_run("Prepared by NoCodeLabs | nocodelabs.io")
    run.font.size = Pt(10)
    run.font.color.rgb = _GRAY

    # Confidential
    p_conf = doc.add_paragraph()
    p_conf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_conf.paragraph_format.space_before = Pt(0)
    run = p_conf.add_run(sanitize_for_docx(
        f"Confidential \u2014 Prepared exclusively for {_normalize_domain(domain)}"
    ))
    run.font.size = Pt(9)
    run.font.color.rgb = _LIGHT_GRAY

    # Page break
    doc.add_page_break()


# ===================================================================
# Table of Contents
# ===================================================================

def _add_table_of_contents(doc: Document, sections: list):
    """Insert a programmatic Table of Contents built from parsed markdown headings.

    Extracts H1 and H2 headings from the parsed sections and renders
    them as a styled list.  H1 entries are bold, H2 entries are indented.
    The report title line (``SEO Audit Report: ...``) is skipped.
    """
    doc.add_heading("Table of Contents", level=1)

    # Collect H1/H2 headings from parsed sections
    entries: list = []
    for sec in sections:
        if sec["type"] == "h1":
            text = sec["text"]
            # Skip the report title (already on cover page)
            if text.lower().startswith("seo audit report:"):
                continue
            entries.append((1, text))
        elif sec["type"] == "h2":
            entries.append((2, sec["text"]))

    if not entries:
        # Fallback — nothing to list
        p = doc.add_paragraph()
        run = p.add_run("No sections detected.")
        run.font.size = Pt(10)
        run.font.color.rgb = _LIGHT_GRAY
        run.font.italic = True
        doc.add_page_break()
        return

    for level, text in entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)

        if level == 1:
            # Top-level section — bold, no indent
            p.paragraph_format.left_indent = Inches(0)
            p.paragraph_format.space_before = Pt(8)
            run = p.add_run(sanitize_for_docx(text))
            run.font.size = Pt(11)
            run.font.bold = True
            run.font.color.rgb = _NAVY
        else:
            # Sub-section — indented, normal weight
            p.paragraph_format.left_indent = Inches(0.3)
            run = p.add_run(sanitize_for_docx(text))
            run.font.size = Pt(10)
            run.font.color.rgb = _DARK_GRAY

    doc.add_page_break()


# ===================================================================
# Health score card
# ===================================================================

def _set_cell_borders(cell, color: str = "2E75B6", sz: str = "8"):
    """Apply uniform borders to a table cell."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def _add_health_score_card(doc: Document, score: int, qualifier: str = ""):
    """Centered boxed card with large score number."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Constrain width to ~5 inches
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "7200")  # 5 inches in twips
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    cell = table.rows[0].cells[0]

    # Light blue background
    shading = parse_xml(
        f'<w:shd {nsdecls("w")} w:fill="F0F6FA" w:val="clear"/>'
    )
    cell._tc.get_or_add_tcPr().append(shading)
    _set_cell_borders(cell)

    # Remove default empty paragraph
    if cell.paragraphs:
        cell.paragraphs[0].clear()

    # Label
    p_label = cell.paragraphs[0] if cell.paragraphs else cell.add_paragraph()
    p_label.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_label.paragraph_format.space_before = Pt(12)
    p_label.paragraph_format.space_after = Pt(4)
    run = p_label.add_run("STRUCTURAL HEALTH SCORE")
    run.font.size = Pt(10)
    run.font.bold = True
    run.font.color.rgb = _BLUE

    # Score number
    p_score = cell.add_paragraph()
    p_score.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_score.paragraph_format.space_before = Pt(4)
    p_score.paragraph_format.space_after = Pt(4)
    run_num = p_score.add_run(str(score))
    run_num.font.size = Pt(28)
    run_num.font.bold = True
    run_num.font.color.rgb = _DARK
    run_of100 = p_score.add_run(" / 100")
    run_of100.font.size = Pt(14)
    run_of100.font.color.rgb = _GRAY

    # Qualifier
    if qualifier:
        p_qual = cell.add_paragraph()
        p_qual.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_qual.paragraph_format.space_before = Pt(2)
        p_qual.paragraph_format.space_after = Pt(12)
        run_q = p_qual.add_run(sanitize_for_docx(qualifier))
        run_q.font.size = Pt(9)
        run_q.font.italic = True
        run_q.font.color.rgb = _LIGHT_GRAY

    # Spacing after card
    doc.add_paragraph()


# ===================================================================
# C3 consequence callout
# ===================================================================

def _add_consequence_callout(doc: Document, text: str):
    """C3 opening sentence with left blue accent border."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(24)
    p.paragraph_format.space_after = Pt(24)
    p.paragraph_format.left_indent = Inches(0.3)

    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="20" w:space="12" w:color="2E75B6"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)

    run = p.add_run(sanitize_for_docx(text))
    run.font.size = Pt(12.5)
    run.font.bold = True
    run.font.color.rgb = _DARK


# ===================================================================
# Table rendering
# ===================================================================

def _add_table(doc: Document, headers: list, rows: list):
    """Render a markdown table as a styled Word table."""
    col_count = len(headers)
    row_count = len(rows) + 1  # +1 for header
    table = doc.add_table(rows=row_count, cols=col_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Detect severity column for colored badges
    severity_col = None
    for ci, h in enumerate(headers):
        if h.strip().lower() == "severity":
            severity_col = ci
            break

    # Header row
    for ci, header in enumerate(headers):
        cell = table.rows[0].cells[ci]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(sanitize_for_docx(header))
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        # Header background — softer blue
        shading = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="4A90C4" w:val="clear"/>'
        )
        cell._tc.get_or_add_tcPr().append(shading)

    # Data rows
    for ri, row_data in enumerate(rows):
        default_bg = "FFFFFF" if ri % 2 == 0 else "F9F9F9"
        for ci in range(col_count):
            cell = table.rows[ri + 1].cells[ci]
            cell_text = row_data[ci] if ci < len(row_data) else ""
            cell.text = ""
            p = cell.paragraphs[0]

            # Check for severity badge
            bg = default_bg
            is_severity = False
            if ci == severity_col and severity_col is not None:
                sev_key = cell_text.strip().lower()
                if sev_key in _SEVERITY_COLORS:
                    bg = _SEVERITY_COLORS[sev_key]
                    is_severity = True

            # Parse inline bold in cells
            for chunk, is_bold, is_italic in _parse_inline(cell_text):
                run = p.add_run(sanitize_for_docx(chunk))
                run.font.size = Pt(10)
                if is_bold or is_severity:
                    run.bold = True
                if is_italic:
                    run.italic = True
                if is_severity:
                    run.font.color.rgb = _DARK
            shading = parse_xml(
                f'<w:shd {nsdecls("w")} w:fill="{bg}" w:val="clear"/>'
            )
            cell._tc.get_or_add_tcPr().append(shading)

    # Light gray borders on all cells — thin for floating feel
    for row in table.rows:
        for cell in row.cells:
            _set_cell_borders(cell, color="DDDDDD", sz="2")

    doc.add_paragraph()  # spacing


# ===================================================================
# Radar table
# ===================================================================


def _add_radar_table(doc: Document, dimensions: list, overall: int = None):
    """Render the category radar as a color-coded table.

    Args:
        dimensions: List of (name, score) tuples.
        overall: Overall score, or None.
    """

    def _rating_label(score: int) -> str:
        if score > 80:
            return "Strong"
        if score >= 60:
            return "Moderate"
        if score >= 40:
            return "Needs Work"
        return "Critical"

    row_count = 1 + len(dimensions) + (1 if overall is not None else 0)
    table = doc.add_table(rows=row_count, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    headers = ["Dimension", "Score", "Rating"]
    for ci, header in enumerate(headers):
        cell = table.rows[0].cells[ci]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(header)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shading = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="4A90C4" w:val="clear"/>'
        )
        cell._tc.get_or_add_tcPr().append(shading)

    for ri, (name, score) in enumerate(dimensions):
        row = table.rows[ri + 1]
        bg = "FFFFFF" if ri % 2 == 0 else "F9F9F9"

        # Dimension name
        cell_name = row.cells[0]
        cell_name.text = ""
        run_name = cell_name.paragraphs[0].add_run(name)
        run_name.font.size = Pt(10)
        run_name.bold = True
        shading_name = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="{bg}" w:val="clear"/>'
        )
        cell_name._tc.get_or_add_tcPr().append(shading_name)

        # Score with color-coded background
        cell_score = row.cells[1]
        cell_score.text = ""
        p_score = cell_score.paragraphs[0]
        p_score.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_score = p_score.add_run(f"{score}/100")
        run_score.font.size = Pt(11)
        run_score.bold = True
        score_bg = _score_band_bg(score)
        shading_score = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="{score_bg}" w:val="clear"/>'
        )
        cell_score._tc.get_or_add_tcPr().append(shading_score)

        # Rating label
        cell_rating = row.cells[2]
        cell_rating.text = ""
        run_rating = cell_rating.paragraphs[0].add_run(_rating_label(score))
        run_rating.font.size = Pt(10)
        shading_rating = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="{bg}" w:val="clear"/>'
        )
        cell_rating._tc.get_or_add_tcPr().append(shading_rating)

    # Overall row
    if overall is not None:
        last_row = table.rows[-1]

        cell_name = last_row.cells[0]
        cell_name.text = ""
        run_name = cell_name.paragraphs[0].add_run("Overall")
        run_name.font.size = Pt(11)
        run_name.bold = True

        cell_score = last_row.cells[1]
        cell_score.text = ""
        p_score = cell_score.paragraphs[0]
        p_score.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_score = p_score.add_run(f"{overall}/100")
        run_score.font.size = Pt(12)
        run_score.bold = True
        overall_bg = _score_band_bg(overall)
        shading_overall = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="{overall_bg}" w:val="clear"/>'
        )
        cell_score._tc.get_or_add_tcPr().append(shading_overall)

        cell_rating = last_row.cells[2]
        cell_rating.text = ""
        run_rating = cell_rating.paragraphs[0].add_run(_rating_label(overall))
        run_rating.font.size = Pt(10)
        run_rating.bold = True

        # Light accent row background
        for cell in last_row.cells:
            shading_row = parse_xml(
                f'<w:shd {nsdecls("w")} w:fill="E8F0FE" w:val="clear"/>'
            )
            cell._tc.get_or_add_tcPr().append(shading_row)

    # Borders
    for row in table.rows:
        for cell in row.cells:
            _set_cell_borders(cell, color="DDDDDD", sz="2")

    doc.add_paragraph()  # spacing


# ===================================================================
# Header / footer
# ===================================================================

def _setup_header_footer(section, domain: str):
    """Header and footer with domain and page numbers."""
    # Header
    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    hp.text = ""
    run = hp.add_run("SEO Structural Diagnostic")
    run.font.size = Pt(8)
    run.font.color.rgb = _LIGHT_GRAY

    # Footer
    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run1 = fp.add_run(sanitize_for_docx(f"SEO Structural Diagnostic  |  {_normalize_domain(domain)}  |  Page "))
    run1.font.size = Pt(8)
    run1.font.color.rgb = _LIGHT_GRAY

    # PAGE field
    fld_page = OxmlElement("w:fldSimple")
    fld_page.set(qn("w:instr"), " PAGE ")
    run_page = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "16")  # 8pt
    rPr.append(sz)
    run_page.append(rPr)
    fld_page.append(run_page)
    fp._p.append(fld_page)

    run2 = fp.add_run(" of ")
    run2.font.size = Pt(8)
    run2.font.color.rgb = _LIGHT_GRAY

    # NUMPAGES field
    fld_total = OxmlElement("w:fldSimple")
    fld_total.set(qn("w:instr"), " NUMPAGES ")
    run_total = OxmlElement("w:r")
    rPr2 = OxmlElement("w:rPr")
    sz2 = OxmlElement("w:sz")
    sz2.set(qn("w:val"), "16")
    rPr2.append(sz2)
    run_total.append(rPr2)
    fld_total.append(run_total)
    fp._p.append(fld_total)


# ===================================================================
# Paragraph with inline formatting
# ===================================================================

def _add_paragraph_with_inline(doc: Document, text: str, style=None):
    """Add a paragraph with inline bold/italic formatting."""
    p = doc.add_paragraph(style=style)
    for chunk_text, is_bold, is_italic in _parse_inline(text):
        run = p.add_run(sanitize_for_docx(chunk_text))
        if is_bold:
            run.bold = True
        if is_italic:
            run.italic = True
    return p


# ===================================================================
# Extract date from markdown
# ===================================================================

_DATE_RE = re.compile(r"\*\*Report Date:\*\*\s*(.+)")


def _extract_date(md_text: str) -> str:
    """Pull the report date from the markdown front-matter."""
    m = _DATE_RE.search(md_text)
    if m:
        return m.group(1).strip()
    return date.today().strftime("%B %d, %Y")


# ===================================================================
# Main entry point
# ===================================================================

def render_docx(md_path: str, output_path: str, domain: str = None) -> str:
    """Convert a rendered SEO audit markdown file to a branded DOCX.

    Args:
        md_path: Path to the rendered markdown file.
        output_path: Path to write the DOCX file.
        domain: Domain name (extracted from filename if not provided).

    Returns:
        The output_path on success.
    """
    if domain is None:
        domain = Path(md_path).stem.replace("-", ".")

    md_content = Path(md_path).read_text(encoding="utf-8")
    sections = parse_markdown(md_content)
    date_str = _extract_date(md_content)

    doc = Document()

    # Page setup: US Letter, 1" margins
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    _setup_styles(doc)
    _setup_header_footer(section, domain)

    # Pre-scan for first health score (for cover page badge)
    _cover_health_score = None
    for sec in sections:
        if sec["type"] == "health_score":
            _cover_health_score = sec["score"]
            break

    # Resolve optional logo
    _logo_path = str(Path(__file__).parent.parent.parent.parent / "assets" / "logo.png")
    if not Path(_logo_path).exists():
        _logo_path = None

    _add_cover_page(doc, domain, date_str,
                    health_score=_cover_health_score, logo_path=_logo_path)
    _add_table_of_contents(doc, sections)

    in_c3 = False
    c3_callout_done = False

    for item in sections:
        itype = item["type"]

        # --- Headings ---
        if itype == "h1":
            text = item["text"]
            # Skip the title line (it's on the cover page)
            if text.lower().startswith("seo audit report:"):
                continue
            if "decision layer" in text.lower() and "c3" in text.lower():
                in_c3 = True
                c3_callout_done = False
            else:
                in_c3 = False
            doc.add_heading(sanitize_for_docx(text), level=1)

        elif itype == "h2":
            text = item["text"]
            if "decision layer" in text.lower() and "c3" in text.lower():
                in_c3 = True
                c3_callout_done = False
            else:
                in_c3 = False
            doc.add_heading(sanitize_for_docx(text), level=2)

        elif itype == "h3":
            doc.add_heading(sanitize_for_docx(item["text"]), level=3)

        # --- Page break ---
        elif itype == "page_break":
            doc.add_page_break()
            continue

        # --- Special blocks ---
        elif itype == "health_score":
            _add_health_score_card(
                doc, item["score"], item.get("qualifier", "")
            )

        elif itype == "c3_callout":
            _add_consequence_callout(doc, item["text"])
            c3_callout_done = True

        elif itype == "table":
            _add_table(doc, item["headers"], item["rows"])

        elif itype == "radar":
            _add_radar_table(doc, item["dimensions"], item.get("overall"))

        elif itype == "code_block":
            for code_line in item["lines"]:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.left_indent = Inches(0.3)
                run = p.add_run(sanitize_for_docx(code_line.rstrip()))
                run.font.name = "Consolas"
                run.font.size = Pt(9)
                run.font.color.rgb = _DARK

        elif itype == "screenshot":
            img_path = Path(item["path"])
            if img_path.exists():
                doc.add_picture(str(img_path), width=Inches(6))
                # Caption below
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_before = Pt(4)
                cap.paragraph_format.space_after = Pt(12)
                run = cap.add_run(sanitize_for_docx(item.get("alt", "Homepage screenshot")))
                run.font.size = Pt(9)
                run.font.italic = True
                run.font.color.rgb = _GRAY

        elif itype == "blockquote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            for chunk, is_bold, is_italic in _parse_inline(item["text"]):
                run = p.add_run(sanitize_for_docx(chunk))
                run.font.italic = True
                run.font.color.rgb = _GRAY
                if is_bold:
                    run.bold = True

        # --- Bold line (may be C3 callout) ---
        elif itype == "bold_line":
            text = item["text"]
            if in_c3 and not c3_callout_done and "if nothing changes" in text.lower():
                _add_consequence_callout(doc, text)
                c3_callout_done = True
            else:
                p = doc.add_paragraph()
                run = p.add_run(sanitize_for_docx(text))
                run.bold = True

        # --- Italic line ---
        elif itype == "italic_line":
            p = doc.add_paragraph()
            run = p.add_run(sanitize_for_docx(item["text"]))
            run.italic = True
            run.font.color.rgb = _GRAY

        # --- Lists ---
        elif itype == "bullet":
            # Strip stray bullet glyphs left over from markdown
            btext = re.sub(
                r'^[\u2022\u2023\u25CB\u25CF\u25AA\u25AB\u2043]+\s*',
                '', item["text"],
            )
            p = _add_paragraph_with_inline(doc, btext, style="List Bullet")
            p.paragraph_format.space_after = Pt(4)

        elif itype == "numbered":
            # Manual numbering — avoids Word auto-continuation across sections
            text_lines = item["text"].split("\n")
            num = item.get("number", 1)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(4)
            run_num = p.add_run(f"{num}. ")
            run_num.bold = True
            for chunk_text, is_bold, is_italic in _parse_inline(text_lines[0]):
                r = p.add_run(sanitize_for_docx(chunk_text))
                if is_bold:
                    r.bold = True
                if is_italic:
                    r.italic = True
            # Render any sub-bullets inlined during parse
            for sub_line in text_lines[1:]:
                sub_text = sub_line.strip()
                if sub_text.startswith("- "):
                    sub_text = sub_text[2:]
                sp = _add_paragraph_with_inline(doc, sub_text, style="List Bullet")
                sp.paragraph_format.left_indent = Inches(0.75)
                sp.paragraph_format.space_after = Pt(2)

        # --- Paragraph (default) ---
        elif itype == "paragraph":
            _add_paragraph_with_inline(doc, item["text"])

    _patch_bullet_numbering(doc)
    doc.save(output_path)
    return output_path


# ===================================================================
# CLI
# ===================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python -m engine.workers.renderer_docx "
            "<markdown_path> [output_path]"
        )
        sys.exit(1)

    md_path = sys.argv[1]
    output_path = (
        sys.argv[2] if len(sys.argv) > 2 else md_path.replace(".md", ".docx")
    )

    result = render_docx(md_path, output_path)
    print(f"[docx-renderer] DOCX written: {result}")
