"""Deterministic parsers for engineering dimensions, tolerances, GD&T tokens, datums, and views."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from engpipe.schemas import EntityType, ViewType

GDT_SYMBOLS = set("⌖⊥∥◎○⌒⌓∠↗⌰ⓂⓁⓅⓈⒻ")
GDT_KEYWORDS = (
    "⌖", "⊥", "∥", "◎", "⌒", "⌓", "∠", "↗", "⌰",
    "TRUE POSITION", "POSITION", "PERP", "PARALLEL", "FLATNESS",
    "CONCENTRICITY", "RUNOUT", "PROFILE", "CYLINDRICITY", "STRAIGHTNESS",
)
GDT_SYMBOL_NAMES = {
    "⌖": "True Position",
    "⊥": "Perpendicularity",
    "∥": "Parallelism",
    "◎": "Concentricity",
    "○": "Circularity",
    "⌒": "Profile of a Line",
    "⌓": "Profile of a Surface",
    "∠": "Angularity",
    "↗": "Circular Runout",
    "⌰": "Total Runout",
    "⏥": "Flatness",
    "⏤": "Straightness",
    "⌭": "Cylindricity",
    "Ⓜ": "Maximum Material Condition (MMC)",
    "Ⓛ": "Least Material Condition (LMC)",
    "Ⓢ": "Regardless of Feature Size (RFS)",
}

VIEW_LABEL_RE = re.compile(
    r"\b(?:(SECTION)\s*([A-Z]+-[A-Z]+)|(DETAIL)\s+([A-Z0-9]+)|(VIEW)\s+([A-Z0-9]+))\b",
    re.IGNORECASE,
)
SCALE_RE = re.compile(r"\bSCALE\s*[:=]?\s*(\d+\s*:\s*\d+)\b", re.IGNORECASE)
SEE_SHEET_RE = re.compile(r"\bSEE\s+SH(?:EET)?\.?\s*(\d+)\b", re.IGNORECASE)
SECTION_LINE_RE = re.compile(r"^\s*([A-Z])\s*(?:-\s*([A-Z]))?\s*$")

# Dimension + tolerance patterns
SYMM_TOL_RE = re.compile(
    r"[ØR]?\s*(\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)"
)
ASYM_TOL_RE = re.compile(
    r"[ØR]?\s*(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*/\s*-\s*(\d+(?:\.\d+)?)"
)
PLAIN_DIM_RE = re.compile(r"^(?:[ØR]\s*|M\d+(?:x\d+(?:\.\d+)?)?\s*)?(\d+(?:\.\d+)?)\s*(?:mm|in)?$", re.IGNORECASE)
DATUM_BOX_RE = re.compile(r"^\s*[\[\(]?\s*([A-HJ-NP-Z])\s*[\]\)]?\s*$")
BALLOON_RE = re.compile(r"^\s*\(?\s*(\d{1,3})\s*\)?\s*$")
FCF_BRACKET_RE = re.compile(r"\|")


def parse_dimension_values(text: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract (nominal, upper_tol, lower_tol) from an engineering dimension string."""
    cleaned = text.strip()
    m_sym = SYMM_TOL_RE.search(cleaned)
    if m_sym:
        nom = float(m_sym.group(1))
        tol = float(m_sym.group(2))
        return nom, tol, -tol

    m_asym = ASYM_TOL_RE.search(cleaned)
    if m_asym:
        nom = float(m_asym.group(1))
        up = float(m_asym.group(2))
        lo = -float(m_asym.group(3))
        return nom, up, lo

    m_plain = PLAIN_DIM_RE.match(cleaned)
    if m_plain:
        try:
            return float(m_plain.group(1)), None, None
        except ValueError:
            return None, None, None

    return None, None, None


def extract_symbol_tokens(text: str) -> List[str]:
    """Extract GD&T and dimension symbol tokens present in text."""
    tokens: List[str] = []
    for ch in text:
        if ch in GDT_SYMBOLS or ch in {"Ø", "±", "°"}:
            if ch not in tokens:
                tokens.append(ch)
    return tokens


def extract_datum_refs(text: str) -> List[str]:
    """Extract ordered datum reference letters (e.g. from '|⌖|Ø0.05Ⓜ|A|B|C|')."""
    if "|" in text:
        parts = [p.strip() for p in text.split("|") if p.strip()]
        refs: List[str] = []
        # Skip the leading symbol / tolerance zone cells; trailing single letters are datums
        for part in parts:
            m = re.match(r"^([A-HJ-NP-Z])(?:[ⓂⓁⓈ])?$", part)
            if m:
                refs.append(m.group(1))
        if refs:
            return refs

    # Fallback: bracketed datum tokens like [A][B]
    bracketed = re.findall(r"\[([A-HJ-NP-Z])\]", text)
    if bracketed:
        return bracketed
    return []


def parse_view_label(text: str) -> Tuple[Optional[str], Optional[ViewType], Optional[str], Optional[int]]:
    """Parse view header into (canonical_name, ViewType, scale, see_sheet_num)."""
    m = VIEW_LABEL_RE.search(text)
    scale_m = SCALE_RE.search(text)
    sheet_m = SEE_SHEET_RE.search(text)
    scale = scale_m.group(1).replace(" ", "") if scale_m else None
    see_sheet = int(sheet_m.group(1)) if sheet_m else None

    if not m:
        return None, None, scale, see_sheet

    if m.group(1):  # SECTION X-X
        name = f"SECTION {m.group(2).upper()}"
        return name, ViewType.SECTION, scale, see_sheet
    if m.group(3):  # DETAIL X
        name = f"DETAIL {m.group(4).upper()}"
        return name, ViewType.DETAIL, scale, see_sheet
    if m.group(5):  # VIEW X
        name = f"VIEW {m.group(6).upper()}"
        return name, ViewType.AUXILIARY, scale, see_sheet
    return None, None, scale, see_sheet


def classify_text_entity(text: str) -> EntityType:
    """Heuristically classify a clean text string into an EntityType."""
    s = text.strip()
    upper = s.upper()

    if VIEW_LABEL_RE.search(s):
        return EntityType.VIEW_LABEL

    if re.match(r"^\s*([A-Z])\s*-\s*\1\s*$", s):
        return EntityType.SECTION_LINE

    if any(sym in s for sym in GDT_SYMBOLS) or ("|" in s and any(k in upper for k in ("Ø", "A", "B", "C"))):
        return EntityType.GDT_FCF

    m_dat = DATUM_BOX_RE.match(s)
    if m_dat and ("[" in s or "]" in s or len(s) == 1):
        return EntityType.DATUM

    if any(kw in upper for kw in ("PART NO", "PART NUMBER", "DWG NO", "REV:", "REVISION", "TITLE:", "SCALE:", "MATERIAL:")):
        return EntityType.TITLE_FIELD

    if re.match(r"^\d{1,3}\s+[A-Z0-9][A-Z0-9\-_/., ]{2,}$", upper):
        return EntityType.BOM_ROW

    if upper.startswith("NOTE") or re.match(r"^\d+\.\s+[A-Z]", s):
        return EntityType.NOTE

    if BALLOON_RE.match(s) and len(s) <= 5 and not any(c in s for c in ".±Ø"):
        return EntityType.BALLOON

    nom, _, _ = parse_dimension_values(s)
    if nom is not None or "±" in s or "Ø" in s or "°" in s:
        return EntityType.DIMENSION

    if len(s.split()) >= 4:
        return EntityType.NOTE

    return EntityType.TITLE_FIELD
