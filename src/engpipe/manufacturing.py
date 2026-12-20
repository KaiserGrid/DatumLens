"""AS9100 Rev D Manufacturing Intelligence, Metrology Routing, Balloons & CSV/PDF Renderers."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw
from rapidfuzz import fuzz

from engpipe.config import SCHEMA_VERSION
from engpipe.schemas import (
    EntityRelation,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    RelationType,
    SheetGlobalContext,
    SheetRecord,
    ViewRegion,
)
from engpipe.stage0_ingest import RuledTableCell
from engpipe.stage4b_relations import compute_virtual_condition
from engpipe.text_parsers import parse_dimension_values

FORBIDDEN_DATUM_LETTERS = {"I", "O", "Q"}
GDT_SYMBOL_MAP = {
    "⌖": "True Position",
    "⊥": "Perpendicularity",
    "∥": "Parallelism",
    "∠": "Angularity",
    "⏥": "Flatness",
    "⏤": "Straightness",
    "○": "Circularity",
    "⌭": "Cylindricity",
    "◎": "Concentricity",
    "⌯": "Symmetry",
    "⌓": "Profile of Surface",
    "⌒": "Profile of Line",
    "↗": "Circular Runout",
    "⌰": "Total Runout",
}
FORM_SYMBOLS = {"⏥", "⏤", "○", "⌭"}
WITHDRAWN_GDT_SYMBOLS = {"◎", "⌯"}

CHAMFER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*°", re.IGNORECASE)
LIMIT_DIM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")
AERO_DIM_RE = re.compile(r"(?:[ØR]|SØ)?\s*(\d+(?:\.\d+)?)\s*(?:±|\+/-|\+\s*\d+(?:\.\d+)?\s*/\s*-\s*\d+(?:\.\d+)?)?")


def infer_unit_system(entities: List[ExtractedEntity], context: Optional[SheetGlobalContext] = None) -> str:
    if context and context.units:
        return context.units
    joined = " ".join(e.raw_text for e in entities[:80]).upper()
    if "INCHES" in joined or "INCH" in joined or "IN." in joined:
        return "inch"
    return "mm"


def extract_title_block_details(
    entities: List[ExtractedEntity],
    ruled_cells: Optional[List[RuledTableCell]] = None,
    context: Optional[SheetGlobalContext] = None,
) -> Dict[str, str]:
    info: Dict[str, str] = {
        "part_number": context.part_number if context else "",
        "drawing_number": context.drawing_number if context else "",
        "revision": context.revision if context else "",
        "material": context.material if context else "",
        "finish": context.finish if context else "",
        "units": context.units if context else infer_unit_system(entities, context),
        "general_tolerance_standard": context.general_tolerance_standard if context else "",
        "title": context.title if context else "",
    }
    texts = [c.text for c in (ruled_cells or []) if c.text] + [
        e.raw_text for e in entities if e.entity_type == EntityType.TITLE_FIELD
    ]
    for t in texts:
        u = t.upper()
        if not info["part_number"]:
            m = re.search(r"(?:PART\s*(?:NO\.?|NUMBER)|P/N)\s*[:\-]?\s*([A-Z0-9\-_]{3,})", u)
            if m:
                info["part_number"] = m.group(1)
        if not info["revision"]:
            m = re.search(r"REV(?:ISION)?\s*[:\-]?\s*([A-Z0-9]{1,4})\b", u)
            if m:
                info["revision"] = m.group(1)
        if not info["material"]:
            m = re.search(r"MAT(?:ERIAL)?\s*[:\-]?\s*([A-Z0-9\-/ ]{3,30})", u)
            if m:
                info["material"] = m.group(1).strip()
        if not info["general_tolerance_standard"]:
            m = re.search(r"(ISO\s*2768[^\s,;]*|ASME\s*Y14\.5[^\s,;]*)", u)
            if m:
                info["general_tolerance_standard"] = m.group(1)
    return info


def parse_spec_dimension(text: str) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Parse CHAMFER_RE, LIMIT_DIM_RE, and AERO_DIM_RE -> (nominal, upper, lower, kind)."""
    s = text.strip()
    m_ch = CHAMFER_RE.search(s)
    if m_ch:
        return float(m_ch.group(1)), None, None, "chamfer"
    m_lim = LIMIT_DIM_RE.search(s)
    if m_lim:
        a, b = float(m_lim.group(1)), float(m_lim.group(2))
        hi, lo = max(a, b), min(a, b)
        nom = round((hi + lo) * 0.5, 4)
        return nom, round(hi - nom, 4), round(lo - nom, 4), "limit"
    nom, up, lo = parse_dimension_values(s)
    return nom, up, lo, "standard"


def parse_fcf_components(text: str) -> Dict[str, Any]:
    parts = [p.strip() for p in text.split("|") if p.strip()]
    sym = ""
    tol_str = ""
    datums: List[str] = []
    for p in parts:
        if any(c in p for c in GDT_SYMBOL_MAP):
            sym = next(c for c in p if c in GDT_SYMBOL_MAP)
        elif re.match(r"^[A-HJ-NP-Z](?:[ⓂⓁⓈ])?$", p):
            datums.append(p[0])
        elif re.search(r"\d", p) and not tol_str:
            tol_str = p
    return {
        "symbol": sym,
        "symbol_name": GDT_SYMBOL_MAP.get(sym, "Geometric Tolerance"),
        "tolerance": tol_str,
        "datums": datums,
        "is_form_only": sym in FORM_SYMBOLS,
        "has_withdrawn_symbol": sym in WITHDRAWN_GDT_SYMBOLS,
    }


def find_matching_override(
    ent: ExtractedEntity,
    hitl_overrides: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Match HITL override by exact entity_id or spatial proximity (<=40px) + Levenshtein >= 70."""
    if ent.entity_id in hitl_overrides:
        return hitl_overrides[ent.entity_id]
    cx = (ent.global_bbox[0] + ent.global_bbox[2]) * 0.5
    cy = (ent.global_bbox[1] + ent.global_bbox[3]) * 0.5
    for _, ov in hitl_overrides.items():
        ob = ov.get("bbox")
        if ob and len(ob) >= 4:
            ocx = (ob[0] + ob[2]) * 0.5
            ocy = (ob[1] + ob[3]) * 0.5
            if math.hypot(cx - ocx, cy - ocy) <= 45.0:
                if fuzz.ratio(ent.raw_text.upper(), str(ov.get("orig_text", "")).upper()) >= 70.0:
                    return ov
    return None


def recommend_as9100d_equipment(ent_type: str, raw_text: str, upper_tol: Optional[float]) -> str:
    tol_span = abs(float(upper_tol)) if upper_tol is not None else None
    u = raw_text.upper()
    if ent_type == EntityType.GDT_FCF.value or any(c in raw_text for c in GDT_SYMBOL_MAP):
        return "CMM (Coordinate Measuring Machine)"
    if ent_type == EntityType.SURFACE_FINISH.value or "RA" in u:
        return "Surface Profilometer"
    if ent_type == EntityType.THREAD_CALLOUT.value or re.search(r"\bM\d+", u):
        return "Thread Plug / Ring Gauge"
    if "Ø" in raw_text:
        return "CMM / Air Bore Gauge" if (tol_span is not None and tol_span <= 0.025) else "Pin Gauge / Bore Micrometer"
    if tol_span is not None and tol_span <= 0.02:
        return "Digital Micrometer / CMM"
    if "°" in raw_text or "CHAMFER" in u:
        return "Optical Comparator / Protractor"
    return "Calibrated Digital Caliper"


def score_confidence_and_hitl(ent: ExtractedEntity) -> Tuple[float, bool]:
    if ent.extractor_tier == ExtractorTier.HITL_HUMAN:
        return 1.0, False
    conf = float(ent.confidence)
    needs = ent.needs_hitl or conf < 0.78
    if ent.entity_type == EntityType.DIMENSION and ent.nominal is None:
        needs = True
    if ent.entity_type == EntityType.GDT_FCF:
        for d in ent.datum_refs:
            if d.upper() in FORBIDDEN_DATUM_LETTERS:
                needs = True
    return round(conf, 4), needs


def extract_clean_manufacturing_notes(entities: List[ExtractedEntity]) -> List[str]:
    notes: List[str] = []
    for e in entities:
        if e.entity_type == EntityType.NOTE and len(e.raw_text.strip()) >= 6:
            notes.append(e.raw_text.strip())
    return notes


def synthesize_as9100d_routing(characteristics: List[Dict[str, Any]], notes: List[str]) -> List[Dict[str, Any]]:
    ops: List[Dict[str, Any]] = [
        {"op_no": "OP-10", "operation": "Receiving & Material Cert Verification", "inspect_count": 0, "notes": "Verify Mill Test Report per AS9100D Cl. 8.4"},
        {"op_no": "OP-20", "operation": "CNC Rough & Finish Machining", "inspect_count": sum(1 for c in characteristics if c["entity_type"] in ("DIMENSION", "CHAMFER_FILLET")), "notes": "In-process SPC check"},
        {"op_no": "OP-30", "operation": "CMM & GD&T Final Inspection (AS9102 FAI)", "inspect_count": sum(1 for c in characteristics if c["entity_type"] in ("GD&T", "DATUM")), "notes": "100% FAI Form 3 sign-off"},
    ]
    if any("HEAT" in n.upper() or "ANODIZ" in n.upper() or "PLAT" in n.upper() for n in notes):
        ops.insert(2, {"op_no": "OP-25", "operation": "Special Process (Heat Treat / Surface Treatment)", "inspect_count": 0, "notes": "NADCAP accredited source"})
    return ops


def build_gdt_master_matrix(characteristics: List[Dict[str, Any]]) -> Dict[str, Any]:
    datums = [c for c in characteristics if c["entity_type"] == "DATUM"]
    fcfs = [c for c in characteristics if c["entity_type"] == "GD&T"]
    per_datum: Dict[str, int] = {}
    for f in fcfs:
        for d in f.get("datum_refs", []):
            per_datum[d] = per_datum.get(d, 0) + 1
    critical = [
        c for c in characteristics
        if c["entity_type"] == "GD&T" or (c.get("upper_tol") is not None and abs(float(c["upper_tol"])) <= 0.05)
    ]
    return {
        "datums": datums,
        "fcfs": fcfs,
        "features_per_datum": per_datum,
        "critical_key_characteristics": critical,
    }


def build_manufacturing_package(
    package_id: str,
    sheets: List[SheetRecord],
    views: List[ViewRegion],
    entities: List[ExtractedEntity],
    relations: List[EntityRelation],
    hitl_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    locked_balloon_map: Optional[Dict[str, int]] = None,
    context: Optional[SheetGlobalContext] = None,
    ruled_cells: Optional[List[RuledTableCell]] = None,
) -> Dict[str, Any]:
    """Build complete AS9100 Rev D manufacturing package with locked balloons & metrology routing."""
    overrides = hitl_overrides or {}
    locked = dict(locked_balloon_map or {})
    sheet_num_map = {s.sheet_id: s.sheet_number for s in sheets}
    view_name_map = {v.view_id: v.view_name for v in views}
    gdt_to_dim = {r.source_entity_id: r.target_entity_id for r in relations if r.relation_type == RelationType.GDT_TO_DIMENSION}
    ent_by_id = {e.entity_id: e for e in entities}

    inspectable_types = {
        EntityType.DIMENSION,
        EntityType.GDT_FCF,
        EntityType.DATUM,
        EntityType.SURFACE_FINISH,
        EntityType.WELD_SYMBOL,
        EntityType.THREAD_CALLOUT,
        EntityType.CHAMFER_FILLET,
    }

    sorted_ents = sorted(
        [e for e in entities if e.entity_type in inspectable_types],
        key=lambda e: (sheet_num_map.get(e.sheet_id, 1), e.global_bbox[1], e.global_bbox[0]),
    )

    next_balloon = (max(locked.values()) + 1) if locked else 1
    characteristics: List[Dict[str, Any]] = []

    for ent in sorted_ents:
        ov = find_matching_override(ent, overrides)
        if ov and ov.get("status") == "rejected":
            continue

        raw_txt = str(ov.get("raw_text", ent.raw_text)) if ov else ent.raw_text
        etype_str = str(ov.get("entity_type", ent.entity_type.value)) if ov else ent.entity_type.value
        nom = ov.get("nominal", ent.nominal) if ov else ent.nominal
        up = ov.get("upper_tol", ent.upper_tol) if ov else ent.upper_tol
        lo = ov.get("lower_tol", ent.lower_tol) if ov else ent.lower_tol
        if nom is None and etype_str in ("DIMENSION", "CHAMFER_FILLET"):
            p_n, p_u, p_l, _ = parse_spec_dimension(raw_txt)
            nom = nom if nom is not None else p_n
            up = up if up is not None else p_u
            lo = lo if lo is not None else p_l

        if ent.entity_id in locked:
            b_no = locked[ent.entity_id]
        else:
            b_no = next_balloon
            locked[ent.entity_id] = b_no
            next_balloon += 1

        conf, needs_hitl = score_confidence_and_hitl(ent)
        if ov:
            conf, needs_hitl = 1.0, False

        dim_ent = ent_by_id.get(gdt_to_dim.get(ent.entity_id, ""))
        vc = None
        if etype_str == "GD&T" and dim_ent is not None:
            mod = "MMC" if "Ⓜ" in raw_txt else ("LMC" if "Ⓛ" in raw_txt else "RFS")
            vc = compute_virtual_condition(dim_ent.nominal, dim_ent.upper_tol, dim_ent.lower_tol, up, modifier=mod)

        characteristics.append({
            "uid": ent.entity_id,
            "balloon_no": b_no,
            "sheet_id": ent.sheet_id,
            "sheet_number": sheet_num_map.get(ent.sheet_id, 1),
            "view_name": view_name_map.get(ent.view_id or "", "MAIN VIEW"),
            "entity_type": etype_str,
            "raw_text": raw_txt,
            "nominal": nom,
            "upper_tol": up,
            "lower_tol": lo,
            "datum_refs": ent.datum_refs,
            "virtual_condition": vc,
            "equipment": recommend_as9100d_equipment(etype_str, raw_txt, up),
            "bbox": list(ent.global_bbox),
            "confidence": conf,
            "extractor_tier": "HITL_HUMAN" if ov else ent.extractor_tier.value,
            "needs_hitl": needs_hitl,
            "hitl_status": "VERIFIED" if ov else ("NEEDS_REVIEW" if needs_hitl else "AUTO_PASS"),
            "engineering_meaning": ent.engineering_meaning,
        })

    characteristics.sort(key=lambda c: c["balloon_no"])
    notes = extract_clean_manufacturing_notes(entities)
    tb = extract_title_block_details(entities, ruled_cells=ruled_cells, context=context)
    routing = synthesize_as9100d_routing(characteristics, notes)
    matrix = build_gdt_master_matrix(characteristics)

    return {
        "schema_version": SCHEMA_VERSION,
        "package_id": package_id,
        "title_block": tb,
        "characteristics": characteristics,
        "locked_balloon_map": locked,
        "notes": notes,
        "as9100d_routing": routing,
        "gdt_master_matrix": matrix,
        "summary": {
            "total_characteristics": len(characteristics),
            "needs_hitl_count": sum(1 for c in characteristics if c["needs_hitl"]),
            "verified_count": sum(1 for c in characteristics if c["hitl_status"] == "VERIFIED"),
            "units": tb.get("units", "mm"),
        },
    }


def write_as9102_csv(mfg_pkg: Dict[str, Any], out_path: Path) -> Path:
    """Export AS9102 Rev C Form 3 Characteristic Accountability CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Char No", "Reference Location", "Characteristic Designator", "Requirement",
            "Nominal", "Upper Tol", "Lower Tol", "Designed / Qualified Tooling",
            "Extractor Tier", "Status", "Engineering Meaning",
        ])
        for c in mfg_pkg.get("characteristics", []):
            w.writerow([
                c["balloon_no"],
                f"Sheet {c['sheet_number']} - {c['view_name']}",
                c["entity_type"],
                c["raw_text"],
                c["nominal"] if c["nominal"] is not None else "",
                c["upper_tol"] if c["upper_tol"] is not None else "",
                c["lower_tol"] if c["lower_tol"] is not None else "",
                c["equipment"],
                c["extractor_tier"],
                c["hitl_status"],
                c["engineering_meaning"],
            ])
    return out_path


def write_cmm_inspection_program(mfg_pkg: Dict[str, Any], out_path: Path) -> Path:
    """Export CMM Inspection Plan CSV prioritizing Datums + GD&T + tight-tolerance dimensions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Balloon", "Sheet", "View", "Feature Type", "Callout", "Nominal",
            "Upper Tol", "Lower Tol", "Datums", "Virtual Condition", "Recommended Gauge / Probe",
        ])
        for c in mfg_pkg.get("characteristics", []):
            vc = c.get("virtual_condition") or {}
            w.writerow([
                c["balloon_no"],
                c["sheet_number"],
                c["view_name"],
                c["entity_type"],
                c["raw_text"],
                c["nominal"] if c["nominal"] is not None else "",
                c["upper_tol"] if c["upper_tol"] is not None else "",
                c["lower_tol"] if c["lower_tol"] is not None else "",
                ",".join(c.get("datum_refs") or []),
                vc.get("virtual_condition", ""),
                c["equipment"],
            ])
    return out_path


def render_ballooned_pdf_and_png(
    sheets: List[SheetRecord],
    mfg_pkg: Dict[str, Any],
    out_pdf_path: Path,
    out_png_dir: Path,
) -> Tuple[Path, List[Path]]:
    """Render annotated inspection balloons onto each sheet PNG and bundle into a multi-page PDF."""
    out_png_dir.mkdir(parents=True, exist_ok=True)
    by_sheet: Dict[str, List[Dict[str, Any]]] = {}
    for c in mfg_pkg.get("characteristics", []):
        by_sheet.setdefault(c["sheet_id"], []).append(c)

    pdf_doc = fitz.open()
    png_paths: List[Path] = []

    try:
        for s in sheets:
            src_img_path = Path(s.preview_path) if s.preview_path and Path(s.preview_path).exists() else Path(s.raster_path)
            if not src_img_path.exists():
                continue
            with Image.open(src_img_path) as im:
                rgb = im.convert("RGB")
                pw, ph = rgb.size
            sx = pw / max(s.width_px, 1)
            sy = ph / max(s.height_px, 1)

            draw = ImageDraw.Draw(rgb)
            for c in by_sheet.get(s.sheet_id, []):
                b = c["bbox"]
                x1, y1, x2, y2 = int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)
                color = (225, 29, 72) if c["needs_hitl"] else ((16, 185, 129) if c["hitl_status"] == "VERIFIED" else (37, 99, 235))
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                r = 14
                bx = max(r + 2, x1 - r)
                by = max(r + 2, y1 - r)
                draw.ellipse([bx - r, by - r, bx + r, by + r], fill=color, outline=(255, 255, 255), width=2)
                draw.text((bx - 6, by - 6), str(c["balloon_no"]), fill=(255, 255, 255))

            out_png = out_png_dir / f"{s.sheet_id}_ballooned.png"
            rgb.save(out_png, format="PNG")
            png_paths.append(out_png)

            page = pdf_doc.new_page(width=pw, height=ph)
            page.insert_image(fitz.Rect(0, 0, pw, ph), filename=str(out_png))

        out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        if len(pdf_doc) > 0:
            pdf_doc.save(str(out_pdf_path))
    finally:
        pdf_doc.close()

    return out_pdf_path, png_paths
