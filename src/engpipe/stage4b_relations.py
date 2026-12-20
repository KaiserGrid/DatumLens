"""Stage 4B: Spatial-Semantic Relation Graph, Virtual Condition, Leader Tracing & Cross-Page Engine."""

from __future__ import annotations

import math
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from engpipe.config import PipelineConfig
from engpipe.schemas import (
    BBox,
    EntityRelation,
    EntityType,
    ExtractedEntity,
    RelationType,
    SheetRecord,
    ViewRegion,
    ViewRelationRecord,
    ViewType,
)
from engpipe.text_parsers import (
    BALLOON_RE,
    DATUM_BOX_RE,
    GDT_SYMBOL_NAMES,
    SEE_SHEET_RE,
    extract_datum_refs,
    parse_view_label,
)

BOM_ITEM_RE = re.compile(r"^\s*(?:ITEM\s*)?(\d{1,3})\b", re.IGNORECASE)
FLAG_NOTE_RE = re.compile(r"\[(\d{1,2})\]")


def _center(b: BBox) -> Tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _dist(a: BBox, b: BBox) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


def _point_in_bbox(px: float, py: float, b: BBox, margin: int = 40) -> bool:
    return (b[0] - margin) <= px <= (b[2] + margin) and (b[1] - margin) <= py <= (b[3] + margin)


def _bbox_dist_to_region(ent_box: BBox, reg_box: BBox) -> float:
    cx, cy = _center(ent_box)
    dx = max(reg_box[0] - cx, 0.0, cx - reg_box[2])
    dy = max(reg_box[1] - cy, 0.0, cy - reg_box[3])
    return math.hypot(dx, dy)


def _sheet_num_map(sheets: List[SheetRecord]) -> Dict[str, int]:
    return {s.sheet_id: s.sheet_number for s in sheets}


def _canonical_datum_letter(raw_text: str) -> Optional[str]:
    m = DATUM_BOX_RE.match(raw_text.strip())
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\[([A-HJ-NP-Z])\]", raw_text.upper())
    return m2.group(1) if m2 else None


def _canonical_section_key(text: str) -> Optional[str]:
    u = text.upper()
    m = re.search(r"(?:SECTION|DETAIL|VIEW)?\s*([A-Z]+-[A-Z]+|[A-Z])\b", u)
    return m.group(1) if m else None


def _format_tol(ent: ExtractedEntity) -> str:
    if ent.nominal is None:
        return ent.raw_text
    if ent.upper_tol is not None and ent.lower_tol is not None:
        if abs(ent.upper_tol + ent.lower_tol) < 1e-9:
            return f"{ent.nominal:g} ±{abs(ent.upper_tol):g}"
        return f"{ent.nominal:g} +{ent.upper_tol:g}/{ent.lower_tol:g}"
    return f"{ent.nominal:g}"


# ------------------------------------------------------------------
# ENG-TILER Virtual Condition & Hough Raster Leaders
# ------------------------------------------------------------------


def compute_virtual_condition(
    nominal: Optional[float],
    upper_tol: Optional[float],
    lower_tol: Optional[float],
    gdt_tol: Optional[float],
    modifier: str = "none",
    is_internal_hole: bool = True,
) -> Optional[Dict[str, Any]]:
    """Compute ASME Y14.5 Virtual Condition (MMC / LMC / RFS) for internal holes vs external shafts."""
    if nominal is None or gdt_tol is None:
        return None
    up = float(upper_tol or 0.0)
    lo = float(lower_tol or 0.0)
    max_size = nominal + up
    min_size = nominal + lo
    mod = modifier.upper()
    if mod == "MMC":
        mmc_size = min_size if is_internal_hole else max_size
        vc = (mmc_size - gdt_tol) if is_internal_hole else (mmc_size + gdt_tol)
        return {"boundary": "MMC", "feature_mmc": round(mmc_size, 4), "virtual_condition": round(vc, 4)}
    if mod == "LMC":
        lmc_size = max_size if is_internal_hole else min_size
        vc = (lmc_size + gdt_tol) if is_internal_hole else (lmc_size - gdt_tol)
        return {"boundary": "LMC", "feature_lmc": round(lmc_size, 4), "virtual_condition": round(vc, 4)}
    return {"boundary": "RFS", "feature_mmc": round(min_size if is_internal_hole else max_size, 4), "virtual_condition": None}


def extract_raster_leaders(gray_img: np.ndarray) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Hough-based shoulder + angled shaft leader detector for scanned drawings."""
    if gray_img is None or gray_img.size == 0:
        return []
    edges = cv2.Canny(gray_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=45, minLineLength=25, maxLineGap=6)
    if lines is None:
        return []
    segments: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for ln in lines[:400]:
        x1, y1, x2, y2 = [int(v) for v in ln[0]]
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 15.0 <= ang <= 75.0 or 105.0 <= ang <= 165.0:
            segments.append(((x1, y1), (x2, y2)))
    return segments


# ------------------------------------------------------------------
# ENG-TILER Semantic Graph Builder (Feature Groups FG-001..N, Views, Y14.5 Audit)
# ------------------------------------------------------------------


class DrawingSemanticGraphBuilder:
    """Builds intra-sheet view islands, FG-NNN stacks, Virtual Conditions, leader links & semantic audits."""

    def __init__(
        self,
        sheets: List[SheetRecord],
        views: List[ViewRegion],
        entities: List[ExtractedEntity],
        relations: List[EntityRelation],
    ) -> None:
        self.sheets = sheets
        self.views = views
        self.entities = entities
        self.relations = relations

    def build(self) -> Dict[str, Any]:
        gdts = [e for e in self.entities if e.entity_type == EntityType.GDT_FCF]
        dims = [e for e in self.entities if e.entity_type == EntityType.DIMENSION]
        gdt_to_dim = {r.source_entity_id: r.target_entity_id for r in self.relations if r.relation_type == RelationType.GDT_TO_DIMENSION}
        dim_by_id = {d.entity_id: d for d in dims}

        feature_groups: List[Dict[str, Any]] = []
        for idx, gdt in enumerate(gdts, start=1):
            fg_id = f"FG-{idx:03d}"
            dim_ent = dim_by_id.get(gdt_to_dim.get(gdt.entity_id, ""))
            mod = "MMC" if "Ⓜ" in gdt.raw_text else ("LMC" if "Ⓛ" in gdt.raw_text else "RFS")
            is_hole = bool(dim_ent and ("Ø" in dim_ent.raw_text or "BORE" in dim_ent.raw_text.upper() or "HOLE" in dim_ent.raw_text.upper()))
            vc = compute_virtual_condition(
                dim_ent.nominal if dim_ent else None,
                dim_ent.upper_tol if dim_ent else None,
                dim_ent.lower_tol if dim_ent else None,
                gdt.upper_tol,
                modifier=mod,
                is_internal_hole=is_hole,
            )
            feature_groups.append({
                "fg_id": fg_id,
                "sheet_id": gdt.sheet_id,
                "view_id": gdt.view_id,
                "gdt_entity_id": gdt.entity_id,
                "gdt_text": gdt.raw_text,
                "dimension_entity_id": dim_ent.entity_id if dim_ent else None,
                "dimension_text": dim_ent.raw_text if dim_ent else "",
                "datum_refs": gdt.datum_refs,
                "modifier": mod,
                "virtual_condition": vc,
                "engineering_meaning": gdt.engineering_meaning,
            })

        view_links = [
            {
                "relation_id": r.relation_id,
                "source_sheet_id": r.source_sheet_id,
                "target_sheet_id": r.target_sheet_id,
                "is_cross_page": r.is_cross_page,
                "meaning": r.engineering_meaning,
            }
            for r in self.relations
            if r.relation_type in (RelationType.VIEW_PARENT_CHILD, RelationType.R2_VIEW_DETAIL_HIERARCHY, RelationType.R2_CROSS_SHEET_VIEW_HIERARCHY)
        ]

        return {
            "views": [v.model_dump() for v in self.views],
            "view_hierarchy_links": view_links,
            "feature_groups": feature_groups,
            "summary": {
                "view_count": len(self.views),
                "feature_group_count": len(feature_groups),
                "relation_count": len(self.relations),
                "cross_page_count": sum(1 for r in self.relations if r.is_cross_page),
            },
        }


# ------------------------------------------------------------------
# Core Stage 4B Assignment, Relation Graph & Meaning Synthesizer
# ------------------------------------------------------------------


def _assign_views(
    entities: List[ExtractedEntity],
    views: List[ViewRegion],
    sheet_nums: Dict[str, int],
) -> None:
    views_by_sheet: Dict[str, List[ViewRegion]] = {}
    for v in views:
        views_by_sheet.setdefault(v.sheet_id, []).append(v)

    for ent in entities:
        if ent.entity_type != EntityType.VIEW_LABEL:
            continue
        name, vtype, scale, see_sheet = parse_view_label(ent.raw_text)
        sheet_views = views_by_sheet.get(ent.sheet_id, [])
        if not sheet_views:
            continue
        nearest = min(sheet_views, key=lambda v: _bbox_dist_to_region(ent.global_bbox, v.global_bbox))
        if name:
            nearest.view_name = name
        if vtype:
            nearest.view_type = vtype
        if scale:
            nearest.scale = scale
        if see_sheet:
            nearest.engineering_purpose = f"References Sheet {see_sheet} for {nearest.view_name}"
        elif nearest.view_type == ViewType.SECTION:
            nearest.engineering_purpose = (
                f"{nearest.view_name} (Sheet {sheet_nums.get(ent.sheet_id, '?')}"
                + (f", Scale {nearest.scale}" if nearest.scale else "")
                + ") exposes internal cross-sectional geometry and tolerances."
            )
        elif nearest.view_type == ViewType.DETAIL:
            nearest.engineering_purpose = (
                f"{nearest.view_name} (Sheet {sheet_nums.get(ent.sheet_id, '?')}"
                + (f", Scale {nearest.scale}" if nearest.scale else "")
                + ") provides enlarged clarity on fine features and tolerances."
            )
        ent.view_id = nearest.view_id

    for ent in entities:
        if ent.view_id:
            continue
        sheet_views = views_by_sheet.get(ent.sheet_id, [])
        if not sheet_views:
            continue
        cx, cy = _center(ent.global_bbox)
        enclosing = [v for v in sheet_views if _point_in_bbox(cx, cy, v.global_bbox, margin=60)]
        if enclosing:
            best = min(
                enclosing,
                key=lambda v: (v.global_bbox[2] - v.global_bbox[0]) * (v.global_bbox[3] - v.global_bbox[1]),
            )
            ent.view_id = best.view_id
        else:
            nearest = min(sheet_views, key=lambda v: _bbox_dist_to_region(ent.global_bbox, v.global_bbox))
            ent.view_id = nearest.view_id


def synthesize_meanings(
    sheets: List[SheetRecord],
    views: List[ViewRegion],
    entities: List[ExtractedEntity],
    relations: List[EntityRelation],
) -> None:
    """Populate deterministic plain-English ASME Y14.5 engineering_meaning on all entities."""
    sheet_nums = _sheet_num_map(sheets)
    ent_by_id = {e.entity_id: e for e in entities}
    view_by_id = {v.view_id: v for v in views}

    outgoing: Dict[str, List[EntityRelation]] = {}
    incoming: Dict[str, List[EntityRelation]] = {}
    for rel in relations:
        outgoing.setdefault(rel.source_entity_id, []).append(rel)
        incoming.setdefault(rel.target_entity_id, []).append(rel)

    for ent in entities:
        sh_num = sheet_nums.get(ent.sheet_id, "?")
        v_obj = view_by_id.get(ent.view_id) if ent.view_id else None
        v_label = f"{v_obj.view_name}, " if v_obj else ""

        if ent.entity_type == EntityType.GDT_FCF:
            geom_sym = next((t for t in ent.raw_symbol_tokens if t in GDT_SYMBOL_NAMES and t not in {"Ⓜ", "Ⓛ", "Ⓢ"}), None)
            geom_name = GDT_SYMBOL_NAMES.get(geom_sym, "Geometric Tolerance") if geom_sym else "Geometric Tolerance"
            mod_names = [GDT_SYMBOL_NAMES[t] for t in ent.raw_symbol_tokens if t in {"Ⓜ", "Ⓛ", "Ⓢ"}]
            mod_str = f" at {' / '.join(mod_names)}" if mod_names else ""
            zone_str = (
                f"Ø{ent.upper_tol:g}"
                if ("Ø" in ent.raw_text and ent.upper_tol is not None)
                else (f"{ent.upper_tol:g}" if ent.upper_tol is not None else ent.raw_text)
            )
            dim_rels = [r for r in outgoing.get(ent.entity_id, []) if r.relation_type == RelationType.GDT_TO_DIMENSION]
            if dim_rels:
                dim_ent = ent_by_id.get(dim_rels[0].target_entity_id)
                feat_str = f"feature {dim_ent.raw_text}" if dim_ent else "the associated feature"
            else:
                feat_str = "the associated feature"

            dat_rels = [r for r in outgoing.get(ent.entity_id, []) if r.relation_type == RelationType.GDT_TO_DATUM]
            if dat_rels:
                dat_parts = []
                for dr in dat_rels:
                    d_ent = ent_by_id.get(dr.target_entity_id)
                    d_letter = _canonical_datum_letter(d_ent.raw_text) if d_ent else "?"
                    d_sh = sheet_nums.get(dr.target_sheet_id, "?")
                    dat_parts.append(f"{dr.role_label} [{d_letter}] (Sheet {d_sh})")
                dat_str = ", located relative to " + " and ".join(dat_parts)
            else:
                dat_str = ""

            ent.engineering_meaning = (
                f"Controls the {geom_name} of {feat_str} ({v_label}Sheet {sh_num}) "
                f"within a {zone_str} tolerance zone{mod_str}{dat_str}."
            )

        elif ent.entity_type == EntityType.DIMENSION:
            prefix = "Diameter " if "Ø" in ent.raw_text else ("Radius " if ent.raw_text.strip().startswith("R") else "Linear/Feature ")
            tol_desc = _format_tol(ent)
            gdt_in = [r for r in incoming.get(ent.entity_id, []) if r.relation_type == RelationType.GDT_TO_DIMENSION]
            gdt_note = f" Controlled by {len(gdt_in)} GD&T Feature Control Frame(s)." if gdt_in else ""
            ent.engineering_meaning = f"{prefix}dimension {tol_desc} ({v_label}Sheet {sh_num}).{gdt_note}"

        elif ent.entity_type == EntityType.DATUM:
            letter = _canonical_datum_letter(ent.raw_text) or ent.raw_text.strip()
            refs = [r for r in incoming.get(ent.entity_id, []) if r.relation_type == RelationType.GDT_TO_DATUM]
            ent.engineering_meaning = (
                f"Datum Feature [{letter}] defined on {v_label}Sheet {sh_num}; "
                f"referenced by {len(refs)} GD&T control frame(s) across the package."
            )

        elif ent.entity_type == EntityType.VIEW_LABEL:
            ent.engineering_meaning = (
                v_obj.engineering_purpose if (v_obj and v_obj.engineering_purpose) else f"View callout '{ent.raw_text}' on Sheet {sh_num}."
            )

        elif ent.entity_type == EntityType.SECTION_LINE:
            child_rels = [r for r in outgoing.get(ent.entity_id, []) if r.relation_type == RelationType.VIEW_PARENT_CHILD]
            if child_rels:
                c_sh = sheet_nums.get(child_rels[0].target_sheet_id, "?")
                ent.engineering_meaning = f"Cutting/detail callout '{ent.raw_text}' on Sheet {sh_num} projecting to Sheet {c_sh}."
            else:
                ent.engineering_meaning = f"Cutting/detail callout '{ent.raw_text}' on Sheet {sh_num} (unresolved target view)."

        elif ent.entity_type == EntityType.BALLOON:
            bom_rels = [r for r in outgoing.get(ent.entity_id, []) if r.relation_type == RelationType.BALLOON_TO_BOM]
            if bom_rels:
                bom_ent = ent_by_id.get(bom_rels[0].target_entity_id)
                ent.engineering_meaning = (
                    f"Item callout ({ent.raw_text.strip()}) mapped to BOM row '{bom_ent.raw_text}'."
                    if bom_ent
                    else f"Item callout {ent.raw_text}."
                )
            else:
                ent.engineering_meaning = f"Item callout ({ent.raw_text.strip()}) on Sheet {sh_num} without matched BOM row."

        elif ent.entity_type == EntityType.BOM_ROW:
            b_in = [r for r in incoming.get(ent.entity_id, []) if r.relation_type == RelationType.BALLOON_TO_BOM]
            ent.engineering_meaning = f"Parts list entry '{ent.raw_text}' ({len(b_in)} linked callout balloon(s))."

        elif ent.entity_type == EntityType.NOTE:
            ent.engineering_meaning = f"General/flag engineering specification on Sheet {sh_num}: {ent.raw_text}"

        else:
            ent.engineering_meaning = f"{ent.entity_type.value} on Sheet {sh_num}: {ent.raw_text}"


def build_relation_graph(
    package_id: str,
    sheets: List[SheetRecord],
    views: List[ViewRegion],
    entities: List[ExtractedEntity],
    cfg: PipelineConfig,
) -> List[EntityRelation]:
    """Build intra-sheet & cross-page Spatial-Semantic Relation Graph and synthesize Engineering Meaning."""
    sheet_nums = _sheet_num_map(sheets)
    _assign_views(entities, views, sheet_nums)

    relations: List[EntityRelation] = []
    view_by_id = {v.view_id: v for v in views}

    datums = [e for e in entities if e.entity_type == EntityType.DATUM]
    dims = [e for e in entities if e.entity_type == EntityType.DIMENSION]
    gdts = [e for e in entities if e.entity_type == EntityType.GDT_FCF]
    balloons = [e for e in entities if e.entity_type == EntityType.BALLOON]
    bom_rows = [e for e in entities if e.entity_type == EntityType.BOM_ROW]
    notes = [e for e in entities if e.entity_type == EntityType.NOTE]
    view_labels = [e for e in entities if e.entity_type == EntityType.VIEW_LABEL]
    section_lines = [e for e in entities if e.entity_type == EntityType.SECTION_LINE]

    datum_map: Dict[str, List[ExtractedEntity]] = {}
    for d in datums:
        letter = _canonical_datum_letter(d.raw_text)
        if letter:
            datum_map.setdefault(letter, []).append(d)

    # 1. GDT_TO_DATUM
    role_names = ["Primary Datum", "Secondary Datum", "Tertiary Datum"]
    for gdt in gdts:
        refs = gdt.datum_refs or extract_datum_refs(gdt.raw_text)
        if not gdt.datum_refs and refs:
            gdt.datum_refs = refs
        for idx, letter in enumerate(refs[:3]):
            candidates = datum_map.get(letter.upper(), [])
            if not candidates:
                continue
            same_sheet = [c for c in candidates if c.sheet_id == gdt.sheet_id]
            target = min(same_sheet, key=lambda c: _dist(gdt.global_bbox, c.global_bbox)) if same_sheet else candidates[0]
            is_cross = gdt.sheet_id != target.sheet_id
            role = role_names[idx] if idx < len(role_names) else f"Datum {idx + 1}"
            relations.append(
                EntityRelation(
                    relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                    package_id=package_id,
                    relation_type=RelationType.GDT_TO_DATUM,
                    source_entity_id=gdt.entity_id,
                    source_sheet_id=gdt.sheet_id,
                    target_entity_id=target.entity_id,
                    target_sheet_id=target.sheet_id,
                    is_cross_page=is_cross,
                    role_label=role,
                    engineering_meaning=(
                        f"{gdt.raw_text} (Sheet {sheet_nums.get(gdt.sheet_id, '?')}) references "
                        f"{role} [{letter}] on Sheet {sheet_nums.get(target.sheet_id, '?')}."
                    ),
                    confidence=0.95 if not is_cross else 0.90,
                )
            )

    # 2. GDT_TO_DIMENSION
    max_gdt_dim = float(cfg.relations.gdt_dim_max_dist_px)
    for gdt in gdts:
        same_sheet_dims = [d for d in dims if d.sheet_id == gdt.sheet_id]
        if not same_sheet_dims:
            continue
        same_view_dims = [d for d in same_sheet_dims if d.view_id and d.view_id == gdt.view_id]
        pool = same_view_dims or same_sheet_dims

        def _stack_score(dim_ent: ExtractedEntity) -> float:
            d = _dist(gdt.global_bbox, dim_ent.global_bbox)
            gx, gy = _center(gdt.global_bbox)
            dx, dy = _center(dim_ent.global_bbox)
            vertical_bonus = 0.65 if (abs(gx - dx) < 80 and 0 < (gy - dy) < max_gdt_dim) else 1.0
            return d * vertical_bonus

        best_dim = min(pool, key=_stack_score)
        if _dist(gdt.global_bbox, best_dim.global_bbox) <= max_gdt_dim * 2.0 or same_view_dims:
            relations.append(
                EntityRelation(
                    relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                    package_id=package_id,
                    relation_type=RelationType.GDT_TO_DIMENSION,
                    source_entity_id=gdt.entity_id,
                    source_sheet_id=gdt.sheet_id,
                    target_entity_id=best_dim.entity_id,
                    target_sheet_id=best_dim.sheet_id,
                    is_cross_page=False,
                    role_label="Controls Feature",
                    engineering_meaning=(
                        f"GD&T frame {gdt.raw_text} directly controls toleranced feature {best_dim.raw_text} "
                        f"on Sheet {sheet_nums.get(gdt.sheet_id, '?')}."
                    ),
                    confidence=0.90,
                )
            )

    # 3. DATUM_TO_FEATURE
    max_dat_feat = float(cfg.relations.datum_feature_max_dist_px)
    for dat in datums:
        pool = [d for d in dims if d.sheet_id == dat.sheet_id and (not dat.view_id or d.view_id == dat.view_id)]
        if not pool:
            continue
        best_dim = min(pool, key=lambda d: _dist(dat.global_bbox, d.global_bbox))
        if _dist(dat.global_bbox, best_dim.global_bbox) <= max_dat_feat:
            letter = _canonical_datum_letter(dat.raw_text) or dat.raw_text
            relations.append(
                EntityRelation(
                    relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                    package_id=package_id,
                    relation_type=RelationType.DATUM_TO_FEATURE,
                    source_entity_id=dat.entity_id,
                    source_sheet_id=dat.sheet_id,
                    target_entity_id=best_dim.entity_id,
                    target_sheet_id=best_dim.sheet_id,
                    is_cross_page=False,
                    role_label="Datum Feature",
                    engineering_meaning=(
                        f"Datum [{letter}] is physically established by feature dimension {best_dim.raw_text} "
                        f"on Sheet {sheet_nums.get(dat.sheet_id, '?')}."
                    ),
                    confidence=0.86,
                )
            )

    # 4. VIEW_PARENT_CHILD
    label_by_key: Dict[str, ExtractedEntity] = {}
    for vl in view_labels:
        name, _, _, _ = parse_view_label(vl.raw_text)
        if name:
            key = _canonical_section_key(name)
            if key:
                label_by_key[key] = vl
            label_by_key[name.upper()] = vl

    for sl in section_lines:
        key = _canonical_section_key(sl.raw_text)
        target_vl = label_by_key.get(key) if key else None
        if not target_vl:
            m_sh = SEE_SHEET_RE.search(sl.raw_text)
            if m_sh:
                tgt_num = int(m_sh.group(1))
                tgt_vls = [vl for vl in view_labels if sheet_nums.get(vl.sheet_id) == tgt_num]
                if tgt_vls:
                    target_vl = tgt_vls[0]
        if target_vl and target_vl.entity_id != sl.entity_id:
            if target_vl.view_id and sl.view_id and target_vl.view_id in view_by_id:
                view_by_id[target_vl.view_id].parent_view_id = sl.view_id
            is_cross = sl.sheet_id != target_vl.sheet_id
            src_vname = view_by_id[sl.view_id].view_name if sl.view_id in view_by_id else "Parent View"
            tgt_vname = view_by_id[target_vl.view_id].view_name if target_vl.view_id in view_by_id else target_vl.raw_text
            relations.append(
                EntityRelation(
                    relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                    package_id=package_id,
                    relation_type=RelationType.VIEW_PARENT_CHILD,
                    source_entity_id=sl.entity_id,
                    source_sheet_id=sl.sheet_id,
                    target_entity_id=target_vl.entity_id,
                    target_sheet_id=target_vl.sheet_id,
                    is_cross_page=is_cross,
                    role_label="Parent Section/Detail Cut",
                    engineering_meaning=(
                        f"{tgt_vname} (Sheet {sheet_nums.get(target_vl.sheet_id, '?')}) cuts/enlarges from "
                        f"{src_vname} (Sheet {sheet_nums.get(sl.sheet_id, '?')})."
                    ),
                    confidence=0.92,
                )
            )

    # 5. BALLOON_TO_BOM
    bom_by_item: Dict[str, ExtractedEntity] = {}
    for row in bom_rows:
        m = BOM_ITEM_RE.match(row.raw_text)
        if m:
            bom_by_item[str(int(m.group(1)))] = row
    for bal in balloons:
        m = BALLOON_RE.match(bal.raw_text)
        if not m:
            continue
        item_num = str(int(m.group(1)))
        tgt_row = bom_by_item.get(item_num)
        if tgt_row:
            is_cross = bal.sheet_id != tgt_row.sheet_id
            relations.append(
                EntityRelation(
                    relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                    package_id=package_id,
                    relation_type=RelationType.BALLOON_TO_BOM,
                    source_entity_id=bal.entity_id,
                    source_sheet_id=bal.sheet_id,
                    target_entity_id=tgt_row.entity_id,
                    target_sheet_id=tgt_row.sheet_id,
                    is_cross_page=is_cross,
                    role_label=f"BOM Item {item_num}",
                    engineering_meaning=(
                        f"Balloon ({item_num}) on Sheet {sheet_nums.get(bal.sheet_id, '?')} resolves to "
                        f"BOM entry '{tgt_row.raw_text}' on Sheet {sheet_nums.get(tgt_row.sheet_id, '?')}."
                    ),
                    confidence=0.93,
                )
            )

    # 6. NOTE_TO_FEATURE
    note_by_flag: Dict[str, ExtractedEntity] = {}
    for n in notes:
        m = FLAG_NOTE_RE.search(n.raw_text)
        if m:
            note_by_flag[m.group(1)] = n
    for feat in [*dims, *gdts]:
        for flag_id in FLAG_NOTE_RE.findall(feat.raw_text):
            n_ent = note_by_flag.get(flag_id)
            if n_ent:
                is_cross = n_ent.sheet_id != feat.sheet_id
                relations.append(
                    EntityRelation(
                        relation_id=f"rel_{uuid.uuid4().hex[:10]}",
                        package_id=package_id,
                        relation_type=RelationType.NOTE_TO_FEATURE,
                        source_entity_id=n_ent.entity_id,
                        source_sheet_id=n_ent.sheet_id,
                        target_entity_id=feat.entity_id,
                        target_sheet_id=feat.sheet_id,
                        is_cross_page=is_cross,
                        role_label=f"Flag Note [{flag_id}]",
                        engineering_meaning=(
                            f"Flag note [{flag_id}] applies requirement '{n_ent.raw_text}' to {feat.raw_text}."
                        ),
                        confidence=0.88,
                    )
                )

    synthesize_meanings(sheets, views, entities, relations)
    return relations


# ------------------------------------------------------------------
# ENG-TILER Cross-Page Relational Engine (R1..R5 & Master Balloons)
# ------------------------------------------------------------------


class CrossPageRelationalEngine:
    """Analyzes multi-sheet packages: master balloons M-001..M-NNN & R1..R5 cross-sheet links."""

    def analyze(
        self,
        sheets: List[SheetRecord],
        entities: List[ExtractedEntity],
        relations: List[EntityRelation],
    ) -> Dict[str, Any]:
        sheet_nums = _sheet_num_map(sheets)
        master_items: List[Dict[str, Any]] = []
        r_links: List[Dict[str, Any]] = []

        # Assign sequential master balloon numbers (#1..#N / M-001..M-NNN)
        inspectables = [
            e for e in entities
            if e.entity_type in (EntityType.DIMENSION, EntityType.GDT_FCF, EntityType.DATUM, EntityType.SURFACE_FINISH, EntityType.THREAD_CALLOUT, EntityType.CHAMFER_FILLET)
        ]
        inspectables.sort(key=lambda e: (sheet_nums.get(e.sheet_id, 1), e.global_bbox[1], e.global_bbox[0]))
        for idx, ent in enumerate(inspectables, start=1):
            s_no = sheet_nums.get(ent.sheet_id, 1)
            master_items.append({
                "master_balloon_no": idx,
                "master_uid": f"M-{idx:03d}",
                "scoped_uid": f"S{s_no}__{ent.entity_id}",
                "sheet_number": s_no,
                "entity_id": ent.entity_id,
                "entity_type": ent.entity_type.value,
                "raw_text": ent.raw_text,
            })

        # Map relations to R1..R5 tags
        for r in relations:
            tag = r.relation_type.value
            if r.relation_type == RelationType.GDT_TO_DATUM:
                tag = "R1_DATUM_PRECEDENCE"
            elif r.relation_type == RelationType.VIEW_PARENT_CHILD:
                tag = "R2_CROSS_SHEET_VIEW_HIERARCHY" if r.is_cross_page else "R2_VIEW_DETAIL_HIERARCHY"
            elif r.relation_type == RelationType.GDT_TO_DIMENSION:
                tag = "R3_FEATURE_TO_FCF_STACK"
            elif r.relation_type == RelationType.NOTE_TO_FEATURE:
                tag = "R5_CROSS_SHEET_FLAG_NOTE" if r.is_cross_page else "R5_NOTE_TO_FEATURE_GOVERNANCE"
            r_links.append({
                "relation_id": r.relation_id,
                "r_code": tag,
                "is_cross_page": r.is_cross_page,
                "source_sheet": sheet_nums.get(r.source_sheet_id, 1),
                "target_sheet": sheet_nums.get(r.target_sheet_id, 1),
                "meaning": r.engineering_meaning,
            })

        # R4: Cross-sheet shared diameter tolerance conflict check
        diam_by_nom: Dict[float, List[ExtractedEntity]] = {}
        for d in entities:
            if d.entity_type == EntityType.DIMENSION and "Ø" in d.raw_text and d.nominal is not None:
                diam_by_nom.setdefault(round(d.nominal, 3), []).append(d)
        for nom, group in diam_by_nom.items():
            distinct_sheets = {sheet_nums.get(x.sheet_id, 1) for x in group}
            if len(distinct_sheets) > 1:
                tols = {(x.upper_tol, x.lower_tol) for x in group}
                r_code = "R4_CROSS_SHEET_TOL_CONFLICT" if len(tols) > 1 else "R4_CROSS_SHEET_SHARED_DIAMETER"
                r_links.append({
                    "relation_id": f"r4_{uuid.uuid4().hex[:8]}",
                    "r_code": r_code,
                    "is_cross_page": True,
                    "source_sheet": min(distinct_sheets),
                    "target_sheet": max(distinct_sheets),
                    "meaning": f"Shared Ø{nom:g} feature appears across Sheets {sorted(distinct_sheets)} ({'tolerance mismatch' if len(tols) > 1 else 'consistent tolerances'}).",
                })

        narrative = synthesize_executive_narrative(sheets, master_items, r_links)
        return {
            "master_items": master_items,
            "r_links": r_links,
            "executive_narrative": narrative,
        }


def synthesize_executive_narrative(
    sheets: List[SheetRecord],
    master_items: List[Dict[str, Any]],
    r_links: List[Dict[str, Any]],
) -> str:
    cross_cnt = sum(1 for r in r_links if r.get("is_cross_page"))
    r4_conflicts = sum(1 for r in r_links if r.get("r_code") == "R4_CROSS_SHEET_TOL_CONFLICT")
    return (
        f"Package contains {len(sheets)} sheet(s) with {len(master_items)} sequentially ballooned inspection characteristics "
        f"(M-001..M-{len(master_items):03d}) and {len(r_links)} semantic relationships ({cross_cnt} cross-sheet). "
        + (f"WARNING: {r4_conflicts} cross-sheet tolerance conflict(s) detected." if r4_conflicts else "No cross-sheet tolerance conflicts detected.")
    )
