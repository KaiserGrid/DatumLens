"""Stage 4: Ink-Gate Verification, Coordinate Un-Rotation, Authoritative Vector Fusion & IoU Dedup."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidfuzz import fuzz

from engpipe.schemas import (
    BBox,
    BBoxMM,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    TileRecord,
    TilingMode,
)
from engpipe.stage0_ingest import ensure_bgr_3d, pad_to_48_quantum
from engpipe.text_parsers import VIEW_LABEL_RE, extract_datum_refs, parse_dimension_values

TIER_PRIORITY: Dict[ExtractorTier, int] = {
    ExtractorTier.HITL_HUMAN: 5,
    ExtractorTier.VECTOR: 4,
    ExtractorTier.REMOTE_VLM: 3,
    ExtractorTier.LFM_3VL: 2,
    ExtractorTier.INDRA_OCR: 1,
}

TILING_PRIORITY: Dict[Optional[TilingMode], int] = {
    TilingMode.MICRO_RECOVERY: 4,
    TilingMode.STRUCTURAL_ROI: 3,
    TilingMode.PROPOSAL_CROP: 3,
    TilingMode.ADAPTIVE_FINE: 2,
    TilingMode.ADAPTIVE_COARSE: 1,
    None: 0,
}

DOUBLE_DOT_RE = re.compile(r"([ØR])\.(\d+\.\d+)")
TRAILING_TRUNC_RE = re.compile(r"(?:\bRE$|[±+\-/]$|±0$)")


@dataclass
class GlobalEntityRecord:
    text: str
    category: str
    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    confidence: float = 0.85
    source_tile_id: str = ""
    source_tier: str = "LFM_3VL"
    zone: str = ""
    in_interior_core: bool = True
    is_seam_clipped: bool = False
    ink_pixel_count: int = 0
    rank_weight: int = 2


# ------------------------------------------------------------------
# ENG-TILER Image Prep, Glyph Ink Mask & Hard Whitespace Gate
# ------------------------------------------------------------------


def prepare_tile_image_for_vlm(
    rotate_90_cw: bool,
    img_bgr: np.ndarray,
    valid_w: int,
    valid_h: int,
) -> Tuple[np.ndarray, int, int]:
    """Rotate vertical tiles +90 CW and re-pad to 48px quantum -> (padded_bgr, new_valid_w, new_valid_h)."""
    cropped = ensure_bgr_3d(img_bgr)[:valid_h, :valid_w]
    if rotate_90_cw:
        cropped = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)
    padded, nw, nh = pad_to_48_quantum(cropped)
    return padded, nw, nh


def build_tile_glyph_ink_mask(
    img_bgr: np.ndarray,
    valid_w: int,
    valid_h: int,
    eff_px_per_mm: float = 17.7,
) -> np.ndarray:
    """Compute chroma-aware, long-line-suppressed glyph ink mask over the valid tile region."""
    bgr = ensure_bgr_3d(img_bgr)[:valid_h, :valid_w]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    color_mask = (hsv[:, :, 1] > 24) & (hsv[:, :, 2] < 248)
    if np.any(color_mask):
        min_ch = np.min(bgr, axis=2)
        gray = gray.copy()
        gray[color_mask] = np.minimum(gray[color_mask], min_ch[color_mask])

    _, bw = cv2.threshold(gray, 205, 255, cv2.THRESH_BINARY_INV)
    long_len = max(24, int(round(14.0 * eff_px_per_mm)))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long_len, 1)))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, long_len)))
    glyph_ink = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.bitwise_or(h_lines, v_lines)))
    return glyph_ink


def verify_and_snap_box_to_ink(
    ux0: float,
    uy0: float,
    ux1: float,
    uy1: float,
    glyph_ink: np.ndarray,
    valid_w: int,
    valid_h: int,
    eff_px_per_mm: float = 17.7,
) -> Optional[Tuple[int, int, int, int, int]]:
    """Hard whitespace gate (<12 px or <0.008 density -> None) + transposed coord recovery -> (x0,y0,x1,y1,ink_px)."""
    def _eval(ax0: float, ay0: float, ax1: float, ay1: float) -> Tuple[int, int, int, int, int, float]:
        x0 = max(0, min(valid_w - 1, int(math.floor(min(ax0, ax1) * valid_w / 1000.0))))
        y0 = max(0, min(valid_h - 1, int(math.floor(min(ay0, ay1) * valid_h / 1000.0))))
        x1 = max(x0 + 1, min(valid_w, int(math.ceil(max(ax0, ax1) * valid_w / 1000.0))))
        y1 = max(y0 + 1, min(valid_h, int(math.ceil(max(ay0, ay1) * valid_h / 1000.0))))
        patch = glyph_ink[y0:y1, x0:x1]
        ink_px = int(np.sum(patch > 0))
        dens = float(ink_px / max(patch.size, 1))
        return x0, y0, x1, y1, ink_px, dens

    x0, y0, x1, y1, ink_px, dens = _eval(ux0, uy0, ux1, uy1)
    if ink_px < 12 or dens < 0.008:
        # Try transposed coordinates recovery
        tx0, ty0, tx1, ty1, tink, tdens = _eval(uy0, ux0, uy1, ux1)
        if tink >= 20 and tdens >= 0.015 and tink > ink_px * 2:
            x0, y0, x1, y1, ink_px, dens = tx0, ty0, tx1, ty1, tink, tdens
        else:
            return None

    # Snap tightly to foreground ink within small margin
    pad = max(2, int(round(1.0 * eff_px_per_mm)))
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(valid_w, x1 + pad), min(valid_h, y1 + pad)
    ys, xs = np.where(glyph_ink[sy0:sy1, sx0:sx1] > 0)
    if len(xs) >= 12:
        x0 = sx0 + int(xs.min())
        x1 = sx0 + int(xs.max()) + 1
        y0 = sy0 + int(ys.min())
        y1 = sy0 + int(ys.max()) + 1
    return (x0, y0, x1, y1, ink_px)


# ------------------------------------------------------------------
# Coordinate Un-Rotation, Sanitization & Micro-Recovery Helpers
# ------------------------------------------------------------------


def clean_demoted_dimension_text(text: str) -> str:
    """Fix common OCR/VLM double-dot glitches like Ø.4.8 -> Ø4.8."""
    return DOUBLE_DOT_RE.sub(r"\1\2", text.strip())


def is_plausible_fcf_string(text: str) -> bool:
    if "|" not in text and not any(c in text for c in "⌖⊥∥◎○⌒⌓∠↗⌰⏥⏤⌭"):
        return False
    return bool(re.search(r"\d", text))


def needs_truncation_recovery(text: str, is_seam_clipped: bool) -> bool:
    s = text.strip()
    if is_seam_clipped:
        return True
    return bool(TRAILING_TRUNC_RE.search(s))


def sanitize_entity_on_sheet(ent: ExtractedEntity) -> ExtractedEntity:
    """Apply ASME Y14.5 FCF plausibility gate, double-dot fix, and view/scale routing."""
    txt = clean_demoted_dimension_text(ent.raw_text)
    ent.raw_text = txt
    if VIEW_LABEL_RE.search(txt):
        ent.entity_type = EntityType.VIEW_LABEL
    elif ent.entity_type == EntityType.GDT_FCF and not is_plausible_fcf_string(txt):
        ent.entity_type = EntityType.DIMENSION
        nom, up, lo = parse_dimension_values(txt)
        if nom is not None:
            ent.nominal, ent.upper_tol, ent.lower_tol = nom, up, lo
    elif ent.entity_type == EntityType.GDT_FCF and not ent.datum_refs:
        ent.datum_refs = extract_datum_refs(txt)
    return ent


def project_entity_to_sheet_mm(
    ux0: float,
    uy0: float,
    ux1: float,
    uy1: float,
    tile_bbox_mm: BBoxMM,
    valid_w: int,
    valid_h: int,
    rotate_90_cw: bool,
    glyph_ink: Optional[np.ndarray] = None,
    eff_px_per_mm: float = 17.7,
) -> Optional[Tuple[BBoxMM, int, bool]]:
    """Map 0..1000 VLM box -> pixels -> ink gate -> inverse-rotate +90 CW -> sheet mm."""
    if glyph_ink is not None:
        snapped = verify_and_snap_box_to_ink(ux0, uy0, ux1, uy1, glyph_ink, valid_w, valid_h, eff_px_per_mm)
        if snapped is None:
            return None
        px0, py0, px1, py1, ink_px = snapped
    else:
        px0 = max(0, min(valid_w - 1, int(round(min(ux0, ux1) * valid_w / 1000.0))))
        py0 = max(0, min(valid_h - 1, int(round(min(uy0, uy1) * valid_h / 1000.0))))
        px1 = max(px0 + 1, min(valid_w, int(round(max(ux0, ux1) * valid_w / 1000.0))))
        py1 = max(py0 + 1, min(valid_h, int(round(max(uy0, uy1) * valid_h / 1000.0))))
        ink_px = 100

    # Inverse of +90 deg CW rotation: (rx, ry) in (new_w=orig_h, new_h=orig_w) -> (x=ry, y=orig_h - rx)
    if rotate_90_cw:
        orig_h = valid_w
        orig_w = valid_h
        ox0, ox1 = py0, py1
        oy0, oy1 = orig_h - px1, orig_h - px0
        w_den, h_den = max(1, orig_w), max(1, orig_h)
    else:
        ox0, oy0, ox1, oy1 = px0, py0, px1, py1
        w_den, h_den = max(1, valid_w), max(1, valid_h)

    margin_px = max(4, int(round(1.5 * eff_px_per_mm)))
    is_clipped = ox0 <= margin_px or oy0 <= margin_px or ox1 >= (w_den - margin_px) or oy1 >= (h_den - margin_px)

    tx0, ty0, tx1, ty1 = tile_bbox_mm
    tw_mm = tx1 - tx0
    th_mm = ty1 - ty0
    gx0 = tx0 + (ox0 / w_den) * tw_mm
    gy0 = ty0 + (oy0 / h_den) * th_mm
    gx1 = tx0 + (ox1 / w_den) * tw_mm
    gy1 = ty0 + (oy1 / h_den) * th_mm
    return (round(gx0, 3), round(gy0, 3), round(gx1, 3), round(gy1, 3)), ink_px, is_clipped


# ------------------------------------------------------------------
# IoU Deduplication & Cross-Tile Arbitration / Authoritative Vector Fusion
# ------------------------------------------------------------------


def compute_iou(a: BBox, b: BBox) -> float:
    """Compute intersection-over-union of two (x1, y1, x2, y2) bounding boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _boxes_overlap_or_contained(a: BBox, b: BBox, min_ratio: float = 0.45) -> bool:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return False
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / float(area_a + area_b - inter)
    containment = inter / float(min(area_a, area_b))
    return iou > min_ratio or containment >= 0.78


def project_local_bbox(local_bbox: BBox, tile: TileRecord) -> Tuple[BBox, int]:
    """Project tile-local bbox into global sheet coordinates and compute min distance to tile edge."""
    tx1, ty1, tx2, ty2 = tile.global_bbox
    tw = max(1, tx2 - tx1)
    th = max(1, ty2 - ty1)

    lx1, ly1, lx2, ly2 = local_bbox
    gx1 = max(tx1, min(tx2, tx1 + lx1))
    gy1 = max(ty1, min(ty2, ty1 + ly1))
    gx2 = max(gx1 + 1, min(tx2, tx1 + lx2))
    gy2 = max(gy1 + 1, min(ty2, ty1 + ly2))

    dist_edge = min(
        max(0, lx1),
        max(0, ly1),
        max(0, tw - lx2),
        max(0, th - ly2),
    )
    return (gx1, gy1, gx2, gy2), int(dist_edge)


def _rank_key(ent: ExtractedEntity) -> Tuple[int, int, int, float, int]:
    """Deterministic tie-breaking key: tier > tiling mode > edge dist > confidence > text completeness."""
    return (
        TIER_PRIORITY.get(ent.extractor_tier, 0),
        TILING_PRIORITY.get(ent.tiling_mode, 0),
        ent.dist_to_tile_edge_px,
        ent.confidence,
        len((ent.raw_text or "").strip()),
    )


def _text_compatible_for_merge(a: ExtractedEntity, b: ExtractedEntity) -> bool:
    ta = (a.raw_text or "").strip().upper()
    tb = (b.raw_text or "").strip().upper()
    if not ta or not tb:
        return True
    if ta in tb or tb in ta:
        return True
    if fuzz.ratio(ta, tb) >= 35.0:
        return True
    # Allow high IoU merges across tiers regardless of garbled OCR
    return compute_iou(a.global_bbox, b.global_bbox) > 0.45


def fuse_entities(
    entities: List[ExtractedEntity],
    iou_threshold: float = 0.45,
) -> List[ExtractedEntity]:
    """Deduplicate overlapping detections per sheet via IoU > threshold, containment, & Levenshtein check."""
    by_sheet: Dict[str, List[ExtractedEntity]] = defaultdict(list)
    for ent in entities:
        by_sheet[ent.sheet_id].append(sanitize_entity_on_sheet(ent))

    fused: List[ExtractedEntity] = []
    for sheet_id in sorted(by_sheet.keys()):
        candidates = sorted(by_sheet[sheet_id], key=_rank_key, reverse=True)
        kept: List[ExtractedEntity] = []
        for cand in candidates:
            duplicate = False
            for k in kept:
                if _boxes_overlap_or_contained(cand.global_bbox, k.global_bbox, min_ratio=iou_threshold) and _text_compatible_for_merge(cand, k):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        fused.extend(sorted(kept, key=lambda e: (e.global_bbox[1], e.global_bbox[0])))

    return fused
