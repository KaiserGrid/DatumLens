"""Stage 1: HybridEngineeringTiler + Native-Res Adaptive Hybrid Tiling & Hatch-Free Masks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from engpipe.config import PipelineConfig
from engpipe.schemas import (
    BBox,
    BBoxMM,
    ExtractedEntity,
    RouteLabel,
    SheetRecord,
    TileRecord,
    TileStage,
    TilingMode,
    ViewRegion,
    ViewType,
)
from engpipe.stage0_ingest import DrawingDocument, SourceKind, VectorTextAnchor

BORDER_ZONE_RE = re.compile(r"^(?:\d{1,2}|[A-HJ-NP-Z])$")
DISCLAIMER_RE = re.compile(r"(?:PROPRIETARY|CONFIDENTIAL|UNLESS OTHERWISE SPECIFIED|DO NOT SCALE)", re.IGNORECASE)


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    stage: TileStage
    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    target_dpi: int
    guard_margin_mm: float = 3.0
    detail_upscale: bool = False
    complexity_score: float = 0.0
    rotate_90_cw: bool = False


def compute_ink_and_edge_density(gray_crop: np.ndarray) -> Tuple[float, float]:
    """Compute ink pixel ratio and Canny edge density on an 8-bit grayscale crop."""
    if gray_crop.size == 0:
        return 0.0, 0.0
    ink_density = float(np.mean(gray_crop < 205))
    edges = cv2.Canny(gray_crop, 50, 150)
    edge_density = float(np.mean(edges > 0))
    return ink_density, edge_density


def _sliding_starts(total_len: int, win: int, overlap_ratio: float) -> List[int]:
    if total_len <= win:
        return [0]
    stride = max(1, int(round(win * (1.0 - overlap_ratio))))
    starts = list(range(0, max(1, total_len - win + 1), stride))
    last = total_len - win
    if not starts or starts[-1] < last:
        starts.append(last)
    return starts


# ------------------------------------------------------------------
# ENG-TILER Hatch-Free Glyph Mask, FCF Detector & Vector Proposals
# ------------------------------------------------------------------


def build_scout_glyph_mask(scout_gray: np.ndarray, width_mm: float, height_mm: float) -> np.ndarray:
    """Suppress orthogonal (~24mm) and +-45deg diagonal (~8mm) cross-hatching before island/complexity scoring."""
    h, w = scout_gray.shape[:2]
    px_per_mm = w / max(width_mm, 1e-6)
    _, bw = cv2.threshold(scout_gray, 210, 255, cv2.THRESH_BINARY_INV)

    # Orthogonal long line removal (~24 mm)
    orth_len = max(15, int(round(24.0 * px_per_mm)))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (orth_len, 1)))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, orth_len)))

    # +-45 deg diagonal hatching removal (~8 mm)
    diag_len = max(7, int(round(8.0 * px_per_mm))) | 1
    k45 = np.eye(diag_len, dtype=np.uint8)
    k135 = np.fliplr(k45)
    d45 = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k45)
    d135 = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k135)

    hatch_and_lines = cv2.bitwise_or(cv2.bitwise_or(h_lines, v_lines), cv2.bitwise_or(d45, d135))
    glyphs = cv2.bitwise_and(bw, cv2.bitwise_not(hatch_and_lines))
    return glyphs


class HybridEngineeringTiler:
    """Unified tiler implementing ENG-TILER Stages 0/1P/1/2/3A/3B + adaptive density fallback."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.preset = cfg.density_preset
        self.last_plan_mode: str = "raster_glyph_grid"
        self.last_fcf_boxes_mm: List[BBoxMM] = []
        self.last_tb_boxes_mm: List[BBoxMM] = []

    def _resolve_interior_bounds_mm(self, doc: DrawingDocument) -> BBoxMM:
        if doc.inner_frame_bbox_mm:
            return doc.inner_frame_bbox_mm
        mx = min(15.0, doc.width_mm * 0.03)
        my = min(15.0, doc.height_mm * 0.03)
        return (mx, my, max(mx + 10.0, doc.width_mm - mx), max(my + 10.0, doc.height_mm - my))

    def _filter_interior_anchors(
        self, anchors: List[VectorTextAnchor], bounds_mm: BBoxMM
    ) -> List[VectorTextAnchor]:
        bx0, by0, bx1, by1 = bounds_mm
        kept: List[VectorTextAnchor] = []
        for a in anchors:
            cx = (a.x0_mm + a.x1_mm) * 0.5
            cy = (a.y0_mm + a.y1_mm) * 0.5
            txt = a.text.strip()
            if not txt:
                continue
            # Drop border zone numbers outside interior frame
            if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
                if BORDER_ZONE_RE.match(txt):
                    continue
            # Drop small legal/proprietary disclaimer boilerplate
            if a.font_size_pt < 7.5 and DISCLAIMER_RE.search(txt):
                continue
            kept.append(a)
        return kept

    def detect_fcf_candidate_boxes(self, doc: DrawingDocument, scout_gray: np.ndarray) -> List[BBoxMM]:
        """Combine vector_fcf_frames + OpenCV morphology (8..95mm x 2.4..20mm) and split stacked double-tiers."""
        boxes: List[BBoxMM] = [f.bbox_mm for f in doc.vector_fcf_frames]
        h, w = scout_gray.shape[:2]
        px_per_mm_x = w / max(doc.width_mm, 1e-6)
        px_per_mm_y = h / max(doc.height_mm, 1e-6)

        _, bw = cv2.threshold(scout_gray, 205, 255, cv2.THRESH_BINARY_INV)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(round(6.0 * px_per_mm_x))), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(round(2.0 * px_per_mm_y)))))
        h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
        v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
        grid = cv2.dilate(cv2.add(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        contours, _ = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            w_mm = cw / max(px_per_mm_x, 1e-6)
            h_mm = ch / max(px_per_mm_y, 1e-6)
            if not (8.0 <= w_mm <= 95.0 and 2.4 <= h_mm <= 20.0):
                continue
            x0_mm, y0_mm = x / px_per_mm_x, y / px_per_mm_y
            x1_mm, y1_mm = (x + cw) / px_per_mm_x, (y + ch) / px_per_mm_y

            # Split stacked double-tier FCF frames along internal horizontal divider
            if h_mm >= 6.8:
                mid_y = y + ch // 2
                row_slice = h_lines[max(y + 2, mid_y - 3) : min(y + ch - 2, mid_y + 4), x : x + cw]
                if row_slice.size > 0 and float(np.mean(row_slice > 0)) > 0.45:
                    ym_mm = mid_y / px_per_mm_y
                    boxes.append((x0_mm, y0_mm, x1_mm, ym_mm))
                    boxes.append((x0_mm, ym_mm, x1_mm, y1_mm))
                    continue
            boxes.append((x0_mm, y0_mm, x1_mm, y1_mm))

        # Deduplicate overlapping candidate boxes
        dedup: List[BBoxMM] = []
        for b in boxes:
            if not any(abs(b[0] - d[0]) < 2.0 and abs(b[1] - d[1]) < 2.0 and abs(b[2] - d[2]) < 2.0 for d in dedup):
                dedup.append(b)
        self.last_fcf_boxes_mm = dedup
        return dedup

    def _detect_title_block_regions(self, doc: DrawingDocument, scout_gray: np.ndarray) -> List[BBoxMM]:
        if doc.ruled_title_block_bbox_mm:
            self.last_tb_boxes_mm = [doc.ruled_title_block_bbox_mm]
            return self.last_tb_boxes_mm

        h, w = scout_gray.shape[:2]
        px_per_mm_x = w / max(doc.width_mm, 1e-6)
        px_per_mm_y = h / max(doc.height_mm, 1e-6)
        rois = _detect_structural_rois(
            scout_gray,
            min_area_ratio=self.cfg.tiling.structural_min_area_ratio,
            max_area_ratio=self.cfg.tiling.structural_max_area_ratio,
        )
        tb_boxes = [
            (r[0] / px_per_mm_x, r[1] / px_per_mm_y, r[2] / px_per_mm_x, r[3] / px_per_mm_y)
            for r in rois
        ]
        if not tb_boxes:
            tb_boxes = [(doc.width_mm * 0.55, doc.height_mm * 0.70, doc.width_mm, doc.height_mm)]
        self.last_tb_boxes_mm = tb_boxes
        return tb_boxes

    def _tile_title_regions(self, tb_boxes: List[BBoxMM]) -> List[TileSpec]:
        dpi = max(210, int(self.preset["tb_dpi"]))
        specs: List[TileSpec] = []
        for idx, (x0, y0, x1, y1) in enumerate(tb_boxes[:2], start=1):
            specs.append(
                TileSpec(
                    tile_id=f"tb_{idx:02d}",
                    stage=TileStage.STAGE0_TITLE_TABLE,
                    x0_mm=x0,
                    y0_mm=y0,
                    x1_mm=x1,
                    y1_mm=y1,
                    target_dpi=dpi,
                    guard_margin_mm=2.0,
                )
            )
        return specs

    def _can_merge_proposal_anchors(self, a: VectorTextAnchor, b: VectorTextAnchor) -> bool:
        if a.is_vertical != b.is_vertical:
            return False
        dx = max(0.0, max(a.x0_mm, b.x0_mm) - min(a.x1_mm, b.x1_mm))
        dy = max(0.0, max(a.y0_mm, b.y0_mm) - min(a.y1_mm, b.y1_mm))
        return dx <= 16.0 and dy <= 10.0

    def _build_vector_proposal_plan(
        self,
        doc: DrawingDocument,
        scout_gray: np.ndarray,
        bounds_mm: BBoxMM,
    ) -> List[TileSpec]:
        """Cluster anchors via Union-Find, add FCF/datum islands, pack into STAGE1P_PROPOSAL_CROP."""
        anchors = self._filter_interior_anchors(doc.vector_anchors, bounds_mm)
        n = len(anchors)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(n):
            for j in range(i + 1, n):
                if self._can_merge_proposal_anchors(anchors[i], anchors[j]):
                    union(i, j)

        clusters: Dict[int, List[VectorTextAnchor]] = {}
        for i, a in enumerate(anchors):
            clusters.setdefault(find(i), []).append(a)

        prop_dpi = min(900, max(350, int(self.preset["stage2_dpi"])))
        specs: List[TileSpec] = []
        for idx, (_, group) in enumerate(sorted(clusters.items()), start=1):
            x0 = max(0.0, min(a.x0_mm for a in group) - 4.0)
            y0 = max(0.0, min(a.y0_mm for a in group) - 4.0)
            x1 = min(doc.width_mm, max(a.x1_mm for a in group) + 4.0)
            y1 = min(doc.height_mm, max(a.y1_mm for a in group) + 4.0)
            rot = all(a.is_vertical for a in group)
            specs.append(
                TileSpec(
                    tile_id=f"prop_{idx:04d}",
                    stage=TileStage.STAGE1P_PROPOSAL_CROP,
                    x0_mm=x0,
                    y0_mm=y0,
                    x1_mm=x1,
                    y1_mm=y1,
                    target_dpi=prop_dpi,
                    guard_margin_mm=4.0,
                    rotate_90_cw=rot,
                )
            )

        # Ensure detected FCF boxes & datum boxes are represented
        for f_idx, fbox in enumerate(self.detect_fcf_candidate_boxes(doc, scout_gray), start=1):
            fcx, fcy = (fbox[0] + fbox[2]) * 0.5, (fbox[1] + fbox[3]) * 0.5
            if not any(s.x0_mm <= fcx <= s.x1_mm and s.y0_mm <= fcy <= s.y1_mm for s in specs):
                specs.append(
                    TileSpec(
                        tile_id=f"prop_fcf_{f_idx:03d}",
                        stage=TileStage.STAGE1P_PROPOSAL_CROP,
                        x0_mm=max(0.0, fbox[0] - 5.0),
                        y0_mm=max(0.0, fbox[1] - 5.0),
                        x1_mm=min(doc.width_mm, fbox[2] + 5.0),
                        y1_mm=min(doc.height_mm, fbox[3] + 5.0),
                        target_dpi=min(1200, int(self.preset["stage3_dpi"])),
                        guard_margin_mm=3.0,
                    )
                )
        return specs

    def _compute_complexity(self, glyph_crop: np.ndarray) -> float:
        if glyph_crop.size == 0:
            return 0.0
        ink = float(np.mean(glyph_crop > 0))
        edges = cv2.Canny(glyph_crop, 50, 150)
        edge_d = float(np.mean(edges > 0))
        return min(1.0, ink * 2.5 + edge_d * 3.0)

    def _subdivide_quad(self, parent: TileSpec) -> List[TileSpec]:
        mx = (parent.x0_mm + parent.x1_mm) * 0.5
        my = (parent.y0_mm + parent.y1_mm) * 0.5
        ox = (parent.x1_mm - parent.x0_mm) * 0.08
        oy = (parent.y1_mm - parent.y0_mm) * 0.08
        dpi = int(self.preset["stage2_dpi"])
        quads = [
            (parent.x0_mm, parent.y0_mm, mx + ox, my + oy),
            (mx - ox, parent.y0_mm, parent.x1_mm, my + oy),
            (parent.x0_mm, my - oy, mx + ox, parent.y1_mm),
            (mx - ox, my - oy, parent.x1_mm, parent.y1_mm),
        ]
        return [
            TileSpec(
                tile_id=f"{parent.tile_id}_q{qi}",
                stage=TileStage.STAGE2_ADAPTIVE_QUAD,
                x0_mm=qx0,
                y0_mm=qy0,
                x1_mm=qx1,
                y1_mm=qy1,
                target_dpi=dpi,
                guard_margin_mm=2.5,
                detail_upscale=True,
                complexity_score=parent.complexity_score,
            )
            for qi, (qx0, qy0, qx1, qy1) in enumerate(quads, start=1)
        ]

    def _detect_seam_and_micro_cluster_rois(
        self,
        doc: DrawingDocument,
        glyphs: np.ndarray,
        max_micro: int,
    ) -> List[TileSpec]:
        """Stage 3A 1200 DPI micro-recovery crops on uncovered dense FCF/datum islands."""
        h, w = glyphs.shape[:2]
        px_per_mm_x = w / max(doc.width_mm, 1e-6)
        px_per_mm_y = h / max(doc.height_mm, 1e-6)
        fcf_boxes = self.detect_fcf_candidate_boxes(doc, glyphs)
        micro_dpi = int(self.preset["stage3_dpi"])
        specs: List[TileSpec] = []
        for idx, (x0, y0, x1, y1) in enumerate(fcf_boxes[:max_micro], start=1):
            specs.append(
                TileSpec(
                    tile_id=f"micro_{idx:03d}",
                    stage=TileStage.STAGE3A_SEAM_MICRO_RECOVERY,
                    x0_mm=max(0.0, x0 - 4.0),
                    y0_mm=max(0.0, y0 - 4.0),
                    x1_mm=min(doc.width_mm, x1 + 4.0),
                    y1_mm=min(doc.height_mm, y1 + 4.0),
                    target_dpi=micro_dpi,
                    guard_margin_mm=2.0,
                    detail_upscale=True,
                )
            )
        return specs

    def make_arbitrator_tile(self, box_mm: BBoxMM, tile_id: str, doc: DrawingDocument) -> TileSpec:
        return TileSpec(
            tile_id=tile_id,
            stage=TileStage.STAGE3B_CONFLICT_ARBITRATOR,
            x0_mm=max(0.0, box_mm[0] - 6.0),
            y0_mm=max(0.0, box_mm[1] - 6.0),
            x1_mm=min(doc.width_mm, box_mm[2] + 6.0),
            y1_mm=min(doc.height_mm, box_mm[3] + 6.0),
            target_dpi=1200,
            guard_margin_mm=2.0,
            detail_upscale=True,
        )

    def build_tile_plan(self, doc: DrawingDocument, scout_gray: np.ndarray) -> List[TileSpec]:
        """Build complete TileSpec plan across Stages 0, 1P/1, 2, and 3A."""
        tb_boxes = self._detect_title_block_regions(doc, scout_gray)
        tb_specs = self._tile_title_regions(tb_boxes)
        bounds_mm = self._resolve_interior_bounds_mm(doc)

        # Single-shot mode for small sheets
        max_tok = self.cfg.detect_max_soft_tokens()
        tw_px, th_px, ov_px = self.cfg.tile_geometry_for_budget(max_tok)
        px_per_mm_s1 = self.preset["stage1_dpi"] / 25.4
        sheet_w_px = doc.width_mm * px_per_mm_s1
        sheet_h_px = doc.height_mm * px_per_mm_s1
        if sheet_w_px <= tw_px * 1.15 and sheet_h_px <= th_px * 1.15 and len(doc.vector_anchors) < 25:
            self.last_plan_mode = "single_shot_crop"
            return [
                *tb_specs,
                TileSpec(
                    tile_id="single_shot_01",
                    stage=TileStage.STAGE1_MACRO_GRID,
                    x0_mm=bounds_mm[0],
                    y0_mm=bounds_mm[1],
                    x1_mm=bounds_mm[2],
                    y1_mm=bounds_mm[3],
                    target_dpi=int(self.preset["stage2_dpi"]),
                ),
            ]

        if doc.source_kind in (SourceKind.VECTOR_WITH_TEXT, SourceKind.NATIVE_DXF) and len(doc.vector_anchors) >= 6:
            self.last_plan_mode = "vector_cv_proposal"
            prop_specs = self._build_vector_proposal_plan(doc, scout_gray, bounds_mm)
            return [*tb_specs, *prop_specs]

        # Raster / Stroked CAD Adaptive Macro Grid -> Quad Subdivision
        self.last_plan_mode = "raster_glyph_grid"
        glyphs = build_scout_glyph_mask(scout_gray, doc.width_mm, doc.height_mm)
        gh, gw = glyphs.shape[:2]
        px_per_mm_sc_x = gw / max(doc.width_mm, 1e-6)
        px_per_mm_sc_y = gh / max(doc.height_mm, 1e-6)

        tile_w_mm = tw_px / px_per_mm_s1
        tile_h_mm = th_px / px_per_mm_s1
        ov_mm = ov_px / px_per_mm_s1
        step_x = max(20.0, tile_w_mm - ov_mm)
        step_y = max(20.0, tile_h_mm - ov_mm)

        specs: List[TileSpec] = list(tb_specs)
        y = bounds_mm[1]
        tid = 0
        while y < bounds_mm[3]:
            y2 = min(bounds_mm[3], y + tile_h_mm)
            x = bounds_mm[0]
            while x < bounds_mm[2]:
                x2 = min(bounds_mm[2], x + tile_w_mm)
                gx0, gy0 = int(x * px_per_mm_sc_x), int(y * px_per_mm_sc_y)
                gx1, gy1 = max(gx0 + 1, int(x2 * px_per_mm_sc_x)), max(gy0 + 1, int(y2 * px_per_mm_sc_y))
                crop_g = glyphs[gy0:gy1, gx0:gx1]
                ink_r = float(np.mean(crop_g > 0)) if crop_g.size else 0.0
                if ink_r >= self.preset["min_ink"]:
                    tid += 1
                    comp = self._compute_complexity(crop_g)
                    macro = TileSpec(
                        tile_id=f"macro_{tid:04d}",
                        stage=TileStage.STAGE1_MACRO_GRID,
                        x0_mm=x,
                        y0_mm=y,
                        x1_mm=x2,
                        y1_mm=y2,
                        target_dpi=int(self.preset["stage1_dpi"]),
                        complexity_score=comp,
                    )
                    if comp >= self.preset["sub_thresh"]:
                        specs.extend(self._subdivide_quad(macro))
                    else:
                        specs.append(macro)
                if x2 >= bounds_mm[2]:
                    break
                x += step_x
            if y2 >= bounds_mm[3]:
                break
            y += step_y

        specs.extend(self._detect_seam_and_micro_cluster_rois(doc, glyphs, int(self.preset["max_s3"])))
        return specs


# ------------------------------------------------------------------
# Native-Res Hybrid Tiling API (Compatible with engpipe Stages & Tests)
# ------------------------------------------------------------------


def _detect_structural_rois(
    gray: np.ndarray,
    min_area_ratio: float,
    max_area_ratio: float,
) -> List[BBox]:
    """Layer B: Morphological H/V line kernels isolate closed grid structures (Title Block, BOM, Rev Table)."""
    h, w = gray.shape
    scale = min(1.0, 1800.0 / max(h, w))
    if scale < 1.0:
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        _, bw = cv2.threshold(small, 232, 255, cv2.THRESH_BINARY_INV)
    else:
        sw, sh = w, h
        _, bw = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)

    work_area = float(sh * sw)
    h_klen = max(25, sw // 45)
    v_klen = max(25, sh // 45)
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_klen, 1)))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_klen)))

    # Strip full-sheet outer border lines (>80% span)
    h_lines[np.sum(h_lines > 0, axis=1) > int(0.80 * sw), :] = 0
    v_lines[:, np.sum(v_lines > 0, axis=0) > int(0.80 * sh)] = 0

    intersections = cv2.bitwise_and(h_lines, v_lines)
    grid = cv2.dilate(cv2.add(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois: List[BBox] = []
    min_box_w = max(40, int(round(120 * scale)))
    min_box_h = max(30, int(round(80 * scale)))
    inv_sx = w / max(sw, 1)
    inv_sy = h / max(sh, 1)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        ratio = float(cw * ch) / max(work_area, 1.0)
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        if cw < min_box_w or ch < min_box_h:
            continue
        if cw > 0.85 * sw and ch > 0.85 * sh:
            continue
        n_inter, _ = cv2.connectedComponents(intersections[y : y + ch, x : x + cw])
        if (n_inter - 1) < 4:
            continue
        pad = 12
        fx0 = max(0, int(round(x * inv_sx)) - pad)
        fy0 = max(0, int(round(y * inv_sy)) - pad)
        fx1 = min(w, int(round((x + cw) * inv_sx)) + pad)
        fy1 = min(h, int(round((y + ch) * inv_sy)) + pad)
        rois.append((fx0, fy0, fx1, fy1))

    return sorted(rois, key=lambda b: (b[1], b[0]))


def _propose_view_regions(
    gray: np.ndarray,
    structural_rois: List[BBox],
    package_id: str,
    sheet_id: str,
) -> List[ViewRegion]:
    """Propose candidate ViewRegion clusters from coarse connected components outside structural ROIs."""
    h, w = gray.shape
    scale = min(1.0, 1400.0 / max(h, w))
    if scale < 1.0:
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        _, bw = cv2.threshold(small, 235, 255, cv2.THRESH_BINARY_INV)
    else:
        sw, sh = w, h
        _, bw = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)

    work_area = float(sh * sw)
    bw[: max(4, int(sh * 0.015)), :] = 0
    bw[max(0, sh - int(sh * 0.015)) :, :] = 0
    bw[:, : max(4, int(sw * 0.015))] = 0
    bw[:, max(0, sw - int(sw * 0.015)) :] = 0
    for x1, y1, x2, y2 in structural_rois:
        sx1, sy1 = int(x1 * sw / max(w, 1)), int(y1 * sh / max(h, 1))
        sx2, sy2 = int(x2 * sw / max(w, 1)), int(y2 * sh / max(h, 1))
        bw[sy1:sy2, sx1:sx2] = 0

    kx = max(25, sw // 70)
    ky = max(25, sh // 70)
    closed = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)), iterations=2)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed)

    inv_sx = w / max(sw, 1)
    inv_sy = h / max(sh, 1)
    candidates: List[BBox] = []
    for idx in range(1, num_labels):
        x, y, cw, ch, _ = stats[idx]
        area_ratio = (cw * ch) / max(work_area, 1.0)
        if area_ratio < 0.015 or area_ratio > 0.85:
            continue
        candidates.append((
            max(0, int(round(x * inv_sx))),
            max(0, int(round(y * inv_sy))),
            min(w, int(round((x + cw) * inv_sx))),
            min(h, int(round((y + ch) * inv_sy))),
        ))

    candidates.sort(key=lambda b: (b[1], b[0]))
    regions: List[ViewRegion] = []
    for i, bbox in enumerate(candidates, start=1):
        regions.append(
            ViewRegion(
                view_id=f"view_{sheet_id}_{i:02d}",
                package_id=package_id,
                sheet_id=sheet_id,
                view_name=f"VIEW REGION {i}",
                view_type=ViewType.ORTHOGRAPHIC,
                global_bbox=bbox,
            )
        )

    if not regions:
        regions.append(
            ViewRegion(
                view_id=f"view_{sheet_id}_01",
                package_id=package_id,
                sheet_id=sheet_id,
                view_name="MAIN SHEET VIEW",
                view_type=ViewType.ORTHOGRAPHIC,
                global_bbox=(0, 0, w, h),
            )
        )
    return regions


def _has_vector_coverage(
    tile_bbox: BBox,
    sheet: SheetRecord,
    sheet_vectors: Optional[List[ExtractedEntity]],
) -> bool:
    """Return True when a pure-vector PDF tile already has clean Layer A vector text extracted."""
    if sheet.has_raster_images or sheet.vector_entity_count < 3 or not sheet_vectors:
        return False
    tx1, ty1, tx2, ty2 = tile_bbox
    for ent in sheet_vectors:
        if ent.sheet_id != sheet.sheet_id:
            continue
        bx1, by1, bx2, by2 = ent.global_bbox
        cx = (bx1 + bx2) * 0.5
        cy = (by1 + by2) * 0.5
        if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
            return True
    return False


def tile_sheet(
    sheet: SheetRecord,
    cfg: PipelineConfig,
    sheet_vectors: Optional[List[ExtractedEntity]] = None,
) -> Tuple[List[TileRecord], List[ViewRegion]]:
    """Run 3-layer native-res adaptive hybrid tiling with hatch-free density scoring & vector bypass."""
    gray = cv2.imread(sheet.raster_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read sheet raster: {sheet.raster_path}")

    h, w = gray.shape
    px_per_mm = sheet.dpi / 25.4
    width_mm = sheet.width_mm or (w / px_per_mm)
    height_mm = sheet.height_mm or (h / px_per_mm)

    tiles_dir = cfg.workspace_path / sheet.package_id / "tiles" / sheet.sheet_id
    tiles_dir.mkdir(parents=True, exist_ok=True)

    tiles: List[TileRecord] = []
    t_cfg = cfg.tiling

    structural_rois = _detect_structural_rois(
        gray,
        min_area_ratio=t_cfg.structural_min_area_ratio,
        max_area_ratio=t_cfg.structural_max_area_ratio,
    )
    view_regions = _propose_view_regions(gray, structural_rois, sheet.package_id, sheet.sheet_id)

    covered_mask = np.zeros((h, w), dtype=np.uint8)
    tile_counter = 0

    def _to_mm(b: BBox) -> BBoxMM:
        return (
            round(b[0] / px_per_mm, 3),
            round(b[1] / px_per_mm, 3),
            round(b[2] / px_per_mm, 3),
            round(b[3] / px_per_mm, 3),
        )

    for bbox in structural_rois:
        x1, y1, x2, y2 = bbox
        crop = gray[y1:y2, x1:x2]
        ink, edge = compute_ink_and_edge_density(crop)
        if ink < t_cfg.blank_ink_threshold and edge < t_cfg.blank_edge_threshold:
            continue
        tile_counter += 1
        covered_mask[y1:y2, x1:x2] = 1
        if edge <= t_cfg.dense_edge_threshold and _has_vector_coverage(bbox, sheet, sheet_vectors):
            tiles.append(
                TileRecord(
                    package_id=sheet.package_id,
                    sheet_id=sheet.sheet_id,
                    tile_id=f"{sheet.sheet_id}_vec_{tile_counter:04d}",
                    tiling_mode=TilingMode.STRUCTURAL_ROI,
                    tile_stage=TileStage.STAGE0_TITLE_TABLE,
                    tile_size_px=max(x2 - x1, y2 - y1),
                    native_dpi=sheet.dpi,
                    global_bbox=bbox,
                    bbox_mm=_to_mm(bbox),
                    ink_density=round(ink, 6),
                    edge_density=round(edge, 6),
                    route_label=RouteLabel.VECTOR_COVERED,
                    processed_ok=True,
                    crop_path="",
                )
            )
            continue
        tile_id = f"{sheet.sheet_id}_roi_{tile_counter:04d}"
        crop_path = tiles_dir / f"{tile_id}.png"
        cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        tiles.append(
            TileRecord(
                package_id=sheet.package_id,
                sheet_id=sheet.sheet_id,
                tile_id=tile_id,
                tiling_mode=TilingMode.STRUCTURAL_ROI,
                tile_stage=TileStage.STAGE0_TITLE_TABLE,
                tile_size_px=max(x2 - x1, y2 - y1),
                native_dpi=sheet.dpi,
                global_bbox=bbox,
                bbox_mm=_to_mm(bbox),
                ink_density=round(ink, 6),
                edge_density=round(edge, 6),
                crop_path=str(crop_path),
            )
        )

    coarse_sz = min(t_cfg.coarse_size_px, max(w, h))
    fine_sz = t_cfg.fine_size_px
    ys = _sliding_starts(h, min(coarse_sz, h), t_cfg.overlap_ratio)
    xs = _sliding_starts(w, min(coarse_sz, w), t_cfg.overlap_ratio)

    for y1 in ys:
        y2 = min(h, y1 + coarse_sz)
        for x1 in xs:
            x2 = min(w, x1 + coarse_sz)
            cov_ratio = float(np.mean(covered_mask[y1:y2, x1:x2] > 0))
            if cov_ratio >= 0.90:
                continue

            crop = gray[y1:y2, x1:x2]
            ink, edge = compute_ink_and_edge_density(crop)

            if ink < t_cfg.blank_ink_threshold and edge < t_cfg.blank_edge_threshold:
                tile_counter += 1
                tiles.append(
                    TileRecord(
                        package_id=sheet.package_id,
                        sheet_id=sheet.sheet_id,
                        tile_id=f"{sheet.sheet_id}_blk_{tile_counter:04d}",
                        tiling_mode=TilingMode.ADAPTIVE_COARSE,
                        tile_stage=TileStage.STAGE1_MACRO_GRID,
                        tile_size_px=max(x2 - x1, y2 - y1),
                        native_dpi=sheet.dpi,
                        global_bbox=(x1, y1, x2, y2),
                        bbox_mm=_to_mm((x1, y1, x2, y2)),
                        ink_density=round(ink, 6),
                        edge_density=round(edge, 6),
                        route_label=RouteLabel.DROPPED_BLANK,
                        processed_ok=True,
                        crop_path="",
                    )
                )
                continue

            if ink > t_cfg.dense_ink_threshold or edge > t_cfg.dense_edge_threshold:
                sub_ys = _sliding_starts(y2 - y1, min(fine_sz, y2 - y1), t_cfg.overlap_ratio)
                sub_xs = _sliding_starts(x2 - x1, min(fine_sz, x2 - x1), t_cfg.overlap_ratio)
                for sy in sub_ys:
                    gy1 = y1 + sy
                    gy2 = min(y2, gy1 + fine_sz)
                    for sx in sub_xs:
                        gx1 = x1 + sx
                        gx2 = min(x2, gx1 + fine_sz)
                        sub_crop = gray[gy1:gy2, gx1:gx2]
                        s_ink, s_edge = compute_ink_and_edge_density(sub_crop)
                        tile_counter += 1
                        if s_ink < t_cfg.blank_ink_threshold and s_edge < t_cfg.blank_edge_threshold:
                            tiles.append(
                                TileRecord(
                                    package_id=sheet.package_id,
                                    sheet_id=sheet.sheet_id,
                                    tile_id=f"{sheet.sheet_id}_blk_{tile_counter:04d}",
                                    tiling_mode=TilingMode.ADAPTIVE_FINE,
                                    tile_stage=TileStage.STAGE2_ADAPTIVE_QUAD,
                                    tile_size_px=max(gx2 - gx1, gy2 - gy1),
                                    native_dpi=sheet.dpi,
                                    global_bbox=(gx1, gy1, gx2, gy2),
                                    bbox_mm=_to_mm((gx1, gy1, gx2, gy2)),
                                    ink_density=round(s_ink, 6),
                                    edge_density=round(s_edge, 6),
                                    route_label=RouteLabel.DROPPED_BLANK,
                                    processed_ok=True,
                                    crop_path="",
                                )
                            )
                            continue
                        tile_id = f"{sheet.sheet_id}_fine_{tile_counter:04d}"
                        crop_path = tiles_dir / f"{tile_id}.png"
                        cv2.imwrite(str(crop_path), sub_crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        tiles.append(
                            TileRecord(
                                package_id=sheet.package_id,
                                sheet_id=sheet.sheet_id,
                                tile_id=tile_id,
                                tiling_mode=TilingMode.ADAPTIVE_FINE,
                                tile_stage=TileStage.STAGE2_ADAPTIVE_QUAD,
                                tile_size_px=max(gx2 - gx1, gy2 - gy1),
                                native_dpi=sheet.dpi,
                                global_bbox=(gx1, gy1, gx2, gy2),
                                bbox_mm=_to_mm((gx1, gy1, gx2, gy2)),
                                ink_density=round(s_ink, 6),
                                edge_density=round(s_edge, 6),
                                complexity_score=min(1.0, s_ink * 2.5 + s_edge * 3.0),
                                crop_path=str(crop_path),
                            )
                        )
            else:
                tile_counter += 1
                if edge <= t_cfg.dense_edge_threshold and _has_vector_coverage((x1, y1, x2, y2), sheet, sheet_vectors):
                    tiles.append(
                        TileRecord(
                            package_id=sheet.package_id,
                            sheet_id=sheet.sheet_id,
                            tile_id=f"{sheet.sheet_id}_vec_{tile_counter:04d}",
                            tiling_mode=TilingMode.ADAPTIVE_COARSE,
                            tile_stage=TileStage.STAGE1_MACRO_GRID,
                            tile_size_px=max(x2 - x1, y2 - y1),
                            native_dpi=sheet.dpi,
                            global_bbox=(x1, y1, x2, y2),
                            bbox_mm=_to_mm((x1, y1, x2, y2)),
                            ink_density=round(ink, 6),
                            edge_density=round(edge, 6),
                            route_label=RouteLabel.VECTOR_COVERED,
                            processed_ok=True,
                            crop_path="",
                        )
                    )
                    continue
                tile_id = f"{sheet.sheet_id}_crs_{tile_counter:04d}"
                crop_path = tiles_dir / f"{tile_id}.png"
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                tiles.append(
                    TileRecord(
                        package_id=sheet.package_id,
                        sheet_id=sheet.sheet_id,
                        tile_id=tile_id,
                        tiling_mode=TilingMode.ADAPTIVE_COARSE,
                        tile_stage=TileStage.STAGE1_MACRO_GRID,
                        tile_size_px=max(x2 - x1, y2 - y1),
                        native_dpi=sheet.dpi,
                        global_bbox=(x1, y1, x2, y2),
                        bbox_mm=_to_mm((x1, y1, x2, y2)),
                        ink_density=round(ink, 6),
                        edge_density=round(edge, 6),
                        complexity_score=min(1.0, ink * 2.5 + edge * 3.0),
                        crop_path=str(crop_path),
                    )
                )

    return tiles, view_regions
