"""Stage 3A: Fast CPU OCR via indra-ocr (0° & 90° Passes) + Auto-Escalation Gate."""

from __future__ import annotations

import gc
import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

from engpipe.config import PipelineConfig
from engpipe.schemas import (
    BBox,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    RouteLabel,
    SheetRecord,
    TileRecord,
)
from engpipe.stage4_fusion import compute_iou, project_local_bbox
from engpipe.text_parsers import (
    classify_text_entity,
    extract_datum_refs,
    extract_symbol_tokens,
    parse_dimension_values,
)

SYMBOL_ESCALATION_RE = re.compile(r"[±Ø⊥∥◎⌖]")


def _load_indra_converter(cfg: PipelineConfig):
    import indra_ocr

    model_dir = cfg.resolve_path(cfg.ocr.model_dir)
    if cfg.runtime.offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if model_dir.exists() and (model_dir / "det.onnx").exists():
        os.environ["INDRA_OCR_MODEL_DIR"] = str(model_dir)
        return indra_ocr.load(path=str(model_dir), threads=cfg.ocr.threads, math=False, mode="ocr")
    return indra_ocr.load(threads=cfg.ocr.threads, math=False, mode="ocr")


def _extract_lines_from_image(conv: Any, image_path: Path) -> List[Tuple[BBox, str, float]]:
    results: List[Tuple[BBox, str, float]] = []
    for _, page in conv.convert(str(image_path)):
        for ln in getattr(page, "lines", []) or []:
            text = str(getattr(ln, "text", "") or "").strip()
            if not text:
                continue
            box = getattr(ln, "box", None)
            if not box or len(box) < 4:
                continue
            conf = float(getattr(ln, "conf", 0.0) or 0.0)
            bbox: BBox = (
                int(round(box[0])),
                int(round(box[1])),
                int(round(box[2])),
                int(round(box[3])),
            )
            results.append((bbox, text, conf))
    return results


def _unrotate_90cw_box(rot_box: BBox, orig_h: int, orig_w: int) -> BBox:
    """Map a box from 90°-clockwise rotated image back to 0° original (orig_w x orig_h) coords."""
    rx0, ry0, rx1, ry1 = rot_box
    x0 = max(0, min(orig_w - 1, ry0))
    x1 = max(x0 + 1, min(orig_w, ry1))
    y0 = max(0, min(orig_h - 1, orig_h - rx1))
    y1 = max(y0 + 1, min(orig_h, orig_h - rx0))
    return (x0, y0, x1, y1)


def _should_escalate(text: str, conf: float, cfg: PipelineConfig) -> bool:
    if conf < cfg.ocr.escalate_conf_threshold:
        return True
    if SYMBOL_ESCALATION_RE.search(text) and conf < cfg.ocr.symbol_escalate_conf_threshold:
        return True
    return False


def _save_escalation_crop(
    global_bbox: BBox,
    sheet: SheetRecord,
    tile: TileRecord,
    idx: int,
    cfg: PipelineConfig,
) -> Optional[Dict[str, Any]]:
    gray = cv2.imread(sheet.raster_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    pad = cfg.ocr.escalation_pad_px
    x1 = max(0, global_bbox[0] - pad)
    y1 = max(0, global_bbox[1] - pad)
    x2 = min(w, global_bbox[2] + pad)
    y2 = min(h, global_bbox[3] + pad)
    if x2 <= x1 or y2 <= y1:
        return None

    esc_dir = cfg.workspace_path / sheet.package_id / "escalations" / sheet.sheet_id
    esc_dir.mkdir(parents=True, exist_ok=True)
    esc_path = esc_dir / f"{tile.tile_id}_esc_{idx:03d}.png"
    cv2.imwrite(str(esc_path), gray[y1:y2, x1:x2])
    return {
        "crop_path": str(esc_path),
        "sheet_id": sheet.sheet_id,
        "global_bbox": (x1, y1, x2, y2),
        "tile": tile,
    }


def run_ocr_phase(
    tiles: List[TileRecord],
    sheets: List[SheetRecord],
    cfg: PipelineConfig,
    event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    done_tile_ids: Optional[set[str]] = None,
    existing_entities: Optional[List[ExtractedEntity]] = None,
    existing_escalations: Optional[List[Dict[str, Any]]] = None,
    checkpoint_cb: Optional[Callable[[List[ExtractedEntity], List[Dict[str, Any]], set[str]], None]] = None,
) -> Tuple[List[ExtractedEntity], List[Dict[str, Any]]]:
    """Phase C: Load indra-ocr, run 0° & 90° passes on TEXT_SIMPLE / MIXED_COMPLEX, emit escalation crops, unload."""
    completed_ids: set[str] = set(done_tile_ids or ())
    ocr_tiles = [
        t
        for t in tiles
        if t.route_label in (RouteLabel.TEXT_SIMPLE, RouteLabel.MIXED_COMPLEX)
        and t.tile_id not in completed_ids
        and not (t.route_label == RouteLabel.TEXT_SIMPLE and t.processed_ok)
        and t.crop_path
        and Path(t.crop_path).exists()
    ]
    entities: List[ExtractedEntity] = list(existing_entities or [])
    escalations: List[Dict[str, Any]] = list(existing_escalations or [])
    if not ocr_tiles:
        return entities, escalations

    sheet_map: Dict[str, SheetRecord] = {s.sheet_id: s for s in sheets}

    if cfg.ocr.backend == "mock":
        for t in ocr_tiles:
            completed_ids.add(t.tile_id)
            if t.route_label == RouteLabel.TEXT_SIMPLE:
                t.processed_ok = True
        if checkpoint_cb:
            checkpoint_cb(entities, escalations, completed_ids)
        return entities, escalations

    conv = None
    try:
        if event_cb:
            event_cb({
                "stage": "STAGE_3A",
                "message": f"Loading indra-ocr ONNX engine for {len(ocr_tiles)} tile(s)...",
                "step_current": 0,
                "step_total": len(ocr_tiles),
            })
        conv = _load_indra_converter(cfg)
        for t_idx, tile in enumerate(ocr_tiles, start=1):
            crop_path = Path(tile.crop_path)
            img = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            orig_h, orig_w = img.shape

            # Pass 1: 0° upright
            lines_0 = _extract_lines_from_image(conv, crop_path)

            # Pass 2: 90° clockwise for vertical dimensions
            rot_path = crop_path.with_name(f"{crop_path.stem}_rot90{crop_path.suffix}")
            rot_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite(str(rot_path), rot_img)
            try:
                lines_90_raw = _extract_lines_from_image(conv, rot_path)
            finally:
                if rot_path.exists():
                    rot_path.unlink(missing_ok=True)

            lines_90 = [(_unrotate_90cw_box(b, orig_h, orig_w), txt, c) for (b, txt, c) in lines_90_raw]

            # Merge 0° and 90° detections per tile (keep higher-confidence box on IoU > 0.45)
            merged_local: List[Tuple[BBox, str, float]] = list(lines_0)
            for b90, t90, c90 in lines_90:
                matched = False
                for idx, (b0, t0, c0) in enumerate(merged_local):
                    if compute_iou(b90, b0) > 0.45:
                        matched = True
                        if c90 > c0:
                            merged_local[idx] = (b90, t90, c90)
                        break
                if not matched:
                    merged_local.append((b90, t90, c90))

            sheet = sheet_map.get(tile.sheet_id)
            for idx, (local_box, text, conf) in enumerate(merged_local, start=1):
                global_bbox, dist_edge = project_local_bbox(local_box, tile)
                if _should_escalate(text, conf, cfg) and sheet is not None:
                    esc = _save_escalation_crop(global_bbox, sheet, tile, idx, cfg)
                    if esc:
                        escalations.append(esc)

                etype = classify_text_entity(text)
                nom, up, lo = (
                    parse_dimension_values(text)
                    if etype in (EntityType.DIMENSION, EntityType.GDT_FCF)
                    else (None, None, None)
                )
                entities.append(
                    ExtractedEntity(
                        entity_id=f"ocr_{tile.sheet_id}_{uuid.uuid4().hex[:10]}",
                        package_id=tile.package_id,
                        sheet_id=tile.sheet_id,
                        tile_id=tile.tile_id,
                        entity_type=etype,
                        raw_text=text,
                        raw_symbol_tokens=extract_symbol_tokens(text),
                        nominal=nom,
                        upper_tol=up,
                        lower_tol=lo,
                        datum_refs=extract_datum_refs(text) if etype == EntityType.GDT_FCF else [],
                        global_bbox=global_bbox,
                        dist_to_tile_edge_px=dist_edge,
                        confidence=max(0.0, min(1.0, conf)),
                        extractor_tier=ExtractorTier.INDRA_OCR,
                        tiling_mode=tile.tiling_mode,
                        needs_hitl=(conf < cfg.ocr.escalate_conf_threshold),
                    )
                )

            completed_ids.add(tile.tile_id)
            if tile.route_label == RouteLabel.TEXT_SIMPLE:
                tile.processed_ok = True
            if checkpoint_cb and (t_idx % 5 == 0 or t_idx == len(ocr_tiles)):
                checkpoint_cb(entities, escalations, completed_ids)
            if event_cb:
                event_cb({
                    "stage": "STAGE_3A",
                    "message": f"OCR tile {t_idx}/{len(ocr_tiles)}: {tile.tile_id} ({len(merged_local)} lines, {len(escalations)} escalated)",
                    "current_tile": tile.tile_id,
                    "step_current": t_idx,
                    "step_total": len(ocr_tiles),
                    "entities_extracted": len(entities),
                })
    finally:
        del conv
        gc.collect()

    return entities, escalations
