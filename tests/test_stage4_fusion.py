"""Tests for Stage 4 Global Projection & Deterministic IoU Deduplication."""

from engpipe.schemas import (
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    TileRecord,
    TilingMode,
)
from engpipe.stage4_fusion import compute_iou, fuse_entities, project_local_bbox


def test_iou_dedup_prefers_lfm3vl_and_adaptive_fine() -> None:
    bbox = (1000, 800, 1220, 860)
    ocr_coarse = ExtractedEntity(
        entity_id="ocr_1",
        package_id="pkg1",
        sheet_id="sheet_001",
        entity_type=EntityType.DIMENSION,
        raw_text="012.50 ±0.05",
        global_bbox=bbox,
        dist_to_tile_edge_px=200,
        confidence=0.92,
        extractor_tier=ExtractorTier.INDRA_OCR,
        tiling_mode=TilingMode.ADAPTIVE_COARSE,
    )
    vlm_fine = ExtractedEntity(
        entity_id="vlm_1",
        package_id="pkg1",
        sheet_id="sheet_001",
        entity_type=EntityType.DIMENSION,
        raw_text="Ø12.50 ±0.05",
        nominal=12.5,
        upper_tol=0.05,
        lower_tol=-0.05,
        global_bbox=(1004, 802, 1222, 858),
        dist_to_tile_edge_px=250,
        confidence=0.88,
        extractor_tier=ExtractorTier.LFM_3VL,
        tiling_mode=TilingMode.ADAPTIVE_FINE,
    )
    assert compute_iou(ocr_coarse.global_bbox, vlm_fine.global_bbox) > 0.45

    fused = fuse_entities([ocr_coarse, vlm_fine], iou_threshold=0.45)
    assert len(fused) == 1
    assert fused[0].entity_id == "vlm_1"
    assert fused[0].extractor_tier == ExtractorTier.LFM_3VL


def test_project_local_bbox_edge_distance() -> None:
    tile = TileRecord(
        package_id="pkg1",
        sheet_id="sheet_001",
        tile_id="t1",
        tiling_mode=TilingMode.ADAPTIVE_FINE,
        tile_size_px=768,
        global_bbox=(1000, 1000, 1768, 1768),
        ink_density=0.15,
        edge_density=0.10,
    )
    gb, edge_dist = project_local_bbox((50, 100, 250, 160), tile)
    assert gb == (1050, 1100, 1250, 1160)
    assert edge_dist == 50
