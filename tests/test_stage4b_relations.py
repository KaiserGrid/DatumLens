"""Tests for Stage 4B Spatial-Semantic Relation Graph & Engineering Meaning."""

from pathlib import Path

from engpipe.config import PipelineConfig
from engpipe.schemas import (
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    RelationType,
    SheetRecord,
    ViewRegion,
    ViewType,
)
from engpipe.stage4b_relations import build_relation_graph


def test_cross_page_gdt_datum_and_view_relations(tmp_path: Path) -> None:
    cfg = PipelineConfig(project_root=tmp_path)
    sheets = [
        SheetRecord(
            sheet_id="sheet_001", package_id="pkg_rel", sheet_number=1,
            source_path="", raster_path="", preview_path="",
            part_number="PN-4001", revision="B", width_px=3200, height_px=2200, sha256="s1",
        ),
        SheetRecord(
            sheet_id="sheet_002", package_id="pkg_rel", sheet_number=2,
            source_path="", raster_path="", preview_path="",
            part_number="PN-4001", revision="B", width_px=3200, height_px=2200, sha256="s2",
        ),
        SheetRecord(
            sheet_id="sheet_003", package_id="pkg_rel", sheet_number=3,
            source_path="", raster_path="", preview_path="",
            part_number="PN-4001", revision="B", width_px=3200, height_px=2200, sha256="s3",
        ),
    ]
    views = [
        ViewRegion(
            view_id="v_s1", package_id="pkg_rel", sheet_id="sheet_001",
            view_name="MAIN FRONT VIEW", view_type=ViewType.ORTHOGRAPHIC, global_bbox=(300, 350, 1450, 1350),
        ),
        ViewRegion(
            view_id="v_s2", package_id="pkg_rel", sheet_id="sheet_002",
            view_name="VIEW 1", view_type=ViewType.ORTHOGRAPHIC, global_bbox=(450, 450, 1550, 1450),
        ),
        ViewRegion(
            view_id="v_s3", package_id="pkg_rel", sheet_id="sheet_003",
            view_name="DETAIL B", view_type=ViewType.DETAIL, scale="4:1", global_bbox=(300, 300, 1350, 1350),
        ),
    ]
    entities = [
        # Sheet 1: Datum [A], Section line A-A, BOM item 1, Balloon (1)
        ExtractedEntity(
            entity_id="dat_a", package_id="pkg_rel", sheet_id="sheet_001",
            entity_type=EntityType.DATUM, raw_text="[A]", global_bbox=(310, 810, 380, 880),
            confidence=0.95, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        ExtractedEntity(
            entity_id="sec_aa", package_id="pkg_rel", sheet_id="sheet_001",
            entity_type=EntityType.SECTION_LINE, raw_text="A-A", global_bbox=(900, 390, 980, 430),
            confidence=0.95, extractor_tier=ExtractorTier.VECTOR,
        ),
        ExtractedEntity(
            entity_id="bom_1", package_id="pkg_rel", sheet_id="sheet_001",
            entity_type=EntityType.BOM_ROW, raw_text="1 HOUSING 316L", global_bbox=(2220, 1700, 2900, 1750),
            confidence=0.92, extractor_tier=ExtractorTier.INDRA_OCR,
        ),
        # Sheet 2: Section A-A label + Balloon (1) cross-page
        ExtractedEntity(
            entity_id="lbl_sec_aa", package_id="pkg_rel", sheet_id="sheet_002",
            entity_type=EntityType.VIEW_LABEL, raw_text="SECTION A-A SCALE 2:1", global_bbox=(680, 1380, 1180, 1430),
            confidence=0.96, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        ExtractedEntity(
            entity_id="bal_1", package_id="pkg_rel", sheet_id="sheet_002",
            entity_type=EntityType.BALLOON, raw_text="(1)", global_bbox=(1200, 560, 1260, 610),
            confidence=0.94, extractor_tier=ExtractorTier.INDRA_OCR,
        ),
        # Sheet 3: Dimension + GD&T referencing Datum A on Sheet 1
        ExtractedEntity(
            entity_id="dim_bore", package_id="pkg_rel", sheet_id="sheet_003",
            entity_type=EntityType.DIMENSION, raw_text="Ø12.50 ±0.05",
            nominal=12.50, upper_tol=0.05, lower_tol=-0.05,
            global_bbox=(620, 640, 880, 690), confidence=0.96, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        ExtractedEntity(
            entity_id="gdt_pos", package_id="pkg_rel", sheet_id="sheet_003",
            entity_type=EntityType.GDT_FCF, raw_text="|⌖|Ø0.05Ⓜ|A|",
            raw_symbol_tokens=["⌖", "Ø", "Ⓜ"], upper_tol=0.05, datum_refs=["A"],
            global_bbox=(620, 710, 910, 765), confidence=0.94, extractor_tier=ExtractorTier.LFM_3VL,
        ),
    ]

    rels = build_relation_graph("pkg_rel", sheets, views, entities, cfg)

    gdt_dat = [r for r in rels if r.relation_type == RelationType.GDT_TO_DATUM]
    assert len(gdt_dat) == 1
    assert gdt_dat[0].is_cross_page is True
    assert gdt_dat[0].target_sheet_id == "sheet_001"
    assert gdt_dat[0].role_label == "Primary Datum"

    gdt_dim = [r for r in rels if r.relation_type == RelationType.GDT_TO_DIMENSION]
    assert len(gdt_dim) == 1
    assert gdt_dim[0].target_entity_id == "dim_bore"

    view_links = [r for r in rels if r.relation_type == RelationType.VIEW_PARENT_CHILD]
    assert len(view_links) == 1
    assert view_links[0].is_cross_page is True
    assert views[1].view_name == "SECTION A-A"
    assert views[1].parent_view_id == "v_s1"

    bal_links = [r for r in rels if r.relation_type == RelationType.BALLOON_TO_BOM]
    assert len(bal_links) == 1
    assert bal_links[0].is_cross_page is True

    gdt_ent = next(e for e in entities if e.entity_id == "gdt_pos")
    assert "True Position" in gdt_ent.engineering_meaning
    assert "Primary Datum [A] (Sheet 1)" in gdt_ent.engineering_meaning
    assert "Ø12.50" in gdt_ent.engineering_meaning
