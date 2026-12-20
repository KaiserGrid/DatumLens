"""Tests for Stage 5 Package-Level SQL Audit Rules (all 6 rules)."""

from pathlib import Path

from engpipe.schemas import (
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    RouteLabel,
    SheetRecord,
    TileRecord,
    TilingMode,
)
from engpipe.stage5_audit import init_db, persist_package, run_package_audit


def test_all_six_audit_rules_fire_on_anomalies(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "audit.db")
    pkg = "pkg_anomalies"

    sheets = [
        SheetRecord(
            sheet_id="s1", package_id=pkg, sheet_number=1, source_path="", raster_path="", preview_path="",
            part_number="PN-999", revision="A", width_px=1000, height_px=1000, sha256="1",
        ),
        SheetRecord(
            sheet_id="s2", package_id=pkg, sheet_number=2, source_path="", raster_path="", preview_path="",
            part_number="PN-999", revision="B", width_px=1000, height_px=1000, sha256="2",
        ),
    ]
    tiles = [
        TileRecord(
            package_id=pkg, sheet_id="s1", tile_id="t_unprocessed",
            tiling_mode=TilingMode.ADAPTIVE_COARSE, tile_size_px=1536,
            global_bbox=(0, 0, 500, 500), ink_density=0.05, edge_density=0.02,
            route_label=RouteLabel.TEXT_SIMPLE, processed_ok=False,
        )
    ]
    entities = [
        # Missing datum Z -> RULE_DATUM_INTEGRITY
        ExtractedEntity(
            entity_id="e_gdt", package_id=pkg, sheet_id="s1",
            entity_type=EntityType.GDT_FCF, raw_text="|⊥|0.02|Z|", datum_refs=["Z"],
            global_bbox=(10, 10, 90, 40), confidence=0.9, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        # Orphan section line -> RULE_VIEW_ORPHAN
        ExtractedEntity(
            entity_id="e_sec", package_id=pkg, sheet_id="s1",
            entity_type=EntityType.SECTION_LINE, raw_text="C-C",
            global_bbox=(100, 100, 150, 130), confidence=0.9, extractor_tier=ExtractorTier.VECTOR,
        ),
        # Unmatched balloon -> RULE_BOM_BALLOON_RECONCILE
        ExtractedEntity(
            entity_id="e_bal", package_id=pkg, sheet_id="s2",
            entity_type=EntityType.BALLOON, raw_text="(99)",
            global_bbox=(200, 200, 240, 240), confidence=0.9, extractor_tier=ExtractorTier.INDRA_OCR,
        ),
        # Invalid decimal tolerance (upper < lower) -> RULE_DECIMAL_SANITY
        ExtractedEntity(
            entity_id="e_dim", package_id=pkg, sheet_id="s2",
            entity_type=EntityType.DIMENSION, raw_text="10.0 -0.2/+0.1",
            nominal=10.0, upper_tol=-0.2, lower_tol=0.1,
            global_bbox=(300, 300, 400, 340), confidence=0.9, extractor_tier=ExtractorTier.INDRA_OCR,
        ),
    ]

    persist_package(conn, pkg, sheets, [], tiles, entities, [])
    flags = run_package_audit(conn, pkg)
    conn.close()

    fired_rules = {f.rule_code for f in flags}
    expected = {
        "RULE_TILE_COVERAGE",
        "RULE_DATUM_INTEGRITY",
        "RULE_VIEW_ORPHAN",
        "RULE_REVISION_DRIFT",
        "RULE_BOM_BALLOON_RECONCILE",
        "RULE_DECIMAL_SANITY",
    }
    assert expected.issubset(fired_rules), f"Missing rules: {expected - fired_rules}"
