"""End-to-end sequential orchestrator test on a synthetic 3-page vector PDF drawing package."""

from pathlib import Path

import pymupdf
from openpyxl import load_workbook

from engpipe.config import PipelineConfig
from engpipe.orchestrator import run_pipeline
from engpipe.schemas import RelationType, RouteLabel
from engpipe.stage0_ingest import parse_page_spec


def _create_3page_vector_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open()
    # Page 1: Datum [A], Section A-A cut, BOM Row 1, Part/Rev
    p1 = doc.new_page(width=1200, height=850)
    p1.draw_rect(pymupdf.Rect(30, 30, 1170, 820), width=2)
    p1.draw_rect(pymupdf.Rect(150, 150, 520, 480), width=2)
    p1.insert_text((110, 320), "[A]", fontsize=18)
    p1.insert_text((320, 140), "A-A", fontsize=16)
    p1.insert_text((820, 620), "1 HOUSING 316L", fontsize=12)
    p1.insert_text((820, 740), "PART NO: PN-7700 REV: C", fontsize=12)

    # Page 2: SECTION A-A + Balloon (1)
    p2 = doc.new_page(width=1200, height=850)
    p2.draw_rect(pymupdf.Rect(30, 30, 1170, 820), width=2)
    p2.draw_rect(pymupdf.Rect(200, 180, 650, 520), width=2)
    p2.insert_text((260, 560), "SECTION A-A SCALE 2:1", fontsize=16)
    p2.insert_text((520, 240), "(1)", fontsize=14)

    # Page 3: Dimension + GD&T referencing Datum A on Page 1
    p3 = doc.new_page(width=1200, height=850)
    p3.draw_rect(pymupdf.Rect(30, 30, 1170, 820), width=2)
    p3.draw_rect(pymupdf.Rect(220, 200, 620, 520), width=2)
    p3.insert_text((360, 310), "Ø12.50 ±0.05", fontsize=15)
    p3.insert_text((360, 345), "|⌖|Ø0.05Ⓜ|A|", fontsize=15)
    p3.insert_text((820, 740), "PART NO: PN-7700 REV: C", fontsize=12)

    doc.save(str(pdf_path))
    doc.close()


def test_e2e_orchestrator_offline(tmp_path: Path) -> None:
    src_dir = tmp_path / "inputs"
    src_dir.mkdir(parents=True, exist_ok=True)
    _create_3page_vector_pdf(src_dir / "package_3p.pdf")

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")
    cfg.router.backend = "heuristic"
    cfg.ocr.backend = "mock"
    cfg.vlm.active_adapter = "mock"

    res = run_pipeline(src_dir, "e2e_pkg", cfg)
    assert len(res["sheets"]) == 3
    assert len(res["entities"]) >= 6
    rel_types = {r.relation_type for r in res["relations"]}
    assert RelationType.GDT_TO_DATUM in rel_types
    assert RelationType.GDT_TO_DIMENSION in rel_types
    assert RelationType.BALLOON_TO_BOM in rel_types
    assert RelationType.VIEW_PARENT_CHILD in rel_types

    wb = load_workbook(res["excel_path"])
    assert len(wb.sheetnames) == 8
    assert Path(res["json_path"]).exists()
    assert any(t.route_label == RouteLabel.VECTOR_COVERED for t in res["tiles"])

    # Verify persistent tiling cache & resume=True reuses cached sheets & tiles
    cache_dir = cfg.workspace_path / "e2e_pkg" / "cache"
    assert (cache_dir / "tiles.json").exists()
    res_resumed = run_pipeline(src_dir, "e2e_pkg", cfg, mode="fast", resume=True)
    assert len(res_resumed["sheets"]) == 3
    assert len(res_resumed["tiles"]) == len(res["tiles"])


def test_page_spec_parser_and_subset_ingest(tmp_path: Path) -> None:
    assert parse_page_spec("all", 5) == [1, 2, 3, 4, 5]
    assert parse_page_spec("1-2, 4", 5) == [1, 2, 4]

    src_dir = tmp_path / "inputs"
    src_dir.mkdir(parents=True, exist_ok=True)
    _create_3page_vector_pdf(src_dir / "package_3p.pdf")

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")
    cfg.router.backend = "heuristic"
    cfg.ocr.backend = "mock"
    cfg.vlm.active_adapter = "mock"

    res = run_pipeline(src_dir, "sub_pkg", cfg, page_spec="1,3", mode="fast")
    assert [s.sheet_number for s in res["sheets"]] == [1, 3]
