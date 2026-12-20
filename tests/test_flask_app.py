"""Tests for Stage 6 Flask Liquid Glass Viewfinder, Cross-Page API, HITL & 8-Sheet Excel Export."""

from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook

from engpipe.config import PipelineConfig
from engpipe.schemas import (
    EntityRelation,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    RelationType,
    SheetRecord,
    ViewRegion,
    ViewType,
)
from engpipe.stage5_audit import init_db, persist_package, run_package_audit
from engpipe.web import create_app
from tests.fixtures.synthetic_package import generate_synthetic_3sheet_package


def test_flask_viewfinder_api_hitl_and_excel_export(tmp_path: Path) -> None:
    src_dir = tmp_path / "inputs"
    generate_synthetic_3sheet_package(src_dir)

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")

    pkg = "pkg_web"
    sheets = [
        SheetRecord(
            sheet_id="sheet_001", package_id=pkg, sheet_number=1,
            source_path="", raster_path=str(src_dir / "sheet_01.png"), preview_path=str(src_dir / "sheet_01.png"),
            part_number="PN-4001", revision="B", width_px=3200, height_px=2200, sha256="a1",
        ),
        SheetRecord(
            sheet_id="sheet_003", package_id=pkg, sheet_number=3,
            source_path="", raster_path=str(src_dir / "sheet_03.png"), preview_path=str(src_dir / "sheet_03.png"),
            part_number="PN-4001", revision="B", width_px=3200, height_px=2200, sha256="a3",
        ),
    ]
    views = [
        ViewRegion(
            view_id="v1", package_id=pkg, sheet_id="sheet_001",
            view_name="MAIN VIEW", view_type=ViewType.ORTHOGRAPHIC, global_bbox=(300, 400, 1400, 1300),
        )
    ]
    entities = [
        ExtractedEntity(
            entity_id="dat_a", package_id=pkg, sheet_id="sheet_001", view_id="v1",
            entity_type=EntityType.DATUM, raw_text="[A]", global_bbox=(310, 810, 380, 880),
            confidence=0.95, extractor_tier=ExtractorTier.LFM_3VL,
            engineering_meaning="Datum [A] on Sheet 1.",
        ),
        ExtractedEntity(
            entity_id="gdt_1", package_id=pkg, sheet_id="sheet_003",
            entity_type=EntityType.GDT_FCF, raw_text="|⌖|Ø0.05|A|", datum_refs=["A"],
            global_bbox=(500, 500, 780, 560), confidence=0.80, extractor_tier=ExtractorTier.LFM_3VL,
            engineering_meaning="True Position relative to Datum A.",
        ),
        ExtractedEntity(
            entity_id="dim_bad", package_id=pkg, sheet_id="sheet_003",
            entity_type=EntityType.DIMENSION, raw_text="12.50 -0.1/+0.05",
            nominal=12.50, upper_tol=-0.10, lower_tol=0.05,
            global_bbox=(500, 420, 740, 480), confidence=0.70, extractor_tier=ExtractorTier.INDRA_OCR,
        ),
    ]
    relations = [
        EntityRelation(
            relation_id="rel_1", package_id=pkg, relation_type=RelationType.GDT_TO_DATUM,
            source_entity_id="gdt_1", source_sheet_id="sheet_003",
            target_entity_id="dat_a", target_sheet_id="sheet_001",
            is_cross_page=True, role_label="Primary Datum",
            engineering_meaning="GD&T on Sheet 3 references Datum [A] on Sheet 1.",
            confidence=0.92,
        )
    ]

    conn = init_db(cfg.db_path)
    persist_package(conn, pkg, sheets, views, [], entities, relations)
    run_package_audit(conn, pkg)
    conn.close()

    app = create_app(cfg)
    client = app.test_client()

    # 1. Dashboard & Viewfinder pages
    assert client.get("/").status_code == 200
    assert client.get(f"/package/{pkg}/sheet/sheet_003").status_code == 200
    assert client.get(f"/package/{pkg}/sheet/sheet_003/image").status_code == 200

    # 2. Cross-page graph API
    g_resp = client.get(f"/api/package/{pkg}/sheet/sheet_003/graph")
    assert g_resp.status_code == 200
    g_data = g_resp.get_json()
    assert len(g_data["cross_page_targets"]) == 1
    assert g_data["cross_page_targets"][0]["target_sheet_id"] == "sheet_001"
    assert g_data["cross_page_targets"][0]["target_sheet_number"] == 1

    # 3. HITL POST override resolves flag & updates tier
    h_resp = client.post(
        "/api/entity/dim_bad/hitl",
        json={"raw_text": "12.50 ±0.05", "nominal": 12.50, "upper_tol": 0.05, "lower_tol": -0.05},
    )
    assert h_resp.status_code == 200
    h_data = h_resp.get_json()
    assert h_data["entity"]["extractor_tier"] == "HITL_HUMAN"
    assert h_data["entity"]["needs_hitl"] is False

    # 4. Excel export returns valid 8-sheet workbook
    x_resp = client.get(f"/package/{pkg}/export/excel")
    assert x_resp.status_code == 200
    wb = load_workbook(BytesIO(x_resp.data))
    assert wb.sheetnames == [
        "Package_Summary",
        "Dimensions",
        "GDT_FCFs",
        "Datums",
        "Views_Hierarchy",
        "Relations_Graph",
        "BOM_Reconciled",
        "Audit_Flags_HITL",
    ]


def test_flask_async_upload_and_live_job_status(tmp_path: Path) -> None:
    import time

    src_dir = tmp_path / "inputs"
    generate_synthetic_3sheet_package(src_dir)

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")
    cfg.router.backend = "heuristic"
    cfg.ocr.backend = "mock"
    cfg.vlm.active_adapter = "mock"

    app = create_app(cfg)
    client = app.test_client()

    with (src_dir / "sheet_01.png").open("rb") as f:
        up_resp = client.post(
            "/upload",
            data={"package_id": "async_pkg", "files": (f, "sheet_01.png")},
            headers={"X-Requested-With": "fetch"},
            content_type="multipart/form-data",
        )
    assert up_resp.status_code == 202
    up_data = up_resp.get_json()
    status_url = up_data["status_url"]

    final_job = None
    for _ in range(80):
        st_resp = client.get(status_url)
        assert st_resp.status_code == 200
        job = st_resp.get_json()
        if job["status"] in ("done", "error"):
            final_job = job
            break
        time.sleep(0.15)

    assert final_job is not None
    assert final_job["status"] == "done", final_job.get("error")
    assert final_job["progress_pct"] == 100.0
    assert final_job["tiles_total"] > 0
    assert len(final_job["logs"]) > 0
    assert final_job["redirect_url"] == "/package/async_pkg/sheet/sheet_001"

    # Resume using saved tiling cache
    res_resp = client.post(
        "/package/async_pkg/resume",
        json={"mode": "fast", "page_spec": "all"},
        headers={"X-Requested-With": "fetch"},
    )
    assert res_resp.status_code == 202
    res_status_url = res_resp.get_json()["status_url"]
    resumed_job = None
    for _ in range(80):
        st = client.get(res_status_url).get_json()
        if st["status"] in ("done", "error"):
            resumed_job = st
            break
        time.sleep(0.15)
    assert resumed_job is not None and resumed_job["status"] == "done"
    assert (cfg.workspace_path / "async_pkg" / "cache" / "tiles.json").exists()

    # Delete package removes workspace cache and DB rows
    del_resp = client.post("/package/async_pkg/delete", headers={"X-Requested-With": "fetch"})
    assert del_resp.status_code == 200
    assert not (cfg.workspace_path / "async_pkg").exists()
