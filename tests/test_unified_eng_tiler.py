"""Comprehensive unit & integration tests for the unified ENG-TILER + engpipe suite."""

from __future__ import annotations

import json
import threading
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from openpyxl import load_workbook

from engpipe.checkpoint_store import CheckpointStore
from engpipe.config import PipelineConfig
from engpipe.evaluator import evaluate_package_output
from engpipe.inference_backends import is_prompt_echo, parse_or_salvage_tile_json
from engpipe.manufacturing import (
    build_manufacturing_package,
    render_ballooned_pdf_and_png,
    write_as9102_csv,
    write_cmm_inspection_program,
)
from engpipe.orchestrator import EndpointQueueDispatcher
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
from engpipe.stage0_ingest import (
    DrawingDocument,
    SourceKind,
    format_page_spec,
    optimize_tile_saturation_contrast_sharpness,
    pad_to_48_quantum,
    parse_page_spec,
)
from engpipe.stage1_tiling import HybridEngineeringTiler, build_scout_glyph_mask
from engpipe.stage4_fusion import (
    clean_demoted_dimension_text,
    project_entity_to_sheet_mm,
    sanitize_entity_on_sheet,
    verify_and_snap_box_to_ink,
)
from engpipe.stage4b_relations import CrossPageRelationalEngine, compute_virtual_condition
from engpipe.stage5_audit import init_db, persist_package, run_package_audit
from engpipe.stage6_export import _clean_cell_text, export_package_excel
from engpipe.web import create_app


def test_pad_to_48_quantum_and_page_spec() -> None:
    img = np.full((100, 130, 3), 180, dtype=np.uint8)
    padded, vw, vh = pad_to_48_quantum(img)
    assert (vw, vh) == (130, 100)
    assert padded.shape[0] % 48 == 0 and padded.shape[0] == 144
    assert padded.shape[1] % 48 == 0 and padded.shape[1] == 144
    assert np.all(padded[:100, :130] == 180)
    assert np.all(padded[100:, :] == 255)
    assert np.all(padded[:, 130:] == 255)

    # Contrast / saturation enhancement preserves shape
    enh = optimize_tile_saturation_contrast_sharpness(img, is_vector_clean=False)
    assert enh.shape == img.shape

    pages = parse_page_spec("1-2, 4", 5)
    assert pages == [1, 2, 4]
    assert format_page_spec([1, 2, 4], 5) == "1-2,4"


def test_scout_glyph_mask_suppresses_hatching() -> None:
    canvas = np.full((600, 800), 255, dtype=np.uint8)
    # 45-degree diagonal cross-hatching lines
    for offset in range(-600, 900, 18):
        cv2.line(canvas, (offset, 0), (offset + 600, 600), 40, 1)
    # Thick vertical/horizontal glyph text block in corner
    cv2.putText(canvas, "Ø12.50", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 4)

    mask = build_scout_glyph_mask(canvas, width_mm=400.0, height_mm=300.0)
    assert mask.shape == canvas.shape
    text_patch = mask[75:135, 75:260]
    hatch_patch = mask[300:480, 350:600]
    assert int(np.count_nonzero(text_patch)) > 40
    assert float(np.mean(hatch_patch > 0)) < 0.08


def test_hybrid_tiler_fcf_detection_and_vertical_rotation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_cad.pdf"
    doc_pdf = pymupdf.open()
    page = doc_pdf.new_page(width=842, height=595)  # A4 landscape (~297 x 210 mm)
    # Draw interior frame + horizontal FCF rectangle + vertical dimension text
    page.draw_rect(pymupdf.Rect(20, 20, 822, 575), width=1.0)
    # FCF box ~ 35mm x 8mm -> 100pt x 22pt + 6+ separated anchors for vector_cv_proposal
    page.draw_rect(pymupdf.Rect(160, 140, 260, 162), width=0.9)
    page.insert_text((166, 155), "|+|0.05|A|", fontsize=9)
    page.insert_text((420, 280), "25.40", fontsize=10, rotate=90)
    page.insert_text((50, 50), "Ø12.50 ±0.05", fontsize=10)
    page.insert_text((50, 420), "R4.00", fontsize=10)
    page.insert_text((580, 90), "SECTION A-A", fontsize=10)
    page.insert_text((620, 520), "PART NO: X-1", fontsize=10)
    doc_pdf.save(str(pdf_path))
    doc_pdf.close()

    doc = DrawingDocument(pdf_path, page_index=0)
    try:
        assert doc.source_kind == SourceKind.VECTOR_WITH_TEXT
        scout = doc.render_scout_grayscale(scout_dpi=140)
        cfg = PipelineConfig(project_root=tmp_path)
        tiler = HybridEngineeringTiler(cfg)
        fcf_boxes = tiler.detect_fcf_candidate_boxes(doc, scout)
        assert len(fcf_boxes) >= 1
        specs = tiler.build_tile_plan(doc, scout)
        assert tiler.last_plan_mode == "vector_cv_proposal"
        assert len(specs) >= 1
        assert any(s.rotate_90_cw for s in specs)
    finally:
        doc.close()


def test_ink_gate_unrotation_and_sanitization() -> None:
    # Synthetic rotated tile (valid_w=100, valid_h=200) with ink near top-right in rotated coords
    glyph_ink = np.zeros((200, 100), dtype=np.uint8)
    glyph_ink[40:70, 60:90] = 255

    # White empty region must return None
    assert verify_and_snap_box_to_ink(0, 0, 200, 150, glyph_ink, 100, 200, eff_px_per_mm=10.0) is None

    # Transposed coords (u1 < u0) over ink block must snap and recover
    proj = project_entity_to_sheet_mm(
        ux0=900, uy0=350, ux1=600, uy1=200,
        tile_bbox_mm=(10.0, 20.0, 50.0, 40.0),
        valid_w=100, valid_h=200, rotate_90_cw=True,
        glyph_ink=glyph_ink, eff_px_per_mm=10.0,
    )
    assert proj is not None
    bbox_mm, ink_px, _ = proj
    assert ink_px >= 12
    assert 10.0 <= bbox_mm[0] < bbox_mm[2] <= 50.0
    assert 20.0 <= bbox_mm[1] < bbox_mm[3] <= 40.0

    # Text sanitization + FCF demotion + prompt echo guard
    assert clean_demoted_dimension_text("Ø.4.8 ±0.05") == "Ø4.8 ±0.05"
    ent = ExtractedEntity(
        entity_id="e1", package_id="p1", sheet_id="s1",
        entity_type=EntityType.GDT_FCF, raw_text="Ø.4.8 ±0.05",
        global_bbox=(0, 0, 10, 10), confidence=0.8, extractor_tier=ExtractorTier.LFM_3VL,
    )
    sanitize_entity_on_sheet(ent)
    assert ent.raw_text == "Ø4.8 ±0.05"
    assert ent.entity_type == EntityType.DIMENSION
    assert ent.nominal == 4.8
    assert is_prompt_echo("Read all text and dimensions in this engineering drawing image as a JSON array.")


def test_salvage_json_and_queue_dispatcher() -> None:
    truncated = '[{"text": "Ø12.50", "type": "DIMENSION", "box_2d": [10, 10, 100, 40]}, {"text": "TRUNC...'
    res = parse_or_salvage_tile_json(truncated)
    assert len(res.entities) == 1
    assert res.entities[0].text == "Ø12.50"
    assert res.was_salvaged is True

    disp = EndpointQueueDispatcher(max_parallel_endpoints=2)
    events = []
    active_by_key = {"k1": 0, "k2": 0}
    max_overlap_k1 = 0
    lock = threading.Lock()
    done = threading.Event()

    def make_task(key: str, tag: str):
        def _run():
            nonlocal max_overlap_k1
            with lock:
                active_by_key[key] += 1
                if key == "k1":
                    max_overlap_k1 = max(max_overlap_k1, active_by_key[key])
            time.sleep(0.03)
            with lock:
                active_by_key[key] -= 1
                events.append(tag)
                if len(events) == 3:
                    done.set()
        return _run

    disp.submit("k1", "j1", make_task("k1", "k1_a"))
    disp.submit("k1", "j2", make_task("k1", "k1_b"))
    disp.submit("k2", "j3", make_task("k2", "k2_a"))
    assert done.wait(timeout=3.0)
    assert max_overlap_k1 == 1
    assert events.index("k1_a") < events.index("k1_b")


def test_checkpoint_store_wal_and_admin_vault(tmp_path: Path) -> None:
    db_path = tmp_path / "unified.sqlite"
    store = CheckpointStore(db_path)

    conn = store._connect()
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    assert not store.is_admin_password_configured()
    store.set_admin_password("SuperSecret#42")
    assert store.is_admin_password_configured()
    ok, lock = store.verify_admin_password("SuperSecret#42", "127.0.0.1")
    assert ok is True and lock is None

    tok = store.issue_admin_token()
    assert store.verify_admin_token(tok) is True
    assert store.verify_admin_token(tok + "tamper") is False

    # 5 failed attempts trigger 30s lockout
    for i in range(4):
        ok, lock = store.verify_admin_password("wrong", "10.0.0.5")
        assert ok is False and lock is None
    ok, lock = store.verify_admin_password("wrong", "10.0.0.5")
    assert ok is False and lock == store.LOCKOUT_DURATION_SEC

    # Endpoint registration masks secrets on list_endpoints()
    ep = store.create_endpoint(label="GPU1", provider="vllm", base_url="http://10.0.0.2:8000", api_key="secret-xyz")
    listed = store.list_endpoints()
    assert len(listed) == 1
    assert listed[0]["endpoint_id"] == ep["endpoint_id"]
    assert "secret-xyz" not in json.dumps(listed)


def test_manufacturing_relations_excel_and_api_v1(tmp_path: Path) -> None:
    # Build synthetic sheet image + package in SQLite
    img_path = tmp_path / "s1.png"
    img_arr = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img_arr, "Ø25.40 ±0.02", (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.imwrite(str(img_path), img_arr)

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")

    # Virtual condition check (internal hole MMC: 25.38 - 0.05 = 25.33)
    vc = compute_virtual_condition(25.40, 0.02, -0.02, 0.05, "MMC", is_internal_hole=True)
    assert vc["virtual_condition"] == 25.33
    assert vc["feature_mmc"] == 25.38

    pkg = "pkg_aero"
    sheets = [
        SheetRecord(
            sheet_id="sheet_001", package_id=pkg, sheet_number=1,
            source_path="", raster_path=str(img_path), preview_path=str(img_path),
            part_number="AS-9100-PN", revision="C", width_px=800, height_px=600, dpi=300, sha256="x1",
        )
    ]
    views = [
        ViewRegion(view_id="v1", package_id=pkg, sheet_id="sheet_001", view_name="TOP VIEW", view_type=ViewType.ORTHOGRAPHIC, global_bbox=(50, 50, 750, 550))
    ]
    entities = [
        ExtractedEntity(
            entity_id="dim_1", package_id=pkg, sheet_id="sheet_001", view_id="v1",
            entity_type=EntityType.DIMENSION, raw_text="=Ø25.40 ±0.02",
            nominal=25.40, upper_tol=0.02, lower_tol=-0.02,
            global_bbox=(110, 160, 320, 220), confidence=0.92, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        ExtractedEntity(
            entity_id="gdt_1", package_id=pkg, sheet_id="sheet_001", view_id="v1",
            entity_type=EntityType.GDT_FCF, raw_text="|⌖|Ø0.05Ⓜ|A|",
            datum_refs=["A"], global_bbox=(110, 240, 320, 290), confidence=0.90, extractor_tier=ExtractorTier.LFM_3VL,
        ),
        ExtractedEntity(
            entity_id="dat_a", package_id=pkg, sheet_id="sheet_001", view_id="v1",
            entity_type=EntityType.DATUM, raw_text="[A]",
            global_bbox=(350, 240, 390, 280), confidence=0.95, extractor_tier=ExtractorTier.VECTOR,
        ),
    ]
    relations = [
        EntityRelation(
            relation_id="r1", package_id=pkg, relation_type=RelationType.GDT_TO_DATUM,
            source_entity_id="gdt_1", source_sheet_id="sheet_001",
            target_entity_id="dat_a", target_sheet_id="sheet_001",
            is_cross_page=False, role_label="Primary Datum", engineering_meaning="GDT to Datum A", confidence=0.9,
        )
    ]

    conn = init_db(cfg.db_path)
    persist_package(conn, pkg, sheets, views, [], entities, relations)
    flags = run_package_audit(conn, pkg)

    mfg = build_manufacturing_package(pkg, sheets, views, entities, relations, locked_balloon_map={"dim_1": 7})
    assert mfg["characteristics"][0]["balloon_no"] == 7 or any(c["balloon_no"] == 7 for c in mfg["characteristics"])
    cross = CrossPageRelationalEngine().analyze(sheets, entities, relations)
    assert len(cross["master_items"]) == 3

    # Formula injection neutralization
    assert _clean_cell_text("=CMD('calc')").startswith("'=")

    out_dir = cfg.workspace_path / pkg
    out_dir.mkdir(parents=True, exist_ok=True)
    write_as9102_csv(mfg, out_dir / "as9102_form3.csv")
    write_cmm_inspection_program(mfg, out_dir / "cmm_program.csv")
    render_ballooned_pdf_and_png(sheets, mfg, out_dir / "ballooned.pdf", out_dir / "ballooned")
    xlsx_path = export_package_excel(conn, pkg, out_dir / "fai.xlsx", mfg_pkg=mfg, preview_img_path=img_path)
    conn.close()

    wb = load_workbook(xlsx_path)
    assert "AS9100D_Verification" in wb.sheetnames
    assert "GD&T_Master_Matrix" in wb.sheetnames
    assert "AS9100D_Routing" in wb.sheetnames

    ev = evaluate_package_output(mfg, [r.model_dump() for r in relations], [f.model_dump() for f in flags])
    assert ev["total_characteristics"] == 3

    # Save mfg_package.json so REST v1 API routes pick it up
    (out_dir / "mfg_package.json").write_text(json.dumps(mfg), encoding="utf-8")

    # Flask REST API v1 + Unlisted Admin Vault security tests
    app = create_app(cfg)
    client = app.test_client()

    # Dashboard must not leak /ui/admin
    idx_html = client.get("/").get_data(as_text=True)
    assert "/ui/admin" not in idx_html

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/queues").status_code == 200
    assert client.get(f"/api/v1/packages/{pkg}/crop?sheet=sheet_001&bbox=100,150,320,230").mimetype == "image/png"
    assert client.post(f"/api/v1/packages/{pkg}/finalize_balloons").status_code == 200
    assert client.post(f"/api/v1/packages/{pkg}/evaluate").status_code == 200
    assert client.get(f"/api/v1/packages/{pkg}/as9102_form3.csv").status_code == 200
    assert client.get(f"/api/v1/packages/{pkg}/cmm_program.csv").status_code == 200
    assert client.get(f"/api/v1/packages/{pkg}/consolidated_report.html").status_code == 200

    # Lazy artifact regeneration when artifacts_dirty=True after HITL
    hitl_resp = client.post(f"/api/entity/dim_1/hitl", json={"raw_text": "Ø25.40 ±0.01", "entity_type": "DIMENSION", "status": "verified"})
    assert hitl_resp.status_code == 200
    mfg_after = json.loads((out_dir / "mfg_package.json").read_text(encoding="utf-8"))
    assert mfg_after["artifacts_dirty"] is True
    fai_resp = client.get(f"/api/v1/packages/{pkg}/fai_package.xlsx")
    assert fai_resp.status_code == 200
    wb2 = load_workbook(BytesIO(fai_resp.data))
    assert "AS9100D_Verification" in wb2.sheetnames

    # Unlisted Admin Vault security checks
    adm_unauth = client.get("/ui/admin")
    assert adm_unauth.status_code == 200
    assert "no-store" in (adm_unauth.headers.get("Cache-Control") or "")
    assert "noindex" in (adm_unauth.headers.get("X-Robots-Tag") or "")
    assert "gemini_api_key" not in adm_unauth.get_data(as_text=True)
    assert client.get("/api/v1/admin/settings").status_code == 401

    setup_resp = client.post("/api/v1/admin/auth/setup", json={"password": "VaultPassword#99"})
    assert setup_resp.status_code == 200
    adm_authed = client.get("/ui/admin")
    assert "Operator Runtime" in adm_authed.get_data(as_text=True)
    assert client.get("/api/v1/admin/settings").status_code == 200
