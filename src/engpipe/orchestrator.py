"""Sequential RAM-Bounded Orchestrator, Persistent Cache, Endpoint Queue Dispatcher & Fast HITL."""

from __future__ import annotations

import gc
import json
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import psutil

from engpipe.checkpoint_store import CheckpointStore
from engpipe.config import (
    CACHE_EPOCH,
    PipelineConfig,
    canonical_endpoint_queue_key,
    normalize_provider,
    safe_win32_rmtree,
)
from engpipe.manufacturing import (
    build_manufacturing_package,
    render_ballooned_pdf_and_png,
    write_as9102_csv,
    write_cmm_inspection_program,
)
from engpipe.multipage import write_detailed_html_report
from engpipe.schemas import (
    AuditFlag,
    EntityRelation,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    PhaseMetrics,
    RelationType,
    RouteLabel,
    SheetGlobalContext,
    SheetRecord,
    TileRecord,
    TilingMode,
    ViewRegion,
    ViewType,
)
from engpipe.stage0_ingest import ingest_package
from engpipe.stage1_tiling import tile_sheet
from engpipe.stage2_router import route_tiles
from engpipe.stage3a_ocr import run_ocr_phase
from engpipe.stage3b_vlm import create_vlm_adapter
from engpipe.stage4_fusion import fuse_entities
from engpipe.stage4b_relations import (
    CrossPageRelationalEngine,
    DrawingSemanticGraphBuilder,
    build_relation_graph,
    synthesize_meanings,
)
from engpipe.stage5_audit import init_db, persist_package, run_package_audit
from engpipe.stage6_export import export_package_excel, export_package_json


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def _save_models_json(path: Path, items: List[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([i.model_dump() for i in items], indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_models_json(path: Path, model_cls: Any) -> List[Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [model_cls.model_validate(d) for d in data]


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _set_package_status(db_path: Path, package_id: str, status: str) -> None:
    conn = init_db(db_path)
    try:
        conn.execute(
            """INSERT INTO packages (package_id, status) VALUES (?, ?)
               ON CONFLICT(package_id) DO UPDATE SET status = excluded.status""",
            (package_id, status),
        )
        conn.commit()
    finally:
        conn.close()


def delete_package_data(conn: sqlite3.Connection, cfg: PipelineConfig, package_id: str) -> None:
    """Remove all database records and cached sheets/tiles/artifacts safely on Win32."""
    cur = conn.cursor()
    for tbl in ("audit_flags", "relations", "entities", "tile_manifest", "views", "sheets", "packages"):
        cur.execute(f"DELETE FROM {tbl} WHERE package_id = ?", (package_id,))
    conn.commit()

    pkg_dir = cfg.workspace_path / package_id
    safe_win32_rmtree(pkg_dir)


def _load_package_state_from_db(conn: sqlite3.Connection, package_id: str):
    cur = conn.cursor()
    s_rows = cur.execute("SELECT * FROM sheets WHERE package_id = ? ORDER BY sheet_number", (package_id,)).fetchall()
    v_rows = cur.execute("SELECT * FROM views WHERE package_id = ?", (package_id,)).fetchall()
    e_rows = cur.execute("SELECT * FROM entities WHERE package_id = ?", (package_id,)).fetchall()
    r_rows = cur.execute("SELECT * FROM relations WHERE package_id = ?", (package_id,)).fetchall()

    sheets = [
        SheetRecord(
            sheet_id=r["sheet_id"],
            package_id=r["package_id"],
            sheet_number=r["sheet_number"],
            source_path="",
            raster_path=str(Path(r["preview_path"]).parent.parent / "sheets" / f"{r['sheet_id']}.png") if r["preview_path"] else "",
            preview_path=r["preview_path"] or "",
            part_number=r["part_number"],
            revision=r["revision"],
            width_px=r["width_px"],
            height_px=r["height_px"],
            dpi=r["dpi"],
            sha256=r["sha256"] or "",
        )
        for r in s_rows
    ]
    views = [
        ViewRegion(
            view_id=r["view_id"],
            package_id=r["package_id"],
            sheet_id=r["sheet_id"],
            view_name=r["view_name"],
            view_type=ViewType(r["view_type"]),
            scale=r["scale"],
            global_bbox=tuple(json.loads(r["bbox_json"])),
            parent_view_id=r["parent_view_id"],
            engineering_purpose=r["engineering_purpose"] or "",
        )
        for r in v_rows
    ]
    entities = [
        ExtractedEntity(
            entity_id=r["entity_id"],
            package_id=r["package_id"],
            sheet_id=r["sheet_id"],
            view_id=r["view_id"],
            entity_type=EntityType(r["entity_type"]),
            raw_text=r["raw_text"] or "",
            nominal=r["nominal"],
            upper_tol=r["upper_tol"],
            lower_tol=r["lower_tol"],
            datum_refs=json.loads(r["datum_refs_json"] or "[]"),
            global_bbox=tuple(json.loads(r["bbox_json"] or "[0,0,10,10]")),
            confidence=float(r["confidence"] or 0.0),
            extractor_tier=ExtractorTier(r["extractor_tier"]),
            engineering_meaning=r["engineering_meaning"] or "",
            needs_hitl=bool(r["needs_hitl"]),
        )
        for r in e_rows
    ]
    relations = [
        EntityRelation(
            relation_id=r["relation_id"],
            package_id=r["package_id"],
            relation_type=RelationType(r["relation_type"]),
            source_entity_id=r["source_entity_id"],
            source_sheet_id=r["source_sheet_id"],
            target_entity_id=r["target_entity_id"],
            target_sheet_id=r["target_sheet_id"],
            is_cross_page=bool(r["is_cross_page"]),
            role_label=r["role_label"] or "",
            engineering_meaning=r["engineering_meaning"] or "",
            confidence=float(r["confidence"] or 0.0),
        )
        for r in r_rows
    ]
    return sheets, views, entities, relations


def _build_and_save_deliverables(
    conn: sqlite3.Connection,
    cfg: PipelineConfig,
    package_id: str,
    sheets: List[SheetRecord],
    views: List[ViewRegion],
    entities: List[ExtractedEntity],
    relations: List[EntityRelation],
    hitl_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    locked_balloon_map: Optional[Dict[str, int]] = None,
    export_artifacts: bool = True,
) -> Dict[str, Any]:
    pkg_dir = cfg.workspace_path / package_id
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # Preserve locked_balloon_map if previously created
    mfg_file = pkg_dir / "mfg_package.json"
    if locked_balloon_map is None and mfg_file.exists():
        try:
            prev_mfg = json.loads(mfg_file.read_text(encoding="utf-8"))
            locked_balloon_map = prev_mfg.get("locked_balloon_map")
        except Exception:
            locked_balloon_map = None

    semantic_graph = DrawingSemanticGraphBuilder(sheets, views, entities, relations).build()
    cross_analysis = CrossPageRelationalEngine().analyze(sheets, entities, relations)

    ctx = SheetGlobalContext(
        part_number=next((s.part_number for s in sheets if s.part_number), "") or "",
        revision=next((s.revision for s in sheets if s.revision), "") or "",
    )
    mfg_pkg = build_manufacturing_package(
        package_id=package_id,
        sheets=sheets,
        views=views,
        entities=entities,
        relations=relations,
        hitl_overrides=hitl_overrides,
        locked_balloon_map=locked_balloon_map,
        context=ctx,
    )
    mfg_pkg["semantic_graph"] = semantic_graph
    mfg_pkg["cross_analysis"] = cross_analysis
    mfg_pkg["artifacts_dirty"] = not export_artifacts
    _save_json(mfg_file, mfg_pkg)

    out_paths: Dict[str, Any] = {"mfg_pkg": mfg_pkg}
    if export_artifacts:
        excel_path = export_package_excel(
            conn,
            package_id,
            pkg_dir / f"{package_id}_audit.xlsx",
            mfg_pkg=None,
        )
        fai_excel_path = export_package_excel(
            conn,
            package_id,
            pkg_dir / "fai_package.xlsx",
            mfg_pkg=mfg_pkg,
            preview_img_path=Path(sheets[0].preview_path) if sheets and sheets[0].preview_path else None,
        )
        json_path = export_package_json(conn, package_id, pkg_dir / f"{package_id}_graph.json")
        as9102_path = write_as9102_csv(mfg_pkg, pkg_dir / "as9102_form3.csv")
        cmm_path = write_cmm_inspection_program(mfg_pkg, pkg_dir / "cmm_program.csv")
        bal_pdf, _ = render_ballooned_pdf_and_png(sheets, mfg_pkg, pkg_dir / "ballooned.pdf", pkg_dir / "ballooned")
        html_path = write_detailed_html_report(package_id, sheets, mfg_pkg, cross_analysis, pkg_dir / "consolidated_report.html")
        out_paths.update({
            "excel_path": str(excel_path),
            "fai_excel_path": str(fai_excel_path),
            "json_path": str(json_path),
            "as9102_path": str(as9102_path),
            "cmm_path": str(cmm_path),
            "ballooned_pdf": str(bal_pdf),
            "html_report": str(html_path),
        })
    return out_paths


def rebuild_package_manufacturing(
    package_id: str,
    cfg: PipelineConfig,
    hitl_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    locked_balloon_map: Optional[Dict[str, int]] = None,
    export_artifacts: bool = True,
) -> Dict[str, Any]:
    """Sub-50ms HITL / manufacturing rebuild without touching VLM/OCR stages."""
    conn = init_db(cfg.db_path)
    try:
        sheets, views, entities, relations = _load_package_state_from_db(conn, package_id)
        synthesize_meanings(sheets, views, entities, relations)
        res = _build_and_save_deliverables(
            conn=conn,
            cfg=cfg,
            package_id=package_id,
            sheets=sheets,
            views=views,
            entities=entities,
            relations=relations,
            hitl_overrides=hitl_overrides,
            locked_balloon_map=locked_balloon_map,
            export_artifacts=export_artifacts,
        )
        return res
    finally:
        conn.close()


# ------------------------------------------------------------------
# Per-Endpoint FIFO Queue Dispatcher
# ------------------------------------------------------------------


class EndpointQueueDispatcher:
    """Strictly 1 running job per endpoint lane (FIFO), parallel across distinct endpoints."""

    def __init__(self, max_parallel_endpoints: int = 4) -> None:
        self.max_parallel_endpoints = max(1, max_parallel_endpoints)
        self._lock = threading.Lock()
        self._lanes: Dict[str, Deque[tuple[str, Callable[[], None]]]] = defaultdict(deque)
        self._running: Dict[str, str] = {}

    def submit(self, queue_key: str, job_id: str, worker_fn: Callable[[], None]) -> int:
        with self._lock:
            self._lanes[queue_key].append((job_id, worker_fn))
            pos = len(self._lanes[queue_key]) + (1 if queue_key in self._running else 0)
            self._schedule_unlocked()
            return pos

    def active_lane_count(self) -> int:
        with self._lock:
            return len(self._running)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            lanes = []
            for k in sorted(set(self._lanes.keys()) | set(self._running.keys())):
                lanes.append({
                    "queue_key": k,
                    "running_job_id": self._running.get(k),
                    "queued_job_ids": [jid for jid, _ in self._lanes.get(k, [])],
                })
            return {
                "max_parallel_endpoints": self.max_parallel_endpoints,
                "active_lanes": len(self._running),
                "lanes": lanes,
            }

    def _schedule_unlocked(self) -> None:
        for qk, dq in list(self._lanes.items()):
            if qk in self._running or not dq:
                continue
            if len(self._running) >= self.max_parallel_endpoints:
                break
            job_id, fn = dq.popleft()
            self._running[qk] = job_id
            threading.Thread(
                target=self._run_lane_task, args=(qk, job_id, fn), name=f"lane-{job_id}", daemon=True
            ).start()

    def _run_lane_task(self, queue_key: str, job_id: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        finally:
            with self._lock:
                self._running.pop(queue_key, None)
                self._schedule_unlocked()


# ------------------------------------------------------------------
# Sequential RAM-Bounded Pipeline Runner
# ------------------------------------------------------------------


def run_pipeline(
    input_dir: Path,
    package_id: str,
    cfg: PipelineConfig,
    vlm_adapter_name: Optional[str] = None,
    page_spec: Optional[str] = None,
    mode: Optional[str] = None,
    resume: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, object]:
    """Execute Phases A-E sequentially within RAM ceiling, caching tiles/results into SQLite + disk."""

    def emit(stage: str, message: str, **extra: Any) -> None:
        if progress_cb:
            progress_cb(message)
        if event_cb:
            event_cb({"stage": stage, "message": message, "peak_rss_mb": _rss_mb(), **extra})

    def forward_child_event(evt: Dict[str, Any]) -> None:
        if progress_cb and "message" in evt:
            progress_cb(str(evt["message"]))
        if event_cb:
            event_cb({"peak_rss_mb": _rss_mb(), **evt})

    def check_cancel() -> None:
        if cancel_check and cancel_check():
            raise InterruptedError(f"Job for package '{package_id}' was cancelled.")

    metrics: List[PhaseMetrics] = []
    pkg_dir = cfg.workspace_path / package_id
    cache_dir = pkg_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_file = cache_dir / "run_meta.json"
    sheets_file = cache_dir / "sheets.json"
    vectors_file = cache_dir / "vectors.json"
    views_file = cache_dir / "views.json"
    tiles_file = cache_dir / "tiles.json"
    ocr_file = cache_dir / "ocr.json"
    vlm_file = cache_dir / "vlm.json"

    active_mode = (mode or cfg.router.mode or "balanced").lower()
    norm_pages = (page_spec or "all").strip() or "all"

    prev_meta: Dict[str, Any] = {}
    if meta_file.exists():
        try:
            prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            prev_meta = {}
    if not input_dir.exists() and prev_meta.get("input_dir"):
        input_dir = Path(prev_meta["input_dir"])

    _set_package_status(cfg.db_path, package_id, "RUNNING")

    try:
        # Phase A (Stage 0)
        t0 = time.perf_counter()
        check_cancel()
        same_pages = prev_meta.get("page_spec", "all") == norm_pages
        can_reuse_stage0 = resume and same_pages and sheets_file.exists() and vectors_file.exists()
        sheets: List[SheetRecord] = []
        vector_entities: List[ExtractedEntity] = []

        if can_reuse_stage0:
            cached_sheets = _load_models_json(sheets_file, SheetRecord)
            if cached_sheets and all(Path(s.raster_path).exists() for s in cached_sheets):
                sheets = cached_sheets
                vector_entities = _load_models_json(vectors_file, ExtractedEntity)
                emit(
                    "STAGE_0",
                    f"Phase A: Restored {len(sheets)} cached sheet(s) & {len(vector_entities)} vector entities.",
                    total_sheets=len(sheets),
                    current_sheet=len(sheets),
                    entities_extracted=len(vector_entities),
                    step_current=len(sheets),
                    step_total=len(sheets),
                )

        if not sheets:
            emit("STAGE_0", f"Phase A: Ingesting sheets (pages={norm_pages}, 350 DPI grayscale)...")
            sheets, vector_entities = ingest_package(
                input_dir, package_id, cfg, page_spec=norm_pages, event_cb=forward_child_event
            )
            _save_models_json(sheets_file, sheets)
            _save_models_json(vectors_file, vector_entities)
            _save_json(
                meta_file,
                {
                    "package_id": package_id,
                    "input_dir": str(input_dir),
                    "page_spec": norm_pages,
                    "mode": active_mode,
                    "vlm_adapter": vlm_adapter_name or cfg.vlm.active_adapter,
                    "cache_epoch": CACHE_EPOCH,
                },
            )
            for f in (views_file, tiles_file, ocr_file, vlm_file):
                f.unlink(missing_ok=True)
        else:
            _save_json(
                meta_file,
                {
                    "package_id": package_id,
                    "input_dir": str(input_dir),
                    "page_spec": norm_pages,
                    "mode": active_mode,
                    "vlm_adapter": vlm_adapter_name or cfg.vlm.active_adapter,
                    "cache_epoch": CACHE_EPOCH,
                },
            )

        # Phase A (Stage 1)
        check_cancel()
        all_tiles: List[TileRecord] = []
        all_views: List[ViewRegion] = []
        can_reuse_stage1 = resume and same_pages and tiles_file.exists() and views_file.exists()
        if can_reuse_stage1:
            cached_tiles = _load_models_json(tiles_file, TileRecord)
            cached_views = _load_models_json(views_file, ViewRegion)
            missing_crops = [
                t for t in cached_tiles
                if t.route_label not in (RouteLabel.DROPPED_BLANK, RouteLabel.VECTOR_COVERED)
                and t.crop_path and not Path(t.crop_path).exists()
            ]
            if cached_tiles and not missing_crops:
                all_tiles = cached_tiles
                all_views = cached_views

        def _tile_counts(tiles_list: List[TileRecord]) -> Dict[str, int]:
            blank_cnt = sum(1 for t in tiles_list if t.route_label == RouteLabel.DROPPED_BLANK)
            vec_cnt = sum(1 for t in tiles_list if t.route_label == RouteLabel.VECTOR_COVERED)
            roi_cnt = sum(
                1 for t in tiles_list
                if t.tiling_mode == TilingMode.STRUCTURAL_ROI and t.route_label != RouteLabel.VECTOR_COVERED
            )
            coarse_cnt = sum(
                1 for t in tiles_list
                if t.tiling_mode == TilingMode.ADAPTIVE_COARSE
                and t.route_label not in (RouteLabel.DROPPED_BLANK, RouteLabel.VECTOR_COVERED)
            )
            fine_cnt = sum(
                1 for t in tiles_list
                if t.tiling_mode == TilingMode.ADAPTIVE_FINE and t.route_label != RouteLabel.DROPPED_BLANK
            )
            return {
                "tiles_total": len(tiles_list),
                "tiles_blank": blank_cnt + vec_cnt,
                "tiles_roi": roi_cnt,
                "tiles_coarse": coarse_cnt,
                "tiles_fine": fine_cnt,
                "tiles_active": len(tiles_list) - blank_cnt - vec_cnt,
                "vec_cnt": vec_cnt,
            }

        if all_tiles:
            tc = _tile_counts(all_tiles)
            emit(
                "STAGE_1",
                f"Phase A: Restored cached tiling ({tc['tiles_total']} total, {tc['tiles_active']} active, {tc['vec_cnt']} vector-covered).",
                total_sheets=len(sheets),
                current_sheet=len(sheets),
                step_current=len(sheets),
                step_total=len(sheets),
                **{k: v for k, v in tc.items() if k != "vec_cnt"},
            )
        else:
            emit(
                "STAGE_1",
                f"Phase A: Adaptive Hybrid Tiling across {len(sheets)} sheet(s)...",
                total_sheets=len(sheets),
                entities_extracted=len(vector_entities),
                step_current=0,
                step_total=len(sheets),
            )
            vec_by_sheet: Dict[str, List[ExtractedEntity]] = {}
            for ve in vector_entities:
                vec_by_sheet.setdefault(ve.sheet_id, []).append(ve)
            for s_idx, sheet in enumerate(sheets, start=1):
                check_cancel()
                s_tiles, s_views = tile_sheet(sheet, cfg, sheet_vectors=vec_by_sheet.get(sheet.sheet_id, []))
                all_tiles.extend(s_tiles)
                all_views.extend(s_views)
                tc = _tile_counts(all_tiles)
                emit(
                    "STAGE_1",
                    f"Tiled Sheet {s_idx}/{len(sheets)} ({sheet.sheet_id}): {tc['tiles_total']} total ({tc['tiles_active']} active, {tc['vec_cnt']} vector-covered, {tc['tiles_fine']} fine)",
                    current_sheet=s_idx,
                    total_sheets=len(sheets),
                    step_current=s_idx,
                    step_total=len(sheets),
                    **{k: v for k, v in tc.items() if k != "vec_cnt"},
                )
            _save_models_json(views_file, all_views)
            _save_models_json(tiles_file, all_tiles)

        metrics.append(
            PhaseMetrics(
                phase="Phase A (Ingest + Adaptive Hybrid Tiling)",
                wall_time_s=round(time.perf_counter() - t0, 3),
                peak_rss_mb=_rss_mb(),
                notes=f"{len(sheets)} sheets, {len(all_tiles)} tiles, {len(vector_entities)} vector entities",
            )
        )

        # Phase B (Stage 2)
        t0 = time.perf_counter()
        check_cancel()
        unrouted_cnt = sum(1 for t in all_tiles if t.route_label is None)
        emit(
            "STAGE_2",
            f"Phase B: Routing {unrouted_cnt} remaining tile(s) (mode={active_mode})...",
            step_current=0,
            step_total=max(1, unrouted_cnt),
        )
        all_tiles = route_tiles(
            all_tiles,
            sheets,
            cfg,
            mode=active_mode,
            event_cb=forward_child_event,
            checkpoint_cb=lambda tl: _save_models_json(tiles_file, tl),
        )
        _save_models_json(tiles_file, all_tiles)
        gc.collect()
        tc = _tile_counts(all_tiles)
        emit(
            "STAGE_2",
            f"Phase B complete: {tc['tiles_active']} active tiles routed.",
            step_current=max(1, unrouted_cnt),
            step_total=max(1, unrouted_cnt),
            **{k: v for k, v in tc.items() if k != "vec_cnt"},
        )
        metrics.append(
            PhaseMetrics(
                phase="Phase B (LFM D1 Router)",
                wall_time_s=round(time.perf_counter() - t0, 3),
                peak_rss_mb=_rss_mb(),
                notes=f"{tc['tiles_active']} active routed tiles",
            )
        )

        # Phase C (Stage 3A)
        t0 = time.perf_counter()
        check_cancel()
        prev_ocr_entities: List[ExtractedEntity] = []
        prev_escalations: List[Dict[str, Any]] = []
        done_ocr_ids: set[str] = set()
        if resume and ocr_file.exists():
            ocr_ckpt = json.loads(ocr_file.read_text(encoding="utf-8"))
            prev_ocr_entities = [ExtractedEntity.model_validate(d) for d in ocr_ckpt.get("entities", [])]
            prev_escalations = list(ocr_ckpt.get("escalations", []))
            done_ocr_ids = set(ocr_ckpt.get("done_tile_ids", []))

        ocr_pending_cnt = sum(
            1 for t in all_tiles
            if t.route_label in (RouteLabel.TEXT_SIMPLE, RouteLabel.MIXED_COMPLEX)
            and t.tile_id not in done_ocr_ids
            and not (t.route_label == RouteLabel.TEXT_SIMPLE and t.processed_ok)
            and t.crop_path and Path(t.crop_path).exists()
        )
        emit(
            "STAGE_3A",
            f"Phase C: Running indra-ocr (0° & 90°) on {ocr_pending_cnt} pending tile(s)...",
            step_current=0,
            step_total=max(1, ocr_pending_cnt),
        )

        def _save_ocr_ckpt(ents: List[ExtractedEntity], escs: List[Dict[str, Any]], done_ids: set[str]) -> None:
            ser_escs = []
            for esc in escs:
                t_obj = esc.get("tile")
                ser_escs.append({
                    "crop_path": esc["crop_path"],
                    "sheet_id": esc["sheet_id"],
                    "global_bbox": list(esc["global_bbox"]),
                    "tile_id": t_obj.tile_id if t_obj else esc.get("tile_id"),
                })
            _save_json(
                ocr_file,
                {"entities": [e.model_dump() for e in ents], "escalations": ser_escs, "done_tile_ids": sorted(done_ids)},
            )
            _save_models_json(tiles_file, all_tiles)

        tile_by_id = {t.tile_id: t for t in all_tiles}
        for esc in prev_escalations:
            if "tile" not in esc and esc.get("tile_id") in tile_by_id:
                esc["tile"] = tile_by_id[esc["tile_id"]]

        ocr_entities, escalated_crops = run_ocr_phase(
            all_tiles,
            sheets,
            cfg,
            event_cb=forward_child_event,
            done_tile_ids=done_ocr_ids,
            existing_entities=prev_ocr_entities,
            existing_escalations=prev_escalations,
            checkpoint_cb=_save_ocr_ckpt,
        )
        _save_ocr_ckpt(
            ocr_entities,
            escalated_crops,
            done_ocr_ids | {t.tile_id for t in all_tiles if t.route_label in (RouteLabel.TEXT_SIMPLE, RouteLabel.MIXED_COMPLEX)},
        )
        gc.collect()
        emit(
            "STAGE_3A",
            f"Phase C complete: {len(ocr_entities)} OCR entities, {len(escalated_crops)} escalated crops.",
            entities_extracted=len(vector_entities) + len(ocr_entities),
            step_current=max(1, ocr_pending_cnt),
            step_total=max(1, ocr_pending_cnt),
        )
        metrics.append(
            PhaseMetrics(
                phase="Phase C (indra-ocr 0°/90°)",
                wall_time_s=round(time.perf_counter() - t0, 3),
                peak_rss_mb=_rss_mb(),
                notes=f"{len(ocr_entities)} OCR entities, {len(escalated_crops)} escalated crops",
            )
        )

        # Phase D (Stage 3B)
        t0 = time.perf_counter()
        check_cancel()
        vlm_entities: List[ExtractedEntity] = []
        done_vlm_keys: set[str] = set()
        if resume and vlm_file.exists():
            vlm_ckpt = json.loads(vlm_file.read_text(encoding="utf-8"))
            vlm_entities = [ExtractedEntity.model_validate(d) for d in vlm_ckpt.get("entities", [])]
            done_vlm_keys = set(vlm_ckpt.get("done_keys", []))

        vlm_tiles = [
            t for t in all_tiles
            if t.route_label in (RouteLabel.SYMBOL_DENSE, RouteLabel.MIXED_COMPLEX)
            and not t.processed_ok
            and t.tile_id not in done_vlm_keys
            and t.crop_path and Path(t.crop_path).exists()
        ]
        pending_escalations = [
            esc for esc in escalated_crops
            if esc["crop_path"] not in done_vlm_keys and Path(esc["crop_path"]).exists()
        ]

        adapter_name = vlm_adapter_name or cfg.vlm.active_adapter
        total_vlm = len(vlm_tiles) + len(pending_escalations)
        emit(
            "STAGE_3B",
            f"Phase D: Loading VLM ({adapter_name}) for {len(vlm_tiles)} tile(s) + {len(pending_escalations)} escalation(s)...",
            step_current=0,
            step_total=max(1, total_vlm),
        )
        if total_vlm > 0 and adapter_name != "none":
            adapter = create_vlm_adapter(cfg, adapter_name)
            model_exists = adapter_name == "mock" or (hasattr(adapter, "model_path") and Path(adapter.model_path).exists())
            if model_exists:
                with adapter:
                    done_vlm = 0
                    for tile in vlm_tiles:
                        check_cancel()
                        done_vlm += 1
                        emit(
                            "STAGE_3B",
                            f"VLM ({adapter_name}) extracting crop {done_vlm}/{total_vlm}: {tile.tile_id}",
                            current_tile=tile.tile_id,
                            step_current=done_vlm - 1,
                            step_total=total_vlm,
                        )
                        try:
                            ents = adapter.extract_crop(
                                Path(tile.crop_path),
                                package_id=package_id,
                                sheet_id=tile.sheet_id,
                                global_bbox=tile.global_bbox,
                                tile=tile,
                            )
                            vlm_entities.extend(ents)
                        finally:
                            tile.processed_ok = True
                            done_vlm_keys.add(tile.tile_id)
                            _save_json(
                                vlm_file,
                                {"entities": [e.model_dump() for e in vlm_entities], "done_keys": sorted(done_vlm_keys)},
                            )
                            _save_models_json(tiles_file, all_tiles)
                        emit(
                            "STAGE_3B",
                            f"VLM ({adapter_name}) finished {done_vlm}/{total_vlm}: {tile.tile_id}",
                            current_tile=tile.tile_id,
                            entities_extracted=len(vector_entities) + len(ocr_entities) + len(vlm_entities),
                            step_current=done_vlm,
                            step_total=total_vlm,
                        )
                    for esc in pending_escalations:
                        check_cancel()
                        done_vlm += 1
                        try:
                            ents = adapter.extract_crop(
                                Path(esc["crop_path"]),
                                package_id=package_id,
                                sheet_id=esc["sheet_id"],
                                global_bbox=tuple(esc["global_bbox"]),
                                tile=esc.get("tile"),
                            )
                            vlm_entities.extend(ents)
                        except Exception:
                            pass
                        done_vlm_keys.add(esc["crop_path"])
                        _save_json(
                            vlm_file,
                            {"entities": [e.model_dump() for e in vlm_entities], "done_keys": sorted(done_vlm_keys)},
                        )
                        emit(
                            "STAGE_3B",
                            f"VLM ({adapter_name}) escalation {done_vlm}/{total_vlm} complete",
                            entities_extracted=len(vector_entities) + len(ocr_entities) + len(vlm_entities),
                            step_current=done_vlm,
                            step_total=total_vlm,
                        )
            else:
                for tile in vlm_tiles:
                    tile.processed_ok = True
                _save_models_json(tiles_file, all_tiles)

        gc.collect()
        metrics.append(
            PhaseMetrics(
                phase=f"Phase D (VLM: {adapter_name})",
                wall_time_s=round(time.perf_counter() - t0, 3),
                peak_rss_mb=_rss_mb(),
                notes=f"{len(vlm_entities)} VLM entities",
            )
        )

        # Phase E (Stages 4, 4B, 5, AS9100D Manufacturing & Stage 6 Deliverables)
        t0 = time.perf_counter()
        check_cancel()
        emit("STAGE_4_6", "Phase E: Ink-gate fusion & IoU deduplication...", step_current=1, step_total=4)
        raw_entities = [*vector_entities, *ocr_entities, *vlm_entities]
        fused_entities = fuse_entities(raw_entities, iou_threshold=cfg.fusion.iou_merge_threshold)

        emit("STAGE_4_6", "Phase E: Building Semantic Graph, Virtual Condition & Relations...", step_current=2, step_total=4)
        relations = build_relation_graph(package_id, sheets, all_views, fused_entities, cfg)

        emit("STAGE_4_6", "Phase E: Running SQLite WAL audit rules...", step_current=3, step_total=4)
        conn = init_db(cfg.db_path)
        try:
            persist_package(
                conn=conn,
                package_id=package_id,
                sheets=sheets,
                views=all_views,
                tiles=all_tiles,
                entities=fused_entities,
                relations=relations,
            )
            flags: List[AuditFlag] = run_package_audit(conn, package_id)
            emit("STAGE_4_6", "Phase E: Exporting Aerospace Excel, CSVs, Ballooned PDF & HTML...", step_current=4, step_total=4)
            store = CheckpointStore(cfg.db_path)
            hitl_ovs = store.get_hitl_overrides(package_id)
            deliv = _build_and_save_deliverables(
                conn=conn,
                cfg=cfg,
                package_id=package_id,
                sheets=sheets,
                views=all_views,
                entities=fused_entities,
                relations=relations,
                hitl_overrides=hitl_ovs,
                export_artifacts=True,
            )
        finally:
            conn.close()

        metrics.append(
            PhaseMetrics(
                phase="Phase E (Fusion + Relations + Audit + AS9100D Export)",
                wall_time_s=round(time.perf_counter() - t0, 3),
                peak_rss_mb=_rss_mb(),
                notes=f"{len(fused_entities)} entities, {len(relations)} relations, {len(flags)} flags",
            )
        )

        emit(
            "DONE",
            f"Completed {package_id}: {len(sheets)} sheets, {len(fused_entities)} entities, {len(relations)} relations, {len(flags)} flags.",
            entities_extracted=len(fused_entities),
            step_current=4,
            step_total=4,
        )

        return {
            "package_id": package_id,
            "sheets": sheets,
            "views": all_views,
            "tiles": all_tiles,
            "entities": fused_entities,
            "relations": relations,
            "flags": flags,
            "mfg_pkg": deliv["mfg_pkg"],
            "excel_path": deliv["excel_path"],
            "json_path": deliv["json_path"],
            "as9102_path": deliv["as9102_path"],
            "cmm_path": deliv["cmm_path"],
            "ballooned_pdf": deliv["ballooned_pdf"],
            "html_report": deliv["html_report"],
            "metrics": [m.model_dump() for m in metrics],
        }
    except InterruptedError:
        _set_package_status(cfg.db_path, package_id, "CANCELLED")
        raise
    except Exception:
        _set_package_status(cfg.db_path, package_id, "PAUSED")
        raise
