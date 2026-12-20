"""Unified Flask Routes: Dashboard, Viewfinder, Fast HITL, AS9100D Deliverables, Queues & Admin Vault."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.utils import secure_filename

from engpipe.checkpoint_store import CheckpointStore
from engpipe.config import (
    CACHE_EPOCH,
    DENSITY_PRESETS,
    SCHEMA_VERSION,
    PipelineConfig,
    check_windows_commit_headroom_mb,
)
from engpipe.evaluator import evaluate_package_output
from engpipe.inference_backends import probe_provider_server, run_admin_vlm_smoke_test
from engpipe.orchestrator import delete_package_data, rebuild_package_manufacturing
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
from engpipe.stage4b_relations import synthesize_meanings
from engpipe.stage5_audit import init_db
from engpipe.stage6_export import export_package_excel_bytes
from engpipe.text_parsers import (
    extract_datum_refs,
    extract_symbol_tokens,
    parse_dimension_values,
)
from engpipe.web.jobs import GLOBAL_JOB_MANAGER

bp = Blueprint("viewfinder", __name__)
ADMIN_COOKIE = "eng_tiler_admin_session"


def _get_cfg() -> PipelineConfig:
    return current_app.config["ENGPIPE_CFG"]


def _get_store() -> CheckpointStore:
    return CheckpointStore(_get_cfg().db_path)


def _get_db() -> sqlite3.Connection:
    return init_db(_get_cfg().db_path)


def _is_loopback_request() -> bool:
    addr = (request.remote_addr or "").strip()
    return addr in ("127.0.0.1", "::1", "localhost", "")


def _is_admin_authed(store: CheckpointStore) -> bool:
    tok = request.cookies.get(ADMIN_COOKIE) or request.headers.get("X-Admin-Token")
    return store.verify_admin_token(tok)


def _no_cache_admin(resp: Response) -> Response:
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    return resp


def _load_package_objects(conn: sqlite3.Connection, package_id: str):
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
            raster_path="",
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
            raw_symbol_tokens=extract_symbol_tokens(r["raw_text"] or ""),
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


# ------------------------------------------------------------------
# Dashboard & Package Operations
# ------------------------------------------------------------------


@bp.route("/", methods=["GET"])
@bp.route("/ui/", methods=["GET"])
def index():
    cfg = _get_cfg()
    store = _get_store()
    conn = _get_db()
    try:
        cur = conn.cursor()
        pkgs = cur.execute("SELECT * FROM packages ORDER BY created_at DESC").fetchall()
        seen_ids: set[str] = set()
        cards: List[Dict[str, Any]] = []
        for p in pkgs:
            pid = p["package_id"]
            seen_ids.add(pid)
            sheets = cur.execute(
                "SELECT sheet_id, sheet_number, part_number, revision FROM sheets WHERE package_id = ? ORDER BY sheet_number",
                (pid,),
            ).fetchall()
            ent_cnt = cur.execute("SELECT COUNT(*) FROM entities WHERE package_id = ?", (pid,)).fetchone()[0]
            rel_cnt = cur.execute("SELECT COUNT(*) FROM relations WHERE package_id = ?", (pid,)).fetchone()[0]
            open_err = cur.execute(
                "SELECT COUNT(*) FROM audit_flags WHERE package_id = ? AND resolved = 0 AND severity = 'ERROR'",
                (pid,),
            ).fetchone()[0]
            open_flags = cur.execute(
                "SELECT COUNT(*) FROM audit_flags WHERE package_id = ? AND resolved = 0",
                (pid,),
            ).fetchone()[0]
            pass_rate = max(0.0, round(100.0 - open_err * 10.0, 1))
            pkg_dir = cfg.workspace_path / pid
            cache_dir = pkg_dir / "cache"
            tiles_cached = 0
            if (cache_dir / "tiles.json").exists():
                try:
                    tiles_cached = len(json.loads((cache_dir / "tiles.json").read_text(encoding="utf-8")))
                except Exception:
                    tiles_cached = 0
            meta = {}
            if (cache_dir / "run_meta.json").exists():
                try:
                    meta = json.loads((cache_dir / "run_meta.json").read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            cards.append({
                "package_id": pid,
                "status": p["status"],
                "created_at": p["created_at"],
                "sheets": [dict(s) for s in sheets],
                "entity_count": ent_cnt,
                "relation_count": rel_cnt,
                "open_flags": open_flags,
                "pass_rate": pass_rate,
                "has_cache": (cache_dir / "tiles.json").exists() or (cache_dir / "sheets.json").exists(),
                "tiles_cached": tiles_cached,
                "page_spec": meta.get("page_spec", "all"),
                "mode": meta.get("mode", cfg.router.mode),
                "has_mfg": (pkg_dir / "mfg_package.json").exists(),
            })

        if cfg.workspace_path.exists():
            for pkg_dir in sorted(cfg.workspace_path.iterdir()):
                if not pkg_dir.is_dir():
                    continue
                pid = pkg_dir.name
                if pid in seen_ids:
                    continue
                if not ((pkg_dir / "inputs").exists() or (pkg_dir / "cache").exists()):
                    continue
                cache_dir = pkg_dir / "cache"
                tiles_cached = 0
                if (cache_dir / "tiles.json").exists():
                    try:
                        tiles_cached = len(json.loads((cache_dir / "tiles.json").read_text(encoding="utf-8")))
                    except Exception:
                        tiles_cached = 0
                cards.append({
                    "package_id": pid,
                    "status": "PAUSED",
                    "created_at": "",
                    "sheets": [],
                    "entity_count": 0,
                    "relation_count": 0,
                    "open_flags": 0,
                    "pass_rate": 0.0,
                    "has_cache": True,
                    "tiles_cached": tiles_cached,
                    "page_spec": "all",
                    "mode": cfg.router.mode,
                    "has_mfg": False,
                })

        return render_template(
            "index.html",
            packages=cards,
            active_jobs=GLOBAL_JOB_MANAGER.list_active(),
            endpoints=store.list_endpoints(),
            densities=list(DENSITY_PRESETS.keys()),
            default_density=cfg.tiling.density,
            queue_overview=GLOBAL_JOB_MANAGER.dispatcher.snapshot(),
        )
    finally:
        conn.close()


@bp.route("/upload", methods=["POST"])
@bp.route("/ui/upload", methods=["POST"])
def upload_and_run():
    base_cfg = _get_cfg()
    raw_pid = request.form.get("package_id", "").strip() or "pkg_upload"
    package_id = re.sub(r"[^A-Za-z0-9_\-]", "_", raw_pid)
    page_scope = request.form.get("page_scope", "all").strip()
    page_range = request.form.get("page_range", "").strip()
    page_spec = "all" if page_scope == "all" or not page_range else page_range
    mode = request.form.get("mode", base_cfg.router.mode).strip() or base_cfg.router.mode
    density = request.form.get("density", base_cfg.tiling.density).strip() or base_cfg.tiling.density
    endpoint_id = request.form.get("endpoint_id", "local").strip()
    resume = request.form.get("resume", "false").lower() in ("1", "true", "yes", "on")

    files = request.files.getlist("files")
    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify({"error": "No drawing files uploaded"}), 400
        return redirect(url_for("viewfinder.index"))

    upload_dir = base_cfg.workspace_path / package_id / "inputs"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for f in valid_files:
        fname = secure_filename(f.filename)
        if fname:
            f.save(str(upload_dir / fname))

    eff_cfg = GLOBAL_JOB_MANAGER.build_effective_config(base_cfg, density=density, endpoint_id=endpoint_id)
    job = GLOBAL_JOB_MANAGER.start_job(
        upload_dir, package_id, eff_cfg, page_spec=page_spec, mode=mode, resume=resume
    )
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({
            "job_id": job.job_id,
            "package_id": package_id,
            "status_url": url_for("viewfinder.api_job_status", job_id=job.job_id),
        }), 202
    return redirect(url_for("viewfinder.job_status_page", job_id=job.job_id))


@bp.route("/package/<package_id>/resume", methods=["POST"])
def resume_package(package_id: str):
    cfg = _get_cfg()
    data = request.get_json(silent=True) or request.form or {}
    pkg_dir = cfg.workspace_path / package_id
    upload_dir = pkg_dir / "inputs"
    cache_dir = pkg_dir / "cache"
    meta: Dict[str, Any] = {}
    if (cache_dir / "run_meta.json").exists():
        try:
            meta = json.loads((cache_dir / "run_meta.json").read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    if not upload_dir.exists() and meta.get("input_dir"):
        upload_dir = Path(meta["input_dir"])

    page_spec = str(data.get("page_spec") or meta.get("page_spec") or "all")
    mode = str(data.get("mode") or meta.get("mode") or cfg.router.mode)
    eff_cfg = GLOBAL_JOB_MANAGER.build_effective_config(
        cfg,
        density=data.get("density"),
        endpoint_id=data.get("endpoint_id"),
    )

    job = GLOBAL_JOB_MANAGER.start_job(
        upload_dir, package_id, eff_cfg, page_spec=page_spec, mode=mode, resume=True
    )
    if request.headers.get("X-Requested-With") == "fetch" or request.is_json:
        return jsonify({
            "job_id": job.job_id,
            "package_id": package_id,
            "status_url": url_for("viewfinder.api_job_status", job_id=job.job_id),
        }), 202
    return redirect(url_for("viewfinder.job_status_page", job_id=job.job_id))


@bp.route("/package/<package_id>/delete", methods=["POST"])
@bp.route("/ui/jobs/<package_id>/delete", methods=["POST"])
def delete_package(package_id: str):
    cfg = _get_cfg()
    conn = _get_db()
    try:
        delete_package_data(conn, cfg, package_id)
    finally:
        conn.close()
    if request.headers.get("X-Requested-With") == "fetch" or request.is_json:
        return jsonify({"status": "deleted", "package_id": package_id})
    return redirect(url_for("viewfinder.index"))


@bp.route("/job/<job_id>", methods=["GET"])
def job_status_page(job_id: str):
    cfg = _get_cfg()
    store = _get_store()
    job = GLOBAL_JOB_MANAGER.get_job(job_id)
    if not job:
        abort(404)
    return render_template(
        "index.html",
        packages=[],
        active_jobs=[job],
        focus_job_id=job_id,
        endpoints=store.list_endpoints(),
        densities=list(DENSITY_PRESETS.keys()),
        default_density=cfg.tiling.density,
        queue_overview=GLOBAL_JOB_MANAGER.dispatcher.snapshot(),
    )


@bp.route("/api/jobs/<job_id>", methods=["GET"])
def api_job_status(job_id: str):
    job = GLOBAL_JOB_MANAGER.get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@bp.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def api_job_cancel(job_id: str):
    ok = GLOBAL_JOB_MANAGER.cancel_job(job_id)
    return jsonify({"ok": ok, "job_id": job_id}), (200 if ok else 404)


@bp.route("/api/jobs/active", methods=["GET"])
def api_active_jobs():
    return jsonify({"jobs": GLOBAL_JOB_MANAGER.list_active()})


# ------------------------------------------------------------------
# Interactive Viewfinder, Fast HITL & Cross-Page Graph API
# ------------------------------------------------------------------


@bp.route("/package/<package_id>/sheet/<sheet_id>", methods=["GET"])
def sheet_viewfinder(package_id: str, sheet_id: str):
    conn = _get_db()
    try:
        cur = conn.cursor()
        pkg = cur.execute("SELECT * FROM packages WHERE package_id = ?", (package_id,)).fetchone()
        if not pkg:
            abort(404)
        sheets = cur.execute(
            "SELECT * FROM sheets WHERE package_id = ? ORDER BY sheet_number",
            (package_id,),
        ).fetchall()
        sheet = cur.execute(
            "SELECT * FROM sheets WHERE package_id = ? AND sheet_id = ?",
            (package_id, sheet_id),
        ).fetchone()
        if not sheet:
            abort(404)
        return render_template(
            "viewfinder.html",
            package=dict(pkg),
            sheet=dict(sheet),
            sheets=[dict(s) for s in sheets],
        )
    finally:
        conn.close()


@bp.route("/package/<package_id>/sheet/<sheet_id>/image", methods=["GET"])
def sheet_image(package_id: str, sheet_id: str):
    cfg = _get_cfg()
    conn = _get_db()
    try:
        row = conn.execute(
            "SELECT preview_path FROM sheets WHERE package_id = ? AND sheet_id = ?",
            (package_id, sheet_id),
        ).fetchone()
        if not row:
            abort(404)
        candidates = [
            Path(row["preview_path"]) if row["preview_path"] else None,
            cfg.workspace_path / package_id / "previews" / f"{sheet_id}.png",
            cfg.workspace_path / package_id / "sheets" / f"{sheet_id}.png",
        ]
        for p in candidates:
            if p and p.exists():
                return send_file(str(p), mimetype="image/png")
        abort(404)
    finally:
        conn.close()


@bp.route("/api/package/<package_id>/sheet/<sheet_id>/graph", methods=["GET"])
def api_sheet_graph(package_id: str, sheet_id: str):
    cfg = _get_cfg()
    conn = _get_db()
    try:
        cur = conn.cursor()
        sheet = cur.execute(
            "SELECT * FROM sheets WHERE package_id = ? AND sheet_id = ?",
            (package_id, sheet_id),
        ).fetchone()
        if not sheet:
            return jsonify({"error": "Sheet not found"}), 404

        all_sheets = cur.execute(
            "SELECT sheet_id, sheet_number, part_number, revision, width_px, height_px FROM sheets WHERE package_id = ? ORDER BY sheet_number",
            (package_id,),
        ).fetchall()
        sheet_num_map = {s["sheet_id"]: s["sheet_number"] for s in all_sheets}
        views = cur.execute("SELECT * FROM views WHERE package_id = ? AND sheet_id = ?", (package_id, sheet_id)).fetchall()
        entities = cur.execute("SELECT * FROM entities WHERE package_id = ? AND sheet_id = ?", (package_id, sheet_id)).fetchall()
        pkg_entities = {
            r["entity_id"]: dict(r)
            for r in cur.execute("SELECT * FROM entities WHERE package_id = ?", (package_id,)).fetchall()
        }
        relations = cur.execute(
            "SELECT * FROM relations WHERE package_id = ? AND (source_sheet_id = ? OR target_sheet_id = ?)",
            (package_id, sheet_id, sheet_id),
        ).fetchall()
        flags = cur.execute(
            "SELECT * FROM audit_flags WHERE package_id = ? AND (sheet_id = ? OR sheet_id IS NULL)",
            (package_id, sheet_id),
        ).fetchall()

        balloon_by_uid: Dict[str, int] = {}
        mfg_file = cfg.workspace_path / package_id / "mfg_package.json"
        if mfg_file.exists():
            try:
                mfg_data = json.loads(mfg_file.read_text(encoding="utf-8"))
                balloon_by_uid = {k: int(v) for k, v in (mfg_data.get("locked_balloon_map") or {}).items()}
            except Exception:
                pass

        intra_relations: List[Dict[str, Any]] = []
        cross_page_targets: List[Dict[str, Any]] = []
        for r in relations:
            rd = dict(r)
            src_ent = pkg_entities.get(rd["source_entity_id"], {})
            tgt_ent = pkg_entities.get(rd["target_entity_id"], {})
            if not rd["is_cross_page"] and rd["source_sheet_id"] == sheet_id and rd["target_sheet_id"] == sheet_id:
                intra_relations.append({
                    **rd,
                    "source_bbox": json.loads(src_ent.get("bbox_json") or "[0,0,0,0]"),
                    "target_bbox": json.loads(tgt_ent.get("bbox_json") or "[0,0,0,0]"),
                    "source_text": src_ent.get("raw_text", ""),
                    "target_text": tgt_ent.get("raw_text", ""),
                })
            else:
                on_source = rd["source_sheet_id"] == sheet_id
                local_id = rd["source_entity_id"] if on_source else rd["target_entity_id"]
                remote_ent = tgt_ent if on_source else src_ent
                remote_sheet_id = rd["target_sheet_id"] if on_source else rd["source_sheet_id"]
                cross_page_targets.append({
                    "relation_id": rd["relation_id"],
                    "relation_type": rd["relation_type"],
                    "role_label": rd["role_label"],
                    "engineering_meaning": rd["engineering_meaning"],
                    "local_entity_id": local_id,
                    "target_entity_id": remote_ent.get("entity_id", ""),
                    "target_text": remote_ent.get("raw_text", ""),
                    "target_entity_type": remote_ent.get("entity_type", ""),
                    "target_sheet_id": remote_sheet_id,
                    "target_sheet_number": sheet_num_map.get(remote_sheet_id, 1),
                    "target_bbox": json.loads(remote_ent.get("bbox_json") or "[0,0,0,0]"),
                    "direction": "outgoing" if on_source else "incoming",
                })

        parsed_entities = []
        for e in entities:
            ed = dict(e)
            ed["bbox"] = json.loads(ed.pop("bbox_json") or "[0,0,0,0]")
            ed["datum_refs"] = json.loads(ed.pop("datum_refs_json") or "[]")
            ed["needs_hitl"] = bool(ed["needs_hitl"])
            ed["balloon_no"] = balloon_by_uid.get(ed["entity_id"])
            parsed_entities.append(ed)

        parsed_views = []
        for v in views:
            vd = dict(v)
            vd["bbox"] = json.loads(vd.pop("bbox_json") or "[0,0,0,0]")
            parsed_views.append(vd)

        return jsonify({
            "package_id": package_id,
            "sheet": dict(sheet),
            "sheets": [dict(s) for s in all_sheets],
            "views": parsed_views,
            "entities": parsed_entities,
            "intra_relations": intra_relations,
            "cross_page_targets": cross_page_targets,
            "audit_flags": [{**dict(f), "resolved": bool(f["resolved"])} for f in flags],
        })
    finally:
        conn.close()


@bp.route("/api/entity/<entity_id>/hitl", methods=["POST"])
def api_entity_hitl(entity_id: str):
    """Sub-50ms HITL update: saves SQLite override, skips slow artifact generation (artifacts_dirty=True)."""
    cfg = _get_cfg()
    store = _get_store()
    data = request.get_json(silent=True) or {}
    conn = _get_db()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
        if not row:
            return jsonify({"error": "Entity not found"}), 404

        package_id = row["package_id"]
        raw_text = str(data.get("raw_text", row["raw_text"])).strip()
        entity_type = str(data.get("entity_type", row["entity_type"]))
        status_choice = str(data.get("status", "verified"))

        nominal = data.get("nominal", row["nominal"])
        upper_tol = data.get("upper_tol", row["upper_tol"])
        lower_tol = data.get("lower_tol", row["lower_tol"])

        if "raw_text" in data and ("nominal" not in data or data.get("reparse", True)):
            p_nom, p_up, p_lo = parse_dimension_values(raw_text)
            if p_nom is not None and data.get("nominal") is None:
                nominal = p_nom
            if p_up is not None and data.get("upper_tol") is None:
                upper_tol = p_up
            if p_lo is not None and data.get("lower_tol") is None:
                lower_tol = p_lo

        datum_refs = data.get("datum_refs")
        if datum_refs is None:
            datum_refs = extract_datum_refs(raw_text) if entity_type == "GD&T" else json.loads(row["datum_refs_json"] or "[]")

        cur.execute(
            """UPDATE entities
               SET raw_text = ?, entity_type = ?, nominal = ?, upper_tol = ?, lower_tol = ?,
                   datum_refs_json = ?, extractor_tier = 'HITL_HUMAN', confidence = 1.0, needs_hitl = 0
               WHERE entity_id = ?""",
            (
                raw_text,
                entity_type,
                float(nominal) if nominal not in (None, "") else None,
                float(upper_tol) if upper_tol not in (None, "") else None,
                float(lower_tol) if lower_tol not in (None, "") else None,
                json.dumps([str(d).upper() for d in datum_refs]),
                entity_id,
            ),
        )
        cur.execute("UPDATE audit_flags SET resolved = 1 WHERE package_id = ? AND entity_id = ?", (package_id, entity_id))
        conn.commit()

        # Persist HITL override in CheckpointStore
        store.save_hitl_override(
            package_id,
            entity_id,
            {
                "raw_text": raw_text,
                "orig_text": row["raw_text"],
                "entity_type": entity_type,
                "nominal": float(nominal) if nominal not in (None, "") else None,
                "upper_tol": float(upper_tol) if upper_tol not in (None, "") else None,
                "lower_tol": float(lower_tol) if lower_tol not in (None, "") else None,
                "bbox": json.loads(row["bbox_json"] or "[0,0,0,0]"),
                "status": status_choice,
            },
        )

        # Recompute affected engineering meanings deterministically
        sheets, views, entities, relations = _load_package_objects(conn, package_id)
        synthesize_meanings(sheets, views, entities, relations)
        cur.executemany(
            "UPDATE entities SET engineering_meaning = ? WHERE entity_id = ?",
            [(e.engineering_meaning, e.entity_id) for e in entities],
        )
        conn.commit()

        # Fast sub-50ms manufacturing rebuild with export_artifacts=False (sets artifacts_dirty=True)
        rebuild_package_manufacturing(
            package_id=package_id,
            cfg=cfg,
            hitl_overrides=store.get_hitl_overrides(package_id),
            export_artifacts=False,
        )

        updated = cur.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
        res_dict = dict(updated)
        res_dict["bbox"] = json.loads(res_dict.pop("bbox_json") or "[0,0,0,0]")
        res_dict["datum_refs"] = json.loads(res_dict.pop("datum_refs_json") or "[]")
        res_dict["needs_hitl"] = bool(res_dict["needs_hitl"])
        return jsonify({"status": "ok", "entity": res_dict})
    finally:
        conn.close()


# ------------------------------------------------------------------
# REST API v1: Health, Queues, Probes, Endpoints, Crops, Eval & Deliverables
# ------------------------------------------------------------------


@bp.route("/api/v1/health", methods=["GET"])
def api_v1_health():
    commit_mb, phys_mb = check_windows_commit_headroom_mb()
    return jsonify({
        "status": "ok",
        "version": "3.5.0",
        "schema_version": SCHEMA_VERSION,
        "cache_epoch": CACHE_EPOCH,
        "avail_commit_mb": commit_mb,
        "avail_phys_mb": phys_mb,
        "offline_mode": _get_cfg().runtime.offline_mode,
    })


@bp.route("/api/v1/queues", methods=["GET"])
def api_v1_queues():
    return jsonify(GLOBAL_JOB_MANAGER.dispatcher.snapshot())


@bp.route("/api/v1/probe", methods=["GET", "POST"])
def api_v1_probe():
    cfg = _get_cfg()
    store = _get_store()
    data = request.get_json(silent=True) or request.args or {}
    provider = str(data.get("provider") or cfg.vlm.provider)
    base_url = str(data.get("base_url") or "")
    api_key = data.get("api_key")
    ep_id = data.get("endpoint_id")
    if ep_id and ep_id != "local":
        ep = store.get_endpoint_with_secret(str(ep_id))
        if ep:
            provider = ep["provider"]
            base_url = ep["base_url"]
            api_key = ep.get("api_key")
    res = probe_provider_server(provider, base_url, api_key=api_key, cfg=cfg)
    return jsonify(res.model_dump())


@bp.route("/api/v1/endpoints", methods=["GET", "POST"])
def api_v1_endpoints():
    store = _get_store()
    if request.method == "GET":
        return jsonify({"endpoints": store.list_endpoints()})
    data = request.get_json(silent=True) or request.form or {}
    label = str(data.get("label", "")).strip()
    provider = str(data.get("provider", "ollama")).strip()
    base_url = str(data.get("base_url", "")).strip()
    if not label or not base_url:
        return jsonify({"error": "label and base_url are required"}), 400
    rec = store.create_endpoint(label, provider, base_url, data.get("api_key"))
    return jsonify(rec), 201


@bp.route("/api/v1/endpoints/<endpoint_id>", methods=["DELETE", "POST"])
def api_v1_endpoint_delete(endpoint_id: str):
    ok = _get_store().delete_endpoint(endpoint_id)
    return jsonify({"deleted": ok}), (200 if ok else 404)


@bp.route("/api/v1/packages/<package_id>/crop", methods=["GET"])
def api_v1_crop(package_id: str):
    cfg = _get_cfg()
    sheet_id = request.args.get("sheet", "sheet_001")
    bbox_str = request.args.get("bbox", "")
    try:
        bbox = [int(float(x)) for x in bbox_str.split(",") if x.strip()]
    except ValueError:
        return jsonify({"error": "Invalid bbox"}), 400
    png_bytes = GLOBAL_JOB_MANAGER.get_crop_png_bytes(package_id, sheet_id, bbox, cfg)
    if not png_bytes:
        abort(404)
    return Response(png_bytes, mimetype="image/png")


@bp.route("/api/v1/packages/<package_id>/finalize_balloons", methods=["POST"])
def api_v1_finalize_balloons(package_id: str):
    mfg = GLOBAL_JOB_MANAGER.finalize_balloons(package_id, _get_cfg())
    return jsonify({"status": "ok", "summary": mfg.get("summary", {}), "locked_balloon_map": mfg.get("locked_balloon_map", {})})


@bp.route("/api/v1/packages/<package_id>/rebuild_mfg", methods=["POST"])
def api_v1_rebuild_mfg(package_id: str):
    cfg = _get_cfg()
    res = rebuild_package_manufacturing(package_id, cfg, hitl_overrides=_get_store().get_hitl_overrides(package_id), export_artifacts=True)
    return jsonify({"status": "ok", "excel_path": res.get("excel_path")})


@bp.route("/api/v1/packages/<package_id>/evaluate", methods=["POST"])
def api_v1_evaluate(package_id: str):
    cfg = _get_cfg()
    pkg_dir = cfg.workspace_path / package_id
    mfg_path = pkg_dir / "mfg_package.json"
    if not mfg_path.exists():
        rebuild_package_manufacturing(package_id, cfg, export_artifacts=False)
    mfg = json.loads(mfg_path.read_text(encoding="utf-8"))
    graph_path = pkg_dir / f"{package_id}_graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}
    return jsonify(evaluate_package_output(mfg, graph.get("relations"), graph.get("audit_flags")))


@bp.route("/package/<package_id>/export/excel", methods=["GET"])
def download_excel(package_id: str):
    conn = _get_db()
    try:
        pkg = conn.execute("SELECT 1 FROM packages WHERE package_id = ?", (package_id,)).fetchone()
        if not pkg:
            abort(404)
        include_aero = request.args.get("aerospace", "0") == "1"
        mfg_pkg = None
        if include_aero:
            mfg_file = _get_cfg().workspace_path / package_id / "mfg_package.json"
            if mfg_file.exists():
                mfg_pkg = json.loads(mfg_file.read_text(encoding="utf-8"))
        xlsx_bytes = export_package_excel_bytes(conn, package_id, mfg_pkg=mfg_pkg)
        return Response(
            xlsx_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{package_id}_audit.xlsx"'},
        )
    finally:
        conn.close()


@bp.route("/api/v1/packages/<package_id>/fai_package.xlsx", methods=["GET"])
def download_fai_excel(package_id: str):
    path = GLOBAL_JOB_MANAGER.ensure_artifacts_fresh(package_id, _get_cfg())
    if not path.exists():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=f"{package_id}_fai_package.xlsx")


@bp.route("/api/v1/packages/<package_id>/ballooned.pdf", methods=["GET"])
def download_ballooned_pdf(package_id: str):
    cfg = _get_cfg()
    GLOBAL_JOB_MANAGER.ensure_artifacts_fresh(package_id, cfg)
    path = cfg.workspace_path / package_id / "ballooned.pdf"
    if not path.exists():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=f"{package_id}_ballooned.pdf")


@bp.route("/api/v1/packages/<package_id>/as9102_form3.csv", methods=["GET"])
def download_as9102_csv(package_id: str):
    cfg = _get_cfg()
    GLOBAL_JOB_MANAGER.ensure_artifacts_fresh(package_id, cfg)
    path = cfg.workspace_path / package_id / "as9102_form3.csv"
    if not path.exists():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=f"{package_id}_as9102_form3.csv")


@bp.route("/api/v1/packages/<package_id>/cmm_program.csv", methods=["GET"])
def download_cmm_csv(package_id: str):
    cfg = _get_cfg()
    GLOBAL_JOB_MANAGER.ensure_artifacts_fresh(package_id, cfg)
    path = cfg.workspace_path / package_id / "cmm_program.csv"
    if not path.exists():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=f"{package_id}_cmm_program.csv")


@bp.route("/api/v1/packages/<package_id>/consolidated_report.html", methods=["GET"])
def download_html_report(package_id: str):
    cfg = _get_cfg()
    GLOBAL_JOB_MANAGER.ensure_artifacts_fresh(package_id, cfg)
    path = cfg.workspace_path / package_id / "consolidated_report.html"
    if not path.exists():
        abort(404)
    return send_file(str(path), mimetype="text/html")


# ------------------------------------------------------------------
# Unlisted Admin Vault (/ui/admin & /api/v1/admin/*)
# ------------------------------------------------------------------


@bp.route("/ui/admin", methods=["GET"])
def admin_ui():
    store = _get_store()
    if not _is_admin_authed(store):
        resp = make_response(
            render_template(
                "admin_login.html",
                configured=store.is_admin_password_configured(),
                is_loopback=_is_loopback_request(),
            )
        )
        return _no_cache_admin(resp)

    cfg = _get_cfg()
    commit_mb, phys_mb = check_windows_commit_headroom_mb()
    resp = make_response(
        render_template(
            "admin_console.html",
            settings=store.get_runtime_settings(),
            endpoints=store.list_endpoints(),
            densities=list(DENSITY_PRESETS.keys()),
            commit_mb=commit_mb,
            phys_mb=phys_mb,
            schema_version=SCHEMA_VERSION,
            cache_epoch=CACHE_EPOCH,
            current_density=cfg.tiling.density,
        )
    )
    return _no_cache_admin(resp)


@bp.route("/api/v1/admin/auth/status", methods=["GET"])
def api_admin_auth_status():
    store = _get_store()
    return _no_cache_admin(jsonify({
        "configured": store.is_admin_password_configured(),
        "authenticated": _is_admin_authed(store),
        "is_loopback": _is_loopback_request(),
    }))


@bp.route("/api/v1/admin/auth/setup", methods=["POST"])
def api_admin_auth_setup():
    store = _get_store()
    if not _is_loopback_request() and not os.environ.get("ENG_TILER_ADMIN_PASSWORD"):
        return _no_cache_admin(jsonify({"error": "Initial setup allowed from loopback only"})), 403
    if store.is_admin_password_configured():
        return _no_cache_admin(jsonify({"error": "Admin password already configured"})), 400
    data = request.get_json(silent=True) or {}
    pw = str(data.get("password", ""))
    if len(pw) < 8:
        return _no_cache_admin(jsonify({"error": "Password must be at least 8 characters"})), 400
    store.set_admin_password(pw)
    tok = store.issue_admin_token()
    resp = make_response(jsonify({"ok": True}))
    resp.set_cookie(ADMIN_COOKIE, tok, httponly=True, samesite="Strict", max_age=store.SESSION_TTL_SEC)
    return _no_cache_admin(resp)


@bp.route("/api/v1/admin/auth/login", methods=["POST"])
def api_admin_auth_login():
    store = _get_store()
    if not store.is_admin_password_configured():
        return _no_cache_admin(jsonify({"error": "Admin password not configured yet"})), 400
    data = request.get_json(silent=True) or {}
    pw = str(data.get("password", ""))
    ok, lock_sec = store.verify_admin_password(pw, client_key=request.remote_addr or "local")
    if lock_sec is not None:
        return _no_cache_admin(jsonify({"error": f"Locked out for {lock_sec}s after failed attempts"})), 429
    if not ok:
        return _no_cache_admin(jsonify({"error": "Invalid password"})), 401
    tok = store.issue_admin_token()
    resp = make_response(jsonify({"ok": True}))
    resp.set_cookie(ADMIN_COOKIE, tok, httponly=True, samesite="Strict", max_age=store.SESSION_TTL_SEC)
    return _no_cache_admin(resp)


@bp.route("/api/v1/admin/auth/logout", methods=["POST"])
def api_admin_auth_logout():
    resp = make_response(jsonify({"ok": True}))
    resp.delete_cookie(ADMIN_COOKIE)
    return _no_cache_admin(resp)


@bp.route("/api/v1/admin/auth/password", methods=["POST"])
def api_admin_auth_password():
    store = _get_store()
    if not _is_admin_authed(store):
        return _no_cache_admin(jsonify({"error": "Unauthorized"})), 401
    data = request.get_json(silent=True) or {}
    new_pw = str(data.get("new_password", ""))
    if len(new_pw) < 8:
        return _no_cache_admin(jsonify({"error": "Password must be at least 8 characters"})), 400
    store.set_admin_password(new_pw)
    tok = store.issue_admin_token()
    resp = make_response(jsonify({"ok": True}))
    resp.set_cookie(ADMIN_COOKIE, tok, httponly=True, samesite="Strict", max_age=store.SESSION_TTL_SEC)
    return _no_cache_admin(resp)


@bp.route("/api/v1/admin/settings", methods=["GET", "POST"])
def api_admin_settings():
    store = _get_store()
    if not _is_admin_authed(store):
        return _no_cache_admin(jsonify({"error": "Unauthorized"})), 401
    if request.method == "GET":
        s = store.get_runtime_settings()
        masked = {**s}
        if masked.get("gemini_api_key"):
            masked["gemini_api_key"] = "***"
        return _no_cache_admin(jsonify(masked))
    data = request.get_json(silent=True) or {}
    updated = store.update_runtime_settings(data)
    return _no_cache_admin(jsonify({"ok": True, "keys": list(updated.keys())}))


@bp.route("/api/v1/admin/test", methods=["POST"])
def api_admin_smoke_test():
    store = _get_store()
    if not _is_admin_authed(store):
        return _no_cache_admin(jsonify({"error": "Unauthorized"})), 401
    data = request.get_json(silent=True) or {}
    res = run_admin_vlm_smoke_test(
        provider=str(data.get("provider", "llama_cpp_local")),
        model=str(data.get("model", "lfm3vl")),
        base_url=str(data.get("base_url", "")),
        api_key=data.get("api_key"),
        cfg=_get_cfg(),
    )
    return _no_cache_admin(jsonify(res))
