"""Background Job Manager with EndpointQueueDispatcher, Cancellation & Sub-50ms HITL Lazy Artifacts."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from engpipe.checkpoint_store import CheckpointStore
from engpipe.config import (
    PipelineConfig,
    canonical_endpoint_queue_key,
    normalize_provider,
)
from engpipe.orchestrator import (
    EndpointQueueDispatcher,
    _build_and_save_deliverables,
    _load_package_state_from_db,
    rebuild_package_manufacturing,
    run_pipeline,
)
from engpipe.stage5_audit import init_db

STAGE_WEIGHTS = {
    "STAGE_0": (0.0, 0.12),
    "STAGE_1": (0.12, 0.22),
    "STAGE_2": (0.22, 0.42),
    "STAGE_3A": (0.42, 0.62),
    "STAGE_3B": (0.62, 0.92),
    "STAGE_4_6": (0.92, 0.99),
    "DONE": (1.0, 1.0),
}

STAGE_LABELS = {
    "QUEUED": "Queued",
    "STAGE_0": "Stage 0 • Ingest & CAD Anchors",
    "STAGE_1": "Stage 1 • Hybrid Tiling & Hatch Mask",
    "STAGE_2": "Stage 2 • 448px LFM D1 / Pre-Gate",
    "STAGE_3A": "Stage 3A • indra-ocr (0° & 90°)",
    "STAGE_3B": "Stage 3B • 48px VLM Extraction",
    "STAGE_4_6": "Stages 4–6 • Ink Gate, AS9100D & Export",
    "DONE": "Completed",
    "CANCELLED": "Cancelled",
    "FAILED": "Failed",
}


@dataclass
class JobState:
    job_id: str
    package_id: str
    queue_key: str = "llama_cpp_local://bundled"
    status: str = "queued"          # "queued" | "running" | "done" | "cancelled" | "error"
    cancelled: bool = False
    stage: str = "QUEUED"
    stage_label: str = "Queued"
    message: str = "Queued for endpoint lane..."
    progress_pct: float = 0.0
    stage_progress_pct: float = 0.0
    current_file: str = ""
    current_sheet: int = 0
    total_sheets: int = 0
    current_tile: str = ""
    tiles_total: int = 0
    tiles_blank: int = 0
    tiles_roi: int = 0
    tiles_coarse: int = 0
    tiles_fine: int = 0
    tiles_active: int = 0
    step_current: int = 0
    step_total: int = 0
    entities_extracted: int = 0
    peak_rss_mb: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    stage_started_at: float = field(default_factory=time.monotonic)
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    redirect_url: Optional[str] = None
    error: Optional[str] = None
    logs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        self.elapsed_seconds = round(time.monotonic() - self.started_at, 1)
        return {
            "job_id": self.job_id,
            "package_id": self.package_id,
            "queue_key": self.queue_key,
            "status": self.status,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "message": self.message,
            "progress_pct": round(self.progress_pct, 1),
            "stage_progress_pct": round(self.stage_progress_pct, 1),
            "current_file": self.current_file,
            "current_sheet": self.current_sheet,
            "total_sheets": self.total_sheets,
            "current_tile": self.current_tile,
            "tiles_total": self.tiles_total,
            "tiles_blank": self.tiles_blank,
            "tiles_roi": self.tiles_roi,
            "tiles_coarse": self.tiles_coarse,
            "tiles_fine": self.tiles_fine,
            "tiles_active": self.tiles_active,
            "step_current": self.step_current,
            "step_total": self.step_total,
            "entities_extracted": self.entities_extracted,
            "peak_rss_mb": self.peak_rss_mb,
            "elapsed_seconds": self.elapsed_seconds,
            "eta_seconds": self.eta_seconds,
            "redirect_url": self.redirect_url,
            "error": self.error,
            "logs": self.logs[-35:],
        }


class JobManager:
    """Thread-safe queue-dispatched job manager with SQLite WAL persistence & lazy deliverables."""

    def __init__(self, max_parallel_endpoints: int = 4) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobState] = {}
        self.dispatcher = EndpointQueueDispatcher(max_parallel_endpoints=max_parallel_endpoints)

    def build_effective_config(
        self,
        base_cfg: PipelineConfig,
        density: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> PipelineConfig:
        cfg = base_cfg.model_copy(deep=True)
        store = CheckpointStore(cfg.db_path)
        rt = store.get_runtime_settings()
        if rt.get("default_density") and not density:
            density = str(rt["default_density"])
        if rt.get("gemini_api_key") and not cfg.vlm.api_key:
            cfg.vlm.api_key = str(rt["gemini_api_key"])

        if density:
            cfg.tiling.density = density

        if endpoint_id and endpoint_id != "local":
            ep = store.get_endpoint_with_secret(endpoint_id)
            if ep:
                cfg.vlm.provider = normalize_provider(ep["provider"])
                cfg.vlm.base_url = ep["base_url"]
                if ep.get("api_key"):
                    cfg.vlm.api_key = ep["api_key"]
        elif provider:
            cfg.vlm.provider = normalize_provider(provider)
            if base_url:
                cfg.vlm.base_url = base_url

        if model_name:
            if cfg.vlm.provider == "llama_cpp_local" and model_name in cfg.vlm.adapters:
                cfg.vlm.active_adapter = model_name
            else:
                cfg.vlm.remote_model = model_name
        return cfg

    def start_job(
        self,
        upload_dir: Path,
        package_id: str,
        cfg: PipelineConfig,
        page_spec: str = "all",
        mode: Optional[str] = None,
        resume: bool = False,
    ) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        qk = canonical_endpoint_queue_key(cfg.vlm.provider, cfg.vlm.base_url, cfg.vlm.api_key)
        job = JobState(job_id=job_id, package_id=package_id, queue_key=qk)
        with self._lock:
            self._jobs[job_id] = job

        store = CheckpointStore(cfg.db_path)
        first_file = next(upload_dir.iterdir(), upload_dir).name if upload_dir.exists() else package_id
        store.create_job(
            job_id=job_id,
            package_id=package_id,
            filename=first_file,
            input_path=str(upload_dir),
            model_name=(cfg.vlm.active_adapter if cfg.vlm.provider == "llama_cpp_local" else cfg.vlm.remote_model),
            ollama_url=cfg.vlm.base_url,
            provider=cfg.vlm.provider,
            queue_key=qk,
            page_spec=page_spec,
            status="queued",
        )

        def on_event(evt: Dict[str, Any]) -> None:
            now = time.monotonic()
            with self._lock:
                stage = str(evt.get("stage", job.stage))
                if stage != job.stage:
                    job.stage = stage
                    job.stage_label = STAGE_LABELS.get(stage, stage)
                    job.stage_started_at = now
                    job.step_current = 0
                    job.step_total = 0

                if "message" in evt:
                    msg = str(evt["message"])
                    job.message = msg
                    job.logs.append({"t": round(now - job.started_at, 1), "stage": stage, "message": msg})
                    if len(job.logs) > 80:
                        job.logs = job.logs[-80:]

                for k in (
                    "current_file", "current_sheet", "total_sheets", "current_tile",
                    "tiles_total", "tiles_blank", "tiles_roi", "tiles_coarse",
                    "tiles_fine", "tiles_active", "step_current", "step_total",
                    "entities_extracted", "peak_rss_mb",
                ):
                    if k in evt and evt[k] is not None:
                        setattr(job, k, evt[k])

                s_lo, s_hi = STAGE_WEIGHTS.get(stage, (job.progress_pct / 100.0, job.progress_pct / 100.0))
                frac = (
                    min(1.0, max(0.0, job.step_current / job.step_total))
                    if job.step_total > 0 and job.step_current > 0
                    else (1.0 if stage == "DONE" else 0.0)
                )
                job.stage_progress_pct = frac * 100.0
                job.progress_pct = max(job.progress_pct, min(100.0, (s_lo + (s_hi - s_lo) * frac) * 100.0))

                elapsed_stage = now - job.stage_started_at
                elapsed_total = now - job.started_at
                if stage == "DONE":
                    job.eta_seconds = 0.0
                elif job.step_current >= 1 and job.step_total > job.step_current and elapsed_stage > 0.5:
                    rate = job.step_current / elapsed_stage
                    stage_rem = (job.step_total - job.step_current) / max(rate, 1e-6)
                    if job.progress_pct >= 8.0:
                        overall_rem = elapsed_total * (100.0 - job.progress_pct) / job.progress_pct
                        job.eta_seconds = round(max(stage_rem, overall_rem), 1)
                    else:
                        job.eta_seconds = round(stage_rem, 1)
                elif job.progress_pct >= 5.0 and elapsed_total > 1.0:
                    job.eta_seconds = round(elapsed_total * (100.0 - job.progress_pct) / job.progress_pct, 1)

        def worker() -> None:
            with self._lock:
                if job.cancelled:
                    job.status = "cancelled"
                    job.stage = "CANCELLED"
                    job.stage_label = STAGE_LABELS["CANCELLED"]
                    store.update_job(job_id, status="cancelled", current_phase="CANCELLED")
                    return
                job.status = "running"
                job.started_at = time.monotonic()
                job.stage_started_at = job.started_at
            store.update_job(job_id, status="running", current_phase="STAGE_0")

            try:
                result = run_pipeline(
                    upload_dir,
                    package_id,
                    cfg,
                    page_spec=page_spec,
                    mode=mode,
                    resume=resume,
                    cancel_check=lambda: job.cancelled,
                    event_cb=on_event,
                )
                sheets = result.get("sheets") or []
                redirect_url = f"/package/{package_id}/sheet/{sheets[0].sheet_id}" if sheets else "/"
                with self._lock:
                    job.status = "done"
                    job.stage = "DONE"
                    job.stage_label = STAGE_LABELS["DONE"]
                    job.progress_pct = 100.0
                    job.stage_progress_pct = 100.0
                    job.eta_seconds = 0.0
                    job.redirect_url = redirect_url
                store.update_job(
                    job_id,
                    status="done",
                    current_phase="DONE",
                    total_pages=len(sheets),
                    completed_pages=len(sheets),
                    total_tiles=len(result.get("tiles") or []),
                    completed_tiles=len(result.get("tiles") or []),
                    entity_count=len(result.get("entities") or []),
                    relation_count=len(result.get("relations") or []),
                )
            except InterruptedError as exc:
                with self._lock:
                    job.status = "cancelled"
                    job.stage = "CANCELLED"
                    job.stage_label = STAGE_LABELS["CANCELLED"]
                    job.message = str(exc)
                store.update_job(job_id, status="cancelled", current_phase="CANCELLED", error_message=str(exc))
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    job.status = "error"
                    job.stage = "FAILED"
                    job.stage_label = STAGE_LABELS["FAILED"]
                    job.error = err_txt
                    job.message = err_txt
                    job.logs.append({"t": round(time.monotonic() - job.started_at, 1), "stage": "ERROR", "message": err_txt})
                store.update_job(job_id, status="error", current_phase="FAILED", error_message=err_txt)

        self.dispatcher.submit(qk, job_id, worker)
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            job.cancelled = True
            job.message = "Cancellation requested..."
            return True

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def list_active(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values() if j.status in ("running", "queued")]

    def ensure_artifacts_fresh(self, package_id: str, cfg: PipelineConfig) -> Path:
        """Lazily regenerate AS9100D Excel/PDF/CSV/HTML deliverables if HITL edits set artifacts_dirty=True."""
        pkg_dir = cfg.workspace_path / package_id
        mfg_file = pkg_dir / "mfg_package.json"
        dirty = True
        if mfg_file.exists():
            try:
                mfg_data = json.loads(mfg_file.read_text(encoding="utf-8"))
                dirty = bool(mfg_data.get("artifacts_dirty", False))
            except Exception:
                dirty = True

        fai_path = pkg_dir / "fai_package.xlsx"
        if dirty or not fai_path.exists():
            store = CheckpointStore(cfg.db_path)
            res = rebuild_package_manufacturing(
                package_id=package_id,
                cfg=cfg,
                hitl_overrides=store.get_hitl_overrides(package_id),
                export_artifacts=True,
            )
            if res.get("fai_excel_path"):
                return Path(res["fai_excel_path"])
        return fai_path

    def finalize_balloons(self, package_id: str, cfg: PipelineConfig) -> Dict[str, Any]:
        """Clear locked_balloon_map and renumber surviving characteristics 1..N."""
        store = CheckpointStore(cfg.db_path)
        res = rebuild_package_manufacturing(
            package_id=package_id,
            cfg=cfg,
            hitl_overrides=store.get_hitl_overrides(package_id),
            locked_balloon_map={},
            export_artifacts=False,
        )
        return res["mfg_pkg"]

    def get_crop_png_bytes(self, package_id: str, sheet_id: str, bbox: List[int], cfg: PipelineConfig) -> Optional[bytes]:
        """Render padded native-DPI crop PNG directly from master sheet raster for inline HITL inspection."""
        if len(bbox) < 4:
            return None
        conn = init_db(cfg.db_path)
        try:
            row = conn.execute(
                "SELECT preview_path FROM sheets WHERE package_id = ? AND sheet_id = ?",
                (package_id, sheet_id),
            ).fetchone()
        finally:
            conn.close()

        candidates = [
            cfg.workspace_path / package_id / "sheets" / f"{sheet_id}.png",
            Path(row["preview_path"]) if row and row["preview_path"] else None,
            cfg.workspace_path / package_id / "previews" / f"{sheet_id}.png",
        ]
        src_path = next((p for p in candidates if p and p.exists()), None)
        if not src_path:
            return None

        with Image.open(src_path) as im:
            w, h = im.size
            pad = 36
            x1 = max(0, int(bbox[0]) - pad)
            y1 = max(0, int(bbox[1]) - pad)
            x2 = min(w, int(bbox[2]) + pad)
            y2 = min(h, int(bbox[3]) + pad)
            if x2 <= x1 or y2 <= y1:
                return None
            crop = im.crop((x1, y1, x2, y2)).convert("RGB")
            buf = BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()


GLOBAL_JOB_MANAGER = JobManager()
