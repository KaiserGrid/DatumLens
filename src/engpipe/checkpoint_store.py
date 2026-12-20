"""SQLite WAL CheckpointStore: Jobs, Tile Cache, HITL Overrides, Endpoints, Admin Vault & Audit Tables."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engpipe.config import CACHE_EPOCH, is_cloud_synced_path

logger = logging.getLogger(__name__)

UNIFIED_DDL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    package_id TEXT,
    filename TEXT NOT NULL,
    input_path TEXT NOT NULL,
    model_name TEXT,
    ollama_url TEXT,
    provider TEXT,
    queue_key TEXT,
    page_index INTEGER DEFAULT 0,
    page_spec TEXT DEFAULT 'all',
    is_multipage BOOLEAN DEFAULT 0,
    completed_pages INTEGER DEFAULT 0,
    total_pages INTEGER DEFAULT 1,
    relation_count INTEGER DEFAULT 0,
    status TEXT NOT NULL,
    current_phase TEXT DEFAULT 'QUEUED',
    completed_tiles INTEGER DEFAULT 0,
    total_tiles INTEGER DEFAULT 0,
    entity_count INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS tile_cache (
    drawing_key TEXT NOT NULL,
    tile_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    elapsed_sec REAL DEFAULT 0.0,
    PRIMARY KEY (drawing_key, tile_id)
);

CREATE TABLE IF NOT EXISTS hitl_overrides (
    job_id TEXT NOT NULL,
    item_uid TEXT NOT NULL,
    override_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, item_uid)
);

CREATE TABLE IF NOT EXISTS provider_endpoints (
    endpoint_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    provider TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Package-Level Audit Tables (Stage 5)
CREATE TABLE IF NOT EXISTS packages (
    package_id TEXT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status TEXT
);

CREATE TABLE IF NOT EXISTS sheets (
    sheet_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    sheet_number INTEGER,
    part_number TEXT,
    revision TEXT,
    width_px INTEGER,
    height_px INTEGER,
    dpi INTEGER,
    sha256 TEXT,
    preview_path TEXT
);

CREATE TABLE IF NOT EXISTS views (
    view_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    sheet_id TEXT NOT NULL,
    view_name TEXT NOT NULL,
    view_type TEXT NOT NULL,
    scale TEXT,
    bbox_json TEXT NOT NULL,
    parent_view_id TEXT,
    engineering_purpose TEXT
);

CREATE TABLE IF NOT EXISTS tile_manifest (
    tile_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    sheet_id TEXT NOT NULL,
    tiling_mode TEXT NOT NULL,
    tile_size_px INTEGER NOT NULL,
    route_label TEXT NOT NULL,
    ink_density REAL,
    edge_density REAL,
    processed_ok BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    sheet_id TEXT NOT NULL,
    view_id TEXT,
    entity_type TEXT NOT NULL,
    raw_text TEXT,
    nominal REAL,
    upper_tol REAL,
    lower_tol REAL,
    datum_refs_json TEXT,
    bbox_json TEXT,
    confidence REAL,
    extractor_tier TEXT,
    engineering_meaning TEXT,
    needs_hitl BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS relations (
    relation_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    source_entity_id TEXT NOT NULL,
    source_sheet_id TEXT NOT NULL,
    target_entity_id TEXT NOT NULL,
    target_sheet_id TEXT NOT NULL,
    is_cross_page BOOLEAN DEFAULT FALSE,
    role_label TEXT,
    engineering_meaning TEXT,
    confidence REAL
);

CREATE TABLE IF NOT EXISTS audit_flags (
    flag_id TEXT PRIMARY KEY,
    package_id TEXT NOT NULL,
    sheet_id TEXT,
    entity_id TEXT,
    rule_code TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    resolved BOOLEAN DEFAULT FALSE
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CheckpointStore:
    """Thread-safe SQLite WAL store for tile caching, job queues, HITL overrides, endpoints & Admin Vault."""

    PBKDF2_ITERS = 260_000
    SESSION_TTL_SEC = 8 * 3600
    LOCKOUT_ATTEMPTS = 5
    LOCKOUT_DURATION_SEC = 30.0

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if is_cloud_synced_path(self.db_path):
            logger.warning(
                "SQLite WAL path '%s' is inside a cloud-synced folder (OneDrive/SharePoint/Dropbox/Google Drive); "
                "move to local NTFS to avoid WinError 32 WAL lock hazards.",
                self.db_path,
            )
        self._lock = threading.RLock()
        self._failed_logins: Dict[str, Tuple[int, float]] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(UNIFIED_DDL)
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Admin Auth & Runtime Settings Vault
    # ------------------------------------------------------------------

    def _get_setting(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (key,)).fetchone()
                return json.loads(row["value_json"]) if row else None
            finally:
                conn.close()

    def _set_setting(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)
                       ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at""",
                    (key, json.dumps(value), _now_iso()),
                )
                conn.commit()
            finally:
                conn.close()

    def is_admin_password_configured(self) -> bool:
        if os.environ.get("ENG_TILER_ADMIN_PASSWORD"):
            return True
        auth = self._get_setting("admin_auth")
        return bool(auth and auth.get("hash"))

    def _get_or_create_session_secret(self) -> str:
        rec = self._get_setting("admin_session_secret")
        if rec and rec.get("secret"):
            return str(rec["secret"])
        sec = secrets.token_hex(32)
        self._set_setting("admin_session_secret", {"secret": sec})
        return sec

    def rotate_admin_session_secret(self) -> str:
        sec = secrets.token_hex(32)
        self._set_setting("admin_session_secret", {"secret": sec})
        return sec

    def set_admin_password(self, password: str) -> None:
        salt = os.urandom(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, self.PBKDF2_ITERS)
        self._set_setting(
            "admin_auth",
            {
                "salt": base64.b64encode(salt).decode("ascii"),
                "hash": base64.b64encode(dk).decode("ascii"),
                "iters": self.PBKDF2_ITERS,
            },
        )
        self.rotate_admin_session_secret()

    def _current_pw_fingerprint(self) -> str:
        env_pw = os.environ.get("ENG_TILER_ADMIN_PASSWORD")
        if env_pw:
            return hashlib.sha256(env_pw.encode("utf-8")).hexdigest()[:12]
        auth = self._get_setting("admin_auth")
        if auth and auth.get("hash"):
            return hashlib.sha256(str(auth["hash"]).encode("utf-8")).hexdigest()[:12]
        return "unset"

    def verify_admin_password(self, password: str, client_key: str = "default") -> Tuple[bool, Optional[float]]:
        """Verify admin password with 5-attempt / 30s lockout -> (ok, lockout_remaining_sec)."""
        now = time.monotonic()
        fails, until = self._failed_logins.get(client_key, (0, 0.0))
        if until > now:
            return False, round(until - now, 1)

        env_pw = os.environ.get("ENG_TILER_ADMIN_PASSWORD")
        ok = False
        if env_pw:
            ok = hmac.compare_digest(password, env_pw)
        else:
            auth = self._get_setting("admin_auth")
            if auth and auth.get("hash") and auth.get("salt"):
                salt = base64.b64decode(auth["salt"])
                expected = base64.b64decode(auth["hash"])
                iters = int(auth.get("iters", self.PBKDF2_ITERS))
                cand = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
                ok = hmac.compare_digest(cand, expected)

        if ok:
            self._failed_logins.pop(client_key, None)
            return True, None

        fails += 1
        if fails >= self.LOCKOUT_ATTEMPTS:
            self._failed_logins[client_key] = (0, now + self.LOCKOUT_DURATION_SEC)
            return False, self.LOCKOUT_DURATION_SEC
        self._failed_logins[client_key] = (fails, 0.0)
        return False, None

    def issue_admin_token(self) -> str:
        secret = self._get_or_create_session_secret()
        exp = int(time.time()) + self.SESSION_TTL_SEC
        nonce = secrets.token_hex(8)
        fp = self._current_pw_fingerprint()
        payload = f"{exp}.{nonce}.{fp}"
        sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_admin_token(self, token: Optional[str]) -> bool:
        if not token or token.count(".") != 3:
            return False
        try:
            exp_s, nonce, fp, sig = token.split(".", 3)
            exp = int(exp_s)
        except Exception:
            return False
        if exp < int(time.time()):
            return False
        if fp != self._current_pw_fingerprint():
            return False
        secret = self._get_or_create_session_secret()
        payload = f"{exp_s}.{nonce}.{fp}"
        expected = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def get_runtime_settings(self) -> Dict[str, Any]:
        return self._get_setting("runtime_config") or {}

    def update_runtime_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.get_runtime_settings()
        cur.update({k: v for k, v in updates.items() if v is not None})
        self._set_setting("runtime_config", cur)
        return cur

    # ------------------------------------------------------------------
    # Provider Endpoints
    # ------------------------------------------------------------------

    def list_endpoints(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT endpoint_id, label, provider, base_url, api_key, created_at FROM provider_endpoints ORDER BY created_at DESC"
                ).fetchall()
                return [
                    {
                        "endpoint_id": r["endpoint_id"],
                        "label": r["label"],
                        "provider": r["provider"],
                        "base_url": r["base_url"],
                        "has_api_key": bool(r["api_key"]),
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def get_endpoint_with_secret(self, endpoint_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM provider_endpoints WHERE endpoint_id = ?", (endpoint_id,)
                ).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def create_endpoint(self, label: str, provider: str, base_url: str, api_key: Optional[str] = None) -> Dict[str, Any]:
        eid = f"ep_{uuid.uuid4().hex[:8]}"
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO provider_endpoints (endpoint_id, label, provider, base_url, api_key, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (eid, label.strip(), provider.strip(), base_url.strip(), api_key, now),
                )
                conn.commit()
                return {
                    "endpoint_id": eid,
                    "label": label.strip(),
                    "provider": provider.strip(),
                    "base_url": base_url.strip(),
                    "has_api_key": bool(api_key),
                    "created_at": now,
                }
            finally:
                conn.close()

    def delete_endpoint(self, endpoint_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM provider_endpoints WHERE endpoint_id = ?", (endpoint_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Jobs & Queue Persistence
    # ------------------------------------------------------------------

    def create_job(
        self,
        job_id: str,
        package_id: str,
        filename: str,
        input_path: str,
        model_name: str,
        ollama_url: str,
        provider: str,
        queue_key: str,
        page_index: int = 0,
        page_spec: str = "all",
        is_multipage: bool = False,
        total_pages: int = 1,
        status: str = "queued",
    ) -> Dict[str, Any]:
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO jobs (job_id, package_id, filename, input_path, model_name, ollama_url,
                       provider, queue_key, page_index, page_spec, is_multipage, total_pages, status,
                       created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job_id, package_id, filename, input_path, model_name, ollama_url,
                        provider, queue_key, page_index, page_spec, int(is_multipage), total_pages, status, now, now,
                    ),
                )
                conn.commit()
                return self.get_job(job_id) or {}
            finally:
                conn.close()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if not row:
                    return None
                d = dict(row)
                d["is_multipage"] = bool(d["is_multipage"])
                return d
            finally:
                conn.close()

    def get_job_input_path(self, job_id: str) -> Optional[Path]:
        j = self.get_job(job_id)
        return Path(j["input_path"]) if j and j.get("input_path") else None

    def list_jobs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
                out: List[Dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    d["is_multipage"] = bool(d["is_multipage"])
                    out.append(d)
                return out
            finally:
                conn.close()

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = _now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [job_id]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", vals)
                conn.commit()
            finally:
                conn.close()

    def count_jobs_using_filename(self, input_path: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) FROM jobs WHERE input_path = ?", (input_path,)).fetchone()
                return int(row[0]) if row else 0
            finally:
                conn.close()

    def delete_job_record(self, job_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM hitl_overrides WHERE job_id = ?", (job_id,))
                cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Tile Cache & HITL Overrides
    # ------------------------------------------------------------------

    def get_cached_tile(self, drawing_key: str, tile_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json, elapsed_sec FROM tile_cache WHERE drawing_key = ? AND tile_id = ?",
                    (drawing_key, tile_id),
                ).fetchone()
                if not row:
                    return None
                return {"payload": json.loads(row["payload_json"]), "elapsed_sec": float(row["elapsed_sec"] or 0.0)}
            finally:
                conn.close()

    def save_cached_tile(self, drawing_key: str, tile_id: str, payload: Dict[str, Any], elapsed_sec: float = 0.0) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO tile_cache (drawing_key, tile_id, payload_json, elapsed_sec)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(drawing_key, tile_id) DO UPDATE SET
                       payload_json = excluded.payload_json, elapsed_sec = excluded.elapsed_sec""",
                    (drawing_key, tile_id, json.dumps(payload, ensure_ascii=False), float(elapsed_sec)),
                )
                conn.commit()
            finally:
                conn.close()

    def purge_tiles_by_file_hash(self, file_hash_prefix: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM tile_cache WHERE drawing_key LIKE ?", (f"%{file_hash_prefix}%",))
                conn.commit()
                return cur.rowcount
            finally:
                conn.close()

    def save_hitl_override(self, job_id: str, item_uid: str, override: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO hitl_overrides (job_id, item_uid, override_json, updated_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(job_id, item_uid) DO UPDATE SET
                       override_json = excluded.override_json, updated_at = excluded.updated_at""",
                    (job_id, item_uid, json.dumps(override, ensure_ascii=False), _now_iso()),
                )
                conn.commit()
            finally:
                conn.close()

    def get_hitl_overrides(self, job_id: str) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT item_uid, override_json FROM hitl_overrides WHERE job_id = ?", (job_id,)
                ).fetchall()
                return {r["item_uid"]: json.loads(r["override_json"]) for r in rows}
            finally:
                conn.close()

    def delete_hitl_overrides(self, job_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM hitl_overrides WHERE job_id = ?", (job_id,))
                conn.commit()
                return cur.rowcount
            finally:
                conn.close()
