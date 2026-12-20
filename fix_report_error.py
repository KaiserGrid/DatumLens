"""Diagnostic SQLite Inspector, Compatibility Patcher & Stalled/Error Cleaner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from engpipe.checkpoint_store import CheckpointStore
from engpipe.config import CACHE_EPOCH, load_config, safe_win32_rmtree
from engpipe.stage5_audit import init_db


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnose and repair SQLite WAL state & stalled jobs")
    ap.add_argument("--clear-stalled", action="store_true", help="Mark running jobs from dead servers as PAUSED")
    ap.add_argument("--purge-stale-cache", action="store_true", help="Drop tile_cache entries from older CACHE_EPOCH")
    ap.add_argument("--delete-errors", action="store_true", help="Delete failed/cancelled job records")
    args = ap.parse_args()

    cfg = load_config()
    store = CheckpointStore(cfg.db_path)
    conn = init_db(cfg.db_path)
    try:
        pkgs = conn.execute("SELECT package_id, status FROM packages").fetchall()
        jobs = conn.execute("SELECT job_id, package_id, status, error_message FROM jobs").fetchall()
        cache_cnt = conn.execute("SELECT COUNT(*) FROM tile_cache").fetchone()[0]
        print(f"[diag] DB={cfg.db_path}")
        print(f"[diag] Packages={len(pkgs)} | Jobs={len(jobs)} | CachedTiles={cache_cnt}")
        for p in pkgs:
            print(f"  - package={p['package_id']} status={p['status']}")
        for j in jobs:
            print(f"  - job={j['job_id']} pkg={j['package_id']} status={j['status']} err={j['error_message']}")

        if args.clear_stalled:
            conn.execute("UPDATE packages SET status = 'PAUSED' WHERE status = 'RUNNING'")
            conn.execute("UPDATE jobs SET status = 'paused' WHERE status IN ('running', 'queued')")
            conn.commit()
            print("[fix] Cleared stalled RUNNING/queued jobs to PAUSED.")

        if args.purge_stale_cache:
            cur = conn.execute("DELETE FROM tile_cache WHERE drawing_key NOT LIKE ?", (f"%{CACHE_EPOCH}%",))
            conn.commit()
            print(f"[fix] Purged {cur.rowcount} stale tile_cache rows.")

        if args.delete_errors:
            bad = conn.execute("SELECT job_id, package_id FROM jobs WHERE status IN ('error', 'cancelled')").fetchall()
            for r in bad:
                store.delete_job_record(r["job_id"])
                if r["package_id"]:
                    safe_win32_rmtree(cfg.workspace_path / r["package_id"])
            print(f"[fix] Removed {len(bad)} error/cancelled jobs.")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
