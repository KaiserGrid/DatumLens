"""Stage 5: SQLite Persistence & Package-Level Deterministic Audit Rules."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from engpipe.schemas import (
    AuditFlag,
    EntityRelation,
    ExtractedEntity,
    SheetRecord,
    TileRecord,
    ViewRegion,
)

DDL_STATEMENTS = """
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


def init_db(db_path: Path) -> sqlite3.Connection:
    from engpipe.checkpoint_store import CheckpointStore

    store = CheckpointStore(db_path)
    return store._connect()


def persist_package(
    conn: sqlite3.Connection,
    package_id: str,
    sheets: List[SheetRecord],
    views: List[ViewRegion],
    tiles: List[TileRecord],
    entities: List[ExtractedEntity],
    relations: List[EntityRelation],
    status: str = "AUDITING",
) -> None:
    """Replace package records in SQLite transactionally."""
    cur = conn.cursor()
    for tbl in ("audit_flags", "relations", "entities", "tile_manifest", "views", "sheets", "packages"):
        cur.execute(f"DELETE FROM {tbl} WHERE package_id = ?", (package_id,))

    cur.execute(
        "INSERT INTO packages (package_id, status) VALUES (?, ?)",
        (package_id, status),
    )

    cur.executemany(
        """INSERT INTO sheets (sheet_id, package_id, sheet_number, part_number, revision,
           width_px, height_px, dpi, sha256, preview_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                s.sheet_id,
                s.package_id,
                s.sheet_number,
                s.part_number,
                s.revision,
                s.width_px,
                s.height_px,
                s.dpi,
                s.sha256,
                s.preview_path,
            )
            for s in sheets
        ],
    )

    cur.executemany(
        """INSERT INTO views (view_id, package_id, sheet_id, view_name, view_type,
           scale, bbox_json, parent_view_id, engineering_purpose)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                v.view_id,
                v.package_id,
                v.sheet_id,
                v.view_name,
                v.view_type.value,
                v.scale,
                json.dumps(list(v.global_bbox)),
                v.parent_view_id,
                v.engineering_purpose,
            )
            for v in views
        ],
    )

    cur.executemany(
        """INSERT INTO tile_manifest (tile_id, package_id, sheet_id, tiling_mode,
           tile_size_px, route_label, ink_density, edge_density, processed_ok)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                t.tile_id,
                t.package_id,
                t.sheet_id,
                t.tiling_mode.value,
                t.tile_size_px,
                t.route_label.value if t.route_label else "UNROUTED",
                t.ink_density,
                t.edge_density,
                bool(t.processed_ok),
            )
            for t in tiles
        ],
    )

    cur.executemany(
        """INSERT INTO entities (entity_id, package_id, sheet_id, view_id, entity_type,
           raw_text, nominal, upper_tol, lower_tol, datum_refs_json, bbox_json,
           confidence, extractor_tier, engineering_meaning, needs_hitl)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                e.entity_id,
                e.package_id,
                e.sheet_id,
                e.view_id,
                e.entity_type.value,
                e.raw_text,
                e.nominal,
                e.upper_tol,
                e.lower_tol,
                json.dumps(e.datum_refs),
                json.dumps(list(e.global_bbox)),
                e.confidence,
                e.extractor_tier.value,
                e.engineering_meaning,
                bool(e.needs_hitl),
            )
            for e in entities
        ],
    )

    cur.executemany(
        """INSERT INTO relations (relation_id, package_id, relation_type,
           source_entity_id, source_sheet_id, target_entity_id, target_sheet_id,
           is_cross_page, role_label, engineering_meaning, confidence)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                r.relation_id,
                r.package_id,
                r.relation_type.value,
                r.source_entity_id,
                r.source_sheet_id,
                r.target_entity_id,
                r.target_sheet_id,
                bool(r.is_cross_page),
                r.role_label,
                r.engineering_meaning,
                r.confidence,
            )
            for r in relations
        ],
    )
    conn.commit()


def run_package_audit(conn: sqlite3.Connection, package_id: str) -> List[AuditFlag]:
    """Execute the 6 mandatory package-level deterministic SQL/integrity rules across package_id."""
    flags: List[AuditFlag] = []
    cur = conn.cursor()
    cur.execute("DELETE FROM audit_flags WHERE package_id = ?", (package_id,))

    # 1. RULE_TILE_COVERAGE
    unprocessed = cur.execute(
        """SELECT tile_id, sheet_id, route_label FROM tile_manifest
           WHERE package_id = ? AND processed_ok = 0 AND route_label NOT IN ('DROPPED_BLANK', 'VECTOR_COVERED')""",
        (package_id,),
    ).fetchall()
    for row in unprocessed:
        flags.append(
            AuditFlag(
                flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                sheet_id=row["sheet_id"],
                rule_code="RULE_TILE_COVERAGE",
                severity="ERROR",
                message=f"Tile {row['tile_id']} ({row['route_label']}) was not marked processed_ok=TRUE.",
            )
        )

    # 2. RULE_DATUM_INTEGRITY
    gdt_rows = cur.execute(
        """SELECT entity_id, sheet_id, raw_text, datum_refs_json FROM entities
           WHERE package_id = ? AND entity_type = 'GD&T'""",
        (package_id,),
    ).fetchall()
    for row in gdt_rows:
        refs = json.loads(row["datum_refs_json"] or "[]")
        if not refs:
            continue
        linked = cur.execute(
            """SELECT e.raw_text FROM relations r
               JOIN entities e ON r.target_entity_id = e.entity_id
               WHERE r.package_id = ? AND r.source_entity_id = ? AND r.relation_type = 'GDT_TO_DATUM'""",
            (package_id, row["entity_id"]),
        ).fetchall()
        linked_text = " ".join((l["raw_text"] or "").upper() for l in linked)
        for d_ref in refs:
            if d_ref.upper() not in linked_text:
                flags.append(
                    AuditFlag(
                        flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                        package_id=package_id,
                        sheet_id=row["sheet_id"],
                        entity_id=row["entity_id"],
                        rule_code="RULE_DATUM_INTEGRITY",
                        severity="ERROR",
                        message=f"GD&T '{row['raw_text']}' references Datum [{d_ref}] which has no GDT_TO_DATUM link.",
                    )
                )

    # 3. RULE_VIEW_ORPHAN
    orphan_sections = cur.execute(
        """SELECT e.entity_id, e.sheet_id, e.raw_text FROM entities e
           WHERE e.package_id = ? AND e.entity_type = 'SECTION_LINE'
             AND NOT EXISTS (
                 SELECT 1 FROM relations r
                 WHERE r.package_id = e.package_id
                   AND r.source_entity_id = e.entity_id
                   AND r.relation_type = 'VIEW_PARENT_CHILD'
             )""",
        (package_id,),
    ).fetchall()
    for row in orphan_sections:
        flags.append(
            AuditFlag(
                flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                sheet_id=row["sheet_id"],
                entity_id=row["entity_id"],
                rule_code="RULE_VIEW_ORPHAN",
                severity="WARNING",
                message=f"Section/Detail callout '{row['raw_text']}' has no matching child ViewRegion.",
            )
        )

    # 4. RULE_REVISION_DRIFT
    drift_rows = cur.execute(
        """SELECT part_number, COUNT(DISTINCT revision) AS rev_cnt,
                  GROUP_CONCAT(DISTINCT revision) AS revs
           FROM sheets
           WHERE package_id = ? AND part_number IS NOT NULL AND part_number != ''
             AND revision IS NOT NULL AND revision != ''
           GROUP BY part_number
           HAVING rev_cnt > 1""",
        (package_id,),
    ).fetchall()
    for row in drift_rows:
        flags.append(
            AuditFlag(
                flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                rule_code="RULE_REVISION_DRIFT",
                severity="ERROR",
                message=f"Revision drift on part '{row['part_number']}': found revisions [{row['revs']}].",
            )
        )

    # 5. RULE_BOM_BALLOON_RECONCILE
    orphan_balloons = cur.execute(
        """SELECT e.entity_id, e.sheet_id, e.raw_text FROM entities e
           WHERE e.package_id = ? AND e.entity_type = 'BALLOON'
             AND NOT EXISTS (
                 SELECT 1 FROM relations r
                 WHERE r.package_id = e.package_id
                   AND r.source_entity_id = e.entity_id
                   AND r.relation_type = 'BALLOON_TO_BOM'
             )""",
        (package_id,),
    ).fetchall()
    for row in orphan_balloons:
        flags.append(
            AuditFlag(
                flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                sheet_id=row["sheet_id"],
                entity_id=row["entity_id"],
                rule_code="RULE_BOM_BALLOON_RECONCILE",
                severity="WARNING",
                message=f"Balloon callout '{row['raw_text']}' could not be reconciled against package BOM rows.",
            )
        )

    # 6. RULE_DECIMAL_SANITY
    bad_dims = cur.execute(
        """SELECT entity_id, sheet_id, raw_text, nominal, upper_tol, lower_tol FROM entities
           WHERE package_id = ? AND entity_type = 'DIMENSION'
             AND (
                 (upper_tol IS NOT NULL AND lower_tol IS NOT NULL AND upper_tol < lower_tol)
                 OR (nominal IS NOT NULL AND nominal != 0 AND upper_tol IS NOT NULL AND ABS(upper_tol) > ABS(nominal))
                 OR (nominal IS NOT NULL AND nominal != 0 AND lower_tol IS NOT NULL AND ABS(lower_tol) > ABS(nominal))
             )""",
        (package_id,),
    ).fetchall()
    for row in bad_dims:
        flags.append(
            AuditFlag(
                flag_id=f"flg_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                sheet_id=row["sheet_id"],
                entity_id=row["entity_id"],
                rule_code="RULE_DECIMAL_SANITY",
                severity="ERROR",
                message=(
                    f"Decimal sanity violation on '{row['raw_text']}': "
                    f"nominal={row['nominal']}, upper={row['upper_tol']}, lower={row['lower_tol']}."
                ),
            )
        )

    # Persist flags and mark flagged entities as needs_hitl=TRUE
    cur.executemany(
        """INSERT INTO audit_flags (flag_id, package_id, sheet_id, entity_id, rule_code, severity, message, resolved)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                f.flag_id,
                f.package_id,
                f.sheet_id,
                f.entity_id,
                f.rule_code,
                f.severity,
                f.message,
                bool(f.resolved),
            )
            for f in flags
        ],
    )
    flagged_ids = [f.entity_id for f in flags if f.entity_id]
    if flagged_ids:
        placeholders = ",".join("?" for _ in flagged_ids)
        cur.execute(f"UPDATE entities SET needs_hitl = 1 WHERE entity_id IN ({placeholders})", flagged_ids)

    status = "PASS" if not any(f.severity == "ERROR" for f in flags) else "NEEDS_REVIEW"
    cur.execute("UPDATE packages SET status = ? WHERE package_id = ?", (status, package_id))
    conn.commit()
    return flags
