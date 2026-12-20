"""Stage 6: Aerospace AS9100D Excel Builder, Consolidated Package Excel & 8-Sheet Audit Workbook."""

from __future__ import annotations

import json
import re
import sqlite3
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from engpipe.text_parsers import DATUM_BOX_RE

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10)
WRAP_ALIGN = Alignment(vertical="top", wrap_text=True)

ALLOWED_FORMULA_PREFIXES = ("=IF(", "=SUM(", "=AVERAGE(", "=COUNT(", "=MIN(", "=MAX(")
CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


def _clean_cell_text(val: Any) -> Any:
    """Strip illegal XML control chars and neutralize Excel formula injection on untrusted OCR strings."""
    if val is None or isinstance(val, (int, float, bool)):
        return val
    s = CTRL_CHAR_RE.sub("", str(val))
    if s.startswith("=") and not any(s.upper().startswith(p) for p in ALLOWED_FORMULA_PREFIXES):
        s = "'" + s
    elif s.startswith(("+", "-", "@")) and not re.match(r"^[+\-]?\d+(?:\.\d+)?$", s):
        s = "'" + s
    return s


def _style_sheet(ws, headers: List[str], rows: List[List[Any]]) -> None:
    ws.append([_clean_cell_text(h) for h in headers])
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.freeze_panes = "A2"

    for row in rows:
        ws.append([_clean_cell_text(v) for v in row])

    for r_idx in range(2, len(rows) + 2):
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.font = BODY_FONT
            cell.alignment = WRAP_ALIGN

    for col_idx, h in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = max([len(str(h))] + [len(str(r[col_idx - 1] or "")) for r in rows])
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 56)


def _append_aerospace_tabs(wb: Workbook, mfg_pkg: Optional[Dict[str, Any]], preview_img_path: Optional[Path] = None) -> None:
    """Append ENG-TILER AS9100D tabs (GD&T Master Matrix, AS9100D Verification, Semantic Graph, Routing)."""
    if not mfg_pkg:
        return
    chars = mfg_pkg.get("characteristics", [])
    matrix = mfg_pkg.get("gdt_master_matrix", {})

    # 1. AS9100D_Verification (with live =IF() auto-disposition formula & conditional formatting)
    ws_ver = wb.create_sheet("AS9100D_Verification")
    ver_rows: List[List[Any]] = []
    for idx, c in enumerate(chars, start=2):
        nom = c.get("nominal")
        up = c.get("upper_tol")
        lo = c.get("lower_tol")
        usl = round(float(nom) + float(up), 4) if (nom is not None and up is not None) else ""
        lsl = round(float(nom) + float(lo), 4) if (nom is not None and lo is not None) else ""
        # Measured column = G, LSL = H, USL = I -> Disposition J
        formula = f'=IF(G{idx}="","PENDING",IF(AND(G{idx}>=H{idx},G{idx}<=I{idx}),"PASS","FAIL"))' if (usl != "" and lsl != "") else '=IF(G' + str(idx) + '="","PENDING","RECORDED")'
        ver_rows.append([
            c["balloon_no"],
            f"Sh {c['sheet_number']} • {c['view_name']}",
            c["entity_type"],
            c["raw_text"],
            nom if nom is not None else "",
            c["equipment"],
            "",  # Measured Actual (operator input)
            lsl,
            usl,
            formula,
            c["hitl_status"],
        ])
    _style_sheet(
        ws_ver,
        ["Balloon #", "Location", "Category", "Requirement", "Nominal", "Inspection Equipment",
         "Actual Measured", "LSL", "USL", "Disposition", "HITL Status"],
        ver_rows,
    )
    if ver_rows:
        end_r = len(ver_rows) + 1
        pass_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
        fail_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
        ws_ver.conditional_formatting.add(f"J2:J{end_r}", CellIsRule(operator="equal", formula=['"PASS"'], fill=pass_fill))
        ws_ver.conditional_formatting.add(f"J2:J{end_r}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=fail_fill))

    # 2. GD&T_Master_Matrix (4-block aerospace layout)
    ws_mat = wb.create_sheet("GD&T_Master_Matrix")
    mat_rows: List[List[Any]] = [["BLOCK 1: DATUMS", "", "", ""]]
    for d in matrix.get("datums", []):
        mat_rows.append([d["balloon_no"], d["raw_text"], f"Sheet {d['sheet_number']}", d["engineering_meaning"]])
    mat_rows.append(["", "", "", ""])
    mat_rows.append(["BLOCK 2: FEATURES / FCF", "Datums", "Virtual Condition", "Meaning"])
    for f in matrix.get("fcfs", []):
        vc = (f.get("virtual_condition") or {}).get("virtual_condition", "")
        mat_rows.append([f["raw_text"], ",".join(f.get("datum_refs") or []), vc, f["engineering_meaning"]])
    mat_rows.append(["", "", "", ""])
    mat_rows.append(["BLOCK 3: FEATURES PER DATUM", "Ref Count", "", ""])
    for d_let, cnt in (matrix.get("features_per_datum") or {}).items():
        mat_rows.append([f"Datum [{d_let}]", cnt, "", ""])
    mat_rows.append(["", "", "", ""])
    mat_rows.append(["BLOCK 4: AS9100D Cl. 8.1 CRITICAL / KEY", "Balloon #", "Equipment", "Meaning"])
    for kc in matrix.get("critical_key_characteristics", []):
        mat_rows.append([kc["raw_text"], kc["balloon_no"], kc["equipment"], kc["engineering_meaning"]])
    _style_sheet(ws_mat, ["Section / Feature", "Detail / Count", "Sheet / VC", "Engineering Meaning"], mat_rows)

    # 3. AS9100D_Routing
    ws_rt = wb.create_sheet("AS9100D_Routing")
    rt_rows = [
        [op["op_no"], op["operation"], op["inspect_count"], op["notes"]]
        for op in mfg_pkg.get("as9100d_routing", [])
    ]
    _style_sheet(ws_rt, ["Op No", "Operation", "Inspect Char Count", "Quality / AS9100D Notes"], rt_rows)

    # Embed drawing preview image on Package_Summary if available
    if preview_img_path and preview_img_path.exists():
        try:
            from openpyxl.drawing.image import Image as XLImage

            ws_sum = wb["Package_Summary"]
            img = XLImage(str(preview_img_path))
            img.width = 520
            img.height = 360
            ws_sum.add_image(img, "F2")
        except Exception:
            pass


def generate_excel_workbook(
    conn: sqlite3.Connection,
    package_id: str,
    mfg_pkg: Optional[Dict[str, Any]] = None,
    preview_img_path: Optional[Path] = None,
) -> Workbook:
    """Build the 8-sheet audit workbook plus AS9100D aerospace tabs."""
    wb = Workbook()
    wb.remove(wb.active)

    cur = conn.cursor()
    pkg = cur.execute("SELECT * FROM packages WHERE package_id = ?", (package_id,)).fetchone()
    sheets = cur.execute("SELECT * FROM sheets WHERE package_id = ? ORDER BY sheet_number", (package_id,)).fetchall()
    views = cur.execute("SELECT * FROM views WHERE package_id = ? ORDER BY sheet_id, view_id", (package_id,)).fetchall()
    tiles = cur.execute("SELECT * FROM tile_manifest WHERE package_id = ?", (package_id,)).fetchall()
    entities = cur.execute("SELECT * FROM entities WHERE package_id = ? ORDER BY sheet_id, entity_id", (package_id,)).fetchall()
    relations = cur.execute("SELECT * FROM relations WHERE package_id = ? ORDER BY relation_type", (package_id,)).fetchall()
    flags = cur.execute("SELECT * FROM audit_flags WHERE package_id = ? ORDER BY severity, rule_code", (package_id,)).fetchall()

    sheet_num_by_id = {s["sheet_id"]: s["sheet_number"] for s in sheets}
    ent_by_id = {e["entity_id"]: e for e in entities}
    view_by_id = {v["view_id"]: v for v in views}

    # 1. Package_Summary
    ws1 = wb.create_sheet("Package_Summary")
    total_tiles = len(tiles)
    processed_tiles = sum(
        1 for t in tiles if t["processed_ok"] or t["route_label"] in ("DROPPED_BLANK", "VECTOR_COVERED")
    )
    cov_pct = round(100.0 * processed_tiles / max(total_tiles, 1), 2)
    unresolved_errors = sum(1 for f in flags if not f["resolved"] and f["severity"] == "ERROR")
    integrity_score = max(0.0, round(100.0 - unresolved_errors * 10.0, 1))

    summary_rows: List[List[Any]] = [
        ["Package ID", package_id, pkg["status"] if pkg else "UNKNOWN", f"Integrity Score: {integrity_score}%"],
        ["Tile Coverage", f"{processed_tiles} / {total_tiles}", f"{cov_pct}%", "Adaptive Hybrid Manifest"],
        ["Total Entities", len(entities), "Relations", len(relations)],
        ["Audit Flags (Total / Open)", len(flags), sum(1 for f in flags if not f["resolved"]), ""],
        ["", "", "", ""],
        ["Sheet #", "Sheet ID", "Part Number / Revision", "Dimensions (px) & SHA-256"],
    ]
    for s in sheets:
        summary_rows.append([
            s["sheet_number"],
            s["sheet_id"],
            f"{s['part_number'] or '-'} / Rev {s['revision'] or '-'}",
            f"{s['width_px']}x{s['height_px']} @ {s['dpi']} DPI | {str(s['sha256'])[:12]}",
        ])
    _style_sheet(ws1, ["Metric / Field", "Value", "Detail", "Notes"], summary_rows)

    # 2. Dimensions
    ws2 = wb.create_sheet("Dimensions")
    dim_rows = []
    for e in entities:
        if e["entity_type"] != "DIMENSION":
            continue
        v = view_by_id.get(e["view_id"])
        dim_rows.append([
            e["entity_id"],
            sheet_num_by_id.get(e["sheet_id"], e["sheet_id"]),
            v["view_name"] if v else (e["view_id"] or ""),
            e["raw_text"],
            e["nominal"],
            e["upper_tol"],
            e["lower_tol"],
            e["engineering_meaning"],
            e["bbox_json"],
            round(float(e["confidence"] or 0.0), 3),
            e["extractor_tier"],
            "YES" if e["needs_hitl"] else "NO",
        ])
    _style_sheet(
        ws2,
        ["Entity ID", "Sheet", "View", "Raw Text", "Nominal", "Upper Tol", "Lower Tol",
         "Engineering Meaning", "BBox", "Confidence", "Tier", "Needs HITL"],
        dim_rows,
    )

    # 3. GDT_FCFs
    ws3 = wb.create_sheet("GDT_FCFs")
    gdt_rows = []
    gdt_to_dim = {r["source_entity_id"]: r["target_entity_id"] for r in relations if r["relation_type"] == "GDT_TO_DIMENSION"}
    for e in entities:
        if e["entity_type"] != "GD&T":
            continue
        refs = json.loads(e["datum_refs_json"] or "[]")
        linked_dim_id = gdt_to_dim.get(e["entity_id"])
        linked_dim = ent_by_id.get(linked_dim_id)["raw_text"] if linked_dim_id in ent_by_id else ""
        gdt_rows.append([
            e["entity_id"],
            sheet_num_by_id.get(e["sheet_id"], e["sheet_id"]),
            e["raw_text"],
            refs[0] if len(refs) > 0 else "",
            refs[1] if len(refs) > 1 else "",
            refs[2] if len(refs) > 2 else "",
            linked_dim,
            e["engineering_meaning"],
            round(float(e["confidence"] or 0.0), 3),
            e["extractor_tier"],
        ])
    _style_sheet(
        ws3,
        ["Entity ID", "Sheet", "Raw FCF", "Primary Datum", "Secondary Datum", "Tertiary Datum",
         "Linked Dimension", "Engineering Meaning", "Confidence", "Tier"],
        gdt_rows,
    )

    # 4. Datums
    ws4 = wb.create_sheet("Datums")
    datum_ref_counts: Dict[str, int] = {}
    for r in relations:
        if r["relation_type"] == "GDT_TO_DATUM":
            datum_ref_counts[r["target_entity_id"]] = datum_ref_counts.get(r["target_entity_id"], 0) + 1
    datum_rows = []
    for e in entities:
        if e["entity_type"] != "DATUM":
            continue
        m = DATUM_BOX_RE.match((e["raw_text"] or "").strip())
        letter = m.group(1) if m else e["raw_text"]
        v = view_by_id.get(e["view_id"])
        datum_rows.append([
            e["entity_id"],
            letter,
            sheet_num_by_id.get(e["sheet_id"], e["sheet_id"]),
            v["view_name"] if v else (e["view_id"] or ""),
            datum_ref_counts.get(e["entity_id"], 0),
            e["engineering_meaning"],
            e["bbox_json"],
        ])
    _style_sheet(
        ws4,
        ["Entity ID", "Datum Letter", "Sheet", "View", "Referencing GD&T Count", "Engineering Meaning", "BBox"],
        datum_rows,
    )

    # 5. Views_Hierarchy
    ws5 = wb.create_sheet("Views_Hierarchy")
    view_rows = []
    for v in views:
        parent_v = view_by_id.get(v["parent_view_id"])
        parent_str = f"{parent_v['view_name']} (Sheet {sheet_num_by_id.get(parent_v['sheet_id'], '?')})" if parent_v else ""
        view_rows.append([
            v["view_id"],
            sheet_num_by_id.get(v["sheet_id"], v["sheet_id"]),
            v["view_name"],
            v["view_type"],
            v["scale"] or "1:1",
            parent_str,
            v["engineering_purpose"],
            v["bbox_json"],
        ])
    _style_sheet(
        ws5,
        ["View ID", "Sheet", "View Name", "View Type", "Scale", "Parent View", "Engineering Purpose", "BBox"],
        view_rows,
    )

    # 6. Relations_Graph
    ws6 = wb.create_sheet("Relations_Graph")
    rel_rows = []
    for r in relations:
        src = ent_by_id.get(r["source_entity_id"])
        tgt = ent_by_id.get(r["target_entity_id"])
        rel_rows.append([
            r["relation_id"],
            r["relation_type"],
            src["raw_text"] if src else r["source_entity_id"],
            sheet_num_by_id.get(r["source_sheet_id"], r["source_sheet_id"]),
            tgt["raw_text"] if tgt else r["target_entity_id"],
            sheet_num_by_id.get(r["target_sheet_id"], r["target_sheet_id"]),
            "YES" if r["is_cross_page"] else "NO",
            r["role_label"],
            r["engineering_meaning"],
            round(float(r["confidence"] or 0.0), 3),
        ])
    _style_sheet(
        ws6,
        ["Relation ID", "Type", "Source Entity", "Source Sheet", "Target Entity", "Target Sheet",
         "Cross-Page", "Role", "Engineering Meaning", "Confidence"],
        rel_rows,
    )

    # 7. BOM_Reconciled
    ws7 = wb.create_sheet("BOM_Reconciled")
    balloon_counts: Dict[str, int] = {}
    for r in relations:
        if r["relation_type"] == "BALLOON_TO_BOM":
            balloon_counts[r["target_entity_id"]] = balloon_counts.get(r["target_entity_id"], 0) + 1
    bom_rows = []
    for e in entities:
        if e["entity_type"] != "BOM_ROW":
            continue
        bom_rows.append([
            e["entity_id"],
            sheet_num_by_id.get(e["sheet_id"], e["sheet_id"]),
            e["raw_text"],
            balloon_counts.get(e["entity_id"], 0),
            e["engineering_meaning"],
            e["extractor_tier"],
        ])
    _style_sheet(
        ws7,
        ["Entity ID", "Sheet", "BOM Row Content", "Linked Balloons", "Engineering Meaning", "Tier"],
        bom_rows,
    )

    # 8. Audit_Flags_HITL
    ws8 = wb.create_sheet("Audit_Flags_HITL")
    flag_rows = []
    for f in flags:
        ent = ent_by_id.get(f["entity_id"])
        flag_rows.append([
            f["flag_id"],
            f["rule_code"],
            f["severity"],
            sheet_num_by_id.get(f["sheet_id"], f["sheet_id"] or ""),
            f["entity_id"] or "",
            ent["raw_text"] if ent else "",
            f["message"],
            "RESOLVED" if f["resolved"] else "OPEN",
            ent["extractor_tier"] if ent else "",
        ])
    for e in entities:
        if e["extractor_tier"] == "HITL_HUMAN":
            flag_rows.append([
                "-",
                "HITL_OVERRIDE",
                "INFO",
                sheet_num_by_id.get(e["sheet_id"], e["sheet_id"]),
                e["entity_id"],
                e["raw_text"],
                "Human-verified override saved via Viewfinder.",
                "RESOLVED",
                "HITL_HUMAN",
            ])
    _style_sheet(
        ws8,
        ["Flag ID", "Rule Code", "Severity", "Sheet", "Entity ID", "Entity Text",
         "Message", "Status", "Extractor Tier"],
        flag_rows,
    )

    _append_aerospace_tabs(wb, mfg_pkg, preview_img_path=preview_img_path)
    return wb


AerospaceGDTExcelBuilder = generate_excel_workbook
ConsolidatedPackageExcelBuilder = generate_excel_workbook


def export_package_excel(
    conn: sqlite3.Connection,
    package_id: str,
    out_path: Path,
    mfg_pkg: Optional[Dict[str, Any]] = None,
    preview_img_path: Optional[Path] = None,
) -> Path:
    """Atomic .tmp.xlsx write of the full workbook to disk."""
    wb = generate_excel_workbook(conn, package_id, mfg_pkg=mfg_pkg, preview_img_path=preview_img_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.xlsx")
    wb.save(str(tmp))
    tmp.replace(out_path)
    return out_path


def export_package_excel_bytes(
    conn: sqlite3.Connection,
    package_id: str,
    mfg_pkg: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Serialize workbook to in-memory bytes for streaming download."""
    wb = generate_excel_workbook(conn, package_id, mfg_pkg=mfg_pkg)
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def export_package_json(conn: sqlite3.Connection, package_id: str, out_path: Path) -> Path:
    """Export complete package graph to JSON."""
    cur = conn.cursor()
    payload = {
        "package_id": package_id,
        "sheets": [dict(r) for r in cur.execute("SELECT * FROM sheets WHERE package_id = ? ORDER BY sheet_number", (package_id,))],
        "views": [dict(r) for r in cur.execute("SELECT * FROM views WHERE package_id = ?", (package_id,))],
        "tile_manifest": [dict(r) for r in cur.execute("SELECT * FROM tile_manifest WHERE package_id = ?", (package_id,))],
        "entities": [dict(r) for r in cur.execute("SELECT * FROM entities WHERE package_id = ?", (package_id,))],
        "relations": [dict(r) for r in cur.execute("SELECT * FROM relations WHERE package_id = ?", (package_id,))],
        "audit_flags": [dict(r) for r in cur.execute("SELECT * FROM audit_flags WHERE package_id = ?", (package_id,))],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
