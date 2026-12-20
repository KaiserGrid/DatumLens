"""Multi-Page Consolidation, Context Inheritance, Consolidated HTML Report & Shared Vertical Parity."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from engpipe.config import PipelineConfig
from engpipe.schemas import SheetGlobalContext, SheetRecord
from engpipe.stage0_ingest import format_page_spec, get_document_page_count, parse_page_spec


def merge_sheet_contexts(master_ctx: SheetGlobalContext, local_ctx: SheetGlobalContext) -> SheetGlobalContext:
    """Inherit non-empty Sheet 1 metadata fields onto Sheets 2..N, recording inherited_context_fields."""
    merged = local_ctx.model_copy(deep=True)
    inherited: List[str] = list(local_ctx.inherited_context_fields)
    for field_name in (
        "part_number",
        "drawing_number",
        "revision",
        "units",
        "general_tolerance_standard",
        "material",
        "finish",
        "projection",
    ):
        local_val = getattr(merged, field_name, "") or ""
        master_val = getattr(master_ctx, field_name, "") or ""
        if not local_val and master_val:
            setattr(merged, field_name, master_val)
            if field_name not in inherited:
                inherited.append(field_name)
    merged.inherited_context_fields = inherited
    return merged


def extract_sheet_overrides(all_overrides: Dict[str, Dict[str, Any]], sheet_no: int) -> Dict[str, Dict[str, Any]]:
    """Scope HITL overrides using 'S{sheet_no}__' prefix (also passing unprefixed keys)."""
    prefix = f"S{sheet_no}__"
    scoped: Dict[str, Dict[str, Any]] = {}
    for k, v in all_overrides.items():
        if k.startswith(prefix):
            scoped[k[len(prefix) :]] = v
        elif not k.startswith("S") or "__" not in k:
            scoped[k] = v
    return scoped


def write_detailed_html_report(
    package_id: str,
    sheets: List[SheetRecord],
    mfg_pkg: Dict[str, Any],
    cross_analysis: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Generate standalone air-gapped Liquid Glass consolidated HTML inspection report."""
    tb = mfg_pkg.get("title_block", {})
    summary = mfg_pkg.get("summary", {})
    chars = mfg_pkg.get("characteristics", [])
    r_links = cross_analysis.get("r_links", [])
    narrative = html.escape(cross_analysis.get("executive_narrative", ""))

    char_rows_html = "\n".join(
        f"<tr><td>#{c['balloon_no']}</td><td>Sh {c['sheet_number']}</td>"
        f"<td>{html.escape(str(c['entity_type']))}</td><td><code>{html.escape(str(c['raw_text']))}</code></td>"
        f"<td>{html.escape(str(c.get('equipment', '')))}</td>"
        f"<td>{html.escape(str(c.get('hitl_status', '')))}</td>"
        f"<td>{html.escape(str(c.get('engineering_meaning', '')))}</td></tr>"
        for c in chars
    )
    rel_rows_html = "\n".join(
        f"<tr><td>{html.escape(str(r.get('r_code', '')))}</td>"
        f"<td>Sh {r.get('source_sheet')} → Sh {r.get('target_sheet')}</td>"
        f"<td>{'Cross-Page' if r.get('is_cross_page') else 'Intra-Sheet'}</td>"
        f"<td>{html.escape(str(r.get('meaning', '')))}</td></tr>"
        for r in r_links
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{html.escape(package_id)} — Consolidated AS9100D Inspection Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0f172a; color:#f1f5f9; margin:0; padding:24px; }}
  .card {{ background:rgba(30,41,59,0.78); border:1px solid rgba(255,255,255,0.12); border-radius:16px; padding:18px 22px; margin-bottom:16px; }}
  h1, h2 {{ margin:0 0 10px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid rgba(255,255,255,0.09); padding:8px 10px; text-align:left; vertical-align:top; }}
  th {{ color:#94a3b8; text-transform:uppercase; font-size:11px; }}
  code {{ background:rgba(255,255,255,0.08); padding:2px 6px; border-radius:6px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Package: {html.escape(package_id)} — Consolidated AS9100D FAI Report</h1>
    <p>Part: <strong>{html.escape(tb.get('part_number') or '-')}</strong> • Rev: <strong>{html.escape(tb.get('revision') or '-')}</strong> • Units: <strong>{html.escape(tb.get('units') or 'mm')}</strong> • Sheets: <strong>{len(sheets)}</strong> • Characteristics: <strong>{summary.get('total_characteristics', len(chars))}</strong></p>
    <p>{narrative}</p>
  </div>
  <div class="card">
    <h2>Characteristics &amp; Metrology Plan</h2>
    <table><thead><tr><th>#</th><th>Sheet</th><th>Type</th><th>Callout</th><th>Equipment</th><th>Status</th><th>Engineering Meaning</th></tr></thead><tbody>{char_rows_html}</tbody></table>
  </div>
  <div class="card">
    <h2>Cross-Page &amp; Semantic Relationships (R1–R5)</h2>
    <table><thead><tr><th>Rule / Type</th><th>Sheets</th><th>Scope</th><th>Engineering Meaning</th></tr></thead><tbody>{rel_rows_html}</tbody></table>
  </div>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc_html, encoding="utf-8")
    return out_path


def process_multipage_package(
    input_path: Path,
    package_id: str,
    cfg: PipelineConfig,
    pages_spec: str = "all",
    mode: Optional[str] = None,
    resume: bool = True,
    rebuild_only: bool = False,
) -> Dict[str, Any]:
    """Unified multi-page orchestrator entry delegating to orchestrator.run_pipeline with full parity."""
    from engpipe.orchestrator import rebuild_package_manufacturing, run_pipeline

    if rebuild_only:
        return rebuild_package_manufacturing(package_id, cfg, export_artifacts=True)

    return run_pipeline(
        input_dir=input_path,
        package_id=package_id,
        cfg=cfg,
        page_spec=pages_spec,
        mode=mode,
        resume=resume,
    )
