"""Intrinsic Quality Metrics & Ground-Truth Evaluation Suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from engpipe.config import load_config


def evaluate_package_output(
    mfg_pkg: Dict[str, Any],
    relations: Optional[List[Dict[str, Any]]] = None,
    flags: Optional[List[Dict[str, Any]]] = None,
    ground_truth: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute intrinsic AS9100D extraction metrics and optional ground-truth accuracy."""
    chars = mfg_pkg.get("characteristics", [])
    total = len(chars)
    needs_hitl = sum(1 for c in chars if c.get("needs_hitl"))
    verified = sum(1 for c in chars if c.get("hitl_status") == "VERIFIED")
    parsed_nom = sum(1 for c in chars if c.get("entity_type") == "DIMENSION" and c.get("nominal") is not None)
    total_dims = sum(1 for c in chars if c.get("entity_type") == "DIMENSION")
    avg_conf = round(sum(float(c.get("confidence", 0.0)) for c in chars) / max(total, 1), 4)

    open_errors = sum(1 for f in (flags or []) if not f.get("resolved") and f.get("severity") == "ERROR")
    cross_rels = sum(1 for r in (relations or []) if r.get("is_cross_page"))

    report: Dict[str, Any] = {
        "total_characteristics": total,
        "average_confidence": avg_conf,
        "dimension_numeric_parse_rate": round(parsed_nom / max(total_dims, 1), 4),
        "hitl_review_rate": round(needs_hitl / max(total, 1), 4),
        "hitl_verified_count": verified,
        "open_audit_errors": open_errors,
        "cross_page_relations": cross_rels,
        "intrinsic_score": round(max(0.0, 100.0 - open_errors * 10.0 - (needs_hitl / max(total, 1)) * 20.0), 2),
    }

    if ground_truth:
        gt_texts = {str(g.get("raw_text", "")).strip().upper() for g in ground_truth if g.get("raw_text")}
        pred_texts = {str(c.get("raw_text", "")).strip().upper() for c in chars if c.get("raw_text")}
        matched = len(gt_texts & pred_texts)
        report["ground_truth_exact_recall"] = round(matched / max(len(gt_texts), 1), 4)
        report["ground_truth_precision"] = round(matched / max(len(pred_texts), 1), 4)

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate processed package output")
    ap.add_argument("package_id", type=str, nargs="?", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ground-truth", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config()
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8")) if args.ground_truth and args.ground_truth.exists() else None
    pkg_ids = (
        [p.name for p in sorted(cfg.workspace_path.iterdir()) if p.is_dir() and (p / "mfg_package.json").exists()]
        if args.all
        else ([args.package_id] if args.package_id else [])
    )
    out = {}
    for pid in pkg_ids:
        mfg_path = cfg.workspace_path / pid / "mfg_package.json"
        if not mfg_path.exists():
            continue
        mfg = json.loads(mfg_path.read_text(encoding="utf-8"))
        graph_path = cfg.workspace_path / pid / f"{pid}_graph.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}
        out[pid] = evaluate_package_output(mfg, graph.get("relations"), graph.get("audit_flags"), gt)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
