"""CLI Entrypoint for the Unified Air-Gapped Engineering Drawing Extraction Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from waitress import serve as waitress_serve

from engpipe.config import DENSITY_PRESETS, load_config
from engpipe.evaluator import evaluate_package_output
from engpipe.multipage import process_multipage_package
from engpipe.orchestrator import run_pipeline
from engpipe.stage0_ingest import ingest_package
from engpipe.stage5_audit import init_db, run_package_audit
from engpipe.stage6_export import export_package_excel, export_package_json
from engpipe.web import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="engpipe", description="Engineering Drawing Extraction Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Optional path to pipeline.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Run Stage 0 vector + 350 DPI raster ingest only")
    p_ing.add_argument("input_dir", type=Path)
    p_ing.add_argument("package_id", type=str)
    p_ing.add_argument("--pages", type=str, default="all", help="Page numbers/ranges, e.g. '1-3, 5' or 'all'")

    p_run = sub.add_parser("run", help="Run full sequential pipeline (Phases A-E)")
    p_run.add_argument("input_dir", type=Path)
    p_run.add_argument("package_id", type=str)
    p_run.add_argument("--vlm", type=str, default=None, help="Override VLM adapter (lfm3vl, gemma4, mock)")
    p_run.add_argument("--pages", type=str, default="all", help="Page numbers/ranges, e.g. '1-3, 5' or 'all'")
    p_run.add_argument("--mode", type=str, default=None, choices=["fast", "balanced", "full_neural"], help="Routing mode")
    p_run.add_argument("--density", type=str, default=None, choices=list(DENSITY_PRESETS.keys()))
    p_run.add_argument("--resume", action="store_true", help="Resume from cached sheets/tiles/checkpoints")

    p_mp = sub.add_parser("multipage", help="Run consolidated multipage AS9100D package workflow")
    p_mp.add_argument("input_path", type=Path)
    p_mp.add_argument("package_id", type=str)
    p_mp.add_argument("--pages", type=str, default="all")
    p_mp.add_argument("--mode", type=str, default=None, choices=["fast", "balanced", "full_neural"])
    p_mp.add_argument("--density", type=str, default=None, choices=list(DENSITY_PRESETS.keys()))
    p_mp.add_argument("--rebuild-only", action="store_true")

    p_aud = sub.add_parser("audit", help="Re-run Stage 5 package-level SQL audit")
    p_aud.add_argument("package_id", type=str)

    p_exp = sub.add_parser("export", help="Export 8-sheet Excel workbook and JSON graph")
    p_exp.add_argument("package_id", type=str)
    p_exp.add_argument("--out-dir", type=Path, default=None)

    p_ev = sub.add_parser("eval", help="Evaluate intrinsic / ground-truth extraction accuracy")
    p_ev.add_argument("package_id", type=str)
    p_ev.add_argument("--ground-truth", type=Path, default=None)

    p_srv = sub.add_parser("serve", help="Start the Liquid Glass Flask Viewfinder via Waitress")
    p_srv.add_argument("--host", type=str, default=None)
    p_srv.add_argument("--port", type=int, default=None)

    p_bm = sub.add_parser("benchmark", help="Run VLM A/B benchmark harness (LFM 3VL vs Gemma 4)")
    p_bm.add_argument("crops_dir", type=Path)
    p_bm.add_argument("--ground-truth", type=Path, default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if getattr(args, "density", None):
        cfg.tiling.density = args.density

    if args.command == "ingest":
        sheets, vecs = ingest_package(args.input_dir, args.package_id, cfg, page_spec=args.pages)
        print(json.dumps({"sheets": len(sheets), "vector_entities": len(vecs)}, indent=2))
        return 0

    if args.command == "run":
        result = run_pipeline(
            input_dir=args.input_dir,
            package_id=args.package_id,
            cfg=cfg,
            vlm_adapter_name=args.vlm,
            page_spec=args.pages,
            mode=args.mode,
            resume=args.resume,
            progress_cb=lambda m: print(f"[engpipe] {m}", flush=True),
        )
        summary = {
            "package_id": result["package_id"],
            "sheets": len(result["sheets"]),
            "tiles": len(result["tiles"]),
            "entities": len(result["entities"]),
            "relations": len(result["relations"]),
            "flags": len(result["flags"]),
            "excel_path": result["excel_path"],
            "metrics": result["metrics"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "multipage":
        res = process_multipage_package(
            input_path=args.input_path,
            package_id=args.package_id,
            cfg=cfg,
            pages_spec=args.pages,
            mode=args.mode,
            rebuild_only=args.rebuild_only,
        )
        print(json.dumps({"package_id": args.package_id, "excel_path": res.get("excel_path")}, indent=2))
        return 0

    if args.command == "audit":
        conn = init_db(cfg.db_path)
        try:
            flags = run_package_audit(conn, args.package_id)
            print(json.dumps([f.model_dump() for f in flags], indent=2))
        finally:
            conn.close()
        return 0

    if args.command == "export":
        out_dir = args.out_dir or (cfg.workspace_path / args.package_id)
        conn = init_db(cfg.db_path)
        try:
            xlsx = export_package_excel(conn, args.package_id, out_dir / f"{args.package_id}_audit.xlsx")
            jsn = export_package_json(conn, args.package_id, out_dir / f"{args.package_id}_graph.json")
            print(json.dumps({"excel_path": str(xlsx), "json_path": str(jsn)}, indent=2))
        finally:
            conn.close()
        return 0

    if args.command == "eval":
        pkg_dir = cfg.workspace_path / args.package_id
        mfg = json.loads((pkg_dir / "mfg_package.json").read_text(encoding="utf-8"))
        graph = json.loads((pkg_dir / f"{args.package_id}_graph.json").read_text(encoding="utf-8"))
        gt = json.loads(args.ground_truth.read_text(encoding="utf-8")) if args.ground_truth and args.ground_truth.exists() else None
        print(json.dumps(evaluate_package_output(mfg, graph.get("relations"), graph.get("audit_flags"), gt), indent=2))
        return 0

    if args.command == "serve":
        app = create_app(cfg)
        host = args.host or cfg.web.host
        port = args.port or cfg.web.port
        print(f"[engpipe] Liquid Glass Viewfinder listening on http://{host}:{port}", flush=True)
        waitress_serve(app, host=host, port=port, threads=8)
        return 0

    if args.command == "benchmark":
        from benchmarks.compare_vlm_adapters import run_benchmark
        run_benchmark(args.crops_dir, args.ground_truth, cfg)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
