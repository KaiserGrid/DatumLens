"""Standalone Zero-LLM Tile & View Bounding-Box Visual Inspector."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from engpipe.config import load_config
from engpipe.stage0_ingest import DrawingDocument
from engpipe.stage1_tiling import HybridEngineeringTiler, _detect_structural_rois, _propose_view_regions


def inspect_file(input_path: Path, page_index: int = 0, open_after: bool = False) -> Path:
    cfg = load_config()
    out_dir = cfg.data_path / "inspections"
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = DrawingDocument(input_path, page_index=page_index)
    try:
        scout = doc.render_scout_grayscale(scout_dpi=cfg.ingest.scout_dpi)
        tiler = HybridEngineeringTiler(cfg)
        specs = tiler.build_tile_plan(doc, scout)

        vis = cv2.cvtColor(scout, cv2.COLOR_GRAY2BGR)
        h, w = scout.shape[:2]
        sx = w / max(doc.width_mm, 1e-6)
        sy = h / max(doc.height_mm, 1e-6)

        # Draw view clusters (cyan)
        rois = _detect_structural_rois(scout, cfg.tiling.structural_min_area_ratio, cfg.tiling.structural_max_area_ratio)
        views = _propose_view_regions(scout, rois, "inspect", f"p{page_index + 1}")
        for v in views:
            vx1, vy1, vx2, vy2 = v.global_bbox
            cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), (255, 200, 0), 2)

        # Draw planned tiles (green = proposal, blue = macro/quad, orange = title)
        for sp in specs:
            x1, y1 = int(sp.x0_mm * sx), int(sp.y0_mm * sy)
            x2, y2 = int(sp.x1_mm * sx), int(sp.y1_mm * sy)
            color = (0, 165, 255) if sp.stage.name == "STAGE0_TITLE_TABLE" else ((0, 200, 80) if sp.rotate_90_cw else (235, 120, 30))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, sp.tile_id, (x1 + 3, max(12, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        out_path = out_dir / f"{input_path.stem}_p{page_index + 1}_inspect.png"
        cv2.imwrite(str(out_path), vis)
        print(f"[inspect] Mode={tiler.last_plan_mode} | Tiles={len(specs)} | Views={len(views)} -> {out_path}")
        if open_after and os.name == "nt":
            os.startfile(str(out_path))  # type: ignore[attr-defined]
        return out_path
    finally:
        doc.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-LLM Tile & View Visual Inspector")
    ap.add_argument("input_file", type=Path, nargs="?", default=None)
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    target = args.input_file
    if args.latest or target is None:
        candidates = sorted(
            cfg.workspace_path.glob("*/inputs/*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            print("[inspect] No input files found under workspace/*/inputs/")
            return 1
        target = candidates[0]
    inspect_file(target, page_index=args.page, open_after=args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
