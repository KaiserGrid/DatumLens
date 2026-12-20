"""Stage 2: LFM D1 Triage Router (448px Thumbnails + Deterministic Pre-Gate) & +20% Boundary Recovery."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from engpipe.config import PipelineConfig
from engpipe.llama_runtime import LlamaServerManager, encode_image_data_uri
from engpipe.schemas import RouteLabel, SheetRecord, TileRecord, TilingMode

ROUTE_CRITERIA = {
    "TEXT_SIMPLE": "Plain text blocks, general notes, title block fields, or tabular BOM rows with minimal geometric symbols.",
    "SYMBOL_DENSE": "Dense GD&T Feature Control Frames, datum triangles, tolerance stacks, leader lines, or geometric symbols.",
    "MIXED_COMPLEX": "Both readable engineering text/dimensions AND geometric symbols, section callouts, or complex geometry.",
    "EDGE_CLIPPED": "A dimension, GD&T frame, or text label is visibly cut off or clipped at the border edge of the image.",
}


def _heuristic_route_tile(
    tile: TileRecord,
    sheet_gray: Optional[np.ndarray] = None,
) -> Tuple[RouteLabel, float]:
    """Fast deterministic router (<1 ms/tile) avoiding false EDGE_CLIPPED triggers on solid CAD borders."""
    if tile.tiling_mode == TilingMode.STRUCTURAL_ROI:
        return RouteLabel.TEXT_SIMPLE, 0.90
    if tile.tiling_mode == TilingMode.ADAPTIVE_FINE:
        return RouteLabel.SYMBOL_DENSE, 0.88

    # Check for narrow stroke/text crossings on the outer 3px edge (excluding full-span sheet borders)
    gray: Optional[np.ndarray] = None
    if sheet_gray is not None:
        x1, y1, x2, y2 = tile.global_bbox
        sh, sw = sheet_gray.shape[:2]
        if 0 <= x1 < x2 <= sw and 0 <= y1 < y2 <= sh:
            gray = sheet_gray[y1:y2, x1:x2]
    elif tile.crop_path and Path(tile.crop_path).exists():
        gray = cv2.imread(tile.crop_path, cv2.IMREAD_GRAYSCALE)

    if gray is not None and gray.size > 0:
        b = 3
        edges = [
            float(np.mean(gray[:b, :] < 160)),
            float(np.mean(gray[-b:, :] < 160)),
            float(np.mean(gray[:, :b] < 160)),
            float(np.mean(gray[:, -b:] < 160)),
        ]
        # Solid sheet border is >0.55; small text/label clip is localized (0.04..0.30)
        if any(0.04 < r < 0.30 for r in edges) and tile.edge_density > 0.03:
            return RouteLabel.EDGE_CLIPPED, 0.78

    if tile.edge_density > 0.055:
        return RouteLabel.MIXED_COMPLEX, 0.82
    return RouteLabel.TEXT_SIMPLE, 0.85


def _expand_clipped_tile(
    tile: TileRecord,
    sheet: SheetRecord,
    cfg: PipelineConfig,
) -> TileRecord:
    """Create a +20% padded native-DPI re-crop from the master sheet raster."""
    gray = cv2.imread(sheet.raster_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Master raster missing for boundary recovery: {sheet.raster_path}")

    h, w = gray.shape
    x1, y1, x2, y2 = tile.global_bbox
    pad_x = max(24, int(round((x2 - x1) * cfg.tiling.edge_pad_ratio)))
    pad_y = max(24, int(round((y2 - y1) * cfg.tiling.edge_pad_ratio)))

    nx1 = max(0, x1 - pad_x)
    ny1 = max(0, y1 - pad_y)
    nx2 = min(w, x2 + pad_x)
    ny2 = min(h, y2 + pad_y)

    recrop = gray[ny1:ny2, nx1:nx2]
    tiles_dir = cfg.workspace_path / sheet.package_id / "tiles" / sheet.sheet_id
    tiles_dir.mkdir(parents=True, exist_ok=True)
    recrop_id = f"{tile.tile_id}_pad20"
    recrop_path = tiles_dir / f"{recrop_id}.png"
    cv2.imwrite(str(recrop_path), recrop)

    return TileRecord(
        package_id=tile.package_id,
        sheet_id=tile.sheet_id,
        tile_id=recrop_id,
        tiling_mode=tile.tiling_mode,
        tile_size_px=max(nx2 - nx1, ny2 - ny1),
        native_dpi=tile.native_dpi,
        global_bbox=(nx1, ny1, nx2, ny2),
        ink_density=tile.ink_density,
        edge_density=tile.edge_density,
        route_label=RouteLabel.SYMBOL_DENSE,
        route_confidence=1.0,
        is_padded_recrop=True,
        parent_tile_id=tile.tile_id,
        crop_path=str(recrop_path),
    )


def _classify_with_d1(
    server_url: str,
    tile: TileRecord,
    timeout_s: int,
    conf_threshold: float,
    thumbnail_max_dim: int,
) -> Tuple[RouteLabel, float]:
    """Query LiquidAI d1-2B /v1/systemone using a compact downscaled thumbnail for fast CPU triage."""
    data_uri = encode_image_data_uri(tile.crop_path, max_dim=thumbnail_max_dim)
    payload = {
        "state": (
            f"Engineering drawing crop ({tile.tiling_mode.value}, "
            f"ink_density={tile.ink_density:.4f}, edge_density={tile.edge_density:.4f})."
        ),
        "images": [data_uri],
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Classify this engineering drawing tile for extraction routing.",
                "criteria": ROUTE_CRITERIA,
            },
            "clipped": {
                "type": "noul",
                "instructions": "Is any dimension, tolerance, or GD&T frame clipped at the crop border?",
            },
        },
    }
    resp = requests.post(f"{server_url}/v1/systemone", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    answers = data.get("answers", data)

    clipped_ans = answers.get("clipped", {})
    clipped_prob = float(clipped_ans.get("noul", 0.0) or 0.0)
    if clipped_prob >= 0.72:
        return RouteLabel.EDGE_CLIPPED, clipped_prob

    route_ans = answers.get("route", {})
    choice_val = str(route_ans.get("choice", "")).upper()
    probs = route_ans.get("probs") or route_ans.get("probabilities") or route_ans.get("scores") or {}
    conf = float(probs.get(choice_val, route_ans.get("confidence", 0.75)) or 0.75)

    if conf < conf_threshold:
        return RouteLabel.MIXED_COMPLEX, conf

    try:
        return RouteLabel(choice_val), conf
    except ValueError:
        return RouteLabel.MIXED_COMPLEX, 0.50


def _needs_neural_router(tile: TileRecord, mode: str) -> bool:
    """Deterministic pre-gate deciding whether tile needs LFM D1 or resolves cleanly in <1 ms."""
    if mode == "fast":
        return False
    if mode == "full_neural":
        return True
    # "balanced": deterministic pre-gate handles STRUCTURAL_ROI & low-edge coarse tiles
    if tile.tiling_mode == TilingMode.STRUCTURAL_ROI:
        return False
    if tile.tiling_mode == TilingMode.ADAPTIVE_COARSE and tile.edge_density <= 0.045:
        return False
    return True


def route_tiles(
    tiles: List[TileRecord],
    sheets: List[SheetRecord],
    cfg: PipelineConfig,
    mode: Optional[str] = None,
    event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    checkpoint_cb: Optional[Callable[[List[TileRecord]], None]] = None,
) -> List[TileRecord]:
    """Phase B: Route unrouted non-blank/non-vector tiles via pre-gate + 448px LFM D1, recover clipped edges."""
    sheet_map: Dict[str, SheetRecord] = {s.sheet_id: s for s in sheets}
    active_mode = (mode or cfg.router.mode or "balanced").lower()
    to_route = [
        t for t in tiles
        if t.route_label is None
    ]
    if not to_route:
        return tiles

    neural_candidates = [t for t in to_route if _needs_neural_router(t, active_mode)]
    use_d1 = (
        len(neural_candidates) > 0
        and cfg.router.backend == "llama_server"
        and cfg.resolve_path(cfg.router.model_path).exists()
        and cfg.resolve_path(cfg.router.llama_server_bin).exists()
    )

    recrops: List[TileRecord] = []
    server: LlamaServerManager | None = None

    try:
        if use_d1:
            if event_cb:
                event_cb({
                    "stage": "STAGE_2",
                    "message": (
                        f"Starting LFM D1 ({cfg.router.thumbnail_max_dim}px thumbnail) for "
                        f"{len(neural_candidates)}/{len(to_route)} ambiguous tile(s) (mode={active_mode})..."
                    ),
                    "step_current": 0,
                    "step_total": len(to_route),
                })
            server = LlamaServerManager(
                server_bin=cfg.resolve_path(cfg.router.llama_server_bin),
                model_path=cfg.resolve_path(cfg.router.model_path),
                mmproj_path=cfg.resolve_path(cfg.router.mmproj_path),
                port=cfg.router.port,
                ctx_size=cfg.router.ctx_size,
                batch_size=cfg.router.batch_size,
                ubatch_size=cfg.router.ubatch_size,
                threads=cfg.router.threads,
                startup_timeout_s=cfg.router.startup_timeout_s,
            )
            server.start()

        sheet_gray_cache: Dict[str, Optional[np.ndarray]] = {}

        def _get_sheet_gray(sid: str) -> Optional[np.ndarray]:
            if sid not in sheet_gray_cache:
                sh_rec = sheet_map.get(sid)
                sheet_gray_cache[sid] = (
                    cv2.imread(sh_rec.raster_path, cv2.IMREAD_GRAYSCALE)
                    if (sh_rec and sh_rec.raster_path and Path(sh_rec.raster_path).exists())
                    else None
                )
            return sheet_gray_cache[sid]

        total_nb = len(to_route)
        for idx, tile in enumerate(to_route, start=1):
            if not tile.crop_path or not Path(tile.crop_path).exists():
                tile.route_label = RouteLabel.MIXED_COMPLEX
                tile.route_confidence = 0.5
                continue

            fallback_note = ""
            if server is not None and _needs_neural_router(tile, active_mode):
                try:
                    label, conf = _classify_with_d1(
                        server.base_url,
                        tile,
                        cfg.router.request_timeout_s,
                        cfg.router.confidence_threshold,
                        cfg.router.thumbnail_max_dim,
                    )
                except Exception as exc:
                    label, conf = _heuristic_route_tile(tile, _get_sheet_gray(tile.sheet_id))
                    fallback_note = f" [D1 fallback ({type(exc).__name__})]"
            else:
                label, conf = _heuristic_route_tile(tile, _get_sheet_gray(tile.sheet_id))

            if conf < cfg.router.confidence_threshold and label != RouteLabel.EDGE_CLIPPED:
                label = RouteLabel.MIXED_COMPLEX

            tile.route_label = label
            tile.route_confidence = round(conf, 4)

            if label == RouteLabel.EDGE_CLIPPED and tile.sheet_id in sheet_map:
                recrop = _expand_clipped_tile(tile, sheet_map[tile.sheet_id], cfg)
                tile.processed_ok = True
                recrops.append(recrop)

            if checkpoint_cb and (idx % 10 == 0 or idx == total_nb):
                checkpoint_cb([*tiles, *recrops])

            if event_cb:
                event_cb({
                    "stage": "STAGE_2",
                    "message": f"Routed tile {idx}/{total_nb}: {tile.tile_id} -> {label.value} ({conf:.2f}){fallback_note}",
                    "current_tile": tile.tile_id,
                    "step_current": idx,
                    "step_total": total_nb,
                })
    finally:
        if server is not None:
            server.stop()
        gc.collect()

    return [*tiles, *recrops]
