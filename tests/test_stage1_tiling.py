"""Tests for Stage 1 Native-Resolution Adaptive Hybrid Tiling."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engpipe.config import PipelineConfig
from engpipe.schemas import RouteLabel, SheetRecord, TilingMode
from engpipe.stage1_tiling import tile_sheet
from tests.fixtures.synthetic_package import generate_synthetic_3sheet_package


def test_adaptive_hybrid_tiling_and_blank_filter(tmp_path: Path) -> None:
    src_dir = tmp_path / "inputs"
    generate_synthetic_3sheet_package(src_dir)

    cfg = PipelineConfig(project_root=tmp_path)
    cfg.paths.workspace_dir = str(tmp_path / "ws")

    # Sheet 1: has structural BOM/Title block ROI + sparse datum + blank margins
    s1_path = src_dir / "sheet_01.png"
    with Image.open(s1_path) as im:
        w1, h1 = im.size
    sheet1 = SheetRecord(
        sheet_id="sheet_001",
        package_id="pkg_tiling",
        sheet_number=1,
        source_path=str(s1_path),
        raster_path=str(s1_path),
        preview_path=str(s1_path),
        width_px=w1,
        height_px=h1,
        sha256="abc",
    )
    tiles1, views1 = tile_sheet(sheet1, cfg)
    assert len(views1) >= 1
    assert any(t.tiling_mode == TilingMode.STRUCTURAL_ROI for t in tiles1), "Title/BOM grid should produce STRUCTURAL_ROI"
    assert any(t.route_label == RouteLabel.DROPPED_BLANK for t in tiles1), "Empty margins should be logged as DROPPED_BLANK"
    # Verify sparse datum tag [A] (around x=310..380, y=810..880) is covered by a non-blank tile
    non_blank_s1 = [t for t in tiles1 if t.route_label != RouteLabel.DROPPED_BLANK]
    assert any(
        t.global_bbox[0] <= 310 and t.global_bbox[2] >= 380 and t.global_bbox[1] <= 810 and t.global_bbox[3] >= 880
        for t in non_blank_s1
    ), "Sparse datum [A] must NEVER be dropped as blank"

    # Sheet 3: has dense cluster triggering ADAPTIVE_FINE (768x768)
    s3_path = src_dir / "sheet_03.png"
    with Image.open(s3_path) as im:
        w3, h3 = im.size
    sheet3 = SheetRecord(
        sheet_id="sheet_003",
        package_id="pkg_tiling",
        sheet_number=3,
        source_path=str(s3_path),
        raster_path=str(s3_path),
        preview_path=str(s3_path),
        width_px=w3,
        height_px=h3,
        sha256="def",
    )
    tiles3, _ = tile_sheet(sheet3, cfg)
    fine_tiles = [t for t in tiles3 if t.tiling_mode == TilingMode.ADAPTIVE_FINE and t.route_label != RouteLabel.DROPPED_BLANK]
    assert fine_tiles, "High-density cluster must subdivide into ADAPTIVE_FINE native-DPI tiles"
    assert all(t.tile_size_px <= 768 for t in fine_tiles)
    # Verify native pixel resolution preserved (no downscaling)
    sample_crop = cv2.imread(fine_tiles[0].crop_path, cv2.IMREAD_GRAYSCALE)
    assert sample_crop is not None
    assert sample_crop.shape[0] == (fine_tiles[0].global_bbox[3] - fine_tiles[0].global_bbox[1])
    assert sample_crop.shape[1] == (fine_tiles[0].global_bbox[2] - fine_tiles[0].global_bbox[0])
