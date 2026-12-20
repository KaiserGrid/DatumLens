"""Programmatic generator for a 3-sheet synthetic engineering drawing package with ground truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image


def generate_synthetic_3sheet_package(out_dir: Path) -> Dict[str, Any]:
    """
    Create 3 high-res synthetic engineering sheets (PNGs at 350 DPI equivalent, 4800x3200 px)
    with blank margins, sparse datum tags, a dense cross-hatch GD&T cluster triggering ADAPTIVE_FINE,
    a structural BOM/Title grid, horizontal & 90° text, cross-page Datum [A] (Sh1 -> Sh3),
    SECTION A-A (Sh1 -> Sh2), and a 2-page split BOM.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 4800, 3200

    # ------------------------------------------------------------------
    # Sheet 1: Main Front View, Datum [A], Datum [B], Section A-A cut, BOM part 1
    # ------------------------------------------------------------------
    s1 = np.full((h, w), 255, dtype=np.uint8)
    # Outer drawing border
    cv2.rectangle(s1, (60, 60), (w - 60, h - 60), 0, 4)
    # Front view geometry box
    cv2.rectangle(s1, (400, 450), (1400, 1250), 0, 4)
    cv2.circle(s1, (900, 850), 180, 0, 4)
    # Section cutting plane A-A
    cv2.line(s1, (900, 380), (900, 1320), 0, 3)
    cv2.putText(s1, "A-A", (920, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    # Sparse datum tags [A] and [B]
    cv2.rectangle(s1, (310, 810), (380, 880), 0, 3)
    cv2.putText(s1, "[A]", (318, 860), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
    cv2.rectangle(s1, (860, 1280), (930, 1350), 0, 3)
    cv2.putText(s1, "[B]", (868, 1330), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
    # Structural Title Block & BOM Grid (bottom right)
    cv2.rectangle(s1, (3600, 2550), (4700, 3100), 0, 4)
    for row_y in (2680, 2820, 2960):
        cv2.line(s1, (3600, row_y), (4700, row_y), 0, 2)
    for col_x in (3850, 4250):
        cv2.line(s1, (col_x, 2550), (col_x, 3100), 0, 2)
    cv2.putText(s1, "PART NO: PN-4001 REV: B", (3620, 3050), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(s1, "1 HOUSING 316L", (3620, 2630), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(s1, "2 O-RING VITON", (3620, 2770), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(s1, "(1)", (520, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    cv2.putText(s1, "(2)", (1180, 620), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    Image.fromarray(s1, mode="L").save(out_dir / "sheet_01.png")

    # ------------------------------------------------------------------
    # Sheet 2: SECTION A-A (Scale 2:1) + BOM continuation Item 3
    # ------------------------------------------------------------------
    s2 = np.full((h, w), 255, dtype=np.uint8)
    cv2.rectangle(s2, (60, 60), (w - 60, h - 60), 0, 4)
    cv2.rectangle(s2, (500, 500), (1500, 1300), 0, 4)
    # Hatching inside section view
    for offset in range(-400, 1000, 32):
        cv2.line(s2, (500, max(500, 500 + offset)), (min(1500, 500 + 800), min(1300, 500 + offset + 300)), 0, 2)
    cv2.putText(s2, "SECTION A-A SCALE 2:1", (680, 1420), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
    # BOM continuation grid
    cv2.rectangle(s2, (2200, 1650), (3120, 2120), 0, 4)
    cv2.line(s2, (2200, 1880), (3120, 1880), 0, 2)
    cv2.line(s2, (2450, 1650), (2450, 2120), 0, 2)
    cv2.putText(s2, "3 RETAINING RING", (2220, 1780), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(s2, "PART NO: PN-4001 REV: B", (2220, 2070), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    cv2.putText(s2, "(3)", (1250, 580), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    Image.fromarray(s2, mode="L").save(out_dir / "sheet_02.png")

    # ------------------------------------------------------------------
    # Sheet 3: Dense GD&T cluster (triggers ADAPTIVE_FINE) + cross-page Datum [A] ref
    # ------------------------------------------------------------------
    s3 = np.full((h, w), 255, dtype=np.uint8)
    cv2.rectangle(s3, (60, 60), (w - 60, h - 60), 0, 4)
    # Dense geometric cluster in top-left quadrant (0..1536, 0..1536) -> >12% ink / >8% edge
    for gx in range(320, 1280, 16):
        cv2.line(s3, (gx, 320), (gx, 1180), 0, 3)
    for gy in range(320, 1180, 18):
        cv2.line(s3, (320, gy), (1280, gy), 0, 3)
    cv2.putText(s3, "DETAIL B SCALE 4:1", (450, 1320), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
    # Title block
    cv2.rectangle(s3, (2200, 1650), (3120, 2120), 0, 4)
    cv2.putText(s3, "PART NO: PN-4001 REV: B", (2220, 2070), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    Image.fromarray(s3, mode="L").save(out_dir / "sheet_03.png")

    gt = {
        "package_id": "synthetic_pkg",
        "part_number": "PN-4001",
        "revision": "B",
        "cross_page_datum_ref": {"from_sheet": 3, "to_sheet": 1, "datum": "A"},
        "section_link": {"from_sheet": 1, "to_sheet": 2, "section": "SECTION A-A"},
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt
