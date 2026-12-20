"""A/B Benchmark Harness comparing LFM 3VL vs. Gemma 4 E2B on identical native-DPI crops."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import psutil
from PIL import Image

from engpipe.config import PipelineConfig, load_config
from engpipe.schemas import ExtractedEntity
from engpipe.stage3b_vlm import create_vlm_adapter
from engpipe.text_parsers import GDT_SYMBOLS


def _score_predictions(preds: List[ExtractedEntity], gt_items: List[Dict]) -> Dict[str, float]:
    if not gt_items:
        return {"gdt_symbol_recall": 0.0, "decimal_exact_match": 0.0}

    gt_syms = set()
    gt_decimals = set()
    for g in gt_items:
        txt = str(g.get("raw_text", ""))
        for ch in txt:
            if ch in GDT_SYMBOLS:
                gt_syms.add(ch)
        if g.get("nominal") is not None:
            gt_decimals.add(round(float(g["nominal"]), 4))

    pred_syms = set()
    pred_decimals = set()
    for p in preds:
        for ch in p.raw_text:
            if ch in GDT_SYMBOLS:
                pred_syms.add(ch)
        for t in p.raw_symbol_tokens:
            if t in GDT_SYMBOLS:
                pred_syms.add(t)
        if p.nominal is not None:
            pred_decimals.add(round(float(p.nominal), 4))

    sym_recall = (len(gt_syms & pred_syms) / len(gt_syms)) if gt_syms else 1.0
    dec_acc = (len(gt_decimals & pred_decimals) / len(gt_decimals)) if gt_decimals else 1.0
    return {
        "gdt_symbol_recall": round(sym_recall, 4),
        "decimal_exact_match": round(dec_acc, 4),
    }


def run_benchmark(
    crops_dir: Path,
    ground_truth_path: Optional[Path] = None,
    cfg: Optional[PipelineConfig] = None,
) -> Dict[str, Dict[str, float]]:
    """Run identical crops through LFM3VLAdapter and Gemma4Adapter sequentially."""
    cfg = cfg or load_config()
    crops = sorted([p for p in crops_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not crops:
        raise FileNotFoundError(f"No crop images found in {crops_dir}")

    gt_by_crop: Dict[str, List[Dict]] = {}
    if ground_truth_path and ground_truth_path.exists():
        gt_by_crop = json.loads(ground_truth_path.read_text(encoding="utf-8"))

    results: Dict[str, Dict[str, float]] = {}
    proc = psutil.Process()

    for adapter_name in ("lfm3vl", "gemma4"):
        adapter = create_vlm_adapter(cfg, adapter_name)
        model_path = getattr(adapter, "model_path", None)
        if model_path and not Path(model_path).exists():
            print(f"[benchmark] Skipping {adapter_name}: model weights not found at {model_path}")
            continue

        t0 = time.perf_counter()
        peak_rss_gb = proc.memory_info().rss / (1024**3)
        all_preds: List[ExtractedEntity] = []
        all_gt: List[Dict] = []

        with adapter:
            for idx, crop_path in enumerate(crops, start=1):
                with Image.open(crop_path) as im:
                    w, h = im.size
                ents = adapter.extract_crop(
                    crop_path,
                    package_id="benchmark",
                    sheet_id=f"crop_{idx:03d}",
                    global_bbox=(0, 0, w, h),
                )
                all_preds.extend(ents)
                all_gt.extend(gt_by_crop.get(crop_path.name, []))
                peak_rss_gb = max(peak_rss_gb, proc.memory_info().rss / (1024**3))

        elapsed = time.perf_counter() - t0
        scores = _score_predictions(all_preds, all_gt)
        results[adapter_name] = {
            **scores,
            "peak_ram_gb": round(peak_rss_gb, 3),
            "total_seconds": round(elapsed, 3),
            "sec_per_crop": round(elapsed / max(len(crops), 1), 3),
            "est_sec_per_a1_sheet_24_crops": round((elapsed / max(len(crops), 1)) * 24.0, 2),
            "extracted_entities": len(all_preds),
        }

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare LFM 3VL vs Gemma 4 E2B on identical crops")
    ap.add_argument("crops_dir", type=Path)
    ap.add_argument("--ground-truth", type=Path, default=None)
    args = ap.parse_args()
    run_benchmark(args.crops_dir, args.ground_truth)
