"""Download all required offline models directly into ./models/ inside the portable directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download, snapshot_download
from indra_ocr.models import HF_REPO as INDRA_REPO
from indra_ocr.models import HF_REVISION as INDRA_REV
from indra_ocr.models import download_patterns as indra_patterns


def download_all(root: Path, include_gemma4: bool = True) -> None:
    models_dir = root / "models"

    # 1. indra-ocr (ONNX CPU OCR)
    indra_dir = models_dir / "indra-ocr"
    indra_dir.mkdir(parents=True, exist_ok=True)
    allow, ignore = indra_patterns(math=False)
    print(f"[download] indra-ocr ({INDRA_REPO} @ {INDRA_REV}) -> {indra_dir}")
    snapshot_download(
        repo_id=INDRA_REPO,
        revision=INDRA_REV,
        local_dir=str(indra_dir),
        allow_patterns=allow,
        ignore_patterns=ignore,
    )

    # 2. LFM D1 (LiquidAI/d1-2B-GGUF)
    d1_dir = models_dir / "lfm-d1"
    d1_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("d1-2B-Q8_0.gguf", "mmproj-d1-2B-Q8_0.gguf"):
        print(f"[download] LiquidAI/d1-2B-GGUF/{fname} -> {d1_dir}")
        hf_hub_download(
            repo_id="LiquidAI/d1-2B-GGUF",
            filename=fname,
            local_dir=str(d1_dir),
        )

    # 3. LFM 3VL (LiquidAI/LFM3-VL-2B-GGUF)
    lfm3_dir = models_dir / "lfm-3vl"
    lfm3_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("LFM3-VL-2B-Q4_K_M.gguf", "mmproj-LFM3-VL-2B-Q8_0.gguf"):
        print(f"[download] LiquidAI/LFM3-VL-2B-GGUF/{fname} -> {lfm3_dir}")
        hf_hub_download(
            repo_id="LiquidAI/LFM3-VL-2B-GGUF",
            filename=fname,
            local_dir=str(lfm3_dir),
        )

    # 4. Gemma 4 E2B (ggml-org/gemma-4-E2B-it-GGUF) for offline A/B benchmarking
    if include_gemma4:
        g4_dir = models_dir / "gemma-4-e2b"
        g4_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("gemma-4-E2B-it-Q4_0.gguf", "mmproj-gemma-4-E2B-it-Q8_0.gguf"):
            print(f"[download] ggml-org/gemma-4-E2B-it-GGUF/{fname} -> {g4_dir}")
            hf_hub_download(
                repo_id="ggml-org/gemma-4-E2B-it-GGUF",
                filename=fname,
                local_dir=str(g4_dir),
            )

    print("[download] All models stored locally inside ./models/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gemma4", action="store_true")
    args = ap.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    download_all(project_root, include_gemma4=not args.skip_gemma4)
