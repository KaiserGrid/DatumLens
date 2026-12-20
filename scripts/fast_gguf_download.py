"""Fast parallel HTTP Range downloader for large GGUF weights stored locally inside ./models/."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import requests

FILES: List[Tuple[str, str, bool]] = [
    ("https://huggingface.co/LiquidAI/d1-2B-GGUF/resolve/main/mmproj-d1-2B-Q8_0.gguf", "models/lfm-d1/mmproj-d1-2B-Q8_0.gguf", True),
    ("https://huggingface.co/LiquidAI/d1-2B-GGUF/resolve/main/d1-2B-Q8_0.gguf", "models/lfm-d1/d1-2B-Q8_0.gguf", True),
    ("https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-Q8_0.gguf", "models/lfm-3vl/mmproj-LFM3-VL-2B-Q8_0.gguf", True),
    ("https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-Q4_K_M.gguf", "models/lfm-3vl/LFM3-VL-2B-Q4_K_M.gguf", True),
    ("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/mmproj-gemma-4-E2B-it-Q8_0.gguf", "models/gemma-4-e2b/mmproj-gemma-4-E2B-it-Q8_0.gguf", False),
    ("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf", "models/gemma-4-e2b/gemma-4-E2B-it-Q4_0.gguf", False),
]


def _resolve_url(url: str) -> Tuple[str, int]:
    r = requests.head(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    total = int(r.headers.get("Content-Length", "0"))
    return r.url, total


def _download_chunk(url: str, part_path: Path, start: int, end: int) -> int:
    existing = part_path.stat().st_size if part_path.exists() else 0
    expected = end - start + 1
    if existing == expected:
        return existing
    cur_start = start + existing
    headers = {"Range": f"bytes={cur_start}-{end}"}
    with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
        if mode == "wb":
            existing = 0
        with part_path.open(mode) as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    existing += len(chunk)
    return existing


def download_file_parallel(url: str, out_path: Path, workers: int = 8) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_url, total = _resolve_url(url)
    if total <= 0:
        raise RuntimeError(f"Could not determine Content-Length for {url}")

    if out_path.exists() and out_path.stat().st_size == total:
        print(f"[skip] {out_path} already complete ({total / (1024*1024):.1f} MB)", flush=True)
        return

    tmp_dir = out_path.parent / f".parts_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = (total + workers - 1) // workers
    ranges = []
    for i in range(workers):
        s = i * chunk_size
        if s >= total:
            break
        e = min(total - 1, s + chunk_size - 1)
        ranges.append((i, tmp_dir / f"part_{i:02d}", s, e))

    print(f"[start] {out_path.name} ({total / (1024*1024):.1f} MB, {len(ranges)} streams)...", flush=True)
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futs = [pool.submit(_download_chunk, final_url, p, s, e) for _, p, s, e in ranges]
        for fut in as_completed(futs):
            fut.result()

    # Assemble parts atomically
    tmp_out = out_path.with_suffix(".gguf.tmp")
    with tmp_out.open("wb") as w_f:
        for _, p, _, _ in ranges:
            with p.open("rb") as r_f:
                while True:
                    buf = r_f.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    w_f.write(buf)
    if tmp_out.stat().st_size != total:
        raise RuntimeError(f"Size mismatch for {out_path}: {tmp_out.stat().st_size} != {total}")
    os.replace(tmp_out, out_path)
    for _, p, _, _ in ranges:
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()
    print(f"[done]  {out_path} ({total / (1024*1024):.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-gemma4", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    for url, rel_out, required in FILES:
        if not required and not args.include_gemma4:
            continue
        download_file_parallel(url, root / rel_out, workers=args.workers)


if __name__ == "__main__":
    main()
