"""Managed local llama.cpp subprocess runtime for sequential RAM-bounded inference."""

from __future__ import annotations

import base64
import gc
import io
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import requests
from PIL import Image


def encode_image_data_uri(image_path: str | Path, max_dim: Optional[int] = None) -> str:
    """Encode an image file as a base64 RGB PNG data URI, optionally downscaled for router thumbnails."""
    p = Path(image_path)
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        if max_dim and max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LlamaServerManager:
    """Lifecycle manager for a local llama-server.exe process (CPU-only, offline)."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        mmproj_path: Optional[Path] = None,
        port: int = 18081,
        ctx_size: int = 8192,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        threads: int = 0,
        startup_timeout_s: int = 90,
    ) -> None:
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path) if mmproj_path else None
        self.port = port
        self.ctx_size = ctx_size
        self.batch_size = batch_size
        self.ubatch_size = ubatch_size
        self.threads = threads if threads > 0 else max(1, (os.cpu_count() or 4) - 2)
        self.startup_timeout_s = startup_timeout_s
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self.base_url = f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "-ngl", "0",
            "-t", str(self.threads),
            "--no-webui",
        ]
        if self.mmproj_path and self.mmproj_path.exists():
            cmd.extend(["--mmproj", str(self.mmproj_path)])

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                out = b""
                if self._proc.stdout:
                    out = self._proc.stdout.read() or b""
                raise RuntimeError(
                    f"llama-server exited early (code={self._proc.returncode}): "
                    f"{out.decode('utf-8', errors='replace')[-1200:]}"
                )
            try:
                resp = requests.get(f"{self.base_url}/health", timeout=1.5)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.4)

        self.stop()
        raise TimeoutError(f"llama-server failed to become ready within {self.startup_timeout_s}s")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            if self._proc.stdout:
                self._proc.stdout.close()
            self._proc = None
        gc.collect()

    def __enter__(self) -> "LlamaServerManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
