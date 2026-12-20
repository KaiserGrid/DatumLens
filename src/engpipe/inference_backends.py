"""Unified Multi-Backend VLM Inference Engine (Bundled llama.cpp, Ollama, vLLM, Gemini)."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from engpipe.config import (
    GEMINI_DEFAULT_BASE_URL,
    PipelineConfig,
    guard_commit_headroom,
    is_loopback_url,
    normalize_provider,
)
from engpipe.llama_runtime import LlamaServerManager
from engpipe.schemas import (
    CalloutRecoveryResponse,
    CompactTileResponse,
    CompactWireEntity,
    FCFVerificationResponse,
    ProbeResponse,
    SheetGlobalContext,
)
from engpipe.stage0_ingest import VectorTextAnchor, pad_to_48_quantum


def is_prompt_echo(text: str) -> bool:
    """Reject LLM hallucinated prompt-echo boilerplate strings."""
    if not text:
        return True
    low = text.strip().lower()
    echo_markers = (
        "extract every visible",
        "read all text and dimensions",
        "json array",
        "return strictly json",
        "spatial anchor",
        "engineering drawing crop",
        "system prompt",
    )
    return any(m in low for m in echo_markers) or len(low) > 260


def _inline_json_schema_defs(schema: Dict[str, Any]) -> Dict[str, Any]:
    defs = schema.get("$defs") or schema.get("definitions") or {}
    if not defs:
        return schema

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = str(node["$ref"]).split("/")[-1]
                if ref_name in defs:
                    return _resolve(dict(defs[ref_name]))
            return {k: _resolve(v) for k, v in node.items() if k not in ("$defs", "definitions")}
        if isinstance(node, list):
            return [_resolve(x) for x in node]
        return node

    return _resolve(schema)


def _prepare_ollama_gbnf_schema(model_cls: Any) -> Dict[str, Any]:
    raw = model_cls.model_json_schema()
    return _inline_json_schema_defs(raw)


def _format_spatial_anchors(
    anchors: List[VectorTextAnchor],
    x0_mm: float,
    y0_mm: float,
    x1_mm: float,
    y1_mm: float,
    rotate_90_cw: bool = False,
    limit: int = 36,
) -> str:
    """Format normalized [x,y] "text" spatial hints inside tile (rotated +90 CW if crop was rotated)."""
    w_mm = max(1e-6, x1_mm - x0_mm)
    h_mm = max(1e-6, y1_mm - y0_mm)
    lines: List[str] = []
    for a in anchors[:limit]:
        cx = (a.x0_mm + a.x1_mm) * 0.5
        cy = (a.y0_mm + a.y1_mm) * 0.5
        nx = max(0, min(1000, int(round(((cx - x0_mm) / w_mm) * 1000.0))))
        ny = max(0, min(1000, int(round(((cy - y0_mm) / h_mm) * 1000.0))))
        if rotate_90_cw:
            nx, ny = 1000 - ny, nx
        clean = a.text.replace('"', "'").strip()
        if clean:
            lines.append(f'[{nx},{ny}] "{clean}"')
    return "\n".join(lines)


def parse_or_salvage_tile_json(raw_text: str) -> CompactTileResponse:
    """Parse strict JSON or salvage partial entity objects from truncated VLM output."""
    txt = (raw_text or "").strip()
    if not txt:
        return CompactTileResponse(raw_text=txt)

    # Strip markdown fences if present
    txt_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    needs_split = len(txt_clean) > 13500

    try:
        data = json.loads(txt_clean)
        if isinstance(data, dict) and "entities" in data:
            items = [CompactWireEntity.model_validate(e) for e in data["entities"] if isinstance(e, dict)]
        elif isinstance(data, list):
            items = []
            for d in data:
                if isinstance(d, dict):
                    if "text" not in d and "raw_text" in d:
                        d = {**d, "text": d["raw_text"]}
                    items.append(CompactWireEntity.model_validate(d))
        else:
            items = []
        items = [it for it in items if it.text.strip() and not is_prompt_echo(it.text)]
        return CompactTileResponse(entities=items, raw_text=txt, needs_quad_split=needs_split)
    except Exception:
        pass

    # Salvage complete {...} objects from truncated output
    salvaged: List[CompactWireEntity] = []
    for m in re.finditer(r"\{[^{}]*\}", txt_clean):
        try:
            obj = json.loads(m.group(0))
            if "text" not in obj and "raw_text" in obj:
                obj["text"] = obj["raw_text"]
            ent = CompactWireEntity.model_validate(obj)
            if ent.text.strip() and not is_prompt_echo(ent.text):
                salvaged.append(ent)
        except Exception:
            continue

    split_flag = needs_split or len(salvaged) >= 24
    return CompactTileResponse(
        entities=salvaged,
        raw_text=txt,
        needs_quad_split=split_flag,
        was_salvaged=len(salvaged) > 0,
    )


def probe_provider_server(
    provider: str,
    base_url: str,
    api_key: Optional[str] = None,
    cfg: Optional[PipelineConfig] = None,
) -> ProbeResponse:
    """Probe local bundled llama.cpp, Ollama, vLLM, llama-server, or Gemini endpoints."""
    prov = normalize_provider(provider)
    if prov == "llama_cpp_local":
        models = []
        if cfg:
            for name, mcfg in cfg.vlm.adapters.items():
                if cfg.resolve_path(mcfg.model_path).exists():
                    models.append(name)
            if cfg.resolve_path(cfg.router.model_path).exists():
                models.append("d1-2B-Q8_0 (router)")
        return ProbeResponse(
            ok=len(models) > 0,
            provider=prov,
            base_url="local://bundled",
            models=models,
            soft_tokens_recommended=280,
            detail="Bundled offline llama.cpp GGUF models",
        )

    eff_url = (base_url or GEMINI_DEFAULT_BASE_URL if prov == "gemini" else base_url).strip().rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        if prov == "ollama":
            r = requests.get(f"{eff_url}/api/tags", timeout=5.0)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", []) if "name" in m]
            rec_tok = 280 if is_loopback_url(eff_url) else 1120
            return ProbeResponse(ok=True, provider=prov, base_url=eff_url, models=models, soft_tokens_recommended=rec_tok)

        v1 = eff_url if eff_url.endswith("/v1") or eff_url.endswith("/openai") else f"{eff_url}/v1"
        r = requests.get(f"{v1}/models", headers=headers, timeout=6.0)
        r.raise_for_status()
        models = [m["id"] for m in r.json().get("data", []) if "id" in m]
        return ProbeResponse(ok=True, provider=prov, base_url=eff_url, models=models, soft_tokens_recommended=1120)
    except Exception as exc:
        return ProbeResponse(ok=False, provider=prov, base_url=eff_url, detail=f"{type(exc).__name__}: {exc}")


probe_ollama_server = probe_provider_server


def run_admin_vlm_smoke_test(
    provider: str,
    model: str,
    base_url: str = "",
    api_key: Optional[str] = None,
    cfg: Optional[PipelineConfig] = None,
) -> Dict[str, Any]:
    """Quick smoke test for Admin Vault connectivity & model health (no markdown URL literals)."""
    prov = normalize_provider(provider)
    if prov == "llama_cpp_local":
        pr = probe_provider_server(prov, "", cfg=cfg)
        return {"ok": pr.ok, "provider": prov, "models": pr.models, "detail": pr.detail}

    eff_url = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
    pr = probe_provider_server(prov, eff_url, api_key=api_key, cfg=cfg)
    return {"ok": pr.ok, "provider": prov, "base_url": eff_url, "model": model, "models": pr.models, "detail": pr.detail}


# ------------------------------------------------------------------
# Unified VLM Inference Engine (Bundled llama.cpp + OpenAI-Compat + Ollama)
# ------------------------------------------------------------------


class UnifiedVLMEngine:
    """Thread-safe VLM inference client supporting bundled llama.cpp, Ollama, vLLM, and Gemini."""

    def __init__(self, cfg: PipelineConfig, adapter_name: Optional[str] = None) -> None:
        self.cfg = cfg
        self.provider = normalize_provider(cfg.vlm.provider)
        self.adapter_name = adapter_name or cfg.vlm.active_adapter
        self._server: Optional[LlamaServerManager] = None
        self._gbnf = cfg.gbnf_path.read_text(encoding="utf-8") if cfg.gbnf_path.exists() else ""

    def start(self) -> None:
        if self.provider != "llama_cpp_local":
            return
        if self.adapter_name == "mock":
            return
        mcfg = self.cfg.vlm.adapters.get(self.adapter_name)
        if not mcfg:
            return
        model_path = self.cfg.resolve_path(mcfg.model_path)
        if not model_path.exists():
            return
        guard_commit_headroom(is_local=True)
        self._server = LlamaServerManager(
            server_bin=self.cfg.resolve_path(self.cfg.vlm.llama_server_bin),
            model_path=model_path,
            mmproj_path=self.cfg.resolve_path(mcfg.mmproj_path),
            port=self.cfg.vlm.port,
            ctx_size=self.cfg.vlm.ctx_size,
            threads=self.cfg.vlm.threads,
            startup_timeout_s=self.cfg.vlm.startup_timeout_s,
        )
        self._server.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None

    def __enter__(self) -> "UnifiedVLMEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def _guard_client_memory(self) -> None:
        is_local = self.provider == "llama_cpp_local" or is_loopback_url(self.cfg.vlm.base_url)
        guard_commit_headroom(is_local=is_local)

    def _encode_gray_png_b64(self, img_bgr: np.ndarray) -> Tuple[str, int, int]:
        padded, vw, vh = pad_to_48_quantum(img_bgr)
        ok, buf = cv2.imencode(".png", padded)
        if not ok:
            raise RuntimeError("Failed to encode 48px-padded PNG")
        return base64.b64encode(buf.tobytes()).decode("ascii"), vw, vh

    def _get_gemini_failover_pool(self) -> List[str]:
        raw = self.cfg.vlm.api_key or ""
        return [k.strip() for k in re.split(r"[,;\s]+", raw) if k.strip()]

    def _post_oai_with_retry(self, url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: int) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=timeout_s)
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                return (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Inference POST failed: {last_err}")

    def _chat_structured(
        self,
        img_bgr: np.ndarray,
        prompt: str,
        gbnf_grammar: Optional[str] = None,
        json_schema_cls: Optional[Any] = None,
        max_tokens: int = 1024,
        allow_think: bool = False,
    ) -> str:
        self._guard_client_memory()
        b64, _, _ = self._encode_gray_png_b64(img_bgr)
        data_uri = f"data:image/png;base64,{b64}"

        if self.provider == "llama_cpp_local":
            if self._server is None:
                return "[]"
            payload: Dict[str, Any] = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "temperature": self.cfg.vlm.temperature,
                "max_tokens": max_tokens,
            }
            if gbnf_grammar:
                payload["grammar"] = gbnf_grammar
            return self._post_oai_with_retry(
                f"{self._server.base_url}/v1/chat/completions", payload, {}, self.cfg.vlm.request_timeout_s
            )

        if self.provider == "ollama":
            eff_url = self.cfg.vlm.base_url.rstrip("/")
            req_payload: Dict[str, Any] = {
                "model": self.cfg.vlm.remote_model,
                "stream": False,
                "think": bool(allow_think and not self.cfg.vlm.disable_thinking),
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                "options": {
                    "temperature": 0.1,
                    "num_predict": max_tokens,
                    "num_thread": self.cfg.runtime.cpu_physical_threads,
                },
            }
            if is_loopback_url(eff_url):
                req_payload["options"]["num_ctx"] = self.cfg.runtime.ollama_num_ctx
            if json_schema_cls is not None:
                req_payload["format"] = _prepare_ollama_gbnf_schema(json_schema_cls)
            resp = requests.post(f"{eff_url}/api/chat", json=req_payload, timeout=self.cfg.vlm.request_timeout_s)
            resp.raise_for_status()
            return str(resp.json().get("message", {}).get("content", ""))

        # OpenAI-compatible (vLLM / llama_cpp remote / Gemini)
        base = (GEMINI_DEFAULT_BASE_URL if self.provider == "gemini" else self.cfg.vlm.base_url).rstrip("/")
        ep = base if base.endswith("/chat/completions") else (
            f"{base}/chat/completions" if base.endswith("/v1") or base.endswith("/openai") else f"{base}/v1/chat/completions"
        )
        keys = self._get_gemini_failover_pool() if self.provider == "gemini" else [self.cfg.vlm.api_key or ""]
        if not keys:
            keys = [""]
        last_exc: Optional[Exception] = None
        for k in keys:
            headers = {"Authorization": f"Bearer {k}"} if k else {}
            payload_oai: Dict[str, Any] = {
                "model": self.cfg.vlm.remote_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "temperature": 0.1,
                "max_tokens": max_tokens,
            }
            if json_schema_cls is not None and self.provider != "gemini":
                payload_oai["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "resp", "schema": _prepare_ollama_gbnf_schema(json_schema_cls)},
                }
            try:
                return self._post_oai_with_retry(ep, payload_oai, headers, self.cfg.vlm.request_timeout_s)
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"All endpoint keys failed: {last_exc}")

    def extract_global_sheet_context(self, img_bgr: np.ndarray, anchors_hint: str = "") -> SheetGlobalContext:
        """Stage 0 Title Block extraction -> SheetGlobalContext."""
        prompt = (
            "Read the engineering drawing title block and return JSON with keys: "
            "part_number, drawing_number, revision, units, general_tolerance_standard, material, finish, scale, projection, title."
        )
        if anchors_hint:
            prompt += f"\nVector text hints:\n{anchors_hint}"
        try:
            raw = self._chat_structured(
                img_bgr,
                prompt,
                json_schema_cls=SheetGlobalContext if self.provider != "llama_cpp_local" else None,
                max_tokens=512,
            )
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return SheetGlobalContext.model_validate_json(m.group(0))
        except Exception:
            pass
        return SheetGlobalContext()

    def extract_tile_entities(
        self,
        img_bgr: np.ndarray,
        anchors: Optional[List[VectorTextAnchor]] = None,
        x0_mm: float = 0.0,
        y0_mm: float = 0.0,
        x1_mm: float = 100.0,
        y1_mm: float = 100.0,
        rotate_90_cw: bool = False,
    ) -> CompactTileResponse:
        """Stage 1/2 Extraction with [x,y] spatial anchor injection and GBNF/JSON salvage."""
        if self.provider == "llama_cpp_local" and self._server is None:
            return CompactTileResponse()

        anchor_txt = _format_spatial_anchors(anchors or [], x0_mm, y0_mm, x1_mm, y1_mm, rotate_90_cw=rotate_90_cw)
        if self.provider == "llama_cpp_local":
            # Concise prompt works best with LFM3-VL-2B + GBNF
            prompt = "Read all text and dimensions in this engineering drawing image as a JSON array."
            if anchor_txt:
                prompt += f"\nAnchors:\n{anchor_txt}"
            raw = self._chat_structured(
                img_bgr,
                prompt,
                gbnf_grammar=self._gbnf or None,
                max_tokens=self.cfg.vlm.max_tokens,
            )
            return parse_or_salvage_tile_json(raw)

        prompt = (
            "Extract all dimensions, tolerances, GD&T feature control frames, datums, surface finishes, "
            "weld symbols, threads, chamfers, balloons, and notes. Return JSON matching {entities: [{text, category, xmin, ymin, xmax, ymax, confidence}]} "
            "in normalized 0..1000 coordinates."
        )
        if anchor_txt:
            prompt += f"\nVector spatial anchors [x,y] \"text\":\n{anchor_txt}"
        raw = self._chat_structured(
            img_bgr,
            prompt,
            json_schema_cls=CompactTileResponse,
            max_tokens=self.cfg.vlm.max_tokens,
        )
        return parse_or_salvage_tile_json(raw)

    def verify_fcf_microcrop(self, img_bgr: np.ndarray, hint_text: str = "") -> FCFVerificationResponse:
        """Stage 3C 1200 DPI enum-based FCF micro-crop verification (uses datums array schema)."""
        prompt = (
            "Inspect this close-up GD&T Feature Control Frame. Return strict JSON: "
            '{"is_valid_fcf": true, "tiers": [{"symbol": "position|perpendicularity|parallelism|angularity|flatness|straightness|circularity|cylindricity|concentricity|symmetry|profile_of_surface|profile_of_line|circular_runout|total_runout|unknown", '
            '"zone_shape": "none|diameter|spherical_diameter", "tolerance_value": "0.05", '
            '"tolerance_modifier": "none|MMC|LMC|RFS", "datums": [{"letter": "A", "modifier": "none|MMC|LMC"}]}], "notes": ""}'
        )
        if hint_text:
            prompt += f"\nCandidate text: {hint_text}"
        try:
            raw = self._chat_structured(
                img_bgr,
                prompt,
                json_schema_cls=FCFVerificationResponse if self.provider != "llama_cpp_local" else None,
                max_tokens=384,
            )
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return FCFVerificationResponse.model_validate_json(m.group(0))
        except Exception:
            pass
        return FCFVerificationResponse(is_valid_fcf=False)

    def recover_clipped_callout(self, img_bgr: np.ndarray, hint_text: str = "") -> CalloutRecoveryResponse:
        """Stage 3D 1200 DPI seam-clipped or truncated callout recovery."""
        prompt = (
            f"Read the complete engineering dimension or callout centered in this image (partial candidate: '{hint_text}'). "
            'Return JSON: {"recovered_text": "...", "category": "dimension", "confidence": 0.9}'
        )
        try:
            raw = self._chat_structured(
                img_bgr,
                prompt,
                json_schema_cls=CalloutRecoveryResponse if self.provider != "llama_cpp_local" else None,
                max_tokens=256,
            )
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return CalloutRecoveryResponse.model_validate_json(m.group(0))
        except Exception:
            pass
        return CalloutRecoveryResponse(recovered_text=hint_text, confidence=0.5)
