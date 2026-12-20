"""Stage 3B: Model-Agnostic VLM Extraction (48px Quantum Padding, Spatial Anchors, GBNF & Micro-Recovery)."""

from __future__ import annotations

import base64
import gc
import json
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import requests

from engpipe.config import PipelineConfig, guard_commit_headroom
from engpipe.inference_backends import (
    _format_spatial_anchors,
    is_prompt_echo,
    parse_or_salvage_tile_json,
)
from engpipe.llama_runtime import LlamaServerManager
from engpipe.schemas import (
    BBox,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    TileRecord,
)
from engpipe.stage0_ingest import VectorTextAnchor, ensure_bgr_3d, pad_to_48_quantum
from engpipe.text_parsers import (
    classify_text_entity,
    extract_datum_refs,
    extract_symbol_tokens,
    parse_dimension_values,
)

VLM_USER_PROMPT = "Read all text and dimensions in this engineering drawing image as a JSON array."


class BaseVLMAdapter(ABC):
    """Abstract VLM interface enabling seamless A/B benchmarking (e.g., LFM 3VL vs Gemma 4 E2B)."""

    adapter_name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory (or start local inference server)."""

    @abstractmethod
    def extract_crop(
        self,
        image_path: Path,
        package_id: str,
        sheet_id: str,
        global_bbox: BBox,
        tile: Optional[TileRecord] = None,
        anchors: Optional[List[VectorTextAnchor]] = None,
    ) -> List[ExtractedEntity]:
        """Run VLM extraction on a single native-DPI crop and return ExtractedEntity records."""

    @abstractmethod
    def unload(self) -> None:
        """Release all model memory and invoke gc.collect()."""

    def __enter__(self) -> "BaseVLMAdapter":
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unload()


def _parse_vlm_json_items(
    raw_json_text: str,
    package_id: str,
    sheet_id: str,
    global_bbox: BBox,
    tile: Optional[TileRecord],
) -> List[ExtractedEntity]:
    """Convert GBNF-constrained or salvaged JSON into validated ExtractedEntity objects."""
    try:
        items = json.loads(raw_json_text)
    except json.JSONDecodeError:
        start = raw_json_text.find("[")
        end = raw_json_text.rfind("]")
        if start != -1 and end > start:
            try:
                items = json.loads(raw_json_text[start : end + 1])
            except json.JSONDecodeError:
                items = None
        else:
            items = None

    if not isinstance(items, list):
        # Fallback to ENG-TILER salvage parser
        salv = parse_or_salvage_tile_json(raw_json_text)
        items = [{"raw_text": e.text, "entity_type": "DIMENSION", "confidence": e.confidence} for e in salv.entities]

    tw = max(1, global_bbox[2] - global_bbox[0])
    th = max(1, global_bbox[3] - global_bbox[1])
    dist_edge = min(tw, th) // 4

    entities: List[ExtractedEntity] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("raw_text") or item.get("text") or "").strip()
        if not raw_text or is_prompt_echo(raw_text):
            continue
        try:
            p_etype = EntityType(str(item.get("entity_type", "NOTE")))
        except ValueError:
            p_etype = EntityType.NOTE
        inferred_etype = classify_text_entity(raw_text)
        etype = (
            inferred_etype
            if p_etype in (EntityType.SECTION_LINE, EntityType.NOTE) and inferred_etype != EntityType.TITLE_FIELD
            else p_etype
        )

        nom = item.get("nominal")
        up = item.get("upper_tol")
        lo = item.get("lower_tol")
        if nom is None and etype in (EntityType.DIMENSION, EntityType.GDT_FCF):
            p_nom, p_up, p_lo = parse_dimension_values(raw_text)
            nom, up, lo = p_nom, (up if up is not None else p_up), (lo if lo is not None else p_lo)

        syms = item.get("raw_symbol_tokens") or extract_symbol_tokens(raw_text)
        d_refs = item.get("datum_refs") or (extract_datum_refs(raw_text) if etype == EntityType.GDT_FCF else [])
        conf_raw = item.get("confidence", 0.85)
        try:
            conf = max(0.0, min(1.0, float(conf_raw)))
        except (TypeError, ValueError):
            conf = 0.85

        entities.append(
            ExtractedEntity(
                entity_id=f"vlm_{sheet_id}_{uuid.uuid4().hex[:10]}",
                package_id=package_id,
                sheet_id=sheet_id,
                tile_id=tile.tile_id if tile else None,
                entity_type=etype,
                raw_text=raw_text,
                raw_symbol_tokens=[str(s) for s in syms],
                nominal=float(nom) if nom is not None else None,
                upper_tol=float(up) if up is not None else None,
                lower_tol=float(lo) if lo is not None else None,
                datum_refs=[str(d).upper() for d in d_refs],
                global_bbox=global_bbox,
                dist_to_tile_edge_px=dist_edge,
                confidence=conf,
                extractor_tier=ExtractorTier.LFM_3VL,
                tiling_mode=tile.tiling_mode if tile else None,
            )
        )
    return entities


def _prepare_padded_vlm_data_uri(image_path: Path, rotate_90_cw: bool = False) -> str:
    """Load crop, apply optional +90 CW vertical rotation, pad to 48px quantum, encode PNG URI."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot read crop image: {image_path}")
    bgr = ensure_bgr_3d(raw)
    if rotate_90_cw:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    padded, _, _ = pad_to_48_quantum(bgr)
    ok, buf = cv2.imencode(".png", padded)
    if not ok:
        raise RuntimeError(f"Failed to encode 48px-padded PNG for {image_path}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class _LlamaServerVLMAdapter(BaseVLMAdapter):
    """Shared llama-server vision + 48px quantum + GBNF implementation for LFM 3VL and Gemma 4 E2B."""

    def __init__(self, adapter_name: str, cfg: PipelineConfig) -> None:
        self.adapter_name = adapter_name
        self.cfg = cfg
        model_cfg = cfg.vlm.adapters[adapter_name]
        self.model_path = cfg.resolve_path(model_cfg.model_path)
        self.mmproj_path = cfg.resolve_path(model_cfg.mmproj_path)
        self.server_bin = cfg.resolve_path(cfg.vlm.llama_server_bin)
        self.gbnf_grammar = cfg.gbnf_path.read_text(encoding="utf-8") if cfg.gbnf_path.exists() else ""
        self._server: Optional[LlamaServerManager] = None

    def load(self) -> None:
        guard_commit_headroom(is_local=True)
        self._server = LlamaServerManager(
            server_bin=self.server_bin,
            model_path=self.model_path,
            mmproj_path=self.mmproj_path,
            port=self.cfg.vlm.port,
            ctx_size=self.cfg.vlm.ctx_size,
            threads=self.cfg.vlm.threads,
            startup_timeout_s=self.cfg.vlm.startup_timeout_s,
        )
        self._server.start()

    def extract_crop(
        self,
        image_path: Path,
        package_id: str,
        sheet_id: str,
        global_bbox: BBox,
        tile: Optional[TileRecord] = None,
        anchors: Optional[List[VectorTextAnchor]] = None,
    ) -> List[ExtractedEntity]:
        if self._server is None:
            raise RuntimeError(f"{self.adapter_name} adapter not loaded; call load() first.")

        guard_commit_headroom(is_local=True)
        rot = bool(tile and tile.rotate_90_cw)
        data_uri = _prepare_padded_vlm_data_uri(image_path, rotate_90_cw=rot)

        prompt = VLM_USER_PROMPT
        if anchors and tile and tile.bbox_mm:
            x0_m, y0_m, x1_m, y1_m = tile.bbox_mm
            hint = _format_spatial_anchors(anchors, x0_m, y0_m, x1_m, y1_m, rotate_90_cw=rot)
            if hint:
                prompt += f"\nAnchors:\n{hint}"

        payload: Dict[str, Any] = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "temperature": self.cfg.vlm.temperature,
            "top_k": self.cfg.vlm.top_k,
            "top_p": self.cfg.vlm.top_p,
            "repeat_penalty": self.cfg.vlm.repeat_penalty,
            "max_tokens": self.cfg.vlm.max_tokens,
        }
        if self.gbnf_grammar:
            payload["grammar"] = self.gbnf_grammar

        resp = requests.post(
            f"{self._server.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.cfg.vlm.request_timeout_s,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        content = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
        return _parse_vlm_json_items(content, package_id, sheet_id, global_bbox, tile)

    def unload(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        gc.collect()


class LFM3VLAdapter(_LlamaServerVLMAdapter):
    """Default Stage 3B VLM adapter using LiquidAI LFM3-VL-2B-QAD-Q4_0."""

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__("lfm3vl", cfg)


class Gemma4Adapter(_LlamaServerVLMAdapter):
    """Alternative Stage 3B VLM adapter using ggml-org/gemma-4-E2B-it-GGUF."""

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__("gemma4", cfg)


class MockVLMAdapter(BaseVLMAdapter):
    """Lightweight deterministic mock adapter for CI / offline unit tests without weights."""

    adapter_name = "mock"

    def __init__(self, cfg: Optional[PipelineConfig] = None) -> None:
        self.cfg = cfg
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def extract_crop(
        self,
        image_path: Path,
        package_id: str,
        sheet_id: str,
        global_bbox: BBox,
        tile: Optional[TileRecord] = None,
        anchors: Optional[List[VectorTextAnchor]] = None,
    ) -> List[ExtractedEntity]:
        if not self.loaded:
            raise RuntimeError("MockVLMAdapter not loaded")
        return []

    def unload(self) -> None:
        self.loaded = False
        gc.collect()


def create_vlm_adapter(cfg: PipelineConfig, adapter_name: Optional[str] = None) -> BaseVLMAdapter:
    """Instantiate the configured VLM adapter."""
    name = (adapter_name or cfg.vlm.active_adapter).lower()
    if name == "mock":
        return MockVLMAdapter(cfg)
    if name == "gemma4":
        return Gemma4Adapter(cfg)
    return LFM3VLAdapter(cfg)
