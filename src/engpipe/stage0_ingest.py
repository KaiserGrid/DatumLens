"""Stage 0: Unified CAD Vector & High-DPI Vision Ingest (PyMuPDF, ezdxf, pypdfium2, 48px Quantum)."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np
import pymupdf as fitz
import pypdfium2 as pdfium
from PIL import Image

from engpipe.config import QUANTUM_PX, PipelineConfig
from engpipe.schemas import (
    BBox,
    BBoxMM,
    EntityType,
    ExtractedEntity,
    ExtractorTier,
    SheetRecord,
)
from engpipe.text_parsers import (
    classify_text_entity,
    extract_datum_refs,
    extract_symbol_tokens,
    parse_dimension_values,
)

SUPPORTED_EXTENSIONS = {".pdf", ".dxf", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}
PART_NO_RE = re.compile(r"(?:PART\s*(?:NO\.?|NUMBER)|DWG\s*NO\.?)\s*[:\-]?\s*([A-Z0-9\-_]{3,})", re.IGNORECASE)
REV_RE = re.compile(r"(?:REV(?:ISION)?)\s*[:\-]?\s*([A-Z0-9]{1,4})\b", re.IGNORECASE)
PT_TO_MM = 25.4 / 72.0


class SourceKind(str, Enum):
    VECTOR_WITH_TEXT = "VECTOR_WITH_TEXT"
    VECTOR_STROKED_NO_TEXT = "VECTOR_STROKED_NO_TEXT"
    NATIVE_DXF = "NATIVE_DXF"
    SCANNED_RASTER = "SCANNED_RASTER"
    LOW_RES_PDF_OR_SCAN = "LOW_RES_PDF_OR_SCAN"


@dataclass
class VectorTextAnchor:
    text: str
    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    font_size_pt: float = 10.0
    is_vertical: bool = False


@dataclass
class VectorFCFFrame:
    bbox_mm: BBoxMM
    compartments_mm: List[BBoxMM] = field(default_factory=list)
    symbol_name: str = "unknown"
    text_inside: str = ""
    tiers_text: List[str] = field(default_factory=list)


@dataclass
class VectorDatumBox:
    letter: str
    bbox_mm: BBoxMM


@dataclass
class RuledTableCell:
    x0_mm: float
    y0_mm: float
    x1_mm: float
    y1_mm: float
    text: str = ""


@dataclass
class LeaderSegment:
    p1_mm: Tuple[float, float]
    p2_mm: Tuple[float, float]
    shoulder_mm: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    anchor_text: str = ""


# ------------------------------------------------------------------
# Image Conditioning & 48-px Quantum Alignment Primitives
# ------------------------------------------------------------------


def ensure_bgr_3d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return arr


def ensure_gray_2d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def pil_to_white_bg_rgb(pil_img: Image.Image) -> Image.Image:
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        rgba = pil_img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[3])
        return bg.convert("RGB")
    return pil_img.convert("RGB")


def pad_to_48_quantum(img_bgr: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Pad right/bottom with white (255) so width and height are exact multiples of 48 px."""
    bgr = ensure_bgr_3d(img_bgr)
    h, w = bgr.shape[:2]
    pad_w = ((w + QUANTUM_PX - 1) // QUANTUM_PX) * QUANTUM_PX
    pad_h = ((h + QUANTUM_PX - 1) // QUANTUM_PX) * QUANTUM_PX
    if pad_w == w and pad_h == h:
        return bgr, w, h
    padded = np.full((pad_h, pad_w, 3), 255, dtype=bgr.dtype)
    padded[:h, :w] = bgr
    return padded, w, h


def _chroma_saturation_aware_gray(img_bgr: np.ndarray) -> np.ndarray:
    """Blend min RGB channel where HSV saturation > 24 and value < 248 to retain colored callouts."""
    bgr = ensure_bgr_3d(img_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] > 24) & (hsv[:, :, 2] < 248)
    if np.any(mask):
        min_ch = np.min(bgr, axis=2)
        blended = gray.copy()
        blended[mask] = np.minimum(gray[mask], (0.5 * gray[mask] + 0.5 * min_ch[mask]).astype(np.uint8))
        return blended
    return gray


def optimize_tile_saturation_contrast_sharpness(img_bgr: np.ndarray, is_vector_clean: bool = False) -> np.ndarray:
    """Apply vector-mild unsharp masking or scan-grade illumination division + Black-Hat + CLAHE."""
    gray = _chroma_saturation_aware_gray(img_bgr)
    if is_vector_clean:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        sharp = cv2.addWeighted(gray, 1.16, blur, -0.16, 0)
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    # Raster / scanned conditioning: illumination flattening + multi-scale Black-Hat + CLAHE
    bg = cv2.GaussianBlur(gray, (0, 0), 21.0)
    bg = np.maximum(bg, 1)
    norm = np.clip((gray.astype(np.float32) / bg.astype(np.float32)) * 245.0, 0, 255).astype(np.uint8)
    bh_accum = np.zeros_like(norm, dtype=np.float32)
    for k in (7, 15, 25):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh_accum += cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, ker).astype(np.float32) * 0.25
    enhanced = np.clip(norm.astype(np.float32) - bh_accum, 0, 255).astype(np.uint8)
    p2, p98 = np.percentile(enhanced, (2, 98))
    if p98 > p2 + 10:
        enhanced = np.clip((enhanced.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))
    out = clahe.apply(enhanced)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def condition_scanned_tile_decimal_safe(img_bgr: np.ndarray, upscale_2x: bool = False) -> np.ndarray:
    bgr = ensure_bgr_3d(img_bgr)
    if upscale_2x:
        bgr = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return optimize_tile_saturation_contrast_sharpness(bgr, is_vector_clean=False)


def enhance_low_res_engineering_tile(img_bgr: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
    bgr = ensure_bgr_3d(img_bgr)
    if scale_factor > 1.05:
        bgr = cv2.resize(bgr, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    return optimize_tile_saturation_contrast_sharpness(bgr, is_vector_clean=False)


# ------------------------------------------------------------------
# Page Selection & File Helpers
# ------------------------------------------------------------------


def get_document_page_count(path: Path) -> int:
    ext = path.suffix.lower()
    if ext == ".pdf":
        doc = fitz.open(str(path))
        try:
            return len(doc)
        finally:
            doc.close()
    if ext in (".tif", ".tiff"):
        with Image.open(path) as im:
            return getattr(im, "n_frames", 1)
    return 1


def parse_page_spec(spec: Optional[str], total_pages: int) -> List[int]:
    """Parse 1-indexed page/range spec like '1-3, 5' or 'all' into sorted valid page numbers."""
    if total_pages <= 0:
        return []
    raw = (spec or "").strip().lower()
    if not raw or raw == "all":
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            pieces = tok.split("-", 1)
            try:
                start_p = int(pieces[0].strip())
                end_p = int(pieces[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid page range '{tok}'") from exc
            if start_p > end_p:
                start_p, end_p = end_p, start_p
            for p in range(max(1, start_p), min(total_pages, end_p) + 1):
                selected.add(p)
        else:
            try:
                p = int(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid page number '{tok}'") from exc
            if 1 <= p <= total_pages:
                selected.add(p)

    if not selected:
        raise ValueError(f"Page selection '{spec}' matched 0 pages (document has {total_pages} pages).")
    return sorted(selected)


def format_page_spec(page_indices_1based: List[int], total_pages: int) -> str:
    if not page_indices_1based:
        return "none"
    if len(page_indices_1based) == total_pages and sorted(page_indices_1based) == list(range(1, total_pages + 1)):
        return "all"
    nums = sorted(set(page_indices_1based))
    ranges: List[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = n
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_broken_text(text: str, threshold: float) -> bool:
    if not text:
        return True
    total = len(text)
    broken = sum(1 for c in text if c == "\ufffd" or (ord(c) < 32 and c not in "\r\n\t"))
    return (broken / max(total, 1)) > threshold


def _extract_metadata_from_texts(texts: List[str]) -> Tuple[Optional[str], Optional[str]]:
    part_no: Optional[str] = None
    revision: Optional[str] = None
    joined = "\n".join(texts)
    m_part = PART_NO_RE.search(joined)
    if m_part:
        part_no = m_part.group(1).strip()
    m_rev = REV_RE.search(joined)
    if m_rev:
        revision = m_rev.group(1).strip()
    return part_no, revision


# ------------------------------------------------------------------
# CAD Vector Geometry Helpers (Ruled Cells, FCF Frames, Datums, Leaders)
# ------------------------------------------------------------------


def _merge_collinear_h(segs: List[Tuple[float, float, float]], tol: float = 0.35) -> List[Tuple[float, float, float]]:
    """Merge collinear horizontal segments (y, x0, x1) within tol mm."""
    if not segs:
        return []
    segs_s = sorted(segs, key=lambda s: (round(s[0] / tol), s[1]))
    merged: List[Tuple[float, float, float]] = []
    cy, cx0, cx1 = segs_s[0]
    for y, x0, x1 in segs_s[1:]:
        if abs(y - cy) <= tol and x0 <= cx1 + tol * 2.0:
            cx1 = max(cx1, x1)
            cy = (cy + y) * 0.5
        else:
            merged.append((cy, cx0, cx1))
            cy, cx0, cx1 = y, x0, x1
    merged.append((cy, cx0, cx1))
    return merged


def _merge_collinear_v(segs: List[Tuple[float, float, float]], tol: float = 0.35) -> List[Tuple[float, float, float]]:
    """Merge collinear vertical segments (x, y0, y1) within tol mm."""
    if not segs:
        return []
    segs_s = sorted(segs, key=lambda s: (round(s[0] / tol), s[1]))
    merged: List[Tuple[float, float, float]] = []
    cx, cy0, cy1 = segs_s[0]
    for x, y0, y1 in segs_s[1:]:
        if abs(x - cx) <= tol and y0 <= cy1 + tol * 2.0:
            cy1 = max(cy1, y1)
            cx = (cx + x) * 0.5
        else:
            merged.append((cx, cy0, cy1))
            cx, cy0, cy1 = x, y0, y1
    merged.append((cx, cy0, cy1))
    return merged


def _stitch_vector_leaders(
    raw_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    anchors: List[VectorTextAnchor],
) -> List[LeaderSegment]:
    """2.0 mm spatial hash grid stitching horizontal shoulders to degree-1 angled leader shafts."""
    if not raw_lines or not anchors:
        return []

    cell_sz = 2.0
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    def _key(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(math.floor(pt[0] / cell_sz)), int(math.floor(pt[1] / cell_sz)))

    for idx, (p1, p2) in enumerate(raw_lines):
        grid[_key(p1)].append(idx)
        grid[_key(p2)].append(idx)

    leaders: List[LeaderSegment] = []
    for idx, (p1, p2) in enumerate(raw_lines):
        dx = abs(p2[0] - p1[0])
        dy = abs(p2[1] - p1[1])
        length = math.hypot(dx, dy)
        # Candidate horizontal shoulder (2..45 mm)
        if not (2.0 <= dx <= 45.0 and dy <= 0.5):
            continue
        # Check if near any text anchor
        mid_x, mid_y = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
        anchor_hit = ""
        for a in anchors:
            if (a.x0_mm - 6.0) <= mid_x <= (a.x1_mm + 6.0) and (a.y0_mm - 5.0) <= mid_y <= (a.y1_mm + 5.0):
                anchor_hit = a.text
                break
        if not anchor_hit:
            continue

        # Search 2mm neighborhood of shoulder ends for angled shaft
        for end_pt in (p1, p2):
            kx, ky = _key(end_pt)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for n_idx in grid.get((kx + ox, ky + oy), []):
                        if n_idx == idx:
                            continue
                        np1, np2 = raw_lines[n_idx]
                        ndx = abs(np2[0] - np1[0])
                        ndy = abs(np2[1] - np1[1])
                        if ndy < 1.5 or math.hypot(ndx, ndy) < 3.0:
                            continue
                        if math.hypot(end_pt[0] - np1[0], end_pt[1] - np1[1]) <= 1.2:
                            leaders.append(LeaderSegment(p1_mm=np1, p2_mm=np2, shoulder_mm=(p1, p2), anchor_text=anchor_hit))
                        elif math.hypot(end_pt[0] - np2[0], end_pt[1] - np2[1]) <= 1.2:
                            leaders.append(LeaderSegment(p1_mm=np2, p2_mm=np1, shoulder_mm=(p1, p2), anchor_text=anchor_hit))
    return leaders


def _classify_fcf_compartment_symbol(drawings_in_box: List[Any], fallback_text: str = "") -> str:
    txt = fallback_text
    for sym_ch, name in (
        ("⌖", "position"),
        ("⊥", "perpendicularity"),
        ("∥", "parallelism"),
        ("∠", "angularity"),
        ("⏥", "flatness"),
        ("⏤", "straightness"),
        ("○", "circularity"),
        ("⌭", "cylindricity"),
        ("◎", "concentricity"),
        ("⌓", "profile_of_surface"),
        ("⌒", "profile_of_line"),
        ("↗", "circular_runout"),
        ("⌰", "total_runout"),
    ):
        if sym_ch in txt:
            return name
    return "unknown"


# ------------------------------------------------------------------
# DrawingDocument Abstraction (Vector + Raster + Clip Renderer)
# ------------------------------------------------------------------


class DrawingDocument:
    """Unified multi-format engineering drawing document with mm-exact vector & clip access."""

    def __init__(self, path: Path, page_index: int = 0) -> None:
        self.path = Path(path)
        self.page_index = page_index
        self.ext = self.path.suffix.lower()
        self.source_kind: SourceKind = SourceKind.SCANNED_RASTER
        self.width_mm: float = 297.0
        self.height_mm: float = 210.0
        self.width_pt: float = self.width_mm / PT_TO_MM
        self.height_pt: float = self.height_mm / PT_TO_MM
        self.skew_deg: float = 0.0
        self.has_raster_images: bool = False
        self.embedded_raster_dpi: Optional[float] = None

        self.inner_frame_bbox_mm: Optional[BBoxMM] = None
        self.ruled_title_block_bbox_mm: Optional[BBoxMM] = None
        self.ruled_tb_cells: List[RuledTableCell] = []
        self.vector_anchors: List[VectorTextAnchor] = []
        self.vector_fcf_frames: List[VectorFCFFrame] = []
        self.vector_datum_boxes: List[VectorDatumBox] = []
        self.leaders: List[LeaderSegment] = []

        self._fitz_doc: Optional[fitz.Document] = None
        self._pdfium_doc: Optional[pdfium.PdfDocument] = None
        self._raster_img: Optional[np.ndarray] = None
        self._temp_pdf_path: Optional[Path] = None

        self._open_source()

    def _open_source(self) -> None:
        if self.ext == ".dxf":
            self._ingest_dxf_via_pdf_bridge()
        elif self.ext == ".pdf":
            self._fitz_doc = fitz.open(str(self.path))
            self._pdfium_doc = pdfium.PdfDocument(str(self.path))
            self._inspect_pdf_page()
        else:
            with Image.open(self.path) as im:
                if getattr(im, "n_frames", 1) > 1 and self.page_index < im.n_frames:
                    im.seek(self.page_index)
                rgb = pil_to_white_bg_rgb(im)
                arr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
            self._raster_img = arr
            h_px, w_px = arr.shape[:2]
            dpi_est = 350.0
            self.width_mm = w_px * 25.4 / dpi_est
            self.height_mm = h_px * 25.4 / dpi_est
            self.width_pt = self.width_mm / PT_TO_MM
            self.height_pt = self.height_mm / PT_TO_MM
            self.has_raster_images = True
            self.source_kind = SourceKind.LOW_RES_PDF_OR_SCAN if min(w_px, h_px) < 1200 else SourceKind.SCANNED_RASTER

    def _ingest_dxf_via_pdf_bridge(self) -> None:
        """Render DXF via ezdxf + PyMuPdfBackend onto PDF if available, else OpenCV raster bridge."""
        try:
            from ezdxf.addons.drawing import Frontend, RenderContext
            from ezdxf.addons.drawing.pymupdf import PyMuPdfBackend

            doc = ezdxf.readfile(str(self.path))
            msp = doc.modelspace()
            ctx = RenderContext(doc)
            backend = PyMuPdfBackend()
            Frontend(ctx, backend).draw_layout(msp)
            pdf_bytes = backend.get_pdf_bytes()
            self._fitz_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            self._pdfium_doc = pdfium.PdfDocument(pdf_bytes)
            self.source_kind = SourceKind.NATIVE_DXF
            self._inspect_pdf_page()
            self.source_kind = SourceKind.NATIVE_DXF
            return
        except Exception:
            pass

        # Fallback: direct ezdxf modelspace raster + anchor extraction
        doc = ezdxf.readfile(str(self.path))
        msp = doc.modelspace()
        xs: List[float] = []
        ys: List[float] = []
        lines_g: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        circles_g: List[Tuple[Tuple[float, float], float]] = []
        raw_texts: List[Tuple[str, float, float]] = []

        for ent in msp:
            et = ent.dxftype()
            if et == "LINE":
                s, e = ent.dxf.start, ent.dxf.end
                lines_g.append(((s.x, s.y), (e.x, e.y)))
                xs.extend([s.x, e.x])
                ys.extend([s.y, e.y])
            elif et in ("LWPOLYLINE", "POLYLINE"):
                pts = list(ent.get_points("xy")) if et == "LWPOLYLINE" else [(v.dxf.location.x, v.dxf.location.y) for v in ent.vertices]
                for i in range(len(pts) - 1):
                    lines_g.append((pts[i], pts[i + 1]))
                if getattr(ent, "closed", False) and len(pts) >= 3:
                    lines_g.append((pts[-1], pts[0]))
                for px, py in pts:
                    xs.append(px)
                    ys.append(py)
            elif et == "CIRCLE":
                c, r = ent.dxf.center, float(ent.dxf.radius)
                circles_g.append(((c.x, c.y), r))
                xs.extend([c.x - r, c.x + r])
                ys.extend([c.y - r, c.y + r])
            elif et in ("TEXT", "MTEXT"):
                txt = ent.dxf.text if et == "TEXT" else ent.plain_text()
                ins = ent.dxf.insert
                if txt.strip():
                    raw_texts.append((txt.strip(), float(ins.x), float(ins.y)))
                xs.append(float(ins.x))
                ys.append(float(ins.y))
            elif et == "DIMENSION":
                txt = getattr(ent.dxf, "text", "") or ""
                dp = getattr(ent.dxf, "text_midpoint", None) or getattr(ent.dxf, "defpoint", None)
                if dp is not None:
                    if not txt:
                        try:
                            txt = f"{ent.get_measurement():.2f}"
                        except Exception:
                            txt = ""
                    if txt:
                        raw_texts.append((txt.strip(), float(dp.x), float(dp.y)))
                    xs.append(float(dp.x))
                    ys.append(float(dp.y))

        min_x, max_x = (min(xs), max(xs)) if xs else (0.0, 100.0)
        min_y, max_y = (min(ys), max(ys)) if ys else (0.0, 100.0)
        span_x, span_y = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
        w_px = 4960
        margin = 120
        sc = (w_px - 2 * margin) / span_x
        h_px = max(1200, int(span_y * sc + 2 * margin))

        def to_px(x: float, y: float) -> Tuple[int, int]:
            return (
                max(0, min(w_px - 1, int(round(margin + (x - min_x) * sc)))),
                max(0, min(h_px - 1, int(round(h_px - margin - (y - min_y) * sc)))),
            )

        canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)
        for p1, p2 in lines_g:
            cv2.line(canvas, to_px(*p1), to_px(*p2), (0, 0, 0), 2, lineType=cv2.LINE_AA)
        for c, r in circles_g:
            cv2.circle(canvas, to_px(*c), max(1, int(round(r * sc))), (0, 0, 0), 2, lineType=cv2.LINE_AA)

        dpi_eq = 350.0
        px_to_mm = 25.4 / dpi_eq
        self.width_mm = w_px * px_to_mm
        self.height_mm = h_px * px_to_mm
        self.width_pt = self.width_mm / PT_TO_MM
        self.height_pt = self.height_mm / PT_TO_MM

        for txt, tx, ty in raw_texts:
            px, py = to_px(tx, ty)
            cv2.putText(canvas, txt[:64], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
            est_w = max(40, min(600, len(txt) * 18))
            est_h = 34
            self.vector_anchors.append(
                VectorTextAnchor(
                    text=txt,
                    x0_mm=px * px_to_mm,
                    y0_mm=max(0.0, (py - est_h) * px_to_mm),
                    x1_mm=min(self.width_mm, (px + est_w) * px_to_mm),
                    y1_mm=min(self.height_mm, (py + 6) * px_to_mm),
                )
            )
        self._raster_img = canvas
        self.source_kind = SourceKind.NATIVE_DXF

    def _detect_pdf_embedded_raster_dpi(self, page: fitz.Page) -> Optional[float]:
        imgs = page.get_images(full=True)
        if not imgs:
            return None
        self.has_raster_images = True
        dpis: List[float] = []
        for img_info in imgs[:12]:
            xref = img_info[0]
            pw = img_info[2] or 0
            ph = img_info[3] or 0
            if pw <= 0 or ph <= 0:
                continue
            for rect in page.get_image_rects(xref):
                if rect.width > 5 and rect.height > 5:
                    dpis.append(min(pw / (rect.width / 72.0), ph / (rect.height / 72.0)))
        return min(dpis) if dpis else None

    def _inspect_pdf_page(self) -> None:
        assert self._fitz_doc is not None
        page = self._fitz_doc[self.page_index]
        rect = page.rect
        self.width_pt = float(rect.width)
        self.height_pt = float(rect.height)
        self.width_mm = self.width_pt * PT_TO_MM
        self.height_mm = self.height_pt * PT_TO_MM

        self.embedded_raster_dpi = self._detect_pdf_embedded_raster_dpi(page)

        # 1. Text anchors
        text_dict = page.get_text("dict")
        raw_anchors: List[VectorTextAnchor] = []
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                txt = "".join(sp.get("text", "") for sp in spans).strip()
                if not txt or _is_broken_text(txt, 0.08):
                    continue
                lb = line.get("bbox")
                if not lb:
                    continue
                max_sz = max(float(sp.get("size", 10.0) or 10.0) for sp in spans)
                ldir = line.get("dir", (1.0, 0.0))
                is_vert = abs(ldir[1]) > abs(ldir[0])
                raw_anchors.append(
                    VectorTextAnchor(
                        text=txt,
                        x0_mm=float(lb[0]) * PT_TO_MM,
                        y0_mm=float(lb[1]) * PT_TO_MM,
                        x1_mm=float(lb[2]) * PT_TO_MM,
                        y1_mm=float(lb[3]) * PT_TO_MM,
                        font_size_pt=max_sz,
                        is_vertical=is_vert,
                    )
                )

        # 2. Vector paths: horizontal/vertical segments, angled lines, boxes, stroked symbols
        drawings = page.get_drawings()
        h_segs: List[Tuple[float, float, float]] = []
        v_segs: List[Tuple[float, float, float]] = []
        all_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        small_boxes: List[BBoxMM] = []

        for d in drawings:
            r = d.get("rect")
            if r:
                rw_mm = float(r.width) * PT_TO_MM
                rh_mm = float(r.height) * PT_TO_MM
                rx0, ry0, rx1, ry1 = (
                    float(r.x0) * PT_TO_MM,
                    float(r.y0) * PT_TO_MM,
                    float(r.x1) * PT_TO_MM,
                    float(r.y1) * PT_TO_MM,
                )
                if 3.0 <= rw_mm <= 18.0 and 3.0 <= rh_mm <= 14.0:
                    small_boxes.append((rx0, ry0, rx1, ry1))
            for item in d.get("items", []):
                op = item[0]
                if op == "l":
                    p1, p2 = item[1], item[2]
                    x1, y1 = float(p1.x) * PT_TO_MM, float(p1.y) * PT_TO_MM
                    x2, y2 = float(p2.x) * PT_TO_MM, float(p2.y) * PT_TO_MM
                    all_lines.append(((x1, y1), (x2, y2)))
                    if abs(y2 - y1) <= 0.25 and abs(x2 - x1) >= 2.0:
                        h_segs.append(((y1 + y2) * 0.5, min(x1, x2), max(x1, x2)))
                    elif abs(x2 - x1) <= 0.25 and abs(y2 - y1) >= 2.0:
                        v_segs.append(((x1 + x2) * 0.5, min(y1, y2), max(y1, y2)))
                elif op == "re":
                    rr = item[1]
                    x0, y0, x1, y1 = (
                        float(rr.x0) * PT_TO_MM,
                        float(rr.y0) * PT_TO_MM,
                        float(rr.x1) * PT_TO_MM,
                        float(rr.y1) * PT_TO_MM,
                    )
                    if x1 - x0 >= 2.0:
                        h_segs.append((y0, x0, x1))
                        h_segs.append((y1, x0, x1))
                    if y1 - y0 >= 2.0:
                        v_segs.append((x0, y0, y1))
                        v_segs.append((x1, y0, y1))

        h_merged = _merge_collinear_h(h_segs)
        v_merged = _merge_collinear_v(v_segs)

        # Inner frame detection
        full_h = [s for s in h_merged if (s[2] - s[1]) >= 0.75 * self.width_mm]
        full_v = [s for s in v_merged if (s[2] - s[1]) >= 0.75 * self.height_mm]
        if len(full_h) >= 2 and len(full_v) >= 2:
            self.inner_frame_bbox_mm = (
                min(s[0] for s in full_v),
                min(s[0] for s in full_h),
                max(s[0] for s in full_v),
                max(s[0] for s in full_h),
            )

        # Ruled Title Block cells (bottom-right quadrant)
        tb_x_min = self.width_mm * 0.55
        tb_y_min = self.height_mm * 0.65
        tb_h = sorted({round(s[0], 2) for s in h_merged if s[0] >= tb_y_min and s[2] >= tb_x_min})
        tb_v = sorted({round(s[0], 2) for s in v_merged if s[0] >= tb_x_min and s[2] >= tb_y_min})
        if len(tb_h) >= 2 and len(tb_v) >= 2:
            self.ruled_title_block_bbox_mm = (tb_v[0], tb_h[0], tb_v[-1], tb_h[-1])
            for r_idx in range(len(tb_h) - 1):
                for c_idx in range(len(tb_v) - 1):
                    cx0, cy0, cx1, cy1 = tb_v[c_idx], tb_h[r_idx], tb_v[c_idx + 1], tb_h[r_idx + 1]
                    cell_texts = [
                        a.text
                        for a in raw_anchors
                        if cx0 - 1.0 <= (a.x0_mm + a.x1_mm) * 0.5 <= cx1 + 1.0
                        and cy0 - 1.0 <= (a.y0_mm + a.y1_mm) * 0.5 <= cy1 + 1.0
                    ]
                    self.ruled_tb_cells.append(
                        RuledTableCell(x0_mm=cx0, y0_mm=cy0, x1_mm=cx1, y1_mm=cy1, text=" ".join(cell_texts).strip())
                    )

        # Enrich anchors with stroked CAD prefix symbols (e.g. stroked Ø before numeric anchor)
        self.vector_anchors = self._enrich_spans_with_stroked_symbols(raw_anchors, drawings)

        # Vector Datum boxes (single datum letter centered inside small box)
        for bx in small_boxes:
            inside = [
                a.text.strip()
                for a in self.vector_anchors
                if bx[0] - 0.8 <= (a.x0_mm + a.x1_mm) * 0.5 <= bx[2] + 0.8
                and bx[1] - 0.8 <= (a.y0_mm + a.y1_mm) * 0.5 <= bx[3] + 0.8
            ]
            if len(inside) == 1 and re.match(r"^[A-HJ-NP-Z]$", inside[0]):
                self.vector_datum_boxes.append(VectorDatumBox(letter=inside[0], bbox_mm=bx))

        # Vector FCF frames (wide rectangular boxes containing '|' or GD&T symbols/datums)
        for d in drawings:
            r = d.get("rect")
            if not r:
                continue
            bx = (float(r.x0) * PT_TO_MM, float(r.y0) * PT_TO_MM, float(r.x1) * PT_TO_MM, float(r.y1) * PT_TO_MM)
            rw, rh = bx[2] - bx[0], bx[3] - bx[1]
            if 10.0 <= rw <= 95.0 and 3.0 <= rh <= 18.0:
                inside = [
                    a.text.strip()
                    for a in self.vector_anchors
                    if bx[0] - 1.0 <= (a.x0_mm + a.x1_mm) * 0.5 <= bx[2] + 1.0
                    and bx[1] - 1.0 <= (a.y0_mm + a.y1_mm) * 0.5 <= bx[3] + 1.0
                ]
                joined = "|".join(inside)
                if len(inside) >= 2 and (any(c in joined for c in "⌖⊥∥◎○⌒⌓∠↗⌰⏥⏤⌭") or re.search(r"\b0?\.\d+", joined)):
                    sym = _classify_fcf_compartment_symbol([], joined)
                    self.vector_fcf_frames.append(
                        VectorFCFFrame(bbox_mm=bx, symbol_name=sym, text_inside=f"|{joined}|", tiers_text=[f"|{joined}|"])
                    )

        # 2-segment leaders
        self.leaders = _stitch_vector_leaders(all_lines, self.vector_anchors)

        # SourceKind classification
        if len(self.vector_anchors) >= 3:
            self.source_kind = SourceKind.VECTOR_WITH_TEXT
        elif len(drawings) >= 40 and not self.has_raster_images:
            self.source_kind = SourceKind.VECTOR_STROKED_NO_TEXT
        elif self.embedded_raster_dpi is not None and self.embedded_raster_dpi < 160.0:
            self.source_kind = SourceKind.LOW_RES_PDF_OR_SCAN
        else:
            self.source_kind = SourceKind.SCANNED_RASTER

    def _enrich_spans_with_stroked_symbols(
        self,
        anchors: List[VectorTextAnchor],
        drawings: List[Any],
    ) -> List[VectorTextAnchor]:
        """Detect small stroked circular diameter glyphs immediately left of numeric anchors."""
        small_circles: List[BBoxMM] = []
        for d in drawings:
            r = d.get("rect")
            if not r:
                continue
            rw = float(r.width) * PT_TO_MM
            rh = float(r.height) * PT_TO_MM
            if 1.2 <= rw <= 5.0 and 1.2 <= rh <= 5.0 and 0.65 <= (rw / max(rh, 1e-6)) <= 1.45:
                small_circles.append(
                    (float(r.x0) * PT_TO_MM, float(r.y0) * PT_TO_MM, float(r.x1) * PT_TO_MM, float(r.y1) * PT_TO_MM)
                )
        if not small_circles:
            return anchors
        for a in anchors:
            if not a.text or a.text[0] in ("Ø", "⌀", "R", "M") or not re.match(r"^\d+(?:\.\d+)?", a.text):
                continue
            cy_a = (a.y0_mm + a.y1_mm) * 0.5
            for cx0, cy0, cx1, cy1 in small_circles:
                cy_c = (cy0 + cy1) * 0.5
                if abs(cy_c - cy_a) <= 2.5 and 0.0 <= (a.x0_mm - cx1) <= 3.5:
                    a.text = f"Ø{a.text}"
                    a.x0_mm = min(a.x0_mm, cx0)
                    break
        return anchors

    def _estimate_skew_deg(self, gray: np.ndarray) -> float:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=120, minLineLength=max(40, gray.shape[1] // 8), maxLineGap=10)
        if lines is None:
            return 0.0
        angles: List[float] = []
        for ln in lines[:120]:
            x1, y1, x2, y2 = ln[0]
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(ang) <= 5.0:
                angles.append(ang)
            elif abs(abs(ang) - 90.0) <= 5.0:
                angles.append(ang - (90.0 if ang > 0 else -90.0))
        if not angles:
            return 0.0
        med = float(np.median(angles))
        return med if abs(med) >= 0.15 else 0.0

    def render_scout_grayscale(self, scout_dpi: int = 120) -> np.ndarray:
        """Render scout grayscale overview, boosting DPI up to 600 if min side < 320 px."""
        if self._pdfium_doc is not None:
            eff_dpi = float(scout_dpi)
            while min(self.width_mm, self.height_mm) * (eff_dpi / 25.4) < 320.0 and eff_dpi < 600.0:
                eff_dpi = min(600.0, eff_dpi * 1.5)
            page = self._pdfium_doc[self.page_index]
            pil_rgb = pil_to_white_bg_rgb(page.render(scale=eff_dpi / 72.0).to_pil())
            gray = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2GRAY)
        else:
            assert self._raster_img is not None
            target_w = max(320, int(round(self.width_mm * scout_dpi / 25.4)))
            target_h = max(320, int(round(self.height_mm * scout_dpi / 25.4)))
            gray = ensure_gray_2d(cv2.resize(self._raster_img, (target_w, target_h), interpolation=cv2.INTER_AREA))

        if self.source_kind in (SourceKind.SCANNED_RASTER, SourceKind.LOW_RES_PDF_OR_SCAN):
            self.skew_deg = self._estimate_skew_deg(gray)
        return gray

    def render_clip_mm(
        self,
        x0_mm: float,
        y0_mm: float,
        x1_mm: float,
        y1_mm: float,
        target_dpi: int,
        detail_upscale: bool = False,
    ) -> Tuple[np.ndarray, int, int, float]:
        """Render mm bounding box at target_dpi into 48px-aligned BGR -> (padded_bgr, valid_w, valid_h, px_per_mm)."""
        cx0 = max(0.0, min(self.width_mm, x0_mm))
        cy0 = max(0.0, min(self.height_mm, y0_mm))
        cx1 = max(cx0 + 1.0, min(self.width_mm, x1_mm))
        cy1 = max(cy0 + 1.0, min(self.height_mm, y1_mm))

        eff_dpi = float(target_dpi) * (1.35 if detail_upscale else 1.0)
        eff_dpi = min(1400.0, eff_dpi)
        px_per_mm = eff_dpi / 25.4

        if self._fitz_doc is not None:
            page = self._fitz_doc[self.page_index]
            clip_pt = fitz.Rect(cx0 / PT_TO_MM, cy0 / PT_TO_MM, cx1 / PT_TO_MM, cy1 / PT_TO_MM)
            mat = fitz.Matrix(eff_dpi / 72.0, eff_dpi / 72.0)
            pix = page.get_pixmap(matrix=mat, clip=clip_pt, alpha=False)
            raw_bgr = cv2.cvtColor(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n), cv2.COLOR_RGB2BGR)
        else:
            assert self._raster_img is not None
            rh, rw = self._raster_img.shape[:2]
            sx = rw / max(self.width_mm, 1e-6)
            sy = rh / max(self.height_mm, 1e-6)
            px0 = max(0, min(rw - 1, int(math.floor(cx0 * sx))))
            py0 = max(0, min(rh - 1, int(math.floor(cy0 * sy))))
            px1 = max(px0 + 1, min(rw, int(math.ceil(cx1 * sx))))
            py1 = max(py0 + 1, min(rh, int(math.ceil(cy1 * sy))))
            crop = self._raster_img[py0:py1, px0:px1]
            dst_w = max(8, int(round((cx1 - cx0) * px_per_mm)))
            dst_h = max(8, int(round((cy1 - cy0) * px_per_mm)))
            interp = cv2.INTER_CUBIC if dst_w > crop.shape[1] else cv2.INTER_AREA
            raw_bgr = cv2.resize(crop, (dst_w, dst_h), interpolation=interp)

        is_vec = self.source_kind in (SourceKind.VECTOR_WITH_TEXT, SourceKind.VECTOR_STROKED_NO_TEXT, SourceKind.NATIVE_DXF)
        cond_bgr = optimize_tile_saturation_contrast_sharpness(raw_bgr, is_vector_clean=is_vec)
        padded_bgr, valid_w, valid_h = pad_to_48_quantum(cond_bgr)
        actual_px_per_mm = valid_w / max(cx1 - cx0, 1e-6)
        return padded_bgr, valid_w, valid_h, actual_px_per_mm

    def anchors_in_box(self, x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> List[VectorTextAnchor]:
        out: List[VectorTextAnchor] = []
        for a in self.vector_anchors:
            cx = (a.x0_mm + a.x1_mm) * 0.5
            cy = (a.y0_mm + a.y1_mm) * 0.5
            if x0_mm <= cx <= x1_mm and y0_mm <= cy <= y1_mm:
                out.append(a)
        return out

    def leaders_crossing_box(self, x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> List[LeaderSegment]:
        out: List[LeaderSegment] = []
        for ld in self.leaders:
            if (x0_mm <= ld.p1_mm[0] <= x1_mm and y0_mm <= ld.p1_mm[1] <= y1_mm) or (
                x0_mm <= ld.p2_mm[0] <= x1_mm and y0_mm <= ld.p2_mm[1] <= y1_mm
            ):
                out.append(ld)
        return out

    def datum_zone_label(self, x_mm: float, y_mm: float) -> str:
        col_count = 8
        row_count = 6
        col = min(col_count, max(1, int((x_mm / max(self.width_mm, 1.0)) * col_count) + 1))
        row_idx = min(row_count - 1, max(0, int((y_mm / max(self.height_mm, 1.0)) * row_count)))
        row_lbl = chr(ord("A") + row_idx)
        return f"{row_lbl}{col}"

    def close(self) -> None:
        if self._fitz_doc is not None:
            self._fitz_doc.close()
            self._fitz_doc = None
        if self._pdfium_doc is not None:
            self._pdfium_doc.close()
            self._pdfium_doc = None


# ------------------------------------------------------------------
# Standard Stage 0 Pipeline Ingest Wrapper
# ------------------------------------------------------------------


def _save_preview(gray_img: Image.Image, preview_path: Path, max_dim: int) -> None:
    w, h = gray_img.size
    scale = min(1.0, max_dim / max(w, h))
    prev = gray_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR) if scale < 1.0 else gray_img
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    prev.save(preview_path, format="PNG", compress_level=1)


def _build_vector_entity(package_id: str, sheet_id: str, text: str, bbox: BBox, bbox_mm: BBoxMM) -> ExtractedEntity:
    etype = classify_text_entity(text)
    nom, up, lo = parse_dimension_values(text) if etype in (EntityType.DIMENSION, EntityType.GDT_FCF) else (None, None, None)
    symbols = extract_symbol_tokens(text)
    datum_refs = extract_datum_refs(text) if etype == EntityType.GDT_FCF else []
    return ExtractedEntity(
        entity_id=f"vec_{sheet_id}_{uuid.uuid4().hex[:10]}",
        package_id=package_id,
        sheet_id=sheet_id,
        entity_type=etype,
        raw_text=text.strip(),
        raw_symbol_tokens=symbols,
        nominal=nom,
        upper_tol=up,
        lower_tol=lo,
        datum_refs=datum_refs,
        global_bbox=bbox,
        bbox_mm=bbox_mm,
        confidence=0.98,
        extractor_tier=ExtractorTier.VECTOR,
    )


def ingest_package(
    input_dir: Path,
    package_id: str,
    cfg: PipelineConfig,
    page_spec: Optional[str] = None,
    event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[List[SheetRecord], List[ExtractedEntity]]:
    """Ingest folder/file of PDFs, DXFs, or raster scans into native grayscale PNGs + CAD vector anchors."""
    pkg_dir = cfg.workspace_path / package_id
    sheets_dir = pkg_dir / "sheets"
    previews_dir = pkg_dir / "previews"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    files = [input_dir] if input_dir.is_file() else sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported drawing files found in {input_dir}")

    all_sheets: List[SheetRecord] = []
    all_vectors: List[ExtractedEntity] = []
    next_sheet_num = 1
    dpi = cfg.ingest.native_dpi
    px_per_mm = dpi / 25.4

    for f_idx, fpath in enumerate(files, start=1):
        file_hash = _sha256_file(fpath)
        total_pages = get_document_page_count(fpath)
        selected_pages = parse_page_spec(page_spec, total_pages) if fpath.suffix.lower() in (".pdf", ".tif", ".tiff") else [1]

        for idx_in_sel, p_num_1based in enumerate(selected_pages, start=1):
            sheet_num = next_sheet_num + p_num_1based - 1
            sheet_id = f"sheet_{sheet_num:03d}"
            raster_path = sheets_dir / f"{sheet_id}.png"
            preview_path = previews_dir / f"{sheet_id}.png"

            if event_cb:
                event_cb({
                    "stage": "STAGE_0",
                    "message": f"Ingesting {fpath.name} page {p_num_1based}/{total_pages} ({idx_in_sel}/{len(selected_pages)} selected) @ {dpi} DPI...",
                    "current_file": fpath.name,
                    "current_sheet": idx_in_sel,
                    "total_sheets": len(selected_pages),
                    "step_current": idx_in_sel,
                    "step_total": len(selected_pages),
                })

            doc = DrawingDocument(fpath, page_index=p_num_1based - 1)
            try:
                if doc._pdfium_doc is not None:
                    pil_raw = doc._pdfium_doc[doc.page_index].render(scale=dpi / 72.0).to_pil()
                    if pil_raw.mode == "RGB":
                        gray_img = pil_raw.convert("L")
                    else:
                        gray_img = pil_to_white_bg_rgb(pil_raw).convert("L")
                else:
                    assert doc._raster_img is not None
                    gray_img = Image.fromarray(ensure_gray_2d(doc._raster_img), mode="L")

                w_px, h_px = gray_img.size
                gray_img.save(raster_path, format="PNG", compress_level=1)
                _save_preview(gray_img, preview_path, cfg.ingest.preview_max_dim)

                sx = w_px / max(doc.width_mm, 1e-6)
                sy = h_px / max(doc.height_mm, 1e-6)
                page_entities: List[ExtractedEntity] = []
                raw_texts: List[str] = []
                for anc in doc.vector_anchors:
                    raw_texts.append(anc.text)
                    bx = (
                        max(0, min(w_px - 1, int(round(anc.x0_mm * sx)))),
                        max(0, min(h_px - 1, int(round(anc.y0_mm * sy)))),
                        max(1, min(w_px, int(round(anc.x1_mm * sx)))),
                        max(1, min(h_px, int(round(anc.y1_mm * sy)))),
                    )
                    if bx[2] <= bx[0]:
                        bx = (bx[0], bx[1], min(w_px, bx[0] + 2), bx[3])
                    if bx[3] <= bx[1]:
                        bx = (bx[0], bx[1], bx[2], min(h_px, bx[1] + 2))
                    page_entities.append(
                        _build_vector_entity(
                            package_id, sheet_id, anc.text, bx, (anc.x0_mm, anc.y0_mm, anc.x1_mm, anc.y1_mm)
                        )
                    )

                part_no, revision = _extract_metadata_from_texts(raw_texts)
                all_sheets.append(
                    SheetRecord(
                        sheet_id=sheet_id,
                        package_id=package_id,
                        sheet_number=sheet_num,
                        source_path=str(fpath),
                        raster_path=str(raster_path),
                        preview_path=str(preview_path),
                        part_number=part_no,
                        revision=revision,
                        width_px=w_px,
                        height_px=h_px,
                        width_mm=round(doc.width_mm or (w_px / px_per_mm), 3),
                        height_mm=round(doc.height_mm or (h_px / px_per_mm), 3),
                        dpi=dpi,
                        sha256=file_hash,
                        has_raster_images=doc.has_raster_images,
                        vector_entity_count=len(page_entities),
                        source_kind=doc.source_kind.value,
                    )
                )
                all_vectors.extend(page_entities)
            finally:
                doc.close()

        next_sheet_num += total_pages

    return all_sheets, all_vectors
