"""Unified Pydantic v2 Data Contracts combining engpipe & ENG-TILER AS9100D Schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

BBox = Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates
BBoxMM = Tuple[float, float, float, float]


class TilingMode(str, Enum):
    STRUCTURAL_ROI = "STRUCTURAL_ROI"
    ADAPTIVE_COARSE = "ADAPTIVE_COARSE"
    ADAPTIVE_FINE = "ADAPTIVE_FINE"
    PROPOSAL_CROP = "PROPOSAL_CROP"
    MICRO_RECOVERY = "MICRO_RECOVERY"


class TileStage(str, Enum):
    STAGE0_TITLE_TABLE = "STAGE0_TITLE_TABLE"
    STAGE1P_PROPOSAL_CROP = "STAGE1P_PROPOSAL_CROP"
    STAGE1_MACRO_GRID = "STAGE1_MACRO_GRID"
    STAGE2_ADAPTIVE_QUAD = "STAGE2_ADAPTIVE_QUAD"
    STAGE3A_SEAM_MICRO_RECOVERY = "STAGE3A_SEAM_MICRO_RECOVERY"
    STAGE3B_CONFLICT_ARBITRATOR = "STAGE3B_CONFLICT_ARBITRATOR"


class RouteLabel(str, Enum):
    DROPPED_BLANK = "DROPPED_BLANK"
    VECTOR_COVERED = "VECTOR_COVERED"
    TEXT_SIMPLE = "TEXT_SIMPLE"
    SYMBOL_DENSE = "SYMBOL_DENSE"
    MIXED_COMPLEX = "MIXED_COMPLEX"
    EDGE_CLIPPED = "EDGE_CLIPPED"


class ExtractorTier(str, Enum):
    VECTOR = "VECTOR"
    LFM_3VL = "LFM_3VL"
    REMOTE_VLM = "REMOTE_VLM"
    INDRA_OCR = "INDRA_OCR"
    HITL_HUMAN = "HITL_HUMAN"


class EntityType(str, Enum):
    GDT_FCF = "GD&T"
    DIMENSION = "DIMENSION"
    DATUM = "DATUM"
    NOTE = "NOTE"
    BOM_ROW = "BOM_ROW"
    BALLOON = "BALLOON"
    TITLE_FIELD = "TITLE_FIELD"
    VIEW_LABEL = "VIEW_LABEL"
    SECTION_LINE = "SECTION_LINE"
    SURFACE_FINISH = "SURFACE_FINISH"
    WELD_SYMBOL = "WELD_SYMBOL"
    THREAD_CALLOUT = "THREAD_CALLOUT"
    CHAMFER_FILLET = "CHAMFER_FILLET"
    TAG_CALLOUT = "TAG_CALLOUT"


EntityCategory = Literal[
    "dimension",
    "gdt_frame",
    "datum",
    "existing_balloon",
    "note",
    "surface_finish",
    "weld_symbol",
    "thread_callout",
    "chamfer_fillet",
    "tag_callout",
    "table_row",
]

GDTSymbolName = Literal[
    "position",
    "perpendicularity",
    "parallelism",
    "angularity",
    "flatness",
    "straightness",
    "circularity",
    "cylindricity",
    "concentricity",
    "symmetry",
    "profile_of_surface",
    "profile_of_line",
    "circular_runout",
    "total_runout",
    "unknown",
]

GDT_ENUM_TO_UNICODE: Dict[str, str] = {
    "position": "⌖",
    "perpendicularity": "⊥",
    "parallelism": "∥",
    "angularity": "∠",
    "flatness": "⏥",
    "straightness": "⏤",
    "circularity": "○",
    "cylindricity": "⌭",
    "concentricity": "◎",
    "symmetry": "⌯",
    "profile_of_surface": "⌓",
    "profile_of_line": "⌒",
    "circular_runout": "↗",
    "total_runout": "⌰",
}

MaterialModifier = Literal["none", "MMC", "LMC", "RFS"]
ZoneShape = Literal["none", "diameter", "spherical_diameter"]


class ViewType(str, Enum):
    ORTHOGRAPHIC = "ORTHOGRAPHIC"
    SECTION = "SECTION"
    DETAIL = "DETAIL"
    AUXILIARY = "AUXILIARY"
    ISOMETRIC = "ISOMETRIC"


class RelationType(str, Enum):
    GDT_TO_DATUM = "GDT_TO_DATUM"
    GDT_TO_DIMENSION = "GDT_TO_DIMENSION"
    DATUM_TO_FEATURE = "DATUM_TO_FEATURE"
    VIEW_PARENT_CHILD = "VIEW_PARENT_CHILD"
    BALLOON_TO_BOM = "BALLOON_TO_BOM"
    NOTE_TO_FEATURE = "NOTE_TO_FEATURE"
    R1_DATUM_PRECEDENCE = "R1_DATUM_PRECEDENCE"
    R1_ORPHAN_DATUM_REF = "R1_ORPHAN_DATUM_REF"
    R2_VIEW_DETAIL_HIERARCHY = "R2_VIEW_DETAIL_HIERARCHY"
    R2_CROSS_SHEET_VIEW_HIERARCHY = "R2_CROSS_SHEET_VIEW_HIERARCHY"
    R2_UNRESOLVED_VIEW_CALLOUT = "R2_UNRESOLVED_VIEW_CALLOUT"
    R2_EXPLICIT_SHEET_POINTER = "R2_EXPLICIT_SHEET_POINTER"
    R3_FEATURE_TO_FCF_STACK = "R3_FEATURE_TO_FCF_STACK"
    R4_CROSS_SHEET_TOL_CONFLICT = "R4_CROSS_SHEET_TOL_CONFLICT"
    R4_CROSS_SHEET_SHARED_DIAMETER = "R4_CROSS_SHEET_SHARED_DIAMETER"
    R5_CROSS_SHEET_FLAG_NOTE = "R5_CROSS_SHEET_FLAG_NOTE"
    R5_NOTE_TO_FEATURE_GOVERNANCE = "R5_NOTE_TO_FEATURE_GOVERNANCE"


# ------------------------------------------------------------------
# ENG-TILER Micro-Crop, Context & Wire Contracts
# ------------------------------------------------------------------


class FCFDatumRef(BaseModel):
    letter: str
    modifier: MaterialModifier = "none"


class FCFTier(BaseModel):
    symbol: GDTSymbolName = "unknown"
    zone_shape: ZoneShape = "none"
    tolerance_value: str = ""
    tolerance_modifier: MaterialModifier = "none"
    datums: List[FCFDatumRef] = Field(default_factory=list)


class FCFVerificationResponse(BaseModel):
    is_valid_fcf: bool = True
    tiers: List[FCFTier] = Field(default_factory=list)
    notes: str = ""

    def primary_symbol_unicode(self) -> str:
        if not self.tiers:
            return ""
        return GDT_ENUM_TO_UNICODE.get(self.tiers[0].symbol, "")

    def primary_datums(self) -> List[str]:
        if not self.tiers:
            return []
        return [d.letter.upper() for d in self.tiers[0].datums if d.letter]

    def to_canonical_text(self) -> str:
        if not self.tiers:
            return ""
        mod_map = {"MMC": "Ⓜ", "LMC": "Ⓛ", "RFS": "Ⓢ", "none": ""}
        tier_strs: List[str] = []
        for t in self.tiers:
            sym = GDT_ENUM_TO_UNICODE.get(t.symbol, "")
            shape = "SØ" if t.zone_shape == "spherical_diameter" else ("Ø" if t.zone_shape == "diameter" else "")
            tmod = mod_map.get(t.tolerance_modifier, "")
            cells = [sym, f"{shape}{t.tolerance_value}{tmod}".strip()]
            for d in t.datums:
                d_str = f"{d.letter.upper()}{mod_map.get(d.modifier, '')}"
                cells.append(d_str)
            tier_strs.append("|" + "|".join(c for c in cells if c) + "|")
        return " / ".join(tier_strs)


class CalloutRecoveryResponse(BaseModel):
    recovered_text: str = ""
    category: EntityCategory = "dimension"
    confidence: float = 0.85


class SheetGlobalContext(BaseModel):
    part_number: str = ""
    drawing_number: str = ""
    revision: str = ""
    units: str = "mm"
    general_tolerance_standard: str = ""
    material: str = ""
    finish: str = ""
    scale: str = ""
    projection: str = ""
    title: str = ""
    inherited_context_fields: List[str] = Field(default_factory=list)


class CompactWireEntity(BaseModel):
    text: str
    category: EntityCategory = "dimension"
    ymin: Optional[float] = None
    xmin: Optional[float] = None
    ymax: Optional[float] = None
    xmax: Optional[float] = None
    box: Optional[List[float]] = None
    confidence: float = 0.85

    def normalized_box(self) -> Tuple[float, float, float, float]:
        if all(v is not None for v in (self.xmin, self.ymin, self.xmax, self.ymax)):
            return (float(self.xmin), float(self.ymin), float(self.xmax), float(self.ymax))  # type: ignore[arg-type]
        if self.box and len(self.box) >= 4:
            return (float(self.box[1]), float(self.box[0]), float(self.box[3]), float(self.box[2]))
        return (0.0, 0.0, 1000.0, 1000.0)


class CompactTileResponse(BaseModel):
    entities: List[CompactWireEntity] = Field(default_factory=list)
    raw_text: str = ""
    needs_quad_split: bool = False
    was_salvaged: bool = False


# ------------------------------------------------------------------
# Core Pipeline Contracts
# ------------------------------------------------------------------


class SheetRecord(BaseModel):
    sheet_id: str
    package_id: str
    sheet_number: int
    source_path: str
    raster_path: str
    preview_path: str
    part_number: Optional[str] = None
    revision: Optional[str] = None
    width_px: int
    height_px: int
    width_mm: float = 0.0
    height_mm: float = 0.0
    dpi: int = 350
    sha256: str
    has_raster_images: bool = False
    vector_entity_count: int = 0
    source_kind: str = "SCANNED_RASTER"


class TileRecord(BaseModel):
    package_id: str
    sheet_id: str
    tile_id: str
    tiling_mode: TilingMode
    tile_stage: TileStage = TileStage.STAGE1_MACRO_GRID
    tile_size_px: int
    native_dpi: int = 350
    global_bbox: BBox
    bbox_mm: Optional[BBoxMM] = None
    ink_density: float
    edge_density: float
    complexity_score: float = 0.0
    rotate_90_cw: bool = False
    guard_margin_mm: float = 3.0
    detail_upscale: bool = False
    route_label: Optional[RouteLabel] = None
    route_confidence: float = 1.0
    is_padded_recrop: bool = False
    parent_tile_id: Optional[str] = None
    processed_ok: bool = False
    crop_path: str = ""


class ViewRegion(BaseModel):
    view_id: str
    package_id: str
    sheet_id: str
    view_name: str
    view_type: ViewType
    scale: Optional[str] = None
    global_bbox: BBox
    bbox_mm: Optional[BBoxMM] = None
    parent_view_id: Optional[str] = None
    engineering_purpose: str = ""


class ExtractedEntity(BaseModel):
    entity_id: str
    package_id: str
    sheet_id: str
    view_id: Optional[str] = None
    tile_id: Optional[str] = None
    entity_type: EntityType
    raw_text: str
    raw_symbol_tokens: List[str] = Field(default_factory=list)
    nominal: Optional[float] = None
    upper_tol: Optional[float] = None
    lower_tol: Optional[float] = None
    datum_refs: List[str] = Field(default_factory=list)
    global_bbox: BBox
    bbox_mm: Optional[BBoxMM] = None
    dist_to_tile_edge_px: int = 9999
    ink_pixel_count: int = 0
    is_seam_clipped: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    extractor_tier: ExtractorTier
    tiling_mode: Optional[TilingMode] = None
    engineering_meaning: str = ""
    needs_hitl: bool = False
    audit_notes: List[str] = Field(default_factory=list)


class EntityRelation(BaseModel):
    relation_id: str
    package_id: str
    relation_type: RelationType
    source_entity_id: str
    source_sheet_id: str
    target_entity_id: str
    target_sheet_id: str
    is_cross_page: bool = False
    role_label: str = ""
    engineering_meaning: str
    confidence: float = Field(ge=0.0, le=1.0)


class ViewRelationRecord(BaseModel):
    source_view_id: str
    target_view_id: str
    source_sheet: int
    target_sheet: int
    relation_type: str
    callout_label: str = ""
    is_cross_page: bool = False


class AuditFlag(BaseModel):
    flag_id: str
    package_id: str
    sheet_id: Optional[str] = None
    entity_id: Optional[str] = None
    rule_code: str
    severity: str
    message: str
    resolved: bool = False


class PhaseMetrics(BaseModel):
    phase: str
    wall_time_s: float
    peak_rss_mb: float
    notes: str = ""


# ------------------------------------------------------------------
# REST API & Endpoint Queue Contracts
# ------------------------------------------------------------------


class ProviderEndpointCreate(BaseModel):
    label: str
    provider: str
    base_url: str
    api_key: Optional[str] = None


class ProviderEndpointRecord(BaseModel):
    endpoint_id: str
    label: str
    provider: str
    base_url: str
    has_api_key: bool = False
    created_at: str = ""


class ProbeRequest(BaseModel):
    provider: str = "llama_cpp_local"
    base_url: str = ""
    api_key: Optional[str] = None
    endpoint_id: Optional[str] = None


class ProbeResponse(BaseModel):
    ok: bool
    provider: str
    base_url: str
    models: List[str] = Field(default_factory=list)
    soft_tokens_recommended: int = 280
    detail: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "3.5.0"
    schema_version: str = "3.0_as9100d_hitl_eval"
    cache_epoch: str = "v3_5_as9100d_fcf_enum_spatial"
    avail_commit_mb: int = 0
    avail_phys_mb: int = 0
    offline_mode: bool = True


class JobSummary(BaseModel):
    job_id: str
    package_id: str = ""
    filename: str
    provider: str
    model_name: str
    queue_key: str
    page_spec: str = "all"
    is_multipage: bool = False
    completed_pages: int = 0
    total_pages: int = 0
    status: str
    current_phase: str = ""
    completed_tiles: int = 0
    total_tiles: int = 0
    entity_count: int = 0
    relation_count: int = 0
    queue_position: int = 0
    error_message: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


class EndpointQueueLaneStatus(BaseModel):
    queue_key: str
    running_job_id: Optional[str] = None
    queued_job_ids: List[str] = Field(default_factory=list)


class QueueOverviewResponse(BaseModel):
    max_parallel_endpoints: int
    active_lanes: int
    lanes: List[EndpointQueueLaneStatus] = Field(default_factory=list)
