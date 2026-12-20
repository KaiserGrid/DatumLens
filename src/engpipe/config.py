"""Unified Configuration, Density Presets, Win32 Memory Guards & Portable Paths."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple
from urllib.parse import urlparse

import requests
import yaml
from pydantic import BaseModel, Field

PATCH_SIZE = 16
POOLING_KERNEL = 3
QUANTUM_PX = 48
SCHEMA_VERSION = "3.0_as9100d_hitl_eval"
CACHE_EPOCH = "v3_5_as9100d_fcf_enum_spatial"
PROMPT_CACHE_TAG = "PV2"

GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"

VALID_SOFT_TOKEN_BUDGETS = (70, 140, 280, 560, 1120)
VALID_PROVIDERS = ("llama_cpp_local", "ollama", "vllm", "llama_cpp", "gemini")
InferenceProvider = Literal["llama_cpp_local", "ollama", "vllm", "llama_cpp", "gemini"]

DENSITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "stage1_dpi": 300,
        "stage2_dpi": 600,
        "stage3_dpi": 900,
        "tb_dpi": 450,
        "min_ink": 0.0012,
        "sub_thresh": 0.36,
        "micro_cnt": 8,
        "max_s3": 24,
        "max_arb": 12,
    },
    "high_detail": {
        "stage1_dpi": 450,
        "stage2_dpi": 900,
        "stage3_dpi": 1200,
        "tb_dpi": 600,
        "min_ink": 0.0010,
        "sub_thresh": 0.22,
        "micro_cnt": 4,
        "max_s3": 40,
        "max_arb": 16,
    },
    "ultra_detail": {
        "stage1_dpi": 600,
        "stage2_dpi": 1000,
        "stage3_dpi": 1200,
        "tb_dpi": 650,
        "min_ink": 0.0008,
        "sub_thresh": 0.14,
        "micro_cnt": 2,
        "max_s3": 56,
        "max_arb": 20,
    },
    "ultra_precise": {
        "stage1_dpi": 720,
        "stage2_dpi": 1100,
        "stage3_dpi": 1200,
        "tb_dpi": 750,
        "min_ink": 0.0005,
        "sub_thresh": 0.08,
        "micro_cnt": 1,
        "max_s3": 80,
        "max_arb": 28,
    },
}


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def check_windows_commit_headroom_mb() -> Tuple[int, int]:
    """Return (avail_commit_mb, avail_phys_mb) via Win32 GlobalMemoryStatusEx (or psutil fallback)."""
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return (
                    int(st.ullAvailPageFile // (1024 * 1024)),
                    int(st.ullAvailPhys // (1024 * 1024)),
                )
        except Exception:
            pass
    import psutil

    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    return int((vm.available + sw.free) // (1024 * 1024)), int(vm.available // (1024 * 1024))


def guard_commit_headroom(is_local: bool = True) -> None:
    """Abort before spawning heavy local inference if commit headroom drops below safe threshold."""
    avail_commit_mb, avail_phys_mb = check_windows_commit_headroom_mb()
    min_mb = 1200 if is_local else 800
    if avail_commit_mb < min_mb:
        raise MemoryError(
            f"Low Windows virtual commit headroom ({avail_commit_mb} MB available, "
            f"{avail_phys_mb} MB physical; need >= {min_mb} MB)."
        )


def is_cloud_synced_path(path: Path) -> bool:
    """Detect OneDrive/SharePoint/Dropbox/Google Drive folders that hazard SQLite WAL locks."""
    low = str(path.resolve()).lower()
    return any(k in low for k in ("onedrive", "sharepoint", "dropbox", "google drive"))


def safe_win32_unlink(path: Path) -> None:
    """Tolerate transient Windows file locks with gc + read-only flag clear + 6x retry."""
    if not path.exists():
        return
    for _ in range(6):
        try:
            os.chmod(path, stat.S_IWRITE)
            path.unlink()
            return
        except OSError:
            gc.collect()
            time.sleep(0.15)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def safe_win32_rmtree(path: Path) -> None:
    """Tolerate transient Windows directory locks with gc + writeable flags + 6x retry."""
    if not path.exists():
        return

    def _onerr(func, p, _exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    for _ in range(6):
        try:
            shutil.rmtree(path, onerror=_onerr)
            return
        except OSError:
            gc.collect()
            time.sleep(0.15)
    shutil.rmtree(path, ignore_errors=True)


def parse_semver(ver_str: str) -> Tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", ver_str or "")[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def normalize_provider(raw: Optional[str]) -> InferenceProvider:
    val = (raw or "llama_cpp_local").strip().lower().replace("-", "_")
    if val in ("llama_cpp_local", "local", "bundled"):
        return "llama_cpp_local"
    if val in ("llama_cpp", "llamacpp", "llama_server"):
        return "llama_cpp"
    if val in ("ollama", "vllm", "gemini"):
        return val  # type: ignore[return-value]
    return "llama_cpp_local"


def is_loopback_url(url: str) -> bool:
    if not url:
        return True
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "")


def canonical_endpoint_queue_key(provider: str, base_url: str, api_key: Optional[str] = None) -> str:
    """Canonical queue lane key so identical servers share 1 FIFO lane while distinct endpoints run parallel."""
    prov = normalize_provider(provider)
    if prov == "llama_cpp_local":
        return "llama_cpp_local://bundled"
    if prov == "gemini":
        key_hash = hashlib.sha256((api_key or "none").encode("utf-8")).hexdigest()[:8]
        return f"gemini://googleapis/{key_hash}"
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = (parsed.hostname or "localhost").lower()
    if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        host = "loopback"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return f"{prov}://{host}:{port}{path}"


def resolve_portable_root(start: Optional[Path] = None) -> Path:
    """Locate the portable project root containing config/pipeline.yaml or pyproject.toml."""
    for env_var in ("ENGPIPE_ROOT", "ENG_TILER_ROOT"):
        env_root = os.environ.get(env_var)
        if env_root:
            return Path(env_root).resolve()

    cur = (start or Path(__file__).resolve()).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / "config" / "pipeline.yaml").exists() or (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()


find_project_root = resolve_portable_root


class PathsConfig(BaseModel):
    workspace_dir: str = "workspace"
    data_dir: str = "data"
    models_dir: str = "models"
    bin_dir: str = "bin"
    gbnf_grammar: str = "config/gbnf/engineering_entity.gbnf"
    database_name: str = "checkpoints/tiler.sqlite3"


class IngestConfig(BaseModel):
    native_dpi: int = 350
    scout_dpi: int = 120
    preview_max_dim: int = 2400
    broken_char_ratio_threshold: float = 0.08
    min_vector_text_len: int = 1


class TilingConfig(BaseModel):
    density: str = "high_detail"
    coarse_size_px: int = 1536
    fine_size_px: int = 768
    overlap_ratio: float = 0.20
    blank_ink_threshold: float = 0.0010
    blank_edge_threshold: float = 0.001
    dense_ink_threshold: float = 0.12
    dense_edge_threshold: float = 0.08
    edge_pad_ratio: float = 0.20
    structural_min_area_ratio: float = 0.004
    structural_max_area_ratio: float = 0.45


class RouterConfig(BaseModel):
    backend: str = "llama_server"
    mode: str = "balanced"  # "fast" | "balanced" | "full_neural"
    thumbnail_max_dim: int = 448
    model_path: str = "models/lfm-d1/d1-2B-Q8_0.gguf"
    mmproj_path: str = "models/lfm-d1/mmproj-d1-2B-Q8_0.gguf"
    llama_server_bin: str = "bin/llama.cpp/llama-server.exe"
    port: int = 18081
    ctx_size: int = 4096
    batch_size: int = 4096
    ubatch_size: int = 4096
    threads: int = 0
    confidence_threshold: float = 0.60
    startup_timeout_s: int = 90
    request_timeout_s: int = 90


class OCRConfig(BaseModel):
    backend: str = "indra_ocr"
    model_dir: str = "models/indra-ocr"
    threads: int = 4
    escalate_conf_threshold: float = 0.75
    symbol_escalate_conf_threshold: float = 0.90
    escalation_pad_px: int = 24


class VLMAdapterModelConfig(BaseModel):
    model_path: str
    mmproj_path: str


class VLMConfig(BaseModel):
    provider: InferenceProvider = "llama_cpp_local"
    active_adapter: str = "lfm3vl"
    base_url: str = "http://127.0.0.1:11434"
    remote_model: str = "tasl-ims-gemma4-26b-16k:latest"
    api_key: Optional[str] = None
    llama_server_bin: str = "bin/llama.cpp/llama-server.exe"
    port: int = 18082
    ctx_size: int = 8192
    threads: int = 0
    max_tokens: int = 1536
    soft_tokens: Optional[int] = None
    temperature: float = 0.1
    top_k: int = 50
    top_p: float = 1.0
    repeat_penalty: float = 1.0
    disable_thinking: bool = True
    startup_timeout_s: int = 120
    request_timeout_s: int = 300
    adapters: Dict[str, VLMAdapterModelConfig] = Field(
        default_factory=lambda: {
            "lfm3vl": VLMAdapterModelConfig(
                model_path="models/LFM3-VL-2B/LFM3-VL-2B-QAD-Q4_0.gguf",
                mmproj_path="models/LFM3-VL-2B/mmproj-LFM3-VL-2B-F16.gguf",
            ),
            "gemma4": VLMAdapterModelConfig(
                model_path="models/gemma-4-e2b/gemma-4-E2B-it-Q4_0.gguf",
                mmproj_path="models/gemma-4-e2b/mmproj-gemma-4-E2B-it-Q8_0.gguf",
            ),
        }
    )


class FusionConfig(BaseModel):
    iou_merge_threshold: float = 0.45


class RelationsConfig(BaseModel):
    gdt_dim_max_dist_px: int = 120
    datum_feature_max_dist_px: int = 180


class RuntimeConfig(BaseModel):
    ram_ceiling_gb: float = 20.0
    offline_mode: bool = True
    max_parallel_endpoints: int = 4
    cpu_physical_threads: int = Field(default_factory=lambda: max(4, (os.cpu_count() or 8) // 2))
    ollama_num_ctx: int = 4096


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8080


class PipelineConfig(BaseModel):
    project_root: Path = Field(default_factory=resolve_portable_root)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    relations: RelationsConfig = Field(default_factory=RelationsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    web: WebConfig = Field(default_factory=WebConfig)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    @property
    def workspace_path(self) -> Path:
        return self.resolve_path(self.paths.workspace_dir)

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.paths.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / self.paths.database_name

    @property
    def gbnf_path(self) -> Path:
        return self.resolve_path(self.paths.gbnf_grammar)

    @property
    def density_preset(self) -> Dict[str, Any]:
        key = (self.tiling.density or "high_detail").lower()
        return dict(DENSITY_PRESETS.get(key, DENSITY_PRESETS["high_detail"]))

    def detect_max_soft_tokens(self, force_budget: Optional[int] = None) -> int:
        if force_budget in VALID_SOFT_TOKEN_BUDGETS:
            return int(force_budget)
        if self.vlm.soft_tokens in VALID_SOFT_TOKEN_BUDGETS:
            return int(self.vlm.soft_tokens)
        env_tok = os.environ.get("ENG_TILER_SOFT_TOKENS") or os.environ.get("OLLAMA_SOFT_TOKENS")
        if env_tok and env_tok.isdigit() and int(env_tok) in VALID_SOFT_TOKEN_BUDGETS:
            return int(env_tok)
        if self.vlm.provider == "llama_cpp_local":
            return 280
        if self.vlm.provider == "ollama":
            try:
                r = requests.get(f"{self.vlm.base_url.rstrip('/')}/api/version", timeout=3.0)
                if r.status_code == 200:
                    ver = parse_semver(r.json().get("version", "0.0.0"))
                    if ver >= (0, 34, 1) and not is_loopback_url(self.vlm.base_url):
                        return 1120
            except Exception:
                pass
            return 280 if is_loopback_url(self.vlm.base_url) else 1120
        return 1120

    def tile_geometry_for_budget(self, max_tokens: int) -> Tuple[int, int, int]:
        """Return (tile_w_px, tile_h_px, overlap_px) aligned to 48-px quantum for soft token budget."""
        d = (self.tiling.density or "high_detail").lower()
        if max_tokens >= 1120:
            if d == "ultra_precise":
                return (960, 960, 240)
            if d == "standard":
                return (1536, 1536, 240)
            return (1152, 1152, 240)
        if max_tokens >= 560:
            if d == "ultra_precise":
                return (864, 864, 192)
            return (1056, 1056, 192)
        return (768, 768, 144)

    @classmethod
    def from_env(cls, base_cfg: Optional["PipelineConfig"] = None) -> "PipelineConfig":
        cfg = base_cfg.model_copy(deep=True) if base_cfg else cls()
        if os.environ.get("ENG_TILER_PROVIDER"):
            cfg.vlm.provider = normalize_provider(os.environ["ENG_TILER_PROVIDER"])
        if os.environ.get("ENG_TILER_DENSITY") in DENSITY_PRESETS:
            cfg.tiling.density = os.environ["ENG_TILER_DENSITY"]
        if os.environ.get("OLLAMA_BASE_URL"):
            cfg.vlm.base_url = os.environ["OLLAMA_BASE_URL"]
        if os.environ.get("OLLAMA_MODEL"):
            cfg.vlm.remote_model = os.environ["OLLAMA_MODEL"]
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("ENG_TILER_API_KEY"):
            cfg.vlm.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("ENG_TILER_API_KEY")
        if os.environ.get("ENG_TILER_MAX_PARALLEL_ENDPOINTS"):
            try:
                val = int(os.environ["ENG_TILER_MAX_PARALLEL_ENDPOINTS"])
                cfg.runtime.max_parallel_endpoints = max(1, min(16, val))
            except ValueError:
                pass
        return cfg


def load_config(config_path: Optional[str | Path] = None) -> PipelineConfig:
    """Load pipeline configuration from YAML + environment overrides."""
    root = resolve_portable_root()
    cfg_file = Path(config_path).resolve() if config_path else (root / "config" / "pipeline.yaml")
    data: Dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    return PipelineConfig.from_env(PipelineConfig(project_root=root, **data))
