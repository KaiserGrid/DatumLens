<div align="center">

# 📐 DatumLens

**Air-Gapped, Multi-Stage Engineering Drawing Extraction, GD&T Relation Graph & AS9100D Inspection Suite**

*Native CAD Vector Ingestion • 48px-Quantum Hybrid Tiling • Multi-Backend VLM Inference • Liquid Glass HITL Viewfinder*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Offline Ready](https://img.shields.io/badge/Air--Gapped-100%25%20Offline-10b981)](#portable-air-gapped-design)
[![AS9100D / AS9102](https://img.shields.io/badge/Quality-AS9100D%20%7C%20AS9102-a855f7)](#as9100d--manufacturing-deliverables)
[![Author](https://img.shields.io/badge/Author-Rokala%20Krishna-0ea5e9)](#author)

</div>

---

## ✨ What Is DatumLens?

**DatumLens** turns complex multipage mechanical engineering drawings (PDF, DXF, TIFF, PNG, JPG) into structured, auditable, inspection-ready data — running **100% locally on CPU** with zero cloud dependency, or optionally routing to Ollama, vLLM, or Gemini endpoints.

It combines deterministic CAD vector geometry, hatch-free adaptive tiling, fast CPU OCR, grammar-constrained Vision Language Models (VLMs), SQLite WAL persistence, cross-sheet GD&T semantic graphs, and an interactive **Apple Liquid Glass** web viewfinder with sub-50ms Human-in-the-Loop (HITL) verification.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["Stage 0<br/>Vector + Raster Ingest<br/>(PDF / DXF / TIFF / PNG)"] --> B["Stage 1<br/>48px Hybrid Tiling<br/>& Hatch Suppression"]
    B --> C["Stage 2<br/>448px LFM D1 Router<br/>& +20% Edge Recovery"]
    C --> D["Stage 3A<br/>indra-ocr<br/>(0° & 90° CPU)"]
    C --> E["Stage 3B<br/>VLM Extraction<br/>(llama.cpp / Ollama / vLLM / Gemini)"]
    D --> F["Stage 4<br/>Ink Gate, Un-Rotation<br/>& RapidFuzz Fusion"]
    E --> F
    F --> G["Stage 4B<br/>Semantic Graph<br/>(R1–R5 & ASME Y14.5)"]
    G --> H["Stage 5<br/>SQLite WAL Audit<br/>(6 Integrity Rules)"]
    H --> I["Stage 6<br/>AS9100D Exports &<br/>Liquid Glass Viewfinder"]
```

---

## 🚀 Key Capabilities

- **Multi-Format CAD & Scan Ingest** — Native vector text, FCF frames, datum boxes, ruled title-block cells, and 2-segment leader stitching via `PyMuPDF`, `ezdxf`, and `pypdfium2`.
- **48px-Quantum Adaptive Hybrid Tiling** — `HybridEngineeringTiler` with white right/bottom padding aligned to vision patch quanta, scout-scale cross-hatch suppression, `+90° CW` vertical text rotation, and `VECTOR_COVERED` tile bypass.
- **Triage Routing & Boundary Recovery** — Fast `fast` / `balanced` / `full_neural` modes using 448px `LFM D1` thumbnails, in-memory heuristic pre-gating, and automatic `+20%` padded re-crops on clipped callouts.
- **Multi-Backend VLM Engine** — Works offline with bundled `llama.cpp` GGUF models (`LFM3-VL-2B`, `Gemma 4 E2B`, `LFM D1`) with GBNF constraints, or remotely with **Ollama**, **vLLM**, and **Gemini** failover — plus prompt-echo filtering and truncated-JSON salvage.
- **Physical Integrity & Fusion** — Hard ink-density / whitespace rejection gate, transposed-coordinate recovery, inverse `+90° CW` sheet-mm projection, double-dot cleanup (`Ø.4.8 → Ø4.8`), and `rapidfuzz` deduplication.
- **Cross-Page Relational Intelligence** — Maps `M-001..M-NNN` master balloons and `R1..R5` links (datum precedence, cross-sheet section/detail hierarchy, feature-to-FCF stack, shared-diameter tolerance conflicts, and flag notes) with virtual-condition math.
- **SQLite WAL Persistence & Queue Control** — Crash-resilient checkpointing, resume-from-cache, Win32 commit-memory headroom guards, and per-endpoint FIFO `EndpointQueueDispatcher` (`max_parallel_endpoints=4`) with live job cancellation.
- **Liquid Glass Viewfinder & Sub-50ms HITL** — Interactive SVG pan/zoom overlay, inline entity crop previews, `Reject / Suppress`, `Renumber 1..N`, package quality `Eval`, and in-place DOM/SVG patching with lazy artifact regeneration.
- **Unlisted Admin Vault (`/ui/admin`)** — Protected by PBKDF2-HMAC-SHA256 (`260,000` iterations), 5-attempt/30s lockout, signed HMAC cookies, `Cache-Control: no-store`, `X-Robots-Tag: noindex, nofollow`, and loopback-only initial setup.

---

## 📦 AS9100D & Manufacturing Deliverables

| Deliverable | Endpoint / File | Description |
| :--- | :--- | :--- |
| **Audit Workbook (8 sheets)** | `/package/<id>/export/excel` | Summary, Dimensions, GD&T FCFs, Datums, Views Hierarchy, Relations Graph, BOM Reconciled, Audit Flags & HITL |
| **AS9100D FAI Package (11 sheets)** | `/api/v1/packages/<id>/fai_package.xlsx` | Appends `AS9100D_Verification` (live `=IF(...)` formulas), `GD&T_Master_Matrix`, and `AS9100D_Routing` |
| **Ballooned Drawing Pack** | `/api/v1/packages/<id>/ballooned.pdf` | Overlay PDF & PNGs with locked sequential balloon numbering |
| **AS9102 Form 3 CSV** | `/api/v1/packages/<id>/as9102_form3.csv` | First Article Inspection characteristic table with metrology equipment recommendations |
| **CMM Inspection Program CSV** | `/api/v1/packages/<id>/cmm_program.csv` | Datum-referenced nominal/tolerance export for coordinate measuring machines |
| **Consolidated HTML Report** | `/api/v1/packages/<id>/consolidated_report.html` | Self-contained engineering summary report |

---

## ⚡ Quick Start

### 1. Environment Setup (from source)
DatumLens uses [`uv`](https://docs.astral.sh/uv/) and Python 3.11:

```powershell
# Install dependencies into .venv
uv sync

# Run the test suite
uv run pytest -v
```

### 2. Optional Local Models (Air-Gapped Bundle)
For offline CPU inference, place `llama.cpp` under `bin/llama.cpp/` and download model weights into `models/`:

```powershell
python scripts/download_models.py
```

*(Binaries, model weights, `.venv/`, `runtime/`, `workspace/`, and `data/` are intentionally excluded from Git via `.gitignore`.)*

### 3. Windows Launchers

| Launcher | Purpose |
| :--- | :--- |
| `run_ui.bat` | Start the Liquid Glass Flask Viewfinder (`waitress`) at `http://127.0.0.1:8080` |
| `engpipe.bat <cmd>` | Run CLI commands (`ingest`, `run`, `multipage`, `audit`, `export`, `eval`, `serve`, `benchmark`) |
| `run_multipage.bat <input> <pkg_id>` | Execute multipage AS9100D workflow (`--pages`, `--mode`, `--density`, `--rebuild-only`) |
| `run_eval.bat <pkg_id>` | Compute intrinsic or ground-truth extraction accuracy metrics |
| `inspect_tiles.bat <drawing.pdf>` | Zero-LLM visual inspector for planned tiles & view regions |
| `sysinfo.bat` | Check schema version, cache epoch, RAM/commit headroom, and active density |
| `run_tests.bat` | Execute the offline `pytest` verification suite |

### 4. Example CLI Usage

```powershell
# Multipage balanced run on specific sheets
run_multipage.bat drawings\assembly.pdf pkg_demo --pages 1-3,5 --mode balanced --density high_detail

# Evaluate extraction quality
run_eval.bat pkg_demo

# Diagnose or clear stalled SQLite WAL jobs
python fix_report_error.py --clear-stalled
```

---

## 🌐 Key REST API Routes

- `GET /api/v1/health` — Service health and runtime status
- `GET /api/v1/queues` — Per-endpoint FIFO queue lane snapshot
- `GET|POST /api/v1/probe` — Live probe for local `llama.cpp`, Ollama, vLLM, or Gemini
- `GET|POST /api/v1/endpoints` — Register/list inference endpoints (API keys masked)
- `GET /api/v1/packages/<id>/crop?sheet=<s>&bbox=x1,y1,x2,y2` — Padded PNG crop preview
- `POST /api/v1/packages/<id>/finalize_balloons` — Lock sequential balloon numbering `1..N`
- `POST /api/v1/packages/<id>/rebuild_mfg` — Rebuild manufacturing deliverables without re-running VLM/OCR
- `POST /api/v1/packages/<id>/evaluate` — Run intrinsic / ground-truth quality evaluation
- `POST /api/entity/<entity_id>/hitl` — Sub-50ms HITL override (sets `artifacts_dirty=True`)
- `POST /api/jobs/<job_id>/cancel` — Request clean cancellation of an active job

---

## 🗂️ Project Structure

```text
DatumLens/
├── config/
│   ├── pipeline.yaml             # Pipeline, routing, VLM & density configuration
│   └── gbnf/                     # Grammar constraints for llama.cpp
├── src/engpipe/
│   ├── stage0_ingest.py          # Multi-format vector/raster ingest & 48px padding
│   ├── stage1_tiling.py          # HybridEngineeringTiler & hatch suppression
│   ├── stage2_router.py          # 448px LFM D1 triage & edge recovery
│   ├── stage3a_ocr.py            # Dual-orientation indra-ocr CPU engine
│   ├── stage3b_vlm.py            # VLM extraction adapters
│   ├── stage4_fusion.py          # Ink gate, un-rotation & rapidfuzz fusion
│   ├── stage4b_relations.py      # Semantic graph (R1–R5) & virtual condition
│   ├── stage5_audit.py           # SQLite package audit rules
│   ├── stage6_export.py          # 8/11-sheet Excel & JSON exporters
│   ├── inference_backends.py     # Unified llama.cpp / Ollama / vLLM / Gemini engine
│   ├── manufacturing.py          # AS9100D routing, balloons, AS9102 & CMM CSVs
│   ├── checkpoint_store.py       # SQLite WAL store & PBKDF2 Admin Vault
│   ├── orchestrator.py           # Queue dispatcher & RAM-bounded runner
│   ├── evaluator.py              # Intrinsic & ground-truth evaluation
│   └── web/                      # Liquid Glass Flask UI, JS & API routes
├── scripts/                      # Model downloaders & portable env bootstrap
├── benchmarks/                   # VLM A/B benchmark harness
├── tests/                        # Unit, integration, E2E & security test suite
├── inspect_tiles_and_views.py    # Zero-LLM visual tile inspector
├── fix_report_error.py           # SQLite WAL diagnostic & recovery utility
└── *.bat                         # Windows launchers
```

---

## Portable Air-Gapped Design

The Python import package remains `engpipe` for backward compatibility. When `bin/`, `models/`, and `runtime/` are populated locally, the entire folder can be zipped and copied to an offline Windows x64 machine without requiring internet access, system Python, or global `uv`.

---

## Author

**Rokala Krishna**

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
