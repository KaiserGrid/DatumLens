@echo off
set "ENGPIPE_ROOT=%~dp0..\"
for %%I in ("%ENGPIPE_ROOT%") do set "ENGPIPE_ROOT=%%~fI\"

set "UV_PYTHON_INSTALL_DIR=%ENGPIPE_ROOT%runtime\python"
set "UV_CACHE_DIR=%ENGPIPE_ROOT%runtime\uv-cache"
set "UV_LINK_MODE=copy"
set "UV_PYTHON_DOWNLOADS=never"
set "UV_OFFLINE=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "INDRA_OCR_MODEL_DIR=%ENGPIPE_ROOT%models\indra-ocr"
set "PYTHONPATH=%ENGPIPE_ROOT%src"
set "PATH=%ENGPIPE_ROOT%bin;%ENGPIPE_ROOT%bin\llama.cpp;%ENGPIPE_ROOT%.venv\Scripts;%PATH%"

"%ENGPIPE_ROOT%.venv\Scripts\python.exe" -c "import engpipe, flask, indra_ocr, pymupdf, cv2, rapidfuzz" >nul 2>&1
if errorlevel 1 (
    echo [engpipe] Relocating portable Python environment offline via uv...
    pushd "%ENGPIPE_ROOT%"
    "%ENGPIPE_ROOT%bin\uv.exe" venv --clear --relocatable --link-mode copy --python 3.11 --offline --no-python-downloads .venv
    "%ENGPIPE_ROOT%bin\uv.exe" sync --offline --no-python-downloads --link-mode copy --no-editable
    popd
)
