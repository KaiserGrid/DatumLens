@echo off
setlocal
call "%~dp0scripts\portable_env.bat"
if errorlevel 1 exit /b 1
"%ENGPIPE_ROOT%.venv\Scripts\python.exe" -c "import platform; from engpipe.config import check_windows_commit_headroom_mb, load_config, SCHEMA_VERSION, CACHE_EPOCH; cfg=load_config(); c, p = check_windows_commit_headroom_mb(); print(f'EngPipe {SCHEMA_VERSION} ({CACHE_EPOCH}) | {platform.platform()}'); print(f'Commit free: {c} MB | Physical free: {p} MB | Max soft tokens: {cfg.detect_max_soft_tokens()} | Density: {cfg.tiling.density}')"
exit /b %ERRORLEVEL%
