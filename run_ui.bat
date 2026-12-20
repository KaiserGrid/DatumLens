@echo off
setlocal
call "%~dp0scripts\portable_env.bat"
echo [engpipe] Starting Liquid Glass Viewfinder at http://127.0.0.1:8080 ...
"%ENGPIPE_ROOT%.venv\Scripts\python.exe" -m engpipe.cli serve %*
exit /b %ERRORLEVEL%
