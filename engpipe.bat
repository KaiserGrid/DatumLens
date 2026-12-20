@echo off
setlocal
call "%~dp0scripts\portable_env.bat"
"%ENGPIPE_ROOT%.venv\Scripts\python.exe" -m engpipe.cli %*
exit /b %ERRORLEVEL%
