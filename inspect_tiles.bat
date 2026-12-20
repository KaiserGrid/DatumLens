@echo off
setlocal
call "%~dp0scripts\portable_env.bat"
if errorlevel 1 exit /b 1
"%ENGPIPE_ROOT%.venv\Scripts\python.exe" "%~dp0inspect_tiles_and_views.py" %*
exit /b %ERRORLEVEL%
