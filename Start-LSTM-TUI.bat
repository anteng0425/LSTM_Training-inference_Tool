@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "RUN_SCRIPT=%SCRIPT_DIR%run.ps1"

where wt.exe >nul 2>nul
if %ERRORLEVEL%==0 (
  wt.exe --size 120,34 new-tab --title "LSTM TUI Platform" powershell.exe -NoProfile -ExecutionPolicy Bypass -NoExit -File "%RUN_SCRIPT%"
  exit /b %ERRORLEVEL%
)

start "LSTM TUI Platform" powershell.exe -NoProfile -ExecutionPolicy Bypass -NoExit -File "%RUN_SCRIPT%"
