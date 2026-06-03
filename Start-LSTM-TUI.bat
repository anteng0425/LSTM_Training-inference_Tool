@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "RUN_SCRIPT=%SCRIPT_DIR%run.ps1"

where wt.exe >nul 2>nul
if %ERRORLEVEL%==0 (
  wt.exe --size 206,48 new-tab --title "LSTM TUI Platform" powershell.exe -NoProfile -ExecutionPolicy Bypass -NoExit -File "%RUN_SCRIPT%" -ConsoleColumns 206 -ConsoleRows 48
  exit /b %ERRORLEVEL%
)

start "LSTM TUI Platform" powershell.exe -NoProfile -ExecutionPolicy Bypass -NoExit -File "%RUN_SCRIPT%" -ConsoleColumns 206 -ConsoleRows 48
