param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Launcher = Join-Path $Root ".venv\Scripts\lstm-tui.exe"

Set-Location $Root
$Host.UI.RawUI.WindowTitle = "LSTM TUI Platform"

if (-not (Test-Path $VenvPython) -or -not (Test-Path $Launcher)) {
    Write-Host "Virtual environment or launcher is missing. Bootstrapping first..." -ForegroundColor Yellow
    & (Join-Path $Root "bootstrap.ps1") -NoDev
}

Write-Host "Starting LSTM TUI Platform..." -ForegroundColor Cyan
& $Launcher @AppArgs
