param(
    [switch]$NoDev
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

function Invoke-Python312 {
    param([string[]]$PythonArgs)

    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 @PythonArgs
        return
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python @PythonArgs
        return
    }

    throw "Python 3.12 was not found. Install Python 3.12 and retry."
}

Set-Location $Root

Write-Host "Checking Python 3.12..." -ForegroundColor Cyan
Invoke-Python312 @("-c", "import sys; assert sys.version_info[:2] == (3, 12), sys.version; print(sys.executable)")

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating .venv with Python 3.12..." -ForegroundColor Cyan
    Invoke-Python312 @("-m", "venv", ".venv")
}
else {
    Write-Host "Using existing .venv." -ForegroundColor Cyan
}

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip

$InstallTarget = if ($NoDev) { "." } else { ".[dev]" }
Write-Host "Installing project dependencies: $InstallTarget" -ForegroundColor Cyan
& $VenvPython -m pip install -e $InstallTarget

Write-Host "Verifying core imports..." -ForegroundColor Cyan
& $VenvPython -c "import torch, textual, optuna, pandas, sklearn; print('bootstrap ok')"

Write-Host ""
Write-Host "Environment is ready." -ForegroundColor Green
Write-Host "Launch with: .\run.ps1"
