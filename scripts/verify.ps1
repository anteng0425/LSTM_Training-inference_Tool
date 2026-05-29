$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

Set-Location $Root

if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment is missing. Running bootstrap with dev dependencies..." -ForegroundColor Yellow
    & (Join-Path $Root "bootstrap.ps1")
}

Write-Host "Running ruff..." -ForegroundColor Cyan
& $VenvPython -m ruff check .

Write-Host "Running mypy..." -ForegroundColor Cyan
& $VenvPython -m mypy src

Write-Host "Running pytest..." -ForegroundColor Cyan
& $VenvPython -m pytest -q

Write-Host "Verification passed." -ForegroundColor Green
