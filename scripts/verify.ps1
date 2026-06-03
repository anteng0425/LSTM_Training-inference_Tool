$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

Set-Location $Root

function Invoke-Check {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Label,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command
    )
    Write-Host "Running $Label..." -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment is missing. Running bootstrap with dev dependencies..." -ForegroundColor Yellow
    & (Join-Path $Root "bootstrap.ps1")
    if ($LASTEXITCODE -ne 0) {
        throw "bootstrap failed with exit code $LASTEXITCODE"
    }
}

Invoke-Check "ruff" { & $VenvPython -m ruff check . }
Invoke-Check "mypy" { & $VenvPython -m mypy src }
Invoke-Check "pytest" { & $VenvPython -m pytest -q }

Write-Host "Verification passed." -ForegroundColor Green
