param(
    [int]$ConsoleColumns = 206,
    [int]$ConsoleRows = 48,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Launcher = Join-Path $Root ".venv\Scripts\lstm-tui.exe"

Set-Location $Root
$Host.UI.RawUI.WindowTitle = "LSTM TUI Platform"

function Set-MinimumConsoleSize {
    param(
        [int]$Columns,
        [int]$Rows
    )

    try {
        $rawUi = $Host.UI.RawUI
        $max = $rawUi.MaxPhysicalWindowSize
        $targetColumns = [Math]::Min($Columns, $max.Width)
        $targetRows = [Math]::Min($Rows, $max.Height)

        if ($rawUi.BufferSize.Width -lt $targetColumns -or $rawUi.BufferSize.Height -lt $targetRows) {
            $rawUi.BufferSize = New-Object System.Management.Automation.Host.Size (
                [Math]::Max($rawUi.BufferSize.Width, $targetColumns),
                [Math]::Max($rawUi.BufferSize.Height, $targetRows)
            )
        }

        if ($rawUi.WindowSize.Width -lt $targetColumns -or $rawUi.WindowSize.Height -lt $targetRows) {
            $rawUi.WindowSize = New-Object System.Management.Automation.Host.Size (
                [Math]::Max($rawUi.WindowSize.Width, $targetColumns),
                [Math]::Max($rawUi.WindowSize.Height, $targetRows)
            )
        }
    }
    catch {
        Write-Host "Console resize is not supported by this terminal; continuing with the current window size." -ForegroundColor DarkYellow
    }
}

Set-MinimumConsoleSize -Columns $ConsoleColumns -Rows $ConsoleRows

if (-not (Test-Path $VenvPython) -or -not (Test-Path $Launcher)) {
    Write-Host "Virtual environment or launcher is missing. Bootstrapping first..." -ForegroundColor Yellow
    & (Join-Path $Root "bootstrap.ps1") -NoDev
}

Write-Host "Starting LSTM TUI Platform..." -ForegroundColor Cyan
& $Launcher @AppArgs
