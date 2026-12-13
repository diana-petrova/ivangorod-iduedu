param(
    [switch]$WithOsm
)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python environment not found: $python. Create .venv and install requirements.txt."
}

Write-Host "=== 1/4. Inventory ===" -ForegroundColor Cyan
& $python (Join-Path $PSScriptRoot "src\inventory.py")

Write-Host "=== 2/4. Gap report ===" -ForegroundColor Cyan
if ($WithOsm) {
    & $python (Join-Path $PSScriptRoot "src\gap_report.py") --with-osm
} else {
    & $python (Join-Path $PSScriptRoot "src\gap_report.py")
}

Write-Host "=== 3/4. Graph ===" -ForegroundColor Cyan
& $python (Join-Path $PSScriptRoot "src\build_graph.py")

Write-Host "=== 4/4. Accessibility ===" -ForegroundColor Cyan
& $python (Join-Path $PSScriptRoot "src\accessibility.py")

Write-Host "Done. Reports are in the output folder." -ForegroundColor Green
