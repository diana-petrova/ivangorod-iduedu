param(
    [switch]$SkipGraphs,
    [switch]$SkipObjectNat
)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python environment not found: $python. Create .venv and install requirements.txt."
}

function Run-Step([string]$title, [string]$script, [string[]]$arguments = @()) {
    Write-Host "=== $title ===" -ForegroundColor Cyan
    & $python (Join-Path $PSScriptRoot $script) @arguments
}

Run-Step "1/9. Подготовка базового сценария и предложения" "src\prepare_scenarios.py"
Run-Step "2/9. Фильтрация GTFS" "src\gtfs_utils.py"

if (-not $SkipGraphs) {
    Run-Step "3/9. Построение графов" "src\build_networks.py"
} else {
    Write-Host "=== 3/9. Построение графов: пропущено ===" -ForegroundColor Yellow
}

Run-Step "4/9. Сети для дашборда" "src\export_dashboard_networks.py"
Run-Step "5/9. Доступность зданий и матрицы" "src\compute_accessibility.py" @("--all")
Run-Step "6/9. Доступность от центроидов кварталов" "src\compute_block_access.py" @("--all")

if (-not $SkipObjectNat) {
    Run-Step "7/9. ObjectNat: покрытие и изохроны" "src\compute_objectnat.py"
} else {
    Write-Host "=== 7/9. ObjectNat: пропущено ===" -ForegroundColor Yellow
}

Run-Step "8/9. Dashboard-метрики" "src\build_metrics.py"
Run-Step "9/9. Сравнение и карты" "src\compare_scenarios.py"

Write-Host "Готово. Смотрите output/comparison/comparison.md и dashboard.html." -ForegroundColor Green
