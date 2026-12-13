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

Run-Step "1/8. Подготовка базового сценария и предложения" "src\prepare_scenarios.py"
Run-Step "2/8. Фильтрация GTFS" "src\gtfs_utils.py"

if (-not $SkipGraphs) {
    Run-Step "3/8. Построение графов" "src\build_networks.py"
} else {
    Write-Host "=== 3/8. Построение графов: пропущено ===" -ForegroundColor Yellow
}

Run-Step "4/8. Доступность зданий и матрицы" "src\compute_accessibility.py" @("--all")
Run-Step "5/8. Доступность от центроидов кварталов" "src\compute_block_access.py" @("--all")

if (-not $SkipObjectNat) {
    Run-Step "6/8. ObjectNat: покрытие и изохроны" "src\compute_objectnat.py"
} else {
    Write-Host "=== 6/8. ObjectNat: пропущено ===" -ForegroundColor Yellow
}

Run-Step "7/8. Dashboard-метрики" "src\build_metrics.py"
Run-Step "8/8. Сравнение и карты" "src\compare_scenarios.py"

Write-Host "Готово. Смотрите output/comparison/comparison.md и dashboard.html." -ForegroundColor Green
