# One-shot pipeline: download -> explore -> train -> evaluate.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"

Write-Host "== 1/4 downloading HAM10000 ==" -ForegroundColor Cyan
python -m src.download

Write-Host "== 2/4 exploratory figures ==" -ForegroundColor Cyan
python -m src.explore

Write-Host "== 3/4 training ==" -ForegroundColor Cyan
python -m src.train

Write-Host "== 4/4 evaluating best checkpoint ==" -ForegroundColor Cyan
python -m src.evaluate --checkpoint outputs/best.pt --split test

Write-Host "done. see outputs/" -ForegroundColor Green
