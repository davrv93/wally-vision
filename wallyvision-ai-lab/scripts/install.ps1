$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> Entorno Python"
if (-not (Test-Path "backend/.venv")) {
  python -m venv backend/.venv
}
backend/.venv/Scripts/python.exe -m pip install --upgrade pip
backend/.venv/Scripts/python.exe -m pip install -r backend/requirements.txt

Write-Host "==> Muestras"
backend/.venv/Scripts/python.exe scripts/generate_dataset.py

Write-Host "==> Frontend"
Set-Location frontend
npm install --no-audit --no-fund
Set-Location ..

Write-Host ""
Write-Host "Instalado."
Write-Host "Desarrollo: backend/.venv/Scripts/uvicorn.exe app.main:app --app-dir backend --reload"
Write-Host "            cd frontend; npm run dev"
Write-Host "Modelo DINOv2 opcional: backend/.venv/Scripts/python.exe scripts/download_models.py"
