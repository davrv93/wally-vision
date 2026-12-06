#!/usr/bin/env bash
# WallyVision AI Lab — instalación local (macOS / Linux)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

echo "==> Comprobando Python 3.10+"
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Se requiere Python 3.10 o superior")
print(f"Python {sys.version.split()[0]}")
PY

echo "==> Creando entorno virtual del backend"
if command -v uv >/dev/null 2>&1; then
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv-cache}"
  uv venv --python 3.12 backend/.venv 2>/dev/null || uv venv backend/.venv
  uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
else
  "$PYTHON_BIN" -m venv backend/.venv
  backend/.venv/bin/python -m pip install --upgrade pip
  backend/.venv/bin/pip install -r backend/requirements.txt
fi

echo "==> Muestras sintéticas de demostración"
backend/.venv/bin/python scripts/generate_dataset.py

echo "==> Dependencias del frontend"
cd frontend
npm install --no-audit --no-fund
cd ..

echo
echo "Instalado."
echo "  Desarrollo: ./scripts/run_dev.sh    → http://127.0.0.1:5173"
echo "  Producción local: ./scripts/run.sh  → http://127.0.0.1:8000"
echo "  API docs: http://127.0.0.1:8000/docs"
echo "  Modelo DINOv2 opcional: backend/.venv/bin/python scripts/download_models.py"
