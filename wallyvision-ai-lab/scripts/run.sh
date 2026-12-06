#!/usr/bin/env bash
# Compila el frontend y sirve todo desde FastAPI en http://127.0.0.1:8000
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ ! -x backend/.venv/bin/uvicorn ]; then
  echo "Falta backend/.venv. Ejecuta ./scripts/install.sh" >&2
  exit 1
fi
if [ ! -d frontend/node_modules ]; then
  (cd frontend && npm install --no-audit --no-fund)
fi
(cd frontend && npm run build)
cd backend
exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
