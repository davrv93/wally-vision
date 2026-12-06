#!/usr/bin/env bash
# Arranca FastAPI (8000) y Vite (5173) y los detiene juntos.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ ! -x backend/.venv/bin/uvicorn ]; then
  echo "Falta backend/.venv. Ejecuta ./scripts/install.sh" >&2
  exit 1
fi
cleanup() {
  trap - INT TERM EXIT
  kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true
  wait "$BACK_PID" "$FRONT_PID" 2>/dev/null || true
}
trap cleanup INT TERM EXIT
(
  cd backend
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
) &
BACK_PID=$!
(
  cd frontend
  npm run dev -- --host 127.0.0.1
) &
FRONT_PID=$!
echo "Backend: http://127.0.0.1:8000/docs"
echo "Frontend: http://127.0.0.1:5173"
wait
