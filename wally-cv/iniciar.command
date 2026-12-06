#!/bin/bash
# Doble clic para abrir el buscador de Wally en el navegador.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Falta el entorno virtual. Crea uno con:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi
rm -f salidas/url.txt
(
  for _ in $(seq 1 60); do
    if [ -f salidas/url.txt ]; then
      open "$(cat salidas/url.txt)"
      exit 0
    fi
    sleep 0.25
  done
) &
.venv/bin/python app.py
