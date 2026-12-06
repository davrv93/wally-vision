# Reportes de experimentos

Artefactos generados por ejecuciones reales (no hay datos de relleno):

- `benchmark/summary.json` — resumen agregado, split calibración/evaluación, cachés, entorno.
- `benchmark/benchmark.json` — resumen + todas las filas por escena/ejecución.
- `benchmark/benchmark.csv` — tabla plana para hojas de cálculo.
- `benchmark/scenes/` — 16 escenas sintéticas con PNG, JSON nativo, COCO y YOLO.
- `ablations/ablations.json` — siete configuraciones y sus deltas.
- `ablations/ablations.csv` — tabla plana.
- `ablations/scenes/` — escenas compartidas por todas las ablaciones.

El informe que interpreta estos datos está en [`docs/INFORME.md`](../docs/INFORME.md).

Regeneración:

```bash
backend/.venv/bin/python scripts/run_benchmark.py \
  --engines exhaustive appearance geometry bioinspired \
  --counts 100 500 1000 3000 --seeds 1101 2202 3303 4404 \
  --width 960 --height 600 --threshold 0.4 --out reports/benchmark

backend/.venv/bin/python scripts/run_ablations.py \
  --counts 100 500 1000 --seeds 401 503 --out reports/ablations
```

Nota: las mediciones dependen del hardware y de la carga del sistema. Compara latencias dentro de la misma
ejecución; no mezcles números de sesiones distintas sin declararlo.
