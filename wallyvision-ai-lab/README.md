# WallyVision AI Lab

Laboratorio científico local para investigar **búsqueda visual zero-shot**: localizar un objeto a partir de una
imagen de referencia, sin entrenar un modelo específico, y comparar cinco estrategias reales con métricas
reproducibles.

> **Hipótesis del proyecto, no asumida como cierta:** una estrategia de atención selectiva + Quadtree + cola de
> prioridad + inhibición de retorno puede reducir latencia y coste computacional sin degradar demasiado la precisión.
> El laboratorio incluye las ablaciones necesarias para refutarla o matizarla, y conserva los resultados negativos.

![Laboratorio](docs/screenshots/lab.png)

## Qué incluye

| Área | Implementación |
|---|---|
| Frontend | React 18 + Vite + TypeScript, Canvas/SVG, Three.js, GSAP, Web Worker de preprocesado |
| Backend | FastAPI + OpenCV + NumPy + Pillow + SQLite; ONNX Runtime opcional |
| Motores | A exhaustive multiescala · B atención cromática/textura · C SIFT/ORB+RANSAC · D DINOv2 opcional · E WallyVision bioinspirado |
| Escenas | Generador Python/OpenCV para benchmarks + generador Three.js/Canvas interactivo |
| Evaluación | Precision, recall, F1, IoU, AP, latencias median/p95/std, RAM, regiones, píxeles, comparaciones, FP/FN, split calibración/evaluación, caché fría/caliente |
| Ablaciones | `all`, `no_color`, `no_texture`, `no_embeddings`, `no_quadtree`, `no_ior`, `no_exploration` |
| Entregables | JSON/COCO/YOLO, CSV/JSON de benchmark, informes, pruebas, Docker Compose, scripts |

El modo clásico es **offline** una vez instaladas las dependencias. DINOv2 Small es el único modelo opcional
(~88 MB), se descarga una vez y el motor D informa `unavailable` si no está presente (nunca inventa resultados).

## Inicio rápido

Requisitos: Python 3.10+, Node.js 18+ y FFmpeg no es necesario.

```bash
cd wallyvision-ai-lab
./scripts/install.sh
./scripts/run_dev.sh
# Abrir http://127.0.0.1:5173
```

En Windows:

```powershell
.\scripts\install.ps1
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --port 8000
# en otra terminal:
cd frontend; npm run dev
```

Modo producción local (un solo servidor en el puerto 8000):

```bash
./scripts/run.sh
# http://127.0.0.1:8000  ·  API docs en /docs
```

Si el entorno virtual es nuevo y no existe `backend/data/samples`, regenera las muestras:

```bash
backend/.venv/bin/python scripts/generate_dataset.py
```

### Modelo opcional DINOv2

```bash
backend/.venv/bin/python scripts/download_models.py
# Comprobar:
curl -s http://127.0.0.1:8000/api/models
```

El modelo se descarga desde el repositorio verificado `onnx-community/dinov2-small` (Hugging Face) y se sirve
desde `models/dinov2-small.onnx`. La app clásica sigue funcionando sin él.

## Arquitectura

```text
┌────────────────────────────────────────────────────────────────────────┐
│ React + Vite + TypeScript                                              │
│  Laboratorio · Escenarios Three.js · Benchmark · Ablaciones · Juego   │
│  Canvas/SVG overlay · GSAP playback · Web Worker (decode/thumbnail)   │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ REST JSON + multipart (localhost)
┌──────────────────────────────▼─────────────────────────────────────────┐
│ FastAPI (backend/app)                                                  │
│  /api/assets   validación de imágenes y almacenamiento normalizado     │
│  /api/search   5 motores reales + ROI + cancelación cooperativa        │
│  /api/benchmarks · /api/ablations · /api/jobs (hilos + progreso)       │
│  SQLite: experimentos y ejecuciones · CSV/JSON                         │
│  OpenCV · NumPy · Pillow · scikit-free features · ONNX opcional       │
└────────────────────────────────────────────────────────────────────────┘
```

Estructura de carpetas:

```text
backend/
  app/
    engines/        # A–E, cada uno devuelve trazas y métricas propias
    features.py     # color, LBP, HOG, forma, ORB, similitudes
    embeddings.py   # DINOv2 Small ONNX + caché LRU
    synthetic.py    # escenas reproducibles con ground truth
    benchmark.py    # benchmark, AP, splits, CSV/JSON
    search_service.py
    main.py
  tests/
frontend/
  src/components/   # Laboratorio, Escenarios, Benchmark, Ablaciones, Juego, Ciencia
  src/three/        # generador procedural Three.js + etiquetas
  src/workers/      # Web Worker de preprocesado
scripts/
docs/
reports/
```

## Los cinco motores

| Motor | Idea | Verificación | Estado |
|---|---|---|---|
| **A · Exhaustiva** | Sliding window multiescala, NCC (`TM_CCOEFF_NORMED`), stride configurable, NMS | correlación normalizada | baseline clásico |
| **B · Apariencia** | HSV/LAB, histogramas, Bhattacharyya, LBP, HOG, bordes, mapa espacial | NCC + descriptores de color/textura/forma | clásico offline |
| **C · Geometría** | SIFT por defecto, ORB opcional, KNN, ratio de Lowe, homografía RANSAC, validación de convexidad/escala/aspecto | inliers geométricos | clásico offline |
| **D · Embeddings** | Propuestas baratas por color/bordes y DINOv2 Small ONNX; coseno | coseno + caché LRU | opcional |
| **E · WallyVision** | Memoria visual, periferia de baja resolución, Quadtree, mapa de prioridad, max-heap, IOR, ε-greedy, fovea por apariencia, verificación progresiva | NCC local + descriptores + umbral mínimo de ambos | hipótesis del laboratorio |

Ningún score es una probabilidad calibrada. Coseno, NCC, Bhattacharyya y similitud combinada se reportan como
**similitudes** con su definición matemática en [docs/MATEMATICAS.md](docs/MATEMATICAS.md).

### Motor E en una frase

Primero calcula una memoria visual de la referencia y un mapa de atención barato; luego construye una cola de
regiones Quadtree ordenada por

```text
P(r) = Σ_i ŵ_i f_i(r) − ŵ_v V(r)
```

con redistribución de pesos cuando falta una característica, exploración ε, inhibición de retorno, reserva de
regiones descartadas y verificación local progresiva. La parada puede ser por aceptación confiable, agotamiento
de presupuesto de regiones, agotamiento de tiempo, cola vacía o cancelación del usuario. Siempre existe el estado
explícito `OBJETO NO ENCONTRADO`.

## Interfaz

- **Laboratorio:** carga de escena/referencia, ROI dibujable, selección múltiple de motores, sliders de pesos y
  parámetros, comparación sobre la misma escena, overlay de calor/regiones/ventanas/top-K/keypoints, timeline GSAP
  con modo automático, paso a paso, pausa, reanudación y velocidad.
- **Escenarios:** escenas Three.js con 100–3000 distractores, semilla reproducible, oclusión, rotación,
  iluminación, escala, ruido, desenfoque, similares, escenas sin objetivo; exporta PNG + JSON/COCO/YOLO.
- **Benchmark:** protocolo con semillas, densidades, repeticiones, caché fría/caliente, escenas sin objetivo y
  split calibración/evaluación; tabla de métricas, barras y exportación.
- **Ablaciones:** siete configuraciones sobre las mismas escenas, con delta frente a `all` y latencias.
- **Gamificación:** humano vs. máquina, batalla de algoritmos y desafío de pesos con puntuaciones derivadas de
  tiempo/IoU/latencia reales.
- **Ciencia:** separación explícita entre literatura y decisiones de diseño, fórmulas y limitaciones.

## Benchmark reproducible

```bash
# Benchmark real (genera escenas, ejecuta motores y escribe CSV/JSON)
backend/.venv/bin/python scripts/run_benchmark.py \
  --engines exhaustive appearance geometry bioinspired \
  --counts 100 500 1000 3000 \
  --seeds 1101 2202 3303 4404 \
  --width 960 --height 600 --threshold 0.4 \
  --out reports/benchmark --label "Benchmark oficial v1"

# Ablaciones
backend/.venv/bin/python scripts/run_ablations.py \
  --counts 100 500 1000 --seeds 401 503 --out reports/ablations
```

El protocolo detallado y los resultados medidos están en [docs/INFORME.md](docs/INFORME.md). Los resultados de
este repositorio son válidos para sus escenas sintéticas y su protocolo; no son una ley general de visión.

## API (resumen)

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/health` | estado, motores, DINOv2, SQLite, límites |
| POST | `/api/assets` | subir imagen validada (`kind=scene|target`) |
| GET | `/api/assets/{id}/image` | servir PNG normalizado |
| GET | `/api/samples` | pares de demostración con escena y referencia |
| POST | `/api/search` | búsqueda individual; devuelve trazas y métricas |
| POST | `/api/search/cancel` | cancelación cooperativa por `run_id` |
| POST | `/api/search/compare` | comparación de motores sobre la misma entrada |
| POST | `/api/benchmarks` | iniciar job de benchmark |
| POST | `/api/ablations` | iniciar job de ablaciones |
| GET | `/api/jobs/{id}` | estado, progreso y resumen |
| POST | `/api/jobs/{id}/cancel` | cancelar job |
| GET | `/api/jobs/{id}/export/csv|json` | descargar resultados |
| POST | `/api/synthetic` | escena + ground truth del generador Python |
| GET | `/api/experiments` | historial persistido en SQLite |

Documentación interactiva: `http://127.0.0.1:8000/docs`.

## Seguridad y límites

- Validación estricta de formato, dimensiones y peso máximo (16 MB, 40 MP, formatos PNG/JPEG/WebP).
- Pillow `verify()` antes de decodificar; `Image.MAX_IMAGE_PIXELS` limita bombas de descompresión.
- Se re-encodea todo lo subido a PNG limpio; no se sirven archivos originales ni rutas del usuario.
- CORS restringido a orígenes localhost; cabeceras `nosniff`, `DENY`, `no-referrer`.
- No se ejecuta contenido de archivos subidos.
- Los motores nunca reciben etiquetas reales; solo el evaluador/benchmark las usa.
- Errores devuelven un error real, nunca datos ficticios.

Ver [backend/tests](backend/tests) y ejecuta:

```bash
cd backend && .venv/bin/python -m pytest -q
cd ../frontend && npm run build
```

## Docker Compose

Requiere Docker Engine en marcha:

```bash
docker compose build
docker compose up
# UI: http://127.0.0.1:8080 · API: http://127.0.0.1:8000
```

El volumen `wally_data` conserva escenas/experimentos SQLite y `wally_models` el modelo opcional. El frontend
nginx proxyfica `/api` al backend.

## Documentación

- [Matemáticas y algoritmos](docs/MATEMATICAS.md)
- [Guía de experimentación para estudiantes](docs/EXPERIMENTOS.md)
- [Informe de resultados reales](docs/INFORME.md)
- [Referencias científicas y separación evidencia/hipótesis](docs/REFERENCIAS.md)

## Limitaciones conocidas

1. El benchmark es sintético; el generador controla color, fondo y oclusión. No demuestra rendimiento en fotografía
   real ni en ilustraciones de ¿Dónde está Wally? originales.
2. Los scores de los motores tienen escalas distintas; el umbral compartido por la UI no equivale a una probabilidad.
   El benchmark puede calibrarse por motor en trabajos futuros.
3. A (template matching) es sensible a rotación y cambios de iluminación; C falla en objetos lisos o con pocos
   keypoints. El motor E también se degrada en escenas muy densas y con oclusión severa.
4. La semántica DINOv2 es opcional y de CPU; latencias altas en comparación con los motores clásicos.
5. `mAP` se reporta como `null`/`N/A` porque el protocolo actual tiene una sola clase de objetivo.
6. Las animaciones son playback de eventos registrados; nunca alteran las métricas de latencia.

## Referencias principales

- Zhang, M., Feng, J., Ma, K. T., Lim, J. H., Zhao, Q. & Kreiman, G. *Finding any Waldo with zero-shot invariant
  and efficient visual search.* Nature Communications 9, 3730 (2018). https://doi.org/10.1038/s41467-018-06217-x
- Wolfe, J. M. *Guided Search 6.0: An updated model of visual search.* Attention, Perception, & Psychophysics (2021).
- Akyon, F. C. et al. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* arXiv:2202.06934.
- Rublee, E. et al. *ORB: An efficient alternative to SIFT or SURF.* ICCV 2011.
- Lowe, D. G. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV 2004.
- Oquab, M. et al. *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193.
