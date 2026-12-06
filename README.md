# Wally Vision

Dos laboratorios de visión por computador de JMD Learning para encontrar un personaje en una escena llena de gente.
Son para estudiar y experimentar: abre el código, cámbialo y mide qué pasa.

| Carpeta | Qué es | Stack |
|---|---|---|
| [`wally-cv/`](wally-cv/) | Detector clásico con OpenCV: propone candidatos por color y forma, los refina y los verifica. App web y línea de comandos. | Python 3.12, OpenCV |
| [`wallyvision-ai-lab/`](wallyvision-ai-lab/) | Laboratorio de búsqueda visual zero-shot: cinco estrategias comparadas con métricas reproducibles, incluida una con DINOv2. | Python (FastAPI) y Vite + Three.js |

Las escenas son **sintéticas**: las dibuja el propio código (`wally-cv/wally/sprite.py` y el generador de
`wallyvision-ai-lab`), con su respuesta correcta. No hay imágenes de los libros.

## Empezar con `wally-cv`

macOS o Linux:

```bash
cd wally-cv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py                      # app web
.venv/bin/python detectar.py imagenes_para_probar/wally_01.png
```

Windows (PowerShell):

```powershell
cd wally-cv
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py
```

Las soluciones de `imagenes_para_probar/` están en `imagenes_para_probar/soluciones/`. El README de la carpeta
explica la arquitectura y los resultados.

## Empezar con `wallyvision-ai-lab`

Sigue el «Inicio rápido» de [`wallyvision-ai-lab/README.md`](wallyvision-ai-lab/README.md): backend en Python,
frontend con `npm run dev`. El modelo DINOv2 es opcional y se descarga con `scripts/download_models.py` desde
`onnx-community/dinov2-small` (88,5 MB): no viene en el repo.

## Qué no está en el repo

Entornos y dependencias (`.venv/`, `node_modules/`, cachés) y el modelo `.onnx`: se instalan o descargan con los
pasos de arriba.

## Licencia y marcas

Código y escenas generadas: licencia MIT (ver [`LICENSE`](LICENSE)).

«¿Dónde está Wally?» es una marca de sus propietarios. Este proyecto es educativo, no está afiliado a ellos y no
incluye material de los libros.
