#!/usr/bin/env python3
"""Renderiza los diagramas Mermaid de `docs/` a PNG.

Usa el Chrome instalado en el equipo (headless) para ejecutar Mermaid y luego
recorta el blanco sobrante. Pensado para regenerar las figuras de la
documentación cuando cambie `*.mmd`:

    .venv/bin/python docs/render_diagramas.py

Requiere conexión la primera vez si Mermaid no está cacheado: la página carga
`mermaid` desde CDN.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops

RAIZ = Path(__file__).resolve().parent
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
ANCHO_VENTANA, ALTO_VENTANA = 1900, 2600
ANCHO_MAX = 2200

DIAGRAMAS = [
    ("arquitectura", "Arquitectura del software — vista de componentes"),
    ("secuencia", "Flujo de una detección — diagrama de secuencia"),
    ("despliegue", "Despliegue — todo en un equipo, sin red"),
    ("uml_clases", "¿Dónde está Wally? — diagrama de clases"),
]

PLANTILLA = """<!doctype html>
<html><head><meta charset="utf-8">
<style>
  body {{ margin: 0; padding: 28px; background: #ffffff;
         font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }}
  h2 {{ margin: 0 0 2px; font-size: 21px; color: #16202e; }}
  p {{ margin: 0 0 18px; color: #6b7a90; font-size: 12px; }}
</style></head>
<body>
<h2>{titulo}</h2>
<p>¿Dónde está Wally? · OpenCV · pistas clásicas + verificador HOG/SVM</p>
<pre class="mermaid" id="d">{diagrama}</pre>
<script type="module">
import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
mermaid.initialize({{
  startOnLoad: false, theme: 'base',
  flowchart: {{ useMaxWidth: false, htmlLabels: true, curve: 'basis' }},
  sequence: {{ useMaxWidth: false }},
  classDiagram: {{ useMaxWidth: false }},
  themeVariables: {{
    fontFamily: 'ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif',
    fontSize: '13px', primaryColor: '#fff6f6', primaryBorderColor: '#d93b3b',
    primaryTextColor: '#16202e', lineColor: '#76839a',
    secondaryColor: '#f3f7fc', tertiaryColor: '#ffffff',
    actorBkg: '#fff5f5', actorBorder: '#d93b3b', actorTextColor: '#16202e',
    signalColor: '#54627a', signalTextColor: '#16202e',
    labelBoxBkgColor: '#fff5f5', labelBoxBorderColor: '#d93b3b'
  }}
}});
await mermaid.run({{ nodes: [document.getElementById('d')] }});
</script>
</body></html>
"""


def _recortar(origen: Path, destino: Path) -> tuple[int, int]:
    im = Image.open(origen).convert("RGB")
    fondo = Image.new("RGB", im.size, (255, 255, 255))
    caja = ImageChops.difference(im, fondo).getbbox()
    if caja:
        caja = (max(0, caja[0] - 24), max(0, caja[1] - 24),
                min(im.width, caja[2] + 24), min(im.height, caja[3] + 24))
        im = im.crop(caja)
    if im.width > ANCHO_MAX:
        alto = int(im.height * ANCHO_MAX / im.width)
        im = im.resize((ANCHO_MAX, alto), Image.LANCZOS)
    im.save(destino)
    return im.size


def render(nombre: str, titulo: str) -> None:
    mmd = (RAIZ / f"{nombre}.mmd").read_text()
    pagina = RAIZ / f"_render_{nombre}.html"
    pagina.write_text(PLANTILLA.format(titulo=titulo, diagrama=html.escape(mmd)))
    crudo = RAIZ / f"_{nombre}_raw.png"
    perfil = RAIZ / ".chrome-render"

    orden = [str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu",
             "--disable-crash-reporter", "--disable-crashpad", "--hide-scrollbars",
             "--force-device-scale-factor=2",
             f"--window-size={ANCHO_VENTANA},{ALTO_VENTANA}",
             "--virtual-time-budget=25000",
             f"--user-data-dir={perfil}",
             f"--crash-dumps-dir={perfil / 'crash'}",
             f"--screenshot={crudo}", f"file://{pagina}"]
    subprocess.run(orden, check=True, capture_output=True)
    ancho, alto = _recortar(crudo, RAIZ / f"{nombre}.png")
    crudo.unlink(missing_ok=True)
    pagina.unlink(missing_ok=True)
    print(f"{nombre}.png  {ancho}x{alto}")


def main() -> int:
    if not CHROME.exists():
        print("No encuentro Chrome en", CHROME, file=sys.stderr)
        return 1
    for nombre, titulo in DIAGRAMAS:
        if not (RAIZ / f"{nombre}.mmd").exists():
            print("falta", nombre, file=sys.stderr)
            continue
        render(nombre, titulo)
    shutil.rmtree(RAIZ / ".chrome-render", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
