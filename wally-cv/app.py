#!/usr/bin/env python3
"""Mini aplicación web local: sube una imagen y busca a Wally en el navegador.

    python app.py            ->  http://127.0.0.1:8765

Sólo usa la biblioteca estándar para el servidor; el detector es el mismo que
usa la CLI. Sirve también las escenas de ejemplo de `datos/`.
"""
from __future__ import annotations

import base64
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from pathlib import Path

import cv2
import numpy as np

from wally.detector import DetectorWally, anotar

RAIZ = Path(__file__).resolve().parent
PUERTO = 8765
PUERTOS = list(range(8765, 8790))
MAX_BYTES = 20 * 1024 * 1024

DETECTOR = DetectorWally()

PAGINA = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>¿Dónde está Wally? · detector OpenCV</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background: #0e1116; color: #e8edf3; }
  header { padding: 26px 28px 10px; }
  h1 { margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }
  h1 span { color: #ff5d5d; }
  p.sub { margin: 0; color: #8d99a8; font-size: 14px; }
  main { padding: 18px 28px 40px; display: grid; gap: 18px; max-width: 1200px; }
  .panel { background: #151a21; border: 1px solid #232b36; border-radius: 14px; padding: 16px; }
  #zona { border: 2px dashed #33405280; border-radius: 12px; padding: 30px; text-align: center;
          cursor: pointer; transition: .15s; }
  #zona:hover, #zona.encima { border-color: #ff5d5d; background: #ff5d5d0d; }
  #zona strong { color: #fff; }
  #zona small { color: #8d99a8; display: block; margin-top: 6px; }
  .fila { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  button, select { background: #1e2631; color: #e8edf3; border: 1px solid #2c3846;
                   border-radius: 9px; padding: 9px 14px; font: inherit; cursor: pointer; }
  button:hover { border-color: #ff5d5d; }
  #lienzo-envoltura { position: relative; overflow: auto; max-height: 70vh; border-radius: 10px;
                      background: #0a0d11; display: none; }
  canvas { display: block; width: 100%; height: auto; }
  .lista { display: grid; gap: 8px; margin-top: 4px; }
  .det { display: grid; grid-template-columns: 96px 1fr auto; gap: 12px; align-items: center;
         background: #11161d; border: 1px solid #222b35; border-radius: 10px; padding: 9px 12px;
         font-size: 14px; }
  .det .n { color: #ff5d5d; font-weight: 700; }
  .det .barra { height: 6px; background: #1d2530; border-radius: 99px; overflow: hidden; }
  .det .barra > i { display: block; height: 100%; background: linear-gradient(90deg,#ff5d5d,#ffb15d); }
  .oculto { display: none; }
  #estado { color: #8d99a8; font-size: 14px; min-height: 20px; }
  .veredicto { display: flex; gap: 14px; align-items: center; padding: 14px 18px;
               border-radius: 12px; margin-bottom: 14px; border: 1px solid #2b4a35;
               background: #122119; }
  .veredicto .icono { font-size: 22px; line-height: 1; width: 34px; height: 34px;
                      border-radius: 50%; display: grid; place-items: center;
                      background: #1d3a29; color: #7ef0a0; font-weight: 800; }
  .veredicto strong { display: block; font-size: 17px; letter-spacing: -0.01em; }
  .veredicto small { color: #93a5b5; font-size: 13px; }
  .veredicto.media { border-color: #4a4025; background: #1d1a12; }
  .veredicto.media .icono { background: #3a331d; color: #ffd479; }
  .veredicto.baja { border-color: #4a2a2a; background: #1d1414; }
  .veredicto.baja .icono { background: #3a1d1d; color: #ff8a8a; }
  .insignia { display: inline-block; margin-left: 6px; padding: 1px 7px; border-radius: 6px;
              background: #ff5d5d; color: #111; font-size: 10px; font-weight: 800;
              letter-spacing: .06em; vertical-align: 2px; }
  code { background: #0b0f14; padding: 2px 6px; border-radius: 6px; color: #9fd0ff; }
</style>
</head>
<body>
<header>
  <h1>¿Dónde está <span>Wally</span>?</h1>
  <p class="sub">OpenCV · color + template matching multi-escala + verificación HOG/SVM</p>
</header>
<main>
  <section class="panel">
    <div id="zona">
      <strong>Arrastra una imagen aquí</strong> o haz clic para elegirla
      <small>El análisis se hace en tu equipo; la imagen no sale de aquí.</small>
    </div>
    <div class="fila">
      <input id="archivo" type="file" accept="image/*" class="oculto">
      <select id="ejemplo">
        <option value="">— escena de ejemplo —</option>
      </select>
      <button id="arrancar">Buscar a Wally</button>
      <span id="estado"></span>
    </div>
  </section>

  <section class="panel" id="resultado" style="display:none">
    <div id="veredicto" class="veredicto"></div>
    <div id="lienzo-envoltura"><canvas id="lienzo"></canvas></div>
    <div class="lista" id="lista"></div>
  </section>
</main>
<script>
const zona = document.getElementById('zona');
const archivo = document.getElementById('archivo');
const estado = document.getElementById('estado');
const lienzo = document.getElementById('lienzo');
const envoltura = document.getElementById('lienzo-envoltura');
const lista = document.getElementById('lista');
const resultado = document.getElementById('resultado');
let imagenActual = null;

fetch('/api/ejemplos').then(r => r.json()).then(nombres => {
  const sel = document.getElementById('ejemplo');
  for (const n of nombres) {
    const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o);
  }
});

// abrir directamente una escena: /?escena=escena_003.png
const inicial = new URLSearchParams(location.search).get('escena');
if (inicial) {
  fetch('/api/muestra/' + inicial).then(r => r.blob())
    .then(b => analizar(new File([b], inicial)));
}

zona.addEventListener('click', () => archivo.click());
zona.addEventListener('dragover', e => { e.preventDefault(); zona.classList.add('encima'); });
zona.addEventListener('dragleave', () => zona.classList.remove('encima'));
zona.addEventListener('drop', e => {
  e.preventDefault(); zona.classList.remove('encima');
  if (e.dataTransfer.files.length) analizar(e.dataTransfer.files[0]);
});
archivo.addEventListener('change', () => { if (archivo.files.length) analizar(archivo.files[0]); });
document.getElementById('arrancar').addEventListener('click', () => {
  const n = document.getElementById('ejemplo').value;
  if (n) fetch('/api/muestra/' + n).then(r => r.blob()).then(b => analizar(new File([b], n)));
});
document.getElementById('ejemplo').addEventListener('change', () => {
  const n = document.getElementById('ejemplo').value;
  if (n) fetch('/api/muestra/' + n).then(r => r.blob()).then(b => analizar(new File([b], n)));
});

async function analizar(file) {
  estado.textContent = 'Analizando…';
  const t0 = performance.now();
  const resp = await fetch('/api/detectar', { method: 'POST', body: file });
  if (!resp.ok) { estado.textContent = 'Error al analizar'; return; }
  const datos = await resp.json();
  const ms = Math.round(performance.now() - t0);
  estado.textContent = `Listo en ${(datos.tiempo).toFixed(2)} s · ${datos.detecciones.length} candidatos`;

  const img = new Image();
  img.onload = () => {
    imagenActual = img;
    dibujar(datos.detecciones, img);
  };
  img.src = 'data:image/png;base64,' + datos.imagen;
  pintarVeredicto(datos.detecciones);
  pintarLista(datos.detecciones);
  resultado.style.display = 'block';
  envoltura.style.display = 'block';
}

function dibujar(dets, img) {
  const escala = Math.min(1, 1600 / img.width);
  lienzo.width = img.width * escala;
  lienzo.height = img.height * escala;
  const ctx = lienzo.getContext('2d');
  ctx.drawImage(img, 0, 0, lienzo.width, lienzo.height);
  dets.forEach((d, i) => {
    const x = d.x0 * escala, y = d.y0 * escala;
    const w = (d.x1 - d.x0) * escala, h = (d.y1 - d.y0) * escala;
    ctx.lineWidth = i === 0 ? 5 : 3;
    ctx.strokeStyle = i === 0 ? '#ff4d4d' : '#ffb15d';
    ctx.strokeRect(x, y, w, h);
    const et = `#${i + 1} ${d.puntaje.toFixed(2)}`;
    ctx.font = 'bold 20px ui-sans-serif, system-ui';
    const tw = ctx.measureText(et).width;
    ctx.fillStyle = i === 0 ? '#ff4d4d' : '#ffb15d';
    ctx.fillRect(x, Math.max(0, y - 28), tw + 16, 26);
    ctx.fillStyle = '#111';
    ctx.fillText(et, x + 8, Math.max(19, y - 9));
  });
}

function pintarVeredicto(dets) {
  const el = document.getElementById('veredicto');
  if (!dets.length) {
    el.className = 'veredicto baja';
    el.innerHTML = '<span class="icono">?</span><div>' +
      '<strong>No encuentro a Wally</strong>' +
      '<small>ningún candidato supera las pistas mínimas de color y forma</small></div>';
    return;
  }
  const p1 = dets[0].puntaje;
  const p2 = dets.length > 1 ? dets[1].puntaje : 0;
  const conf = p1 / (p1 + p2 + 1e-6);
  const nivel = conf >= 0.65 ? 'alta' : (conf >= 0.55 ? 'media' : 'baja');
  const detalle = dets.length > 1
    ? `${p1.toFixed(2)} frente a ${p2.toFixed(2)} del candidato #2`
    : `${p1.toFixed(2)}`;
  el.className = 'veredicto ' + nivel;
  el.innerHTML = '<span class="icono">' + (nivel === 'baja' ? '~' : '&#10003;') + '</span>' +
    '<div><strong>Wally es el candidato #1</strong>' +
    '<small>confianza ' + nivel + ' · ' + detalle + '</small></div>';
}

function pintarLista(dets) {
  lista.innerHTML = '';
  if (!dets.length) { lista.innerHTML = '<div class="det">Sin candidatos</div>'; return; }
  dets.forEach((d, i) => {
    const el = document.createElement('div');
    el.className = 'det';
    el.innerHTML = `<div class="n">#${i + 1}${i === 0 ? '<span class="insignia">WALLY</span>' : ''}</div>
      <div>
        <div style="margin-bottom:6px">caja (${d.x0}, ${d.y0}) → (${d.x1}, ${d.y1})
          · alto ${d.alto_estimado} px · rayas ${d.periodo_rayas} px</div>
        <div class="barra"><i style="width:${Math.min(100, d.puntaje * 90)}%"></i></div>
      </div>
      <div><strong>${d.puntaje.toFixed(2)}</strong></div>`;
    lista.appendChild(el);
  });
}
</script>
</body>
</html>
"""


def _ejemplos() -> list[str]:
    carpeta = RAIZ / "datos" / "normal"
    if not carpeta.exists():
        return []
    return [p.name for p in sorted(carpeta.glob("*.png"))][:8]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # silencioso
        pass

    def _enviar(self, codigo: int, cuerpo: bytes, tipo: str):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        ruta = urlparse(self.path).path
        if ruta in ("/", "/index.html"):
            self._enviar(200, PAGINA.encode("utf-8"), "text/html; charset=utf-8")
        elif urlparse(self.path).path == "/api/ejemplos":
            self._enviar(200, json.dumps(_ejemplos()).encode(), "application/json")
        elif self.path.startswith("/api/muestra/"):
            nombre = Path(self.path.split("/")[-1]).name
            ruta = RAIZ / "datos" / "normal" / nombre
            if ruta.exists():
                self._enviar(200, ruta.read_bytes(), "image/png")
            else:
                self._enviar(404, b"no encontrada", "text/plain")
        else:
            self._enviar(404, b"no encontrada", "text/plain")

    def do_POST(self):
        if self.path != "/api/detectar":
            self._enviar(404, b"no encontrada", "text/plain")
            return
        largo = int(self.headers.get("Content-Length", 0))
        if largo <= 0 or largo > MAX_BYTES:
            self._enviar(413, b"imagen demasiado grande", "text/plain")
            return
        datos = self.rfile.read(largo)
        img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self._enviar(400, b"no se pudo decodificar la imagen", "text/plain")
            return

        t0 = time.perf_counter()
        dets = DETECTOR.detectar(img, top_k=3)
        dt = time.perf_counter() - t0

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        imagen_b64 = base64.b64encode(buf.tobytes()).decode()
        cuerpo = json.dumps({
            "tiempo": dt,
            "ancho": img.shape[1], "alto": img.shape[0],
            "imagen": imagen_b64,
            "detecciones": [
                {"x0": d.x0, "y0": d.y0, "x1": d.x1, "y1": d.y1,
                 "puntaje": round(d.puntaje, 4), "alto_estimado": d.alto,
                 "periodo_rayas": round(d.periodo, 2),
                 "forma": round(d.p_forma, 3), "color": round(d.p_color, 3),
                 "layout": round(d.p_layout, 3)}
                for d in dets
            ],
        }, ensure_ascii=False).encode()
        self._enviar(200, cuerpo, "application/json")


def main():
    servidor = None
    for puerto in PUERTOS:
        try:
            servidor = ThreadingHTTPServer(("127.0.0.1", puerto), Handler)
            break
        except OSError:
            continue
    if servidor is None:
        raise SystemExit("no hay puerto libre entre 8765 y 8789")
    url = f"http://127.0.0.1:{servidor.server_address[1]}"
    print(f"¿Dónde está Wally? -> {url}")
    (RAIZ / "salidas").mkdir(exist_ok=True)
    (RAIZ / "salidas" / "url.txt").write_text(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\ncerrado")


if __name__ == "__main__":
    main()
