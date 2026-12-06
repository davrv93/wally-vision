"""Banco de pruebas: mide el detector sobre escenas con verdad conocida.

Métricas (IoU >= 0.30 para considerar que una caja "es" Wally):

  * acierto@1  -> la primera caja es Wally
  * acierto@3  -> Wally está entre las tres primeras
  * IoU medio  -> calidad del encuadre cuando acierta
  * posición   -> rango medio en el que aparece Wally
  * tiempo     -> segundos por imagen a resolución de análisis

Además ejecuta una ablación: qué aporta cada pista y cada mecanismo. Sin esa
tabla, "funciona" es una opinión; con ella, es una medida.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import DetectorWally, anotar

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL_IOU = 0.30


@dataclass
class Caso:
    escena: str
    rango: int | None          # 1 = primero; None = no está en el top-k
    iou: float
    puntaje: float
    tiempo: float
    n_detecciones: int
    dificultad: str
    ocluido: bool

    @property
    def acierto1(self) -> bool:
        return self.rango == 1

    @property
    def acierto3(self) -> bool:
        return self.rango is not None


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if not inter:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter)


def evaluar_carpeta(carpeta: Path, detector: DetectorWally,
                    top_k: int = 3, limite: int | None = None) -> list[Caso]:
    casos: list[Caso] = []
    jsons = sorted(Path(carpeta).glob("escena_*.json"))
    if limite:
        jsons = jsons[:limite]
    for ruta_json in jsons:
        meta = json.loads(ruta_json.read_text())
        img = cv2.imread(str(ruta_json.with_suffix(".png")))
        if img is None:
            continue
        t0 = time.perf_counter()
        dets = detector.detectar(img, top_k=top_k)
        dt = time.perf_counter() - t0

        o = meta["objetivo"]
        gt = (o["x0"], o["y0"], o["x1"], o["y1"])
        rangos = [iou(d.caja, gt) for d in dets]
        rango = next((i + 1 for i, v in enumerate(rangos) if v >= UMBRAL_IOU), None)
        mejor_iou = max(rangos) if rangos else 0.0
        casos.append(Caso(
            escena=ruta_json.stem, rango=rango, iou=float(mejor_iou),
            puntaje=float(dets[0].puntaje) if dets else 0.0,
            tiempo=dt, n_detecciones=len(dets),
            dificultad=meta.get("dificultad", "normal"),
            ocluido=bool(meta.get("ocluido", False)),
        ))
    return casos


def resumir(casos: list[Caso]) -> dict:
    n = len(casos) or 1
    ious = [c.iou for c in casos if c.rango is not None]
    return {
        "n": len(casos),
        "acierto@1": sum(c.acierto1 for c in casos) / n,
        "acierto@3": sum(c.acierto3 for c in casos) / n,
        "iou_medio": float(np.mean(ious)) if ious else 0.0,
        "posicion_media": float(np.mean([c.rango or 4 for c in casos])),
        "tiempo_medio": float(np.mean([c.tiempo for c in casos])),
        "puntaje_medio": float(np.mean([c.puntaje for c in casos])),
    }


# --------------------------------------------------------------------------- #
# Variantes para la ablación
# --------------------------------------------------------------------------- #
def variantes() -> dict[str, DetectorWally]:
    return {
        "completo": DetectorWally(),
        "sin verificador": DetectorWally(usar_verificador=False),
        "sin layout color": DetectorWally(usar_layout=False),
        "sin pista de color": DetectorWally(pesos=(1.0, 0.0), modo_fusion="suma"),
        "sin coherencia": DetectorWally(usar_coherencia=False),
        "propuesta gruesa": DetectorWally(n_escalas=5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evalúa el detector con verdad conocida")
    ap.add_argument("--datos", nargs="+", default=str(RAIZ / "datos" / "normal"))
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--salida", default=str(RAIZ / "salidas" / "evaluacion.json"))
    ap.add_argument("--sin-tablero", action="store_true")
    ap.add_argument("--rapido", action="store_true",
                    help="evalúa sólo la configuración completa")
    a = ap.parse_args()
    carpetas = [Path(p) for p in a.datos]

    todo: dict[str, dict] = {}
    configs = variantes()
    if a.rapido:
        configs = {"completo": configs["completo"]}
    for nombre, det in configs.items():
        filas = []
        for carpeta in carpetas:
            filas.extend(evaluar_carpeta(carpeta, det, a.top, a.limite))
        r = resumir(filas)
        todo[nombre] = {"resumen": r, "casos": [asdict(c) for c in filas]}
        print(f"{nombre:22s} acierto@1={r['acierto@1']:.2f} "
              f"acierto@3={r['acierto@3']:.2f} IoU={r['iou_medio']:.2f} "
              f"pos={r['posicion_media']:.2f} t={r['tiempo_medio']:.2f}s")

    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(todo, indent=2, ensure_ascii=False))

    if a.sin_tablero:
        return
    # tablero con la mejor variante
    det = variantes()["completo"]
    paneles = []
    for carpeta in carpetas:
        for ruta_json in sorted(carpeta.glob("escena_*.json")):
            meta = json.loads(ruta_json.read_text())
            img = cv2.imread(str(ruta_json.with_suffix(".png")))
            o = meta["objetivo"]
            gt = (o["x0"], o["y0"], o["x1"], o["y1"])
            dets = det.detectar(img, top_k=a.top)
            rango = next((i + 1 for i, d in enumerate(dets)
                          if iou(d.caja, gt) >= UMBRAL_IOU), None)
            vista = anotar(img, dets[:1], objetivo=gt)
            f = 380 / vista.shape[1]
            vista = cv2.resize(vista, None, fx=f, fy=f)
            etiqueta = "OK" if rango == 1 else ("top-%d" % rango if rango else "FALLO")
            cv2.putText(vista, f"{meta['imagen']}  {etiqueta}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (60, 220, 60) if rango == 1 else (60, 60, 230), 2, cv2.LINE_AA)
            paneles.append(vista)

    if paneles:
        # rejilla de 4 columnas
        cols = 4
        alto_p = max(p.shape[0] for p in paneles)
        filas = []
        for i in range(0, len(paneles), cols):
            grupo = paneles[i:i + cols]
            while len(grupo) < cols:
                grupo.append(np.zeros_like(paneles[0]))
            filas.append(np.hstack(grupo))
        tablero = np.vstack(filas)
        ruta_tablero = RAIZ / "salidas" / "tablero.png"
        cv2.imwrite(str(ruta_tablero), tablero)
        print("tablero ->", ruta_tablero)


if __name__ == "__main__":
    main()
