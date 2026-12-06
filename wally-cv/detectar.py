#!/usr/bin/env python3
"""Busca a Wally en una imagen o en una carpeta de imágenes.

Ejemplos:
    python detectar.py datos/normal/escena_003.png
    python detectar.py datos/normal --top 3 --mapas
    python detectar.py foto.jpg --salida salidas/mi_resultado.png --json

Salidas: imagen anotada (y panel de pistas con --mapas) en `salidas/`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from wally.detector import DetectorWally, anotar, panel_pistas

RAIZ = Path(__file__).resolve().parent
EXTENSIONES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def imagenes_de(ruta: Path) -> list[Path]:
    if ruta.is_dir():
        return sorted(p for p in ruta.iterdir() if p.suffix.lower() in EXTENSIONES)
    return [ruta]


def procesar(ruta: Path, detector: DetectorWally, args) -> dict:
    img = cv2.imread(str(ruta))
    if img is None:
        return {"imagen": str(ruta), "error": "no se pudo leer"}

    if args.mapas:
        detecciones, mapas = detector.analizar(img, top_k=args.top,
                                               mapa_fusion=True)
    else:
        detecciones = detector.analizar(img, top_k=args.top)
        mapas = None
    salida_dir = Path(args.salida_dir)
    salida_dir.mkdir(parents=True, exist_ok=True)
    nombre = ruta.stem

    anotada = anotar(img, detecciones, mostrar_puntajes=True)
    if detecciones:
        d = detecciones[0]
        cv2.putText(anotada, f"!Wally!  {d.puntaje:.2f}", (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(anotada, f"!Wally!  {d.puntaje:.2f}", (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 220, 50), 3, cv2.LINE_AA)
    destino = salida_dir / f"{nombre}_anotada.png"
    cv2.imwrite(str(destino), anotada)

    if args.mapas and mapas:
        cv2.imwrite(str(salida_dir / f"{nombre}_pistas.png"),
                    panel_pistas(img, mapas, detecciones))

    return {
        "imagen": str(ruta),
        "anotada": str(destino),
        "tamano": [img.shape[1], img.shape[0]],
        "detecciones": [
            {"x0": d.x0, "y0": d.y0, "x1": d.x1, "y1": d.y1,
             "puntaje": round(d.puntaje, 4),
             "forma": round(d.p_forma, 3), "color": round(d.p_color, 3),
             "layout": round(d.p_layout, 3), "coherencia": round(d.coherencia, 3),
             "periodo_rayas": round(d.periodo, 2), "alto_estimado": d.alto}
            for d in detecciones
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Detector de Wally con OpenCV")
    ap.add_argument("entrada", help="imagen o carpeta")
    ap.add_argument("--top", type=int, default=3, help="número de candidatos")
    ap.add_argument("--salida-dir", default=str(RAIZ / "salidas"))
    ap.add_argument("--mapas", action="store_true", help="guarda el panel de pistas")
    ap.add_argument("--json", action="store_true", help="imprime JSON")
    ap.add_argument("--sin-verificador", action="store_true",
                    help="desactiva el verificador aprendido (para comparar)")
    a = ap.parse_args()

    ruta = Path(a.entrada)
    if not ruta.exists():
        print(f"no existe: {ruta}", file=sys.stderr)
        return 2

    kw = {}
    if a.sin_verificador:
        kw["usar_verificador"] = False
    detector = DetectorWally(**kw)

    resultados = []
    for imagen in imagenes_de(ruta):
        r = procesar(imagen, detector, a)
        resultados.append(r)
        if "error" in r:
            print(f"{imagen.name}: {r['error']}", file=sys.stderr)
            continue
        if not a.json:
            print(f"\n{imagen.name}  ({r['tamano'][0]}x{r['tamano'][1]})")
            if not r["detecciones"]:
                print("  sin candidatos")
            for i, d in enumerate(r["detecciones"]):
                print(f"  #{i + 1}  puntaje={d['puntaje']:.3f}  "
                      f"caja=({d['x0']},{d['y0']})-({d['x1']},{d['y1']})  "
                      f"forma={d['forma']:.2f} color={d['color']:.2f} "
                      f"layout={d['layout']:.2f} coherencia={d['coherencia']:.2f}")
            print(f"  -> {r['anotada']}")

    if a.json:
        print(json.dumps(resultados, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
