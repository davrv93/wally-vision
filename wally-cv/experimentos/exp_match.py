"""Experimento: ¿qué combinación de características y medida discrimina mejor?

Compara, sobre una escena con verdad conocida, la respuesta del template en la
caja correcta frente al máximo espurio del resto de la imagen. No forma parte
del producto final; queda como cuaderno de bitácora del diseño.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wally import sprite  # noqa: E402
from wally.sprite import WALLY  # noqa: E402

ANCHO_ANALISIS = 960


def caracteristicas(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    rojo = (((h < 12) | (h > 168)) & (s > 90) & (v > 45)).astype(np.float32)
    blanco = ((s < 60) & (v > 165)).astype(np.float32)
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = mag / (np.percentile(mag, 99) + 1e-6)
    mag = cv2.GaussianBlur(np.clip(mag, 0, 1), (3, 3), 0)
    return np.dstack([mag, rojo, blanco]).astype(np.float32)


def plantilla(alto: int, angulo: float):
    sp = sprite.dibujar_personaje(WALLY, alto=alto)
    if angulo:
        sp = sp.rotate(angulo, resample=Image.BICUBIC, expand=True)
    rgba = np.array(sp)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    feat = caracteristicas(bgr)
    alfa = (rgba[:, :, 3] > 128).astype(np.float32)
    # interior: se descarta el contorno del recorte para no inventar bordes
    interior = cv2.erode(alfa, np.ones((3, 3), np.uint8))
    feat *= interior[..., None]
    return feat, interior


def main(imagen: str):
    raiz = Path(__file__).resolve().parent.parent
    meta = json.loads(Path(imagen).with_suffix(".json").read_text())
    img = cv2.imread(str(imagen))
    f = ANCHO_ANALISIS / img.shape[1]
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    gt = meta["objetivo"]
    gt = tuple(int(gt[k] * f) for k in ("x0", "y0", "x1", "y1"))
    feat = caracteristicas(img)

    print(f"GT en análisis: {gt}  (alto {gt[3] - gt[1]} px)")

    for capas, nombre in [((0,), "bordes"), ((0, 1), "bordes+rojo"),
                          ((0, 1, 2), "bordes+rojo+blanco")]:
        for metodo, mnombre in [(cv2.TM_CCORR_NORMED, "CCORR_NORM"),
                                (cv2.TM_CCOEFF_NORMED, "CCOEFF_NORM")]:
            mejor = (-9, None)
            for alto in range(70, 101, 6):
                for ang in (-6, 0, 6):
                    t, m = plantilla(alto, ang)
                    if t.shape[0] >= feat.shape[0]:
                        continue
                    tt = t[:, :, list(capas)]
                    ii = feat[:, :, list(capas)]
                    r = cv2.matchTemplate(ii, tt, metodo, mask=m)
                    r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    _, rmax, _, rloc = cv2.minMaxLoc(r)
                    if rmax > mejor[0]:
                        mejor = (rmax, (alto, ang, rloc, r))
            rmax, (alto, ang, loc, r) = mejor
            ventana = r[gt[1]:gt[3] - alto + 1, gt[0]:gt[2] - alto + 1]
            en_gt = float(ventana.max()) if ventana.size else float("nan")
            x, y = loc
            dx, dy = x - gt[0], y - gt[1]
            print(f"{nombre:20s} {mnombre:14s} max={rmax:.3f} loc={loc} "
                  f"en_GT={en_gt:.3f} tamaño={alto} ang={ang} desplaz=({dx},{dy})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "datos/prueba/escena_001.png")
