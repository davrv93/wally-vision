"""Experimento: verificador de color para reordenar candidatos.

El template de bordes es muy bueno localizando, pero en una multitud de dibujos
parecidos confunde señuelos. La idea: proyectar la caja a una rejilla pequeña
(32x54) y comparar el *reparto de color* con el del sprite de Wally. Un gorro
azul o una camisa morada hunden la correlación aunque la silueta encaje.

Se prueba como multiplicador del puntaje y con la máscara completa vs. la
máscara de cabeza+torso (las zonas más distintivas).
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
from wally.detector import DetectorWally  # noqa: E402
from wally.evaluar import iou  # noqa: E402


def _lab(imagen_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] /= 255.0
    return lab


def plantilla(alto: int = 54):
    ancho = int(round(alto * 100 / 170))
    sp = sprite.dibujar_personaje(sprite.WALLY, alto=alto)
    rgba = np.array(sp)
    return rgba


def score_layout(caja, img_rgb, ref_lab, mascara, ref_rgba_alto):
    x0, y0, x1, y1 = caja
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img_rgb.shape[1], x1), min(img_rgb.shape[0], y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return -1.0
    crop = cv2.resize(img_rgb[y0:y1, x0:x1], (ref_lab.shape[1], ref_lab.shape[0]),
                      interpolation=cv2.INTER_AREA)
    lab = _lab(crop)
    a = lab[mascara]
    b = ref_lab[mascara]
    a = a - a.mean(0)
    b = b - b.mean(0)
    num = float((a * b).sum())
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-6
    return num / den


def main():
    escenas = sorted(Path("datos/normal").glob("escena_*.json")) + \
              sorted(Path("datos/dificil").glob("escena_*.json"))
    alto_ref = 54
    rgba = plantilla(alto_ref)
    ref_lab = _lab(rgba[:, :, :3])
    alfa = rgba[:, :, 3] > 128
    # máscara solo cabeza+torso (arriba 65%): lo más distintivo
    mascara_torso = alfa.copy()
    mascara_torso[int(alto_ref * 0.68):] = False
    det = DetectorWally()

    filas = []
    for rj in escenas:
        meta = json.loads(rj.read_text())
        img = cv2.imread(str(rj.with_suffix(".png")))
        o = meta["objetivo"]
        gt = (o["x0"], o["y0"], o["x1"], o["y1"])
        dets = det.detectar(img, top_k=8)
        if not dets:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        s_completo = [score_layout(d.caja, rgb, ref_lab, alfa, alto_ref) for d in dets]
        s_torso = [score_layout(d.caja, rgb, ref_lab, mascara_torso, alto_ref) for d in dets]
        ious = [iou(d.caja, gt) for d in dets]
        filas.append((rj.stem, ious, [d.puntaje for d in dets], s_completo, s_torso))

    def rango(ious):
        return next((i + 1 for i, v in enumerate(ious) if v >= 0.30), None)

    for nombre, indice in [("base", None), ("layout completo", 3), ("layout torso", 4)]:
        a1 = a3 = 0
        m = []
        for _n, ious, sc, s1, s2 in filas:
            if indice is None:
                orden = np.argsort(sc)[::-1]
            else:
                s = s1 if indice == 3 else s2
                orden = np.argsort(np.array(sc) * np.clip(np.array(s), 0, 1))[::-1]
            ious_ord = [ious[i] for i in orden]
            r = rango(ious_ord)
            a1 += r == 1
            a3 += r is not None
            if r == 1:
                m.append(max(ious_ord))
        print(f"{nombre:16s} acierto@1={a1 / len(filas):.2f} acierto@3={a3 / len(filas):.2f}")
        if indice is not None:
            s = s1 if indice == 3 else s2
            print("   ejemplo: Wally layout=%.2f, mejor falso=%.2f" %
                  (s[0], max(s[1:]) if len(s) > 1 else 0))


if __name__ == "__main__":
    main()
