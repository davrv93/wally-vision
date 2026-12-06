"""Entrena el verificador HOG+SVM con negativos difíciles.

Flujo:
  1. Genera escenas de entrenamiento (semillas distintas a las de evaluación).
  2. Pasa el detector y recoge sus candidatos: los que no son Wally se usan como
     negativos difíciles (son los que de verdad compiten).
  3. Aumenta los positivos con pequeños desplazamientos y escalas.
  4. Entrena el SVM lineal y lo guarda en modelos/verificador_wally.yml.
  5. Valida con escenas nunca vistas y reporta precisión/recall.

Uso:  python entrenar_verificador.py [--escenas 16] [--val 4]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from wally.detector import DetectorWally  # noqa: E402
from wally.evaluar import iou  # noqa: E402
from wally.escena import generar_dataset  # noqa: E402
from wally.verificador import VerificadorWally  # noqa: E402


def recorte(img, caja, dx=0.0, dy=0.0, s=1.0):
    """Recorta una caja con desplazamiento y escala relativos, sin salirse."""
    x0, y0, x1, y1 = caja
    cx, cy = (x0 + x1) / 2 + dx * (x1 - x0), (y0 + y1) / 2 + dy * (y1 - y0)
    w, h = (x1 - x0) * s, (y1 - y0) * s
    a0, b0 = int(cx - w / 2), int(cy - h / 2)
    a1, b1 = int(cx + w / 2), int(cy + h / 2)
    a0, b0 = max(0, a0), max(0, b0)
    a1, b1 = min(img.shape[1], a1), min(img.shape[0], b1)
    if a1 - a0 < 12 or b1 - b0 < 16:
        return None
    return img[b0:b1, a0:a1]


def preparar_escenas(carpeta: Path, semilla: int, n: int, dificultad: str,
                     detector: DetectorWally, rng: random.Random):
    if not (carpeta / "escena_001.json").exists():
        generar_dataset(n, carpeta, semilla0=semilla, dificultad=dificultad)
    positivos, negativos = [], []
    for rj in sorted(carpeta.glob("escena_*.json")):
        meta = json.loads(rj.read_text())
        img = cv2.imread(str(rj.with_suffix(".png")))
        o = meta["objetivo"]
        gt = (o["x0"], o["y0"], o["x1"], o["y1"])

        base = recorte(img, gt)
        if base is not None:
            positivos.append(base)
        for _ in range(5):
            dx, dy = rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)
            s = rng.uniform(0.94, 1.06)
            r = recorte(img, gt, dx, dy, s)
            if r is not None:
                positivos.append(r)

        for d in detector.detectar(img, top_k=20):
            if iou(d.caja, gt) < 0.2:
                r = recorte(img, d.caja)
                if r is not None:
                    negativos.append(r)
        # desplazamientos de la caja correcta: enseñan al modelo a exigir encuadre
        for dx, dy in ((0.30, 0.0), (-0.30, 0.0), (0.0, 0.35), (0.0, -0.35)):
            r = recorte(img, gt, dx, dy)
            if r is not None:
                negativos.append(r)
    return positivos, negativos


def validar(verif: VerificadorWally, carpeta: Path, detector: DetectorWally) -> dict:
    tp = fp = fn = 0.0
    for rj in sorted(carpeta.glob("escena_*.json")):
        meta = json.loads(rj.read_text())
        img = cv2.imread(str(rj.with_suffix(".png")))
        o = meta["objetivo"]
        gt = (o["x0"], o["y0"], o["x1"], o["y1"])
        for d in detector.detectar(img, top_k=40):
            p = verif.puntuar(recorte(img, d.caja))
            es_wally = iou(d.caja, gt) >= 0.4
            if p >= 0.5 and es_wally:
                tp += 1
            elif p >= 0.5 and not es_wally:
                fp += 1
            elif p < 0.5 and es_wally:
                fn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenas", type=int, default=14)
    ap.add_argument("--val", type=int, default=4)
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()

    rng = random.Random(7)
    det = DetectorWally()
    carpeta_train = RAIZ / "datos" / "entrenamiento_normal"
    carpeta_val = RAIZ / "datos" / "validacion"

    print("=== escenas de entrenamiento ===")
    pos, neg = preparar_escenas(carpeta_train, 4001, a.escenas, "normal", det, rng)
    pos2, neg2 = preparar_escenas(RAIZ / "datos" / "entrenamiento_dificil", 4101,
                                  max(3, a.escenas // 3), "dificil", det, rng)
    pos += pos2
    neg += neg2
    print(f"positivos={len(pos)} negativos={len(neg)}")

    verif = VerificadorWally(ruta=RAIZ / "modelos" / "_no_existe.yml")
    X = verif.matriz(pos + neg)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.int32)

    # partición interna para no auto-engañarse
    idx = np.random.default_rng(0).permutation(len(y))
    corte = int(len(y) * 0.85)
    tr, va = idx[:corte], idx[corte:]
    info = verif.entrenar(X[tr], y[tr], C=a.C)
    _, salida = verif.svm.predict(X[va])
    acc = float(((salida.ravel() > 0.5).astype(np.int32) == y[va]).mean())
    print(f"exactitud train={info['exactitud_entrenamiento']:.3f} "
          f"validación interna={acc:.3f}")

    ruta = verif.guardar()
    print("modelo ->", ruta)

    print("=== validación con escenas nunca vistas ===")
    preparar_escenas(carpeta_val, 5001, a.val, "normal", det, random.Random(1))
    m = validar(verif, carpeta_val, det)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})


if __name__ == "__main__":
    main()
