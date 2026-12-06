"""Experimento: verificación por bandas (cabeza / torso / piernas).

La correlación global de color promedia regiones y diluye lo distintivo. La
hipótesis: el gorro de Wally (rayas rojas y blancas + borla blanca) y las gafas
discriminan mucho más que la camisa, que comparten los señuelos.

Se reutilizan los candidatos ya refinados del detector (usar_layout=False) y se
comparan cuatro formas de reordenar. Nada de esto toca la imagen: sólo puntúa.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wally import sprite  # noqa: E402
from wally.detector import DetectorWally  # noqa: E402
from wally.evaluar import iou  # noqa: E402

ALTO_REF = 54


def _lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def referencia():
    sp = sprite.dibujar_personaje(sprite.WALLY, alto=ALTO_REF)
    rgba = np.array(sp)
    lab = _lab(cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR))
    alfa = rgba[:, :, 3] > 128
    n = ALTO_REF
    bandas = {
        "cabeza": alfa.copy(),
        "torso": alfa.copy(),
        "piernas": alfa.copy(),
    }
    bandas["cabeza"][int(n * 0.30):] = False
    bandas["torso"][:int(n * 0.30)] = False
    bandas["torso"][int(n * 0.66):] = False
    bandas["piernas"][:int(n * 0.66)] = False
    return lab, alfa, bandas


def ncc(lab_crop, ref_lab, mascara) -> float:
    a = lab_crop[mascara] - lab_crop[mascara].mean(0)
    b = ref_lab[mascara] - ref_lab[mascara].mean(0)
    num = float((a * b).sum())
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-6
    return num / den


def puntuar(img_bgr, caja, ref_lab, alfa, bandas):
    x0, y0, x1, y1 = caja
    mejor = None
    for dy in (-4, -2, 0, 2, 4):
        for dx in (-4, -2, 0, 2, 4):
            cx0, cy0, cx1, cy1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
            if cx0 < 0 or cy0 < 0 or cx1 > img_bgr.shape[1] or cy1 > img_bgr.shape[0]:
                continue
            crop = cv2.resize(img_bgr[cy0:cy1, cx0:cx1],
                              (ref_lab.shape[1], ref_lab.shape[0]),
                              interpolation=cv2.INTER_AREA)
            lab = _lab(crop)
            sc = {k: ncc(lab, ref_lab, m) for k, m in bandas.items()}
            sc["global"] = ncc(lab, ref_lab, alfa)
            compuesto = 0.45 * sc["cabeza"] + 0.35 * sc["torso"] + 0.20 * sc["piernas"]
            if mejor is None or compuesto > mejor[0]:
                mejor = (compuesto, sc)
    if mejor is None:
        return 0.0, {"global": 0, "cabeza": 0, "torso": 0, "piernas": 0}
    return max(0.0, mejor[0]), mejor[1]


def main():
    escenas = (sorted(Path("datos/normal").glob("escena_*.json"))[:6]
               + sorted(Path("datos/dificil").glob("escena_*.json"))[:4])
    ref_lab, alfa, bandas = referencia()
    det = DetectorWally(usar_layout=False)

    variantes = {"base": [], "global": [], "bandas": [], "bandas_min": []}
    ejemplos = []
    for rj in escenas:
        import json
        meta = json.loads(rj.read_text())
        o = meta["objetivo"]
        gt = (o["x0"], o["y0"], o["x1"], o["y1"])
        img = cv2.imread(str(rj.with_suffix(".png")))
        dets = det.detectar(img, top_k=10)
        ious = [iou(d.caja, gt) for d in dets]
        comp, g, bmin, scs = [], [], [], []
        for d in dets:
            c, sc = puntuar(img, d.caja, ref_lab, alfa, bandas)
            comp.append(c)
            g.append(max(0.0, sc["global"]))
            bmin.append(min(max(0.0, sc["cabeza"]), max(0.0, sc["torso"])))
            scs.append(sc)
        bases = np.array([d.puntaje for d in dets])
        for nombre, pesos in (("base", None), ("global", g), ("bandas", comp),
                              ("bandas_min", bmin)):
            if pesos is None:
                s = bases
            else:
                s = bases * np.clip(np.array(pesos), 0, 1)
            orden = np.argsort(-s)
            ious_ord = [ious[i] for i in orden]
            r = next((i + 1 for i, v in enumerate(ious_ord) if v >= 0.30), None)
            variantes[nombre].append(r)
        if ious:
            ejemplos.append((rj.stem, scs, ious))

    print(f"escenas: {len(variantes['base'])}")
    for nombre, rangos in variantes.items():
        a1 = sum(r == 1 for r in rangos)
        a3 = sum(r is not None for r in rangos)
        print(f"{nombre:12s} acierto@1={a1 / len(rangos):.2f} "
              f"acierto@3={a3 / len(rangos):.2f}  rangos={rangos}")

    print("\nejemplo de bandas (candidato 0 vs resto):")
    for nombre, scs, ious in ejemplos[:3]:
        print(f"  {nombre}: " + " | ".join(
            f"iou={i:.2f} cab={s['cabeza']:.2f} tor={s['torso']:.2f} "
            f"pie={s['piernas']:.2f} glo={s['global']:.2f}"
            for i, s in zip(ious[:4], scs[:4])))


if __name__ == "__main__":
    main()
