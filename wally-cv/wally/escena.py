"""Generador de escenas "¿Dónde está Wally?" con verdad conocida.

Produce una imagen PNG y un JSON con la caja exacta donde quedó Wally. Esas
escenas son el banco de pruebas del detector: sin verdad conocida no se puede
medir nada, y conseguir fotos reales etiquetadas es justo la parte difícil.

La escena imita la estructura de los libros: multitud densa, perspectiva (los
personajes del fondo son más pequeños), objetos de playa y oclusiones parciales.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import sprite
from .sprite import WALLY

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"


# --------------------------------------------------------------------------- #
# Fondo
# --------------------------------------------------------------------------- #
def _gradiente(w: int, h: int, c1, c2) -> np.ndarray:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    a = np.array(c1, dtype=np.float32)[None, None, :]
    b = np.array(c2, dtype=np.float32)[None, None, :]
    return np.broadcast_to(a * (1 - t) + b * t, (h, w, 3)).astype(np.uint8)


def _fondo(rng: random.Random, W: int, H: int) -> Image.Image:
    horizonte = int(H * 0.42)
    arena_y = int(H * 0.48)

    cielo = _gradiente(W, arena_y, (132, 190, 226), (216, 236, 246))
    mar = _gradiente(W, horizonte - int(H * 0.34), (56, 132, 158), (96, 176, 186))
    arena = _gradiente(W, H - arena_y, (236, 216, 179), (206, 180, 142))

    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[:arena_y] = cielo
    arr[int(H * 0.34):horizonte] = mar
    arr[arena_y:] = arena

    # espuma del agua
    for _ in range(26):
        y = rng.randint(int(H * 0.35), horizonte)
        x0 = rng.randint(-50, W)
        largo = rng.randint(60, 320)
        arr[max(0, y):y + 2, max(0, x0):min(W, x0 + largo)] = (232, 244, 246)

    img = Image.fromarray(arr).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")

    # conos de arena / sombras suaves
    for _ in range(18):
        cx, cy = rng.randint(0, W), rng.randint(arena_y, H)
        rw, rh = rng.randint(40, 140), rng.randint(8, 26)
        d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=(196, 170, 132, 26))

    # toallas
    for _ in range(rng.randint(7, 12)):
        cx, cy = rng.randint(40, W - 40), rng.randint(arena_y + 60, H - 40)
        tw, th = rng.randint(70, 130), rng.randint(45, 85)
        color = rng.choice(sprite.PALETA)
        capa = Image.new("RGBA", (tw * 2, th * 2), (0, 0, 0, 0))
        dd = ImageDraw.Draw(capa)
        dd.rectangle([tw // 2, th // 2, tw // 2 + tw, th // 2 + th], fill=tuple(color) + (255,))
        for k in range(1, 4):
            yy = th // 2 + k * th // 4
            dd.rectangle([tw // 2, yy, tw // 2 + tw, yy + 6], fill=(250, 250, 245, 190))
        capa = capa.rotate(rng.uniform(-20, 20), resample=Image.BICUBIC, expand=False)
        # sombra
        d.ellipse([cx - tw // 2, cy - th // 3, cx + tw // 2, cy + th // 3], fill=(120, 100, 70, 40))
        img.alpha_composite(capa, (cx - tw // 2, cy - th // 2))

    # sombrillas
    for _ in range(rng.randint(4, 7)):
        cx = rng.randint(80, W - 80)
        cy = rng.randint(arena_y + 40, H - 120)
        r = rng.randint(65, 105)
        col_a, col_b = rng.choice(sprite.PALETA), (250, 248, 240)
        # sombra en el suelo, antes de dibujar el mástil y la lona
        d.ellipse([cx - r * 1.15, cy + r * 1.75, cx + r * 1.15, cy + r * 2.15],
                  fill=(96, 78, 54, 46))
        d.line([(cx, cy), (cx + rng.randint(-8, 8), cy + r * 2)], fill=(120, 110, 100, 255), width=4)
        for i in range(8):
            a0, a1 = 180 + i * 22.5, 180 + (i + 1) * 22.5
            d.pieslice([cx - r, cy - r, cx + r, cy + r], start=a0, end=a1,
                       fill=tuple(col_a if i % 2 == 0 else col_b) + (255,))
        # vuelo de la lona
        d.chord([cx - r, cy - r * 0.5, cx + r, cy + r * 0.6], start=0, end=180,
                fill=(255, 255, 255, 14))

    # nubes
    for _ in range(rng.randint(4, 8)):
        cx, cy = rng.randint(-40, W + 40), rng.randint(20, int(H * 0.24))
        for k in range(rng.randint(3, 6)):
            rw, rh = rng.randint(50, 130), rng.randint(18, 40)
            ox, oy = rng.randint(-70, 70), rng.randint(-14, 14)
            d.ellipse([cx + ox - rw, cy + oy - rh, cx + ox + rw, cy + oy + rh],
                      fill=(255, 255, 255, 105))

    # multitud lejana (textura, no cuenta como personaje)
    for _ in range(rng.randint(60, 110)):
        cx = rng.randint(0, W)
        cy = rng.randint(int(H * 0.40), int(H * 0.47))
        r = rng.randint(3, 7)
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  fill=tuple(rng.choice(sprite.PALETA)) + (150,))

    return img


# --------------------------------------------------------------------------- #
# Composición
# --------------------------------------------------------------------------- #
def _iob(a, b) -> float:
    """Intersección sobre la caja menor (evita solapamientos feos)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _caja_contenido(sprite_img: Image.Image, x: int, y: int) -> tuple:
    """Caja del personaje real (canal alfa), no la del lienzo con márgenes."""
    alfa = sprite_img.split()[-1]
    caja = alfa.getbbox()
    if caja is None:
        return (x, y, x + sprite_img.width, y + sprite_img.height)
    return (x + caja[0], y + caja[1], x + caja[2], y + caja[3])


def _pegar(img: Image.Image, sprite_img: Image.Image, cx: float, cy_pie: float):
    """Pega un sprite anclado por el centro-abajo. Devuelve su caja real."""
    x = int(round(cx - sprite_img.width / 2))
    y = int(round(cy_pie - sprite_img.height))
    img.alpha_composite(sprite_img, (x, y))
    return _caja_contenido(sprite_img, x, y)


def generar_escena(semilla: int, salida: Path, W: int = 1600, H: int = 1000,
                   n_personajes: int = 58, dificultad: str = "normal") -> dict:
    rng = random.Random(semilla)
    dificil = dificultad == "dificil"
    img = _fondo(rng, W, H)

    arriba, abajo = 0.38 * H, 0.99 * H

    def escala(y: float) -> float:
        return 0.55 + 0.45 * (y - arriba) / (abajo - arriba)

    cajas: list[tuple] = []
    pendientes: list[tuple] = []  # (y_pie, sprite_img, cx, es_wally)

    intentos = 0
    while len(pendientes) < n_personajes and intentos < n_personajes * 40:
        intentos += 1
        y = rng.uniform(arriba, abajo)
        alto = int(185 * escala(y) * rng.uniform(0.94, 1.06))
        cfg = sprite.personaje_aleatorio(rng, dificil)
        sp = sprite.dibujar_personaje(cfg, alto=alto)
        if rng.random() < 0.5:
            sp = sp.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC, expand=True)
        cx = rng.uniform(sp.width / 2 + 6, W - sp.width / 2 - 6)
        caja = (cx - sp.width / 2, y - sp.height, cx + sp.width / 2, y)
        if caja[1] < H * 0.33:
            continue
        if any(_iob(caja, c) > (0.30 if dificil else 0.18) for c in cajas):
            continue
        cajas.append(caja)
        pendientes.append((y, sp, cx, False))

    # ----- Wally en un hueco concurrido ------------------------------------
    mejor, mejor_vecinos = None, -1
    for _ in range(400):
        y = rng.uniform(arriba + 40, abajo - 10)
        alto = int(185 * escala(y))
        sp = sprite.dibujar_personaje(WALLY, alto=alto)
        sp = sp.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC, expand=True)
        cx = rng.uniform(sp.width / 2 + 10, W - sp.width / 2 - 10)
        caja = (cx - sp.width / 2, y - sp.height, cx + sp.width / 2, y)
        if caja[1] < H * 0.34:
            continue
        if any(_iob(caja, c) > 0.10 for c in cajas):
            continue
        radio = sp.height * 1.5
        vecinos = sum(1 for c in cajas
                      if abs((c[0] + c[2]) / 2 - cx) < radio and abs(c[3] - y) < radio)
        if vecinos > mejor_vecinos:
            mejor, mejor_vecinos = (y, sp, cx), vecinos

    if mejor is None:  # repliegue: no debería ocurrir
        y = rng.uniform(0.5 * H, 0.95 * H)
        sp = sprite.dibujar_personaje(WALLY, alto=int(185 * escala(y)))
        mejor = (y, sp, rng.uniform(200, W - 200))

    y_w, sp_w, cx_w = mejor
    x_w = int(round(cx_w - sp_w.width / 2))
    y_w_px = int(round(y_w - sp_w.height))
    caja_w = _caja_contenido(sp_w, x_w, y_w_px)
    pendientes.append((y_w, sp_w, cx_w, True))

    # Un señuelo delante que tape parcialmente a Wally (prueba de robustez).
    ocluido = False
    if rng.random() < (0.55 if dificil else 0.35):
        alto = int(185 * escala(min(abajo, y_w + 25)) * 1.05)
        sp = sprite.dibujar_personaje(sprite.personaje_aleatorio(rng, dificil), alto=alto)
        lado = rng.choice([-1, 1])
        cx = cx_w + lado * sp.width * 0.62
        caja = (cx - sp.width / 2, y_w + 12 - sp.height, cx + sp.width / 2, y_w + 12)
        caja_w2 = (max(caja[0], caja_w[0]), max(caja[1], caja_w[1]),
                   min(caja[2], caja_w[2]), min(caja[3], caja_w[3]))
        if caja_w2[2] > caja_w2[0] and caja_w2[3] > caja_w2[1]:
            area_int = (caja_w2[2] - caja_w2[0]) * (caja_w2[3] - caja_w2[1])
            area_w = (caja_w[2] - caja_w[0]) * (caja_w[3] - caja_w[1])
            if area_int / area_w < 0.35:
                pendientes.append((y_w + 12, sp, cx, False))
                ocluido = True

    # Del fondo al frente: los que están más abajo tapan a los de atrás.
    pendientes.sort(key=lambda t: t[0])
    for y, sp, cx, _es in pendientes:
        # sombra en el suelo
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse([cx - sp.width * 0.42, y - sp.height * 0.04,
                   cx + sp.width * 0.42, y + sp.height * 0.03],
                  fill=(90, 74, 52, 55))
        _pegar(img, sp, cx, y)

    # ----- post-proceso fotográfico ---------------------------------------
    img = img.convert("RGB").filter(ImageFilter.GaussianBlur(0.6))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.95, 1.10))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.92, 1.12))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(semilla).normal(0, 3.5, arr.shape)
    # viñeta
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    arr *= np.clip(1.06 - 0.14 * r ** 2, 0.75, 1.0)[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    salida.parent.mkdir(parents=True, exist_ok=True)
    img.save(salida, quality=92)

    meta = {
        "imagen": salida.name,
        "semilla": semilla,
        "ancho": W, "alto": H,
        "dificultad": dificultad,
        "n_personajes": len(pendientes),
        "ocluido": ocluido,
        "objetivo": {
            "x0": round(caja_w[0], 1), "y0": round(caja_w[1], 1),
            "x1": round(caja_w[2], 1), "y1": round(caja_w[3], 1),
        },
    }
    salida.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def generar_dataset(n: int, carpeta: Path, semilla0: int = 1,
                    dificultad: str = "normal", W: int = 1600, H: int = 1000) -> list[dict]:
    carpeta.mkdir(parents=True, exist_ok=True)
    metas = []
    for i in range(n):
        ruta = carpeta / f"escena_{i + 1:03d}.png"
        metas.append(generar_escena(semilla0 + i, ruta, W=W, H=H,
                                    n_personajes=58 if dificultad == "normal" else 64,
                                    dificultad=dificultad))
    return metas


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Genera escenas de prueba")
    ap.add_argument("-n", "--num", type=int, default=1)
    ap.add_argument("--carpeta", default=str(DATOS))
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--dificultad", choices=["normal", "dificil"], default="normal")
    a = ap.parse_args()
    for m in generar_dataset(a.num, Path(a.carpeta), a.semilla, a.dificultad):
        print(f"{m['imagen']}: objetivo {m['objetivo']}")
