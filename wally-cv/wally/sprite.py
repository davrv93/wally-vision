"""Dibujo de personajes tipo "¿Dónde está Wally?" con Pillow.

Cada personaje se dibuja en un lienzo normalizado de 100 x 170 unidades y se
renderiza con supersampling (x4) para que los bordes queden limpios. El
resultado es una imagen RGBA que la compositora de escenas pega sobre el fondo.

La razón de generar el arte por código (en vez de usar recortes) es tener la
verdad conocida exacta: al pegar el sprite sabemos su caja con precisión de
píxel, lo que permite medir el detector de forma objetiva.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

SS = 4  # supersampling
ANCHO_U, ALTO_U = 100, 170


def _u(v: float) -> int:
    return int(round(v * SS))


# --------------------------------------------------------------------------- #
# Patrones de tela
# --------------------------------------------------------------------------- #
def _pintar_patron(base: Image.Image, mascara: Image.Image, c1, c2, tipo: str,
                   sep: float = 9.0) -> None:
    """Rellena la silueta `mascara` con `c1` y un patrón en `c2`."""
    capa = Image.new("RGBA", base.size, tuple(c1) + (255,))
    d = ImageDraw.Draw(capa)
    paso = max(2, _u(sep))
    ancho, alto = capa.size

    if tipo == "rayas_h":
        for y in range(-paso, alto + paso, paso * 2):
            d.rectangle([0, y, ancho, y + paso], fill=tuple(c2) + (255,))
    elif tipo == "rayas_v":
        for x in range(-paso, ancho + paso, paso * 2):
            d.rectangle([x, 0, x + paso, alto], fill=tuple(c2) + (255,))
    elif tipo == "cuadros":
        for y in range(-paso, alto + paso, paso * 2):
            d.rectangle([0, y, ancho, y + paso], fill=tuple(c2) + (255,))
        for x in range(-paso, ancho + paso, paso * 2):
            d.rectangle([x, 0, x + paso, alto], fill=tuple(c2) + (255,))
    elif tipo == "lunares":
        radio = _u(sep * 0.32)
        for cy in range(0, alto + paso, paso):
            for cx in range(0, ancho + paso, paso):
                ox = paso // 2 if (cy // paso) % 2 else 0
                d.ellipse([cx + ox - radio, cy - radio,
                           cx + ox + radio, cy + radio], fill=tuple(c2) + (255,))
    base.paste(capa, (0, 0), mascara)


def _mascara(tam, dibujar) -> Image.Image:
    m = Image.new("L", tam, 0)
    dibujar(ImageDraw.Draw(m))
    return m


# --------------------------------------------------------------------------- #
# Configuración de un personaje
# --------------------------------------------------------------------------- #
@dataclass
class Personaje:
    piel: tuple = (242, 196, 160)
    pelo: tuple = (110, 72, 40)
    camisa_a: tuple = (60, 110, 170)
    camisa_b: tuple = (60, 110, 170)
    patron: str = "lisa"          # lisa | rayas_h | rayas_v | cuadros | lunares
    pantalon: tuple = (70, 80, 110)
    zapatos: tuple = (60, 45, 35)
    gorro: str = "ninguno"        # ninguno | bobble | gorra | pamela
    gorro_a: tuple = (200, 40, 45)
    gorro_b: tuple = (250, 250, 250)
    gafas: bool = False
    baston: bool = False
    brazos: str = "abajo"         # abajo | arriba | saludo
    ancho: float = 1.0            # corpulencia
    extra: dict = field(default_factory=dict)


WALLY = Personaje(
    piel=(242, 196, 160),
    pelo=(112, 74, 42),
    camisa_a=(196, 30, 38),
    camisa_b=(250, 250, 250),
    patron="rayas_h",
    pantalon=(52, 74, 122),
    zapatos=(74, 48, 32),
    gorro="bobble",
    gorro_a=(196, 30, 38),
    gorro_b=(250, 250, 250),
    gafas=True,
    baston=True,
    brazos="abajo",
)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def dibujar_personaje(cfg: Personaje, alto: int = 200) -> Image.Image:
    """Devuelve un RGBA con el personaje de cuerpo entero, ~`alto` px de alto."""
    tam = (ANCHO_U * SS, ALTO_U * SS)
    img = Image.new("RGBA", tam, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = ANCHO_U / 2
    ancho = cfg.ancho

    # ----- piernas ---------------------------------------------------------
    sep = 11 * ancho
    for lado in (-1, 1):
        x = cx + lado * sep * 0.55
        d.rounded_rectangle([_u(x - 8), _u(112), _u(x + 8), _u(152)],
                            radius=_u(5), fill=tuple(cfg.pantalon) + (255,))
        # zapato
        d.ellipse([_u(x - 9), _u(148), _u(x + 9), _u(162)],
                  fill=tuple(cfg.zapatos) + (255,))

    # ----- torso -----------------------------------------------------------
    torso = [_u(cx - 24 * ancho), _u(62), _u(cx + 24 * ancho), _u(118)]
    mascara_torso = _mascara(tam, lambda m: m.rounded_rectangle(
        torso, radius=_u(9), fill=255))
    if cfg.patron == "lisa":
        d.rounded_rectangle(torso, radius=_u(9), fill=tuple(cfg.camisa_a) + (255,))
    else:
        _pintar_patron(img, mascara_torso, cfg.camisa_a, cfg.camisa_b,
                       cfg.patron, sep=8.5)
    # sombra suave del cuello
    d.ellipse([_u(cx - 10), _u(60), _u(cx + 10), _u(70)],
              fill=tuple(cfg.piel) + (255,))

    # ----- brazos ----------------------------------------------------------
    hombro_y = 70
    for lado in (-1, 1):
        xh = cx + lado * 24 * ancho
        if cfg.brazos == "arriba":
            codo = (xh + lado * 6, 44)
            mano = (xh + lado * 4, 24)
        elif cfg.brazos == "saludo" and lado == 1:
            codo = (xh + lado * 10, 56)
            mano = (xh + lado * 16, 42)
        else:
            codo = (xh + lado * 3, 96)
            mano = (xh + lado * 2, 116)
        d.line([(_u(xh), _u(hombro_y)), (_u(codo[0]), _u(codo[1]))],
               fill=tuple(cfg.piel) + (255,), width=_u(9))
        d.line([(_u(codo[0]), _u(codo[1])), (_u(mano[0]), _u(mano[1]))],
               fill=tuple(cfg.piel) + (255,), width=_u(8))
        # manga corta con el patrón de la camisa
        mx = xh + lado * 3
        manga = [_u(min(xh, mx) - 6), _u(62), _u(max(xh, mx) + 6), _u(84)]
        m = _mascara(tam, lambda mm: mm.rounded_rectangle(manga, radius=_u(5), fill=255))
        if cfg.patron == "lisa":
            d.rounded_rectangle(manga, radius=_u(5), fill=tuple(cfg.camisa_a) + (255,))
            img.paste(Image.new("RGBA", tam, tuple(cfg.camisa_a) + (255,)), (0, 0), m)
        else:
            _pintar_patron(img, m, cfg.camisa_a, cfg.camisa_b, cfg.patron, sep=8.5)
        # mano
        d.ellipse([_u(mano[0] - 6), _u(mano[1] - 6), _u(mano[0] + 6), _u(mano[1] + 6)],
                  fill=tuple(cfg.piel) + (255,))

        if cfg.baston and lado == -1:
            d.line([(_u(mano[0]), _u(mano[1])), (_u(mano[0] - 6), _u(163))],
                   fill=(96, 62, 34, 255), width=_u(3))
            d.arc([_u(mano[0] - 10), _u(mano[1] - 12), _u(mano[0] + 4), _u(mano[1] + 2)],
                  start=150, end=300, fill=(96, 62, 34, 255), width=_u(3))

    # ----- cabeza ----------------------------------------------------------
    cy = 42
    # orejas
    for lado in (-1, 1):
        d.ellipse([_u(cx + lado * 15 - 3), _u(cy - 4), _u(cx + lado * 15 + 3), _u(cy + 5)],
                  fill=tuple(cfg.piel) + (255,))
    d.ellipse([_u(cx - 16), _u(cy - 18), _u(cx + 16), _u(cy + 20)],
              fill=tuple(cfg.piel) + (255,))
    # pelo (flequillo bajo el gorro)
    d.chord([_u(cx - 16), _u(cy - 20), _u(cx + 16), _u(cy + 6)],
            start=180, end=360, fill=tuple(cfg.pelo) + (255,))

    # ----- gorro -----------------------------------------------------------
    if cfg.gorro == "bobble":
        domo = _mascara(tam, lambda m: m.pieslice(
            [_u(cx - 18), _u(cy - 30), _u(cx + 18), _u(cy + 6)], start=180, end=360, fill=255))
        _pintar_patron(img, domo, cfg.gorro_a, cfg.gorro_b, "rayas_h", sep=5.0)
        d.rounded_rectangle([_u(cx - 18), _u(cy - 12), _u(cx + 18), _u(cy - 5)],
                            radius=_u(3), fill=tuple(cfg.gorro_a) + (255,))
        d.ellipse([_u(cx - 6), _u(cy - 34), _u(cx + 6), _u(cy - 22)],
                  fill=tuple(cfg.gorro_b) + (255,))
    elif cfg.gorro == "gorra":
        d.pieslice([_u(cx - 17), _u(cy - 26), _u(cx + 17), _u(cy + 2)],
                   start=180, end=360, fill=tuple(cfg.gorro_a) + (255,))
        d.rounded_rectangle([_u(cx - 4), _u(cy - 12), _u(cx + 24), _u(cy - 6)],
                            radius=_u(3), fill=tuple(cfg.gorro_a) + (255,))
    elif cfg.gorro == "pamela":
        d.ellipse([_u(cx - 28), _u(cy - 16), _u(cx + 28), _u(cy - 4)],
                  fill=tuple(cfg.gorro_a) + (255,))
        d.pieslice([_u(cx - 15), _u(cy - 26), _u(cx + 15), _u(cy - 2)],
                   start=180, end=360, fill=tuple(cfg.gorro_b) + (255,))

    # ----- cara ------------------------------------------------------------
    # ojos
    for lado in (-1, 1):
        d.ellipse([_u(cx + lado * 6 - 2), _u(cy - 2), _u(cx + lado * 6 + 2), _u(cy + 2)],
                  fill=(38, 32, 30, 255))
    # sonrisa
    d.arc([_u(cx - 7), _u(cy + 2), _u(cx + 7), _u(cy + 13)],
          start=20, end=160, fill=(120, 70, 55, 255), width=_u(1.6))
    # gafas
    if cfg.gafas:
        for lado in (-1, 1):
            d.ellipse([_u(cx + lado * 7 - 7), _u(cy - 7), _u(cx + lado * 7 + 7), _u(cy + 7)],
                      fill=(225, 240, 245, 90), outline=(45, 40, 38, 255), width=_u(1.6))
        d.line([_u(cx - 1), _u(cy), _u(cx + 1), _u(cy)], fill=(45, 40, 38, 255), width=_u(1.6))

    # ----- escalar al alto pedido -----------------------------------------
    factor = alto / tam[1]
    nuevo = (max(8, int(round(tam[0] * factor))), max(8, int(round(tam[1] * factor))))
    return img.resize(nuevo, Image.LANCZOS)


# --------------------------------------------------------------------------- #
# Señuelos
# --------------------------------------------------------------------------- #
PALETA = [
    (58, 112, 178), (46, 145, 120), (232, 168, 48), (150, 84, 170),
    (222, 108, 70), (86, 96, 110), (196, 120, 160), (120, 170, 60),
    (240, 210, 120), (70, 160, 190), (210, 90, 110), (140, 140, 90),
]
PIELES = [(242, 196, 160), (214, 160, 118), (176, 120, 78), (120, 80, 52),
          (250, 214, 180), (160, 105, 70)]
PELOS = [(112, 74, 42), (40, 34, 30), (222, 186, 90), (150, 90, 40),
         (200, 200, 200), (90, 50, 40), (170, 60, 40)]
ROPA_INF = [(52, 74, 122), (60, 60, 66), (150, 130, 100), (90, 110, 80),
            (210, 210, 205), (130, 70, 60), (100, 90, 140)]


def personaje_aleatorio(rng: random.Random, dificil: bool = False) -> Personaje:
    """Genera un señuelo. Con `dificil`, aparecen más negativos parecidos a Wally."""
    camisa = rng.choice(PALETA)
    patron = rng.choices(["lisa", "rayas_v", "cuadros", "lunares", "rayas_h"],
                         weights=[55, 12, 12, 12, 9])[0]
    camisa_b = tuple(min(255, c + rng.randint(60, 110)) for c in camisa) \
        if patron != "lisa" else camisa

    gorro = rng.choices(["ninguno", "gorra", "pamela", "bobble"],
                        weights=[50, 26, 18, 6])[0]
    gorro_a = rng.choice(PALETA)
    gorro_b = (250, 250, 245)

    p = Personaje(
        piel=rng.choice(PIELES), pelo=rng.choice(PELOS),
        camisa_a=camisa, camisa_b=camisa_b, patron=patron,
        pantalon=rng.choice(ROPA_INF), zapatos=rng.choice([(60, 45, 35), (30, 30, 30), (200, 200, 195)]),
        gorro=gorro, gorro_a=gorro_a, gorro_b=gorro_b,
        gafas=rng.random() < 0.22,
        baston=rng.random() < 0.08,
        brazos=rng.choices(["abajo", "arriba", "saludo"], weights=[72, 15, 13])[0],
        ancho=rng.uniform(0.88, 1.14),
    )

    # Negativos duros: camisa roja a rayas sin el resto del "uniforme" de Wally.
    if rng.random() < (0.22 if dificil else 0.12):
        p.camisa_a = (196, 30, 38)
        p.camisa_b = (250, 250, 250)
        p.patron = "rayas_h"
        p.gorro = rng.choice(["ninguno", "gorra", "pamela"])
        p.gorro_a = rng.choice(PALETA)
        p.pantalon = rng.choice(ROPA_INF)
        p.gafas = rng.random() < 0.25
    # Negativos duros de color: gorro rojo y blanco con camisa lisa.
    elif rng.random() < (0.08 if dificil else 0.03):
        p.gorro = "bobble"
        p.gorro_a = (196, 30, 38)
        p.gorro_b = (250, 250, 250)
        p.patron = "lisa"
        p.camisa_a = rng.choice([c for c in PALETA if c[0] < 150])
        p.camisa_b = p.camisa_a
    return p


# --------------------------------------------------------------------------- #
# Hoja de contactos para revisar el arte
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    rng = random.Random(7)
    fichas = [dibujar_personaje(WALLY, alto=320)]
    for _ in range(11):
        fichas.append(dibujar_personaje(personaje_aleatorio(rng), alto=320))

    hoja = Image.new("RGBA", (len(fichas) * 190, 380), (246, 244, 238, 255))
    for i, f in enumerate(fichas):
        hoja.alpha_composite(f, (i * 190 + (190 - f.width) // 2, 20))
    salida = sys.argv[1] if len(sys.argv) > 1 else "salidas/hoja_personajes.png"
    hoja.convert("RGB").save(salida)
    print("guardado", salida, hoja.size)
