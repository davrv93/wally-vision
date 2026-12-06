"""Detector de Wally con OpenCV: propuesta gruesa + refinamiento + verificación.

La idea central: Wally no es "un píxel rojo", es una *combinación* de señales.

  1. Pista de color  -> mapa denso de "camisa a rayas rojas y blancas" con un
     filtro de banda (kernel alternante) sobre la máscara roja. Responde en
     cualquier camisa a rayas: es una excelente *propuesta*, mala decisión.
  2. Pista de forma  -> template matching multi-escala y multi-ángulo sobre una
     imagen de características (bordes + rojo + blanco). Aporta la silueta:
     gorro de borla, gafas, bastón, proporciones.
  3. Refinamiento    -> cada candidato se re-busca en su entorno con escalas
     finas; la correlación es muy sensible al tamaño (un 10% de error la hunde)
     y la rejilla gruesa no siempre acierta.
  4. Verificación    -> correlación del reparto de color (Lab, rejilla 32x54)
     con búsqueda de alineación. Un gorro azul o unos vaqueros rojos la hunden.
  5. Fusión y NMS    -> la forma propone; el color, la coherencia de escala
     (periodo real de las rayas frente al tamaño de plantilla) y el reparto de
     color deciden. Después se eliminan duplicados por solapamiento y por
     distancia entre centros.

Todo el análisis se hace a un ancho fijo para que el coste no dependa del
tamaño de la foto; las cajas se devuelven en coordenadas originales.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import sprite
from .sprite import WALLY

ANCHO_ANALISIS = 960


# --------------------------------------------------------------------------- #
# Características
# --------------------------------------------------------------------------- #
def caracteristicas(bgr: np.ndarray) -> np.ndarray:
    """Bordes normalizados + máscara roja + máscara blanca (3 canales float)."""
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


def mascara_roja(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return (((h < 12) | (h > 168)) & (s > 90) & (v > 45)).astype(np.uint8)


def respuesta_rayas(bgr: np.ndarray) -> np.ndarray:
    """Mapa denso de "bandas horizontales rojas/blancas" (pista de color).

    Para cada periodo posible `p` se convoluciona la máscara roja con un kernel
    de filas [+1]*p / [-1]*p y se normaliza por la cantidad de rojo local, de
    modo que el valor mide *alternancia*, no cantidad de rojo.
    """
    rojo = mascara_roja(bgr).astype(np.float32)
    alto_img = rojo.shape[0]
    mejor = np.zeros_like(rojo)
    for p in (3, 4, 5, 6, 8, 10):
        if 2 * p >= alto_img:
            continue
        kern = np.concatenate([np.ones((p, 1), np.float32),
                               -np.ones((p, 1), np.float32)])
        num = cv2.filter2D(rojo, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(rojo, cv2.CV_32F, np.ones_like(kern),
                           borderType=cv2.BORDER_REFLECT)
        r = np.clip(num / (den + 0.6), 0, 1)
        r *= np.clip(den / (2.0 * p), 0, 1)  # exige rojo suficiente
        mejor = np.maximum(mejor, r)
    return cv2.GaussianBlur(mejor, (0, 0), 1.5)


def periodo_dominante(ventana_roja: np.ndarray) -> tuple[float, float]:
    """Periodo vertical (px) de las bandas rojas dentro de una ventana.

    Permite comprobar que una plantilla de tamaño H encaja con la ropa que hay
    debajo: en el sprite, un periodo completo mide H/10 px. Si la plantilla es
    la mitad de grande que el personaje real, las rayas lo delatan.
    """
    perfil = ventana_roja.mean(axis=1).astype(np.float32)
    n = perfil.size
    if n < 12:
        return 0.0, 0.0
    perfil = perfil - perfil.mean()
    # se elimina la tendencia lenta (gorro arriba, piernas abajo) para que el
    # pico no caiga en "media ventana" en vez de en el periodo de las rayas
    suave = cv2.blur(perfil.reshape(-1, 1), (1, max(3, n // 4))).ravel()
    perfil = perfil - suave
    ventana = np.hanning(n).astype(np.float32)
    esp = np.abs(np.fft.rfft(perfil * ventana))
    freqs = np.fft.rfftfreq(n)
    if esp.sum() <= 1e-6:
        return 0.0, 0.0
    mascara = (freqs > 0) & (freqs <= 1 / 3) & (freqs >= 1 / (n / 2))
    if not mascara.any():
        return 0.0, 0.0
    idx = np.argmax(np.where(mascara, esp, 0))
    periodo = 1.0 / freqs[idx] if freqs[idx] > 0 else 0.0
    fuerza = float(esp[idx] / (np.median(esp[mascara]) + 1e-6))
    return float(periodo), fuerza


# --------------------------------------------------------------------------- #
# Plantillas
# --------------------------------------------------------------------------- #
def _plantilla(alto: int, angulo: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Devuelve (características, máscara, caja de contenido) del sprite."""
    sp = sprite.dibujar_personaje(WALLY, alto=alto)
    if angulo:
        sp = sp.rotate(angulo, resample=Image.BICUBIC, expand=True)
    rgba = np.array(sp)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    feat = caracteristicas(bgr)
    alfa = (rgba[:, :, 3] > 128).astype(np.float32)
    interior = cv2.erode(alfa, np.ones((3, 3), np.uint8))
    feat *= interior[..., None]
    ys, xs = np.nonzero(interior)
    caja = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return feat, interior, caja


def _plantilla_cabeza(alto: int, angulo: float):
    """Plantilla de la cabeza (gorro + gafas + cara) y su desplazamiento.

    La cabeza es la parte menos ocluida de un personaje en una multitud y la más
    distintiva de Wally: gorro de borla a rayas rojas y blancas + gafas.
    """
    feat, mascara, caja = _plantilla(alto, angulo)
    h = max(8, int(round(feat.shape[0] * 0.40)))
    ys, xs = np.nonzero(mascara[:h])
    if len(xs) == 0:
        return feat, mascara, caja, (0, 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return feat[:h, x0:x1], mascara[:h, x0:x1], caja, (x0, 0)


# --------------------------------------------------------------------------- #
# Resultados
# --------------------------------------------------------------------------- #
@dataclass
class Deteccion:
    x0: int
    y0: int
    x1: int
    y1: int
    puntaje: float
    p_forma: float
    p_color: float
    alto: int
    angulo: float = 0.0
    periodo: float = 0.0
    fuerza: float = 0.0
    coherencia: float = 1.0
    p_layout: float = 0.0
    p_verif: float = 0.0

    @property
    def caja(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1

    @property
    def centro(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def iou(self, otra) -> float:
        ix = max(0, min(self.x1, otra[2]) - max(self.x0, otra[0]))
        iy = max(0, min(self.y1, otra[3]) - max(self.y0, otra[1]))
        inter = ix * iy
        if not inter:
            return 0.0
        a = (self.x1 - self.x0) * (self.y1 - self.y0)
        b = (otra[2] - otra[0]) * (otra[3] - otra[1])
        return inter / (a + b - inter)


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class DetectorWally:
    def __init__(self, pesos: tuple[float, float] = (0.72, 0.28),
                 angulos: tuple[float, ...] = (-6.0, 0.0, 6.0),
                 angulos_mapa: tuple[float, ...] = (0.0,),
                 n_escalas: int = 8, umbral: float = 0.25,
                 normalizar_escala: bool = False,
                 modo_fusion: str = "producto",
                 usar_coherencia: bool = True,
                 usar_layout: bool = True,
                 usar_cabeza: bool = False,
                 usar_verificador: bool = True,
                 refinar: int = 80):
        self.pesos = pesos
        self.angulos = angulos
        self.angulos_mapa = angulos_mapa
        self.n_escalas = n_escalas
        self.umbral = umbral
        self.normalizar_escala = normalizar_escala
        self.modo_fusion = modo_fusion
        self.usar_coherencia = usar_coherencia
        self.usar_layout = usar_layout
        self.usar_cabeza = usar_cabeza
        self.usar_verificador = usar_verificador
        self.refinar = refinar
        self._verif = None
        self._cache: dict = {}
        self._layout = None

    # ------------------------------------------------------------------ #
    def _plantilla(self, alto: int, angulo: float, region: str = "cuerpo"):
        clave = (region, int(alto), float(angulo))
        if clave not in self._cache:
            if region == "cabeza":
                self._cache[clave] = _plantilla_cabeza(clave[1], clave[2])
            else:
                f, m, c = _plantilla(clave[1], clave[2])
                self._cache[clave] = (f, m, c, (0, 0))
        return self._cache[clave]

    # ------------------------------------------------------------------ #
    def _mapas(self, bgr: np.ndarray, region: str = "cuerpo") -> dict:
        """Mapas de respuesta a resolución de análisis."""
        ancho_o = bgr.shape[1]
        f = min(1.0, ANCHO_ANALISIS / ancho_o)
        img = cv2.resize(bgr, None, fx=f, fy=f,
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        alto, ancho = img.shape[:2]

        feat = caracteristicas(img)
        color = respuesta_rayas(img)
        rojo = mascara_roja(img)

        h_min = max(36, int(alto * 0.065))
        h_max = int(min(alto * 0.30, alto * 0.62))
        altos = np.unique(np.geomspace(h_min, h_max, self.n_escalas)
                          .round().astype(int))

        mapa_forma = np.zeros((alto, ancho), np.float32)
        idx_escala = np.zeros((alto, ancho), np.int16)
        cajas_escala: list[tuple] = []
        offsets_escala: list[tuple] = []

        for k, alto_t in enumerate(altos):
            respuestas, cajas, tam_pl = [], [], (0, 0)
            for angulo in self.angulos_mapa:
                t, mascara, caja, off = self._plantilla(int(alto_t), angulo, region)
                if t.shape[0] >= alto or t.shape[1] >= ancho:
                    continue
                r = cv2.matchTemplate(feat, t, cv2.TM_CCOEFF_NORMED, mask=mascara)
                r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
                respuestas.append(r)
                cajas.append((caja, off))
                tam_pl = (t.shape[1], t.shape[0])
            if not respuestas:
                cajas_escala.append((0, 0, int(alto_t * 0.59), int(alto_t)))
                offsets_escala.append((0, 0))
                continue
            # cada ángulo da un mapa distinto: se recortan a la forma común
            h_comun = min(r.shape[0] for r in respuestas)
            w_comun = min(r.shape[1] for r in respuestas)
            resp = np.max(np.stack([r[:h_comun, :w_comun] for r in respuestas]), axis=0)

            # compuerta de textura, anclada arriba-izquierda (la respuesta (y,x)
            # describe la ventana que empieza en (y,x))
            energia = cv2.boxFilter(feat[:, :, 0], -1, tam_pl, normalize=True,
                                    anchor=(0, 0))[:h_comun, :w_comun]
            resp = resp * np.clip((energia - 0.03) / 0.07, 0, 1)
            if self.normalizar_escala:
                pr = float(np.percentile(resp, 99.9))
                resp = resp / max(pr, 0.20)

            ventana = mapa_forma[:h_comun, :w_comun]
            mejor = resp > ventana
            ventana[mejor] = resp[mejor]
            idx_escala[:h_comun, :w_comun][mejor] = k
            caja, off = cajas[min(len(cajas) - 1, len(cajas) // 2)]
            cajas_escala.append(caja)
            offsets_escala.append(off)

        return {"region": region, "forma": np.maximum(mapa_forma, 0.0),
                "color": color, "idx": idx_escala, "altos": altos, "factor": f,
                "analisis": img, "rojo": rojo, "cajas": cajas_escala,
                "offsets": offsets_escala, "feat": feat, "tam": (ancho, alto)}

    # ------------------------------------------------------------------ #
    def _verificador(self):
        if self._verif is None:
            self._verif = False
            if self.usar_verificador:
                try:
                    from .verificador import VerificadorWally
                    v = VerificadorWally()
                    if v.svm is not None:
                        self._verif = v
                except Exception:
                    pass
        return self._verif or None

    @staticmethod
    def _normalizar(mapa: np.ndarray, p: float) -> np.ndarray:
        return mapa / (p + 1e-6)

    @staticmethod
    def _peaks(m: dict, c_n: np.ndarray, umbral_rel: float,
               limite: int) -> list[dict]:
        """Máximos locales del mapa fusionado, ya convertidos a cajas."""
        p_forma = float(np.percentile(m["forma"], 99.9)) + 1e-6
        t_n = m["forma"] / p_forma
        fusion = t_n * (0.25 + 0.75 * np.clip(c_n, 0, 1.2))

        # núcleo pequeño: en una multitud los personajes están a ~20-40 px y
        # un núcleo grande hace que el vecino más fuerte se coma al bueno
        nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        umbral = umbral_rel * float(fusion.max() + 1e-6)
        picos = (fusion >= cv2.dilate(fusion, nucleo) - 1e-6) & (fusion > umbral)
        ys, xs = np.nonzero(picos)
        if len(ys) == 0:
            return []
        orden = np.argsort(fusion[ys, xs])[::-1]
        ys, xs = ys[orden], xs[orden]

        salida = []
        for y, x in zip(ys[:limite], xs[:limite]):
            k = int(m["idx"][y, x])
            bx0, by0, bx1, by1 = m["cajas"][min(k, len(m["cajas"]) - 1)]
            ox, oy = m["offsets"][min(k, len(m["offsets"]) - 1)]
            pu = int(m["altos"][min(k, len(m["altos"]) - 1)])
            # el recorte de cabeza empieza en la columna ox del template: para
            # obtener el template completo hay que restarla, no sumarla
            bx = x - ox
            by = y - oy
            salida.append({
                "score": float(fusion[y, x]), "x": int(bx), "y": int(by),
                "caja": (bx + bx0, by + by0, bx + bx1, by + by1),
                "alto": pu, "t_n": float(t_n[y, x]), "origen": m["region"],
            })
        return salida

    def _refinar_candidato(self, feat, centro, alto_est: float):
        """Busca el personaje en una ventana centrada, con la altura estimada.

        Se prueban tres escalas alrededor de la estimación y los ángulos
        habituales. La ventana es pequeña, así que es barato y permite hacerse
        con decenas de candidatos por imagen.
        """
        cx, cy = centro
        ancho_est = alto_est * 0.59
        rx0 = max(0, int(cx - ancho_est * 0.85))
        ry0 = max(0, int(cy - alto_est * 0.70))
        rx1 = min(feat.shape[1], int(cx + ancho_est * 0.85))
        ry1 = min(feat.shape[0], int(cy + alto_est * 0.70))
        roi = feat[ry0:ry1, rx0:rx1]
        if roi.size == 0:
            return None

        mejor = None
        for s in (0.88, 1.0, 1.13):
            alto_t = int(round(alto_est * s))
            if alto_t < 24 or alto_t >= roi.shape[0] or alto_t * 0.59 >= roi.shape[1]:
                continue
            for angulo in self.angulos:
                t, mascara, cajita, _off = self._plantilla(alto_t, angulo, "cuerpo")
                if t.shape[0] >= roi.shape[0] or t.shape[1] >= roi.shape[1]:
                    continue
                r = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED, mask=mascara)
                r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, v, _, loc = cv2.minMaxLoc(r)
                if mejor is None or v > mejor[0]:
                    mejor = (float(v), rx0 + loc[0], ry0 + loc[1], alto_t,
                             angulo, cajita)
        return mejor

    # ------------------------------------------------------------------ #
    def _layout_ref(self):
        if self._layout is None:
            sp = sprite.dibujar_personaje(WALLY, alto=54)
            rgba = np.array(sp)
            rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
            self._layout = (lab, rgba[:, :, 3] > 128)
        return self._layout

    def _score_layout(self, recorte_bgr: np.ndarray) -> float:
        """NCC del reparto de color del recorte contra el sprite de referencia."""
        ref_lab, mascara = self._layout_ref()
        if recorte_bgr.size == 0:
            return 0.0
        crop = cv2.resize(recorte_bgr, (ref_lab.shape[1], ref_lab.shape[0]),
                          interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        a = lab[mascara] - lab[mascara].mean(0)
        b = ref_lab[mascara] - ref_lab[mascara].mean(0)
        num = float((a * b).sum())
        den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-6
        return num / den

    def _layout_alineado(self, bgr: np.ndarray, caja, radio: int = 4) -> float:
        """Prueba pequeños desplazamientos y se queda con el mejor encaje."""
        x0, y0, x1, y1 = caja
        mejor = -1.0
        for dy in range(-radio, radio + 1, 2):
            for dx in range(-radio, radio + 1, 2):
                cx0, cy0 = x0 + dx, y0 + dy
                cx1, cy1 = x1 + dx, y1 + dy
                if cx0 < 0 or cy0 < 0 or cx1 > bgr.shape[1] or cy1 > bgr.shape[0]:
                    continue
                s = self._score_layout(bgr[cy0:cy1, cx0:cx1])
                if s > mejor:
                    mejor = s
        return max(0.0, mejor)

    # ------------------------------------------------------------------ #
    def analizar(self, bgr: np.ndarray, top_k: int = 5,
                 mapa_fusion: bool = False):
        m = self._mapas(bgr)
        p_color = float(np.percentile(m["color"], 99.9)) + 1e-6
        c_n = self._normalizar(m["color"], p_color)
        p_forma = float(np.percentile(m["forma"], 99.9)) + 1e-6
        t_n = self._normalizar(m["forma"], p_forma)

        if self.modo_fusion == "producto":
            fusion = t_n * (0.25 + 0.75 * np.clip(c_n, 0, 1.2))
        else:
            wt, wc = self.pesos
            fusion = wt * t_n + wc * c_n

        candidatos = self._peaks(m, c_n, self.umbral, limite=self.refinar)
        if self.usar_cabeza:
            mh = self._mapas(bgr, "cabeza")
            candidatos += self._peaks(mh, c_n, self.umbral, limite=40)

        factor = m["factor"]
        rojo = m["rojo"]
        feat = m["feat"]
        alto_img = rojo.shape[0]

        # ---- fase 1: barata, para todos los candidatos -----------------------
        # posición + escala (estimada por las rayas) + coherencia de tamaño
        parciales: list[tuple[float, dict]] = []
        for c in candidatos:
            x0, y0, x1, y1 = c["caja"]
            w_vent = max(12, int((x1 - x0) * 1.4))
            h_vent = max(18, int((y1 - y0) * 1.4))
            ccx, ccy = int((x0 + x1) / 2), int((y0 + y1) / 2)
            wx0 = max(0, ccx - w_vent // 2); wy0 = max(0, ccy - h_vent // 2)
            wx1 = min(rojo.shape[1], ccx + w_vent // 2)
            wy1 = min(rojo.shape[0], ccy + h_vent // 2)
            periodo, fuerza = periodo_dominante(rojo[wy0:wy1, wx0:wx1])
            alto_est = float(c["alto"])
            if fuerza > 0.20 and periodo > 0:
                alto_est = float(np.clip(periodo * 10.0, 24, alto_img * 0.55))

            ref = self._refinar_candidato(feat, (ccx, ccy), alto_est)
            if ref is None:
                continue
            v, xr, yr, alto_t, angulo, cajita = ref
            caja = (xr + cajita[0], yr + cajita[1],
                    xr + cajita[2], yr + cajita[3])

            cx0, cy0, cx1, cy1 = [int(t) for t in caja]
            cx0 = max(0, cx0); cy0 = max(0, cy0)
            cx1 = min(rojo.shape[1], cx1); cy1 = min(rojo.shape[0], cy1)
            if cx1 - cx0 < 4 or cy1 - cy0 < 6:
                continue

            ventana_roja = rojo[cy0:cy1, cx0:cx1]
            cmax = float(c_n[cy0:cy1, cx0:cx1].max())
            periodo, fuerza = periodo_dominante(ventana_roja)
            esperado = alto_t / 10.0
            if not self.usar_coherencia:
                coherencia = 1.0
            elif fuerza > 0.15 and periodo > 0 and esperado > 0:
                err = abs(math.log(periodo / esperado))
                coherencia = math.exp(-(err / 0.35) ** 2)
            else:
                coherencia = 0.55
            peso_coh = (0.15 + 0.85 * coherencia) if fuerza > 0.15 else 0.55

            t_val = max(0.0, v)
            if self.modo_fusion == "producto":
                base = t_val * (0.25 + 0.75 * min(cmax, 1.2))
            else:
                base = self.pesos[0] * t_val + self.pesos[1] * cmax

            parciales.append((base * peso_coh, {
                "caja": (cx0, cy0, cx1, cy1), "t_val": t_val, "cmax": cmax,
                "alto_t": alto_t, "angulo": angulo, "periodo": periodo,
                "fuerza": fuerza, "coherencia": coherencia,
            }))

        parciales.sort(key=lambda t: t[0], reverse=True)

        # ---- fase 2: cara, sólo para los mejores -----------------------------
        # layout de color + verificador HOG/SVM sobre el recorte original
        verif = self._verificador()
        finales: list[Deteccion] = []
        for pun, d in parciales[:36]:
            cx0, cy0, cx1, cy1 = d["caja"]
            layout, peso_layout = 0.0, 1.0
            if self.usar_layout:
                layout = self._layout_alineado(m["analisis"], (cx0, cy0, cx1, cy1),
                                               radio=4)
                peso_layout = 0.35 + 0.65 * max(0.0, layout)

            p_wally, peso_verif = 0.0, 1.0
            if verif is not None:
                # el verificador se entrenó con recortes a resolución original
                rx0, ry0 = int(cx0 / factor), int(cy0 / factor)
                rx1, ry1 = int(cx1 / factor), int(cy1 / factor)
                recorte = bgr[max(0, ry0):ry1, max(0, rx0):rx1]
                if recorte.size:
                    p_wally = verif.puntuar(recorte)
                    peso_verif = 0.15 + 0.85 * p_wally

            finales.append(Deteccion(
                int(cx0 / factor), int(cy0 / factor),
                int(cx1 / factor), int(cy1 / factor),
                float(pun * peso_layout * peso_verif),
                float(d["t_val"]), d["cmax"], d["alto_t"], d["angulo"],
                d["periodo"], d["fuerza"], d["coherencia"], layout, p_wally))

        finales.sort(key=lambda x: x.puntaje, reverse=True)
        elegidos: list[Deteccion] = []
        for c in finales:
            if len(elegidos) >= top_k:
                break
            if c.x1 - c.x0 < 8:
                continue
            duplicado = False
            for e in elegidos:
                if (c.iou(e.caja) > 0.25
                        or math.hypot(c.centro[0] - e.centro[0],
                                      c.centro[1] - e.centro[1])
                        < 0.55 * max(c.x1 - c.x0, c.y1 - c.y0)):
                    duplicado = True
                    break
            if not duplicado:
                elegidos.append(c)

        if mapa_fusion:
            return elegidos, {"forma": t_n, "color": c_n, "fusion": fusion,
                              "escala": m["idx"], "altos": m["altos"],
                              "factor": factor, "tam_analisis": m["tam"]}
        return elegidos

    def detectar(self, bgr: np.ndarray, top_k: int = 5) -> list[Deteccion]:
        return self.analizar(bgr, top_k=top_k)


# --------------------------------------------------------------------------- #
# Dibujo
# --------------------------------------------------------------------------- #
def anotar(bgr: np.ndarray, detecciones: list[Deteccion],
           objetivo: tuple | None = None, mostrar_puntajes: bool = True) -> np.ndarray:
    img = bgr.copy()
    alto, ancho = img.shape[:2]
    grosor = max(2, int(round(min(alto, ancho) / 380)))

    if objetivo is not None:
        x0, y0, x1, y1 = (int(v) for v in objetivo)
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 200, 60), grosor)
        cv2.putText(img, "verdad", (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (60, 200, 60), 2, cv2.LINE_AA)

    for i, d in enumerate(detecciones):
        color = (32, 32, 235) if i == 0 else (40, 150, 240)
        cv2.rectangle(img, (d.x0, d.y0), (d.x1, d.y1), color, grosor + 1)
        if mostrar_puntajes:
            texto = f"#{i + 1} {d.puntaje:.2f}"
            (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ytxt = d.y0 - 8 if d.y0 > 24 else d.y1 + th + 8
            cv2.rectangle(img, (d.x0, ytxt - th - 4), (d.x0 + tw + 8, ytxt + 4),
                          color, -1)
            cv2.putText(img, texto, (d.x0 + 4, ytxt), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def panel_pistas(bgr: np.ndarray, mapas: dict, detecciones: list[Deteccion]) -> np.ndarray:
    """Figura 2x2: imagen, pista de color, pista de forma y fusión."""
    ancho = bgr.shape[1]
    f = min(1.0, 760 / ancho)
    base = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    def colorizado(mapa, nombre):
        m = cv2.resize(mapa, (base.shape[1], base.shape[0]))
        m = np.clip(m / (np.percentile(m, 99.5) + 1e-6), 0, 1)
        calor = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        mezcla = cv2.addWeighted(base, 0.35, calor, 0.85, 0)
        cv2.putText(mezcla, nombre, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return mezcla

    paneles = [base,
               colorizado(mapas["color"], "1. pista de color (rayas)"),
               colorizado(mapas["forma"], "2. pista de forma (template)"),
               colorizado(mapas["fusion"], "3. fusion")]
    gx = paneles[3].shape[1] / ancho
    for d in detecciones:
        cv2.rectangle(paneles[3], (int(d.x0 * gx), int(d.y0 * gx)),
                      (int(d.x1 * gx), int(d.y1 * gx)), (0, 255, 0), 2)
    return np.vstack([np.hstack(paneles[:2]), np.hstack(paneles[2:])])


if __name__ == "__main__":
    import sys

    ruta = sys.argv[1] if len(sys.argv) > 1 else "datos/prueba/escena_001.png"
    img = cv2.imread(ruta)
    det = DetectorWally()
    res = det.detectar(img, top_k=3)
    for d in res:
        print(f"{d.puntaje:.3f} forma={d.p_forma:.2f} color={d.p_color:.2f} "
              f"layout={d.p_layout:.2f} per={d.periodo:.1f} f={d.fuerza:.1f} "
              f"coh={d.coherencia:.2f} {d.caja}")
    cv2.imwrite("salidas/_prueba.png", anotar(img, res))
