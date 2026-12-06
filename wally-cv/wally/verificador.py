"""Verificador aprendido: HOG sobre Lab + SVM lineal.

Las pistas hechas a mano localizan bien pero no separan: en una multitud hay
decenas de camisas a rayas rojas y blancas. Este verificador recibe el recorte
del candidato (ya encuadrado) y aprende qué combinación de formas y colores
corresponde a Wally: gorro de borla, gafas, proporción de las rayas, vaqueros.

Se entrena con ejemplos del propio generador usando *minería de negativos
difíciles*: los negativos son los candidatos reales del detector que no son
Wally, no cajas al azar. Así el modelo aprende justo lo que le cuesta.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
MODELO = RAIZ / "modelos" / "verificador_wally.yml"
META = RAIZ / "modelos" / "verificador_wally.json"
TAM = (48, 80)          # ancho, alto del recorte normalizado
PASO = (8, 8)
CELDA = (8, 8)
BLOQUE = (16, 16)
BINS = 9


class VerificadorWally:
    def __init__(self, ruta: Path | str | None = None):
        self.hog = cv2.HOGDescriptor(_winSize=TAM, _blockSize=BLOQUE,
                                     _blockStride=PASO, _cellSize=CELDA,
                                     _nbins=BINS)
        self.svm = None
        self.signo = 1.0
        ruta = Path(ruta) if ruta else MODELO
        if ruta.exists():
            self.svm = cv2.ml.SVM_load(str(ruta))
            meta = ruta.with_suffix(".json")
            if meta.exists():
                self.signo = float(json.loads(meta.read_text()).get("signo", 1.0))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _lab(recorte_bgr: np.ndarray) -> list[np.ndarray]:
        recorte = cv2.resize(recorte_bgr, TAM, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB)
        return list(cv2.split(lab))

    def caracteristicas(self, recorte_bgr: np.ndarray) -> np.ndarray:
        """HOG de cada canal Lab concatenado (forma + color)."""
        partes = []
        for canal in self._lab(recorte_bgr):
            h = self.hog.compute(canal)
            partes.append(h.ravel())
        return np.concatenate(partes).astype(np.float32)

    def matriz(self, recortes: list[np.ndarray]) -> np.ndarray:
        return np.vstack([self.caracteristicas(r) for r in recortes])

    # ------------------------------------------------------------------ #
    def entrenar(self, X: np.ndarray, y: np.ndarray, C: float = 1.0) -> dict:
        self.svm = cv2.ml.SVM_create()
        self.svm.setType(cv2.ml.SVM_C_SVC)
        self.svm.setKernel(cv2.ml.SVM_LINEAR)
        self.svm.setC(C)
        self.svm.setTermCriteria((cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                                 2000, 1e-4))
        self.svm.train(X, cv2.ml.ROW_SAMPLE, y.astype(np.int32))
        _, salida = self.svm.predict(X)
        pred = (salida.ravel() > 0.5).astype(np.int32)

        # OpenCV devuelve el margen con el signo de su clase interna: se
        # calibra para que Wally quede siempre del lado positivo.
        margenes = self._margenes_crudos(X)
        de_pos = margenes[y == 1].mean()
        de_neg = margenes[y == 0].mean()
        self.signo = 1.0 if de_pos >= de_neg else -1.0
        return {"exactitud_entrenamiento": float((pred == y).mean()),
                "margen_positivos": float(de_pos * self.signo),
                "margen_negativos": float(de_neg * self.signo)}

    def guardar(self, ruta: Path | str | None = None) -> Path:
        ruta = Path(ruta) if ruta else MODELO
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.svm.save(str(ruta))
        ruta.with_suffix(".json").write_text(json.dumps({"signo": self.signo}))
        return ruta

    # ------------------------------------------------------------------ #
    def _margenes_crudos(self, X: np.ndarray) -> np.ndarray:
        _, salida = self.svm.predict(X, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        return salida.ravel().astype(np.float64)

    def margen(self, recorte_bgr: np.ndarray) -> float:
        if self.svm is None:
            return 0.0
        x = self.caracteristicas(recorte_bgr).reshape(1, -1)
        # sin la bandera se obtiene la etiqueta (0/1), no el margen del SVM
        return float(self._margenes_crudos(x)[0] * self.signo)

    def puntuar(self, recorte_bgr: np.ndarray) -> float:
        """Probabilidad aproximada (sigmoide del margen del SVM)."""
        m = self.margen(recorte_bgr)
        return float(1.0 / (1.0 + np.exp(-m)))
