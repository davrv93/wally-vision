"""Optional DINOv2 Small ONNX embedding extractor with an LRU cache.

The model is not bundled: run ``python scripts/download_models.py`` once. When
the file or ONNX Runtime is missing, the engine reports ``unavailable`` instead
of substituting a fake embedding.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .config import DINO_INPUT_SIZE, DINO_MODEL_FILENAME, MODEL_DIR

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class EmbeddingUnavailable(RuntimeError):
    pass


class _LRUCache:
    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            return None

    def put(self, key: str, value: np.ndarray) -> None:
        with self._lock:
            self._items[key] = value.astype(np.float32)
            self._items.move_to_end(key)
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)

    def clear(self):
        with self._lock:
            self._items.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._items),
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else None,
            }


def _l2(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).ravel()
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-9 else vec


class EmbeddingService:
    def __init__(self, model_path: Path | None = None, cache_capacity: int = 256):
        self.model_path = Path(model_path) if model_path else MODEL_DIR / DINO_MODEL_FILENAME
        self.cache = _LRUCache(cache_capacity)
        self._session = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._input_hw = (DINO_INPUT_SIZE, DINO_INPUT_SIZE)
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self.load_ms: float | None = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def status(self) -> dict:
        return {
            "name": "DINOv2 Small (ONNX, ONNX Runtime CPU)",
            "available": self.available,
            "loaded": self._session is not None,
            "model_path": str(self.model_path),
            "size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 1)
            if self.model_path.is_file() else None,
            "cache": self.cache.stats(),
            "load_error": self._load_error,
            "download_hint": "python scripts/download_models.py" if not self.available else None,
        }

    def _load(self):
        if self._session is not None:
            return
        if not self.available:
            raise EmbeddingUnavailable(
                "DINOv2 Small no está instalado. Ejecute scripts/download_models.py."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise EmbeddingUnavailable("onnxruntime no está instalado.") from exc

        with self._lock:
            if self._session is not None:
                return
            t0 = time.perf_counter()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            except Exception as exc:  # pragma: no cover - model-specific
                self._load_error = f"No se pudo cargar el modelo: {exc}"
                raise EmbeddingUnavailable(self._load_error) from exc
            inp = session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self._input_hw = (shape[2], shape[3])
            outputs = session.get_outputs()
            preferred = ["pooler_output", "last_hidden_state", "logits"]
            self._output_name = outputs[0].name
            for name in preferred:
                if any(o.name == name for o in outputs):
                    self._output_name = name
                    break
            self._session = session
            self.load_ms = (time.perf_counter() - t0) * 1000.0

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        h, w = self._input_hw
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _MEAN) / _STD
        return np.transpose(arr, (2, 0, 1))

    @staticmethod
    def crop_key(rgb: np.ndarray) -> str:
        small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
        h = hashlib.blake2b(digest_size=16)
        h.update(small.tobytes())
        h.update(str(rgb.shape).encode())
        return h.hexdigest()

    def embed_batch(self, rgbs: list[np.ndarray], batch_size: int = 8) -> tuple[np.ndarray, dict]:
        self._load()
        if not rgbs:
            return np.zeros((0, 1), np.float32), {"cache_hits": 0, "cache_misses": 0, "inference_ms": 0.0}
        keys = [self.crop_key(x) for x in rgbs]
        out: list[np.ndarray | None] = [self.cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(out) if v is None]
        inference_ms = 0.0
        if missing:
            t0 = time.perf_counter()
            assert self._session is not None and self._input_name and self._output_name
            for start in range(0, len(missing), batch_size):
                idxs = missing[start:start + batch_size]
                batch = np.stack([self._preprocess(rgbs[i]) for i in idxs]).astype(np.float32)
                outputs = self._session.run([self._output_name], {self._input_name: batch})
                raw = np.asarray(outputs[0], dtype=np.float32)
                if raw.ndim == 3:
                    pooled = raw.mean(axis=1)
                elif raw.ndim == 2:
                    pooled = raw
                else:
                    pooled = raw.reshape(raw.shape[0], -1)
                for j, i in enumerate(idxs):
                    vec = _l2(pooled[j])
                    self.cache.put(keys[i], vec)
                    out[i] = vec
            inference_ms = (time.perf_counter() - t0) * 1000.0
        vectors = np.stack([v for v in out if v is not None]) if any(v is not None for v in out) else np.zeros((0, 1), np.float32)
        meta = {
            "cache_hits": len(rgbs) - len(missing),
            "cache_misses": len(missing),
            "inference_ms": round(inference_ms, 3),
            "cache": self.cache.stats(),
        }
        return vectors, meta

    def embed_one(self, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        vecs, meta = self.embed_batch([rgb])
        return vecs[0], meta

    def clear_cache(self):
        self.cache.clear()


embedding_service = EmbeddingService()
