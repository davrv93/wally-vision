from .appearance import AppearanceEngine
from .bioinspired import BioinspiredEngine
from .embeddings import EmbeddingEngine
from .exhaustive import ExhaustiveEngine
from .geometry import GeometryEngine

ENGINES = {
    "exhaustive": ExhaustiveEngine,
    "appearance": AppearanceEngine,
    "geometry": GeometryEngine,
    "embeddings": EmbeddingEngine,
    "bioinspired": BioinspiredEngine,
}

ENGINE_LABELS = {
    "exhaustive": "A · Exhaustiva multiescala",
    "appearance": "B · Atención cromática y textura",
    "geometry": "C · Correspondencia geométrica",
    "embeddings": "D · Embeddings DINOv2",
    "bioinspired": "E · WallyVision bioinspirado",
}

__all__ = ["ENGINES", "ENGINE_LABELS"]
