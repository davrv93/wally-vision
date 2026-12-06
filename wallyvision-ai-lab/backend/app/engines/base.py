from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..features import ReferenceProfile
from ..image_utils import bbox_list, downsample_heatmap


class RunCancelled(RuntimeError):
    pass


@dataclass
class Detection:
    bbox: list[float]
    score: float
    engine: str
    accepted: bool = True
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    scale: float = 1.0
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "bbox": bbox_list(self.bbox),
            "score": round(float(self.score), 5),
            "engine": self.engine,
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "scores": {k: round(float(v), 5) for k, v in self.scores.items()},
            "scale": round(float(self.scale), 4),
            "verification": self.verification,
        }


@dataclass
class EngineResult:
    engine: str
    status: str
    detections: list[Detection] = field(default_factory=list)
    top_k: list[Detection] = field(default_factory=list)
    heatmap: dict | None = None
    trace: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    message: str | None = None

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "status": self.status,
            "detections": [d.to_dict() for d in self.detections],
            "top_k": [d.to_dict() for d in self.top_k],
            "heatmap": self.heatmap,
            "trace": self.trace,
            "metrics": self.metrics,
            "limitations": self.limitations,
            "message": self.message,
        }


def heatmap_from_map(values: np.ndarray, width: int = 48, height: int = 30) -> dict:
    return downsample_heatmap(values, width=width, height=height)


class Engine:
    name = "base"
    label = "Base"
    description = ""
    scientific_basis = ""

    def __init__(self, params, weights=None):
        self.params = params
        self.weights = weights

    def check_cancel(self, cancel_event: threading.Event | None):
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("Ejecución cancelada por el usuario.")

    def timing(self, t0: float, phases: dict[str, float] | None = None) -> dict:
        now = time.perf_counter()
        out = {"total_engine_ms": round((now - t0) * 1000.0, 3)}
        if phases:
            out.update({k: round(float(v), 3) for k, v in phases.items()})
        return out


class SearchContext:
    def __init__(
        self,
        *,
        search_bgr: np.ndarray,
        target_bgr: np.ndarray,
        reference: ReferenceProfile,
        params,
        weights=None,
        cancel_event: threading.Event | None = None,
        run_id: str = "",
    ):
        self.search_bgr = search_bgr
        self.target_bgr = target_bgr
        self.reference = reference
        self.params = params
        self.weights = weights
        self.cancel_event = cancel_event
        self.run_id = run_id
