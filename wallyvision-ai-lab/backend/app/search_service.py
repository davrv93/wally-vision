from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np
import psutil
from PIL import Image

from .config import APP_VERSION
from .database import db
from .embeddings import embedding_service
from .engines import ENGINES, ENGINE_LABELS
from .engines.base import EngineResult, RunCancelled, SearchContext
from .features import ReferenceProfile
from .image_utils import clamp_bbox
from .schemas import SearchParams

_cancel_lock = threading.Lock()
_cancel_events: dict[str, threading.Event] = {}


def new_run_id() -> str:
    return uuid.uuid4().hex


def register_cancel(run_id: str | None = None) -> tuple[str, threading.Event]:
    with _cancel_lock:
        rid = run_id if run_id and run_id not in _cancel_events else new_run_id()
        event = threading.Event()
        _cancel_events[rid] = event
        # Keep the registry bounded in long-lived sessions.
        if len(_cancel_events) > 200:
            for key in list(_cancel_events)[:-100]:
                _cancel_events.pop(key, None)
        return rid, event


def cancel_run(run_id: str) -> bool:
    with _cancel_lock:
        event = _cancel_events.get(run_id)
        if event is None:
            return False
        event.set()
        return True


def release_cancel(run_id: str):
    with _cancel_lock:
        _cancel_events.pop(run_id, None)


def load_asset_bgr(asset) -> np.ndarray:
    with Image.open(asset.path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _shift_bbox(value, dx: int, dy: int):
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        return [float(value[0]) + dx, float(value[1]) + dy, float(value[2]) + dx, float(value[3]) + dy]
    return value


def _shift_point(value, dx: int, dy: int):
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        return [float(value[0]) + dx, float(value[1]) + dy]
    return value


def shift_result(result: EngineResult, dx: int, dy: int) -> None:
    if dx == 0 and dy == 0:
        return
    seen = set()
    for det in result.detections + result.top_k:
        if id(det) in seen:
            continue
        seen.add(id(det))
        det.bbox = _shift_bbox(det.bbox, dx, dy)
    trace = result.trace or {}
    keys_bbox = ("bbox", "candidate_bbox", "node_bbox")
    for container in ("windows", "steps", "regions", "pending", "discarded"):
        for item in trace.get(container) or []:
            if not isinstance(item, dict):
                continue
            for key in keys_bbox:
                if key in item:
                    item[key] = _shift_bbox(item[key], dx, dy)
    for kp in trace.get("image_keypoints") or []:
        if isinstance(kp, dict) and "x" in kp and "y" in kp:
            kp["x"] = round(float(kp["x"]) + dx, 1)
            kp["y"] = round(float(kp["y"]) + dy, 1)
    for match in trace.get("matches") or []:
        if isinstance(match, dict) and "image" in match:
            match["image"] = _shift_point(match["image"], dx, dy)
    if result.heatmap is not None:
        bounds = result.heatmap.get("bounds")
        if bounds:
            result.heatmap["bounds"] = _shift_bbox(bounds, dx, dy)


def execute_engine_arrays(
    image_bgr: np.ndarray,
    target_bgr: np.ndarray,
    engine_name: str,
    params: SearchParams,
    *,
    roi: list[float] | None = None,
    run_id: str | None = None,
    cancel_event: threading.Event | None = None,
    cold_cache: bool = False,
) -> dict:
    """Run one engine on decoded arrays. Ground truth is never accepted here."""
    if engine_name not in ENGINES:
        raise ValueError(f"Motor desconocido: {engine_name}")
    if cancel_event is not None and cancel_event.is_set():
        raise RunCancelled("Ejecución cancelada por el usuario.")
    original_h, original_w = image_bgr.shape[:2]
    dx = dy = 0
    search = image_bgr
    if roi is not None:
        x0, y0, x1, y1 = clamp_bbox(roi, original_w, original_h)
        if x1 - x0 < 24 or y1 - y0 < 24:
            raise ValueError("La ROI es demasiado pequeña (mínimo 24×24 px).")
        search = image_bgr[y0:y1, x0:x1].copy()
        dx, dy = x0, y0
    if cold_cache:
        embedding_service.clear_cache()
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()
    EngineClass = ENGINES[engine_name]
    engine = EngineClass(params, params.weights)
    context = SearchContext(
        search_bgr=search,
        target_bgr=target_bgr,
        reference=None,
        params=params,
        weights=params.weights,
        cancel_event=cancel_event,
        run_id=run_id or "",
    )
    result = engine.run(context)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    mem_after = process.memory_info().rss / (1024 * 1024)
    shift_result(result, dx, dy)
    if result.heatmap is not None:
        result.heatmap["bounds"] = [dx, dy, dx + search.shape[1], dy + search.shape[0]]
    payload = result.to_dict()
    payload["metrics"].setdefault("timing_ms", {})
    payload["metrics"]["timing_ms"]["wall_total"] = round(wall_ms, 3)
    payload["metrics"]["memory_mb"] = round(mem_after, 2)
    payload["metrics"]["memory_delta_mb"] = round(mem_after - mem_before, 2)
    payload["metrics"]["cache_mode"] = "cold" if cold_cache else "warm"
    payload["engine_label"] = ENGINE_LABELS[engine_name]
    payload["engine_description"] = engine.description
    payload["scientific_basis"] = engine.scientific_basis
    payload["latency_ms"] = round(wall_ms, 3)
    payload["roi"] = [dx, dy, dx + search.shape[1], dy + search.shape[0]]
    payload["image_size"] = {"width": original_w, "height": original_h}
    payload["search_size"] = {"width": search.shape[1], "height": search.shape[0]}
    payload["run_id"] = run_id or new_run_id()
    payload["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload["version"] = APP_VERSION
    return payload


def execute_search(
    image_asset,
    target_asset,
    engine_name: str,
    params: SearchParams,
    *,
    roi: list[float] | None = None,
    client_run_id: str | None = None,
) -> dict:
    run_id, event = register_cancel(client_run_id)
    try:
        image_bgr = load_asset_bgr(image_asset)
        target_bgr = load_asset_bgr(target_asset)
        if target_bgr.shape[0] < 8 or target_bgr.shape[1] < 8:
            raise ValueError("La imagen de referencia es demasiado pequeña.")
        cold = params.cache_mode == "cold"
        payload = execute_engine_arrays(
            image_bgr, target_bgr, engine_name, params,
            roi=roi, run_id=run_id, cancel_event=event, cold_cache=cold,
        )
        payload["image"] = image_asset.public()
        payload["target"] = target_asset.public()
        summary = {
            "status": payload["status"],
            "latency_ms": payload["latency_ms"],
            "detections": len(payload["detections"]),
            "regions": payload["metrics"].get("windows_evaluated", 0),
            "top_score": payload["top_k"][0]["score"] if payload["top_k"] else None,
        }
        try:
            db.record_experiment(
                kind="search", label=f"{ENGINE_LABELS[engine_name]} · {image_asset.name or image_asset.id[:8]}",
                config={"engine": engine_name, "params": params.model_dump(), "roi": roi},
                summary=summary, results={"detections": payload["detections"], "top_k": payload["top_k"]},
                status=payload["status"], experiment_id=run_id,
            )
            db.record_run(engine=engine_name, latency_ms=payload["latency_ms"],
                          status=payload["status"], summary=summary, experiment_id=run_id)
        except Exception:
            # Persistence failure must not invalidate a real measurement.
            pass
        return payload
    finally:
        release_cancel(run_id)


def execute_compare(
    image_asset, target_asset, engines: list[str], params: SearchParams,
    *, roi: list[float] | None = None,
) -> dict:
    results = []
    for name in engines:
        results.append(execute_search(image_asset, target_asset, name, params, roi=roi))
    return {
        "image": image_asset.public(),
        "target": target_asset.public(),
        "roi": roi,
        "results": results,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "Todos los motores se ejecutan sobre la misma imagen, referencia y ROI.",
    }


def available_engines() -> list[dict]:
    out = []
    for name, cls in ENGINES.items():
        engine = cls(None, None)
        out.append({
            "id": name, "label": ENGINE_LABELS[name],
            "description": engine.description,
            "scientific_basis": engine.scientific_basis,
        })
    return out
