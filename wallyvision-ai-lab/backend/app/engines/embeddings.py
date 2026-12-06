"""Motor D — embeddings visuales DINOv2 con propuestas económicas y caché LRU."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..embeddings import EmbeddingUnavailable, embedding_service
from ..image_utils import fit_width, nms
from .base import Detection, Engine, EngineResult, RunCancelled, heatmap_from_map


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


class EmbeddingEngine(Engine):
    name = "embeddings"
    label = "D · Embeddings DINOv2"
    description = "Propuestas baratas + DINOv2 Small (ONNX CPU) + similitud coseno con caché LRU."
    scientific_basis = "Representaciones autosupervisadas DINOv2; coseno como similitud, no probabilidad."

    def run(self, ctx) -> EngineResult:
        t0 = time.perf_counter()
        p = self.params.embeddings
        status = embedding_service.status()
        if not status["available"]:
            return EngineResult(
                engine=self.name,
                status="unavailable",
                message=("DINOv2 Small no está instalado. Ejecute `python scripts/download_models.py` "
                         "y vuelva a intentarlo. No se generan resultados ficticios."),
                limitations=["Modelo opcional no descargado; el modo clásico sigue operativo sin él."],
                trace={"model": status, "proposals": [], "windows_count": 0},
                metrics={"windows_evaluated": 0, "pixels_processed": 0, "comparisons": 0,
                         "timing_ms": {"feature_extraction": 0.0, "inference": 0.0,
                                       "verification": 0.0,
                                       "total": round((time.perf_counter() - t0) * 1000, 3)}},
            )
        target = ctx.target_bgr
        work, f = fit_width(ctx.search_bgr, ctx.params.analysis_width)
        h, w = work.shape[:2]

        # Cheap proposal stage: colour backprojection + edge density. This avoids
        # running the neural model over obviously irrelevant regions.
        feature_start = time.perf_counter()
        target_hsv = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([target_hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        search_hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        color_map = cv2.calcBackProject([search_hsv], [0, 1], hist, [0, 180, 0, 256], 1).astype(np.float32) / 255.0
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 140)
        edge_density = cv2.boxFilter((edges > 0).astype(np.float32), -1, (21, 21))
        target_edges = cv2.Canny(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), 50, 140)
        target_edge_density = float((target_edges > 0).mean())
        cheap = np.clip(0.65 * color_map + 0.35 * np.exp(-((edge_density - target_edge_density) ** 2) / 0.01),
                        0.0, 1.0)
        feature_ms = (time.perf_counter() - feature_start) * 1000.0

        proposals: list[dict] = []
        for s in np.linspace(p.scale_min, p.scale_max, p.scales):
            tw = max(12, int(round(target.shape[1] * float(s))))
            th = max(12, int(round(target.shape[0] * float(s))))
            if tw >= w or th >= h:
                continue
            xs = np.linspace(0, max(0, w - tw), max(1, p.grid_x))
            ys = np.linspace(0, max(0, h - th), max(1, p.grid_y))
            for y0 in ys:
                for x0 in xs:
                    x0i, y0i = int(round(x0)), int(round(y0))
                    region = cheap[y0i:y0i + th, x0i:x0i + tw]
                    proposals.append({
                        "bbox": (x0i, y0i, x0i + tw, y0i + th),
                        "scale": float(s), "cheap": float(region.mean()) if region.size else 0.0,
                    })
        # Keep the most relevant proposal windows for the expensive model.
        proposal_limit = min(48, len(proposals))
        proposals.sort(key=lambda x: x["cheap"], reverse=True)
        selected = proposals[:proposal_limit]
        if not selected:
            raise ValueError("La imagen es demasiado pequeña para el tamaño del objetivo.")
        crops = [work[y0:y1, x0:x1] for (x0, y0, x1, y1), _, _ in
                 [(q["bbox"], 0, 0) for q in selected]]
        inference_start = time.perf_counter()
        try:
            ref_vec, ref_meta = embedding_service.embed_one(cv2.cvtColor(target, cv2.COLOR_BGR2RGB))
            vectors, cache_meta = embedding_service.embed_batch(
                [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops], batch_size=p.batch_size
            )
        except EmbeddingUnavailable as exc:
            return EngineResult(
                engine=self.name, status="unavailable", message=str(exc),
                metrics={"windows_evaluated": 0, "pixels_processed": 0, "comparisons": 0,
                         "timing_ms": {"feature_extraction": round(feature_ms, 3),
                                       "inference": round((time.perf_counter() - inference_start) * 1000, 3),
                                       "verification": 0.0,
                                       "total": round((time.perf_counter() - t0) * 1000, 3)}},
                trace={"proposals": []}, limitations=["Modelo opcional no disponible."],
            )
        candidates: list[Detection] = []
        heat = np.zeros((h, w), np.float32)
        for q, vec in zip(selected, vectors):
            cos = _cosine(ref_vec, vec)
            similarity = (cos + 1.0) / 2.0
            x0, y0, x1, y1 = q["bbox"]
            accepted = cos >= ctx.params.threshold
            candidates.append(Detection(
                bbox=[x0 / f, y0 / f, x1 / f, y1 / f],
                score=similarity, engine=self.name, accepted=accepted,
                reason=("Coseno DINOv2 sobre el umbral (similitud, no probabilidad)."
                        if accepted else "Coseno DINOv2 por debajo del umbral."),
                scores={"cosine": cos, "cosine_shifted": similarity, "cheap_proposal": q["cheap"]},
                scale=q["scale"],
                verification={"model": "DINOv2 Small ONNX", "embedding_dim": int(vec.size),
                              "cache_hit": bool(cache_meta["cache_hits"] > 0),
                              "note": "coseno ∈ [-1,1]; no es probabilidad calibrada"},
            ))
            cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
            cv2.circle(heat, (cx, cy), max(5, int((x1 - x0) * 0.6)), float(similarity), -1)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        if candidates:
            boxes = np.array([d.bbox for d in candidates], np.float32)
            scores = np.array([d.score for d in candidates], np.float32)
            keep = nms(boxes, scores, p.nms_iou, max_results=ctx.params.max_results * 3)
            ordered = [candidates[i] for i in keep]
        else:
            ordered = []
        accepted = [d for d in ordered if d.accepted]
        if heat.max() > 0:
            heat = cv2.GaussianBlur(heat, (0, 0), max(4, min(w, h) * 0.03))
        result = EngineResult(
            engine=self.name,
            status="found" if accepted else "not_found",
            detections=accepted,
            top_k=ordered[:ctx.params.max_results],
            heatmap=heatmap_from_map(heat) if heat.max() > 0 else None,
            trace={
                "model": {**status, **cache_meta, "reference_cache": ref_meta},
                "proposal_count": len(proposals),
                "proposals_selected": len(selected),
                "proposals": [
                    {"bbox": [round(float(v / f), 1) for v in q["bbox"]],
                     "scale": round(q["scale"], 3), "cheap": round(q["cheap"], 4),
                     "cosine": round(float(_cosine(ref_vec, v)), 5)}
                    for q, v in zip(selected, vectors)
                ][:60],
                "windows_count": len(selected),
                "note": "Las propuestas baratas justifican qué regiones llegan al modelo neuronal.",
            },
            metrics={
                "windows_evaluated": len(selected),
                "pixels_processed": int(w * h + sum((q["bbox"][2] - q["bbox"][0]) * (q["bbox"][3] - q["bbox"][1]) for q in selected)),
                "comparisons": len(selected) * int(vectors.shape[1] if vectors.size else 0),
                "proposals_generated": len(proposals),
                "proposals_embedded": len(selected),
                "cache_hits": cache_meta["cache_hits"],
                "cache_misses": cache_meta["cache_misses"],
            },
            limitations=[
                "DINOv2 Small se ejecuta en CPU: útil para lotes pequeños, no para tiempo real.",
                "La similitud coseno no está calibrada como probabilidad y puede favorecer contexto parecido.",
                "Requiere descargar el modelo opcional una sola vez.",
            ],
            message=None if accepted else "OBJETO NO ENCONTRADO: ninguna propuesta superó el umbral de coseno.",
        )
        result.metrics["timing_ms"] = {
            "feature_extraction": round(feature_ms, 3),
            "inference": round(inference_ms, 3),
            "verification": round(cache_meta["inference_ms"], 3),
            "total": round((time.perf_counter() - t0) * 1000, 3),
            "model_cache": cache_meta["cache"],
        }
        return result
