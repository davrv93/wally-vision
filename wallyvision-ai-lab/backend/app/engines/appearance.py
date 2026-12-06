"""Motor B — atención cromática y de textura con mapa espacial de similitud."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..features import (
    ReferenceProfile,
    bhattacharyya_similarity,
    color_descriptors,
    color_similarity,
    lbp_hist,
    lbp_image,
    region_feature_vector,
)
from ..image_utils import fit_width, nms
from .base import Detection, Engine, EngineResult, RunCancelled, heatmap_from_map


class AppearanceEngine(Engine):
    name = "appearance"
    label = "B · Atención cromática y textura"
    description = "Mapa denso con retroproyección HSV/LAB, LBP, bordes y verificación de descriptores."
    scientific_basis = "Guided Search / atención bottom-up: color y textura guían, la forma verifica."

    def run(self, ctx) -> EngineResult:
        t0 = time.perf_counter()
        p = self.params.appearance
        target = ctx.target_bgr
        work, f = fit_width(ctx.search_bgr, ctx.params.analysis_width)
        h, w = work.shape[:2]
        ref = ReferenceProfile.from_bgr(target)
        target_hsv = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)
        hist_target = cv2.calcHist([target_hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist_target, hist_target, 0, 255, cv2.NORM_MINMAX)
        search_hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        color_map = cv2.calcBackProject([search_hsv], [0, 1], hist_target, [0, 180, 0, 256], 1)
        color_map = cv2.GaussianBlur(color_map.astype(np.float32) / 255.0, (0, 0), max(1.0, w / 300))
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        lbp_map = lbp_image(cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        lbp_map = cv2.resize(lbp_map, (w, h), interpolation=cv2.INTER_NEAREST)
        edges = cv2.Canny(gray, 50, 140)
        feature_ms = (time.perf_counter() - t0) * 1000.0

        scales = np.geomspace(p.scale_min, p.scale_max, p.scales)
        max_map = np.zeros((h, w), np.float32)
        candidates: list[dict] = []
        windows_evaluated = 0
        inference_start = time.perf_counter()
        scale_trace = []

        for s in scales:
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                raise RunCancelled("Ejecución cancelada por el usuario.")
            tw = max(8, int(round(target.shape[1] * float(s))))
            th = max(8, int(round(target.shape[0] * float(s))))
            if tw >= w or th >= h:
                continue
            tpl = cv2.resize(target, (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            gray_tpl = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
            lbp_tpl = lbp_image(gray_tpl)
            edge_tpl = cv2.Canny(gray_tpl, 50, 140)
            try:
                r_tex = cv2.matchTemplate(lbp_map, lbp_tpl, cv2.TM_CCOEFF_NORMED)
                r_shape = cv2.matchTemplate(edges, edge_tpl, cv2.TM_CCOEFF_NORMED)
                # Normalised correlation is used to *propose* and refine locations;
                # the final decision still combines colour/texture/shape descriptors.
                r_ncc = cv2.matchTemplate(work, tpl, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            rh, rw = r_tex.shape
            r_tex = np.nan_to_num(r_tex, nan=0.0, posinf=0.0, neginf=0.0)
            r_shape = np.nan_to_num(r_shape, nan=0.0, posinf=0.0, neginf=0.0)
            r_ncc = np.nan_to_num(r_ncc, nan=0.0, posinf=0.0, neginf=0.0)
            r_color = color_map[:rh, :rw]
            combined = (p.color_weight * r_color
                        + p.texture_weight * np.clip(r_tex, 0, 1)
                        + p.shape_weight * np.clip(r_shape, 0, 1))
            combined = 0.55 * combined + 0.45 * np.clip(r_ncc, 0, 1)
            full = np.zeros((h, w), np.float32)
            full[:rh, :rw] = combined
            max_map = np.maximum(max_map, full)
            windows_evaluated += int(np.ceil(rh / p.stride) * np.ceil(rw / p.stride))
            # max-pool cells and take local peaks
            cells_y = np.arange(0, rh, p.stride)
            cells_x = np.arange(0, rw, p.stride)
            grid = np.zeros((len(cells_y), len(cells_x)), np.float32)
            for yy, y0 in enumerate(cells_y):
                for xx, x0 in enumerate(cells_x):
                    grid[yy, xx] = combined[y0:min(rh, y0 + p.stride), x0:min(rw, x0 + p.stride)].max()
            k = min(24, grid.size)
            flat = np.argpartition(grid.ravel(), -k)[-k:]
            for idx in flat:
                yy, xx = np.unravel_index(int(idx), grid.shape)
                x0, y0 = int(cells_x[xx]), int(cells_y[yy])
                dense_score = float(grid[yy, xx])
                dense_ncc = float(r_ncc[y0:min(rh, y0 + p.stride),
                                         x0:min(rw, x0 + p.stride)].max())
                candidates.append({
                    "bbox": (x0, y0, x0 + tw, y0 + th), "scale": float(s),
                    "dense": dense_score, "ncc": dense_ncc, "window": (tw, th),
                })
            scale_trace.append({
                "scale": round(float(s), 3), "window": [tw, th],
                "positions": int(grid.size), "dense_peak": round(float(combined.max()), 4),
                "candidates": int(k),
            })

        # Detailed descriptor verification on promising candidates.
        verified: list[Detection] = []
        for cand in sorted(candidates, key=lambda c: c["dense"], reverse=True)[:90]:
            x0, y0, x1, y1 = cand["bbox"]
            crop = work[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            sims = region_feature_vector(ref, crop)
            weights = np.array([p.color_weight, p.texture_weight, p.shape_weight], np.float32)
            vals = np.array([sims["color"], sims["texture"], sims["shape"]], np.float32)
            wsum = float(weights.sum()) or 1.0
            descriptor_score = float(np.dot(weights / wsum, vals))
            ncc = float(np.clip(cand["ncc"], 0, 1))
            score = 0.42 * ncc + 0.33 * descriptor_score + 0.25 * cand["dense"]
            verified.append(Detection(
                bbox=[x0 / f, y0 / f, x1 / f, y1 / f],
                score=score,
                engine=self.name,
                accepted=False,
                reason="",
                scores={
                    "color": sims["color"], "texture": sims["texture"],
                    "shape": sims["shape"], "lbp": sims["lbp"], "hog": sims["hog"],
                    "dense": cand["dense"], "descriptor": descriptor_score,
                    "template_ncc": ncc,
                },
                scale=cand["scale"],
                verification={"method": "propuesta NCC + HSV/LAB + LBP + HOG + contornos",
                              "ncc_weight": 0.42, "descriptor_weight": 0.33,
                              "dense_weight": 0.25},
            ))
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        if verified:
            boxes = np.array([d.bbox for d in verified], np.float32)
            scores = np.array([d.score for d in verified], np.float32)
            keep = nms(boxes, scores, p.nms_iou, max_results=ctx.params.max_results * 3)
            ordered = [verified[i] for i in keep]
        else:
            ordered = []
        for d in ordered:
            d.accepted = d.score >= ctx.params.threshold
            d.reason = ("Similitud combinada supera el umbral." if d.accepted
                        else "Similitud combinada por debajo del umbral.")
        accepted = [d for d in ordered if d.accepted]
        trace_windows = [
            {"bbox": [round(v, 1) for v in d.bbox], "score": round(d.score, 5),
             "scale": d.scale, "engine": self.name}
            for d in ordered[:80]
        ]
        result = EngineResult(
            engine=self.name,
            status="found" if accepted else "not_found",
            detections=accepted,
            top_k=ordered[:ctx.params.max_results],
            heatmap=heatmap_from_map(max_map),
            trace={
                "scales": scale_trace,
                "windows": trace_windows,
                "windows_count": windows_evaluated,
                "reference_descriptor": {
                    "hist_hs_bins": [18, 8], "hist_lab_bins": [6, 6, 6],
                    "lbp_bins": 256, "hog_dim": int(ref.hog.size),
                },
            },
            metrics={
                "windows_evaluated": windows_evaluated,
                "pixels_processed": int(w * h * max(1, len(scale_trace))),
                "comparisons": int(windows_evaluated * max(1, ref.hog.size)),
                "scales_evaluated": len(scale_trace),
                "descriptor_candidates": len(candidates),
                "detailed_verifications": len(verified),
            },
            limitations=[
                "Los histogramas de color pueden confundir objetos distintos con paletas parecidas.",
                "LBP/HOG son sensibles a rotaciones grandes y cambios severos de iluminación.",
                "La similitud de Bhattacharyya no es una probabilidad.",
            ],
            message=None if accepted else "OBJETO NO ENCONTRADO: las regiones candidatas no superaron el umbral.",
        )
        result.metrics["timing_ms"] = {
            "feature_extraction": round(feature_ms, 3),
            "inference": round(inference_ms, 3),
            "verification": round(inference_ms, 3),
            "total": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        return result
