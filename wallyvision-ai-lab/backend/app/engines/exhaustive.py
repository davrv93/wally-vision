"""Motor A — exhaustive multiscale sliding window + normalised correlation."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..image_utils import fit_width, nms
from .base import Detection, Engine, EngineResult, heatmap_from_map


class ExhaustiveEngine(Engine):
    name = "exhaustive"
    label = "A · Exhaustiva multiescala"
    description = "Sliding window multiescala con TM_CCOEFF_NORMED, muestreo por stride y NMS."
    scientific_basis = "Baseline clásico de template matching; coste denso y sin atención."

    def run(self, ctx) -> EngineResult:
        t0 = time.perf_counter()
        p = self.params.exhaustive
        target = ctx.target_bgr
        work, f = fit_width(ctx.search_bgr, ctx.params.analysis_width)
        h, w = work.shape[:2]
        if p.preprocessing == "gray":
            search_proc = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            target_proc = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
        else:
            search_proc = work
            target_proc = target

        th, tw = target_proc.shape[:2]
        scales = np.geomspace(p.scale_min, p.scale_max, p.scales)
        all_boxes: list[list[float]] = []
        all_scores: list[float] = []
        all_scales: list[float] = []
        max_map = np.zeros((h, w), np.float32)
        per_scale: list[dict] = []
        windows: list[dict] = []
        windows_evaluated = 0
        comparisons = 0
        inference_start = time.perf_counter()

        feature_ms = (inference_start - t0) * 1000.0
        for s_idx, s in enumerate(scales):
            ctx.check_cancel() if hasattr(ctx, "check_cancel") else None
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                from .base import RunCancelled
                raise RunCancelled("Ejecución cancelada por el usuario.")
            tw_s = max(8, int(round(tw * float(s))))
            th_s = max(8, int(round(th * float(s))))
            if tw_s >= w or th_s >= h:
                continue
            tpl = cv2.resize(target_proc, (tw_s, th_s), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            method = cv2.TM_CCOEFF_NORMED
            try:
                resp = cv2.matchTemplate(search_proc, tpl, method)
            except cv2.error:
                resp = cv2.matchTemplate(search_proc, tpl, cv2.TM_CCORR_NORMED)
            resp = np.nan_to_num(resp, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            rh, rw = resp.shape
            # Max-pool the dense response into stride cells. This keeps the
            # configured displacement while avoiding blind spots between cells.
            sampled = resp[::p.stride, ::p.stride]
            n_cells_y, n_cells_x = sampled.shape
            cell_best = np.zeros_like(sampled)
            for yy in range(n_cells_y):
                y0 = yy * p.stride
                y1 = min(rh, y0 + p.stride)
                for xx in range(n_cells_x):
                    x0 = xx * p.stride
                    x1 = min(rw, x0 + p.stride)
                    cell_best[yy, xx] = resp[y0:y1, x0:x1].max()
            windows_evaluated += int(cell_best.size)
            comparisons += int(cell_best.size) * tw_s * th_s * (3 if p.preprocessing == "color" else 1)
            # Visual heat map: resize the response top-left grid into image space.
            resp_full = np.zeros((h, w), np.float32)
            small = cv2.resize(resp, (w, h), interpolation=cv2.INTER_LINEAR)
            resp_full[:h, :w] = small[:h, :w]
            max_map = np.maximum(max_map, resp_full)

            flat_idx = np.argpartition(cell_best.ravel(), -min(24, cell_best.size))[-min(24, cell_best.size):]
            found_here = 0
            for idx in flat_idx:
                yy, xx = np.unravel_index(int(idx), cell_best.shape)
                score = float(cell_best[yy, xx])
                if score < 0.05:
                    continue
                x0 = xx * p.stride
                y0 = yy * p.stride
                all_boxes.append([x0, y0, x0 + tw_s, y0 + th_s])
                all_scores.append(score)
                all_scales.append(float(s))
                found_here += 1
                if len(windows) < 320:
                    windows.append({
                        "bbox": [round(float(x0 / f), 1), round(float(y0 / f), 1),
                                 round(float((x0 + tw_s) / f), 1), round(float((y0 + th_s) / f), 1)],
                        "score": round(score, 5), "scale": round(float(s), 4),
                        "engine": self.name,
                    })
            per_scale.append({
                "scale": round(float(s), 3),
                "window": [tw_s, th_s],
                "positions": int(cell_best.size),
                "peak": round(float(resp.max()), 5),
                "candidates": found_here,
            })

        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        if all_boxes:
            boxes_arr = np.array(all_boxes, dtype=np.float32)
            scores_arr = np.array(all_scores, dtype=np.float32)
            keep = nms(boxes_arr, scores_arr, p.nms_iou, max_results=ctx.params.max_results * 3)
            detections: list[Detection] = []
            for i in keep:
                raw_score = float(scores_arr[i])
                accepted = raw_score >= ctx.params.threshold
                bbox = [
                    boxes_arr[i][0] / f, boxes_arr[i][1] / f,
                    boxes_arr[i][2] / f, boxes_arr[i][3] / f,
                ]
                detections.append(Detection(
                    bbox=bbox,
                    score=raw_score,
                    engine=self.name,
                    accepted=accepted,
                    reason=("NCC supera el umbral configurado." if accepted
                            else "NCC por debajo del umbral de aceptación."),
                    scores={"ncc": raw_score},
                    scale=float(all_scales[i]),
                    verification={"method": "TM_CCOEFF_NORMED", "stride": p.stride,
                                  "preprocessing": p.preprocessing},
                ))
        else:
            detections = []

        accepted = [d for d in detections if d.accepted]
        top_k = detections[:ctx.params.max_results]
        total_ms = (time.perf_counter() - t0) * 1000.0
        status = "found" if accepted else "not_found"
        result = EngineResult(
            engine=self.name,
            status=status,
            detections=accepted,
            top_k=top_k,
            heatmap=heatmap_from_map(max_map),
            trace={
                "scales": per_scale,
                "windows": sorted(windows, key=lambda x: x["score"], reverse=True)[:240],
                "windows_count": windows_evaluated,
                "note": "La UI dibuja una muestra de las mejores ventanas; el recuento completo se conserva.",
            },
            metrics={
                "windows_evaluated": windows_evaluated,
                "pixels_processed": int(w * h * len(scales)),
                "comparisons": int(comparisons),
                "scales_evaluated": len(per_scale),
                "target_template": [int(tw), int(th)],
                "analysis_width": int(w),
            },
            limitations=[
                "La correlación normalizada es sensible a rotaciones, oclusiones y cambios fuertes de escala.",
                "El coste crece de forma aproximadamente lineal con el número de escalas.",
            ],
            message=None if accepted else "OBJETO NO ENCONTRADO: ninguna ventana superó el umbral.",
        )
        result.metrics["timing_ms"] = {
            "feature_extraction": round(feature_ms, 3),
            "inference": round(inference_ms, 3),
            "verification": 0.0,
            "total": round(total_ms, 3),
        }
        return result
