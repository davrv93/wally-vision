"""Motor C — local features (ORB/SIFT), KNN + Lowe ratio + RANSAC homography."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..image_utils import fit_width
from .base import Detection, Engine, EngineResult, RunCancelled, heatmap_from_map


def _keypoints_payload(kps, limit: int = 300) -> list[dict]:
    out = []
    for kp in kps[:limit]:
        out.append({"x": round(float(kp.pt[0]), 1), "y": round(float(kp.pt[1]), 1),
                    "size": round(float(kp.size), 2), "angle": round(float(kp.angle), 1)})
    return out


class GeometryEngine(Engine):
    name = "geometry"
    label = "C · Correspondencia geométrica"
    description = "SIFT (u ORB opcional), KNN, ratio test de Lowe, homografía RANSAC e inliers."
    scientific_basis = "Correspondencia local clásica (ORB/SIFT) con verificación geométrica robusta."

    def _extract(self, image, kind: str, max_features: int):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if kind == "sift":
            if not hasattr(cv2, "SIFT_create"):
                raise RuntimeError("SIFT no está disponible en esta versión de OpenCV.")
            detector = cv2.SIFT_create(nfeatures=max_features)
            norm = cv2.NORM_L2
        else:
            detector = cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=8,
                                      fastThreshold=10)
            norm = cv2.NORM_HAMMING
        kps, desc = detector.detectAndCompute(gray, None)
        if desc is None:
            desc = np.empty((0, 32), np.uint8 if kind == "orb" else np.float32)
        return kps, desc, norm

    def run(self, ctx) -> EngineResult:
        t0 = time.perf_counter()
        p = self.params.geometry
        target = ctx.target_bgr
        search, f = fit_width(ctx.search_bgr, ctx.params.analysis_width)
        # target should not dominate feature extraction; cap its side too
        tscale = min(1.0, 700 / max(target.shape[:2]))
        tgt = cv2.resize(target, None, fx=tscale, fy=tscale, interpolation=cv2.INTER_AREA) if tscale < 1 else target.copy()
        feature_start = time.perf_counter()
        try:
            kp_t, desc_t, norm = self._extract(tgt, p.descriptor, p.max_features)
            kp_s, desc_s, _ = self._extract(search, p.descriptor, p.max_features)
        except Exception as exc:
            return EngineResult(
                engine=self.name, status="unavailable", message=str(exc),
                limitations=["El descriptor solicitado no está disponible."],
                metrics={"timing_ms": {"feature_extraction": (time.perf_counter() - feature_start) * 1000,
                                       "inference": 0.0, "verification": 0.0,
                                       "total": (time.perf_counter() - t0) * 1000}},
            )
        feature_ms = (time.perf_counter() - feature_start) * 1000.0
        inference_start = time.perf_counter()
        trace = {
            "descriptor": p.descriptor,
            "target_keypoints": _keypoints_payload(kp_t, 200),
            "image_keypoints": _keypoints_payload(kp_s, 260),
            "keypoints_target_count": len(kp_t),
            "keypoints_image_count": len(kp_s),
            "matches": [],
            "windows_count": 0,
        }
        if len(desc_t) < 2 or len(desc_s) < 2 or len(kp_t) < 4 or len(kp_s) < 4:
            total = (time.perf_counter() - t0) * 1000.0
            return EngineResult(
                engine=self.name, status="not_found",
                message=("Pocos puntos característicos: el objeto de referencia no tiene "
                         "suficiente textura local para una correspondencia fiable."),
                trace=trace,
                metrics={"keypoints_target": len(kp_t), "keypoints_image": len(kp_s),
                         "ratio_matches": 0, "inliers": 0, "homographies": 0,
                         "windows_evaluated": 0, "pixels_processed": int(search.shape[0] * search.shape[1]),
                         "comparisons": 0,
                         "timing_ms": {"feature_extraction": round(feature_ms, 3),
                                       "inference": round((time.perf_counter() - inference_start) * 1000, 3),
                                       "verification": 0.0, "total": round(total, 3)}},
                limitations=["ORB necesita textura y contraste local; una referencia lisa puede fallar."],
            )
        matcher = cv2.BFMatcher(norm, crossCheck=False)
        try:
            knn = matcher.knnMatch(desc_t, desc_s, k=2)
        except cv2.error as exc:
            return EngineResult(engine=self.name, status="error", message=f"Fallo de emparejamiento: {exc}",
                                metrics={"timing_ms": {"feature_extraction": round(feature_ms, 3),
                                                       "inference": 0.0, "verification": 0.0,
                                                       "total": round((time.perf_counter() - t0) * 1000, 3)}})
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < p.ratio * n.distance:
                good.append(m)
        good.sort(key=lambda m: m.distance)
        trace["ratio_matches"] = len(good)
        trace["matches"] = [
            {"target": [round(float(kp_t[m.queryIdx].pt[0] / tscale), 1),
                        round(float(kp_t[m.queryIdx].pt[1] / tscale), 1)],
             "image": [round(float(kp_s[m.trainIdx].pt[0] / f), 1),
                       round(float(kp_s[m.trainIdx].pt[1] / f), 1)],
             "distance": round(float(m.distance), 2), "inlier": False}
            for m in good[:180]
        ]

        if len(good) < p.min_matches:
            total = (time.perf_counter() - t0) * 1000.0
            trace["windows_count"] = 0
            return EngineResult(
                engine=self.name, status="not_found",
                message=(f"OBJETO NO ENCONTRADO: {len(good)} correspondencias tras el ratio test; "
                         f"se requieren al menos {p.min_matches}."),
                trace=trace,
                metrics={"keypoints_target": len(kp_t), "keypoints_image": len(kp_s),
                         "ratio_matches": len(good), "inliers": 0, "homographies": 0,
                         "windows_evaluated": 0, "pixels_processed": int(search.shape[0] * search.shape[1]),
                         "comparisons": len(knn),
                         "timing_ms": {"feature_extraction": round(feature_ms, 3),
                                       "inference": round((time.perf_counter() - inference_start) * 1000, 3),
                                       "verification": 0.0, "total": round(total, 3)}},
                limitations=["Con pocos puntos no se puede verificar geometría de forma segura."],
            )

        h, w = search.shape[:2]
        corners = np.float32([[0, 0], [tgt.shape[1], 0], [tgt.shape[1], tgt.shape[0]], [0, tgt.shape[0]]]).reshape(-1, 1, 2)
        remaining = good
        detections: list[Detection] = []
        inlier_mask_all = np.zeros(len(good), dtype=bool)
        max_hyp = 3
        total_inliers = 0
        homographies = 0
        heat = np.zeros((h, w), np.float32)
        for hyp in range(max_hyp):
            if len(remaining) < p.min_matches:
                break
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                raise RunCancelled("Ejecución cancelada por el usuario.")
            src = np.float32([kp_t[m.queryIdx].pt for m in remaining]).reshape(-1, 1, 2)
            dst = np.float32([kp_s[m.trainIdx].pt for m in remaining]).reshape(-1, 1, 2)
            try:
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, p.ransac_px, maxIters=3000, confidence=0.995)
            except cv2.error:
                break
            if H is None or mask is None:
                break
            homographies += 1
            mask = mask.ravel().astype(bool)
            inliers = int(mask.sum())
            total_inliers += inliers
            if inliers < p.min_matches:
                break
            # mark matches in UI trace
            selected = set(id(m) for m in np.array(remaining, dtype=object)[mask])
            for idx, m in enumerate(good[:180]):
                if id(m) in selected:
                    trace["matches"][idx]["inlier"] = True
            proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            if not np.all(np.isfinite(proj)):
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            x0, y0 = proj[:, 0].min(), proj[:, 1].min()
            x1, y1 = proj[:, 0].max(), proj[:, 1].max()
            area = float(cv2.contourArea(proj.astype(np.float32)))
            if area < 24 or area > 0.75 * w * h:
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            # reject degenerate / mirrored/aspect implausible transformations
            ref_area = float(tgt.shape[0] * tgt.shape[1])
            scale_ratio = (area / max(ref_area, 1)) ** 0.5
            if not (0.28 <= scale_ratio <= 2.8):
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            projected = proj.astype(np.float32)
            if not cv2.isContourConvex(projected.reshape(-1, 1, 2)):
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            ref_aspect = tgt.shape[1] / max(1, tgt.shape[0])
            out_aspect = (x1 - x0) / max(1.0, (y1 - y0))
            if not (0.35 * ref_aspect <= out_aspect <= 2.8 * ref_aspect):
                remaining = [m for m, keep in zip(remaining, mask) if not keep]
                continue
            scale_sim = float(np.exp(-abs(np.log(max(scale_ratio, 1e-3)))))
            inlier_ratio = inliers / max(1, len(remaining))
            score = float(np.clip(0.58 * inlier_ratio + 0.27 * min(1.0, inliers / 30.0)
                                  + 0.15 * scale_sim, 0.0, 1.0))
            bbox = [max(0.0, x0 / f), max(0.0, y0 / f), min(float(ctx.search_bgr.shape[1]), x1 / f),
                    min(float(ctx.search_bgr.shape[0]), y1 / f)]
            accepted = score >= ctx.params.threshold and inliers >= p.min_matches
            detections.append(Detection(
                bbox=bbox, score=score, engine=self.name, accepted=accepted,
                reason=("Homografía con inliers suficientes y transformación plausible."
                        if accepted else "Geometría no suficientemente consistente."),
                scores={"inlier_ratio": inlier_ratio, "inliers": float(inliers),
                        "scale_ratio": scale_ratio, "geometric_score": score,
                        "ratio_matches": float(len(good))},
                scale=float(scale_ratio),
                verification={"method": p.descriptor.upper() + " + RANSAC homography",
                              "inliers": inliers, "homography": [[round(float(v), 6) for v in row] for row in H.tolist()],
                              "hypothesis": hyp + 1, "projected_corners": [[round(float(px), 1), round(float(py), 1)] for px, py in proj]},
            ))
            for m, keep in zip(remaining, mask):
                if keep:
                    x, y = kp_s[m.trainIdx].pt
                    cv2.circle(heat, (int(x), int(y)), max(4, int(min(w, h) * 0.012)), 1.0, -1)
            remaining = [m for m, keep in zip(remaining, mask) if not keep]
        if heat.max() > 0:
            heat = cv2.GaussianBlur(heat, (0, 0), max(3, min(w, h) * 0.025))
        detections.sort(key=lambda d: d.score, reverse=True)
        accepted = [d for d in detections if d.accepted]
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        result = EngineResult(
            engine=self.name,
            status="found" if accepted else "not_found",
            detections=accepted,
            top_k=detections[:ctx.params.max_results],
            heatmap=heatmap_from_map(heat) if heat.max() > 0 else None,
            trace=trace,
            metrics={"keypoints_target": len(kp_t), "keypoints_image": len(kp_s),
                     "ratio_matches": len(good), "inliers": total_inliers,
                     "homographies": homographies, "windows_evaluated": 0,
                     "pixels_processed": int(search.shape[0] * search.shape[1]),
                     "comparisons": len(good) * 2,
                     "timing_ms": {"feature_extraction": round(feature_ms, 3),
                                   "inference": round(inference_ms, 3),
                                   "verification": round(inference_ms, 3),
                                   "total": round((time.perf_counter() - t0) * 1000, 3)}},
            limitations=[
                "No detecta objetos sin textura local suficiente (superficies lisas, desenfoque extremo).",
                "La homografía asume una transformación plana/global; la oclusión severa reduce inliers.",
                "La puntuación combina inliers y escala; no es una probabilidad.",
            ],
            message=None if accepted else "OBJETO NO ENCONTRADO: correspondencias geométricamente inconsistentes.",
        )
        return result
