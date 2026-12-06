"""Motor E — WallyVision: atención dirigida, quadtree, cola de prioridad e IOR.

The formula implemented is

    P(r) = (Σ_available w_i * f_i(r)) / (Σ_available w_i) - (w_v / (Σw + w_v)) * V(r)

where C/T/F/S are similarities in [0,1] and V is an inhibition-of-return
penalty from recently visited regions. Missing features (for instance semantic
embeddings when the optional model is absent) are removed from the numerator
*and* the denominator, i.e. their weight is redistributed.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..embeddings import EmbeddingUnavailable, embedding_service
from ..features import (
    ReferenceProfile,
    color_similarity,
    region_feature_vector,
    shape_similarity,
    texture_similarity,
)
from ..image_utils import fit_width, iou, nms
from .appearance import AppearanceEngine
from .base import Detection, Engine, EngineResult, RunCancelled, SearchContext, heatmap_from_map


@dataclass
class QNode:
    id: int
    bbox: tuple[int, int, int, int]
    depth: int
    parent: int | None
    priority: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    effective_weights: dict[str, float] = field(default_factory=dict)
    ior: float = 0.0
    status: str = "pending"
    reason: str = ""


class BioinspiredEngine(Engine):
    name = "bioinspired"
    label = "E · WallyVision bioinspirado"
    description = ("Memoria visual multifeature, periferia en quadtree, mapa de prioridad, "
                   "cola max-heap, IOR, exploración y verificación progresiva.")
    scientific_basis = ("Hipótesis propia informada por Guided Search, búsqueda visual activa y "
                        "SAHI; no es un mecanismo publicado con este nombre.")

    def __init__(self, params, weights=None):
        super().__init__(params, weights)

    def _shape_evidence(self, ctx, ref, p) -> np.ndarray:
        """Coarse multi-scale shape/template evidence map (peripheral vision).

        This is intentionally computed once at low resolution. Nodes sample the
        map instead of running template matching per region.
        """
        work = ctx.work
        h, w = work.shape[:2]
        evidence = np.zeros((h, w), np.float32)
        if max(work.shape[:2]) > 700:
            return evidence
        for s in np.geomspace(0.30, 1.55, 6):
            tw = int(round(ref.width * float(s)))
            th = int(round(ref.height * float(s)))
            if tw < 12 or th < 12 or tw >= w or th >= h:
                continue
            tpl = cv2.resize(ref.bgr, (tw, th), interpolation=cv2.INTER_AREA)
            try:
                resp = cv2.matchTemplate(work, tpl, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            resp = np.nan_to_num(resp, nan=0.0, posinf=0.0, neginf=0.0)
            full = np.zeros((h, w), np.float32)
            full[:resp.shape[0], :resp.shape[1]] = resp
            evidence = np.maximum(evidence, full)
        if evidence.max() <= 0:
            return evidence
        p99 = float(np.percentile(evidence, 99.0))
        return np.clip(evidence / max(p99, 0.20), 0.0, 1.0)

    def _foveal_proposals(self, ctx, p, ablation, counters) -> tuple[list[dict], dict]:
        """Cheap foveal attention: use the appearance engine at reduced width.

        This is the "atención visual dirigida" stage. It proposes a handful of
        windows; the quadtree remains responsible for adaptive exploration and
        the final verification is still performed here with NCC + descriptors.
        """
        sub = self.params.model_copy(deep=True)
        sub.analysis_width = min(560, max(360, int(ctx.params.analysis_width * 0.55)))
        sub.appearance.scales = 3
        sub.appearance.stride = 14
        sub.appearance.nms_iou = 0.30
        sub.threshold = 0.0
        sub.max_results = 6
        if ablation == "no_color":
            sub.appearance.color_weight = 0.0
        if ablation == "no_texture":
            sub.appearance.texture_weight = 0.0
        engine = AppearanceEngine(sub, sub.weights)
        t0 = time.perf_counter()
        try:
            sub_ctx = SearchContext(
                search_bgr=ctx.search_bgr, target_bgr=ctx.target_bgr, reference=None,
                params=sub, weights=sub.weights, cancel_event=ctx.cancel_event, run_id=ctx.run_id,
            )
            res = engine.run(sub_ctx)
            proposals = []
            for d in res.top_k[:6]:
                proposals.append({
                    "bbox": [round(float(v) * ctx.factor, 1) for v in d.bbox],
                    "score": round(float(d.score), 5),
                    "ncc": round(float(d.scores.get("template_ncc", 0.0)), 5),
                    "reason": "Propuesta foveal por atención cromática/textura.",
                })
            return proposals, {
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "windows": int(res.metrics.get("windows_evaluated", 0)),
                "analysis_width": sub.analysis_width,
            }
        except Exception as exc:
            return [], {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "error": f"{type(exc).__name__}: {exc}"}

    def _semantic_setup(self, ctx, p, ablation):
        enabled = (
            ablation != "no_embeddings"
            and getattr(ctx.weights, "semantic", 0) > 0
            and embedding_service.status()["available"]
        )
        if not enabled:
            return False, None, "no_solicitado_o_sin_modelo"
        try:
            ref_vec, meta = embedding_service.embed_one(cv2.cvtColor(ctx.target_bgr, cv2.COLOR_BGR2RGB))
            return True, ref_vec, meta
        except (EmbeddingUnavailable, Exception) as exc:  # model failure must not fake a feature
            return False, None, str(exc)

    def _priority(self, features: dict[str, float], center: tuple[float, float], p, ablation,
                  visited_points: list[tuple[float, float, float]]) -> tuple[float, dict[str, float], float]:
        w = self.weights
        base_weights = {
            "color": float(w.color), "texture": float(w.texture),
            "shape": float(w.shape), "semantic": float(w.semantic),
        }
        if ablation == "no_color":
            base_weights["color"] = 0.0
        if ablation == "no_texture":
            base_weights["texture"] = 0.0
        if ablation == "no_embeddings":
            base_weights["semantic"] = 0.0
        available = {
            k: base_weights[k] for k in ("color", "texture", "shape", "semantic")
            if k in features and base_weights[k] > 0
        }
        total_w = sum(available.values())
        if total_w <= 1e-9:
            base = 0.0
            effective: dict[str, float] = {}
        else:
            base = sum(available[k] * float(features[k]) for k in available) / total_w
            effective = {k: v / total_w for k, v in available.items()}
        ior = 0.0
        if ablation != "no_ior" and visited_points and w.visited > 0:
            diag = math.hypot(640, 400) or 1.0
            radius = max(8.0, p.ior_radius * diag)
            cx, cy = center
            proximity = 0.0
            for vx, vy, _ in visited_points:
                d = math.hypot(cx - vx, cy - vy)
                proximity = max(proximity, math.exp(-(d * d) / (2 * radius * radius)))
            ior = float(np.clip(proximity, 0, 1))
        wv = 0.0 if (ablation == "no_ior" or w.visited <= 0) else float(w.visited) / (total_w + float(w.visited))
        priority = float(np.clip(base - wv * ior, 0.0, 1.0))
        if "visited" not in effective:
            effective["visited"] = wv
        return priority, effective, ior

    def _features(self, node: QNode, ctx, ref, p, ablation, semantic_ctx, counters) -> dict[str, float]:
        x0, y0, x1, y1 = node.bbox
        crop = ctx.work[y0:y1, x0:x1]
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return {}
        features: dict[str, float] = {}
        if ablation != "no_color" and getattr(ctx.weights, "color", 0) > 0:
            features["color"] = color_similarity(ref, crop)
        if ablation != "no_texture" and getattr(ctx.weights, "texture", 0) > 0:
            features["texture"], _, _ = texture_similarity(ref, crop)
        if getattr(ctx.weights, "shape", 0) > 0:
            classical_shape = shape_similarity(ref, crop)
            evidence = getattr(ctx, "shape_map", None)
            if evidence is not None:
                x0, y0, x1, y1 = node.bbox
                region = evidence[y0:y1, x0:x1]
                ev = float(np.percentile(region, 90)) if region.size else 0.0
                features["shape"] = float(np.clip(0.45 * classical_shape + 0.55 * ev, 0, 1))
                features["shape_classical"] = classical_shape
                features["shape_evidence"] = ev
            else:
                features["shape"] = classical_shape
        semantic_ok, ref_vec, semantic_meta = semantic_ctx
        if (semantic_ok and ablation != "no_embeddings" and getattr(ctx.weights, "semantic", 0) > 0
                and counters["semantic"] < p.semantic_budget):
            gate = max(features.get("color", 0.0), features.get("texture", 0.0))
            if gate >= 0.20:
                try:
                    vec, meta = embedding_service.embed_one(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    cos = float(np.dot(ref_vec, vec))
                    features["semantic"] = float((cos + 1.0) / 2.0)
                    counters["semantic"] += 1
                    counters["semantic_cache_hits"] += int(meta["cache_hits"])
                    counters["semantic_cache_misses"] += int(meta["cache_misses"])
                except Exception:
                    semantic_ctx = (False, None, "fallo_en_inferencia")
        counters["feature_extractions"] += 1
        return features

    def _verify(self, node: QNode, ctx, ref, p, ablation, counters) -> tuple[dict | None, float]:
        """Local template refinement + descriptor check. Returns (candidate, ncc)."""
        t0 = time.perf_counter()
        w, h = ctx.work.shape[1], ctx.work.shape[0]
        x0, y0, x1, y1 = node.bbox
        nw, nh = x1 - x0, y1 - y0
        margin_x = max(10, int(nw * 1.45))
        margin_y = max(10, int(nh * 1.45))
        ex0, ey0 = max(0, x0 - margin_x), max(0, y0 - margin_y)
        ex1, ey1 = min(w, x1 + margin_x), min(h, y1 + margin_y)
        roi = ctx.work[ey0:ey1, ex0:ex1]
        base = max(nw, nh)
        scale_list = np.array([0.45, 0.65, 0.85, 1.10, 1.40, 1.75, 2.10, 2.50], np.float32) * base
        ref_aspect = ref.width / max(1, ref.height)
        best = (-1.0, None, None)
        for tw in scale_list:
            tw_i = int(round(float(tw)))
            th_i = int(round(tw_i / max(ref_aspect, 0.1)))
            if tw_i < 10 or th_i < 10 or tw_i >= roi.shape[1] or th_i >= roi.shape[0]:
                continue
            tpl = cv2.resize(ref.bgr, (tw_i, th_i), interpolation=cv2.INTER_AREA)
            try:
                resp = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            resp = np.nan_to_num(resp, nan=0.0, posinf=0.0, neginf=0.0)
            _, mx, _, loc = cv2.minMaxLoc(resp)
            if mx > best[0]:
                best = (float(mx), loc, (tw_i, th_i))
        counters["verifications"] += 1
        counters["verification_time_ms"] += (time.perf_counter() - t0) * 1000.0
        if best[1] is not None:
            bx, by = best[1]
            tw_i, th_i = best[2]
            rx0, ry0, rx1, ry1 = ex0 + bx, ey0 + by, ex0 + bx + tw_i, ey0 + by + th_i
            ncc = float(np.clip(best[0], 0.0, 1.0))
        else:
            rx0, ry0, rx1, ry1 = node.bbox
            ncc = 0.0
        if ncc > 0 and ncc < 0.22:
            # A template hit this weak is not a verifiable object match.
            ncc = 0.0
        refined = ctx.work[max(0, ry0):min(h, ry1), max(0, rx0):min(w, rx1)]
        desc = {}
        if refined.size:
            desc = region_feature_vector(ref, refined)
        w = self.weights
        weights = {"color": w.color, "texture": w.texture, "shape": w.shape}
        if ablation == "no_color":
            weights["color"] = 0
        if ablation == "no_texture":
            weights["texture"] = 0
        total = sum(weights.values())
        descriptor = (sum(weights[k] * desc.get(k, 0.0) for k in weights) / total) if total > 0 else 0.0
        if best[1] is None or ncc <= 0:
            score = float(np.clip(0.55 * node.priority + 0.45 * descriptor, 0, 1))
        else:
            score = float(np.clip(0.55 * ncc + 0.32 * descriptor + 0.13 * node.priority, 0, 1))
        bbox = [rx0 / ctx.factor, ry0 / ctx.factor, rx1 / ctx.factor, ry1 / ctx.factor]
        candidate = {
            "bbox": bbox,
            "score": score,
            "ncc": ncc,
            "descriptor_score": descriptor,
            "scores": {**desc, "template_ncc": ncc, "descriptor": descriptor,
                       "priority": node.priority},
            "node_id": node.id,
            "node_bbox": [v / ctx.factor for v in node.bbox],
            "depth": node.depth,
            "verification": {
                "method": "template_refinement + descriptors" if best[1] is not None
                else "descriptor_only",
                "template_size": list(best[2]) if best[2] else None,
                "refined": True,
                "note": "NCC es correlación normalizada; no es probabilidad.",
            },
            "verify_ms": (time.perf_counter() - t0) * 1000.0,
        }
        return candidate, ncc

    def run(self, ctx) -> EngineResult:
        t0 = time.perf_counter()
        p = self.params.bioinspired
        ablation = p.ablation
        ctx.work, ctx.factor = fit_width(ctx.search_bgr, p.resize_width)
        work = ctx.work
        f = ctx.factor
        h, w = work.shape[:2]
        ref = ReferenceProfile.from_bgr(ctx.target_bgr)
        shape_map = self._shape_evidence(ctx, ref, p)
        ctx.shape_map = shape_map
        feature_time = (time.perf_counter() - t0) * 1000.0
        semantic_ok, ref_vec, semantic_note = self._semantic_setup(ctx, p, ablation)
        semantic_meta = {"available": semantic_ok, "note": str(semantic_note) if not semantic_ok else "ok"}
        counters = {"feature_extractions": 0, "verifications": 0, "semantic": 0,
                    "semantic_cache_hits": 0, "semantic_cache_misses": 0,
                    "verification_time_ms": 0.0}
        nodes: dict[int, QNode] = {}
        trace_steps: list[dict] = []
        pending: set[int] = set()
        heap: list[tuple[float, int, int]] = []
        discarded: list[int] = []
        visited_points: list[tuple[float, float, float]] = []
        accepted: list[Detection] = []
        verified_candidates: list[dict] = []
        accepted_keys: set[tuple] = set()
        counter = 0
        node_counter = 0
        split_count = 0
        random_picks = 0
        selections = 0
        initial_count = 0
        start_loop = time.perf_counter()
        rng = np.random.default_rng(p.seed)
        heat = np.zeros((h, w), np.float32)

        def add_step(kind: str, node: QNode | None, reason: str, extra: dict | None = None):
            step = {
                "type": kind,
                "t": round((time.perf_counter() - t0) * 1000.0, 3),
                "reason": reason,
            }
            if node is not None:
                step.update({
                    "node_id": node.id,
                    "bbox": [round(v / f, 1) for v in node.bbox],
                    "workspace_bbox": list(node.bbox),
                    "depth": node.depth,
                    "priority": round(node.priority, 5),
                    "features": {k: round(float(v), 4) for k, v in node.features.items()},
                    "status": node.status,
                })
            if extra:
                step.update(extra)
            if len(trace_steps) < 600:
                trace_steps.append(step)

        def push(node: QNode):
            nonlocal counter
            nodes[node.id] = node
            pending.add(node.id)
            heapq.heappush(heap, (-node.priority, counter, node.id))
            counter += 1

        def evaluate_node(node: QNode):
            nonlocal feature_time
            tf = time.perf_counter()
            feats = self._features(node, ctx, ref, p, ablation, (semantic_ok, ref_vec, semantic_note), counters)
            feature_time += (time.perf_counter() - tf) * 1000.0
            node.features = feats
            cx, cy = (node.bbox[0] + node.bbox[2]) / 2, (node.bbox[1] + node.bbox[3]) / 2
            node.priority, node.effective_weights, node.ior = self._priority(
                feats, (cx, cy), p, ablation, visited_points
            )
            x0, y0, x1, y1 = node.bbox
            heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], node.priority)

        # ----- Phase 2: peripheral low-resolution quadtree roots ---------------
        xs = np.linspace(0, w, p.initial_grid_x + 1).astype(int)
        ys = np.linspace(0, h, p.initial_grid_y + 1).astype(int)
        if ablation == "no_quadtree":
            # Without subdivision, the same peripheral tiles are the only units.
            pass
        for gy in range(p.initial_grid_y):
            for gx in range(p.initial_grid_x):
                bbox = (int(xs[gx]), int(ys[gy]), int(xs[gx + 1]), int(ys[gy + 1]))
                if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8:
                    continue
                node = QNode(id=node_counter, bbox=bbox, depth=0, parent=None)
                node_counter += 1
                evaluate_node(node)
                node.status = "queued"
                node.reason = "Región inicial de visión periférica."
                push(node)
                initial_count += 1
                add_step("evaluate", node, "Región periférica evaluada y encolada.")
        for node in nodes.values():
            add_step("queued", node, "En cola de prioridad (max-heap).")

        # Phase 3/4: directed attention. First verify foveal proposals from the
        # appearance map, then the most salient peripheral quadtree regions.
        early_complete = False
        foveal_payload: dict = {"proposals": []}
        if True:
            proposals, foveal_meta = self._foveal_proposals(ctx, p, ablation, counters)
            foveal_payload = {"proposals": proposals, **foveal_meta}
            feature_time += float(foveal_meta.get("latency_ms", 0.0) or 0.0)
            for idx, prop in enumerate(proposals[:4]):
                if counters["verifications"] >= p.verify_budget:
                    break
                bx = prop["bbox"]
                node = QNode(id=900000 + idx, bbox=(int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])),
                             depth=0, parent=None, priority=float(prop["score"]))
                node.status = "verifying"
                candidate, ncc = self._verify(node, ctx, ref, p, ablation, counters)
                if candidate is None:
                    continue
                verified_candidates.append(candidate)
                add_step("preverify", node, "Verificación foveal dirigida por atención.",
                         {"score": round(candidate["score"], 5), "ncc": round(float(ncc), 5),
                          "candidate_bbox": [round(v, 1) for v in candidate["bbox"]],
                          "foveal_score": prop["score"]})
                score = candidate["score"]
                duplicate = any(iou(candidate["bbox"], d.bbox) > p.nms_iou for d in accepted)
                if (score >= ctx.params.threshold and ncc >= p.min_template_ncc
                        and candidate["descriptor_score"] >= p.min_descriptor and not duplicate):
                    det = Detection(
                        bbox=candidate["bbox"], score=score, engine=self.name, accepted=True,
                        reason=("Verificación foveal: NCC local + descriptores superan el umbral "
                                "y no duplica otra detección."),
                        scores=candidate["scores"], scale=1.0,
                        verification={**candidate["verification"], "node_id": node.id,
                                      "depth": 0, "ncc": candidate["ncc"],
                                      "descriptor": candidate["descriptor_score"],
                                      "foveal": True},
                    )
                    accepted.append(det)
                    accepted_keys.add(tuple(round(v, 1) for v in det.bbox))
                    node.status = "accepted"
                    add_step("accept", node, det.reason,
                             {"candidate_bbox": [round(v, 1) for v in det.bbox],
                              "score": round(score, 5), "ncc": round(float(ncc), 5)})
                    if ncc >= 0.35 and score >= ctx.params.threshold + 0.03:
                        early_complete = True
                        stop_reason = "accepted_confident"
                        break
        initial_top = sorted(nodes.values(), key=lambda n: n.priority, reverse=True)[:3]
        if early_complete:
            initial_top = []
        for node in initial_top:
            if counters["verifications"] >= p.verify_budget:
                break
            node.status = "verifying"
            candidate, ncc = self._verify(node, ctx, ref, p, ablation, counters)
            if candidate is None:
                node.status = "queued"
                continue
            verified_candidates.append(candidate)
            add_step("preverify", node,
                     "Verificación dirigida de la región periférica más saliente.",
                     {"score": round(candidate["score"], 5), "ncc": round(float(ncc), 5),
                      "candidate_bbox": [round(v, 1) for v in candidate["bbox"]]})
            score = candidate["score"]
            duplicate = any(iou(candidate["bbox"], d.bbox) > p.nms_iou for d in accepted)
            if score >= ctx.params.threshold and ncc >= p.min_template_ncc and not duplicate:
                det = Detection(
                    bbox=candidate["bbox"], score=score, engine=self.name, accepted=True,
                    reason=("Verificación dirigida: NCC local + descriptores superan el umbral "
                            "y no duplica otra detección."),
                    scores=candidate["scores"], scale=1.0,
                    verification={**candidate["verification"], "node_id": node.id,
                                  "depth": node.depth, "ncc": candidate["ncc"],
                                  "descriptor": candidate["descriptor_score"]},
                )
                accepted.append(det)
                accepted_keys.add(tuple(round(v, 1) for v in det.bbox))
                node.status = "accepted"
                node.reason = det.reason
                add_step("accept", node, det.reason,
                         {"candidate_bbox": [round(v, 1) for v in det.bbox],
                          "score": round(score, 5), "ncc": round(float(ncc), 5)})
                if ncc >= 0.50 and score >= ctx.params.threshold + 0.04:
                    early_complete = True
                    stop_reason = "accepted_confident"
                    break
            else:
                node.status = "queued"
                node.reason = "Verificación dirigida sin confianza suficiente; se mantiene en cola."

        if not early_complete:
            stop_reason = "frontier_exhausted"
        loop_start = time.perf_counter()
        while pending and not early_complete:
            elapsed_ms = (time.perf_counter() - start_loop) * 1000.0
            if elapsed_ms > p.time_budget_ms:
                stop_reason = "time_budget"
                break
            if counters["feature_extractions"] >= p.region_budget:
                stop_reason = "region_budget"
                break
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                raise RunCancelled("Ejecución cancelada por el usuario.")
            # choose max priority, with a small epsilon-greedy exploration branch
            chosen_id = None
            if (p.exploration > 0 and ablation != "no_exploration" and len(pending) > 2
                    and rng.random() < p.exploration):
                chosen_id = int(rng.choice(list(pending)))
                random_picks += 1
                pending.discard(chosen_id)
                selections += 1
                node = nodes[chosen_id]
                add_step("explore", node, "Exploración ε-greedy de una región de baja prioridad.")
            else:
                while heap:
                    negp, _, nid = heapq.heappop(heap)
                    if nid in pending:
                        chosen_id = nid
                        break
                if chosen_id is None:
                    break
                pending.discard(chosen_id)
                selections += 1
                node = nodes[chosen_id]
            if node.status in ("accepted", "discarded"):
                continue
            cx, cy = (node.bbox[0] + node.bbox[2]) / 2, (node.bbox[1] + node.bbox[3]) / 2
            visited_points.append((cx, cy, node.priority))
            if len(visited_points) > 300:
                visited_points = visited_points[-300:]
            node_width = node.bbox[2] - node.bbox[0]
            node_height = node.bbox[3] - node.bbox[1]
            is_leaf = (
                ablation == "no_quadtree"
                or node.depth >= p.max_depth
                or min(node_width, node_height) <= p.min_side
                or node.depth >= 5
            )
            should_verify = is_leaf or (
                counters["verifications"] < p.verify_budget
                and node.depth >= 1
                and node.priority >= max(0.25, p.verify_threshold * 0.65)
            )
            if should_verify:
                node.status = "verifying"
                candidate, ncc = self._verify(node, ctx, ref, p, ablation, counters)
                if candidate is not None:
                    verified_candidates.append(candidate)
                    score = candidate["score"]
                    duplicate = any(iou(candidate["bbox"], d.bbox) > p.nms_iou for d in accepted)
                    # A descriptor-only hit is not enough: require a genuine template
                    # verification, otherwise reject instead of inventing confidence.
                    verified_by_template = (ncc >= p.min_template_ncc and candidate["descriptor_score"] >= p.min_descriptor)
                    if score >= ctx.params.threshold and verified_by_template and not duplicate:
                        det = Detection(
                            bbox=candidate["bbox"], score=score, engine=self.name,
                            accepted=True,
                            reason=("Candidato verificado: NCC local + descriptores superan el umbral "
                                    "y no duplica otra detección."),
                            scores=candidate["scores"], scale=1.0,
                            verification={**candidate["verification"], "node_id": node.id,
                                          "depth": node.depth, "ncc": candidate["ncc"],
                                          "descriptor": candidate["descriptor_score"]},
                        )
                        accepted.append(det)
                        accepted_keys.add(tuple(round(v, 1) for v in det.bbox))
                        node.status = "accepted"
                        node.reason = det.reason
                        add_step("accept", node, det.reason, {
                            "candidate_bbox": [round(v, 1) for v in det.bbox],
                            "score": round(score, 5), "ncc": round(float(ncc), 5),
                        })
                        if len(accepted) >= ctx.params.max_results:
                            stop_reason = "accepted"
                            break
                        # Efficient, verifiable stop: good NCC margin.
                        if accepted and ncc >= 0.40 and score >= ctx.params.threshold + 0.05:
                            stop_reason = "accepted_confident"
                            break
                    else:
                        node.status = "discarded" if is_leaf else "verifying"
                        node.reason = ("Duplicado de una detección aceptada." if duplicate
                                       else ("Verificación por debajo del umbral." if verified_by_template
                                             else "Sin verificación suficiente (NCC o descriptores bajos)."))
                        add_step("discard", node, node.reason,
                                 {"score": round(score, 5), "ncc": round(float(ncc), 5)})
                if is_leaf:
                    if candidate is None:
                        node.reason = "Verificación sin candidato válido."
                        add_step("discard", node, node.reason)
                    continue
                # If a mid-depth candidate was rejected, continue subdividing it.
                if accepted:
                    continue

            # split promising node into four children
            node.status = "split"
            node.reason = "Región prometedora: se subdivide en cuatro hijos."
            add_step("split", node, node.reason)
            split_count += 1
            mx, my = (node.bbox[0] + node.bbox[2]) // 2, (node.bbox[1] + node.bbox[3]) // 2
            child_boxes = [
                (node.bbox[0], node.bbox[1], mx, my),
                (mx, node.bbox[1], node.bbox[2], my),
                (node.bbox[0], my, mx, node.bbox[3]),
                (mx, my, node.bbox[2], node.bbox[3]),
            ]
            children: list[QNode] = []
            for cb in child_boxes:
                if cb[2] - cb[0] < 8 or cb[3] - cb[1] < 8:
                    continue
                child = QNode(id=node_counter, bbox=cb, depth=node.depth + 1, parent=node.id)
                node_counter += 1
                evaluate_node(child)
                child.status = "queued"
                add_step("evaluate", child, "Hijo evaluado con características progresivas.")
                children.append(child)
            children.sort(key=lambda c: c.priority, reverse=True)
            pushed_any = False
            for rank, child in enumerate(children):
                promote_low = (rank == 0 and child.priority >= p.split_threshold * 0.75)
                if child.priority >= p.split_threshold or promote_low:
                    child.reason = "Prioridad suficiente para entrar en la cola."
                    push(child)
                    pushed_any = True
                    add_step("queued", child, child.reason)
                else:
                    child.status = "discarded"
                    child.reason = "Prioridad por debajo del umbral de subdivisión; queda en reserva."
                    nodes[child.id] = child
                    discarded.append(child.id)
                    add_step("discard", child, child.reason)
            if not pushed_any:
                node.reason = "Ningún hijo superó el umbral de subdivisión."
                add_step("discard", node, node.reason)
            # Revisit discarded regions when uncertainty is high (no accepted yet,
            # little frontier left, and a previously discarded region stands out).
            if not accepted and len(pending) <= 2 and discarded:
                revive = sorted(discarded, key=lambda i: nodes[i].priority, reverse=True)[:3]
                for rid in revive:
                    if rid in pending:
                        continue
                    rn = nodes[rid]
                    rn.status = "queued"
                    rn.reason = "Reexploración de región descartada por incertidumbre elevada."
                    pending.add(rid)
                    heapq.heappush(heap, (-rn.priority, counter, rid))
                    counter += 1
                    add_step("revisit", rn, rn.reason)
                discarded = [d for d in discarded if d not in pending]

        if not accepted and stop_reason == "frontier_exhausted":
            stop_reason = "all_frontier_examined"
        loop_ms = (time.perf_counter() - t0) * 1000.0
        ordered_candidates = sorted(verified_candidates, key=lambda c: c["score"], reverse=True)
        # Deduplicate overlapping verified candidates before exposing top-K.
        if ordered_candidates:
            boxes = np.array([c["bbox"] for c in ordered_candidates], np.float32)
            scores = np.array([c["score"] for c in ordered_candidates], np.float32)
            keep = nms(boxes, scores, max(0.75, p.nms_iou), max_results=ctx.params.max_results * 2)
            ordered_candidates = [ordered_candidates[i] for i in keep]
        top_k = []
        for c in ordered_candidates[:ctx.params.max_results]:
            is_accepted = tuple(round(v, 1) for v in c["bbox"]) in accepted_keys
            top_k.append(Detection(
                bbox=c["bbox"], score=c["score"], engine=self.name,
                accepted=is_accepted,
                reason=("Candidato verificado y aceptado." if is_accepted
                        else "Candidato alternativo por debajo del umbral."),
                scores=c["scores"], scale=1.0,
                verification={**c["verification"], "ncc": c["ncc"],
                              "descriptor": c["descriptor_score"], "node_id": c["node_id"]},
            ))
        for det in accepted:
            if not any(iou(det.bbox, t.bbox) >= 0.90 for t in top_k):
                top_k.insert(0, det)
        top_k = top_k[:ctx.params.max_results]
        if heat.max() > 0:
            heat = cv2.GaussianBlur(heat, (0, 0), 1.2)
        pending_regions = [nodes[i] for i in pending if i in nodes]
        discarded_regions = [nodes[i] for i in discarded if i in nodes and nodes[i].status == "discarded"]
        regions_payload = []
        for n in nodes.values():
            regions_payload.append({
                "id": n.id, "parent": n.parent, "depth": n.depth,
                "bbox": [round(v / f, 1) for v in n.bbox],
                "workspace_bbox": list(n.bbox),
                "priority": round(n.priority, 5),
                "ior": round(n.ior, 5),
                "features": {k: round(float(v), 4) for k, v in n.features.items()},
                "effective_weights": {k: round(float(v), 4) for k, v in n.effective_weights.items()},
                "status": n.status, "reason": n.reason,
            })
        trace = {
            "steps": trace_steps,
            "regions": regions_payload,
            "pending": [{"id": n.id, "bbox": [round(v / f, 1) for v in n.bbox],
                         "priority": round(n.priority, 5)} for n in pending_regions[:80]],
            "discarded": [{"id": n.id, "bbox": [round(v / f, 1) for v in n.bbox],
                           "priority": round(n.priority, 5), "reason": n.reason}
                          for n in discarded_regions[:80]],
            "initial_regions": initial_count,
            "splits": split_count,
            "random_exploration_fraction": round(random_picks / max(1, selections), 4),
            "weights_effective": {k: round(float(v), 4) for k, v in
                                  (nodes[0].effective_weights if nodes else {}).items()},
            "semantic": semantic_meta,
            "foveal": foveal_payload,
            "termination": stop_reason,
        }
        elapsed = (time.perf_counter() - t0) * 1000.0
        metrics = {
            "windows_evaluated": counters["feature_extractions"],
            "regions_evaluated": counters["feature_extractions"],
            "regions_verified": counters["verifications"],
            "splits": split_count,
            "pending_regions": len(pending_regions),
            "discarded_regions": len(discarded_regions),
            "pixels_processed": int(sum(
                (n.bbox[2] - n.bbox[0]) * (n.bbox[3] - n.bbox[1]) for n in nodes.values()
            )),
            "comparisons": int(counters["feature_extractions"] * (256 + ref.hog.size)),
            "semantic_evaluations": counters["semantic"],
            "semantic_cache_hits": counters["semantic_cache_hits"],
            "semantic_cache_misses": counters["semantic_cache_misses"],
            "exploration_ratio": round(random_picks / max(1, selections), 4),
            "foveal_proposals": len(foveal_payload.get("proposals", [])),
            "foveal_ms": foveal_payload.get("latency_ms"),
            "timing_ms": {
                "feature_extraction": round(feature_time, 3),
                "inference": round(max(0.0, elapsed - feature_time - counters["verification_time_ms"]), 3),
                "verification": round(counters["verification_time_ms"], 3),
                "total": round(elapsed, 3),
            },
            "weights": {"color": self.weights.color, "texture": self.weights.texture,
                        "shape": self.weights.shape, "semantic": self.weights.semantic,
                        "visited": self.weights.visited},
        }
        result = EngineResult(
            engine=self.name,
            status="found" if accepted else "not_found",
            detections=accepted,
            top_k=top_k,
            heatmap=heatmap_from_map(heat),
            trace=trace,
            metrics=metrics,
            limitations=[
                "Los pesos de prioridad son una hipótesis de diseño; no están calibrados como probabilidades.",
                "La parada temprana tras una detección fuerte puede omitir objetivos adicionales.",
                "La búsqueda no usa etiquetas reales ni aprende durante la ejecución.",
                "Los embeddings semánticos son opcionales y se limitan a regiones con puerta barata.",
            ],
            message=None if accepted else (
                f"OBJETO NO ENCONTRADO: {stop_reason}. Se examinaron "
                f"{counters['feature_extractions']} regiones y {counters['verifications']} candidatos."
            ),
        )
        return result
