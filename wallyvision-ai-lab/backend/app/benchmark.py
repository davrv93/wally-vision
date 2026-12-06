"""Reproducible benchmark and ablation runners with split calibration/evaluation."""

from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .embeddings import embedding_service
from .engines import ENGINE_LABELS
from .image_utils import iou
from .schemas import AblationRequest, BenchmarkRequest, SearchParams
from .search_service import execute_engine_arrays
from .synthetic import SceneConfig, generate_scene, save_scene


class JobCancelled(RuntimeError):
    pass


@dataclass
class Prediction:
    score: float
    correct: bool
    iou: float


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, p)), 3)


def latency_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median_ms": None, "p95_ms": None, "std_ms": None,
                "mean_ms": None, "min_ms": None, "max_ms": None}
    arr = np.array(values, dtype=np.float64)
    return {
        "n": len(values),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def average_precision(preds: list[Prediction], n_positive: int) -> float | None:
    """All-point interpolated AP for the single target class."""
    if n_positive <= 0:
        return None
    if not preds:
        return 0.0
    ordered = sorted(preds, key=lambda p: p.score, reverse=True)
    tp = fp = 0
    precision = []
    recall = []
    for pred in ordered:
        if pred.correct:
            tp += 1
        else:
            fp += 1
        precision.append(tp / max(1, tp + fp))
        recall.append(tp / n_positive)
    # Continuous all-point interpolation.
    mrec = [0.0] + recall + [1.0]
    mpre = [1.0] + precision + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return round(float(ap), 5)


def aggregate_metrics(runs: list[dict], split: str | None = None) -> dict:
    subset = [r for r in runs if split is None or r["split"] == split]
    tp = sum(r["tp"] for r in subset)
    fp = sum(r["fp"] for r in subset)
    fn = sum(r["fn"] for r in subset)
    n_pos = sum(r["n_positive"] for r in subset)
    n_absent = sum(1 for r in subset if r["absent"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    ious = [r["best_iou"] for r in subset if r["tp"] and r["best_iou"] is not None]
    preds = [Prediction(p["score"], bool(p["correct"]), float(p["iou"]))
             for r in subset for p in r.get("prediction_details", [])]
    ap = average_precision(preds, n_pos)
    return {
        "images": len(subset),
        "positive_images": n_pos,
        "absent_images": n_absent,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "mean_iou_matched": round(float(np.mean(ious)), 5) if ious else None,
        "average_precision": ap,
        "mAP": None,
        "mAP_note": "Solo existe una clase de objetivo (wally); mAP no es informativo y se reporta null.",
        "false_positive_rate": round(fp / max(1, fp + tp + n_absent), 5),
        "latency_ms": latency_stats([r["latency_ms"] for r in subset]),
        "resources": {
            "regions_median": round(float(np.median([r["regions"] for r in subset])), 1) if subset else None,
            "pixels_median": round(float(np.median([r["pixels"] for r in subset])), 1) if subset else None,
            "comparisons_median": round(float(np.median([r["comparisons"] for r in subset])), 1) if subset else None,
            "memory_mb_median": round(float(np.median([r["memory_mb"] for r in subset])), 2) if subset else None,
            "feature_ms_median": _percentile([r["feature_ms"] for r in subset], 50),
            "inference_ms_median": _percentile([r["inference_ms"] for r in subset], 50),
        },
    }


def _scene_specs(req: BenchmarkRequest) -> list[dict]:
    calib_n = max(1, len(req.seeds) // 2)
    specs = []
    counter = 0
    for count in req.distractor_counts:
        for si, seed in enumerate(req.seeds):
            split = "calibration" if si < calib_n else "evaluation"
            absent = False
            if req.absent_fraction > 0:
                # Deterministic pseudo-random absence: every ~1/fraction scene.
                period = max(2, int(round(1 / req.absent_fraction))) if req.absent_fraction else 999
                absent = (counter % period == period - 1)
            for rep in range(req.reps):
                specs.append({
                    "scene_id": f"n{count}_s{seed}_r{rep}",
                    "seed": int(seed + rep * 10007),
                    "n_distractors": int(count),
                    "split": split,
                    "absent": absent,
                })
                counter += 1
    return specs


def _generate_benchmark_scenes(req: BenchmarkRequest, out_dir: Path,
                               progress: Callable[[str, float], None],
                               cancel_event: threading.Event) -> list[dict]:
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    specs = _scene_specs(req)
    out = []
    total = len(specs)
    for i, spec in enumerate(specs):
        if cancel_event.is_set():
            raise JobCancelled("Benchmark cancelado.")
        progress(f"Generando escena {i + 1}/{total} · {spec['n_distractors']} distractores", 0.02 + 0.18 * (i / max(1, total)))
        cfg = SceneConfig(
            seed=spec["seed"], n_distractors=spec["n_distractors"],
            n_targets=0 if spec["absent"] else 1,
            width=req.width, height=req.height,
            split=spec["split"], absent=spec["absent"],
            similar_distractors=0.22, rotation=True, occlusion=0.35,
        )
        scene = generate_scene(cfg)
        name = spec["scene_id"]
        saved = save_scene(scene, scenes_dir, name)
        unique_ref = scenes_dir / f"{name}_target.png"
        unique_ref.write_bytes(Path(saved["target_reference"]).read_bytes())
        spec.update({
            "image_path": saved["image"],
            "reference_path": str(unique_ref),
            "labels": saved["meta"],
        })
        out.append(spec)
    return out


def _evaluate_detections(payload: dict, labels: dict) -> dict:
    gt = [obj["bbox"] for obj in labels.get("objects", []) if obj["class"] == "wally"]
    accepted = [d for d in payload.get("detections", []) if d.get("accepted", True)]
    n_positive = len(gt)
    prediction_details = []
    matched_gt = set()
    tp = fp = 0
    best_iou = 0.0
    for detection in accepted:
        bx = detection["bbox"]
        best_idx, best = -1, 0.0
        for gi, box in enumerate(gt):
            value = iou(bx, box)
            if value > best:
                best, best_idx = value, gi
        correct = bool(best >= 0.5 and best_idx not in matched_gt)
        if correct:
            matched_gt.add(best_idx)
            tp += 1
            best_iou = max(best_iou, best)
        else:
            fp += 1
        prediction_details.append({"score": float(detection.get("score", 0.0)),
                                   "correct": correct, "iou": round(float(best), 5)})
    fn = max(0, n_positive - tp)
    return {
        "tp": tp, "fp": fp, "fn": fn, "n_positive": n_positive,
        "best_iou": round(best_iou, 5) if tp else None,
        "prediction_details": prediction_details,
    }


def write_csv(runs: list[dict], path: Path):
    fields = [
        "engine", "cache_mode", "split", "scene_id", "seed", "n_distractors", "absent",
        "status", "latency_ms", "feature_ms", "inference_ms", "verification_ms",
        "memory_mb", "regions", "pixels", "comparisons", "tp", "fp", "fn",
        "precision", "recall", "f1", "best_iou", "top_score", "top_bbox", "gt_boxes", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r.get(k) for k in fields})


def _run_engine_scene(image, reference, engine: str, params: SearchParams,
                      cold: bool, meta: dict) -> dict:
    t0 = time.perf_counter()
    try:
        payload = execute_engine_arrays(image, reference, engine, params, cold_cache=cold)
        metrics = payload.get("metrics", {})
        timing = metrics.get("timing_ms", {})
        evaluation = _evaluate_detections(payload, meta["labels"])
        top = payload.get("top_k", [{}])[0] if payload.get("top_k") else {}
        precision = evaluation["tp"] / max(1, evaluation["tp"] + evaluation["fp"])
        recall = evaluation["tp"] / max(1, evaluation["tp"] + evaluation["fn"])
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "engine": engine,
            "cache_mode": "cold" if cold else "warm",
            "split": meta["split"],
            "scene_id": meta["scene_id"],
            "seed": meta["seed"],
            "n_distractors": meta["n_distractors"],
            "absent": meta["absent"],
            "status": payload.get("status"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "engine_latency_ms": payload.get("latency_ms"),
            "feature_ms": float(timing.get("feature_extraction", 0) or 0),
            "inference_ms": float(timing.get("inference", 0) or 0),
            "verification_ms": float(timing.get("verification", 0) or 0),
            "memory_mb": float(metrics.get("memory_mb", 0) or 0),
            "regions": int(metrics.get("windows_evaluated", 0) or 0),
            "pixels": int(metrics.get("pixels_processed", 0) or 0),
            "comparisons": int(metrics.get("comparisons", 0) or 0),
            "semantic_evaluations": int(metrics.get("semantic_evaluations", 0) or 0),
            "tp": evaluation["tp"], "fp": evaluation["fp"], "fn": evaluation["fn"],
            "n_positive": evaluation["n_positive"],
            "precision": round(precision, 5), "recall": round(recall, 5),
            "f1": round(f1, 5), "best_iou": evaluation["best_iou"],
            "prediction_details": evaluation["prediction_details"],
            "top_score": top.get("score"),
            "top_bbox": top.get("bbox"),
            "gt_boxes": [obj["bbox"] for obj in meta["labels"].get("objects", []) if obj["class"] == "wally"],
            "error": None,
        }
    except Exception as exc:
        return {
            "engine": engine, "cache_mode": "cold" if cold else "warm",
            "split": meta["split"], "scene_id": meta["scene_id"], "seed": meta["seed"],
            "n_distractors": meta["n_distractors"], "absent": meta["absent"],
            "status": "error", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "feature_ms": 0.0, "inference_ms": 0.0, "verification_ms": 0.0,
            "memory_mb": 0.0, "regions": 0, "pixels": 0, "comparisons": 0,
            "semantic_evaluations": 0,
            "tp": 0, "fp": 0, "fn": 0, "n_positive": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "best_iou": None,
            "prediction_details": [], "top_score": None, "top_bbox": None,
            "gt_boxes": [], "error": str(exc),
        }


def run_benchmark(req: BenchmarkRequest, out_dir: Path,
                  progress: Callable[[str, float], None],
                  cancel_event: threading.Event) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    req = req.model_copy(deep=True)
    req.params.threshold = req.threshold
    # Load the optional embedding model *before* timing starts. Otherwise the
    # first measured run would include one-off session initialization and bias
    # the cold/warm comparison.
    warmup = None
    if embedding_service.available:
        try:
            import numpy as _np
            _t = time.perf_counter()
            embedding_service.embed_one(_np.zeros((64, 64, 3), dtype=_np.uint8))
            warmup = round((time.perf_counter() - _t) * 1000.0, 2)
        except Exception as exc:
            warmup = f"unavailable: {exc}"
    progress("Preparando escenas reproducibles", 0.01)
    scenes = _generate_benchmark_scenes(req, out_dir, progress, cancel_event)
    cache_modes = ["warm", "cold"] if "warm" in req.cache_modes and "cold" in req.cache_modes else list(req.cache_modes)
    total_runs = len(scenes) * len(req.engines) * len(cache_modes)
    runs: list[dict] = []
    index = 0
    for engine in req.engines:
        for cache_mode in cache_modes:
            for scene in scenes:
                if cancel_event.is_set():
                    raise JobCancelled("Benchmark cancelado.")
                index += 1
                progress(
                    f"{ENGINE_LABELS.get(engine, engine)} · {cache_mode} · "
                    f"{scene['n_distractors']} distractores · escena {index}/{total_runs}",
                    0.20 + 0.78 * (index / max(1, total_runs)),
                )
                image = cv2.imread(scene["image_path"], cv2.IMREAD_COLOR)
                reference = cv2.imread(scene["reference_path"], cv2.IMREAD_COLOR)
                if image is None or reference is None:
                    runs.append({
                        "engine": engine, "cache_mode": cache_mode, "split": scene["split"],
                        "scene_id": scene["scene_id"], "seed": scene["seed"],
                        "n_distractors": scene["n_distractors"], "absent": scene["absent"],
                        "status": "error", "latency_ms": 0.0, "feature_ms": 0.0,
                        "inference_ms": 0.0, "verification_ms": 0.0, "memory_mb": 0.0,
                        "regions": 0, "pixels": 0, "comparisons": 0, "tp": 0, "fp": 0,
                        "fn": 0, "n_positive": 0, "precision": 0.0, "recall": 0.0,
                        "f1": 0.0, "best_iou": None, "prediction_details": [],
                        "top_score": None, "top_bbox": None, "gt_boxes": [],
                        "error": "No se pudo leer la escena.",
                    })
                    continue
                params = req.params.model_copy(deep=True)
                params.cache_mode = cache_mode
                runs.append(_run_engine_scene(image, reference, engine, params,
                                              cold=(cache_mode == "cold"), meta=scene))
    elapsed_total = time.perf_counter() - t_start
    progress("Agregando métricas y exportando", 0.99)
    by_engine: dict[str, dict] = {}
    for engine in req.engines:
        engine_runs = [r for r in runs if r["engine"] == engine]
        by_engine[engine] = {
            "label": ENGINE_LABELS.get(engine, engine),
            "combined": aggregate_metrics(engine_runs),
            "calibration": aggregate_metrics(engine_runs, "calibration"),
            "evaluation": aggregate_metrics(engine_runs, "evaluation"),
            "errors": sum(1 for r in engine_runs if r["status"] == "error"),
            "cache": {
                mode: {
                    "metrics": aggregate_metrics([r for r in engine_runs if r["cache_mode"] == mode]),
                    "latency_ms": latency_stats([r["latency_ms"] for r in engine_runs if r["cache_mode"] == mode]),
                }
                for mode in cache_modes
            },
        }
    all_metrics = aggregate_metrics(runs)
    summary = {
        "schema": "wallyvision.benchmark.v1",
        "label": req.label,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": req.model_dump(),
        "n_scenes": len(scenes),
        "n_runs": len(runs),
        "n_errors": sum(1 for r in runs if r["status"] == "error"),
        "elapsed_seconds": round(elapsed_total, 2),
        "overall": all_metrics,
        "by_engine": by_engine,
        "scenes": [{k: s[k] for k in ("scene_id", "seed", "n_distractors", "split", "absent")} for s in scenes],
        "environment": {
            "python": __import__("sys").version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": __import__("platform").platform(),
            "cpu_count": __import__("os").cpu_count(),
            "dinov2": embedding_service.status(),
            "model_warmup_ms": warmup,
        },
        "methodology": {
            "split": "Primeras seeds = calibración, resto = evaluación. Las etiquetas solo se usan aquí, nunca en los motores.",
            "match": "Una detección aceptada es TP si IoU ≥ 0,5 con el objetivo. Detecciones adicionales = FP; objetivo no detectado = FN.",
            "absent_scenes": "Escenas sin objetivo detectan falsos positivos.",
            "ap": "AP por interpolación de todos los puntos sobre predicciones aceptadas de la clase wally.",
            "latency": "Tiempo de pared medido en el backend; la animación de la UI no altera la medición.",
        },
    }
    results = {"summary": summary, "runs": runs}
    (out_dir / "benchmark.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(runs, out_dir / "benchmark.csv")
    return {
        "summary": summary,
        "runs": runs,
        "artifacts": {
            "json": str(out_dir / "benchmark.json"),
            "csv": str(out_dir / "benchmark.csv"),
            "summary": str(out_dir / "summary.json"),
        },
    }


def run_ablations(req: AblationRequest, out_dir: Path,
                  progress: Callable[[str, float], None],
                  cancel_event: threading.Event) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    specs = []
    for count in req.distractor_counts:
        for si, seed in enumerate(req.seeds):
            split = "calibration" if si < max(1, len(req.seeds) // 2) else "evaluation"
            specs.append({
                "scene_id": f"abl_n{count}_s{seed}", "seed": int(seed + 500),
                "n_distractors": int(count), "split": split, "absent": False,
            })
    scenes = []
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    for i, spec in enumerate(specs):
        if cancel_event.is_set():
            raise JobCancelled("Ablación cancelada.")
        progress(f"Escena de ablación {i + 1}/{len(specs)}", 0.03 + 0.22 * i / max(1, len(specs)))
        cfg = SceneConfig(seed=spec["seed"], n_distractors=spec["n_distractors"],
                          width=req.width, height=req.height, split=spec["split"],
                          similar_distractors=0.25)
        scene = generate_scene(cfg)
        saved = save_scene(scene, scenes_dir, spec["scene_id"])
        unique_ref = scenes_dir / f"{spec['scene_id']}_target.png"
        unique_ref.write_bytes(Path(saved["target_reference"]).read_bytes())
        spec.update({"image_path": saved["image"], "reference_path": str(unique_ref),
                     "labels": saved["meta"]})
        scenes.append(spec)
    rows = []
    total = len(req.configs) * len(scenes)
    idx = 0
    for config in req.configs:
        for scene in scenes:
            if cancel_event.is_set():
                raise JobCancelled("Ablación cancelada.")
            idx += 1
            progress(f"Ablación {config} · escena {idx}/{total}", 0.25 + 0.73 * idx / max(1, total))
            image = cv2.imread(scene["image_path"], cv2.IMREAD_COLOR)
            reference = cv2.imread(scene["reference_path"], cv2.IMREAD_COLOR)
            params = SearchParams(threshold=req.threshold)
            params.bioinspired.ablation = config
            params.cache_mode = "cold"
            run = _run_engine_scene(image, reference, "bioinspired", params, cold=True, meta=scene)
            run["ablation"] = config
            rows.append(run)
    summary = {}
    baseline = None
    for config in req.configs:
        subset = [r for r in rows if r["ablation"] == config]
        metrics = aggregate_metrics(subset)
        if config == "all":
            baseline = metrics
        summary[config] = {
            "label": config,
            "metrics": metrics,
            "latency_ms": latency_stats([r["latency_ms"] for r in subset]),
            "semantic_evaluations_median": round(float(np.median([
                r.get("semantic_evaluations", 0) for r in subset])) if subset else 0, 1),
        }
    for config, item in summary.items():
        if baseline and config != "all":
            item["delta"] = {
                "precision": round(item["metrics"]["precision"] - baseline["precision"], 5),
                "recall": round(item["metrics"]["recall"] - baseline["recall"], 5),
                "f1": round(item["metrics"]["f1"] - baseline["f1"], 5),
                "ap": (round((item["metrics"]["average_precision"] or 0) - (baseline["average_precision"] or 0), 5)
                       if baseline["average_precision"] is not None else None),
                "latency_ms": round(item["latency_ms"]["median_ms"] - baseline["latency_ms"]["median_ms"], 3)
                if item["latency_ms"]["median_ms"] is not None and baseline["latency_ms"]["median_ms"] is not None else None,
            }
    result = {
        "schema": "wallyvision.ablation.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": req.model_dump(),
        "summary": summary,
        "runs": rows,
        "n_scenes": len(scenes),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "note": "Cada ablación se ejecuta con caché fría sobre exactamente las mismas escenas.",
    }
    (out_dir / "ablations.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(rows, out_dir / "ablations.csv")
    return {"summary": summary, "runs": rows,
            "artifacts": {"json": str(out_dir / "ablations.json"), "csv": str(out_dir / "ablations.csv")}}
