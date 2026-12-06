from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import APP_NAME, APP_VERSION, FRONTEND_DIST, MAX_UPLOAD_BYTES, SAMPLE_DIR
from .database import db
from .embeddings import embedding_service
from .engines.base import RunCancelled
from .image_utils import ImageValidationError
from .jobs import job_manager
from .schemas import (
    AblationRequest, BenchmarkRequest, CancelRequest, CompareRequest, SearchRequest,
    SyntheticRequest,
)
from .search_service import (
    available_engines, cancel_run, execute_compare, execute_search,
)
from .storage import AssetStore
from .synthetic import SceneConfig, generate_scene

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Laboratorio reproducible de búsqueda visual bioinspirada. Sin etiquetas en los motores.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)
store = AssetStore()


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ImageValidationError)
async def image_validation_handler(request: Request, exc: ImageValidationError):
    return JSONResponse(status_code=422, content={"detail": str(exc), "code": "invalid_image"})


def _asset_or_404(asset_id: str):
    asset = store.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Recurso no encontrado.")
    return asset


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": __version__,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engines": available_engines(),
        "models": {"dinov2_small": embedding_service.status()},
        "database": db.stats(),
        "assets": len(store.list_assets()),
        "frontend_built": FRONTEND_DIST.is_dir(),
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_megapixels": int(os.environ.get("WALLYVISION_MAX_PIXELS", "40000000")) // 1_000_000,
            "allowed_formats": ["PNG", "JPEG", "WEBP"],
        },
    }


@app.get("/api/engines")
def engines():
    return {"engines": available_engines(), "models": {"dinov2_small": embedding_service.status()}}


@app.get("/api/models")
def models():
    return {
        "dinov2_small": embedding_service.status(),
        "note": "Modelo opcional. El modo clásico funciona sin descargarlo.",
    }


@app.post("/api/assets")
async def upload_asset(
    file: UploadFile = File(...),
    kind: str = Form("image"),
    name: str = Form(""),
):
    if kind not in {"scene", "target", "synthetic", "image"}:
        raise HTTPException(status_code=422, detail="Tipo de recurso inválido.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Archivo demasiado grande.")
    try:
        asset = store.save_upload(data, kind=kind, name=name or (file.filename or ""))
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return asset.public()


@app.get("/api/assets")
def list_assets(kind: str | None = Query(None, max_length=30), limit: int = Query(40, ge=1, le=200)):
    return {"assets": store.list_assets(kind=kind)[:limit]}


@app.get("/api/assets/{asset_id}")
def asset_meta(asset_id: str):
    return _asset_or_404(asset_id).public()


@app.get("/api/assets/{asset_id}/image")
def asset_image(asset_id: str):
    asset = _asset_or_404(asset_id)
    path = asset.path.resolve()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    return FileResponse(path, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=3600",
                                 "Content-Disposition": f'inline; filename="{asset.id}.png"'})


@app.get("/api/samples")
def samples():
    manifest_path = SAMPLE_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {"samples": [], "note": "Ejecute scripts/generate_dataset.py para crear muestras."}
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception:
        return {"samples": [], "note": "Manifiesto de muestras inválido."}
    out = []
    for item in manifest.get("samples", []):
        scene = store.get(item.get("scene_id", ""))
        target = store.get(item.get("target_id", ""))
        if scene and target:
            out.append({
                "id": item.get("sample_id"), "name": item.get("name", "Escena sintética"),
                "scene": scene.public(), "target": target.public(),
                "n_distractors": item.get("n_distractors"),
                "seed": item.get("seed"), "split": item.get("split", "demo"),
            })
    return {"samples": out, "generator": manifest.get("generator", "Python/OpenCV")}


@app.post("/api/synthetic")
def synthetic_generate(req: SyntheticRequest):
    cfg = SceneConfig(
        seed=req.seed, n_distractors=req.n_distractors, width=req.width,
        height=req.height, absent=req.absent, split="interactive",
    )
    scene = generate_scene(cfg)
    labels = scene.labels
    scene_asset = store.save_synthetic(scene.image, name=f"Sintética seed {req.seed}", ground_truth=labels)
    target_asset = store.save_synthetic(scene.target_reference, name=f"Referencia seed {req.seed}")
    return {
        "scene": scene_asset.public(), "target": target_asset.public(),
        "labels": labels,
        "note": "Las etiquetas se devuelven al evaluador; el buscador solo recibe las imágenes.",
    }


@app.post("/api/search")
def search(req: SearchRequest):
    image_asset = _asset_or_404(req.image_id)
    target_asset = _asset_or_404(req.target_id)
    try:
        return execute_search(
            image_asset, target_asset, req.engine, req.params,
            roi=req.roi, client_run_id=req.client_run_id,
        )
    except RunCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail={
            "message": f"Fallo real del motor: {type(exc).__name__}: {exc}",
            "hint": "No se devuelven resultados ficticios. Revise los logs del backend.",
        }) from exc


@app.post("/api/search/cancel")
def search_cancel(req: CancelRequest):
    return {"cancelled": cancel_run(req.run_id), "run_id": req.run_id}


@app.post("/api/search/compare")
def search_compare(req: CompareRequest):
    image_asset = _asset_or_404(req.image_id)
    target_asset = _asset_or_404(req.target_id)
    try:
        return execute_compare(image_asset, target_asset, req.engines, req.params, roi=req.roi)
    except RunCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/benchmarks")
def benchmark(req: BenchmarkRequest):
    job = job_manager.start_benchmark(req)
    return job


@app.post("/api/ablations")
def ablations(req: AblationRequest):
    job = job_manager.start_ablations(req)
    return job


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": job_manager.list()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, full: bool = Query(False)):
    job = job_manager.public(job_id, include_result=full)
    if job is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    ok = job_manager.cancel(job_id)
    if not ok:
        raise HTTPException(status_code=409, detail="El trabajo no existe o ya terminó.")
    return {"cancelled": True, "id": job_id}


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export_job(job_id: str, fmt: str):
    if fmt not in {"csv", "json"}:
        raise HTTPException(status_code=422, detail="Formato no soportado.")
    path = job_manager.artifact_path(job_id, fmt)
    if path is None:
        raise HTTPException(status_code=404, detail="Artefacto no disponible.")
    return FileResponse(path, filename=path.name,
                        media_type="text/csv" if fmt == "csv" else "application/json")


@app.get("/api/experiments")
def experiments(limit: int = Query(30, ge=1, le=200)):
    return {"experiments": db.list_experiments(limit)}


@app.get("/api/experiments/{experiment_id}")
def experiment_detail(experiment_id: str):
    item = db.get_experiment(experiment_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Experimento no encontrado.")
    return item


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Ruta API no encontrada.")
        index = FRONTEND_DIST / "index.html"
        if not index.is_file():
            raise HTTPException(status_code=404, detail="Frontend no compilado.")
        return FileResponse(index)
else:
    @app.get("/", include_in_schema=False)
    def api_root():
        return {
            "app": APP_NAME,
            "docs": "/docs",
            "note": "Frontend no compilado. Use `npm run dev` en frontend/ o compile con `npm run build`.",
        }
