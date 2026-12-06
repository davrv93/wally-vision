from __future__ import annotations

import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from .benchmark import JobCancelled, run_ablations, run_benchmark
from .config import BENCHMARK_DIR
from .database import db
from .schemas import AblationRequest, BenchmarkRequest


JOBS_DIR = BENCHMARK_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)


class JobManager:
    def __init__(self):
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _new(self, kind: str, request: dict) -> tuple[str, dict]:
        job_id = uuid.uuid4().hex[:16]
        job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "stage": "En cola",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "started_at": None,
            "finished_at": None,
            "request": request,
            "result": None,
            "error": None,
            "cancel_event": threading.Event(),
            "out_dir": JOBS_DIR / f"{kind}_{job_id}",
            "experiment_id": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            if len(self._jobs) > 30:
                for old in sorted(self._jobs.values(), key=lambda j: j["created_at"])[:-20]:
                    if old["status"] in ("completed", "failed", "cancelled"):
                        self._jobs.pop(old["id"], None)
        return job_id, job

    def start_benchmark(self, req: BenchmarkRequest) -> dict:
        job_id, job = self._new("benchmark", req.model_dump())
        job["out_dir"].mkdir(parents=True, exist_ok=True)

        def progress(stage: str, value: float):
            with self._lock:
                job["stage"] = stage
                job["progress"] = round(min(0.999, max(0.0, value)), 4)

        def worker():
            try:
                with self._lock:
                    job["status"] = "running"
                    job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                result = run_benchmark(req, job["out_dir"], progress, job["cancel_event"])
                if job["cancel_event"].is_set():
                    raise JobCancelled("Benchmark cancelado.")
                summary = result["summary"]
                eid = db.record_experiment(
                    kind="benchmark", label=req.label, config=req.model_dump(),
                    summary=summary, results=summary, status="completed",
                )
                with self._lock:
                    job["status"] = "completed"
                    job["progress"] = 1.0
                    job["stage"] = "Completado"
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    job["result"] = result
                    job["experiment_id"] = eid
            except JobCancelled as exc:
                with self._lock:
                    job["status"] = "cancelled"
                    job["stage"] = str(exc)
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["stage"] = "Error"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    job["traceback"] = traceback.format_exc()

        threading.Thread(target=worker, daemon=True, name=f"benchmark-{job_id}").start()
        return self.public(job_id, include_result=False)

    def start_ablations(self, req: AblationRequest) -> dict:
        job_id, job = self._new("ablation", req.model_dump())
        job["out_dir"].mkdir(parents=True, exist_ok=True)

        def progress(stage: str, value: float):
            with self._lock:
                job["stage"] = stage
                job["progress"] = round(min(0.999, max(0.0, value)), 4)

        def worker():
            try:
                with self._lock:
                    job["status"] = "running"
                    job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                result = run_ablations(req, job["out_dir"], progress, job["cancel_event"])
                if job["cancel_event"].is_set():
                    raise JobCancelled("Ablación cancelada.")
                eid = db.record_experiment(
                    kind="ablation", label="Ablaciones WallyVision", config=req.model_dump(),
                    summary=result["summary"], results=result["summary"], status="completed",
                )
                with self._lock:
                    job["status"] = "completed"
                    job["progress"] = 1.0
                    job["stage"] = "Completado"
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    job["result"] = result
                    job["experiment_id"] = eid
            except JobCancelled as exc:
                with self._lock:
                    job["status"] = "cancelled"
                    job["stage"] = str(exc)
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["stage"] = "Error"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    job["traceback"] = traceback.format_exc()

        threading.Thread(target=worker, daemon=True, name=f"ablation-{job_id}").start()
        return self.public(job_id, include_result=False)

    def public(self, job_id: str, include_result: bool = True) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            out = {k: v for k, v in job.items() if k not in ("cancel_event", "out_dir", "traceback")}
            if include_result:
                out["result"] = job["result"]
            else:
                if job["result"]:
                    compact = {"summary": job["result"].get("summary")}
                    for key in ("n_scenes", "elapsed_seconds", "artifacts", "n_runs"):
                        if key in job["result"]:
                            compact[key] = job["result"][key]
                    out["result"] = compact
                else:
                    out["result"] = None
            return out

    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [{
                "id": j["id"], "kind": j["kind"], "status": j["status"],
                "progress": j["progress"], "stage": j["stage"],
                "created_at": j["created_at"], "finished_at": j["finished_at"],
            } for j in jobs]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] in ("completed", "failed", "cancelled"):
                return False
            job["cancel_event"].set()
            job["stage"] = "Cancelando…"
            return True

    def artifact_path(self, job_id: str, fmt: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or not job["result"]:
                return None
            base = Path(job["out_dir"])
            candidates = list(base.glob(f"*.{fmt}"))
            for candidate in candidates:
                resolved = candidate.resolve()
                if base.resolve() not in resolved.parents:
                    continue
                return resolved
        return None


job_manager = JobManager()
