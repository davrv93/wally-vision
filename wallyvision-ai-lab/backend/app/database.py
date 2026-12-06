from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .config import DB_PATH


class Database:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init()

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=20)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self):
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    summary_json TEXT,
                    results_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    engine TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    latency_ms REAL,
                    status TEXT,
                    summary_json TEXT,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_created ON experiments(created_at DESC)")
            conn.commit()

    def record_experiment(self, *, kind: str, label: str, config: dict,
                          summary: dict | None = None, results: dict | None = None,
                          status: str = "completed", experiment_id: str | None = None) -> str:
        eid = experiment_id or uuid.uuid4().hex
        created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO experiments (id, kind, label, created_at, status, config_json, summary_json, results_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (eid, kind, label[:240], created, status,
                 json.dumps(config, ensure_ascii=False, default=str),
                 json.dumps(summary, ensure_ascii=False, default=str) if summary is not None else None,
                 json.dumps(results, ensure_ascii=False, default=str) if results is not None else None),
            )
            conn.commit()
        return eid

    def record_run(self, *, engine: str, latency_ms: float, status: str, summary: dict,
                   experiment_id: str | None = None) -> str:
        rid = uuid.uuid4().hex
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (id, experiment_id, engine, created_at, latency_ms, status, summary_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rid, experiment_id, engine, time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 float(latency_ms), status, json.dumps(summary, ensure_ascii=False, default=str)),
            )
            conn.commit()
        return rid

    def list_experiments(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, label, created_at, status, summary_json FROM experiments "
                "ORDER BY created_at DESC LIMIT ?", (min(max(limit, 1), 200),)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json")) if d.get("summary_json") else None
            out.append(d)
        return out

    def get_experiment(self, experiment_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        for key in ("config_json", "summary_json", "results_json"):
            target = key.replace("_json", "")
            d[target] = json.loads(d.pop(key)) if d.get(key) else None
        return d

    def stats(self) -> dict:
        with self._connect() as conn:
            ex = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        return {"experiments": ex, "runs": runs, "path": str(self.path)}


db = Database()
