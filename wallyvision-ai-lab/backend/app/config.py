from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent


def _path_env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


DATA_DIR = _path_env("WALLYVISION_DATA_DIR", BACKEND_DIR / "data")
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE_DIR = DATA_DIR / "samples"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
MODEL_DIR = _path_env("WALLYVISION_MODEL_DIR", ROOT_DIR / "models")
DB_PATH = _path_env("WALLYVISION_DB", DATA_DIR / "wallyvision.sqlite3")
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

MAX_UPLOAD_BYTES = int(os.environ.get("WALLYVISION_MAX_UPLOAD_MB", "16")) * 1024 * 1024
MAX_PIXELS = int(os.environ.get("WALLYVISION_MAX_PIXELS", "40000000"))
MAX_SIDE = int(os.environ.get("WALLYVISION_MAX_SIDE", "12000"))
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}

DINO_MODEL_FILENAME = os.environ.get("WALLYVISION_DINO_MODEL", "dinov2-small.onnx")
DINO_MODEL_URL = (
    "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx"
)
DINO_INPUT_SIZE = 224

APP_NAME = "WallyVision AI Lab"
APP_VERSION = "1.0.0"

for _p in (DATA_DIR, UPLOAD_DIR, SAMPLE_DIR, BENCHMARK_DIR, MODEL_DIR):
    _p.mkdir(parents=True, exist_ok=True)
