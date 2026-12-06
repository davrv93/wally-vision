#!/usr/bin/env python3
"""Download the optional DINOv2 Small ONNX model once (about 88 MB)."""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import DINO_MODEL_FILENAME, DINO_MODEL_URL, MODEL_DIR  # noqa: E402


def progress(blocks, block_size, total):
    if total > 0:
        pct = min(100.0, blocks * block_size * 100.0 / total)
        print(f"\rDescargando {pct:5.1f}%", end="", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--url", default=DINO_MODEL_URL)
    args = parser.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODEL_DIR / DINO_MODEL_FILENAME
    if dest.is_file() and not args.force:
        print(f"Ya existe: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(".part")
    print(f"Modelo opcional DINOv2 Small\nOrigen: {args.url}\nDestino: {dest}")
    urllib.request.urlretrieve(args.url, tmp, reporthook=progress)
    print()
    if tmp.stat().st_size < 10_000_000:
        tmp.unlink(missing_ok=True)
        raise SystemExit("La descarga no parece un modelo ONNX válido.")
    tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    (dest.with_suffix(".sha256")).write_text(digest + "\n")
    print(f"Listo: {dest.stat().st_size / 1e6:.1f} MB\nSHA-256: {digest}")


if __name__ == "__main__":
    main()
