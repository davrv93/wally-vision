"""Asset store: validated uploads, deterministic sample discovery, no user paths."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import MAX_UPLOAD_BYTES, SAMPLE_DIR, UPLOAD_DIR
from .image_utils import ImageValidationError, decode_image


@dataclass
class Asset:
    id: str
    path: Path
    width: int
    height: int
    kind: str
    format: str
    sha256: str
    created_at: float
    name: str = ""
    ground_truth: dict | None = field(default=None, repr=False)

    def public(self) -> dict:
        return {
            "id": self.id,
            "width": self.width,
            "height": self.height,
            "kind": self.kind,
            "format": self.format,
            "sha256": self.sha256,
            "name": self.name,
            "url": f"/api/assets/{self.id}/image",
            "created_at": self.created_at,
            "has_ground_truth": self.ground_truth is not None,
        }


class AssetStore:
    def __init__(self, upload_dir: Path = UPLOAD_DIR, sample_dir: Path = SAMPLE_DIR):
        self.upload_dir = Path(upload_dir)
        self.sample_dir = Path(sample_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self._assets: dict[str, Asset] = {}
        self._lock = threading.Lock()
        self._load_persisted()
        self.load_samples()

    def _load_persisted(self):
        for meta_path in sorted(self.upload_dir.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text())
                image_path = self.upload_dir / meta["file"]
                if not image_path.is_file():
                    continue
                asset = Asset(
                    id=meta["id"], path=image_path, width=int(meta["width"]),
                    height=int(meta["height"]), kind=meta.get("kind", "image"),
                    format=meta.get("format", "PNG"), sha256=meta.get("sha256", ""),
                    created_at=float(meta.get("created_at", 0)), name=meta.get("name", ""),
                    ground_truth=meta.get("ground_truth"),
                )
                self._assets[asset.id] = asset
            except Exception:
                continue

    def load_samples(self):
        manifest_path = self.sample_dir / "manifest.json"
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            return
        for item in manifest.get("samples", []):
            for role in ("scene", "target"):
                rel = item.get(role)
                if not rel:
                    continue
                path = (self.sample_dir / rel).resolve()
                if not path.is_file() or self.sample_dir.resolve() not in path.parents:
                    continue
                try:
                    with Image.open(path) as im:
                        width, height = im.size
                        fmt = im.format or "PNG"
                except Exception:
                    continue
                asset_id = item.get(f"{role}_id") or f"smp-{uuid.uuid5(uuid.NAMESPACE_URL, str(path)).hex[:12]}"
                self._assets[asset_id] = Asset(
                    id=asset_id, path=path, width=width, height=height, kind=role,
                    format=fmt, sha256=item.get("sha256", ""), created_at=path.stat().st_mtime,
                    name=item.get("name", path.stem),
                    ground_truth=item.get("labels") if role == "scene" else None,
                )

    def save_upload(self, data: bytes, *, kind: str, name: str = "") -> Asset:
        decoded = decode_image(data, max_bytes=MAX_UPLOAD_BYTES)
        asset_id = uuid.uuid4().hex
        filename = f"{asset_id}.png"
        path = self.upload_dir / filename
        # Re-encode from the decoded pixels only: strips metadata and any
        # polyglot payload, and normalises the served format.
        Image.fromarray(decoded.rgb).save(path, format="PNG", optimize=True)
        asset = Asset(
            id=asset_id, path=path, width=decoded.width, height=decoded.height,
            kind=kind if kind in {"scene", "target", "synthetic"} else "image",
            format=decoded.format, sha256=decoded.sha256, created_at=time.time(),
            name=name[:180], ground_truth=None,
        )
        self._assets[asset.id] = asset
        self._write_meta(asset)
        return asset

    def save_synthetic(self, rgb: np.ndarray, *, name: str, ground_truth: dict | None = None) -> Asset:
        asset_id = uuid.uuid4().hex
        path = self.upload_dir / f"{asset_id}.png"
        Image.fromarray(rgb).save(path, format="PNG", optimize=True)
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        asset = Asset(
            id=asset_id, path=path, width=int(rgb.shape[1]), height=int(rgb.shape[0]),
            kind="synthetic", format="PNG", sha256=digest, created_at=time.time(),
            name=name[:180], ground_truth=ground_truth,
        )
        self._assets[asset.id] = asset
        self._write_meta(asset)
        return asset

    def _write_meta(self, asset: Asset):
        meta = {
            "id": asset.id, "file": asset.path.name, "width": asset.width,
            "height": asset.height, "kind": asset.kind, "format": asset.format,
            "sha256": asset.sha256, "created_at": asset.created_at, "name": asset.name,
            "ground_truth": asset.ground_truth,
        }
        (self.upload_dir / f"{asset.id}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    def get(self, asset_id: str) -> Asset | None:
        with self._lock:
            return self._assets.get(asset_id)

    def require(self, asset_id: str) -> Asset:
        asset = self.get(asset_id)
        if asset is None:
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="Recurso no encontrado.")
        return asset

    def register_sample_pair(self, scene_path: Path, target_path: Path, name: str,
                             labels: dict | None = None, sample_id: str | None = None) -> dict:
        scene_path = Path(scene_path)
        target_path = Path(target_path)
        sid = sample_id or uuid.uuid5(uuid.NAMESPACE_URL, str(scene_path)).hex[:12]
        scene_asset_id = f"smp-{sid}-scene"
        target_asset_id = f"smp-{sid}-target"
        import hashlib
        for aid, path, role, gt in (
            (scene_asset_id, scene_path, "scene", labels),
            (target_asset_id, target_path, "target", None),
        ):
            with Image.open(path) as im:
                width, height = im.size
                fmt = im.format or "PNG"
            self._assets[aid] = Asset(
                id=aid, path=path, width=width, height=height, kind=role, format=fmt,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                created_at=path.stat().st_mtime, name=name, ground_truth=gt,
            )
        return {"sample_id": sid, "scene_id": scene_asset_id, "target_id": target_asset_id}

    def list_assets(self, kind: str | None = None) -> list[dict]:
        with self._lock:
            assets = list(self._assets.values())
        if kind:
            assets = [a for a in assets if a.kind == kind]
        return [a.public() for a in sorted(assets, key=lambda x: x.created_at, reverse=True)]
