#!/usr/bin/env python3
"""Generate reproducible demo samples and optional benchmark datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.synthetic import SceneConfig, generate_dataset, generate_scene, save_scene  # noqa: E402


def build_demo_samples(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = out_dir / "demo"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i, (seed, count, name) in enumerate([
        (123, 150, "Playa de distracciones"),
        (777, 400, "Multitud densa"),
        (2026, 120, "Escena nocturna controlada"),
    ]):
        cfg = SceneConfig(seed=seed, n_distractors=count, width=1280, height=800,
                          split="demo", similar_distractors=0.2)
        scene = generate_scene(cfg)
        base = f"demo_{i + 1:02d}_seed{seed}"
        saved = save_scene(scene, scenes_dir, base)
        scene_path = Path(saved["image"])
        target_path = Path(saved["target_reference"])
        scene_id = f"smp-demo{i + 1:02d}-scene"
        target_id = f"smp-demo{i + 1:02d}-target"
        samples.append({
            "sample_id": f"demo{i + 1:02d}",
            "name": name,
            "seed": seed,
            "n_distractors": count,
            "split": "demo",
            "scene_id": scene_id,
            "target_id": target_id,
            "scene": str(scene_path.relative_to(out_dir)),
            "target": str(target_path.relative_to(out_dir)),
            "labels": scene.labels,
            "sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
        })
    manifest = {
        "schema": "wallyvision.samples.v1",
        "generator": "Python/OpenCV procedural generator",
        "samples": samples,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "backend" / "data" / "samples")
    parser.add_argument("--benchmark-out", type=Path, default=None)
    parser.add_argument("--n-scenes", type=int, default=8)
    args = parser.parse_args()
    manifest = build_demo_samples(args.out)
    print(f"Muestras: {len(manifest['samples'])} en {args.out}")
    if args.benchmark_out:
        ds = generate_dataset(args.benchmark_out, n_scenes=args.n_scenes,
                              distractor_counts=[100, 500, 1000, 3000], split="calibration")
        print(f"Dataset: {ds['n_scenes']} escenas en {args.benchmark_out}")


if __name__ == "__main__":
    main()
