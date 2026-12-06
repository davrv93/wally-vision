"""Reproducible procedural benchmark scenes with ground truth.

This is the offline generator used by automated benchmarks. The interactive
Three.js generator lives in the frontend; both share the same experimental
contract (image + target reference + JSON/COCO/YOLO labels, seeds).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PALETTE = [
    (226, 196, 92), (76, 167, 217), (238, 138, 80), (102, 186, 120),
    (205, 105, 145), (152, 122, 200), (230, 230, 225), (86, 96, 118),
    (206, 75, 68), (93, 190, 185), (244, 174, 66), (167, 196, 84),
]

TARGET_CLASS = "wally"
DISTRACTOR_CLASS = "distractor"


@dataclass
class SceneConfig:
    seed: int = 42
    n_distractors: int = 150
    n_targets: int = 1
    width: int = 1280
    height: int = 800
    occlusion: float = 0.35
    rotation: bool = True
    lighting: float = 0.06
    scale_variation: float = 0.25
    noise: float = 2.0
    blur: float = 0.35
    similar_distractors: float = 0.18
    absent: bool = False
    split: str = "calibration"


@dataclass
class Scene:
    image: np.ndarray
    target_reference: np.ndarray
    labels: dict
    config: SceneConfig
    seed_used: int = 0
    path: Path | None = None


def _shade(color: tuple[int, int, int], value: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(c * value, 0, 255)) for c in color)


def _background(rng: random.Random, w: int, h: int) -> np.ndarray:
    top = np.array([199 + rng.randint(-5, 6), 203 + rng.randint(-5, 6), 194 + rng.randint(-5, 6)], np.float32)
    bottom = np.array([216 + rng.randint(-6, 5), 211 + rng.randint(-6, 5), 198 + rng.randint(-6, 5)], np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    base = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    img = np.broadcast_to(base, (h, w, 3)).copy()
    # grid / paper texture to make correlation non-degenerate
    step = rng.choice([28, 36, 44, 52])
    grid = img.copy()
    grid[::step, :, :] = np.clip(grid[::step, :, :] + 10, 0, 255)
    grid[:, ::step, :] = np.clip(grid[:, ::step, :] + 7, 0, 255)
    img = cv2.addWeighted(img, 0.86, grid, 0.14, 0)
    # soft geometric clutter
    for _ in range(max(12, (w * h) // 55000)):
        x, y = rng.randint(0, w), rng.randint(0, h)
        r = rng.randint(10, 80)
        color = tuple(int(c) for c in rng.choice(PALETTE))
        overlay = img.copy()
        cv2.circle(overlay, (x, y), r, color, -1, cv2.LINE_AA)
        alpha = rng.uniform(0.04, 0.10)
        img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    # subtle paper grain
    img += np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 1.4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _rotated_points(points: np.ndarray, center: tuple[float, float], angle: float) -> np.ndarray:
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    cx, cy = center
    out = points.copy()
    x = points[:, 0] - cx
    y = points[:, 1] - cy
    out[:, 0] = cx + c * x - s * y
    out[:, 1] = cy + s * x + c * y
    return out


def _draw_target(canvas: np.ndarray, x: float, y: float, size: int, *, alpha: float = 1.0,
                 rotation: float = 0.0) -> tuple[int, int, int, int]:
    """Wally-like character: bobble hat + red/white striped shirt + cane.

    (x, y) is the top-left of a size×size bounding box. The design is deliberately
    unique in its *combination* of features, while distractors share individual
    features.
    """
    s = size / 100.0
    cx = x + 50 * s
    by = y + 98 * s
    layer = np.zeros_like(canvas)
    # cane
    p0 = (int(cx + 25 * s), int(y + 72 * s))
    p1 = (int(cx + 31 * s), int(y + 97 * s))
    cv2.line(layer, p0, p1, (52, 38, 28), max(1, int(3 * s)), cv2.LINE_AA)
    cv2.ellipse(layer, (int(cx + 20 * s), int(y + 70 * s)), (int(11 * s), int(8 * s)),
                0, 80, 285, (52, 38, 28), max(1, int(3 * s)), cv2.LINE_AA)
    # legs
    for dx in (-12, 12):
        x0 = int(cx + dx * s - 6 * s)
        cv2.rectangle(layer, (x0, int(y + 72 * s)), (x0 + int(12 * s), int(y + 93 * s)),
                      (66, 78, 130), -1)
        cv2.ellipse(layer, (x0 + int(6 * s), int(y + 95 * s)), (int(8 * s), int(4 * s)),
                    0, 0, 360, (38, 30, 24), -1, cv2.LINE_AA)
    # striped torso
    rx0, ry0 = int(cx - 25 * s), int(y + 40 * s)
    rx1, ry1 = int(cx + 25 * s), int(y + 75 * s)
    cv2.rectangle(layer, (rx0, ry0), (rx1, ry1), (235, 235, 228), -1)
    band = max(2, int(6 * s))
    for yy in range(ry0, ry1, band * 2):
        cv2.rectangle(layer, (rx0, yy), (rx1, min(ry1, yy + band)), (44, 36, 178), -1)
    # unique checker scarf (absent from every distractor)
    cell = max(2, int(5 * s))
    for yy in range(int(y + 36 * s), int(y + 46 * s), cell):
        for xx in range(rx0, rx1, cell):
            col = (40, 210, 230) if ((xx // max(1, cell)) + (yy // max(1, cell))) % 2 else (220, 190, 30)
            cv2.rectangle(layer, (xx, yy), (xx + cell, yy + cell), col, -1)
    # unique five-point star on the chest
    star_c = (cx, y + 59 * s)
    pts = []
    for k in range(10):
        r = 10 * s if k % 2 == 0 else 4.5 * s
        a = math.radians(-90 + k * 36)
        pts.append((int(star_c[0] + r * math.cos(a)), int(star_c[1] + r * math.sin(a))))
    cv2.fillPoly(layer, [np.array(pts, np.int32)], (35, 220, 245), cv2.LINE_AA)
    cv2.polylines(layer, [np.array(pts, np.int32)], True, (25, 25, 30), max(1, int(1.2 * s)), cv2.LINE_AA)
    cv2.rectangle(layer, (rx0, ry0), (rx1, ry1), (28, 28, 32), max(1, int(1.4 * s)), cv2.LINE_AA)
    # arms
    cv2.line(layer, (rx0, int(y + 45 * s)), (int(cx - 33 * s), int(y + 71 * s)),
             (188, 145, 108), max(2, int(7 * s)), cv2.LINE_AA)
    cv2.line(layer, (rx1, int(y + 45 * s)), (int(cx + 32 * s), int(y + 69 * s)),
             (188, 145, 108), max(2, int(7 * s)), cv2.LINE_AA)
    # head
    cv2.ellipse(layer, (int(cx), int(y + 27 * s)), (int(16 * s), int(17 * s)), 0, 0, 360,
                (210, 165, 126), -1, cv2.LINE_AA)
    # bobble hat
    cv2.ellipse(layer, (int(cx), int(y + 15 * s)), (int(19 * s), int(13 * s)), 0, 180, 360,
                (46, 36, 178), -1, cv2.LINE_AA)
    cv2.rectangle(layer, (int(cx - 20 * s), int(y + 12 * s)), (int(cx + 20 * s), int(y + 18 * s)),
                  (235, 235, 228), -1)
    cv2.circle(layer, (int(cx), int(y + 3 * s)), max(2, int(5 * s)), (235, 235, 228), -1, cv2.LINE_AA)
    # glasses
    cv2.circle(layer, (int(cx - 6 * s), int(y + 28 * s)), max(2, int(5 * s)), (30, 30, 32),
               max(1, int(1.6 * s)), cv2.LINE_AA)
    cv2.circle(layer, (int(cx + 6 * s), int(y + 28 * s)), max(2, int(5 * s)), (30, 30, 32),
               max(1, int(1.6 * s)), cv2.LINE_AA)
    cv2.line(layer, (int(cx - 1 * s), int(y + 28 * s)), (int(cx + 1 * s), int(y + 28 * s)),
             (30, 30, 32), max(1, int(1.2 * s)))
    # mouth
    cv2.ellipse(layer, (int(cx), int(y + 35 * s)), (int(6 * s), int(4 * s)), 0, 20, 160,
                (80, 48, 45), max(1, int(1.5 * s)), cv2.LINE_AA)

    if rotation:
        m = cv2.getRotationMatrix2D((cx, y + size / 2), rotation, 1.0)
        layer = cv2.warpAffine(layer, m, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = cv2.warpAffine(np.where(layer.any(axis=2), 255, 0).astype(np.uint8), m,
                              (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
    else:
        mask = np.where(layer.any(axis=2), 255, 0).astype(np.uint8)
    if alpha >= 0.999:
        canvas[mask > 0] = layer[mask > 0]
    else:
        roi = mask > 0
        canvas[roi] = (canvas[roi] * (1 - alpha) + layer[roi] * alpha).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if xs.size:
        return (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
    return (int(x), int(y), int(x + size), int(y + size))


def _draw_distractor(canvas: np.ndarray, rng: random.Random, x: float, y: float, size: int,
                     *, similar: bool, angle: float = 0.0) -> tuple[int, int, int, int]:
    kind = rng.choice(["character", "backpack", "vehicle", "jar", "tool", "furniture"])
    color = tuple(int(c) for c in rng.choice(PALETTE))
    accent = _shade(tuple(int(c) for c in rng.choice(PALETTE)), rng.uniform(0.65, 1.0))
    layer = np.zeros_like(canvas)
    s = size / 100.0

    def pt(px, py):
        return (int(x + px * s), int(y + py * s))

    if kind == "character":
        shirt = (44, 36, 178) if similar and rng.random() < 0.65 else color
        stripe = similar and rng.random() < 0.75
        torso = [pt(27, 40), pt(73, 88)]
        cv2.rectangle(layer, torso[0], torso[1], shirt, -1)
        if stripe:
            for yy in range(torso[0][1], torso[1][1], max(3, int(9 * s))):
                cv2.rectangle(layer, (torso[0][0], yy), (torso[1][0], yy + max(2, int(3 * s))),
                              (238, 238, 232), -1)
        cv2.ellipse(layer, pt(50, 24), (int(16 * s), int(16 * s)), 0, 0, 360,
                    (205, 160, 120), -1, cv2.LINE_AA)
        hat = (44, 36, 178) if similar and rng.random() < 0.6 else accent
        cv2.ellipse(layer, pt(50, 12), (int(18 * s), int(10 * s)), 0, 180, 360, hat, -1, cv2.LINE_AA)
        cv2.rectangle(layer, pt(34, 10), pt(66, 15), hat, -1)
        for dx in (-6, 6):
            cv2.circle(layer, pt(50 + dx, 24), max(1, int(3 * s)), (35, 35, 38), -1, cv2.LINE_AA)
        for dx in (-11, 11):
            cv2.rectangle(layer, pt(50 + dx - 5, 88), pt(50 + dx + 5, 96),
                          (65, 75, 120), -1)
    elif kind == "backpack":
        cv2.ellipse(layer, pt(50, 55), (int(35 * s), int(38 * s)), 0, 0, 360, color, -1, cv2.LINE_AA)
        cv2.rectangle(layer, pt(18, 34), pt(82, 48), accent, -1)
        cv2.ellipse(layer, pt(50, 80), (int(24 * s), int(12 * s)), 0, 0, 360, accent, -1, cv2.LINE_AA)
        cv2.rectangle(layer, pt(10, 40), pt(22, 88), accent, max(2, int(5 * s)))
    elif kind == "vehicle":
        cv2.rectangle(layer, pt(10, 50), pt(90, 78), color, -1)
        cv2.rectangle(layer, pt(26, 30), pt(74, 52), accent, -1)
        for cx in (24, 76):
            cv2.circle(layer, pt(cx, 80), max(4, int(12 * s)), (35, 35, 40), -1, cv2.LINE_AA)
            cv2.circle(layer, pt(cx, 80), max(2, int(5 * s)), (180, 180, 180), -1, cv2.LINE_AA)
    elif kind == "jar":
        cv2.rectangle(layer, pt(28, 30), pt(72, 92), color, -1)
        cv2.ellipse(layer, pt(50, 30), (int(22 * s), int(8 * s)), 0, 0, 360, accent, -1, cv2.LINE_AA)
        cv2.rectangle(layer, pt(33, 18), pt(67, 32), accent, -1)
        cv2.rectangle(layer, pt(32, 52), pt(68, 66), (238, 238, 230), -1)
    elif kind == "tool":
        cv2.line(layer, pt(30, 85), pt(72, 22), accent, max(3, int(10 * s)), cv2.LINE_AA)
        cv2.circle(layer, pt(24, 88), max(4, int(14 * s)), color, -1, cv2.LINE_AA)
        cv2.ellipse(layer, pt(78, 18), (int(20 * s), int(12 * s)), 35, 0, 360, color, -1, cv2.LINE_AA)
    else:  # furniture
        cv2.rectangle(layer, pt(12, 30), pt(88, 58), color, -1)
        cv2.rectangle(layer, pt(18, 58), pt(26, 92), accent, -1)
        cv2.rectangle(layer, pt(74, 58), pt(82, 92), accent, -1)
        cv2.rectangle(layer, pt(8, 24), pt(92, 32), accent, -1)

    if angle:
        m = cv2.getRotationMatrix2D((x + size / 2, y + size / 2), angle, 1.0)
        layer = cv2.warpAffine(layer, m, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
        mask = np.where(layer.any(axis=2), 255, 0).astype(np.uint8)
    else:
        mask = np.where(layer.any(axis=2), 255, 0).astype(np.uint8)
    canvas[mask > 0] = layer[mask > 0]
    return (int(x), int(y), int(x + size), int(y + size))


def _target_reference(seed: int) -> np.ndarray:
    """Tight reference crop (small neutral margin), not a full scene panel."""
    h = w = 200
    top = np.array([198, 202, 193], np.float32)
    bottom = np.array([215, 210, 197], np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    canvas = np.broadcast_to(top[None, None, :] * (1 - t) + bottom[None, None, :] * t,
                             (h, w, 3)).astype(np.uint8)
    rng = np.random.default_rng(seed + 4)
    canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 2.0, canvas.shape), 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = _draw_target(canvas, 28, 24, 150, rotation=0.0)
    margin = 5
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(w, x1 + margin), min(h, y1 + margin)
    return canvas[y0:y1, x0:x1].copy()


def _apply_photometrics(img: np.ndarray, cfg: SceneConfig, rng: random.Random,
                        np_rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    bias = np_rng.uniform(-1, 1, 3) * cfg.lighting * 255
    gain = 1.0 + np_rng.uniform(-cfg.lighting, cfg.lighting)
    out = out * gain + bias
    if cfg.blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), cfg.blur)
    if cfg.noise > 0:
        out += np_rng.normal(0, cfg.noise, out.shape)
    # vignette
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    out *= np.clip(1.05 - 0.13 * r ** 2, 0.75, 1.0)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_scene(cfg: SceneConfig) -> Scene:
    rng = random.Random(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    img = _background(rng, cfg.width, cfg.height)
    objects: list[dict] = []
    target_boxes: list[tuple[int, int, int, int]] = []
    target_specs: list[dict] = []

    base = min(cfg.width, cfg.height)
    target_size = int(base * rng.uniform(0.17, 0.21))
    target_size = max(72, min(target_size, 180))
    positions: list[tuple[float, float]] = []

    def free_position(size: int, margin: int = 8) -> tuple[float, float]:
        for _ in range(60):
            x = rng.randint(margin, cfg.width - size - margin)
            y = rng.randint(margin, cfg.height - size - margin)
            if not any(abs((x + size / 2) - px) < size * 0.8 and abs((y + size / 2) - py) < size * 0.8
                       for px, py in positions):
                positions.append((x + size / 2, y + size / 2))
                return float(x), float(y)
        x = rng.randint(margin, cfg.width - size - margin)
        y = rng.randint(margin, cfg.height - size - margin)
        positions.append((x + size / 2, y + size / 2))
        return float(x), float(y)

    n_targets = 0 if cfg.absent else max(1, cfg.n_targets)
    for t in range(n_targets):
        tx, ty = free_position(target_size)
        angle = rng.uniform(-7, 7) if cfg.rotation else 0.0
        target_specs.append({"x": tx, "y": ty, "angle": angle, "size": target_size})

    # Draw the background crowd first. Only a small, controlled set of
    # foreground distractors is drawn after the target, so partial occlusion is
    # tested without burying the ground-truth object at high densities.
    n_occluders = 0 if not target_specs else min(cfg.n_distractors, max(0, int(round(cfg.occlusion * 5))))
    n_before = cfg.n_distractors - n_occluders

    def draw_distractor(size_override: int | None = None, position=None, similar=None):
        size_base = max(16, int(base * rng.uniform(0.045, 0.085)))
        if cfg.n_distractors > 1200:
            size_base = max(12, int(size_base * 0.72))
        size = size_override or max(9, int(size_base * (1 + rng.uniform(-cfg.scale_variation, cfg.scale_variation) * 0.45)))
        if position is None:
            x, y = free_position(size)
        else:
            x, y = position
            x = float(max(2, min(cfg.width - size - 2, x)))
            y = float(max(2, min(cfg.height - size - 2, y)))
        is_similar = rng.random() < cfg.similar_distractors if similar is None else similar
        angle = rng.uniform(-28, 28) if (cfg.rotation and rng.random() < 0.5) else 0.0
        bbox = _draw_distractor(img, rng, x, y, size, similar=is_similar, angle=angle)
        objects.append({"class": DISTRACTOR_CLASS, "bbox": bbox, "similar": is_similar,
                        "kind": "distractor", "occluded": False})
        return bbox

    for _ in range(max(0, n_before)):
        draw_distractor()

    for spec in target_specs:
        bbox = _draw_target(img, spec["x"], spec["y"], spec["size"],
                            rotation=float(spec["angle"]) if cfg.rotation else 0.0)
        target_boxes.append(bbox)
        objects.append({"class": TARGET_CLASS, "bbox": bbox, "similar": False,
                        "kind": "target", "occluded": False})

    # A few foreground distractors near the target create controllable partial
    # occlusion. Their boxes are annotated and visible in the labels.
    for i in range(n_occluders):
        if not target_specs:
            draw_distractor()
            continue
        spec = target_specs[i % len(target_specs)]
        occl_size = max(12, int(spec["size"] * rng.uniform(0.20, 0.38)))
        side = -1 if rng.random() < 0.5 else 1
        ox = spec["x"] + spec["size"] * (0.55 + rng.uniform(0.06, 0.22)) * side
        oy = spec["y"] + spec["size"] * rng.uniform(-0.18, 0.36)
        if side < 0:
            ox -= occl_size
        draw_distractor(size_override=occl_size, position=(ox, oy))

    # Compute estimated occlusion and target visibility from overlapping boxes.
    for tb in target_boxes:
        overlaps = []
        for ob in objects:
            if ob["kind"] == "target" or ob["bbox"] == tb:
                continue
            ox = max(0, min(tb[2], ob["bbox"][2]) - max(tb[0], ob["bbox"][0]))
            oy = max(0, min(tb[3], ob["bbox"][3]) - max(tb[1], ob["bbox"][1]))
            if ox * oy > 0:
                overlaps.append((ox * oy) / max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])))
        occluded = float(np.clip(sum(overlaps) * 0.55, 0, 0.92))
        for ob in objects:
            if ob["kind"] == "target" and ob["bbox"] == tb:
                ob["occlusion_estimate"] = round(occluded, 3)
                ob["visible_estimate"] = round(1 - occluded, 3)

    img = _apply_photometrics(img, cfg, rng, np_rng)
    reference = _target_reference(cfg.seed)

    labels = {
        "schema": "wallyvision.synthetic.v1",
        "seed": cfg.seed,
        "image_width": cfg.width,
        "image_height": cfg.height,
        "n_distractors": cfg.n_distractors,
        "n_targets": n_targets,
        "absent": cfg.absent,
        "split": cfg.split,
        "config": {
            "occlusion": cfg.occlusion,
            "rotation": cfg.rotation,
            "lighting": cfg.lighting,
            "scale_variation": cfg.scale_variation,
            "noise": cfg.noise,
            "blur": cfg.blur,
            "similar_distractors": cfg.similar_distractors,
        },
        "targets": [{"class": TARGET_CLASS, "bbox": bbox} for bbox in target_boxes],
        "objects": [
            {"class": o["class"], "bbox": list(o["bbox"]), "kind": o["kind"],
             "similar": o.get("similar", False),
             **({"occlusion_estimate": o["occlusion_estimate"],
                 "visible_estimate": o["visible_estimate"]} if "occlusion_estimate" in o else {})}
            for o in objects
        ],
        "provenance": "procedural Python/OpenCV generator (offline benchmark)",
    }
    return Scene(image=img, target_reference=reference, labels=labels, config=cfg, seed_used=cfg.seed)


def save_scene(scene: Scene, out_dir: Path, name: str) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / f"{name}.png"
    ref_path = out_dir / "target_reference.png"
    json_path = out_dir / f"{name}.json"
    coco_path = out_dir / f"{name}.coco.json"
    yolo_path = out_dir / f"{name}.yolo.txt"
    cv2.imwrite(str(image_path), scene.image)
    cv2.imwrite(str(ref_path), scene.target_reference)
    labels = dict(scene.labels)
    labels["image"] = image_path.name
    labels["target_reference"] = ref_path.name
    json_path.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    classes = [TARGET_CLASS, DISTRACTOR_CLASS]
    images = [{"id": 1, "file_name": image_path.name, "width": scene.config.width,
               "height": scene.config.height}]
    annotations = []
    for i, obj in enumerate(labels["objects"], start=1):
        x0, y0, x1, y1 = obj["bbox"]
        annotations.append({
            "id": i, "image_id": 1, "category_id": classes.index(obj["class"]) + 1,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
        })
    coco = {
        "info": {"description": "WallyVision synthetic benchmark", "version": "1.0",
                 "seed": scene.config.seed},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
    }
    coco_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    y_lines = []
    for obj in labels["objects"]:
        x0, y0, x1, y1 = obj["bbox"]
        cls = classes.index(obj["class"])
        cx = ((x0 + x1) / 2) / scene.config.width
        cy = ((y0 + y1) / 2) / scene.config.height
        bw = (x1 - x0) / scene.config.width
        bh = (y1 - y0) / scene.config.height
        y_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    yolo_path.write_text("\n".join(y_lines) + "\n", encoding="utf-8")
    return {
        "image": str(image_path), "labels": str(json_path), "coco": str(coco_path),
        "yolo": str(yolo_path), "target_reference": str(ref_path), "meta": labels,
    }


def generate_dataset(
    out_dir: Path,
    *,
    n_scenes: int = 8,
    distractor_counts: list[int] | None = None,
    seeds: list[int] | None = None,
    split: str = "calibration",
    width: int = 1280,
    height: int = 800,
    absent_every: int = 0,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    distractor_counts = distractor_counts or [100, 500, 1000, 3000]
    seeds = seeds or list(range(1000, 1000 + n_scenes))
    scenes = []
    for i in range(n_scenes):
        seed = seeds[i % len(seeds)]
        cfg = SceneConfig(
            seed=seed,
            n_distractors=distractor_counts[i % len(distractor_counts)],
            width=width,
            height=height,
            absent=bool(absent_every and i % absent_every == 0),
            split=split,
            similar_distractors=0.18 if i % 2 else 0.28,
        )
        scene = generate_scene(cfg)
        saved = save_scene(scene, out_dir, f"{split}_{i:03d}_seed{seed}")
        scenes.append(saved)
    manifest = {
        "schema": "wallyvision.dataset.v1",
        "split": split,
        "generator": "Python/OpenCV procedural generator",
        "n_scenes": n_scenes,
        "seeds": seeds,
        "distractor_counts": distractor_counts,
        "scenes": scenes,
    }
    (out_dir / f"manifest_{split}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
