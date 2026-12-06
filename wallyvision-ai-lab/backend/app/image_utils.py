"""Image safety, encoding helpers and geometric primitives."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import ALLOWED_FORMATS, MAX_PIXELS, MAX_SIDE


class ImageValidationError(ValueError):
    """Raised when an uploaded image is malformed or unsafe."""


Image.MAX_IMAGE_PIXELS = MAX_PIXELS


@dataclass
class DecodedImage:
    rgb: np.ndarray
    width: int
    height: int
    format: str
    sha256: str


def decode_image(data: bytes, *, max_bytes: int) -> DecodedImage:
    if not data:
        raise ImageValidationError("El archivo está vacío.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"El archivo supera el límite de {max_bytes // (1024 * 1024)} MB."
        )
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageValidationError("Formato no permitido. Use PNG, JPEG o WebP.")
            width, height = probe.size
            if width < 8 or height < 8:
                raise ImageValidationError("La imagen es demasiado pequeña (mínimo 8×8).")
            if max(width, height) > MAX_SIDE:
                raise ImageValidationError(f"El lado mayor excede {MAX_SIDE} px.")
            if width * height > MAX_PIXELS:
                raise ImageValidationError(
                    f"La imagen excede {MAX_PIXELS // 1_000_000} megapíxeles."
                )
            probe.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("El contenido no es una imagen válida.") from exc

    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError("No se pudo decodificar la imagen de forma segura.") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageValidationError("La imagen debe tener tres canales de color.")
    height, width = rgb.shape[:2]
    return DecodedImage(
        rgb=rgb,
        width=width,
        height=height,
        format=fmt,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def encode_png(rgb: np.ndarray, *, max_width: int | None = None) -> bytes:
    image = Image.fromarray(rgb)
    if max_width and image.width > max_width:
        image = image.resize(
            (max_width, max(1, round(image.height * max_width / image.width))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def clamp_bbox(bbox: list[float] | tuple[float, ...], width: int, height: int) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise ValueError("La caja debe ser [x0, y0, x1, y1].")
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if not all(np.isfinite([x0, y0, x1, y1])):
        raise ValueError("Coordenadas no finitas.")
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    xi0 = int(np.clip(round(x0), 0, width - 1))
    yi0 = int(np.clip(round(y0), 0, height - 1))
    xi1 = int(np.clip(round(x1), xi0 + 2, width))
    yi1 = int(np.clip(round(y1), yi0 + 2, height))
    return xi0, yi0, xi1, yi1


def iou(a: tuple[float, float, float, float] | list[float], b: tuple[float, float, float, float] | list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-9)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.3,
    max_results: int = 20,
) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size and len(keep) < max_results:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([iou(boxes[i], boxes[j]) for j in rest], dtype=np.float32)
        order = rest[ious <= iou_threshold]
    return keep


def crop_rgb(rgb: np.ndarray, bbox, margin: float = 0.0) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    mw, mh = (x1 - x0) * margin, (y1 - y0) * margin
    x0 = max(0, int(x0 - mw))
    y0 = max(0, int(y0 - mh))
    x1 = min(w, int(x1 + mw))
    y1 = min(h, int(y1 + mh))
    return rgb[y0:y1, x0:x1]


def fit_width(bgr: np.ndarray, width: int | None) -> tuple[np.ndarray, float]:
    if not width or bgr.shape[1] <= width:
        return bgr.copy(), 1.0
    scale = width / bgr.shape[1]
    resized = cv2.resize(
        bgr, (width, max(1, round(bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA
    )
    return resized, scale


def normalize_map(values: np.ndarray, low: float = 0.0, high: float = 100.0) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        return values
    lo, hi = np.percentile(values, [low, high])
    return np.clip((values - lo) / (hi - lo + 1e-9), 0.0, 1.0)


def downsample_heatmap(values: np.ndarray, width: int = 48, height: int = 30) -> dict:
    if values.ndim != 2 or values.size == 0:
        return {"width": 0, "height": 0, "values": []}
    if np.nanmax(values) > np.nanmin(values):
        norm = normalize_map(values)
    else:
        norm = np.zeros_like(values, dtype=np.float32)
    heat = cv2.resize(norm, (width, height), interpolation=cv2.INTER_AREA)
    return {
        "width": width,
        "height": height,
        "values": [[round(float(v), 4) for v in row] for row in heat],
    }


def bbox_list(bbox) -> list[float]:
    return [round(float(v), 2) for v in bbox]
