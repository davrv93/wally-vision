"""Deterministic classical visual features shared by engines B and E.

All similarities are exposed in [0, 1]. They are *similarity scores*, not
calibrated probabilities. Histogram distances use the Bhattacharyya coefficient
through OpenCV's HISTCMP_BHATTACHARYYA (distance in [0,1]); the similarity is
1 - distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

HOG = cv2.HOGDescriptor(
    _winSize=(64, 64),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def color_descriptors(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    lab_hist = cv2.calcHist([lab], [0, 1, 2], None, [6, 6, 6], [0, 256, 0, 256, 0, 256])
    return _l1(hs.astype(np.float32)), _l1(lab_hist.astype(np.float32))


def _l1(hist: np.ndarray) -> np.ndarray:
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def bhattacharyya_similarity(a: np.ndarray, b: np.ndarray) -> float:
    try:
        d = float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
    except cv2.error:
        return 0.0
    return float(np.clip(1.0 - d, 0.0, 1.0))


def color_similarity(ref: "ReferenceProfile", bgr: np.ndarray) -> float:
    hs, lab = color_descriptors(bgr)
    return float(np.clip(0.55 * bhattacharyya_similarity(ref.hsv_hist, hs)
                         + 0.45 * bhattacharyya_similarity(ref.lab_hist, lab), 0.0, 1.0))


def lbp_image(gray: np.ndarray) -> np.ndarray:
    """8-neighbour LBP, vectorised over the image (uint8 codes)."""
    g = gray.astype(np.int16)
    padded = cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    h, w = gray.shape
    center = g
    code = np.zeros((h, w), dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        code |= ((neighbour >= center).astype(np.uint8) << bit)
    return code


def lbp_hist(bgr: np.ndarray) -> np.ndarray:
    gray = to_gray(bgr)
    if gray.size == 0:
        return np.zeros(256, np.float32)
    if max(gray.shape) > 256:
        scale = 256 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    codes = lbp_image(gray)
    hist = np.bincount(codes.ravel(), minlength=256).astype(np.float32)
    return _l1(hist)


def lbp_similarity(ref: "ReferenceProfile", bgr: np.ndarray) -> float:
    return bhattacharyya_similarity(ref.lbp_hist, lbp_hist(bgr))


def hog_descriptor(bgr: np.ndarray) -> np.ndarray:
    gray = to_gray(bgr)
    if gray.size == 0:
        return np.zeros(1764, np.float32)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    vec = HOG.compute(gray).ravel().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.size != b.size or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def edge_grid(bgr: np.ndarray, grid: int = 8) -> np.ndarray:
    gray = to_gray(bgr)
    edges = cv2.Canny(gray, 50, 140)
    resized = cv2.resize(edges, (grid, grid), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return resized.ravel()


def _hu_signature(bgr: np.ndarray) -> np.ndarray:
    gray = to_gray(bgr)
    edges = cv2.Canny(gray, 50, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7, np.float32)
    contour = max(contours, key=cv2.contourArea)
    hu = cv2.HuMoments(cv2.moments(contour)).ravel()
    out = np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.clip(out.astype(np.float32), -30, 30)


def shape_similarity(ref: "ReferenceProfile", bgr: np.ndarray) -> float:
    if bgr.shape[0] < 6 or bgr.shape[1] < 6:
        return 0.0
    grid_sim = (cosine_similarity(ref.edge_grid, edge_grid(bgr)) + 1.0) / 2.0
    hu = _hu_signature(bgr)
    hu_dist = float(np.mean(np.abs(hu - ref.hu)) / 30.0)
    hu_sim = float(np.clip(1.0 - hu_dist, 0.0, 1.0))
    aspect = bgr.shape[1] / max(1, bgr.shape[0])
    asp_sim = math.exp(-abs(math.log(max(aspect, 0.02) / max(ref.aspect, 0.02))))
    return float(np.clip(0.50 * grid_sim + 0.25 * hu_sim + 0.25 * asp_sim, 0.0, 1.0))


def texture_similarity(ref: "ReferenceProfile", bgr: np.ndarray) -> tuple[float, float, float]:
    """Returns (combined LBP+HOG texture, LBP, HOG)."""
    lbp = lbp_similarity(ref, bgr)
    hog = (cosine_similarity(ref.hog, hog_descriptor(bgr)) + 1.0) / 2.0
    return float(np.clip(0.55 * lbp + 0.45 * hog, 0.0, 1.0)), lbp, hog


def orb_features(bgr: np.ndarray, max_features: int = 1800) -> tuple[list, np.ndarray | None]:
    gray = to_gray(bgr)
    if max(gray.shape) > 1400:
        scale = 1400 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    kp, desc = orb.detectAndCompute(gray, None)
    if desc is None:
        desc = None
    return kp, desc


@dataclass
class ReferenceProfile:
    bgr: np.ndarray
    width: int
    height: int
    hsv_hist: np.ndarray
    lab_hist: np.ndarray
    lbp_hist: np.ndarray
    hog: np.ndarray
    edge_grid: np.ndarray
    hu: np.ndarray
    aspect: float
    orb_kp: list = field(default_factory=list)
    orb_desc: np.ndarray | None = None
    embedding: np.ndarray | None = None
    extraction_ms: float = 0.0

    @classmethod
    def from_bgr(cls, bgr: np.ndarray, *, max_side: int = 900) -> "ReferenceProfile":
        import time

        t0 = time.perf_counter()
        work = bgr
        if max(work.shape[:2]) > max_side:
            scale = max_side / max(work.shape[:2])
            work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hsv, lab = color_descriptors(work)
        kp, desc = orb_features(work)
        profile = cls(
            bgr=work,
            width=int(work.shape[1]),
            height=int(work.shape[0]),
            hsv_hist=hsv,
            lab_hist=lab,
            lbp_hist=lbp_hist(work),
            hog=hog_descriptor(work),
            edge_grid=edge_grid(work),
            hu=_hu_signature(work),
            aspect=work.shape[1] / max(1, work.shape[0]),
            orb_kp=kp,
            orb_desc=desc,
        )
        profile.extraction_ms = (time.perf_counter() - t0) * 1000.0
        return profile


def region_feature_vector(ref: ReferenceProfile, bgr: np.ndarray, include_color=True,
                          include_texture=True, include_shape=True) -> dict:
    out = {}
    if include_color:
        out["color"] = color_similarity(ref, bgr)
    if include_texture:
        combined, lbp, hog = texture_similarity(ref, bgr)
        out["texture"] = combined
        out["lbp"] = lbp
        out["hog"] = hog
    if include_shape:
        out["shape"] = shape_similarity(ref, bgr)
    return out
