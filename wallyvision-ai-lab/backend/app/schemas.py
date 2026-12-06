from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

EngineName = Literal["exhaustive", "appearance", "geometry", "embeddings", "bioinspired"]


class Weights(BaseModel):
    color: float = Field(0.30, ge=0, le=2)
    texture: float = Field(0.22, ge=0, le=2)
    shape: float = Field(0.16, ge=0, le=2)
    semantic: float = Field(0.24, ge=0, le=2)
    visited: float = Field(0.18, ge=0, le=2)


class ExhaustiveParams(BaseModel):
    scales: int = Field(7, ge=2, le=12)
    scale_min: float = Field(0.55, ge=0.15, le=1.0)
    scale_max: float = Field(1.55, ge=1.0, le=3.0)
    stride: int = Field(7, ge=2, le=48)
    nms_iou: float = Field(0.30, ge=0.05, le=0.9)
    preprocessing: Literal["color", "gray"] = "color"

    @model_validator(mode="after")
    def check_scales(self):
        if self.scale_min > self.scale_max:
            raise ValueError("scale_min debe ser <= scale_max")
        return self


class AppearanceParams(BaseModel):
    scales: int = Field(5, ge=2, le=9)
    scale_min: float = Field(0.55, ge=0.2, le=1.0)
    scale_max: float = Field(1.45, ge=1.0, le=3.0)
    stride: int = Field(11, ge=3, le=48)
    nms_iou: float = Field(0.30, ge=0.05, le=0.9)
    color_weight: float = Field(0.38, ge=0, le=1)
    texture_weight: float = Field(0.34, ge=0, le=1)
    shape_weight: float = Field(0.28, ge=0, le=1)


class GeometryParams(BaseModel):
    descriptor: Literal["orb", "sift"] = "sift"
    max_features: int = Field(3000, ge=200, le=8000)
    ratio: float = Field(0.85, ge=0.45, le=0.95)
    min_matches: int = Field(6, ge=4, le=100)
    ransac_px: float = Field(5.0, ge=1.0, le=20.0)
    nms_iou: float = Field(0.35, ge=0.05, le=0.9)


class EmbeddingParams(BaseModel):
    grid_x: int = Field(8, ge=3, le=20)
    grid_y: int = Field(6, ge=3, le=16)
    scales: int = Field(3, ge=1, le=5)
    scale_min: float = Field(0.70, ge=0.3, le=1.0)
    scale_max: float = Field(1.35, ge=1.0, le=2.5)
    nms_iou: float = Field(0.30, ge=0.05, le=0.9)
    batch_size: int = Field(8, ge=1, le=32)


class BioParams(BaseModel):
    initial_grid_x: int = Field(5, ge=2, le=12)
    initial_grid_y: int = Field(4, ge=2, le=10)
    max_depth: int = Field(3, ge=1, le=6)
    min_side: int = Field(34, ge=12, le=200)
    exploration: float = Field(0.12, ge=0, le=0.5)
    verify_threshold: float = Field(0.50, ge=0, le=1)
    verify_budget: int = Field(14, ge=1, le=200)
    split_threshold: float = Field(0.30, ge=0, le=1)
    ior_strength: float = Field(0.25, ge=0, le=1)
    ior_radius: float = Field(0.08, ge=0.01, le=0.5)
    resize_width: int = Field(640, ge=256, le=1600)
    nms_iou: float = Field(0.30, ge=0.05, le=0.9)
    region_budget: int = Field(140, ge=8, le=600)
    time_budget_ms: int = Field(15000, ge=500, le=120000)
    semantic_budget: int = Field(10, ge=0, le=64)
    min_template_ncc: float = Field(0.32, ge=0.0, le=0.95)
    min_descriptor: float = Field(0.55, ge=0.0, le=1.0)
    seed: int = Field(7, ge=0, le=2**31 - 1)
    ablation: Literal[
        "all", "no_color", "no_texture", "no_embeddings",
        "no_quadtree", "no_ior", "no_exploration",
    ] = "all"


class SearchParams(BaseModel):
    analysis_width: int = Field(1100, ge=320, le=2400)
    threshold: float = Field(0.40, ge=0.0, le=1.0)
    max_results: int = Field(8, ge=1, le=20)
    nms_iou: float = Field(0.30, ge=0.05, le=0.95)
    exhaustive: ExhaustiveParams = Field(default_factory=ExhaustiveParams)
    appearance: AppearanceParams = Field(default_factory=AppearanceParams)
    geometry: GeometryParams = Field(default_factory=GeometryParams)
    embeddings: EmbeddingParams = Field(default_factory=EmbeddingParams)
    bioinspired: BioParams = Field(default_factory=BioParams)
    weights: Weights = Field(default_factory=Weights)
    cache_mode: Literal["warm", "cold"] = "warm"


class SearchRequest(BaseModel):
    image_id: str = Field(min_length=8, max_length=80)
    target_id: str = Field(min_length=8, max_length=80)
    engine: EngineName
    params: SearchParams = Field(default_factory=SearchParams)
    roi: list[float] | None = None
    client_run_id: str | None = Field(None, max_length=80)

    @field_validator("image_id", "target_id")
    @classmethod
    def safe_id(cls, v: str):
        if not all(c.isalnum() or c in "-_" for c in v):
            raise ValueError("Identificador de recurso inválido.")
        return v

    @field_validator("roi")
    @classmethod
    def roi_shape(cls, v):
        if v is not None and len(v) != 4:
            raise ValueError("ROI debe ser [x0,y0,x1,y1].")
        return v


class CompareRequest(BaseModel):
    image_id: str
    target_id: str
    engines: list[EngineName] = Field(min_length=1, max_length=5)
    params: SearchParams = Field(default_factory=SearchParams)
    roi: list[float] | None = None


class CancelRequest(BaseModel):
    run_id: str = Field(min_length=8, max_length=80)


class BenchmarkRequest(BaseModel):
    engines: list[EngineName] = Field(default_factory=lambda: ["bioinspired"])
    distractor_counts: list[int] = Field(default_factory=lambda: [100, 500, 1000, 3000])
    seeds: list[int] = Field(default_factory=lambda: [101, 211, 307])
    width: int = Field(960, ge=480, le=1920)
    height: int = Field(600, ge=360, le=1200)
    reps: int = Field(1, ge=1, le=5)
    cache_modes: list[Literal["cold", "warm"]] = Field(default_factory=lambda: ["cold", "warm"])
    threshold: float = Field(0.52, ge=0, le=1)
    include_calibration: bool = True
    absent_fraction: float = Field(0.15, ge=0.0, le=0.5)
    params: SearchParams = Field(default_factory=SearchParams)
    label: str = Field("benchmark", max_length=120)

    @field_validator("distractor_counts")
    @classmethod
    def valid_counts(cls, v):
        for n in v:
            if n < 0 or n > 3000:
                raise ValueError("Distractores fuera de rango (0–3000).")
        return v


class AblationRequest(BaseModel):
    distractor_counts: list[int] = Field(default_factory=lambda: [100, 500, 1000])
    seeds: list[int] = Field(default_factory=lambda: [401, 503])
    width: int = Field(960, ge=480, le=1600)
    height: int = Field(600, ge=360, le=1000)
    configs: list[str] = Field(default_factory=lambda: [
        "all", "no_color", "no_texture", "no_embeddings",
        "no_quadtree", "no_ior", "no_exploration",
    ])
    threshold: float = Field(0.52, ge=0, le=1)


class SyntheticRequest(BaseModel):
    seed: int = 42
    n_distractors: int = Field(150, ge=0, le=3000)
    width: int = Field(1280, ge=640, le=1920)
    height: int = Field(800, ge=400, le=1200)
    absent: bool = False
    format: Literal["png"] = "png"
