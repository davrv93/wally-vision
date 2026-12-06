import type { SearchParams, Weights } from "./types";

export const DEFAULT_WEIGHTS: Weights = {
  color: 0.3,
  texture: 0.22,
  shape: 0.16,
  semantic: 0.24,
  visited: 0.18,
};

export const DEFAULT_PARAMS: SearchParams = {
  analysis_width: 1100,
  threshold: 0.4,
  max_results: 8,
  nms_iou: 0.3,
  weights: { ...DEFAULT_WEIGHTS },
  cache_mode: "warm",
  exhaustive: {
    scales: 7,
    scale_min: 0.55,
    scale_max: 1.55,
    stride: 7,
    nms_iou: 0.3,
    preprocessing: "color",
  },
  appearance: {
    scales: 5,
    scale_min: 0.55,
    scale_max: 1.45,
    stride: 11,
    nms_iou: 0.3,
    color_weight: 0.38,
    texture_weight: 0.34,
    shape_weight: 0.28,
  },
  geometry: {
    descriptor: "sift",
    max_features: 3000,
    ratio: 0.85,
    min_matches: 6,
    ransac_px: 5,
    nms_iou: 0.35,
  },
  embeddings: {
    grid_x: 8,
    grid_y: 6,
    scales: 3,
    scale_min: 0.7,
    scale_max: 1.35,
    nms_iou: 0.3,
    batch_size: 8,
  },
  bioinspired: {
    initial_grid_x: 5,
    initial_grid_y: 4,
    max_depth: 3,
    min_side: 34,
    exploration: 0.12,
    verify_threshold: 0.5,
    verify_budget: 14,
    split_threshold: 0.3,
    ior_strength: 0.25,
    ior_radius: 0.08,
    resize_width: 640,
    nms_iou: 0.3,
    region_budget: 140,
    time_budget_ms: 15000,
    semantic_budget: 10,
    min_template_ncc: 0.32,
    min_descriptor: 0.55,
    seed: 7,
    ablation: "all",
  },
};

export function cloneParams(): SearchParams {
  return JSON.parse(JSON.stringify(DEFAULT_PARAMS)) as SearchParams;
}

export const ENGINE_META: Record<
  string,
  { letter: string; accent: string; short: string; hypothesis: string }
> = {
  exhaustive: {
    letter: "A",
    accent: "#f3b34c",
    short: "Ventana deslizante",
    hypothesis: "Baseline exhaustivo sin atención.",
  },
  appearance: {
    letter: "B",
    accent: "#74d6c5",
    short: "Color y textura",
    hypothesis: "La apariencia guía la atención bottom-up.",
  },
  geometry: {
    letter: "C",
    accent: "#b6a4ff",
    short: "Correspondencia local",
    hypothesis: "La geometría verifica coincidencias locales.",
  },
  embeddings: {
    letter: "D",
    accent: "#ff9d7d",
    short: "DINOv2",
    hypothesis: "La semántica preentrenada generaliza sin entrenar.",
  },
  bioinspired: {
    letter: "E",
    accent: "#d8ef6b",
    short: "WallyVision",
    hypothesis: "Atención + jerarquía + IOR reducen coste.",
  },
};
