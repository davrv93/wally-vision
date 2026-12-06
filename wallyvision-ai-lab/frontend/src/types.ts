export type EngineId =
  | "exhaustive"
  | "appearance"
  | "geometry"
  | "embeddings"
  | "bioinspired";

export type Bbox = [number, number, number, number];

export interface Asset {
  id: string;
  width: number;
  height: number;
  kind: string;
  format: string;
  sha256: string;
  name: string;
  url: string;
  created_at: number;
  has_ground_truth?: boolean;
}

export interface EngineInfo {
  id: EngineId;
  label: string;
  description: string;
  scientific_basis: string;
}

export interface SamplePair {
  id: string;
  name: string;
  scene: Asset;
  target: Asset;
  n_distractors: number | null;
  seed: number | null;
  split: string;
}

export interface Detection {
  bbox: Bbox;
  score: number;
  engine: string;
  accepted: boolean;
  reason: string;
  scores: Record<string, number>;
  scale: number;
  verification: Record<string, unknown>;
}

export interface Heatmap {
  width: number;
  height: number;
  values: number[][];
  bounds?: Bbox;
}

export interface TraceStep {
  type: string;
  t: number;
  node_id?: number;
  bbox?: Bbox;
  depth?: number;
  priority?: number;
  features?: Record<string, number>;
  status?: string;
  reason: string;
  score?: number;
  ncc?: number;
  candidate_bbox?: Bbox;
  [key: string]: unknown;
}

export interface RegionInfo {
  id: number;
  parent: number | null;
  depth: number;
  bbox: Bbox;
  priority: number;
  ior: number;
  features: Record<string, number>;
  effective_weights?: Record<string, number>;
  status: string;
  reason: string;
}

export interface Keypoint {
  x: number;
  y: number;
  size: number;
  angle: number;
}

export interface MatchLine {
  target: [number, number];
  image: [number, number];
  distance: number;
  inlier: boolean;
}

export interface EngineTrace {
  steps?: TraceStep[];
  regions?: RegionInfo[];
  windows?: Array<{ bbox: Bbox; score: number; scale?: number }>;
  windows_count?: number;
  pending?: Array<{ id: number; bbox: Bbox; priority: number }>;
  discarded?: Array<{ id: number; bbox: Bbox; priority: number; reason: string }>;
  scales?: Array<Record<string, unknown>>;
  image_keypoints?: Keypoint[];
  target_keypoints?: Keypoint[];
  matches?: MatchLine[];
  proposals?: Array<Record<string, unknown>>;
  foveal?: Record<string, unknown>;
  termination?: string;
  [key: string]: unknown;
}

export interface TimingMetrics {
  feature_extraction?: number;
  inference?: number;
  verification?: number;
  total?: number;
  wall_total?: number;
  [key: string]: unknown;
}

export interface SearchMetrics {
  windows_evaluated?: number;
  regions_evaluated?: number;
  regions_verified?: number;
  pixels_processed?: number;
  comparisons?: number;
  memory_mb?: number;
  memory_delta_mb?: number;
  semantic_evaluations?: number;
  timing_ms?: TimingMetrics;
  cache_mode?: string;
  [key: string]: unknown;
}

export interface SearchResult {
  run_id: string;
  engine: EngineId;
  engine_label: string;
  engine_description: string;
  scientific_basis: string;
  status: "found" | "not_found" | "unavailable" | "error";
  detections: Detection[];
  top_k: Detection[];
  heatmap: Heatmap | null;
  trace: EngineTrace;
  metrics: SearchMetrics;
  latency_ms: number;
  roi: Bbox;
  image_size: { width: number; height: number };
  search_size: { width: number; height: number };
  message: string | null;
  limitations: string[];
  created_at: string;
  image: Asset;
  target: Asset;
  limitations_note?: string;
}

export interface Weights {
  color: number;
  texture: number;
  shape: number;
  semantic: number;
  visited: number;
}

export interface SearchParams {
  analysis_width: number;
  threshold: number;
  max_results: number;
  nms_iou: number;
  weights: Weights;
  cache_mode: "warm" | "cold";
  exhaustive: {
    scales: number;
    scale_min: number;
    scale_max: number;
    stride: number;
    nms_iou: number;
    preprocessing: "color" | "gray";
  };
  appearance: {
    scales: number;
    scale_min: number;
    scale_max: number;
    stride: number;
    nms_iou: number;
    color_weight: number;
    texture_weight: number;
    shape_weight: number;
  };
  geometry: {
    descriptor: "orb" | "sift";
    max_features: number;
    ratio: number;
    min_matches: number;
    ransac_px: number;
    nms_iou: number;
  };
  embeddings: {
    grid_x: number;
    grid_y: number;
    scales: number;
    scale_min: number;
    scale_max: number;
    nms_iou: number;
    batch_size: number;
  };
  bioinspired: {
    initial_grid_x: number;
    initial_grid_y: number;
    max_depth: number;
    min_side: number;
    exploration: number;
    verify_threshold: number;
    verify_budget: number;
    split_threshold: number;
    ior_strength: number;
    ior_radius: number;
    resize_width: number;
    nms_iou: number;
    region_budget: number;
    time_budget_ms: number;
    semantic_budget: number;
    min_template_ncc: number;
    min_descriptor: number;
    seed: number;
    ablation:
      | "all"
      | "no_color"
      | "no_texture"
      | "no_embeddings"
      | "no_quadtree"
      | "no_ior"
      | "no_exploration";
  };
}

export interface RunSummary {
  id: string;
  engine: EngineId;
  engineLabel: string;
  status: SearchResult["status"];
  latencyMs: number;
  score: number | null;
  found: boolean;
  createdAt: string;
  threshold: number;
  imageName: string;
}

export interface Job {
  id: string;
  kind: "benchmark" | "ablation";
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  stage: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  experiment_id: string | null;
  result: any | null;
}

export interface BenchmarkSummary {
  schema: string;
  label: string;
  created_at: string;
  config: Record<string, unknown>;
  n_scenes: number;
  n_runs: number;
  n_errors: number;
  elapsed_seconds: number;
  overall: MetricBlock;
  by_engine: Record<
    string,
    {
      label: string;
      combined: MetricBlock;
      calibration: MetricBlock;
      evaluation: MetricBlock;
      errors: number;
      cache: Record<string, { metrics: MetricBlock; latency_ms: LatencyStats }>;
    }
  >;
  scenes: unknown[];
  environment: Record<string, unknown>;
  methodology: Record<string, string>;
}

export interface LatencyStats {
  n: number;
  median_ms: number | null;
  p95_ms: number | null;
  std_ms: number | null;
  mean_ms: number | null;
  min_ms: number | null;
  max_ms: number | null;
}

export interface MetricBlock {
  images: number;
  positive_images: number;
  absent_images: number;
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  mean_iou_matched: number | null;
  average_precision: number | null;
  mAP: number | null;
  mAP_note?: string;
  false_positive_rate: number;
  latency_ms: LatencyStats;
  resources: Record<string, number | null>;
}

export interface EngineState {
  engines: EngineInfo[];
  models: {
    dinov2_small: {
      name: string;
      available: boolean;
      loaded: boolean;
      size_mb: number | null;
      download_hint: string | null;
      cache: Record<string, unknown>;
    };
  };
}

export interface SyntheticGameScene {
  scene: Asset;
  target: Asset;
  labels: {
    targets: Array<{ bbox: Bbox; class: string }>;
    objects: Array<{ bbox: Bbox; class: string; kind: string; similar: boolean }>;
    seed: number;
    [key: string]: unknown;
  };
}
