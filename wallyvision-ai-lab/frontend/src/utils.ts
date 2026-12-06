import type { Detection, EngineId, SearchParams, SearchResult } from "./types";

export function fmtMs(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(value < 10 ? 1 : 0)} ms`;
}

export function fmtNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString("es-ES", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)} %`;
}

export function fmtScore(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(3);
}

export function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]);
  const iy1 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / (areaA + areaB - inter);
}

export function bestDetection(result: SearchResult): Detection | null {
  if (!result.detections.length) return null;
  return [...result.detections].sort((a, b) => b.score - a.score)[0];
}

export function defaultParamsForEngine(engine: EngineId, base: SearchParams): SearchParams {
  const copy = JSON.parse(JSON.stringify(base)) as SearchParams;
  const recommended: Record<EngineId, number> = {
    exhaustive: 0.42,
    appearance: 0.40,
    geometry: 0.40,
    embeddings: 0.82,
    bioinspired: 0.40,
  };
  copy.threshold = recommended[engine];
  return copy;
}

export const ENGINE_ORDER: EngineId[] = ["exhaustive", "appearance", "geometry", "embeddings", "bioinspired"];

export function saveHistory(entry: {
  id: string;
  engine: EngineId;
  engineLabel: string;
  status: string;
  latencyMs: number;
  score: number | null;
  found: boolean;
  createdAt: string;
  threshold: number;
  imageName: string;
}) {
  try {
    const raw = localStorage.getItem("wallyvision:history");
    const list = raw ? (JSON.parse(raw) as unknown[]) : [];
    list.unshift(entry);
    localStorage.setItem("wallyvision:history", JSON.stringify(list.slice(0, 40)));
  } catch {
    /* storage may be unavailable */
  }
}

export function readHistory(): Array<{
  id: string;
  engine: EngineId;
  engineLabel: string;
  status: string;
  latencyMs: number;
  score: number | null;
  found: boolean;
  createdAt: string;
  threshold: number;
  imageName: string;
}> {
  try {
    const raw = localStorage.getItem("wallyvision:history");
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function colorForEngine(engine: string): string {
  const map: Record<string, string> = {
    exhaustive: "#f3b34c",
    appearance: "#74d6c5",
    geometry: "#b6a4ff",
    embeddings: "#ff9d7d",
    bioinspired: "#d8ef6b",
  };
  return map[engine] ?? "#e7efea";
}

export function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}
