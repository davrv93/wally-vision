import type {
  Asset,
  BenchmarkSummary,
  EngineId,
  EngineState,
  Job,
  SamplePair,
  SearchParams,
  SearchResult,
  SyntheticGameScene,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(message: string, status = 0, detail: unknown = null) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init?.headers ?? {}),
      },
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError("No se pudo conectar con el backend local. Comprueba que FastAPI esté en marcha.", 0);
  }
  const contentType = response.headers.get("content-type") ?? "";
  const data = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = (data as { detail?: unknown })?.detail ?? data;
    const message =
      typeof detail === "string"
        ? detail
        : detail && typeof detail === "object" && "message" in detail
          ? String((detail as { message: unknown }).message)
          : `Error HTTP ${response.status}`;
    throw new ApiError(message, response.status, detail);
  }
  return data as T;
}

export function getHealth() {
  return api<{ status: string; version: string; models: EngineState["models"]; frontend_built: boolean }>(
    "/api/health",
  );
}

export function getEngines() {
  return api<EngineState>("/api/engines");
}

export function getSamples() {
  return api<{ samples: SamplePair[]; note?: string; generator?: string }>("/api/samples");
}

export async function uploadAsset(file: File | Blob, kind: "scene" | "target", name = ""): Promise<Asset> {
  const form = new FormData();
  form.append("file", file, file instanceof File ? file.name : `${kind}.png`);
  form.append("kind", kind);
  form.append("name", name);
  return api<Asset>("/api/assets", { method: "POST", body: form });
}

export interface SearchRequest {
  image_id: string;
  target_id: string;
  engine: EngineId;
  params: SearchParams;
  roi?: [number, number, number, number] | null;
  client_run_id?: string;
}

export function search(payload: SearchRequest, signal?: AbortSignal) {
  return api<SearchResult>("/api/search", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function cancelSearch(runId: string) {
  return api<{ cancelled: boolean }>("/api/search/cancel", {
    method: "POST",
    body: JSON.stringify({ run_id: runId }),
  });
}

export function compareSearch(payload: {
  image_id: string;
  target_id: string;
  engines: EngineId[];
  params: SearchParams;
  roi?: [number, number, number, number] | null;
}) {
  return api<{
    results: SearchResult[];
    image: Asset;
    target: Asset;
    created_at: string;
  }>("/api/search/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startBenchmark(payload: Record<string, unknown>) {
  return api<Job>("/api/benchmarks", { method: "POST", body: JSON.stringify(payload) });
}

export function startAblations(payload: Record<string, unknown>) {
  return api<Job>("/api/ablations", { method: "POST", body: JSON.stringify(payload) });
}

export function getJob(jobId: string, full = false) {
  return api<Job>(`/api/jobs/${jobId}${full ? "?full=true" : ""}`);
}

export function cancelJob(jobId: string) {
  return api<{ cancelled: boolean }>(`/api/jobs/${jobId}/cancel`, { method: "POST" });
}

export function exportJobUrl(jobId: string, format: "csv" | "json") {
  return `${API_BASE}/api/jobs/${jobId}/export/${format}`;
}

export function getExperiments(limit = 30) {
  return api<{
    experiments: Array<{
      id: string;
      kind: string;
      label: string;
      created_at: string;
      status: string;
      summary: Record<string, unknown> | null;
    }>;
  }>(`/api/experiments?limit=${limit}`);
}

export function getExperiment(id: string) {
  return api<Record<string, unknown>>(`/api/experiments/${id}`);
}

export function generateSynthetic(payload: {
  seed: number;
  n_distractors: number;
  width?: number;
  height?: number;
  absent?: boolean;
}) {
  return api<SyntheticGameScene>("/api/synthetic", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function assetUrl(asset: Asset | string): string {
  if (typeof asset === "string") return `${API_BASE}/api/assets/${asset}/image`;
  return `${API_BASE}${asset.url}`;
}

export function benchmarkSummary(result: unknown): BenchmarkSummary | null {
  if (!result || typeof result !== "object") return null;
  const summary = (result as { summary?: unknown }).summary;
  return (summary ?? result) as BenchmarkSummary;
}
