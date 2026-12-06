import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import {
  ArrowLeft,
  ArrowRight,
  Ban,
  Brush,
  Check,
  ChevronDown,
  CircleHelp,
  Clock3,
  Crosshair,
  Download,
  Gauge,
  Layers,
  Pause,
  Play,
  RotateCcw,
  ScanLine,
  Sparkles,
  Trash2,
  Upload,
  WifiOff,
  Zap,
} from "lucide-react";
import type {
  Asset,
  EngineId,
  EngineInfo,
  SamplePair,
  SearchParams,
  SearchResult,
  TraceStep,
} from "../types";
import {
  assetUrl,
  cancelSearch,
  search as apiSearch,
  uploadAsset,
} from "../api";
import { DEFAULT_PARAMS, ENGINE_META, cloneParams } from "../defaults";
import {
  fmtMs,
  fmtNumber,
  fmtScore,
  readHistory,
  saveHistory,
} from "../utils";
import { EngineBadge, Metric, Section, Slider, Spinner, Toggle } from "./ui";
import Stage from "./Stage";

interface LabPageProps {
  engines: EngineInfo[];
  models: { dinov2_small: { available: boolean; download_hint: string | null; size_mb: number | null } } | null;
  samples: SamplePair[];
  bootstrap: { scene: Asset; target: Asset } | null;
  onBootstrapConsumed: () => void;
  notify: (message: string, kind?: "info" | "error" | "success") => void;
}

const ENGINE_DEFAULT_THRESHOLD: Record<EngineId, number> = {
  exhaustive: 0.42,
  appearance: 0.4,
  geometry: 0.4,
  embeddings: 0.52,
  bioinspired: 0.4,
};

type WorkerResult = { id: string; ok: boolean; dataUrl?: string; width?: number; height?: number; fingerprint?: number[]; error?: string };

function usePreprocessWorker() {
  const workerRef = useRef<Worker | null>(null);
  const pending = useRef(new Map<string, (result: WorkerResult) => void>());
  useEffect(() => {
    try {
      const worker = new Worker(new URL("../workers/preprocess.worker.ts", import.meta.url), { type: "module" });
      worker.onmessage = (event: MessageEvent<WorkerResult>) => {
        const resolve = pending.current.get(event.data.id);
        if (resolve) {
          resolve(event.data);
          pending.current.delete(event.data.id);
        }
      };
      workerRef.current = worker;
      return () => {
        worker.terminate();
        workerRef.current = null;
      };
    } catch {
      return;
    }
  }, []);
  return useCallback(async (file: File): Promise<WorkerResult> => {
    const worker = workerRef.current;
    if (!worker) return { id: "fallback", ok: false, error: "worker no disponible" };
    const id = crypto.randomUUID();
    const buffer = await file.arrayBuffer();
    return await new Promise<WorkerResult>((resolve) => {
      const timeout = window.setTimeout(() => resolve({ id, ok: false, error: "timeout" }), 12000);
      pending.current.set(id, (result) => {
        clearTimeout(timeout);
        resolve(result);
      });
      worker.postMessage({ id, buffer, type: file.type, maxWidth: 560 }, [buffer]);
    });
  }, []);
}

function Sparkline({ values }: { values: number[] }) {
  if (!values.length) return null;
  const max = Math.max(1, ...values);
  return (
    <div className="fingerprint" aria-label="Huella cromática local">
      {values.slice(0, 12).map((v, i) => (
        <span key={i} style={{ height: `${Math.max(8, (v / max) * 100)}%` }} />
      ))}
    </div>
  );
}

function TargetPanel({
  target,
  scene,
  roi,
  uploading,
  fingerprint,
  onUpload,
  onUseRoi,
  onClear,
}: {
  target: Asset | null;
  scene: Asset | null;
  roi: [number, number, number, number] | null;
  uploading: boolean;
  fingerprint: number[];
  onUpload: (file: File) => void;
  onUseRoi: () => void;
  onClear: () => void;
}) {
  return (
    <Section
      eyebrow="01 · Memoria visual"
      title="Objeto de referencia"
      action={
        target ? (
          <button type="button" className="icon-button" onClick={onClear} aria-label="Quitar referencia">
            <Trash2 size={14} />
          </button>
        ) : null
      }
    >
      <label className={`dropzone dropzone--target ${target ? "has-content" : ""}`}>
        {target ? (
          <img src={assetUrl(target)} alt="Objeto de referencia" />
        ) : (
          <span className="dropzone-copy">
            <Upload size={18} />
            <strong>Cargar objeto</strong>
            <small>PNG · JPEG · WebP · máx. 16 MB</small>
          </span>
        )}
        <input
          type="file"
          accept="image/png,image/jpeg,image/webp"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onUpload(file);
            event.currentTarget.value = "";
          }}
        />
      </label>
      {uploading && <Spinner label="Validando y subiendo referencia" />}
      {target && (
        <div className="asset-meta">
          <span>
            {target.width} × {target.height} px
          </span>
          <span>{target.format}</span>
        </div>
      )}
      {fingerprint.length > 0 && <Sparkline values={fingerprint} />}
      <p className="microcopy">
        Una referencia ajustada al objeto (sin fondo dominante) mejora todos los motores. No se entrena ningún modelo.
      </p>
      <div className="button-row">
        <button
          type="button"
          className="ghost-button"
          onClick={onUseRoi}
          disabled={!scene || !roi}
          title={!roi ? "Dibuja primero una ROI sobre la escena" : "Recortar la ROI como referencia"}
        >
          <Crosshair size={14} /> Usar ROI como referencia
        </button>
      </div>
    </Section>
  );
}

function SampleStrip({ samples, onPick }: { samples: SamplePair[]; onPick: (sample: SamplePair) => void }) {
  if (!samples.length) return null;
  return (
    <Section eyebrow="Dataset local" title="Escenas de demostración">
      <div className="sample-strip">
        {samples.slice(0, 4).map((sample) => (
          <button key={sample.id} type="button" className="sample-card" onClick={() => onPick(sample)}>
            <img src={assetUrl(sample.scene)} alt={sample.name} loading="lazy" />
            <span>
              <strong>{sample.name}</strong>
              <small>
                {sample.n_distractors} distractores · seed {sample.seed}
              </small>
            </span>
          </button>
        ))}
      </div>
    </Section>
  );
}

function EnginePicker({
  engines,
  selected,
  focus,
  modelAvailable,
  onToggle,
  onFocus,
}: {
  engines: EngineInfo[];
  selected: EngineId[];
  focus: EngineId;
  modelAvailable: boolean;
  onToggle: (engine: EngineId) => void;
  onFocus: (engine: EngineId) => void;
}) {
  return (
    <div className="engine-list">
      {engines.map((engine) => {
        const meta = ENGINE_META[engine.id];
        const isSelected = selected.includes(engine.id);
        const unavailable = engine.id === "embeddings" && !modelAvailable;
        return (
          <div
            key={engine.id}
            className={`engine-option ${isSelected ? "is-selected" : ""} ${unavailable ? "is-unavailable" : ""}`}
          >
            <button
              type="button"
              className="engine-check"
              onClick={() => onToggle(engine.id)}
              aria-pressed={isSelected}
              aria-label={`${isSelected ? "Quitar" : "Seleccionar"} ${engine.label}`}
            >
              {isSelected ? <Check size={13} /> : <span>{meta?.letter}</span>}
            </button>
            <button type="button" className="engine-body" onClick={() => onFocus(engine.id)}>
              <span className="engine-title">
                <b>{meta?.letter}</b> {engine.label.replace(/^[A-E] · /, "")}
              </span>
              <small>{engine.description}</small>
              {unavailable && <em>Modelo opcional sin descargar</em>}
            </button>
            {engine.id === "bioinspired" && (
              <span className="engine-hot" title="Hipótesis del laboratorio">
                <Sparkles size={12} />
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function ParamsEditor({
  params,
  setParams,
  focus,
}: {
  params: SearchParams;
  setParams: (next: SearchParams) => void;
  focus: EngineId;
}) {
  const update = (patch: Partial<SearchParams>) => setParams({ ...params, ...patch });
  const updateBio = (patch: Partial<SearchParams["bioinspired"]>) =>
    setParams({ ...params, bioinspired: { ...params.bioinspired, ...patch } });
  const updateWeights = (key: keyof SearchParams["weights"], value: number) =>
    setParams({ ...params, weights: { ...params.weights, [key]: value } });
  const weightSum =
    params.weights.color + params.weights.texture + params.weights.shape + params.weights.semantic + params.weights.visited;
  return (
    <div className="params">
      <Slider
        label="Umbral de aceptación"
        value={params.threshold}
        min={0.05}
        max={0.9}
        step={0.01}
        onChange={(value) => update({ threshold: value })}
        format={(v) => v.toFixed(2)}
        hint="Se aplica tras la verificación; las puntuaciones de cada motor no son probabilidades."
      />
      <div className="split-fields">
        <label className="field">
          <span className="field-label">Ancho de análisis</span>
          <select value={params.analysis_width} onChange={(e) => update({ analysis_width: Number(e.target.value) })}>
            {[480, 640, 800, 960, 1100, 1280, 1600].map((v) => (
              <option key={v} value={v}>
                {v} px
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span className="field-label">Máx. resultados</span>
          <input
            type="number"
            min={1}
            max={20}
            value={params.max_results}
            onChange={(e) => update({ max_results: Math.max(1, Math.min(20, Number(e.target.value))) })}
          />
        </label>
      </div>
      {focus === "bioinspired" && (
        <>
          <div className="subsection-title">
            <span>Mapa de prioridad</span>
            <small>P(r) = Σ wᵢ fᵢ − wᵥ V(r)</small>
          </div>
          <Slider label="C · cromática" value={params.weights.color} min={0} max={1} step={0.01} onChange={(v) => updateWeights("color", v)} format={(v) => v.toFixed(2)} />
          <Slider label="T · textura" value={params.weights.texture} min={0} max={1} step={0.01} onChange={(v) => updateWeights("texture", v)} format={(v) => v.toFixed(2)} />
          <Slider label="F · forma" value={params.weights.shape} min={0} max={1} step={0.01} onChange={(v) => updateWeights("shape", v)} format={(v) => v.toFixed(2)} />
          <Slider
            label="S · semántica"
            value={params.weights.semantic}
            min={0}
            max={1}
            step={0.01}
            onChange={(v) => updateWeights("semantic", v)}
            format={(v) => v.toFixed(2)}
            hint={params.weights.semantic > 0 ? "Si DINOv2 no está disponible, el peso se redistribuye." : "Desactivada."}
          />
          <Slider label="V · inhibición de retorno" value={params.weights.visited} min={0} max={1} step={0.01} onChange={(v) => updateWeights("visited", v)} format={(v) => v.toFixed(2)} />
          <div className="weight-total">
            <span>Σ pesos</span>
            <b>{weightSum.toFixed(2)}</b>
            <small>los pesos faltantes se redistribuyen</small>
          </div>
          <div className="subsection-title">
            <span>Búsqueda</span>
            <small>presupuesto y exploración</small>
          </div>
          <Slider label="Exploración ε" value={params.bioinspired.exploration} min={0} max={0.4} step={0.01} onChange={(v) => updateBio({ exploration: v })} format={(v) => `${Math.round(v * 100)} %`} />
          <Slider label="Presupuesto de regiones" value={params.bioinspired.region_budget} min={30} max={400} step={10} onChange={(v) => updateBio({ region_budget: v })} />
          <Slider label="Verificaciones máx." value={params.bioinspired.verify_budget} min={1} max={40} step={1} onChange={(v) => updateBio({ verify_budget: v })} />
          <Slider label="Fuerza IOR" value={params.bioinspired.ior_strength} min={0} max={1} step={0.01} onChange={(v) => updateBio({ ior_strength: v })} format={(v) => v.toFixed(2)} />
          <div className="split-fields">
            <label className="field">
              <span className="field-label">Grid inicial</span>
              <div className="inline-two">
                <input type="number" min={2} max={12} value={params.bioinspired.initial_grid_x} onChange={(e) => updateBio({ initial_grid_x: Number(e.target.value) })} />
                <input type="number" min={2} max={10} value={params.bioinspired.initial_grid_y} onChange={(e) => updateBio({ initial_grid_y: Number(e.target.value) })} />
              </div>
            </label>
            <label className="field">
              <span className="field-label">Profundidad</span>
              <input type="number" min={1} max={6} value={params.bioinspired.max_depth} onChange={(e) => updateBio({ max_depth: Number(e.target.value) })} />
            </label>
          </div>
        </>
      )}
      {focus === "exhaustive" && (
        <>
          <div className="subsection-title"><span>Sliding window</span><small>baseline denso</small></div>
          <Slider label="Escalas" value={params.exhaustive.scales} min={2} max={12} step={1} onChange={(v) => update({ exhaustive: { ...params.exhaustive, scales: v } })} />
          <Slider label="Stride" value={params.exhaustive.stride} min={2} max={36} step={1} onChange={(v) => update({ exhaustive: { ...params.exhaustive, stride: v } })} hint="Desplazamiento configurable de la ventana." />
          <div className="split-fields">
            <label className="field">
              <span className="field-label">Escala mín.</span>
              <input type="number" step={0.05} min={0.15} max={1} value={params.exhaustive.scale_min} onChange={(e) => update({ exhaustive: { ...params.exhaustive, scale_min: Number(e.target.value) } })} />
            </label>
            <label className="field">
              <span className="field-label">Escala máx.</span>
              <input type="number" step={0.05} min={1} max={3} value={params.exhaustive.scale_max} onChange={(e) => update({ exhaustive: { ...params.exhaustive, scale_max: Number(e.target.value) } })} />
            </label>
          </div>
          <div className="segmented" role="group" aria-label="Preprocesado">
            {(["color", "gray"] as const).map((mode) => (
              <button key={mode} type="button" className={params.exhaustive.preprocessing === mode ? "is-active" : ""} onClick={() => update({ exhaustive: { ...params.exhaustive, preprocessing: mode } })}>
                {mode === "color" ? "Color" : "Gris"}
              </button>
            ))}
          </div>
        </>
      )}
      {focus === "appearance" && (
        <>
          <div className="subsection-title"><span>Atención cromática</span><small>HSV · LAB · LBP · HOG</small></div>
          <Slider label="Escalas" value={params.appearance.scales} min={2} max={9} step={1} onChange={(v) => update({ appearance: { ...params.appearance, scales: v } })} />
          <Slider label="Stride de muestreo" value={params.appearance.stride} min={3} max={40} step={1} onChange={(v) => update({ appearance: { ...params.appearance, stride: v } })} />
          <Slider label="Peso color" value={params.appearance.color_weight} min={0} max={1} step={0.01} onChange={(v) => update({ appearance: { ...params.appearance, color_weight: v } })} format={(v) => v.toFixed(2)} />
          <Slider label="Peso textura" value={params.appearance.texture_weight} min={0} max={1} step={0.01} onChange={(v) => update({ appearance: { ...params.appearance, texture_weight: v } })} format={(v) => v.toFixed(2)} />
          <Slider label="Peso forma" value={params.appearance.shape_weight} min={0} max={1} step={0.01} onChange={(v) => update({ appearance: { ...params.appearance, shape_weight: v } })} format={(v) => v.toFixed(2)} />
        </>
      )}
      {focus === "geometry" && (
        <>
          <div className="subsection-title"><span>Correspondencia</span><small>SIFT/ORB + RANSAC</small></div>
          <div className="segmented" role="group" aria-label="Descriptor local">
            {(["sift", "orb"] as const).map((desc) => (
              <button key={desc} type="button" className={params.geometry.descriptor === desc ? "is-active" : ""} onClick={() => update({ geometry: { ...params.geometry, descriptor: desc } })}>
                {desc.toUpperCase()}
              </button>
            ))}
          </div>
          <Slider label="Ratio de Lowe" value={params.geometry.ratio} min={0.45} max={0.95} step={0.01} onChange={(v) => update({ geometry: { ...params.geometry, ratio: v } })} format={(v) => v.toFixed(2)} />
          <Slider label="Mín. correspondencias" value={params.geometry.min_matches} min={4} max={40} step={1} onChange={(v) => update({ geometry: { ...params.geometry, min_matches: v } })} />
          <Slider label="Umbral RANSAC" value={params.geometry.ransac_px} min={1} max={20} step={0.5} onChange={(v) => update({ geometry: { ...params.geometry, ransac_px: v } })} format={(v) => `${v} px`} />
        </>
      )}
      {focus === "embeddings" && (
        <>
          <div className="subsection-title"><span>Embeddings</span><small>propuestas + DINOv2</small></div>
          <Slider label="Grid X" value={params.embeddings.grid_x} min={3} max={20} step={1} onChange={(v) => update({ embeddings: { ...params.embeddings, grid_x: v } })} />
          <Slider label="Grid Y" value={params.embeddings.grid_y} min={3} max={16} step={1} onChange={(v) => update({ embeddings: { ...params.embeddings, grid_y: v } })} />
          <Slider label="Escalas" value={params.embeddings.scales} min={1} max={5} step={1} onChange={(v) => update({ embeddings: { ...params.embeddings, scales: v } })} />
          <p className="microcopy">Solo se embeben las propuestas más prometedoras. La similitud coseno no es una probabilidad.</p>
        </>
      )}
      <div className="split-fields cache-fields">
        <label className="field">
          <span className="field-label">Caché</span>
          <select value={params.cache_mode} onChange={(e) => update({ cache_mode: e.target.value as "warm" | "cold" })}>
            <option value="warm">Caliente</option>
            <option value="cold">Fría</option>
          </select>
        </label>
        <button type="button" className="ghost-button reset-params" onClick={() => setParams(cloneParams())}>
          <RotateCcw size={13} /> Restablecer
        </button>
      </div>
    </div>
  );
}

function ResultMetrics({ result }: { result: SearchResult }) {
  const timing = result.metrics.timing_ms ?? {};
  return (
    <div className="result-metrics">
      <Metric label="Latencia real" value={fmtMs(result.latency_ms)} tone="accent" />
      <Metric label="Regiones" value={fmtNumber(result.metrics.windows_evaluated ?? 0)} />
      <Metric label="Verificadas" value={fmtNumber(result.metrics.regions_verified ?? 0)} />
      <Metric label="Píxeles" value={fmtNumber(result.metrics.pixels_processed ?? 0)} />
      <Metric label="Comparaciones" value={fmtNumber(result.metrics.comparisons ?? 0)} />
      <Metric label="RAM proceso" value={fmtNumber(result.metrics.memory_mb ?? 0, 1)} unit="MB" />
    </div>
  );
}

function TimingBar({ result }: { result: SearchResult }) {
  const timing = result.metrics.timing_ms ?? {};
  const feature = Number(timing.feature_extraction ?? 0);
  const inference = Number(timing.inference ?? 0);
  const verification = Number(timing.verification ?? 0);
  const total = Math.max(1, feature + inference + verification);
  return (
    <div className="timing-bar" aria-label="Desglose de tiempos reales">
      <div className="timing-bar-row">
        <span>extracción</span>
        <span>inferencia</span>
        <span>verificación</span>
      </div>
      <div className="timing-track">
        <span className="timing-feature" style={{ width: `${(feature / total) * 100}%` }} />
        <span className="timing-inference" style={{ width: `${(inference / total) * 100}%` }} />
        <span className="timing-verification" style={{ width: `${(verification / total) * 100}%` }} />
      </div>
      <div className="timing-values">
        <span>{fmtMs(feature)}</span>
        <span>{fmtMs(inference)}</span>
        <span>{fmtMs(verification)}</span>
      </div>
    </div>
  );
}

function TraceList({ result, index, onSelect }: { result: SearchResult; index: number; onSelect: (i: number) => void }) {
  const events = useMemo(() => buildEvents(result), [result]);
  return (
    <div className="trace-list">
      {events.slice(Math.max(0, index - 2), index + 3).map((event, offset) => {
        const realIndex = Math.max(0, index - 2) + offset;
        return (
          <button
            key={`${event.type}-${realIndex}`}
            type="button"
            className={`trace-row ${realIndex === index ? "is-current" : ""} ${event.type === "accept" ? "is-accept" : ""}`}
            onClick={() => onSelect(realIndex)}
          >
            <span className="trace-dot" />
            <span className="trace-kind">{event.type}</span>
            <span className="trace-reason">{event.reason}</span>
            <span className="trace-priority">{event.priority !== undefined ? event.priority.toFixed(2) : event.score !== undefined ? fmtScore(event.score) : "—"}</span>
          </button>
        );
      })}
    </div>
  );
}

function buildEvents(result: SearchResult): TraceStep[] {
  const trace = result.trace;
  if (result.engine === "bioinspired" && trace.steps?.length) {
    return trace.steps
      .filter((s) => ["evaluate", "preverify", "explore", "split", "accept", "discard", "revisit"].includes(s.type) && (s.bbox || s.candidate_bbox))
      .slice(0, 240);
  }
  if (result.engine === "geometry" && trace.matches?.length) {
    return trace.matches.slice(0, 120).map((m, i) => ({
      type: m.inlier ? "match" : "ratio",
      t: i * 20,
      bbox: [m.image[0] - 15, m.image[1] - 15, m.image[0] + 15, m.image[1] + 15],
      reason: m.inlier ? `Correspondencia geométrica · distancia ${m.distance}` : `Descartada por ratio de Lowe · ${m.distance}`,
      score: m.inlier ? 1 : 0,
    }));
  }
  if (trace.windows?.length) {
    return trace.windows.slice(0, 160).map((w, i) => ({
      type: "window",
      t: i * 12,
      bbox: w.bbox,
      reason: `Ventana candidata · escala ${w.scale?.toFixed(2) ?? "—"}`,
      score: w.score,
    }));
  }
  if (result.top_k.length) {
    return result.top_k.slice(0, 20).map((d, i) => ({
      type: "candidate",
      t: i * 30,
      bbox: d.bbox,
      reason: d.reason,
      score: d.score,
    }));
  }
  return [];
}

function MatchViewer({ result }: { result: SearchResult }) {
  const matches = result.trace.matches ?? [];
  if (result.engine !== "geometry" || !matches.length) return null;
  const H = 300;
  const gap = 38;
  const leftW = Math.max(140, Math.round((result.target.width / Math.max(1, result.target.height)) * H));
  const rightW = Math.max(200, Math.round((result.image_size.width / Math.max(1, result.image_size.height)) * H));
  const totalW = leftW + gap + rightW;
  const inlierMatches = matches.filter((m) => m.inlier).slice(0, 46);
  const scaleT = H / Math.max(1, result.target.height);
  const scaleS = H / Math.max(1, result.image_size.height);
  return (
    <div className="match-viewer">
      <div className="match-viewer-head">
        <span>Correspondencias geométricas</span>
        <small>{inlierMatches.length} inliers dibujados · {matches.length} tras ratio test</small>
      </div>
      <svg viewBox={`0 0 ${totalW} ${H}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label="Correspondencias entre referencia y escena">
        <defs>
          <marker id="match-arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto">
            <path d="M0,0 L5,2.5 L0,5 z" fill="#d8ef6b" opacity="0.6" />
          </marker>
        </defs>
        <rect x="0" y="0" width={leftW} height={H} fill="#081012" />
        <image href={assetUrl(result.target)} x="0" y="0" width={leftW} height={H} preserveAspectRatio="xMidYMid meet" />
        <rect x={leftW + gap} y="0" width={rightW} height={H} fill="#081012" />
        <image href={assetUrl(result.image)} x={leftW + gap} y="0" width={rightW} height={H} preserveAspectRatio="xMidYMid meet" />
        {inlierMatches.map((match, i) => {
          const tx = Math.min(leftW, Math.max(0, match.target[0] * scaleT));
          const ty = Math.min(H, Math.max(0, match.target[1] * scaleT));
          const sx = leftW + gap + Math.min(rightW, Math.max(0, match.image[0] * scaleS));
          const sy = Math.min(H, Math.max(0, match.image[1] * scaleS));
          return (
            <g key={i} opacity={0.18 + 0.65 * (1 - i / Math.max(1, inlierMatches.length))}>
              <line x1={tx} y1={ty} x2={sx} y2={sy} stroke="#d8ef6b" strokeWidth={0.8} markerEnd="url(#match-arrow)" />
              <circle cx={tx} cy={ty} r={2.2} fill="#74d6c5" />
              <circle cx={sx} cy={sy} r={2.2} fill="#d8ef6b" />
            </g>
          );
        })}
        <text x="6" y="16" fill="#8fa19d" fontSize="9" fontFamily="monospace">REFERENCIA</text>
        <text x={leftW + gap + 6} y="16" fill="#8fa19d" fontSize="9" fontFamily="monospace">ESCENA · INLIERS RANSAC</text>
      </svg>
    </div>
  );
}

function ResultDetail({
  result,
  eventIndex,
  setEventIndex,
  onExport,
}: {
  result: SearchResult;
  eventIndex: number;
  setEventIndex: (i: number) => void;
  onExport: () => void;
}) {
  const events = buildEvents(result);
  const accepted = result.detections;
  const totalBoxes = result.top_k.length;
  return (
    <div className="result-detail">
      <div className="result-head">
        <div>
          <EngineBadge engine={result.engine} label={result.engine_label} />
          <span className={`status-pill status-pill--${result.status}`}>
            {result.status === "found" ? "OBJETO LOCALIZADO" : result.status === "not_found" ? "OBJETO NO ENCONTRADO" : result.status.toUpperCase()}
          </span>
        </div>
        <button className="ghost-button" type="button" onClick={onExport}>
          <Download size={13} /> JSON
        </button>
      </div>
      {result.message && <p className={`result-message ${result.status === "not_found" ? "is-warning" : ""}`}>{result.message}</p>}
      <div className="result-metrics-grid">
        <ResultMetrics result={result} />
      </div>
      <TimingBar result={result} />
      <div className="region-legend">
        <span><i className="legend-accepted" /> aceptada</span>
        <span><i className="legend-split" /> subdividida</span>
        <span><i className="legend-pending" /> pendiente</span>
        <span><i className="legend-discarded" /> descartada</span>
        <small>
          {(result.metrics.windows_evaluated ?? 0)} examinadas · {result.metrics.regions_verified ?? 0} verificadas
          {result.metrics.pending_regions !== undefined ? ` · ${String(result.metrics.pending_regions)} pendientes` : ""}
          {result.metrics.discarded_regions !== undefined ? ` · ${String(result.metrics.discarded_regions)} descartadas` : ""}
        </small>
      </div>
      <MatchViewer result={result} />
      <div className="trace-head">
        <span>Decisiones registradas</span>
        <small>{events.length ? `${eventIndex + 1} / ${events.length}` : "sin eventos visuales"}</small>
      </div>
      {events.length ? (
        <>
          <TraceList result={result} index={eventIndex} onSelect={setEventIndex} />
          <p className="microcopy">La reproducción usa los eventos reales del motor. Los tiempos mostrados arriba son independientes de la animación.</p>
        </>
      ) : (
        <p className="microcopy">Este motor no expone una secuencia temporal de regiones; se muestran sus resultados medidos.</p>
      )}
      <div className="topk-head">
        <span>Top-K candidatos</span>
        <small>{accepted.length} aceptado(s) · {totalBoxes} en la lista</small>
      </div>
      {result.top_k.length ? (
        <div className="topk-list">
          {result.top_k.map((det, i) => (
            <div key={i} className={`topk-row ${det.accepted ? "is-accepted" : ""}`}>
              <span className="rank">{String(i + 1).padStart(2, "0")}</span>
              <div className="topk-bar">
                <span style={{ width: `${Math.max(2, det.score * 100)}%` }} />
              </div>
              <span className="topk-score">{fmtScore(det.score)}</span>
              <span className="topk-box">
                [{det.bbox.map((v) => Math.round(v)).join(", ")}]
              </span>
              <span className="topk-reason">{det.reason}</span>
            </div>
          ))}
        </div>
      ) : (
        <p className="microcopy">Sin candidatos. El motor no inventa cajas para cumplir una cuota.</p>
      )}
      <details className="limitations">
        <summary>Limitaciones declaradas</summary>
        <ul>
          {result.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function ComparisonTable({ results, active, onChoose }: { results: SearchResult[]; active: number; onChoose: (i: number) => void }) {
  if (results.length < 2) return null;
  return (
    <div className="comparison-table">
      <div className="comparison-head">
        <span>Motor</span>
        <span>Estado</span>
        <span>Latencia</span>
        <span>Top score</span>
        <span>Regiones</span>
      </div>
      {results.map((result, i) => (
        <button key={result.run_id} type="button" className={`comparison-row ${i === active ? "is-active" : ""}`} onClick={() => onChoose(i)}>
          <span>
            <EngineBadge engine={result.engine} label={result.engine_label.replace(/^[A-E] · /, "")} />
          </span>
          <span className={`status-dot status-dot--${result.status}`}>{result.status === "found" ? "found" : result.status === "not_found" ? "not found" : result.status}</span>
          <span>{fmtMs(result.latency_ms)}</span>
          <span>{fmtScore(result.top_k[0]?.score)}</span>
          <span>{fmtNumber(result.metrics.windows_evaluated ?? 0)}</span>
        </button>
      ))}
    </div>
  );
}

export default function LabPage({ engines, models, samples, bootstrap, onBootstrapConsumed, notify }: LabPageProps) {
  const [scene, setScene] = useState<Asset | null>(null);
  const [target, setTarget] = useState<Asset | null>(null);
  const [selected, setSelected] = useState<EngineId[]>(["bioinspired"]);
  const [focus, setFocus] = useState<EngineId>("bioinspired");
  const [params, setParams] = useState<SearchParams>(() => cloneParams());
  const [results, setResults] = useState<SearchResult[]>([]);
  const [activeResult, setActiveResult] = useState(0);
  const [running, setRunning] = useState(false);
  const [uploadingScene, setUploadingScene] = useState(false);
  const [uploadingTarget, setUploadingTarget] = useState(false);
  const [runLabel, setRunLabel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [roi, setRoi] = useState<[number, number, number, number] | null>(null);
  const [roiMode, setRoiMode] = useState(false);
  const [fingerprint, setFingerprint] = useState<number[]>([]);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showRegions, setShowRegions] = useState(true);
  const [showBoxes, setShowBoxes] = useState(false);
  const [showTopK, setShowTopK] = useState(true);
  const [showKeypoints, setShowKeypoints] = useState(false);
  const [mode, setMode] = useState<"auto" | "step">("auto");
  const [speed, setSpeed] = useState(1);
  const [eventIndex, setEventIndex] = useState(0);
  const [playbackKey, setPlaybackKey] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [history, setHistory] = useState(readHistory);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const activeRunRef = useRef<string | null>(null);
  const tweenRef = useRef<gsap.core.Tween | null>(null);
  const preprocess = usePreprocessWorker();
  const autoLoaded = useRef(false);

  const result = results[activeResult] ?? null;
  const events = useMemo(() => (result ? buildEvents(result) : []), [result]);
  const step = events[eventIndex] ?? null;

  useEffect(() => {
    if (!autoLoaded.current && samples.length && !scene) {
      autoLoaded.current = true;
      const sample = samples[0];
      setScene(sample.scene);
      setTarget(sample.target);
    }
  }, [samples, scene]);

  useEffect(() => {
    if (bootstrap) {
      setScene(bootstrap.scene);
      setTarget(bootstrap.target);
      setResults([]);
      setRoi(null);
      onBootstrapConsumed();
    }
  }, [bootstrap, onBootstrapConsumed]);

  useEffect(() => {
    setEventIndex(0);
    setPlaybackKey((k) => k + 1);
    setIsPlaying(false);
  }, [result?.run_id]);

  useEffect(() => {
    tweenRef.current?.kill();
    tweenRef.current = null;
    if (!result || mode !== "auto" || !events.length) {
      setIsPlaying(false);
      return;
    }
    const progress = { value: eventIndex };
    const remaining = events.length - 1 - eventIndex;
    if (remaining <= 0) {
      setIsPlaying(false);
      return;
    }
    setEventIndex((i) => Math.min(i, events.length - 1));
    setIsPlaying(true);
    const duration = Math.max(1.2, Math.min(12, events.length * 0.055)) / speed;
    const tween = gsap.to(progress, {
      value: events.length - 1,
      duration,
      ease: "none",
      onUpdate: () => setEventIndex(Math.round(progress.value)),
      onComplete: () => setIsPlaying(false),
    });
    tweenRef.current = tween;
    return () => {
      tween.kill();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result?.run_id, mode, speed, events.length, playbackKey]);

  const pause = () => {
    tweenRef.current?.pause();
    setIsPlaying(false);
  };
  const resume = () => {
    if (mode === "step") {
      setMode("auto");
      setEventIndex(0);
      setPlaybackKey((k) => k + 1);
      return;
    }
    if (eventIndex >= events.length - 1) {
      setEventIndex(0);
      setPlaybackKey((k) => k + 1);
      return;
    }
    if (tweenRef.current) {
      tweenRef.current.resume();
      setIsPlaying(true);
    } else {
      setPlaybackKey((k) => k + 1);
    }
  };
  const restart = () => {
    setMode("auto");
    setEventIndex(0);
    setPlaybackKey((k) => k + 1);
  };
  const stepModeChange = (next: "auto" | "step") => {
    tweenRef.current?.kill();
    setMode(next);
    setIsPlaying(false);
    if (next === "auto") setPlaybackKey((k) => k + 1);
  };
  const manualStep = (delta: number) => {
    setMode("step");
    setIsPlaying(false);
    setEventIndex((i) => Math.max(0, Math.min(events.length - 1, i + delta)));
  };

  const processFile = useCallback(
    async (file: File, kind: "scene" | "target") => {
      if (file.size > 16 * 1024 * 1024) {
        notify("El archivo supera el límite de 16 MB.", "error");
        return;
      }
      if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
        notify("Formato no admitido. Usa PNG, JPEG o WebP.", "error");
        return;
      }
      if (kind === "scene") setUploadingScene(true);
      else setUploadingTarget(true);
      setError(null);
      try {
        const [asset, preview] = await Promise.all([uploadAsset(file, kind, file.name), preprocess(file)]);
        if (preview.ok && preview.fingerprint) setFingerprint(preview.fingerprint);
        if (kind === "scene") {
          setScene(asset);
          setResults([]);
          setRoi(null);
          notify("Escena cargada y validada en el backend.", "success");
        } else {
          setTarget(asset);
          notify("Referencia cargada.", "success");
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : "No se pudo cargar la imagen.";
        setError(message);
        notify(message, "error");
      } finally {
        if (kind === "scene") setUploadingScene(false);
        else setUploadingTarget(false);
      }
    },
    [notify, preprocess],
  );

  const useRoiAsTarget = async () => {
    if (!scene || !roi) return;
    setUploadingTarget(true);
    try {
      const img = new Image();
      img.src = assetUrl(scene);
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("No se pudo abrir la imagen para recortar."));
      });
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(roi[2] - roi[0]);
      canvas.height = Math.round(roi[3] - roi[1]);
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas 2D no disponible.");
      ctx.drawImage(img, roi[0], roi[1], roi[2] - roi[0], roi[3] - roi[1], 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob>((resolve, reject) =>
        canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("No se pudo recortar la imagen."))), "image/png"),
      );
      const asset = await uploadAsset(blob, "target", `ROI de ${scene.name || scene.id}`);
      setTarget(asset);
      notify("La ROI se usó como objeto de referencia.", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Falló el recorte de ROI.", "error");
    } finally {
      setUploadingTarget(false);
    }
  };

  const pickSample = (sample: SamplePair) => {
    setScene(sample.scene);
    setTarget(sample.target);
    setResults([]);
    setRoi(null);
    setError(null);
  };

  const toggleEngine = (engine: EngineId) => {
    setSelected((current) => {
      if (current.includes(engine)) {
        if (current.length === 1) {
          notify("Debe quedar al menos un motor seleccionado.", "info");
          return current;
        }
        return current.filter((e) => e !== engine);
      }
      setFocus(engine);
      return [...current, engine];
    });
  };

  const runSearch = async () => {
    if (!scene || !target) {
      notify("Carga una escena y una referencia antes de buscar.", "error");
      return;
    }
    if (!selected.length) {
      notify("Selecciona al menos un motor.", "error");
      return;
    }
    setRunning(true);
    setError(null);
    setResults([]);
    setActiveResult(0);
    abortRef.current = new AbortController();
    const collected: SearchResult[] = [];
    try {
      for (let i = 0; i < selected.length; i++) {
        const engine = selected[i];
        setRunLabel(`${i + 1}/${selected.length} · ${engines.find((e) => e.id === engine)?.label ?? engine}`);
        const clientRunId = crypto.randomUUID();
        activeRunRef.current = clientRunId;
        const response = await apiSearch(
          {
            image_id: scene.id,
            target_id: target.id,
            engine,
            params: { ...params, threshold: params.threshold },
            roi,
            client_run_id: clientRunId,
          },
          abortRef.current.signal,
        );
        collected.push(response);
        setResults([...collected]);
        setActiveResult(collected.length - 1);
        const top = response.top_k[0];
        saveHistory({
          id: response.run_id,
          engine,
          engineLabel: response.engine_label,
          status: response.status,
          latencyMs: response.latency_ms,
          score: top?.score ?? null,
          found: response.status === "found",
          createdAt: new Date().toISOString(),
          threshold: params.threshold,
          imageName: scene.name || scene.id.slice(0, 8),
        });
        setHistory(readHistory());
      }
      notify(selected.length > 1 ? "Comparación completada sobre la misma escena y ROI." : "Búsqueda completada.", "success");
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        notify("Ejecución cancelada por el usuario.", "info");
      } else {
        const message = err instanceof Error ? err.message : "Fallo real del motor.";
        setError(message);
        notify(message, "error");
      }
    } finally {
      activeRunRef.current = null;
      setRunning(false);
      setRunLabel("");
      abortRef.current = null;
    }
  };

  const cancelCurrent = async () => {
    abortRef.current?.abort();
    if (activeRunRef.current) {
      try {
        await cancelSearch(activeRunRef.current);
      } catch {
        /* request may already be gone */
      }
    }
  };

  const exportResult = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `wallyvision_${result.engine}_${result.run_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="lab-page">
      <aside className="lab-left">
        <TargetPanel
          target={target}
          scene={scene}
          roi={roi}
          uploading={uploadingTarget}
          fingerprint={fingerprint}
          onUpload={(file) => processFile(file, "target")}
          onUseRoi={useRoiAsTarget}
          onClear={() => setTarget(null)}
        />
        <Section
          eyebrow="02 · Campo visual"
          title="Escena de búsqueda"
          action={
            <label className="icon-button" title="Cargar escena">
              <Upload size={14} />
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) processFile(file, "scene");
                  event.currentTarget.value = "";
                }}
              />
            </label>
          }
        >
          {uploadingScene ? (
            <Spinner label="Subiendo escena" />
          ) : scene ? (
            <div className="scene-meta-card">
              <img src={assetUrl(scene)} alt="" />
              <div>
                <strong>{scene.name || "Escena cargada"}</strong>
                <span>
                  {scene.width} × {scene.height} px · {scene.format}
                </span>
              </div>
            </div>
          ) : (
            <p className="microcopy">Carga una imagen o usa una muestra para empezar.</p>
          )}
          <div className="button-row">
            <button type="button" className={`ghost-button ${roiMode ? "is-active" : ""}`} onClick={() => setRoiMode(!roiMode)} disabled={!scene}>
              <Crosshair size={14} /> {roiMode ? "Dibujando ROI…" : "Seleccionar ROI"}
            </button>
            {roi && (
              <button type="button" className="ghost-button" onClick={() => setRoi(null)}>
                Quitar ROI
              </button>
            )}
          </div>
          {roi && (
            <div className="roi-readout">
              <span>ROI activa</span>
              <code>
                {roi.map((v) => Math.round(v)).join(" · ")}
              </code>
            </div>
          )}
        </Section>
        <SampleStrip samples={samples} onPick={pickSample} />
        <Section eyebrow="Historial" title="Ejecuciones recientes" action={
          history.length ? (
            <button type="button" className="text-button" onClick={() => { localStorage.removeItem("wallyvision:history"); setHistory([]); }}>
              Limpiar
            </button>
          ) : null
        }>
          {history.length ? (
            <div className="history-list">
              {history.slice(0, 7).map((entry) => (
                <div key={entry.id} className="history-row">
                  <span className={`history-dot ${entry.found ? "is-found" : ""}`} />
                  <span className="history-engine">{ENGINE_META[entry.engine]?.letter ?? "?"}</span>
                  <span className="history-time">{fmtMs(entry.latencyMs)}</span>
                  <span className={`history-status ${entry.found ? "is-found" : ""}`}>{entry.found ? "found" : "no"}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="microcopy">Aún no hay ejecuciones. Los resultados se guardan localmente.</p>
          )}
        </Section>
        <div className="lab-note">
          <WifiOff size={14} />
          <span>Procesamiento local. Sin API keys. Las etiquetas reales nunca entran al buscador.</span>
        </div>
      </aside>

      <main className="lab-center">
        <div className="stage-toolbar">
          <div className="stage-title">
            <span className="eyebrow">03 · Canal foveal</span>
            <h1>{scene ? scene.name || "Campo visual" : "Laboratorio de búsqueda"}</h1>
          </div>
          <div className="overlay-toggles">
            <button type="button" className={showHeatmap ? "is-active" : ""} onClick={() => setShowHeatmap(!showHeatmap)} title="Mapa de calor">
              <Gauge size={14} /> calor
            </button>
            <button type="button" className={showRegions ? "is-active" : ""} onClick={() => setShowRegions(!showRegions)} title="Quadtree / regiones">
              <Layers size={14} /> regiones
            </button>
            <button type="button" className={showBoxes ? "is-active" : ""} onClick={() => setShowBoxes(!showBoxes)} title="Ventanas evaluadas">
              <ScanLine size={14} /> ventanas
            </button>
            <button type="button" className={showTopK ? "is-active" : ""} onClick={() => setShowTopK(!showTopK)} title="Top-K">
              <Brush size={14} /> top-k
            </button>
            {result?.engine === "geometry" && (
              <button type="button" className={showKeypoints ? "is-active" : ""} onClick={() => setShowKeypoints(!showKeypoints)}>
                <Crosshair size={14} /> keypoints
              </button>
            )}
          </div>
        </div>

          <Stage
          asset={scene}
          result={result}
          step={step}
          showHeatmap={showHeatmap}
          showRegions={showRegions}
          showBoxes={showBoxes}
          showTopK={showTopK}
          showKeypoints={showKeypoints}
          roi={roi}
          roiMode={roiMode}
          setRoiMode={setRoiMode}
          onRoiChange={setRoi}
          animationActive={!!result}
        />

        {error && (
          <div className="inline-error">
            <Ban size={15} /> {error}
          </div>
        )}

        {running && (
          <div className="run-progress">
            <span className="run-spinner" />
            <div>
              <strong>Ejecutando motores</strong>
              <small>{runLabel || "Preparando…"}</small>
            </div>
            <button type="button" className="ghost-button danger" onClick={cancelCurrent}>
              <Ban size={13} /> Cancelar
            </button>
          </div>
        )}

        {!result && !running && (
          <div className="stage-under-panel">
            <div>
              <Zap size={16} />
              <strong>Listo para medir</strong>
              <p>
                Selecciona motores, ajusta el umbral y ejecuta. Los cinco motores usan la misma imagen, referencia y ROI.
              </p>
            </div>
            <div className="quick-stats">
              <span><b>{selected.length}</b> motores</span>
              <span><b>{roi ? "ROI" : "completa"}</b> búsqueda</span>
              <span><b>{params.cache_mode}</b> caché</span>
            </div>
          </div>
        )}

        {result && (
          <Section className="results-section" eyebrow="04 · Lectura instrumental" title="Resultados y decisiones">
            <ComparisonTable results={results} active={activeResult} onChoose={setActiveResult} />
            <ResultDetail result={result} eventIndex={eventIndex} setEventIndex={(i) => { setMode("step"); setEventIndex(i); setIsPlaying(false); tweenRef.current?.pause(); }} onExport={exportResult} />
          </Section>
        )}

        {results.length === 0 && scene && (
          <div className="lab-empty-results">
            <div className="orbital-mark" aria-hidden="true"><span /><span /><span /></div>
            <div>
              <strong>Sin lecturas todavía</strong>
              <p>Ejecuta un motor o varios. Se mostrarán cajas, mapa de calor, regiones y las métricas reales.</p>
            </div>
          </div>
        )}
      </main>

      <aside className="lab-right">
        <Section eyebrow="05 · Hipótesis" title="Motores" action={<span className="mini-badge">{selected.length} sel.</span>}>
          <EnginePicker
            engines={engines}
            selected={selected}
            focus={focus}
            modelAvailable={!!models?.dinov2_small.available}
            onToggle={toggleEngine}
            onFocus={(engine) => setFocus(engine)}
          />
          <button type="button" className="primary-button run-button" onClick={runSearch} disabled={running || !scene || !target}>
            {running ? <Spinner label="Ejecutando" /> : <><Play size={15} /> {selected.length > 1 ? "Comparar motores" : "Ejecutar búsqueda"}</>}
          </button>
          {selected.includes("embeddings") && !models?.dinov2_small.available && (
            <p className="model-warning">
              <CircleHelp size={13} /> DINOv2 no está descargado. El motor D devolverá <code>unavailable</code>; no se fabrican resultados. Ejecuta <code>python scripts/download_models.py</code>.
            </p>
          )}
          {focus === "embeddings" && models?.dinov2_small.available && (
            <p className="microcopy">
              DINOv2 está disponible. El coseno entre crops de esta escena ronda 0,6–0,9: usa un umbral alto (≈0,80–0,90)
              para D. No es comparable con el NCC de A ni es una probabilidad.
            </p>
          )}
        </Section>

        <Section
          eyebrow="06 · Parámetros"
          title="Ajuste experimental"
          action={
            <button type="button" className="icon-button" onClick={() => setAdvancedOpen(!advancedOpen)} aria-label="Mostrar parámetros">
              <ChevronDown size={15} className={advancedOpen ? "" : "is-rotated"} />
            </button>
          }
        >
          <div className="focus-row">
            {selected.map((engine) => (
              <button key={engine} type="button" className={`focus-chip ${focus === engine ? "is-active" : ""}`} onClick={() => setFocus(engine)}>
                {ENGINE_META[engine]?.letter} · {ENGINE_META[engine]?.short}
              </button>
            ))}
          </div>
          {advancedOpen ? (
            <ParamsEditor params={params} setParams={setParams} focus={focus} />
          ) : (
            <>
              <Slider
                label="Umbral de aceptación"
                value={params.threshold}
                min={0.05}
                max={0.9}
                step={0.01}
                onChange={(value) => setParams({ ...params, threshold: value })}
                format={(v) => v.toFixed(2)}
                hint="No es una probabilidad calibrada."
              />
              <div className="toggle-grid">
                <Toggle checked={showHeatmap} onChange={setShowHeatmap} label="Mapa de calor" />
                <Toggle checked={showRegions} onChange={setShowRegions} label="Quadtree" />
                <Toggle checked={showTopK} onChange={setShowTopK} label="Top-K" />
              </div>
              <button type="button" className="ghost-button full-width" onClick={() => setAdvancedOpen(true)}>
                <SlidersIcon /> Ver todos los parámetros
              </button>
            </>
          )}
        </Section>

        <Section eyebrow="07 · Reproducción" title="Timeline instrumental">
          <div className="playback-controls">
            <div className="segmented" role="group" aria-label="Modo de reproducción">
              <button type="button" className={mode === "auto" ? "is-active" : ""} onClick={() => stepModeChange("auto")}>
                Automático
              </button>
              <button type="button" className={mode === "step" ? "is-active" : ""} onClick={() => stepModeChange("step")}>
                Paso a paso
              </button>
            </div>
            <div className="transport">
              <button type="button" className="icon-button" onClick={restart} title="Reiniciar">
                <RotateCcw size={14} />
              </button>
              <button type="button" className="icon-button" onClick={() => manualStep(-1)} title="Paso anterior">
                <ArrowLeft size={14} />
              </button>
              <button type="button" className="play-button" onClick={() => (isPlaying ? pause() : resume())} disabled={!result || !events.length} aria-label={isPlaying ? "Pausar" : "Reproducir"}>
                {isPlaying ? <Pause size={16} /> : <Play size={16} />}
              </button>
              <button type="button" className="icon-button" onClick={() => manualStep(1)} title="Paso siguiente">
                <ArrowRight size={14} />
              </button>
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Velocidad">
                <option value={0.5}>0.5×</option>
                <option value={1}>1×</option>
                <option value={2}>2×</option>
                <option value={3}>3×</option>
              </select>
            </div>
            <div className="timeline-track">
              <span style={{ width: `${events.length > 1 ? (eventIndex / (events.length - 1)) * 100 : 0}%` }} />
            </div>
            <div className="timeline-caption">
              <span>
                <Clock3 size={12} /> {events.length ? `evento ${eventIndex + 1}/${events.length}` : "sin eventos"}
              </span>
              <span>{result ? fmtMs(result.latency_ms) : "—"} latencia</span>
            </div>
            {step && (
              <div className="step-readout">
                <span className={`step-type step-type--${step.type}`}>{step.type}</span>
                <p>{step.reason}</p>
                {step.priority !== undefined && <code>P {step.priority.toFixed(3)}</code>}
              </div>
            )}
            <p className="microcopy">
              GSAP reproduce eventos registrados. No se inventan operaciones y la latencia medida no se altera.
            </p>
          </div>
        </Section>

        {result && (
          <Section eyebrow="Estado" title="Trazabilidad">
            <div className="traceability">
              <div><span>run_id</span><code>{result.run_id}</code></div>
              <div><span>ROI</span><code>{result.roi.map((v) => Math.round(v)).join(" · ")}</code></div>
              <div><span>imagen</span><code>{result.image_size.width} × {result.image_size.height}</code></div>
              <div><span>análisis</span><code>{result.search_size.width} × {result.search_size.height}</code></div>
              <div><span>caché</span><code>{String(result.metrics.cache_mode ?? params.cache_mode)}</code></div>
              <div><span>motor</span><code>{result.engine}</code></div>
            </div>
            <p className="microcopy">{result.scientific_basis}</p>
          </Section>
        )}
      </aside>
    </div>
  );
}

function SlidersIcon() {
  return <Sparkles size={14} />;
}
