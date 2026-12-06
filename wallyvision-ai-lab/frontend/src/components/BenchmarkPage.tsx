import { useMemo, useState } from "react";
import {
  BarChart3,
  Ban,
  Check,
  Download,
  FlaskConical,
  Play,
  RefreshCw,
  Sigma,
} from "lucide-react";
import type { BenchmarkSummary, EngineId, EngineInfo, MetricBlock } from "../types";
import { benchmarkSummary, exportJobUrl, startBenchmark } from "../api";
import { useJob } from "../hooks/useJob";
import { ENGINE_META } from "../defaults";
import { fmtMs, fmtNumber, fmtPct } from "../utils";
import { Metric, Section, Spinner } from "./ui";
import { ENGINE_ORDER } from "../utils";

interface Props {
  engines: EngineInfo[];
  notify: (message: string, kind?: "info" | "error" | "success") => void;
}

function Bar({ value, color, label }: { value: number; color: string; label: string }) {
  return (
    <div className="bar-line">
      <span className="bar-label">{label}</span>
      <div className="bar-track">
        <span style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} />
      </div>
      <span className="bar-value">{fmtPct(value)}</span>
    </div>
  );
}

function MetricTable({
  summary,
  split,
  cache,
}: {
  summary: BenchmarkSummary;
  split: "combined" | "calibration" | "evaluation";
  cache: "all" | "cold" | "warm";
}) {
  const rows = Object.entries(summary.by_engine).map(([engine, item]) => {
    const metrics: MetricBlock = cache === "all" ? item[split] : item.cache[cache]?.metrics ?? item[split];
    return { engine, item, metrics };
  });
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Motor</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
            <th>AP</th>
            <th>IoU medio</th>
            <th>Latencia mediana</th>
            <th>p95</th>
            <th>TP / FP / FN</th>
            <th>Regiones</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ engine, item, metrics }) => (
            <tr key={engine}>
              <td>
                <span className="table-engine">
                  <b style={{ color: ENGINE_META[engine]?.accent }}>{ENGINE_META[engine]?.letter}</b>
                  {item.label.replace(/^[A-E] · /, "")}
                </span>
              </td>
              <td>{fmtPct(metrics.precision)}</td>
              <td>{fmtPct(metrics.recall)}</td>
              <td className="strong">{fmtPct(metrics.f1)}</td>
              <td>{metrics.average_precision === null ? "—" : fmtPct(metrics.average_precision)}</td>
              <td>{metrics.mean_iou_matched === null ? "—" : metrics.mean_iou_matched.toFixed(3)}</td>
              <td>{fmtMs(metrics.latency_ms.median_ms)}</td>
              <td>{fmtMs(metrics.latency_ms.p95_ms)}</td>
              <td className="mono">
                {metrics.tp} / {metrics.fp} / {metrics.fn}
              </td>
              <td>{fmtNumber(metrics.resources.regions_median ?? 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function BenchmarkPage({ engines, notify }: Props) {
  const { job, starting, error, begin, cancel } = useJob();
  const [selected, setSelected] = useState<EngineId[]>(["bioinspired", "appearance", "geometry", "exhaustive"]);
  const [counts, setCounts] = useState<number[]>([100, 500, 1000, 3000]);
  const [seedText, setSeedText] = useState("1101, 2202");
  const [reps, setReps] = useState(1);
  const [cacheModes, setCacheModes] = useState<Array<"cold" | "warm">>(["cold", "warm"]);
  const [threshold, setThreshold] = useState(0.4);
  const [absent, setAbsent] = useState(0.15);
  const [splitView, setSplitView] = useState<"combined" | "calibration" | "evaluation">("combined");
  const [cacheView, setCacheView] = useState<"all" | "cold" | "warm">("all");
  const [width, setWidth] = useState(960);
  const [height, setHeight] = useState(600);
  const [label, setLabel] = useState("Benchmark WallyVision");
  const summary = useMemo(() => (job?.result ? benchmarkSummary(job.result) : null), [job?.result]);
  const seeds = seedText
    .split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isFinite(n) && n >= 0);
  const busy = starting || job?.status === "running" || job?.status === "queued";

  const toggleEngine = (engine: EngineId) => {
    setSelected((current) =>
      current.includes(engine) ? current.filter((e) => e !== engine) : [...current, engine],
    );
  };
  const toggleCount = (count: number) => {
    setCounts((current) =>
      current.includes(count) ? current.filter((c) => c !== count) : [...current, count].sort((a, b) => a - b),
    );
  };
  const toggleCache = (mode: "cold" | "warm") => {
    setCacheModes((current) =>
      current.includes(mode) ? current.filter((m) => m !== mode) : [...current, mode],
    );
  };

  const start = async () => {
    if (!selected.length) return notify("Selecciona al menos un motor.", "error");
    if (!counts.length) return notify("Selecciona al menos un nivel de distractores.", "error");
    if (!seeds.length) return notify("Introduce al menos una semilla válida.", "error");
    if (!cacheModes.length) return notify("Selecciona al menos un modo de caché.", "error");
    await begin(() =>
      startBenchmark({
        engines: selected,
        distractor_counts: counts,
        seeds,
        reps,
        width,
        height,
        cache_modes: cacheModes,
        threshold,
        absent_fraction: absent,
        label,
        params: { threshold },
      }),
    );
  };

  const activeImages = summary
    ? Object.values(summary.by_engine)[0]?.[splitView === "combined" ? "combined" : splitView]?.images ?? 0
    : null;
  const renderBars = () => {
    if (!summary) return null;
    const rows = Object.entries(summary.by_engine);
    return (
      <div className="viz-grid">
        <div className="viz-card">
          <h3><Sigma size={15} /> F1 por motor</h3>
          {rows.map(([engine, item]) => (
            <Bar
              key={engine}
              value={item[splitView].f1}
              color={ENGINE_META[engine]?.accent ?? "#74d6c5"}
              label={`${ENGINE_META[engine]?.letter ?? "?"} ${item.label.replace(/^[A-E] · /, "")}`}
            />
          ))}
        </div>
        <div className="viz-card">
          <h3><BarChart3 size={15} /> Recall / Precision</h3>
          {rows.map(([engine, item]) => (
            <div key={engine} className="dual-bar">
              <span>{ENGINE_META[engine]?.letter}</span>
              <div>
                <Bar value={item[splitView].precision} color="#74d6c5" label="P" />
                <Bar value={item[splitView].recall} color="#f3b34c" label="R" />
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  };

  return (
    <div className="page page--benchmark">
      <header className="page-heading">
        <div>
          <div className="eyebrow">Evaluación científica</div>
          <h1>Banco de pruebas reproducible</h1>
          <p>
            Escenas sintéticas con semillas, separación calibración/evaluación y métricas calculadas desde las
            detecciones reales. Las etiquetas nunca se pasan a los motores.
          </p>
        </div>
        <div className="heading-mark"><FlaskConical size={46} /></div>
      </header>

      <div className="bench-layout">
        <div className="bench-config">
          <Section eyebrow="Protocolo" title="Diseño experimental">
            <label className="field">
              <span className="field-label">Etiqueta del experimento</span>
              <input value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} />
            </label>
            <div className="subsection-title"><span>Motores comparados</span><small>misma escena, misma ROI</small></div>
            <div className="check-grid">
              {engines.map((engine) => (
                <button
                  key={engine.id}
                  type="button"
                  className={`check-pill ${selected.includes(engine.id) ? "is-active" : ""}`}
                  onClick={() => toggleEngine(engine.id)}
                >
                  <b style={{ color: ENGINE_META[engine.id]?.accent }}>{ENGINE_META[engine.id]?.letter}</b>
                  {engine.label.replace(/^[A-E] · /, "")}
                  {selected.includes(engine.id) && <Check size={12} />}
                </button>
              ))}
            </div>
            <div className="subsection-title"><span>Escalas de distractores</span><small>100 · 500 · 1000 · 3000</small></div>
            <div className="chip-row">
              {[100, 500, 1000, 3000].map((count) => (
                <button key={count} type="button" className={`count-chip ${counts.includes(count) ? "is-active" : ""}`} onClick={() => toggleCount(count)}>
                  {count}
                </button>
              ))}
            </div>
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Semillas</span>
                <input value={seedText} onChange={(e) => setSeedText(e.target.value)} placeholder="101, 211, 307" />
                <small>Las primeras se reservan para calibración; el resto para evaluación.</small>
              </label>
              <label className="field">
                <span className="field-label">Repeticiones</span>
                <input type="number" min={1} max={5} value={reps} onChange={(e) => setReps(Number(e.target.value))} />
              </label>
            </div>
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Ancho</span>
                <input type="number" min={480} max={1920} value={width} onChange={(e) => setWidth(Number(e.target.value))} />
              </label>
              <label className="field">
                <span className="field-label">Alto</span>
                <input type="number" min={360} max={1200} value={height} onChange={(e) => setHeight(Number(e.target.value))} />
              </label>
            </div>
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Umbral compartido</span>
                <input type="number" step={0.01} min={0.05} max={0.95} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
              </label>
              <label className="field">
                <span className="field-label">Escenas sin objetivo</span>
                <input type="number" step={0.05} min={0} max={0.5} value={absent} onChange={(e) => setAbsent(Number(e.target.value))} />
              </label>
            </div>
            <div className="subsection-title"><span>Caché</span><small>fría vs caliente</small></div>
            <div className="chip-row">
              {(["cold", "warm"] as const).map((mode) => (
                <button key={mode} type="button" className={`count-chip ${cacheModes.includes(mode) ? "is-active" : ""}`} onClick={() => toggleCache(mode)}>
                  {mode === "cold" ? "fría" : "caliente"}
                </button>
              ))}
            </div>
            <button type="button" className="primary-button full-width" onClick={start} disabled={busy}>
              {busy ? <Spinner label="Ejecutando benchmark" /> : <><Play size={15} /> Iniciar benchmark real</>}
            </button>
            <p className="microcopy">
              {counts.length * seeds.length * reps} escenas × {selected.length} motores × {cacheModes.length} modos de caché.
              Generar 3000 distractores puede tardar varios segundos por escena.
            </p>
            {seeds.length < 2 && <p className="microcopy">Con una sola semilla no hay holdout de evaluación; usa ≥ 2 semillas para separar calibración y evaluación.</p>}
            {error && <p className="inline-error">{error}</p>}
          </Section>
        </div>

        <div className="bench-results">
          {!job && (
            <Section eyebrow="Esperando protocolo" title="Sin resultados todavía">
              <div className="placeholder-chart">
                <div className="placeholder-bars">
                  {ENGINE_ORDER.slice(0, 4).map((engine, i) => (
                    <span key={engine} style={{ height: `${40 + i * 15}%`, background: ENGINE_META[engine]?.accent }} />
                  ))}
                </div>
                <p>Configura el protocolo y ejecuta para obtener precisión, recall, AP, latencias y recursos medidos.</p>
              </div>
            </Section>
          )}
          {job && (
            <Section eyebrow={`Job ${job.id}`} title="Progreso del benchmark" action={
              busy ? <button type="button" className="ghost-button danger" onClick={cancel}><Ban size={13} /> Cancelar</button> : <span className={`status-pill status-pill--${job.status}`}>{job.status}</span>
            }>
              <div className="job-progress">
                <div className="job-track"><span style={{ width: `${job.progress * 100}%` }} /></div>
                <div className="job-meta">
                  <span>{job.stage}</span>
                  <span>{Math.round(job.progress * 100)} %</span>
                </div>
              </div>
              {job.status === "failed" && <p className="inline-error">{job.error}</p>}
              {summary && (
                <>
                  <div className="summary-hero">
                    <div>
                      <span className="eyebrow">Resultado</span>
                      <h2>{summary.n_runs} ejecuciones · {summary.n_scenes} escenas</h2>
                      <p>{summary.n_errors} errores · {summary.elapsed_seconds.toFixed(1)} s de pared · {String(summary.environment.platform)}</p>
                    </div>
                    <div className="export-actions">
                      <a className="ghost-button" href={exportJobUrl(job.id, "csv")}><Download size={13} /> CSV</a>
                      <a className="ghost-button" href={exportJobUrl(job.id, "json")}><Download size={13} /> JSON</a>
                      <button type="button" className="ghost-button" onClick={start} disabled={busy}><RefreshCw size={13} /> Repetir</button>
                    </div>
                  </div>
                  <div className="view-controls">
                    <div className="segmented">
                      {(["combined", "calibration", "evaluation"] as const).map((split) => (
                        <button key={split} type="button" className={splitView === split ? "is-active" : ""} onClick={() => setSplitView(split)}>
                          {split === "combined" ? "Todo" : split === "calibration" ? "Calibración" : "Evaluación"}
                        </button>
                      ))}
                    </div>
                    <div className="segmented">
                      {(["all", "cold", "warm"] as const).map((cache) => (
                        <button key={cache} type="button" className={cacheView === cache ? "is-active" : ""} onClick={() => setCacheView(cache)}>
                          {cache === "all" ? "Ambas cachés" : cache === "cold" ? "Fría" : "Caliente"}
                        </button>
                      ))}
                    </div>
                  </div>
                  {activeImages === 0 && (
                    <p className="inline-error">Este split no contiene imágenes (las semillas se reservaron para calibración). Selecciona «Todo» o añade más semillas.</p>
                  )}
                  <MetricTable summary={summary} split={splitView} cache={cacheView} />
                  {renderBars()}
                  <div className="metrics-strip">
                    <Metric label="AP global (todas)" value={summary.overall.average_precision === null ? "—" : fmtPct(summary.overall.average_precision)} tone="accent" />
                    <Metric label="mAP" value="N/A" hint={summary.overall.mAP_note} />
                    <Metric label="Falsos positivos" value={summary.overall.fp} />
                    <Metric label="Falsos negativos" value={summary.overall.fn} />
                    <Metric label="Latencia p95" value={fmtMs(summary.overall.latency_ms.p95_ms)} />
                  </div>
                  <details className="methodology">
                    <summary>Metodología registrada</summary>
                    <ul>
                      {Object.entries(summary.methodology).map(([key, value]) => (
                        <li key={key}><b>{key}</b>: {value}</li>
                      ))}
                    </ul>
                  </details>
                </>
              )}
            </Section>
          )}
        </div>
      </div>
    </div>
  );
}
