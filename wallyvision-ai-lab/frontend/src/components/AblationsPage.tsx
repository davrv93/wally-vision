import { useState } from "react";
import { Ban, Download, GitCompareArrows, Play, RotateCcw, X } from "lucide-react";
import type { Job } from "../types";
import { exportJobUrl, startAblations } from "../api";
import { useJob } from "../hooks/useJob";
import { fmtMs, fmtNumber, fmtPct } from "../utils";
import { Metric, Section, Spinner } from "./ui";

const CONFIGS = [
  { id: "all", label: "Todas las características", note: "configuración completa" },
  { id: "no_color", label: "Sin atención cromática", note: "C se excluye y su peso se redistribuye" },
  { id: "no_texture", label: "Sin textura", note: "T se excluye" },
  { id: "no_embeddings", label: "Sin embeddings", note: "S no se usa ni se descarga" },
  { id: "no_quadtree", label: "Sin Quadtree", note: "solo regiones periféricas fijas" },
  { id: "no_ior", label: "Sin inhibición de retorno", note: "V no penaliza" },
  { id: "no_exploration", label: "Sin exploración ε", note: "solo el máximo de la cola" },
];

interface Props {
  notify: (message: string, kind?: "info" | "error" | "success") => void;
}

export default function AblationsPage({ notify }: Props) {
  const { job, starting, error, begin, cancel, setJob } = useJob();
  const [counts, setCounts] = useState<number[]>([100, 500, 1000]);
  const [seedText, setSeedText] = useState("401, 503");
  const [selectedConfigs, setSelectedConfigs] = useState<string[]>(CONFIGS.map((c) => c.id));
  const [threshold, setThreshold] = useState(0.4);
  const [width, setWidth] = useState(960);
  const [height, setHeight] = useState(600);
  const seeds = seedText.split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= 0);
  const summary = job?.result?.summary ?? null;
  const busy = starting || job?.status === "running" || job?.status === "queued";

  const start = async () => {
    if (!selectedConfigs.length) return notify("Selecciona al menos una ablación.", "error");
    if (!seeds.length) return notify("Introduce al menos una semilla.", "error");
    await begin(() =>
      startAblations({
        distractor_counts: counts,
        seeds,
        width,
        height,
        configs: selectedConfigs,
        threshold,
      }),
    );
  };

  const rows = summary
    ? Object.entries(summary).map(([config, raw]) => {
        const item = raw as {
          label: string;
          metrics: { precision: number; recall: number; f1: number; average_precision: number | null; latency_ms: { median_ms: number | null; p95_ms: number | null }; resources: { regions_median: number | null } };
          latency_ms: { median_ms: number | null; p95_ms: number | null };
          semantic_evaluations_median: number;
          delta?: { precision?: number; recall?: number; f1?: number; ap?: number | null; latency_ms?: number | null };
        };
        return { config, ...item };
      })
    : [];

  return (
    <div className="page page--ablations">
      <header className="page-heading">
        <div>
          <div className="eyebrow">Experimentos de ablación</div>
          <h1>Qué componentes aportan de verdad</h1>
          <p>
            Siete configuraciones sobre exactamente las mismas escenas, con caché fría. Se reportan también los
            resultados negativos: si quitar un componente mejora algo, queda registrado.
          </p>
        </div>
        <div className="heading-mark"><GitCompareArrows size={46} /></div>
      </header>

      <div className="bench-layout">
        <div className="bench-config">
          <Section eyebrow="Protocolo" title="Diseño de ablación">
            <div className="checkbox-list">
              {CONFIGS.map((config) => (
                <label key={config.id} className="check-row">
                  <input
                    type="checkbox"
                    checked={selectedConfigs.includes(config.id)}
                    onChange={(e) =>
                      setSelectedConfigs((current) =>
                        e.target.checked ? [...current, config.id] : current.filter((c) => c !== config.id),
                      )
                    }
                  />
                  <span>
                    <strong>{config.label}</strong>
                    <small>{config.note}</small>
                  </span>
                </label>
              ))}
            </div>
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Semillas</span>
                <input value={seedText} onChange={(e) => setSeedText(e.target.value)} />
              </label>
              <label className="field">
                <span className="field-label">Umbral</span>
                <input type="number" min={0.05} max={0.9} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
              </label>
            </div>
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Ancho</span>
                <input type="number" min={480} max={1600} value={width} onChange={(e) => setWidth(Number(e.target.value))} />
              </label>
              <label className="field">
                <span className="field-label">Alto</span>
                <input type="number" min={360} max={1000} value={height} onChange={(e) => setHeight(Number(e.target.value))} />
              </label>
            </div>
            <div className="chip-row">
              {[100, 500, 1000].map((count) => (
                <button
                  key={count}
                  type="button"
                  className={`count-chip ${counts.includes(count) ? "is-active" : ""}`}
                  onClick={() => setCounts((current) => current.includes(count) ? current.filter((c) => c !== count) : [...current, count])}
                >
                  {count}
                </button>
              ))}
            </div>
            <button type="button" className="primary-button full-width" onClick={start} disabled={busy}>
              {busy ? <Spinner label="Ejecutando ablaciones" /> : <><Play size={15} /> Ejecutar ablaciones</>}
            </button>
            <p className="microcopy">Las ablaciones comparten escenas y orden de evaluación. La latencia incluye la etapa foveal desactivada o activa según corresponda.</p>
            {error && <p className="inline-error">{error}</p>}
          </Section>
        </div>

        <div className="bench-results">
          {!job && (
            <Section eyebrow="Esperando protocolo" title="Matriz de ablación">
              <div className="ablation-placeholder">
                {CONFIGS.map((config, i) => (
                  <div key={config.id} style={{ width: `${86 - i * 7}%`, opacity: 0.4 + i * 0.06 }}>
                    <span>{config.label}</span>
                  </div>
                ))}
              </div>
            </Section>
          )}
          {job && (
            <Section eyebrow={`Job ${job.id}`} title="Progreso" action={
              busy ? <button type="button" className="ghost-button danger" onClick={cancel}><Ban size={13} /> Cancelar</button> : <span className={`status-pill status-pill--${job.status}`}>{job.status}</span>
            }>
              <div className="job-progress">
                <div className="job-track"><span style={{ width: `${job.progress * 100}%` }} /></div>
                <div className="job-meta"><span>{job.stage}</span><span>{Math.round(job.progress * 100)} %</span></div>
              </div>
              {job.status === "failed" && <p className="inline-error">{job.error}</p>}
              {summary && (
                <>
                  <div className="export-actions ab-actions">
                    <a className="ghost-button" href={exportJobUrl(job.id, "csv")}><Download size={13} /> CSV</a>
                    <a className="ghost-button" href={exportJobUrl(job.id, "json")}><Download size={13} /> JSON</a>
                    <button type="button" className="ghost-button" onClick={start} disabled={busy}><RotateCcw size={13} /> Repetir</button>
                  </div>
                  <div className="table-wrap">
                    <table className="data-table ablation-table">
                      <thead>
                        <tr>
                          <th>Configuración</th>
                          <th>Precision</th>
                          <th>Recall</th>
                          <th>F1</th>
                          <th>AP</th>
                          <th>Latencia mediana</th>
                          <th>p95</th>
                          <th>Regiones</th>
                          <th>Δ F1 vs all</th>
                          <th>Δ latencia</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.map((row) => (
                          <tr key={row.config} className={row.config === "all" ? "is-baseline" : ""}>
                            <td><strong>{row.label}</strong></td>
                            <td>{fmtPct(row.metrics.precision)}</td>
                            <td>{fmtPct(row.metrics.recall)}</td>
                            <td className="strong">{fmtPct(row.metrics.f1)}</td>
                            <td>{row.metrics.average_precision === null ? "—" : fmtPct(row.metrics.average_precision)}</td>
                            <td>{fmtMs(row.latency_ms.median_ms)}</td>
                            <td>{fmtMs(row.latency_ms.p95_ms)}</td>
                            <td>{fmtNumber(row.metrics.resources.regions_median ?? 0)}</td>
                            <td className={row.delta?.f1 && row.delta.f1 < 0 ? "negative" : row.delta?.f1 && row.delta.f1 > 0 ? "positive" : ""}>
                              {row.delta?.f1 === undefined ? "—" : `${row.delta.f1 > 0 ? "+" : ""}${(row.delta.f1 * 100).toFixed(1)} pp`}
                            </td>
                            <td className={row.delta?.latency_ms && row.delta.latency_ms < 0 ? "positive" : row.delta?.latency_ms && row.delta.latency_ms > 0 ? "negative" : ""}>
                              {row.delta?.latency_ms === undefined || row.delta.latency_ms === null ? "—" : `${row.delta.latency_ms > 0 ? "+" : ""}${row.delta.latency_ms.toFixed(0)} ms`}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="metrics-strip">
                    <Metric label="Escenas" value={job.result?.n_scenes ?? "—"} />
                    <Metric label="Configuraciones" value={rows.length} />
                    <Metric label="Duración real" value={`${job.result?.elapsed_seconds?.toFixed?.(1) ?? "—"} s`} />
                    <Metric label="Nota" value="misma escena, caché fría" tone="muted" />
                  </div>
                  <p className="microcopy">
                    Una diferencia positiva en latencia significa que la ablación fue más rápida; una diferencia
                    negativa en F1 significa que perdió calidad. Ambas pueden ocurrir y no se ocultan.
                  </p>
                </>
              )}
            </Section>
          )}
        </div>
      </div>
    </div>
  );
}
