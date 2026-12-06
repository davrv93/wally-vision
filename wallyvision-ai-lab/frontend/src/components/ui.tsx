import type { ReactNode } from "react";
import { LoaderCircle, X } from "lucide-react";

export function Section({
  eyebrow,
  title,
  action,
  children,
  className = "",
}: {
  eyebrow?: string;
  title?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      {(eyebrow || title || action) && (
        <header className="panel-head">
          <div>
            {eyebrow && <div className="eyebrow">{eyebrow}</div>}
            {title && <h2>{title}</h2>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  hint,
  disabled = false,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  format?: (value: number) => string;
  hint?: string;
  disabled?: boolean;
}) {
  return (
    <label className={`slider-row ${disabled ? "is-disabled" : ""}`}>
      <span className="slider-label">
        <span>{label}</span>
        <em>{format ? format(value) : value}</em>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint && <small>{hint}</small>}
    </label>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  hint?: string;
}) {
  return (
    <label className="toggle-row">
      <span>
        <strong>{label}</strong>
        {hint && <small>{hint}</small>}
      </span>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="toggle-track" aria-hidden="true">
        <span />
      </span>
    </label>
  );
}

export function Metric({
  label,
  value,
  unit,
  tone = "default",
  hint,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  tone?: "default" | "accent" | "warning" | "muted";
  hint?: string;
}) {
  return (
    <div className={`metric metric--${tone}`} title={hint}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">
        {value}
        {unit && <span>{unit}</span>}
      </div>
      {hint && <div className="metric-hint">{hint}</div>}
    </div>
  );
}

export function Spinner({ label = "Procesando" }: { label?: string }) {
  return (
    <span className="spinner" role="status" aria-live="polite">
      <LoaderCircle size={14} className="spin" /> {label}
    </span>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Toast({
  message,
  kind,
  onClose,
}: {
  message: string;
  kind: "info" | "error" | "success";
  onClose: () => void;
}) {
  return (
    <div className={`toast toast--${kind}`} role="status" aria-live="polite">
      <span>{message}</span>
      <button type="button" onClick={onClose} aria-label="Cerrar aviso">
        <X size={14} />
      </button>
    </div>
  );
}

export function EngineBadge({ engine, label }: { engine: string; label?: string }) {
  const letters: Record<string, string> = {
    exhaustive: "A",
    appearance: "B",
    geometry: "C",
    embeddings: "D",
    bioinspired: "E",
  };
  return (
    <span className={`engine-badge engine-badge--${engine}`}>
      <b>{letters[engine] ?? "?"}</b>
      <span>{label ?? engine}</span>
    </span>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <small>{hint}</small>}
    </label>
  );
}
