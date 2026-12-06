import { useEffect, useRef, useState } from "react";
import {
  Boxes,
  Download,
  Eye,
  EyeOff,
  FlaskConical,
  ImageDown,
  Layers,
  Play,
  RefreshCw,
  Send,
  Shuffle,
  Sparkles,
} from "lucide-react";
import type { Asset } from "../types";
import { uploadAsset } from "../api";
import {
  canvasToBlob,
  cocoFromSynthetic,
  downloadBlob,
  generateSyntheticScene,
  yoloFromSynthetic,
} from "../three/synthetic";
import type { SyntheticOptions, SyntheticScene } from "../three/synthetic";
import { fmtNumber } from "../utils";
import { Section, Slider, Spinner, Toggle } from "./ui";

interface Props {
  notify: (message: string, kind?: "info" | "error" | "success") => void;
  onSendToLab: (assets: { scene: Asset; target: Asset }) => void;
}

const INITIAL: SyntheticOptions = {
  seed: 2026,
  nDistractors: 180,
  nTargets: 1,
  absent: false,
  width: 1280,
  height: 800,
  rotation: 0.35,
  lighting: 0.25,
  scaleVariation: 0.25,
  noise: 1.4,
  blur: 0.35,
  occlusion: 0.35,
  similar: 0.2,
};

function randomSeed() {
  return Math.floor(Math.random() * 900000) + 1000;
}

export default function SyntheticPage({ notify, onSendToLab }: Props) {
  const [options, setOptions] = useState<SyntheticOptions>(INITIAL);
  const [generated, setGenerated] = useState<SyntheticScene | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [targetPreview, setTargetPreview] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showLabels, setShowLabels] = useState(false);
  const generatedOnce = useRef(false);
  const sceneCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const targetCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const update = <K extends keyof SyntheticOptions>(key: K, value: SyntheticOptions[K]) =>
    setOptions((current) => ({ ...current, [key]: value }));

  const generate = async () => {
    setBusy(true);
    setError(null);
    await new Promise((resolve) => window.setTimeout(resolve, 30));
    try {
      const canvas = document.createElement("canvas");
      canvas.width = options.width;
      canvas.height = options.height;
      const result = generateSyntheticScene(canvas, options);
      sceneCanvasRef.current = result.sceneCanvas;
      targetCanvasRef.current = result.targetCanvas;
      setGenerated(result);
      setPreview(result.sceneCanvas.toDataURL("image/jpeg", 0.9));
      setTargetPreview(result.targetCanvas.toDataURL("image/png"));
      notify(`Escena generada en ${result.renderMs} ms · ${result.labels.n_distractors} distractores.`, "success");
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo generar el escenario Three.js.");
      notify("Falló la generación Three.js. Revisa la consola del navegador.", "error");
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!generatedOnce.current) {
      generatedOnce.current = true;
      void generate();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const downloadScene = () => {
    const canvas = sceneCanvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, `wallyvision_threejs_seed${options.seed}.png`);
    }, "image/png");
  };

  const downloadLabels = (format: "json" | "coco" | "yolo") => {
    if (!generated) return;
    if (format === "json") {
      downloadBlob(
        new Blob([JSON.stringify(generated.labels, null, 2)], { type: "application/json" }),
        `wallyvision_labels_seed${options.seed}.json`,
      );
    } else if (format === "coco") {
      downloadBlob(
        new Blob([JSON.stringify(cocoFromSynthetic(generated.labels), null, 2)], { type: "application/json" }),
        `wallyvision_coco_seed${options.seed}.json`,
      );
    } else {
      downloadBlob(
        new Blob([yoloFromSynthetic(generated.labels)], { type: "text/plain" }),
        `wallyvision_yolo_seed${options.seed}.txt`,
      );
    }
  };

  const sendToLab = async () => {
    if (!sceneCanvasRef.current || !targetCanvasRef.current || !generated) return;
    setUploading(true);
    try {
      const sceneBlob = await canvasToBlob(sceneCanvasRef.current);
      const targetBlob = await canvasToBlob(targetCanvasRef.current);
      const scene = await uploadAsset(sceneBlob, "scene", `Three.js seed ${options.seed}`);
      const target = await uploadAsset(targetBlob, "target", `Referencia seed ${options.seed}`);
      notify("Escena y referencia enviadas al laboratorio.", "success");
      onSendToLab({ scene, target });
    } catch (err) {
      notify(err instanceof Error ? err.message : "No se pudo enviar al laboratorio.", "error");
    } finally {
      setUploading(false);
    }
  };

  const labels = generated?.labels;
  return (
    <div className="page page--synthetic">
      <header className="page-heading">
        <div>
          <div className="eyebrow">Generador procedural</div>
          <h1>Escenarios sintéticos Three.js</h1>
          <p>
            Miles de distractores con semilla reproducible, oclusión parcial, variación de escala, ruido y
            desenfoque. Las coordenadas reales se exportan en JSON, COCO y YOLO y solo las usa el evaluador.
          </p>
        </div>
        <div className="heading-mark"><Boxes size={46} /></div>
      </header>

      <div className="synthetic-layout">
        <aside className="synthetic-controls">
          <Section eyebrow="Aleatoriedad controlada" title="Configuración">
            <div className="seed-row">
              <label className="field">
                <span className="field-label">Semilla</span>
                <input type="number" min={0} value={options.seed} onChange={(e) => update("seed", Number(e.target.value))} />
              </label>
              <button type="button" className="icon-button seed-dice" onClick={() => update("seed", randomSeed())} title="Nueva semilla">
                <Shuffle size={16} />
              </button>
            </div>
            <Slider
              label="Distractores"
              value={options.nDistractors}
              min={100}
              max={3000}
              step={50}
              onChange={(v) => update("nDistractors", v)}
              format={(v) => fmtNumber(v)}
              hint="El render usa InstancedMesh por variante para sostener 3000 objetos."
            />
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Objetivos</span>
                <input type="number" min={1} max={3} value={options.nTargets} onChange={(e) => update("nTargets", Math.max(1, Math.min(3, Number(e.target.value))))} disabled={options.absent} />
              </label>
              <label className="field">
                <span className="field-label">Escena sin objetivo</span>
                <select value={options.absent ? "si" : "no"} onChange={(e) => update("absent", e.target.value === "si")}>
                  <option value="no">No</option>
                  <option value="si">Sí</option>
                </select>
              </label>
            </div>
            <Slider label="Rotación" value={options.rotation} min={0} max={1} step={0.01} onChange={(v) => update("rotation", v)} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Iluminación" value={options.lighting} min={0} max={1} step={0.01} onChange={(v) => update("lighting", v)} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Variación de escala" value={options.scaleVariation} min={0} max={0.8} step={0.01} onChange={(v) => update("scaleVariation", v)} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Oclusión" value={options.occlusion} min={0} max={0.8} step={0.01} onChange={(v) => update("occlusion", v)} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Distractores similares" value={options.similar} min={0} max={0.6} step={0.01} onChange={(v) => update("similar", v)} format={(v) => `${Math.round(v * 100)}%`} />
            <Slider label="Ruido visual" value={options.noise} min={0} max={5} step={0.1} onChange={(v) => update("noise", v)} format={(v) => v.toFixed(1)} />
            <Slider label="Desenfoque" value={options.blur} min={0} max={2} step={0.05} onChange={(v) => update("blur", v)} format={(v) => `${v.toFixed(2)} px`} />
            <div className="split-fields">
              <label className="field">
                <span className="field-label">Formato</span>
                <select value={`${options.width}x${options.height}`} onChange={(e) => {
                  const [w, h] = e.target.value.split("x").map(Number);
                  setOptions((o) => ({ ...o, width: w, height: h }));
                }}>
                  <option value="1280x800">1280 × 800</option>
                  <option value="1280x720">1280 × 720</option>
                  <option value="1600x1000">1600 × 1000</option>
                  <option value="960x600">960 × 600</option>
                </select>
              </label>
            </div>
            <button type="button" className="primary-button full-width" onClick={generate} disabled={busy}>
              {busy ? <Spinner label="Renderizando escena" /> : <><RefreshCw size={15} /> Generar escena</>}
            </button>
            {error && <p className="inline-error">{error}</p>}
            <p className="microcopy">
              WebGL + Canvas 2D: los objetos se renderizan en Three.js y el ruido/viñeta se aplica en un canvas 2D.
              Misma semilla y parámetros ⇒ misma escena.
            </p>
          </Section>

          <Section eyebrow="Exportación" title="Artefactos verificables">
            <div className="export-grid">
              <button type="button" className="export-button" onClick={downloadScene} disabled={!generated}>
                <ImageDown size={16} /> PNG
              </button>
              <button type="button" className="export-button" onClick={() => downloadLabels("json")} disabled={!labels}>
                <Download size={16} /> JSON
              </button>
              <button type="button" className="export-button" onClick={() => downloadLabels("coco")} disabled={!labels}>
                <Download size={16} /> COCO
              </button>
              <button type="button" className="export-button" onClick={() => downloadLabels("yolo")} disabled={!labels}>
                <Download size={16} /> YOLO
              </button>
            </div>
            <button type="button" className="primary-button full-width" onClick={sendToLab} disabled={!generated || uploading}>
              {uploading ? <Spinner label="Subiendo al laboratorio" /> : <><Send size={15} /> Enviar al laboratorio</>}
            </button>
            <p className="microcopy">Al enviar, el motor solo recibe la imagen y la referencia. Las etiquetas quedan en el evaluador.</p>
          </Section>
        </aside>

        <div className="synthetic-preview">
          <Section
            eyebrow={generated ? `Three.js · ${generated.renderMs} ms` : "Esperando render"}
            title={generated ? `Seed ${options.seed} · ${generated.labels.n_distractors} distractores` : "Previsualización"}
            action={
              <div className="preview-actions">
                <button type="button" className={`ghost-button ${showLabels ? "is-active" : ""}`} onClick={() => setShowLabels(!showLabels)}>
                  {showLabels ? <EyeOff size={14} /> : <Eye size={14} />} Etiquetas
                </button>
              </div>
            }
          >
            <div className="synthetic-stage">
              {preview ? (
                <>
                  <div className="synthetic-media">
                  <img src={preview} alt="Escenario sintético generado con Three.js" />
                  {showLabels && labels && (
                    <svg className="synthetic-labels" viewBox={`0 0 ${labels.image_width} ${labels.image_height}`} preserveAspectRatio="none">
                      {labels.objects.slice(0, 3000).map((object, i) => (
                        <rect
                          key={i}
                          x={object.bbox[0]}
                          y={object.bbox[1]}
                          width={object.bbox[2] - object.bbox[0]}
                          height={object.bbox[3] - object.bbox[1]}
                          fill={object.class === "wally" ? "rgba(216,239,107,0.1)" : "transparent"}
                          stroke={object.class === "wally" ? "#d8ef6b" : object.similar ? "#f3b34c" : "rgba(116,214,197,0.35)"}
                          strokeWidth={object.class === "wally" ? 3 : 1}
                        />
                      ))}
                    </svg>
                  )}
                  </div>
                  {busy && <div className="stage-veil"><Spinner label="Renderizando" /></div>}
                </>
              ) : (
                <div className="stage-empty-art">
                  <span className="crosshair-h" />
                  <span className="crosshair-v" />
                  <span className="target-ring" />
                  {busy && <Spinner label="Inicializando Three.js" />}
                </div>
              )}
            </div>
            {generated && (
              <div className="synthetic-stats">
                <div><span>Distractores</span><b>{fmtNumber(generated.labels.n_distractors)}</b></div>
                <div><span>Objetivos</span><b>{generated.labels.n_targets}</b></div>
                <div><span>Objetos etiquetados</span><b>{fmtNumber(generated.labels.objects.length)}</b></div>
                <div><span>Dimensiones</span><b>{generated.labels.image_width} × {generated.labels.image_height}</b></div>
                <div><span>Semilla</span><b>{generated.labels.seed}</b></div>
                <div><span>Similares</span><b>{generated.labels.objects.filter((o) => o.similar).length}</b></div>
              </div>
            )}
          </Section>

          <div className="synthetic-bottom">
            <Section eyebrow="Objeto de referencia" title="Recorte limpio generado">
              {targetPreview ? (
                <div className="target-preview">
                  <img src={targetPreview} alt="Referencia sintética del objetivo" />
                  <p>Se genera por separado, con fondo neutro, para no filtrar la escena al buscador.</p>
                </div>
              ) : (
                <p className="microcopy">Genera una escena para obtener la referencia.</p>
              )}
            </Section>
            <Section eyebrow="Trazabilidad" title="Contrato de datos">
              <ul className="contract-list">
                <li><Layers size={14} /> Etiquetas verdaderas en coordenadas de píxel.</li>
                <li><FlaskConical size={14} /> Destinatario: evaluador experimental, nunca el motor.</li>
                <li><Sparkles size={14} /> Exportable a COCO y YOLO además de JSON nativo.</li>
                <li><Play size={14} /> Misma semilla y configuración ⇒ render reproducible.</li>
              </ul>
            </Section>
          </div>
        </div>
      </div>
    </div>
  );
}
